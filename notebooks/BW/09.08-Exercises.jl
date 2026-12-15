### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 161e5d5a-c9cf-458d-a440-d0499a542a0b
using Pkg

# ╔═╡ 7d17ccee-1961-496c-b2e3-655c3e5c98b1
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 7c52bf53-4b2b-496f-8458-39aba606f5bc
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ adc8dca8-92ce-4b5e-beb8-d819114bb553
md" ## Chapter 9.8 - Comparing and improving models: exercises."

# ╔═╡ 4e2a49ad-4c34-440c-91a1-db24b62fcdbb
md" ##### Set page layout for notebook."

# ╔═╡ 0cb80ffc-f6a7-442c-984f-785db0ab9d11
notebook_layout()

# ╔═╡ 38822acb-ae1b-4118-96ac-939423ffaf93
md"""
Worked versions of exercise 9.2 (the 8 schools with school-level predictors) and exercises 9.5-9.7 (one- and two-compartment pharmacokinetic models written as ordinary differential equations in Stan). Exercise 9.1 builds on the Pew survey data of exercise 6.5, and exercises 9.3 and 9.4 need the data of Lei, Gelman and Ghitza (2017); these are not covered here. None of this is in the book's code. The models are DynamicHMC.jl translations of the Stan programs of the CmdStan notebook, compared with Stan at the end of the notebook.
"""

# ╔═╡ 675b668d-0abf-4846-a8b9-0d13805a0d99
lse(x) = (m = maximum(x); m + log(sum(exp.(x .- m))));

# ╔═╡ d1aeea02-71c3-4620-b23a-9013fcb4aa5c
# Helpers, candidates for the support package
begin
	"""
	    post_summary(post, pars)

	Mean, sd and the 5%, 50% and 95% quantiles of the columns of `post` for `pars`
	(a name also selects its elements: `:theta` selects `theta.1`, `theta.2`, …),
	as the columns of CmdStan.jl's `fit_summary`.
	"""
	function post_summary(post::DataFrame, pars)
		cols = filter(n -> any(p -> n == string(p) || startswith(n, string(p) * "."), pars), names(post))
		DataFrame(:name => cols,
			:Mean => [mean(post[!, c]) for c in cols], :StdDev => [std(post[!, c]) for c in cols],
			Symbol("5%") => [quantile(post[!, c], 0.05) for c in cols],
			Symbol("50%") => [quantile(post[!, c], 0.5) for c in cols],
			Symbol("95%") => [quantile(post[!, c], 0.95) for c in cols])
	end

	"""
	    divergences(r::DHMCResult)

	The number of divergent transitions of all chains.
	"""
	divergences(r::DHMCResult) = count(ts -> DynamicHMC.is_divergent(ts.termination),
		reduce(vcat, [c.tree_statistics for c in r.chains]))
end;

# ╔═╡ 3e89923f-fb31-485f-ac2a-0fe0bd073180
md" ### Exercise 9.2: the 8 schools with predictors."

# ╔═╡ 86e66f82-9fd2-4cbe-89e8-bd398f856448
md"
``\theta_j = \mu + \beta_1 \, \text{private}_j + \beta_2 \, \text{class size}_j + \tau \eta_j`` (class size standardized), with three priors on ``\beta``: noninformative (flat), weakly informative normal(0, 10), strong normal(0, 1); and the original model without predictors.
"

# ╔═╡ 1eff2df9-d599-40ca-be5c-82b7278168c1
begin
	schools = CSV.read(bw_datadir("eight_schools", "eight_schools.csv"), DataFrame)
	Xs = hcat(Float64.(schools.type .== "Private"), (schools.class_size .- mean(schools.class_size)) ./ std(schools.class_size))
	schools
end

# ╔═╡ cd2fdc21-479a-4f14-8284-22599f0cac23
md"""###### The Stan model of the CmdStan notebook (`stan_schools_reg`), used for the four models:
```stan
data {
  int<lower=0> J, K;
  matrix[J, K] X;
  vector[J] y;
  vector<lower=0>[J] sigma;
  real beta_sd;            // 0 for a flat prior
}
parameters {
  real mu;
  vector[K] beta;
  real<lower=0> tau;
  vector[J] eta;
}
transformed parameters {
  vector[J] theta = mu + X * beta + tau * eta;
}
model {
  if (beta_sd > 0) beta ~ normal(0, beta_sd);
  eta ~ std_normal();
  y ~ normal(theta, sigma);
}
generated quantities {
  vector[J] log_lik;
  for (j in 1:J) log_lik[j] = normal_lpdf(y[j] | theta[j], sigma[j]);
}
```
###### The DynamicHMC translation: `mu` and `tau` have flat priors (as in Stan, where a parameter without a prior statement gets a uniform one), and so does `beta` when `beta_sd` is 0. `theta` (Stan's transformed parameter) is computed by `schools_theta`, and added to the draws below."""

# ╔═╡ 268bd7cc-81d5-4a3a-8dbe-3b482e837c13
begin
	struct SchoolsReg
		X::Matrix{Float64}
		y::Vector{Float64}
		sigma::Vector{Float64}
		beta_sd::Float64       # 0 for a flat prior
	end
	schools_theta(m::SchoolsReg, θ) = θ.mu .+ m.X * θ.beta .+ θ.tau .* θ.eta
	loglik_terms(m::SchoolsReg, θ) = logpdf.(Normal.(schools_theta(m, θ), m.sigma), m.y)
	function (m::SchoolsReg)(θ)
		lp = sum(e -> logpdf(Normal(), e), θ.eta) + sum(loglik_terms(m, θ))
		m.beta_sd > 0 && (lp += sum(b -> logpdf(Normal(0, m.beta_sd), b), θ.beta))
		lp
	end
	t_schools_reg(K, J) = as((mu = asℝ, beta = as(Vector, K), tau = asℝ₊, eta = as(Vector, J)))
end;

# ╔═╡ f4dbdb8e-561b-4f72-9353-6fd7176df462
md"
Stan's `Sample(delta = 0.99, num_samples = 2000)` is `ndraws = 2000` and `DualAveraging(δ = 0.99)`.
"

# ╔═╡ 08ead35d-8111-453b-84ae-56c4f97aa40c
begin
	school_models = [("no predictors", zeros(8, 0), 0.0), ("flat prior on β", Xs, 0.0),
		("normal(0, 10) on β", Xs, 10.0), ("normal(0, 1) on β", Xs, 1.0)]
	ws_schools = default_warmup_stages(; stepsize_adaptation = DualAveraging(δ = 0.99))
	school_fits = map(school_models) do (label, X, s)
		m = SchoolsReg(X, schools.y, schools.sigma, s)
		r = dhmc_sample(m, t_schools_reg(size(X, 2), 8); ndraws = 2000, rng = Xoshiro(1), warmup_stages = ws_schools)
		post = posterior_df(r)
		β = size(X, 2) == 0 ? zeros(nrow(post), 0) : Matrix(select(post, r"^beta\."))
		th = post.mu .+ β * X' .+ post.tau .* Matrix(select(post, r"^eta\."))
		for j in 1:8
			post[!, "theta.$j"] = th[:, j]
		end
		_, loos, ks = psisloo(pointwise_loglik(θ -> loglik_terms(m, θ), r))
		(label = label, post = post, loos = loos, ks = ks, divergent = divergences(r),
			data = (J = 8, K = size(X, 2), X = X, y = schools.y, sigma = schools.sigma, beta_sd = s))
	end
	DataFrame([(model = f.label, beta_private = "beta.1" in names(f.post) ? mean(f.post[:, "beta.1"]) : missing,
		sd_private = "beta.1" in names(f.post) ? std(f.post[:, "beta.1"]) : missing,
		beta_class_size = "beta.2" in names(f.post) ? mean(f.post[:, "beta.2"]) : missing,
		tau_median = median(f.post.tau), theta_A = median(f.post[:, "theta.1"]), theta_G = median(f.post[:, "theta.7"]),
		divergent = f.divergent) for f in school_fits])
end

# ╔═╡ b79e1417-a2b3-4f8f-9726-3ce00705e8fb
md"
With only eight schools, the flat prior leaves the coefficients very uncertain (posterior sd about 15 for the private-school effect); normal(0, 10) still leaves them uncertain, and the strong prior pulls the coefficients to zero so that the model is nearly the original one. In all cases ``\tau`` is poorly determined. (c) The LOO comparison (with eight observations and high Pareto k values, only a rough guide):
"

# ╔═╡ 91ff1150-b38d-4949-b73b-51d84bddfe5a
let
	c = loo_compare([f.label => f.loos for f in school_fits]; reference = "no predictors")
	c.max_pareto_k = [maximum(f.ks) for f in school_fits]
	c
end

# ╔═╡ 9b1e56f1-bd91-4d45-9773-2e89c1b3c676
md"
None of the expanded models predicts clearly better than the original (with the strong prior the model is nearly the original one, and so is its LOO): the data do not contain enough information to estimate how coaching effects depend on school type or class size.
"

# ╔═╡ 3c9fe874-f841-4610-8fa0-a243ba022218
md" ### Exercises 9.5-9.7: pharmacokinetic models."

# ╔═╡ bf1b4fa3-0901-41a8-94a5-84c8a009fb2b
md"
A dose of 1200 mg at ``t = 0`` and twelve concentration measurements. The one-compartment model:
``u_{\rm gut}' = -k_a u_{\rm gut}``, ``u_{\rm cent}' = k_a u_{\rm gut} - (CL/V_{\rm cent}) u_{\rm cent}``, concentration ``c = u_{\rm cent}/V_{\rm cent}``, ``y \sim \text{lognormal}(\log c, \sigma)``. The two-compartment model adds a peripheral compartment with intercompartmental clearance ``Q`` and volume ``V_{\rm peri}``. Both are solved with `ode_rk45` in Stan; a flag selects the model.
"

# ╔═╡ 4171b378-75c4-4979-82aa-7719ec5cce72
begin
	pk_t = [0.083, 0.167, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8]
	pk_y = [3.79, 5.80, 12.79, 15.52, 9.98, 18.65, 13.21, 13.91, 8.16, 4.81, 4.59, 2.23]
	t_grid = collect(range(0.05, 10; length = 80))
end;

# ╔═╡ 566a985e-85fd-47d5-b52a-b816edd7c723
md"""
The project has no ODE solver, and none is needed: both systems are linear with constant coefficients, so their solutions are sums of exponentials. With ``k = CL/V``, ``k_{12} = Q/V``, ``k_{21} = Q/V_{\rm peri}`` and ``\alpha, \beta`` the roots of ``\lambda^2 - (k + k_{12} + k_{21})\lambda + k k_{21} = 0``, after an oral dose ``D``:

``u_{\rm gut}(t) = D e^{-k_a t}``; one compartment: ``u_{\rm cent}(t) = \frac{D k_a}{k_a - k}(e^{-k t} - e^{-k_a t})``; two compartments:

``u_{\rm cent}(t) = D k_a \left[\frac{(k_{21} - \alpha) e^{-\alpha t}}{(k_a - \alpha)(\beta - \alpha)} + \frac{(k_{21} - \beta) e^{-\beta t}}{(k_a - \beta)(\alpha - \beta)} + \frac{(k_{21} - k_a) e^{-k_a t}}{(\alpha - k_a)(\beta - k_a)}\right]``, and ``u_{\rm peri}(t)`` the same with ``k_{12}`` in place of each ``(k_{21} - \cdot)``.

`pk_amounts` below computes these amounts (it agrees with a fine-step Runge-Kutta solution of the ODEs to about 12 digits; Stan's `ode_rk45` solves them to its default tolerance of ``10^{-6}``). The formulas divide by ``k_a - k`` (and ``k_a - \alpha``, ``k_a - \beta``), which are zero only on a set of probability zero.
"""

# ╔═╡ 1f1d75e1-8b82-471a-9f89-d83541359de8
function pk_amounts(t, dose, ka, CL, V, Q, Vp, two)
	k = CL / V
	if two == 0
		return (gut = dose * exp(-ka * t), cent = dose * ka / (ka - k) * (exp(-k * t) - exp(-ka * t)), peri = zero(t * k))
	end
	k12, k21 = Q / V, Q / Vp
	s = k + k12 + k21
	d = sqrt(s^2 - 4 * k * k21)
	α, β = (s + d) / 2, (s - d) / 2
	ea, eb, ek = exp(-α * t), exp(-β * t), exp(-ka * t)
	A, B, C = 1 / ((ka - α) * (β - α)), 1 / ((ka - β) * (α - β)), 1 / ((α - ka) * (β - ka))
	(gut = dose * ek, cent = dose * ka * ((k21 - α) * A * ea + (k21 - β) * B * eb + (k21 - ka) * C * ek),
		peri = dose * ka * k12 * (A * ea + B * eb + C * ek))
end;

# ╔═╡ 26aac734-6051-4960-b7e9-0c8fc881cd0c
md"""###### The Stan model of the CmdStan notebook (`stan_pk`), one program for both models:
```stan
functions {
  vector pk_rhs(real t, vector u, real ka, real CL, real V, real Q, real Vp, int two) {
    vector[3] du;
    du[1] = -ka * u[1];
    du[2] = ka * u[1] - CL / V * u[2];
    du[3] = 0;
    if (two) {
      du[2] += -Q / V * u[2] + Q / Vp * u[3];
      du[3] = Q / V * u[2] - Q / Vp * u[3];
    }
    return du;
  }
}
data {
  int<lower=0> N;
  array[N] real t;
  vector[N] y;
  real dose;
  int<lower=0> N_grid;
  array[N_grid] real t_grid;
  int<lower=0, upper=1> two;
}
parameters {
  real<lower=0> CL;
  real<lower=0> V;
  real<lower=0> ka;
  real<lower=0> sigma;
  array[two] real<lower=0> Q;
  array[two] real<lower=0> Vp;
}
transformed parameters {
  vector[N] conc;
  {
    real Q_ = two ? Q[1] : 1;
    real Vp_ = two ? Vp[1] : 1;
    array[N] vector[3] u = ode_rk45(pk_rhs, [dose, 0, 0]', 0, t, ka, CL, V, Q_, Vp_, two);
    for (i in 1:N) conc[i] = u[i][2] / V;
  }
}
model {
  CL ~ lognormal(log(10), 0.25);
  V ~ lognormal(log(35), 0.25);
  ka ~ lognormal(log(2.5), 1);
  sigma ~ normal(0, 1);
  Q ~ lognormal(log(15), 0.5);
  Vp ~ lognormal(log(105), 0.5);
  y ~ lognormal(log(conc), sigma);
}
generated quantities {
  vector[N_grid] conc_central;
  vector[N_grid] amount_gut;
  vector[N_grid] conc_peripheral;
  array[N] real y_rep = lognormal_rng(log(conc), sigma);
  vector[N] log_lik;
  {
    real Q_ = two ? Q[1] : 1;
    real Vp_ = two ? Vp[1] : 1;
    array[N_grid] vector[3] u = ode_rk45(pk_rhs, [dose, 0, 0]', 0, t_grid, ka, CL, V, Q_, Vp_, two);
    for (i in 1:N_grid) {
      amount_gut[i] = u[i][1];
      conc_central[i] = u[i][2] / V;
      conc_peripheral[i] = two ? u[i][3] / Vp_ : 0;
    }
  }
  for (i in 1:N) log_lik[i] = lognormal_lpdf(y[i] | log(conc[i]), sigma);
}
```
###### The DynamicHMC translation: `ode_rk45` becomes `pk_amounts` (above); `Q` and `Vp` exist only in the two-compartment model, named `Q.1` and `Vp.1` as Stan's one-element arrays. The `generated quantities` (`conc_central`, `conc_peripheral`, `y_rep`, `log_lik`) are computed from the draws below."""

# ╔═╡ 4c32f1c3-b093-4cc8-b02f-2db003553543
begin
	struct PKModel
		t::Vector{Float64}
		y::Vector{Float64}
		dose::Float64
		two::Int
	end
	pk_conc(m::PKModel, θ) = [pk_amounts(ti, m.dose, θ.ka, θ.CL, θ.V, m.two == 1 ? θ.Q[1] : 1.0,
		m.two == 1 ? θ.Vp[1] : 1.0, m.two).cent / θ.V for ti in m.t]
	loglik_terms(m::PKModel, θ) = logpdf.(LogNormal.(log.(pk_conc(m, θ)), θ.sigma), m.y)
	function (m::PKModel)(θ)
		lp = logpdf(LogNormal(log(10), 0.25), θ.CL) + logpdf(LogNormal(log(35), 0.25), θ.V) +
			logpdf(LogNormal(log(2.5), 1), θ.ka) + logpdf(Normal(0, 1), θ.sigma)
		if m.two == 1
			lp += logpdf(LogNormal(log(15), 0.5), θ.Q[1]) + logpdf(LogNormal(log(105), 0.5), θ.Vp[1])
		end
		lp + sum(loglik_terms(m, θ))
	end
	t_pk(two) = two == 1 ?
		as((CL = asℝ₊, V = asℝ₊, ka = asℝ₊, sigma = asℝ₊, Q = as(Vector, asℝ₊, 1), Vp = as(Vector, asℝ₊, 1))) :
		as((CL = asℝ₊, V = asℝ₊, ka = asℝ₊, sigma = asℝ₊))
end;

# ╔═╡ 49f8db05-2387-4a65-b7f5-86887181fa62
md"
Stan's `Sample(delta = 0.95)` is `DualAveraging(δ = 0.95)`. The generated quantities are computed for every draw (with a seeded rng for `y_rep`), and `conc` (Stan's transformed parameter) is added to the draws; the table replaces CmdStan.jl's `fit_summary` with `post_summary` and the bulk ESS and R̂ of `draws_summary`.
"

# ╔═╡ ca120302-ac51-43c8-8bdd-13fbbc21c9b5
begin
	ws_pk = default_warmup_stages(; stepsize_adaptation = DualAveraging(δ = 0.95))
	pk_fits = map([0, 1]) do two
		m = PKModel(pk_t, pk_y, 1200.0, two)
		r = dhmc_sample(m, t_pk(two); rng = Xoshiro(1), warmup_stages = ws_pk)
		post = posterior_df(r)
		rng = Xoshiro(2)
		Q = two == 1 ? post[!, "Q.1"] : ones(nrow(post))
		Vp = two == 1 ? post[!, "Vp.1"] : ones(nrow(post))
		amounts(ts) = [pk_amounts(ti, 1200.0, post.ka[d], post.CL[d], post.V[d], Q[d], Vp[d], two) for d in 1:nrow(post), ti in ts]
		A_grid, A_obs = amounts(t_grid), amounts(pk_t)
		conc = getfield.(A_obs, :cent) ./ post.V
		for i in eachindex(pk_t)
			post[!, "conc.$i"] = conc[:, i]
		end
		gq = (conc_central = getfield.(A_grid, :cent) ./ post.V,
			conc_peripheral = two == 1 ? getfield.(A_grid, :peri) ./ Vp : zeros(nrow(post), length(t_grid)),
			y_rep = [rand(rng, LogNormal(log(conc[d, i]), post.sigma[d])) for d in 1:nrow(post), i in eachindex(pk_t)],
			log_lik = pointwise_loglik(θ -> loglik_terms(m, θ), r))
		(r = r, post = post, gq = gq, divergent = divergences(r),
			data = (N = 12, t = pk_t, y = pk_y, dose = 1200.0, N_grid = length(t_grid), t_grid = t_grid, two = two))
	end
	vcat([let pars = two == 0 ? [:CL, :V, :ka, :sigma] : [:CL, :V, :ka, :sigma, :Q, :Vp]
		s = post_summary(f.post, pars)
		s.ESS_bulk = [ess_bulk(draws_matrix(f.r, n)) for n in s.name]
		s.R_hat = [rhat(draws_matrix(f.r, n)) for n in s.name]
		insertcols!(s, 1, :model => two == 0 ? "one compartment" : "two compartments")
		s[:, [:model, :name, :Mean, :StdDev, Symbol("5%"), Symbol("95%"), :ESS_bulk, :R_hat]]
	end for (two, f) in zip([0, 1], pk_fits)]...)
end

# ╔═╡ 35581d24-db98-40c0-ad65-47bb5f410e05
[f.divergent for f in pk_fits]

# ╔═╡ e33ba6e6-57a8-44b9-9fd1-2f5c1449e1e5
md"
(b) Expected concentrations with 90% intervals, and (c) the data with 90% posterior predictive intervals:
"

# ╔═╡ f50822b7-e83b-4d9c-a1f3-6259e1239f51
let
	f = Figure(; size = (1100, 750))
	band_line!(ax, M, color, label) = begin
		band!(ax, t_grid, [quantile(c, 0.05) for c in eachcol(M)], [quantile(c, 0.95) for c in eachcol(M)]; color = (color, 0.25))
		lines!(ax, t_grid, vec(median(M; dims = 1)); color, label)
	end
	for (j, (f_, title)) in enumerate(zip(pk_fits, ["One compartment", "Two compartments"]))
		g = f_.gq
		ax = Axis(f[1, j]; title = title, xlabel = "Hours", ylabel = "Concentration (mg/L)")
		band_line!(ax, g.conc_central, :blue, "central")
		j == 2 && band_line!(ax, g.conc_peripheral, :green, "peripheral")
		scatter!(ax, pk_t, pk_y; color = :black)
		axislegend(ax)
		ax = Axis(f[2, j]; xlabel = "Hours", ylabel = "Concentration (mg/L)", title = "Posterior predictive check, log scale", yscale = log10)
		yrep = g.y_rep
		rangebars!(ax, pk_t, [quantile(c, 0.05) for c in eachcol(yrep)], [quantile(c, 0.95) for c in eachcol(yrep)]; color = :steelblue, linewidth = 3)
		scatter!(ax, pk_t, pk_y; color = :black)
	end
	f
end

# ╔═╡ cf8d1780-919a-41c8-aa2a-b51a6b28fc7d
md"
In the one-compartment model the concentration can fall only along a single exponential after absorption, while the data fall quickly after the peak and then more slowly (4.6 at 6 hours, 2.2 at 8 hours); its larger ``\sigma`` (about 0.33 against 0.28) absorbs the misfit. The two-compartment model can follow both phases. Both models are converged (``\widehat{R} \approx 1``, bulk ESS above 1000, no divergences).

Exercise 9.7 (a): LOO comparison of the two models (twelve observations; check the Pareto k values):
"

# ╔═╡ cc718932-956d-4590-98cb-80dfd6bcf04a
let
	lp = [psisloo(f.gq.log_lik) for f in pk_fits]
	c = loo_compare(["one compartment" => lp[1][2], "two compartments" => lp[2][2]]; reference = "one compartment")
	c.max_pareto_k = [maximum(l[3]) for l in lp]
	c
end

# ╔═╡ 6a4f3429-f287-400a-8e7f-9912306eed97
md"
The two-compartment model is ahead by about 1.7 ± 1.7, probability about 0.84 of predicting better, with only 12 observations.

(b) The one-compartment model is the two-compartment model with a prior that puts ``Q`` at zero (or ``V_{\rm peri}`` at zero), so no drug enters the peripheral compartment. An intermediate model puts a prior on ``Q`` concentrated near zero but with a tail, letting the data decide how much of a second compartment is needed, a continuous model expansion as in Section 9.7.
"

# ╔═╡ 5a391cec-e12f-4376-a247-e5fdcb27c898
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl for the four school models and the two pharmacokinetic models, and the DynamicHMC posteriors side by side, including the transformed parameters `theta` and `conc` (`z`: difference of the means in Stan posterior sds). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 493d81b0-e97e-4d32-b8be-7c1b8dd91f0e
stan_schools_reg = "
data {
  int<lower=0> J, K;
  matrix[J, K] X;
  vector[J] y;
  vector<lower=0>[J] sigma;
  real beta_sd;            // 0 for a flat prior
}
parameters {
  real mu;
  vector[K] beta;
  real<lower=0> tau;
  vector[J] eta;
}
transformed parameters {
  vector[J] theta = mu + X * beta + tau * eta;
}
model {
  if (beta_sd > 0) beta ~ normal(0, beta_sd);
  eta ~ std_normal();
  y ~ normal(theta, sigma);
}
generated quantities {
  vector[J] log_lik;
  for (j in 1:J) log_lik[j] = normal_lpdf(y[j] | theta[j], sigma[j]);
}
";

# ╔═╡ afecd15b-4400-4f77-9709-23d5c605d666
stan_pk = "
functions {
  vector pk_rhs(real t, vector u, real ka, real CL, real V, real Q, real Vp, int two) {
    vector[3] du;
    du[1] = -ka * u[1];
    du[2] = ka * u[1] - CL / V * u[2];
    du[3] = 0;
    if (two) {
      du[2] += -Q / V * u[2] + Q / Vp * u[3];
      du[3] = Q / V * u[2] - Q / Vp * u[3];
    }
    return du;
  }
}
data {
  int<lower=0> N;
  array[N] real t;
  vector[N] y;
  real dose;
  int<lower=0> N_grid;
  array[N_grid] real t_grid;
  int<lower=0, upper=1> two;
}
parameters {
  real<lower=0> CL;
  real<lower=0> V;
  real<lower=0> ka;
  real<lower=0> sigma;
  array[two] real<lower=0> Q;
  array[two] real<lower=0> Vp;
}
transformed parameters {
  vector[N] conc;
  {
    real Q_ = two ? Q[1] : 1;
    real Vp_ = two ? Vp[1] : 1;
    array[N] vector[3] u = ode_rk45(pk_rhs, [dose, 0, 0]', 0, t, ka, CL, V, Q_, Vp_, two);
    for (i in 1:N) conc[i] = u[i][2] / V;
  }
}
model {
  CL ~ lognormal(log(10), 0.25);
  V ~ lognormal(log(35), 0.25);
  ka ~ lognormal(log(2.5), 1);
  sigma ~ normal(0, 1);
  Q ~ lognormal(log(15), 0.5);
  Vp ~ lognormal(log(105), 0.5);
  y ~ lognormal(log(conc), sigma);
}
generated quantities {
  vector[N_grid] conc_central;
  vector[N_grid] amount_gut;
  vector[N_grid] conc_peripheral;
  array[N] real y_rep = lognormal_rng(log(conc), sigma);
  vector[N] log_lik;
  {
    real Q_ = two ? Q[1] : 1;
    real Vp_ = two ? Vp[1] : 1;
    array[N_grid] vector[3] u = ode_rk45(pk_rhs, [dose, 0, 0]', 0, t_grid, ka, CL, V, Q_, Vp_, two);
    for (i in 1:N_grid) {
      amount_gut[i] = u[i][1];
      conc_central[i] = u[i][2] / V;
      conc_peripheral[i] = two ? u[i][3] / Vp_ : 0;
    }
  }
  for (i in 1:N) log_lik[i] = lognormal_lpdf(y[i] | log(conc[i]), sigma);
}
";

# ╔═╡ b6a96e9c-b6fe-4699-bcc3-b3561127bb02
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ c9fda5e5-edd3-4d75-851f-81e78f3f8432
if compare_stan
	using CmdStan
end

# ╔═╡ 8a805d91-af59-47cc-b0f5-78cadc9700f2
if compare_stan
	res_schools = [compare_with_stan("schools_reg " * replace(f.label, r"[(), ]+" => "_"), stan_schools_reg, f.data, f.post;
		method = Sample(; delta = 0.99, num_samples = 2000), seed = 1) for f in school_fits]
	res_pk = [compare_with_stan(two == 0 ? "pk one compartment" : "pk two compartments", stan_pk, f.data, f.post;
		method = Sample(; delta = 0.95), seed = 1) for (two, f) in zip([0, 1], pk_fits)]
	stan_comparison = vcat([r.comparison for r in vcat(res_schools, res_pk)]...; cols = :union)
end

# ╔═╡ 37b81de0-902f-4195-81bb-bdd5272191c0
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ 2b803d09-df4a-4a7a-8229-a8c0cd23ba52
if compare_stan
	stan_timing = DataFrame([r.timing for r in vcat(res_schools, res_pk)])
end

# ╔═╡ Cell order:
# ╠═161e5d5a-c9cf-458d-a440-d0499a542a0b
# ╠═7d17ccee-1961-496c-b2e3-655c3e5c98b1
# ╠═7c52bf53-4b2b-496f-8458-39aba606f5bc
# ╟─adc8dca8-92ce-4b5e-beb8-d819114bb553
# ╟─4e2a49ad-4c34-440c-91a1-db24b62fcdbb
# ╠═0cb80ffc-f6a7-442c-984f-785db0ab9d11
# ╟─38822acb-ae1b-4118-96ac-939423ffaf93
# ╠═675b668d-0abf-4846-a8b9-0d13805a0d99
# ╠═d1aeea02-71c3-4620-b23a-9013fcb4aa5c
# ╟─3e89923f-fb31-485f-ac2a-0fe0bd073180
# ╟─86e66f82-9fd2-4cbe-89e8-bd398f856448
# ╠═1eff2df9-d599-40ca-be5c-82b7278168c1
# ╟─cd2fdc21-479a-4f14-8284-22599f0cac23
# ╠═268bd7cc-81d5-4a3a-8dbe-3b482e837c13
# ╟─f4dbdb8e-561b-4f72-9353-6fd7176df462
# ╠═08ead35d-8111-453b-84ae-56c4f97aa40c
# ╟─b79e1417-a2b3-4f8f-9726-3ce00705e8fb
# ╠═91ff1150-b38d-4949-b73b-51d84bddfe5a
# ╟─9b1e56f1-bd91-4d45-9773-2e89c1b3c676
# ╟─3c9fe874-f841-4610-8fa0-a243ba022218
# ╟─bf1b4fa3-0901-41a8-94a5-84c8a009fb2b
# ╠═4171b378-75c4-4979-82aa-7719ec5cce72
# ╟─566a985e-85fd-47d5-b52a-b816edd7c723
# ╠═1f1d75e1-8b82-471a-9f89-d83541359de8
# ╟─26aac734-6051-4960-b7e9-0c8fc881cd0c
# ╠═4c32f1c3-b093-4cc8-b02f-2db003553543
# ╟─49f8db05-2387-4a65-b7f5-86887181fa62
# ╠═ca120302-ac51-43c8-8bdd-13fbbc21c9b5
# ╠═35581d24-db98-40c0-ad65-47bb5f410e05
# ╟─e33ba6e6-57a8-44b9-9fd1-2f5c1449e1e5
# ╠═f50822b7-e83b-4d9c-a1f3-6259e1239f51
# ╟─cf8d1780-919a-41c8-aa2a-b51a6b28fc7d
# ╠═cc718932-956d-4590-98cb-80dfd6bcf04a
# ╟─6a4f3429-f287-400a-8e7f-9912306eed97
# ╟─5a391cec-e12f-4376-a247-e5fdcb27c898
# ╠═493d81b0-e97e-4d32-b8be-7c1b8dd91f0e
# ╠═afecd15b-4400-4f77-9709-23d5c605d666
# ╠═b6a96e9c-b6fe-4699-bcc3-b3561127bb02
# ╠═c9fda5e5-edd3-4d75-851f-81e78f3f8432
# ╠═8a805d91-af59-47cc-b0f5-78cadc9700f2
# ╟─37b81de0-902f-4195-81bb-bdd5272191c0
# ╠═2b803d09-df4a-4a7a-8229-a8c0cd23ba52
