### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 24896a35-ea0a-5834-9f4b-9a1298f20a54
using Pkg

# ╔═╡ ee2dd745-2a72-5104-9878-4bceb331d619
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 19fc9839-f0db-5761-ac96-457dae941596
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ 6b827185-2540-5c40-beda-0080532a0f47
md" ## Chapter 17.2 - Prior specification for regression models, a sleep study: priors for linear multilevel models."

# ╔═╡ d0aa7a15-aadf-5573-b78a-cd3ce9a05c5a
md" ##### Set page layout for notebook."

# ╔═╡ a064c9bf-6b1b-57f3-a13c-99ab10a766d9
notebook_layout()

# ╔═╡ ae73e7c5-0993-5bae-a597-b5c485ebb0c9
md"""
Section 17.2 of the book: varying intercepts per person, then varying intercepts and slopes with an LKJ prior on their correlation (Figures 17.5-17.7).

The models are fitted with DynamicHMC.jl; the Stan program of the CmdStan notebook is shown with its translation and run at the end of the notebook, to compare the posteriors.
"""

# ╔═╡ 47c64a7a-c65a-5f1c-a1f5-17e2daba99a1
begin
	sleep = CSV.read(bw_datadir("sleepstudy", "sleepstudy.csv"), DataFrame)
	# days 0-1 were adaptation and training, day 2 the baseline: drop days 0-1, day 2 becomes day 0
	sleep = filter(:days => >=(2), sleep)
	sleep.days .-= 2
	subjects = unique(sleep.subj)
	sleep.j = indexin(sleep.subj, subjects)
	(N = nrow(sleep), people = length(subjects), days = extrema(sleep.days))
end

# ╔═╡ db6a66a0-3dbb-52f2-9087-9e3d33758b49
md"
All models of the chapter are fitted with one Stan program, which plays the role of the `brms` formulas of the book: a normal, lognormal or Student ``t`` data model (`family`), no varying effects, varying intercepts, or varying intercepts and slopes per person (`K`), and the prior parameters as data. As in `brms`, the predictor is centered, `Intercept` is the intercept at the mean number of days, and `b0` the intercept at day 0. The log prior density `lprior` and the pointwise log likelihood `log_lik` are saved for power-scaling sensitivity analysis and cross validation; `w` can leave observations out of the likelihood.
"

# ╔═╡ 5927e86e-e2e6-58c5-a24b-49069a7eca82
md"""###### The Stan program (`sleep`):
```stan
functions {
  // pointwise log likelihood: 1 normal, 2 lognormal, 3 Student t
  vector pointwise_ll(vector y, vector mu, real sigma, int family, real nu) {
    int N = rows(y);
    vector[N] ll;
    for (n in 1:N) {
      if (family == 1) ll[n] = normal_lpdf(y[n] | mu[n], sigma);
      else if (family == 2) ll[n] = lognormal_lpdf(y[n] | mu[n], sigma);
      else ll[n] = student_t_lpdf(y[n] | nu, mu[n], sigma);
    }
    return ll;
  }
}
data {
  int<lower=1> N;
  int<lower=1> J;
  array[N] int<lower=1, upper=J> subj;
  vector[N] x;                         // days of sleep deprivation
  vector[N] y;                         // reaction time (or its log)
  int<lower=1, upper=3> family;        // 1 normal, 2 lognormal, 3 Student t
  int<lower=0, upper=2> K;             // varying effects: none, intercept, intercept and slope
  real prior_int_mean;
  real<lower=0> prior_int_sd;
  real<lower=0> prior_b_sd;
  int<lower=0, upper=1> prior_b_t;     // 0: normal, 1: Student t with 7 degrees of freedom
  real<lower=0> prior_sigma_rate;
  vector<lower=0>[2] prior_sd_rate;
  int<lower=0, upper=1> prior_only;
  vector<lower=0, upper=1>[N] w;       // 0 leaves an observation out of the likelihood
}
transformed data {
  real xbar = mean(x);
  vector[N] xc = x - xbar;
}
parameters {
  real Intercept;                      // intercept at the mean of x
  real b;
  real<lower=0> sigma;
  array[family == 3 ? 1 : 0] real<lower=1> nu;
  vector<lower=0>[K] sd_subj;
  cholesky_factor_corr[K] L;
  matrix[K, J] z;
}
transformed parameters {
  matrix[J, K] r = (diag_pre_multiply(sd_subj, L) * z)';
  vector[N] mu = Intercept + b * xc;
  real lprior = normal_lpdf(Intercept | prior_int_mean, prior_int_sd)
                + (prior_b_t == 1 ? student_t_lpdf(b | 7, 0, prior_b_sd) : normal_lpdf(b | 0, prior_b_sd))
                + exponential_lpdf(sigma | prior_sigma_rate);
  if (K >= 1) {
    mu += r[subj, 1];
    lprior += exponential_lpdf(sd_subj | prior_sd_rate[1:K]);
  }
  if (K == 2) {
    mu += r[subj, 2] .* x;
    lprior += lkj_corr_cholesky_lpdf(L | 1);
  }
  if (family == 3) lprior += gamma_lpdf(nu[1] | 2, 0.1);
}
model {
  target += lprior;
  to_vector(z) ~ std_normal();
  if (!prior_only) target += dot_product(w, pointwise_ll(y, mu, sigma, family, family == 3 ? nu[1] : 1));
}
generated quantities {
  real b0 = Intercept - b * xbar;      // intercept at day 0
  real cor = K == 2 ? multiply_lower_tri_self_transpose(L)[1, 2] : 0;
  vector[N] log_lik = pointwise_ll(y, mu, sigma, family, family == 3 ? nu[1] : 1);
  vector[N] y_rep;
  for (n in 1:N) {
    if (family == 1) y_rep[n] = normal_rng(mu[n], sigma);
    else if (family == 2) {
      real ly = normal_rng(mu[n], sigma);
      y_rep[n] = ly < 700 ? exp(ly) : positive_infinity();
    } else y_rep[n] = student_t_rng(nu[1], mu[n], sigma);
  }
}
```
###### The DynamicHMC translation: one struct, `SleepModel`, holds the data of the Stan program; it is built from the same NamedTuple `sleep_data(...)` that is passed to Stan. `t_sleep(m)` builds the transformation for the model's `family` and `K`, as the sizes `family == 3 ? 1 : 0` and `K` of the Stan parameters do. `cholesky_factor_corr[2] L` becomes `U = CorrCholeskyFactor(2)`, its upper triangular transpose (``L = U^T``), so the correlation is `U[1, 2]`; for a ``2 \times 2`` matrix `lkj_corr_cholesky_lpdf(L | 1)` is the constant ``\log(1/2)``. The transformed parameters `r` and `mu` are `sleep_r` and `sleep_mu`, `lprior` is `sleep_lprior` and the function `pointwise_ll` is `loglik_terms`. Stan's `exponential(rate)` is `Exponential(1 / rate)`, `gamma(2, 0.1)` (shape, rate) is `Gamma(2, 10)` (shape, scale), and `student_t(7, 0, s)` is a `TDist(7)` scaled by `s`. The generated quantities (`b0`, `cor`, `log_lik`, `y_rep`) and `r` and `lprior` are computed from the draws by `sleep_post` in the next cell.
"""

# ╔═╡ a32c4614-78de-52d3-a7db-bee77641393a
begin
	struct SleepModel
		subj::Vector{Int}
		x::Vector{Float64}
		xc::Vector{Float64}                 # x - mean(x)
		y::Vector{Float64}
		w::Vector{Float64}
		J::Int
		family::Int                         # 1 normal, 2 lognormal, 3 Student t
		K::Int                              # varying effects: none, intercept, intercept and slope
		prior_int_mean::Float64
		prior_int_sd::Float64
		prior_b_sd::Float64
		prior_b_t::Int
		prior_sigma_rate::Float64
		prior_sd_rate::Vector{Float64}
		prior_only::Int
	end
	SleepModel(d::NamedTuple) = SleepModel(d.subj, d.x, d.x .- mean(d.x), d.y, d.w, d.J, d.family, d.K,
		d.prior_int_mean, d.prior_int_sd, d.prior_b_sd, d.prior_b_t, d.prior_sigma_rate, d.prior_sd_rate, d.prior_only)
	# transformed parameter r (J × K): the person effects, (diag(sd_subj) * L * z)'
	function sleep_r(m::SleepModel, θ)
		r1 = θ.sd_subj[1] .* θ.z[1, :]
		m.K == 1 && return reshape(r1, :, 1)
		U = θ.U
		r2 = θ.sd_subj[2] .* (U[1, 2] .* θ.z[1, :] .+ U[2, 2] .* θ.z[2, :])
		[r1 r2]
	end
	# transformed parameter mu
	function sleep_mu(m::SleepModel, θ)
		mu = θ.Intercept .+ θ.b .* m.xc
		m.K == 0 && return mu
		r = sleep_r(m, θ)
		mu = mu .+ r[m.subj, 1]
		m.K == 2 ? mu .+ r[m.subj, 2] .* m.x : mu
	end
	# transformed parameter lprior
	function sleep_lprior(m::SleepModel, θ)
		lp = logpdf(Normal(m.prior_int_mean, m.prior_int_sd), θ.Intercept) +
			(m.prior_b_t == 1 ? logpdf(TDist(7), θ.b / m.prior_b_sd) - log(m.prior_b_sd) : logpdf(Normal(0, m.prior_b_sd), θ.b)) +
			logpdf(Exponential(1 / m.prior_sigma_rate), θ.sigma)
		for k in 1:m.K
			lp += logpdf(Exponential(1 / m.prior_sd_rate[k]), θ.sd_subj[k])
		end
		m.K == 2 && (lp += log(1 / 2))      # lkj_corr_cholesky_lpdf(L | 1) for K = 2
		m.family == 3 && (lp += logpdf(Gamma(2, 10), θ.nu[1]))
		lp
	end
	# Stan's function pointwise_ll
	function loglik_terms(m::SleepModel, θ)
		mu, σ = sleep_mu(m, θ), θ.sigma
		if m.family == 1
			@. -log(σ) - 0.5 * log(2π) - (m.y - mu)^2 / (2 * σ^2)
		elseif m.family == 2
			@. -log(m.y) - log(σ) - 0.5 * log(2π) - (log(m.y) - mu)^2 / (2 * σ^2)
		else
			ν = θ.nu[1]
			c = logpdf(TDist(ν), 0.0) - log(σ)
			@. c - (ν + 1) / 2 * log1p(((m.y - mu) / σ)^2 / ν)
		end
	end
	function (m::SleepModel)(θ)
		lp = sleep_lprior(m, θ)
		m.K >= 1 && (lp -= dot(θ.z, θ.z) / 2)      # to_vector(z) ~ std_normal()
		m.prior_only == 1 ? lp : lp + dot(m.w, loglik_terms(m, θ))
	end
	function t_sleep(m::SleepModel)
		t = (Intercept = asℝ, b = asℝ, sigma = asℝ₊)
		m.family == 3 && (t = merge(t, (nu = as(Vector, as(Real, 1, ∞), 1),)))
		m.K >= 1 && (t = merge(t, (sd_subj = as(Vector, asℝ₊, m.K),)))
		m.K == 2 && (t = merge(t, (U = CorrCholeskyFactor(2),)))
		m.K >= 1 && (t = merge(t, (z = as(Array, m.K, m.J),)))
		as(t)
	end
end;

# ╔═╡ dee22676-e28c-51fe-8ea4-37d960bd4b25
begin
	# data for the Stan program; the defaults are the priors of the book's first model
	sleep_data(; y = Float64.(sleep.reaction), family = 1, K = 0, prior_int_mean = 250.0, prior_int_sd = 100.0, prior_b_sd = 20.0,
		prior_b_t = 0, prior_sigma_rate = 0.02, prior_sd_rate = [0.04, 0.04], prior_only = 0, w = ones(nrow(sleep))) =
		(N = nrow(sleep), J = length(subjects), subj = sleep.j, x = Float64.(sleep.days), y, family, K,
		 prior_int_mean, prior_int_sd, prior_b_sd, prior_b_t, prior_sigma_rate, prior_sd_rate, prior_only, w)
	# the draws with Stan's generated quantities b0, cor, log_lik and y_rep, and r and lprior
	function sleep_post(r, m::SleepModel; rng = Xoshiro(1))
		post = posterior_df(r)
		θs = [TransformVariables.transform(r.transformation, q) for ch in r.chains for q in eachcol(ch.posterior_matrix)]
		N = length(m.y)
		post.b0 = post.Intercept .- post.b .* mean(m.x)
		post.cor = m.K == 2 ? [θ.U[1, 2] for θ in θs] : zeros(nrow(post))
		if m.K >= 1
			R = [sleep_r(m, θ) for θ in θs]
			for k in 1:m.K, j in 1:m.J
				post[!, "r.$j.$k"] = [Rd[j, k] for Rd in R]
			end
		end
		post.lprior = [sleep_lprior(m, θ) for θ in θs]
		ll = permutedims(reduce(hcat, [loglik_terms(m, θ) for θ in θs]))
		yrep = map(θs) do θ
			mu = sleep_mu(m, θ)
			if m.family == 1
				mu .+ θ.sigma .* randn(rng, N)
			elseif m.family == 2
				ly = mu .+ θ.sigma .* randn(rng, N)
				[l < 700 ? exp(l) : Inf for l in ly]
			else
				mu .+ θ.sigma .* rand(rng, TDist(θ.nu[1]), N)
			end
		end
		yrep = permutedims(reduce(hcat, yrep))
		for n in 1:N
			post[!, "log_lik.$n"] = ll[:, n]
		end
		for n in 1:N
			post[!, "y_rep.$n"] = yrep[:, n]
		end
		post
	end
	# fit a model with DynamicHMC: the result r, the model m and the draws with the generated quantities
	function fit_sleep(; seed = 1234, kwargs...)
		m = SleepModel(sleep_data(; kwargs...))
		# ReverseDiff (compiled tape) is about three times faster for the multilevel models (42 parameters)
		r = dhmc_sample(m, t_sleep(m); rng = Xoshiro(seed), ad = m.K == 0 ? :ForwardDiff : :ReverseDiff)
		(; r, m, post = sleep_post(r, m; rng = Xoshiro(seed + 1)))
	end
	draws_of(post, name, n) = Matrix(post[:, ["$name.$i" for i in 1:n]])
	# posterior summary in the style of brms
	function brms_summary(fit, vars)
		post = fit.post
		DataFrame([(parameter = v, Estimate = mean(post[:, v]), Est_Error = std(post[:, v]),
			l_95 = quantile(post[:, v], 0.025), u_95 = quantile(post[:, v], 0.975)) for v in vars])
	end
end;

# ╔═╡ 8796d189-9f68-5093-a27c-6fb080c6a92a
# person-specific regression lines: posterior median and 95% interval of the expected reaction time
function person_lines(fit; lognormal = false, title = "")
	post = fit.post
	J = length(subjects)
	f = Figure(; size = (1100, 560))
	Label(f[0, 1:6], title; fontsize = 15)
	xs = 0:7
	for j in 1:J
		ax = Axis(f[(j - 1) ÷ 6 + 1, (j - 1) % 6 + 1]; title = string(subjects[j]), xticks = 0:2:7,
			ylabel = (j - 1) % 6 == 0 ? "Reaction time (ms)" : "")
		eta = [post.b0[s] + post[s, "r.$j.1"] + (post.b[s] + post[s, "r.$j.2"]) * x for s in 1:nrow(post), x in xs]
		Ey = lognormal ? exp.(eta .+ post.sigma .^ 2 ./ 2) : eta
		band!(ax, xs, [quantile(c, 0.025) for c in eachcol(Ey)], [quantile(c, 0.975) for c in eachcol(Ey)]; color = (:steelblue, 0.3))
		lines!(ax, xs, [median(c) for c in eachcol(Ey)]; color = :steelblue)
		dj = sleep[sleep.j .== j, :]
		scatter!(ax, dj.days, dj.reaction; color = :black, markersize = 5)
		ylims!(ax, 150, 500)
	end
	f
end;

# ╔═╡ 5df6ce85-503b-5ca6-825f-648a9a41cc3b
md"
### Varying intercepts
``\sigma`` gets an exponential(1/25) prior now that part of the variation is explained by the persons, and the standard deviation of the person intercepts the same prior.
"

# ╔═╡ 0848d307-934c-5509-93a8-fdbb2ecba382
begin
	fit3 = fit_sleep(; K = 1, prior_sigma_rate = 0.04, prior_sd_rate = [0.04, 0.04])
	brms_summary(fit3, ["sd_subj.1", "b0", "b", "sigma"])
end

# ╔═╡ b12a8c3b-27b8-54af-9042-18aff06f74b1
tree_summary(fit3.r)

# ╔═╡ 0d1e63a0-44c0-5041-8517-f5487b384edd
md"
The book: sd(Intercept) 43.56 (8.23), Intercept 267.56 (11.16), Days 11.41 (1.13), ``\sigma`` 30.46 (2.00).
"

# ╔═╡ eaba0cc7-5a8a-5961-9e20-d1459f2b07d0
md"
### Varying intercepts and slopes
The person-specific intercepts and slopes get a bivariate normal prior with standard deviations ``\tau_0 \sim \text{exponential}(1/25)``, ``\tau_1 \sim \text{exponential}(1/10)`` and an LKJ(1) prior on their correlation matrix. The marginal prior of one correlation under an LKJ(``\eta``) prior on a ``d \times d`` matrix is ``(\rho + 1)/2 \sim \text{beta}(\eta - 1 + d/2, \eta - 1 + d/2)``: uniform for ``d = 2``, but increasingly concentrated around 0 for larger matrices.

#### Figure 17.5: marginal prior of a correlation under LKJ(1).
"

# ╔═╡ f3bed28e-ca78-569c-bd99-8edca0242038
let
	x = -0.999:0.001:0.999
	f = Figure(; size = (600, 350))
	ax = Axis(f[1, 1]; xlabel = "ρ", ylabel = "Density")
	for d in (2, 5, 10)
		a = 1 + (d - 2) / 2
		lines!(ax, x, pdf.(Beta(a, a), (x .+ 1) ./ 2) ./ 2; label = "d = $d")
	end
	axislegend(ax; position = :lt)
	f
end

# ╔═╡ 0480e7a9-1453-561f-85c0-ebeca75c3342
begin
	fit4 = fit_sleep(; K = 2, prior_sigma_rate = 0.04, prior_sd_rate = [0.04, 0.1])
	brms_summary(fit4, ["sd_subj.1", "sd_subj.2", "cor", "b0", "b", "sigma"])
end

# ╔═╡ 0c141406-14bb-59c7-8513-e1f97833334f
tree_summary(fit4.r)

# ╔═╡ 9932e063-bcaa-5171-bf69-5c62f40583a4
md"
The book: sd(Intercept) 31.72 (7.34), sd(Days) 7.25 (1.82), cor 0.21 (95% interval -0.38 to 0.78), Intercept 267.54 (8.61), Days 11.26 (2.03), ``\sigma`` 25.93 (1.81).
"

# ╔═╡ b58a0269-6b3f-5308-8cd8-2313f10673e4
md" #### Figure 17.6: person-specific regression lines."

# ╔═╡ de5b09f7-af99-5ed0-bbab-d71a94b4a68b
person_lines(fit4; title = "Linear model with varying intercepts and slopes")

# ╔═╡ 73aa1b96-e803-5bd9-892d-6127b7359352
md" #### Figure 17.7: partial pooling of the person-specific coefficients."

# ╔═╡ 6c253572-7f05-5b9d-b8a2-dec55dddf440
let post = fit4.post
	J = length(subjects)
	# separate least squares fits per person (no pooling)
	sep = map(1:J) do j
		dj = sleep[sleep.j .== j, :]
		X = [ones(nrow(dj)) dj.days]
		X \ dj.reaction
	end
	pooled = [(mean(post.b0 .+ post[:, "r.$j.1"]), mean(post.b .+ post[:, "r.$j.2"])) for j in 1:J]
	f = Figure(; size = (650, 500))
	ax = Axis(f[1, 1]; xlabel = "Intercept estimate", ylabel = "Slope estimate", title = "Separate fits (open) and multilevel model (filled)")
	for j in 1:J
		lines!(ax, [sep[j][1], pooled[j][1]], [sep[j][2], pooled[j][2]]; color = :grey)
	end
	scatter!(ax, first.(sep), last.(sep); color = :white, strokecolor = :black, strokewidth = 1)
	scatter!(ax, first.(pooled), last.(pooled); color = :black)
	scatter!(ax, [mean(post.b0)], [mean(post.b)]; color = :red, marker = :cross, markersize = 15)
	f
end

# ╔═╡ a3816ebf-4368-59e2-9e37-f060f9440f29
md"
The multilevel model pulls the person-specific estimates toward the common intercept and slope (the red cross), the most for persons whose separate estimates are extreme.
"

# ╔═╡ 71c405a1-8cbe-59e0-8f90-d5b64bd6511f
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl for each model, and both posteriors side by side: the parameters, `b0`, `cor` and the person effects `r` (the standardized effects `z` and the Cholesky factor are compared through `r` and `cor`). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ d3c22f8b-f8b6-549c-9c3d-e951aef32779
stan_sleep = "
functions {
  // pointwise log likelihood: 1 normal, 2 lognormal, 3 Student t
  vector pointwise_ll(vector y, vector mu, real sigma, int family, real nu) {
    int N = rows(y);
    vector[N] ll;
    for (n in 1:N) {
      if (family == 1) ll[n] = normal_lpdf(y[n] | mu[n], sigma);
      else if (family == 2) ll[n] = lognormal_lpdf(y[n] | mu[n], sigma);
      else ll[n] = student_t_lpdf(y[n] | nu, mu[n], sigma);
    }
    return ll;
  }
}
data {
  int<lower=1> N;
  int<lower=1> J;
  array[N] int<lower=1, upper=J> subj;
  vector[N] x;                         // days of sleep deprivation
  vector[N] y;                         // reaction time (or its log)
  int<lower=1, upper=3> family;        // 1 normal, 2 lognormal, 3 Student t
  int<lower=0, upper=2> K;             // varying effects: none, intercept, intercept and slope
  real prior_int_mean;
  real<lower=0> prior_int_sd;
  real<lower=0> prior_b_sd;
  int<lower=0, upper=1> prior_b_t;     // 0: normal, 1: Student t with 7 degrees of freedom
  real<lower=0> prior_sigma_rate;
  vector<lower=0>[2] prior_sd_rate;
  int<lower=0, upper=1> prior_only;
  vector<lower=0, upper=1>[N] w;       // 0 leaves an observation out of the likelihood
}
transformed data {
  real xbar = mean(x);
  vector[N] xc = x - xbar;
}
parameters {
  real Intercept;                      // intercept at the mean of x
  real b;
  real<lower=0> sigma;
  array[family == 3 ? 1 : 0] real<lower=1> nu;
  vector<lower=0>[K] sd_subj;
  cholesky_factor_corr[K] L;
  matrix[K, J] z;
}
transformed parameters {
  matrix[J, K] r = (diag_pre_multiply(sd_subj, L) * z)';
  vector[N] mu = Intercept + b * xc;
  real lprior = normal_lpdf(Intercept | prior_int_mean, prior_int_sd)
                + (prior_b_t == 1 ? student_t_lpdf(b | 7, 0, prior_b_sd) : normal_lpdf(b | 0, prior_b_sd))
                + exponential_lpdf(sigma | prior_sigma_rate);
  if (K >= 1) {
    mu += r[subj, 1];
    lprior += exponential_lpdf(sd_subj | prior_sd_rate[1:K]);
  }
  if (K == 2) {
    mu += r[subj, 2] .* x;
    lprior += lkj_corr_cholesky_lpdf(L | 1);
  }
  if (family == 3) lprior += gamma_lpdf(nu[1] | 2, 0.1);
}
model {
  target += lprior;
  to_vector(z) ~ std_normal();
  if (!prior_only) target += dot_product(w, pointwise_ll(y, mu, sigma, family, family == 3 ? nu[1] : 1));
}
generated quantities {
  real b0 = Intercept - b * xbar;      // intercept at day 0
  real cor = K == 2 ? multiply_lower_tri_self_transpose(L)[1, 2] : 0;
  vector[N] log_lik = pointwise_ll(y, mu, sigma, family, family == 3 ? nu[1] : 1);
  vector[N] y_rep;
  for (n in 1:N) {
    if (family == 1) y_rep[n] = normal_rng(mu[n], sigma);
    else if (family == 2) {
      real ly = normal_rng(mu[n], sigma);
      y_rep[n] = ly < 700 ? exp(ly) : positive_infinity();
    } else y_rep[n] = student_t_rng(nu[1], mu[n], sigma);
  }
}
";

# ╔═╡ 64ad0b1e-a17d-5c6f-90a5-a2df8387d582
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ b2c8515f-0025-5e27-94f4-c71ad4bf2550
if compare_stan
	using CmdStan
end

# ╔═╡ f4c34484-b0f8-593d-a8d4-8bb6e4b59108
# the parameters to compare; cor is the constant 0 unless K = 2
stan_params(m) = m.K == 2 ? [:Intercept, :b, :sigma, :nu, :sd_subj, :b0, :cor, :r] : [:Intercept, :b, :sigma, :nu, :sd_subj, :b0, :r];

# ╔═╡ 22e7759d-5ced-5e2c-a039-7b123eb7d50e
if compare_stan
	res_fit3 = compare_with_stan("fit3", stan_sleep, sleep_data(; K = 1, prior_sigma_rate = 0.04, prior_sd_rate = [0.04, 0.04]), fit3.post; seed = 1234, params = stan_params(fit3.m))
	res_fit3.comparison
end

# ╔═╡ ff654cbe-2c4e-55c3-8fb3-94a502218a03
if compare_stan
	res_fit4 = compare_with_stan("fit4", stan_sleep, sleep_data(; K = 2, prior_sigma_rate = 0.04, prior_sd_rate = [0.04, 0.1]), fit4.post; seed = 1234, params = stan_params(fit4.m))
	res_fit4.comparison
end

# ╔═╡ 0e9407d8-fde1-5529-94c4-45876641d493
if compare_stan
	stan_comparison = vcat(res_fit3.comparison, res_fit4.comparison; cols = :union)
	(largest_abs_z = maximum(abs, stan_comparison.z),)
end

# ╔═╡ d3d06e4a-77ce-50fa-84fb-35d58d35a3f5
md"
###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another; the first run of a model includes Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`), and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable).
"

# ╔═╡ f8bec5c0-e0d9-519f-a9e6-6447681bfdaa
if compare_stan
	stan_timing = DataFrame([res_fit3.timing, res_fit4.timing])
end

# ╔═╡ Cell order:
# ╠═24896a35-ea0a-5834-9f4b-9a1298f20a54
# ╠═ee2dd745-2a72-5104-9878-4bceb331d619
# ╠═19fc9839-f0db-5761-ac96-457dae941596
# ╟─6b827185-2540-5c40-beda-0080532a0f47
# ╟─d0aa7a15-aadf-5573-b78a-cd3ce9a05c5a
# ╠═a064c9bf-6b1b-57f3-a13c-99ab10a766d9
# ╟─ae73e7c5-0993-5bae-a597-b5c485ebb0c9
# ╠═47c64a7a-c65a-5f1c-a1f5-17e2daba99a1
# ╟─db6a66a0-3dbb-52f2-9087-9e3d33758b49
# ╟─5927e86e-e2e6-58c5-a24b-49069a7eca82
# ╠═a32c4614-78de-52d3-a7db-bee77641393a
# ╠═dee22676-e28c-51fe-8ea4-37d960bd4b25
# ╠═8796d189-9f68-5093-a27c-6fb080c6a92a
# ╟─5df6ce85-503b-5ca6-825f-648a9a41cc3b
# ╠═0848d307-934c-5509-93a8-fdbb2ecba382
# ╠═b12a8c3b-27b8-54af-9042-18aff06f74b1
# ╟─0d1e63a0-44c0-5041-8517-f5487b384edd
# ╟─eaba0cc7-5a8a-5961-9e20-d1459f2b07d0
# ╠═f3bed28e-ca78-569c-bd99-8edca0242038
# ╠═0480e7a9-1453-561f-85c0-ebeca75c3342
# ╠═0c141406-14bb-59c7-8513-e1f97833334f
# ╟─9932e063-bcaa-5171-bf69-5c62f40583a4
# ╟─b58a0269-6b3f-5308-8cd8-2313f10673e4
# ╠═de5b09f7-af99-5ed0-bbab-d71a94b4a68b
# ╟─73aa1b96-e803-5bd9-892d-6127b7359352
# ╠═6c253572-7f05-5b9d-b8a2-dec55dddf440
# ╟─a3816ebf-4368-59e2-9e37-f060f9440f29
# ╟─71c405a1-8cbe-59e0-8f90-d5b64bd6511f
# ╠═d3c22f8b-f8b6-549c-9c3d-e951aef32779
# ╠═64ad0b1e-a17d-5c6f-90a5-a2df8387d582
# ╠═b2c8515f-0025-5e27-94f4-c71ad4bf2550
# ╠═f4c34484-b0f8-593d-a8d4-8bb6e4b59108
# ╠═22e7759d-5ced-5e2c-a039-7b123eb7d50e
# ╠═ff654cbe-2c4e-55c3-8fb3-94a502218a03
# ╠═0e9407d8-fde1-5529-94c4-45876641d493
# ╟─d3d06e4a-77ce-50fa-84fb-35d58d35a3f5
# ╠═f8bec5c0-e0d9-519f-a9e6-6447681bfdaa
