### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 374fea7a-215b-4767-8fc5-f9f2f084c75a
using Pkg

# ╔═╡ 18b93584-3067-40ef-b1b4-e6f388777777
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 412a1014-b00a-4f27-b7b9-278dd958e31c
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ c188f235-09ca-443e-8ed7-983a3b2bf6a7
md" ## Chapter 12.4 - Diagnosing and fixing problems with fitting: using modeling ideas to address computing problems."

# ╔═╡ 30cffb9d-6cad-4b5b-b97a-6cb3b2505ae2
md" ##### Set page layout for notebook."

# ╔═╡ b8f7da42-9cda-4ce0-ab7b-36c77abc6ca0
notebook_layout()

# ╔═╡ f818f500-1196-49a6-a10e-4e42b4ac6b55
md"""
Section 12.4 of the book: the sum of declining exponentials (model 12.2, Figure 12.14) fitted with and without prior information, and how adding data changes the geometry of the posterior (Figure 12.15), with the Lotka-Volterra model and Hudson Bay lynx and hare data of `misc/chapter_12/section_12_04` (`underdetermined.R`, `lotka-volterra.stan`). The Stan programs of the CmdStan notebook are translated to DynamicHMC.jl models; the Stan programs are run in the comparison section at the end.
"""

# ╔═╡ 85a71c80-f84b-408e-9151-2618131d7226
# Helper, candidate for the support package.
# Convergence summary of a DynamicHMC result for some variables: R-hat, bulk and tail ESS,
# and the numbers of divergent transitions and of transitions that hit the maximum tree
# depth (10, DynamicHMC's default as Stan's), as the CmdStan notebook's `diagnostics(fit, vars)`.
function diagnostics(r, vars)
	A = draws_array(r)
	ts = reduce(vcat, [c.tree_statistics for c in r.chains])
	ndiv = count(t -> DynamicHMC.is_divergent(t.termination), ts)
	nmax = count(t -> t.termination == DynamicHMC.REACHED_MAX_DEPTH, ts)
	DataFrame(map(vars) do v
		x = A[:, :, findfirst(==(v), r.names)]
		(variable = v, mean = mean(x), sd = std(vec(x)), q5 = quantile(vec(x), 0.05), q95 = quantile(vec(x), 0.95),
		 rhat = rhat(x), ess_bulk = ess_bulk(x), ess_tail = ess_tail(x),
		 divergent = ndiv, treedepth_hits = nmax)
	end)
end;

# ╔═╡ 97d4b038-ed69-4b06-98e0-2a74df2c7301
# Helper, candidate for the support package.
# Whether each draw (chains stacked, as in `posterior_df(r)`) ended with a divergence.
divergent_draws(r) = reduce(vcat, [[DynamicHMC.is_divergent(t.termination) for t in c.tree_statistics] for c in r.chains]);

# ╔═╡ c5382646-b98b-462d-ba5e-d2ff7233ffa1
# Helper, candidate for the support package.
# Stan's default initialization for DynamicHMC: each chain starts at a point drawn uniformly
# from (-radius, radius) on the unconstrained scale, redrawn (up to 100 times) while the log
# density is not finite there. `dhmc_sample` itself does not redraw: a starting point with
# zero density stops it with "Starting point has non-finite density".
# One chain is run from each starting point; a chain that stops with an error is left out
# of the result `r`, and its error message is kept in `failed` (chain => message).
function dhmc_sample_stan_inits(model, t; rng = Random.default_rng(), nchains = 4, radius = 2.0, kwargs...)
	ℓ = TransformedLogDensity(t, model)
	n = TransformVariables.dimension(t)
	draw() = radius .* (2 .* rand(rng, n) .- 1)
	runs = map(1:nchains) do c
		q = draw()
		for _ in 1:100
			isfinite(LogDensityProblems.logdensity(ℓ, q)) && break
			q = draw()
		end
		try
			dhmc_sample(model, t; nchains = 1, rng, init = TransformVariables.transform(t, q), kwargs...)
		catch e
			c => first(split(sprint(showerror, e), "\n"))
		end
	end
	ok = filter(x -> !(x isa Pair), runs)
	r = BayesianWorkflowDHMCPlutoSupport.DHMCResult(t, ok[1].names, reduce(vcat, [x.chains for x in ok]),
		reduce(vcat, [x.elapsed for x in ok]))
	(; r, failed = filter(x -> x isa Pair, runs))
end;

# ╔═╡ 254ebd05-beac-4169-96a8-03d10c0267c6
md" ### Adding prior information: the sum of declining exponentials."

# ╔═╡ 1af413de-8f87-4346-bc86-678baffe702a
md"
``y_i = (a_1 e^{-b_1 x_i} + a_2 e^{-b_2 x_i}) e^{\epsilon_i}``, ``\epsilon_i \sim \text{normal}(0, \sigma)``, with ``a``, ``\sigma`` positive and ``0 < b_1 < b_2``. 1000 points with ``x`` evenly spaced on (0, 10), ``a = (1.0, 0.8)``, ``\sigma = 0.2``.
"

# ╔═╡ 7881ce71-598d-4ebc-a356-8300cf0847f9
md"""###### The Stan program (`sum_exp`) has flat priors, or normal(0, `prior_scale`) priors on all parameters:
```stan
data {
  int<lower=0> N;
  vector[N] x;
  vector<lower=0>[N] y;
  int<lower=0, upper=1> use_prior;
  real<lower=0> prior_scale;
}
parameters {
  vector<lower=0>[2] a;
  positive_ordered[2] b;
  real<lower=0> sigma;
}
model {
  if (use_prior) {
    a ~ normal(0, prior_scale);
    b ~ normal(0, prior_scale);
    sigma ~ normal(0, prior_scale);
  }
  y ~ lognormal(log(a[1] * exp(-b[1] * x) + a[2] * exp(-b[2] * x)), sigma);
}
```
###### The DynamicHMC translation: Stan's `positive_ordered[2] b` is ``b_1 > 0`` and an increment ``d > 0`` with ``b_2 = b_1 + d``, both `asℝ₊`: this is Stan's own transform (``b_1 = e^{x_1}``, ``b_2 = b_1 + e^{x_2}``), and the map from ``(b_1, d)`` to ``(b_1, b_2)`` has Jacobian 1. `prior_scale = Inf` stands for `use_prior = 0`. `add_b!` adds `b.1` and `b.2` to the draws."""

# ╔═╡ e88f9313-f030-4f6f-aaa6-0dd41115b730
begin
	struct SumExp
		x::Vector{Float64}
		y::Vector{Float64}
		prior_scale::Float64        # Inf: flat priors
	end
	function (m::SumExp)(θ)
		(; a, b1, db, sigma) = θ
		b2 = b1 + db
		s = m.prior_scale
		lp = isfinite(s) ? sum(v -> logpdf(Normal(0, s), v), (a[1], a[2], b1, b2, sigma)) : 0.0
		lp + sum(logpdf.(LogNormal.(log.(a[1] .* exp.(-b1 .* m.x) .+ a[2] .* exp.(-b2 .* m.x)), sigma), m.y))
	end
	t_sum_exp = as((a = as(Vector, asℝ₊, 2), b1 = asℝ₊, db = asℝ₊, sigma = asℝ₊))
	add_b!(post) = (post[!, "b.1"] = post.b1; post[!, "b.2"] = post.b1 .+ post.db; post)
end;

# ╔═╡ 2d884cda-61c0-4669-9ddd-a9f8fe22b71e
begin
	function sum_exp_data(b; a = [1.0, 0.8], σ = 0.2, N = 1000, xmax = 10, seed = 129)
		rng = Xoshiro(seed)
		x = collect(range(0, xmax; length = N))
		y = (a[1] .* exp.(-b[1] .* x) .+ a[2] .* exp.(-b[2] .* x)) .* exp.(σ .* randn(rng, N))
		(N = N, x = x, y = y)
	end
	d_far = sum_exp_data([0.1, 2.0])
	d_near = sum_exp_data([0.1, 0.2])
	vars_se = ["a.1", "a.2", "b.1", "b.2", "sigma"]
	# draws_array has b1 and db; the diagnostics of b.1 and b.2 are computed from the draws
	function diagnostics_se(r)
		p = add_b!(posterior_df(r))
		d = diagnostics(r, ["a.1", "a.2", "b1", "sigma"])
		nd = size(first(r.chains).posterior_matrix, 2)
		b2 = reshape(p[!, "b.2"], nd, :)
		row_b2 = (variable = "b.2", mean = mean(b2), sd = std(vec(b2)), q5 = quantile(vec(b2), 0.05), q95 = quantile(vec(b2), 0.95),
			rhat = rhat(b2), ess_bulk = ess_bulk(b2), ess_tail = ess_tail(b2), divergent = d.divergent[1], treedepth_hits = d.treedepth_hits[1])
		d.variable[3] = "b.1"
		vcat(d[1:3, :], DataFrame([row_b2]), d[4:4, :])
	end
	r_far = dhmc_sample(SumExp(d_far.x, d_far.y, Inf), t_sum_exp; rng = Xoshiro(10))
	post_far = add_b!(posterior_df(r_far))
	diagnostics_se(r_far)
end

# ╔═╡ d2eedb52-78a5-4a1a-a1d7-4e33458bbe76
md" With ``(b_1, b_2) = (0.1, 0.2)`` and flat priors:"

# ╔═╡ 8858ccbe-5217-497d-b761-04725cc4b6f3
begin
	r_near_flat = dhmc_sample(SumExp(d_near.x, d_near.y, Inf), t_sum_exp; rng = Xoshiro(10))
	post_near_flat = add_b!(posterior_df(r_near_flat))
	diagnostics_se(r_near_flat)
end

# ╔═╡ 2a5f3c31-14fc-4d31-baf1-8190ed9159fc
md"
As in Stan, the fit fails: ``b_2`` drifts to infinity (here to about ``10^{307}``, near the largest floating-point number), 3943 of the 4000 transitions end with a divergence (Stan, in the comparison section: 3518), and ``\hat{R}`` is 1.2-1.4 for the other parameters. With ``b_2 \to \infty`` the second component vanishes and the first one, ``1.76 e^{-0.131 x}``, takes over: practically the curve ``1.8 e^{-0.135 x}`` of Figure 12.14b.
"

# ╔═╡ 4ba4f3e0-af9f-4cfe-a742-05ec0562813a
md" And with normal(0, 1) priors on all parameters, which regularize the fit: ``b_2`` stays finite and the diagnostics are much better, though divergent transitions remain where the two components trade places (``a_2 \to 0``): 75 here and 34 transitions at the maximum tree depth, 31 divergent transitions in Stan's run (the book reports a stable fit)."

# ╔═╡ a55621a1-2c14-4cf6-809d-e23e170bb4b4
begin
	r_near_prior = dhmc_sample(SumExp(d_near.x, d_near.y, 1.0), t_sum_exp; rng = Xoshiro(10))
	post_near_prior = add_b!(posterior_df(r_near_prior))
	diagnostics_se(r_near_prior)
end

# ╔═╡ d6f581f6-d780-4366-b35f-8374322f1c68
md" #### Figure 12.14: the simulated data and true curves; on the right also ``y = 1.8 e^{-0.135 x}``."

# ╔═╡ 45db56a7-ad8a-42bc-be68-b14c11676156
let
	f = Figure(; size = (1000, 380))
	for (j, (d, b, title)) in enumerate([(d_far, [0.1, 2.0], "y = (a₁e^(-0.1x) + a₂e^(-2x)) × error"), (d_near, [0.1, 0.2], "y = (a₁e^(-0.1x) + a₂e^(-0.2x)) × error")])
		ax = Axis(f[1, j]; title, xlabel = "x", ylabel = "y")
		scatter!(ax, d.x, d.y; markersize = 3, color = (:black, 0.4))
		lines!(ax, d.x, exp.(-b[1] .* d.x) .+ 0.8 .* exp.(-b[2] .* d.x); color = :red, linewidth = 2)
		j == 2 && lines!(ax, d.x, 1.8 .* exp.(-0.135 .* d.x); color = :blue, linestyle = :dot, linewidth = 2)
	end
	f
end

# ╔═╡ 9c1d5aab-69fe-4fa3-a3b8-82135544f50d
md" ### Adding data."

# ╔═╡ fe8d11b7-734b-4e58-be5d-45549b193d84
md"
#### Figure 12.15a: the likelihood of ``\mu`` and ``\log \sigma`` for ``N = 1, 2, 8`` observations of a unit normal (the observations of `underdetermined.R`).
"

# ╔═╡ fbd39602-bb9b-43a7-a7ee-394ca2f6696e
let
	y = [-0.6906332, 1.2873201, -1.6422984, 2.0089285, 0.1347772, -0.8905993, -1.5295488, -0.8171846]
	mus = range(-3, 3; length = 200); ls = range(-2, 2; length = 200)
	f = Figure(; size = (1100, 330))
	for (j, n) in enumerate([1, 2, 8])
		ll = [sum(logpdf.(Normal(m, exp(l)), y[1:n])) for m in mus, l in ls]
		ax = Axis(f[1, j]; title = "N = $n", xlabel = "mu", ylabel = j == 1 ? "log(sigma)" : "")
		contour!(ax, mus, ls, exp.(ll .- maximum(ll)); levels = 0.05:0.1:0.95)
	end
	f
end

# ╔═╡ 6eafb98a-f249-43e6-9aca-d8f389f31ce5
md"
For ``N = 1`` the likelihood is unbounded as ``\sigma \to 0``; for ``N = 2`` it is still funnel-like; with 8 observations the funnel is mostly gone. (`underdetermined.R` has a typo that merges four of the eight values into one sum; here they are kept separate.)
"

# ╔═╡ 5a60e1ea-087d-4673-97b5-5c7ba3a8689e
md" #### The Lotka-Volterra model with the first 5, 8 and all 20 years of lynx and hare data after 1900."

# ╔═╡ 183b51d1-7e46-43c9-8917-3dcd0933cdf4
lynx_hare = CSV.read(bw_datadir("lynx_hare", "lynx_hare.csv"), DataFrame)

# ╔═╡ 117a7aa2-20ea-4be1-bffa-ee02c584553a
md"""###### The Stan program (`lotka-volterra.stan`), which solves the ODE with Stan's `ode_rk45_tol`:
```stan
functions {
  vector dz_dt(real t, vector z, real alpha, real beta, real gamma, real delta) {
    real u = z[1];
    real v = z[2];
    real du_dt = (alpha - beta * v) * u;
    real dv_dt = (-gamma + delta * u) * v;
    return to_vector({ du_dt, dv_dt });
  }
}
data {
  int<lower=0> N;
  array[N] real ts;
  array[2] real y_init;
  array[N, 2] real<lower=0> y;
}
parameters {
  array[4] real<lower=0> theta;
  array[2] real<lower=0> z_init;
  array[2] real<lower=0> sigma;
}
transformed parameters {
  array[N] vector[2] z = ode_rk45_tol(dz_dt, to_vector(z_init), 0, ts, 1e-5, 1e-3, 500,
                                      theta[1], theta[2], theta[3], theta[4]);
}
model {
  theta[{1, 3}] ~ normal(1, 0.5);
  theta[{2, 4}] ~ normal(0.05, 0.05);
  sigma ~ lognormal(-1, 1);
  z_init ~ lognormal(log(10), 1);
  for (k in 1:2) {
    y_init[k] ~ lognormal(log(z_init[k]), sigma[k]);
    for (n in 1:N)
      y[n, k] ~ lognormal(log(z[n][k]), sigma[k]);
  }
}
```
###### The DynamicHMC translation. The project has no ODE solver package, so the ODE is solved with the classical fixed-step Runge-Kutta method (RK4) written out below, with 20 steps per year: for these smooth population cycles its error is far below the tolerances of Stan's `ode_rk45_tol` (relative ``10^{-5}``, absolute ``10^{-3}``), and ForwardDiff differentiates through it directly. Where Stan's solver fails (more than 500 steps), Stan rejects the proposal; here a solution that is not positive and finite gives log density ``-\infty``."""

# ╔═╡ 514f8bef-bacc-4134-acd4-684c21ae5ff5
begin
	# Lotka-Volterra: z = (u, v) = (hares, lynxes)
	lv_rhs(z, θ) = ((θ[1] - θ[2] * z[2]) * z[1], (-θ[3] + θ[4] * z[1]) * z[2])
	# The solution at t = 1, …, N from z(0) = z0, by RK4 with `steps` steps per unit of time
	function lv_solve(θ, z0, N; steps = 20)
		h = 1 / steps
		z = (z0[1], z0[2])
		out = Matrix{eltype(z[1] * θ[1])}(undef, N, 2)
		for n in 1:N
			for _ in 1:steps
				k1 = lv_rhs(z, θ)
				k2 = lv_rhs(z .+ (h / 2) .* k1, θ)
				k3 = lv_rhs(z .+ (h / 2) .* k2, θ)
				k4 = lv_rhs(z .+ h .* k3, θ)
				z = z .+ (h / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
			end
			out[n, 1], out[n, 2] = z
		end
		out
	end
	struct LotkaVolterra
		y_init::Vector{Float64}
		y::Matrix{Float64}      # N × 2: hares, lynxes
	end
	function (m::LotkaVolterra)(p)
		(; theta, z_init, sigma) = p
		z = lv_solve(theta, z_init, size(m.y, 1))
		all(v -> isfinite(v) && v > 0, z) || return -Inf
		lp = logpdf(Normal(1, 0.5), theta[1]) + logpdf(Normal(1, 0.5), theta[3]) +
			logpdf(Normal(0.05, 0.05), theta[2]) + logpdf(Normal(0.05, 0.05), theta[4]) +
			sum(logpdf.(LogNormal(-1, 1), sigma)) + sum(logpdf.(LogNormal(log(10), 1), z_init))
		for k in 1:2
			lp += logpdf(LogNormal(log(z_init[k]), sigma[k]), m.y_init[k]) +
				sum(logpdf.(LogNormal.(log.(z[:, k]), sigma[k]), m.y[:, k]))
		end
		lp
	end
	t_lotka_volterra = as((theta = as(Vector, asℝ₊, 4), z_init = as(Vector, asℝ₊, 2), sigma = as(Vector, asℝ₊, 2)))
end;

# ╔═╡ 8c7de614-c278-45d4-8587-659eff3f8dd0
md"
The CmdStan notebook starts Stan with `init = 0.1`: initial values drawn from (-0.1, 0.1) on the unconstrained scale, so all parameters start near 1. The DynamicHMC chains start the same way (`dhmc_sample_stan_inits` with `radius = 0.1`).
"

# ╔═╡ d9a2a8ef-3e24-4bca-96b6-8e36bbc410a3
begin
	lv_data(N) = (N = N, ts = collect(1.0:N), y_init = [lynx_hare.Hare[1], lynx_hare.Lynx[1]],
		y = hcat(lynx_hare.Hare[2:N + 1], lynx_hare.Lynx[2:N + 1]))
	runs_lv = Dict(N => dhmc_sample_stan_inits(LotkaVolterra(lv_data(N).y_init, lv_data(N).y), t_lotka_volterra;
		rng = Xoshiro(11), radius = 0.1) for N in [5, 8, 20])
	r_lv = Dict(N => runs_lv[N].r for N in [5, 8, 20])
	post_lv = Dict(N => posterior_df(r_lv[N]) for N in [5, 8, 20])
	vcat([insertcols!(diagnostics(r_lv[N], ["theta.1", "sigma.1"]), 1, :years => N + 1) for N in [5, 8, 20]]...)
end

# ╔═╡ a398dd7b-3a7e-45c4-a40f-a9045a7fdb40
md" #### Figure 12.15b: ``\log \theta_1`` and ``\log \sigma_1`` with 6, 9 and 21 data points, divergent transitions in red."

# ╔═╡ 451822fa-9517-42bf-b0b8-c89046dc7d6e
let
	f = Figure(; size = (1100, 360))
	for (j, N) in enumerate([5, 8, 20])
		p = post_lv[N]
		div = divergent_draws(r_lv[N])
		ok = .!div
		ax = Axis(f[1, j]; title = "N = $(N + 1)", xlabel = "log(theta[1])", ylabel = j == 1 ? "log(sigma[1])" : "")
		scatter!(ax, log.(p[ok, "theta.1"]), log.(p[ok, "sigma.1"]); markersize = 3, color = (:steelblue, 0.4))
		scatter!(ax, log.(p[div, "theta.1"]), log.(p[div, "sigma.1"]); markersize = 7, color = :red, marker = :diamond)
	end
	f
end

# ╔═╡ 33a3745d-778d-48ed-bf1b-48ac3c26ba78
md"
With few data points the posterior has a funnel between the prey growth rate and the measurement scale, which the sampler cannot fully explore; with all data it is well behaved. DynamicHMC shows the same as Stan: with 6 data points 690 divergent transitions (Stan, in the comparison section: 391) and ``\hat{R}`` 1.36 for ``\sigma_1``, with 9 data points 1 divergent transition (Stan: none), with 21 none.
"

# ╔═╡ 2d1765a7-a5cc-4062-ba4f-e657ac8e90e0
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl with the data and seeds of the CmdStan notebook, and the DynamicHMC posteriors side by side (`z`: difference of the means in Stan posterior sds). Set `BWP_STAN=true` (and have a CmdStan installation) to run it.

Where ``|z| < 0.1`` is not meaningful: `sum_exp_near_flat` (flat priors, ``b = (0.1, 0.2)``) fails in both samplers; ``b_2`` drifts to infinity (its mean and sd are infinite, `z` is NaN) and the other parameters have not mixed (``\hat{R}`` up to 1.4), so their ``|z|`` up to 0.38 compares two failed runs. `sum_exp_near_prior` has divergent transitions in both runs (75 and 31) and a bulk ESS of about 300 for ``a`` and ``b_1``, which trade off where the two components exchange roles; its ``|z|`` up to 0.14 (``a_1``, ``a_2``) is about twice the Monte Carlo error expected from two runs with that ESS. `lotka_volterra_5`, with 6 data points, is the funnel of Figure 12.15b, with hundreds of divergent transitions in both runs and ``\hat{R}`` 1.36 for `sigma.1` here: ``|z|`` up to 0.26. With 9 and 21 data points, and for `sum_exp_far`, the two agree within ``|z| < 0.1``."

# ╔═╡ b8ae746d-eb5e-43af-87da-4b6276313099
stan_sum_exp = "
data {
  int<lower=0> N;
  vector[N] x;
  vector<lower=0>[N] y;
  int<lower=0, upper=1> use_prior;
  real<lower=0> prior_scale;
}
parameters {
  vector<lower=0>[2] a;
  positive_ordered[2] b;
  real<lower=0> sigma;
}
model {
  if (use_prior) {
    a ~ normal(0, prior_scale);
    b ~ normal(0, prior_scale);
    sigma ~ normal(0, prior_scale);
  }
  y ~ lognormal(log(a[1] * exp(-b[1] * x) + a[2] * exp(-b[2] * x)), sigma);
}
";

# ╔═╡ 88601f77-11a1-4ccd-aa55-edb1a7f8a05d
stan_lotka_volterra = "
functions {
  vector dz_dt(real t, vector z, real alpha, real beta, real gamma, real delta) {
    real u = z[1];
    real v = z[2];
    real du_dt = (alpha - beta * v) * u;
    real dv_dt = (-gamma + delta * u) * v;
    return to_vector({ du_dt, dv_dt });
  }
}
data {
  int<lower=0> N;
  array[N] real ts;
  array[2] real y_init;
  array[N, 2] real<lower=0> y;
}
parameters {
  array[4] real<lower=0> theta;
  array[2] real<lower=0> z_init;
  array[2] real<lower=0> sigma;
}
transformed parameters {
  array[N] vector[2] z = ode_rk45_tol(dz_dt, to_vector(z_init), 0, ts, 1e-5, 1e-3, 500,
                                      theta[1], theta[2], theta[3], theta[4]);
}
model {
  theta[{1, 3}] ~ normal(1, 0.5);
  theta[{2, 4}] ~ normal(0.05, 0.05);
  sigma ~ lognormal(-1, 1);
  z_init ~ lognormal(log(10), 1);
  for (k in 1:2) {
    y_init[k] ~ lognormal(log(z_init[k]), sigma[k]);
    for (n in 1:N)
      y[n, k] ~ lognormal(log(z[n][k]), sigma[k]);
  }
}
";

# ╔═╡ aa28d6ca-8bf9-4e05-84b9-7d89f4b9d68b
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ c78710f6-e355-464e-abf0-9364a59bc14a
if compare_stan
	using CmdStan
end

# ╔═╡ 7c4ecd63-d1a4-44e7-be62-73279d190451
if compare_stan
	res_far = compare_with_stan("sum_exp_far", stan_sum_exp, merge(d_far, (use_prior = 0, prior_scale = 1.0)), post_far; seed = 10, params = vars_se)
	res_far.comparison
end

# ╔═╡ e35a15e3-168a-4af4-a1a2-19fe49a6ac74
if compare_stan
	res_near_flat = compare_with_stan("sum_exp_near_flat", stan_sum_exp, merge(d_near, (use_prior = 0, prior_scale = 1.0)), post_near_flat; seed = 10, params = vars_se)
	res_near_flat.comparison
end

# ╔═╡ 776ab212-4240-4539-a4e2-b57c0c4959da
if compare_stan
	res_near_prior = compare_with_stan("sum_exp_near_prior", stan_sum_exp, merge(d_near, (use_prior = 1, prior_scale = 1.0)), post_near_prior; seed = 10, params = vars_se)
	res_near_prior.comparison
end

# ╔═╡ ddc8992a-1d7d-4ae7-82b3-789d2502d048
if compare_stan
	res_lv = Dict(N => compare_with_stan("lotka_volterra_$N", stan_lotka_volterra, lv_data(N), post_lv[N];
		seed = 11, init = 0.1, params = ["theta", "z_init", "sigma"]) for N in [5, 8, 20])
	vcat([res_lv[N].comparison for N in [5, 8, 20]]...)
end

# ╔═╡ 08f4f02b-070c-4a53-be14-8297f470a7c2
if compare_stan
	stan_comparison = vcat(res_far.comparison, res_near_flat.comparison, res_near_prior.comparison,
		[res_lv[N].comparison for N in [5, 8, 20]]...; cols = :union)
end

# ╔═╡ 0dcc1845-6c35-46be-ad7d-e99016d3e0ff
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ 6b19bf0c-20a2-4a4a-b171-de67f728b21f
if compare_stan
	stan_timing = DataFrame(vcat([res_far.timing, res_near_flat.timing, res_near_prior.timing], [res_lv[N].timing for N in [5, 8, 20]]))
end

# ╔═╡ Cell order:
# ╠═374fea7a-215b-4767-8fc5-f9f2f084c75a
# ╠═18b93584-3067-40ef-b1b4-e6f388777777
# ╠═412a1014-b00a-4f27-b7b9-278dd958e31c
# ╟─c188f235-09ca-443e-8ed7-983a3b2bf6a7
# ╟─30cffb9d-6cad-4b5b-b97a-6cb3b2505ae2
# ╠═b8f7da42-9cda-4ce0-ab7b-36c77abc6ca0
# ╟─f818f500-1196-49a6-a10e-4e42b4ac6b55
# ╠═85a71c80-f84b-408e-9151-2618131d7226
# ╠═97d4b038-ed69-4b06-98e0-2a74df2c7301
# ╠═c5382646-b98b-462d-ba5e-d2ff7233ffa1
# ╟─254ebd05-beac-4169-96a8-03d10c0267c6
# ╟─1af413de-8f87-4346-bc86-678baffe702a
# ╟─7881ce71-598d-4ebc-a356-8300cf0847f9
# ╠═e88f9313-f030-4f6f-aaa6-0dd41115b730
# ╠═2d884cda-61c0-4669-9ddd-a9f8fe22b71e
# ╟─d2eedb52-78a5-4a1a-a1d7-4e33458bbe76
# ╠═8858ccbe-5217-497d-b761-04725cc4b6f3
# ╟─2a5f3c31-14fc-4d31-baf1-8190ed9159fc
# ╟─4ba4f3e0-af9f-4cfe-a742-05ec0562813a
# ╠═a55621a1-2c14-4cf6-809d-e23e170bb4b4
# ╟─d6f581f6-d780-4366-b35f-8374322f1c68
# ╠═45db56a7-ad8a-42bc-be68-b14c11676156
# ╟─9c1d5aab-69fe-4fa3-a3b8-82135544f50d
# ╟─fe8d11b7-734b-4e58-be5d-45549b193d84
# ╠═fbd39602-bb9b-43a7-a7ee-394ca2f6696e
# ╟─6eafb98a-f249-43e6-9aca-d8f389f31ce5
# ╟─5a60e1ea-087d-4673-97b5-5c7ba3a8689e
# ╠═183b51d1-7e46-43c9-8917-3dcd0933cdf4
# ╟─117a7aa2-20ea-4be1-bffa-ee02c584553a
# ╠═514f8bef-bacc-4134-acd4-684c21ae5ff5
# ╟─8c7de614-c278-45d4-8587-659eff3f8dd0
# ╠═d9a2a8ef-3e24-4bca-96b6-8e36bbc410a3
# ╟─a398dd7b-3a7e-45c4-a40f-a9045a7fdb40
# ╠═451822fa-9517-42bf-b0b8-c89046dc7d6e
# ╟─33a3745d-778d-48ed-bf1b-48ac3c26ba78
# ╟─2d1765a7-a5cc-4062-ba4f-e657ac8e90e0
# ╠═b8ae746d-eb5e-43af-87da-4b6276313099
# ╠═88601f77-11a1-4ccd-aa55-edb1a7f8a05d
# ╠═aa28d6ca-8bf9-4e05-84b9-7d89f4b9d68b
# ╠═c78710f6-e355-464e-abf0-9364a59bc14a
# ╠═7c4ecd63-d1a4-44e7-be62-73279d190451
# ╠═e35a15e3-168a-4af4-a1a2-19fe49a6ac74
# ╠═776ab212-4240-4539-a4e2-b57c0c4959da
# ╠═ddc8992a-1d7d-4ae7-82b3-789d2502d048
# ╠═08f4f02b-070c-4a53-be14-8297f470a7c2
# ╟─0dcc1845-6c35-46be-ad7d-e99016d3e0ff
# ╠═6b19bf0c-20a2-4a4a-b171-de67f728b21f
