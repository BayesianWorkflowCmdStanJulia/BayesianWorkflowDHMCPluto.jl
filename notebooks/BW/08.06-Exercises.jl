### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 4b0a8fa1-98e5-48ad-8e80-d7870ba8c126
using Pkg

# ╔═╡ 230a684d-b6ff-4028-b886-0c4ceee6024e
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ c8305fcc-2c72-4d7d-86f1-3e7efe49cc2a
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ dd9dfe60-bb5b-47a1-985b-fc3aecb3d441
md" ## Chapter 8.6 - Visualizing and checking fitted models: exercises."

# ╔═╡ 8d1a0658-0f4c-4143-95f2-a7a2f5e92852
md" ##### Set page layout for notebook."

# ╔═╡ 3e4e96b6-f928-4935-9e25-990d9790d841
notebook_layout()

# ╔═╡ 453ee420-aa81-4574-b189-6002d0166a81
md"""
Worked versions of exercises 8.1-8.6. These are not in the book's code. Exercise 8.6 uses the NBA data from the book's `exercises/chapter_08`.

The Stan programs of the CmdStan notebook are shown as Stan code, each followed by its DynamicHMC.jl translation; their `transformed parameters` and `generated quantities` are computed in Julia from the draws. The Stan programs themselves run in the comparison section at the end of the notebook (set `BWP_STAN=true`).
"""

# ╔═╡ 62b8838e-0e06-4688-a63b-1f5dbd57bf5d
# Helper, candidate for the support package: mean, sd and 5%, 50%, 95% quantiles of
# the draws of the parameters `pars` (`:b` selects `b.1`, `b.2`, …), the columns of
# CmdStan's summary that the CmdStan notebooks show with `fit_summary`.
function post_summary(post::DataFrame, pars)
	cols = filter(n -> any(p -> n == string(p) || startswith(n, string(p) * "."), pars), names(post))
	DataFrame(:name => cols,
		:Mean => [mean(post[!, c]) for c in cols], :StdDev => [std(post[!, c]) for c in cols],
		Symbol("5%") => [quantile(post[!, c], 0.05) for c in cols],
		Symbol("50%") => [quantile(post[!, c], 0.5) for c in cols],
		Symbol("95%") => [quantile(post[!, c], 0.95) for c in cols])
end;

# ╔═╡ e96e1e55-8e1a-444b-9ffc-534d2fb74bb0
md" ### Exercise 8.1: logistic regression with normal(0, 10) priors."

# ╔═╡ 9afcd38f-790c-41fc-a9ee-49658c58d8f5
md"""
```stan
data {
  int<lower=0> N, K;
  matrix[N, K] X;
  array[N] int<lower=0, upper=1> y;
}
parameters {
  real alpha;
  vector[K] beta;
}
model {
  alpha ~ normal(0, 10);
  beta ~ normal(0, 10);
  y ~ bernoulli_logit(alpha + X * beta);
}
```
"""

# ╔═╡ b985d8f9-a4b4-465a-9c02-852f8c440bfa
begin
	struct LogisticNormal10
		X::Matrix{Float64}
		y::Vector{Int}
	end
	function (m::LogisticNormal10)(θ)
		(; alpha, beta) = θ
		logpdf(Normal(0, 10), alpha) + sum(b -> logpdf(Normal(0, 10), b), beta) +
			sum(logpdf.(BernoulliLogit.(alpha .+ m.X * beta), m.y))
	end
	t_logistic_normal10(K) = as((alpha = asℝ, beta = as(Vector, K)))
end;

# ╔═╡ df516c00-77c3-487f-a316-879a3b241a6e
md"
(a) The prior is weakly informative only if the predictors are on a scale where coefficients of 10 or more are implausible, for example predictors standardized to sd 1/2 or 1, and there are few of them. (b) A prior predictive check shows what it implies for the probabilities. With 5 standardized predictors, normal(0, 10) puts most predicted probabilities (more than 80%) below 0.01 or above 0.99, a strong statement:
"

# ╔═╡ 89aa93ef-93e4-431f-8cfa-7838d7861f11
let
	rng = Xoshiro(81)
	X = randn(rng, 200, 5)
	p = vec(reduce(hcat, [logistic.(10 * randn(rng) .+ X * (10 .* randn(rng, 5))) for _ in 1:200]))
	f = Figure(; size = (600, 300))
	ax = Axis(f[1, 1]; xlabel = "Prior predictive Pr(y = 1)")
	hist!(ax, p; bins = 50, color = (:steelblue, 0.7)); hideydecorations!(ax)
	display(f)
	(share_below_0_01_or_above_0_99 = mean((p .< 0.01) .| (p .> 0.99)),)
end

# ╔═╡ 57b6c233-e4a5-4a78-9b14-b4e2e8f1fd8e
md"
Other checks: compare the posterior with the prior (the posterior sd should be much smaller than 10), and check sensitivity to the prior by power scaling (Section 8.5) or by refitting with normal(0, 2.5). Separation in the data is the case where this prior matters most.

A fit to simulated data to check that the program runs:
"

# ╔═╡ e8b006cc-16d5-416d-87d9-608e1f3ee0c0
begin
	data_81 = let rng = Xoshiro(82)
		X = randn(rng, 300, 3)
		y = Int.(rand(rng, 300) .< logistic.(0.3 .+ X * [1.0, -0.5, 0.0]))
		(N = 300, K = 3, X = X, y = y)
	end
	r_81 = dhmc_sample(LogisticNormal10(data_81.X, data_81.y), t_logistic_normal10(3); rng = Xoshiro(1))
	post_81 = posterior_df(r_81)
	insertcols!(post_summary(post_81, [:alpha, :beta])[:, [:name, :Mean, :StdDev]], :R_hat => dhmc_summary(r_81).rhat)
end

# ╔═╡ 22366ece-7591-46c0-8a9b-ccd4d5b00001
md" ### Exercise 8.2: 8 schools with unknown standard errors."

# ╔═╡ 332fd6c3-40ef-4e64-94f1-29f843820e02
md"
(a) Treat the reported standard errors ``s_j`` as estimates of unknown ``\sigma_j`` based on ``n_j`` students: ``(n_j - 1) s_j^2 / \sigma_j^2 \sim \chi^2_{n_j - 1}``, with a weak lognormal prior on ``\sigma_j`` around ``s_j``. (b) Compare with the known-``\sigma`` model by LOO on the estimates ``y_j``, and (c) compare the inferences for the treatment effects.
"

# ╔═╡ 433bd26e-c822-420e-9023-97e19075b293
md"""
In the DynamicHMC translation one struct serves both versions, as the `estimate_sigma` flag does in Stan; the version with estimated ``\sigma_j`` gets the extra parameter vector `sigma_free` in its transformation. `chi_square` is `Chisq` of Distributions.jl, and `theta`, `sigma` and `log_lik` are computed from the draws.

```stan
data {
  int<lower=0> J;
  vector[J] y;
  vector<lower=0>[J] s;
  vector<lower=2>[J] n;
  int<lower=0, upper=1> estimate_sigma;
}
parameters {
  real mu;
  real<lower=0> tau;
  vector[J] eta;
  vector<lower=0>[estimate_sigma ? J : 0] sigma_free;
}
transformed parameters {
  vector[J] theta = mu + tau * eta;
  vector[J] sigma = estimate_sigma ? sigma_free : s;
}
model {
  eta ~ std_normal();
  if (estimate_sigma) {
    sigma_free ~ lognormal(log(s), 1);
    ((n - 1) .* square(s) ./ square(sigma_free)) ~ chi_square(n - 1);
    target += sum(log(2 * (n - 1) .* s ./ square(sigma_free)));   // Jacobian of the transform of s
  }
  y ~ normal(theta, sigma);
}
generated quantities {
  vector[J] log_lik;
  for (j in 1:J) log_lik[j] = normal_lpdf(y[j] | theta[j], sigma[j]);
}
```
"""

# ╔═╡ d587f787-30a1-4d73-b65b-a8683dd92ac5
begin
	struct SchoolsSigma
		y::Vector{Float64}
		s::Vector{Float64}
		n::Vector{Float64}
		estimate_sigma::Bool
	end
	schools_sigma(m::SchoolsSigma, θ) = m.estimate_sigma ? θ.sigma_free : m.s
	function loglik_terms(m::SchoolsSigma, θ)
		sigma = schools_sigma(m, θ)
		[logpdf(Normal(θ.mu + θ.tau * θ.eta[j], sigma[j]), m.y[j]) for j in eachindex(m.y)]
	end
	function (m::SchoolsSigma)(θ)
		lp = sum(e -> logpdf(Normal(0, 1), e), θ.eta)
		if m.estimate_sigma
			for j in eachindex(m.y)
				σ, s, n = θ.sigma_free[j], m.s[j], m.n[j]
				lp += logpdf(LogNormal(log(s), 1), σ) + logpdf(Chisq(n - 1), (n - 1) * s^2 / σ^2) +
					log(2 * (n - 1) * s / σ^2)      # Jacobian of the transform of s
			end
		end
		lp + sum(loglik_terms(m, θ))
	end
	t_schools_sigma(estimate_sigma) = estimate_sigma ?
		as((mu = asℝ, tau = asℝ₊, eta = as(Vector, 8), sigma_free = as(Vector, asℝ₊, 8))) :
		as((mu = asℝ, tau = asℝ₊, eta = as(Vector, 8)))
	warmup_095 = default_warmup_stages(; stepsize_adaptation = DualAveraging(δ = 0.95))
	# Fit, and add the transformed parameters theta and sigma to the draws
	function fit_schools_sigma(data; rng, ndraws = 1000)
		m = SchoolsSigma(data.y, data.s, data.n, data.estimate_sigma == 1)
		r = dhmc_sample(m, t_schools_sigma(m.estimate_sigma); rng, ndraws, warmup_stages = warmup_095)
		post = posterior_df(r)
		for j in 1:8
			post[!, "theta.$j"] = post.mu .+ post.tau .* post[!, "eta.$j"]
		end
		for j in 1:8
			post[!, "sigma.$j"] = m.estimate_sigma ? post[!, "sigma_free.$j"] : fill(m.s[j], nrow(post))
		end
		(post = post, log_lik = pointwise_loglik(θ -> loglik_terms(m, θ), r))
	end
end;

# ╔═╡ 84412587-4851-459c-a439-c6b771f733e1
begin
	schools = CSV.read(bw_datadir("eight_schools", "eight_schools.csv"), DataFrame)
	ss_data = [(J = 8, y = Float64.(schools.y), s = Float64.(schools.sigma), n = Float64.(schools.n), estimate_sigma = e)
		for e in [0, 1]]
	ss_fits = map(ss_data) do data
		fit = fit_schools_sigma(data; rng = Xoshiro(1 + data.estimate_sigma))
		loo, _, ks = psisloo(fit.log_lik)
		(model = data.estimate_sigma == 0 ? "known σ" : "estimated σ", post = fit.post, elpd_loo = loo, max_k = maximum(ks))
	end
	DataFrame([(model = f.model, elpd_loo = f.elpd_loo, max_pareto_k = f.max_k, mu = mean(f.post.mu),
		tau_median = median(f.post.tau), theta_A = median(f.post[:, "theta.1"]), theta_C = median(f.post[:, "theta.3"]),
		sigma_A = median(f.post[:, "sigma.1"])) for f in ss_fits])
end

# ╔═╡ 3c2fb26b-173b-47e1-95f2-67fcfecfe00b
md"
With 35-99 students per school, the standard errors are estimated well, so the two models give nearly the same LOO and nearly the same inferences for the effects: treating the ``\sigma_j`` as known is a good approximation here.
"

# ╔═╡ 22b195a8-f40c-43b7-aab6-3f7591fc81d2
md" ### Exercise 8.3: a gamma model and a posterior predictive check."

# ╔═╡ 54828a1f-c757-497e-b813-8d6b1d803fec
md"
``y_i \sim \text{gamma}(a, b x_i)`` (shape ``a``, rate ``b x_i``), ``\log a \sim \text{normal}(\log 5, \log 2)``, ``\log b \sim \text{normal}(\log 0.1, \log 10)``. (a) In terms of ``\log a`` and ``\log b``, up to a constant:

``\log p(a, b | y) = \sum_i \left[ a \log(b x_i) - \log\Gamma(a) + (a - 1) \log y_i - b x_i y_i \right] - \frac{(\log a - \log 5)^2}{2 (\log 2)^2} - \frac{(\log b - \log 0.1)^2}{2 (\log 10)^2}.``

(b) The Stan program, fit to data simulated from the model with ``a = 5``, ``b = 0.1``:
"

# ╔═╡ 09001110-daef-4bd0-b91c-5ba5f7341c92
md"""
Stan's `gamma(a, rate)` is `Gamma(a, 1 / rate)` (shape and scale) in Distributions.jl; `a`, `b`, `y_rep` and `T_rep` are computed from the draws. The CmdStan notebook draws 1000 per chain; here, and in the comparison with Stan, 4000 per chain are drawn for this model, for the normal model of Exercise 8.5 and for the ``y_1 = 1000`` fit of Exercise 8.4, so that the Monte Carlo error of the means (the effective sample size of `log_a` and `log_b` is about 750 for 4000 draws) stays well below 0.1 posterior sd.

```stan
data {
  int<lower=0> N;
  vector<lower=0>[N] x;
  vector<lower=0>[N] y;
}
parameters {
  real log_a;
  real log_b;
}
transformed parameters {
  real a = exp(log_a);
  real b = exp(log_b);
}
model {
  log_a ~ normal(log(5), log(2));
  log_b ~ normal(log(0.1), log(10));
  y ~ gamma(a, b * x);
}
generated quantities {
  array[N] real y_rep = gamma_rng(a, b * x);
  real T_rep = mean(y_rep);
}
```
"""

# ╔═╡ 0d2a4164-b811-4cd7-982e-3e34cd842d65
begin
	struct GammaPPC
		x::Vector{Float64}
		y::Vector{Float64}
	end
	function (m::GammaPPC)(θ)
		(; log_a, log_b) = θ
		a, b = exp(log_a), exp(log_b)
		logpdf(Normal(log(5), log(2)), log_a) + logpdf(Normal(log(0.1), log(10)), log_b) +
			sum(logpdf(Gamma(a, 1 / (b * m.x[i])), m.y[i]) for i in eachindex(m.y))
	end
	t_gamma_ppc = as((log_a = asℝ, log_b = asℝ))
end;

# ╔═╡ 10a0ef2d-5f09-4cf9-a909-690bb6f96690
begin
	data_83 = let rng = Xoshiro(83)
		x = 1 .+ 9 .* rand(rng, 50)
		y = [rand(rng, Gamma(5, 1 / (0.1 * xi))) for xi in x]
		(N = 50, x = x, y = y)
	end
	post_83 = posterior_df(dhmc_sample(GammaPPC(data_83.x, data_83.y), t_gamma_ppc; ndraws = 4000, rng = Xoshiro(1)))
	post_83.a = exp.(post_83.log_a)
	post_83.b = exp.(post_83.log_b)
	post_83.T_rep = let rng = Xoshiro(84)
		[mean(rand(rng, Gamma(post_83.a[d], 1 / (post_83.b[d] * xi))) for xi in data_83.x) for d in 1:nrow(post_83)]
	end
	let x = data_83.x, y = data_83.y, post = post_83
		f = Figure(; size = (600, 300))
		ax = Axis(f[1, 1]; xlabel = "T(y_rep) = mean(y_rep)")
		hist!(ax, post.T_rep; bins = 40, color = (:steelblue, 0.7)); vlines!(ax, [mean(y)]; color = :black, linewidth = 3)
		hideydecorations!(ax)
		display(f)
		(a = mean(post.a), b = mean(post.b), T_y = mean(y), p_value = mean(post.T_rep .>= mean(y)))
	end
end

# ╔═╡ ac7904c5-6281-4be6-a8cc-c0e94483c6d4
md"
The mean is a weak test statistic here: the model has a scale parameter that fits it directly, so the check would pass for almost any data.
"

# ╔═╡ a670b145-0903-4d16-8010-11914e467fe1
md" ### Exercise 8.4: 8 schools with ``y_1 = 1000``."

# ╔═╡ 964616c5-16f5-48af-998f-fab190eb559c
begin
	y_1000 = copy(schools.y); y_1000[1] = 1000
	data_1000 = merge(ss_data[1], (y = Float64.(y_1000),))
	post_1000 = fit_schools_sigma(data_1000; rng = Xoshiro(3), ndraws = 4000).post
	(mean_y = mean(y_1000), mu_median = median(post_1000.mu), tau_median = median(post_1000.tau),
	 theta_A_median = median(post_1000[:, "theta.1"]), theta_C_median = median(post_1000[:, "theta.3"]),
	 options_a = (i = 130, ii = 7 / 8 * 130 + 1 / 8 * 1000, iii = 1 / 8 * 130 + 7 / 8 * 1000, iv = 1000))
end

# ╔═╡ 0afedec3-aed2-4533-b0b4-c16f1bb25dcc
md"
(a) ``\theta_1`` is essentially 1000, option (iv): with ``\tau`` estimated at several hundred, school A's standard error of 15 is tiny compared with the spread between schools, so there is almost no pooling. (b) School C, too, is barely pooled: its estimate stays near its raw value of -3, not 7. (c) One might expect the extreme school to drag the others up; instead the large ``\tau`` means that all schools are treated as nearly unrelated, so each keeps close to its own data.
"

# ╔═╡ bd76ef6a-84a6-45d4-aa22-5c69ab10ea68
md" ### Exercise 8.5: a two-component mixture fit with a normal model."

# ╔═╡ 10b7bfb5-505f-4379-b91e-4cf261ca248e
md"
(a) ``p(\theta, a | y) \propto \text{normal}^+(a | 0, 3) \prod_i 0.5 \, \text{normal}(y_i | (1 - 2\theta_i) a, 1)``. (b) Summing over each ``\theta_i``: ``p(a | y) \propto \text{normal}^+(a | 0, 3) \prod_i [0.5 \, \text{normal}(y_i | a, 1) + 0.5 \, \text{normal}(y_i | -a, 1)]``. (c) The normal-normal model gives ``\mu \approx \bar{y} \approx 0`` with sd ``1/\sqrt{n}``: a confident estimate of a mean that describes no observation. A posterior predictive check reveals it at once.
"

# ╔═╡ e600474b-bbed-429f-afb0-6e687f3d57e6
begin
	rng_mix = Xoshiro(85)
	y_mix = [(rand(rng_mix) < 0.5 ? 2.0 : -2.0) + randn(rng_mix) for _ in 1:1000]
end;

# ╔═╡ 5cfab89f-b102-4930-81fa-344baf1029a0
md"""
Stan's `log_mix(0.5, lp1, lp2)` is `logaddexp(log(0.5) + lp1, log(0.5) + lp2)`.

```stan
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real<lower=0> a;
}
model {
  a ~ normal(0, 3);
  for (i in 1:N) target += log_mix(0.5, normal_lpdf(y[i] | a, 1), normal_lpdf(y[i] | -a, 1));
}
```
"""

# ╔═╡ dfd3f456-4964-4fda-8dcb-01a04e07c6d2
begin
	struct MixA
		y::Vector{Float64}
	end
	(m::MixA)(θ) = logpdf(Normal(0, 3), θ.a) +
		sum(logaddexp(log(0.5) + logpdf(Normal(θ.a, 1), yi), log(0.5) + logpdf(Normal(-θ.a, 1), yi)) for yi in m.y)
	t_mix_a = as((a = asℝ₊,))
end;

# ╔═╡ 1321b59f-498c-42f7-90d0-3152b809fb6b
md"""
```stan
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
}
model {
  mu ~ normal(0, 3);
  y ~ normal(mu, 1);
}
generated quantities {
  array[N] real y_rep = normal_rng(rep_vector(mu, N), 1);
}
```
"""

# ╔═╡ c0bb4ca3-715a-453d-a99f-bd85d007b4e9
begin
	struct NormalMu
		y::Vector{Float64}
	end
	(m::NormalMu)(θ) = logpdf(Normal(0, 3), θ.mu) + loglikelihood(Normal(θ.mu, 1), m.y)
	t_normal_mu = as((mu = asℝ,))
end;

# ╔═╡ e2910279-76db-418c-9222-c85cf3729fd5
begin
	post_a = posterior_df(dhmc_sample(MixA(y_mix), t_mix_a; rng = Xoshiro(1)))
	post_mu = posterior_df(dhmc_sample(NormalMu(y_mix), t_normal_mu; ndraws = 4000, rng = Xoshiro(2)))
	# p(a | y) on a grid, from (b)
	a_grid = range(1.8, 2.2; length = 401)
	lp = [logpdf(Normal(0, 3), a) + sum(log.(0.5 .* pdf.(Normal(a, 1), y_mix) .+ 0.5 .* pdf.(Normal(-a, 1), y_mix))) for a in a_grid]
	pa = exp.(lp .- maximum(lp)); pa ./= sum(pa)
	(a_dhmc = (mean(post_a.a), std(post_a.a)), a_grid = (sum(pa .* a_grid), sqrt(sum(pa .* a_grid .^ 2) - sum(pa .* a_grid)^2)),
	 mu_wrong_model = (mean(post_mu.mu), std(post_mu.mu)))
end

# ╔═╡ 92efb47a-e644-4f12-8354-05e012e6da88
let
	# generated quantities: y_rep of the normal model, for 10 of the draws
	rng = Xoshiro(86)
	yrep = [rand(rng, Normal(post_mu.mu[d], 1)) for d in 1:400:4000, _ in eachindex(y_mix)]
	f = Figure(; size = (700, 320))
	ax = Axis(f[1, 1]; title = "Normal model: data (bars) and 10 replications (lines)")
	hist!(ax, y_mix; bins = 50, normalization = :pdf, color = (:grey, 0.5))
	for r in eachrow(yrep)
		k = kde(r); lines!(ax, k.x, k.density; color = (:blue, 0.5))
	end
	hideydecorations!(ax)
	f
end

# ╔═╡ ab186221-2d38-4857-9dd9-5eb551e25a7e
md" ### Exercise 8.6: how much is one NBA game worth?"

# ╔═╡ e2b66294-374c-456b-bf10-408a91f0ac20
md"
The over/under win totals are betting markets' expectations of a team's wins in the 82-game season: before the season (the prior) and on 27 December 2023, after about 30 games (win fractions like 12/30 and 23/29 in the data). The December line includes the games already won, so the market's estimate of the win probability in the remaining games is

``p_{\rm dec} = (\text{line}_{\rm dec} - n \times \text{win fraction}) / (82 - n), \quad n = 30.``

If the market combines the preseason probability and the record like a prior worth ``n_0`` games, ``p_{\rm dec} \approx (n_0 \, p_{\rm prior} + n \times \text{win fraction}) / (n_0 + n)``. A regression of ``p_{\rm dec}`` on both gives coefficients in the ratio ``n_0 : n``.
"

# ╔═╡ 6c33af04-e491-41ea-a18f-e249602ab518
begin
	nba = CSV.read(bw_datadir("nba", "nba2023.csv"), DataFrame)
	n_played = 30
	nba.p_prior = nba.over_under_beginning ./ 82
	nba.p_dec = (nba.over_under_as_of_dec .- n_played .* nba.win_fraction) ./ (82 - n_played)
	nba[:, [:team, :win_fraction, :p_prior, :p_dec]]
end

# ╔═╡ 362a0853-5eea-4dce-b4b9-73983fcf2753
md"""
`games_worth_of_prior` (generated quantities) is computed from the draws.

```stan
data {
  int<lower=0> N;
  vector[N] p_prior, win_fraction, p_dec;
  real n_played;
}
parameters {
  real a;
  real<lower=0> b;
  real<lower=0> c;
  real<lower=0> sigma;
}
model {
  a ~ normal(0, 0.5);
  b ~ normal(0, 1);
  c ~ normal(0, 1);
  sigma ~ normal(0, 0.1);
  p_dec ~ normal(a + b * p_prior + c * win_fraction, sigma);
}
generated quantities {
  real games_worth_of_prior = n_played * b / c;
}
```
"""

# ╔═╡ 6bd5fd9a-1175-42db-bc23-fdf1ee897502
begin
	struct NBA
		p_prior::Vector{Float64}
		win_fraction::Vector{Float64}
		p_dec::Vector{Float64}
	end
	function (m::NBA)(θ)
		(; a, b, c, sigma) = θ
		logpdf(Normal(0, 0.5), a) + logpdf(Normal(0, 1), b) + logpdf(Normal(0, 1), c) + logpdf(Normal(0, 0.1), sigma) +
			sum(logpdf(Normal(a + b * m.p_prior[i] + c * m.win_fraction[i], sigma), m.p_dec[i]) for i in eachindex(m.p_dec))
	end
	t_nba = as((a = asℝ, b = asℝ₊, c = asℝ₊, sigma = asℝ₊))
end;

# ╔═╡ 9fbb73cd-1a34-4c5e-bf8f-7d6a8eb8e5e3
begin
	nba_data = (N = nrow(nba), p_prior = Float64.(nba.p_prior), win_fraction = Float64.(nba.win_fraction),
		p_dec = Float64.(nba.p_dec), n_played = n_played)
	post_nba = posterior_df(dhmc_sample(NBA(nba_data.p_prior, nba_data.win_fraction, nba_data.p_dec), t_nba;
		rng = Xoshiro(1)))
	post_nba.games_worth_of_prior = n_played .* post_nba.b ./ post_nba.c
	post_summary(post_nba, [:a, :b, :c, :sigma, :games_worth_of_prior])
end

# ╔═╡ 3db4752a-dbb6-46c9-8b02-61fbc22c3a05
md"
The preseason line carries the information of about 55 games of results (90% interval roughly 30 to 85): only after about two-thirds of the season does the record weigh as much as the prior. Win-loss records are noisy (close games are nearly coin flips), which is why the market still leans on the prior after 30 games. Using the point differential instead of the win fraction, or adjusting for schedule strength, would refine this; (b) asks to repeat the analysis with data from other seasons, which are not in the book's repository.
"

# ╔═╡ 2bd2bb86-48da-4af5-adf5-8a860d054205
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, and the posteriors of the DynamicHMC translations side by side (`z` is the difference of the means in Stan posterior sds). Set `BWP_STAN=true` (and have a CmdStan installation) to run them."

# ╔═╡ 7d42dbf3-455f-4c41-87ef-ef3c1f41f26d
stan_logistic_normal10 = "
data {
  int<lower=0> N, K;
  matrix[N, K] X;
  array[N] int<lower=0, upper=1> y;
}
parameters {
  real alpha;
  vector[K] beta;
}
model {
  alpha ~ normal(0, 10);
  beta ~ normal(0, 10);
  y ~ bernoulli_logit(alpha + X * beta);
}
";

# ╔═╡ 29dff49d-5547-4bfc-a6ea-0290cd6d3662
stan_schools_sigma = "
data {
  int<lower=0> J;
  vector[J] y;
  vector<lower=0>[J] s;
  vector<lower=2>[J] n;
  int<lower=0, upper=1> estimate_sigma;
}
parameters {
  real mu;
  real<lower=0> tau;
  vector[J] eta;
  vector<lower=0>[estimate_sigma ? J : 0] sigma_free;
}
transformed parameters {
  vector[J] theta = mu + tau * eta;
  vector[J] sigma = estimate_sigma ? sigma_free : s;
}
model {
  eta ~ std_normal();
  if (estimate_sigma) {
    sigma_free ~ lognormal(log(s), 1);
    ((n - 1) .* square(s) ./ square(sigma_free)) ~ chi_square(n - 1);
    target += sum(log(2 * (n - 1) .* s ./ square(sigma_free)));   // Jacobian of the transform of s
  }
  y ~ normal(theta, sigma);
}
generated quantities {
  vector[J] log_lik;
  for (j in 1:J) log_lik[j] = normal_lpdf(y[j] | theta[j], sigma[j]);
}
";

# ╔═╡ a27bc2b8-0f0d-4256-9dca-3c7397640be1
stan_gamma_ppc = "
data {
  int<lower=0> N;
  vector<lower=0>[N] x;
  vector<lower=0>[N] y;
}
parameters {
  real log_a;
  real log_b;
}
transformed parameters {
  real a = exp(log_a);
  real b = exp(log_b);
}
model {
  log_a ~ normal(log(5), log(2));
  log_b ~ normal(log(0.1), log(10));
  y ~ gamma(a, b * x);
}
generated quantities {
  array[N] real y_rep = gamma_rng(a, b * x);
  real T_rep = mean(y_rep);
}
";

# ╔═╡ d0533fca-fa11-499b-8fdf-59ef587f6154
stan_mix_a = "
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real<lower=0> a;
}
model {
  a ~ normal(0, 3);
  for (i in 1:N) target += log_mix(0.5, normal_lpdf(y[i] | a, 1), normal_lpdf(y[i] | -a, 1));
}
";

# ╔═╡ 4fa45bea-4058-4d8b-9db6-e44656a7d97f
stan_normal_mu = "
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
}
model {
  mu ~ normal(0, 3);
  y ~ normal(mu, 1);
}
generated quantities {
  array[N] real y_rep = normal_rng(rep_vector(mu, N), 1);
}
";

# ╔═╡ 5b1760ca-12c9-42ee-9c80-32b096bfaded
stan_nba = "
data {
  int<lower=0> N;
  vector[N] p_prior, win_fraction, p_dec;
  real n_played;
}
parameters {
  real a;
  real<lower=0> b;
  real<lower=0> c;
  real<lower=0> sigma;
}
model {
  a ~ normal(0, 0.5);
  b ~ normal(0, 1);
  c ~ normal(0, 1);
  sigma ~ normal(0, 0.1);
  p_dec ~ normal(a + b * p_prior + c * win_fraction, sigma);
}
generated quantities {
  real games_worth_of_prior = n_played * b / c;
}
";

# ╔═╡ 37a3c489-aff9-4b13-a2aa-279d15bb4954
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 4ef8a29e-d073-4fac-be6d-75a8a1ff86b1
if compare_stan
	using CmdStan
end

# ╔═╡ cb6b75c2-a257-4a18-a836-0801229e00f2
if compare_stan
	res_81 = compare_with_stan("logistic_normal10", stan_logistic_normal10, data_81, post_81; seed = 1)
	res_81.comparison
end

# ╔═╡ 5e0254f1-f03e-4a9c-9078-df7238e79f3f
md"
###### For the known-``\sigma`` model `sigma` is the data `s` (sd 0), so it is left out of the comparison; `T_rep` of the gamma model is a random replication and is left out too.
"

# ╔═╡ aad5a1a2-37cc-4fb8-8561-31f83c50ed49
if compare_stan
	res_ss_known = compare_with_stan("schools_sigma_known", stan_schools_sigma, ss_data[1], ss_fits[1].post;
		method = Sample(; delta = 0.95), params = [:mu, :tau, :eta, :theta], seed = 1)
	res_ss_est = compare_with_stan("schools_sigma_estimated", stan_schools_sigma, ss_data[2], ss_fits[2].post;
		method = Sample(; delta = 0.95), seed = 1)
	res_1000 = compare_with_stan("schools_sigma_y1000", stan_schools_sigma, data_1000, post_1000;
		method = Sample(; delta = 0.95, num_samples = 4000), params = [:mu, :tau, :eta, :theta], seed = 1)
	vcat(res_ss_known.comparison, res_ss_est.comparison, res_1000.comparison)
end

# ╔═╡ 69848f76-2fbf-47b6-a69d-43d5f8ba04f2
if compare_stan
	res_83 = compare_with_stan("gamma_ppc", stan_gamma_ppc, data_83, post_83;
		method = Sample(; num_samples = 4000), params = [:log_a, :log_b, :a, :b], seed = 1)
	res_mix = compare_with_stan("mix_a", stan_mix_a, (N = 1000, y = y_mix), post_a; seed = 1)
	res_mu = compare_with_stan("normal_mu", stan_normal_mu, (N = 1000, y = y_mix), post_mu;
		method = Sample(; num_samples = 4000), seed = 1)
	res_nba = compare_with_stan("nba", stan_nba, nba_data, post_nba; seed = 1)
	vcat(res_83.comparison, res_mix.comparison, res_mu.comparison, res_nba.comparison)
end

# ╔═╡ 96ce7da8-0140-4534-af7f-6f9a2dd06b21
if compare_stan
	stan_comparison = vcat(res_81.comparison, res_ss_known.comparison, res_ss_est.comparison, res_1000.comparison,
		res_83.comparison, res_mix.comparison, res_mu.comparison, res_nba.comparison; cols = :union)
end

# ╔═╡ ff5bc515-e3b7-428e-9156-60c2f4062e52
md"
###### Elapsed times in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, the number to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"

# ╔═╡ a3a580d3-1d43-4732-ae8a-29d1e1e76b40
if compare_stan
	stan_timing = DataFrame([res_81.timing, res_ss_known.timing, res_ss_est.timing, res_1000.timing, res_83.timing,
		res_mix.timing, res_mu.timing, res_nba.timing])
end

# ╔═╡ Cell order:
# ╠═4b0a8fa1-98e5-48ad-8e80-d7870ba8c126
# ╠═230a684d-b6ff-4028-b886-0c4ceee6024e
# ╠═c8305fcc-2c72-4d7d-86f1-3e7efe49cc2a
# ╟─dd9dfe60-bb5b-47a1-985b-fc3aecb3d441
# ╟─8d1a0658-0f4c-4143-95f2-a7a2f5e92852
# ╠═3e4e96b6-f928-4935-9e25-990d9790d841
# ╟─453ee420-aa81-4574-b189-6002d0166a81
# ╠═62b8838e-0e06-4688-a63b-1f5dbd57bf5d
# ╟─e96e1e55-8e1a-444b-9ffc-534d2fb74bb0
# ╟─9afcd38f-790c-41fc-a9ee-49658c58d8f5
# ╠═b985d8f9-a4b4-465a-9c02-852f8c440bfa
# ╟─df516c00-77c3-487f-a316-879a3b241a6e
# ╠═89aa93ef-93e4-431f-8cfa-7838d7861f11
# ╟─57b6c233-e4a5-4a78-9b14-b4e2e8f1fd8e
# ╠═e8b006cc-16d5-416d-87d9-608e1f3ee0c0
# ╟─22366ece-7591-46c0-8a9b-ccd4d5b00001
# ╟─332fd6c3-40ef-4e64-94f1-29f843820e02
# ╟─433bd26e-c822-420e-9023-97e19075b293
# ╠═d587f787-30a1-4d73-b65b-a8683dd92ac5
# ╠═84412587-4851-459c-a439-c6b771f733e1
# ╟─3c2fb26b-173b-47e1-95f2-67fcfecfe00b
# ╟─22b195a8-f40c-43b7-aab6-3f7591fc81d2
# ╟─54828a1f-c757-497e-b813-8d6b1d803fec
# ╟─09001110-daef-4bd0-b91c-5ba5f7341c92
# ╠═0d2a4164-b811-4cd7-982e-3e34cd842d65
# ╠═10a0ef2d-5f09-4cf9-a909-690bb6f96690
# ╟─ac7904c5-6281-4be6-a8cc-c0e94483c6d4
# ╟─a670b145-0903-4d16-8010-11914e467fe1
# ╠═964616c5-16f5-48af-998f-fab190eb559c
# ╟─0afedec3-aed2-4533-b0b4-c16f1bb25dcc
# ╟─bd76ef6a-84a6-45d4-aa22-5c69ab10ea68
# ╟─10b7bfb5-505f-4379-b91e-4cf261ca248e
# ╠═e600474b-bbed-429f-afb0-6e687f3d57e6
# ╟─5cfab89f-b102-4930-81fa-344baf1029a0
# ╠═dfd3f456-4964-4fda-8dcb-01a04e07c6d2
# ╟─1321b59f-498c-42f7-90d0-3152b809fb6b
# ╠═c0bb4ca3-715a-453d-a99f-bd85d007b4e9
# ╠═e2910279-76db-418c-9222-c85cf3729fd5
# ╠═92efb47a-e644-4f12-8354-05e012e6da88
# ╟─ab186221-2d38-4857-9dd9-5eb551e25a7e
# ╟─e2b66294-374c-456b-bf10-408a91f0ac20
# ╠═6c33af04-e491-41ea-a18f-e249602ab518
# ╟─362a0853-5eea-4dce-b4b9-73983fcf2753
# ╠═6bd5fd9a-1175-42db-bc23-fdf1ee897502
# ╠═9fbb73cd-1a34-4c5e-bf8f-7d6a8eb8e5e3
# ╟─3db4752a-dbb6-46c9-8b02-61fbc22c3a05
# ╟─2bd2bb86-48da-4af5-adf5-8a860d054205
# ╠═7d42dbf3-455f-4c41-87ef-ef3c1f41f26d
# ╠═29dff49d-5547-4bfc-a6ea-0290cd6d3662
# ╠═a27bc2b8-0f0d-4256-9dca-3c7397640be1
# ╠═d0533fca-fa11-499b-8fdf-59ef587f6154
# ╠═4fa45bea-4058-4d8b-9db6-e44656a7d97f
# ╠═5b1760ca-12c9-42ee-9c80-32b096bfaded
# ╠═37a3c489-aff9-4b13-a2aa-279d15bb4954
# ╠═4ef8a29e-d073-4fac-be6d-75a8a1ff86b1
# ╠═cb6b75c2-a257-4a18-a836-0801229e00f2
# ╟─5e0254f1-f03e-4a9c-9078-df7238e79f3f
# ╠═aad5a1a2-37cc-4fb8-8561-31f83c50ed49
# ╠═69848f76-2fbf-47b6-a69d-43d5f8ba04f2
# ╠═96ce7da8-0140-4534-af7f-6f9a2dd06b21
# ╟─ff5bc515-e3b7-428e-9156-60c2f4062e52
# ╠═a3a580d3-1d43-4732-ae8a-29d1e1e76b40
