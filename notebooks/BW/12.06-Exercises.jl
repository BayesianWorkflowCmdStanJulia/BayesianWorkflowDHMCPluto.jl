### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 86f7ae06-dc80-41ee-96da-99e17c0def16
using Pkg

# ╔═╡ 4436ab9a-3c3a-4a10-889d-ee6a7a09c7f9
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 54323e30-6197-444b-8849-6178223281ee
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 97ef2122-0a14-4e25-a503-88d8093e37bc
md" ## Chapter 12.6 - Diagnosing and fixing problems with fitting: exercises 12.1 and 12.4-12.7."

# ╔═╡ 589d1f60-7827-4aac-a0c8-9a294c53d07c
md" ##### Set page layout for notebook."

# ╔═╡ c7420cde-3c44-423a-a568-54bb2f854799
notebook_layout()

# ╔═╡ 215b5e7f-ad4e-4df5-b28b-dac8d94b7d83
md"""
Worked versions of exercises 12.1 (logistic regressions where HMC fails), 12.4 (a reciprocal regression), 12.5 and 12.6 (checking Monte Carlo standard errors against an exact posterior) and 12.7 (a measurement error model). Exercises 12.2, 12.3 and 12.8-12.10 are in the next notebook. The Stan programs of the CmdStan notebook are translated to DynamicHMC.jl models; the Stan programs are run in the comparison section at the end.
"""

# ╔═╡ b8231608-7e57-4962-9fc3-1e619fdaab63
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

# ╔═╡ 0bb61a39-5386-4c55-9aec-db656789fbe6
md" ### Exercise 12.1: logistic regression with ``x_i = i``."

# ╔═╡ 84780611-9f3c-4ef8-b4ff-a6354a93f3a1
md"""###### The Stan program (`logit_x`):
```stan
data {
  int<lower=0> N;
  vector[N] x;
  array[N] int<lower=0, upper=1> y;
  int<lower=0, upper=2> prior;   // 0: flat, 1: normal(0, 100) on b, 2: cauchy(0, 0.001) on b
}
parameters {
  real a;
  real b;
}
model {
  if (prior == 1) b ~ normal(0, 100);
  if (prior == 2) b ~ cauchy(0, 0.001);
  y ~ bernoulli_logit(a + b * x);
}
```
###### The DynamicHMC translation:"""

# ╔═╡ a6d3938f-5696-49de-91e3-3785b3abb16c
begin
	struct LogitX
		x::Vector{Float64}
		y::Vector{Int}
		prior::Int          # 0: flat, 1: normal(0, 100) on b, 2: cauchy(0, 0.001) on b
	end
	function (m::LogitX)(θ)
		lp = m.prior == 1 ? logpdf(Normal(0, 100), θ.b) : m.prior == 2 ? logpdf(Cauchy(0, 0.001), θ.b) : 0.0
		lp + sum(logpdf.(BernoulliLogit.(θ.a .+ θ.b .* m.x), m.y))
	end
	t_logit_x = as((a = asℝ, b = asℝ))
end;

# ╔═╡ 3a5e5509-b655-40e2-acdc-d14a89540b47
begin
	x100 = collect(1.0:100)
	y_sep = Int.(x100 .> 50)
	y_alt = [isodd(i) ? 0 : 1 for i in 1:100]
	r_121a = dhmc_sample(LogitX(x100, y_sep, 0), t_logit_x; rng = Xoshiro(12))
	r_121b = dhmc_sample(LogitX(x100, y_alt, 2), t_logit_x; rng = Xoshiro(12))
	r_121c = dhmc_sample(LogitX(x100, y_alt, 0), t_logit_x; rng = Xoshiro(12))
	post_121a, post_121b, post_121c = posterior_df.((r_121a, r_121b, r_121c))
	vcat(insertcols!(diagnostics(r_121a, ["a", "b"]), 1, :case => "(a) y = x > 50, flat prior"),
		insertcols!(diagnostics(r_121b, ["a", "b"]), 1, :case => "(b) 0, 1, 0, 1, ..., b ~ cauchy(0, 0.001)"),
		insertcols!(diagnostics(r_121c, ["a", "b"]), 1, :case => "0, 1, 0, 1, ..., flat prior"))
end

# ╔═╡ 9ec508bf-d367-40c1-ae38-7d52df39e61d
md"
(a) With complete separation (``y_i = 1`` exactly when ``x_i > 50``) and a flat prior the likelihood keeps increasing as ``b \to \infty`` with ``a = -50.5 b``: the posterior is improper and the chains drift off. (b) The alternating data are fit fine with a flat prior (``b`` near 0). A prior that is a very narrow spike with very heavy tails, such as ``b \sim \text{Cauchy}(0, 0.001)``, has extreme variation in curvature: near zero the step size must be tiny, in the tails it is far too small, and HMC mixes badly.

DynamicHMC behaves as Stan does. In (a) the chains drift off along the ridge (``b`` in the thousands, ``a \approx -50.5 b``), with ``\hat{R}`` 2.3 and 2879 divergent transitions (Stan, in the comparison section: 3716). In this run both samplers fit (b) without trouble (no divergent transitions, ``\hat{R}`` 1.00): with 100 alternating points the likelihood keeps ``b`` within a few thousandths of 0, the scale of the spike itself, so the chains do not meet the heavy tails.
"

# ╔═╡ 35a4f4dd-e566-4544-837c-8aae7e259e3c
md" ### Exercise 12.4: ``y_i \sim \text{normal}(1/(a + b x_i), \sigma)``."

# ╔═╡ d07acb24-dc94-48d4-96f1-15cf82413f46
md"""###### The Stan program (`recip`):
```stan
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real<lower=0> a;
  real<lower=0> b;
  real<lower=0> sigma;
}
model {
  a ~ normal(0, 1);
  b ~ normal(0, 1);
  y ~ normal(1 ./ (a + b * x), sigma);
}
```
###### The DynamicHMC translation (`sigma` has a flat prior on the positive reals, as in the Stan program):"""

# ╔═╡ b6638bc0-a255-47f6-98f8-a1557e325ccb
begin
	struct Recip
		x::Vector{Float64}
		y::Vector{Float64}
	end
	(m::Recip)(θ) = logpdf(Normal(0, 1), θ.a) + logpdf(Normal(0, 1), θ.b) +
		sum(logpdf.(Normal.(1 ./ (θ.a .+ θ.b .* m.x), θ.sigma), m.y))
	t_recip = as((a = asℝ₊, b = asℝ₊, sigma = asℝ₊))
end;

# ╔═╡ 05503ba6-54fa-4065-a8c2-ad00ec3cf632
md"
The CmdStan notebook finds the posterior mode with Stan's optimizer (`Optimize()`); here `dhmc_quap` finds the mode of the same log density with Optim.jl (L-BFGS, without the Jacobian of the transformation, as Stan's optimizer by default).
"

# ╔═╡ 738662c3-e6c2-442e-ab06-4cf123977cde
begin
	function recip_data(a, b, σ; n = 100, seed = 13)
		rng = Xoshiro(seed)
		x = 10 .* rand(rng, n)
		(N = n, x = x, y = 1 ./ (a .+ b .* x) .+ σ .* randn(rng, n))
	end
	d_recip = recip_data(0.2, 0.3, 0.2)
	m_recip = Recip(d_recip.x, d_recip.y)
	r_recip = dhmc_sample(m_recip, t_recip; rng = Xoshiro(13))
	post_recip = posterior_df(r_recip)
	opt_recip = dhmc_quap(m_recip, t_recip; init = (a = 1.0, b = 1.0, sigma = 1.0))
	diagnostics(r_recip, ["a", "b", "sigma"])
end

# ╔═╡ 3e6f5c63-0588-496c-875d-efbd940835bd
(optimum_a = opt_recip.mode[1], optimum_b = opt_recip.mode[2], optimum_sigma = opt_recip.mode[3])

# ╔═╡ ebc2ac4b-705f-4c8f-a15e-3430aac334e6
md" (c) The data with the curves of the posterior mode, the posterior medians, and 20 draws:"

# ╔═╡ 408f1c45-c26f-48a8-a413-305985dd3c89
let
	p = post_recip
	xs = range(0, 10; length = 200)
	f = Figure(; size = (800, 400))
	ax = Axis(f[1, 1]; xlabel = "x", ylabel = "y")
	for i in rand(Xoshiro(1), 1:nrow(p), 20)
		lines!(ax, xs, 1 ./ (p.a[i] .+ p.b[i] .* xs); color = (:grey, 0.4))
	end
	scatter!(ax, d_recip.x, d_recip.y; color = :black, markersize = 5)
	lines!(ax, xs, 1 ./ (opt_recip.mode[1] .+ opt_recip.mode[2] .* xs); color = :red, linewidth = 2, label = "posterior mode")
	lines!(ax, xs, 1 ./ (median(p.a) .+ median(p.b) .* xs); color = :blue, linewidth = 2, linestyle = :dash, label = "posterior medians")
	axislegend(ax)
	f
end

# ╔═╡ ce21dfa8-1bbb-4f28-97a3-054ea90ddc08
md"
(d) Harder settings: a small ``a`` makes ``1/(a + bx)`` explode near ``x = 0``, so a few points determine ``a`` and the curvature varies strongly; a large noise level relative to the signal leaves ``a`` and ``b`` poorly identified:
"

# ╔═╡ 9b7e9286-6ac2-4457-a7f4-9de54af97bae
begin
	recip_settings = [(0.01, 0.3, 0.2), (0.2, 0.3, 2.0), (2.0, 3.0, 0.2)]
	r_recip_d = [dhmc_sample(Recip(recip_data(a, b, σ).x, recip_data(a, b, σ).y), t_recip; rng = Xoshiro(13)) for (a, b, σ) in recip_settings]
	vcat([insertcols!(diagnostics(r, ["a", "b"]), 1, :truth => "a = $a, b = $b, σ = $σ") for (r, (a, b, σ)) in zip(r_recip_d, recip_settings)]...)
end

# ╔═╡ a8206fd9-3ffb-4532-bc5a-c8690d0b66b1
md"
All three still mix well. With ``a = 0.01`` the points near ``x = 0`` pin ``a`` down precisely; with ``\sigma = 2`` the parameters are uncertain but recovered within their uncertainty. With ``a = 2``, ``b = 3`` the curve ``1/(a + bx)`` is small and flat, the data say little, and the normal(0, 1) priors pull the estimates down (``b`` = 1.9 ± 0.5 against 3): not a computational failure but a prior that conflicts with the truth. With the positivity constraints and proper priors this model is hard to break; the trouble would come with flat priors and ``a + bx`` near 0.
"

# ╔═╡ 86503814-9c04-4dde-b9b2-b8753d2ec962
md" ### Exercise 12.5: Monte Carlo error against the computed MCSE."

# ╔═╡ 12831985-d366-4721-983a-5ae0789eb3a4
md"""###### The Stan program (`exact_lm`), a regression with a flat prior and known data, whose posterior is ``\text{normal}(\hat{\beta}, (X^TX)^{-1})``:
```stan
transformed data {
  matrix[3, 2] X = [[1, 1, 1], [1, 2, 3]]';
  vector[3] y = [0, 15, 15]';
}
parameters {
  vector[2] beta;
}
model {
  y ~ normal(X * beta, 1);
}
generated quantities {
  vector[2] beta_hat = inverse(X' * X) * X' * y;
  matrix[2, 2] beta_cov = inverse(X' * X);
}
```
###### The DynamicHMC translation; the generated quantities are constants, computed once:"""

# ╔═╡ 2f311ad6-ba5a-45a3-b1c0-4227eacc436f
begin
	struct ExactLM
		X::Matrix{Float64}
		y::Vector{Float64}
	end
	(m::ExactLM)(θ) = sum(logpdf.(Normal.(m.X * θ.beta, 1), m.y))
	m_exact = ExactLM([1 1; 1 2; 1 3], [0, 15, 15])
	t_exact_lm = as((beta = as(Array, 2),))
	beta_hat = (m_exact.X' * m_exact.X) \ (m_exact.X' * m_exact.y)
	beta_cov = inv(m_exact.X' * m_exact.X)
	(; beta_hat, beta_cov)
end

# ╔═╡ 5fabbdce-d932-41a7-b761-61e7899d0d10
md" #### The MCSE of the posterior sd, for exercise 12.6."

# ╔═╡ f2e83e51-b1a1-4bfd-b80e-c513cf0db2e5
md"
For exercise 12.6(b), the MCSE of the posterior sd from a single fit: the variance ``s^2`` is the mean of ``(\theta - \bar{\theta})^2``, whose MCSE follows from its own ESS; by the delta method ``\text{MCSE}(s) \approx \text{MCSE}(s^2)/(2s)`` (as `mcse_sd` in the R package `posterior`):
"

# ╔═╡ b886f88e-6ede-4af3-b56b-d3d07da138b5
function mcse_sd(x)
	x = draws_matrix(x)
	s2 = (x .- mean(x)) .^ 2
	sqrt(var(vec(s2)) / ess_mean(s2)) / (2 * std(vec(x)))
end;

# ╔═╡ 2a8433bf-5da7-4e97-94b4-e78d4b527ac2
begin
	exact_runs = map(1:100) do seed
		dhmc_sample(m_exact, t_exact_lm; rng = Xoshiro(1000 + seed))
	end
	exact = map(exact_runs) do r
		b1, b2 = draws_matrix(r, "beta.1"), draws_matrix(r, "beta.2")
		(err1 = mean(b1) + 5, err2 = mean(b2) - 7.5, mcse1 = mcse_mean(b1), mcse2 = mcse_mean(b2),
		 sd1 = std(vec(b1)), mcse_sd1 = mcse_sd(b1))
	end |> DataFrame
end;

# ╔═╡ a6978b03-fa55-480c-980e-a99e670c8d5b
md"
Over 100 runs, the actual errors of the posterior means compared to the average computed MCSE:
"

# ╔═╡ a3c5fa7e-d605-4e77-93b0-977311c9140e
(sd_error_beta1 = std(exact.err1), mean_mcse_beta1 = mean(exact.mcse1),
 sd_error_beta2 = std(exact.err2), mean_mcse_beta2 = mean(exact.mcse2),
 share_within_2_mcse = mean(abs.(exact.err1) .< 2 .* exact.mcse1))

# ╔═╡ b456d01f-e91a-42b9-b9e3-e084e3941e2f
md"
The computed MCSE agrees with the actual Monte Carlo error: the sd of the 100 errors is 0.057 for ``\beta_1`` against an average MCSE of 0.056 (0.027 and 0.026 for ``\beta_2``), and 95 of the 100 errors are within two MCSE.
"

# ╔═╡ 2adf01a2-0c89-4a2d-a025-d93c15181484
md" ### Exercise 12.6: the MCSE of the posterior sd."

# ╔═╡ be0f8ef8-d86f-4d51-8697-976f3e331b52
(brute_force_mcse_sd = std(exact.sd1), mean_computed_mcse_sd = mean(exact.mcse_sd1), mean_sd = mean(exact.sd1), exact_sd = sqrt(7 / 3))

# ╔═╡ cea65ecc-1e28-453d-bc7f-ad5d8ef0b5c1
md"
(a) The brute-force MCSE of ``\text{sd}(\beta_1|y)``, the sd of the 100 repeated estimates (0.037), is close to (b) the average single-fit estimate from `mcse_sd` defined above (0.037).
"

# ╔═╡ 4982c87a-dd5b-4746-8d37-058d1badbec8
md" ### Exercise 12.7: measurement error in a predictor."

# ╔═╡ 6f5e2f7c-49fc-4a68-b358-6f5f8b7d66a0
md"""###### The Stan program with the latent ``x`` (`meas_err`):
```stan
data {
  int<lower=0> N;
  vector[N] x_star;
  vector[N] y;
  real<lower=0> sigma_x_star;
}
parameters {
  real a;
  real b;
  real<lower=0> sigma_y;
  real mu_x;
  real<lower=0> sigma_x;
  vector[N] x;
}
model {
  a ~ normal(0, 5);
  b ~ normal(0, 5);
  sigma_y ~ normal(0, 5);
  mu_x ~ normal(0, 5);
  sigma_x ~ normal(0, 5);
  x ~ normal(mu_x, sigma_x);
  x_star ~ normal(x, sigma_x_star);
  y ~ normal(a + b * x, sigma_y);
}
```
###### The DynamicHMC translation. With 1005 parameters it is sampled with `ad = :ReverseDiff`; the log density is written with vector operations, and the normal log densities of the vectors without their constant terms (as Stan's `~`), which is much faster to differentiate in reverse mode."""

# ╔═╡ 488676ba-7e3e-45d4-aed1-8b15ba2d9071
begin
	# The sum of the normal(mu, sigma) log densities of the elements of y, without the constant
	# (with `dot`: ReverseDiff differentiates it far faster than `sum(abs2, ...)`)
	normal_lpdf_sum(y, mu, sigma::Real) = (r = y .- mu; -dot(r, r) / (2 * sigma^2) - length(y) * log(sigma))
	struct MeasErr
		x_star::Vector{Float64}
		y::Vector{Float64}
		sigma_x_star::Float64
	end
	function (m::MeasErr)(θ)
		(; a, b, sigma_y, mu_x, sigma_x, x) = θ
		logpdf(Normal(0, 5), a) + logpdf(Normal(0, 5), b) + logpdf(Normal(0, 5), sigma_y) +
			logpdf(Normal(0, 5), mu_x) + logpdf(Normal(0, 5), sigma_x) +
			normal_lpdf_sum(x, mu_x, sigma_x) + normal_lpdf_sum(m.x_star, x, m.sigma_x_star) +
			normal_lpdf_sum(m.y, a .+ b .* x, sigma_y)
	end
	t_meas_err(N) = as((a = asℝ, b = asℝ, sigma_y = asℝ₊, mu_x = asℝ, sigma_x = asℝ₊, x = as(Array, N)))
end;

# ╔═╡ 64cda7b6-a27b-4d1c-a981-d7c86c90bc2a
md"
(f) With the latent ``x`` integrated out, ``(x^*_i, y_i)`` is bivariate normal with mean ``(\mu_x, a + b\mu_x)``, variances ``\sigma_x^2 + \sigma_{x^*}^2`` and ``b^2\sigma_x^2 + \sigma_y^2``, and covariance ``b\sigma_x^2``:
"

# ╔═╡ 0164c2b7-d994-4663-9c3c-49a3a73f2925
md"""###### The marginalized Stan program (`meas_err_marg`):
```stan
data {
  int<lower=0> N;
  vector[N] x_star;
  vector[N] y;
  real<lower=0> sigma_x_star;
}
parameters {
  real a;
  real b;
  real<lower=0> sigma_y;
  real mu_x;
  real<lower=0> sigma_x;
}
model {
  a ~ normal(0, 5);
  b ~ normal(0, 5);
  sigma_y ~ normal(0, 5);
  mu_x ~ normal(0, 5);
  sigma_x ~ normal(0, 5);
  {
    matrix[2, 2] S = [[square(sigma_x) + square(sigma_x_star), b * square(sigma_x)],
                      [b * square(sigma_x), square(b * sigma_x) + square(sigma_y)]];
    vector[2] m = [mu_x, a + b * mu_x]';
    for (i in 1:N) [x_star[i], y[i]]' ~ multi_normal(m, S);
  }
}
```
###### The DynamicHMC translation: the bivariate normal log density written out (``\log|S|`` and the quadratic form with the inverse of the ``2 \times 2`` matrix ``S``), without its constant term. The determinant is computed as ``\sigma_x^2\sigma_y^2 + \sigma_{x^*}^2(b^2\sigma_x^2 + \sigma_y^2)``: the same value as ``S_{11}S_{22} - S_{12}^2``, but it cannot become negative by rounding when ``b\sigma_x`` is huge, as it can during warmup."""

# ╔═╡ 1dc78262-379d-47cd-a9d9-6cefc676482d
begin
	struct MeasErrMarg
		x_star::Vector{Float64}
		y::Vector{Float64}
		sigma_x_star::Float64
	end
	function (m::MeasErrMarg)(θ)
		(; a, b, sigma_y, mu_x, sigma_x) = θ
		s11 = sigma_x^2 + m.sigma_x_star^2
		s12 = b * sigma_x^2
		s22 = (b * sigma_x)^2 + sigma_y^2
		detS = sigma_x^2 * sigma_y^2 + m.sigma_x_star^2 * s22     # = s11 * s22 - s12^2, without cancellation
		d1 = m.x_star .- mu_x
		d2 = m.y .- (a + b * mu_x)
		q = sum(@. s22 * d1^2 - 2 * s12 * d1 * d2 + s11 * d2^2) / detS
		logpdf(Normal(0, 5), a) + logpdf(Normal(0, 5), b) + logpdf(Normal(0, 5), sigma_y) +
			logpdf(Normal(0, 5), mu_x) + logpdf(Normal(0, 5), sigma_x) -
			length(m.y) * log(detS) / 2 - q / 2
	end
	t_meas_err_marg = as((a = asℝ, b = asℝ, sigma_y = asℝ₊, mu_x = asℝ, sigma_x = asℝ₊))
end;

# ╔═╡ 882419c6-91b4-4ae3-8361-fdcdf94a17b8
begin
	function me_data(σs; n = 1000, seed = 14)
		rng = Xoshiro(seed)
		x = 10 .* rand(rng, n) .- 5
		(N = n, x_star = x .+ σs .* randn(rng, n), y = 0.2 .+ 0.3 .* x .+ 0.5 .* randn(rng, n), sigma_x_star = σs)
	end
	me_levels = [1.0, 2.0, 5.0, 10.0, 20.0]
	me_fits = Dict(map(me_levels) do σs
		d = me_data(σs)
		r1 = dhmc_sample(MeasErr(d.x_star, d.y, σs), t_meas_err(d.N); rng = Xoshiro(14), ad = :ReverseDiff)
		r2 = dhmc_sample(MeasErrMarg(d.x_star, d.y, σs), t_meas_err_marg; rng = Xoshiro(14))
		σs => (latent = r1, marginalized = r2)
	end)
	me_results = vcat(map(me_levels) do σs
		vcat(insertcols!(diagnostics(me_fits[σs].latent, ["b", "sigma_y"]), 1, :sigma_x_star => σs, :model => "latent x"),
			insertcols!(diagnostics(me_fits[σs].marginalized, ["b", "sigma_y"]), 1, :sigma_x_star => σs, :model => "marginalized"))
	end...)
end

# ╔═╡ 1ef1f791-fe65-4eee-81d7-ad0fdfc769f5
md"
(c, d) With ``\sigma_{x^*} = 1`` or 2 the latent-variable model recovers ``a = 0.2``, ``b = 0.3``, ``\sigma_y = 0.5``. (e) As ``\sigma_{x^*}`` grows, each latent ``x_i`` is informed less by ``x^*_i`` and more by ``y_i``, through ``b``: the posterior of ``\sigma_y`` and the 1000 latent ``x_i`` becomes funnel-like (when ``\sigma_y`` is small the ``x_i`` are pinned to ``(y_i - a)/b``), and mixing degrades. (f) Integrating out ``x`` removes the 1000 latent parameters and the funnel; the marginalized model mixes well at all noise levels. With large ``\sigma_{x^*}`` the data say little about ``\sigma_y``. Both models also drift away from ``b = 0.3`` for large ``\sigma_{x^*}``: the latent ``x`` were drawn from a uniform distribution, but the model assumes a normal one, and the more the inference relies on that population model, the more the misspecification shows.

In this run (1000 draws per chain, all latent fits together about 66 s with ReverseDiff) DynamicHMC shows this as Stan does: the latent model has ``\hat{R}(\sigma_y)`` 1.00 and 1.01 at ``\sigma_{x^*} = 1, 2``, but 1.48, 2.00 and 2.09 at ``\sigma_{x^*} = 5, 10, 20`` (bulk ESS 5–8, 12, 14 and 355 divergent transitions), against Stan's 1.66, 1.84 and 1.79 (ESS about 6). The marginalized model has ``\hat{R} \le 1.03`` everywhere, with a few divergent transitions (13–19) at the larger noise levels in both samplers.
"

# ╔═╡ 5052b1be-9c21-4ef7-b412-968919074822
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl with the data and seeds of the CmdStan notebook, and the DynamicHMC posteriors side by side (`z`: difference of the means in Stan posterior sds). Set `BWP_STAN=true` (and have a CmdStan installation) to run it.

###### Where |z| is not meaningful: `logit_x_sep_flat` (exercise 12.1(a), complete separation with flat priors) has an improper posterior; both samplers wander along the ridge (DynamicHMC 2879, Stan 3716 divergent transitions) and their means (``b`` in the thousands) are arbitrary, so |z| 0.21 says nothing. The latent-variable `meas_err_5`, `meas_err_10` and `meas_err_20` fits are not converged in either sampler (``\hat{R}`` up to 2, ESS about 6, see above), so their |z| (up to 1.1) only compares two non-converged runs; the marginalized versions of the same posteriors agree (|z| ≤ 0.103 at 5 and 10, the 0.103 for ``b`` at 5 with a tail ESS of 122). `meas_err_marg_20` has |z| up to 0.58 for ``b``: its posterior of ``b`` has a long right tail (sd 0.65 vs 0.24, tail ESS 27 for DynamicHMC) that neither sampler explores well with 1000 draws. All other fits agree within |z| < 0.1."

# ╔═╡ e610d169-2ed6-4e30-81a0-0ff1509219bb
stan_logit_x = "
data {
  int<lower=0> N;
  vector[N] x;
  array[N] int<lower=0, upper=1> y;
  int<lower=0, upper=2> prior;   // 0: flat, 1: normal(0, 100) on b, 2: cauchy(0, 0.001) on b
}
parameters {
  real a;
  real b;
}
model {
  if (prior == 1) b ~ normal(0, 100);
  if (prior == 2) b ~ cauchy(0, 0.001);
  y ~ bernoulli_logit(a + b * x);
}
";

# ╔═╡ 7505487a-d8d8-4057-aaea-ecaf9a7cccce
stan_recip = "
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real<lower=0> a;
  real<lower=0> b;
  real<lower=0> sigma;
}
model {
  a ~ normal(0, 1);
  b ~ normal(0, 1);
  y ~ normal(1 ./ (a + b * x), sigma);
}
";

# ╔═╡ 2610d87b-a6ea-4749-b8c6-1a464282bb8a
stan_exact_lm = "
transformed data {
  matrix[3, 2] X = [[1, 1, 1], [1, 2, 3]]';
  vector[3] y = [0, 15, 15]';
}
parameters {
  vector[2] beta;
}
model {
  y ~ normal(X * beta, 1);
}
generated quantities {
  vector[2] beta_hat = inverse(X' * X) * X' * y;
  matrix[2, 2] beta_cov = inverse(X' * X);
}
";

# ╔═╡ 3d777e6f-bc68-4872-99de-06af3ea355ab
stan_meas_err = "
data {
  int<lower=0> N;
  vector[N] x_star;
  vector[N] y;
  real<lower=0> sigma_x_star;
}
parameters {
  real a;
  real b;
  real<lower=0> sigma_y;
  real mu_x;
  real<lower=0> sigma_x;
  vector[N] x;
}
model {
  a ~ normal(0, 5);
  b ~ normal(0, 5);
  sigma_y ~ normal(0, 5);
  mu_x ~ normal(0, 5);
  sigma_x ~ normal(0, 5);
  x ~ normal(mu_x, sigma_x);
  x_star ~ normal(x, sigma_x_star);
  y ~ normal(a + b * x, sigma_y);
}
";

# ╔═╡ 01ba36bd-81a7-4e85-95b1-f33ff95a257d
stan_meas_err_marg = "
data {
  int<lower=0> N;
  vector[N] x_star;
  vector[N] y;
  real<lower=0> sigma_x_star;
}
parameters {
  real a;
  real b;
  real<lower=0> sigma_y;
  real mu_x;
  real<lower=0> sigma_x;
}
model {
  a ~ normal(0, 5);
  b ~ normal(0, 5);
  sigma_y ~ normal(0, 5);
  mu_x ~ normal(0, 5);
  sigma_x ~ normal(0, 5);
  {
    matrix[2, 2] S = [[square(sigma_x) + square(sigma_x_star), b * square(sigma_x)],
                      [b * square(sigma_x), square(b * sigma_x) + square(sigma_y)]];
    vector[2] m = [mu_x, a + b * mu_x]';
    for (i in 1:N) [x_star[i], y[i]]' ~ multi_normal(m, S);
  }
}
";

# ╔═╡ 6014975b-f603-44b3-b4e3-38c43a47cbf7
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 8f2074e0-24a8-455d-9683-62d5db9ad99d
if compare_stan
	using CmdStan
end

# ╔═╡ 100adfa9-958f-41f4-b2c2-cf64faccb186
if compare_stan
	res_121a = compare_with_stan("logit_x_sep_flat", stan_logit_x, (N = 100, x = x100, y = y_sep, prior = 0), post_121a; seed = 12)
	res_121b = compare_with_stan("logit_x_alt_cauchy", stan_logit_x, (N = 100, x = x100, y = y_alt, prior = 2), post_121b; seed = 12)
	res_121c = compare_with_stan("logit_x_alt_flat", stan_logit_x, (N = 100, x = x100, y = y_alt, prior = 0), post_121c; seed = 12)
	vcat(res_121a.comparison, res_121b.comparison, res_121c.comparison)
end

# ╔═╡ cfcc8c0f-6175-440e-8423-4f1d00fa1eaa
if compare_stan
	res_recip = compare_with_stan("recip", stan_recip, d_recip, post_recip; seed = 13)
	res_recip_d = [compare_with_stan("recip_$(a)_$(b)_$(σ)", stan_recip, recip_data(a, b, σ), posterior_df(r); seed = 13)
		for (r, (a, b, σ)) in zip(r_recip_d, recip_settings)]
	vcat(res_recip.comparison, [res.comparison for res in res_recip_d]...)
end

# ╔═╡ 28ca4b78-66de-4257-b17d-dc7ffb4c8460
if compare_stan
	let
		opt = DataFrame(stan(res_recip.model, Optimize(); data = d_recip, seed = 13))
		DataFrame(parameter = ["a", "b", "sigma"], dhmc_quap = opt_recip.mode, stan_optimize = [opt.a[1], opt.b[1], opt.sigma[1]])
	end
end

# ╔═╡ 4e7f71c9-d0d2-4611-bb44-1f501f3d976b
if compare_stan
	res_exact = compare_with_stan("exact_lm", stan_exact_lm, (;), posterior_df(exact_runs[1]); seed = 1001)
	res_exact.comparison
end

# ╔═╡ 142e3b20-e0bc-4717-a36c-a61e9b8cf72e
if compare_stan
	res_me = Dict(σs => (latent = compare_with_stan("meas_err_$(Int(σs))", stan_meas_err, me_data(σs), posterior_df(me_fits[σs].latent);
			seed = 14, params = ["a", "b", "sigma_y", "mu_x", "sigma_x"]),
		marginalized = compare_with_stan("meas_err_marg_$(Int(σs))", stan_meas_err_marg, me_data(σs), posterior_df(me_fits[σs].marginalized); seed = 14))
		for σs in me_levels)
	vcat([vcat(res_me[σs].latent.comparison, res_me[σs].marginalized.comparison) for σs in me_levels]...)
end

# ╔═╡ 80d5048e-c574-4a4c-81d9-55ad5a5d6c1b
if compare_stan
	stan_comparison = vcat(res_121a.comparison, res_121b.comparison, res_121c.comparison, res_recip.comparison,
		[res.comparison for res in res_recip_d]..., res_exact.comparison,
		[vcat(res_me[σs].latent.comparison, res_me[σs].marginalized.comparison) for σs in me_levels]...; cols = :union)
end

# ╔═╡ 64cb34d4-2a69-4c89-b404-ccc8fa2e627c
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ 643d5d62-7b21-4e42-b4cd-415614799416
if compare_stan
	stan_timing = DataFrame(vcat([res_121a.timing, res_121b.timing, res_121c.timing, res_recip.timing],
		[res.timing for res in res_recip_d], [res_exact.timing],
		[res_me[σs][k].timing for σs in me_levels for k in (:latent, :marginalized)]))
end

# ╔═╡ Cell order:
# ╠═86f7ae06-dc80-41ee-96da-99e17c0def16
# ╠═4436ab9a-3c3a-4a10-889d-ee6a7a09c7f9
# ╠═54323e30-6197-444b-8849-6178223281ee
# ╟─97ef2122-0a14-4e25-a503-88d8093e37bc
# ╟─589d1f60-7827-4aac-a0c8-9a294c53d07c
# ╠═c7420cde-3c44-423a-a568-54bb2f854799
# ╟─215b5e7f-ad4e-4df5-b28b-dac8d94b7d83
# ╠═b8231608-7e57-4962-9fc3-1e619fdaab63
# ╟─0bb61a39-5386-4c55-9aec-db656789fbe6
# ╟─84780611-9f3c-4ef8-b4ff-a6354a93f3a1
# ╠═a6d3938f-5696-49de-91e3-3785b3abb16c
# ╠═3a5e5509-b655-40e2-acdc-d14a89540b47
# ╟─9ec508bf-d367-40c1-ae38-7d52df39e61d
# ╟─35a4f4dd-e566-4544-837c-8aae7e259e3c
# ╟─d07acb24-dc94-48d4-96f1-15cf82413f46
# ╠═b6638bc0-a255-47f6-98f8-a1557e325ccb
# ╟─05503ba6-54fa-4065-a8c2-ad00ec3cf632
# ╠═738662c3-e6c2-442e-ab06-4cf123977cde
# ╠═3e6f5c63-0588-496c-875d-efbd940835bd
# ╟─ebc2ac4b-705f-4c8f-a15e-3430aac334e6
# ╠═408f1c45-c26f-48a8-a413-305985dd3c89
# ╟─ce21dfa8-1bbb-4f28-97a3-054ea90ddc08
# ╠═9b7e9286-6ac2-4457-a7f4-9de54af97bae
# ╟─a8206fd9-3ffb-4532-bc5a-c8690d0b66b1
# ╟─86503814-9c04-4dde-b9b2-b8753d2ec962
# ╟─12831985-d366-4721-983a-5ae0789eb3a4
# ╠═2f311ad6-ba5a-45a3-b1c0-4227eacc436f
# ╟─5fabbdce-d932-41a7-b761-61e7899d0d10
# ╟─f2e83e51-b1a1-4bfd-b80e-c513cf0db2e5
# ╠═b886f88e-6ede-4af3-b56b-d3d07da138b5
# ╠═2a8433bf-5da7-4e97-94b4-e78d4b527ac2
# ╟─a6978b03-fa55-480c-980e-a99e670c8d5b
# ╠═a3c5fa7e-d605-4e77-93b0-977311c9140e
# ╟─b456d01f-e91a-42b9-b9e3-e084e3941e2f
# ╟─2adf01a2-0c89-4a2d-a025-d93c15181484
# ╠═be0f8ef8-d86f-4d51-8697-976f3e331b52
# ╟─cea65ecc-1e28-453d-bc7f-ad5d8ef0b5c1
# ╟─4982c87a-dd5b-4746-8d37-058d1badbec8
# ╟─6f5e2f7c-49fc-4a68-b358-6f5f8b7d66a0
# ╠═488676ba-7e3e-45d4-aed1-8b15ba2d9071
# ╟─64cda7b6-a27b-4d1c-a981-d7c86c90bc2a
# ╟─0164c2b7-d994-4663-9c3c-49a3a73f2925
# ╠═1dc78262-379d-47cd-a9d9-6cefc676482d
# ╠═882419c6-91b4-4ae3-8361-fdcdf94a17b8
# ╟─1ef1f791-fe65-4eee-81d7-ad0fdfc769f5
# ╟─5052b1be-9c21-4ef7-b412-968919074822
# ╠═e610d169-2ed6-4e30-81a0-0ff1509219bb
# ╠═7505487a-d8d8-4057-aaea-ecaf9a7cccce
# ╠═2610d87b-a6ea-4749-b8c6-1a464282bb8a
# ╠═3d777e6f-bc68-4872-99de-06af3ea355ab
# ╠═01ba36bd-81a7-4e85-95b1-f33ff95a257d
# ╠═6014975b-f603-44b3-b4e3-38c43a47cbf7
# ╠═8f2074e0-24a8-455d-9683-62d5db9ad99d
# ╠═100adfa9-958f-41f4-b2c2-cf64faccb186
# ╠═cfcc8c0f-6175-440e-8423-4f1d00fa1eaa
# ╠═28ca4b78-66de-4257-b17d-dc7ffb4c8460
# ╠═4e7f71c9-d0d2-4611-bb44-1f501f3d976b
# ╠═142e3b20-e0bc-4717-a36c-a61e9b8cf72e
# ╠═80d5048e-c574-4a4c-81d9-55ad5a5d6c1b
# ╟─64cb34d4-2a69-4c89-b404-ccc8fa2e627c
# ╠═643d5d62-7b21-4e42-b4cd-415614799416
