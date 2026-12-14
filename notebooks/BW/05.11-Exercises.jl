### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ ce1eb850-9624-4738-9d1e-bca8c9d8e35a
using Pkg

# ╔═╡ 12e26854-8a18-4d78-8639-179cf182f7e6
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 7c668a3f-1c19-4907-9167-3f70e281c1bd
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ a51636a3-609b-4011-b309-6768ad2effc0
md" ## Chapter 5.11 - Building statistical models: exercises."

# ╔═╡ 0a74dd34-0f77-4e39-9409-83ad8e481e5d
md" ##### Set page layout for notebook."

# ╔═╡ 9e93624f-65c2-41e4-99aa-77b6103e933f
notebook_layout()

# ╔═╡ 56055bb9-9213-4162-90cd-1c833f2fb241
md"""
Worked versions of three exercises from Section 5.11: the joint distribution implied by two `~` statements (5.2), rounded measurements (5.8), and the beta-blocker experiment (5.13). These are not in the book's code.

The Stan programs of the CmdStan notebook are shown as Stan code, each followed by its DynamicHMC.jl translation. The Stan programs themselves run in the comparison section at the end of the notebook (set `BWP_STAN=true`).
"""

# ╔═╡ 302db482-3ea9-44b2-8aeb-135ac3834aab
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

# ╔═╡ 32bc1bc3-8772-40e5-b2e3-fccecd8d269a
md" ### Exercise 5.2: two conditional-looking statements."

# ╔═╡ afbf2877-3904-47c6-add8-5c688b1c2ef3
md"
The program adds ``-\frac{1}{2}(x - y/2)^2 - \frac{1}{2}(y - x/2)^2`` to the target. Expanding, the log density is ``-\frac{1}{2}(1.25 x^2 - 2 x y + 1.25 y^2)``: a bivariate normal with mean 0 and precision matrix ``\begin{pmatrix} 1.25 & -1 \\ -1 & 1.25 \end{pmatrix}``, so the covariance matrix is its inverse.
"

# ╔═╡ bab3fedf-7e37-4d66-9ea3-84cc64028502
Σ_analytic = inv([1.25 -1.0; -1.0 1.25])

# ╔═╡ a4ebb158-1d29-4d00-a537-0190be96be76
md"""
```stan
parameters {
  real x, y;
}
model {
  x ~ normal(0.5 * y, 1);
  y ~ normal(0.5 * x, 1);
}
```
"""

# ╔═╡ 328c1873-660b-4263-a4e5-546bd41c17e4
begin
	struct TwoStatements end
	(m::TwoStatements)(θ) = logpdf(Normal(0.5 * θ.y, 1), θ.x) + logpdf(Normal(0.5 * θ.x, 1), θ.y)
	t_two_statements = as((x = asℝ, y = asℝ))
end;

# ╔═╡ 778a7f4a-94ab-4ead-a4bc-1b373314776f
begin
	post_xy = posterior_df(dhmc_sample(TwoStatements(), t_two_statements; ndraws = 5000, rng = Xoshiro(1)))
	(mean = [mean(post_xy.x), mean(post_xy.y)], covariance = cov([post_xy.x post_xy.y]))
end

# ╔═╡ ecd127a5-da70-40e0-a254-4cf4c646f6b7
md"
(c) A joint distribution with conditionals ``x|y \sim \text{normal}(0.5 y, 1)`` and ``y|x \sim \text{normal}(0.5 x, 1)`` exists, but it is a different one: a bivariate normal with variances ``v`` and correlation ``\rho`` has conditional slope ``\rho = 0.5`` and conditional variance ``v(1 - \rho^2) = 1``, so ``v = 4/3`` and the covariance is ``2/3``. The Stan program multiplies the two conditional densities, which does not give a joint density whose conditionals are those densities. A Gibbs sampler that draws from the two conditionals in turn finds the compatible joint distribution:
"

# ╔═╡ 758a8e92-3778-481a-a403-1922a0356256
let
	rng = Xoshiro(2)
	x, y = 0.0, 0.0
	draws = zeros(100_000, 2)
	for i in 1:100_000
		x = 0.5y + randn(rng)
		y = 0.5x + randn(rng)
		draws[i, :] .= (x, y)
	end
	(gibbs_covariance = cov(draws), compatible_joint = [4/3 2/3; 2/3 4/3])
end

# ╔═╡ 6365f6c0-c657-4b92-847f-0cbe55713269
md" ### Exercise 5.8: rounded measurements."

# ╔═╡ 390344bf-fcd7-464d-9935-dfb93dbaff8f
md"
Five weighings of an object of 70.33 kg on a scale with measurement sd 0.04 kg, recorded to the nearest 0.1 kg. Priors: ``\mu \sim \text{normal}(50, 25)`` (pretty sure below 100 kg) and ``\sigma \sim \text{normal}^+(0, 0.5)`` (measurement variability below 1 kg). The rounding model gives each recorded value ``y`` the probability that the unrounded measurement falls in ``(y - 0.05, y + 0.05)``; its generated quantities predict 5 more recorded measurements.
"

# ╔═╡ 57ad82ee-ca01-4c53-b28f-c4ed3fd2983d
y_rounded = let rng = Xoshiro(3)
	round.(70.33 .+ 0.04 .* randn(rng, 5); digits = 1)
end

# ╔═╡ fe5f5b74-ad35-46a4-adea-7e21dca798ea
md"""
```stan
data {
  int<lower=1> N;
  vector[N] y;
}
parameters {
  real<lower=0> mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(50, 25);
  sigma ~ normal(0, 0.5);
  y ~ normal(mu, sigma);
}
```
"""

# ╔═╡ 12affab7-467e-4db8-a1c4-480d40924ad1
begin
	struct Exact
		y::Vector{Float64}
	end
	(m::Exact)(θ) = logpdf(Normal(50, 25), θ.mu) + logpdf(Normal(0, 0.5), θ.sigma) +
		loglikelihood(Normal(θ.mu, θ.sigma), m.y)
	t_weights = as((mu = asℝ₊, sigma = asℝ₊))
end;

# ╔═╡ 73ad293d-a03a-4174-a638-19a397bbb39e
md"
In the DynamicHMC translation of the rounding model, Stan's `log_diff_exp(a, b)` is ``a + \log(1 - e^{b - a})`` (`log1mexp`), with `normal_lcdf` as `logcdf`. For a recorded value above ``\mu`` the same probability is computed from the upper tail (`logccdf`): far in the tail, as at a random starting point with ``\mu`` near 1, both `logcdf` values round to 0 and their difference to ``-\infty``. The generated quantities `y_pred` are drawn from the posterior draws below; Stan's `Sample(delta = 0.95)` becomes a target acceptance rate of 0.95 in the warmup stages.
"

# ╔═╡ de37daa1-a0f1-4cc7-9b3d-f5235cf3fe6c
md"""
```stan
data {
  int<lower=1> N;
  vector[N] y;
}
parameters {
  real<lower=0> mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(50, 25);
  sigma ~ normal(0, 0.5);
  for (n in 1:N)
    target += log_diff_exp(normal_lcdf(y[n] + 0.05 | mu, sigma),
                           normal_lcdf(y[n] - 0.05 | mu, sigma));
}
generated quantities {
  array[5] real y_pred;
  for (i in 1:5)
    y_pred[i] = round(10 * normal_rng(mu, sigma)) / 10;
}
```
"""

# ╔═╡ d4d39a29-1578-432d-8441-62bd186402d0
begin
	struct Rounded
		y::Vector{Float64}
	end
	function (m::Rounded)(θ)
		(; mu, sigma) = θ
		lp = logpdf(Normal(50, 25), mu) + logpdf(Normal(0, 0.5), sigma)
		for yn in m.y
			# log Pr(yn - 0.05 < y < yn + 0.05); above mu through the upper tail
			# (logccdf), where both lcdf values round to 0
			a, b = yn <= mu ?
				(logcdf(Normal(mu, sigma), yn + 0.05), logcdf(Normal(mu, sigma), yn - 0.05)) :
				(logccdf(Normal(mu, sigma), yn - 0.05), logccdf(Normal(mu, sigma), yn + 0.05))
			lp += a + log1mexp(b - a)
		end
		lp
	end
end;

# ╔═╡ 7e6ce05d-4cb2-466e-bd77-f5a822c772b9
begin
	data_rounded = (N = 5, y = y_rounded)
	post_exact = posterior_df(dhmc_sample(Exact(y_rounded), t_weights; rng = Xoshiro(1)))
	post_rounded = posterior_df(dhmc_sample(Rounded(y_rounded), t_weights; rng = Xoshiro(1),
		warmup_stages = default_warmup_stages(; stepsize_adaptation = DualAveraging(δ = 0.95))))
	vcat(insertcols!(post_summary(post_exact, [:mu, :sigma])[:, [:name, :Mean, Symbol("5%"), Symbol("95%")]], 1, :model => "treated as exact"),
		insertcols!(post_summary(post_rounded, [:mu, :sigma])[:, [:name, :Mean, Symbol("5%"), Symbol("95%")]], 1, :model => "rounding modeled"))
end

# ╔═╡ 08abbe72-7ac6-4ef0-a988-f9c1c43a71f0
md"
The true ``\sigma`` is 0.04. Treating the rounded values as exact counts the rounding error (sd ``0.1/\sqrt{12} \approx 0.03``) as measurement variation; the rounding model's estimate of ``\sigma`` is smaller and its interval reaches lower. Had all five recorded values been equal, the exact model would break down: its posterior would pile up at ``\sigma = 0``. Predicted recorded values from the rounding model (Stan's `y_pred`, drawn for each posterior draw):
"

# ╔═╡ a450c776-828f-48dd-a8a9-af5870e8e974
y_pred = let rng = Xoshiro(4)
	[round(10 * rand(rng, Normal(post_rounded.mu[d], post_rounded.sigma[d]))) / 10 for d in 1:nrow(post_rounded), i in 1:5]
end;

# ╔═╡ 8a233156-ae86-4c21-9833-49fbe8c09c5a
countmap(round.(vec(y_pred); digits = 1))

# ╔═╡ 5b48f99a-1017-400c-ae77-6bf72bb8401a
md" ### Exercise 5.13: beta-blockers."

# ╔═╡ 2e8151d3-5c78-4073-a011-1816d5a058ed
md"
43 of 364 patients died in the control group and 27 of 391 in the treatment group. Independent beta priors on the two death probabilities, and the odds ratio ``(p_1/(1-p_1)) / (p_0/(1-p_0))`` in the generated quantities. In the DynamicHMC translation `Binomial` gets `check_args = false`, as warmup can round a probability to 0 or 1; the odds ratio is computed from the draws.
"

# ╔═╡ 5cafc15e-72d1-4466-9320-0a81bdaa4299
md"""
```stan
data {
  int<lower=0> n0, y0, n1, y1;
  real<lower=0> alpha, beta;
}
parameters {
  real<lower=0, upper=1> p0, p1;
}
model {
  p0 ~ beta(alpha, beta);
  p1 ~ beta(alpha, beta);
  y0 ~ binomial(n0, p0);
  y1 ~ binomial(n1, p1);
}
generated quantities {
  real odds_ratio = (p1 / (1 - p1)) / (p0 / (1 - p0));
}
```
"""

# ╔═╡ 67da9fef-8b23-40b8-8ae7-a2cb6cd1fade
begin
	struct BetaBlockers
		n0::Int
		y0::Int
		n1::Int
		y1::Int
		alpha::Float64
		beta::Float64
	end
	(m::BetaBlockers)(θ) = logpdf(Beta(m.alpha, m.beta), θ.p0) + logpdf(Beta(m.alpha, m.beta), θ.p1) +
		logpdf(Binomial(m.n0, θ.p0; check_args = false), m.y0) +
		logpdf(Binomial(m.n1, θ.p1; check_args = false), m.y1)
	t_beta_blockers = as((p0 = as𝕀, p1 = as𝕀))
end;

# ╔═╡ 682d3896-997f-40b9-9486-b81779e2ea67
begin
	priors = ["uniform, beta(1, 1)" => (1.0, 1.0), "Jeffreys, beta(0.5, 0.5)" => (0.5, 0.5),
		"informative, beta(2, 18): mean 0.1" => (2.0, 18.0), "strong, beta(10, 10): mean 0.5" => (10.0, 10.0)]
	data_beta_blockers = [(n0 = 364, y0 = 43, n1 = 391, y1 = 27, alpha = a, beta = b) for (_, (a, b)) in priors]
	post_beta_blockers = map(data_beta_blockers) do d
		post = posterior_df(dhmc_sample(BetaBlockers(d.n0, d.y0, d.n1, d.y1, d.alpha, d.beta), t_beta_blockers;
			rng = Xoshiro(1)))
		post.odds_ratio = (post.p1 ./ (1 .- post.p1)) ./ (post.p0 ./ (1 .- post.p0))
		post
	end
	DataFrame(map(zip(first.(priors), post_beta_blockers)) do (name, post)
		or = post.odds_ratio
		(prior = name, median_OR = median(or), q025 = quantile(or, 0.025), q975 = quantile(or, 0.975), pr_OR_below_1 = mean(or .< 1))
	end)
end

# ╔═╡ dd982976-eb82-4f6e-9213-ac0479f19bb4
md"
With several hundred patients per group the inference hardly depends on reasonable priors: the odds ratio is about 0.55, with a 95% interval of roughly 0.33 to 0.9. Only a prior that is both strong and far from the data (a death rate around 50%) moves it noticeably.
"

# ╔═╡ 2cba5b04-27f3-4422-94ca-19323ac9026b
md" ### Comparison with Stan.

###### The Stan programs of this notebook, run with CmdStan.jl with the same data and seeds, and both posteriors side by side (`z` is the difference of the means in units of Stan's posterior sd). Set `BWP_STAN=true` (and have a CmdStan installation) to run them. The beta-blocker program is compared for each of the four priors."

# ╔═╡ 256ae944-83b7-4a8c-996c-e70c331ffdd6
stan_two_statements = "
parameters {
  real x, y;
}
model {
  x ~ normal(0.5 * y, 1);
  y ~ normal(0.5 * x, 1);
}
";

# ╔═╡ e5729eb0-8a2a-42a8-b6ce-f5218c59fd9e
stan_exact = "
data {
  int<lower=1> N;
  vector[N] y;
}
parameters {
  real<lower=0> mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(50, 25);
  sigma ~ normal(0, 0.5);
  y ~ normal(mu, sigma);
}
";

# ╔═╡ 14bab71c-6c41-459b-a7bf-ef2a50cb861f
stan_rounded = "
data {
  int<lower=1> N;
  vector[N] y;
}
parameters {
  real<lower=0> mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(50, 25);
  sigma ~ normal(0, 0.5);
  for (n in 1:N)
    target += log_diff_exp(normal_lcdf(y[n] + 0.05 | mu, sigma),
                           normal_lcdf(y[n] - 0.05 | mu, sigma));
}
generated quantities {
  array[5] real y_pred;
  for (i in 1:5)
    y_pred[i] = round(10 * normal_rng(mu, sigma)) / 10;
}
";

# ╔═╡ e097e4b5-084d-442c-a877-0aa0f4faf137
stan_beta_blockers = "
data {
  int<lower=0> n0, y0, n1, y1;
  real<lower=0> alpha, beta;
}
parameters {
  real<lower=0, upper=1> p0, p1;
}
model {
  p0 ~ beta(alpha, beta);
  p1 ~ beta(alpha, beta);
  y0 ~ binomial(n0, p0);
  y1 ~ binomial(n1, p1);
}
generated quantities {
  real odds_ratio = (p1 / (1 - p1)) / (p0 / (1 - p0));
}
";

# ╔═╡ a944e2e4-6bc4-4756-8f5a-0bdbdffd4024
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ ee28c411-bcf3-4131-8e93-66aa931298aa
if compare_stan
	using CmdStan
end

# ╔═╡ 3644b325-459e-4d17-b18f-b95e5ccb198c
if compare_stan
	res_two_statements = compare_with_stan("two_statements", stan_two_statements, nothing, post_xy;
		method = Sample(; num_samples = 5000), seed = 1)
	res_two_statements.comparison
end

# ╔═╡ 0f8ca4a4-1a3e-499a-a5e7-5b38765e02bd
if compare_stan
	res_exact = compare_with_stan("exact", stan_exact, data_rounded, post_exact; seed = 1)
	res_rounded = compare_with_stan("rounded", stan_rounded, data_rounded, post_rounded;
		method = Sample(; delta = 0.95), seed = 1)
	vcat(res_exact.comparison, res_rounded.comparison)
end

# ╔═╡ ce98e14b-8d89-4490-91e7-9c0ca24e3e71
if compare_stan
	res_beta_blockers = [compare_with_stan("beta_blockers_prior$i", stan_beta_blockers, data_beta_blockers[i],
		post_beta_blockers[i]; seed = 1) for i in eachindex(data_beta_blockers)]
	vcat([r.comparison for r in res_beta_blockers]...)
end

# ╔═╡ 4dfa0150-5e28-4938-8008-a796507cd3b8
if compare_stan
	stan_comparison = vcat(res_two_statements.comparison, res_exact.comparison, res_rounded.comparison,
		[r.comparison for r in res_beta_blockers]...; cols = :union)
end

# ╔═╡ 3dd600d4-1a36-4040-856b-f39ec93bffd6
md"
###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another; the first run of a model includes Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`), and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable).
"

# ╔═╡ 3099f8ce-32a3-44a6-af9f-806ce4451850
if compare_stan
	stan_timing = DataFrame([res_two_statements.timing, res_exact.timing, res_rounded.timing,
		[r.timing for r in res_beta_blockers]...])
end

# ╔═╡ Cell order:
# ╠═ce1eb850-9624-4738-9d1e-bca8c9d8e35a
# ╠═12e26854-8a18-4d78-8639-179cf182f7e6
# ╠═7c668a3f-1c19-4907-9167-3f70e281c1bd
# ╟─a51636a3-609b-4011-b309-6768ad2effc0
# ╟─0a74dd34-0f77-4e39-9409-83ad8e481e5d
# ╠═9e93624f-65c2-41e4-99aa-77b6103e933f
# ╟─56055bb9-9213-4162-90cd-1c833f2fb241
# ╠═302db482-3ea9-44b2-8aeb-135ac3834aab
# ╟─32bc1bc3-8772-40e5-b2e3-fccecd8d269a
# ╟─afbf2877-3904-47c6-add8-5c688b1c2ef3
# ╠═bab3fedf-7e37-4d66-9ea3-84cc64028502
# ╟─a4ebb158-1d29-4d00-a537-0190be96be76
# ╠═328c1873-660b-4263-a4e5-546bd41c17e4
# ╠═778a7f4a-94ab-4ead-a4bc-1b373314776f
# ╟─ecd127a5-da70-40e0-a254-4cf4c646f6b7
# ╠═758a8e92-3778-481a-a403-1922a0356256
# ╟─6365f6c0-c657-4b92-847f-0cbe55713269
# ╟─390344bf-fcd7-464d-9935-dfb93dbaff8f
# ╠═57ad82ee-ca01-4c53-b28f-c4ed3fd2983d
# ╟─fe5f5b74-ad35-46a4-adea-7e21dca798ea
# ╠═12affab7-467e-4db8-a1c4-480d40924ad1
# ╟─73ad293d-a03a-4174-a638-19a397bbb39e
# ╟─de37daa1-a0f1-4cc7-9b3d-f5235cf3fe6c
# ╠═d4d39a29-1578-432d-8441-62bd186402d0
# ╠═7e6ce05d-4cb2-466e-bd77-f5a822c772b9
# ╟─08abbe72-7ac6-4ef0-a988-f9c1c43a71f0
# ╠═a450c776-828f-48dd-a8a9-af5870e8e974
# ╠═8a233156-ae86-4c21-9833-49fbe8c09c5a
# ╟─5b48f99a-1017-400c-ae77-6bf72bb8401a
# ╟─2e8151d3-5c78-4073-a011-1816d5a058ed
# ╟─5cafc15e-72d1-4466-9320-0a81bdaa4299
# ╠═67da9fef-8b23-40b8-8ae7-a2cb6cd1fade
# ╠═682d3896-997f-40b9-9486-b81779e2ea67
# ╟─dd982976-eb82-4f6e-9213-ac0479f19bb4
# ╟─2cba5b04-27f3-4422-94ca-19323ac9026b
# ╠═256ae944-83b7-4a8c-996c-e70c331ffdd6
# ╠═e5729eb0-8a2a-42a8-b6ce-f5218c59fd9e
# ╠═14bab71c-6c41-459b-a7bf-ef2a50cb861f
# ╠═e097e4b5-084d-442c-a877-0aa0f4faf137
# ╠═a944e2e4-6bc4-4756-8f5a-0bdbdffd4024
# ╠═ee28c411-bcf3-4131-8e93-66aa931298aa
# ╠═3644b325-459e-4d17-b18f-b95e5ccb198c
# ╠═0f8ca4a4-1a3e-499a-a5e7-5b38765e02bd
# ╠═ce98e14b-8d89-4490-91e7-9c0ca24e3e71
# ╠═4dfa0150-5e28-4938-8008-a796507cd3b8
# ╟─3dd600d4-1a36-4040-856b-f39ec93bffd6
# ╠═3099f8ce-32a3-44a6-af9f-806ce4451850
