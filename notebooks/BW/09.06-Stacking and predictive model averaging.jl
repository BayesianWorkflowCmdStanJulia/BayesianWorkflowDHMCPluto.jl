### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ b5be2afe-3166-44c5-b40e-7f76b7b6e2e8
using Pkg

# ╔═╡ dcf7dc31-4024-4742-8a73-d0d2f5bec787
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ c6374b34-52b8-4e80-b81d-f8b0f9399fc8
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ 8f3f2e8a-5027-4acb-ba69-9ff8fd66c34b
md" ## Chapter 9.6 - Comparing and improving models: stacking and predictive model averaging."

# ╔═╡ 31515dd6-61cb-4d22-b6ac-a8b9f06e85c4
md" ##### Set page layout for notebook."

# ╔═╡ 76119d03-931f-4e49-8dc1-b133c8de6869
notebook_layout()

# ╔═╡ 25d0206c-4089-43ac-9f80-6551c44b55c7
md"""
Section 9.6 of the book: stacking weights computed from leave-one-out predictive densities (Yao et al. 2018), compared with weights based on elpd alone, and a demonstration that marginal likelihoods, unlike predictions, depend strongly on the prior scale. Not in the book's code. The milk regressions are DynamicHMC.jl translations of the Stan program of the CmdStan notebook, compared with Stan at the end of the notebook.
"""

# ╔═╡ f0b02fe8-9035-472d-95e3-d29059fca536
md" ### Stacking as pointwise model selection."

# ╔═╡ f7a2c257-f1ed-468e-bee7-64a1d9238835
md"
When one model predicts better for 20% of the observations and the other for the remaining 80%, the stacking weights are close to 0.2 and 0.8 (`stacking_weights` maximizes the leave-one-out log score of the weighted mixture of predictive distributions):
"

# ╔═╡ 932e854d-55b1-4bd5-8b8f-9728a9cd0b18
let
	rng = Xoshiro(1)
	first_better = rand(rng, 500) .< 0.2
	lpd = hcat(ifelse.(first_better, -1.0, -4.0), ifelse.(first_better, -4.0, -1.0)) .+ 0.1 .* randn(rng, 500, 2)
	(share_first_better = mean(first_better), stacking = stacking_weights(lpd))
end

# ╔═╡ 9d55f466-9202-4ee6-9d4a-be04cf7fba76
md" ### Stacking the primate milk models."

# ╔═╡ aa333bc5-cb15-406a-9658-7d1926f9732a
md"
The four regressions of Section 9.4 (17 species, standardized variables). Pseudo-BMA weights are proportional to ``\exp(\text{elpd}_{\rm LOO})``; stacking weights account for how the models' predictions overlap.
"

# ╔═╡ 13892c4d-6e12-4896-ac3c-52f36872c5b5
begin
	milk = dropmissing(CSV.read(bw_datadir("milk", "milk.csv"), DataFrame; delim = ';', missingstring = "NA"), [:kcal_per_g, :neocortex_perc, :mass])
	std_(v) = (v .- mean(v)) ./ std(v)
	kcal, neocortex, logmass = std_(milk.kcal_per_g), std_(milk.neocortex_perc), std_(log.(milk.mass))
end;

# ╔═╡ b7ecc674-7fac-4b24-8aaf-dbc25622dd80
md"""###### The Stan model of the CmdStan notebook (`stan_lin_reg`), used for the four milk models:
```stan
data {
  int<lower=0> N, K;
  matrix[N, K] X;
  vector[N] y;
}
parameters {
  real alpha;
  vector[K] beta;
  real<lower=0> sigma;
}
model {
  alpha ~ normal(0, 1);
  beta ~ normal(0, 1);
  sigma ~ exponential(1);
  y ~ normal(alpha + X * beta, sigma);
}
generated quantities {
  vector[N] log_lik;
  {
    vector[N] mu = alpha + X * beta;
    for (i in 1:N) log_lik[i] = normal_lpdf(y[i] | mu[i], sigma);
  }
}
```
###### The DynamicHMC translation: `loglik_terms` is Stan's `log_lik`, and the log density is the priors plus its sum. M1 has `K = 0` predictors: `beta` is then an empty vector."""

# ╔═╡ 85ac36bd-d263-4408-b0d4-c20a5bbc9a59
begin
	struct LinReg
		X::Matrix{Float64}
		y::Vector{Float64}
	end
	loglik_terms(m::LinReg, θ) = logpdf.(Normal.(θ.alpha .+ m.X * θ.beta, θ.sigma), m.y)
	(m::LinReg)(θ) = logpdf(Normal(0, 1), θ.alpha) + sum(b -> logpdf(Normal(0, 1), b), θ.beta; init = 0.0) +
		logpdf(Exponential(1), θ.sigma) + sum(loglik_terms(m, θ))
	t_lin_reg(K) = as((alpha = asℝ, beta = as(Vector, K), sigma = asℝ₊))
end;

# ╔═╡ 4ca75458-55ba-4a74-81fa-3fe8f117264e
milk_fits = map([zeros(17, 0), hcat(neocortex), hcat(logmass), hcat(neocortex, logmass)]) do X
	m = LinReg(X, kcal)
	r = dhmc_sample(m, t_lin_reg(size(X, 2)); rng = Xoshiro(1))
	(post = posterior_df(r), ll = pointwise_loglik(θ -> loglik_terms(m, θ), r),
		data = (N = 17, K = size(X, 2), X = X, y = kcal))
end;

# ╔═╡ 039404ab-5739-442d-9bce-e82c86ef015f
begin
	milk_lpd = reduce(hcat, [psisloo(f.ll)[2] for f in milk_fits])
	elpd = vec(sum(milk_lpd; dims = 1))
	DataFrame(model = ["M1: intercept", "M2: neocortex", "M3: log mass", "M4: both"], elpd_loo = elpd,
		pseudo_BMA = exp.(elpd .- maximum(elpd)) ./ sum(exp.(elpd .- maximum(elpd))),
		stacking = stacking_weights(milk_lpd))
end

# ╔═╡ b465218a-78a0-4384-9946-216ed13b4c31
md"
M4 gets most of the weight from both methods; stacking gives none to the models that do not add anything that M4 lacks.
"

# ╔═╡ 7c112ace-164e-4e8c-9970-adcdb52f75c8
md" ### Marginal likelihoods depend on the prior scale; predictions do not."

# ╔═╡ d794303b-5351-43bf-aaa4-b5f2b1bf2dcb
md"
A linear regression with three standardized predictors, 100 observations and known ``\sigma = 1``, with ``\beta_j \sim \text{normal}(0, \tau)``. Both the marginal likelihood, ``y \sim \text{normal}(0, \sigma^2 I + \tau^2 X X^T)``, and the posterior mean are available in closed form. Changing ``\tau`` from 10 to 100 divides the marginal likelihood by about ``10^3`` (``10^k`` for ``k = 3`` parameters), while the posterior, and therefore every prediction, is essentially unchanged:
"

# ╔═╡ 03cdfb5d-db1b-4e75-ab77-45c5b6d4412f
let
	rng = Xoshiro(96)
	n, k = 100, 3
	X = randn(rng, n, k)
	y = X * [0.5, -0.3, 0.2] .+ randn(rng, n)
	res = map([1.0, 10.0, 100.0]) do τ
		logml = logpdf(MvNormal(zeros(n), Symmetric(I + τ^2 .* X * X')), y)
		β = (X' * X + I ./ τ^2) \ (X' * y)
		(prior_sd = τ, log_marginal_likelihood = logml, posterior_mean = round.(β; digits = 4))
	end
	df = DataFrame(res)
	df.log10_ratio_to_tau_10 = (df.log_marginal_likelihood .- df.log_marginal_likelihood[2]) ./ log(10)
	df
end

# ╔═╡ 8848df0b-c215-45d0-8782-d9e7721a9e52
md"
Bayesian model averaging with marginal likelihoods would therefore shift weight between models because of prior choices that have no effect on predictions, which is one reason to prefer stacking.
"

# ╔═╡ ed77d64f-0f79-45b5-8fbd-b56ced11f243
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl for the four milk models, and the DynamicHMC posteriors side by side (`z`: difference of the means in Stan posterior sds). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 959cf90e-96c3-472f-9cb3-4e5c5f3b38f5
stan_lin_reg = "
data {
  int<lower=0> N, K;
  matrix[N, K] X;
  vector[N] y;
}
parameters {
  real alpha;
  vector[K] beta;
  real<lower=0> sigma;
}
model {
  alpha ~ normal(0, 1);
  beta ~ normal(0, 1);
  sigma ~ exponential(1);
  y ~ normal(alpha + X * beta, sigma);
}
generated quantities {
  vector[N] log_lik;
  {
    vector[N] mu = alpha + X * beta;
    for (i in 1:N) log_lik[i] = normal_lpdf(y[i] | mu[i], sigma);
  }
}
";

# ╔═╡ b5ac01c4-8538-4bcc-8809-8fd3d94a6978
# Set to true to fit the Stan model and compare it with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ adfe2034-d859-4c0b-a4b2-c0e516025fc6
if compare_stan
	using CmdStan
end

# ╔═╡ fc81a397-0de2-4167-850b-82423e5f6800
if compare_stan
	res_milk = [compare_with_stan("milk M$k", stan_lin_reg, milk_fits[k].data, milk_fits[k].post; seed = 1)
		for k in 1:4]
	stan_comparison = vcat([r.comparison for r in res_milk]...; cols = :union)
end

# ╔═╡ 63c2def6-657d-4902-af3e-05e2f2c20d09
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ 48b349c0-1ef7-4090-801a-3152f1053d8a
if compare_stan
	stan_timing = DataFrame([r.timing for r in res_milk])
end

# ╔═╡ Cell order:
# ╠═b5be2afe-3166-44c5-b40e-7f76b7b6e2e8
# ╠═dcf7dc31-4024-4742-8a73-d0d2f5bec787
# ╠═c6374b34-52b8-4e80-b81d-f8b0f9399fc8
# ╟─8f3f2e8a-5027-4acb-ba69-9ff8fd66c34b
# ╟─31515dd6-61cb-4d22-b6ac-a8b9f06e85c4
# ╠═76119d03-931f-4e49-8dc1-b133c8de6869
# ╟─25d0206c-4089-43ac-9f80-6551c44b55c7
# ╟─f0b02fe8-9035-472d-95e3-d29059fca536
# ╟─f7a2c257-f1ed-468e-bee7-64a1d9238835
# ╠═932e854d-55b1-4bd5-8b8f-9728a9cd0b18
# ╟─9d55f466-9202-4ee6-9d4a-be04cf7fba76
# ╟─aa333bc5-cb15-406a-9658-7d1926f9732a
# ╠═13892c4d-6e12-4896-ac3c-52f36872c5b5
# ╟─b7ecc674-7fac-4b24-8aaf-dbc25622dd80
# ╠═85ac36bd-d263-4408-b0d4-c20a5bbc9a59
# ╠═4ca75458-55ba-4a74-81fa-3fe8f117264e
# ╠═039404ab-5739-442d-9bce-e82c86ef015f
# ╟─b465218a-78a0-4384-9946-216ed13b4c31
# ╟─7c112ace-164e-4e8c-9970-adcdb52f75c8
# ╟─d794303b-5351-43bf-aaa4-b5f2b1bf2dcb
# ╠═03cdfb5d-db1b-4e75-ab77-45c5b6d4412f
# ╟─8848df0b-c215-45d0-8782-d9e7721a9e52
# ╟─ed77d64f-0f79-45b5-8fbd-b56ced11f243
# ╠═959cf90e-96c3-472f-9cb3-4e5c5f3b38f5
# ╠═b5ac01c4-8538-4bcc-8809-8fd3d94a6978
# ╠═adfe2034-d859-4c0b-a4b2-c0e516025fc6
# ╠═fc81a397-0de2-4167-850b-82423e5f6800
# ╟─63c2def6-657d-4902-af3e-05e2f2c20d09
# ╠═48b349c0-1ef7-4090-801a-3152f1053d8a
