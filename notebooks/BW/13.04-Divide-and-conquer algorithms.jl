### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ d5c1d56d-1788-52c2-8fcd-5c61e6e8beed
using Pkg

# ╔═╡ 85a9f58f-9782-59f9-943a-51d75a5f6175
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 5ca332c0-df23-57c3-a53f-b9deab810c4b
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ b12f980f-9e90-5293-9b6f-995fb77d3508
md" ## Chapter 13.4 - Approximate algorithms: divide-and-conquer algorithms."

# ╔═╡ 192055fc-98b0-53d8-9696-ab0840f1445f
md" ##### Set page layout for notebook."

# ╔═╡ f2b8704c-ebb7-5649-a162-be8f7d25d442
notebook_layout()

# ╔═╡ b21d2eb3-df74-5d1c-9a35-f4b0e0c7ce2f
md"""
Section 13.4 of the book has no code; this notebook illustrates it with a simulated logistic regression: sequential updating of a posterior with Pareto-smoothed importance sampling as new data arrive, and a parallel fit to subsets combined by a simple precision-weighted meta-analysis.

The CmdStan notebook fits every model with Stan; here each fit is a DynamicHMC.jl run of the translation below (4 chains of 1000 draws, as Stan's default). The Stan program runs in the comparison section at the end (set `BWP_STAN=true`).
"""

# ╔═╡ 2bedb38b-4beb-5e77-9229-19a41847d3a5
begin
	rng_l = Xoshiro(140)
	N_all = 4000
	X_all = randn(rng_l, N_all, 3)
	beta_true = [0.5, -1.0, 0.25]
	y_all = Int.(rand(rng_l, N_all) .< logistic.(-0.3 .+ X_all * beta_true))
end;

# ╔═╡ 0748cb18-5dc3-5432-ae3c-66c081c809b1
md"""###### The Stan program of the CmdStan notebook (`stan_logit`):
```stan
data {
  int<lower=0> N;
  int<lower=0> K;
  matrix[N, K] X;
  array[N] int<lower=0, upper=1> y;
  real<lower=0> prior_scale;
}
parameters {
  real alpha;
  vector[K] beta;
}
model {
  alpha ~ normal(0, prior_scale);
  beta ~ normal(0, prior_scale);
  y ~ bernoulli_logit_glm(X, alpha, beta);
}
```
###### The DynamicHMC translation: `bernoulli_logit_glm(X, alpha, beta)` is the Bernoulli log likelihood on the logit scale, ``y \eta - \log(1 + e^\eta)`` with ``\eta = \alpha + X\beta``, written vectorized. `fit_logit` samples it for a subset `idx` of the observations."""

# ╔═╡ 5dc871e6-065b-5dde-ad64-bc8edda22a11
begin
	struct Logit
		X::Matrix{Float64}
		y::Vector{Int}
		prior_scale::Float64
	end
	function (m::Logit)(θ)
		(; alpha, beta) = θ
		η = alpha .+ m.X * beta
		logpdf(Normal(0, m.prior_scale), alpha) + sum(b -> logpdf(Normal(0, m.prior_scale), b), beta) +
			sum(m.y .* η .- log1pexp.(η))
	end
	t_logit = as((alpha = asℝ, beta = as(Vector, 3)))
	fit_logit(idx; prior_scale = 2.5, seed = 8) =
		posterior_df(dhmc_sample(Logit(X_all[idx, :], y_all[idx], prior_scale), t_logit; rng = Xoshiro(seed)))
	t_full = @elapsed post_full = fit_logit(1:N_all)
end;

# ╔═╡ 7b526b9d-ce57-53a4-a55a-7d41dd2111b1
md" ### Sequential updating with PSIS."

# ╔═╡ 7b66b713-913b-514e-aada-2487bbe5a4f8
md"
The posterior from the first 2000 observations is updated with the next ``n_2`` observations by importance weights ``p(y_2|\theta^s)``. The Pareto ``\hat{k}`` grows with the amount of new information:
"

# ╔═╡ f78cf663-40e0-5436-bc3d-495fde2aae26
psis_table = begin
	post_1 = fit_logit(1:2000)
	loglik(post, idx) = map(eachrow(post)) do r
		η = r.alpha .+ X_all[idx, :] * [r["beta.1"], r["beta.2"], r["beta.3"]]
		sum(@. y_all[idx] * η - log1p(exp(η)))
	end
	DataFrame(map([20, 200, 1000, 2000]) do n2
		idx = 2001:(2000 + n2)
		w, k = importance_weights(loglik(post_1, idx))
		exact = fit_logit(1:(2000 + n2))
		b = post_1[:, "beta.2"]
		(new_observations = n2, pareto_k = k, psis_mean_beta2 = sum(w .* b), refit_mean_beta2 = mean(exact[:, "beta.2"]),
		 psis_sd_beta2 = sqrt(sum(w .* (b .- sum(w .* b)) .^ 2)), refit_sd_beta2 = std(exact[:, "beta.2"]))
	end)
end

# ╔═╡ 0164ea5d-d1e1-5b0a-bdff-59c02b9dbc20
md"
The reweighted draws match a full refit in all four cases. ``\hat{k}`` stays near or below 0 for up to 1000 new observations and rises to about 0.5 when the new data are as many as the old: the old draws still cover the new posterior here, but with more new data or a shift between old and new data ``\hat{k}`` would pass 0.7, and a refit (or a parametric prior from the first fit) would be needed.
"

# ╔═╡ 3279de03-0cdf-551a-ba8d-5d75a2366c73
md" ### Parallel computation: consensus by meta-analysis."

# ╔═╡ 5f45cccb-9553-5ad6-8907-5894ce8bd99e
md"
Split the data into ``K = 4`` subsets, fit each with the prior raised to the power ``1/K`` (here: prior scale ``2.5\sqrt{K}``), and combine the normal approximations of the subset posteriors by precision weighting:
"

# ╔═╡ d33fc8ba-f9fc-56fa-b25d-caefeb405336
begin
	K = 4
	t_par = @elapsed subs = [fit_logit((1:N_all)[k:K:end]; prior_scale = 2.5 * sqrt(K), seed = 8 + k) for k in 1:K]
	pars = ["alpha", "beta.1", "beta.2", "beta.3"]
	means = [mean(Matrix(s[:, pars]); dims = 1)' for s in subs]
	precs = [inv(cov(Matrix(s[:, pars]))) for s in subs]
	P = sum(precs)
	consensus_mean = P \ sum(precs[k] * means[k] for k in 1:K)
	consensus_sd = sqrt.(diag(inv(P)))
	DataFrame(parameter = pars, full_mean = vec(mean(Matrix(post_full[:, pars]); dims = 1)), consensus_mean = vec(consensus_mean),
		full_sd = vec(std(Matrix(post_full[:, pars]); dims = 1)), consensus_sd = consensus_sd)
end

# ╔═╡ 2e32d71a-ef9b-5e37-bdfd-aa5a65420575
md"
For this well-behaved model with plenty of data in each subset, the combination is very close to the full posterior. With hierarchical structure, small subsets or non-normal posteriors such simple combinations fail, and more elaborate algorithms that share information between the parts are needed.
"

# ╔═╡ b1cf7a77-09f7-5636-b834-4e56c021645a
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, and the posteriors side by side (`z`: difference of the means in Stan posterior sds). The full data set is compared (the other fits of the notebook use the same program with subsets of the data). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 4c23be08-1a7a-5612-85df-9e98ce8f1243
stan_logit = "
data {
  int<lower=0> N;
  int<lower=0> K;
  matrix[N, K] X;
  array[N] int<lower=0, upper=1> y;
  real<lower=0> prior_scale;
}
parameters {
  real alpha;
  vector[K] beta;
}
model {
  alpha ~ normal(0, prior_scale);
  beta ~ normal(0, prior_scale);
  y ~ bernoulli_logit_glm(X, alpha, beta);
}
";

# ╔═╡ d5431d87-0f82-5a8b-90a7-1204a0f42015
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 993ee999-d59f-5a36-9626-ad068c770390
if compare_stan
	using CmdStan
end

# ╔═╡ f2ce453b-727e-5df4-87f3-79d666b33750
if compare_stan
	res_logit = compare_with_stan("logit", stan_logit,
		(N = N_all, K = 3, X = X_all, y = y_all, prior_scale = 2.5), post_full; seed = 8)
	res_logit.comparison
end

# ╔═╡ 85b39e7f-38ec-5d8b-bef0-83127d26e1e3
if compare_stan
	stan_comparison = vcat(res_logit.comparison; cols = :union)
end

# ╔═╡ 6f9c01c2-68cd-5c0d-9ecc-465a000d2ba2
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ 7743724f-3ee6-58d7-bfbf-74e0a989ae56
if compare_stan
	stan_timing = DataFrame([res_logit.timing])
end

# ╔═╡ Cell order:
# ╠═d5c1d56d-1788-52c2-8fcd-5c61e6e8beed
# ╠═85a9f58f-9782-59f9-943a-51d75a5f6175
# ╠═5ca332c0-df23-57c3-a53f-b9deab810c4b
# ╟─b12f980f-9e90-5293-9b6f-995fb77d3508
# ╟─192055fc-98b0-53d8-9696-ab0840f1445f
# ╠═f2b8704c-ebb7-5649-a162-be8f7d25d442
# ╟─b21d2eb3-df74-5d1c-9a35-f4b0e0c7ce2f
# ╠═2bedb38b-4beb-5e77-9229-19a41847d3a5
# ╟─0748cb18-5dc3-5432-ae3c-66c081c809b1
# ╠═5dc871e6-065b-5dde-ad64-bc8edda22a11
# ╟─7b526b9d-ce57-53a4-a55a-7d41dd2111b1
# ╟─7b66b713-913b-514e-aada-2487bbe5a4f8
# ╠═f78cf663-40e0-5436-bc3d-495fde2aae26
# ╟─0164ea5d-d1e1-5b0a-bdff-59c02b9dbc20
# ╟─3279de03-0cdf-551a-ba8d-5d75a2366c73
# ╟─5f45cccb-9553-5ad6-8907-5894ce8bd99e
# ╠═d33fc8ba-f9fc-56fa-b25d-caefeb405336
# ╟─2e32d71a-ef9b-5e37-bdfd-aa5a65420575
# ╟─b1cf7a77-09f7-5636-b834-4e56c021645a
# ╠═4c23be08-1a7a-5612-85df-9e98ce8f1243
# ╠═d5431d87-0f82-5a8b-90a7-1204a0f42015
# ╠═993ee999-d59f-5a36-9626-ad068c770390
# ╠═f2ce453b-727e-5df4-87f3-79d666b33750
# ╠═85b39e7f-38ec-5d8b-bef0-83127d26e1e3
# ╟─6f9c01c2-68cd-5c0d-9ecc-465a000d2ba2
# ╠═7743724f-3ee6-58d7-bfbf-74e0a989ae56
