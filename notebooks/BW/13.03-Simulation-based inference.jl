### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ c919ed34-6189-5ca7-8b56-1135b32a88ae
using Pkg

# ╔═╡ e3da6bc4-db45-50bc-b6b3-61824a6ab30e
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ f6d08080-1f4d-5f85-903b-1fd9c93ebd46
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ 26d78fe8-2b45-539e-aad5-65d74e812e6d
md" ## Chapter 13.3 - Approximate algorithms: simulation-based inference."

# ╔═╡ 23b7b1da-8366-5f2a-ad99-4744d9f5950e
md" ##### Set page layout for notebook."

# ╔═╡ 5897f13f-95f4-5566-8289-851e6d42e091
notebook_layout()

# ╔═╡ a3965be3-c520-5a1f-ab4c-00657f6c5441
md"""
Section 13.3 of the book has no code; this notebook illustrates approximate Bayesian computation (ABC) with a rejection sampler, for a model whose exact posterior is available for comparison: ``y_i \sim \text{normal}(\mu, \sigma)``, ``i = 1, \dots, 20``, with ``\mu \sim \text{normal}(0, 10)`` and ``\sigma \sim \text{lognormal}(0, 1)``. ABC only simulates parameter-data pairs; it never evaluates the likelihood.

The exact posterior, computed with Stan in the CmdStan notebook, is sampled here with DynamicHMC.jl; the Stan program runs in the comparison section at the end (set `BWP_STAN=true`).
"""

# ╔═╡ 2c2d866b-a036-514a-a3c8-ffe627f645a2
begin
	rng_y = Xoshiro(130)
	y_obs = 3 .+ 2 .* randn(rng_y, 20)
	s_obs = [mean(y_obs), std(y_obs)]
end

# ╔═╡ b0bd410c-d6ab-56f6-91cf-bf4b2b97498c
md"""###### The Stan program of the CmdStan notebook (`stan_normal`):
```stan
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0, 10);
  sigma ~ lognormal(0, 1);
  y ~ normal(mu, sigma);
}
```
###### The DynamicHMC translation: `<lower=0>` becomes `asℝ₊`, Stan's `lognormal(0, 1)` is `LogNormal(0, 1)`."""

# ╔═╡ f8331de8-9805-5ab2-b7cb-a706fa64e910
begin
	struct NormalModel
		y::Vector{Float64}
	end
	(m::NormalModel)(θ) = logpdf(Normal(0, 10), θ.mu) + logpdf(LogNormal(0, 1), θ.sigma) +
		loglikelihood(Normal(θ.mu, θ.sigma), m.y)
	t_normal = as((mu = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 940007a5-cec0-53a1-90c2-abf6857c373b
exact = posterior_df(dhmc_sample(NormalModel(y_obs), t_normal; ndraws = 4000, rng = Xoshiro(7)));

# ╔═╡ 1b45e776-82c7-5683-a996-ff1c6c2bd8e4
md"
ABC rejection: draw ``(\mu, \sigma)`` from the prior, simulate 20 observations, and keep the draw if the summary statistics (mean and sd, which are sufficient here) are within ``\epsilon`` of the observed ones:
"

# ╔═╡ 815b46c3-e9ef-53ee-8800-6e6ddc3e160e
function abc(ϵ; n_sims = 1_000_000, rng = Xoshiro(131), stats = s -> [mean(s), std(s)], s_obs = s_obs)
	kept = NTuple{2,Float64}[]
	for _ in 1:n_sims
		μ = 10 * randn(rng)
		σ = exp(randn(rng))
		ysim = μ .+ σ .* randn(rng, 20)
		maximum(abs.(stats(ysim) .- s_obs)) < ϵ && push!(kept, (μ, σ))
	end
	(mu = first.(kept), sigma = last.(kept), acceptance = length(kept) / n_sims)
end;

# ╔═╡ 8b595814-3b27-5feb-a5de-5d62bde4134b
abc_runs = Dict(ϵ => abc(ϵ) for ϵ in [2.0, 0.5, 0.1]);

# ╔═╡ 13ceee83-5824-5f88-99ad-15976a8d5eab
DataFrame(vcat([(method = "exact (NUTS)", accepted = nrow(exact), mean_mu = mean(exact.mu), sd_mu = std(exact.mu), mean_sigma = mean(exact.sigma), sd_sigma = std(exact.sigma))],
	[(method = "ABC, ϵ = $ϵ", accepted = length(abc_runs[ϵ].mu), mean_mu = mean(abc_runs[ϵ].mu), sd_mu = std(abc_runs[ϵ].mu),
	  mean_sigma = mean(abc_runs[ϵ].sigma), sd_sigma = std(abc_runs[ϵ].sigma)) for ϵ in [2.0, 0.5, 0.1]]))

# ╔═╡ 3157250f-7ae5-5d36-b28a-645647dfbbfc
let
	f = Figure(; size = (1000, 380))
	ax1 = Axis(f[1, 1]; xlabel = "μ"); ax2 = Axis(f[1, 2]; xlabel = "σ")
	density!(ax1, exact.mu; color = (:black, 0.2), strokecolor = :black, strokewidth = 2, label = "exact")
	density!(ax2, exact.sigma; color = (:black, 0.2), strokecolor = :black, strokewidth = 2)
	for (ϵ, c) in zip([2.0, 0.5, 0.1], [:orange, :blue, :red])
		density!(ax1, abc_runs[ϵ].mu; color = (c, 0.0), strokecolor = c, strokewidth = 1.5, label = "ABC ϵ = $ϵ")
		density!(ax2, abc_runs[ϵ].sigma; color = (c, 0.0), strokecolor = c, strokewidth = 1.5)
	end
	axislegend(ax1); hideydecorations!(ax1); hideydecorations!(ax2)
	f
end

# ╔═╡ 6fabe77e-1690-59c0-95ab-8de9f89b1f29
md"
A large tolerance gives a posterior that is too wide; a small one is accurate but accepts only a tiny fraction of the simulations. With more summary statistics (here: the 20 sorted observations instead of two sufficient statistics) the acceptance rate collapses for any useful tolerance, the curse of dimensionality:
"

# ╔═╡ c6706e3c-d639-5d4b-9408-ee5dd211e9d1
DataFrame(map([2.0, 1.0, 0.5]) do ϵ
	r = abc(ϵ; n_sims = 1_000_000, stats = s -> sort(s), s_obs = sort(y_obs))
	(tolerance = ϵ, summaries = 20, accepted = length(r.mu), sd_mu = isempty(r.mu) ? missing : std(r.mu))
end)

# ╔═╡ f05c2675-019d-5749-99c8-f5a8a202f10c
md"
With two summaries a tolerance of 0.5 kept about 5000 of a million simulations; with all 20 sorted observations it keeps none, and a tolerance of 1 keeps only a few hundred.
"

# ╔═╡ e09bf6ce-1f47-585a-afe3-06aad934331b
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl, and the posteriors side by side (`z`: difference of the means in Stan posterior sds). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 704b7d00-b32b-537c-82d7-73eee561398f
stan_normal = "
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0, 10);
  sigma ~ lognormal(0, 1);
  y ~ normal(mu, sigma);
}
";

# ╔═╡ 3b543ce9-e4e0-520e-951b-f4f45c1b5715
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ ebd8e7bb-e4bc-566d-b00e-7c9faefad72c
if compare_stan
	using CmdStan
end

# ╔═╡ f150d4fd-d607-5921-859b-22ed5edb4a33
if compare_stan
	res_normal = compare_with_stan("normal", stan_normal, (N = 20, y = y_obs), exact;
		method = Sample(; num_samples = 4000), seed = 7)
	res_normal.comparison
end

# ╔═╡ 3bb99453-10ac-5d19-b405-0765bf9ce7be
if compare_stan
	stan_comparison = vcat(res_normal.comparison; cols = :union)
end

# ╔═╡ de2b7429-5756-5887-b08a-20298702db50
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ e213e232-6333-50d4-847a-5b39920c8f56
if compare_stan
	stan_timing = DataFrame([res_normal.timing])
end

# ╔═╡ Cell order:
# ╠═c919ed34-6189-5ca7-8b56-1135b32a88ae
# ╠═e3da6bc4-db45-50bc-b6b3-61824a6ab30e
# ╠═f6d08080-1f4d-5f85-903b-1fd9c93ebd46
# ╟─26d78fe8-2b45-539e-aad5-65d74e812e6d
# ╟─23b7b1da-8366-5f2a-ad99-4744d9f5950e
# ╠═5897f13f-95f4-5566-8289-851e6d42e091
# ╟─a3965be3-c520-5a1f-ab4c-00657f6c5441
# ╠═2c2d866b-a036-514a-a3c8-ffe627f645a2
# ╟─b0bd410c-d6ab-56f6-91cf-bf4b2b97498c
# ╠═f8331de8-9805-5ab2-b7cb-a706fa64e910
# ╠═940007a5-cec0-53a1-90c2-abf6857c373b
# ╟─1b45e776-82c7-5683-a996-ff1c6c2bd8e4
# ╠═815b46c3-e9ef-53ee-8800-6e6ddc3e160e
# ╠═8b595814-3b27-5feb-a5de-5d62bde4134b
# ╠═13ceee83-5824-5f88-99ad-15976a8d5eab
# ╠═3157250f-7ae5-5d36-b28a-645647dfbbfc
# ╟─6fabe77e-1690-59c0-95ab-8de9f89b1f29
# ╠═c6706e3c-d639-5d4b-9408-ee5dd211e9d1
# ╟─f05c2675-019d-5749-99c8-f5a8a202f10c
# ╟─e09bf6ce-1f47-585a-afe3-06aad934331b
# ╠═704b7d00-b32b-537c-82d7-73eee561398f
# ╠═3b543ce9-e4e0-520e-951b-f4f45c1b5715
# ╠═ebd8e7bb-e4bc-566d-b00e-7c9faefad72c
# ╠═f150d4fd-d607-5921-859b-22ed5edb4a33
# ╠═3bb99453-10ac-5d19-b405-0765bf9ce7be
# ╟─de2b7429-5756-5887-b08a-20298702db50
# ╠═e213e232-6333-50d4-847a-5b39920c8f56
