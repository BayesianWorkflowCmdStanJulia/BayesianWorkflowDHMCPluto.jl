### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 08d84210-83e5-58b1-ad7d-8d3d76d1f786
using Pkg

# ╔═╡ db64a162-ddfb-5298-b113-998399a2936b
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 8c3c363e-c3a7-5a6b-bc86-e35b74474978
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ e6cd7495-7d6e-581b-80e8-3071abccad66
md" ## Chapter 14.1 - Simulation-based calibration checking: the process."

# ╔═╡ 169c9125-89a4-54bc-8e0f-3141cfed7a8d
md" ##### Set page layout for notebook."

# ╔═╡ fc4fcbcd-42c6-5ee2-a5aa-cd84c1218591
notebook_layout()

# ╔═╡ fab0179e-b2c7-54cd-96aa-1cb7cb63a207
md"""
Figure 14.1 of the book (`misc/chapter_14/section_14_01/sbc_workflow.R`), and the SBC procedure of Section 14.1 for a simple normal model: draw parameters from the prior, simulate data, fit, and rank each true value among the posterior draws. `sbc_rank`, `sbc_gamma`, `sbc_gamma_threshold` and `sbc_plot` are in the support package.

The CmdStan notebook fits each simulated dataset with CmdStan through `sbc_run` of BayesianWorkflowCmdStanPlutoSupport. Here `dhmc_sbc_run` (the cell below) does the same with DynamicHMC.jl: it takes the same arguments as `sbc_run`, except that the `StanModel` is replaced by a function that builds the DynamicHMC model for a dataset and its transformation, and it returns the same table. The simulated datasets are the same as in the CmdStan notebook (same generator, same seeds). The Stan program is run once, for one of the simulated datasets, in the comparison section at the end of the notebook (set `BWP_STAN=true`).
"""

# ╔═╡ 9d19085d-7471-5bd1-a096-11e219040fbb
# Helper, candidate for the support package
begin
	"""
	    divergences(r::DHMCResult)

	The number of divergent transitions of all chains.
	"""
	divergences(r::DHMCResult) = count(ts -> DynamicHMC.is_divergent(ts.termination),
		reduce(vcat, [c.tree_statistics for c in r.chains]))

	"""
	    dhmc_sbc_run(model, t, generate, S; vars, M = 100, ndraws = 1000, nchains = 4,
	                 seed = 1, ntasks = 1, derived = identity, fit = nothing, kwargs...) -> DataFrame

	Simulation-based calibration checking with DynamicHMC.jl: the counterpart of `sbc_run`
	of BayesianWorkflowCmdStanPlutoSupport, with the same arguments where possible and the
	same result.

	* `generate(rng)` returns `(truth, data)`: the true values of the test quantities (a
	  NamedTuple) and a simulated dataset, as for `sbc_run`.
	* `model(data)` builds the model (a callable log density) for a dataset; `t` is its
	  transformation. These two take the place of `sbc_run`'s `StanModel`.
	* Each dataset is fit with `dhmc_sample(model(data), t; ndraws, nchains, rng, kwargs...)`
	  (`ndraws` per chain, Stan's `num_samples`); `kwargs` are passed on (`init`, `ad`,
	  `warmup_stages`). `derived(post)` may add columns to the draws, e.g. the parameters
	  Stan declares with `offset`/`multiplier`.
	* `fit`, if given, replaces NUTS (`sbc_run`'s `sampler`): `fit(m, t, rng)` returns a
	  DataFrame of draws, e.g. of an ADVI approximation; there are then no divergences and
	  `max_rhat` is `NaN`.
	* The draws are thinned to `M` equally spaced draws, and the rank of each true value among
	  them, in `0:M`, is `sbc_rank(truth, draws)`.

	The `S` datasets are drawn one after another from `Xoshiro(seed)`; dataset `s` is fit with
	`Xoshiro(seed + s)` and ranked with `Xoshiro(seed + 100_000 + s)`, as in `sbc_run`. A fit that
	throws an error is left out. With `ntasks > 1` the fits run in `ntasks` tasks on Julia's
	threads (after the first fit, which runs alone); the result does not depend on `ntasks`.
	(With Julia 1.13 on macOS, long multithreaded runs crashed Julia now and then, in the garbage
	collector, so the notebooks use the default `ntasks = 1`.)

	Returns a DataFrame with one row per simulation and variable: `sim`, `variable`, `rank`,
	`truth`, `mean` and `sd` (of all draws), `divergent` (the number of divergent transitions
	of the fit) and `max_rhat` (the largest R̂ over `vars`).
	"""
	function dhmc_sbc_run(model, t, generate, S::Integer; vars, M::Integer = 100,
			ndraws::Integer = 1000, nchains::Integer = 4, seed::Integer = 1, ntasks::Integer = 1,
			derived = identity, fit = nothing, kwargs...)
		rng = Xoshiro(seed)
		sims = [generate(rng) for _ in 1:S]
		function one_sim(s)
			truth, data = sims[s]
			m = model(data)
			frng = Xoshiro(seed + s)
			res = try
				if isnothing(fit)
					r = dhmc_sample(m, t; ndraws, nchains, rng = frng, kwargs...)
					(post = derived(posterior_df(r)), div = divergences(r), nch = nchains)
				else
					(post = derived(fit(m, t, frng)), div = 0, nch = 0)
				end
			catch err
				err isa InterruptException && rethrow()
				nothing
			end
			isnothing(res) && return NamedTuple[]
			(; post, div, nch) = res
			n = nrow(post)
			keep = round.(Int, range(1, n; length = min(M, n)))
			mr = nch > 1 ? maximum(v -> rhat(reshape(Float64.(post[!, string(v)]), :, nch)), vars) : NaN
			rrng = Xoshiro(seed + 100_000 + s)
			map(vars) do v
				x = post[!, string(v)]
				tv = truth[Symbol(v)]
				(sim = s, variable = string(v), rank = sbc_rank(tv, x[keep]; rng = rrng),
				 truth = tv, mean = mean(x), sd = std(x), divergent = div, max_rhat = mr)
			end
		end
		results = Vector{Vector{NamedTuple}}(undef, S)
		# the first fit runs alone, so the code is compiled once
		S >= 1 && (results[1] = one_sim(1))
		next = Threads.Atomic{Int}(2)
		@sync for _ in 1:max(ntasks, 1)
			Threads.@spawn while true
				s = Threads.atomic_add!(next, 1)
				s > S && break
				results[s] = one_sim(s)
			end
		end
		DataFrame(reduce(vcat, results; init = NamedTuple[]))
	end
end;

# ╔═╡ 2b64deed-b07e-57cb-9261-daad78adbcb9
md" #### Figure 14.1: a posterior compared to a single true value."

# ╔═╡ dac9d10c-4401-5cea-aafe-0e4e9540625f
let
	rng = Xoshiro(65123365)
	N, true_val = 4000, 1.58
	sc = [true_val .+ 1.3 .* randn(rng, N), randn(rng, N),
		ifelse.(rand(rng, N) .< 0.5, true_val .+ 1.3 .* randn(rng, N), 6 .+ 0.75 .* randn(rng, N))]
	f = Figure(; size = (1000, 330))
	for i in 1:3
		ax = Axis(f[1, i]; title = "scenario $i", xlabel = "mu", ylabel = i == 1 ? "count" : "", xticks = [-3, 0, 3, 6, 9])
		hist!(ax, sc[i]; bins = -5:0.5:10, color = :grey40)
		vlines!(ax, true_val; color = :lightblue, linewidth = 3, linestyle = :dash)
	end
	f
end

# ╔═╡ 4ab82b5f-3afb-5932-b297-67ad9a5f6b09
md" ### SBC for a normal model."

# ╔═╡ 32c6f80b-5346-5068-96c6-021fd78536ba
md"
The model: ``y_i \sim \text{normal}(\mu, \sigma)``, ``i = 1, \dots, 10``, with ``\mu \sim \text{normal}(0, 2)`` and ``\sigma \sim \text{lognormal}(0, 0.5)``. The generator draws ``(\mu, \sigma)`` from exactly these priors and simulates a dataset; each of the ``S = 500`` datasets is fit with 4 chains of 250 draws, thinned to ``M = 99`` draws, so that each rank is in ``0, \dots, 99``.
"

# ╔═╡ ad11c14e-4766-534b-a6a7-8fcbf7f58123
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
  mu ~ normal(0, 2);
  sigma ~ lognormal(0, 0.5);
  y ~ normal(mu, sigma);
}
```
###### The DynamicHMC translation: `NormalModel(data)` builds the model for a simulated dataset (the `data` NamedTuple of the generator, as passed to Stan)."""

# ╔═╡ cf3378d1-a19a-5e13-8b37-7750f7ada3ea
begin
	struct NormalModel
		y::Vector{Float64}
	end
	NormalModel(data::NamedTuple) = NormalModel(data.y)
	(m::NormalModel)(θ) = logpdf(Normal(0, 2), θ.mu) + logpdf(LogNormal(0, 0.5), θ.sigma) +
		loglikelihood(Normal(θ.mu, θ.sigma), m.y)
	t_normal = as((mu = asℝ, sigma = asℝ₊))
end;

# ╔═╡ b295f4a4-d474-5b8c-8ba4-f4449a5e5b0f
begin
	function gen_normal(rng; N = 10)
		μ, σ = 2randn(rng), exp(0.5randn(rng))
		((mu = μ, sigma = σ), (N = N, y = μ .+ σ .* randn(rng, N)))
	end
	M = 99
	sbc_normal = dhmc_sbc_run(NormalModel, t_normal, gen_normal, 500; vars = ["mu", "sigma"], M, ndraws = 250)
	first(sbc_normal, 6)
end

# ╔═╡ 9fc132fa-6fb1-5b21-af0a-de5e002ec2aa
sbc_plot(sbc_normal; M, kind = :hist, title = "Rank histograms, 500 simulations")

# ╔═╡ 2189aa06-8a8a-5dd8-afbc-32eda47d2cb1
sbc_plot(sbc_normal; M, title = "ECDF of the ranks minus the uniform CDF, with 95% simultaneous band")

# ╔═╡ 350ed64c-bc40-57de-85b2-9132334a47b1
md"
The ranks are uniform within the bands: the generator, the DynamicHMC model and the sampler agree. Uniform ranks mean that central posterior intervals of every width cover the true values at their nominal rate:
"

# ╔═╡ 8a50820a-5f43-571c-a0f7-64c276b37326
DataFrame(map(unique(sbc_normal.variable)) do v
	r = sbc_normal.rank[sbc_normal.variable .== v] ./ (M + 1)
	(variable = v, cover_50 = mean(0.25 .<= r .< 0.75), cover_80 = mean(0.1 .<= r .< 0.9), cover_95 = mean(0.025 .<= r .< 0.975),
	 gamma = sbc_gamma(sbc_normal.rank[sbc_normal.variable .== v], M))
end)

# ╔═╡ 68785d8c-0e71-5137-aae3-e67b48df17da
(gamma_threshold_95 = sbc_gamma_threshold(500, M),)

# ╔═╡ 4cae83a5-a9df-5a0c-b6e3-74f604c6eb19
md" ### A single true value is not enough."

# ╔═╡ cfa2cbfd-79d0-5201-9281-d90a314a6e7d
md"
Bayesian inference is calibrated on average over the prior, not for each parameter value. A true value fixed at the center of the prior (``\mu = 0``, ``\sigma = 1``, ``N = 2``) against true values drawn from the prior:
"

# ╔═╡ c0e66284-27e8-57f5-98cb-7fb1b3d6c57a
let
	fixed(rng) = ((mu = 0.0, sigma = 1.0), (N = 2, y = randn(rng, 2)))
	from_prior(rng) = gen_normal(rng; N = 2)
	DataFrame(map([("μ = 0, σ = 1 in every simulation", fixed), ("(μ, σ) drawn from the prior", from_prior)]) do (label, g)
		r = dhmc_sbc_run(NormalModel, t_normal, g, 300; vars = ["mu"], M, ndraws = 250, seed = 2)
		u = r.rank ./ (M + 1)
		(true_values = label, cover_50 = mean(0.25 .<= u .< 0.75), cover_80 = mean(0.1 .<= u .< 0.9))
	end)
end

# ╔═╡ e64d4b4a-f173-586e-a2be-af2b6b5ec328
md"
Here both are within Monte Carlo error (about ±3 percentage points for 300 simulations) of the nominal 50% and 80%: two observations already dominate a normal(0, 2) prior. The effect grows with the influence of the prior. With ``\sigma`` known, the posterior mean is ``k \bar{y}`` with shrinkage factor ``k = \tau^2 / (\tau^2 + \sigma^2/N)``, and for a true value at the prior center the central ``q`` interval covers it with probability ``2\Phi(z_q / \sqrt{k}) - 1`` (``z_q`` the normal quantile of the interval), above ``q`` whenever ``k < 1``:
"

# ╔═╡ dfd1632c-0cb5-5324-ad44-4f35adc80996
DataFrame(map([0.9, 0.5, 0.2, 0.1]) do k
	(shrinkage_k = k, cover_50 = 2cdf(Normal(), quantile(Normal(), 0.75) / sqrt(k)) - 1, cover_80 = 2cdf(Normal(), quantile(Normal(), 0.9) / sqrt(k)) - 1)
end)

# ╔═╡ 050acf0d-2769-54ed-8bd6-2b7cdf1bfcaf
md"
For the simulation above ``k \approx 0.89``, which gives 52.5% and 83%: too small a difference to see with 300 simulations. When the data are weak (``k = 0.2``), a 50% interval covers a central true value 87% of the time.
"

# ╔═╡ 129875a2-6048-55ef-a700-e369ee7656f0
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl, for one representative dataset: the first simulated dataset of the SBC run above, fit with 4 chains of 1000 draws by both samplers. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 7bc1c7f9-0022-5c67-8059-8b177a8144cf
begin
	normal_data = gen_normal(Xoshiro(1))[2]
	post_normal = posterior_df(dhmc_sample(NormalModel(normal_data), t_normal; rng = Xoshiro(1)))
	model_summary(post_normal, [:mu, :sigma])
end

# ╔═╡ bcab187c-f3e7-5145-a3ad-71a06dc4be83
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
  mu ~ normal(0, 2);
  sigma ~ lognormal(0, 0.5);
  y ~ normal(mu, sigma);
}
";

# ╔═╡ 93be40e5-79a3-5b50-a36e-971dc6564d0c
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 125d93bc-458f-504b-ab43-bb85a7bc88b8
if compare_stan
	using CmdStan
end

# ╔═╡ 4edb6095-3ac6-5fc5-8e10-7c9af81b5d68
if compare_stan
	res_normal = compare_with_stan("normal", stan_normal, normal_data, post_normal; seed = 1)
	res_normal.comparison
end

# ╔═╡ 37593efb-4a2a-5317-bd08-790259759730
if compare_stan
	stan_comparison = vcat(res_normal.comparison; cols = :union)
end

# ╔═╡ 29f70cd5-8ac5-5558-aab0-9434ac7ce136
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ c82702bd-bf48-51ac-8027-2b4c7b0e67c6
if compare_stan
	stan_timing = DataFrame([res_normal.timing])
end

# ╔═╡ Cell order:
# ╠═08d84210-83e5-58b1-ad7d-8d3d76d1f786
# ╠═db64a162-ddfb-5298-b113-998399a2936b
# ╠═8c3c363e-c3a7-5a6b-bc86-e35b74474978
# ╟─e6cd7495-7d6e-581b-80e8-3071abccad66
# ╟─169c9125-89a4-54bc-8e0f-3141cfed7a8d
# ╠═fc4fcbcd-42c6-5ee2-a5aa-cd84c1218591
# ╟─fab0179e-b2c7-54cd-96aa-1cb7cb63a207
# ╠═9d19085d-7471-5bd1-a096-11e219040fbb
# ╟─2b64deed-b07e-57cb-9261-daad78adbcb9
# ╠═dac9d10c-4401-5cea-aafe-0e4e9540625f
# ╟─4ab82b5f-3afb-5932-b297-67ad9a5f6b09
# ╟─32c6f80b-5346-5068-96c6-021fd78536ba
# ╟─ad11c14e-4766-534b-a6a7-8fcbf7f58123
# ╠═cf3378d1-a19a-5e13-8b37-7750f7ada3ea
# ╠═b295f4a4-d474-5b8c-8ba4-f4449a5e5b0f
# ╠═9fc132fa-6fb1-5b21-af0a-de5e002ec2aa
# ╠═2189aa06-8a8a-5dd8-afbc-32eda47d2cb1
# ╟─350ed64c-bc40-57de-85b2-9132334a47b1
# ╠═8a50820a-5f43-571c-a0f7-64c276b37326
# ╠═68785d8c-0e71-5137-aae3-e67b48df17da
# ╟─4cae83a5-a9df-5a0c-b6e3-74f604c6eb19
# ╟─cfa2cbfd-79d0-5201-9281-d90a314a6e7d
# ╠═c0e66284-27e8-57f5-98cb-7fb1b3d6c57a
# ╟─e64d4b4a-f173-586e-a2be-af2b6b5ec328
# ╠═dfd1632c-0cb5-5324-ad44-4f35adc80996
# ╟─050acf0d-2769-54ed-8bd6-2b7cdf1bfcaf
# ╟─129875a2-6048-55ef-a700-e369ee7656f0
# ╠═7bc1c7f9-0022-5c67-8059-8b177a8144cf
# ╠═bcab187c-f3e7-5145-a3ad-71a06dc4be83
# ╠═93be40e5-79a3-5b50-a36e-971dc6564d0c
# ╠═125d93bc-458f-504b-ab43-bb85a7bc88b8
# ╠═4edb6095-3ac6-5fc5-8e10-7c9af81b5d68
# ╠═37593efb-4a2a-5317-bd08-790259759730
# ╟─29f70cd5-8ac5-5558-aab0-9434ac7ce136
# ╠═c82702bd-bf48-51ac-8027-2b4c7b0e67c6
