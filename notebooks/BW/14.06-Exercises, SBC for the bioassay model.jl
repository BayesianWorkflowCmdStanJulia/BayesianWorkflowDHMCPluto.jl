### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 38c9f3ac-8ff3-58a7-80f8-a96b77224704
using Pkg

# ╔═╡ 5c5c4ea0-1963-5f89-b7a4-3d5931a34d32
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 4fce71fb-35bb-51d4-bfaf-2919d9f6878e
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ eaa74e95-2753-5e11-9e45-e6a82950634c
md" ## Chapter 14.4 - Simulation-based calibration checking: exercises 14.3 and 14.4."

# ╔═╡ 71819f68-af59-507f-81a0-626b606b2481
md" ##### Set page layout for notebook."

# ╔═╡ 8a7fb997-1e55-57b8-b2c0-18e3dc0213a9
notebook_layout()

# ╔═╡ 3e67ff41-a484-5398-b218-1e7f855b24f6
md"""
SBC for the bioassay model of Section 3.5 with normal(0, ``\sigma_0``) priors for several ``\sigma_0`` (14.3) and with the design (number of groups, rats per group, doses) as input (14.4). The SBC function is the one of exercise 14.2.

The CmdStan notebook fits each simulated dataset with CmdStan through `sbc_run` of BayesianWorkflowCmdStanPlutoSupport. Here `dhmc_sbc_run` (the cell below) does the same with DynamicHMC.jl: it takes the same arguments as `sbc_run`, except that the `StanModel` is replaced by a function that builds the DynamicHMC model for a dataset and its transformation, and it returns the same table. The simulated datasets are the same as in the CmdStan notebook (same generators, same seeds). The Stan program is run once, for one representative dataset, in the comparison section at the end of the notebook (set `BWP_STAN=true`).
"""

# ╔═╡ e06ae89d-45a2-5905-8163-87895aa34aa2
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

# ╔═╡ 0a36adb9-e488-5c02-b641-80f62b999b5e
M = 99;

# ╔═╡ 603ea836-00c2-505c-a865-706089ffc3cd
function sbc_table(sbc; by = :variable)
	combine(groupby(sbc, by), :rank => (r -> sbc_gamma(r, M)) => :gamma, :rank => length => :simulations,
		:divergent => (d -> mean(d .> 0)) => :fits_with_divergences, :max_rhat => (r -> mean(r .> 1.01)) => :fits_with_rhat_above_1_01)
end;

# ╔═╡ e4167a32-3479-5e99-941c-9172d5751b9c
md"""###### The Stan program of the CmdStan notebook (`stan_bio`):
```stan
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=0> N;
  array[J] int<lower=0> y;
  real<lower=0> sigma0;
}
parameters {
  real a;
  real<lower=0> b;
}
model {
  a ~ normal(0, sigma0);
  b ~ normal(0, sigma0);
  y ~ binomial_logit(N, a + b * x);
}
```
###### The DynamicHMC translation: Stan's `<lower=0>` on `b` becomes `asℝ₊`, which makes the normal(0, ``\sigma_0``) prior a half-normal (the truncation constant does not matter). `BioSBC(data)` builds it for a simulated dataset."""

# ╔═╡ 3fd9b522-ebcf-529c-a2e8-fe104be42639
begin
	struct BioSBC
		x::Vector{Float64}
		N::Vector{Int}
		y::Vector{Int}
		sigma0::Float64
	end
	BioSBC(data::NamedTuple) = BioSBC(data.x, data.N, data.y, data.sigma0)
	function (m::BioSBC)(θ)
		(; a, b) = θ
		logpdf(Normal(0, m.sigma0), a) + logpdf(Normal(0, m.sigma0), b) + sum(binomial_logit_lpmf.(m.y, m.N, a .+ b .* m.x))
	end
	t_bio = as((a = asℝ, b = asℝ₊))
end;

# ╔═╡ 391cedae-7ea5-547f-ac8d-6ca5cc3549d9
begin
	bioassay = CSV.read(bw_datadir("bioassay", "bioassay.csv"), DataFrame)
	# the SBC function: priors normal(0, sigma0), b > 0, and the design (x, n) as inputs
	function sbc_bioassay(; sigma0 = 5.0, x = bioassay.dose, n = bioassay.batch_size, S = 500, seed = 20)
		gen(rng) = begin
			a, b = sigma0 * randn(rng), abs(sigma0 * randn(rng))
			((a = a, b = b), (J = length(x), x = x, N = n, y = rand.(rng, Binomial.(n, logistic.(a .+ b .* x))), sigma0 = sigma0))
		end
		dhmc_sbc_run(BioSBC, t_bio, gen, S; vars = ["a", "b"], M, ndraws = 250, seed)
	end
end;

# ╔═╡ e683b938-5efb-5bc8-9b97-a6da70e2b889
md" ### Exercise 14.3: priors normal(0, ``\sigma_0``)."

# ╔═╡ 2486fe93-967c-5a60-98a5-80b60e8b501e
begin
	sbc_s0 = reduce(vcat, [DataFrames.transform(sbc_bioassay(; sigma0 = s0, S = 300, seed = 30 + round(Int, s0)), [] => (() -> s0) => :sigma0) for s0 in [0.5, 2.0, 5.0, 25.0, 100.0]])
	sbc_table(sbc_s0; by = [:sigma0, :variable])
end

# ╔═╡ 3309cf72-cae2-5256-9b8f-8871e2cf8e0f
sbc_plot(DataFrames.transform(sbc_s0, [:sigma0, :variable] => ByRow((s, v) -> "σ₀ = $s: $v") => :variable); M, ncols = 4,
	title = "Bioassay model with normal(0, σ₀) priors")

# ╔═╡ 66dcb5ab-0d45-51a5-8908-14511b47ca24
md"
For large ``\sigma_0`` most simulated datasets are separated (all or none of the rats die in each group, with the switch between two doses), the posterior of ``b`` is mostly the prior's long tail, and the sampler has more trouble: 71% of the fits have divergences for ``\sigma_0 = 25`` and 95% for ``\sigma_0 = 100`` (the same fractions as with CmdStan), and for ``\sigma_0 = 100`` the ranks of ``b`` fail the check, here only just (``\gamma`` 0.00309 against a threshold of 0.00309). With CmdStan ``a`` also failed for ``\sigma_0 = 5``, although the same prior passed in exercise 14.2 with other simulations; with DynamicHMC it passes (``\gamma`` 0.005), for the same simulated datasets. Such differences between two correct samplers on the same datasets come from the fits that are not fully explored: 11% of the fits have divergences (CmdStan 12%), and which of those posteriors each sampler gets wrong, and by how much, differs. A small ``\sigma_0 = 0.5`` passes, but with 21% of fits with divergences (CmdStan 23%): there the prior pulls ``b`` against its bound at zero.
"

# ╔═╡ d0045a21-d952-52b6-8e34-3892b3700eb2
md" ### Exercise 14.4: the design as input."

# ╔═╡ 9caa70fd-f0f9-5d41-955f-c00b6da023fa
md"
``J`` groups with log-doses evenly spaced over ``[-1, 1]``, ``n`` rats per group, priors normal(0, 5). ``\gamma`` (smallest over ``a`` and ``b``) and the fraction of fits with divergent transitions:
"

# ╔═╡ a682435a-93e4-5191-8276-294cf6342461
begin
	designs = [(J = J, n = n) for J in [2, 4, 10] for n in [1, 5, 50]]
	sbc_design = reduce(vcat, map(designs) do d
		r = sbc_bioassay(; x = collect(range(-1, 1; length = d.J)), n = fill(d.n, d.J), S = 200, seed = 40 + 10d.J + d.n)
		DataFrames.transform(r, [] => (() -> d.J) => :J, [] => (() -> d.n) => :n)
	end)
	tab = combine(groupby(sbc_design, [:J, :n]), [:variable, :rank] => ((v, r) -> minimum(sbc_gamma(r[v .== w], M) for w in ["a", "b"])) => :min_gamma,
		:divergent => (d -> mean(d .> 0)) => :fits_with_divergences, :max_rhat => (r -> mean(r .> 1.01)) => :fits_with_rhat_above_1_01)
	tab.calibrated = tab.min_gamma .> sbc_gamma_threshold(200, M; prob = 0.975)
	tab
end

# ╔═╡ 7ff2cbc4-eb66-5aef-9834-219c6eabbfb0
md"
The threshold here is for the smaller of two ``\gamma``'s (a 97.5% band for each, about 95% for the pair). With DynamicHMC every design passes. With CmdStan ``J = 10`` groups with ``n = 1`` rat each failed: binary outcomes at ten doses often make the data separated, and the sampler can explore the long tail of ``b`` badly; DynamicHMC has few divergences there (4% of the fits). ``J = 4``, ``n = 50`` comes closest to failing (``\gamma`` 0.002 against 0.0016). Larger ``n`` gives more divergences (up to 45% of the fits for ``J = 2``, ``n = 50``, as with CmdStan) but still passes with 200 simulations, a reminder that a passing check only rules out miscalibrations large enough to show up in that many simulations.
"

# ╔═╡ 96d9585f-6015-56f4-bd91-0a2b82b62871
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl, for one representative dataset: the first simulated dataset with normal(0, 5) priors and the design of the data (exercise 14.3). Both samplers use 4 chains of 1000 draws. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ e601b847-77fd-53e8-8a9f-5ab94395f229
begin
	bio_data = let rng = Xoshiro(35), sigma0 = 5.0, x = bioassay.dose, n = bioassay.batch_size
		a, b = sigma0 * randn(rng), abs(sigma0 * randn(rng))
		(J = length(x), x = x, N = n, y = rand.(rng, Binomial.(n, logistic.(a .+ b .* x))), sigma0 = sigma0)
	end
	post_bio = posterior_df(dhmc_sample(BioSBC(bio_data), t_bio; rng = Xoshiro(1)))
	model_summary(post_bio, [:a, :b])
end

# ╔═╡ ce499a6c-7d8c-581f-97cc-7005061a45e9
stan_bio = "
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=0> N;
  array[J] int<lower=0> y;
  real<lower=0> sigma0;
}
parameters {
  real a;
  real<lower=0> b;
}
model {
  a ~ normal(0, sigma0);
  b ~ normal(0, sigma0);
  y ~ binomial_logit(N, a + b * x);
}
";

# ╔═╡ 50278131-56c3-5b38-91ca-616381af6dfc
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ de798252-0280-5305-b354-dff3155f0ac7
if compare_stan
	using CmdStan
end

# ╔═╡ e6650152-e368-5e36-8ffd-b3eed4c4690f
if compare_stan
	res_bio = compare_with_stan("bioassay", stan_bio, bio_data, post_bio; seed = 1)
	res_bio.comparison
end

# ╔═╡ d3aa2e4d-ffda-5a7e-bb02-73cff702cf18
if compare_stan
	stan_comparison = vcat(res_bio.comparison; cols = :union)
end

# ╔═╡ e1e3ae23-d79c-5638-9a05-cc4f62389f5a
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ 3b7d7d57-a3f6-5d24-9b18-2d724f3832a0
if compare_stan
	stan_timing = DataFrame([res_bio.timing])
end

# ╔═╡ Cell order:
# ╠═38c9f3ac-8ff3-58a7-80f8-a96b77224704
# ╠═5c5c4ea0-1963-5f89-b7a4-3d5931a34d32
# ╠═4fce71fb-35bb-51d4-bfaf-2919d9f6878e
# ╟─eaa74e95-2753-5e11-9e45-e6a82950634c
# ╟─71819f68-af59-507f-81a0-626b606b2481
# ╠═8a7fb997-1e55-57b8-b2c0-18e3dc0213a9
# ╟─3e67ff41-a484-5398-b218-1e7f855b24f6
# ╠═e06ae89d-45a2-5905-8163-87895aa34aa2
# ╠═0a36adb9-e488-5c02-b641-80f62b999b5e
# ╠═603ea836-00c2-505c-a865-706089ffc3cd
# ╟─e4167a32-3479-5e99-941c-9172d5751b9c
# ╠═3fd9b522-ebcf-529c-a2e8-fe104be42639
# ╠═391cedae-7ea5-547f-ac8d-6ca5cc3549d9
# ╟─e683b938-5efb-5bc8-9b97-a6da70e2b889
# ╠═2486fe93-967c-5a60-98a5-80b60e8b501e
# ╠═3309cf72-cae2-5256-9b8f-8871e2cf8e0f
# ╟─66dcb5ab-0d45-51a5-8908-14511b47ca24
# ╟─d0045a21-d952-52b6-8e34-3892b3700eb2
# ╟─9caa70fd-f0f9-5d41-955f-c00b6da023fa
# ╠═a682435a-93e4-5191-8276-294cf6342461
# ╟─7ff2cbc4-eb66-5aef-9834-219c6eabbfb0
# ╟─96d9585f-6015-56f4-bd91-0a2b82b62871
# ╠═e601b847-77fd-53e8-8a9f-5ab94395f229
# ╠═ce499a6c-7d8c-581f-97cc-7005061a45e9
# ╠═50278131-56c3-5b38-91ca-616381af6dfc
# ╠═de798252-0280-5305-b354-dff3155f0ac7
# ╠═e6650152-e368-5e36-8ffd-b3eed4c4690f
# ╠═d3aa2e4d-ffda-5a7e-bb02-73cff702cf18
# ╟─e1e3ae23-d79c-5638-9a05-cc4f62389f5a
# ╠═3b7d7d57-a3f6-5d24-9b18-2d724f3832a0
