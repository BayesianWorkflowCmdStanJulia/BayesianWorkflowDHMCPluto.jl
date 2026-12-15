### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 00d017ad-95ec-5ac5-8af8-7a4335fd2f51
using Pkg

# ╔═╡ 1f674238-b49f-5bfe-8ec7-1a256c8fa669
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 579e438a-6116-53c2-b367-33691f457f0e
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 35206b84-dbf1-5e89-93d5-f45e222afc26
md" ## Chapter 31.1-31.2 - Simulation-based calibration checking in model development workflow: the mixture submodel."

# ╔═╡ 80f50ee0-8837-5b80-8068-3f5ef821606f
md" ##### Set page layout for notebook."

# ╔═╡ aaf21cf1-47a0-5886-973d-4af383c80614
notebook_layout()

# ╔═╡ 6b630655-96a2-5ab5-8d91-46f2755e6aa9
md"""
The target model is a two-component Poisson mixture whose mixing probability depends on predictors through a logistic regression. We build and check the two submodels separately, starting with the mixture with a constant mixing probability, using single fits to simulated data and simulation-based calibration (SBC).

The CmdStan notebook fits the Stan programs with CmdStan, and runs SBC with `sbc_run` of BayesianWorkflowCmdStanPlutoSupport. Here every Stan program is translated to a DynamicHMC.jl model (the cell directly below its Stan code), and `dhmc_sbc_run` (the helper cell below, as in the 14.01 notebook) runs SBC with DynamicHMC: same arguments, same simulated datasets (same generators and seeds), same result table. The Stan programs themselves run in the comparison section at the end of the notebook (set `BWP_STAN=true`).
"""

# ╔═╡ 63fdefd1-9583-526d-a335-535bf593c26f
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

# ╔═╡ 24a08a65-0639-5305-8f73-b17068f2b1ac
md" ### 31.2 Developing the mixture submodel."

# ╔═╡ 89c61623-a773-58c9-b79e-8ce307721e9e
md"
The simulator is written in Julia, with an explicit loop, independent of the model code (the book uses R). As in the book's code, ``N = 50``.
"

# ╔═╡ d0433e13-69d5-518e-8882-cbaed5b9ad85
function generate_mixture(rng; N = 50)
	mu1 = 3 + randn(rng); mu2 = 3 + randn(rng); theta = rand(rng)
	y = zeros(Int, N)
	for n in 1:N
		y[n] = rand(rng) < theta ? rand(rng, Poisson(exp(mu1))) : rand(rng, Poisson(exp(mu2)))
	end
	((; mu1, mu2, theta), (; N, y))
end;

# ╔═╡ 75287048-dda4-570a-877f-8348ef75ad8b
md"""###### The Stan program of the CmdStan notebook, the first attempt (`stan_mixture_first`):
```stan
data {
  int<lower=0> N;
  array[N] int y;
}
parameters {
  real mu1;
  real mu2;
  real<lower=0, upper=1> theta;
}
model {
  target += log_mix(theta, poisson_log_lpmf(y | mu1), poisson_log_lpmf(y | mu2));
  target += normal_lpdf(mu1 | 3, 1);
  target += normal_lpdf(mu2 | 3, 1);
}
```
###### The DynamicHMC translation, bug included: Stan's `log_mix(theta, lp1, lp2)` is `logaddexp(log(theta) + lp1, log1p(-theta) + lp2)`, and `poisson_log_lpmf(y | mu)` of the whole array is ``\sum_n (y_n \mu - e^{\mu})`` (the constant ``-\sum_n \log y_n!`` is the same in both terms and left out). `<lower=0, upper=1>` is `as𝕀`."""

# ╔═╡ 7dfe011a-569f-5557-9015-a1d879979440
begin
	struct MixtureFirst
		y::Vector{Int}
	end
	MixtureFirst(data::NamedTuple) = MixtureFirst(data.y)
	function (m::MixtureFirst)(θ)
		(; mu1, mu2, theta) = θ
		s, N = sum(m.y), length(m.y)
		lp1 = s * mu1 - N * exp(mu1)          # poisson_log_lpmf(y | mu1), all observations
		lp2 = s * mu2 - N * exp(mu2)
		logaddexp(log(theta) + lp1, log1p(-theta) + lp2) +
			logpdf(Normal(3, 1), mu1) + logpdf(Normal(3, 1), mu2)
	end
	t_mixture = as((mu1 = asℝ, mu2 = asℝ, theta = as𝕀))
end;

# ╔═╡ 8d4038aa-db8c-5067-8e2a-21c4c742e3df
# pairs plot of the draws, colored by chain (the draws of a DynamicHMC run are stacked by chain)
function pairs_plot(post, vars; nchains = 4, size = (650, 600))
	f = Figure(; size)
	n = length(vars)
	chain = repeat(1:nchains; inner = nrow(post) ÷ nchains)
	for i in 1:n, j in 1:n
		ax = Axis(f[i, j]; xlabel = i == n ? vars[j] : "", ylabel = j == 1 ? vars[i] : "")
		if i == j
			hist!(ax, post[:, vars[i]]; bins = 30, color = (:steelblue, 0.7))
		elseif i > j
			for c in 1:nchains
				d = post[chain .== c, :]
				scatter!(ax, d[:, vars[j]], d[:, vars[i]]; markersize = 3, color = (Makie.wong_colors()[c], 0.5))
			end
		else
			hidedecorations!(ax); hidespines!(ax)
		end
	end
	f
end;

# ╔═╡ 3be1db58-c578-55ea-bf52-7c4fa68c8752
begin
	truth_1, data_1 = generate_mixture(Xoshiro(68455554))
	r_first = dhmc_sample(MixtureFirst(data_1), t_mixture; rng = Xoshiro(1))
	post_first = posterior_df(r_first)
	(truth = truth_1, divergent = divergences(r_first),
	 rhat = round.([rhat(draws_matrix(r_first, v)) for v in ["mu1", "mu2", "theta"]]; digits = 2))
end

# ╔═╡ 768cfdcb-e0fe-5ef4-988d-605fd67004e5
pairs_plot(post_first, ["mu1", "mu2", "theta"])

# ╔═╡ 7c196170-e7c6-53df-9207-418f611bfd8a
md"
Figure 31.1: pairs plot for the first attempt: either mu1 is determined and mu2 has its prior range, or the other way around (depending on the chain), and theta barely differs from its prior.

The bug: `poisson_log_lpmf(y | mu1)` is the sum of the log probabilities of all elements of ``y``, so the program is a mixture in which all observations come from one component. `log_mix` must be applied to each observation.
"

# ╔═╡ a1d701fa-64fe-5c33-910c-eee3b0869ffa
md"""###### The Stan program with `log_mix` per observation (`stan_mixture_fixed_log_mix`):
```stan
data {
  int<lower=0> N;
  array[N] int y;
}
parameters {
  real mu1;
  real mu2;
  real<lower=0, upper=1> theta;
}
model {
  for(n in 1:N) {
    target += log_mix(theta,
                      poisson_log_lpmf(y[n] | mu1),
                      poisson_log_lpmf(y[n] | mu2));
  }
  target += normal_lpdf(mu1 | 3, 1);
  target += normal_lpdf(mu2 | 3, 1);
}
```
###### The DynamicHMC translation: one `logaddexp` per observation (again without the constant ``-\log y_n!``), with the same transformation `t_mixture`."""

# ╔═╡ fa644699-a90b-50a1-915a-2b1d117435bd
begin
	struct MixtureLogMix
		y::Vector{Int}
	end
	MixtureLogMix(data::NamedTuple) = MixtureLogMix(data.y)
	function (m::MixtureLogMix)(θ)
		(; mu1, mu2, theta) = θ
		lt, l1t, e1, e2 = log(theta), log1p(-theta), exp(mu1), exp(mu2)
		lp = logpdf(Normal(3, 1), mu1) + logpdf(Normal(3, 1), mu2)
		for yn in m.y
			lp += logaddexp(lt + yn * mu1 - e1, l1t + yn * mu2 - e2)
		end
		lp
	end
end;

# ╔═╡ b34faa88-d383-5033-8047-72b7a993d7a8
begin
	fits_log_mix = [dhmc_sample(MixtureLogMix(generate_mixture(Xoshiro(s))[2]), t_mixture; rng = Xoshiro(1)) for s in 1:10]
	diag_log_mix = [(dataset = s, max_rhat = round(maximum(rhat(draws_matrix(r, v)) for v in ["mu1", "mu2", "theta"]); digits = 2),
		divergent = divergences(r)) for (s, r) in enumerate(fits_log_mix)]
	DataFrame(diag_log_mix)
end

# ╔═╡ f8bbec61-1dbe-547b-8de8-26bf8bf09b75
let i = findmax(d -> d.max_rhat, diag_log_mix)[2]
	pairs_plot(posterior_df(fits_log_mix[i]), ["mu1", "mu2", "theta"])
end

# ╔═╡ 3150d4da-9bdf-5117-9f2b-301d07abb824
md"
Figure 31.2: a pairs plot for a fit (the one with the largest ``\hat{R}`` of 10 simulated datasets) after fixing `log_mix`: two distinct modes. With DynamicHMC, as with Stan in the CmdStan notebook, 6 of the 10 datasets give ``\hat{R}`` > 1.5; the book: roughly 1 in 8 fits with 4 chains works without visible problems. Swapping mu1 and mu2 and changing theta to 1 - theta leaves the posterior unchanged (label switching).

An ordered vector removes this multimodality; the simulator then sorts the two component means.
"

# ╔═╡ 221b2e3a-100d-54b3-80b9-00de13a8c1a0
md"""###### The Stan program with an ordered vector (`stan_mixture_fixed_ordered`):
```stan
data {
  int<lower=0> N;
  array[N] int y;
}
parameters {
  ordered[2] mu;
  real<lower=0, upper=1> theta;
}
model {
  for(n in 1:N) {
    target += log_mix(theta,
                      poisson_log_lpmf(y[n] | mu[1]),
                      poisson_log_lpmf(y[n] | mu[2]));
  }
  target += normal_lpdf(mu | 3, 1);
}
```
###### The DynamicHMC translation: Stan's `ordered[2]` is `OrderedVector(2)` of the support package (the same transform as Stan's, ``\mu_2 = \mu_1 + e^{x_2}``); the draws are named `mu.1` and `mu.2`, as in Stan."""

# ╔═╡ d5962849-1816-563c-beff-10423626a27a
begin
	struct MixtureOrdered
		y::Vector{Int}
	end
	MixtureOrdered(data::NamedTuple) = MixtureOrdered(data.y)
	function (m::MixtureOrdered)(θ)
		(; mu, theta) = θ
		lt, l1t, e1, e2 = log(theta), log1p(-theta), exp(mu[1]), exp(mu[2])
		lp = logpdf(Normal(3, 1), mu[1]) + logpdf(Normal(3, 1), mu[2])
		for yn in m.y
			lp += logaddexp(lt + yn * mu[1] - e1, l1t + yn * mu[2] - e2)
		end
		lp
	end
	t_ordered = as((mu = OrderedVector(2), theta = as𝕀))
end;

# ╔═╡ 0e856911-dc5b-5284-b629-42647af0775c
function generate_ordered(rng; N = 50)
	mu = sort(3 .+ randn(rng, 2)); theta = rand(rng)
	y = zeros(Int, N)
	for n in 1:N
		y[n] = rand(rng) < theta ? rand(rng, Poisson(exp(mu[1]))) : rand(rng, Poisson(exp(mu[2])))
	end
	((; var"mu.1" = mu[1], var"mu.2" = mu[2], theta), (; N, y))
end;

# ╔═╡ 0292828a-1b22-5a61-86e2-781435d91a58
begin
	fits_ordered = [dhmc_sample(MixtureOrdered(generate_ordered(Xoshiro(s))[2]), t_ordered; rng = Xoshiro(1)) for s in 1:10]
	diag_ordered = [(dataset = s, mu = round.(collect(generate_ordered(Xoshiro(s))[1])[1:2]; digits = 2),
		max_rhat = round(maximum(rhat(draws_matrix(r, v)) for v in ["mu.1", "mu.2", "theta"]); digits = 2),
		divergent = divergences(r)) for (s, r) in enumerate(fits_ordered)]
	DataFrame(diag_ordered)
end

# ╔═╡ 4883d61c-4300-5c67-9e0c-3bb9723cebb1
let i = findmax(d -> d.divergent, diag_ordered)[2]
	pairs_plot(posterior_df(fits_ordered[i]), ["mu.1", "mu.2", "theta"])
end

# ╔═╡ 8eae3e55-70b4-5eab-9165-527253afcfa8
md"
Figure 31.3: a fit that remains problematic with the ordering constraint (the one with the most divergent transitions). When the two simulated means are close, the data cannot separate the components: theta has modes near 0 and 1 and the constrained geometry is hard for HMC.

For SBC we can drop the datasets whose fits had divergent transitions: this depends only on the data, not on the parameters, so the SBC identity still holds for the remaining datasets.
"

# ╔═╡ 50c1dc3a-3186-504a-821f-482ae9bdf501
begin
	M = 100
	t_sbc_ordered = @elapsed sbc_ordered = dhmc_sbc_run(MixtureOrdered, t_ordered, generate_ordered, 100; vars = ["mu.1", "mu.2", "theta"], M, seed = 2)
	sbc_ordered_ok = sbc_ordered[sbc_ordered.divergent .== 0, :]
	(seconds = round(t_sbc_ordered), datasets = length(unique(sbc_ordered.sim)), with_divergences = length(unique(sbc_ordered.sim[sbc_ordered.divergent .> 0])),
	 kept = length(unique(sbc_ordered_ok.sim)))
end

# ╔═╡ 92ed7821-a3a8-5759-b252-b8608c30d164
let
	f1 = sbc_plot(sbc_ordered_ok; M, kind = :hist, title = "ranks")
	f2 = sbc_plot(sbc_ordered_ok; M, title = "ECDF difference")
	(f1, f2)
end

# ╔═╡ 08aecaea-7019-5e51-a171-e6ea1d6bea66
md"
Figure 31.4: rank histograms and ECDF difference plots for the ordered mixture submodel, after discarding the fits with divergent transitions (book: roughly 1 in 4 datasets; here 23 of 100, the CmdStan notebook 24). There are no big problems: the gamma statistics of all three variables are well above their 95% threshold.
"

# ╔═╡ 8e40be36-edec-5603-8eac-6d2b72a6f6cb
md" ### Comparison with Stan.

###### The three Stan programs of the CmdStan notebook, run with CmdStan.jl, each for one dataset fit above by both samplers (4 chains of 1000 draws): the first attempt for `data_1` (Figure 31.1), the fixed `log_mix` version for the dataset of the 10 with the smallest ``\hat{R}`` and the ordered version for the first of the 10 datasets without divergent transitions. Set `BWP_STAN=true` (and have a CmdStan installation) to run them.

###### The first two programs have multimodal posteriors: each chain of either sampler ends up in one of the modes, so their means only agree when both samplers happen to visit the modes in the same proportions. In the test run the first program differs by up to ``|z| = 0.22`` (mu2): that is this multimodality, not a difference between the samplers. The fixed `log_mix` dataset with the smallest ``\hat{R}`` has two similar component means, so theta stays close to its prior and the chains move between the modes; there both samplers agree within ``|z| < 0.1``, as they do for the ordered program."

# ╔═╡ 170398fa-5133-55e9-8c3a-e02bff2d6537
stan_mixture_first = "
data {
  int<lower=0> N;
  array[N] int y;
}
parameters {
  real mu1;
  real mu2;
  real<lower=0, upper=1> theta;
}
model {
  target += log_mix(theta, poisson_log_lpmf(y | mu1), poisson_log_lpmf(y | mu2));
  target += normal_lpdf(mu1 | 3, 1);
  target += normal_lpdf(mu2 | 3, 1);
}
";

# ╔═╡ d4461310-9c6a-55e8-97d6-153e3890b6d3
stan_mixture_fixed_log_mix = "
data {
  int<lower=0> N;
  array[N] int y;
}
parameters {
  real mu1;
  real mu2;
  real<lower=0, upper=1> theta;
}
model {
  for(n in 1:N) {
    target += log_mix(theta,
                      poisson_log_lpmf(y[n] | mu1),
                      poisson_log_lpmf(y[n] | mu2));
  }
  target += normal_lpdf(mu1 | 3, 1);
  target += normal_lpdf(mu2 | 3, 1);
}
";

# ╔═╡ 8658c30c-ef0e-5b0f-92b7-02108e03f457
stan_mixture_fixed_ordered = "
data {
  int<lower=0> N;
  array[N] int y;
}
parameters {
  ordered[2] mu;
  real<lower=0, upper=1> theta;
}
model {
  for(n in 1:N) {
    target += log_mix(theta,
                      poisson_log_lpmf(y[n] | mu[1]),
                      poisson_log_lpmf(y[n] | mu[2]));
  }
  target += normal_lpdf(mu | 3, 1);
}
";

# ╔═╡ 476713c0-bbd7-5118-b121-0bec2d34a56e
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ bf219281-7f8c-5341-a6bf-424f5cf720bc
if compare_stan
	using CmdStan
end

# ╔═╡ f622b0a2-085f-5e02-808f-a8ac44d0555c
if compare_stan
	res_first = compare_with_stan("mixture_first", stan_mixture_first, data_1, post_first; seed = 1)
	res_first.comparison
end

# ╔═╡ c8c7b6b6-fc22-5994-a5a6-b95296f48a01
if compare_stan
	i_log_mix = findmin(d -> d.max_rhat, diag_log_mix)[2]
	res_log_mix = compare_with_stan("mixture_fixed_log_mix", stan_mixture_fixed_log_mix,
		generate_mixture(Xoshiro(i_log_mix))[2], posterior_df(fits_log_mix[i_log_mix]); seed = 1)
	res_log_mix.comparison
end

# ╔═╡ eb38067e-2181-589c-9f10-56b52636b8ca
if compare_stan
	i_ordered = findfirst(d -> d.divergent == 0, diag_ordered)
	res_ordered = compare_with_stan("mixture_fixed_ordered", stan_mixture_fixed_ordered,
		generate_ordered(Xoshiro(i_ordered))[2], posterior_df(fits_ordered[i_ordered]); seed = 1)
	res_ordered.comparison
end

# ╔═╡ 9fba9ec8-04ee-5ed4-9380-1895d03ab855
if compare_stan
	stan_comparison = vcat(res_first.comparison, res_log_mix.comparison, res_ordered.comparison; cols = :union)
end

# ╔═╡ 751855f2-c2c5-5a3c-88e3-9a4c594684e2
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ a84f217c-5912-5c3f-934b-473317c8a847
if compare_stan
	stan_timing = DataFrame([res_first.timing, res_log_mix.timing, res_ordered.timing])
end

# ╔═╡ Cell order:
# ╠═00d017ad-95ec-5ac5-8af8-7a4335fd2f51
# ╠═1f674238-b49f-5bfe-8ec7-1a256c8fa669
# ╠═579e438a-6116-53c2-b367-33691f457f0e
# ╟─35206b84-dbf1-5e89-93d5-f45e222afc26
# ╟─80f50ee0-8837-5b80-8068-3f5ef821606f
# ╠═aaf21cf1-47a0-5886-973d-4af383c80614
# ╟─6b630655-96a2-5ab5-8d91-46f2755e6aa9
# ╠═63fdefd1-9583-526d-a335-535bf593c26f
# ╟─24a08a65-0639-5305-8f73-b17068f2b1ac
# ╟─89c61623-a773-58c9-b79e-8ce307721e9e
# ╠═d0433e13-69d5-518e-8882-cbaed5b9ad85
# ╟─75287048-dda4-570a-877f-8348ef75ad8b
# ╠═7dfe011a-569f-5557-9015-a1d879979440
# ╠═8d4038aa-db8c-5067-8e2a-21c4c742e3df
# ╠═3be1db58-c578-55ea-bf52-7c4fa68c8752
# ╠═768cfdcb-e0fe-5ef4-988d-605fd67004e5
# ╟─7c196170-e7c6-53df-9207-418f611bfd8a
# ╟─a1d701fa-64fe-5c33-910c-eee3b0869ffa
# ╠═fa644699-a90b-50a1-915a-2b1d117435bd
# ╠═b34faa88-d383-5033-8047-72b7a993d7a8
# ╠═f8bbec61-1dbe-547b-8de8-26bf8bf09b75
# ╟─3150d4da-9bdf-5117-9f2b-301d07abb824
# ╟─221b2e3a-100d-54b3-80b9-00de13a8c1a0
# ╠═d5962849-1816-563c-beff-10423626a27a
# ╠═0e856911-dc5b-5284-b629-42647af0775c
# ╠═0292828a-1b22-5a61-86e2-781435d91a58
# ╠═4883d61c-4300-5c67-9e0c-3bb9723cebb1
# ╟─8eae3e55-70b4-5eab-9165-527253afcfa8
# ╠═50c1dc3a-3186-504a-821f-482ae9bdf501
# ╠═92ed7821-a3a8-5759-b252-b8608c30d164
# ╟─08aecaea-7019-5e51-a171-e6ea1d6bea66
# ╟─8e40be36-edec-5603-8eac-6d2b72a6f6cb
# ╠═170398fa-5133-55e9-8c3a-e02bff2d6537
# ╠═d4461310-9c6a-55e8-97d6-153e3890b6d3
# ╠═8658c30c-ef0e-5b0f-92b7-02108e03f457
# ╠═476713c0-bbd7-5118-b121-0bec2d34a56e
# ╠═bf219281-7f8c-5341-a6bf-424f5cf720bc
# ╠═f622b0a2-085f-5e02-808f-a8ac44d0555c
# ╠═c8c7b6b6-fc22-5994-a5a6-b95296f48a01
# ╠═eb38067e-2181-589c-9f10-56b52636b8ca
# ╠═9fba9ec8-04ee-5ed4-9380-1895d03ab855
# ╟─751855f2-c2c5-5a3c-88e3-9a4c594684e2
# ╠═a84f217c-5912-5c3f-934b-473317c8a847
