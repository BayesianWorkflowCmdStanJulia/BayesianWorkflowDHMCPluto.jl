### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ b362b1d4-e902-5adb-9ba5-9d709e21956a
using Pkg

# ╔═╡ 89830591-d502-530b-9914-2978a3de0e14
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 6b644256-fa26-5696-b5be-b756dc0c9318
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 14f93492-f653-563b-9953-b6380bc34e18
md" ## Chapter 14.4 - Simulation-based calibration checking: exercises 14.1 and 14.2."

# ╔═╡ 45590a09-37bf-5ae8-bea2-7d240e1460b6
md" ##### Set page layout for notebook."

# ╔═╡ e024489c-907c-5345-b196-9fbfbc77f5ac
notebook_layout()

# ╔═╡ 66e348a6-4b64-55c7-b79f-b19c6c3273c2
md"""
SBC for the reciprocal regression of exercise 12.4 (14.1) and for the bioassay model of Section 3.5 (14.2). Exercises 14.3 and 14.4 and exercise 14.5 (the exam model of Section 4.4) are in the next two notebooks.

The CmdStan notebook fits each simulated dataset with CmdStan through `sbc_run` of BayesianWorkflowCmdStanPlutoSupport. Here `dhmc_sbc_run` (the cell below) does the same with DynamicHMC.jl: it takes the same arguments as `sbc_run`, except that the `StanModel` is replaced by a function that builds the DynamicHMC model for a dataset and its transformation, and it returns the same table. The simulated datasets are the same as in the CmdStan notebook (same generators, same seeds). The Stan programs are run once each, for one representative dataset, in the comparison section at the end of the notebook (set `BWP_STAN=true`).
"""

# ╔═╡ b0f37fc8-2d47-5244-9a83-c24ba5b8d457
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

# ╔═╡ bebdeebc-de8a-5123-93ed-4b2e18e54882
M = 99;

# ╔═╡ 4097c526-697a-5f03-822b-d6a93f5211f9
# rank uniformity and sampler problems by variable, for one or more SBC runs
function sbc_table(sbc; by = :variable)
	combine(groupby(sbc, by), :rank => (r -> sbc_gamma(r, M)) => :gamma, :rank => length => :simulations,
		:divergent => (d -> mean(d .> 0)) => :fits_with_divergences, :max_rhat => (r -> mean(r .> 1.01)) => :fits_with_rhat_above_1_01)
end;

# ╔═╡ 02b37716-cd6a-5cca-b8c7-801e64b7619d
md" ### Exercise 14.1: SBC for ``y_i \sim \text{normal}(1/(a + b x_i), \sigma)``."

# ╔═╡ eea39a99-492b-5ec5-b2ed-4bc4cd1fe78b
md"
The model of exercise 12.4 with ``a, b \sim \text{normal}^+(0, 1)`` and ``\sigma \sim \text{exponential}(1)``, and ``x_i \sim \text{uniform}(0, 10)`` drawn once and kept fixed.
"

# ╔═╡ d0f5ca07-8a4d-5941-a565-07607a342537
md"""###### The Stan program of the CmdStan notebook (`stan_recip`):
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
  sigma ~ exponential(1);
  y ~ normal(1 ./ (a + b * x), sigma);
}
```
###### The DynamicHMC translation; `Recip(data)` builds it for a simulated dataset."""

# ╔═╡ 9ca10b6f-b26c-5256-91b3-fad1edcc612c
begin
	struct Recip
		x::Vector{Float64}
		y::Vector{Float64}
	end
	Recip(data::NamedTuple) = Recip(data.x, data.y)
	function (m::Recip)(θ)
		(; a, b, sigma) = θ
		logpdf(Normal(0, 1), a) + logpdf(Normal(0, 1), b) + logpdf(Exponential(1), sigma) +
			sum(logpdf.(Normal.(1 ./ (a .+ b .* m.x), sigma), m.y))
	end
	t_recip = as((a = asℝ₊, b = asℝ₊, sigma = asℝ₊))
end;

# ╔═╡ daf636a3-06c8-54d6-a75f-101bea28faea
begin
	x_recip = 10 .* rand(Xoshiro(141), 100)
	function gen_recip(rng, N)
		a, b, σ = abs(randn(rng)), abs(randn(rng)), randexp(rng)
		x = x_recip[1:N]
		((a = a, b = b, sigma = σ), (N = N, x = x, y = 1 ./ (a .+ b .* x) .+ σ .* randn(rng, N)))
	end
	sbc_recip = reduce(vcat, [DataFrames.transform(dhmc_sbc_run(Recip, t_recip, rng -> gen_recip(rng, N), 300; vars = ["a", "b", "sigma"], M,
			ndraws = 250, seed = 10 + N), [] => (() -> N) => :N) for N in [100, 10, 1]])
	thr_300 = sbc_gamma_threshold(300, M)
	(gamma_threshold_95 = thr_300, table = sbc_table(sbc_recip; by = [:N, :variable]))
end

# ╔═╡ be524ffd-f439-544d-9ad0-a4069c2bb7bd
sbc_plot(DataFrames.transform(sbc_recip, [:N, :variable] => ByRow((n, v) -> "N = $n: $v") => :variable); M,
	title = "SBC for the reciprocal regression")

# ╔═╡ a7416e01-8b1b-5a3a-a515-040486a45108
md"
(a) With ``N = 100`` all three parameters pass the uniformity check (a ``\gamma`` above the threshold), and 10% of the fits have divergent transitions (with CmdStan 9%, where ``a`` passed only just).

(b) With less data the sampler has more trouble: 54% of the fits have divergences for ``N = 10`` and 88% for ``N = 1`` (with CmdStan 54% and 89%). For ``N = 10`` the ranks still pass. For ``N = 1`` the ranks of ``\sigma`` fail clearly, as with CmdStan. In theory SBC works for any amount of data (with ``N = 1`` the posterior is close to the prior, and calibration still holds), but only if the sampler explores the posterior; here it does not, the posterior of ``a`` and ``b`` given one observation has the funnel-like shapes of exercise 12.4, and SBC detects the result. (The fraction of fits with ``\hat{R}`` above 1.01 is high everywhere; with 250 draws per chain that threshold is strict, see exercise 11.5.)
"

# ╔═╡ d958a1a8-b47d-5ec6-ae32-29a154cfb591
md" ### Exercise 14.2: SBC for the bioassay model."

# ╔═╡ 2c93e1c7-a2e0-5d6a-8ca9-a1f696c91d1a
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

# ╔═╡ 3845dac3-3b69-5a58-b91c-afb1041d466c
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

# ╔═╡ ec856f99-dc6f-56a3-9445-ec7dbd668426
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
	sbc_bio5 = sbc_bioassay()
	(gamma_threshold_95 = sbc_gamma_threshold(500, M), table = sbc_table(sbc_bio5))
end

# ╔═╡ 0317fcc3-6ccc-57c6-b9e9-ef8e1fa38d8b
sbc_plot(sbc_bio5; M, kind = :hist, ncols = 2, title = "Bioassay model, normal(0, 5) priors, the design of the data")

# ╔═╡ 991a9842-1754-5ce7-99f3-1e5a122ea785
md"
(a) The ranks pass the uniformity check for both parameters, though 13% of the fits have some divergent transitions (as with CmdStan; posteriors of ``b`` piled up against its lower bound or stretched out by separated data).

(b) With flat priors there is nothing to draw the parameters from: SBC needs a proper prior to generate the true values, and the posterior must be the update of that same prior. (With flat priors the posterior is also improper for some of the simulated datasets: all deaths or no deaths in every group.)
"

# ╔═╡ f90415cb-6b23-5657-a393-de379b58bef7
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, each for one representative dataset: the reciprocal regression for the first simulated dataset with ``N = 100``, and the bioassay model for the real data with normal(0, 5) priors. Both samplers use 4 chains of 1000 draws. Set `BWP_STAN=true` (and have a CmdStan installation) to run them."

# ╔═╡ e57e41e2-4a25-5341-9efc-07340c15f34e
begin
	recip_data = gen_recip(Xoshiro(110), 100)[2]
	post_recip = posterior_df(dhmc_sample(Recip(recip_data), t_recip; rng = Xoshiro(1)))
	bio_data = (J = nrow(bioassay), x = bioassay.dose, N = bioassay.batch_size, y = bioassay.deaths, sigma0 = 5.0)
	post_bio = posterior_df(dhmc_sample(BioSBC(bio_data), t_bio; rng = Xoshiro(1)))
	(recip = model_summary(post_recip, [:a, :b, :sigma]), bioassay = model_summary(post_bio, [:a, :b]))
end

# ╔═╡ 25dfa6f2-c807-5d20-98bf-09cde3aaf967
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
  sigma ~ exponential(1);
  y ~ normal(1 ./ (a + b * x), sigma);
}
";

# ╔═╡ 3c79dab3-2540-5bc1-861c-fb5018f60e06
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

# ╔═╡ 5d365259-afef-5ecc-8218-ea90fb477f48
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 6d6dc731-bf8e-5f88-8997-ecaeaaefb100
if compare_stan
	using CmdStan
end

# ╔═╡ 5c3aad7f-2864-58f0-a15d-aad7e1a8fc7c
if compare_stan
	begin
		res_recip = compare_with_stan("recip", stan_recip, recip_data, post_recip; seed = 1)
		res_bio = compare_with_stan("bioassay", stan_bio, bio_data, post_bio; seed = 1)
		vcat(res_recip.comparison, res_bio.comparison)
	end
end

# ╔═╡ 2cff49f0-b1f1-59d1-ad19-f07b1972810a
if compare_stan
	stan_comparison = vcat(res_recip.comparison, res_bio.comparison; cols = :union)
end

# ╔═╡ 99cc5663-90ce-53f1-a5b5-a49cfea41505
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ 43bc88be-e203-52e2-811f-5e512297da33
if compare_stan
	stan_timing = DataFrame([res_recip.timing, res_bio.timing])
end

# ╔═╡ Cell order:
# ╠═b362b1d4-e902-5adb-9ba5-9d709e21956a
# ╠═89830591-d502-530b-9914-2978a3de0e14
# ╠═6b644256-fa26-5696-b5be-b756dc0c9318
# ╟─14f93492-f653-563b-9953-b6380bc34e18
# ╟─45590a09-37bf-5ae8-bea2-7d240e1460b6
# ╠═e024489c-907c-5345-b196-9fbfbc77f5ac
# ╟─66e348a6-4b64-55c7-b79f-b19c6c3273c2
# ╠═b0f37fc8-2d47-5244-9a83-c24ba5b8d457
# ╠═bebdeebc-de8a-5123-93ed-4b2e18e54882
# ╠═4097c526-697a-5f03-822b-d6a93f5211f9
# ╟─02b37716-cd6a-5cca-b8c7-801e64b7619d
# ╟─eea39a99-492b-5ec5-b2ed-4bc4cd1fe78b
# ╟─d0f5ca07-8a4d-5941-a565-07607a342537
# ╠═9ca10b6f-b26c-5256-91b3-fad1edcc612c
# ╠═daf636a3-06c8-54d6-a75f-101bea28faea
# ╠═be524ffd-f439-544d-9ad0-a4069c2bb7bd
# ╟─a7416e01-8b1b-5a3a-a515-040486a45108
# ╟─d958a1a8-b47d-5ec6-ae32-29a154cfb591
# ╟─2c93e1c7-a2e0-5d6a-8ca9-a1f696c91d1a
# ╠═3845dac3-3b69-5a58-b91c-afb1041d466c
# ╠═ec856f99-dc6f-56a3-9445-ec7dbd668426
# ╠═0317fcc3-6ccc-57c6-b9e9-ef8e1fa38d8b
# ╟─991a9842-1754-5ce7-99f3-1e5a122ea785
# ╟─f90415cb-6b23-5657-a393-de379b58bef7
# ╠═e57e41e2-4a25-5341-9efc-07340c15f34e
# ╠═25dfa6f2-c807-5d20-98bf-09cde3aaf967
# ╠═3c79dab3-2540-5bc1-861c-fb5018f60e06
# ╠═5d365259-afef-5ecc-8218-ea90fb477f48
# ╠═6d6dc731-bf8e-5f88-8997-ecaeaaefb100
# ╠═5c3aad7f-2864-58f0-a15d-aad7e1a8fc7c
# ╠═2cff49f0-b1f1-59d1-ad19-f07b1972810a
# ╟─99cc5663-90ce-53f1-a5b5-a49cfea41505
# ╠═43bc88be-e203-52e2-811f-5e512297da33
