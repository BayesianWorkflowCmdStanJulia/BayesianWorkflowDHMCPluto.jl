### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 53b42587-a8be-538a-bd35-f2395da70406
using Pkg

# ╔═╡ 55c02d48-4871-5882-a464-e590e49f49fc
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 44d9e666-760f-533a-8aa4-4556a6b5a3b0
begin
	# Graphics related packages
	using CairoMakie

	# Optimization (L-BFGS) for the variational approximation (ADVI)
	using Optim

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ a9601668-2062-51de-ad57-292b00cfeb80
md" ## Chapter 14.3 - Simulation-based calibration checking: incorporating calibration checking into workflow."

# ╔═╡ 116a536e-7bdd-56f6-b7f1-67081f70e0c5
md" ##### Set page layout for notebook."

# ╔═╡ a2edc57f-e554-5e8f-a15c-e3b68930a162
notebook_layout()

# ╔═╡ 7700771c-ab96-5b14-9a18-e02f5a1b484f
md"""
Section 14.3 of the book has no code; this notebook illustrates its points: wide priors produce extreme simulated datasets (a logistic regression with normal(0, 100) priors) and a rejection step for them, SBC as a test that a model implementation matches its generator, and posterior SBC for the bioassay model, which can detect an approximate inference algorithm that is not coherent with Bayesian updating.

The CmdStan notebook fits each simulated dataset with CmdStan through `sbc_run` of BayesianWorkflowCmdStanPlutoSupport. Here `dhmc_sbc_run` (the first cell below) does the same with DynamicHMC.jl: it takes the same arguments as `sbc_run`, except that the `StanModel` is replaced by a function that builds the DynamicHMC model for a dataset and its transformation, and it returns the same table. The simulated datasets of the prior SBC runs are the same as in the CmdStan notebook (same generators, same seeds). CmdStan's mean-field ADVI (`Variational()`) is replaced by `advi` of the 13.02 notebook (the second cell below): it finds the optimum of the ELBO with L-BFGS on a fixed set of draws, where Stan's ADVI uses stochastic gradient ascent. The Stan programs are run once each, for one representative dataset, in the comparison section at the end of the notebook (set `BWP_STAN=true`).
"""

# ╔═╡ 07084e38-7e32-54a7-b6df-ae02b80ae866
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

# ╔═╡ 3aa5c81a-f2c9-5874-a1b8-867acce236d9
# Helper, candidate for the support package
begin
	const FD = BayesianWorkflowDHMCPlutoSupport.ForwardDiff

	"""
	    unconstrained_logdensity(model, t)

	The log density of `model` on the unconstrained scale of transformation `t`,
	the log Jacobian included (Stan's `lp__`), as a function of a vector.
	"""
	unconstrained_logdensity(model, t) = x -> begin
		θ, lj = TransformVariables.transform_and_logjac(t, x)
		model(θ) + lj
	end

	# draws (columns of X, unconstrained) as a DataFrame of the parameters, Stan's names
	function draws_df(t, X)
		θs = [TransformVariables.transform(t, x) for x in eachcol(X)]
		names = BayesianWorkflowDHMCPlutoSupport.flat_names(first(θs))
		DataFrame(permutedims(reduce(hcat, BayesianWorkflowDHMCPlutoSupport.flat_values.(θs))), names)
	end

	"""
	    advi(model, t; family = :meanfield, draws = 4000, n_mc = 1000, rng)

	ADVI: the normal approximation (on the unconstrained scale of `t`) that maximizes
	the ELBO, mean-field (`family = :meanfield`, diagonal covariance) or full-rank
	(`:fullrank`). The ELBO is estimated with `n_mc` fixed standard normal draws and
	maximized with L-BFGS. Returns `draws` draws of the parameters, with `log_p__`
	(the log density) and `log_g__` (the approximation's log density), as CmdStan's
	`Variational`, and the approximation itself as metadata `"q"`.
	"""
	function advi(model, t; family = :meanfield, draws = 4000, n_mc = 1000, rng = Random.default_rng())
		lp = unconstrained_logdensity(model, t)
		d = TransformVariables.dimension(t)
		E = randn(rng, d, n_mc)
		lower = [(i, j) for j in 1:d for i in j:d]
		function scale(p)
			family == :meanfield && return Diagonal(exp.(p[d+1:2d]))
			L = zeros(eltype(p), d, d)
			for (k, (i, j)) in enumerate(lower)
				L[i, j] = i == j ? exp(p[d+k]) : p[d+k]
			end
			LowerTriangular(L)
		end
		function negelbo(p)
			μ, L = p[1:d], scale(p)
			v = -(sum(lp(μ .+ L * E[:, s]) for s in 1:n_mc) / n_mc + sum(log, diag(L)))
			isfinite(v) ? v : oftype(v, Inf)
		end
		p0 = zeros(family == :meanfield ? 2d : d + length(lower))
		res = Optim.optimize(negelbo, (G, p) -> FD.gradient!(G, negelbo, p), p0, Optim.LBFGS())
		p̂ = Optim.minimizer(res)
		L = Matrix(scale(p̂))
		q = MvNormal(p̂[1:d], Symmetric(L * L'))
		X = rand(rng, q, draws)
		df = draws_df(t, X)
		df.log_p__ = [lp(x) for x in eachcol(X)]
		df.log_g__ = logpdf(q, X)
		metadata!(df, "q", q)
	end
end;

# ╔═╡ e68c03ec-014d-5893-831a-778c5685d8d3
M = 99;

# ╔═╡ a9a5a8a2-e35e-5a37-aa0b-396d0e47b805
md" ### Wide priors and extreme simulated data."

# ╔═╡ efa31fdd-e5c2-5fe2-a1f3-42d82d1d4c59
md"
``\Pr(y_i = 1) = \text{logit}^{-1}(a + b x_i)`` with ``x_i`` evenly spaced in ``[-2, 2]``, ``n = 50``. Fraction of prior predictive datasets that are all 0's or all 1's, and fraction with fewer than 5 of either outcome, for normal(0, ``s``) priors on ``a`` and ``b``:
"

# ╔═╡ cd00e627-f35d-5661-ad70-ed1c5c34d6c1
begin
	x_lr = collect(range(-2, 2; length = 50))
	function gen_lr(rng, s)
		a, b = s * randn(rng), s * randn(rng)
		y = Int.(rand(rng, 50) .< logistic.(a .+ b .* x_lr))
		((a = a, b = b), (N = 50, x = x_lr, y = y, s = Float64(s)))
	end
	let rng = Xoshiro(144)
		DataFrame(map([1, 2.5, 10, 100]) do s
			ys = [gen_lr(rng, s)[2].y for _ in 1:4000]
			(prior_scale = s, all_same = mean(y -> all(==(y[1]), y), ys), fewer_than_5_of_one_outcome = mean(y -> min(sum(y), 50 - sum(y)) < 5, ys))
		end)
	end
end

# ╔═╡ 0afc0792-7c5e-571e-b735-55f6c2f34f51
md"
With normal(0, 100) priors, nearly every simulated dataset is separated or almost separated. SBC with these priors checks computation on data we will never see. A rejection step that discards datasets with fewer than 5 of either outcome depends only on the data, so it does not change the correct posterior of the datasets that are kept:
"

# ╔═╡ a0a74430-ce42-5048-81f5-ed0ca162de48
md"""###### The Stan program of the CmdStan notebook (`stan_logit_s`):
```stan
data {
  int<lower=0> N;
  vector[N] x;
  array[N] int<lower=0, upper=1> y;
  real<lower=0> s;
}
parameters {
  real a;
  real b;
}
model {
  a ~ normal(0, s);
  b ~ normal(0, s);
  y ~ bernoulli_logit(a + b * x);
}
```
###### The DynamicHMC translation; `LogitS(data)` builds it for a simulated dataset."""

# ╔═╡ 4633529d-2bba-57c2-b4c7-e2f7a6c70e12
begin
	struct LogitS
		x::Vector{Float64}
		y::Vector{Int}
		s::Float64
	end
	LogitS(data::NamedTuple) = LogitS(data.x, data.y, data.s)
	function (m::LogitS)(θ)
		(; a, b) = θ
		logpdf(Normal(0, m.s), a) + logpdf(Normal(0, m.s), b) + sum(logpdf.(BernoulliLogit.(a .+ b .* m.x), m.y))
	end
	t_ab = as((a = asℝ, b = asℝ))
end;

# ╔═╡ d6a5199c-38e3-5a7a-87f8-cade71c0e2d5
begin
	function gen_lr_rejection(rng, s)
		while true
			r = gen_lr(rng, s)
			y = r[2].y
			min(sum(y), 50 - sum(y)) >= 5 && return r
		end
	end
	sbc_wide = dhmc_sbc_run(LogitS, t_ab, rng -> gen_lr(rng, 100), 200; vars = ["a", "b"], M, ndraws = 250, seed = 3)
	sbc_rej = dhmc_sbc_run(LogitS, t_ab, rng -> gen_lr_rejection(rng, 100), 200; vars = ["a", "b"], M, ndraws = 250, seed = 4)
	DataFrame(run = ["no rejection", "rejection step"],
		median_abs_b = [median(abs.(sbc_wide.truth[sbc_wide.variable .== "b"])), median(abs.(sbc_rej.truth[sbc_rej.variable .== "b"]))],
		fits_with_divergences = [mean(sbc_wide.divergent[sbc_wide.variable .== "b"] .> 0), mean(sbc_rej.divergent[sbc_rej.variable .== "b"] .> 0)],
		fits_with_rhat_above_1_01 = [mean(sbc_wide.max_rhat[sbc_wide.variable .== "b"] .> 1.01), mean(sbc_rej.max_rhat[sbc_rej.variable .== "b"] .> 1.01)],
		gamma_b = [sbc_gamma(sbc_wide.rank[sbc_wide.variable .== "b"], M), sbc_gamma(sbc_rej.rank[sbc_rej.variable .== "b"], M)])
end

# ╔═╡ 59db7a9d-a3fb-5339-987b-1ca944636e96
let
	f = Figure(; size = (700, 620))
	for (i, (r, t)) in enumerate([(sbc_wide, "no rejection"), (sbc_rej, "with rejection step")]), (j, v) in enumerate(["a", "b"])
		rr = r.rank[r.variable .== v]
		z, lo, hi = sbc_ecdf_band(length(rr), M)
		e = [count(<(k), rr) for k in 1:M] ./ length(rr)
		ax = Axis(f[i, j]; title = "$v, $t", xlabel = "fractional rank", ylabel = "ECDF − uniform")
		band!(ax, z, lo .- z, hi .- z; color = (:steelblue, 0.25)); hlines!(ax, 0; color = :grey)
		lines!(ax, z, e .- z; color = :black)
	end
	f
end

# ╔═╡ 50dfecf6-cb47-575a-b482-bfac33070196
md"
Both pass the uniformity check with 200 simulations, and both have sampling problems in most fits (divergent transitions in 80% and 76% of the fits, ``\hat{R}`` above 1.01 in 96% or more; with CmdStan 81% and 77%, 95% or more): normal(0, 100) priors leave a posterior with long tails even when the data are not separated. The rejection step removes the datasets that are useless for the applied question, but it does not fix the prior, which is the real problem here.
"

# ╔═╡ bf013e56-0c17-57d2-8ee5-c4af231e2fd1
md" ### SBC as software testing."

# ╔═╡ 27de1abc-4ae4-52d8-99e0-ae52940d55dc
md"
A model implementation with a common mistake: the generator (the intended model) has ``y \sim \text{normal}(\mu, \sigma)``, but the Stan program (and its DynamicHMC translation) treats ``\sigma`` as a variance, `y ~ normal(mu, sqrt(sigma))`. Every single fit runs without problems and looks plausible; SBC shows the mismatch:
"

# ╔═╡ d5f8a1f4-77eb-595e-949a-1ffb2eb5816e
md"""###### The Stan program of the CmdStan notebook (`stan_normal_bug`):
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
  y ~ normal(mu, sqrt(sigma));
}
```
###### The DynamicHMC translation, with the same mistake."""

# ╔═╡ fd801104-2262-5d76-b64f-32edf2cbdf83
begin
	struct NormalBug
		y::Vector{Float64}
	end
	NormalBug(data::NamedTuple) = NormalBug(data.y)
	(m::NormalBug)(θ) = logpdf(Normal(0, 2), θ.mu) + logpdf(LogNormal(0, 0.5), θ.sigma) +
		loglikelihood(Normal(θ.mu, sqrt(θ.sigma)), m.y)
	t_normal = as((mu = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 44b35259-d30a-5e0d-aab3-71c0851d4b63
begin
	gen_normal(rng; N = 10) = (μ = 2randn(rng); σ = exp(0.5randn(rng)); ((mu = μ, sigma = σ), (N = N, y = μ .+ σ .* randn(rng, N))))
	sbc_bug = dhmc_sbc_run(NormalBug, t_normal, gen_normal, 500; vars = ["mu", "sigma"], M, ndraws = 250, seed = 5)
	sbc_plot(sbc_bug; M, kind = :hist, title = "The model uses σ as a variance")
end

# ╔═╡ e137a38c-527e-5ad8-84d5-99a0fcbfc12e
(gamma_mu = sbc_gamma(sbc_bug.rank[sbc_bug.variable .== "mu"], M), gamma_sigma = sbc_gamma(sbc_bug.rank[sbc_bug.variable .== "sigma"], M),
 threshold_95 = sbc_gamma_threshold(500, M), divergent_fits = sum(sbc_bug.divergent .> 0) ÷ 2)

# ╔═╡ f672ac6d-841c-5a73-a9f1-25a46859f6f3
md" ### Posterior SBC for the bioassay model."

# ╔═╡ ea8de444-202b-50ad-85ee-4641b35e42e2
md"
Posterior SBC (Säilynoja, Schmitt, et al. 2026) draws the parameters from the posterior given the real data, simulates new data, and fits the model to the real and the new data together. The ranks are uniform if the inference algorithm is coherent with Bayesian updating. NUTS against mean-field ADVI, for the bioassay data with normal(0, 5) priors and ``b > 0``:
"

# ╔═╡ 0f4a5c73-0ea2-5909-91ef-2889cd90ee51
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
###### The DynamicHMC translation: Stan's `<lower=0>` on `b` becomes `asℝ₊`, which makes the normal(0, ``\sigma_0``) prior a half-normal (the truncation constant does not matter)."""

# ╔═╡ c801e021-550e-59b6-9168-af2ded7423bd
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

# ╔═╡ 913b8734-643d-5746-998b-297a8a3f141f
begin
	bioassay = CSV.read(bw_datadir("bioassay", "bioassay.csv"), DataFrame)
	bio_data = (J = nrow(bioassay), x = bioassay.dose, N = bioassay.batch_size, y = bioassay.deaths, sigma0 = 5.0)
	post_bio = posterior_df(dhmc_sample(BioSBC(bio_data), t_bio; ndraws = 2500, rng = Xoshiro(6)))
	function gen_post_sbc(rng)
		s = rand(rng, 1:nrow(post_bio))
		a, b = post_bio.a[s], post_bio.b[s]
		y_new = rand.(rng, Binomial.(bio_data.N, logistic.(a .+ b .* bio_data.x)))
		((a = a, b = b), merge(bio_data, (J = 2bio_data.J, x = [bio_data.x; bio_data.x], N = [bio_data.N; bio_data.N], y = [bio_data.y; y_new])))
	end
	psbc_nuts = dhmc_sbc_run(BioSBC, t_bio, gen_post_sbc, 300; vars = ["a", "b"], M, ndraws = 250, seed = 7)
	psbc_advi = dhmc_sbc_run(BioSBC, t_bio, gen_post_sbc, 300; vars = ["a", "b"], M, seed = 7,
		fit = (m, t, rng) -> advi(m, t; family = :meanfield, draws = 1000, rng))
	psbc = vcat(DataFrames.transform(psbc_nuts, :variable => ByRow(v -> "NUTS: " * v) => :variable),
		DataFrames.transform(psbc_advi, :variable => ByRow(v -> "ADVI mean-field: " * v) => :variable))
	sbc_plot(psbc; M, ncols = 2, title = "Posterior SBC, bioassay model")
end

# ╔═╡ 42ce4dba-1e05-5733-881e-fc221e09445f
DataFrame([(variable = v, gamma = sbc_gamma(psbc.rank[psbc.variable .== v], M)) for v in unique(psbc.variable)])

# ╔═╡ 28510f62-726d-53cb-8e42-294dab141066
md"
NUTS passes. Mean-field ADVI ignores the correlation of ``a`` and ``b`` and the skewness of their posterior, and the ranks show it: ``a`` fails clearly (``\gamma`` far below the threshold of 0.003 for 300 simulations). For ``b`` this ADVI's ``\gamma`` (0.007) is above the threshold; it finds the optimum of the ELBO with L-BFGS, where CmdStan's stochastic ADVI adds noise of its own.
"

# ╔═╡ a2ed40be-6967-5728-b399-9a4e5ebe466c
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, each for one representative dataset: the logistic regression for the first dataset of the run with the rejection step, the model with the mistake for the first dataset of its SBC run, and the bioassay model for the real data (the fit `post_bio` that generates the posterior SBC datasets). The DynamicHMC fits use 4 chains of 1000 draws (2500 for the bioassay model, as above). Set `BWP_STAN=true` (and have a CmdStan installation) to run them."

# ╔═╡ 20fc0d4a-1435-5906-91f9-85d6ab0e1c00
begin
	lr_data = gen_lr_rejection(Xoshiro(4), 100)[2]
	post_lr = posterior_df(dhmc_sample(LogitS(lr_data), t_ab; rng = Xoshiro(1)))
	bug_data = gen_normal(Xoshiro(5))[2]
	post_bug = posterior_df(dhmc_sample(NormalBug(bug_data), t_normal; rng = Xoshiro(1)))
	(logit_s = model_summary(post_lr, [:a, :b]), normal_bug = model_summary(post_bug, [:mu, :sigma]))
end

# ╔═╡ fdb73bc4-277f-5c04-8bb5-8fbe51a3d464
stan_logit_s = "
data {
  int<lower=0> N;
  vector[N] x;
  array[N] int<lower=0, upper=1> y;
  real<lower=0> s;
}
parameters {
  real a;
  real b;
}
model {
  a ~ normal(0, s);
  b ~ normal(0, s);
  y ~ bernoulli_logit(a + b * x);
}
";

# ╔═╡ 3a15c271-a893-500f-a8f4-2a79c80d128e
stan_normal_bug = "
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
  y ~ normal(mu, sqrt(sigma));
}
";

# ╔═╡ 1ea32428-7535-5c1a-b27f-8436a748cbb4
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

# ╔═╡ 6f792b2c-ab4a-5ba7-96c5-a6fcf54ea9f6
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 695d682f-9137-5763-ba2b-89185521ba40
if compare_stan
	using CmdStan
end

# ╔═╡ 53150b05-828a-567c-bd09-7ca7ce0697dd
if compare_stan
	begin
		res_lr = compare_with_stan("logit_s", stan_logit_s, lr_data, post_lr; seed = 1)
		res_bug = compare_with_stan("normal_bug", stan_normal_bug, bug_data, post_bug; seed = 1)
		res_bio = compare_with_stan("bioassay", stan_bio, bio_data, post_bio; method = Sample(; num_samples = 2500), seed = 6)
		vcat(res_lr.comparison, res_bug.comparison, res_bio.comparison)
	end
end

# ╔═╡ 71c1f411-f665-5369-a17d-2fd5a5bf9e0c
if compare_stan
	stan_comparison = vcat(res_lr.comparison, res_bug.comparison, res_bio.comparison; cols = :union)
end

# ╔═╡ 3f1e7395-6040-5bc0-a07e-056999c6caa8
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ 9d1dbdc3-e7d2-5dad-80da-8a6e92364ebf
if compare_stan
	stan_timing = DataFrame([res_lr.timing, res_bug.timing, res_bio.timing])
end

# ╔═╡ Cell order:
# ╠═53b42587-a8be-538a-bd35-f2395da70406
# ╠═55c02d48-4871-5882-a464-e590e49f49fc
# ╠═44d9e666-760f-533a-8aa4-4556a6b5a3b0
# ╟─a9601668-2062-51de-ad57-292b00cfeb80
# ╟─116a536e-7bdd-56f6-b7f1-67081f70e0c5
# ╠═a2edc57f-e554-5e8f-a15c-e3b68930a162
# ╟─7700771c-ab96-5b14-9a18-e02f5a1b484f
# ╠═07084e38-7e32-54a7-b6df-ae02b80ae866
# ╠═3aa5c81a-f2c9-5874-a1b8-867acce236d9
# ╠═e68c03ec-014d-5893-831a-778c5685d8d3
# ╟─a9a5a8a2-e35e-5a37-aa0b-396d0e47b805
# ╟─efa31fdd-e5c2-5fe2-a1f3-42d82d1d4c59
# ╠═cd00e627-f35d-5661-ad70-ed1c5c34d6c1
# ╟─0afc0792-7c5e-571e-b735-55f6c2f34f51
# ╟─a0a74430-ce42-5048-81f5-ed0ca162de48
# ╠═4633529d-2bba-57c2-b4c7-e2f7a6c70e12
# ╠═d6a5199c-38e3-5a7a-87f8-cade71c0e2d5
# ╠═59db7a9d-a3fb-5339-987b-1ca944636e96
# ╟─50dfecf6-cb47-575a-b482-bfac33070196
# ╟─bf013e56-0c17-57d2-8ee5-c4af231e2fd1
# ╟─27de1abc-4ae4-52d8-99e0-ae52940d55dc
# ╟─d5f8a1f4-77eb-595e-949a-1ffb2eb5816e
# ╠═fd801104-2262-5d76-b64f-32edf2cbdf83
# ╠═44b35259-d30a-5e0d-aab3-71c0851d4b63
# ╠═e137a38c-527e-5ad8-84d5-99a0fcbfc12e
# ╟─f672ac6d-841c-5a73-a9f1-25a46859f6f3
# ╟─ea8de444-202b-50ad-85ee-4641b35e42e2
# ╟─0f4a5c73-0ea2-5909-91ef-2889cd90ee51
# ╠═c801e021-550e-59b6-9168-af2ded7423bd
# ╠═913b8734-643d-5746-998b-297a8a3f141f
# ╠═42ce4dba-1e05-5733-881e-fc221e09445f
# ╟─28510f62-726d-53cb-8e42-294dab141066
# ╟─a2ed40be-6967-5728-b399-9a4e5ebe466c
# ╠═20fc0d4a-1435-5906-91f9-85d6ab0e1c00
# ╠═fdb73bc4-277f-5c04-8bb5-8fbe51a3d464
# ╠═3a15c271-a893-500f-a8f4-2a79c80d128e
# ╠═1ea32428-7535-5c1a-b27f-8436a748cbb4
# ╠═6f792b2c-ab4a-5ba7-96c5-a6fcf54ea9f6
# ╠═695d682f-9137-5763-ba2b-89185521ba40
# ╠═53150b05-828a-567c-bd09-7ca7ce0697dd
# ╠═71c1f411-f665-5369-a17d-2fd5a5bf9e0c
# ╟─3f1e7395-6040-5bc0-a07e-056999c6caa8
# ╠═9d1dbdc3-e7d2-5dad-80da-8a6e92364ebf
