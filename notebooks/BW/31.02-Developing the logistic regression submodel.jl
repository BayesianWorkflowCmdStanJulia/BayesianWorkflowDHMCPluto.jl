### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 334b6cff-c6d4-502b-9686-36bd41c36bc2
using Pkg

# ╔═╡ 32520c24-c376-53c9-bfbd-75273bbb27fd
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 080558d8-673c-5b8c-8831-0d2b7d9cf3ac
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 789def6e-3817-5842-9ee8-1514e95a40a8
md" ## Chapter 31.3 - Simulation-based calibration checking in model development workflow: the logistic regression submodel."

# ╔═╡ 0b8d5831-00ca-54f7-b801-d06bcebf09dd
md" ##### Set page layout for notebook."

# ╔═╡ 7e38b0ae-50ce-5a3c-a02d-d54d8666075a
notebook_layout()

# ╔═╡ 4d6033a2-1b6f-55b3-8eea-0166de73ba14
md"""
The logistic regression submodel: SBC with only 10 simulated datasets, plots of simulated values against posterior estimates, and the log likelihood as a derived quantity find two bugs.

As in the 31.01 notebook, each Stan program is translated to a DynamicHMC.jl model (the cell directly below its Stan code), and `dhmc_sbc_run` (helper cell below, as in the 14.01 notebook) replaces `sbc_run` of the CmdStan notebook, with the same simulated datasets. The Stan programs run in the comparison section at the end (set `BWP_STAN=true`).
"""

# ╔═╡ 90002904-7fea-5928-b028-d590fa0203c6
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

# ╔═╡ 029c2c51-3655-51db-8216-c7257ad9dfc1
# Helper, candidate for the support package (as in the 21.01 notebook)
# sum of Bernoulli log probabilities of the outcomes Y, from the linear predictor (logit p)
bernoulli_logit_sum(Y, eta) = sum(Y .* eta .- log1pexp.(eta));

# ╔═╡ 03ca3a6c-1918-5e7d-aafe-91d2ae7c8e37
md" ### 31.3 Developing the logistic regression submodel."

# ╔═╡ 80e4236b-f9b7-5fbe-970b-c9729aa5f981
md"
The first attempt, with the intercept `alpha` separate from the coefficients `beta`. The book computes the log likelihood with the correct linear predictor as a derived quantity in R; the CmdStan notebook adds it to the Stan programs as a generated quantity, and here it is computed from the draws and the dataset (`add_log_lik!` below), for each SBC fit through `dhmc_sbc_run`'s `derived` argument.
"

# ╔═╡ 29114c18-be84-5152-96dc-5495a6c10ffa
md"""###### The Stan program of the CmdStan notebook, the first attempt (`stan_logistic_first`):
```stan
data {
  int<lower=0> N_obs;
  array[N_obs] int<lower=0, upper=1> y;
  int<lower=1> N_predictors;
  matrix[N_obs, N_predictors] X;
}
parameters {
  real alpha;
  vector[N_predictors] beta;
}
model {
  target += bernoulli_logit_lpmf(y | X * beta);
  target += normal_lpdf(alpha | 0, 2);
  target += normal_lpdf(beta | 0, 1);
}
generated quantities {
  // derived quantity for SBC (as the book's `derived_quantities`), with the correct linear predictor
  real log_lik = bernoulli_logit_lpmf(y | alpha + X * beta);
}
```
###### The DynamicHMC translation, bug included (`X * beta` without `alpha`). `LogisticFirst(data)` builds the model from the data NamedTuple that is passed to Stan; the transformation is for the ``2`` predictors of the simulator. The generated quantity `log_lik` is `add_log_lik!` in the cell after the simulator."""

# ╔═╡ 6f8dd752-21b1-58fa-b42d-6eea2f651cbf
begin
	struct LogisticFirst
		y::Vector{Int}
		X::Matrix{Float64}
	end
	LogisticFirst(data::NamedTuple) = LogisticFirst(data.y, data.X)
	(m::LogisticFirst)(θ) = bernoulli_logit_sum(m.y, m.X * θ.beta) +
		logpdf(Normal(0, 2), θ.alpha) + sum(b -> logpdf(Normal(0, 1), b), θ.beta)
	t_logistic_first = as((alpha = asℝ, beta = as(Vector, 2)))
end;

# ╔═╡ ffc861d4-34c4-57e3-a3b2-da983d3e97dd
# the simulator: an explicit loop over predictors, unlike the matrix product in the model
function generate_logistic_first(rng; N_obs = 50, N_predictors = 2)
	alpha = 2 * randn(rng); beta = randn(rng, N_predictors)
	X = randn(rng, N_obs, N_predictors)
	linpred = fill(alpha, N_obs)
	for p in 1:N_predictors
		linpred .+= X[:, p] .* beta[p]
	end
	y = [rand(rng) < logistic(l) ? 1 : 0 for l in linpred]
	log_lik = sum(y .* log.(logistic.(linpred)) .+ (1 .- y) .* log.(1 .- logistic.(linpred)))
	((; alpha, var"beta.1" = beta[1], var"beta.2" = beta[2], log_lik), (; N_obs, y, N_predictors, X))
end;

# ╔═╡ d7f1201d-8547-5b0e-ac32-23300ad6de0c
begin
	# Stan's generated quantity `log_lik`, with the correct linear predictor, for every draw
	# (without an `alpha` column the intercept is the first column of X, in beta.1)
	function add_log_lik!(post, data)
		B = Matrix(post[:, r"^beta\."])
		a = "alpha" in names(post) ? post.alpha : zeros(nrow(post))
		post.log_lik = [bernoulli_logit_sum(data.y, a[i] .+ data.X * B[i, :]) for i in 1:nrow(post)]
		post
	end
	# `dhmc_sbc_run` passes only the draws to `derived`; `with_data` wraps a model constructor
	# so that it remembers the dataset of the current fit (the fits run one after another)
	current_data = Ref{Any}(nothing)
	with_data(model) = data -> (current_data[] = data; model(data))
	derived_log_lik(post) = add_log_lik!(post, current_data[])
end;

# ╔═╡ 14c83540-d247-5e1a-9bbd-32280db7c4f1
# simulated (true) values vs posterior means with approximate 90% intervals (mean ± 1.645 sd)
function sim_estimated(sbc; ncols = 3)
	vars = unique(sbc.variable)
	f = Figure(; size = (330 * min(ncols, length(vars)), 300 * cld(length(vars), ncols)))
	for (i, v) in enumerate(vars)
		d = sbc[sbc.variable .== v, :]
		ax = Axis(f[cld(i, ncols), mod1(i, ncols)]; title = v, xlabel = "Simulated value", ylabel = "Mean, 90% interval")
		rangebars!(ax, d.truth, d.mean .- 1.645 .* d.sd, d.mean .+ 1.645 .* d.sd; color = (:steelblue, 0.4))
		scatter!(ax, d.truth, d.mean; color = :black, markersize = 5)
		ablines!(ax, 0, 1; color = :red, linestyle = :dash)
	end
	f
end;

# ╔═╡ e7161f67-1401-5838-91a6-6f1ad9600952
begin
	M = 100
	sbc_logistic_first = dhmc_sbc_run(with_data(LogisticFirst), t_logistic_first, generate_logistic_first, 10;
		vars = ["alpha", "beta.1", "beta.2", "log_lik"], M, seed = 3, derived = derived_log_lik)
	sbc_plot(sbc_logistic_first[sbc_logistic_first.variable .!= "log_lik", :]; M, title = "10 simulations")
end

# ╔═╡ acccdd5c-30f3-502c-932c-ddeb0f8ef77a
md"
Figure 31.5: ECDF difference plots for the first version with 10 simulations: already suspicious for the beta coefficients (whether this is visible depends on the simulated datasets; here the gamma statistic of beta[1] is far below its 95% threshold, that of beta[2] just above it).
"

# ╔═╡ f2112de3-42bb-557a-97b5-fe6f3bf0cce0
sim_estimated(sbc_logistic_first[sbc_logistic_first.variable .!= "log_lik", :])

# ╔═╡ f8f71811-15a4-5e84-a809-f57cfe9ae9bb
md"
Figure 31.6: the posterior inferences for alpha do not depend on the simulated value: alpha never enters the likelihood (`X * beta` should be `alpha + X * beta`). SBC alone never flags alpha, as sampling from its prior satisfies the SBC identity.
"

# ╔═╡ 681d419c-5d4d-5aec-9e88-edd94611bb47
sbc_plot(sbc_logistic_first[sbc_logistic_first.variable .== "log_lik", :]; M, ncols = 1, title = "log_lik, 10 simulations")

# ╔═╡ 3e4c43d1-7fe2-5c65-8e34-be405098c603
md"
Figure 31.7: the log likelihood, a function of all parameters and the data, signals a clear failure with the same 10 simulations.

Second version: the intercept as the first column of ``X``, with its own prior.
"

# ╔═╡ 8127673c-917c-5ba1-b45a-4d27c65a0bf3
md"""###### The Stan program with the intercept merged into `beta` (`stan_logistic_merged_intercept`):
```stan
data {
  int<lower=0> N_obs;
  array[N_obs] int<lower=0, upper=1> y;
  int<lower=1> N_predictors;
  matrix[N_obs, N_predictors] X;
}
parameters {
  vector[N_predictors] beta;
}
model {
  target += bernoulli_logit_lpmf(y | X * beta);
  target += normal_lpdf(beta[1] | 0, 2);
  target += normal_lpdf(beta | 0, 1);
}
generated quantities {
  // derived quantity for SBC (as the book's `derived_quantities`), with the correct linear predictor
  real log_lik = bernoulli_logit_lpmf(y | X * beta);
}
```
###### The DynamicHMC translation, again with the bug (two priors for `beta[1]`), for ``3`` predictors."""

# ╔═╡ 2e5202fe-ed2e-5ca8-b69b-0296e4356918
begin
	struct LogisticMerged
		y::Vector{Int}
		X::Matrix{Float64}
	end
	LogisticMerged(data::NamedTuple) = LogisticMerged(data.y, data.X)
	(m::LogisticMerged)(θ) = bernoulli_logit_sum(m.y, m.X * θ.beta) +
		logpdf(Normal(0, 2), θ.beta[1]) + sum(b -> logpdf(Normal(0, 1), b), θ.beta)
	t_logistic_merged = as((beta = as(Vector, 3),))
end;

# ╔═╡ 148f82b6-27c9-59a5-a0aa-6d6ac205679d
function generate_logistic_merged(rng; N_obs = 50, N_predictors = 3)
	beta = [2 * randn(rng); randn(rng, N_predictors - 1)]
	X = randn(rng, N_obs, N_predictors); X[:, 1] .= 1     # intercept
	linpred = zeros(N_obs)
	for p in 1:N_predictors
		linpred .+= X[:, p] .* beta[p]
	end
	y = [rand(rng) < logistic(l) ? 1 : 0 for l in linpred]
	log_lik = sum(y .* log.(logistic.(linpred)) .+ (1 .- y) .* log.(1 .- logistic.(linpred)))
	((; var"beta.1" = beta[1], var"beta.2" = beta[2], var"beta.3" = beta[3], log_lik), (; N_obs, y, N_predictors, X))
end;

# ╔═╡ caaa0309-50c3-52ab-8305-7dfacec6c5ac
begin
	sbc_merged = dhmc_sbc_run(with_data(LogisticMerged), t_logistic_merged, generate_logistic_merged, 10;
		vars = ["beta.1", "beta.2", "beta.3", "log_lik"], M, seed = 125488, nchains = 2, derived = derived_log_lik)
	sbc_merged_100 = dhmc_sbc_run(with_data(LogisticMerged), t_logistic_merged, generate_logistic_merged, 100;
		vars = ["beta.1", "beta.2", "beta.3", "log_lik"], M, seed = 7, nchains = 2, derived = derived_log_lik)
	(sbc_plot(sbc_merged; M, ncols = 4, title = "merged intercept, 10 simulations"),
	 sbc_plot(sbc_merged_100; M, ncols = 4, title = "merged intercept, 100 simulations"))
end

# ╔═╡ f59571e4-bad7-56b3-ad69-3e7ec99e238a
let g(d) = [round(sbc_gamma(d.rank[d.variable .== v], M); digits = 4) for v in ["beta.1", "beta.2", "beta.3", "log_lik"]]
	DataFrame(variable = ["beta.1", "beta.2", "beta.3", "log_lik"], gamma_10 = g(sbc_merged), gamma_100 = g(sbc_merged_100),
		threshold_10 = round(sbc_gamma_threshold(10, M); digits = 4), threshold_100 = round(sbc_gamma_threshold(100, M); digits = 4))
end

# ╔═╡ 7e0be38a-9ea6-5e22-a14a-9156f9a8c5b6
md"
Figure 31.8: SBC for the second version (2 chains, as in the book's code). In the book 10 simulations already signal a potential problem with beta[1]; with these 10 simulated datasets the ECDFs stay within the bands (all gamma statistics above their 95% threshold), as in the CmdStan notebook, and 100 simulations show the problem clearly (gamma 0 for beta[1] and log_lik; beta[3] is just below its threshold, perhaps through its posterior correlation with the intercept): the program has two prior statements for it, normal(0, 2) and normal(0, 1). The log likelihood does not signal this earlier than beta[1].

The fixed version uses `normal_lpdf(beta[2:N_predictors] | 0, 1)`.
"

# ╔═╡ 2db21b87-7cfa-519a-8e71-9026234f1964
md"""###### The fixed Stan program (`stan_logistic_fixed_prior`):
```stan
data {
  int<lower=0> N_obs;
  array[N_obs] int<lower=0, upper=1> y;
  int<lower=1> N_predictors;
  matrix[N_obs, N_predictors] X;
}
parameters {
  vector[N_predictors] beta;
}
model {
  target += bernoulli_logit_lpmf(y | X * beta);
  target += normal_lpdf(beta[1] | 0, 2);
  target += normal_lpdf(beta[2:N_predictors] | 0, 1);
}
generated quantities {
  // derived quantity for SBC (as the book's `derived_quantities`), with the correct linear predictor
  real log_lik = bernoulli_logit_lpmf(y | X * beta);
}
```
###### The DynamicHMC translation: the normal(0, 1) prior only for `beta[2:end]`."""

# ╔═╡ 736f8cd9-9a70-57f5-b00c-4f3453d06b59
begin
	struct LogisticFixed
		y::Vector{Int}
		X::Matrix{Float64}
	end
	LogisticFixed(data::NamedTuple) = LogisticFixed(data.y, data.X)
	(m::LogisticFixed)(θ) = bernoulli_logit_sum(m.y, m.X * θ.beta) +
		logpdf(Normal(0, 2), θ.beta[1]) + sum(b -> logpdf(Normal(0, 1), b), θ.beta[2:end])
end;

# ╔═╡ 881d134d-0dfe-5c2d-b49f-45b7e7c77115
begin
	sbc_fixed_10 = dhmc_sbc_run(with_data(LogisticFixed), t_logistic_merged, generate_logistic_merged, 10;
		vars = ["beta.1", "beta.2", "beta.3", "log_lik"], M, seed = 125488, nchains = 2, derived = derived_log_lik)
	sbc_fixed_200 = dhmc_sbc_run(with_data(LogisticFixed), t_logistic_merged, generate_logistic_merged, 200;
		vars = ["beta.1", "beta.2", "beta.3", "log_lik"], M, seed = 32464655, nchains = 2, derived = derived_log_lik)
	(sbc_plot(sbc_fixed_10; M, ncols = 4, title = "fixed prior, 10 simulations"),
	 sbc_plot(sbc_fixed_200; M, ncols = 4, title = "fixed prior, 200 simulations"))
end

# ╔═╡ daadb23e-7b13-5515-b570-5e69df4fbee5
sim_estimated(sbc_fixed_200[sbc_fixed_200.variable .!= "log_lik", :])

# ╔═╡ 7bafe94a-bd19-53a3-b0af-2a1e3eed398a
md"
The fixed model passes the checks with 200 simulations (the book shows these in its code, not in the text). With 10 simulations the gamma statistic of beta[3] (0.0109) is at its 95% threshold (0.0110); with four variables checked, one value this close to the threshold is not unusual by chance, and 200 simulations show no problem for any variable.
"

# ╔═╡ 1e5395b7-b6ab-5ad8-994a-bc9ee66f3ff1
md" ### Comparison with Stan.

###### The three Stan programs of the CmdStan notebook, run with CmdStan.jl, each for the first simulated dataset of its first SBC run above (seeds 3, 125488 and 32464655), fit by both samplers with 4 chains of 1000 draws. The comparison includes the generated quantity `log_lik`. Set `BWP_STAN=true` (and have a CmdStan installation) to run them."

# ╔═╡ 907121c3-0996-5b85-83fd-14813ee7f43d
begin
	data_first = generate_logistic_first(Xoshiro(3))[2]
	post_logistic_first = add_log_lik!(posterior_df(dhmc_sample(LogisticFirst(data_first), t_logistic_first; rng = Xoshiro(1))), data_first)
	data_merged = generate_logistic_merged(Xoshiro(125488))[2]
	post_logistic_merged = add_log_lik!(posterior_df(dhmc_sample(LogisticMerged(data_merged), t_logistic_merged; rng = Xoshiro(1))), data_merged)
	data_fixed = generate_logistic_merged(Xoshiro(32464655))[2]
	post_logistic_fixed = add_log_lik!(posterior_df(dhmc_sample(LogisticFixed(data_fixed), t_logistic_merged; rng = Xoshiro(1))), data_fixed)
	model_summary(post_logistic_fixed, names(post_logistic_fixed))
end

# ╔═╡ 46591917-1a2c-5045-82eb-24ac4d71fa86
stan_logistic_first = "
data {
  int<lower=0> N_obs;
  array[N_obs] int<lower=0, upper=1> y;
  int<lower=1> N_predictors;
  matrix[N_obs, N_predictors] X;
}
parameters {
  real alpha;
  vector[N_predictors] beta;
}
model {
  target += bernoulli_logit_lpmf(y | X * beta);
  target += normal_lpdf(alpha | 0, 2);
  target += normal_lpdf(beta | 0, 1);
}
generated quantities {
  // derived quantity for SBC (as the book's `derived_quantities`), with the correct linear predictor
  real log_lik = bernoulli_logit_lpmf(y | alpha + X * beta);
}
";

# ╔═╡ 4ac84a94-a8cd-5a50-a44c-397731247e80
stan_logistic_merged_intercept = "
data {
  int<lower=0> N_obs;
  array[N_obs] int<lower=0, upper=1> y;
  int<lower=1> N_predictors;
  matrix[N_obs, N_predictors] X;
}
parameters {
  vector[N_predictors] beta;
}
model {
  target += bernoulli_logit_lpmf(y | X * beta);
  target += normal_lpdf(beta[1] | 0, 2);
  target += normal_lpdf(beta | 0, 1);
}
generated quantities {
  // derived quantity for SBC (as the book's `derived_quantities`), with the correct linear predictor
  real log_lik = bernoulli_logit_lpmf(y | X * beta);
}
";

# ╔═╡ 4521572f-ba1a-5c60-a7a7-54781fc806af
stan_logistic_fixed_prior = "
data {
  int<lower=0> N_obs;
  array[N_obs] int<lower=0, upper=1> y;
  int<lower=1> N_predictors;
  matrix[N_obs, N_predictors] X;
}
parameters {
  vector[N_predictors] beta;
}
model {
  target += bernoulli_logit_lpmf(y | X * beta);
  target += normal_lpdf(beta[1] | 0, 2);
  target += normal_lpdf(beta[2:N_predictors] | 0, 1);
}
generated quantities {
  // derived quantity for SBC (as the book's `derived_quantities`), with the correct linear predictor
  real log_lik = bernoulli_logit_lpmf(y | X * beta);
}
";

# ╔═╡ 20202619-a682-5d51-9158-bebbfac66483
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 4ed4a286-022a-5ded-908e-505176fbde0f
if compare_stan
	using CmdStan
end

# ╔═╡ 8bc07a21-a61e-5ef9-90da-3e90d200b02e
if compare_stan
	res_first = compare_with_stan("logistic_first", stan_logistic_first, data_first, post_logistic_first; seed = 1)
	res_first.comparison
end

# ╔═╡ 1ae279da-86f9-5994-947a-715e51abf7d5
if compare_stan
	res_merged = compare_with_stan("logistic_merged_intercept", stan_logistic_merged_intercept, data_merged, post_logistic_merged; seed = 1)
	res_merged.comparison
end

# ╔═╡ 1b2b0e86-8a77-5257-849a-be1ec8a98389
if compare_stan
	res_fixed = compare_with_stan("logistic_fixed_prior", stan_logistic_fixed_prior, data_fixed, post_logistic_fixed; seed = 1)
	res_fixed.comparison
end

# ╔═╡ 7eb01e5c-e4a8-512f-8b5d-000d6f1113bd
if compare_stan
	stan_comparison = vcat(res_first.comparison, res_merged.comparison, res_fixed.comparison; cols = :union)
end

# ╔═╡ 73f24d9e-523a-5e19-87b3-89b8bd8d8f41
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ a4bebbef-d893-5cb6-881f-3cbc3d9574bd
if compare_stan
	stan_timing = DataFrame([res_first.timing, res_merged.timing, res_fixed.timing])
end

# ╔═╡ Cell order:
# ╠═334b6cff-c6d4-502b-9686-36bd41c36bc2
# ╠═32520c24-c376-53c9-bfbd-75273bbb27fd
# ╠═080558d8-673c-5b8c-8831-0d2b7d9cf3ac
# ╟─789def6e-3817-5842-9ee8-1514e95a40a8
# ╟─0b8d5831-00ca-54f7-b801-d06bcebf09dd
# ╠═7e38b0ae-50ce-5a3c-a02d-d54d8666075a
# ╟─4d6033a2-1b6f-55b3-8eea-0166de73ba14
# ╠═90002904-7fea-5928-b028-d590fa0203c6
# ╠═029c2c51-3655-51db-8216-c7257ad9dfc1
# ╟─03ca3a6c-1918-5e7d-aafe-91d2ae7c8e37
# ╟─80e4236b-f9b7-5fbe-970b-c9729aa5f981
# ╟─29114c18-be84-5152-96dc-5495a6c10ffa
# ╠═6f8dd752-21b1-58fa-b42d-6eea2f651cbf
# ╠═ffc861d4-34c4-57e3-a3b2-da983d3e97dd
# ╠═d7f1201d-8547-5b0e-ac32-23300ad6de0c
# ╠═14c83540-d247-5e1a-9bbd-32280db7c4f1
# ╠═e7161f67-1401-5838-91a6-6f1ad9600952
# ╟─acccdd5c-30f3-502c-932c-ddeb0f8ef77a
# ╠═f2112de3-42bb-557a-97b5-fe6f3bf0cce0
# ╟─f8f71811-15a4-5e84-a809-f57cfe9ae9bb
# ╠═681d419c-5d4d-5aec-9e88-edd94611bb47
# ╟─3e4c43d1-7fe2-5c65-8e34-be405098c603
# ╟─8127673c-917c-5ba1-b45a-4d27c65a0bf3
# ╠═2e5202fe-ed2e-5ca8-b69b-0296e4356918
# ╠═148f82b6-27c9-59a5-a0aa-6d6ac205679d
# ╠═caaa0309-50c3-52ab-8305-7dfacec6c5ac
# ╠═f59571e4-bad7-56b3-ad69-3e7ec99e238a
# ╟─7e0be38a-9ea6-5e22-a14a-9156f9a8c5b6
# ╟─2db21b87-7cfa-519a-8e71-9026234f1964
# ╠═736f8cd9-9a70-57f5-b00c-4f3453d06b59
# ╠═881d134d-0dfe-5c2d-b49f-45b7e7c77115
# ╠═daadb23e-7b13-5515-b570-5e69df4fbee5
# ╟─7bafe94a-bd19-53a3-b0af-2a1e3eed398a
# ╟─1e5395b7-b6ab-5ad8-994a-bc9ee66f3ff1
# ╠═907121c3-0996-5b85-83fd-14813ee7f43d
# ╠═46591917-1a2c-5045-82eb-24ac4d71fa86
# ╠═4ac84a94-a8cd-5a50-a44c-397731247e80
# ╠═4521572f-ba1a-5c60-a7a7-54781fc806af
# ╠═20202619-a682-5d51-9158-bebbfac66483
# ╠═4ed4a286-022a-5ded-908e-505176fbde0f
# ╠═8bc07a21-a61e-5ef9-90da-3e90d200b02e
# ╠═1ae279da-86f9-5994-947a-715e51abf7d5
# ╠═1b2b0e86-8a77-5257-849a-be1ec8a98389
# ╠═7eb01e5c-e4a8-512f-8b5d-000d6f1113bd
# ╟─73f24d9e-523a-5e19-87b3-89b8bd8d8f41
# ╠═a4bebbef-d893-5cb6-881f-3cbc3d9574bd
