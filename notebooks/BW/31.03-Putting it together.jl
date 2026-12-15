### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 8dbe6f77-4dc9-53a9-8479-7edff629be0d
using Pkg

# ╔═╡ 68b5afd0-1679-52ef-9e7f-8b277f9b8dee
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ e0bd9a2b-4bfb-5aec-8e57-a50d11e02ab5
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ c12cad69-d9bf-5eb0-af78-f7e75bbe8bf5
md" ## Chapter 31.4 - Simulation-based calibration checking in model development workflow: putting it together."

# ╔═╡ 11910df2-fa5d-5a13-94b4-d243a6efb524
md" ##### Set page layout for notebook."

# ╔═╡ d2280d35-4824-55a9-b5f8-89fac222a703
notebook_layout()

# ╔═╡ 25e1dc65-6e83-5969-b66d-34c1187f2dff
md"""
The combined model: many datasets give fits with divergent transitions, which can be avoided by rejecting simulated datasets whose variance-to-mean ratio is small. The model then passes SBC with 500 simulations; the coverage and the simulated vs estimated values show what an experiment of this size can learn.

As in the 31.01 and 31.02 notebooks, the Stan program is translated to a DynamicHMC.jl model (the cell directly below its Stan code), and `dhmc_sbc_run` (helper cell below, as in the 14.01 notebook) replaces `sbc_run` of the CmdStan notebook, with the same simulated datasets. To keep the run time of the 700 fits reasonable (the fits run one after another), the fits of the first SBC run (200 simulations, used for the divergent transitions and Figure 31.9) use 4 chains of 250 draws instead of Stan's 1000 (1000 draws, thinned to ``M = 100`` for the ranks as before); the final run with 500 simulations uses 4 chains of 1000 draws, as Stan. (With 250 draws per chain, ``\hat{R}`` of these short chains is above 1.01 in about 40% of the fits.) The Stan program runs in the comparison section at the end (set `BWP_STAN=true`).
"""

# ╔═╡ 20cc3ee1-ed82-5db1-bd1e-db810a8bb6f0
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

# ╔═╡ f31a09d9-2abe-5628-8c72-57ce0d8e3779
md" ### 31.4 Putting it together."

# ╔═╡ 59086ecb-bd5f-5094-9c4e-b12122c66344
md"""###### The Stan program of the CmdStan notebook (`stan_combined`):
```stan
data {
  int<lower=0> N_obs;
  array[N_obs] int y;
  int<lower=1> N_predictors;
  matrix[N_obs, N_predictors] X;
}
parameters {
  ordered[2] mu;
  vector[N_predictors] beta;
}
model {
  vector[N_obs] theta = inv_logit(X * beta);
  for(n in 1:N_obs) {
    target += log_mix(theta[n],
                      poisson_log_lpmf(y[n] | mu[1]),
                      poisson_log_lpmf(y[n] | mu[2]));
  }
  target += normal_lpdf(mu | 3, 1);
  target += normal_lpdf(beta[1] | 0, 2);
  target += normal_lpdf(beta[2:N_predictors] | 0, 1);
}
```
###### The DynamicHMC translation. With ``\theta_n = \text{logit}^{-1}(\eta_n)`` and ``l_k = y_n \mu_k - e^{\mu_k}`` (Stan's `poisson_log_lpmf` without the constant ``-\log y_n!``), `log_mix` is
``\log(\theta_n e^{l_1} + (1 - \theta_n) e^{l_2}) = l_2 - \log(1 + e^{\eta_n}) + \log(1 + e^{\eta_n + l_1 - l_2})``,
two `log1pexp` per observation; this is stable for all ``\eta_n`` and about twice as fast to differentiate as `logaddexp` of the two weighted terms. `ordered[2]` is `OrderedVector(2)`; the transformation is for the ``3`` predictors of the simulator."""

# ╔═╡ 9994f49d-e59a-5af4-aeb0-0e1e3d89723d
begin
	struct Combined
		y::Vector{Int}
		X::Matrix{Float64}
	end
	Combined(data::NamedTuple) = Combined(data.y, data.X)
	function (m::Combined)(θ)
		(; mu, beta) = θ
		e1, e2 = exp(mu[1]), exp(mu[2])
		lp = logpdf(Normal(3, 1), mu[1]) + logpdf(Normal(3, 1), mu[2]) + logpdf(Normal(0, 2), beta[1])
		for p in 2:length(beta)
			lp += logpdf(Normal(0, 1), beta[p])
		end
		for n in eachindex(m.y)
			eta = zero(eltype(beta))
			for p in eachindex(beta)
				eta += m.X[n, p] * beta[p]
			end
			l1 = m.y[n] * mu[1] - e1
			l2 = m.y[n] * mu[2] - e2
			lp += l2 - log1pexp(eta) + log1pexp(eta + l1 - l2)    # log_mix(inv_logit(eta), l1, l2)
		end
		lp
	end
	t_combined = as((mu = OrderedVector(2), beta = as(Vector, 3)))
end;

# ╔═╡ cb4d46cb-4870-541c-8ec2-1091c41c8cca
# one simulated dataset of the combined model; also returns the Fano factor var(y) / mean(y)
function simulate_combined(rng; N_obs = 50, N_predictors = 3)
	mu = sort(3 .+ randn(rng, 2))
	beta = [2 * randn(rng); randn(rng, N_predictors - 1)]
	X = randn(rng, N_obs, N_predictors); X[:, 1] .= 1
	y = zeros(Int, N_obs)
	for n in 1:N_obs
		linpred = 0.0
		for p in 1:N_predictors
			linpred += X[n, p] * beta[p]
		end
		y[n] = rand(rng) < logistic(linpred) ? rand(rng, Poisson(exp(mu[1]))) : rand(rng, Poisson(exp(mu[2])))
	end
	truth = (; var"mu.1" = mu[1], var"mu.2" = mu[2], var"beta.1" = beta[1], var"beta.2" = beta[2], var"beta.3" = beta[3])
	(truth, (; N_obs, y, N_predictors, X), var(y) / mean(y))
end;

# ╔═╡ 096f4737-4376-5632-8dc6-e02df4c32656
begin
	M = 100
	vars_combined = ["mu.1", "mu.2", "beta.1", "beta.2", "beta.3"]
	fanos = Float64[]
	generate_combined(rng) = let (t, d, fano) = simulate_combined(rng); push!(fanos, fano); (t, d) end
	t_200 = @elapsed sbc_combined = dhmc_sbc_run(Combined, t_combined, generate_combined, 200; vars = vars_combined, M, ndraws = 250, seed = 5749955)
	div_by_sim = combine(groupby(sbc_combined, :sim), :divergent => first => :divergent)
	(seconds = round(t_200), with_divergences = sum(div_by_sim.divergent .> 0), of = nrow(div_by_sim))
end

# ╔═╡ 59253155-53f4-5b90-afe0-485bfd458950
sbc_plot(sbc_combined; M, title = "combined model, 200 simulations")

# ╔═╡ 104644e7-6a7f-5e6a-af3b-7664e446dd0d
md"
Many fits have divergent transitions (here 29 of 200 fits; 45 in the CmdStan notebook): besides the means being similar, extreme mixing probabilities can now put all observations in the same component.
"

# ╔═╡ b08466f2-7d61-50ae-bbdd-ef4872dd6375
let
	fano = fanos[div_by_sim.sim]
	d = div_by_sim.divergent .> 0
	f = Figure(; size = (800, 450))
	for (i, (sel, l)) in enumerate([(d, "Has divergent transitions"), (.!d, "No divergent transitions")])
		ax = Axis(f[i, 1]; title = l, xlabel = i == 2 ? "Fano factor (log scale)" : "", xscale = log10)
		hist!(ax, fano[sel]; bins = exp10.(range(-0.2, 3.5; length = 40)), color = :grey)
		vlines!(ax, [1.8]; color = :blue)
	end
	f
end

# ╔═╡ 19317a39-a5ed-5042-8140-7812b84f28ff
md"
Figure 31.9: the ratio of variance to mean of the simulated datasets, for fits with and without divergent transitions. For Poisson data the ratio is 1; with similar components the data look Poisson. Datasets with a ratio below 1.8 can be rejected: this depends only on the data, so SBC remains valid (as long as the real data have a larger ratio). Here all datasets whose fits had divergent transitions have a ratio below 1.8 (the largest 1.67).
"

# ╔═╡ 2c9600d7-9ae6-585b-b0b2-fd0e25eba71e
function generate_combined_reject(rng)
	while true
		t, d, fano = simulate_combined(rng)
		fano >= 1.8 && return (t, d)
	end
end;

# ╔═╡ 53680d97-1c8a-5ed2-8aa2-d7d8fefb9f72
begin
	t_500 = @elapsed sbc_final = dhmc_sbc_run(Combined, t_combined, generate_combined_reject, 500; vars = vars_combined, M, seed = 2)
	div_final = combine(groupby(sbc_final, :sim), :divergent => first => :divergent, :max_rhat => first => :max_rhat)
	(seconds = round(t_500), fits = nrow(div_final), with_divergences = sum(div_final.divergent .> 0), max_rhat_above_1_01 = sum(div_final.max_rhat .> 1.01))
end

# ╔═╡ 49932bbc-3d06-59a3-bc5b-09ce3ddbdf16
sbc_plot(sbc_final; M, title = "combined model with rejection, 500 simulations")

# ╔═╡ 47ec6573-c386-5b51-ad8d-44dcd6c7d389
DataFrame(variable = vars_combined, gamma = [round(sbc_gamma(sbc_final.rank[sbc_final.variable .== v], M); digits = 4) for v in vars_combined],
	threshold_95 = round(sbc_gamma_threshold(500, M); digits = 4))

# ╔═╡ 4c53d11f-1cb4-5695-8e10-99275f8e1a94
md"
With rejection 1 of the 500 fits has divergent transitions (2 in the CmdStan notebook). The book: the model passes SBC with 500 simulations neatly. Here mu and beta[2:3] pass; the gamma statistic of beta[1] (the intercept) is just below its 95% threshold (0.0020 against 0.0025; rank histogram slightly tilted towards high ranks, mean rank 53 instead of 50). This comes from the simulated datasets, not from DynamicHMC: `sbc_run` with CmdStan on the same 500 datasets gives the same mean rank (53.0) and a gamma of 0.0026, just above the threshold, as reported in the CmdStan notebook. With five variables checked, one value near the 95% threshold is not unusual; the coverage plot below quantifies how large a miscalibration remains possible.
"

# ╔═╡ e77a2041-cd6c-51b5-a545-5ad2d7835562
# observed minus nominal coverage of central posterior intervals, with a 95% band from the Beta distribution
function coverage_plot(sbc; M = 100, ncols = 3)
	vars = unique(sbc.variable)
	f = Figure(; size = (330 * min(ncols, length(vars)), 280 * cld(length(vars), ncols)))
	w = range(0, 1; length = 101)
	for (i, v) in enumerate(vars)
		r = sbc.rank[sbc.variable .== v]; S = length(r)
		u = (r .+ 0.5) ./ (M + 1)                      # ranks as fractions in (0, 1)
		k = [count(abs.(u .- 0.5) .<= wi / 2) for wi in w]
		lo = [quantile(Beta(ki + 1, S - ki + 1), 0.025) for ki in k] .- w
		hi = [quantile(Beta(ki + 1, S - ki + 1), 0.975) for ki in k] .- w
		ax = Axis(f[cld(i, ncols), mod1(i, ncols)]; title = v, xlabel = "central interval width", ylabel = "Coverage diff")
		band!(ax, w, lo, hi; color = (:grey, 0.4))
		lines!(ax, w, k ./ S .- w; color = :black)
		hlines!(ax, [0]; color = :blue)
	end
	f
end;

# ╔═╡ a5d9e659-39d7-509e-872d-f9372c97e00e
coverage_plot(sbc_final; M)

# ╔═╡ 96f086ab-8b20-5bd8-9070-24d1a9a913df
let d = sbc_final[sbc_final.variable .== "beta.1", :]
	u = (d.rank .+ 0.5) ./ (M + 1); k = count(abs.(u .- 0.5) .<= 0.475); S = nrow(d)
	(coverage_95_beta_1 = round(k / S; digits = 3), interval = round.(quantile.(Beta(k + 1, S - k + 1), [0.025, 0.975]); digits = 3))
end

# ╔═╡ d382b907-b233-5334-88fe-48be8f156480
md"
Figure 31.10: observed minus nominal coverage of central posterior intervals of all widths, with a 95% band. Book: the coverage of the 95% interval for beta[1] is consistent with an actual coverage between 93% and 97%. Here the observed coverage is 0.932, consistent with an actual coverage between 0.906 and 0.951 (CmdStan notebook: 0.936, 0.91-0.95).
"

# ╔═╡ cc350c6b-e8a1-56ee-a2be-007fa10b4257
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

# ╔═╡ 9e060fcb-a4b3-57ed-b597-8afd24ad3b9e
sim_estimated(sbc_final)

# ╔═╡ 01a947c1-1646-53bf-a211-6896a1401c2e
let d = sbc_final[sbc_final.variable .== "beta.2", :]
	(Pr_90_interval_beta_2_excludes_0 = round(mean(abs.(d.mean) .> 1.645 .* d.sd); digits = 2),)
end

# ╔═╡ c4c866e8-2f62-515b-9813-5f5c2edeca75
md"
Figure 31.11: the simulated values against the posterior means and approximate 90% intervals (mean ± 1.645 sd) after 500 simulations. The means mu are precisely estimated; the betas less so. The 90% interval for beta[2] excludes 0 in only about half of the simulations (here 48%; book: around 50%), a reason to consider a larger sample size.
"

# ╔═╡ 54192ebb-4ce5-56d8-978f-f557a1684834
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl, for one representative dataset: the first simulated dataset of the SBC run with rejection above, fit by both samplers with 4 chains of 1000 draws. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ dff112fc-348d-5fcb-a643-18617a1337b4
begin
	truth_combined, data_combined = generate_combined_reject(Xoshiro(2))
	r_combined = dhmc_sample(Combined(data_combined), t_combined; rng = Xoshiro(1))
	post_combined = posterior_df(r_combined)
	ms_combined = model_summary(post_combined, vars_combined)
	ms_combined.truth = [truth_combined[Symbol(v)] for v in vars_combined]
	(summary = ms_combined, divergent = divergences(r_combined))
end

# ╔═╡ a5565793-25ec-5fa7-87c2-630527fa9141
stan_combined = "
data {
  int<lower=0> N_obs;
  array[N_obs] int y;
  int<lower=1> N_predictors;
  matrix[N_obs, N_predictors] X;
}
parameters {
  ordered[2] mu;
  vector[N_predictors] beta;
}
model {
  vector[N_obs] theta = inv_logit(X * beta);
  for(n in 1:N_obs) {
    target += log_mix(theta[n],
                      poisson_log_lpmf(y[n] | mu[1]),
                      poisson_log_lpmf(y[n] | mu[2]));
  }
  target += normal_lpdf(mu | 3, 1);
  target += normal_lpdf(beta[1] | 0, 2);
  target += normal_lpdf(beta[2:N_predictors] | 0, 1);
}
";

# ╔═╡ 7f4feb77-0101-55b6-9373-7b6cbcc97f8a
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 587742ee-d10a-5967-bcf1-02e682ea2aca
if compare_stan
	using CmdStan
end

# ╔═╡ 492fe88f-8abf-5696-9229-f4e949f43328
if compare_stan
	res_combined = compare_with_stan("combined", stan_combined, data_combined, post_combined; seed = 1)
	res_combined.comparison
end

# ╔═╡ 08cf064c-6ca6-55ec-8872-3dd7553b3bd1
if compare_stan
	stan_comparison = vcat(res_combined.comparison; cols = :union)
end

# ╔═╡ 66140464-f270-5cc2-9fb2-b9f0292e234a
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ ae6ec76b-f82e-5dbd-b186-8489d3aab9b6
if compare_stan
	stan_timing = DataFrame([res_combined.timing])
end

# ╔═╡ Cell order:
# ╠═8dbe6f77-4dc9-53a9-8479-7edff629be0d
# ╠═68b5afd0-1679-52ef-9e7f-8b277f9b8dee
# ╠═e0bd9a2b-4bfb-5aec-8e57-a50d11e02ab5
# ╟─c12cad69-d9bf-5eb0-af78-f7e75bbe8bf5
# ╟─11910df2-fa5d-5a13-94b4-d243a6efb524
# ╠═d2280d35-4824-55a9-b5f8-89fac222a703
# ╟─25e1dc65-6e83-5969-b66d-34c1187f2dff
# ╠═20cc3ee1-ed82-5db1-bd1e-db810a8bb6f0
# ╟─f31a09d9-2abe-5628-8c72-57ce0d8e3779
# ╟─59086ecb-bd5f-5094-9c4e-b12122c66344
# ╠═9994f49d-e59a-5af4-aeb0-0e1e3d89723d
# ╠═cb4d46cb-4870-541c-8ec2-1091c41c8cca
# ╠═096f4737-4376-5632-8dc6-e02df4c32656
# ╠═59253155-53f4-5b90-afe0-485bfd458950
# ╟─104644e7-6a7f-5e6a-af3b-7664e446dd0d
# ╠═b08466f2-7d61-50ae-bbdd-ef4872dd6375
# ╟─19317a39-a5ed-5042-8140-7812b84f28ff
# ╠═2c9600d7-9ae6-585b-b0b2-fd0e25eba71e
# ╠═53680d97-1c8a-5ed2-8aa2-d7d8fefb9f72
# ╠═49932bbc-3d06-59a3-bc5b-09ce3ddbdf16
# ╠═47ec6573-c386-5b51-ad8d-44dcd6c7d389
# ╟─4c53d11f-1cb4-5695-8e10-99275f8e1a94
# ╠═e77a2041-cd6c-51b5-a545-5ad2d7835562
# ╠═a5d9e659-39d7-509e-872d-f9372c97e00e
# ╠═96f086ab-8b20-5bd8-9070-24d1a9a913df
# ╟─d382b907-b233-5334-88fe-48be8f156480
# ╠═cc350c6b-e8a1-56ee-a2be-007fa10b4257
# ╠═9e060fcb-a4b3-57ed-b597-8afd24ad3b9e
# ╠═01a947c1-1646-53bf-a211-6896a1401c2e
# ╟─c4c866e8-2f62-515b-9813-5f5c2edeca75
# ╟─54192ebb-4ce5-56d8-978f-f557a1684834
# ╠═dff112fc-348d-5fcb-a643-18617a1337b4
# ╠═a5565793-25ec-5fa7-87c2-630527fa9141
# ╠═7f4feb77-0101-55b6-9373-7b6cbcc97f8a
# ╠═587742ee-d10a-5967-bcf1-02e682ea2aca
# ╠═492fe88f-8abf-5696-9229-f4e949f43328
# ╠═08cf064c-6ca6-55ec-8872-3dd7553b3bd1
# ╟─66140464-f270-5cc2-9fb2-b9f0292e234a
# ╠═ae6ec76b-f82e-5dbd-b186-8489d3aab9b6
