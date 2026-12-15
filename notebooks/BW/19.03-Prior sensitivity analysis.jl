### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 7d034fa7-1744-4f0e-96b7-0d513e181c95
using Pkg

# ╔═╡ 4b709398-9e2a-43d1-bbb4-cfb135e135ea
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ dd431090-2c55-4d65-8068-702939600cb9
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 5a050611-baf3-43f4-b0f9-930a97d8fedf
md" ## Chapter 19.4 - Building up to a hierarchical model, coronavirus testing: prior sensitivity analysis."

# ╔═╡ 2db2717a-010e-4b63-8995-97016b59941b
md" ##### Set page layout for notebook."

# ╔═╡ 8b3a1bd8-55a8-425f-8103-e74e4833a569
notebook_layout()

# ╔═╡ e629c4f2-9016-405f-a2f6-e436f59da004
md"""
Section 19.4 of the book: the posterior of the prevalence as a function of the prior scales ``\tau_\gamma`` and ``\tau_\delta`` of the specificity and sensitivity hyperparameters, by re-running MCMC 55 times (Figure 19.5).

The Stan program of the CmdStan notebook is translated to DynamicHMC.jl; the Stan program itself runs in the comparison section at the end of the notebook, for two of the 55 prior settings.
"""

# ╔═╡ 3b8e0e82-1fb6-47ae-821c-af2ea6850dea
begin
	"""
	    add_affine!(post, name, raw, n; offset = 0.0, multiplier = 1.0)

	Stan's `vector<offset = mu, multiplier = sigma>[n] x`: adds the columns `x.1`, …, `x.n`,
	`x = offset + multiplier * x_raw`, to the draws `post`. `offset` and `multiplier` are
	numbers or the names of columns of `post`.
	"""
	function add_affine!(post, name, raw, n; offset = 0.0, multiplier = 1.0)
		col(v) = v isa AbstractString ? post[!, v] : v
		for i in 1:n
			post[!, "$name.$i"] = col(offset) .+ col(multiplier) .* post[!, "$raw.$i"]
		end
		post
	end

	"""
	    divergences(r::DHMCResult)

	The number of divergent transitions of all chains.
	"""
	divergences(r::DHMCResult) = count(ts -> DynamicHMC.is_divergent(ts.termination),
		reduce(vcat, [c.tree_statistics for c in r.chains]))
end;

# ╔═╡ c5a21bae-274d-4328-8ab4-77553915a232
md"
The Stan program has the same hierarchical model (here also the sensitivity and specificity of the prevalence study are drawn from the population distributions), with ``\sigma_\delta \sim \text{normal}^+(0, \tau_\delta)`` and ``\sigma_\gamma \sim \text{normal}^+(0, \tau_\gamma)`` as data.
"

# ╔═╡ 091410dc-dbf3-459b-b449-628479c3cc68
md"""###### The Stan model of the CmdStan notebook (`stan_prior_sensitivity`):
```stan
data {
  int<lower = 0> K_pos;
  array[K_pos] int<lower = 0> N_pos;
  array[K_pos] int<lower = 0> n_pos;

  int<lower = 0> K_neg;
  array[K_neg] int<lower = 0> N_neg;
  array[K_neg] int<lower = 0> n_neg;

  int<lower = 0> K_unk;
  array[K_unk] int<lower = 0> N_unk;
  array[K_unk] int<lower = 0> n_unk;

  real<lower = 0> sigma_sigma_logit_sens;
  real<lower = 0> sigma_sigma_logit_spec;
}
parameters {
  real mu_logit_sens;
  real mu_logit_spec;
  real<lower = 0> sigma_logit_sens;
  real<lower = 0> sigma_logit_spec;

  vector<offset = mu_logit_sens,
         multiplier = sigma_logit_sens>[K_pos] logit_sens;
  vector<offset = mu_logit_spec,
         multiplier = sigma_logit_spec>[K_neg] logit_spec;
  vector<offset = mu_logit_sens,
         multiplier = sigma_logit_sens>[K_unk] logit_sens_unk;
  vector<offset = mu_logit_spec,
         multiplier = sigma_logit_spec>[K_unk] logit_spec_unk;

  real<lower = 0, upper = 1> pi;
}
transformed parameters {
  vector[K_pos] sens = inv_logit(logit_sens);
  vector[K_neg] spec = inv_logit(logit_spec);
  vector[K_unk] sens_unk = inv_logit(logit_sens_unk);
  vector[K_unk] spec_unk = inv_logit(logit_spec_unk);
}
model {
  mu_logit_sens ~ normal(4, 2);
  sigma_logit_sens ~ normal(0, sigma_sigma_logit_sens);
  logit_sens ~ normal(mu_logit_sens, sigma_logit_sens);
  n_pos ~ binomial_logit(N_pos, logit_sens);

  mu_logit_spec ~ normal(4, 2);
  sigma_logit_spec ~ normal(0, sigma_sigma_logit_spec);
  logit_spec ~ normal(mu_logit_spec, sigma_logit_spec);
  n_neg ~ binomial_logit(N_neg, logit_spec);

  pi ~ uniform(0, 1);
  logit_sens_unk ~ normal(mu_logit_sens, sigma_logit_sens);
  logit_spec_unk ~ normal(mu_logit_spec, sigma_logit_spec);
  n_unk ~ binomial(N_unk, pi * sens_unk + (1 - pi) * (1 - spec_unk));
}
```
###### The DynamicHMC translation: as in notebook 19.02, the four `offset`/`multiplier` vectors are sampled as `*_raw` vectors with a normal(0, 1) prior (Stan's unconstrained scale), `binomial_logit(N, logit_sens)` is `binomial_logit_lpmf`, the half-normal priors on the scales are `truncated(Normal(0, τ); lower = 0)` and the uniform prior on `pi` is implicit in `as𝕀`. `add_ps_gq!` adds Stan's `logit_*` vectors and transformed parameters to the draws.
"""

# ╔═╡ ebb78e9f-6fc4-4a3d-957b-a18d85da379b
begin
	struct PriorSensitivity
		N_pos::Vector{Int}
		n_pos::Vector{Int}
		N_neg::Vector{Int}
		n_neg::Vector{Int}
		N_unk::Vector{Int}
		n_unk::Vector{Int}
		sigma_sigma_logit_sens::Float64
		sigma_sigma_logit_spec::Float64
	end
	PriorSensitivity(d::NamedTuple) = PriorSensitivity(d.N_pos, d.n_pos, d.N_neg, d.n_neg, d.N_unk, d.n_unk,
		d.sigma_sigma_logit_sens, d.sigma_sigma_logit_spec)
	# written with loops over the studies (sums of scalars), which allocate little memory
	function (m::PriorSensitivity)(θ)
		(; mu_logit_sens, mu_logit_spec, sigma_logit_sens, sigma_logit_spec,
			logit_sens_raw, logit_spec_raw, logit_sens_unk_raw, logit_spec_unk_raw, pi) = θ
		lp = logpdf(Normal(4, 2), mu_logit_sens) + logpdf(Normal(4, 2), mu_logit_spec) +
			logpdf(truncated(Normal(0, m.sigma_sigma_logit_sens); lower = 0), sigma_logit_sens) +
			logpdf(truncated(Normal(0, m.sigma_sigma_logit_spec); lower = 0), sigma_logit_spec) -
			0.5 * (sum(abs2, logit_sens_raw) + sum(abs2, logit_spec_raw) +      # the *_raw vectors ~ normal(0, 1)
				sum(abs2, logit_sens_unk_raw) + sum(abs2, logit_spec_unk_raw))
		for k in eachindex(m.n_pos)        # n_pos ~ binomial_logit(N_pos, logit_sens)
			lp += binomial_logit_lpmf(m.n_pos[k], m.N_pos[k], mu_logit_sens + sigma_logit_sens * logit_sens_raw[k])
		end
		for k in eachindex(m.n_neg)        # n_neg ~ binomial_logit(N_neg, logit_spec)
			lp += binomial_logit_lpmf(m.n_neg[k], m.N_neg[k], mu_logit_spec + sigma_logit_spec * logit_spec_raw[k])
		end
		for k in eachindex(m.n_unk)        # n_unk ~ binomial(N_unk, pi * sens_unk + (1 - pi) * (1 - spec_unk))
			sens_unk = logistic(mu_logit_sens + sigma_logit_sens * logit_sens_unk_raw[k])
			spec_unk = logistic(mu_logit_spec + sigma_logit_spec * logit_spec_unk_raw[k])
			lp += logpdf(Binomial(m.N_unk[k], pi * sens_unk + (1 - pi) * (1 - spec_unk); check_args = false), m.n_unk[k])
		end
		lp
	end
	t_ps(d) = as((mu_logit_sens = asℝ, mu_logit_spec = asℝ, sigma_logit_sens = asℝ₊, sigma_logit_spec = asℝ₊,
		logit_sens_raw = as(Vector, d.K_pos), logit_spec_raw = as(Vector, d.K_neg),
		logit_sens_unk_raw = as(Vector, d.K_unk), logit_spec_unk_raw = as(Vector, d.K_unk), pi = as𝕀))

	# Stan's offset/multiplier vectors and transformed parameters, from the draws
	function add_ps_gq!(post, d)
		for (name, n, mu, sigma) in (("logit_sens", d.K_pos, "mu_logit_sens", "sigma_logit_sens"),
				("logit_spec", d.K_neg, "mu_logit_spec", "sigma_logit_spec"),
				("logit_sens_unk", d.K_unk, "mu_logit_sens", "sigma_logit_sens"),
				("logit_spec_unk", d.K_unk, "mu_logit_spec", "sigma_logit_spec"))
			add_affine!(post, name, name * "_raw", n; offset = mu, multiplier = sigma)
			for i in 1:n
				post[!, replace(name, "logit_" => "") * ".$i"] = logistic.(post[!, "$name.$i"])
			end
		end
		post
	end
end;

# ╔═╡ 8a6eca48-ec72-456f-8a43-5bea5da79987
begin
	sens_df = DataFrame(pos_tests = [78, 27, 25], tests = [85, 37, 35])
	spec_df = DataFrame(neg_tests = [368, 30, 70, 1102, 300, 311, 500, 198, 99, 29, 146, 105, 50],
		tests = [371, 30, 70, 1102, 300, 311, 500, 200, 99, 31, 150, 108, 52])
	ps_data = (K_pos = 3, N_pos = sens_df.tests, n_pos = sens_df.pos_tests, K_neg = 13, N_neg = spec_df.tests, n_neg = spec_df.neg_tests,
		K_unk = 1, N_unk = [3330], n_unk = [50])
	t_ps_data = t_ps(ps_data)
end;

# ╔═╡ 11c1dc95-ffc4-4e7f-9161-f30671ccd206
md"
55 fits: ``\tau_\delta \in \{0.01, 0.25, 0.5, 0.75, 1\}`` and ``\tau_\gamma \in \{0.01, 0.1, \dots, 1\}``. The book uses 50,000 warmup and 50,000 draws per chain, the CmdStan notebook 10,000 of each. Here 10,000 draws per chain, after DynamicHMC's default warmup (about 1,000 iterations), with a target acceptance rate of 0.95 (Stan's `delta = 0.95`); the fits run one after another. The draws of two of the fits are kept for the comparison with Stan.
"

# ╔═╡ b1ddc703-95c5-4231-850c-60caf6b1be8c
begin
	sigma_senss = [0.01, 0.25, 0.5, 0.75, 1.0]
	sigma_specs = [0.01; 0.1:0.1:1.0]
	grid = [(s, g) for s in sigma_senss for g in sigma_specs]
	keep_grid = [(0.5, 0.5), (1.0, 1.0)]
	# one fit per prior setting; the draws (with the transformed parameters) of the settings in `keep` are kept
	function fit_grid(grid, data, t, keep; ndraws = 10_000)
		warmup_95 = default_warmup_stages(; stepsize_adaptation = DualAveraging(δ = 0.95))
		kept = Dict{Tuple{Float64, Float64}, DataFrame}()
		rows = map(grid) do (s, g)
			d = merge(data, (sigma_sigma_logit_sens = s, sigma_sigma_logit_spec = g))
			r = dhmc_sample(PriorSensitivity(d), t; ndraws, rng = Xoshiro(1234), warmup_stages = warmup_95)
			post = posterior_df(r)
			(s, g) in keep && (kept[(s, g)] = add_ps_gq!(post, d))
			pis = post.pi
			(sigma_sens = s, sigma_spec = g, prev05 = quantile(pis, 0.05), prev50 = quantile(pis, 0.5),
			 prev95 = quantile(pis, 0.95), divergent = divergences(r))
		end
		(DataFrame(rows), kept)
	end
	t_grid = @elapsed (ribbon_df, kept) = fit_grid(grid, ps_data, t_ps_data, keep_grid)
	(fits = length(grid), seconds = round(t_grid; digits = 1), total_divergent = sum(ribbon_df.divergent))
end

# ╔═╡ 7a9de2a0-247a-4dec-98a9-b5a2011cd2ac
md" #### Figure 19.5: posterior median and central 90% interval of the prevalence, against the prior scales."

# ╔═╡ 04e20363-8509-40eb-a42c-1190d8a2cbf1
let
	f = Figure(; size = (1100, 330))
	for (c, s) in enumerate(sigma_senss)
		d = ribbon_df[ribbon_df.sigma_sens .== s, :]
		ax = Axis(f[1, c]; title = "sensitivity hyperprior = $s", xlabel = "specificity hyperprior", ylabel = c == 1 ? "prevalence" : "",
			yscale = log10, yticks = ([0.001, 0.01, 0.1, 1], ["0.001", "0.010", "0.100", "1.000"]), xticks = 0.1:0.2:0.9)
		band!(ax, d.sigma_spec, d.prev05, d.prev95; color = (:grey, 0.15))
		lines!(ax, d.sigma_spec, d.prev50; color = :black)
		lines!(ax, d.sigma_spec, d.prev05; color = :darkgrey, linewidth = 0.5)
		lines!(ax, d.sigma_spec, d.prev95; color = :darkgrey, linewidth = 0.5)
		limits!(ax, 0, 1, 0.0009, 1.1)
		c > 1 && hideydecorations!(ax; grid = false, ticks = false)
	end
	f
end

# ╔═╡ ce9d6826-0483-4a73-aa48-dee33d00b89a
unstack(select(ribbon_df, :sigma_sens, :sigma_spec, :prev95 => ByRow(x -> round(x; digits = 3)) => :prev95), :sigma_sens, :prev95; renamecols = s -> "tau_sens=$s")

# ╔═╡ c6a003dd-daa0-4af6-9acc-61ee1f4f4a59
md"
(The table gives the 95% quantile of the prevalence.) The number of divergent transitions per fit (of 40,000 draws):
"

# ╔═╡ 903d199f-0a9b-4c36-96f0-888e98da3297
unstack(select(ribbon_df, :sigma_sens, :sigma_spec, :divergent), :sigma_sens, :divergent; renamecols = s -> "tau_sens=$s")

# ╔═╡ 0ad1a508-60c0-4aeb-b07c-7d811f561b1a
md"
With the narrow sensitivity hyperprior ``\tau_\delta = 0.01`` DynamicHMC has few divergent transitions (at most 35 of 40,000), and no chain is stuck (in the CmdStan notebook one chain of four was stuck in the neck of the funnel of ``\sigma_\delta`` for ``\tau_\gamma`` between 0.1 and 0.3). With the wider ``\tau_\delta = 0.75`` and 1 the posterior has long tails, with hundreds to over a thousand divergences in some fits; the erratic upper ends of the intervals there (for example 0.33 for ``\tau_\delta = 1, \tau_\gamma = 0.2``) are the Monte Carlo noise that the book also mentions for the rightmost panel. A different parameterization, or the book's 50,000 draws, would be needed for a cleaner figure. As in the book, the posterior median of the prevalence is not sensitive to the prior scales, but the interval is. When ``\tau_\gamma`` is very small, the specificities are pooled and the uncertainty is artificially small. When the sensitivity hyperprior is wide, the upper end of the interval is barely constrained, because only three studies inform the variation of the sensitivity: a wide hyperprior on a hierarchical scale can dominate the data. Values around ``\tau_\gamma = \tau_\delta = 0.5`` are weakly informative here, consistent with inter-site variation of sensitivity of roughly 73% to 99.3% and specificity 88% to 99.75%.

Power scaling with importance sampling (notebook 19.02) took seconds; this brute-force analysis needs 55 MCMC runs (here about 5 minutes; the book: 7 minutes).
"

# ╔═╡ ef430fdc-d8fa-471d-8ab2-74fbc49743cf
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl with the settings of the CmdStan notebook (10,000 warmup iterations and 10,000 draws per chain, `delta = 0.95`), for two of the 55 prior settings: ``\tau_\delta = \tau_\gamma = 0.5`` and the widest, ``\tau_\delta = \tau_\gamma = 1``. Only the constrained parameters are compared (Stan does not save the unconstrained `*_raw` vectors). For the widest prior the mean of `pi` is dominated by its long, poorly determined right tail (the posterior sd is several times the median), so the means of the two samplers differ more there (|z| about 0.12): the 5% quantile, the median and the quartiles agree, but the 95% quantile is 0.09 here and 0.22 for Stan (see the table below). Neither run determines that tail; both have many divergent transitions. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 9651e21d-ce04-4ffa-ad73-7ac6954907e9
stan_prior_sensitivity = "
data {
  int<lower = 0> K_pos;
  array[K_pos] int<lower = 0> N_pos;
  array[K_pos] int<lower = 0> n_pos;

  int<lower = 0> K_neg;
  array[K_neg] int<lower = 0> N_neg;
  array[K_neg] int<lower = 0> n_neg;

  int<lower = 0> K_unk;
  array[K_unk] int<lower = 0> N_unk;
  array[K_unk] int<lower = 0> n_unk;

  real<lower = 0> sigma_sigma_logit_sens;
  real<lower = 0> sigma_sigma_logit_spec;
}
parameters {
  real mu_logit_sens;
  real mu_logit_spec;
  real<lower = 0> sigma_logit_sens;
  real<lower = 0> sigma_logit_spec;

  vector<offset = mu_logit_sens,
         multiplier = sigma_logit_sens>[K_pos] logit_sens;
  vector<offset = mu_logit_spec,
         multiplier = sigma_logit_spec>[K_neg] logit_spec;
  vector<offset = mu_logit_sens,
         multiplier = sigma_logit_sens>[K_unk] logit_sens_unk;
  vector<offset = mu_logit_spec,
         multiplier = sigma_logit_spec>[K_unk] logit_spec_unk;

  real<lower = 0, upper = 1> pi;
}
transformed parameters {
  vector[K_pos] sens = inv_logit(logit_sens);
  vector[K_neg] spec = inv_logit(logit_spec);
  vector[K_unk] sens_unk = inv_logit(logit_sens_unk);
  vector[K_unk] spec_unk = inv_logit(logit_spec_unk);
}
model {
  mu_logit_sens ~ normal(4, 2);
  sigma_logit_sens ~ normal(0, sigma_sigma_logit_sens);
  logit_sens ~ normal(mu_logit_sens, sigma_logit_sens);
  n_pos ~ binomial_logit(N_pos, logit_sens);

  mu_logit_spec ~ normal(4, 2);
  sigma_logit_spec ~ normal(0, sigma_sigma_logit_spec);
  logit_spec ~ normal(mu_logit_spec, sigma_logit_spec);
  n_neg ~ binomial_logit(N_neg, logit_spec);

  pi ~ uniform(0, 1);
  logit_sens_unk ~ normal(mu_logit_sens, sigma_logit_sens);
  logit_spec_unk ~ normal(mu_logit_spec, sigma_logit_spec);
  n_unk ~ binomial(N_unk, pi * sens_unk + (1 - pi) * (1 - spec_unk));
}
";

# ╔═╡ 895efc20-404e-424b-9998-a6f134d911b4
# Set to true to fit the Stan model and compare it with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 50818def-a4a3-4ac2-8b44-b8d811627f84
if compare_stan
	using CmdStan
end

# ╔═╡ 6bf13e04-3a98-4489-9e1a-65de8f11ba6b
if compare_stan
	begin
		stan_sampler = Sample(; num_samples = 10_000, num_warmup = 10_000, delta = 0.95)
		res_05 = compare_with_stan("prior_sensitivity_0.5_0.5", stan_prior_sensitivity,
			merge(ps_data, (sigma_sigma_logit_sens = 0.5, sigma_sigma_logit_spec = 0.5)), kept[(0.5, 0.5)];
			method = stan_sampler, seed = 1234)
		res_1 = compare_with_stan("prior_sensitivity_1_1", stan_prior_sensitivity,
			merge(ps_data, (sigma_sigma_logit_sens = 1.0, sigma_sigma_logit_spec = 1.0)), kept[(1.0, 1.0)];
			method = stan_sampler, seed = 1234)
		stan_comparison = vcat(res_05.comparison, res_1.comparison; cols = :union)
	end
end

# ╔═╡ 1fb998a7-6ecd-4ac2-8737-07e5aec27998
if compare_stan
	combine(groupby(stan_comparison, :model, sort = false), :z => (z -> maximum(abs, z)) => :max_abs_z)
end

# ╔═╡ a8528bd6-afaf-4c54-a20e-b29b127a409f
if compare_stan
	DataFrame([(model = m, sampler = s, prev05 = quantile(p, 0.05), prev50 = median(p), prev95 = quantile(p, 0.95))
		for (m, k, res) in (("0.5_0.5", (0.5, 0.5), res_05), ("1_1", (1.0, 1.0), res_1))
		for (s, p) in (("dhmc", kept[k].pi), ("stan", posterior_df(res.fit).pi))])
end

# ╔═╡ 2466736d-a8cd-4da3-824d-f8bbc2b265e8
md"
The elapsed times of both runs, in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another; the first run of a model includes Julia's compilation of its code), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"

# ╔═╡ 8541f3b9-6689-448d-a4b1-1917781dae0d
if compare_stan
	stan_timing = DataFrame([res_05.timing, res_1.timing])
end

# ╔═╡ Cell order:
# ╠═7d034fa7-1744-4f0e-96b7-0d513e181c95
# ╠═4b709398-9e2a-43d1-bbb4-cfb135e135ea
# ╠═dd431090-2c55-4d65-8068-702939600cb9
# ╟─5a050611-baf3-43f4-b0f9-930a97d8fedf
# ╟─2db2717a-010e-4b63-8995-97016b59941b
# ╠═8b3a1bd8-55a8-425f-8103-e74e4833a569
# ╟─e629c4f2-9016-405f-a2f6-e436f59da004
# ╠═3b8e0e82-1fb6-47ae-821c-af2ea6850dea
# ╟─c5a21bae-274d-4328-8ab4-77553915a232
# ╟─091410dc-dbf3-459b-b449-628479c3cc68
# ╠═ebb78e9f-6fc4-4a3d-957b-a18d85da379b
# ╠═8a6eca48-ec72-456f-8a43-5bea5da79987
# ╟─11c1dc95-ffc4-4e7f-9161-f30671ccd206
# ╠═b1ddc703-95c5-4231-850c-60caf6b1be8c
# ╟─7a9de2a0-247a-4dec-98a9-b5a2011cd2ac
# ╠═04e20363-8509-40eb-a42c-1190d8a2cbf1
# ╠═ce9d6826-0483-4a73-aa48-dee33d00b89a
# ╟─c6a003dd-daa0-4af6-9acc-61ee1f4f4a59
# ╠═903d199f-0a9b-4c36-96f0-888e98da3297
# ╟─0ad1a508-60c0-4aeb-b07c-7d811f561b1a
# ╟─ef430fdc-d8fa-471d-8ab2-74fbc49743cf
# ╠═9651e21d-ce04-4ffa-ad73-7ac6954907e9
# ╠═895efc20-404e-424b-9998-a6f134d911b4
# ╠═50818def-a4a3-4ac2-8b44-b8d811627f84
# ╠═6bf13e04-3a98-4489-9e1a-65de8f11ba6b
# ╠═1fb998a7-6ecd-4ac2-8737-07e5aec27998
# ╠═a8528bd6-afaf-4c54-a20e-b29b127a409f
# ╟─2466736d-a8cd-4da3-824d-f8bbc2b265e8
# ╠═8541f3b9-6689-448d-a4b1-1917781dae0d
