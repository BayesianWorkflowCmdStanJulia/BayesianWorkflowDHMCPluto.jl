### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 2cb86761-2435-5e67-b373-22aef0a7714f
using Pkg

# ╔═╡ 6efc6cc6-2ade-5e0e-8a7f-58a593afed12
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ df7299ea-0d83-5fb1-82c3-bad5f393ce71
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 6b5c9c63-abcf-5580-b955-7a96bf800f88
md" ## Chapter 14.4 - Simulation-based calibration checking: exercise 14.5, the exam model."

# ╔═╡ 4ed1483e-c526-5386-b9fe-1d9d3f495dd0
md" ##### Set page layout for notebook."

# ╔═╡ baad7ccc-b802-5198-b653-e069f255908d
notebook_layout()

# ╔═╡ 912da936-0e19-5883-9503-5b41b62b0e67
md"""
Exercise 14.5: SBC for the item-response model with guessing and discrimination parameters of Sections 4.3 and 4.4 (``J = 32`` students, ``K = 24`` items), with the Stan program of the chapter 4 notebook and its DynamicHMC translation.

The CmdStan notebook fits each simulated dataset with CmdStan through `sbc_run` of BayesianWorkflowCmdStanPlutoSupport. Here `dhmc_sbc_run` (the first cell below) does the same with DynamicHMC.jl: it takes the same arguments as `sbc_run`, except that the `StanModel` is replaced by a function that builds the DynamicHMC model for a dataset and its transformation, and it returns the same table. The simulated exams are the same as in the CmdStan notebook (same generator, same seeds). The fits run one after another (the CmdStan notebook runs 5 at a time); to keep the notebook within about ten minutes, each fit uses 2 chains of 500 draws (the same 1000 draws, thinned to 99, as Stan's 4 chains of 250) after a warmup of 500 iterations (DynamicHMC's default warmup with 4 instead of 5 doubling stages, against Stan's 1000), and the gradient of the log density is written out by hand (see below). The Stan program is run once, for one representative simulated exam, in the comparison section at the end of the notebook (set `BWP_STAN=true`).
"""

# ╔═╡ 628a936a-4f73-5bae-aafd-85000b912d94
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

# ╔═╡ 9e6deda7-6b28-528b-8fc8-7760f20d45ab
# Helper, candidate for the support package (from the 04 notebook)
begin
	"""
	    guessing_lpmf(y, eta)

	Stan's `bernoulli_lpmf(y | 0.25 + 0.75 * inv_logit(eta))`, written on the scale of
	`eta` so that it stays finite where `logistic(eta)` rounds to 0 or 1.
	"""
	guessing_lpmf(y::Integer, η) = y == 1 ? log(0.25 + 0.75 * logistic(η)) : log(0.75) - log1pexp(η)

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
end;

# ╔═╡ 1de4fd00-dadd-55ea-885d-1a4b2c7181f4
M = 99;

# ╔═╡ 72e7ce71-e24a-538c-bf09-62552389e1f8
md"""
Stan's `vector<offset=mu, multiplier=sigma>[K] a` samples ``a`` on the unconstrained scale ``a^{\text{raw}} = (a - \mu)/\sigma``. The DynamicHMC model does the same explicitly, as in the 04 notebook: it samples `alpha_raw`, `beta_raw` and `gamma_raw` with normal(0, 1) priors, and `add_affine!` adds ``\alpha``, ``\beta`` and ``\gamma`` to the draws, with Stan's names `alpha.1`, `beta.1`, ….
"""

# ╔═╡ ce1d32fe-b0a0-5936-b09f-6abf18b27bdc
md"""###### The Stan program of the CmdStan notebook (`stan_irt`):
```stan
data {
  int N;   // number of observations
  int J;   // number of students
  int K;   // number of items on exam
  array[N] int<lower=0, upper=J> student;
  array[N] int<lower=0, upper=K> item;
  array[N] int<lower=0, upper=1> y;
  real mu_mu_beta;
  real<lower=0> sigma_mu_beta, mu_sigma_alpha, mu_sigma_beta, mu_sigma_gamma;
}
parameters {
  real mu_beta;
  real<lower=0> sigma_alpha, sigma_beta, sigma_gamma;
  vector<offset=0, multiplier=sigma_alpha>[J] alpha;
  vector<offset=mu_beta, multiplier=sigma_beta>[K] beta;
  vector<offset=1, multiplier=sigma_gamma>[K] gamma;
}
model {
  alpha ~ normal(0, sigma_alpha);
  beta ~ normal(mu_beta, sigma_beta);
  gamma ~ normal(1, sigma_gamma);
  mu_beta ~ normal(mu_mu_beta, sigma_mu_beta);
  sigma_alpha ~ exponential(1/mu_sigma_alpha);
  sigma_beta ~ exponential(1/mu_sigma_beta);
  sigma_gamma ~ exponential(1/mu_sigma_gamma);
  y ~ bernoulli(0.25 + 0.75*inv_logit(gamma[item] .* (alpha[student] - beta[item])));
}
```
###### The DynamicHMC translation of the 04 notebook (`IRTD`), with `IRTD(data)` to build it for a simulated exam and `irt_draws!` to add ``\alpha``, ``\beta`` and ``\gamma`` to the draws. Stan's `exponential(1/mu)` (a rate) is `Exponential(mu)` (a scale). The model has 84 parameters and 768 observations; it is sampled with the gradient written out by hand below, starting at `alpha_raw = beta_raw = gamma_raw = 0` and all scales 1 (Stan's `init = 0.1` starts near the same point)."""

# ╔═╡ a8c3a210-33bf-5dc3-a708-894266b31e9e
begin
	struct IRTD{H <: NamedTuple}
		student::Vector{Int}
		item::Vector{Int}
		y::Vector{Int}
		h::H
	end
	IRTD(d::NamedTuple) = IRTD(d.student, d.item, d.y, (mu_mu_beta = d.mu_mu_beta, sigma_mu_beta = d.sigma_mu_beta,
		mu_sigma_alpha = d.mu_sigma_alpha, mu_sigma_beta = d.mu_sigma_beta, mu_sigma_gamma = d.mu_sigma_gamma))
	function (m::IRTD)(θ)
		(; mu_beta, sigma_alpha, sigma_beta, sigma_gamma, alpha_raw, beta_raw, gamma_raw) = θ
		h = m.h
		lp = logpdf(Normal(h.mu_mu_beta, h.sigma_mu_beta), mu_beta) +
			logpdf(Exponential(h.mu_sigma_alpha), sigma_alpha) + logpdf(Exponential(h.mu_sigma_beta), sigma_beta) +
			logpdf(Exponential(h.mu_sigma_gamma), sigma_gamma) -
			0.5 * (sum(abs2, alpha_raw) + sum(abs2, beta_raw) + sum(abs2, gamma_raw))   # all ~ normal(0, 1)
		α = sigma_alpha .* alpha_raw
		β = mu_beta .+ sigma_beta .* beta_raw
		γ = 1 .+ sigma_gamma .* gamma_raw
		lp + sum(guessing_lpmf.(m.y, γ[m.item] .* (α[m.student] .- β[m.item])))
	end
	J, K = 32, 24
	t_irt = as((mu_beta = asℝ, sigma_alpha = asℝ₊, sigma_beta = asℝ₊, sigma_gamma = asℝ₊,
		alpha_raw = as(Vector, J), beta_raw = as(Vector, K), gamma_raw = as(Vector, K)))
	init_irt = TransformVariables.transform(t_irt, zeros(TransformVariables.dimension(t_irt)))
	function irt_draws!(post)
		add_affine!(post, "alpha", "alpha_raw", J; multiplier = "sigma_alpha")
		add_affine!(post, "beta", "beta_raw", K; offset = "mu_beta", multiplier = "sigma_beta")
		add_affine!(post, "gamma", "gamma_raw", K; offset = 1.0, multiplier = "sigma_gamma")
	end
end;

# ╔═╡ 178e8eab-7922-56ae-8882-ec60d08ab563
md"""
The SBC runs 200 fits of this model, many of them to posteriors with funnels that need long NUTS trajectories. With ReverseDiff (a compiled tape, as in the 04 notebook) a gradient takes about 40 μs; written out by hand it takes about 8 μs. `HandGradient()`, passed to `dhmc_sample` as its `ad` argument, makes `ADgradient` return `IRTGradient`, which computes the log density of `IRTD` on the unconstrained scale of `t_irt` (the log Jacobian of the `exp` of the three scales included) and its gradient: the derivative of the log likelihood with respect to ``\alpha``, ``\beta`` and ``\gamma`` (one pass over the answers), then the chain rule through ``\alpha = \sigma_\alpha \alpha^{\text{raw}}``, ``\beta = \mu_\beta + \sigma_\beta \beta^{\text{raw}}``, ``\gamma = 1 + \sigma_\gamma \gamma^{\text{raw}}`` and ``\sigma = e^u``. It is checked against ReverseDiff below, after the generator.
"""

# ╔═╡ eeba460b-c745-551d-81f2-0d1575045acd
# Helper, candidate for the support package (a model-specific gradient)
begin
	const LDP = BayesianWorkflowDHMCPlutoSupport.LogDensityProblems

	# the log likelihood of the answers, sum(guessing_lpmf.(y, γ[item] .* (α[student] .- β[item]))),
	# and its gradient with respect to α, β and γ
	function guessing_loglik_grad(α, β, γ, student, item, y)
		ll = 0.0
		gα, gβ, gγ = zeros(length(α)), zeros(length(β)), zeros(length(γ))
		for n in eachindex(y)
			j, k = student[n], item[n]
			d = α[j] - β[k]
			η = γ[k] * d
			p = logistic(η)
			if y[n] == 1
				q = 0.25 + 0.75 * p
				ll += log(q)
				g = 0.75 * p * (1 - p) / q
			else
				ll += log(0.75) - log1pexp(η)
				g = -p
			end
			gα[j] += g * γ[k]
			gβ[k] -= g * γ[k]
			gγ[k] += g * d
		end
		ll, gα, gβ, gγ
	end

	"""
	    IRTGradient(ℓ)

	The log density of `IRTD` on the unconstrained scale of `t_irt` (the log Jacobian
	included) with its gradient written out by hand, for `dhmc_sample(...; ad = HandGradient())`.
	"""
	struct IRTGradient{L}
		ℓ::L
	end
	struct HandGradient end
	BayesianWorkflowDHMCPlutoSupport.ADgradient(::HandGradient, ℓ) = IRTGradient(ℓ)
	LDP.dimension(g::IRTGradient) = LDP.dimension(g.ℓ)
	LDP.capabilities(::Type{<:IRTGradient}) = LDP.LogDensityOrder{1}()
	LDP.logdensity(g::IRTGradient, x) = LDP.logdensity(g.ℓ, x)
	function LDP.logdensity_and_gradient(g::IRTGradient, x)
		m = g.ℓ.log_density_function
		h = m.h
		J, K = maximum(m.student), maximum(m.item)
		mu_beta = x[1]
		sα, sβ, sγ = exp(x[2]), exp(x[3]), exp(x[4])
		a = x[5:4+J]
		b = x[5+J:4+J+K]
		c = x[5+J+K:4+J+2K]
		α = sα .* a
		β = mu_beta .+ sβ .* b
		γ = 1 .+ sγ .* c
		ll, gα, gβ, gγ = guessing_loglik_grad(α, β, γ, m.student, m.item, m.y)
		lp = logpdf(Normal(h.mu_mu_beta, h.sigma_mu_beta), mu_beta) +
			logpdf(Exponential(h.mu_sigma_alpha), sα) + logpdf(Exponential(h.mu_sigma_beta), sβ) +
			logpdf(Exponential(h.mu_sigma_gamma), sγ) -
			0.5 * (sum(abs2, a) + sum(abs2, b) + sum(abs2, c)) + ll +
			x[2] + x[3] + x[4]                             # log Jacobian of exp
		G = similar(x)
		G[1] = -(mu_beta - h.mu_mu_beta) / h.sigma_mu_beta^2 + sum(gβ)
		G[2] = sα * (sum(gα .* a) - 1 / h.mu_sigma_alpha) + 1
		G[3] = sβ * (sum(gβ .* b) - 1 / h.mu_sigma_beta) + 1
		G[4] = sγ * (sum(gγ .* c) - 1 / h.mu_sigma_gamma) + 1
		G[5:4+J] = sα .* gα .- a
		G[5+J:4+J+K] = sβ .* gβ .- b
		G[5+J+K:4+J+2K] = sγ .* gγ .- c
		lp, G
	end
end;

# ╔═╡ 30f0df42-90c5-5784-bd5a-abe08804aab6
md"
The generator draws all hyperparameters from their priors, then the abilities, difficulties and discriminations, then the ``32 \times 24`` answers. With the hyperpriors of the chapter (exponential with mean 5 for ``\sigma_\alpha`` and ``\sigma_\beta``, mean 0.5 for ``\sigma_\gamma``, ``\mu_\beta \sim \text{normal}(0, 5)``) some simulated exams are extreme: about 4% have more than 95% correct answers and 4% fewer than 30% (nothing but guessing). Section 4.4 avoided this by fixing the hyperparameters. Here both are tried: the chapter's hyperpriors, and tighter ones (``\mu_\beta \sim \text{normal}(0, 1)``, means 1 for ``\sigma_\alpha``, ``\sigma_\beta``).
"

# ╔═╡ 167f5083-121c-5f0e-9861-6b6d11704640
begin
	function gen_irt(rng, hp)
		μβ = hp.mu_mu_beta + hp.sigma_mu_beta * randn(rng)
		σα, σβ, σγ = hp.mu_sigma_alpha * randexp(rng), hp.mu_sigma_beta * randexp(rng), hp.mu_sigma_gamma * randexp(rng)
		α, β, γ = σα .* randn(rng, J), μβ .+ σβ .* randn(rng, K), 1 .+ σγ .* randn(rng, K)
		student, item = repeat(1:J; inner = K), repeat(1:K; outer = J)
		y = Int.(rand(rng, J * K) .< 0.25 .+ 0.75 .* logistic.(γ[item] .* (α[student] .- β[item])))
		truth = (mu_beta = μβ, sigma_alpha = σα, sigma_beta = σβ, sigma_gamma = σγ, var"alpha.1" = α[1], var"beta.1" = β[1], var"gamma.1" = γ[1])
		(truth, merge((N = J * K, J = J, K = K, student = student, item = item, y = y), hp))
	end
	hp_chapter = (mu_mu_beta = 0.0, sigma_mu_beta = 5.0, mu_sigma_alpha = 5.0, mu_sigma_beta = 5.0, mu_sigma_gamma = 0.5)
	hp_tight = (mu_mu_beta = 0.0, sigma_mu_beta = 1.0, mu_sigma_alpha = 1.0, mu_sigma_beta = 1.0, mu_sigma_gamma = 0.5)
	let rng = Xoshiro(150)
		DataFrame(map([("chapter hyperpriors", hp_chapter), ("tighter hyperpriors", hp_tight)]) do (label, hp)
			fc = [mean(gen_irt(rng, hp)[2].y) for _ in 1:2000]
			(hyperpriors = label, exams_over_95pct_correct = mean(fc .> 0.95), exams_under_30pct_correct = mean(fc .< 0.3))
		end)
	end
end

# ╔═╡ f0ade142-66c5-585b-9247-b30d6c73e4e1
md" ###### The hand-written gradient against ReverseDiff, for a simulated exam at three random points (largest differences of the log density and of the gradient):"

# ╔═╡ 3fc979a5-9c80-5099-9493-3fc4beb60b27
let
	ℓ = TransformedLogDensity(t_irt, IRTD(gen_irt(Xoshiro(1), hp_chapter)[2]))
	∇_rd = BayesianWorkflowDHMCPlutoSupport.ADgradient(:ReverseDiff, ℓ)
	∇_hand = BayesianWorkflowDHMCPlutoSupport.ADgradient(HandGradient(), ℓ)
	diffs = map(1:3) do i
		x = 0.7 .* randn(Xoshiro(i), LDP.dimension(ℓ))
		(lp_rd, g_rd), (lp_hand, g_hand) = LDP.logdensity_and_gradient(∇_rd, x), LDP.logdensity_and_gradient(∇_hand, x)
		(abs(lp_rd - lp_hand), maximum(abs, g_rd .- g_hand))
	end
	(max_diff_logdensity = maximum(first, diffs), max_diff_gradient = maximum(last, diffs))
end

# ╔═╡ afb44a56-4100-5dae-98c1-025f5602bf6a
begin
	irt_vars = ["mu_beta", "sigma_alpha", "sigma_beta", "sigma_gamma", "alpha.1", "beta.1", "gamma.1"]
	short_warmup = default_warmup_stages(; doubling_stages = 4)
	t_sbc_irt = @elapsed sbc_irt = reduce(vcat, [DataFrames.transform(dhmc_sbc_run(IRTD, t_irt, rng -> gen_irt(rng, hp), 100; vars = irt_vars, M,
			ndraws = 500, nchains = 2, seed = s, init = init_irt, ad = HandGradient(), warmup_stages = short_warmup,
			derived = irt_draws!), [] => (() -> label) => :hyperpriors)
		for (label, hp, s) in [("chapter", hp_chapter, 51), ("tighter", hp_tight, 52)]])
	thr_irt = sbc_gamma_threshold(100, M)
	tab_irt = combine(groupby(sbc_irt, [:hyperpriors, :variable]), :rank => (r -> sbc_gamma(r, M)) => :gamma,
		:divergent => (d -> mean(d .> 0)) => :fits_with_divergences, :max_rhat => (r -> mean(r .> 1.01)) => :fits_with_rhat_above_1_01)
	tab_irt.passes = tab_irt.gamma .> thr_irt
	(seconds = t_sbc_irt, gamma_threshold_95 = thr_irt, table = tab_irt)
end

# ╔═╡ 31a712b2-c1db-57d1-b7c9-7676d8a5e636
sbc_plot(DataFrames.transform(filter(:hyperpriors => ==("chapter"), sbc_irt), :variable => ByRow(v -> "chapter: " * v) => :variable); M, ncols = 4)

# ╔═╡ 19709647-fe3a-5c53-979c-f6aed1d942bd
sbc_plot(DataFrames.transform(filter(:hyperpriors => ==("tighter"), sbc_irt), :variable => ByRow(v -> "tighter: " * v) => :variable); M, ncols = 4)

# ╔═╡ 3262a9bc-347d-5376-82ec-cfc52d6f564a
md"
With only 100 simulations per setting this check can find only large miscalibrations. With DynamicHMC all fourteen test quantities pass, with the chapter's hyperpriors (42% of the fits with divergent transitions; CmdStan 49%) and with the tighter ones (33%; CmdStan 36%). With CmdStan, on the same simulated exams, ``\mu_\beta`` failed with the tighter hyperpriors; with 14 checks at the 5% level about one failure is expected by chance, and the two samplers agreeing on the other 13 fits that picture. The clearest signal here is the sampler diagnostics: many simulated exams give posteriors (hierarchical scales near zero, the funnel of Section 12.3) that the sampler cannot explore without divergences at the default settings, with either sampler. (``\hat{R}`` above 1.01 in 72% of the fits, with 2 chains of 500 draws, CmdStan 90% with 4 chains of 250, mostly reflects the strict threshold for short chains.)
"

# ╔═╡ bca1b12c-8c87-59f6-9027-08e936da4cb2
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl, for one representative simulated exam: the first exam of the run with the tighter hyperpriors. Both samplers use 4 chains of 4000 draws after their default warmup (DynamicHMC with the hand-written gradient): the posterior has funnels and heavy tails (some items' difficulties), and with 1000 draws per chain the Monte Carlo error of a few means is above 0.1 posterior sd. Only the parameters Stan saves are compared (not the unconstrained `alpha_raw`, `beta_raw` and `gamma_raw`). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 96b8d65b-747a-52d9-9081-dfaa086a23bf
begin
	irt_data = gen_irt(Xoshiro(52), hp_tight)[2]
	post_irt = irt_draws!(posterior_df(dhmc_sample(IRTD(irt_data), t_irt; ndraws = 4000, rng = Xoshiro(1), init = init_irt, ad = HandGradient())))
	dhmc_summary(select(post_irt, [:mu_beta, :sigma_alpha, :sigma_beta, :sigma_gamma]))
end

# ╔═╡ f14c8c6f-4410-50f5-b046-ecb065546d3f
stan_irt = "
data {
  int N;   // number of observations
  int J;   // number of students
  int K;   // number of items on exam
  array[N] int<lower=0, upper=J> student;
  array[N] int<lower=0, upper=K> item;
  array[N] int<lower=0, upper=1> y;
  real mu_mu_beta;
  real<lower=0> sigma_mu_beta, mu_sigma_alpha, mu_sigma_beta, mu_sigma_gamma;
}
parameters {
  real mu_beta;
  real<lower=0> sigma_alpha, sigma_beta, sigma_gamma;
  vector<offset=0, multiplier=sigma_alpha>[J] alpha;
  vector<offset=mu_beta, multiplier=sigma_beta>[K] beta;
  vector<offset=1, multiplier=sigma_gamma>[K] gamma;
}
model {
  alpha ~ normal(0, sigma_alpha);
  beta ~ normal(mu_beta, sigma_beta);
  gamma ~ normal(1, sigma_gamma);
  mu_beta ~ normal(mu_mu_beta, sigma_mu_beta);
  sigma_alpha ~ exponential(1/mu_sigma_alpha);
  sigma_beta ~ exponential(1/mu_sigma_beta);
  sigma_gamma ~ exponential(1/mu_sigma_gamma);
  y ~ bernoulli(0.25 + 0.75*inv_logit(gamma[item] .* (alpha[student] - beta[item])));
}
";

# ╔═╡ b4aa5805-a5a8-551c-be4e-73836548f9bb
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 3b17554b-b29d-5303-83d5-676cc0300047
if compare_stan
	using CmdStan
end

# ╔═╡ e4576a8c-36f0-5910-81b5-22266633f7bd
if compare_stan
	res_irt = compare_with_stan("irt_discrimination", stan_irt, irt_data, post_irt; method = Sample(; num_samples = 4000), init = 0.1, seed = 1)
	(max_abs_z = maximum(abs, res_irt.comparison.z), comparison = res_irt.comparison)
end

# ╔═╡ c3473fec-8526-5a64-885a-113798a51bf4
if compare_stan
	stan_comparison = vcat(res_irt.comparison; cols = :union)
end

# ╔═╡ 40919ca6-af4c-5e47-8243-edef2eb09218
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ 7203c6ca-c6b0-563d-9375-4977b755275f
if compare_stan
	stan_timing = DataFrame([res_irt.timing])
end

# ╔═╡ Cell order:
# ╠═2cb86761-2435-5e67-b373-22aef0a7714f
# ╠═6efc6cc6-2ade-5e0e-8a7f-58a593afed12
# ╠═df7299ea-0d83-5fb1-82c3-bad5f393ce71
# ╟─6b5c9c63-abcf-5580-b955-7a96bf800f88
# ╟─4ed1483e-c526-5386-b9fe-1d9d3f495dd0
# ╠═baad7ccc-b802-5198-b653-e069f255908d
# ╟─912da936-0e19-5883-9503-5b41b62b0e67
# ╠═628a936a-4f73-5bae-aafd-85000b912d94
# ╠═9e6deda7-6b28-528b-8fc8-7760f20d45ab
# ╠═1de4fd00-dadd-55ea-885d-1a4b2c7181f4
# ╟─72e7ce71-e24a-538c-bf09-62552389e1f8
# ╟─ce1d32fe-b0a0-5936-b09f-6abf18b27bdc
# ╠═a8c3a210-33bf-5dc3-a708-894266b31e9e
# ╟─178e8eab-7922-56ae-8882-ec60d08ab563
# ╠═eeba460b-c745-551d-81f2-0d1575045acd
# ╟─30f0df42-90c5-5784-bd5a-abe08804aab6
# ╠═167f5083-121c-5f0e-9861-6b6d11704640
# ╟─f0ade142-66c5-585b-9247-b30d6c73e4e1
# ╠═3fc979a5-9c80-5099-9493-3fc4beb60b27
# ╠═afb44a56-4100-5dae-98c1-025f5602bf6a
# ╠═31a712b2-c1db-57d1-b7c9-7676d8a5e636
# ╠═19709647-fe3a-5c53-979c-f6aed1d942bd
# ╟─3262a9bc-347d-5376-82ec-cfc52d6f564a
# ╟─bca1b12c-8c87-59f6-9027-08e936da4cb2
# ╠═96b8d65b-747a-52d9-9081-dfaa086a23bf
# ╠═f14c8c6f-4410-50f5-b046-ecb065546d3f
# ╠═b4aa5805-a5a8-551c-be4e-73836548f9bb
# ╠═3b17554b-b29d-5303-83d5-676cc0300047
# ╠═e4576a8c-36f0-5910-81b5-22266633f7bd
# ╠═c3473fec-8526-5a64-885a-113798a51bf4
# ╟─40919ca6-af4c-5e47-8243-edef2eb09218
# ╠═7203c6ca-c6b0-563d-9375-4977b755275f
