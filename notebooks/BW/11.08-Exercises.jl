### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ a2f2e87f-a1e0-4b9d-8213-94e43eab94dd
using Pkg

# ╔═╡ fdbe41d6-d689-404a-89ca-885e8d55f9dc
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 90d6a1b0-cced-4298-b1bc-302874468a2f
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 1430b0e4-5ee4-4f40-a806-dfa6d49d971b
md" ## Chapter 11.8 - Fitting statistical models: exercises 11.1, 11.2, 11.5 and 11.8."

# ╔═╡ 23cf51e8-9d4d-4fce-9178-5cf14a8e3d8c
md" ##### Set page layout for notebook."

# ╔═╡ 2e3055f1-e908-4991-a961-812618bf3c17
notebook_layout()

# ╔═╡ a66659b6-c86b-4030-9220-4c8f21a45885
md"""
Worked versions of exercises 11.1 (number of draws for accurate quantiles), 11.2 (a nonlinear regression that is easy or hard to fit), 11.5 (``\hat{R}`` for chains that do not mix) and 11.8 (sampling a Cauchy distribution). Exercises 11.3, 11.4, 11.6 and 11.7 are in the next notebook. The Stan models of the CmdStan notebook are translated to DynamicHMC.jl; the Stan programs run at the end of the notebook, to compare the posteriors.
"""

# ╔═╡ 8e46a209-3260-473e-9942-b90020332cae
md" ### Exercise 11.1: draws needed for the 2.5% and 97.5% quantiles."

# ╔═╡ d66c7931-b4ee-41a3-b83e-a808d8653297
md"
(a) For independent draws the sample ``p`` quantile has asymptotic sd ``\sqrt{p(1-p)/n}/\varphi(\Phi^{-1}(p))``, in units of ``\text{sd}(\theta|y)``. For ``p = 0.025`` this is ``2.67/\sqrt{n}``. An accuracy of 0.1 sd as one standard error needs ``n \geq 2.67^2/0.01 \approx 715``; to be within 0.1 sd with 95% probability needs ``n \geq (1.96 \cdot 2.67/0.1)^2 \approx 2740``.
"

# ╔═╡ a1002294-af4a-48a9-8223-11a0679591ab
let
	c = sqrt(0.025 * 0.975) / pdf(Normal(), quantile(Normal(), 0.025))
	(constant = c, n_one_se = ceil(c^2 / 0.01), n_95_percent = ceil((1.96c / 0.1)^2))
end

# ╔═╡ ad8a3a48-417a-4a2c-acfd-b7eb5221a3a9
md" (b) Simulation, 2000 replications for each ``n``:"

# ╔═╡ 4d0e6769-8ccf-482b-bbd7-7e225f3ed9bc
let
	rng = Xoshiro(111)
	DataFrame(map([100, 715, 2740, 10_000]) do n
		e = [quantile(randn(rng, n), [0.025, 0.975]) .- [-1.96, 1.96] for _ in 1:2000]
		lo = first.(e)
		(n = n, sd_lower = std(lo), pr_within_0_1 = mean(abs.(lo) .< 0.1), pr_both_within_0_1 = mean(maximum.(map(x -> abs.(x), e)) .< 0.1))
	end)
end

# ╔═╡ 2e042a17-9311-4ac7-b55e-9fcf3f0158c2
md" ### Exercise 11.2: ``y = a + b \exp(-cx) + \text{error}``."

# ╔═╡ d9c922c5-9b11-45d4-b116-c7afff19f9af
md"""###### The Stan model of the CmdStan notebook (`stan_expdecay`):
```stan
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real a;
  real b;
  real<lower=0> c;
  real<lower=0> sigma;
}
model {
  a ~ normal(0, 10);
  b ~ normal(0, 10);
  c ~ normal(0, 10);
  sigma ~ normal(0, 5);
  y ~ normal(a + b * exp(-c * x), sigma);
}
```
###### The DynamicHMC translation; `c` and `sigma` get half-normal priors through `asℝ₊`."""

# ╔═╡ 11f703d1-9cad-49da-8597-9857b9ed99a0
begin
	struct ExpDecay
		x::Vector{Float64}
		y::Vector{Float64}
	end
	function (m::ExpDecay)(θ)
		(; a, b, c, sigma) = θ
		logpdf(Normal(0, 10), a) + logpdf(Normal(0, 10), b) + logpdf(Normal(0, 10), c) +
			logpdf(Normal(0, 5), sigma) +
			sum(logpdf(Normal(a + b * exp(-c * m.x[i]), sigma), m.y[i]) for i in eachindex(m.y))
	end
	t_expdecay = as((a = asℝ, b = asℝ, c = asℝ₊, sigma = asℝ₊))
end;

# ╔═╡ f7c82639-15c2-4c5f-b3d1-80671cdf3304
# Helper, copied from 04-Introduction to workflow
begin
	"""
	    divergences(r::DHMCResult)

	The number of divergent transitions of all chains.
	"""
	divergences(r::DHMCResult) = count(ts -> DynamicHMC.is_divergent(ts.termination),
		reduce(vcat, [c.tree_statistics for c in r.chains]))
end;

# ╔═╡ 7661e715-c7d8-4e58-b1ad-60a48e46a6b5
begin
	function exp_fit(a, b, c; seed = 112)
		rng = Xoshiro(seed)
		x = 10 .* rand(rng, 1000)
		y = a .+ b .* exp.(-c .* x) .+ randn(rng, 1000)
		r = dhmc_sample(ExpDecay(x, y), t_expdecay; rng = Xoshiro(seed))
		rows = map(["a", "b", "c"]) do v
			d = draws_matrix(r, v)
			(true_a = a, true_b = b, true_c = c, variable = v, mean = mean(d), sd = std(vec(d)),
			 rhat = rhat(d), ess_bulk = ess_bulk(d), divergent = divergences(r))
		end
		(; rows, data = (N = 1000, x = x, y = y), post = posterior_df(r))
	end
	exp_fits = [exp_fit(1, 5, 0.5), exp_fit(1, 0.2, 0.5), exp_fit(1, 5, 20)]
	exp_results = DataFrame(reduce(vcat, [f.rows for f in exp_fits]))
end

# ╔═╡ b6608894-4272-4533-a671-ab08f11ebb26
md"
(a) With ``a = 1``, ``b = 5``, ``c = 0.5`` the curve decays over the range of ``x`` and all three parameters are recovered. (b) With ``b = 0.2`` the decay is buried in noise with ``\sigma = 1``, so ``c`` is not identified: its posterior (10 ± 6) is close to the half-normal(0, 10) prior, and the sampler reports divergent transitions where small ``b`` and large ``c`` meet. With ``c = 20`` the curve has decayed almost at once, so only data with ``x < 0.2`` (about 2% of them) inform ``b`` and ``c``, and ``c`` is poorly determined (21 ± 5). In both cases the data cannot distinguish a small or fast decay from none, the likelihood is flat in some directions, and the posterior is whatever the prior makes of it.
"

# ╔═╡ 12199d20-51e6-4b03-97ed-16adfb7eb30e
md" ### Exercise 11.5: ``\hat{R}`` for chains that do not mix."

# ╔═╡ 7ed150f8-16e5-498b-a35a-69f41630d9d3
md"
(a) One chain of unit normal draws and one of ``t_3`` draws, 1000 each. The chains have the same location and almost the same variance, so the classic ``\hat{R}`` cannot see the difference; the rank-normalized ``\hat{R}`` includes the folded (tail) version, ``|\theta - \text{median}|``, which compares the scales of the tails:
"

# ╔═╡ 9c0716d7-09b8-4284-95f6-538e5c3ccdad
let
	rng = Xoshiro(115)
	x = hcat(randn(rng, 1000), rand(rng, TDist(3), 1000))
	f = Figure(; size = (1000, 300))
	for j in 1:2
		lines!(Axis(f[1, j]; xlabel = "Iteration", title = j == 1 ? "normal" : "t₃"), x[:, j]; linewidth = 0.5)
	end
	linkyaxes!(contents(f[1, :])...)
	f
end

# ╔═╡ 168838a4-a9fa-44f0-b7e6-5a8bada4e3a1
let
	rng = Xoshiro(115)
	DataFrame(map([1000, 4000, 16_000]) do n
		r = [(x = hcat(randn(rng, n), rand(rng, TDist(3), n)); (rhat(x), rhat_basic(x))) for _ in 1:200]
		(draws_per_chain = n, median_rhat = median(first.(r)), pr_rhat_above_1_01 = mean(first.(r) .> 1.01),
		 median_classic_rhat = median(last.(r)), pr_classic_above_1_01 = mean(last.(r) .> 1.01))
	end)
end

# ╔═╡ df192847-b97d-4034-99b3-36d070af2eb9
md"
With 1000 draws per chain, the rank-normalized ``\hat{R}`` exceeds 1.01 in only about one replication in five; the difference in the tails needs more draws to show reliably. The classic ``\hat{R}`` never sees it.

(b) Two chains that do not mix but have ``\hat{R} < 1.01``: a unit normal chain, and a chain with the same distribution of ``|\theta|`` but asymmetric, ``\theta = |z|`` when ``|z| < 1.18`` and ``-|z|`` otherwise (1.18 makes its mean zero). Location and tails agree, so neither the bulk nor the folded ``\hat{R}`` sees the difference. A localized ``\hat{R}``, the maximum of the ``\hat{R}`` of the indicators ``I(\theta \leq q)`` over a grid of quantiles ``q`` (as Vehtari et al. 2021 propose), compares the whole distributions and catches it:
"

# ╔═╡ 4626f363-d4d9-45ab-97bd-c98db73182bc
local_rhat(x; qs = 0.05:0.05:0.95) = maximum(rhat_basic(Float64.(x .<= quantile(vec(x), q))) for q in qs);

# ╔═╡ f247b416-79e1-4394-81ab-3ec4421a7ed4
let
	rng = Xoshiro(116)
	r = map(1:200) do _
		w = abs.(randn(rng, 1000))
		x = hcat(randn(rng, 1000), ifelse.(w .< 1.1775, w, -w))
		(rhat(x), local_rhat(x))
	end
	(pr_rhat_below_1_01 = mean(first.(r) .< 1.01), median_rhat = median(first.(r)),
	 median_local_rhat = median(last.(r)), pr_local_above_1_01 = mean(last.(r) .> 1.01))
end

# ╔═╡ 0fa8be04-d30f-497a-a0c7-1dc068836dd1
md" ### Exercise 11.8: the Cauchy distribution."

# ╔═╡ 365bae00-913c-4d49-9bc8-a508ae82def5
md"""###### The Stan model of the CmdStan notebook (`stan_cauchy`), a prior without data:
```stan
parameters {
  real theta;
}
model {
  theta ~ cauchy(0, 1);
}
```"""

# ╔═╡ 2f5da36e-5a96-4ee7-a4db-02d54d14d26c
begin
	struct CauchyDirect end
	(m::CauchyDirect)(θ) = logpdf(Cauchy(0, 1), θ.theta)
	t_cauchy = as((theta = asℝ,))
end;

# ╔═╡ 99c77c50-9b23-47d2-87a4-b01610fdc346
md"""###### The reparameterized model (`stan_cauchy_tan`):
```stan
parameters {
  real<lower=0, upper=1> phi;
}
transformed parameters {
  real theta = tan(pi() * (phi - 0.5));
}
```
###### Without a `model` block the density of ``\phi`` is uniform on (0, 1): the log density is 0, and the log Jacobian of `as𝕀` (Stan's logit transform of `<lower=0, upper=1>`) is added by `TransformedLogDensity`. The transformed parameter `theta` is computed from the draws."""

# ╔═╡ 4b958f1e-27f1-4cfb-b646-50b234d6b822
begin
	struct CauchyTan end
	(m::CauchyTan)(θ) = zero(θ.phi)
	t_cauchy_tan = as((phi = as𝕀,))
end;

# ╔═╡ 3e8647c1-de80-48d6-a4a4-3a026b551d6b
begin
	# The number of trajectories that stopped at the maximum tree depth (10, as in Stan)
	treedepth_hits(r::DHMCResult) = count(ts -> ts.termination == DynamicHMC.REACHED_MAX_DEPTH,
		reduce(vcat, [c.tree_statistics for c in r.chains]))
	r_cauchy = dhmc_sample(CauchyDirect(), t_cauchy; rng = Xoshiro(118))
	r_tan = dhmc_sample(CauchyTan(), t_cauchy_tan; rng = Xoshiro(118))
	post_cauchy = posterior_df(r_cauchy)
	post_tan = posterior_df(r_tan)
	post_tan.theta = tan.(π .* (post_tan.phi .- 0.5))
	DataFrame(map([("direct", r_cauchy, post_cauchy), ("tan(π(φ - 0.5))", r_tan, post_tan)]) do (label, r, post)
		x = reshape(post.theta, :, length(r.chains))
		(model = label, rhat = rhat(x), ess_bulk = ess_bulk(x), ess_tail = ess_tail(x),
		 q05 = quantile(vec(x), 0.05), q95 = quantile(vec(x), 0.95), q99 = quantile(vec(x), 0.99),
		 treedepth_hits = treedepth_hits(r))
	end)
end

# ╔═╡ 2bcc173d-cdd7-4c0e-b5b1-0bba09a56334
md"
The exact 5%, 95% and 99% quantiles are ``\mp 6.31`` and 31.8. The direct DynamicHMC run underestimates the tails badly (5% and 95% quantiles about ``\mp 5``, 99% quantile 14.6, tail ESS under 500); the reparameterized model has twice the bulk and three times the tail ESS and quantiles much closer to the exact ones (-5.7, 6.8, 27.8), within what 4000 draws of a Cauchy give. In this run DynamicHMC's NUTS never reached the maximum tree depth of 10 (Stan, in the comparison at the end, did 5 times in one chain); the tails are explored slowly all the same.
"

# ╔═╡ ffe413da-02f1-416a-b960-ebe3809587c2
let
	f = Figure(; size = (1000, 330))
	for (j, (label, r, post)) in enumerate([("direct", r_cauchy, post_cauchy), ("tan(π(φ - 0.5))", r_tan, post_tan)])
		ax = Axis(f[1, j]; title = label, xlabel = "Iteration", ylabel = j == 1 ? "θ" : "")
		x = reshape(post.theta, :, length(r.chains))
		for c in 1:size(x, 2)
			lines!(ax, x[:, c]; linewidth = 0.5)
		end
	end
	f
end

# ╔═╡ 57635b82-9bdb-40b8-89e1-3f420804acc9
md"
(c) HMC uses a single step size and trajectory length adapted to the bulk. In the long tails of the Cauchy the posterior scale grows with ``|\theta|``, so trajectories of fixed length explore the tails slowly (and NUTS can hit the maximum tree depth there). The transformed parameter ``\phi`` is uniform on (0, 1), and on Stan's unconstrained scale, ``\text{logit}(\phi)``, it has a logistic distribution: light tails and a single scale, which HMC samples easily. The draws of ``\theta = \tan(\pi(\phi - 0.5))`` are then exact transformations of well-mixing draws.
"

# ╔═╡ cca0980c-0fd7-4d63-a073-47c0d2c3cf57
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, and the DynamicHMC posteriors side by side (`z`: difference of the means in Stan posterior sds), 4 chains of 1000 draws on both sides. `expdecay` is compared for each of the three simulated datasets. The Cauchy distribution has no mean or sd, so for `cauchy` and `cauchy_tan` the means of ``\theta`` cannot be compared; they are compared on the probability scale, ``u = F(\theta) = \arctan(\theta)/\pi + 1/2`` (uniform on (0, 1), the CDF of the Cauchy), which for `cauchy_tan` is ``\phi`` itself. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ a2fc8601-6499-4e1a-9abf-0a4af13772e8
stan_expdecay = "
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real a;
  real b;
  real<lower=0> c;
  real<lower=0> sigma;
}
model {
  a ~ normal(0, 10);
  b ~ normal(0, 10);
  c ~ normal(0, 10);
  sigma ~ normal(0, 5);
  y ~ normal(a + b * exp(-c * x), sigma);
}
";

# ╔═╡ c565026e-e3f3-436f-8436-d162860fae87
stan_cauchy = "
parameters {
  real theta;
}
model {
  theta ~ cauchy(0, 1);
}
";

# ╔═╡ b926c786-58b1-4209-8c0c-02442a350763
stan_cauchy_tan = "
parameters {
  real<lower=0, upper=1> phi;
}
transformed parameters {
  real theta = tan(pi() * (phi - 0.5));
}
";

# ╔═╡ e2b24131-854c-4187-8718-eaeafb9c1582
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ f4f8083e-ccc7-4515-b7dc-fd54be2a9e4e
if compare_stan
	using CmdStan
end

# ╔═╡ 8c01a9aa-b0d2-4b17-943a-955f88f3c049
if compare_stan
	res_exp = map(zip(["expdecay_easy", "expdecay_small_b", "expdecay_large_c"], exp_fits)) do (name, f)
		compare_with_stan(name, stan_expdecay, f.data, f.post; seed = 112)
	end
	vcat([r.comparison for r in res_exp]...)
end

# ╔═╡ bb671e16-d14d-4bde-9db9-dcbc21804a7b
# Helper, candidate for the support package: compare a function `g` of the draws
# of both posteriors (here the Cauchy CDF), when the parameter itself has no mean.
function compare_transformed(res, post, g; name = "u", from = "theta")
	p1 = DataFrame(name => g.(post[!, from]))
	p2 = DataFrame(name => g.(posterior_df(res.fit)[!, from]))
	merge(res, (comparison = insertcols!(compare_posteriors(p1, p2), 1, :model => res.timing.model),))
end;

# ╔═╡ fe1e0a1c-9f79-48e0-9f32-a27d048cd68b
if compare_stan
	res_cauchy = compare_transformed(
		compare_with_stan("cauchy", stan_cauchy, nothing, post_cauchy; seed = 118),
		post_cauchy, θ -> cdf(Cauchy(), θ))
	res_tan = compare_with_stan("cauchy_tan", stan_cauchy_tan, nothing, post_tan; seed = 118, params = [:phi])
	vcat(res_cauchy.comparison, res_tan.comparison)
end

# ╔═╡ c319e160-5d7c-4123-9d13-88003cbf05d0
if compare_stan
	stan_comparison = vcat([r.comparison for r in res_exp]..., res_cauchy.comparison, res_tan.comparison; cols = :union)
end

# ╔═╡ 0d896384-8d34-4bd0-b08a-7721d5a0e9e0
md"
###### The elapsed times in seconds: `dhmc_s` for the DynamicHMC run (4 chains one after another, the first run of a model includes Julia's compilation), `stan_s` for the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`), and `stan_compile_s` for compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"

# ╔═╡ 458f04eb-e773-4934-a65a-7ad7d558ba4f
if compare_stan
	stan_timing = DataFrame([[r.timing for r in res_exp]..., res_cauchy.timing, res_tan.timing])
end

# ╔═╡ Cell order:
# ╠═a2f2e87f-a1e0-4b9d-8213-94e43eab94dd
# ╠═fdbe41d6-d689-404a-89ca-885e8d55f9dc
# ╠═90d6a1b0-cced-4298-b1bc-302874468a2f
# ╟─1430b0e4-5ee4-4f40-a806-dfa6d49d971b
# ╟─23cf51e8-9d4d-4fce-9178-5cf14a8e3d8c
# ╠═2e3055f1-e908-4991-a961-812618bf3c17
# ╟─a66659b6-c86b-4030-9220-4c8f21a45885
# ╟─8e46a209-3260-473e-9942-b90020332cae
# ╟─d66c7931-b4ee-41a3-b83e-a808d8653297
# ╠═a1002294-af4a-48a9-8223-11a0679591ab
# ╟─ad8a3a48-417a-4a2c-acfd-b7eb5221a3a9
# ╠═4d0e6769-8ccf-482b-bbd7-7e225f3ed9bc
# ╟─2e042a17-9311-4ac7-b55e-9fcf3f0158c2
# ╟─d9c922c5-9b11-45d4-b116-c7afff19f9af
# ╠═11f703d1-9cad-49da-8597-9857b9ed99a0
# ╠═f7c82639-15c2-4c5f-b3d1-80671cdf3304
# ╠═7661e715-c7d8-4e58-b1ad-60a48e46a6b5
# ╟─b6608894-4272-4533-a671-ab08f11ebb26
# ╟─12199d20-51e6-4b03-97ed-16adfb7eb30e
# ╟─7ed150f8-16e5-498b-a35a-69f41630d9d3
# ╠═9c0716d7-09b8-4284-95f6-538e5c3ccdad
# ╠═168838a4-a9fa-44f0-b7e6-5a8bada4e3a1
# ╟─df192847-b97d-4034-99b3-36d070af2eb9
# ╠═4626f363-d4d9-45ab-97bd-c98db73182bc
# ╠═f247b416-79e1-4394-81ab-3ec4421a7ed4
# ╟─0fa8be04-d30f-497a-a0c7-1dc068836dd1
# ╟─365bae00-913c-4d49-9bc8-a508ae82def5
# ╠═2f5da36e-5a96-4ee7-a4db-02d54d14d26c
# ╟─99c77c50-9b23-47d2-87a4-b01610fdc346
# ╠═4b958f1e-27f1-4cfb-b646-50b234d6b822
# ╠═3e8647c1-de80-48d6-a4a4-3a026b551d6b
# ╟─2bcc173d-cdd7-4c0e-b5b1-0bba09a56334
# ╠═ffe413da-02f1-416a-b960-ebe3809587c2
# ╟─57635b82-9bdb-40b8-89e1-3f420804acc9
# ╟─cca0980c-0fd7-4d63-a073-47c0d2c3cf57
# ╠═a2fc8601-6499-4e1a-9abf-0a4af13772e8
# ╠═c565026e-e3f3-436f-8436-d162860fae87
# ╠═b926c786-58b1-4209-8c0c-02442a350763
# ╠═e2b24131-854c-4187-8718-eaeafb9c1582
# ╠═f4f8083e-ccc7-4515-b7dc-fd54be2a9e4e
# ╠═8c01a9aa-b0d2-4b17-943a-955f88f3c049
# ╠═bb671e16-d14d-4bde-9db9-dcbc21804a7b
# ╠═fe1e0a1c-9f79-48e0-9f32-a27d048cd68b
# ╠═c319e160-5d7c-4123-9d13-88003cbf05d0
# ╟─0d896384-8d34-4bd0-b08a-7721d5a0e9e0
# ╠═458f04eb-e773-4934-a65a-7ad7d558ba4f
