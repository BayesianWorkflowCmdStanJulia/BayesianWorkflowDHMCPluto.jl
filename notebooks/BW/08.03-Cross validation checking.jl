### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 5b00b6bd-b00f-40d8-aeb9-958812090985
using Pkg

# ╔═╡ 31af805c-651b-4e86-b78f-3b0db1146322
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ d877e4ee-2f99-49ff-8790-4c21e2ed0f46
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ d3eb00a7-602b-47e3-b17e-241ebed0c6d0
md" ## Chapter 8.3 - Visualizing and checking fitted models: cross validation checking."

# ╔═╡ a8573322-9ba5-4576-a73d-6faa4da01759
md" ##### Set page layout for notebook."

# ╔═╡ 09401509-e9c5-4511-9722-b4e89bf667c6
notebook_layout()

# ╔═╡ b40c3036-6472-460e-b588-d629eb3aa7f2
md"""
Section 8.3 of the book: posterior PIT compared with leave-one-out PIT for a flexible hierarchical model (Figure 8.9). The book uses the Nabiximols data of Chapter 18; here data of the same shape are simulated: 1-4 counts out of 28 days for each of 128 people.

The Stan program of the CmdStan notebook is shown as Stan code, followed by its DynamicHMC.jl translation. The Stan program itself runs in the comparison section at the end of the notebook (set `BWP_STAN=true`).
"""

# ╔═╡ d4bd872c-af36-491e-bb3f-c0843f7c23f0
begin
	rng = Xoshiro(2026)
	n_people = 128
	n_obs = rand(rng, 1:4, n_people)
	person = reduce(vcat, [fill(i, n_obs[i]) for i in 1:n_people])
	a_true = 1.5 .* randn(rng, n_people)
	m_true = logistic.(0.5 .+ a_true[person])
	y_days = [rand(rng, Binomial(28, rand(rng, Beta(m * 3, (1 - m) * 3)))) for m in m_true]
	(observations = length(y_days), people = n_people, zeros = count(==(0), y_days), all_28 = count(==(28), y_days))
end

# ╔═╡ 654f30b7-e0b5-439b-8913-1a3c3ce49064
md"
Two models with a varying intercept for each person: a binomial model, which ignores the overdispersion within a person, and a beta-binomial model, which is the model used to simulate the data.
"

# ╔═╡ 16a62dd6-19ca-4118-aade-ffdcc4aeaea8
md"""
In the DynamicHMC translation one struct serves both models, as the `beta_binomial` flag does in Stan; the beta-binomial model gets the extra parameter `phi` in its transformation. The binomial likelihood is `binomial_logit_lpmf` on the linear predictor, and ``1 - m`` is computed as `logistic(-eta)`, which does not round to 0. `BetaBinomial(...; check_args = false)` lets a warmup step with an underflowing shape be rejected instead of throwing an error. With 131 parameters the gradient uses ReverseDiff with a compiled tape (`ad = :ReverseDiff`); the `if` on `beta_binomial` depends on the data only. `m`, `y_rep` and `log_lik` are computed from the draws below.

```stan
data {
  int<lower=0> N, J;
  array[N] int<lower=1, upper=J> person;
  array[N] int<lower=0> y;
  int<lower=1> trials;
  int<lower=0, upper=1> beta_binomial;
}
parameters {
  real mu;
  real<lower=0> sigma_a;
  vector[J] z;
  array[beta_binomial] real<lower=0> phi;
}
transformed parameters {
  vector[N] m = inv_logit(mu + sigma_a * z[person]);
}
model {
  mu ~ normal(0, 2);
  sigma_a ~ normal(0, 2);
  z ~ std_normal();
  phi ~ exponential(0.1);
  if (beta_binomial)
    y ~ beta_binomial(trials, m * phi[1], (1 - m) * phi[1]);
  else
    y ~ binomial(trials, m);
}
generated quantities {
  array[N] int y_rep;
  vector[N] log_lik;
  for (i in 1:N) {
    if (beta_binomial) {
      y_rep[i] = beta_binomial_rng(trials, m[i] * phi[1], (1 - m[i]) * phi[1]);
      log_lik[i] = beta_binomial_lpmf(y[i] | trials, m[i] * phi[1], (1 - m[i]) * phi[1]);
    } else {
      y_rep[i] = binomial_rng(trials, m[i]);
      log_lik[i] = binomial_lpmf(y[i] | trials, m[i]);
    }
  }
}
```
"""

# ╔═╡ 3cb50038-e991-4f86-b12f-46e0d9c27153
begin
	struct Days
		person::Vector{Int}
		y::Vector{Int}
		trials::Int
		beta_binomial::Bool
	end
	function loglik_terms(m::Days, θ)
		(; mu, sigma_a, z) = θ
		map(eachindex(m.y)) do i
			eta = mu + sigma_a * z[m.person[i]]
			m.beta_binomial ?
				logpdf(BetaBinomial(m.trials, logistic(eta) * θ.phi, logistic(-eta) * θ.phi; check_args = false), m.y[i]) :
				binomial_logit_lpmf(m.y[i], m.trials, eta)
		end
	end
	function (m::Days)(θ)
		lp = logpdf(Normal(0, 2), θ.mu) + logpdf(Normal(0, 2), θ.sigma_a) + sum(x -> logpdf(Normal(0, 1), x), θ.z)
		if m.beta_binomial
			lp += logpdf(Exponential(10), θ.phi)          # Stan's exponential(0.1): rate 0.1
		end
		lp + sum(loglik_terms(m, θ))
	end
	t_days(beta_binomial) = beta_binomial ?
		as((mu = asℝ, sigma_a = asℝ₊, z = as(Vector, n_people), phi = asℝ₊)) :
		as((mu = asℝ, sigma_a = asℝ₊, z = as(Vector, n_people)))
end;

# ╔═╡ 06c75e08-7e1a-4a0c-97a0-8eb4134943db
md"
For counts, the PIT is randomized: ``\Pr(y^{\rm rep} < y) + u \Pr(y^{\rm rep} = y)`` with ``u`` uniform, so that it is uniform for a calibrated model. For the posterior PIT every draw has weight ``1/S``; for LOO-PIT the draws get the Pareto-smoothed importance weights of `psis_weights`.
"

# ╔═╡ 0d81a8bc-50b9-49b7-9bd6-bce8c895fca7
function randomized_pit(yrep, y, w, u)
	[sum(view(w, :, i) .* (view(yrep, :, i) .< y[i])) + u[i] * sum(view(w, :, i) .* (view(yrep, :, i) .== y[i]))
		for i in eachindex(y)]
end;

# ╔═╡ e4268014-fc54-4991-a21f-7e1c77f32949
begin
	u_pit = rand(Xoshiro(5), length(y_days))
	warmup_09 = default_warmup_stages(; stepsize_adaptation = DualAveraging(δ = 0.9))
	checks = map([(0, "binomial"), (1, "beta-binomial")]) do (bb, label)
		model = Days(person, y_days, 28, bb == 1)
		r = dhmc_sample(model, t_days(bb == 1); rng = Xoshiro(1 + bb), warmup_stages = warmup_09, ad = :ReverseDiff)
		post = posterior_df(r)
		# generated quantities: y_rep and log_lik
		rng_rep = Xoshiro(21 + bb)
		yrep = [begin
				eta = post.mu[d] + post.sigma_a[d] * post[d, "z.$(person[i])"]
				bb == 1 ? rand(rng_rep, BetaBinomial(28, logistic(eta) * post.phi[d], logistic(-eta) * post.phi[d])) :
					rand(rng_rep, Binomial(28, logistic(eta)))
			end for d in 1:nrow(post), i in eachindex(y_days)]
		ll = pointwise_loglik(θ -> loglik_terms(model, θ), r)
		w_loo, ks = psis_weights(ll)
		(label = label, post = post, pit = randomized_pit(yrep, y_days, fill(1 / size(ll, 1), size(ll)), u_pit),
		 loo_pit = randomized_pit(yrep, y_days, w_loo, u_pit), elpd_loo = psisloo(ll)[1], pareto_k = pk_qualify(ks))
	end
	DataFrame([(model = c.label, elpd_loo = c.elpd_loo, pareto_k = c.pareto_k) for c in checks])
end

# ╔═╡ e53f784c-6114-4f8b-9a6f-20bb669f998c
md"
###### Bulk ESS and R̂ of the population parameters. In the binomial model the overall level `mu` is only weakly identified apart from the mean of the 128 person effects `z` (the data inform ``\mu + \sigma_a z_j``), so its draws are strongly autocorrelated: an effective sample size of about 100 for 4000 draws, in Stan's fit as well (bulk ESS 160-180 for seeds 1-3). That limits the agreement with Stan in the comparison at the end.
"

# ╔═╡ bde3a507-0bba-438d-a611-857ca4a0d02a
vcat([insertcols!(dhmc_summary(select(c.post, intersect(["mu", "sigma_a", "phi"], names(c.post)))), 1, :model => c.label)
	for c in checks]...)

# ╔═╡ 951816e4-1cee-44a9-8d4a-07fcef27645c
function pit_ecdf!(ax, pit; difference = false, prob = 0.95)
	z, lo, hi = pit_ecdf_band(length(pit); prob)
	F = [mean(pit .<= zi) for zi in z]
	off = difference ? z : zero(z)
	band!(ax, z, lo .- off, hi .- off; color = (:grey, 0.3))
	difference ? hlines!(ax, [0]; color = :black, linestyle = :dash) :
		lines!(ax, [0, 1], [0, 1]; color = :black, linestyle = :dash)
	lines!(ax, z, F .- off; color = all(lo .<= F .<= hi) ? :blue : :red, linewidth = 2)
	all(lo .<= F .<= hi)
end;

# ╔═╡ 1cbb2c94-2282-40ab-972f-e830298629aa
let
	f = Figure(; size = (1000, 750))
	for (i, c) in enumerate(checks), (j, (pit, label)) in enumerate([(c.pit, "posterior PIT"), (c.loo_pit, "LOO-PIT")])
		ax = Axis(f[i, j]; title = "$(c.label) model: $label", xlabel = label, ylabel = "ECDF difference")
		pit_ecdf!(ax, pit; difference = true)
	end
	f
end

# ╔═╡ 5d453ebd-963e-4c19-9c0c-0d4d16ca4d0c
md"
For the beta-binomial model, the posterior PIT values pile up around 0.5 (the ECDF difference goes below zero before 0.5 and above after it, an S shape): with a parameter per person and only 1-4 counts each, the fit is pulled toward each observation. LOO-PIT removes this artifact. For the binomial model, which is too narrow, LOO-PIT shows the opposite problem, too many PIT values near 0 and 1, more clearly than the posterior PIT, where the double use of the data partly hides it. The Pareto k values tell how far the importance-sampling approximation can be trusted; with a parameter per person some k values are high (many for the binomial model, whose misfit makes single observations influential), and exact leave-one-out refits for those observations would be the next step.
"

# ╔═╡ c6bda19f-d2e7-4189-a633-847836e1d50e
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, and the posteriors of the DynamicHMC translations side by side (`z` is the difference of the means in Stan posterior sds). Set `BWP_STAN=true` (and have a CmdStan installation) to run them."

# ╔═╡ 8f163e6f-f6ec-4ea8-98a3-379931050de8
stan_days = "
data {
  int<lower=0> N, J;
  array[N] int<lower=1, upper=J> person;
  array[N] int<lower=0> y;
  int<lower=1> trials;
  int<lower=0, upper=1> beta_binomial;
}
parameters {
  real mu;
  real<lower=0> sigma_a;
  vector[J] z;
  array[beta_binomial] real<lower=0> phi;
}
transformed parameters {
  vector[N] m = inv_logit(mu + sigma_a * z[person]);
}
model {
  mu ~ normal(0, 2);
  sigma_a ~ normal(0, 2);
  z ~ std_normal();
  phi ~ exponential(0.1);
  if (beta_binomial)
    y ~ beta_binomial(trials, m * phi[1], (1 - m) * phi[1]);
  else
    y ~ binomial(trials, m);
}
generated quantities {
  array[N] int y_rep;
  vector[N] log_lik;
  for (i in 1:N) {
    if (beta_binomial) {
      y_rep[i] = beta_binomial_rng(trials, m[i] * phi[1], (1 - m[i]) * phi[1]);
      log_lik[i] = beta_binomial_lpmf(y[i] | trials, m[i] * phi[1], (1 - m[i]) * phi[1]);
    } else {
      y_rep[i] = binomial_rng(trials, m[i]);
      log_lik[i] = binomial_lpmf(y[i] | trials, m[i]);
    }
  }
}
";

# ╔═╡ daef4272-6b00-4be3-904b-3d709b2da3f1
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ ce0afb5b-ffc7-4803-81a6-303eaaa06bab
if compare_stan
	using CmdStan
end

# ╔═╡ 78af0213-7b46-42f4-a4b4-ea095dada931
md"
###### Stan's `phi` is an array of length 1 (`phi.1`); it is renamed to compare with the DynamicHMC `phi`.
"

# ╔═╡ 5605e10e-9ad0-4bd5-b2ec-dfcb2cd85f56
if compare_stan
	res_days = map([(0, "days_binomial"), (1, "days_beta_binomial")]) do (bb, name)
		data = (N = length(y_days), J = n_people, person, y = y_days, trials = 28, beta_binomial = bb)
		post = bb == 1 ? rename(checks[2].post, "phi" => "phi.1") : checks[1].post
		compare_with_stan(name, stan_days, data, post; method = Sample(; delta = 0.9), seed = 1)
	end
	stan_comparison = vcat([r.comparison for r in res_days]...; cols = :union)
end

# ╔═╡ e08588ec-6ac7-4c45-9a67-12944780b340
md"
###### The largest differences. For the binomial model `mu` differs by about 0.2 posterior sd, and the person effects `z` by about 0.1-0.2 sd in the opposite direction (``\mu + \sigma_a z_j`` is what the data fix). This is Monte Carlo error, not a difference between the models: `mu` has a bulk ESS of only about 70-130 in DynamicHMC (R̂ up to 1.09) and 160-180 in Stan, so the Monte Carlo standard error of its mean is about 0.1 posterior sd in each fit. Over DynamicHMC seeds 1-3 the posterior mean of `mu` was 0.44, 0.49 and 0.47, over Stan seeds 1-3 0.48, 0.46 and 0.48. Reaching |z| < 0.1 here would need many times more draws in both fits; the beta-binomial model agrees within 0.07 sd.
"

# ╔═╡ 58fce051-1c75-44a4-b129-4b0dfb1fb30d
if compare_stan
	sort(stan_comparison, :z, by = abs, rev = true)[1:10, :]
end

# ╔═╡ 36299f2a-7392-4873-ab5d-609bea3d9b4a
md"
###### Elapsed times in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, the number to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"

# ╔═╡ 7cbba9e9-2613-485b-9049-094cf0afdc93
if compare_stan
	stan_timing = DataFrame([r.timing for r in res_days])
end

# ╔═╡ Cell order:
# ╠═5b00b6bd-b00f-40d8-aeb9-958812090985
# ╠═31af805c-651b-4e86-b78f-3b0db1146322
# ╠═d877e4ee-2f99-49ff-8790-4c21e2ed0f46
# ╟─d3eb00a7-602b-47e3-b17e-241ebed0c6d0
# ╟─a8573322-9ba5-4576-a73d-6faa4da01759
# ╠═09401509-e9c5-4511-9722-b4e89bf667c6
# ╟─b40c3036-6472-460e-b588-d629eb3aa7f2
# ╠═d4bd872c-af36-491e-bb3f-c0843f7c23f0
# ╟─654f30b7-e0b5-439b-8913-1a3c3ce49064
# ╟─16a62dd6-19ca-4118-aade-ffdcc4aeaea8
# ╠═3cb50038-e991-4f86-b12f-46e0d9c27153
# ╟─06c75e08-7e1a-4a0c-97a0-8eb4134943db
# ╠═0d81a8bc-50b9-49b7-9bd6-bce8c895fca7
# ╠═e4268014-fc54-4991-a21f-7e1c77f32949
# ╟─e53f784c-6114-4f8b-9a6f-20bb669f998c
# ╠═bde3a507-0bba-438d-a611-857ca4a0d02a
# ╠═951816e4-1cee-44a9-8d4a-07fcef27645c
# ╠═1cbb2c94-2282-40ab-972f-e830298629aa
# ╟─5d453ebd-963e-4c19-9c0c-0d4d16ca4d0c
# ╟─c6bda19f-d2e7-4189-a633-847836e1d50e
# ╠═8f163e6f-f6ec-4ea8-98a3-379931050de8
# ╠═daef4272-6b00-4be3-904b-3d709b2da3f1
# ╠═ce0afb5b-ffc7-4803-81a6-303eaaa06bab
# ╟─78af0213-7b46-42f4-a4b4-ea095dada931
# ╠═5605e10e-9ad0-4bd5-b2ec-dfcb2cd85f56
# ╟─e08588ec-6ac7-4c45-9a67-12944780b340
# ╠═58fce051-1c75-44a4-b129-4b0dfb1fb30d
# ╟─36299f2a-7392-4873-ab5d-609bea3d9b4a
# ╠═7cbba9e9-2613-485b-9049-094cf0afdc93
