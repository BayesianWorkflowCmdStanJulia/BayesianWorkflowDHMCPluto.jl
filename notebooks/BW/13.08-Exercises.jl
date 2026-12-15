### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 331ccff0-6407-517e-9054-b5850bc9dcb8
using Pkg

# ╔═╡ f75bb57f-185d-5969-b176-cdc7b72788e5
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ a20de0b7-775d-5c78-864b-39cf1a4350ce
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 07d1b103-be9c-5069-8660-e53b8aab552e
md" ## Chapter 13.7 - Approximate algorithms: exercises 13.1, 13.2 and 13.4."

# ╔═╡ dd6d7e82-388f-5940-8059-e277c4f7fd83
md" ##### Set page layout for notebook."

# ╔═╡ d2d0c60a-8022-5fe9-bf80-56c0e5571d94
notebook_layout()

# ╔═╡ 5426f6fd-4d3c-520b-bf97-84cfbff443f2
md"""
Exercises of Section 13.7: integrating out the local parameters of a hierarchical model exactly and with the Laplace approximation (13.1), a varying-intercept model for the CD4 data (13.2), and a Laplace approximation improved by Pareto-smoothed importance sampling (13.4). Exercise 13.3 and the variational inference exercises 13.5 to 13.7 are in the next notebook.

The CmdStan notebook fits the models with Stan, and uses Stan's optimizer and Laplace method for the maximum likelihood estimates of exercise 13.2(a) and the normal approximation of exercise 13.4. Here the models are DynamicHMC.jl translations; the optimizer and the normal approximation are `dhmc_quap` (Optim.jl's L-BFGS and the inverse negative Hessian at the mode). The Stan programs are shown as Stan code, each followed by its DynamicHMC.jl translation; they run in the comparison section at the end (set `BWP_STAN=true`).
"""

# ╔═╡ 42e9fbed-09db-5d3c-97b1-40db99d2b5b6
# Helpers, candidates for the support package (copied from notebooks 04 and 05.01)
begin
	"""
	    divergences(r::DHMCResult)

	The number of divergent transitions of all chains.
	"""
	divergences(r::DHMCResult) = count(ts -> DynamicHMC.is_divergent(ts.termination),
		reduce(vcat, [c.tree_statistics for c in r.chains]))

	# Mean, sd and 5%, 50%, 95% quantiles of the draws of the parameters `pars` (`:b`
	# selects `b.1`, `b.2`, …), the columns of CmdStan's summary that the CmdStan
	# notebooks show with `fit_summary`.
	function post_summary(post::DataFrame, pars)
		cols = filter(n -> any(p -> n == string(p) || startswith(n, string(p) * "."), pars), names(post))
		DataFrame(:name => cols,
			:Mean => [mean(post[!, c]) for c in cols], :StdDev => [std(post[!, c]) for c in cols],
			Symbol("5%") => [quantile(post[!, c], 0.05) for c in cols],
			Symbol("50%") => [quantile(post[!, c], 0.5) for c in cols],
			Symbol("95%") => [quantile(post[!, c], 0.95) for c in cols])
	end
end;

# ╔═╡ 2f85790d-4474-5e6e-a227-df8707d089db
md" ### Exercise 13.1: one observation per group."

# ╔═╡ eeb40590-f8ed-5e95-b1a5-2552693d6133
md"
(a) Non-centered: ``\eta_i \sim \text{normal}(0, 1)``, ``\theta_i = \tau \eta_i``. It removes the funnel between ``\tau`` and ``\theta`` when the data are weak relative to the prior (one observation per group, large ``\sigma``), but creates a similar problem when the likelihood is informative for each ``\theta_i``. Fit both (or compare divergences, ESS and E-BFMI with a short run) and check the ratio of the data sd to ``\tau``.

(b) (i) Within observed groups: for each draw ``s``, ``y^{\text{rep}}_i \sim p(y|\theta^s_i)``. (ii) For new groups: draw ``\tilde\theta^s \sim \text{normal}(0, \tau^s)`` and then ``\tilde{y}^s \sim p(y|\tilde\theta^s)``.

(c) With ``y_i|\theta_i \sim \text{normal}(\theta_i, \sigma)``: ``y_i | \tau \sim \text{normal}(0, \sqrt{\sigma^2 + \tau^2})`` independently, and ``\theta_i | \tau, y \sim \text{normal}\left(\frac{\tau^2}{\tau^2 + \sigma^2} y_i, \sqrt{\frac{\tau^2\sigma^2}{\tau^2 + \sigma^2}}\right)``.

(d) Compute ``p(\tau|y) \propto p(\tau) \prod_i p(y_i|\tau)`` on a grid (or sample this one-dimensional density), draw ``\tau^s``, then ``\theta^s`` from the conditional normal. The draws are independent and exact (up to the grid), with no convergence or funnel problems and no tuning. A check with simulated data, ``n = 50``, ``\sigma = 1``, ``\tau = 0.5``, prior ``\tau \sim \text{normal}^+(0, 1)``:
"

# ╔═╡ 9ebd068d-9f0f-5789-9029-193f9e708407
begin
	rng1 = Xoshiro(131)
	n1, σ1, τ1 = 50, 1.0, 0.5
	θ1_true = τ1 .* randn(rng1, n1)
	y1 = θ1_true .+ σ1 .* randn(rng1, n1)
	τg = range(1e-4, 3; length = 3000)
	lpτ = [logpdf(truncated(Normal(0, 1); lower = 0), τ) + sum(logpdf.(Normal(0, sqrt(σ1^2 + τ^2)), y1)) for τ in τg]
	pτ = exp.(lpτ .- maximum(lpτ)); pτ ./= sum(pτ)
	τ_draws = τg[rand(rng1, Distributions.Categorical(pτ), 4000)]
	θ1_draws = [rand(rng1, Normal(τ^2 / (τ^2 + σ1^2) * y1[1], sqrt(τ^2 * σ1^2 / (τ^2 + σ1^2)))) for τ in τ_draws]
end;

# ╔═╡ 4d5a1df7-6d8f-5bda-8340-cac4044a29ae
md"""###### The Stan program of the CmdStan notebook (`stan_onegroup_nc`):
```stan
data {
  int<lower=0> n;
  vector[n] y;
  real<lower=0> sigma;
}
parameters {
  real<lower=0> tau;
  vector[n] eta;
}
transformed parameters {
  vector[n] theta = tau * eta;
}
model {
  tau ~ normal(0, 1);
  eta ~ std_normal();
  y ~ normal(theta, sigma);
}
```
###### The DynamicHMC translation: `theta = tau * eta` is computed in the log density, and again from the draws."""

# ╔═╡ 523856f1-ee7a-5ca1-85e3-228a647c6fe5
begin
	struct OneGroupNC
		y::Vector{Float64}
		sigma::Float64
	end
	(m::OneGroupNC)(θ) = logpdf(Normal(0, 1), θ.tau) + sum(logpdf.(Normal(), θ.eta)) +
		sum(logpdf.(Normal.(θ.tau .* θ.eta, m.sigma), m.y))
	t_onegroup_nc = as((tau = asℝ₊, eta = as(Vector, n1)))
end;

# ╔═╡ 3e471647-b2d0-5bc0-9f5a-60ce7e24174a
md"""###### The Stan program of the CmdStan notebook (`stan_onegroup_c`):
```stan
data {
  int<lower=0> n;
  vector[n] y;
  real<lower=0> sigma;
}
parameters {
  real<lower=0> tau;
  vector[n] theta;
}
model {
  tau ~ normal(0, 1);
  theta ~ normal(0, tau);
  y ~ normal(theta, sigma);
}
```
###### The DynamicHMC translation of the centered version:"""

# ╔═╡ dbc937f8-4688-50f1-a829-42a1a17fc17e
begin
	struct OneGroupC
		y::Vector{Float64}
		sigma::Float64
	end
	(m::OneGroupC)(θ) = logpdf(Normal(0, 1), θ.tau) + sum(logpdf.(Normal(0, θ.tau), θ.theta)) +
		sum(logpdf.(Normal.(θ.theta, m.sigma), m.y))
	t_onegroup_c = as((tau = asℝ₊, theta = as(Vector, n1)))
end;

# ╔═╡ 84501c53-916d-5f14-bb82-bf5e33ca461e
begin
	d1 = (n = n1, y = y1, sigma = σ1)
	r1_nc = dhmc_sample(OneGroupNC(y1, σ1), t_onegroup_nc; rng = Xoshiro(11))
	r1_c = dhmc_sample(OneGroupC(y1, σ1), t_onegroup_c; rng = Xoshiro(11))
	post1_nc = posterior_df(r1_nc)
	for i in 1:n1
		post1_nc[!, "theta.$i"] = post1_nc.tau .* post1_nc[!, "eta.$i"]
	end
	post1_c = posterior_df(r1_c)
	DataFrame(method = ["grid + conditional normal (exact)", "HMC non-centered", "HMC centered"],
		mean_tau = [mean(τ_draws), mean(post1_nc.tau), mean(post1_c.tau)],
		q90_tau = [quantile(τ_draws, 0.9), quantile(post1_nc.tau, 0.9), quantile(post1_c.tau, 0.9)],
		mean_theta1 = [mean(θ1_draws), mean(post1_nc[:, "theta.1"]), mean(post1_c[:, "theta.1"])],
		ess_bulk_tau = [missing, ess_bulk(draws_matrix(r1_nc, "tau")), ess_bulk(draws_matrix(r1_c, "tau"))],
		divergent = [missing, divergences(r1_nc), divergences(r1_c)])
end

# ╔═╡ 587451d1-cede-5595-a9ea-ca174adf6c9a
md"
With one weak observation per group (``\sigma = 1`` against ``\tau \approx 0.3``) the non-centered version samples well and matches the exact draws. The centered one has a funnel: DynamicHMC reports no divergent transitions here, but the bulk ESS of ``\tau`` is only about 30 and its mean is too high (0.39 against 0.34), as the chains do not get into the neck of the funnel.
"

# ╔═╡ 480cea7c-d497-507b-9bc8-412556680acf
md"
(e) With a non-normal data model, here ``y_i \sim \text{Poisson}(e^{\theta_i})``, the conditional posteriors are independent, and the Laplace approximation of each is ``\text{normal}(\hat\theta_i, \sqrt{v_i})``, where ``\hat\theta_i`` maximizes ``g_i(\theta) = \log p(y_i|\theta) - \theta^2 / (2\tau^2)`` (here: solves ``y_i - e^{\theta} - \theta / \tau^2 = 0``) and ``v_i = -1 / g_i''(\hat\theta_i) = 1 / (e^{\hat\theta_i} + 1/\tau^2)``. In general the mean is the mode of ``p(\theta|y, \tau)`` and the covariance is the inverse of the negative Hessian of ``\log p(y|\theta) + \log p(\theta|\tau)`` there; it is diagonal here because each ``\theta_i`` has its own observation.

(f) ``p(y_i|\tau) = \int p(y_i|\theta) p(\theta|\tau) d\theta \approx p(y_i|\hat\theta_i) \, \text{normal}(\hat\theta_i|0, \tau) \sqrt{2\pi v_i}``, and ``p(y|\tau)`` is the product over ``i``. Compared with the integral computed on a fine grid:
"

# ╔═╡ 6c5d4736-6454-5e2d-8fc0-c02b8f9cac8f
begin
	rng2 = Xoshiro(132)
	θ2_true = 0.5 .+ 0.7 .* randn(rng2, n1)
	y2 = rand.(rng2, Poisson.(exp.(θ2_true)))
	function laplace_i(y, τ, off)
		θ = log(y + 0.5)
		for _ in 1:50
			g = y - exp(θ + off) - θ / τ^2
			h = -exp(θ + off) - 1 / τ^2
			θ -= g / h
		end
		v = 1 / (exp(θ + off) + 1 / τ^2)
		(mode = θ, var = v, logmarg = logpdf(Poisson(exp(θ + off)), y) + logpdf(Normal(0, τ), θ) + 0.5 * log(2π * v))
	end
	# the model has an intercept: theta_i = 0.5 + tau * eta_i, with the intercept fixed at its true value to keep this one-dimensional
	function logmarg_grid(y, τ, off)
		θs = range(-8, 8; length = 4001)
		lw = [logpdf(Poisson(exp(θ + off)), y) + logpdf(Normal(0, τ), θ) for θ in θs]
		m = maximum(lw); m + log(sum(exp.(lw .- m)) * step(θs))
	end
	τg2 = range(0.05, 2; length = 400)
	lm_lap = [sum(laplace_i(y, τ, 0.5).logmarg for y in y2) for τ in τg2]
	lm_grid = [sum(logmarg_grid(y, τ, 0.5) for y in y2) for τ in τg2]
	(max_abs_difference = maximum(abs.(lm_lap .- lm_grid)), tau_at_max_laplace = τg2[argmax(lm_lap)], tau_at_max_grid = τg2[argmax(lm_grid)])
end

# ╔═╡ 84f7dbb4-a76e-53dd-9640-857851196602
let
	f = Figure(; size = (700, 350))
	ax = Axis(f[1, 1]; xlabel = "τ", ylabel = "log p(y|τ)")
	lines!(ax, τg2, lm_grid; color = :black, linewidth = 3, label = "numerical integration")
	lines!(ax, τg2, lm_lap; color = :red, linestyle = :dash, linewidth = 2, label = "Laplace approximation")
	ylims!(ax, maximum(lm_grid) - 30, maximum(lm_grid) + 2); axislegend(ax; position = :rb)
	f
end

# ╔═╡ 76487c10-0525-53bd-b52a-c9d12ffa24e8
md"
The Laplace approximation of the marginal likelihood is close to the exact integral, and its maximum is at nearly the same ``\tau``. The error is largest for small counts, where the conditional posterior of ``\theta_i`` is skewed. This is the computation that INLA and TMB do for each value of the hyperparameters.
"

# ╔═╡ 1df74df2-9297-5cab-8494-39c50591f598
md" ### Exercise 13.2: CD4 percentages of children with HIV."

# ╔═╡ 6b4ea195-0012-5118-ac68-45d5c6ed586f
begin
	cd4_raw = CSV.read(bw_datadir("cd4", "cd4.csv"), DataFrame)
	cd4 = dropmissing(cd4_raw, [:CD4PCT, :visage, :baseage])
	cd4.time = cd4.visage .- cd4.baseage
	ids = unique(cd4.newpid)
	cd4.child = indexin(cd4.newpid, ids)
	age0 = [first(cd4.baseage[cd4.child .== j]) for j in eachindex(ids)]
	(observations = nrow(cd4), children = length(ids))
end

# ╔═╡ 2acbbe0b-5461-5fe6-b5f7-b8d8c8c38bb6
md"
The book has 1075 observations of 254 children; dropping the rows with a missing CD4 percentage or age leaves 1072 observations of 250 children here (four children have no measured CD4 percentage at all).

(a) R's `lmer` corresponds to `MixedModels.jl` in Julia, which is not a dependency of this project. Its estimates are close to the maximum likelihood estimates of the model with the varying intercepts integrated out, as in exercise 13.1: for child ``j`` with ``n_j`` observations, ``y_j \sim \text{MVN}(X_j \beta, \sigma_y^2 I + \sigma_a^2 \mathbf{1}\mathbf{1}^T)``. This Stan program has the closed-form log density of that multivariate normal; the CmdStan notebook maximizes it with Stan's L-BFGS, here `dhmc_quap` does it with Optim.jl's (no priors, so this is maximum likelihood; `lmer`'s default REML differs slightly for the variances):
"

# ╔═╡ 1c60bf83-f575-5dda-900f-fc31a120a571
md"""###### The Stan program of the CmdStan notebook (`stan_cd4_marginal`):
```stan
data {
  int<lower=0> N;
  int<lower=0> J;
  vector[N] y;
  vector[N] time;
  vector[J] age0;
  array[N] int<lower=1, upper=J> child;
}
parameters {
  real mu_a;
  real b1;
  real b2;
  real<lower=0> sigma_a;
  real<lower=0> sigma_y;
}
model {
  vector[J] sum_r = rep_vector(0, J);
  vector[J] sum_r2 = rep_vector(0, J);
  vector[J] n = rep_vector(0, J);
  for (i in 1:N) {
    real r = y[i] - mu_a - b1 * age0[child[i]] - b2 * time[i];
    sum_r[child[i]] += r;
    sum_r2[child[i]] += square(r);
    n[child[i]] += 1;
  }
  for (j in 1:J) {
    real s2 = square(sigma_y);
    real d = s2 + n[j] * square(sigma_a);
    target += -0.5 * ((n[j] - 1) * log(s2) + log(d))
              - 0.5 * (sum_r2[j] - square(sigma_a) / d * square(sum_r[j])) / s2;
  }
}
```
###### The DynamicHMC translation: the same sums per child, in a loop. Without priors, the mode that `dhmc_quap` finds (on the scale of the parameters, without the Jacobian) is the maximum likelihood estimate."""

# ╔═╡ c7ff433c-3279-5aab-b9e7-8470206c3ae2
begin
	struct CD4Marginal
		y::Vector{Float64}
		time::Vector{Float64}
		age0::Vector{Float64}
		child::Vector{Int}
		J::Int
	end
	function (m::CD4Marginal)(θ)
		(; mu_a, b1, b2, sigma_a, sigma_y) = θ
		T = typeof(mu_a + b1 + b2 + sigma_a + sigma_y)
		sum_r, sum_r2, n = zeros(T, m.J), zeros(T, m.J), zeros(m.J)
		for i in eachindex(m.y)
			j = m.child[i]
			r = m.y[i] - mu_a - b1 * m.age0[j] - b2 * m.time[i]
			sum_r[j] += r
			sum_r2[j] += r^2
			n[j] += 1
		end
		s2 = sigma_y^2
		sum(1:m.J) do j
			d = s2 + n[j] * sigma_a^2
			-0.5 * ((n[j] - 1) * log(s2) + log(d)) - 0.5 * (sum_r2[j] - sigma_a^2 / d * sum_r[j]^2) / s2
		end
	end
	t_cd4_marginal = as((mu_a = asℝ, b1 = asℝ, b2 = asℝ, sigma_a = asℝ₊, sigma_y = asℝ₊))
end;

# ╔═╡ 69a51cae-363e-54aa-846e-3dd14e4b3d5a
begin
	cd4_data = (N = nrow(cd4), J = length(ids), y = Float64.(cd4.CD4PCT), time = cd4.time, age0 = age0, child = Int.(cd4.child))
	m_cd4_marginal = CD4Marginal(cd4_data.y, cd4_data.time, cd4_data.age0, cd4_data.child, cd4_data.J)
	q_ml = dhmc_quap(m_cd4_marginal, t_cd4_marginal; init = (mu_a = 25.0, b1 = 0.0, b2 = 0.0, sigma_a = 10.0, sigma_y = 10.0))
	ml = DataFrame(permutedims(q_ml.mode), q_ml.names)
end

# ╔═╡ bec3cb31-7ed2-53ea-8caa-80a73e0fa578
md" (b) The varying-intercept model in Stan, with weakly informative priors:"

# ╔═╡ ff9c5b0c-5b82-5da2-abbf-5e08b3d52db1
md"""###### The Stan program of the CmdStan notebook (`stan_cd4`):
```stan
data {
  int<lower=0> N;
  int<lower=0> J;
  vector[N] y;
  vector[N] time;
  vector[J] age0;
  array[N] int<lower=1, upper=J> child;
}
parameters {
  real mu_a;
  real b1;
  real b2;
  real<lower=0> sigma_a;
  real<lower=0> sigma_y;
  vector[J] a;
}
model {
  mu_a ~ normal(25, 25);
  b1 ~ normal(0, 5);
  b2 ~ normal(0, 5);
  sigma_a ~ normal(0, 20);
  sigma_y ~ normal(0, 20);
  a ~ normal(mu_a, sigma_a);
  y ~ normal(a[child] + b1 * age0[child] + b2 * time, sigma_y);
}
generated quantities {
  vector[J] A = a + b1 * age0;
}
```
###### The DynamicHMC translation, vectorized for ReverseDiff (255 parameters); the `generated quantities` `A` are computed from the draws."""

# ╔═╡ 7b2e68b4-882d-5caf-9090-7f62bd18813f
begin
	struct CD4
		y::Vector{Float64}
		time::Vector{Float64}
		age0::Vector{Float64}
		child::Vector{Int}
	end
	normal_lpdf(y, mu, sigma) = -0.5 * abs2((y - mu) / sigma) - log(sigma) - 0.5 * log(2π)
	function (m::CD4)(θ)
		(; mu_a, b1, b2, sigma_a, sigma_y, a) = θ
		normal_lpdf(mu_a, 25, 25) + normal_lpdf(b1, 0, 5) + normal_lpdf(b2, 0, 5) +
			normal_lpdf(sigma_a, 0, 20) + normal_lpdf(sigma_y, 0, 20) +
			sum(normal_lpdf.(a, mu_a, sigma_a)) +
			sum(normal_lpdf.(m.y, a[m.child] .+ b1 .* m.age0[m.child] .+ b2 .* m.time, sigma_y))
	end
	t_cd4 = as((mu_a = asℝ, b1 = asℝ, b2 = asℝ, sigma_a = asℝ₊, sigma_y = asℝ₊, a = as(Vector, cd4_data.J)))
end;

# ╔═╡ 7c6cc50c-5ee1-5cc5-988a-5d2fab4651a2
begin
	r_cd4 = dhmc_sample(CD4(cd4_data.y, cd4_data.time, cd4_data.age0, cd4_data.child), t_cd4;
		rng = Xoshiro(13), ad = :ReverseDiff)
	post_cd4 = posterior_df(r_cd4)
	for j in 1:cd4_data.J
		post_cd4[!, "A.$j"] = post_cd4[!, "a.$j"] .+ post_cd4.b1 .* age0[j]
	end
	post_summary(post_cd4, [:mu_a, :b1, :b2, :sigma_a, :sigma_y])
end

# ╔═╡ cd021fca-4d65-5b49-b7b8-9785736186cb
md"
(c) The linear fit for child ``j`` is ``y = A_j + B t`` with ``A_j = a_j + b_1 \, \text{age0}_j`` and ``B = b_2``. Posterior means and sds for the first 10 children, and ``B``:
"

# ╔═╡ 8ad46c25-eff8-54ff-9992-4a849b03bd49
let
	post = post_cd4
	DataFrame(child = [string.(ids[1:10]); "B"],
		estimate = [[mean(post[:, "A.$j"]) for j in 1:10]; mean(post.b2)],
		sd = [[std(post[:, "A.$j"]) for j in 1:10]; std(post.b2)],
		observations = [[count(==(j), cd4.child) for j in 1:10]; missing])
end

# ╔═╡ 26567f43-5544-5dcb-9366-339be4a6a846
md"
The intercepts for children with few observations are pulled toward the population line ``\mu_a + b_1 \, \text{age0}_j``. CD4 percentage declines by roughly 3 percentage points per year. The posterior means agree with the maximum likelihood estimates of part (a). The bulk ESS of ``\mu_a`` and ``b_1`` is only a few hundred (about 290 and 230 here) because they are strongly correlated (age0 is not centered); centering age0 would fix that.
"

# ╔═╡ 4ef8b163-23a1-575e-8d4e-68a43fbd0aff
md" ### Exercise 13.4: a Laplace approximation and PSIS for a binomial regression."

# ╔═╡ 0ad82e3e-fb05-52a6-b379-74de5417e35d
begin
	rng4 = Xoshiro(134)
	J4 = 10
	α4, β4 = 0.5 * rand(rng4, TDist(4)) * 2, rand(rng4, TDist(4))
	x4 = rand(rng4, J4)
	n4 = [begin k = 0; while k == 0; k = rand(rng4, Poisson(5)); end; k end for _ in 1:J4]
	y4 = rand.(rng4, Binomial.(n4, logistic.(α4 .+ β4 .* x4)))
	(alpha_true = α4, beta_true = β4, n = n4, y = y4)
end

# ╔═╡ bfb7001e-2257-5081-ac7e-78261e3e9a05
md"""###### The Stan program of the CmdStan notebook (`stan_binom_t4`):
```stan
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=1> n;
  array[J] int<lower=0> y;
}
parameters {
  real alpha;
  real beta;
}
model {
  alpha ~ student_t(4, 0, 2);
  beta ~ student_t(4, 0, 1);
  y ~ binomial_logit(n, alpha + beta * x);
}
```
###### The DynamicHMC translation: Stan's `student_t(4, 0, 2)` is `TDist(4)` scaled by 2 (the log density of ``\alpha / 2`` minus ``\log 2``)."""

# ╔═╡ 2ee67ea3-460b-5f4a-8dd2-8651f09c7ff3
begin
	struct BinomT4
		x::Vector{Float64}
		n::Vector{Int}
		y::Vector{Int}
	end
	(m::BinomT4)(θ) = logpdf(TDist(4), θ.alpha / 2) - log(2) + logpdf(TDist(4), θ.beta) +
		sum(binomial_logit_lpmf.(m.y, m.n, θ.alpha .+ θ.beta .* m.x))
	t_binom_t4 = as((alpha = asℝ, beta = asℝ))
end;

# ╔═╡ 53b3c46b-e409-5f45-b152-8ebc547f4818
begin
	d4 = (J = J4, x = x4, n = n4, y = y4)
	m4 = BinomT4(x4, n4, y4)
	post4 = posterior_df(dhmc_sample(m4, t_binom_t4; ndraws = 4000, rng = Xoshiro(14)))
	q4(v, p) = quantile(v, p)
	DataFrame(parameter = ["alpha", "beta"], truth = [α4, β4],
		q25 = [q4(post4.alpha, 0.25), q4(post4.beta, 0.25)], q75 = [q4(post4.alpha, 0.75), q4(post4.beta, 0.75)],
		in_50pct_interval = [q4(post4.alpha, 0.25) < α4 < q4(post4.alpha, 0.75), q4(post4.beta, 0.25) < β4 < q4(post4.beta, 0.75)])
end

# ╔═╡ 1c9ce7a4-fa5a-55ae-b29a-a71ee1c3ac9d
let
	f = Figure(; size = (700, 400))
	ax = Axis(f[1, 1]; xlabel = "x", ylabel = "y / n")
	xs = range(0, 1; length = 101)
	curves = [logistic.(r.alpha .+ r.beta .* xs) for r in eachrow(post4[1:40:end, :])]
	for c in curves; lines!(ax, xs, c; color = (:steelblue, 0.15)); end
	lines!(ax, xs, logistic.(mean(post4.alpha) .+ mean(post4.beta) .* xs); color = :black, linewidth = 2, label = "posterior mean fit")
	lines!(ax, xs, logistic.(α4 .+ β4 .* xs); color = :red, linestyle = :dash, linewidth = 2, label = "true curve")
	scatter!(ax, x4, y4 ./ n4; markersize = 4 .* sqrt.(n4) .+ 4, color = :black)
	axislegend(ax; position = :lt)
	f
end

# ╔═╡ 690f4c72-b69e-5669-9b99-ca03838874bd
md"
The points are sized by ``n_j``; the light curves are 100 posterior draws.

(c) and (d) The normal approximation at the mode (`dhmc_quap`; both parameters are unconstrained, so it is the same as Stan's Laplace method with `jacobian = true`), its importance ratios, and the PSIS-corrected estimates:
"

# ╔═╡ 88bbe9f3-8bb5-5aaa-b1fa-fe34ece69c2e
begin
	q4_lap = dhmc_quap(m4, t_binom_t4)
	lap4 = let X = rand(Xoshiro(15), distr(q4_lap), 4000)
		DataFrame(alpha = X[1, :], beta = X[2, :],
			log_p__ = [m4((alpha = a, beta = b)) for (a, b) in eachcol(X)], log_q__ = logpdf(distr(q4_lap), X))
	end
	w4, k4 = importance_weights(lap4.log_p__ .- lap4.log_q__)
	wsd(v, w) = sqrt(sum(w .* (v .- sum(w .* v)) .^ 2))
	DataFrame(parameter = ["alpha", "beta"],
		mcmc_mean = [mean(post4.alpha), mean(post4.beta)], laplace_mean = [mean(lap4.alpha), mean(lap4.beta)],
		psis_mean = [sum(w4 .* lap4.alpha), sum(w4 .* lap4.beta)],
		mcmc_sd = [std(post4.alpha), std(post4.beta)], laplace_sd = [std(lap4.alpha), std(lap4.beta)],
		psis_sd = [wsd(lap4.alpha, w4), wsd(lap4.beta, w4)], pareto_k = [k4, k4])
end

# ╔═╡ 10bea604-68cb-5d2b-ae7b-c94546df864b
md"
With only about 50 binomial trials the posterior is not quite normal (the ``t_4`` priors add heavier tails), and the importance weights move the Laplace estimates toward the MCMC ones. ``\hat{k}`` (0.68 here) is just below 0.7, so the weights can still be trusted, and the PSIS estimates are close to the MCMC ones.
"

# ╔═╡ 085a6809-52b6-581e-9a89-a992bd4dacb8
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, and the posteriors side by side (`z`: difference of the means in Stan posterior sds). The marginal CD4 model is only optimized in the CmdStan notebook; here both versions of it are sampled (without priors, the posterior is proportional to the likelihood), and the Stan optimizer's estimates are shown next to those of `dhmc_quap`. The centered model of exercise 13.1 has a funnel (see its small ESS above), and is not sampled reliably: its posterior means differ by up to 0.25 posterior sd between the two samplers. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ b1bf9b9c-23aa-5d91-9937-6c1769d23eb9
stan_onegroup_nc = "
data {
  int<lower=0> n;
  vector[n] y;
  real<lower=0> sigma;
}
parameters {
  real<lower=0> tau;
  vector[n] eta;
}
transformed parameters {
  vector[n] theta = tau * eta;
}
model {
  tau ~ normal(0, 1);
  eta ~ std_normal();
  y ~ normal(theta, sigma);
}
";

# ╔═╡ d7842542-b2d8-5ca1-9ec1-54120bfeb68f
stan_onegroup_c = "
data {
  int<lower=0> n;
  vector[n] y;
  real<lower=0> sigma;
}
parameters {
  real<lower=0> tau;
  vector[n] theta;
}
model {
  tau ~ normal(0, 1);
  theta ~ normal(0, tau);
  y ~ normal(theta, sigma);
}
";

# ╔═╡ 04d621d3-fb5b-5274-9b1b-aabeb9f81615
stan_cd4_marginal = "
data {
  int<lower=0> N;
  int<lower=0> J;
  vector[N] y;
  vector[N] time;
  vector[J] age0;
  array[N] int<lower=1, upper=J> child;
}
parameters {
  real mu_a;
  real b1;
  real b2;
  real<lower=0> sigma_a;
  real<lower=0> sigma_y;
}
model {
  vector[J] sum_r = rep_vector(0, J);
  vector[J] sum_r2 = rep_vector(0, J);
  vector[J] n = rep_vector(0, J);
  for (i in 1:N) {
    real r = y[i] - mu_a - b1 * age0[child[i]] - b2 * time[i];
    sum_r[child[i]] += r;
    sum_r2[child[i]] += square(r);
    n[child[i]] += 1;
  }
  for (j in 1:J) {
    real s2 = square(sigma_y);
    real d = s2 + n[j] * square(sigma_a);
    target += -0.5 * ((n[j] - 1) * log(s2) + log(d))
              - 0.5 * (sum_r2[j] - square(sigma_a) / d * square(sum_r[j])) / s2;
  }
}
";

# ╔═╡ aa6476c9-88c9-5aa4-9789-aabbe64b69d3
stan_cd4 = "
data {
  int<lower=0> N;
  int<lower=0> J;
  vector[N] y;
  vector[N] time;
  vector[J] age0;
  array[N] int<lower=1, upper=J> child;
}
parameters {
  real mu_a;
  real b1;
  real b2;
  real<lower=0> sigma_a;
  real<lower=0> sigma_y;
  vector[J] a;
}
model {
  mu_a ~ normal(25, 25);
  b1 ~ normal(0, 5);
  b2 ~ normal(0, 5);
  sigma_a ~ normal(0, 20);
  sigma_y ~ normal(0, 20);
  a ~ normal(mu_a, sigma_a);
  y ~ normal(a[child] + b1 * age0[child] + b2 * time, sigma_y);
}
generated quantities {
  vector[J] A = a + b1 * age0;
}
";

# ╔═╡ c2cf6d9d-c8cc-5704-9d03-f3775712765c
stan_binom_t4 = "
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=1> n;
  array[J] int<lower=0> y;
}
parameters {
  real alpha;
  real beta;
}
model {
  alpha ~ student_t(4, 0, 2);
  beta ~ student_t(4, 0, 1);
  y ~ binomial_logit(n, alpha + beta * x);
}
";

# ╔═╡ 77bec3b1-c027-5ab8-83d5-a9971e86a89e
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 50074059-3b77-5c65-8f54-3218545c46dd
if compare_stan
	using CmdStan
end

# ╔═╡ 44bfd323-6f01-5a3e-b4df-29d97ecc294a
if compare_stan
	res_nc = compare_with_stan("onegroup_nc", stan_onegroup_nc, d1, post1_nc; seed = 11)
	res_c = compare_with_stan("onegroup_c", stan_onegroup_c, d1, post1_c; seed = 11)
	vcat(res_nc.comparison, res_c.comparison)
end

# ╔═╡ 7645a23d-02fe-51c6-bab9-a824564f4cff
if compare_stan
	let
		fit = stan(StanModel("cd4_marginal_opt", stan_cd4_marginal), Optimize(; iter = 10_000); data = cd4_data, seed = 12)
		vcat(insertcols!(copy(ml), 1, :method => "dhmc_quap (Optim.jl)"),
			insertcols!(DataFrame(fit)[:, [:mu_a, :b1, :b2, :sigma_a, :sigma_y]], 1, :method => "Stan's optimizer"))
	end
end

# ╔═╡ e55dfcac-a0c8-5816-9160-49df49501805
if compare_stan
	post_cd4_marginal = posterior_df(dhmc_sample(m_cd4_marginal, t_cd4_marginal; rng = Xoshiro(12)))
	res_cd4_marginal = compare_with_stan("cd4_marginal", stan_cd4_marginal, cd4_data, post_cd4_marginal; seed = 12)
	res_cd4_marginal.comparison
end

# ╔═╡ 10091fca-a222-5bab-af86-80b11e96dfc2
if compare_stan
	res_cd4 = compare_with_stan("cd4", stan_cd4, cd4_data, post_cd4; seed = 13)
	res_cd4.comparison[res_cd4.comparison.parameters .∈ Ref(["mu_a", "b1", "b2", "sigma_a", "sigma_y"]), :]
end

# ╔═╡ 111532c0-d1fb-5a8e-957a-f5e222e682ca
if compare_stan
	res_binom_t4 = compare_with_stan("binom_t4", stan_binom_t4, d4, post4; method = Sample(; num_samples = 4000), seed = 14)
	res_binom_t4.comparison
end

# ╔═╡ e6855f52-df72-5ddd-af88-028a0bea57ec
if compare_stan
	stan_comparison = vcat(res_nc.comparison, res_c.comparison, res_cd4_marginal.comparison, res_cd4.comparison,
		res_binom_t4.comparison; cols = :union)
end

# ╔═╡ 8af51e3f-bd34-5692-a288-b0a304a085ae
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ 2b31f759-85ad-50f8-a398-0311874897ae
if compare_stan
	stan_timing = DataFrame([res_nc.timing, res_c.timing, res_cd4_marginal.timing, res_cd4.timing, res_binom_t4.timing])
end

# ╔═╡ Cell order:
# ╠═331ccff0-6407-517e-9054-b5850bc9dcb8
# ╠═f75bb57f-185d-5969-b176-cdc7b72788e5
# ╠═a20de0b7-775d-5c78-864b-39cf1a4350ce
# ╟─07d1b103-be9c-5069-8660-e53b8aab552e
# ╟─dd6d7e82-388f-5940-8059-e277c4f7fd83
# ╠═d2d0c60a-8022-5fe9-bf80-56c0e5571d94
# ╟─5426f6fd-4d3c-520b-bf97-84cfbff443f2
# ╠═42e9fbed-09db-5d3c-97b1-40db99d2b5b6
# ╟─2f85790d-4474-5e6e-a227-df8707d089db
# ╟─eeb40590-f8ed-5e95-b1a5-2552693d6133
# ╠═9ebd068d-9f0f-5789-9029-193f9e708407
# ╟─4d5a1df7-6d8f-5bda-8340-cac4044a29ae
# ╠═523856f1-ee7a-5ca1-85e3-228a647c6fe5
# ╟─3e471647-b2d0-5bc0-9f5a-60ce7e24174a
# ╠═dbc937f8-4688-50f1-a829-42a1a17fc17e
# ╠═84501c53-916d-5f14-bb82-bf5e33ca461e
# ╟─587451d1-cede-5595-a9ea-ca174adf6c9a
# ╟─480cea7c-d497-507b-9bc8-412556680acf
# ╠═6c5d4736-6454-5e2d-8fc0-c02b8f9cac8f
# ╠═84f7dbb4-a76e-53dd-9640-857851196602
# ╟─76487c10-0525-53bd-b52a-c9d12ffa24e8
# ╟─1df74df2-9297-5cab-8494-39c50591f598
# ╠═6b4ea195-0012-5118-ac68-45d5c6ed586f
# ╟─2acbbe0b-5461-5fe6-b5f7-b8d8c8c38bb6
# ╟─1c60bf83-f575-5dda-900f-fc31a120a571
# ╠═c7ff433c-3279-5aab-b9e7-8470206c3ae2
# ╠═69a51cae-363e-54aa-846e-3dd14e4b3d5a
# ╟─bec3cb31-7ed2-53ea-8caa-80a73e0fa578
# ╟─ff9c5b0c-5b82-5da2-abbf-5e08b3d52db1
# ╠═7b2e68b4-882d-5caf-9090-7f62bd18813f
# ╠═7c6cc50c-5ee1-5cc5-988a-5d2fab4651a2
# ╟─cd021fca-4d65-5b49-b7b8-9785736186cb
# ╠═8ad46c25-eff8-54ff-9992-4a849b03bd49
# ╟─26567f43-5544-5dcb-9366-339be4a6a846
# ╟─4ef8b163-23a1-575e-8d4e-68a43fbd0aff
# ╠═0ad82e3e-fb05-52a6-b379-74de5417e35d
# ╟─bfb7001e-2257-5081-ac7e-78261e3e9a05
# ╠═2ee67ea3-460b-5f4a-8dd2-8651f09c7ff3
# ╠═53b3c46b-e409-5f45-b152-8ebc547f4818
# ╠═1c9ce7a4-fa5a-55ae-b29a-a71ee1c3ac9d
# ╟─690f4c72-b69e-5669-9b99-ca03838874bd
# ╠═88bbe9f3-8bb5-5aaa-b1fa-fe34ece69c2e
# ╟─10bea604-68cb-5d2b-ae7b-c94546df864b
# ╟─085a6809-52b6-581e-9a89-a992bd4dacb8
# ╠═b1bf9b9c-23aa-5d91-9937-6c1769d23eb9
# ╠═d7842542-b2d8-5ca1-9ec1-54120bfeb68f
# ╠═04d621d3-fb5b-5274-9b1b-aabeb9f81615
# ╠═aa6476c9-88c9-5aa4-9789-aabbe64b69d3
# ╠═c2cf6d9d-c8cc-5704-9d03-f3775712765c
# ╠═77bec3b1-c027-5ab8-83d5-a9971e86a89e
# ╠═50074059-3b77-5c65-8f54-3218545c46dd
# ╠═44bfd323-6f01-5a3e-b4df-29d97ecc294a
# ╠═7645a23d-02fe-51c6-bab9-a824564f4cff
# ╠═e55dfcac-a0c8-5816-9160-49df49501805
# ╠═10091fca-a222-5bab-af86-80b11e96dfc2
# ╠═111532c0-d1fb-5a8e-957a-f5e222e682ca
# ╠═e6855f52-df72-5ddd-af88-028a0bea57ec
# ╟─8af51e3f-bd34-5692-a288-b0a304a085ae
# ╠═2b31f759-85ad-50f8-a398-0311874897ae
