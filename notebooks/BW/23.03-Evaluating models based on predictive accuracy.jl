### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 1bc0f48b-2f58-4b86-8a05-e17ca06858bf
using Pkg

# ╔═╡ 4f57f399-d5e0-4024-98e2-e2ec3cc4674c
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ b7be9d64-c2dd-447b-b3b2-8b3848d11616
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 4f3e8c3c-579f-4656-bc50-267273f00152
md" ## Chapter 23.6 - Debugging a model, World Cup football: evaluating models based on predictive accuracy."

# ╔═╡ d3d3ba6d-9725-41d8-b1dc-b0e3e9eae42f
md" ##### Set page layout for notebook."

# ╔═╡ 634b1451-b069-4c76-957b-c2b375359da7
notebook_layout()

# ╔═╡ 60cf868e-3720-4b5b-8a75-2fe6dc803be1
md"""
Section 23.6 of the book: comparing continuous and discrete models with PSIS-LOO, which needs comparable log scores (probabilities, approximated for continuous models by the midpoint rule or by integrating over the rounding interval, with the Jacobian for the square-root models), the interpretable mean predictive probability of the discrete models, and Poisson models.

In this DynamicHMC.jl version of the notebook each Stan program is shown as Stan code, followed by its DynamicHMC translation; the Stan programs themselves are run only in the comparison section at the end.
"""

# ╔═╡ ead4004c-dc45-4a30-84cc-cd605aaccfad
begin
	powerindex = CSV.read(bw_datadir("world_cup", "soccerpowerindex.csv"), DataFrame)
	teamnames = powerindex.team                    # in order of the prior ranking, Brazil first
	prior_score = let s = reverse(Float64.(powerindex.index)); (s .- mean(s)) ./ std(s) ./ 2 end
	games = CSV.read(bw_datadir("world_cup", "worldcup2014.csv"), DataFrame)
	team_1 = [findfirst(==(t), teamnames) for t in games.team1]
	team_2 = [findfirst(==(t), teamnames) for t in games.team2]
	gamenames = ["$(teamnames[team_1[i]]) vs. $(teamnames[team_2[i]])" for i in 1:nrow(games)]
	dif = games.score1 .- games.score2
	wc_data = (N_teams = length(teamnames), N_games = nrow(games), prior_score = prior_score,
		team_1 = team_1, team_2 = team_2, score_1 = games.score1, score_2 = games.score2, df = 7)
	(teams = wc_data.N_teams, games = wc_data.N_games, prior_score_range = extrema(prior_score))
end

# ╔═╡ 5981188c-5548-45f0-8d8b-683322def966
begin
	draws(post, name, n) = Matrix(post[:, ["$name.$i" for i in 1:n]])
	# team abilities, mean ± 1 sd, teams in order of the prior ranking from the top
	function abilities!(ax, post)
		A = draws(post, "a", length(teamnames))
		m, s = vec(mean(A; dims = 1)), vec(std(A; dims = 1))
		J = length(m)
		rangebars!(ax, J:-1:1, m .- s, m .+ s; direction = :x, color = :steelblue)
		scatter!(ax, m, J:-1:1; color = :steelblue, markersize = 6)
		ax.yticks = (J:-1:1, teamnames)
		ax
	end
	# game outcomes and the 95% posterior predictive intervals, games in time order from the top
	function ppc_games!(ax, yrep, y)
		n = length(y)
		lo = [quantile(c, 0.025) for c in eachcol(yrep)]
		hi = [quantile(c, 0.975) for c in eachcol(yrep)]
		rangebars!(ax, n:-1:1, lo, hi; direction = :x, color = (:steelblue, 0.6), linewidth = 2)
		scatter!(ax, y, n:-1:1; color = :black, markersize = 6)
		ax.yticks = (n:-1:1, gamenames)
		ax.yticklabelsize = 8
		mean(lo .<= y .<= hi)
	end
	# mean, sd, R̂ and bulk ESS of some columns of the draws (chains stacked)
	wc_summary(post, vars) = filter(r -> r.parameters in vars, dhmc_summary(post))
end;

# ╔═╡ 02087f07-a267-40d7-a2aa-2ae1df7c84e2
md"""
###### Helpers of the DynamicHMC models of this notebook. `normal_lpdf` is Stan's normal log density without its constant terms (Stan's `~` drops them too). `normal_interval_lpdf(lo, hi, mu, sigma)` is ``\log(\Phi((hi - \mu)/\sigma) - \Phi((lo - \mu)/\sigma))``, Stan's `log_diff_exp(normal_lcdf(hi | mu, sigma), normal_lcdf(lo | mu, sigma))`, computed with the upper tail when the interval lies above ``\mu`` (more accurate there; the branch depends on the parameters, so the models that use it are sampled with ForwardDiff). `wc_post` adds Stan's transformed parameters ``a_j = b \cdot \text{prior\_score}_j + \sigma_a \alpha_j`` to the draws (columns `a.1`, …, `a.32`, as in the Stan fits). `draws_gq(f, r)` evaluates a function that returns a vector for each draw of `r` (Stan's vector-valued generated quantities) as a draws × elements matrix; for `log_lik` that is `pointwise_loglik`.
"""

# ╔═╡ 8bc068c2-aba0-44b5-8b43-f1e3e68007a4
begin
	normal_lpdf(y, mu, sigma) = -((y - mu) / sigma)^2 / 2 - log(sigma)
	function normal_interval_lpdf(lo, hi, mu, sigma)
		x1, x2 = (lo - mu) / sigma, (hi - mu) / sigma
		l1, l2 = x1 > 0 ? (logccdf(Normal(), x1), logccdf(Normal(), x2)) : (logcdf(Normal(), x2), logcdf(Normal(), x1))
		l1 + log1mexp(l2 - l1)
	end
	function wc_post(r)
		post = posterior_df(r)
		for j in eachindex(prior_score)
			post[!, "a.$j"] = post.b .* prior_score[j] .+ post.sigma_a .* post[!, "alpha.$j"]
		end
		post
	end
	draws_gq(f, r) = pointwise_loglik(f, r)
	ability(m, θ) = θ.b .* m.prior_score .+ θ.sigma_a .* θ.alpha
	t_wc_z = as((alpha = as(Vector, length(prior_score)), b = asℝ, sigma_a = asℝ₊, sigma_z = asℝ₊))
	t_wc_y = as((alpha = as(Vector, length(prior_score)), b = asℝ, sigma_a = asℝ₊, sigma_y = asℝ₊))
end;

# ╔═╡ 6edcf81b-c3ff-4192-a2a8-c08c6bef55be
md"""
### Comparing discrete and continuous models

The discrete model (notebook 23.02), the continuous normal model with `log_lik` the density at the observed differential (midpoint rule), and the continuous model with `log_lik` integrated over the rounding interval.

###### The DynamicHMC translation (cell below): `WorldCupDiscrete`, the discretized normal model, with the probability of each score differential (`normal_interval_lpdf`) as its pointwise log likelihood `loglik_terms`; `yrep_discrete` draws Stan's `y_rep` (a rounded normal draw `z_rep`).

The Stan program (`stan_discrete`):
```stan
data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
}
transformed data {
  vector[N_games] dif = score_1 - score_2;
}
parameters {
  vector[N_teams] alpha;
  real b;
  real<lower=0> sigma_a;
  real<lower=0> sigma_z;
}
transformed parameters {
  vector[N_teams] a = b * prior_score + sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
  b ~ normal(0, 1);
  sigma_a ~ normal(0, 1);
  sigma_z ~ normal(0, 1);
  for (n in 1:N_games) {
    target += log_diff_exp(normal_lcdf(dif[n]+0.5 | a[team_1[n]] - a[team_2[n]], sigma_z),
                           normal_lcdf(dif[n]-0.5 | a[team_1[n]] - a[team_2[n]], sigma_z));
  }
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] z_rep;
  vector[N_games] log_lik;
  for (n in 1:N_games) {
    z_rep[n] = normal_rng(a[team_1[n]] - a[team_2[n]], sigma_z);
    y_rep[n] = round(z_rep[n]);
    log_lik[n] = log_diff_exp(normal_lcdf(dif[n]+0.5 | a[team_1[n]] - a[team_2[n]], sigma_z), normal_lcdf(dif[n]-0.5 | a[team_1[n]] - a[team_2[n]], sigma_z));
  }
}
```
"""

# ╔═╡ 4ae62893-2fbf-4c0d-9aba-cb1bc84ca2fd
begin
	struct WorldCupDiscrete
		prior_score::Vector{Float64}
		team_1::Vector{Int}
		team_2::Vector{Int}
		dif::Vector{Float64}
	end
	function loglik_terms(m::WorldCupDiscrete, θ)
		a = ability(m, θ)
		[normal_interval_lpdf(m.dif[i] - 0.5, m.dif[i] + 0.5, a[m.team_1[i]] - a[m.team_2[i]], θ.sigma_z)
			for i in eachindex(m.dif)]
	end
	(m::WorldCupDiscrete)(θ) = -dot(θ.alpha, θ.alpha) / 2 - (θ.b^2 + θ.sigma_a^2 + θ.sigma_z^2) / 2 +
		sum(loglik_terms(m, θ))
	function yrep_discrete(m::WorldCupDiscrete, θ, rng)
		a = ability(m, θ)
		[round(a[m.team_1[i]] - a[m.team_2[i]] + θ.sigma_z * randn(rng)) for i in eachindex(m.dif)]
	end
	m_discrete = WorldCupDiscrete(prior_score, team_1, team_2, Float64.(dif))
end;

# ╔═╡ 29a49322-1b86-4213-9f2f-87d1ee4138c8
md"""
###### The DynamicHMC translation (cell below): `WorldCupNormal`, the normal model for an outcome `y` (here the differentials); its `log_lik` with the midpoint rule is the normal density at the observed value, `loglik_midpoint` (Stan's `normal_lpdf`, with its constants).

The Stan program (`stan_continuous_midpoint_ll`):
```stan
data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
}
transformed data {
  vector[N_games] dif = score_1 - score_2;
}
parameters {
  vector[N_teams] alpha;
  real b;
  real<lower=0> sigma_a;
  real<lower=0> sigma_y;
}
transformed parameters {
  vector[N_teams] a = b * prior_score + sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
  b ~ normal(0, 1);
  sigma_a ~ normal(0, 1);
  sigma_y ~ normal(0, 1);
  dif ~ normal(a[team_1] - a[team_2], sigma_y);
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] log_lik;
  for (n in 1:N_games) {
    y_rep[n] = normal_rng(a[team_1[n]] - a[team_2[n]], sigma_y);
    log_lik[n] = normal_lpdf(dif[n] | a[team_1[n]] - a[team_2[n]], sigma_y);
  }
}
```
"""

# ╔═╡ 5e97372c-b78a-4894-9095-327596613bcf
begin
	struct WorldCupNormal
		prior_score::Vector{Float64}
		team_1::Vector{Int}
		team_2::Vector{Int}
		y::Vector{Float64}
	end
	function (m::WorldCupNormal)(θ)
		(; alpha, b, sigma_a, sigma_y) = θ
		a = b .* m.prior_score .+ sigma_a .* alpha
		r = m.y .- (a[m.team_1] .- a[m.team_2])
		-dot(alpha, alpha) / 2 - (b^2 + sigma_a^2 + sigma_y^2) / 2 - dot(r, r) / (2 * sigma_y^2) - length(r) * log(sigma_y)
	end
	function loglik_midpoint(m::WorldCupNormal, θ)
		a = ability(m, θ)
		[logpdf(Normal(a[m.team_1[i]] - a[m.team_2[i]], θ.sigma_y), m.y[i]) for i in eachindex(m.y)]
	end
	m_continuous_midpoint_ll = WorldCupNormal(prior_score, team_1, team_2, Float64.(dif))
end;

# ╔═╡ c6809130-d78a-46fd-b6df-4bdd70df0eb6
md"""
###### The DynamicHMC translation (cell below): the same `WorldCupNormal` model, refitted, with the `log_lik` integrated over the rounding interval, `loglik_interval`.

The Stan program (`stan_continuous`):
```stan
data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
}
transformed data {
  vector[N_games] dif = score_1 - score_2;
}
parameters {
  vector[N_teams] alpha;     // latent team abilities
  real b;                    // prior weight
  real<lower=0> sigma_a;     // scale of ability prior distribution
  real<lower=0> sigma_y;     // scale of score difference distribution
}
transformed parameters {
  // team abilities as weighted sum of prior score and latent team ability
  vector[N_teams] a = b * prior_score + sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
  b ~ normal(0, 1);
  sigma_a ~ normal(0, 1);
  sigma_y ~ normal(0, 1);
  dif ~ normal(a[team_1] - a[team_2], sigma_y);
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] log_lik;
  for (n in 1:N_games) {
    y_rep[n] = normal_rng(a[team_1[n]] - a[team_2[n]], sigma_y);
    log_lik[n] = log_diff_exp(normal_lcdf(dif[n]+0.5 | a[team_1[n]] - a[team_2[n]], sigma_y), normal_lcdf(dif[n]-0.5 | a[team_1[n]] - a[team_2[n]], sigma_y));
  }
}
```
"""

# ╔═╡ c25f24e7-7d4a-47b9-94fb-21840d63fce6
begin
	function loglik_interval(m::WorldCupNormal, θ)
		a = ability(m, θ)
		[normal_interval_lpdf(m.y[i] - 0.5, m.y[i] + 0.5, a[m.team_1[i]] - a[m.team_2[i]], θ.sigma_y) for i in eachindex(m.y)]
	end
	m_continuous = WorldCupNormal(prior_score, team_1, team_2, Float64.(dif))
end;

# ╔═╡ f526b7ad-9f4f-45c2-8681-2e4dc72be31b
md"""
The square-root models: continuous with the density of the signed square root as `log_lik` (no Jacobian), continuous with `log_lik` integrated over the rounding interval on the original scale including the Jacobian (with `integrate_1d`), and discrete with the same integral in the likelihood.

###### The DynamicHMC translation (cell below): `WorldCupNormal` with the signed square roots as outcome, and `loglik_midpoint` as its `log_lik`; `yrep_normal` draws Stan's `y_rep`, and `y_rep_original_scale` is `y_rep .* abs.(y_rep)`. `lprior`, `round15` and `round25` are not used.

The Stan program (`stan_sqrt_continuous_nojacobian`):
```stan
/* The error in the transformed data block has been fixed */
data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
  real df;
}
transformed data {
  vector[N_games] dif = score_1 - score_2;
  vector[N_games] sqrt_dif;
  for (i in 1:N_games){
    sqrt_dif[i] = 2 * (step(dif[i]) - 0.5) * sqrt(abs(dif[i]));
  }
}
parameters {
  vector[N_teams] alpha;
  real b;
  real<lower=0> sigma_a;
  real<lower=0> sigma_y;
}
transformed parameters {
  vector[N_teams] a = b * prior_score + sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
  b ~ normal(0, 1);
  sigma_a ~ normal(0, 1);
  sigma_y ~ normal(0, 1);
  sqrt_dif ~ normal(a[team_1] - a[team_2], sigma_y);
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] y_rep_original_scale;
  vector[N_games] log_lik;
  real lprior;
  for (n in 1:N_games) {
    y_rep[n] = normal_rng(a[team_1[n]] - a[team_2[n]], sigma_y);
    log_lik[n] = normal_lpdf(sqrt_dif[n] | a[team_1[n]] - a[team_2[n]], sigma_y);
  }
  y_rep_original_scale = y_rep .* abs(y_rep);
  lprior = normal_lpdf(b | 0, 1) +
           normal_lpdf(sigma_a | 0, 1) +
           normal_lpdf(sigma_y | 0, 1);
  real round15 = round(1.5);
  real round25 = round(2.5);
}
```
"""

# ╔═╡ bab36098-11a5-4357-a6e4-d9d6fefe79db
begin
	sqrt_dif = sign.(dif) .* sqrt.(abs.(dif))
	m_sqrt_continuous_nojacobian = WorldCupNormal(prior_score, team_1, team_2, sqrt_dif)
	function yrep_normal(m::WorldCupNormal, θ, rng)
		a = ability(m, θ)
		[a[m.team_1[i]] - a[m.team_2[i]] + θ.sigma_y * randn(rng) for i in eachindex(m.y)]
	end
end;

# ╔═╡ a26cfbe5-57c9-4179-8a65-4e43b42d7a51
md"""
###### The DynamicHMC translation (cell below): the integral of `integrand` (the density of the signed square root times the Jacobian ``1 / (2\sqrt{|z|})``) over an interval ``(l, u)`` of the original scale is the probability that the signed square root ``s(z) = \text{sign}(z)\sqrt{|z|}``, a monotone transformation, falls in ``(s(l), s(u))``:

```math
\int_l^u \text{normal}(s(z) \mid \mu, \sigma_y) \frac{1}{2\sqrt{|z|}} \, dz = \Phi\left(\frac{s(u) - \mu}{\sigma_y}\right) - \Phi\left(\frac{s(l) - \mu}{\sigma_y}\right),
```

for ``y_i = 0`` too (``l = -0.5``, ``u = 0.5``; Stan splits the integral at the singularity in 0). So `integrate_1d` is not needed: `loglik_sqrt_interval` is `normal_interval_lpdf` on the square-root scale. This is the same model as `stan_sqrt_continuous_nojacobian`, refitted, with this `log_lik`.

The Stan program (`stan_sqrt_continuous`):
```stan
/* The error in the transformed data block has been fixed */
functions {
  real integrand(real z, real notused, array[] real theta,
               array[] real X_i, array[] int y_i) {
    real sigma_y = theta[1];
    real a_diff = theta[2];
    real sqrt_z = 2 * (step(z) - 0.5) * sqrt(abs(z));
    real p = exp(normal_lpdf(sqrt_z | a_diff, sigma_y) - log(abs(z))/2 -log(2));
    return (is_inf(p) || is_nan(p)) ? 0 : p;
  }
}

data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
  real df;
}
transformed data {
  vector[N_games] dif = score_1 - score_2;
  vector[N_games] sqrt_dif;
  for (i in 1:N_games){
    sqrt_dif[i] = 2 * (step(dif[i]) - 0.5) * sqrt(abs(dif[i]));
  }
}
parameters {
  vector[N_teams] alpha;
  real b;
  real<lower=0> sigma_a;
  real<lower=0> sigma_y;
}
transformed parameters {
  vector[N_teams] a = b * prior_score + sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
  b ~ normal(0, 1);
  sigma_a ~ normal(0, 1);
  sigma_y ~ normal(0, 1);
  sqrt_dif ~ normal(a[team_1] - a[team_2], sigma_y);
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] y_rep_original_scale;
  vector[N_games] log_lik;
  real lprior;
  for (n in 1:N_games) {
    y_rep[n] = normal_rng(a[team_1[n]] - a[team_2[n]], sigma_y);
    log_lik[n] = (dif[n] == 0)
    ? log(integrate_1d(integrand,
                              -0.5,
                              0,
                              append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-6) +
	  integrate_1d(integrand,
                              0,
                              0.5,
                              append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-6))
    : log(integrate_1d(integrand,
                              dif[n]-0.5,
                              dif[n]+0.5,
                              append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-6));
  }
  y_rep_original_scale = y_rep .* abs(y_rep);
  lprior = normal_lpdf(b | 0, 1) +
           normal_lpdf(sigma_a | 0, 1) +
           normal_lpdf(sigma_y | 0, 1);
}
```
"""

# ╔═╡ 24c501eb-0237-4f6a-ba06-7bbf975d0b06
begin
	signed_sqrt(x) = sign(x) * sqrt(abs(x))
	# log of the probability of score differential dif, for a normal model of its signed square root
	sqrt_interval_lpdf(dif, mu, sigma) = normal_interval_lpdf(signed_sqrt(dif - 0.5), signed_sqrt(dif + 0.5), mu, sigma)
	function loglik_sqrt_interval(m, θ, sigma)
		a = ability(m, θ)
		[sqrt_interval_lpdf(dif[i], a[m.team_1[i]] - a[m.team_2[i]], sigma) for i in eachindex(dif)]
	end
	loglik_sqrt_interval(m::WorldCupNormal, θ) = loglik_sqrt_interval(m, θ, θ.sigma_y)
	m_sqrt_continuous = WorldCupNormal(prior_score, team_1, team_2, sqrt_dif)
end;

# ╔═╡ 632e046c-2180-4c9b-88de-a53116d61e13
md"""
###### The DynamicHMC translation (cell below): `WorldCupSqrtDiscrete`, with the probabilities of the score differentials of the cell above (the closed form of Stan's `integrate_1d`) as the likelihood. The program passes `df` to `integrand`, which does not use it: the latent model on the square-root scale is normal.

The Stan program (`stan_sqrt_discrete`):
```stan
/* The error in the transformed data block has been fixed */
functions {
  real integrand(real z, real notused, array[] real theta,
               array[] real X_i, array[] int y_i) {
    real sigma_y = theta[1];
    real a_diff = theta[2];
    real sqrt_z = 2 * (step(z) - 0.5) * sqrt(abs(z));
    real p = exp(normal_lpdf(sqrt_z | a_diff, sigma_y) - log(abs(z))/2 -log(2));
    return (is_inf(p) || is_nan(p)) ? 0 : p;
  }
}

data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
  real df;
}
transformed data {
  vector[N_games] dif = score_1 - score_2;
  vector[N_games] sqrt_dif;
  for (i in 1:N_games){
    sqrt_dif[i] = 2 * (step(dif[i]) - 0.5) * sqrt(abs(dif[i]));
  }
}
parameters {
  vector[N_teams] alpha;
  real b;
  real<lower=0> sigma_a;
  real<lower=0> sigma_y;
}
transformed parameters {
  vector[N_teams] a = b * prior_score + sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
  b ~ normal(0, 1);
  sigma_a ~ normal(0, 1);
  sigma_y ~ normal(0, 1);
  for (n in 1:N_games) {
    target += (dif[n] == 0)
    ? log(integrate_1d(integrand,
                              -0.5,
                              0,
                              append_array(append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}), {df}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-5) +
	  integrate_1d(integrand,
                              0,
                              0.5,
                              append_array(append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}), {df}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-5))
    : log(integrate_1d(integrand,
                              dif[n]-0.5,
                              dif[n]+0.5,
                              append_array(append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}), {df}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-5));
//			      integrate_1d_reltol));
  }
  
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] y_rep_original_scale;
  vector[N_games] log_lik;
  real lprior;
  for (n in 1:N_games) {
    y_rep[n] = normal_rng(a[team_1[n]] - a[team_2[n]], sigma_y);
    // log_lik[n] = student_t_lpdf(sqrt_dif[n] | df, a[team_1[n]] - a[team_2[n]], sigma_y) + (dif[n]==0 ? 0 : -log(abs(dif[n]))/2 -log(2));
    log_lik[n] = (dif[n] == 0)
    ? log(integrate_1d(integrand,
                              -0.5,
                              0,
                              append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-6) +
	  integrate_1d(integrand,
                              0,
                              0.5,
                              append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-6))
    : log(integrate_1d(integrand,
                              dif[n]-0.5,
                              dif[n]+0.5,
                              append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-6));
//			      integrate_1d_reltol));
  }
  y_rep_original_scale = y_rep .* abs(y_rep);
  lprior = normal_lpdf(b | 0, 1) +
           normal_lpdf(sigma_a | 0, 1) +
           normal_lpdf(sigma_y | 0, 1);
}
```
"""

# ╔═╡ 5b2467e6-9593-491d-b87a-cba2ad753092
begin
	struct WorldCupSqrtDiscrete
		prior_score::Vector{Float64}
		team_1::Vector{Int}
		team_2::Vector{Int}
	end
	loglik_terms(m::WorldCupSqrtDiscrete, θ) = loglik_sqrt_interval(m, θ, θ.sigma_y)
	(m::WorldCupSqrtDiscrete)(θ) = -dot(θ.alpha, θ.alpha) / 2 - (θ.b^2 + θ.sigma_a^2 + θ.sigma_y^2) / 2 +
		sum(loglik_terms(m, θ))
	m_sqrt_discrete = WorldCupSqrtDiscrete(prior_score, team_1, team_2)
end;

# ╔═╡ 29797f9b-bb1b-480b-994f-e6348f3e5323
md" ###### The six fits, their `log_lik` (`pointwise_loglik`) and PSIS-LOO, and the largest Pareto ``\hat{k}`` of each:"

# ╔═╡ a788bd8f-8106-41b2-9d26-afb339725b0e
begin
	r_discr = dhmc_sample(m_discrete, t_wc_z; rng = Xoshiro(1))
	r_cont_midp = dhmc_sample(m_continuous_midpoint_ll, t_wc_y; rng = Xoshiro(1))
	r_cont = dhmc_sample(m_continuous, t_wc_y; rng = Xoshiro(2))
	r_sqrt_cont_noj = dhmc_sample(m_sqrt_continuous_nojacobian, t_wc_y; rng = Xoshiro(1))
	r_sqrt_cont = dhmc_sample(m_sqrt_continuous, t_wc_y; rng = Xoshiro(2))
	r_sqrt_discr = dhmc_sample(m_sqrt_discrete, t_wc_y; rng = Xoshiro(1))
	lls = Dict(
		"discr" => pointwise_loglik(θ -> loglik_terms(m_discrete, θ), r_discr),
		"cont_midp" => pointwise_loglik(θ -> loglik_midpoint(m_continuous_midpoint_ll, θ), r_cont_midp),
		"cont" => pointwise_loglik(θ -> loglik_interval(m_continuous, θ), r_cont),
		"sqrt_cont_noj" => pointwise_loglik(θ -> loglik_midpoint(m_sqrt_continuous_nojacobian, θ), r_sqrt_cont_noj),
		"sqrt_cont" => pointwise_loglik(θ -> loglik_sqrt_interval(m_sqrt_continuous, θ), r_sqrt_cont),
		"sqrt_discr" => pointwise_loglik(θ -> loglik_terms(m_sqrt_discrete, θ), r_sqrt_discr))
	loos = Dict(n => psisloo(ll) for (n, ll) in lls)
	(max_k = Dict(n => round(maximum(l[3]); digits = 2) for (n, l) in loos),)
end

# ╔═╡ 5a681d65-18a9-4468-8ad7-c44a07e3cf89
md" Without the Jacobian and the integration over the rounding interval the comparison favors the square-root model:"

# ╔═╡ 83d06bce-a30a-4936-afae-23bafa938f43
loo_compare(["Continuous, normal, sqrt diff, midpoint log_lik, no Jacobian" => loos["sqrt_cont_noj"][2],
	"Continuous, normal, diff, midpoint log_lik" => loos["cont_midp"][2]])

# ╔═╡ e9db6047-2848-4639-8682-e4a44a2c1052
md" The book: ``-31.9`` (se 4.7) for the model on the original scale. With proper `log_lik` computations:"

# ╔═╡ 87e1bc20-83a2-4d6d-9c1a-cdce5e246a74
loo_compare(["Continuous, normal, diff, proper log_lik" => loos["cont"][2],
	"Discrete, latent normal, diff, proper log_lik" => loos["discr"][2],
	"Continuous, normal, sqrt diff, proper log_lik, Jacobian" => loos["sqrt_cont"][2],
	"Discrete, latent normal, sqrt diff, proper log_lik, Jacobian" => loos["sqrt_discr"][2]])

# ╔═╡ af520348-8be7-4166-a65d-6cb6480c2671
md"
The book: ``-0.5`` (0.5), ``-7.6`` (5.2) and ``-8.4`` (5.2). Taking the square root makes the predictions worse, and the continuous and discrete models do not differ. The midpoint and integrated `log_lik` of the continuous model on the original scale are nearly the same:
"

# ╔═╡ afb8fd04-999e-4536-8a24-77e06ab0533c
loo_compare(["Discrete model" => loos["discr"][2], "Continuous + midpoint log_lik" => loos["cont_midp"][2], "Continuous model" => loos["cont"][2]])

# ╔═╡ 0c525a70-0465-4cb2-aa9e-fdca4f4444a6
md"
#### LOO-PIT of the discrete model and the continuous square-root model

Randomized PIT values for discrete predictions, ``\Pr(y^{\text{rep}} < y) + U \Pr(y^{\text{rep}} = y)`` with LOO weights, as ECDF differences with a 95% simultaneous band. The square-root model's continuous replications are rounded to integers on the original scale.
"

# ╔═╡ c5b8d921-dcb9-4e46-9c4b-7e123c4ea43e
let rng = Xoshiro(2)
	function loo_pit_discrete(yrep, y, ll)
		w = psis_weights(ll)[1]
		[sum(w[:, i] .* (yrep[:, i] .< y[i])) + rand(rng) * sum(w[:, i] .* (yrep[:, i] .== y[i])) for i in eachindex(y)]
	end
	yrep_discr = draws_gq(θ -> yrep_discrete(m_discrete, θ, rng), r_discr)
	yrep_sqrt_cont = draws_gq(θ -> (y = yrep_normal(m_sqrt_continuous, θ, rng); y .* abs.(y)), r_sqrt_cont)
	z, lo, hi = pit_ecdf_band(64)
	f = Figure(; size = (1000, 380))
	for (c, (label, yrep, ll)) in enumerate([("Discrete, latent normal", yrep_discr, lls["discr"]),
			("Continuous, sqrt diff", yrep_sqrt_cont, lls["sqrt_cont"])])
		pit = sort(loo_pit_discrete(round.(yrep), dif, ll))
		ax = Axis(f[1, c]; title = label, xlabel = "LOO-PIT", ylabel = "ECDF difference")
		band!(ax, z, lo .- z, hi .- z; color = (:steelblue, 0.25))
		lines!(ax, z, [count(<=(zi), pit) / 64 for zi in z] .- z; color = :black)
	end
	f
end

# ╔═╡ f75682ee-3bbc-4ef7-94aa-b09a99bb6743
md"""
### Predictive performance of discrete models

The exponentiated mean pointwise elpd is the geometric mean probability of predicting a left-out score differential exactly. Four discrete models: pooled (no teams, no prior score), hierarchical without prior score, prior score only, and hierarchical with prior score.

###### The DynamicHMC translation (cell below): `WorldCupPooled`, one normal distribution for all score differentials, discretized.

The Stan program (`stan_discrete_pooled`):
```stan
data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
}
transformed data {
  vector[N_games] dif = score_1 - score_2;
}
parameters {
  real mu_z;
  real<lower=0> sigma_z;
}
model {
  mu_z ~ normal(0, 1);
  sigma_z ~ normal(0, 1);
  for (n in 1:N_games) {
    target += log_diff_exp(normal_lcdf(dif[n]+0.5 | mu_z, sigma_z),
                           normal_lcdf(dif[n]-0.5 | mu_z, sigma_z));
  }
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] z_rep;
  vector[N_games] log_lik;
  for (n in 1:N_games) {
    z_rep[n] = normal_rng(mu_z, sigma_z);
    y_rep[n] = round(z_rep[n]);
    log_lik[n] = log_diff_exp(normal_lcdf(dif[n]+0.5 | mu_z, sigma_z), normal_lcdf(dif[n]-0.5 | mu_z, sigma_z));
  }
}
```
"""

# ╔═╡ e2f1bee8-d9e3-4b23-bbf5-ce30719b8530
begin
	struct WorldCupPooled
		dif::Vector{Float64}
	end
	loglik_terms(m::WorldCupPooled, θ) = [normal_interval_lpdf(d - 0.5, d + 0.5, θ.mu_z, θ.sigma_z) for d in m.dif]
	(m::WorldCupPooled)(θ) = -(θ.mu_z^2 + θ.sigma_z^2) / 2 + sum(loglik_terms(m, θ))
	t_pooled = as((mu_z = asℝ, sigma_z = asℝ₊))
	m_discrete_pooled = WorldCupPooled(Float64.(dif))
end;

# ╔═╡ 10ac6953-51ef-4b3a-97b3-c16b5c392993
md"""
###### The DynamicHMC translation (cell below): `WorldCupNoPower`, the hierarchical discrete model with ``a = \sigma_a \alpha`` (no prior scores); `wc_post` needs a `b`, so its draws get ``a`` from `nopower_post`.

The Stan program (`stan_discrete_nopower`):
```stan
data {
  int N_teams;
  int N_games;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
}
transformed data {
  vector[N_games] dif = score_1 - score_2;
}
parameters {
  vector[N_teams] alpha;
  real<lower=0> sigma_a;
  real<lower=0> sigma_z;
}
transformed parameters {
  vector[N_teams] a = sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
  sigma_a ~ normal(0, 1);
  sigma_z ~ normal(0, 1);
  for (n in 1:N_games) {
    target += log_diff_exp(normal_lcdf(dif[n]+0.5 | a[team_1[n]] - a[team_2[n]], sigma_z),
                           normal_lcdf(dif[n]-0.5 | a[team_1[n]] - a[team_2[n]], sigma_z));
  }
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] z_rep;
  vector[N_games] log_lik;
  for (n in 1:N_games) {
    real a_dif_n = a[team_1[n]] - a[team_2[n]];
    z_rep[n] = normal_rng(a_dif_n, sigma_z);
    y_rep[n] = round(z_rep[n]);
    log_lik[n] = log_diff_exp(normal_lcdf(dif[n]+0.5 | a_dif_n, sigma_z),
                              normal_lcdf(dif[n]-0.5 | a_dif_n, sigma_z));
  }
}
```
"""

# ╔═╡ 248fc428-16ec-4825-95af-ad25a5097859
begin
	struct WorldCupNoPower
		team_1::Vector{Int}
		team_2::Vector{Int}
		dif::Vector{Float64}
	end
	function loglik_terms(m::WorldCupNoPower, θ)
		a = θ.sigma_a .* θ.alpha
		[normal_interval_lpdf(m.dif[i] - 0.5, m.dif[i] + 0.5, a[m.team_1[i]] - a[m.team_2[i]], θ.sigma_z)
			for i in eachindex(m.dif)]
	end
	(m::WorldCupNoPower)(θ) = -dot(θ.alpha, θ.alpha) / 2 - (θ.sigma_a^2 + θ.sigma_z^2) / 2 + sum(loglik_terms(m, θ))
	t_nopower = as((alpha = as(Vector, length(prior_score)), sigma_a = asℝ₊, sigma_z = asℝ₊))
	function nopower_post(r)
		post = posterior_df(r)
		for j in eachindex(prior_score)
			post[!, "a.$j"] = post.sigma_a .* post[!, "alpha.$j"]
		end
		post
	end
	m_discrete_nopower = WorldCupNoPower(team_1, team_2, Float64.(dif))
end;

# ╔═╡ dc6833de-a606-42ff-b94a-873a00b3f2d4
md"""
###### The DynamicHMC translation (cell below): `WorldCupPowerOnly`, abilities ``a = b_0 + b \cdot \text{prior\_score}`` (``b_0`` cancels in the differences and is identified by its prior only).

The Stan program (`stan_discrete_poweronly`):
```stan
data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
}
transformed data {
  vector[N_games] dif = score_1 - score_2;
}
parameters {
  real b0;
  real b;
  real<lower=0> sigma_z;
}
transformed parameters {
  vector[N_teams] a = b0 + b * prior_score;
}
model {
  b0 ~ normal(0, 1);
  b ~ normal(0, 1);
  sigma_z ~ normal(0, 1);
  for (n in 1:N_games) {
    target += log_diff_exp(normal_lcdf(dif[n]+0.5 | a[team_1[n]] - a[team_2[n]], sigma_z),
                           normal_lcdf(dif[n]-0.5 | a[team_1[n]] - a[team_2[n]], sigma_z));
  }
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] z_rep;
  vector[N_games] log_lik;
  for (n in 1:N_games) {
    z_rep[n] = normal_rng(a[team_1[n]] - a[team_2[n]], sigma_z);
    y_rep[n] = round(z_rep[n]);
    log_lik[n] = log_diff_exp(normal_lcdf(dif[n]+0.5 | a[team_1[n]] - a[team_2[n]], sigma_z), normal_lcdf(dif[n]-0.5 | a[team_1[n]] - a[team_2[n]], sigma_z));
  }
}
```
"""

# ╔═╡ 81e906b2-4bf3-4601-bc2d-f5f675a6ff21
begin
	struct WorldCupPowerOnly
		prior_score::Vector{Float64}
		team_1::Vector{Int}
		team_2::Vector{Int}
		dif::Vector{Float64}
	end
	function loglik_terms(m::WorldCupPowerOnly, θ)
		a = θ.b0 .+ θ.b .* m.prior_score
		[normal_interval_lpdf(m.dif[i] - 0.5, m.dif[i] + 0.5, a[m.team_1[i]] - a[m.team_2[i]], θ.sigma_z)
			for i in eachindex(m.dif)]
	end
	(m::WorldCupPowerOnly)(θ) = -(θ.b0^2 + θ.b^2 + θ.sigma_z^2) / 2 + sum(loglik_terms(m, θ))
	t_poweronly = as((b0 = asℝ, b = asℝ, sigma_z = asℝ₊))
	m_discrete_poweronly = WorldCupPowerOnly(prior_score, team_1, team_2, Float64.(dif))
end;

# ╔═╡ 906d856e-2f9e-41a3-8b84-241d520b6d7f
begin
	r_poweronly = dhmc_sample(m_discrete_poweronly, t_poweronly; rng = Xoshiro(1))
	r_nopower = dhmc_sample(m_discrete_nopower, t_nopower; rng = Xoshiro(1))
	r_pooled = dhmc_sample(m_discrete_pooled, t_pooled; rng = Xoshiro(1))
	loos_d = ["Hier. w power score" => loos["discr"][2],
		"Power score only" => psisloo(pointwise_loglik(θ -> loglik_terms(m_discrete_poweronly, θ), r_poweronly))[2],
		"Hier. w/o power score" => psisloo(pointwise_loglik(θ -> loglik_terms(m_discrete_nopower, θ), r_nopower))[2],
		"Pooled w/o power score" => psisloo(pointwise_loglik(θ -> loglik_terms(m_discrete_pooled, θ), r_pooled))[2]]
	(mean_probability = DataFrame(model = first.(loos_d), probability = [exp(mean(l)) for l in last.(loos_d)]),
	 comparison = loo_compare(loos_d))
end

# ╔═╡ 54c6322c-187f-4a2a-b5f5-d2de137e04f1
md"""
The book: 0.125 for the pooled model, 0.135 hierarchical without prior score, 0.14 with the prior score only, and 0.143 combining both. Some improvement, but much randomness remains in the exact score differential.

### Bivariate Poisson and Poisson difference models

Models for the two scores with attack and defense abilities (bivariate Poisson, with a parameter ``\lambda_3`` for the dependence between the scores, `log_lik` for the score differential) and for the score differential directly (Poisson difference, Skellam).

###### The DynamicHMC translation (cell below): `bivariate_poisson_log_lpmf` as in the program's `functions` block, with the log-sum-exp accumulated term by term (`logaddexp`) and ``\log(r!)`` as `log(factorial(r))` (the scores are small integers). The Poisson difference probability of the `generated quantities` (the Skellam distribution) is `poisson_difference_lpmf(k, log_l1, log_l2)`, the program's formula ``-(l_1 + l_2) + (\log l_1 - \log l_2) k / 2 + \log I_k(2\sqrt{l_1 l_2})``, with `besseli` of SpecialFunctions.jl (through Distributions.jl, which uses it; ``I_{-k} = I_k``). Distributions.jl's `Skellam` gives the same values, but its argument check fails when `exp` underflows to 0 during warmup. As in the program, its `log_lik` leaves the intercept `a` out of `l1` and `l2`. `bipois_post` adds the transformed parameters `o` and `d`. Stan's `Sample(delta = 0.95)` becomes `DualAveraging(δ = 0.95)` (`delta_95` below).

The Stan program (`stan_bivariate_poisson`):
```stan
functions {
 real bivariate_poisson_log_lpmf_(int score1, int score2,
                                  real log_lambda_1, real log_lambda_2, real log_lambda_3) {
    // bivariate Poisson with lambda_3 presenting the correlation
    // e.g. Karlis and Ntzoufras (2003). Analysis of sports data by using bivariate Poisson models
    int m = min(score1, score2);
    vector[m + 1] log_terms;
    for (z in 0 : m) {
      int r1 = score1 - z;
      int r2 = score2 - z;
      log_terms[z + 1] = r1 * log_lambda_1 - lgamma(r1 + 1)
                         + r2 * log_lambda_2 - lgamma(r2 + 1)
                         + z * log_lambda_3 - lgamma(z + 1);
    }
    return -exp(log_lambda_1) - exp(log_lambda_2) - exp(log_lambda_3) + log_sum_exp(log_terms);
}
  real bivariate_poisson_log_lpmf(array[,] int score,
                                  vector log_lambda_1, vector log_lambda_2, real log_lambda_3) {
    // bivariate Poisson lpmf for array[2,N] scores
    array[2] int score_dims = dims(score);
    real total = 0;
    for (i in 1:score_dims[2]) {
      total += bivariate_poisson_log_lpmf_(score[1,i], score[2,i],
                                           log_lambda_1[i], log_lambda_2[i], log_lambda_3);
    }
    return total;
  }
  real bivariate_poisson_log_lpmf(array[] int score,
                                  real log_lambda_1, real log_lambda_2, real log_lambda_3) {
    // bivariate Poisson lpmf for array[2] scores
    return bivariate_poisson_log_lpmf_(score[1], score[2],
                                       log_lambda_1, log_lambda_2, log_lambda_3);
  }
}
data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  array[N_games] int score_1;
  array[N_games] int score_2;
}
parameters {
  vector[N_teams] z_o;
  vector[N_teams] z_d;
  real a;
  real b_o;
  real b_d;
  real c;
  real<lower=0> sigma_o;
  real<lower=0> sigma_d;
}
transformed parameters {
  vector[N_teams] o = b_o * prior_score + sigma_o * z_o;
  vector[N_teams] d = b_d * prior_score + sigma_d * z_d;
}
model {
  z_o ~ normal(0, 1);
  z_d ~ normal(0, 1);
  b_o ~ normal(0, 1);
  b_d ~ normal(0, 1);
  a ~ normal(0, 1);
  // prior centered on 1991–1992 Italian serie A data estimate as reported by
  // Karlis and Ntzoufras (2003) and very wide prior around.
  c ~ normal(-1.5, 20);
  sigma_o ~ normal(0, 1);
  sigma_d ~ normal(0, 1);
  {score_1, score_2} ~ bivariate_poisson_log(a + o[team_1] + d[team_2],
                                             a + o[team_2] + d[team_1],
					     c);
}
generated quantities {
  array[N_games] int y_rep;
  array[N_games] int score_1_rep;
  array[N_games] int score_2_rep;
  vector[N_games] log_lik;
  vector[N_games] log_lik2;
  for (n in 1:N_games) {
    int score_c = poisson_log_rng(c);
    score_1_rep[n] = poisson_log_rng(a + o[team_1[n]] + d[team_2[n]]) + score_c;
    score_2_rep[n] = poisson_log_rng(a + o[team_2[n]] + d[team_1[n]]) + score_c;
    y_rep[n] = score_1_rep[n] - score_2_rep[n];
    // log probability using the bivariate Poisson lpmf
    log_lik2[n] = bivariate_poisson_log_lpmf({score_1[n], score_2[n]} |
                                        a + o[team_1[n]] + d[team_2[n]],
                                        a + o[team_2[n]] + d[team_1[n]],
					c);
    // log probability using the Poisson difference lpmf
    // note that lambda3 cancels out in the difference
    int dif = score_1[n] - score_2[n];
    real l1 = exp(o[team_1[n]] + d[team_2[n]]);
    real l2 = exp(o[team_2[n]] + d[team_1[n]]);
    log_lik[n] = -(l1 + l2) + (log(l1) - log(l2))*(dif/2.0) +
                 log(modified_bessel_first_kind(dif, 2.0*sqrt(l1*l2)));
  }
}
```
"""

# ╔═╡ 560cdc54-61fe-4781-a0c4-e37b9ba12355
begin
	poisson_difference_lpmf(k, log_l1, log_l2) = -(exp(log_l1) + exp(log_l2)) + (log_l1 - log_l2) * k / 2 +
		log(Distributions.SpecialFunctions.besseli(abs(k), 2 * exp((log_l1 + log_l2) / 2)))
	function bivariate_poisson_log_lpmf(score1, score2, log_lambda_1, log_lambda_2, log_lambda_3)
		lse = zero(log_lambda_1)
		for z in 0:min(score1, score2)
			r1, r2 = score1 - z, score2 - z
			term = r1 * log_lambda_1 - log(factorial(r1)) + r2 * log_lambda_2 - log(factorial(r2)) +
				z * log_lambda_3 - log(factorial(z))
			lse = z == 0 ? term : logaddexp(lse, term)
		end
		-exp(log_lambda_1) - exp(log_lambda_2) - exp(log_lambda_3) + lse
	end
	struct WorldCupBivariatePoisson
		prior_score::Vector{Float64}
		team_1::Vector{Int}
		team_2::Vector{Int}
		score_1::Vector{Int}
		score_2::Vector{Int}
	end
	function (m::WorldCupBivariatePoisson)(θ)
		(; z_o, z_d, a, b_o, b_d, c, sigma_o, sigma_d) = θ
		o = b_o .* m.prior_score .+ sigma_o .* z_o
		d = b_d .* m.prior_score .+ sigma_d .* z_d
		lp = -(dot(z_o, z_o) + dot(z_d, z_d) + b_o^2 + b_d^2 + a^2 + sigma_o^2 + sigma_d^2) / 2 - ((c + 1.5) / 20)^2 / 2
		for i in eachindex(m.score_1)
			j1, j2 = m.team_1[i], m.team_2[i]
			lp += bivariate_poisson_log_lpmf(m.score_1[i], m.score_2[i], a + o[j1] + d[j2], a + o[j2] + d[j1], c)
		end
		lp
	end
	# generated quantities: log_lik, the Poisson difference log probability of the score differential
	function loglik_terms(m::WorldCupBivariatePoisson, θ)
		o = θ.b_o .* m.prior_score .+ θ.sigma_o .* θ.z_o
		d = θ.b_d .* m.prior_score .+ θ.sigma_d .* θ.z_d
		[poisson_difference_lpmf(m.score_1[i] - m.score_2[i], o[m.team_1[i]] + d[m.team_2[i]], o[m.team_2[i]] + d[m.team_1[i]])
			for i in eachindex(m.score_1)]
	end
	t_bipois = as((z_o = as(Vector, length(prior_score)), z_d = as(Vector, length(prior_score)), a = asℝ, b_o = asℝ,
		b_d = asℝ, c = asℝ, sigma_o = asℝ₊, sigma_d = asℝ₊))
	function bipois_post(r)
		post = posterior_df(r)
		for j in eachindex(prior_score)
			post[!, "o.$j"] = post.b_o .* prior_score[j] .+ post.sigma_o .* post[!, "z_o.$j"]
			post[!, "d.$j"] = post.b_d .* prior_score[j] .+ post.sigma_d .* post[!, "z_d.$j"]
		end
		post
	end
	delta_95 = default_warmup_stages(; stepsize_adaptation = DualAveraging(δ = 0.95))
	m_bivariate_poisson = WorldCupBivariatePoisson(prior_score, team_1, team_2, games.score1, games.score2)
end;

# ╔═╡ f92ffc31-51e4-4018-bb00-a367fdadcaf7
md"""
###### The DynamicHMC translation (cell below): `WorldCupPoissonDifference`, with the Poisson difference log probability of each score differential (`poisson_difference_lpmf`), ``l_1 = e^{a_{j_1} - a_{j_2}}`` and ``l_2 = 1 / l_1``.

The Stan program (`stan_poisson_difference`):
```stan
data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
}
transformed data {
  vector[N_games] dif = score_1 - score_2;
}
parameters {
  vector[N_teams] alpha;
  real b;
  real<lower=0> sigma_a;
}
transformed parameters {
  vector[N_teams] a = b * prior_score + sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
  b ~ normal(0, 1);
  sigma_a ~ normal(0, 1);
  for (n in 1:N_games) {
    // log probability using the Poisson difference lpmf
    // e.g. Karlis and Ntzoufras (2003). Analysis of sports data by using bivariate Poisson models
    real l1 = exp(a[team_1[n]] - a[team_2[n]]);
    real l2 = exp(a[team_2[n]] - a[team_1[n]]);
    target += -(l1 + l2) + (log(l1) - log(l2))*(dif[n]/2.0) +
      log(modified_bessel_first_kind(to_int(dif[n]), 2.0*sqrt(l1*l2)));
  }
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] log_lik;
  for (n in 1:N_games) {
    int score_1_rep = poisson_log_rng(a[team_1[n]] - a[team_2[n]]);
    int score_2_rep = poisson_log_rng(a[team_2[n]] - a[team_1[n]]);
    y_rep[n] = score_1_rep - score_2_rep;
    // log probability using the Poisson difference lpmf
    // e.g. Karlis and Ntzoufras (2003). Analysis of sports data by using bivariate Poisson models
    real l1 = exp(a[team_1[n]] - a[team_2[n]]);
    real l2 = exp(a[team_2[n]] - a[team_1[n]]);
    log_lik[n] = -(l1 + l2) + (log(l1) - log(l2))*(dif[n]/2.0) +
      log(modified_bessel_first_kind(to_int(dif[n]), 2.0*sqrt(l1*l2)));
  }
}
```
"""

# ╔═╡ ce8cb791-951c-4a6d-bfed-73464e69a096
begin
	struct WorldCupPoissonDifference
		prior_score::Vector{Float64}
		team_1::Vector{Int}
		team_2::Vector{Int}
		dif::Vector{Int}
	end
	function loglik_terms(m::WorldCupPoissonDifference, θ)
		a = ability(m, θ)
		[poisson_difference_lpmf(m.dif[i], a[m.team_1[i]] - a[m.team_2[i]], a[m.team_2[i]] - a[m.team_1[i]])
			for i in eachindex(m.dif)]
	end
	(m::WorldCupPoissonDifference)(θ) = -(dot(θ.alpha, θ.alpha) + θ.b^2 + θ.sigma_a^2) / 2 + sum(loglik_terms(m, θ))
	t_poisdif = as((alpha = as(Vector, length(prior_score)), b = asℝ, sigma_a = asℝ₊))
	m_poisson_difference = WorldCupPoissonDifference(prior_score, team_1, team_2, dif)
end;

# ╔═╡ a882d2bd-dcab-4035-aa87-99f55e0d4ea5
begin
	r_bipois = dhmc_sample(m_bivariate_poisson, t_bipois; rng = Xoshiro(1), warmup_stages = delta_95)
	post_bipois = bipois_post(r_bipois)
	r_poisdif = dhmc_sample(m_poisson_difference, t_poisdif; rng = Xoshiro(1))
	(bivariate_poisson = filter(r -> r.parameters in ["a", "c", "b_o", "b_d", "sigma_o", "sigma_d"], dhmc_summary(r_bipois)),
	 lambda_3 = mean(exp.(post_bipois.c)),
	 comparison = loo_compare(["Discrete" => loos["discr"][2],
		"Bivariate Poisson" => psisloo(pointwise_loglik(θ -> loglik_terms(m_bivariate_poisson, θ), r_bipois))[2],
		"Poisson difference" => psisloo(pointwise_loglik(θ -> loglik_terms(m_poisson_difference, θ), r_poisdif))[2]]))
end

# ╔═╡ db962331-30f2-4800-8d24-862e3f4bd127
md"
As in the book, no clear difference in predictive performance compared to the discretized normal model (here, as with CmdStan, the Poisson difference model is about 2 better, with se 1.6); the dependence ``\lambda_3 \approx 0.1`` between the scores is small. The bivariate Poisson model is the slowest to sample here (about 75 s for the 4 chains, Stan about 45 s): ``c = \log \lambda_3`` has a long left tail under its wide prior.
"

# ╔═╡ 464dae8b-d03a-4de8-bf7b-9b5a4d2f931a
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, and the posterior means of the parameters and transformed parameters compared with those of DynamicHMC (``z`` in the table is the difference in units of Stan's posterior sd). Set `BWP_STAN=true` (and have a CmdStan installation) to run this section. `stan_sqrt_discrete` computes `integrate_1d` in its model block and takes much longer than the others; on Linux `integrate_1d` in its generated quantities can throw, which ends a chain (`throw_on_error = false` keeps the result)."

# ╔═╡ f738bf91-2e2f-4613-b778-febde5593b7b
stan_discrete = "
data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
}
transformed data {
  vector[N_games] dif = score_1 - score_2;
}
parameters {
  vector[N_teams] alpha;
  real b;
  real<lower=0> sigma_a;
  real<lower=0> sigma_z;
}
transformed parameters {
  vector[N_teams] a = b * prior_score + sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
  b ~ normal(0, 1);
  sigma_a ~ normal(0, 1);
  sigma_z ~ normal(0, 1);
  for (n in 1:N_games) {
    target += log_diff_exp(normal_lcdf(dif[n]+0.5 | a[team_1[n]] - a[team_2[n]], sigma_z),
                           normal_lcdf(dif[n]-0.5 | a[team_1[n]] - a[team_2[n]], sigma_z));
  }
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] z_rep;
  vector[N_games] log_lik;
  for (n in 1:N_games) {
    z_rep[n] = normal_rng(a[team_1[n]] - a[team_2[n]], sigma_z);
    y_rep[n] = round(z_rep[n]);
    log_lik[n] = log_diff_exp(normal_lcdf(dif[n]+0.5 | a[team_1[n]] - a[team_2[n]], sigma_z), normal_lcdf(dif[n]-0.5 | a[team_1[n]] - a[team_2[n]], sigma_z));
  }
}
";

# ╔═╡ 38067ed8-07d8-4bc7-8bab-8486610e8fda
stan_continuous_midpoint_ll = "
data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
}
transformed data {
  vector[N_games] dif = score_1 - score_2;
}
parameters {
  vector[N_teams] alpha;
  real b;
  real<lower=0> sigma_a;
  real<lower=0> sigma_y;
}
transformed parameters {
  vector[N_teams] a = b * prior_score + sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
  b ~ normal(0, 1);
  sigma_a ~ normal(0, 1);
  sigma_y ~ normal(0, 1);
  dif ~ normal(a[team_1] - a[team_2], sigma_y);
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] log_lik;
  for (n in 1:N_games) {
    y_rep[n] = normal_rng(a[team_1[n]] - a[team_2[n]], sigma_y);
    log_lik[n] = normal_lpdf(dif[n] | a[team_1[n]] - a[team_2[n]], sigma_y);
  }
}
";

# ╔═╡ 47328ff0-a5a5-435c-8a6d-a7f3ef8c7926
stan_continuous = "
data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
}
transformed data {
  vector[N_games] dif = score_1 - score_2;
}
parameters {
  vector[N_teams] alpha;     // latent team abilities
  real b;                    // prior weight
  real<lower=0> sigma_a;     // scale of ability prior distribution
  real<lower=0> sigma_y;     // scale of score difference distribution
}
transformed parameters {
  // team abilities as weighted sum of prior score and latent team ability
  vector[N_teams] a = b * prior_score + sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
  b ~ normal(0, 1);
  sigma_a ~ normal(0, 1);
  sigma_y ~ normal(0, 1);
  dif ~ normal(a[team_1] - a[team_2], sigma_y);
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] log_lik;
  for (n in 1:N_games) {
    y_rep[n] = normal_rng(a[team_1[n]] - a[team_2[n]], sigma_y);
    log_lik[n] = log_diff_exp(normal_lcdf(dif[n]+0.5 | a[team_1[n]] - a[team_2[n]], sigma_y), normal_lcdf(dif[n]-0.5 | a[team_1[n]] - a[team_2[n]], sigma_y));
  }
}
";

# ╔═╡ 726f7453-3315-4f54-aa91-20b323886529
stan_sqrt_continuous_nojacobian = "
/* The error in the transformed data block has been fixed */
data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
  real df;
}
transformed data {
  vector[N_games] dif = score_1 - score_2;
  vector[N_games] sqrt_dif;
  for (i in 1:N_games){
    sqrt_dif[i] = 2 * (step(dif[i]) - 0.5) * sqrt(abs(dif[i]));
  }
}
parameters {
  vector[N_teams] alpha;
  real b;
  real<lower=0> sigma_a;
  real<lower=0> sigma_y;
}
transformed parameters {
  vector[N_teams] a = b * prior_score + sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
  b ~ normal(0, 1);
  sigma_a ~ normal(0, 1);
  sigma_y ~ normal(0, 1);
  sqrt_dif ~ normal(a[team_1] - a[team_2], sigma_y);
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] y_rep_original_scale;
  vector[N_games] log_lik;
  real lprior;
  for (n in 1:N_games) {
    y_rep[n] = normal_rng(a[team_1[n]] - a[team_2[n]], sigma_y);
    log_lik[n] = normal_lpdf(sqrt_dif[n] | a[team_1[n]] - a[team_2[n]], sigma_y);
  }
  y_rep_original_scale = y_rep .* abs(y_rep);
  lprior = normal_lpdf(b | 0, 1) +
           normal_lpdf(sigma_a | 0, 1) +
           normal_lpdf(sigma_y | 0, 1);
  real round15 = round(1.5);
  real round25 = round(2.5);
}
";

# ╔═╡ 534f859d-aaeb-4eaa-b1bf-d1854286f2d1
stan_sqrt_continuous = "
/* The error in the transformed data block has been fixed */
functions {
  real integrand(real z, real notused, array[] real theta,
               array[] real X_i, array[] int y_i) {
    real sigma_y = theta[1];
    real a_diff = theta[2];
    real sqrt_z = 2 * (step(z) - 0.5) * sqrt(abs(z));
    real p = exp(normal_lpdf(sqrt_z | a_diff, sigma_y) - log(abs(z))/2 -log(2));
    return (is_inf(p) || is_nan(p)) ? 0 : p;
  }
}

data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
  real df;
}
transformed data {
  vector[N_games] dif = score_1 - score_2;
  vector[N_games] sqrt_dif;
  for (i in 1:N_games){
    sqrt_dif[i] = 2 * (step(dif[i]) - 0.5) * sqrt(abs(dif[i]));
  }
}
parameters {
  vector[N_teams] alpha;
  real b;
  real<lower=0> sigma_a;
  real<lower=0> sigma_y;
}
transformed parameters {
  vector[N_teams] a = b * prior_score + sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
  b ~ normal(0, 1);
  sigma_a ~ normal(0, 1);
  sigma_y ~ normal(0, 1);
  sqrt_dif ~ normal(a[team_1] - a[team_2], sigma_y);
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] y_rep_original_scale;
  vector[N_games] log_lik;
  real lprior;
  for (n in 1:N_games) {
    y_rep[n] = normal_rng(a[team_1[n]] - a[team_2[n]], sigma_y);
    log_lik[n] = (dif[n] == 0)
    ? log(integrate_1d(integrand,
                              -0.5,
                              0,
                              append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-6) +
	  integrate_1d(integrand,
                              0,
                              0.5,
                              append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-6))
    : log(integrate_1d(integrand,
                              dif[n]-0.5,
                              dif[n]+0.5,
                              append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-6));
  }
  y_rep_original_scale = y_rep .* abs(y_rep);
  lprior = normal_lpdf(b | 0, 1) +
           normal_lpdf(sigma_a | 0, 1) +
           normal_lpdf(sigma_y | 0, 1);
}
";

# ╔═╡ ed7eb822-3236-4c6a-9132-83dd756a4c86
stan_sqrt_discrete = "
/* The error in the transformed data block has been fixed */
functions {
  real integrand(real z, real notused, array[] real theta,
               array[] real X_i, array[] int y_i) {
    real sigma_y = theta[1];
    real a_diff = theta[2];
    real sqrt_z = 2 * (step(z) - 0.5) * sqrt(abs(z));
    real p = exp(normal_lpdf(sqrt_z | a_diff, sigma_y) - log(abs(z))/2 -log(2));
    return (is_inf(p) || is_nan(p)) ? 0 : p;
  }
}

data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
  real df;
}
transformed data {
  vector[N_games] dif = score_1 - score_2;
  vector[N_games] sqrt_dif;
  for (i in 1:N_games){
    sqrt_dif[i] = 2 * (step(dif[i]) - 0.5) * sqrt(abs(dif[i]));
  }
}
parameters {
  vector[N_teams] alpha;
  real b;
  real<lower=0> sigma_a;
  real<lower=0> sigma_y;
}
transformed parameters {
  vector[N_teams] a = b * prior_score + sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
  b ~ normal(0, 1);
  sigma_a ~ normal(0, 1);
  sigma_y ~ normal(0, 1);
  for (n in 1:N_games) {
    target += (dif[n] == 0)
    ? log(integrate_1d(integrand,
                              -0.5,
                              0,
                              append_array(append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}), {df}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-5) +
	  integrate_1d(integrand,
                              0,
                              0.5,
                              append_array(append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}), {df}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-5))
    : log(integrate_1d(integrand,
                              dif[n]-0.5,
                              dif[n]+0.5,
                              append_array(append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}), {df}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-5));
//			      integrate_1d_reltol));
  }
  
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] y_rep_original_scale;
  vector[N_games] log_lik;
  real lprior;
  for (n in 1:N_games) {
    y_rep[n] = normal_rng(a[team_1[n]] - a[team_2[n]], sigma_y);
    // log_lik[n] = student_t_lpdf(sqrt_dif[n] | df, a[team_1[n]] - a[team_2[n]], sigma_y) + (dif[n]==0 ? 0 : -log(abs(dif[n]))/2 -log(2));
    log_lik[n] = (dif[n] == 0)
    ? log(integrate_1d(integrand,
                              -0.5,
                              0,
                              append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-6) +
	  integrate_1d(integrand,
                              0,
                              0.5,
                              append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-6))
    : log(integrate_1d(integrand,
                              dif[n]-0.5,
                              dif[n]+0.5,
                              append_array({sigma_y}, {a[team_1[n]] - a[team_2[n]]}),
			      {0}, // not used, but an empty array not allowed
			      {0}, // not used, but an empty array not allowed
			      1e-6));
//			      integrate_1d_reltol));
  }
  y_rep_original_scale = y_rep .* abs(y_rep);
  lprior = normal_lpdf(b | 0, 1) +
           normal_lpdf(sigma_a | 0, 1) +
           normal_lpdf(sigma_y | 0, 1);
}
";

# ╔═╡ 167b60b8-0f41-4476-8cd0-5a0206c5e533
stan_discrete_pooled = "
data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
}
transformed data {
  vector[N_games] dif = score_1 - score_2;
}
parameters {
  real mu_z;
  real<lower=0> sigma_z;
}
model {
  mu_z ~ normal(0, 1);
  sigma_z ~ normal(0, 1);
  for (n in 1:N_games) {
    target += log_diff_exp(normal_lcdf(dif[n]+0.5 | mu_z, sigma_z),
                           normal_lcdf(dif[n]-0.5 | mu_z, sigma_z));
  }
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] z_rep;
  vector[N_games] log_lik;
  for (n in 1:N_games) {
    z_rep[n] = normal_rng(mu_z, sigma_z);
    y_rep[n] = round(z_rep[n]);
    log_lik[n] = log_diff_exp(normal_lcdf(dif[n]+0.5 | mu_z, sigma_z), normal_lcdf(dif[n]-0.5 | mu_z, sigma_z));
  }
}
";

# ╔═╡ ba839430-641e-4a5f-94bb-82c0b64e2571
stan_discrete_nopower = "
data {
  int N_teams;
  int N_games;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
}
transformed data {
  vector[N_games] dif = score_1 - score_2;
}
parameters {
  vector[N_teams] alpha;
  real<lower=0> sigma_a;
  real<lower=0> sigma_z;
}
transformed parameters {
  vector[N_teams] a = sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
  sigma_a ~ normal(0, 1);
  sigma_z ~ normal(0, 1);
  for (n in 1:N_games) {
    target += log_diff_exp(normal_lcdf(dif[n]+0.5 | a[team_1[n]] - a[team_2[n]], sigma_z),
                           normal_lcdf(dif[n]-0.5 | a[team_1[n]] - a[team_2[n]], sigma_z));
  }
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] z_rep;
  vector[N_games] log_lik;
  for (n in 1:N_games) {
    real a_dif_n = a[team_1[n]] - a[team_2[n]];
    z_rep[n] = normal_rng(a_dif_n, sigma_z);
    y_rep[n] = round(z_rep[n]);
    log_lik[n] = log_diff_exp(normal_lcdf(dif[n]+0.5 | a_dif_n, sigma_z),
                              normal_lcdf(dif[n]-0.5 | a_dif_n, sigma_z));
  }
}
";

# ╔═╡ bc494d6c-b9d0-4eb7-bb5c-0cf0c2677220
stan_discrete_poweronly = "
data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
}
transformed data {
  vector[N_games] dif = score_1 - score_2;
}
parameters {
  real b0;
  real b;
  real<lower=0> sigma_z;
}
transformed parameters {
  vector[N_teams] a = b0 + b * prior_score;
}
model {
  b0 ~ normal(0, 1);
  b ~ normal(0, 1);
  sigma_z ~ normal(0, 1);
  for (n in 1:N_games) {
    target += log_diff_exp(normal_lcdf(dif[n]+0.5 | a[team_1[n]] - a[team_2[n]], sigma_z),
                           normal_lcdf(dif[n]-0.5 | a[team_1[n]] - a[team_2[n]], sigma_z));
  }
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] z_rep;
  vector[N_games] log_lik;
  for (n in 1:N_games) {
    z_rep[n] = normal_rng(a[team_1[n]] - a[team_2[n]], sigma_z);
    y_rep[n] = round(z_rep[n]);
    log_lik[n] = log_diff_exp(normal_lcdf(dif[n]+0.5 | a[team_1[n]] - a[team_2[n]], sigma_z), normal_lcdf(dif[n]-0.5 | a[team_1[n]] - a[team_2[n]], sigma_z));
  }
}
";

# ╔═╡ b615e4a9-a7b1-4835-b23d-d657aa07b09c
stan_bivariate_poisson = "
functions {
 real bivariate_poisson_log_lpmf_(int score1, int score2,
                                  real log_lambda_1, real log_lambda_2, real log_lambda_3) {
    // bivariate Poisson with lambda_3 presenting the correlation
    // e.g. Karlis and Ntzoufras (2003). Analysis of sports data by using bivariate Poisson models
    int m = min(score1, score2);
    vector[m + 1] log_terms;
    for (z in 0 : m) {
      int r1 = score1 - z;
      int r2 = score2 - z;
      log_terms[z + 1] = r1 * log_lambda_1 - lgamma(r1 + 1)
                         + r2 * log_lambda_2 - lgamma(r2 + 1)
                         + z * log_lambda_3 - lgamma(z + 1);
    }
    return -exp(log_lambda_1) - exp(log_lambda_2) - exp(log_lambda_3) + log_sum_exp(log_terms);
}
  real bivariate_poisson_log_lpmf(array[,] int score,
                                  vector log_lambda_1, vector log_lambda_2, real log_lambda_3) {
    // bivariate Poisson lpmf for array[2,N] scores
    array[2] int score_dims = dims(score);
    real total = 0;
    for (i in 1:score_dims[2]) {
      total += bivariate_poisson_log_lpmf_(score[1,i], score[2,i],
                                           log_lambda_1[i], log_lambda_2[i], log_lambda_3);
    }
    return total;
  }
  real bivariate_poisson_log_lpmf(array[] int score,
                                  real log_lambda_1, real log_lambda_2, real log_lambda_3) {
    // bivariate Poisson lpmf for array[2] scores
    return bivariate_poisson_log_lpmf_(score[1], score[2],
                                       log_lambda_1, log_lambda_2, log_lambda_3);
  }
}
data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  array[N_games] int score_1;
  array[N_games] int score_2;
}
parameters {
  vector[N_teams] z_o;
  vector[N_teams] z_d;
  real a;
  real b_o;
  real b_d;
  real c;
  real<lower=0> sigma_o;
  real<lower=0> sigma_d;
}
transformed parameters {
  vector[N_teams] o = b_o * prior_score + sigma_o * z_o;
  vector[N_teams] d = b_d * prior_score + sigma_d * z_d;
}
model {
  z_o ~ normal(0, 1);
  z_d ~ normal(0, 1);
  b_o ~ normal(0, 1);
  b_d ~ normal(0, 1);
  a ~ normal(0, 1);
  // prior centered on 1991–1992 Italian serie A data estimate as reported by
  // Karlis and Ntzoufras (2003) and very wide prior around.
  c ~ normal(-1.5, 20);
  sigma_o ~ normal(0, 1);
  sigma_d ~ normal(0, 1);
  {score_1, score_2} ~ bivariate_poisson_log(a + o[team_1] + d[team_2],
                                             a + o[team_2] + d[team_1],
					     c);
}
generated quantities {
  array[N_games] int y_rep;
  array[N_games] int score_1_rep;
  array[N_games] int score_2_rep;
  vector[N_games] log_lik;
  vector[N_games] log_lik2;
  for (n in 1:N_games) {
    int score_c = poisson_log_rng(c);
    score_1_rep[n] = poisson_log_rng(a + o[team_1[n]] + d[team_2[n]]) + score_c;
    score_2_rep[n] = poisson_log_rng(a + o[team_2[n]] + d[team_1[n]]) + score_c;
    y_rep[n] = score_1_rep[n] - score_2_rep[n];
    // log probability using the bivariate Poisson lpmf
    log_lik2[n] = bivariate_poisson_log_lpmf({score_1[n], score_2[n]} |
                                        a + o[team_1[n]] + d[team_2[n]],
                                        a + o[team_2[n]] + d[team_1[n]],
					c);
    // log probability using the Poisson difference lpmf
    // note that lambda3 cancels out in the difference
    int dif = score_1[n] - score_2[n];
    real l1 = exp(o[team_1[n]] + d[team_2[n]]);
    real l2 = exp(o[team_2[n]] + d[team_1[n]]);
    log_lik[n] = -(l1 + l2) + (log(l1) - log(l2))*(dif/2.0) +
                 log(modified_bessel_first_kind(dif, 2.0*sqrt(l1*l2)));
  }
}
";

# ╔═╡ eb784f44-3247-4c87-bb56-a550fab2a37d
stan_poisson_difference = "
data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
}
transformed data {
  vector[N_games] dif = score_1 - score_2;
}
parameters {
  vector[N_teams] alpha;
  real b;
  real<lower=0> sigma_a;
}
transformed parameters {
  vector[N_teams] a = b * prior_score + sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
  b ~ normal(0, 1);
  sigma_a ~ normal(0, 1);
  for (n in 1:N_games) {
    // log probability using the Poisson difference lpmf
    // e.g. Karlis and Ntzoufras (2003). Analysis of sports data by using bivariate Poisson models
    real l1 = exp(a[team_1[n]] - a[team_2[n]]);
    real l2 = exp(a[team_2[n]] - a[team_1[n]]);
    target += -(l1 + l2) + (log(l1) - log(l2))*(dif[n]/2.0) +
      log(modified_bessel_first_kind(to_int(dif[n]), 2.0*sqrt(l1*l2)));
  }
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] log_lik;
  for (n in 1:N_games) {
    int score_1_rep = poisson_log_rng(a[team_1[n]] - a[team_2[n]]);
    int score_2_rep = poisson_log_rng(a[team_2[n]] - a[team_1[n]]);
    y_rep[n] = score_1_rep - score_2_rep;
    // log probability using the Poisson difference lpmf
    // e.g. Karlis and Ntzoufras (2003). Analysis of sports data by using bivariate Poisson models
    real l1 = exp(a[team_1[n]] - a[team_2[n]]);
    real l2 = exp(a[team_2[n]] - a[team_1[n]]);
    log_lik[n] = -(l1 + l2) + (log(l1) - log(l2))*(dif[n]/2.0) +
      log(modified_bessel_first_kind(to_int(dif[n]), 2.0*sqrt(l1*l2)));
  }
}
";

# ╔═╡ a7521ad3-62d9-4f99-9377-a564eecce456
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ cc7835d3-4c53-4e85-aca1-11a695be5571
if compare_stan
	using CmdStan
end

# ╔═╡ 496f5838-837d-46fd-8c9d-50412b15c4f4
if compare_stan
	begin
		wc_pars = [:alpha, :b, :sigma_a, :sigma_z, :sigma_y, :a]
		res_discrete = compare_with_stan("worldcup_discrete", stan_discrete, wc_data, wc_post(r_discr); seed = 1, params = wc_pars)
		res_continuous_midpoint_ll = compare_with_stan("worldcup_continuous_midpoint_ll", stan_continuous_midpoint_ll, wc_data,
			wc_post(r_cont_midp); seed = 1, params = wc_pars)
		res_continuous = compare_with_stan("worldcup_continuous", stan_continuous, wc_data, wc_post(r_cont); seed = 1, params = wc_pars)
		res_sqrt_continuous_nojacobian = compare_with_stan("worldcup_sqrt_continuous_nojacobian", stan_sqrt_continuous_nojacobian,
			wc_data, wc_post(r_sqrt_cont_noj); seed = 1, params = wc_pars)
		res_sqrt_continuous = compare_with_stan("worldcup_sqrt_continuous", stan_sqrt_continuous, wc_data, wc_post(r_sqrt_cont);
			seed = 1, params = wc_pars)
		res_sqrt_discrete = compare_with_stan("worldcup_sqrt_discrete", stan_sqrt_discrete, wc_data, wc_post(r_sqrt_discr);
			seed = 1, params = wc_pars, throw_on_error = false)
		res_discrete_pooled = compare_with_stan("worldcup_discrete_pooled", stan_discrete_pooled, wc_data, posterior_df(r_pooled); seed = 1)
		res_discrete_nopower = compare_with_stan("worldcup_discrete_nopower", stan_discrete_nopower, wc_data, nopower_post(r_nopower);
			seed = 1, params = [:alpha, :sigma_a, :sigma_z, :a])
		res_discrete_poweronly = compare_with_stan("worldcup_discrete_poweronly", stan_discrete_poweronly, wc_data,
			posterior_df(r_poweronly); seed = 1)
		res_bivariate_poisson = compare_with_stan("worldcup_bivariate_poisson", stan_bivariate_poisson, wc_data, post_bipois;
			method = Sample(; delta = 0.95), seed = 1, params = [:z_o, :z_d, :a, :b_o, :b_d, :c, :sigma_o, :sigma_d, :o, :d])
		res_poisson_difference = compare_with_stan("worldcup_poisson_difference", stan_poisson_difference, wc_data, wc_post(r_poisdif);
			seed = 1, params = [:alpha, :b, :sigma_a, :a])
		stan_comparison = vcat(res_discrete.comparison, res_continuous_midpoint_ll.comparison, res_continuous.comparison,
			res_sqrt_continuous_nojacobian.comparison, res_sqrt_continuous.comparison, res_sqrt_discrete.comparison,
			res_discrete_pooled.comparison, res_discrete_nopower.comparison, res_discrete_poweronly.comparison,
			res_bivariate_poisson.comparison, res_poisson_difference.comparison; cols = :union)
	end
end

# ╔═╡ 46b99f0c-d735-4865-b3d5-19a9469d484d
if compare_stan
	(largest_abs_z = maximum(abs, stan_comparison.z), parameter = stan_comparison[argmax(abs.(stan_comparison.z)), [:model, :parameters]])
end

# ╔═╡ 17f2363d-8f9f-4d38-b5a4-ea5ea1fbfb20
md" ###### The pointwise log likelihoods: Stan's `log_lik` against the Julia functions evaluated at Stan's draws (largest absolute difference). For `stan_sqrt_continuous` and `stan_sqrt_discrete` this compares the closed form with Stan's `integrate_1d`."

# ╔═╡ 922855e8-80f1-442d-9f66-7960559da8a7
if compare_stan
	let
		function stan_draws(fit)
			post = posterior_df(fit)
			[(; alpha = collect(p[["alpha.$j" for j in 1:32]]), b = p.b, sigma_a = p.sigma_a,
				(Symbol(s) => p[s] for s in ("sigma_y", "sigma_z") if s in names(post))...) for p in eachrow(post)]
		end
		ll_stan(fit) = Matrix(select(posterior_df(fit), r"^log_lik\."))
		ll_julia(f, fit) = permutedims(reduce(hcat, [f(θ) for θ in stan_draws(fit)]))
		maxdiff(f, fit) = maximum(abs.(ll_julia(f, fit) .- ll_stan(fit)))
		(discrete = maxdiff(θ -> loglik_terms(m_discrete, θ), res_discrete.fit),
		 continuous_midpoint_ll = maxdiff(θ -> loglik_midpoint(m_continuous_midpoint_ll, θ), res_continuous_midpoint_ll.fit),
		 continuous = maxdiff(θ -> loglik_interval(m_continuous, θ), res_continuous.fit),
		 sqrt_continuous_nojacobian = maxdiff(θ -> loglik_midpoint(m_sqrt_continuous_nojacobian, θ), res_sqrt_continuous_nojacobian.fit),
		 sqrt_continuous = maxdiff(θ -> loglik_sqrt_interval(m_sqrt_continuous, θ), res_sqrt_continuous.fit),
		 sqrt_discrete = maxdiff(θ -> loglik_terms(m_sqrt_discrete, θ), res_sqrt_discrete.fit))
	end
end

# ╔═╡ 0f0910d1-963c-4a81-990d-eef6ea38a9b7
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, including Julia's compilation of the model on its first run), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable it built before)."

# ╔═╡ 059ae051-a590-40e6-ad51-764eccf62cca
if compare_stan
	stan_timing = DataFrame([res_discrete.timing, res_continuous_midpoint_ll.timing, res_continuous.timing,
		res_sqrt_continuous_nojacobian.timing, res_sqrt_continuous.timing, res_sqrt_discrete.timing,
		res_discrete_pooled.timing, res_discrete_nopower.timing, res_discrete_poweronly.timing,
		res_bivariate_poisson.timing, res_poisson_difference.timing])
end

# ╔═╡ Cell order:
# ╠═1bc0f48b-2f58-4b86-8a05-e17ca06858bf
# ╠═4f57f399-d5e0-4024-98e2-e2ec3cc4674c
# ╠═b7be9d64-c2dd-447b-b3b2-8b3848d11616
# ╟─4f3e8c3c-579f-4656-bc50-267273f00152
# ╟─d3d3ba6d-9725-41d8-b1dc-b0e3e9eae42f
# ╠═634b1451-b069-4c76-957b-c2b375359da7
# ╟─60cf868e-3720-4b5b-8a75-2fe6dc803be1
# ╠═ead4004c-dc45-4a30-84cc-cd605aaccfad
# ╠═5981188c-5548-45f0-8d8b-683322def966
# ╟─02087f07-a267-40d7-a2aa-2ae1df7c84e2
# ╠═8bc068c2-aba0-44b5-8b43-f1e3e68007a4
# ╟─6edcf81b-c3ff-4192-a2a8-c08c6bef55be
# ╠═4ae62893-2fbf-4c0d-9aba-cb1bc84ca2fd
# ╟─29a49322-1b86-4213-9f2f-87d1ee4138c8
# ╠═5e97372c-b78a-4894-9095-327596613bcf
# ╟─c6809130-d78a-46fd-b6df-4bdd70df0eb6
# ╠═c25f24e7-7d4a-47b9-94fb-21840d63fce6
# ╟─f526b7ad-9f4f-45c2-8681-2e4dc72be31b
# ╠═bab36098-11a5-4357-a6e4-d9d6fefe79db
# ╟─a26cfbe5-57c9-4179-8a65-4e43b42d7a51
# ╠═24c501eb-0237-4f6a-ba06-7bbf975d0b06
# ╟─632e046c-2180-4c9b-88de-a53116d61e13
# ╠═5b2467e6-9593-491d-b87a-cba2ad753092
# ╟─29797f9b-bb1b-480b-994f-e6348f3e5323
# ╠═a788bd8f-8106-41b2-9d26-afb339725b0e
# ╟─5a681d65-18a9-4468-8ad7-c44a07e3cf89
# ╠═83d06bce-a30a-4936-afae-23bafa938f43
# ╟─e9db6047-2848-4639-8682-e4a44a2c1052
# ╠═87e1bc20-83a2-4d6d-9c1a-cdce5e246a74
# ╟─af520348-8be7-4166-a65d-6cb6480c2671
# ╠═afb8fd04-999e-4536-8a24-77e06ab0533c
# ╟─0c525a70-0465-4cb2-aa9e-fdca4f4444a6
# ╠═c5b8d921-dcb9-4e46-9c4b-7e123c4ea43e
# ╟─f75682ee-3bbc-4ef7-94aa-b09a99bb6743
# ╠═e2f1bee8-d9e3-4b23-bbf5-ce30719b8530
# ╟─10ac6953-51ef-4b3a-97b3-c16b5c392993
# ╠═248fc428-16ec-4825-95af-ad25a5097859
# ╟─dc6833de-a606-42ff-b94a-873a00b3f2d4
# ╠═81e906b2-4bf3-4601-bc2d-f5f675a6ff21
# ╠═906d856e-2f9e-41a3-8b84-241d520b6d7f
# ╟─54c6322c-187f-4a2a-b5f5-d2de137e04f1
# ╠═560cdc54-61fe-4781-a0c4-e37b9ba12355
# ╟─f92ffc31-51e4-4018-bb00-a367fdadcaf7
# ╠═ce8cb791-951c-4a6d-bfed-73464e69a096
# ╠═a882d2bd-dcab-4035-aa87-99f55e0d4ea5
# ╟─db962331-30f2-4800-8d24-862e3f4bd127
# ╟─464dae8b-d03a-4de8-bf7b-9b5a4d2f931a
# ╠═f738bf91-2e2f-4613-b778-febde5593b7b
# ╠═38067ed8-07d8-4bc7-8bab-8486610e8fda
# ╠═47328ff0-a5a5-435c-8a6d-a7f3ef8c7926
# ╠═726f7453-3315-4f54-aa91-20b323886529
# ╠═534f859d-aaeb-4eaa-b1bf-d1854286f2d1
# ╠═ed7eb822-3236-4c6a-9132-83dd756a4c86
# ╠═167b60b8-0f41-4476-8cd0-5a0206c5e533
# ╠═ba839430-641e-4a5f-94bb-82c0b64e2571
# ╠═bc494d6c-b9d0-4eb7-bb5c-0cf0c2677220
# ╠═b615e4a9-a7b1-4835-b23d-d657aa07b09c
# ╠═eb784f44-3247-4c87-bb56-a550fab2a37d
# ╠═a7521ad3-62d9-4f99-9377-a564eecce456
# ╠═cc7835d3-4c53-4e85-aca1-11a695be5571
# ╠═496f5838-837d-46fd-8c9d-50412b15c4f4
# ╠═46b99f0c-d735-4865-b3d5-19a9469d484d
# ╟─17f2363d-8f9f-4d38-b5a4-ea5ea1fbfb20
# ╠═922855e8-80f1-442d-9f66-7960559da8a7
# ╟─0f0910d1-963c-4a81-990d-eef6ea38a9b7
# ╠═059ae051-a590-40e6-ad51-764eccf62cca
