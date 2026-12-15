### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ dbef0838-3aa9-4308-a1d5-827d59f6de11
using Pkg

# ╔═╡ eb75dfea-563d-48f8-b402-b253d39f6a9d
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 78d7db08-2df2-4a0b-9f11-3cd6d738c531
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ d7c40e01-ccd3-4a31-a3a1-0a0bf277a5d8
md" ## Chapter 23.4-23.5 - Debugging a model, World Cup football: the role of the prior rankings and a discrete-data model."

# ╔═╡ 00334bad-ef5e-423d-8acc-7f70c9d17d17
md" ##### Set page layout for notebook."

# ╔═╡ bf729959-207f-4bde-bfcc-4c8f993bc1c3
notebook_layout()

# ╔═╡ b1ae46a1-3520-45d6-81ec-6eb4d3e6891a
md"""
Sections 23.4 and 23.5 of the book: the corrected model without the prior rankings (``b = 0``), and discrete-data models for the score differentials, a latent continuous outcome rounded to the nearest integer, with the latent values as parameters or integrated out.

In this DynamicHMC.jl version of the notebook each Stan program is shown as Stan code, followed by its DynamicHMC translation; the Stan programs themselves are run only in the comparison section at the end.
"""

# ╔═╡ 151390a2-d946-4ab2-acb8-8d6fa528a2ec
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

# ╔═╡ 20a62a7e-c75f-4b78-ade6-87d4745666aa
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

# ╔═╡ ddd9c0b7-f068-4d2f-a992-8d160c62f82a
md"""
###### Helpers of the DynamicHMC models of this notebook: `student_t_lpdf` and `normal_lpdf` are Stan's log densities without their constant terms (Stan's `~` drops them too); `normal_interval_lpdf(lo, hi, mu, sigma)` is ``\log(\Phi((hi - \mu)/\sigma) - \Phi((lo - \mu)/\sigma))``, Stan's `log_diff_exp(normal_lcdf(hi | mu, sigma), normal_lcdf(lo | mu, sigma))`, computed with the upper tail when the interval lies above ``\mu`` (more accurate there; the branch depends on the parameters, so these models use ForwardDiff). `wc_post` adds Stan's transformed parameters ``a_j = b \cdot \text{prior\_score}_j + \sigma_a \alpha_j`` to the draws (columns `a.1`, …, `a.32`, as in the Stan fits), with a fixed `b` for the model without the prior rankings.
"""

# ╔═╡ ad668bcc-1071-4be1-8941-b26373a75746
begin
	student_t_lpdf(y, nu, mu, sigma) = -(nu + 1) / 2 * log1p(((y - mu) / sigma)^2 / nu) - log(sigma)
	function normal_interval_lpdf(lo, hi, mu, sigma)
		x1, x2 = (lo - mu) / sigma, (hi - mu) / sigma
		l1, l2 = x1 > 0 ? (logccdf(Normal(), x1), logccdf(Normal(), x2)) : (logcdf(Normal(), x2), logcdf(Normal(), x1))
		l1 + log1mexp(l2 - l1)
	end
	function wc_post(r; b = nothing)
		post = posterior_df(r)
		bs = isnothing(b) ? post.b : fill(b, nrow(post))
		for j in eachindex(prior_score)
			post[!, "a.$j"] = bs .* prior_score[j] .+ post.sigma_a .* post[!, "alpha.$j"]
		end
		post
	end
end;

# ╔═╡ 81befd92-381d-4c0c-9a60-46216e08d564
md"""
The corrected model of notebook 23.01.

###### The DynamicHMC translation (cell below): as in notebook 23.01, the data and the outcome of the `transformed data` block (the signed square roots `sqrt_dif`) are the fields of a `WorldCupT` struct. The `generated quantities` are not used in this notebook.

The Stan program (`stan_fixed`):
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
  sqrt_dif ~ student_t(df, a[team_1] - a[team_2], sigma_y);
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] y_rep_original_scale;
  vector[N_games] log_lik;
  for (n in 1:N_games) {
    y_rep[n] = student_t_rng(df, a[team_1[n]] - a[team_2[n]], sigma_y);
  }
  y_rep_original_scale = y_rep .* abs(y_rep);
}
```
"""

# ╔═╡ 9db6fb8c-a22f-4694-8266-528a5c41b97e
begin
	struct WorldCupT
		prior_score::Vector{Float64}
		team_1::Vector{Int}
		team_2::Vector{Int}
		y::Vector{Float64}           # the outcome of the transformed data block
		df::Float64
	end
	function (m::WorldCupT)(θ)
		(; alpha, b, sigma_a, sigma_y) = θ
		a = b .* m.prior_score .+ sigma_a .* alpha
		lp = -dot(alpha, alpha) / 2 - (b^2 + sigma_a^2 + sigma_y^2) / 2
		for i in eachindex(m.y)
			lp += student_t_lpdf(m.y[i], m.df, a[m.team_1[i]] - a[m.team_2[i]], sigma_y)
		end
		lp
	end
	t_wc = as((alpha = as(Vector, length(prior_score)), b = asℝ, sigma_a = asℝ₊, sigma_y = asℝ₊))
	sqrt_dif = sign.(dif) .* sqrt.(abs.(dif))
	m_fixed = WorldCupT(prior_score, team_1, team_2, sqrt_dif, wc_data.df)
end;

# ╔═╡ de2cb9dd-a499-4225-9832-f797c729cd29
md"""
### The role of the prior team rankings

The same model with ``b`` moved to the data block and set to 0.

###### The DynamicHMC translation (cell below): `WorldCupTFixedB`, the ``t`` model with `b` a field of the struct instead of a parameter, and the pointwise `log_lik` of the `generated quantities` as `loglik_terms`, Stan's `student_t_lpdf` with its constant terms.

The Stan program (`stan_no_prior`):
```stan
data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
  real df;
  real b;  // To remove the prior score in the model, just set b=0 when running this program.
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
  real<lower=0> sigma_a;
  real<lower=0> sigma_y;
}
transformed parameters {
  vector[N_teams] a = b * prior_score + sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
  sigma_a ~ normal(0, 1);
  sigma_y ~ normal(0, 1);
  sqrt_dif ~ student_t(df, a[team_1] - a[team_2], sigma_y);
}
generated quantities {
  vector[N_games] log_lik;
  for (n in 1:N_games) {
    log_lik[n] = student_t_lpdf(sqrt_dif[n] | df, a[team_1[n]] - a[team_2[n]], sigma_y);
  }
}
```
"""

# ╔═╡ 7fb36ad9-1912-474e-9cb6-d831565a96c7
begin
	struct WorldCupTFixedB
		prior_score::Vector{Float64}
		team_1::Vector{Int}
		team_2::Vector{Int}
		y::Vector{Float64}
		df::Float64
		b::Float64
	end
	function (m::WorldCupTFixedB)(θ)
		(; alpha, sigma_a, sigma_y) = θ
		a = m.b .* m.prior_score .+ sigma_a .* alpha
		lp = -dot(alpha, alpha) / 2 - (sigma_a^2 + sigma_y^2) / 2
		for i in eachindex(m.y)
			lp += student_t_lpdf(m.y[i], m.df, a[m.team_1[i]] - a[m.team_2[i]], sigma_y)
		end
		lp
	end
	function loglik_terms(m::WorldCupTFixedB, θ)
		a = m.b .* m.prior_score .+ θ.sigma_a .* θ.alpha
		[logpdf(TDist(m.df), (m.y[i] - (a[m.team_1[i]] - a[m.team_2[i]])) / θ.sigma_y) - log(θ.sigma_y) for i in eachindex(m.y)]
	end
	t_no_prior = as((alpha = as(Vector, length(prior_score)), sigma_a = asℝ₊, sigma_y = asℝ₊))
	m_no_prior = WorldCupTFixedB(prior_score, team_1, team_2, sqrt_dif, wc_data.df, 0.0)
end;

# ╔═╡ e2cd2362-fbd2-4e6d-ad90-62021a1b7cf2
begin
	r_3 = dhmc_sample(m_fixed, t_wc; rng = Xoshiro(1))
	post_3 = wc_post(r_3)
	r_3_no_prior = dhmc_sample(m_no_prior, t_no_prior; rng = Xoshiro(1))
	post_3_no_prior = wc_post(r_3_no_prior; b = 0.0)
end;

# ╔═╡ 02889312-316e-4844-ae4e-9e9182d216fb
md" #### Figure 23.6: team abilities from the model that ignores the prior ranking (left) and from the full model (right)."

# ╔═╡ 8ee30826-d509-4307-b30b-278b1e703ffe
let f = Figure(; size = (1100, 700))
	abilities!(Axis(f[1, 1]; title = "Model without prior rankings"), post_3_no_prior)
	abilities!(Axis(f[1, 2]; title = "Model with prior rankings"), post_3)
	linkxaxes!(f.content[1], f.content[2])
	f
end

# ╔═╡ 842457ea-4548-422e-9e1e-b1afd7a9b64a
md"
Roughly similar, but much noisier. The prior rankings help, and the coefficient ``b`` is estimated from the data: had the worse-ranked teams done better, ``b`` would have been negative.

The LOO comparison: `worldcup_fixed.stan` declares `log_lik` but does not compute it, so, as in the CmdStan notebook, the pointwise ``t_7`` log densities of the signed square roots are computed from the draws (`loglik_t`); for the model without the prior rankings they are its `log_lik` (`loglik_terms`, evaluated by `pointwise_loglik`).
"

# ╔═╡ 9b1f8278-63f2-4503-bf77-3b766d24378a
begin
	function loglik_t(post)
		A = draws(post, "a", 32)
		[logpdf(TDist(7), (sqrt_dif[i] - (A[s, team_1[i]] - A[s, team_2[i]])) / post.sigma_y[s]) - log(post.sigma_y[s])
			for s in 1:nrow(post), i in 1:64]
	end
	ll_no_prior = pointwise_loglik(θ -> loglik_terms(m_no_prior, θ), r_3_no_prior)
	(max_abs_diff_loglik_t = maximum(abs.(loglik_t(post_3_no_prior) .- ll_no_prior)),
	 comparison = loo_compare(["with prior rankings" => psisloo(loglik_t(post_3))[2], "without prior rankings" => psisloo(ll_no_prior)[2]]))
end

# ╔═╡ ed9b6cd6-5c9c-4c4f-8f24-fa46653b49ea
md"""
The model including the prior rankings predicts better, as the book says (it gives no numbers).

### A discrete-data model with a latent continuous outcome

The score differential is a latent normal value rounded to the nearest integer:

```math
z_i \sim \text{normal}(a_{j_1[i]} - a_{j_2[i]}, \sigma_z), \qquad y_i = \text{round}(z_i).
```

The likelihood is a box function, coded as bounds on the latent `z`.

###### The DynamicHMC translation (cell below): TransformVariables has no vector with a different interval for each element, so the latent values are ``z_i = \text{dif}_i - 0.5 + u_i`` with ``u_i \in (0, 1)`` (`as𝕀`), Stan's own transformation for `vector<lower=dif-0.5, upper=dif+0.5>` (the Jacobian of the shift is 1); `wc_discrete_z_post` adds the columns `z.1`, …, `z.64`. The log density is written with vectors and has no branches, so it is sampled with `ad = :ReverseDiff` (99 parameters; about twice as fast as ForwardDiff). The `generated quantities` are not used in this notebook.

The Stan program (`stan_discrete_z`):
```stan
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
}
parameters {
  vector[N_teams] alpha;
  real b;
  real<lower=0> sigma_a;
  real<lower=0> sigma_z;
  vector<lower=dif-0.5, upper=dif+0.5>[N_games] z;
}
transformed parameters {
  vector[N_teams] a = b * prior_score + sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
  b ~ normal(0, 1);
  sigma_a ~ normal(0, 1);
  sigma_z ~ normal(0, 1);
  z ~ normal(a[team_1] - a[team_2], sigma_z);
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

# ╔═╡ 907172f5-694b-414c-be54-9dce9b73d693
begin
	struct WorldCupDiscreteZ
		prior_score::Vector{Float64}
		team_1::Vector{Int}
		team_2::Vector{Int}
		dif::Vector{Float64}
	end
	function (m::WorldCupDiscreteZ)(θ)
		(; alpha, b, sigma_a, sigma_z, u) = θ
		a = b .* m.prior_score .+ sigma_a .* alpha
		z = m.dif .- 0.5 .+ u
		r = z .- (a[m.team_1] .- a[m.team_2])
		-dot(alpha, alpha) / 2 - (b^2 + sigma_a^2 + sigma_z^2) / 2 -
			dot(r, r) / (2 * sigma_z^2) - length(z) * log(sigma_z)
	end
	t_discrete_z = as((alpha = as(Vector, length(prior_score)), b = asℝ, sigma_a = asℝ₊, sigma_z = asℝ₊,
		u = as(Vector, as𝕀, length(dif))))
	function wc_discrete_z_post(r, m::WorldCupDiscreteZ)
		post = wc_post(r)
		for i in eachindex(m.dif)
			post[!, "z.$i"] = m.dif[i] - 0.5 .+ post[!, "u.$i"]
		end
		post
	end
	m_discrete_z = WorldCupDiscreteZ(prior_score, team_1, team_2, Float64.(dif))
end;

# ╔═╡ 55801dd3-387c-44b2-a771-073cba50c53c
md"""
Or with the latent values integrated out, ``\Pr(y_i) = \Phi(y_i + 0.5) - \Phi(y_i - 0.5)`` with `log_diff_exp` and `normal_lcdf`.

###### The DynamicHMC translation (cell below): `WorldCupDiscrete`, with `normal_interval_lpdf` for the probability of each score differential; its `log_lik` (`loglik_terms`) is the same term.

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

# ╔═╡ 72aa27ea-3a99-41d8-8500-159b6f90d420
begin
	struct WorldCupDiscrete
		prior_score::Vector{Float64}
		team_1::Vector{Int}
		team_2::Vector{Int}
		dif::Vector{Float64}
	end
	function loglik_terms(m::WorldCupDiscrete, θ)
		a = θ.b .* m.prior_score .+ θ.sigma_a .* θ.alpha
		[normal_interval_lpdf(m.dif[i] - 0.5, m.dif[i] + 0.5, a[m.team_1[i]] - a[m.team_2[i]], θ.sigma_z)
			for i in eachindex(m.dif)]
	end
	(m::WorldCupDiscrete)(θ) = -dot(θ.alpha, θ.alpha) / 2 - (θ.b^2 + θ.sigma_a^2 + θ.sigma_z^2) / 2 +
		sum(loglik_terms(m, θ))
	t_discrete = as((alpha = as(Vector, length(prior_score)), b = asℝ, sigma_a = asℝ₊, sigma_z = asℝ₊))
	m_discrete = WorldCupDiscrete(prior_score, team_1, team_2, Float64.(dif))
end;

# ╔═╡ 5ddee943-0a96-4dd1-b117-d9b10345813f
md"""
And the continuous normal model for the score differentials (with the discrete `log_lik`, used in notebook 23.03).

###### The DynamicHMC translation (cell below): `WorldCupNormal`, the normal model for the differentials, with `normal_lpdf` without its constants.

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

# ╔═╡ 42d64044-90e8-4dd0-896d-e407d0861652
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
	m_continuous = WorldCupNormal(prior_score, team_1, team_2, Float64.(dif))
end;

# ╔═╡ 0c730537-478b-4243-a2e4-fa1f23686dfb
begin
	vars = ["a.1", "a.32", "b", "sigma_a", "sigma_z", "sigma_y"]
	r_discr_z = dhmc_sample(m_discrete_z, t_discrete_z; rng = Xoshiro(1), ad = :ReverseDiff)
	post_discr_z = wc_discrete_z_post(r_discr_z, m_discrete_z)
	r_discr = dhmc_sample(m_discrete, t_discrete; rng = Xoshiro(1))
	post_discr = wc_post(r_discr)
	r_cont = dhmc_sample(m_continuous, t_wc; rng = Xoshiro(1))
	post_cont = wc_post(r_cont)
	(discrete_latent_z = wc_summary(post_discr_z, vars), discrete_integrated = wc_summary(post_discr, vars),
	 continuous = wc_summary(post_cont, vars))
end

# ╔═╡ 73a9e9b8-0d34-4140-b59c-991c887d9385
md"
The book: discrete ``a_1 = 0.50``, ``a_{32} = -1.0``, ``b = 1.1``, ``\sigma_a = 0.49``, ``\sigma_z = 1.5``; continuous the same with ``\sigma_a = 0.50``, ``\sigma_y = 1.5``. The results are essentially the same, and the latent-variable and integrated versions agree up to Monte Carlo variation.

Why? With the midpoint rule, ``\int_{y_i - 0.5}^{y_i + 0.5} p(z_i \mid \cdot) \, dz_i \approx p(y_i \mid \cdot)``, exactly the term of the continuous model. With ``\sigma \approx 1.5`` large compared to the rounding interval of 1, the midpoint rule is accurate.
"

# ╔═╡ 2cd0c144-dc55-4ba2-b9c1-3cfd457f7365
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, and the posterior means of the parameters, of the abilities ``a`` and (for `stan_discrete_z`) of the latent ``z`` compared with those of DynamicHMC (``z`` in the table is the difference in units of Stan's posterior sd). Set `BWP_STAN=true` (and have a CmdStan installation) to run this section."

# ╔═╡ d9f121ea-627f-4e4b-8dda-201669bb2ca6
stan_fixed = "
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
  sqrt_dif ~ student_t(df, a[team_1] - a[team_2], sigma_y);
}
generated quantities {
  vector[N_games] y_rep;
  vector[N_games] y_rep_original_scale;
  vector[N_games] log_lik;
  for (n in 1:N_games) {
    y_rep[n] = student_t_rng(df, a[team_1[n]] - a[team_2[n]], sigma_y);
  }
  y_rep_original_scale = y_rep .* abs(y_rep);
}
";

# ╔═╡ 8ee196c4-ae8d-4727-a117-56d12a2b5d40
stan_no_prior = "
data {
  int N_teams;
  int N_games;
  vector[N_teams] prior_score;
  array[N_games] int team_1;
  array[N_games] int team_2;
  vector[N_games] score_1;
  vector[N_games] score_2;
  real df;
  real b;  // To remove the prior score in the model, just set b=0 when running this program.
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
  real<lower=0> sigma_a;
  real<lower=0> sigma_y;
}
transformed parameters {
  vector[N_teams] a = b * prior_score + sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
  sigma_a ~ normal(0, 1);
  sigma_y ~ normal(0, 1);
  sqrt_dif ~ student_t(df, a[team_1] - a[team_2], sigma_y);
}
generated quantities {
  vector[N_games] log_lik;
  for (n in 1:N_games) {
    log_lik[n] = student_t_lpdf(sqrt_dif[n] | df, a[team_1[n]] - a[team_2[n]], sigma_y);
  }
}
";

# ╔═╡ 2e46b66f-c303-4596-9630-3784c11a394d
stan_discrete_z = "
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
}
parameters {
  vector[N_teams] alpha;
  real b;
  real<lower=0> sigma_a;
  real<lower=0> sigma_z;
  vector<lower=dif-0.5, upper=dif+0.5>[N_games] z;
}
transformed parameters {
  vector[N_teams] a = b * prior_score + sigma_a * alpha;
}
model {
  alpha ~ normal(0, 1);
  b ~ normal(0, 1);
  sigma_a ~ normal(0, 1);
  sigma_z ~ normal(0, 1);
  z ~ normal(a[team_1] - a[team_2], sigma_z);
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

# ╔═╡ 060f4ec5-3249-46d4-a390-756824076a93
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

# ╔═╡ ae937474-097c-433d-a75a-d95ec58c16e1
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

# ╔═╡ 10660674-ebb3-45e9-a0b9-0b5a0b96c2ea
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 2cb01fbb-0b50-4c6f-aac5-4ccdd73f5c12
if compare_stan
	using CmdStan
end

# ╔═╡ 13ba824c-4e17-4ac0-8c30-e0de6804a5cd
if compare_stan
	begin
		res_fixed = compare_with_stan("worldcup_fixed", stan_fixed, wc_data, post_3; seed = 1,
			params = [:alpha, :b, :sigma_a, :sigma_y, :a])
		res_no_prior = compare_with_stan("worldcup_no_prior", stan_no_prior, merge(wc_data, (b = 0.0,)), post_3_no_prior;
			seed = 1, params = [:alpha, :sigma_a, :sigma_y, :a])
		res_discrete_z = compare_with_stan("worldcup_discrete_z", stan_discrete_z, wc_data, post_discr_z; seed = 1,
			params = [:alpha, :b, :sigma_a, :sigma_z, :a, :z])
		res_discrete = compare_with_stan("worldcup_discrete", stan_discrete, wc_data, post_discr; seed = 1,
			params = [:alpha, :b, :sigma_a, :sigma_z, :a])
		res_continuous = compare_with_stan("worldcup_continuous", stan_continuous, wc_data, post_cont; seed = 1,
			params = [:alpha, :b, :sigma_a, :sigma_y, :a])
		stan_comparison = vcat(res_fixed.comparison, res_no_prior.comparison, res_discrete_z.comparison,
			res_discrete.comparison, res_continuous.comparison; cols = :union)
	end
end

# ╔═╡ ec2c112b-f0f0-4c20-949a-be0d536144dd
if compare_stan
	(largest_abs_z = maximum(abs, stan_comparison.z), parameter = stan_comparison[argmax(abs.(stan_comparison.z)), [:model, :parameters]])
end

# ╔═╡ 7699100e-ad39-427e-ae27-c1b48082dc53
md" ###### The pointwise log likelihoods of Stan's `log_lik` (`stan_no_prior`, `stan_discrete`) against `loglik_terms` evaluated at Stan's draws (largest absolute difference):"

# ╔═╡ e08765ad-9aca-4a57-9166-94928204020e
if compare_stan
	let
		stan_draws(fit, names) = [(; (Symbol(n) => (n == "alpha" ? collect(p[["alpha.$j" for j in 1:32]]) : p[n]) for n in names)...)
			for p in eachrow(posterior_df(fit))]
		ll_stan(fit) = Matrix(select(posterior_df(fit), r"^log_lik"))
		ll_julia(m, θs) = permutedims(reduce(hcat, [loglik_terms(m, θ) for θ in θs]))
		(no_prior = maximum(abs.(ll_julia(m_no_prior, stan_draws(res_no_prior.fit, ["alpha", "sigma_a", "sigma_y"])) .- ll_stan(res_no_prior.fit))),
		 discrete = maximum(abs.(ll_julia(m_discrete, stan_draws(res_discrete.fit, ["alpha", "b", "sigma_a", "sigma_z"])) .- ll_stan(res_discrete.fit))))
	end
end

# ╔═╡ 829424a1-bb22-461f-8a85-a527c47c2c97
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, including Julia's compilation of the model on its first run), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable it built before)."

# ╔═╡ 65298dc7-faa4-4dc9-a29e-521f4f0c9276
if compare_stan
	stan_timing = DataFrame([res_fixed.timing, res_no_prior.timing, res_discrete_z.timing, res_discrete.timing, res_continuous.timing])
end

# ╔═╡ Cell order:
# ╠═dbef0838-3aa9-4308-a1d5-827d59f6de11
# ╠═eb75dfea-563d-48f8-b402-b253d39f6a9d
# ╠═78d7db08-2df2-4a0b-9f11-3cd6d738c531
# ╟─d7c40e01-ccd3-4a31-a3a1-0a0bf277a5d8
# ╟─00334bad-ef5e-423d-8acc-7f70c9d17d17
# ╠═bf729959-207f-4bde-bfcc-4c8f993bc1c3
# ╟─b1ae46a1-3520-45d6-81ec-6eb4d3e6891a
# ╠═151390a2-d946-4ab2-acb8-8d6fa528a2ec
# ╠═20a62a7e-c75f-4b78-ade6-87d4745666aa
# ╟─ddd9c0b7-f068-4d2f-a992-8d160c62f82a
# ╠═ad668bcc-1071-4be1-8941-b26373a75746
# ╟─81befd92-381d-4c0c-9a60-46216e08d564
# ╠═9db6fb8c-a22f-4694-8266-528a5c41b97e
# ╟─de2cb9dd-a499-4225-9832-f797c729cd29
# ╠═7fb36ad9-1912-474e-9cb6-d831565a96c7
# ╠═e2cd2362-fbd2-4e6d-ad90-62021a1b7cf2
# ╟─02889312-316e-4844-ae4e-9e9182d216fb
# ╠═8ee30826-d509-4307-b30b-278b1e703ffe
# ╟─842457ea-4548-422e-9e1e-b1afd7a9b64a
# ╠═9b1f8278-63f2-4503-bf77-3b766d24378a
# ╟─ed9b6cd6-5c9c-4c4f-8f24-fa46653b49ea
# ╠═907172f5-694b-414c-be54-9dce9b73d693
# ╟─55801dd3-387c-44b2-a771-073cba50c53c
# ╠═72aa27ea-3a99-41d8-8500-159b6f90d420
# ╟─5ddee943-0a96-4dd1-b117-d9b10345813f
# ╠═42d64044-90e8-4dd0-896d-e407d0861652
# ╠═0c730537-478b-4243-a2e4-fa1f23686dfb
# ╟─73a9e9b8-0d34-4140-b59c-991c887d9385
# ╟─2cd0c144-dc55-4ba2-b9c1-3cfd457f7365
# ╠═d9f121ea-627f-4e4b-8dda-201669bb2ca6
# ╠═8ee196c4-ae8d-4727-a117-56d12a2b5d40
# ╠═2e46b66f-c303-4596-9630-3784c11a394d
# ╠═060f4ec5-3249-46d4-a390-756824076a93
# ╠═ae937474-097c-433d-a75a-d95ec58c16e1
# ╠═10660674-ebb3-45e9-a0b9-0b5a0b96c2ea
# ╠═2cb01fbb-0b50-4c6f-aac5-4ccdd73f5c12
# ╠═13ba824c-4e17-4ac0-8c30-e0de6804a5cd
# ╠═ec2c112b-f0f0-4c20-949a-be0d536144dd
# ╟─7699100e-ad39-427e-ae27-c1b48082dc53
# ╠═e08765ad-9aca-4a57-9166-94928204020e
# ╟─829424a1-bb22-461f-8a85-a527c47c2c97
# ╠═65298dc7-faa4-4dc9-a29e-521f4f0c9276
