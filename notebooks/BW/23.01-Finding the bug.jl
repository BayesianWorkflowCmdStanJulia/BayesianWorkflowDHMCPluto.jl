### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 5afd78b8-b564-4b3e-9b74-d4a66c7cc7d0
using Pkg

# ╔═╡ f9479c68-89fa-4a53-ab02-85eec200bfc7
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 8b23c587-8356-4404-b4a1-ed3b63d2c38c
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 895a76f5-a35d-4c05-8330-fd7e24b4aba6
md" ## Chapter 23.1-23.3 - Debugging a model, World Cup football: a model for score differentials and finding the bug."

# ╔═╡ dfdade6c-2cc0-4dcc-8d97-5ec9afbf457d
md" ##### Set page layout for notebook."

# ╔═╡ 5eac1580-c798-475b-b585-2ece907a3a16
notebook_layout()

# ╔═╡ 4509b63a-1482-459f-831d-2505de2cba59
md"""
Sections 23.1-23.3 of the book (`world_cup/world_cup.R` and the Stan programs in `world_cup`): an item-response model for the score differentials of the 64 games of the 2014 football World Cup, with team abilities partially pooled toward the pre-tournament Soccer Power Index. The first program, on the signed square root of the score differentials, has a bug that a posterior predictive check reveals.

In this DynamicHMC.jl version of the notebook each Stan program is shown as Stan code, followed by its DynamicHMC translation; the Stan programs themselves are run only in the comparison section at the end.
"""

# ╔═╡ ba7fe8e4-91a0-474a-88f3-662ad5c48802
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

# ╔═╡ d6d46626-ba7b-4d13-b125-6ba60b196fea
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

# ╔═╡ c8f9e0e6-29ba-4efd-b6be-f8e44246a446
md"""
###### The DynamicHMC models of this notebook share two helpers: `student_t_lpdf`, Stan's `student_t_lpdf(y | nu, mu, sigma)` without its constant terms (Stan's `~` drops them too), and `wc_post`, which adds Stan's transformed parameters ``a_j = b \cdot \text{prior\_score}_j + \sigma_a \alpha_j`` to the draws, as columns `a.1`, …, `a.32` (the names of the Stan fit).
"""

# ╔═╡ 19e08d6e-729d-4a53-81c7-50eaa2384880
begin
	student_t_lpdf(y, nu, mu, sigma) = -(nu + 1) / 2 * log1p(((y - mu) / sigma)^2 / nu) - log(sigma)
	function wc_post(r)
		post = posterior_df(r)
		for j in eachindex(prior_score)
			post[!, "a.$j"] = post.b .* prior_score[j] .+ post.sigma_a .* post[!, "alpha.$j"]
		end
		post
	end
end;

# ╔═╡ eaf3e683-41dd-479b-977a-2eb5e4a602ea
md"""
### The model

For game ``i`` between teams ``j_1[i]`` and ``j_2[i]``, the signed square root of the score differential follows a ``t_7`` distribution,

```math
y_i \sim t_7(a_{j_1[i]} - a_{j_2[i]}, \sigma_y), \qquad a_j = b \cdot \text{prior\_score}_j + \sigma_a \alpha_j, \qquad \alpha_j \sim \text{normal}(0, 1),
```

with the prior scores (the ranking rescaled to mean 0 and sd 1/2) and normal(0, 1) priors on ``b``, ``\sigma_a`` and ``\sigma_y``.

###### The DynamicHMC translation (cell below): the data and the outcome of the `transformed data` block (here `sqrt_dif`, with the program's mistake) are the fields of a `WorldCupT` struct; the struct serves all ``t`` models of this notebook, with a different outcome `y`. The half-normal priors of ``\sigma_a`` and ``\sigma_y`` are normal(0, 1) on ``(0, \infty)`` (`asℝ₊`), and the normal log densities are written without their constants. With 35 parameters ForwardDiff is faster than ReverseDiff here (1 s against 7 s for the 4 chains).

The book's program, with its mistake (`stan_first_try`):
```stan
/* This program has a mistake in it, as will be explained later */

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
  for (i in 1:N_games) {
    sqrt_dif[i] = (step(dif[i]) - 0.5) * sqrt(abs(dif[i]));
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
```
"""

# ╔═╡ 3f82e501-504d-4f0b-a0a8-0fcc074b1604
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
	# the transformed data block, with its mistake: (step(dif) - 0.5) is ±0.5
	sqrt_dif_first_try = [(dif[i] >= 0 ? 1.0 : 0.0) - 0.5 for i in eachindex(dif)] .* sqrt.(abs.(dif))
	m_first_try = WorldCupT(prior_score, team_1, team_2, sqrt_dif_first_try, wc_data.df)
end;

# ╔═╡ c27df3be-8126-45b2-a9ec-13256406fe6e
begin
	r_1 = dhmc_sample(m_first_try, t_wc; rng = Xoshiro(1))
	post_1 = wc_post(r_1)
	wc_summary(post_1, ["a.1", "a.2", "a.32", "b", "sigma_a", "sigma_y"])
end

# ╔═╡ 76a32264-58f9-45c3-8f6c-7fdab05fd8ef
md"
The book: ``a_1 = 0.29``, ``a_2 = 0.37``, ``a_{32} = -0.39``, ``b = 0.45``, ``\sigma_a = 0.17``, ``\sigma_y = 0.42``. Teams with a higher prior ranking did better (``b > 0``), and ``\sigma_a`` is small: the final abilities are not far from the initial ranking.

#### Figure 23.1: estimated team abilities (square root scale), teams in order of the prior ranking.
"

# ╔═╡ 47bd1357-502b-4124-9e51-789234dd2b52
let f = Figure(; size = (600, 700))
	abilities!(Axis(f[1, 1]; title = "Team quality (estimate ± 1 s.e.)"), post_1)
	f
end

# ╔═╡ e475ff6d-9dba-497b-ac53-f465d7c6e041
md"""
### Model checking

Replications of the games, transformed back from the signed square root scale.

###### The DynamicHMC translation (cell below): the model is that of `stan_first_try`, refitted; the `generated quantities` (`y_rep` and `y_rep_original_scale`) are drawn from the draws by `wc_yrep!`, with Stan's `student_t_rng(df, mu, sigma)` as `mu + sigma * rand(TDist(df))`.

The Stan program (`stan_with_replication`):
```stan
/* This program has a mistake in it, as will be explained later */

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
  for (i in 1:N_games) {
    sqrt_dif[i] = (step(dif[i]) - 0.5)*sqrt(abs(dif[i]));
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
  for (n in 1:N_games) {
    y_rep[n] = student_t_rng(df, a[team_1[n]] - a[team_2[n]], sigma_y);
  }
  y_rep_original_scale = y_rep .* abs(y_rep);
}
```
"""

# ╔═╡ 3d334c9b-e719-4106-bc5b-11486416fe9f
begin
	m_with_replication = WorldCupT(prior_score, team_1, team_2, sqrt_dif_first_try, wc_data.df)
	# generated quantities: y_rep (and y_rep_original_scale = y_rep .* abs(y_rep)) per draw
	function wc_yrep!(post, m::WorldCupT; rng = Xoshiro(1), original_scale = true)
		A = draws(post, "a", length(m.prior_score))
		for i in eachindex(m.y)
			mu = A[:, m.team_1[i]] .- A[:, m.team_2[i]]
			yrep = mu .+ post.sigma_y .* rand(rng, TDist(m.df), nrow(post))
			post[!, "y_rep.$i"] = yrep
			original_scale && (post[!, "y_rep_original_scale.$i"] = yrep .* abs.(yrep))
		end
		post
	end
end;

# ╔═╡ acf1b5c2-7783-42d9-b907-c26a0ff9e38e
begin
	r_1_rep = dhmc_sample(m_with_replication, t_wc; rng = Xoshiro(2))
	post_1_rep = wc_yrep!(wc_post(r_1_rep), m_with_replication; rng = Xoshiro(2))
end;

# ╔═╡ ca4b258c-a384-4730-b208-2d96fad5912c
md" #### Figure 23.2: game score differentials compared to 95% posterior predictive intervals, games in time order."

# ╔═╡ 58266550-8984-47bf-be12-10658e6606ee
let f = Figure(; size = (650, 1000))
	cov = ppc_games!(Axis(f[1, 1]; title = "Game score differentials compared to 95% predictive interval from model"),
		draws(post_1_rep, "y_rep_original_scale", 64), dif)
	Label(f[2, 1], "coverage of the 95% intervals: $(round(cov; digits = 2))")
	f
end

# ╔═╡ ac322ea8-4deb-490c-8fd5-c7f679cbf6a8
md"""
Something went wrong: far more than 5% of the games are outside the 95% intervals. Replacing the ``t`` by a normal, or estimating its degrees of freedom, does not help, and discreteness cannot explain intervals this far off. Is it the square root? Model the score differentials directly.

###### The DynamicHMC translation (cell below): the same `WorldCupT` model with the score differentials `dif` as outcome; `wc_yrep!` gives its `y_rep`.

The Stan program (`stan_no_sqrt`):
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
  dif ~ student_t(df, a[team_1] - a[team_2], sigma_y);
}
generated quantities {
  vector[N_games] y_rep;
  for (n in 1:N_games) {
    y_rep[n] = student_t_rng(df, a[team_1[n]] - a[team_2[n]], sigma_y);
  }
}
```
"""

# ╔═╡ 18353276-27e8-44af-a570-4fba7667879f
m_no_sqrt = WorldCupT(prior_score, team_1, team_2, Float64.(dif), wc_data.df);

# ╔═╡ 84d5a6df-522c-4928-acc7-2f62bf2780c8
begin
	r_2 = dhmc_sample(m_no_sqrt, t_wc; rng = Xoshiro(1))
	post_2 = wc_yrep!(wc_post(r_2), m_no_sqrt; rng = Xoshiro(1), original_scale = false)
	wc_summary(post_2, ["a.1", "a.32", "b", "sigma_a", "sigma_y"])
end

# ╔═╡ 29f19d79-e42f-4b21-b06a-bfaa6cdee2dd
md" #### Figures 23.3 and 23.4: team abilities and the posterior predictive check of the model without the square root."

# ╔═╡ 85920a5d-9f02-4feb-b0dd-21f4bd8a0064
let f = Figure(; size = (1200, 1000))
	abilities!(Axis(f[1, 1]; title = "Team quality (estimate ± 1 s.e.)\n(model with no square root)"), post_2)
	cov = ppc_games!(Axis(f[1, 2]; title = "Game score differentials compared to 95% predictive interval\n(model with no square root)"),
		draws(post_2, "y_rep", 64), dif)
	Label(f[2, 2], "coverage of the 95% intervals: $(round(cov; digits = 2))")
	f
end

# ╔═╡ f76cc723-a935-463b-b5d1-17c1117b5eb7
md"""
The estimates are similar, on a different scale, and now about 95% of the outcomes are inside the 95% intervals.

### Finding the bug

The signed square root in the transformed data block,

```stan
sqrt_dif[i] = (step(dif[i]) - 0.5) * sqrt(abs(dif[i]));
```

is missing a factor of 2: `step(dif[i]) - 0.5` is ``\pm 0.5``, not ``\pm 1``.

###### The DynamicHMC translation (cell below): `WorldCupT` with the corrected signed square root as outcome. The program declares `log_lik` but does not compute it (Stan writes NaN); it is left out.

The corrected program (`stan_fixed`):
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

# ╔═╡ 701da084-e88b-4029-b82e-b3ba82d70b51
begin
	sqrt_dif = sign.(dif) .* sqrt.(abs.(dif))
	m_fixed = WorldCupT(prior_score, team_1, team_2, sqrt_dif, wc_data.df)
end;

# ╔═╡ 4e008608-2f17-4558-ac05-766428d042c4
begin
	r_3 = dhmc_sample(m_fixed, t_wc; rng = Xoshiro(1))
	post_3 = wc_yrep!(wc_post(r_3), m_fixed; rng = Xoshiro(1))
	wc_summary(post_3, ["a.1", "a.32", "b", "sigma_a", "sigma_y"])
end

# ╔═╡ d5b5a1cc-4df2-433b-976d-2ae4ac1786f1
md" #### Figure 23.5: (a) team abilities and (b) the posterior predictive check of the corrected model."

# ╔═╡ 9d94c4f6-586a-40d0-8959-3d96fee3963f
let f = Figure(; size = (1200, 1000))
	abilities!(Axis(f[1, 1]; title = "Team quality (estimate ± 1 s.e.)\n(corrected model)"), post_3)
	cov = ppc_games!(Axis(f[1, 2]; title = "Game score differentials compared to 95% predictive interval\n(corrected model)"),
		draws(post_3, "y_rep_original_scale", 64), dif)
	Label(f[2, 2], "coverage of the 95% intervals: $(round(cov; digits = 2))")
	f
end

# ╔═╡ d26504c2-5a87-40b2-9e49-8ed65fcae15c
md"
All is fine now. The routine comparison of data with the posterior predictive distribution found the mistake. The final 95% predictive intervals are wide: with this information we cannot say much about any individual game.
"

# ╔═╡ 58027a33-583f-4c9f-a7ec-b0dd98334477
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, and the posterior means of the parameters and of the abilities ``a`` compared with those of DynamicHMC (``z`` is the difference in units of Stan's posterior sd). Set `BWP_STAN=true` (and have a CmdStan installation) to run this section."

# ╔═╡ 3c5aa2cf-23a1-4999-8d76-56a855c23e12
stan_first_try = "
/* This program has a mistake in it, as will be explained later */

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
  for (i in 1:N_games) {
    sqrt_dif[i] = (step(dif[i]) - 0.5) * sqrt(abs(dif[i]));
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
";

# ╔═╡ 437d74b2-3bd6-4275-b352-80f67825f051
stan_with_replication = "
/* This program has a mistake in it, as will be explained later */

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
  for (i in 1:N_games) {
    sqrt_dif[i] = (step(dif[i]) - 0.5)*sqrt(abs(dif[i]));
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
  for (n in 1:N_games) {
    y_rep[n] = student_t_rng(df, a[team_1[n]] - a[team_2[n]], sigma_y);
  }
  y_rep_original_scale = y_rep .* abs(y_rep);
}
";

# ╔═╡ a58607c7-2a59-459b-ab1d-c63ccf028ad1
stan_no_sqrt = "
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
  dif ~ student_t(df, a[team_1] - a[team_2], sigma_y);
}
generated quantities {
  vector[N_games] y_rep;
  for (n in 1:N_games) {
    y_rep[n] = student_t_rng(df, a[team_1[n]] - a[team_2[n]], sigma_y);
  }
}
";

# ╔═╡ 39112cfb-40f2-4e17-8cba-d85e6562bd73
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

# ╔═╡ 4ccea6a8-8f5c-46fe-a70b-21b589c040f3
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 9c254f52-9433-4de9-adb0-4b4e2073a380
if compare_stan
	using CmdStan
end

# ╔═╡ 19c90110-60f6-4a76-b4b9-626599c98bf7
if compare_stan
	begin
		wc_pars = [:alpha, :b, :sigma_a, :sigma_y, :a]
		res_first_try = compare_with_stan("worldcup_first_try", stan_first_try, wc_data, post_1; seed = 1, params = wc_pars)
		res_with_replication = compare_with_stan("worldcup_with_replication", stan_with_replication, wc_data, post_1_rep;
			seed = 1, params = wc_pars)
		res_no_sqrt = compare_with_stan("worldcup_no_sqrt", stan_no_sqrt, wc_data, post_2; seed = 1, params = wc_pars)
		res_fixed = compare_with_stan("worldcup_fixed", stan_fixed, wc_data, post_3; seed = 1, params = wc_pars)
		stan_comparison = vcat(res_first_try.comparison, res_with_replication.comparison, res_no_sqrt.comparison,
			res_fixed.comparison; cols = :union)
	end
end

# ╔═╡ c25c25bf-70a5-4b1a-a677-d71993185793
if compare_stan
	(largest_abs_z = maximum(abs, stan_comparison.z), parameter = stan_comparison[argmax(abs.(stan_comparison.z)), [:model, :parameters]])
end

# ╔═╡ b1b4b3b5-8d91-4898-bf5f-41141317bda5
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, including Julia's compilation of the model on its first run), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable it built before)."

# ╔═╡ 3ec00ea0-a250-40b7-9e99-69dd7fdcdd97
if compare_stan
	stan_timing = DataFrame([res_first_try.timing, res_with_replication.timing, res_no_sqrt.timing, res_fixed.timing])
end

# ╔═╡ Cell order:
# ╠═5afd78b8-b564-4b3e-9b74-d4a66c7cc7d0
# ╠═f9479c68-89fa-4a53-ab02-85eec200bfc7
# ╠═8b23c587-8356-4404-b4a1-ed3b63d2c38c
# ╟─895a76f5-a35d-4c05-8330-fd7e24b4aba6
# ╟─dfdade6c-2cc0-4dcc-8d97-5ec9afbf457d
# ╠═5eac1580-c798-475b-b585-2ece907a3a16
# ╟─4509b63a-1482-459f-831d-2505de2cba59
# ╠═ba7fe8e4-91a0-474a-88f3-662ad5c48802
# ╠═d6d46626-ba7b-4d13-b125-6ba60b196fea
# ╟─c8f9e0e6-29ba-4efd-b6be-f8e44246a446
# ╠═19e08d6e-729d-4a53-81c7-50eaa2384880
# ╟─eaf3e683-41dd-479b-977a-2eb5e4a602ea
# ╠═3f82e501-504d-4f0b-a0a8-0fcc074b1604
# ╠═c27df3be-8126-45b2-a9ec-13256406fe6e
# ╟─76a32264-58f9-45c3-8f6c-7fdab05fd8ef
# ╠═47bd1357-502b-4124-9e51-789234dd2b52
# ╟─e475ff6d-9dba-497b-ac53-f465d7c6e041
# ╠═3d334c9b-e719-4106-bc5b-11486416fe9f
# ╠═acf1b5c2-7783-42d9-b907-c26a0ff9e38e
# ╟─ca4b258c-a384-4730-b208-2d96fad5912c
# ╠═58266550-8984-47bf-be12-10658e6606ee
# ╟─ac322ea8-4deb-490c-8fd5-c7f679cbf6a8
# ╠═18353276-27e8-44af-a570-4fba7667879f
# ╠═84d5a6df-522c-4928-acc7-2f62bf2780c8
# ╟─29f19d79-e42f-4b21-b06a-bfaa6cdee2dd
# ╠═85920a5d-9f02-4feb-b0dd-21f4bd8a0064
# ╟─f76cc723-a935-463b-b5d1-17c1117b5eb7
# ╠═701da084-e88b-4029-b82e-b3ba82d70b51
# ╠═4e008608-2f17-4558-ac05-766428d042c4
# ╟─d5b5a1cc-4df2-433b-976d-2ae4ac1786f1
# ╠═9d94c4f6-586a-40d0-8959-3d96fee3963f
# ╟─d26504c2-5a87-40b2-9e49-8ed65fcae15c
# ╟─58027a33-583f-4c9f-a7ec-b0dd98334477
# ╠═3c5aa2cf-23a1-4999-8d76-56a855c23e12
# ╠═437d74b2-3bd6-4275-b352-80f67825f051
# ╠═a58607c7-2a59-459b-ab1d-c63ccf028ad1
# ╠═39112cfb-40f2-4e17-8cba-d85e6562bd73
# ╠═4ccea6a8-8f5c-46fe-a70b-21b589c040f3
# ╠═9c254f52-9433-4de9-adb0-4b4e2073a380
# ╠═19c90110-60f6-4a76-b4b9-626599c98bf7
# ╠═c25c25bf-70a5-4b1a-a677-d71993185793
# ╟─b1b4b3b5-8d91-4898-bf5f-41141317bda5
# ╠═3ec00ea0-a250-40b7-9e99-69dd7fdcdd97
