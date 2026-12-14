### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 68cb7591-294e-481c-b6d7-bb11e9e85526
using Pkg

# ╔═╡ 1979a4e2-79dd-41c5-bcca-008d71010867
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 539617c8-a382-4179-9a2d-b2bcce3172e3
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 496bccf1-66b9-49b0-bd8d-f38788692059
md" ## Chapter 8.2 - Visualizing and checking fitted models: posterior predictive checking."

# ╔═╡ f5ad459e-2d32-4a4b-bee0-5f87582647eb
md" ##### Set page layout for notebook."

# ╔═╡ e0222210-51bf-4f1e-b58e-34958fefddf9
notebook_layout()

# ╔═╡ 1fdb87ff-7a78-48c3-afed-3f595184dec5
md"""
Section 8.2 of the book, following `misc/chapter_08/section_08_02` (`simple_ppc.R` and `kilpis_ppc.R`): simple graphical posterior predictive checks (Figure 8.5), PIT checks for the Kilpisjärvi temperature model (Figure 8.6), and the three kinds of replications in a hierarchical model. The book's code uses `brms` and `bayesplot`; here the models are written as DynamicHMC.jl log densities and the plots made with Makie. The data are simulated with Julia's random numbers, so they differ from the book's.

The Stan programs of the CmdStan notebook are shown as Stan code, each followed by its DynamicHMC.jl translation. Their `generated quantities` (the replications `y_rep` and the pointwise `log_lik`) are computed in Julia from the draws, with a seeded random number generator. The Stan programs themselves run in the comparison section at the end of the notebook (set `BWP_STAN=true`).
"""

# ╔═╡ b2722b3d-63e5-4b00-af2f-0a0fbed40971
# Helper, candidate for the support package: mean, sd and 5%, 50%, 95% quantiles of
# the draws of the parameters `pars` (`:b` selects `b.1`, `b.2`, …), the columns of
# CmdStan's summary that the CmdStan notebooks show with `fit_summary`.
function post_summary(post::DataFrame, pars)
	cols = filter(n -> any(p -> n == string(p) || startswith(n, string(p) * "."), pars), names(post))
	DataFrame(:name => cols,
		:Mean => [mean(post[!, c]) for c in cols], :StdDev => [std(post[!, c]) for c in cols],
		Symbol("5%") => [quantile(post[!, c], 0.05) for c in cols],
		Symbol("50%") => [quantile(post[!, c], 0.5) for c in cols],
		Symbol("95%") => [quantile(post[!, c], 0.95) for c in cols])
end;

# ╔═╡ b5986773-1ef4-4ed5-af6d-fbf258cf12cc
md" ### Figure 8.5: four simple checks."

# ╔═╡ b45bddcf-6419-4742-8b18-3ac36c498c3b
md"
(A) A normal model fit to 15 values from a lognormal(3, 1) distribution. (B) A binomial model for 15 counts out of 7 that come from a beta-binomial distribution. (C, D) A binomial model for 70 counts out of 6, where the probability is 0.4 or 0.6 depending on a group that is not in the model.
"

# ╔═╡ 206cc12c-77ce-49cd-aa71-9acf1c923afa
begin
	rng = Xoshiro(85524)
	y_lnorm = exp.(3 .+ randn(rng, 15))
	y_bb = [rand(rng, Binomial(7, rand(rng, Beta(3, 1)))) for _ in 1:15]
	high = rand(rng, 70) .< 0.5
	y_groups = [rand(rng, Binomial(6, h ? 0.6 : 0.4)) for h in high]
end;

# ╔═╡ 2e337839-2a8d-47e2-8e33-dad3a919eef2
md"""
In the DynamicHMC translation Stan's `student_t(3, 0, s)` is `LocationScale(0, s, TDist(3))`; on the positive `sigma` (`asℝ₊`) it is a half-t prior, as in Stan.

```stan
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ student_t(3, 0, 100);
  sigma ~ student_t(3, 0, 50);
  y ~ normal(mu, sigma);
}
generated quantities {
  array[N] real y_rep = normal_rng(rep_vector(mu, N), sigma);
}
```
"""

# ╔═╡ ebeb8d1d-8277-43ad-8b12-cd891dd6ac48
begin
	struct NormalRep
		y::Vector{Float64}
	end
	function (m::NormalRep)(θ)
		(; mu, sigma) = θ
		logpdf(LocationScale(0, 100, TDist(3)), mu) + logpdf(LocationScale(0, 50, TDist(3)), sigma) +
			loglikelihood(Normal(mu, sigma), m.y)
	end
	t_normal_rep = as((mu = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 9e229a5f-1f22-476d-962b-f1fdd0ba4a32
md"""
`binomial_logit` is `binomial_logit_lpmf` of the support package.

```stan
data {
  int<lower=0> N;
  int<lower=1> trials;
  array[N] int<lower=0, upper=trials> y;
}
parameters {
  real a;
}
model {
  a ~ student_t(3, 0, 2.5);
  y ~ binomial_logit(trials, a);
}
generated quantities {
  array[N] int y_rep = binomial_rng(rep_array(trials, N), rep_vector(inv_logit(a), N));
}
```
"""

# ╔═╡ 5bdf8aab-1279-4b02-a44f-4d3e54836e51
begin
	struct BinomialRep
		trials::Int
		y::Vector{Int}
	end
	(m::BinomialRep)(θ) = logpdf(LocationScale(0, 2.5, TDist(3)), θ.a) +
		sum(k -> binomial_logit_lpmf(k, m.trials, θ.a), m.y)
	t_binomial_rep = as((a = asℝ,))
end;

# ╔═╡ 07970197-d3ee-4930-a7ce-f060860f4861
begin
	post_lnorm = posterior_df(dhmc_sample(NormalRep(y_lnorm), t_normal_rep; rng = Xoshiro(1)))
	post_bb = posterior_df(dhmc_sample(BinomialRep(7, y_bb), t_binomial_rep; rng = Xoshiro(2)))
	post_groups = posterior_df(dhmc_sample(BinomialRep(6, y_groups), t_binomial_rep; rng = Xoshiro(3)))
	# generated quantities: y_rep, draws × observations
	rng_rep = Xoshiro(11)
	yrep_lnorm = [rand(rng_rep, Normal(post_lnorm.mu[d], post_lnorm.sigma[d])) for d in 1:nrow(post_lnorm), _ in 1:15]
	yrep_bb = [rand(rng_rep, Binomial(7, logistic(post_bb.a[d]))) for d in 1:nrow(post_bb), _ in 1:15]
	yrep_groups = [rand(rng_rep, Binomial(6, logistic(post_groups.a[d]))) for d in 1:nrow(post_groups), _ in 1:70]
	size(yrep_groups)
end

# ╔═╡ d2785b3e-25f6-4c0b-818b-74dc8275817e
function ppc_bars!(ax, y, yrep, values)
	obs = [count(==(v), y) for v in values]
	reps = [count(==(v), r) for r in eachrow(yrep), v in values]
	barplot!(ax, values, obs; color = (:steelblue, 0.6), label = "y")
	rangebars!(ax, values, [quantile(c, 0.05) for c in eachcol(reps)], [quantile(c, 0.95) for c in eachcol(reps)];
		color = :black, whiskerwidth = 6)
	scatter!(ax, values, vec(median(reps; dims = 1)); color = :black, label = "y_rep")
end;

# ╔═╡ a67ce996-d1f9-4a64-8589-22087e7d5de0
let
	f = Figure(; size = (1000, 750))
	ax = Axis(f[1, 1]; title = "A: density overlay")
	for r in eachrow(yrep_lnorm[1:200:4000, :])
		k = kde(r); lines!(ax, k.x, k.density; color = (:lightblue, 0.8))
	end
	k = kde(y_lnorm); lines!(ax, k.x, k.density; color = :black, linewidth = 2)
	hideydecorations!(ax)
	ax = Axis(f[1, 2]; title = "B: T = sd", xlabel = "sd(y_rep)")
	hist!(ax, vec(std(yrep_bb; dims = 2)); bins = 30, color = (:lightblue, 0.8))
	vlines!(ax, [std(y_bb)]; color = :black, linewidth = 3)
	hideydecorations!(ax)
	ax = Axis(f[2, 1]; title = "C: bars", xticks = 0:6)
	ppc_bars!(ax, y_groups, yrep_groups, 0:6)
	g = f[2, 2] = GridLayout()
	for (j, (name, mask)) in enumerate([("High", high), ("Low", .!high)])
		ax = Axis(g[1, j]; title = "D: bars, group $name", xticks = 0:6)
		ppc_bars!(ax, y_groups[mask], yrep_groups[:, mask], 0:6)
	end
	f
end

# ╔═╡ f5cb37e0-ace4-41c9-aafa-d6c5f5e59586
md"
(A) The replicated data are symmetric while the data have a long right tail. (B) The data vary more than any replication. (C) The bars look fine. (D) Split by the group that the model leaves out, the High group sits above the replications at large counts and below at small ones.

The corresponding posterior predictive p-values for (B) and for the means of the two groups in (D):
"

# ╔═╡ b3fcb2c1-42be-418d-936f-4910322889a2
(sd_check = mean(vec(std(yrep_bb; dims = 2)) .>= std(y_bb)),
 high_group_mean = mean(vec(mean(yrep_groups[:, high]; dims = 2)) .>= mean(y_groups[high])),
 low_group_mean = mean(vec(mean(yrep_groups[:, .!high]; dims = 2)) .>= mean(y_groups[.!high])))

# ╔═╡ 4965247c-6b2e-45d9-9d90-21bc03a4cd28
md" ### Probability integral transform: the Kilpisjärvi temperatures (Figure 8.6)."

# ╔═╡ 8a399c03-3ff6-44f1-8038-bf67d50c6183
md"
A linear regression of the average summer temperature on year, with a student-t(3, 0, 0.03) prior on the slope as in the book's code. The book's code uses the series up to 2022; the book's repository has the series 1952-2013, used here.
"

# ╔═╡ c9e1a7eb-1476-4008-9545-b92fcde987f1
begin
	kilpis = CSV.read(bw_datadir("kilpisjarvi", "kilpisjarvi-summer-temp.csv"), DataFrame; delim = ';')
	year, temp = kilpis.year, kilpis[:, "temp.summer"]
	n_k = length(temp)
end

# ╔═╡ f7741a1f-1943-43b0-9680-168c49c1854c
md"""
The log density is the prior plus the sum of `loglik_terms`, the pointwise log likelihood (Stan's `log_lik`); the half-normal prior on `sigma` is a normal density on the positive `sigma` of `asℝ₊`.

```stan
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real alpha;
  real beta;
  real<lower=0> sigma;
}
model {
  alpha ~ normal(10, 10);
  beta ~ student_t(3, 0, 0.03);
  sigma ~ normal(0, 5);
  y ~ normal(alpha + beta * x, sigma);
}
generated quantities {
  array[N] real y_rep = normal_rng(alpha + beta * x, sigma);
  vector[N] log_lik;
  for (i in 1:N) log_lik[i] = normal_lpdf(y[i] | alpha + beta * x[i], sigma);
}
```
"""

# ╔═╡ cfa3a7ca-0639-4155-ad91-029ca69b93a5
begin
	struct Kilpis
		x::Vector{Float64}
		y::Vector{Float64}
	end
	loglik_terms(m::Kilpis, θ) =
		[logpdf(Normal(θ.alpha + θ.beta * m.x[i], θ.sigma), m.y[i]) for i in eachindex(m.y)]
	function (m::Kilpis)(θ)
		(; alpha, beta, sigma) = θ
		logpdf(Normal(10, 10), alpha) + logpdf(LocationScale(0, 0.03, TDist(3)), beta) +
			logpdf(Normal(0, 5), sigma) + sum(loglik_terms(m, θ))
	end
	t_kilpis = as((alpha = asℝ, beta = asℝ, sigma = asℝ₊))
end;

# ╔═╡ d8dbd9fa-7304-40af-b0ef-9d6cbe026a57
begin
	kilpis_data = (N = n_k, x = Float64.(year .- mean(year)), y = Float64.(temp))
	m_kilpis = Kilpis(kilpis_data.x, kilpis_data.y)
	r_kilpis = dhmc_sample(m_kilpis, t_kilpis; rng = Xoshiro(48927))
	post_kilpis = posterior_df(r_kilpis)
	yrep_k = let rng = Xoshiro(12)
		[rand(rng, Normal(post_kilpis.alpha[d] + post_kilpis.beta[d] * kilpis_data.x[i], post_kilpis.sigma[d]))
			for d in 1:nrow(post_kilpis), i in 1:n_k]
	end
	ll_k = pointwise_loglik(θ -> loglik_terms(m_kilpis, θ), r_kilpis)
	insertcols!(post_summary(post_kilpis, [:alpha, :beta, :sigma]), :R_hat => dhmc_summary(r_kilpis).rhat)
end

# ╔═╡ 1fbc9c3d-351f-4e93-a068-56913b150494
md"
The PIT of observation ``i`` is the share of replications at most ``y_i``. If the predictive distributions are calibrated, the PIT values are close to uniform. The grey area is a simultaneous 95% band for the ECDF of uniform values (Säilynoja, Bürkner and Vehtari 2022); the book shows the POT-uniformity test (Tesso and Vehtari 2026) instead, which is not implemented here. The line is blue when it stays inside the band.
"

# ╔═╡ 75350c64-049b-45e1-99ca-554609bc7ea6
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

# ╔═╡ b06aef6a-e6ee-45f8-ae92-baf2edf6f244
begin
	pit_post = [mean(yrep_k[:, i] .<= temp[i]) for i in 1:n_k]
	pit_loo = loo_pit(yrep_k, temp, ll_k)
end;

# ╔═╡ 769a4d71-daf2-4ceb-bccf-225f169c19bf
let
	f = Figure(; size = (1200, 400))
	ax = Axis(f[1, 1]; xlabel = "Year", ylabel = "Summer temperature (°C)", title = "50% and 90% predictive intervals")
	q(p) = [quantile(c, p) for c in eachcol(yrep_k)]
	rangebars!(ax, year, q(0.05), q(0.95); color = (:steelblue, 0.5))
	rangebars!(ax, year, q(0.25), q(0.75); color = :steelblue, linewidth = 4)
	scatter!(ax, year, temp; color = :black, markersize = 7)
	ax = Axis(f[1, 2]; xlabel = "PIT", ylabel = "ECDF", title = "PIT ECDF")
	pit_ecdf!(ax, pit_post)
	ax = Axis(f[1, 3]; xlabel = "PIT", ylabel = "ECDF difference", title = "PIT ECDF difference")
	pit_ecdf!(ax, pit_post; difference = true)
	f
end

# ╔═╡ 90618592-60ed-4daf-b86c-e09e283d8d3d
let
	q(p) = [quantile(c, p) for c in eachcol(yrep_k)]
	(inside_50 = mean(q(0.25) .<= temp .<= q(0.75)), inside_90 = mean(q(0.05) .<= temp .<= q(0.95)),
	 max_abs_difference_posterior_vs_loo_pit = maximum(abs.(pit_post .- pit_loo)))
end

# ╔═╡ 637d0519-b74b-438b-93c9-a5bd374a9d98
md"
With two parameters and 62 observations, the posterior PIT and the leave-one-out PIT (computed with Pareto-smoothed importance weights, `loo_pit`) are nearly the same:
"

# ╔═╡ 5b55f63f-d0f7-4fc2-b90c-3b69bd2dd7c7
let
	f = Figure(; size = (500, 400))
	ax = Axis(f[1, 1]; xlabel = "PIT", ylabel = "ECDF difference", title = "LOO-PIT ECDF difference")
	pit_ecdf!(ax, pit_loo; difference = true)
	f
end

# ╔═╡ 68910c39-63c5-4940-8bcd-cf1dd956298b
md" ### Prior and posterior predictive checks in a hierarchical model."

# ╔═╡ 51d3d661-3d22-4ba4-b51e-7fdf6916ad3a
md"
The three kinds of replications in the text, for the 8 schools (Section 5.2), with priors normal(0, 20) on ``\mu`` and half-normal(0, 20) on ``\tau`` so that the prior predictive distribution exists: a new building (draw ``\mu, \tau`` from the prior, then new schools and data), a new urn in the same room (keep the posterior ``\mu, \tau``, draw new schools), and the same urn (keep the posterior ``\theta_j`` and draw new data).
"

# ╔═╡ f11379c8-aede-4cc8-a11d-21594f96a159
md"""
In the DynamicHMC translation `theta` (transformed parameters) and the three replications (generated quantities) are computed from the draws below; Stan's `Sample(delta = 0.95)` becomes a target acceptance rate of 0.95 in the warmup stages.

```stan
data {
  int<lower=0> J;
  vector[J] y;
  vector<lower=0>[J] sigma;
}
parameters {
  real mu;
  real<lower=0> tau;
  vector[J] eta;
}
transformed parameters {
  vector[J] theta = mu + tau * eta;
}
model {
  mu ~ normal(0, 20);
  tau ~ normal(0, 20);
  eta ~ std_normal();
  y ~ normal(theta, sigma);
}
generated quantities {
  array[J] real y_same = normal_rng(theta, sigma);
  array[J] real y_new_schools;
  array[J] real y_prior;
  {
    real mu0 = normal_rng(0, 20);
    real tau0 = abs(normal_rng(0, 20));
    for (j in 1:J) {
      y_new_schools[j] = normal_rng(normal_rng(mu, tau), sigma[j]);
      y_prior[j] = normal_rng(normal_rng(mu0, tau0), sigma[j]);
    }
  }
}
```
"""

# ╔═╡ 3816238c-87e4-460e-8a28-fc469311b543
begin
	struct SchoolsRep
		y::Vector{Float64}
		sigma::Vector{Float64}
	end
	function (m::SchoolsRep)(θ)
		(; mu, tau, eta) = θ
		lp = logpdf(Normal(0, 20), mu) + logpdf(Normal(0, 20), tau) + sum(e -> logpdf(Normal(0, 1), e), eta)
		for j in eachindex(m.y)
			lp += logpdf(Normal(mu + tau * eta[j], m.sigma[j]), m.y[j])
		end
		lp
	end
	t_schools_rep = as((mu = asℝ, tau = asℝ₊, eta = as(Vector, 8)))
	warmup_095 = default_warmup_stages(; stepsize_adaptation = DualAveraging(δ = 0.95))
end;

# ╔═╡ 110e0ef1-84da-414a-9bde-7fe7449a6232
begin
	schools = CSV.read(bw_datadir("eight_schools", "eight_schools.csv"), DataFrame)
	schools_data = (J = 8, y = Float64.(schools.y), sigma = Float64.(schools.sigma))
	post_schools = posterior_df(dhmc_sample(SchoolsRep(schools_data.y, schools_data.sigma), t_schools_rep;
		rng = Xoshiro(1), warmup_stages = warmup_095))
	for j in 1:8
		post_schools[!, "theta.$j"] = post_schools.mu .+ post_schools.tau .* post_schools[!, "eta.$j"]
	end
	# generated quantities
	reps = let rng = Xoshiro(13), S = nrow(post_schools), σ = schools_data.sigma
		y_same = [rand(rng, Normal(post_schools[d, "theta.$j"], σ[j])) for d in 1:S, j in 1:8]
		y_new_schools = [rand(rng, Normal(rand(rng, Normal(post_schools.mu[d], post_schools.tau[d])), σ[j]))
			for d in 1:S, j in 1:8]
		y_prior = Matrix{Float64}(undef, S, 8)
		for d in 1:S
			mu0, tau0 = rand(rng, Normal(0, 20)), abs(rand(rng, Normal(0, 20)))
			for j in 1:8
				y_prior[d, j] = rand(rng, Normal(rand(rng, Normal(mu0, tau0)), σ[j]))
			end
		end
		Dict("y_prior" => y_prior, "y_new_schools" => y_new_schools, "y_same" => y_same)
	end
end;

# ╔═╡ bd906be0-ef2a-4542-a440-0e50ef1d0881
let
	f = Figure(; size = (1000, 380))
	ax = Axis(f[1, 1]; xlabel = "Replicated estimate for school A", title = "Three kinds of replication")
	for (k, label, color) in [("y_prior", "prior predictive (new building)", :grey),
			("y_new_schools", "new schools (same room)", :orange), ("y_same", "same schools (same urn)", :blue)]
		density!(ax, clamp.(reps[k][:, 1], -150, 150); color = (color, 0.3), strokecolor = color, strokewidth = 1, label = label)
	end
	vlines!(ax, [schools.y[1]]; color = :black, linewidth = 2)
	axislegend(ax; position = :lt)
	hideydecorations!(ax)
	ax = Axis(f[1, 2]; xlabel = "max of the 8 replicated estimates", title = "T(y) = max(y)")
	for (k, color) in [("y_prior", :grey), ("y_new_schools", :orange), ("y_same", :blue)]
		density!(ax, clamp.(vec(maximum(reps[k]; dims = 2)), -50, 200); color = (color, 0.3), strokecolor = color, strokewidth = 1)
	end
	vlines!(ax, [maximum(schools.y)]; color = :black, linewidth = 2)
	hideydecorations!(ax)
	f
end

# ╔═╡ 1a4662e4-a5b4-4c9f-ade0-334ef169de93
Dict(k => round(mean(vec(maximum(reps[k]; dims = 2)) .>= maximum(schools.y)); digits = 2) for k in keys(reps))

# ╔═╡ 407aa44e-b63a-40c3-b25e-0f41f17940a9
md"
None of the checks finds the largest estimate (28 in school A) surprising. The prior predictive distribution is much wider, as it allows any room in the building.
"

# ╔═╡ 87e26d44-64c5-4a77-8e4f-6140121cc7be
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, and the posteriors of the DynamicHMC translations side by side (`z` is the difference of the means in Stan posterior sds). Set `BWP_STAN=true` (and have a CmdStan installation) to run them."

# ╔═╡ 4fe45aa5-2dca-4c8b-8f05-49a4a5173f04
stan_normal_rep = "
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ student_t(3, 0, 100);
  sigma ~ student_t(3, 0, 50);
  y ~ normal(mu, sigma);
}
generated quantities {
  array[N] real y_rep = normal_rng(rep_vector(mu, N), sigma);
}
";

# ╔═╡ 86d84d05-026e-4d85-a3f9-e064cf91cbb6
stan_binomial_rep = "
data {
  int<lower=0> N;
  int<lower=1> trials;
  array[N] int<lower=0, upper=trials> y;
}
parameters {
  real a;
}
model {
  a ~ student_t(3, 0, 2.5);
  y ~ binomial_logit(trials, a);
}
generated quantities {
  array[N] int y_rep = binomial_rng(rep_array(trials, N), rep_vector(inv_logit(a), N));
}
";

# ╔═╡ 61ea6f23-7b77-4b1e-a021-1092a3ce6daf
stan_kilpis = "
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real alpha;
  real beta;
  real<lower=0> sigma;
}
model {
  alpha ~ normal(10, 10);
  beta ~ student_t(3, 0, 0.03);
  sigma ~ normal(0, 5);
  y ~ normal(alpha + beta * x, sigma);
}
generated quantities {
  array[N] real y_rep = normal_rng(alpha + beta * x, sigma);
  vector[N] log_lik;
  for (i in 1:N) log_lik[i] = normal_lpdf(y[i] | alpha + beta * x[i], sigma);
}
";

# ╔═╡ 19c2a509-8a53-47ce-99c1-da9b7ccd5cae
stan_schools_rep = "
data {
  int<lower=0> J;
  vector[J] y;
  vector<lower=0>[J] sigma;
}
parameters {
  real mu;
  real<lower=0> tau;
  vector[J] eta;
}
transformed parameters {
  vector[J] theta = mu + tau * eta;
}
model {
  mu ~ normal(0, 20);
  tau ~ normal(0, 20);
  eta ~ std_normal();
  y ~ normal(theta, sigma);
}
generated quantities {
  array[J] real y_same = normal_rng(theta, sigma);
  array[J] real y_new_schools;
  array[J] real y_prior;
  {
    real mu0 = normal_rng(0, 20);
    real tau0 = abs(normal_rng(0, 20));
    for (j in 1:J) {
      y_new_schools[j] = normal_rng(normal_rng(mu, tau), sigma[j]);
      y_prior[j] = normal_rng(normal_rng(mu0, tau0), sigma[j]);
    }
  }
}
";

# ╔═╡ 7457f78f-6551-4c91-860f-e1c9b91d10b2
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ d89196e0-257c-453d-b279-c3360347c31a
if compare_stan
	using CmdStan
end

# ╔═╡ e24337e5-9b24-4804-a772-332d86ecdb95
if compare_stan
	res_lnorm = compare_with_stan("normal_rep", stan_normal_rep, (N = 15, y = y_lnorm), post_lnorm; seed = 1)
	res_bb = compare_with_stan("binomial_rep_bb", stan_binomial_rep, (N = 15, trials = 7, y = y_bb), post_bb; seed = 1)
	res_groups = compare_with_stan("binomial_rep_groups", stan_binomial_rep, (N = 70, trials = 6, y = y_groups),
		post_groups; seed = 1)
	vcat(res_lnorm.comparison, res_bb.comparison, res_groups.comparison)
end

# ╔═╡ e88226e8-0ee9-410f-8c19-427ae1bc8352
if compare_stan
	res_kilpis = compare_with_stan("kilpis", stan_kilpis, kilpis_data, post_kilpis; seed = 48927)
	res_kilpis.comparison
end

# ╔═╡ a7146103-4325-4141-a21c-fa9e2e86233f
if compare_stan
	res_schools = compare_with_stan("schools_rep", stan_schools_rep, schools_data, post_schools;
		method = Sample(; delta = 0.95), seed = 1)
	res_schools.comparison
end

# ╔═╡ f848a274-932a-43a1-b4ff-263aaf5e2866
if compare_stan
	stan_comparison = vcat(res_lnorm.comparison, res_bb.comparison, res_groups.comparison, res_kilpis.comparison,
		res_schools.comparison; cols = :union)
end

# ╔═╡ 27bf14e7-edb2-4a71-b055-34edd3aa5645
md"
###### Elapsed times in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, the number to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"

# ╔═╡ a3ecd34c-f30a-481e-8b6f-17d57c044bce
if compare_stan
	stan_timing = DataFrame([res_lnorm.timing, res_bb.timing, res_groups.timing, res_kilpis.timing, res_schools.timing])
end

# ╔═╡ Cell order:
# ╠═68cb7591-294e-481c-b6d7-bb11e9e85526
# ╠═1979a4e2-79dd-41c5-bcca-008d71010867
# ╠═539617c8-a382-4179-9a2d-b2bcce3172e3
# ╟─496bccf1-66b9-49b0-bd8d-f38788692059
# ╟─f5ad459e-2d32-4a4b-bee0-5f87582647eb
# ╠═e0222210-51bf-4f1e-b58e-34958fefddf9
# ╟─1fdb87ff-7a78-48c3-afed-3f595184dec5
# ╠═b2722b3d-63e5-4b00-af2f-0a0fbed40971
# ╟─b5986773-1ef4-4ed5-af6d-fbf258cf12cc
# ╟─b45bddcf-6419-4742-8b18-3ac36c498c3b
# ╠═206cc12c-77ce-49cd-aa71-9acf1c923afa
# ╟─2e337839-2a8d-47e2-8e33-dad3a919eef2
# ╠═ebeb8d1d-8277-43ad-8b12-cd891dd6ac48
# ╟─9e229a5f-1f22-476d-962b-f1fdd0ba4a32
# ╠═5bdf8aab-1279-4b02-a44f-4d3e54836e51
# ╠═07970197-d3ee-4930-a7ce-f060860f4861
# ╠═d2785b3e-25f6-4c0b-818b-74dc8275817e
# ╠═a67ce996-d1f9-4a64-8589-22087e7d5de0
# ╟─f5cb37e0-ace4-41c9-aafa-d6c5f5e59586
# ╠═b3fcb2c1-42be-418d-936f-4910322889a2
# ╟─4965247c-6b2e-45d9-9d90-21bc03a4cd28
# ╟─8a399c03-3ff6-44f1-8038-bf67d50c6183
# ╠═c9e1a7eb-1476-4008-9545-b92fcde987f1
# ╟─f7741a1f-1943-43b0-9680-168c49c1854c
# ╠═cfa3a7ca-0639-4155-ad91-029ca69b93a5
# ╠═d8dbd9fa-7304-40af-b0ef-9d6cbe026a57
# ╟─1fbc9c3d-351f-4e93-a068-56913b150494
# ╠═75350c64-049b-45e1-99ca-554609bc7ea6
# ╠═b06aef6a-e6ee-45f8-ae92-baf2edf6f244
# ╠═769a4d71-daf2-4ceb-bccf-225f169c19bf
# ╠═90618592-60ed-4daf-b86c-e09e283d8d3d
# ╟─637d0519-b74b-438b-93c9-a5bd374a9d98
# ╠═5b55f63f-d0f7-4fc2-b90c-3b69bd2dd7c7
# ╟─68910c39-63c5-4940-8bcd-cf1dd956298b
# ╟─51d3d661-3d22-4ba4-b51e-7fdf6916ad3a
# ╟─f11379c8-aede-4cc8-a11d-21594f96a159
# ╠═3816238c-87e4-460e-8a28-fc469311b543
# ╠═110e0ef1-84da-414a-9bde-7fe7449a6232
# ╠═bd906be0-ef2a-4542-a440-0e50ef1d0881
# ╠═1a4662e4-a5b4-4c9f-ade0-334ef169de93
# ╟─407aa44e-b63a-40c3-b25e-0f41f17940a9
# ╟─87e26d44-64c5-4a77-8e4f-6140121cc7be
# ╠═4fe45aa5-2dca-4c8b-8f05-49a4a5173f04
# ╠═86d84d05-026e-4d85-a3f9-e064cf91cbb6
# ╠═61ea6f23-7b77-4b1e-a021-1092a3ce6daf
# ╠═19c2a509-8a53-47ce-99c1-da9b7ccd5cae
# ╠═7457f78f-6551-4c91-860f-e1c9b91d10b2
# ╠═d89196e0-257c-453d-b279-c3360347c31a
# ╠═e24337e5-9b24-4804-a772-332d86ecdb95
# ╠═e88226e8-0ee9-410f-8c19-427ae1bc8352
# ╠═a7146103-4325-4141-a21c-fa9e2e86233f
# ╠═f848a274-932a-43a1-b4ff-263aaf5e2866
# ╟─27bf14e7-edb2-4a71-b055-34edd3aa5645
# ╠═a3ecd34c-f30a-481e-8b6f-17d57c044bce
