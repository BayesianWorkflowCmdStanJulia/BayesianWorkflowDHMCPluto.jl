### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ af480b13-b091-4f69-89a3-8b9582ee832c
using Pkg

# ╔═╡ 74d9d08e-ac4d-47c3-9522-b1f319ca6685
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 390486c4-c34d-4082-af63-a2697a27bcb1
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ e8e09196-69c9-467a-b726-90389cf92fc1
md" ## Chapter 28.1-28.2 - Models for regression coefficients and variable selection, student grades: priors for regression coefficients."

# ╔═╡ f36fd5d6-778a-48fc-9ce5-62df015d70b4
md" ##### Set page layout for notebook."

# ╔═╡ ef0c0f63-f9dc-49d6-87c1-489333538027
notebook_layout()

# ╔═╡ bd480983-20ee-4f75-929f-abf56dc63aeb
md"""
Predicting the median exam grades in mathematics (382 students) and Portuguese (657 students) from 26 predictors. With many predictors the prior on the coefficients matters: a flat or wide normal prior favors overfitting, while scaled normal, regularized horseshoe and R2D2 priors keep the implied prior on ``R^2`` reasonable.

The Stan programs of the CmdStan notebook are translated to DynamicHMC.jl models (each shown below its Stan code); the Stan programs themselves run only in the comparison section at the end of the notebook (`BWP_STAN=true`).
"""

# ╔═╡ b247d583-5cf9-4d1d-8080-d86d129390af
begin
	predictors = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu", "traveltime",
		"studytime", "failures", "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet",
		"romantic", "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences"]
	student = CSV.read(bw_datadir("student", "student-merged-all.csv"), DataFrame; missingstring = "NA")
	# median of the (up to 3) exam grades of a subject, a grade of 0 means the exam was not taken;
	# students with a missing predictor are dropped; the predictors are standardized
	function grades(subject)
		G = Matrix{Union{Missing, Float64}}(student[:, ["G$(k)$subject" for k in 1:3]])
		G[coalesce.(G .== 0, false)] .= missing
		g = [all(ismissing, r) ? NaN : median(skipmissing(r)) for r in eachrow(G)]
		keep = isfinite.(g) .& [all(!ismissing, r) for r in eachrow(student[:, predictors])]
		X = Float64.(Matrix(student[keep, predictors]))
		(y = g[keep], X = (X .- mean(X; dims = 1)) ./ std(X; dims = 1))
	end
	mat = grades("mat")
	por = grades("por")
	(n_math = length(mat.y), n_portuguese = length(por.y), sd_math = std(mat.y), sd_portuguese = std(por.y))
end

# ╔═╡ 19105762-941d-4902-ba8c-a34669519099
let
	f = Figure(; size = (900, 300))
	for (i, (d, l)) in enumerate([(mat, "Median math exam score"), (por, "Median Portuguese exam score")])
		ax = Axis(f[1, i]; xlabel = l, yticksvisible = false, yticklabelsvisible = false)
		c = countmap(d.y); barplot!(ax, collect(keys(c)), collect(values(c)); width = 0.45, color = :steelblue)
	end
	f
end

# ╔═╡ ea851480-78fc-46dc-a305-a8699d396c80
md"
Figure 28.1: the distributions of the median exam scores. Each student had 1 to 3 exam scores in each subject.

As in the book's code, all predictors, also the binary ones, are standardized to standard deviation 1.
"

# ╔═╡ 08c46cb2-ab09-4f7e-9da6-62888681cfc6
md" ### 28.2 Models for regression coefficients."

# ╔═╡ b73cf995-2a8b-4fc8-a3ad-e5921402f681
md"
The coefficients get a flat prior (`scale_b = 0`), or independent normal priors with scale `scale_b`, in the first Stan program; the intercept and residual scale get brms' default Student-t priors.
"

# ╔═╡ c58e090f-71c2-4762-a086-d2366a58176d
# Helpers, candidates for the support package:
# the normal log density of a vector without its constant term (as Stan's `~`); `dot(r, r)`
# keeps the automatic differentiation cheap (as in 12.03), and Stan's student_t_lpdf without
# its constant term
begin
	normal_lpdf_sum(y, mu, sigma::Real) = (r = y .- mu; -dot(r, r) / (2 * sigma^2) - length(y) * log(sigma))
	student_t_lpdf(x, nu, mu, s) = -(nu + 1) / 2 * log1p(((x - mu) / s)^2 / nu) - log(s)
end;

# ╔═╡ c66f5ce7-c679-4e8e-b221-47a9869ee7e2
md"""###### The Stan program of the CmdStan notebook (`stan_normal`):
```stan
// linear regression with independent normal(0, scale_b) priors on the coefficients
data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;          // standardized predictors
  vector[N] y;
  real<lower=0> scale_b;   // 0 means a flat prior
  real loc_alpha;
  real<lower=0> scale_alpha;
  real<lower=0> scale_sigma;
}
parameters {
  real alpha;
  vector[K] b;
  real<lower=0> sigma;
}
model {
  alpha ~ student_t(3, loc_alpha, scale_alpha);
  if (scale_b > 0) b ~ normal(0, scale_b);
  sigma ~ student_t(3, 0, scale_sigma);
  y ~ normal_id_glm(X, alpha, b, sigma);
}
generated quantities {
  vector[N] log_lik;
  real R2;
  {
    vector[N] mu = alpha + X * b;
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | mu[n], sigma);
    R2 = variance(mu) / (variance(mu) + square(sigma));
  }
}
```
###### The DynamicHMC translation: the struct holds the data NamedTuple that is also passed to Stan (`standata` below). `normal_id_glm` is the normal log density of `y` around ``\alpha + Xb``; `coefs(m, θ)` returns the coefficients ``b`` (for the horseshoe and R2D2 models below a transformed parameter). The `if` depends on the data only, so the model is sampled with `ad = :ReverseDiff` (a compiled tape). `log_lik` and `R2` are computed from the draws (`student_post` below)."""

# ╔═╡ f49fa0eb-f13b-44bd-ace5-fda614be5139
begin
	struct StudentNormal{D}
		d::D
	end
	coefs(m::StudentNormal, θ) = θ.b
	function (m::StudentNormal)(θ)
		(; alpha, sigma) = θ
		d = m.d
		b = coefs(m, θ)
		lp = student_t_lpdf(alpha, 3, d.loc_alpha, d.scale_alpha) + student_t_lpdf(sigma, 3, 0, d.scale_sigma)
		if d.scale_b > 0
			lp += -dot(b, b) / (2 * d.scale_b^2)
		end
		lp + normal_lpdf_sum(d.y, alpha .+ d.X * b, sigma)
	end
	t_normal(K) = as((alpha = asℝ, b = as(Array, K), sigma = asℝ₊))
end;

# ╔═╡ 893d12a7-1fca-476d-b9ce-860a8bcfb136
# data for the Stan programs, with brms' default priors for the intercept and the residual scale
standata(d; kw...) = (N = length(d.y), K = size(d.X, 2), X = d.X, y = d.y, loc_alpha = median(d.y),
	scale_alpha = max(2.5, mad(d.y; normalize = true)), scale_sigma = max(2.5, mad(d.y; normalize = true)), kw...);

# ╔═╡ ad8a64fd-a5cf-4d50-9eae-6163ee249b8f
# Stan's generated quantities: the coefficients `b` (also when they are a transformed parameter)
# and `R2`, added to the draws; `mu_of` and `ll_of` give the linear predictor and `log_lik`
# (draws × observations)
begin
	mu_of(post, X) = post.alpha .+ Matrix(post[:, ["b.$k" for k in 1:size(X, 2)]]) * X'
	ll_of(post, d) = logpdf.(Normal.(mu_of(post, d.X), post.sigma), permutedims(d.y))
	function student_post(m, r)
		post = posterior_df(r)
		B = pointwise_loglik(θ -> coefs(m, θ), r)   # draws × K, in the order of posterior_df
		for k in axes(B, 2)
			post[!, "b.$k"] = B[:, k]
		end
		mu = mu_of(post, m.d.X)
		v = vec(var(mu; dims = 2))
		post.R2 = v ./ (v .+ post.sigma .^ 2)
		post
	end
	# the number of divergent transitions of all chains (as in 04)
	divergences(r::DHMCResult) = count(ts -> DynamicHMC.is_divergent(ts.termination),
		reduce(vcat, [c.tree_statistics for c in r.chains]))
end;

# ╔═╡ a5f8ceaa-72c4-463d-ab05-6f102e501993
# LOO-R2 as in brms' loo_R2: PSIS-LOO means of the linear predictor and Bayesian bootstrap draws
function loo_R2(mu, ll, y; nb = 4000, rng = Xoshiro(1))
	w, _ = psis_weights(ll)
	e = y .- vec(sum(w .* mu; dims = 1))
	map(1:nb) do _
		a = -log.(rand(rng, length(y))); a ./= sum(a)
		vw(v) = sum(a .* (v .- sum(a .* v)) .^ 2)
		1 - vw(e) / vw(y)
	end
end;

# ╔═╡ ca7a8444-45a3-4a2d-8234-2840c2a59538
begin
	m_flat = StudentNormal(standata(mat; scale_b = 0.0))
	r_flat = dhmc_sample(m_flat, t_normal(26); rng = Xoshiro(1), ad = :ReverseDiff)
	post_flat = student_post(m_flat, r_flat)
	r2_flat = loo_R2(mu_of(post_flat, mat.X), ll_of(post_flat, mat), mat.y)
	(bayes_R2 = round(mean(post_flat.R2); digits = 2), loo_R2 = round(mean(r2_flat); digits = 2))
end

# ╔═╡ a2f55c27-e34c-47ce-a5ba-8af0013f094d
md"
Book: Bayesian ``R^2`` 0.32 and LOO-``R^2`` 0.19. Here both are lower (0.28 and 0.14, as in the CmdStan notebook), but the difference that shows the overfitting is similar. (With the data file of the book's repository, the least squares fit has LOO-``R^2`` 0.14 as well.)
"

# ╔═╡ 6a5e04ef-c515-4aa7-9df1-b7c8db044a16
# marginal posteriors as densities scaled to the same height, as bayesplot's mcmc_areas (98% outer range)
function areas!(ax, draws::AbstractMatrix, names; prob = 0.5, prob_outer = 0.98)
	n = length(names)
	for (j, v) in enumerate(eachcol(draws))
		lo, hi = quantile(v, [(1 - prob_outer) / 2, (1 + prob_outer) / 2])
		k = kde(v)
		x = range(lo, hi; length = 200); dens = pdf(k, x); dens ./= maximum(dens) / 0.9
		base = n - j + 1
		band!(ax, x, fill(base, length(x)), base .+ dens; color = (:lightblue, 0.6))
		lines!(ax, x, base .+ dens; color = :steelblue)
		mi = median(v); lines!(ax, [mi, mi], [base, base + pdf(k, mi) / (maximum(pdf(k, x)) / 0.9)]; color = :darkblue)
	end
	vlines!(ax, [0]; color = :grey, linestyle = :dash)
	ax.yticks = (n:-1:1, names)
	ax
end;

# ╔═╡ d34c3dfa-82f4-41a4-a4a1-b42c8c764b13
let
	f = Figure(; size = (700, 650))
	ax = Axis(f[1, 1]; xlabel = "Coefficient")
	areas!(ax, Matrix(post_flat[:, ["b.$k" for k in 1:26]]), predictors)
	xlims!(ax, -1.5, 1.5)
	f
end

# ╔═╡ 40699a5a-0fa9-4987-9073-4b38d8c67296
md"
Figure 28.2: marginal posteriors of the coefficients with a flat prior, for the median math exam scores.
"

# ╔═╡ fe551de0-5f25-4404-925e-c1e502146cfa
md"
#### Implied priors on ``R^2``

The four priors: wide normal(0, 2.5); scaled normal with standard deviation ``\sqrt{0.3/26}\,\text{sd}(y)``; the regularized horseshoe with a prior guess of 6 relevant coefficients; and R2D2 with a beta(1, 2) prior on ``R^2`` (mean 1/3, precision 3) and concentration 1/2.
"

# ╔═╡ 9982030b-f3ca-4b36-b888-bc6547f09501
md"""###### The Stan program of the CmdStan notebook (`stan_rhs`):
```stan
// linear regression with the regularized horseshoe prior (as brms' horseshoe(), df 1, slab df 4)
data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  vector[N] y;
  real<lower=0> scale_global;  // multiplied by sigma
  real<lower=0> scale_slab;
  real loc_alpha;
  real<lower=0> scale_alpha;
  real<lower=0> scale_sigma;
}
parameters {
  real alpha;
  vector[K] z;
  vector<lower=0>[K] lambda;
  real<lower=0> tau;
  real<lower=0> c2_aux;
  real<lower=0> sigma;
}
transformed parameters {
  vector[K] b;
  {
    real c2 = square(scale_slab) * c2_aux;
    vector[K] lambda_tilde = sqrt(c2 * square(lambda) ./ (c2 + square(tau) * square(lambda)));
    b = z .* lambda_tilde * tau;
  }
}
model {
  alpha ~ student_t(3, loc_alpha, scale_alpha);
  z ~ std_normal();
  lambda ~ student_t(1, 0, 1);
  tau ~ student_t(1, 0, scale_global * sigma);
  c2_aux ~ inv_gamma(2, 2);
  sigma ~ student_t(3, 0, scale_sigma);
  y ~ normal_id_glm(X, alpha, b, sigma);
}
generated quantities {
  vector[N] log_lik;
  real R2;
  {
    vector[N] mu = alpha + X * b;
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | mu[n], sigma);
    R2 = variance(mu) / (variance(mu) + square(sigma));
  }
}
```
###### The DynamicHMC translation: the transformed parameter `b` is `coefs(m, θ)`. `student_t(1, 0, 1)` on ``\lambda > 0`` is a half-Cauchy, ``-\log(1 + \lambda^2)`` up to a constant; the scale of the prior on `tau` depends on `sigma`, so its ``-\log(\text{scale})`` term is kept (it is in `student_t_lpdf`). Stan's `inv_gamma(2, 2)` is `InverseGamma(2, 2)` (shape, scale). 56 parameters, sampled with `ad = :ReverseDiff`."""

# ╔═╡ 093578cb-ad52-411d-bc8a-9a36c312695e
begin
	struct StudentRHS{D}
		d::D
	end
	function coefs(m::StudentRHS, θ)
		(; z, lambda, tau, c2_aux) = θ
		c2 = m.d.scale_slab^2 * c2_aux
		z .* sqrt.(c2 .* lambda .^ 2 ./ (c2 .+ tau^2 .* lambda .^ 2)) .* tau
	end
	function (m::StudentRHS)(θ)
		(; alpha, z, lambda, tau, c2_aux, sigma) = θ
		d = m.d
		b = coefs(m, θ)
		student_t_lpdf(alpha, 3, d.loc_alpha, d.scale_alpha) - dot(z, z) / 2 - sum(log1p, lambda .^ 2) +
			student_t_lpdf(tau, 1, 0, d.scale_global * sigma) + logpdf(InverseGamma(2, 2), c2_aux) +
			student_t_lpdf(sigma, 3, 0, d.scale_sigma) + normal_lpdf_sum(d.y, alpha .+ d.X * b, sigma)
	end
	t_rhs(K) = as((alpha = asℝ, z = as(Array, K), lambda = as(Vector, asℝ₊, K), tau = asℝ₊,
		c2_aux = asℝ₊, sigma = asℝ₊))
end;

# ╔═╡ bc982760-a1ec-4b21-931a-6db698b6a4f9
md"""###### The Stan program of the CmdStan notebook (`stan_r2d2`):
```stan
// linear regression with the R2D2 prior (as brms' R2D2(), for standardized predictors)
data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  vector[N] y;
  real<lower=0, upper=1> mean_R2;
  real<lower=0> prec_R2;
  real<lower=0> cons_D2;
  real loc_alpha;
  real<lower=0> scale_alpha;
  real<lower=0> scale_sigma;
}
parameters {
  real alpha;
  vector[K] z;
  real<lower=0, upper=1> R2_prior;   // the R2 of the prior, R2 / (1 - R2) = tau2 / sigma2
  simplex[K] phi;
  real<lower=0> sigma;
}
transformed parameters {
  vector[K] b = z .* sqrt(phi * R2_prior / (1 - R2_prior)) * sigma;
}
model {
  alpha ~ student_t(3, loc_alpha, scale_alpha);
  z ~ std_normal();
  R2_prior ~ beta(mean_R2 * prec_R2, (1 - mean_R2) * prec_R2);
  phi ~ dirichlet(rep_vector(cons_D2, K));
  sigma ~ student_t(3, 0, scale_sigma);
  y ~ normal_id_glm(X, alpha, b, sigma);
}
generated quantities {
  vector[N] log_lik;
  real R2;
  {
    vector[N] mu = alpha + X * b;
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | mu[n], sigma);
    R2 = variance(mu) / (variance(mu) + square(sigma));
  }
}
```
###### The DynamicHMC translation: `simplex[K] phi` is `UnitSimplex(K)` and `R2_prior` (between 0 and 1) is `as𝕀`; the Dirichlet log density is ``(c - 1) \sum_k \log \phi_k`` up to a constant. 54 parameters, sampled with `ad = :ReverseDiff`."""

# ╔═╡ 42964f95-07da-42a3-9e34-690e332ae4bb
begin
	struct StudentR2D2{D}
		d::D
	end
	coefs(m::StudentR2D2, θ) = θ.z .* sqrt.(θ.phi .* (θ.R2_prior / (1 - θ.R2_prior))) .* θ.sigma
	function (m::StudentR2D2)(θ)
		(; alpha, z, R2_prior, phi, sigma) = θ
		d = m.d
		b = coefs(m, θ)
		student_t_lpdf(alpha, 3, d.loc_alpha, d.scale_alpha) - dot(z, z) / 2 +
			logpdf(Beta(d.mean_R2 * d.prec_R2, (1 - d.mean_R2) * d.prec_R2), R2_prior) +
			(d.cons_D2 - 1) * sum(log, phi) +
			student_t_lpdf(sigma, 3, 0, d.scale_sigma) + normal_lpdf_sum(d.y, alpha .+ d.X * b, sigma)
	end
	t_r2d2(K) = as((alpha = asℝ, z = as(Array, K), R2_prior = as𝕀, phi = UnitSimplex(K), sigma = asℝ₊))
end;

# ╔═╡ 1ec989ae-90b2-4f3a-be43-d1b3dd0a1154
r2d2_prior = (mean_R2 = 1 / 3, prec_R2 = 3.0, cons_D2 = 0.5);

# ╔═╡ 7c2132db-15cc-4516-96ec-0ec14c2d64c6
begin
	p0 = 6
	n_mat, K = size(mat.X)
	prior_data = Dict(
		"Wide normal" => (scale_b = 2.5,),
		"Scaled normal" => (scale_b = sqrt(0.3 / K) * std(mat.y),),
		"Horseshoe" => (scale_global = p0 / (K - p0) / sqrt(n_mat), scale_slab = std(mat.y) / sqrt(p0) * sqrt(0.3)),
		"R2D2" => r2d2_prior)
	prior_names = ["Wide normal", "Scaled normal", "Horseshoe", "R2D2"]
end;

# ╔═╡ 975da9e3-dcc4-4e40-afdd-885f08f40251
md"
The book samples the priors with brms (`sample_prior = \"only\"`). Here the implied prior on ``R^2`` is computed with independent draws from the priors, for the same predictors:
"

# ╔═╡ 0c7836e2-85ef-45fd-9cac-b947b4ed6330
# R2 of draws from the priors of the coefficients and the residual scale
function prior_R2(name, X; ndraws = 20_000, rng = Xoshiro(1))
	N, K = size(X)
	s0 = standata(mat).scale_sigma
	map(1:ndraws) do _
		sigma = abs(rand(rng, TDist(3))) * s0
		z = randn(rng, K)
		b = if name == "Wide normal" || name == "Scaled normal"
			prior_data[name].scale_b .* z
		elseif name == "Horseshoe"
			pd = prior_data[name]
			lambda = abs.(rand(rng, Cauchy(), K)); tau = abs(rand(rng, Cauchy())) * pd.scale_global * sigma
			c2 = pd.scale_slab^2 * rand(rng, InverseGamma(2, 2))
			z .* sqrt.(c2 .* lambda .^ 2 ./ (c2 .+ tau^2 .* lambda .^ 2)) .* tau
		else
			R2 = rand(rng, Beta(r2d2_prior.mean_R2 * r2d2_prior.prec_R2, (1 - r2d2_prior.mean_R2) * r2d2_prior.prec_R2))
			phi = rand(rng, Dirichlet(K, r2d2_prior.cons_D2))
			z .* sqrt.(phi .* R2 ./ (1 - R2)) .* sigma
		end
		v = var(X * b)
		v / (v + sigma^2)
	end
end;

# ╔═╡ 6996ac17-ed01-449a-b0d5-ed1dcffc8935
begin
	# DynamicHMC's `Sample(delta = 0.95)` for the horseshoe, as in the CmdStan notebook
	delta_95 = default_warmup_stages(; stepsize_adaptation = DualAveraging(δ = 0.95))
	models_prior = Dict(
		"Wide normal" => (StudentNormal(standata(mat; prior_data["Wide normal"]...)), t_normal(K), default_warmup_stages()),
		"Scaled normal" => (StudentNormal(standata(mat; prior_data["Scaled normal"]...)), t_normal(K), default_warmup_stages()),
		"Horseshoe" => (StudentRHS(standata(mat; prior_data["Horseshoe"]...)), t_rhs(K), delta_95),
		"R2D2" => (StudentR2D2(standata(mat; r2d2_prior...)), t_r2d2(K), default_warmup_stages()))
	fits_prior = Dict(n => dhmc_sample(m, t; rng = Xoshiro(1), ad = :ReverseDiff, warmup_stages = ws)
		for (n, (m, t, ws)) in models_prior)
	posts_prior = Dict(n => student_post(models_prior[n][1], fits_prior[n]) for n in prior_names)
	R2_prior = Dict(n => prior_R2(n, mat.X) for n in prior_names)
	R2_loo = Dict(n => loo_R2(mu_of(p, mat.X), ll_of(p, mat), mat.y) for (n, p) in posts_prior)
	DataFrame(prior = prior_names,
		prior_R2_median = [round(median(R2_prior[n]); digits = 2) for n in prior_names],
		bayes_R2 = [round(mean(posts_prior[n].R2); digits = 2) for n in prior_names],
		loo_R2 = [round(mean(R2_loo[n]); digits = 2) for n in prior_names],
		loo_R2_90 = [round.(quantile(R2_loo[n], [0.05, 0.95]); digits = 2) for n in prior_names],
		divergent = [divergences(fits_prior[n]) for n in prior_names])
end

# ╔═╡ be1e7fd9-888a-4708-873b-aa90b44d1672
md"
The regularized horseshoe is sampled with a target acceptance rate of 0.95 (Stan's `adapt_delta = 0.95`), as in the CmdStan notebook, where Stan had a few divergent transitions with the default 0.8. DynamicHMC has none here.
"

# ╔═╡ e549256f-8e64-4ac4-887f-41fde9855444
let
	f = Figure(; size = (1000, 600))
	styles = Dict("Wide normal" => :solid, "Scaled normal" => :dash, "Horseshoe" => :dot, "R2D2" => :dashdot)
	panels = [("a) Implied prior on R²", R2_prior, (0, 1)), ("b) Implied prior on R²", R2_prior, (0, 0.5)),
		("c) Posterior R²", Dict(n => posts_prior[n].R2 for n in prior_names), (0, 0.5)), ("d) LOO-R²", R2_loo, (0, 0.5))]
	for (i, (t, D, lim)) in enumerate(panels)
		ax = Axis(f[(i - 1) ÷ 2 + 1, (i - 1) % 2 + 1]; title = t, xlabel = "R²", yticksvisible = false, yticklabelsvisible = false)
		for n in prior_names
			v = D[n]
			k = kde(v; boundary = (min(minimum(v), 0.0) - 0.01, max(maximum(v), 1.0) + 0.01))
			x = range(lim...; length = 300)
			lines!(ax, x, pdf(k, x); linestyle = styles[n], color = :black, label = n)
		end
		xlims!(ax, lim...)
		i == 1 && axislegend(ax; position = :ct)
	end
	f
end

# ╔═╡ 9c56045a-e14e-47fc-9651-398b34cb2498
md"
Figure 28.3: (a) the implied priors on ``R^2``, (b) a section of them, (c) the posterior and (d) the LOO-``R^2`` distributions. The wide normal prior strongly favors ``R^2`` near 1 and pushes the posterior toward higher values (overfitting); the other three priors slightly favor smaller values.
"

# ╔═╡ 7dc79116-0dec-46a6-8dd1-615824d426e7
begin
	loos_prior = Dict(n => psisloo(ll_of(posts_prior[n], mat))[2] for n in prior_names)
	loo_compare([n => loos_prior[n] for n in ["R2D2", "Scaled normal", "Horseshoe", "Wide normal"]])
end

# ╔═╡ 1a5643e4-0da7-47f8-a5bb-66190fc4ee25
let d = loos_prior["R2D2"] .- loos_prior["Wide normal"]
	(Pr_R2D2_better_than_wide_normal = round(cdf(Normal(), sum(d) / sqrt(length(d) * var(d))); digits = 2),)
end

# ╔═╡ 2d0b16d1-b4a7-4485-a5a4-840156c1dff9
md"
Book: compared to R2D2, scaled normal -0.4 (1.6), horseshoe -0.5 (0.5) and wide normal -4.1 (2.6); R2D2 is better than the wide normal prior with probability 0.94. (CmdStan notebook: -0.0 (1.2), -1.1 (0.2), -3.9 (2.6) and 0.93.) Here the scaled normal prior comes out on top, 0.5 (1.2) ahead of R2D2; horseshoe and wide normal are 0.9 (1.4) and 3.9 (1.7) behind the scaled normal prior, and R2D2 is better than the wide normal prior with probability 0.90. The differences between the scaled normal, horseshoe and R2D2 priors are well within their standard errors, as in the book; PSIS-LOO differences of this size also vary from one set of draws to another.
"

# ╔═╡ 34b040f5-7329-4e73-96a4-6ef35766d9a7
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, and both posteriors side by side (parameters, the coefficients `b` and `R2`). Set `BWP_STAN=true` (and have a CmdStan installation) to run them. The horseshoe's local scales `lambda` have a half-Cauchy-like posterior tail for the irrelevant predictors (with the slab, the likelihood does not shrink them), so their means and sds are not stable between runs."

# ╔═╡ b472487d-2543-4cda-9e60-54af65f5b44c
stan_normal = "
// linear regression with independent normal(0, scale_b) priors on the coefficients
data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;          // standardized predictors
  vector[N] y;
  real<lower=0> scale_b;   // 0 means a flat prior
  real loc_alpha;
  real<lower=0> scale_alpha;
  real<lower=0> scale_sigma;
}
parameters {
  real alpha;
  vector[K] b;
  real<lower=0> sigma;
}
model {
  alpha ~ student_t(3, loc_alpha, scale_alpha);
  if (scale_b > 0) b ~ normal(0, scale_b);
  sigma ~ student_t(3, 0, scale_sigma);
  y ~ normal_id_glm(X, alpha, b, sigma);
}
generated quantities {
  vector[N] log_lik;
  real R2;
  {
    vector[N] mu = alpha + X * b;
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | mu[n], sigma);
    R2 = variance(mu) / (variance(mu) + square(sigma));
  }
}
";

# ╔═╡ e550d9a3-da71-4d3e-88ae-8f9cad984da8
stan_rhs = "
// linear regression with the regularized horseshoe prior (as brms' horseshoe(), df 1, slab df 4)
data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  vector[N] y;
  real<lower=0> scale_global;  // multiplied by sigma
  real<lower=0> scale_slab;
  real loc_alpha;
  real<lower=0> scale_alpha;
  real<lower=0> scale_sigma;
}
parameters {
  real alpha;
  vector[K] z;
  vector<lower=0>[K] lambda;
  real<lower=0> tau;
  real<lower=0> c2_aux;
  real<lower=0> sigma;
}
transformed parameters {
  vector[K] b;
  {
    real c2 = square(scale_slab) * c2_aux;
    vector[K] lambda_tilde = sqrt(c2 * square(lambda) ./ (c2 + square(tau) * square(lambda)));
    b = z .* lambda_tilde * tau;
  }
}
model {
  alpha ~ student_t(3, loc_alpha, scale_alpha);
  z ~ std_normal();
  lambda ~ student_t(1, 0, 1);
  tau ~ student_t(1, 0, scale_global * sigma);
  c2_aux ~ inv_gamma(2, 2);
  sigma ~ student_t(3, 0, scale_sigma);
  y ~ normal_id_glm(X, alpha, b, sigma);
}
generated quantities {
  vector[N] log_lik;
  real R2;
  {
    vector[N] mu = alpha + X * b;
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | mu[n], sigma);
    R2 = variance(mu) / (variance(mu) + square(sigma));
  }
}
";

# ╔═╡ 76bdd6db-bd6a-4f54-a2d0-8ecf0f1d0012
stan_r2d2 = "
// linear regression with the R2D2 prior (as brms' R2D2(), for standardized predictors)
data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  vector[N] y;
  real<lower=0, upper=1> mean_R2;
  real<lower=0> prec_R2;
  real<lower=0> cons_D2;
  real loc_alpha;
  real<lower=0> scale_alpha;
  real<lower=0> scale_sigma;
}
parameters {
  real alpha;
  vector[K] z;
  real<lower=0, upper=1> R2_prior;   // the R2 of the prior, R2 / (1 - R2) = tau2 / sigma2
  simplex[K] phi;
  real<lower=0> sigma;
}
transformed parameters {
  vector[K] b = z .* sqrt(phi * R2_prior / (1 - R2_prior)) * sigma;
}
model {
  alpha ~ student_t(3, loc_alpha, scale_alpha);
  z ~ std_normal();
  R2_prior ~ beta(mean_R2 * prec_R2, (1 - mean_R2) * prec_R2);
  phi ~ dirichlet(rep_vector(cons_D2, K));
  sigma ~ student_t(3, 0, scale_sigma);
  y ~ normal_id_glm(X, alpha, b, sigma);
}
generated quantities {
  vector[N] log_lik;
  real R2;
  {
    vector[N] mu = alpha + X * b;
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | mu[n], sigma);
    R2 = variance(mu) / (variance(mu) + square(sigma));
  }
}
";

# ╔═╡ 1aabaf65-1ea6-4fe9-afe7-41d9a2919f8a
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 3b089f2f-d286-4b55-91ec-bdf2838fd1a9
if compare_stan
	using CmdStan
end

# ╔═╡ 9937b577-711b-465d-9994-1320831654d5
if compare_stan
	res_flat = compare_with_stan("Flat", stan_normal, m_flat.d, post_flat; seed = 1)
	res_wide = compare_with_stan("Wide normal", stan_normal, models_prior["Wide normal"][1].d,
		posts_prior["Wide normal"]; seed = 1)
	res_scaled = compare_with_stan("Scaled normal", stan_normal, models_prior["Scaled normal"][1].d,
		posts_prior["Scaled normal"]; seed = 1)
	res_rhs = compare_with_stan("Horseshoe", stan_rhs, models_prior["Horseshoe"][1].d,
		posts_prior["Horseshoe"]; method = Sample(; delta = 0.95), seed = 1)
	res_r2d2 = compare_with_stan("R2D2", stan_r2d2, models_prior["R2D2"][1].d, posts_prior["R2D2"]; seed = 1)
	stan_comparison = vcat(res_flat.comparison, res_wide.comparison, res_scaled.comparison,
		res_rhs.comparison, res_r2d2.comparison; cols = :union)
end

# ╔═╡ 7cb331f4-7fc9-4571-981a-21b63432995e
if compare_stan
	stan_comparison[sortperm(abs.(stan_comparison.z); rev = true)[1:10], :]
end

# ╔═╡ 7cad65f3-12b2-4592-aa24-8a15492c122e
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel, generated quantities included), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable it built before)."

# ╔═╡ 4d5fd889-53c0-4a2e-a196-fce93b5ccea3
if compare_stan
	stan_timing = DataFrame([r.timing for r in [res_flat, res_wide, res_scaled, res_rhs, res_r2d2]])
end

# ╔═╡ Cell order:
# ╠═af480b13-b091-4f69-89a3-8b9582ee832c
# ╠═74d9d08e-ac4d-47c3-9522-b1f319ca6685
# ╠═390486c4-c34d-4082-af63-a2697a27bcb1
# ╟─e8e09196-69c9-467a-b726-90389cf92fc1
# ╟─f36fd5d6-778a-48fc-9ce5-62df015d70b4
# ╠═ef0c0f63-f9dc-49d6-87c1-489333538027
# ╟─bd480983-20ee-4f75-929f-abf56dc63aeb
# ╠═b247d583-5cf9-4d1d-8080-d86d129390af
# ╠═19105762-941d-4902-ba8c-a34669519099
# ╟─ea851480-78fc-46dc-a305-a8699d396c80
# ╟─08c46cb2-ab09-4f7e-9da6-62888681cfc6
# ╟─b73cf995-2a8b-4fc8-a3ad-e5921402f681
# ╠═c58e090f-71c2-4762-a086-d2366a58176d
# ╟─c66f5ce7-c679-4e8e-b221-47a9869ee7e2
# ╠═f49fa0eb-f13b-44bd-ace5-fda614be5139
# ╠═893d12a7-1fca-476d-b9ce-860a8bcfb136
# ╠═ad8a64fd-a5cf-4d50-9eae-6163ee249b8f
# ╠═a5f8ceaa-72c4-463d-ab05-6f102e501993
# ╠═ca7a8444-45a3-4a2d-8234-2840c2a59538
# ╟─a2f55c27-e34c-47ce-a5ba-8af0013f094d
# ╠═6a5e04ef-c515-4aa7-9df1-b7c8db044a16
# ╠═d34c3dfa-82f4-41a4-a4a1-b42c8c764b13
# ╟─40699a5a-0fa9-4987-9073-4b38d8c67296
# ╟─fe551de0-5f25-4404-925e-c1e502146cfa
# ╟─9982030b-f3ca-4b36-b888-bc6547f09501
# ╠═093578cb-ad52-411d-bc8a-9a36c312695e
# ╟─bc982760-a1ec-4b21-931a-6db698b6a4f9
# ╠═42964f95-07da-42a3-9e34-690e332ae4bb
# ╠═1ec989ae-90b2-4f3a-be43-d1b3dd0a1154
# ╠═7c2132db-15cc-4516-96ec-0ec14c2d64c6
# ╟─975da9e3-dcc4-4e40-afdd-885f08f40251
# ╠═0c7836e2-85ef-45fd-9cac-b947b4ed6330
# ╠═6996ac17-ed01-449a-b0d5-ed1dcffc8935
# ╟─be1e7fd9-888a-4708-873b-aa90b44d1672
# ╠═e549256f-8e64-4ac4-887f-41fde9855444
# ╟─9c56045a-e14e-47fc-9651-398b34cb2498
# ╠═7dc79116-0dec-46a6-8dd1-615824d426e7
# ╠═1a5643e4-0da7-47f8-a5bb-66190fc4ee25
# ╟─2d0b16d1-b4a7-4485-a5a4-840156c1dff9
# ╟─34b040f5-7329-4e73-96a4-6ef35766d9a7
# ╠═b472487d-2543-4cda-9e60-54af65f5b44c
# ╠═e550d9a3-da71-4d3e-88ae-8f9cad984da8
# ╠═76bdd6db-bd6a-4f54-a2d0-8ecf0f1d0012
# ╠═1aabaf65-1ea6-4fe9-afe7-41d9a2919f8a
# ╠═3b089f2f-d286-4b55-91ec-bdf2838fd1a9
# ╠═9937b577-711b-465d-9994-1320831654d5
# ╠═7cb331f4-7fc9-4571-981a-21b63432995e
# ╟─7cad65f3-12b2-4592-aa24-8a15492c122e
# ╠═4d5fd889-53c0-4a2e-a196-fce93b5ccea3
