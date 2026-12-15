### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 906c199d-e90b-4743-a2c7-b6a39e11b283
using Pkg

# ╔═╡ b860b2e4-ca0c-462b-9f9d-38bf32a3b991
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ e28d5c45-8b6f-404f-b2c2-204e0eb17dbb
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 1c91c829-1f7d-429b-bb7a-32e867b657e9
md" ## Chapter 9.4 - Comparing and improving models: model selection using predictive performance."

# ╔═╡ 34801a54-897a-45d8-9fae-584b7d5da67e
md" ##### Set page layout for notebook."

# ╔═╡ 49dcba7f-461f-4152-a6d5-c3733b6f6a3b
notebook_layout()

# ╔═╡ c69e4474-7b97-49b1-9955-e8b940b0ac56
md"""
Section 9.4 of the book: comparing models by their expected log predictive density estimated with leave-one-out cross validation (PSIS-LOO), and the normal approximation for the uncertainty of the difference (equations 9.1-9.5), for three examples: primate milk, the sleep study and the roaches. The book fits the models with `rstanarm` and `brms`; the CmdStan notebook writes them in Stan, and here they are DynamicHMC.jl translations of those Stan programs (compared with Stan at the end of the notebook). For observations with Pareto k > 0.7 the exact leave-one-out fit is computed by refitting, like `reloo` in `brms` (the book uses moment matching for some models instead).

The pointwise log likelihood (Stan's `log_lik` in `generated quantities`) is `loglik_terms(m, θ)` of each model, evaluated for every draw with `pointwise_loglik`. As in the Stan programs, each model has observation weights `w` (all 1 for the full data): a refit gives the left-out observation weight 0.
"""

# ╔═╡ ffaa7512-4ea5-431c-be87-93bbe1e386cb
lse(x) = (m = maximum(x); m + log(sum(exp.(x .- m))));

# ╔═╡ 14899503-69c9-4dde-b5f1-93210311402f
function fit_loo(m, t; seed = 1, kwargs...)
	r = dhmc_sample(m, t; rng = Xoshiro(seed), kwargs...)
	ll = pointwise_loglik(θ -> loglik_terms(m, θ), r)
	_, loos, ks = psisloo(ll)
	(post = posterior_df(r), loos = loos, ks = ks)
end;

# ╔═╡ 7d131315-422d-4a5e-b68f-a9a576b2e3d4
# Exact leave-one-out refits (like `reloo` in brms) for the observations with Pareto k above 0.7:
# `model_w(w)` is the model with observation weights `w`; the left-out observation gets weight 0
# in the likelihood, and its log predictive density is computed from the refit's draws.
function reloo(model_w, t, n, fit; threshold = 0.7, max_refits = 30, seed = 1, kwargs...)
	bad = findall(>(threshold), fit.ks)
	length(bad) > max_refits && return (loos = fit.loos, refits = 0, high_k = length(bad))
	loos = copy(fit.loos)
	for i in bad
		w = ones(n); w[i] = 0
		m = model_w(w)
		r = dhmc_sample(m, t; rng = Xoshiro(seed), kwargs...)
		ll = pointwise_loglik(θ -> loglik_terms(m, θ), r)
		loos[i] = lse(ll[:, i]) - log(size(ll, 1))
	end
	(loos = loos, refits = length(bad), high_k = length(bad))
end;

# ╔═╡ 4da9e28d-4687-4f8a-ba43-0fe68b0f9115
md" ### Primate milk."

# ╔═╡ 280b54ed-1d1d-4574-89dc-f362e45a6b8c
md"
17 species with complete data; energy content of milk (kcal per g), neocortex percentage and log female body mass, all standardized. Priors normal(0, 1) on the intercept and coefficients, exponential(1) on ``\sigma``.
"

# ╔═╡ e7f05b52-5a0e-4fd5-8f4e-088f486fcc68
begin
	milk = dropmissing(CSV.read(bw_datadir("milk", "milk.csv"), DataFrame; delim = ';', missingstring = "NA"), [:kcal_per_g, :neocortex_perc, :mass])
	std_(v) = (v .- mean(v)) ./ std(v)
	kcal, neocortex, logmass = std_(milk.kcal_per_g), std_(milk.neocortex_perc), std_(log.(milk.mass))
	nrow(milk)
end

# ╔═╡ 7a458c6c-6e5c-4f32-bc6d-2fb6dd83d795
md"""###### The Stan model of the CmdStan notebook (`stan_lin_reg`), used for the four milk models:
```stan
data {
  int<lower=0> N, K;
  matrix[N, K] X;
  vector[N] y;
  vector<lower=0, upper=1>[N] w;
}
parameters {
  real alpha;
  vector[K] beta;
  real<lower=0> sigma;
}
model {
  vector[N] mu = alpha + X * beta;
  alpha ~ normal(0, 1);
  beta ~ normal(0, 1);
  sigma ~ exponential(1);
  for (i in 1:N) target += w[i] * normal_lpdf(y[i] | mu[i], sigma);
}
generated quantities {
  vector[N] log_lik;
  {
    vector[N] mu = alpha + X * beta;
    for (i in 1:N) log_lik[i] = normal_lpdf(y[i] | mu[i], sigma);
  }
}
```
###### The DynamicHMC translation: `loglik_terms` is Stan's `log_lik`, and the log density adds the weighted sum of these terms to the priors. M1 has `K = 0` predictors: `beta` is then an empty vector."""

# ╔═╡ 1eab1ec1-ac51-4b9e-8108-f086be92280e
begin
	struct LinRegW
		X::Matrix{Float64}
		y::Vector{Float64}
		w::Vector{Float64}
	end
	loglik_terms(m::LinRegW, θ) = logpdf.(Normal.(θ.alpha .+ m.X * θ.beta, θ.sigma), m.y)
	(m::LinRegW)(θ) = logpdf(Normal(0, 1), θ.alpha) + sum(b -> logpdf(Normal(0, 1), b), θ.beta; init = 0.0) +
		logpdf(Exponential(1), θ.sigma) + sum(m.w .* loglik_terms(m, θ))
	t_lin_reg(K) = as((alpha = asℝ, beta = as(Vector, K), sigma = asℝ₊))
end;

# ╔═╡ 31d19a02-bd1b-472b-9b4b-77750d9895da
begin
	milk_X = Dict("M1" => zeros(17, 0), "M2" => hcat(neocortex), "M3" => hcat(logmass), "M4" => hcat(neocortex, logmass))
	milk_fits = Dict(k => merge(fit_loo(LinRegW(X, kcal, ones(17)), t_lin_reg(size(X, 2))),
		(data = (N = 17, K = size(X, 2), X = X, y = kcal, w = ones(17)),)) for (k, X) in milk_X)
	[k => pk_qualify(milk_fits[k].ks) for k in sort(collect(keys(milk_fits)))]
end

# ╔═╡ a269f67e-947c-4ab7-a7c9-c1d819f9544e
md"
Compared with the intercept-only model M1; `p_better` is ``\hat{p}(\text{elpd}(M_k, M_1 | y) > 0)`` from the normal approximation (9.4). The book gets ``-0.6 \pm 0.6`` (0.16), ``0.3 \pm 1.2`` (0.60) and ``4.2 \pm 2.4`` (0.96) for M2, M3 and M4.
"

# ╔═╡ b68a64a8-3d51-40ee-9d5f-90acd5735c54
milk_cmp = loo_compare(["M$k" => milk_fits["M$k"].loos for k in 1:4]; reference = "M1")

# ╔═╡ 93a69178-16e9-414a-8188-d013cc99ce0a
md"
With only 17 observations the standard error is likely underestimated. Doubling it, a conservative heuristic, still gives M4 a fairly high probability of predicting better:
"

# ╔═╡ 606dc5f2-d9c4-4686-8772-3c92df5f7999
(p_M4_better_doubled_se = cdf(Normal(), milk_cmp.elpd_diff[4] / (2 * milk_cmp.se_diff[4])),)

# ╔═╡ 2362b07f-269d-436a-94db-2a02fe68bc9e
md"
Neither predictor alone helps, but together they do: neocortex and log mass are correlated, and the information is in their difference. The 95% posterior intervals of the coefficients in M4, on the standardized scale (the book's intervals, (1.1, 3.7) and (-0.12, -0.04), are on other scales):
"

# ╔═╡ 4fbe5815-e845-41fe-b8ca-c3350bb56784
let
	p = milk_fits["M4"].post
	(beta_neocortex = quantile(p[:, "beta.1"], [0.025, 0.975]), beta_logmass = quantile(p[:, "beta.2"], [0.025, 0.975]),
	 posterior_correlation = cor(p[:, "beta.1"], p[:, "beta.2"]))
end

# ╔═╡ c59d62fe-7505-4de4-9950-3e5c4ed3fa8c
md" ### Sleep study."

# ╔═╡ 83a50e79-fc05-4195-b8f8-923c5926ce96
md"
Reaction times for 18 subjects on days 2-9 of sleep restriction (days counted from day 2), as in Chapter 17. Three models, each with a normal and a t data model: M1 a linear regression on days; M2 adding a varying intercept by subject; M3 a varying intercept and slope with correlation (LKJ(1) prior). Half-normal(0, 60) priors on the scales, normal(0, 50) on the slope, gamma(2, 0.1) on the degrees of freedom.
"

# ╔═╡ 2a129dae-ca9d-4f48-b546-a65ab385700b
begin
	sleep = filter(:days => >=(2), CSV.read(bw_datadir("sleepstudy", "sleepstudy.csv"), DataFrame))
	subjects = unique(sleep.subj)
	sleep_data = (N = nrow(sleep), J = length(subjects), subj = Int.(indexin(sleep.subj, subjects)),
		days = Float64.(sleep.days .- 2), y = Float64.(sleep.reaction), w = ones(nrow(sleep)))
	(observations = sleep_data.N, subjects = sleep_data.J)
end

# ╔═╡ 29bce730-d719-4f9f-893c-e31ebb3d5c88
md"""###### The Stan model of the CmdStan notebook (`stan_sleep`), one program for the six models:
```stan
data {
  int<lower=0> N, J;
  array[N] int<lower=1, upper=J> subj;
  vector[N] days;
  vector[N] y;
  vector<lower=0, upper=1>[N] w;
  int<lower=0, upper=2> varying;    // 0: none, 1: intercept, 2: intercept and slope
  int<lower=0, upper=1> student;
}
parameters {
  real Intercept;
  real b;
  real<lower=0> sigma;
  array[student] real<lower=1> nu;
  vector<lower=0>[varying] sd_subj;
  matrix[varying, J] z;
  cholesky_factor_corr[2] L;
}
transformed parameters {
  vector[N] mu = Intercept + b * days;
  {
    matrix[J, varying] r;
    if (varying == 1) r = (sd_subj[1] * z)';
    if (varying == 2) r = (diag_pre_multiply(sd_subj, L) * z)';
    if (varying >= 1) mu += r[subj, 1];
    if (varying == 2) mu += r[subj, 2] .* days;
  }
}
model {
  Intercept ~ student_t(3, 290, 60);
  b ~ normal(0, 50);
  sigma ~ normal(0, 60);
  nu ~ gamma(2, 0.1);
  sd_subj ~ normal(0, 60);
  to_vector(z) ~ std_normal();
  L ~ lkj_corr_cholesky(1);
  for (i in 1:N) {
    if (student) target += w[i] * student_t_lpdf(y[i] | nu[1], mu[i], sigma);
    else target += w[i] * normal_lpdf(y[i] | mu[i], sigma);
  }
}
generated quantities {
  vector[N] log_lik;
  for (i in 1:N) {
    if (student) log_lik[i] = student_t_lpdf(y[i] | nu[1], mu[i], sigma);
    else log_lik[i] = normal_lpdf(y[i] | mu[i], sigma);
  }
}
```
###### The DynamicHMC translation: the flags `varying` and `student` are fields of the struct, and `t_sleep(m)` includes only the parameters the model uses. Stan's zero-length arrays are left out; so is `L` in the models without varying slopes, where it does not enter the likelihood and has a uniform prior. TransformVariables' `corr_cholesky_factor(2)` gives the upper triangular factor `U`, so Stan's lower triangular `L` is `U'`; its correlation is `U[1, 2]`. Stan's `gamma(2, 0.1)` has rate 0.1, Julia's `Gamma(2, 10)` scale 10. The constant of the t density, `logpdf(TDist(nu), 0)`, is computed once per evaluation."""

# ╔═╡ 31f52e61-5840-4be1-b1fc-a80fb10ad26f
begin
	struct SleepModel
		subj::Vector{Int}
		days::Vector{Float64}
		y::Vector{Float64}
		w::Vector{Float64}
		J::Int
		varying::Int    # 0: none, 1: intercept, 2: intercept and slope
		student::Int    # 1: t data model
	end
	function loglik_terms(m::SleepModel, θ)
		(; Intercept, b, sigma) = θ
		# varying intercepts r1 and slopes r2: diag(sd_subj) * L * z with L = U'
		r1 = m.varying >= 1 ? θ.sd_subj[1] .* θ.z[1, :] : zeros(m.J)
		r2 = m.varying == 2 ? θ.sd_subj[2] .* (θ.U[1, 2] .* θ.z[1, :] .+ θ.U[2, 2] .* θ.z[2, :]) : zeros(m.J)
		mu(i) = Intercept + r1[m.subj[i]] + (b + r2[m.subj[i]]) * m.days[i]
		if m.student == 1
			nu = θ.nu[1]
			c = logpdf(TDist(nu), 0) - log(sigma)
			[c - (nu + 1) / 2 * log1p(((m.y[i] - mu(i)) / sigma)^2 / nu) for i in eachindex(m.y)]
		else
			[logpdf(Normal(mu(i), sigma), m.y[i]) for i in eachindex(m.y)]
		end
	end
	function (m::SleepModel)(θ)
		lp = logpdf(TDist(3), (θ.Intercept - 290) / 60) - log(60) + logpdf(Normal(0, 50), θ.b) +
			logpdf(Normal(0, 60), θ.sigma)
		m.student == 1 && (lp += logpdf(Gamma(2, 10), θ.nu[1]))
		if m.varying >= 1
			lp += sum(s -> logpdf(Normal(0, 60), s), θ.sd_subj) + sum(v -> logpdf(Normal(), v), θ.z)
		end
		m.varying == 2 && (lp += logpdf(LKJCholesky(2, 1, 'U'), Cholesky(θ.U)))
		lp + sum(m.w .* loglik_terms(m, θ))
	end
	function t_sleep(m::SleepModel)
		p = (Intercept = asℝ, b = asℝ, sigma = asℝ₊)
		m.student == 1 && (p = merge(p, (nu = as(Vector, as(Real, 1, ∞), 1),)))
		m.varying >= 1 && (p = merge(p, (sd_subj = as(Vector, asℝ₊, m.varying), z = as(Array, m.varying, m.J))))
		m.varying == 2 && (p = merge(p, (U = corr_cholesky_factor(2),)))
		as(p)
	end
end;

# ╔═╡ 1dc49272-4084-4bed-9636-b3361542b26b
md"
Stan's `Sample(delta = 0.95)` is DynamicHMC's `DualAveraging(δ = 0.95)`. The varying-intercept models M2 and M2t use 2000 draws per chain (Stan 1000): their intercept is strongly correlated with the mean of the varying intercepts, and with 1000 draws its Monte Carlo error was about 0.1 posterior sd. For the models with varying slopes, Stan's `L[2, 1]` and `L[2, 2]` are added to the draws (from `U`), so they can be compared with Stan.
"

# ╔═╡ 1a4e6b42-303c-46f3-aa84-82866fabcd02
begin
	sleep_ws = default_warmup_stages(; stepsize_adaptation = DualAveraging(δ = 0.95))
	sleep_model(v, t, w) = SleepModel(sleep_data.subj, sleep_data.days, sleep_data.y, w, sleep_data.J, v, t)
	sleep_loo = Dict(map(Iterators.product(0:2, 0:1)) do (v, t)
		m = sleep_model(v, t, sleep_data.w)
		nd = v == 1 ? 2000 : 1000
		fit = fit_loo(m, t_sleep(m); ndraws = nd, warmup_stages = sleep_ws)
		if v == 2
			fit.post[!, "L.2.1"] = fit.post[!, "U.1.2"]
			fit.post[!, "L.2.2"] = fit.post[!, "U.2.2"]
		end
		r = reloo(w -> sleep_model(v, t, w), t_sleep(m), sleep_data.N, fit; ndraws = nd, warmup_stages = sleep_ws)
		"M$(v + 1)" * (t == 1 ? "t" : "") => (fit = fit, loos = r.loos, refits = r.refits,
			data = merge(sleep_data, (varying = v, student = t)))
	end)
	DataFrame([(model = k, high_pareto_k = count(>(0.7), sleep_loo[k].fit.ks), exact_refits = sleep_loo[k].refits)
		for k in ["M1", "M2", "M3", "M1t", "M2t", "M3t"]])
end

# ╔═╡ 421f2664-bab2-435d-bbc5-8a1679d1d6b2
md"
Normal models compared with M3; the book gets ``-12.7 \pm 9.8`` for M2 and ``-77.8 \pm 20.9`` for M1, so that ``\Pr(\text{M3 better})`` is 0.90 and 0.9999:
"

# ╔═╡ 24cd099a-a7af-4918-ad31-3486f9f5acd1
let
	c = loo_compare(["M3" => sleep_loo["M3"].loos, "M2" => sleep_loo["M2"].loos, "M1" => sleep_loo["M1"].loos]; reference = "M3")
	c.p_M3_better = 1 .- c.p_better
	c
end

# ╔═╡ cb553139-1b63-407e-8248-1adc25b3c159
md"
Two observations are outliers for these models (Chapter 17), so the normal approximation may be poorly calibrated. The t models; the book gets ``-41.7 \pm 13.4`` for M3 against M3t, and ``-45.4 \pm 8.5`` and ``-119.1 \pm 15.9`` for M2t and M1t against M3t:
"

# ╔═╡ 871125a7-bd3a-4248-ba1d-b42020577986
loo_compare(["M3t" => sleep_loo["M3t"].loos, "M3" => sleep_loo["M3"].loos, "M2t" => sleep_loo["M2t"].loos,
	"M1t" => sleep_loo["M1t"].loos]; reference = "M3t")

# ╔═╡ 2b201bc9-28c9-421e-84f7-47188a697edd
let
	s = [sleep_loo[k].fit.post for k in ("M3", "M3t")]
	DataFrame(model = ["M3", "M3t"], slope = [mean(p.b) for p in s], sd_intercepts = [mean(p[:, "sd_subj.1"]) for p in s],
		sd_slopes = [mean(p[:, "sd_subj.2"]) for p in s], sigma = [mean(p.sigma) for p in s],
		nu = [missing, mean(s[2][:, "nu.1"])])
end

# ╔═╡ 92515e84-74d7-4d93-92c6-521f33060b0a
md"
The effect of sleep restriction is clear under all models; the t model fits much better, and it estimates more variation between subjects than the normal model, whose ``\sigma`` is inflated by the outliers.
"

# ╔═╡ 7f3ae6a8-d2a0-4219-abc2-c731016267f8
md" ### Roaches."

# ╔═╡ c2e2eb14-63ec-407d-9e54-3fdb7c022837
md"
The number of roaches caught in 262 apartments, with the square root of the pre-treatment count, a treatment indicator, an indicator for senior buildings, and the log of the trapping days as an offset. M1 Poisson, M2 negative binomial, M3 zero-inflated negative binomial (with the same predictors for the zero inflation), and M4 replacing the linear term in ``\sqrt{\text{roach1}}`` by a penalized cubic B-spline (linear term plus spline deviations with a hierarchical prior). Normal(0, 1) priors on the coefficients and inverse-gamma(0.4, 0.3) on the negative binomial shape.
"

# ╔═╡ c1eb7d2a-fa2b-4e94-b82b-b0c50f18a488
begin
	roaches = CSV.read(bw_datadir("roaches", "roaches.csv"), DataFrame)
	roaches.sqrt_roach1 = sqrt.(roaches.roach1)
	(apartments = nrow(roaches), zeros = count(==(0), roaches.y), max = maximum(roaches.y))
end

# ╔═╡ c6fce86f-b6bc-4d22-9b57-fbb0dc2b8122
function bspline_basis(x, knots; degree = 3)
	lo, hi = extrema(x)
	t = vcat(fill(lo, degree + 1), knots, fill(hi, degree + 1))
	B = zeros(length(x), length(t) - degree - 1)
	for (r, xi) in enumerate(x)
		b = [(t[j] <= xi < t[j + 1]) || (xi == hi && t[j] < t[j + 1] == hi) ? 1.0 : 0.0 for j in 1:length(t) - 1]
		for d in 1:degree
			b = [(t[j + d] > t[j] ? (xi - t[j]) / (t[j + d] - t[j]) * b[j] : 0.0) +
				(t[j + d + 1] > t[j + 1] ? (t[j + d + 1] - xi) / (t[j + d + 1] - t[j + 1]) * b[j + 1] : 0.0)
				for j in 1:length(t) - d - 1]
		end
		B[r, :] = b
	end
	B
end;

# ╔═╡ 66ca03f8-31bc-432f-926a-0984ded1f583
# Helper, candidate for the support package
"""
    post_means(post, t)

The posterior means of the columns of `post` as a NamedTuple of the shape of
transformation `t` (scalars and vectors only), e.g. as `init` for `dhmc_sample`.
"""
function post_means(post::DataFrame, t)
	template = TransformVariables.transform(t, zeros(TransformVariables.dimension(t)))
	vals = map(keys(template), values(template)) do k, v
		v isa Real ? mean(post[!, string(k)]) : [mean(post[!, "$k.$i"]) for i in eachindex(v)]
	end
	NamedTuple{keys(template)}(vals)
end;

# ╔═╡ df7e07c1-0da1-492c-b902-3f80686a143f
md"""###### The Stan model of the CmdStan notebook (`stan_roaches`), one program for the four models:
```stan
functions {
  real roach_lpmf(int y, real eta, int family, real phi, real eta_zi) {
    if (family == 0) return poisson_log_lpmf(y | eta);
    if (family == 1) return neg_binomial_2_log_lpmf(y | eta, phi);
    if (y == 0) return log_sum_exp(log_inv_logit(eta_zi), log1m_inv_logit(eta_zi) + neg_binomial_2_log_lpmf(0 | eta, phi));
    return log1m_inv_logit(eta_zi) + neg_binomial_2_log_lpmf(y | eta, phi);
  }
}
data {
  int<lower=0> N, K, M;
  matrix[N, K] X;
  matrix[N, M] S;           // spline basis, M = 0 for no spline
  vector[N] log_exposure;
  array[N] int<lower=0> y;
  int<lower=0, upper=2> family;   // 0: Poisson, 1: negative binomial, 2: zero-inflated NB
  vector<lower=0, upper=1>[N] w;
}
parameters {
  real alpha;
  vector[K] beta;
  vector[M] z_s;
  array[M > 0] real<lower=0> tau_s;
  array[family >= 1] real<lower=0> phi;
  array[family == 2] real alpha_zi;
  vector[family == 2 ? K : 0] beta_zi;
}
transformed parameters {
  vector[N] eta = alpha + X * beta + log_exposure;
  if (M > 0) eta += S * (tau_s[1] * z_s);
}
model {
  real phi_ = 1;
  vector[N] eta_zi = rep_vector(0, N);
  if (family >= 1) phi_ = phi[1];
  if (family == 2) eta_zi = alpha_zi[1] + X * beta_zi;
  alpha ~ normal(0, 2.5);
  beta ~ normal(0, 1);
  z_s ~ std_normal();
  tau_s ~ normal(0, 1);
  phi ~ inv_gamma(0.4, 0.3);
  alpha_zi ~ normal(0, 1.5);
  beta_zi ~ normal(0, 1);
  for (i in 1:N) target += w[i] * roach_lpmf(y[i] | eta[i], family, phi_, eta_zi[i]);
}
generated quantities {
  vector[N] log_lik;
  {
    real phi_ = 1;
    vector[N] eta_zi = rep_vector(0, N);
    if (family >= 1) phi_ = phi[1];
    if (family == 2) eta_zi = alpha_zi[1] + X * beta_zi;
    for (i in 1:N) log_lik[i] = roach_lpmf(y[i] | eta[i], family, phi_, eta_zi[i]);
  }
}
```
###### The DynamicHMC translation: `poisson_log_lpmf` and `neg_binomial_2_log_lpmf` come with the support package; Stan's `log_inv_logit(x)` is `-log1pexp(-x)` and `log1m_inv_logit(x)` is `-log1pexp(x)`. As for the sleep models, `t_roach(m)` includes only the parameters the model uses, with Stan's names (`phi.1`, `tau_s.1`, …)."""

# ╔═╡ adf229f1-47ca-41d5-904f-74dd26dc0647
begin
	struct RoachModel
		X::Matrix{Float64}
		S::Matrix{Float64}          # spline basis, no columns for no spline
		log_exposure::Vector{Float64}
		y::Vector{Int}
		family::Int                 # 0: Poisson, 1: negative binomial, 2: zero-inflated NB
		w::Vector{Float64}
	end
	function roach_lpmf(y, eta, family, phi, eta_zi)
		family == 0 && return poisson_log_lpmf(y, eta)
		family == 1 && return neg_binomial_2_log_lpmf(y, eta, phi)
		y == 0 && return logaddexp(-log1pexp(-eta_zi), -log1pexp(eta_zi) + neg_binomial_2_log_lpmf(0, eta, phi))
		-log1pexp(eta_zi) + neg_binomial_2_log_lpmf(y, eta, phi)
	end
	function loglik_terms(m::RoachModel, θ)
		eta = θ.alpha .+ m.X * θ.beta .+ m.log_exposure
		size(m.S, 2) > 0 && (eta = eta .+ m.S * (θ.tau_s[1] .* θ.z_s))
		phi = m.family >= 1 ? θ.phi[1] : 1.0
		eta_zi = m.family == 2 ? θ.alpha_zi[1] .+ m.X * θ.beta_zi : zeros(length(m.y))
		[roach_lpmf(m.y[i], eta[i], m.family, phi, eta_zi[i]) for i in eachindex(m.y)]
	end
	function (m::RoachModel)(θ)
		lp = logpdf(Normal(0, 2.5), θ.alpha) + sum(b -> logpdf(Normal(0, 1), b), θ.beta)
		if size(m.S, 2) > 0
			lp += sum(v -> logpdf(Normal(), v), θ.z_s) + logpdf(Normal(0, 1), θ.tau_s[1])
		end
		m.family >= 1 && (lp += logpdf(InverseGamma(0.4, 0.3), θ.phi[1]))
		m.family == 2 && (lp += logpdf(Normal(0, 1.5), θ.alpha_zi[1]) + sum(b -> logpdf(Normal(0, 1), b), θ.beta_zi))
		lp + sum(m.w .* loglik_terms(m, θ))
	end
	function t_roach(m::RoachModel)
		K, M = size(m.X, 2), size(m.S, 2)
		p = (alpha = asℝ, beta = as(Vector, K))
		M > 0 && (p = merge(p, (z_s = as(Vector, M), tau_s = as(Vector, asℝ₊, 1))))
		m.family >= 1 && (p = merge(p, (phi = as(Vector, asℝ₊, 1),)))
		m.family == 2 && (p = merge(p, (alpha_zi = as(Vector, 1), beta_zi = as(Vector, K))))
		as(p)
	end
end;

# ╔═╡ 39894f74-6ab4-4e46-b2f1-a4c126ec0bb6
begin
	X_roach = hcat(roaches.sqrt_roach1, roaches.treatment, roaches.senior)
	B = bspline_basis(roaches.sqrt_roach1, quantile(roaches.sqrt_roach1[roaches.sqrt_roach1 .> 0], [0.25, 0.5, 0.75]))
	S_roach = (B .- mean(B; dims = 1))[:, 1:end-1]
	roach_data(family, S) = (N = nrow(roaches), K = 3, M = size(S, 2), X = X_roach, S = S,
		log_exposure = log.(roaches.exposure2), y = roaches.y, family = family, w = ones(nrow(roaches)))
	roach_model(d, w) = RoachModel(d.X, d.S, d.log_exposure, d.y, d.family, w)
	roach_ws = default_warmup_stages(; stepsize_adaptation = DualAveraging(δ = 0.9))
	roach_loo = Dict(map([("M1", 0, zeros(262, 0)), ("M2", 1, zeros(262, 0)), ("M3", 2, zeros(262, 0)), ("M4", 2, S_roach)]) do (k, fam, S)
		data = roach_data(fam, S)
		m = roach_model(data, data.w)
		fit = fit_loo(m, t_roach(m); warmup_stages = roach_ws)
		r = reloo(w -> roach_model(data, w), t_roach(m), data.N, fit; warmup_stages = roach_ws,
			init = post_means(fit.post, t_roach(m)))
		k => (fit = fit, loos = r.loos, refits = r.refits, data = data)
	end)
	DataFrame([(model = k, high_pareto_k = count(>(0.7), roach_loo[k].fit.ks), exact_refits = roach_loo[k].refits)
		for k in ["M1", "M2", "M3", "M4"]])
end

# ╔═╡ 3af0dac9-09f6-4d79-aba6-fb2ba38dba4b
md"
All observations with Pareto k above 0.7 (15 for the Poisson model here, 16 in the CmdStan notebook) were refitted exactly, as in the book. The refits start every chain at the posterior means of the fit to all data (`init`, with `post_means`): with DynamicHMC's random starting points a chain of a zero-inflated refit could get stuck in warmup at the maximum tree depth for a long time. Compared with M3; the book gets ``-23.0 \pm 6.9`` for M2 and ``-4633 \pm 685`` for M1:
"

# ╔═╡ 394ff0f3-fa24-4c27-87e3-52f8e1ed79a3
let
	c = loo_compare(["M3" => roach_loo["M3"].loos, "M2" => roach_loo["M2"].loos, "M1" => roach_loo["M1"].loos]; reference = "M3")
	c.p_M3_better = 1 .- c.p_better
	c
end

# ╔═╡ dbfba0f0-da76-4c55-8d89-ad03af7caa83
md"
And the spline model M4 against M3; the book gets ``-2.4 \pm 3.0`` for M3, probability 0.79 that M4 is better:
"

# ╔═╡ abca0b9c-8cb3-4b7a-8673-bfbfe381cdc4
let
	c = loo_compare(["M4" => roach_loo["M4"].loos, "M3" => roach_loo["M3"].loos]; reference = "M4")
	c.p_M4_better = 1 .- c.p_better
	c
end

# ╔═╡ 58568905-4e27-41dd-b71a-530a6b048bf3
md"
Here the spline model is clearly better (about 7 ± 3), more than in the book. The spline differs: `brms` uses a thin-plate regression spline, this notebook a cubic B-spline with three interior knots, so the two M4s are not the same model. With small differences the normal approximation is not well calibrated in any case.
"

# ╔═╡ 777f9eb8-c6cb-4f8e-8fdf-dfac9855d8f1
md" ### Comparison with Stan.

###### The three Stan programs of the CmdStan notebook, run with CmdStan.jl for each model on the full data (the exact leave-one-out refits are not compared), and the DynamicHMC posteriors side by side (`z`: difference of the means in Stan posterior sds). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 5c6597a2-c31a-43fd-b993-1147749eb787
stan_lin_reg = "
data {
  int<lower=0> N, K;
  matrix[N, K] X;
  vector[N] y;
  vector<lower=0, upper=1>[N] w;
}
parameters {
  real alpha;
  vector[K] beta;
  real<lower=0> sigma;
}
model {
  vector[N] mu = alpha + X * beta;
  alpha ~ normal(0, 1);
  beta ~ normal(0, 1);
  sigma ~ exponential(1);
  for (i in 1:N) target += w[i] * normal_lpdf(y[i] | mu[i], sigma);
}
generated quantities {
  vector[N] log_lik;
  {
    vector[N] mu = alpha + X * beta;
    for (i in 1:N) log_lik[i] = normal_lpdf(y[i] | mu[i], sigma);
  }
}
";

# ╔═╡ 13e51061-ab03-4738-a694-8708273b112a
stan_sleep = "
data {
  int<lower=0> N, J;
  array[N] int<lower=1, upper=J> subj;
  vector[N] days;
  vector[N] y;
  vector<lower=0, upper=1>[N] w;
  int<lower=0, upper=2> varying;    // 0: none, 1: intercept, 2: intercept and slope
  int<lower=0, upper=1> student;
}
parameters {
  real Intercept;
  real b;
  real<lower=0> sigma;
  array[student] real<lower=1> nu;
  vector<lower=0>[varying] sd_subj;
  matrix[varying, J] z;
  cholesky_factor_corr[2] L;
}
transformed parameters {
  vector[N] mu = Intercept + b * days;
  {
    matrix[J, varying] r;
    if (varying == 1) r = (sd_subj[1] * z)';
    if (varying == 2) r = (diag_pre_multiply(sd_subj, L) * z)';
    if (varying >= 1) mu += r[subj, 1];
    if (varying == 2) mu += r[subj, 2] .* days;
  }
}
model {
  Intercept ~ student_t(3, 290, 60);
  b ~ normal(0, 50);
  sigma ~ normal(0, 60);
  nu ~ gamma(2, 0.1);
  sd_subj ~ normal(0, 60);
  to_vector(z) ~ std_normal();
  L ~ lkj_corr_cholesky(1);
  for (i in 1:N) {
    if (student) target += w[i] * student_t_lpdf(y[i] | nu[1], mu[i], sigma);
    else target += w[i] * normal_lpdf(y[i] | mu[i], sigma);
  }
}
generated quantities {
  vector[N] log_lik;
  for (i in 1:N) {
    if (student) log_lik[i] = student_t_lpdf(y[i] | nu[1], mu[i], sigma);
    else log_lik[i] = normal_lpdf(y[i] | mu[i], sigma);
  }
}
";

# ╔═╡ 3999e26c-ccfa-4d0c-96b9-b8e88479dfc8
stan_roaches = "
functions {
  real roach_lpmf(int y, real eta, int family, real phi, real eta_zi) {
    if (family == 0) return poisson_log_lpmf(y | eta);
    if (family == 1) return neg_binomial_2_log_lpmf(y | eta, phi);
    if (y == 0) return log_sum_exp(log_inv_logit(eta_zi), log1m_inv_logit(eta_zi) + neg_binomial_2_log_lpmf(0 | eta, phi));
    return log1m_inv_logit(eta_zi) + neg_binomial_2_log_lpmf(y | eta, phi);
  }
}
data {
  int<lower=0> N, K, M;
  matrix[N, K] X;
  matrix[N, M] S;           // spline basis, M = 0 for no spline
  vector[N] log_exposure;
  array[N] int<lower=0> y;
  int<lower=0, upper=2> family;   // 0: Poisson, 1: negative binomial, 2: zero-inflated NB
  vector<lower=0, upper=1>[N] w;
}
parameters {
  real alpha;
  vector[K] beta;
  vector[M] z_s;
  array[M > 0] real<lower=0> tau_s;
  array[family >= 1] real<lower=0> phi;
  array[family == 2] real alpha_zi;
  vector[family == 2 ? K : 0] beta_zi;
}
transformed parameters {
  vector[N] eta = alpha + X * beta + log_exposure;
  if (M > 0) eta += S * (tau_s[1] * z_s);
}
model {
  real phi_ = 1;
  vector[N] eta_zi = rep_vector(0, N);
  if (family >= 1) phi_ = phi[1];
  if (family == 2) eta_zi = alpha_zi[1] + X * beta_zi;
  alpha ~ normal(0, 2.5);
  beta ~ normal(0, 1);
  z_s ~ std_normal();
  tau_s ~ normal(0, 1);
  phi ~ inv_gamma(0.4, 0.3);
  alpha_zi ~ normal(0, 1.5);
  beta_zi ~ normal(0, 1);
  for (i in 1:N) target += w[i] * roach_lpmf(y[i] | eta[i], family, phi_, eta_zi[i]);
}
generated quantities {
  vector[N] log_lik;
  {
    real phi_ = 1;
    vector[N] eta_zi = rep_vector(0, N);
    if (family >= 1) phi_ = phi[1];
    if (family == 2) eta_zi = alpha_zi[1] + X * beta_zi;
    for (i in 1:N) log_lik[i] = roach_lpmf(y[i] | eta[i], family, phi_, eta_zi[i]);
  }
}
";

# ╔═╡ 6ef0bf36-9d93-4e0f-9104-a7af6b8bac70
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 3f08167b-9bfa-46f8-b0fc-5fa98705a182
if compare_stan
	using CmdStan
end

# ╔═╡ b0364ec6-d9de-4fc3-ac87-97e4bdfc7315
if compare_stan
	res_milk = [compare_with_stan("milk $k", stan_lin_reg, milk_fits[k].data, milk_fits[k].post; seed = 1)
		for k in ["M1", "M2", "M3", "M4"]]
	res_sleep = [compare_with_stan("sleep $k", stan_sleep, sleep_loo[k].data, sleep_loo[k].fit.post;
		method = Sample(; delta = 0.95), seed = 1) for k in ["M1", "M2", "M3", "M1t", "M2t", "M3t"]]
	res_roach = [compare_with_stan("roaches $k", stan_roaches, roach_loo[k].data, roach_loo[k].fit.post;
		method = Sample(; delta = 0.9), seed = 1) for k in ["M1", "M2", "M3", "M4"]]
	stan_comparison = vcat([r.comparison for r in vcat(res_milk, res_sleep, res_roach)]...; cols = :union)
end

# ╔═╡ 232cec51-01a7-4da9-873c-375e40a2cbd3
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run on the full data (4 chains one after another, the first run of a model including Julia's compilation; the refits are not included), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ ae48dfb6-c1c6-463e-8912-67bf8639057d
if compare_stan
	stan_timing = DataFrame([r.timing for r in vcat(res_milk, res_sleep, res_roach)])
end

# ╔═╡ Cell order:
# ╠═906c199d-e90b-4743-a2c7-b6a39e11b283
# ╠═b860b2e4-ca0c-462b-9f9d-38bf32a3b991
# ╠═e28d5c45-8b6f-404f-b2c2-204e0eb17dbb
# ╟─1c91c829-1f7d-429b-bb7a-32e867b657e9
# ╟─34801a54-897a-45d8-9fae-584b7d5da67e
# ╠═49dcba7f-461f-4152-a6d5-c3733b6f6a3b
# ╟─c69e4474-7b97-49b1-9955-e8b940b0ac56
# ╠═ffaa7512-4ea5-431c-be87-93bbe1e386cb
# ╠═14899503-69c9-4dde-b5f1-93210311402f
# ╠═7d131315-422d-4a5e-b68f-a9a576b2e3d4
# ╟─4da9e28d-4687-4f8a-ba43-0fe68b0f9115
# ╟─280b54ed-1d1d-4574-89dc-f362e45a6b8c
# ╠═e7f05b52-5a0e-4fd5-8f4e-088f486fcc68
# ╟─7a458c6c-6e5c-4f32-bc6d-2fb6dd83d795
# ╠═1eab1ec1-ac51-4b9e-8108-f086be92280e
# ╠═31d19a02-bd1b-472b-9b4b-77750d9895da
# ╟─a269f67e-947c-4ab7-a7c9-c1d819f9544e
# ╠═b68a64a8-3d51-40ee-9d5f-90acd5735c54
# ╟─93a69178-16e9-414a-8188-d013cc99ce0a
# ╠═606dc5f2-d9c4-4686-8772-3c92df5f7999
# ╟─2362b07f-269d-436a-94db-2a02fe68bc9e
# ╠═4fbe5815-e845-41fe-b8ca-c3350bb56784
# ╟─c59d62fe-7505-4de4-9950-3e5c4ed3fa8c
# ╟─83a50e79-fc05-4195-b8f8-923c5926ce96
# ╠═2a129dae-ca9d-4f48-b546-a65ab385700b
# ╟─29bce730-d719-4f9f-893c-e31ebb3d5c88
# ╠═31f52e61-5840-4be1-b1fc-a80fb10ad26f
# ╟─1dc49272-4084-4bed-9636-b3361542b26b
# ╠═1a4e6b42-303c-46f3-aa84-82866fabcd02
# ╟─421f2664-bab2-435d-bbc5-8a1679d1d6b2
# ╠═24cd099a-a7af-4918-ad31-3486f9f5acd1
# ╟─cb553139-1b63-407e-8248-1adc25b3c159
# ╠═871125a7-bd3a-4248-ba1d-b42020577986
# ╠═2b201bc9-28c9-421e-84f7-47188a697edd
# ╟─92515e84-74d7-4d93-92c6-521f33060b0a
# ╟─7f3ae6a8-d2a0-4219-abc2-c731016267f8
# ╟─c2e2eb14-63ec-407d-9e54-3fdb7c022837
# ╠═c1eb7d2a-fa2b-4e94-b82b-b0c50f18a488
# ╠═c6fce86f-b6bc-4d22-9b57-fbb0dc2b8122
# ╠═66ca03f8-31bc-432f-926a-0984ded1f583
# ╟─df7e07c1-0da1-492c-b902-3f80686a143f
# ╠═adf229f1-47ca-41d5-904f-74dd26dc0647
# ╠═39894f74-6ab4-4e46-b2f1-a4c126ec0bb6
# ╟─3af0dac9-09f6-4d79-aba6-fb2ba38dba4b
# ╠═394ff0f3-fa24-4c27-87e3-52f8e1ed79a3
# ╟─dbfba0f0-da76-4c55-8d89-ad03af7caa83
# ╠═abca0b9c-8cb3-4b7a-8673-bfbfe381cdc4
# ╟─58568905-4e27-41dd-b71a-530a6b048bf3
# ╟─777f9eb8-c6cb-4f8e-8fdf-dfac9855d8f1
# ╠═5c6597a2-c31a-43fd-b993-1147749eb787
# ╠═13e51061-ab03-4738-a694-8708273b112a
# ╠═3999e26c-ccfa-4d0c-96b9-b8e88479dfc8
# ╠═6ef0bf36-9d93-4e0f-9104-a7af6b8bac70
# ╠═3f08167b-9bfa-46f8-b0fc-5fa98705a182
# ╠═b0364ec6-d9de-4fc3-ac87-97e4bdfc7315
# ╟─232cec51-01a7-4da9-873c-375e40a2cbd3
# ╠═ae48dfb6-c1c6-463e-8912-67bf8639057d
