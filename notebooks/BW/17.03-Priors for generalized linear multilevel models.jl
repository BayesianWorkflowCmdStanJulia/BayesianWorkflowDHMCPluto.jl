### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ d8231e77-0abd-5efe-aaf8-bcbfb82b8f63
using Pkg

# ╔═╡ b1692ec3-1f7f-503e-bb3a-b288d34b7432
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 44585269-7815-5a31-a0b7-520d77183a07
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ 9d75d291-1504-531c-868c-f1baef65b6b3
md" ## Chapter 17.3 - Prior specification for regression models, a sleep study: priors for generalized linear multilevel models."

# ╔═╡ c09c2b9f-5f94-5a3d-9c04-44d8cc4d57a0
md" ##### Set page layout for notebook."

# ╔═╡ 9852d18d-094e-5600-b093-05f2d5a0d983
notebook_layout()

# ╔═╡ 8a199963-14bc-570d-9f3c-7f1a52522d37
md"""
Section 17.3 of the book: reaction times are positive, so a lognormal data model is a natural choice, but the priors of the linear model make no sense on the log scale (Figure 17.8). New priors for the lognormal regression and the lognormal multilevel model (Figure 17.9).

The models are fitted with DynamicHMC.jl; the Stan program of the CmdStan notebook is shown with its translation and run at the end of the notebook, to compare the posteriors.
"""

# ╔═╡ 45678714-3bc0-5c72-b9c2-ea0a07f98195
begin
	sleep = CSV.read(bw_datadir("sleepstudy", "sleepstudy.csv"), DataFrame)
	# days 0-1 were adaptation and training, day 2 the baseline: drop days 0-1, day 2 becomes day 0
	sleep = filter(:days => >=(2), sleep)
	sleep.days .-= 2
	subjects = unique(sleep.subj)
	sleep.j = indexin(sleep.subj, subjects)
	(N = nrow(sleep), people = length(subjects), days = extrema(sleep.days))
end

# ╔═╡ 24dd99d8-8d34-5bcf-bd0d-af385963496b
md"
All models of the chapter are fitted with one Stan program, which plays the role of the `brms` formulas of the book: a normal, lognormal or Student ``t`` data model (`family`), no varying effects, varying intercepts, or varying intercepts and slopes per person (`K`), and the prior parameters as data. As in `brms`, the predictor is centered, `Intercept` is the intercept at the mean number of days, and `b0` the intercept at day 0. The log prior density `lprior` and the pointwise log likelihood `log_lik` are saved for power-scaling sensitivity analysis and cross validation; `w` can leave observations out of the likelihood.
"

# ╔═╡ ddd00f9b-8572-56e2-accd-cb89b805f14a
md"""###### The Stan program (`sleep`):
```stan
functions {
  // pointwise log likelihood: 1 normal, 2 lognormal, 3 Student t
  vector pointwise_ll(vector y, vector mu, real sigma, int family, real nu) {
    int N = rows(y);
    vector[N] ll;
    for (n in 1:N) {
      if (family == 1) ll[n] = normal_lpdf(y[n] | mu[n], sigma);
      else if (family == 2) ll[n] = lognormal_lpdf(y[n] | mu[n], sigma);
      else ll[n] = student_t_lpdf(y[n] | nu, mu[n], sigma);
    }
    return ll;
  }
}
data {
  int<lower=1> N;
  int<lower=1> J;
  array[N] int<lower=1, upper=J> subj;
  vector[N] x;                         // days of sleep deprivation
  vector[N] y;                         // reaction time (or its log)
  int<lower=1, upper=3> family;        // 1 normal, 2 lognormal, 3 Student t
  int<lower=0, upper=2> K;             // varying effects: none, intercept, intercept and slope
  real prior_int_mean;
  real<lower=0> prior_int_sd;
  real<lower=0> prior_b_sd;
  int<lower=0, upper=1> prior_b_t;     // 0: normal, 1: Student t with 7 degrees of freedom
  real<lower=0> prior_sigma_rate;
  vector<lower=0>[2] prior_sd_rate;
  int<lower=0, upper=1> prior_only;
  vector<lower=0, upper=1>[N] w;       // 0 leaves an observation out of the likelihood
}
transformed data {
  real xbar = mean(x);
  vector[N] xc = x - xbar;
}
parameters {
  real Intercept;                      // intercept at the mean of x
  real b;
  real<lower=0> sigma;
  array[family == 3 ? 1 : 0] real<lower=1> nu;
  vector<lower=0>[K] sd_subj;
  cholesky_factor_corr[K] L;
  matrix[K, J] z;
}
transformed parameters {
  matrix[J, K] r = (diag_pre_multiply(sd_subj, L) * z)';
  vector[N] mu = Intercept + b * xc;
  real lprior = normal_lpdf(Intercept | prior_int_mean, prior_int_sd)
                + (prior_b_t == 1 ? student_t_lpdf(b | 7, 0, prior_b_sd) : normal_lpdf(b | 0, prior_b_sd))
                + exponential_lpdf(sigma | prior_sigma_rate);
  if (K >= 1) {
    mu += r[subj, 1];
    lprior += exponential_lpdf(sd_subj | prior_sd_rate[1:K]);
  }
  if (K == 2) {
    mu += r[subj, 2] .* x;
    lprior += lkj_corr_cholesky_lpdf(L | 1);
  }
  if (family == 3) lprior += gamma_lpdf(nu[1] | 2, 0.1);
}
model {
  target += lprior;
  to_vector(z) ~ std_normal();
  if (!prior_only) target += dot_product(w, pointwise_ll(y, mu, sigma, family, family == 3 ? nu[1] : 1));
}
generated quantities {
  real b0 = Intercept - b * xbar;      // intercept at day 0
  real cor = K == 2 ? multiply_lower_tri_self_transpose(L)[1, 2] : 0;
  vector[N] log_lik = pointwise_ll(y, mu, sigma, family, family == 3 ? nu[1] : 1);
  vector[N] y_rep;
  for (n in 1:N) {
    if (family == 1) y_rep[n] = normal_rng(mu[n], sigma);
    else if (family == 2) {
      real ly = normal_rng(mu[n], sigma);
      y_rep[n] = ly < 700 ? exp(ly) : positive_infinity();
    } else y_rep[n] = student_t_rng(nu[1], mu[n], sigma);
  }
}
```
###### The DynamicHMC translation: one struct, `SleepModel`, holds the data of the Stan program; it is built from the same NamedTuple `sleep_data(...)` that is passed to Stan. `t_sleep(m)` builds the transformation for the model's `family` and `K`, as the sizes `family == 3 ? 1 : 0` and `K` of the Stan parameters do. `cholesky_factor_corr[2] L` becomes `U = CorrCholeskyFactor(2)`, its upper triangular transpose (``L = U^T``), so the correlation is `U[1, 2]`; for a ``2 \times 2`` matrix `lkj_corr_cholesky_lpdf(L | 1)` is the constant ``\log(1/2)``. The transformed parameters `r` and `mu` are `sleep_r` and `sleep_mu`, `lprior` is `sleep_lprior` and the function `pointwise_ll` is `loglik_terms`. Stan's `exponential(rate)` is `Exponential(1 / rate)`, `gamma(2, 0.1)` (shape, rate) is `Gamma(2, 10)` (shape, scale), and `student_t(7, 0, s)` is a `TDist(7)` scaled by `s`. The generated quantities (`b0`, `cor`, `log_lik`, `y_rep`) and `r` and `lprior` are computed from the draws by `sleep_post` in the next cell.
"""

# ╔═╡ 2d76cbec-ea8a-56a0-a04a-9d89f867faac
begin
	struct SleepModel
		subj::Vector{Int}
		x::Vector{Float64}
		xc::Vector{Float64}                 # x - mean(x)
		y::Vector{Float64}
		w::Vector{Float64}
		J::Int
		family::Int                         # 1 normal, 2 lognormal, 3 Student t
		K::Int                              # varying effects: none, intercept, intercept and slope
		prior_int_mean::Float64
		prior_int_sd::Float64
		prior_b_sd::Float64
		prior_b_t::Int
		prior_sigma_rate::Float64
		prior_sd_rate::Vector{Float64}
		prior_only::Int
	end
	SleepModel(d::NamedTuple) = SleepModel(d.subj, d.x, d.x .- mean(d.x), d.y, d.w, d.J, d.family, d.K,
		d.prior_int_mean, d.prior_int_sd, d.prior_b_sd, d.prior_b_t, d.prior_sigma_rate, d.prior_sd_rate, d.prior_only)
	# transformed parameter r (J × K): the person effects, (diag(sd_subj) * L * z)'
	function sleep_r(m::SleepModel, θ)
		r1 = θ.sd_subj[1] .* θ.z[1, :]
		m.K == 1 && return reshape(r1, :, 1)
		U = θ.U
		r2 = θ.sd_subj[2] .* (U[1, 2] .* θ.z[1, :] .+ U[2, 2] .* θ.z[2, :])
		[r1 r2]
	end
	# transformed parameter mu
	function sleep_mu(m::SleepModel, θ)
		mu = θ.Intercept .+ θ.b .* m.xc
		m.K == 0 && return mu
		r = sleep_r(m, θ)
		mu = mu .+ r[m.subj, 1]
		m.K == 2 ? mu .+ r[m.subj, 2] .* m.x : mu
	end
	# transformed parameter lprior
	function sleep_lprior(m::SleepModel, θ)
		lp = logpdf(Normal(m.prior_int_mean, m.prior_int_sd), θ.Intercept) +
			(m.prior_b_t == 1 ? logpdf(TDist(7), θ.b / m.prior_b_sd) - log(m.prior_b_sd) : logpdf(Normal(0, m.prior_b_sd), θ.b)) +
			logpdf(Exponential(1 / m.prior_sigma_rate), θ.sigma)
		for k in 1:m.K
			lp += logpdf(Exponential(1 / m.prior_sd_rate[k]), θ.sd_subj[k])
		end
		m.K == 2 && (lp += log(1 / 2))      # lkj_corr_cholesky_lpdf(L | 1) for K = 2
		m.family == 3 && (lp += logpdf(Gamma(2, 10), θ.nu[1]))
		lp
	end
	# Stan's function pointwise_ll
	function loglik_terms(m::SleepModel, θ)
		mu, σ = sleep_mu(m, θ), θ.sigma
		if m.family == 1
			@. -log(σ) - 0.5 * log(2π) - (m.y - mu)^2 / (2 * σ^2)
		elseif m.family == 2
			@. -log(m.y) - log(σ) - 0.5 * log(2π) - (log(m.y) - mu)^2 / (2 * σ^2)
		else
			ν = θ.nu[1]
			c = logpdf(TDist(ν), 0.0) - log(σ)
			@. c - (ν + 1) / 2 * log1p(((m.y - mu) / σ)^2 / ν)
		end
	end
	function (m::SleepModel)(θ)
		lp = sleep_lprior(m, θ)
		m.K >= 1 && (lp -= dot(θ.z, θ.z) / 2)      # to_vector(z) ~ std_normal()
		m.prior_only == 1 ? lp : lp + dot(m.w, loglik_terms(m, θ))
	end
	function t_sleep(m::SleepModel)
		t = (Intercept = asℝ, b = asℝ, sigma = asℝ₊)
		m.family == 3 && (t = merge(t, (nu = as(Vector, as(Real, 1, ∞), 1),)))
		m.K >= 1 && (t = merge(t, (sd_subj = as(Vector, asℝ₊, m.K),)))
		m.K == 2 && (t = merge(t, (U = CorrCholeskyFactor(2),)))
		m.K >= 1 && (t = merge(t, (z = as(Array, m.K, m.J),)))
		as(t)
	end
end;

# ╔═╡ c0543f6a-cfb7-5d53-87d7-63eb347f87cf
begin
	# data for the Stan program; the defaults are the priors of the book's first model
	sleep_data(; y = Float64.(sleep.reaction), family = 1, K = 0, prior_int_mean = 250.0, prior_int_sd = 100.0, prior_b_sd = 20.0,
		prior_b_t = 0, prior_sigma_rate = 0.02, prior_sd_rate = [0.04, 0.04], prior_only = 0, w = ones(nrow(sleep))) =
		(N = nrow(sleep), J = length(subjects), subj = sleep.j, x = Float64.(sleep.days), y, family, K,
		 prior_int_mean, prior_int_sd, prior_b_sd, prior_b_t, prior_sigma_rate, prior_sd_rate, prior_only, w)
	# the draws with Stan's generated quantities b0, cor, log_lik and y_rep, and r and lprior
	function sleep_post(r, m::SleepModel; rng = Xoshiro(1))
		post = posterior_df(r)
		θs = [TransformVariables.transform(r.transformation, q) for ch in r.chains for q in eachcol(ch.posterior_matrix)]
		N = length(m.y)
		post.b0 = post.Intercept .- post.b .* mean(m.x)
		post.cor = m.K == 2 ? [θ.U[1, 2] for θ in θs] : zeros(nrow(post))
		if m.K >= 1
			R = [sleep_r(m, θ) for θ in θs]
			for k in 1:m.K, j in 1:m.J
				post[!, "r.$j.$k"] = [Rd[j, k] for Rd in R]
			end
		end
		post.lprior = [sleep_lprior(m, θ) for θ in θs]
		ll = permutedims(reduce(hcat, [loglik_terms(m, θ) for θ in θs]))
		yrep = map(θs) do θ
			mu = sleep_mu(m, θ)
			if m.family == 1
				mu .+ θ.sigma .* randn(rng, N)
			elseif m.family == 2
				ly = mu .+ θ.sigma .* randn(rng, N)
				[l < 700 ? exp(l) : Inf for l in ly]
			else
				mu .+ θ.sigma .* rand(rng, TDist(θ.nu[1]), N)
			end
		end
		yrep = permutedims(reduce(hcat, yrep))
		for n in 1:N
			post[!, "log_lik.$n"] = ll[:, n]
		end
		for n in 1:N
			post[!, "y_rep.$n"] = yrep[:, n]
		end
		post
	end
	# fit a model with DynamicHMC: the result r, the model m and the draws with the generated quantities
	function fit_sleep(; seed = 1234, kwargs...)
		m = SleepModel(sleep_data(; kwargs...))
		# ReverseDiff (compiled tape) is about three times faster for the multilevel models (42 parameters)
		r = dhmc_sample(m, t_sleep(m); rng = Xoshiro(seed), ad = m.K == 0 ? :ForwardDiff : :ReverseDiff)
		(; r, m, post = sleep_post(r, m; rng = Xoshiro(seed + 1)))
	end
	draws_of(post, name, n) = Matrix(post[:, ["$name.$i" for i in 1:n]])
	# posterior summary in the style of brms
	function brms_summary(fit, vars)
		post = fit.post
		DataFrame([(parameter = v, Estimate = mean(post[:, v]), Est_Error = std(post[:, v]),
			l_95 = quantile(post[:, v], 0.025), u_95 = quantile(post[:, v], 0.975)) for v in vars])
	end
end;

# ╔═╡ 9e5ae355-c039-5c3a-9312-2193654a3f10
begin
	# power-scaling the prior by α reweights the draws with log ratios (α - 1) log p(θ),
	# the likelihood with (α - 1) log p(y | θ) (Section 8.5)
	function powerscale(post, component, α)
		lr = component == :prior ? post.lprior : vec(sum(draws_of(post, "log_lik", nrow(sleep)); dims = 2))
		importance_weights((α - 1) .* lr)
	end
	function powerscale_plot(post, vars; title = "")
		f = Figure(; size = (1000, 300))
		Label(f[0, 1:length(vars)], title; fontsize = 15)
		for (j, v) in enumerate(vars)
			ax = Axis(f[1, j]; title = v)
			hideydecorations!(ax)
			for (α, color) in [(0.8, :red), (1.0, :black), (1.25, :blue)]
				w, k = powerscale(post, :prior, α)
				d = kde(post[:, v]; weights = Weights(w))
				lines!(ax, d.x, d.density; color, label = "α = $α" * (α == 1 ? "" : ", k = $(round(k; digits = 2))"))
			end
			axislegend(ax; position = :rt, labelsize = 10)
		end
		f
	end
	# the change in the posterior mean between α = 0.8 and α = 1.25, in posterior sds
	function powerscale_table(post, vars)
		DataFrame(map(vars) do v
			shift(c) = (sum(powerscale(post, c, 1.25)[1] .* post[:, v]) - sum(powerscale(post, c, 0.8)[1] .* post[:, v])) / std(post[:, v])
			ps, ls = shift(:prior), shift(:likelihood)
			(variable = v, prior_sensitivity = round(ps; digits = 3), likelihood_sensitivity = round(ls; digits = 3),
			 diagnosis = abs(ps) > 0.1 && abs(ls) > 0.1 ? "possible prior-data conflict" : abs(ps) > 0.1 ? "prior sensitive" : "-")
		end)
	end
end;

# ╔═╡ c0af8d18-7c60-5e85-b7cf-9517133893a3
# person-specific regression lines: posterior median and 95% interval of the expected reaction time
function person_lines(fit; lognormal = false, title = "")
	post = fit.post
	J = length(subjects)
	f = Figure(; size = (1100, 560))
	Label(f[0, 1:6], title; fontsize = 15)
	xs = 0:7
	for j in 1:J
		ax = Axis(f[(j - 1) ÷ 6 + 1, (j - 1) % 6 + 1]; title = string(subjects[j]), xticks = 0:2:7,
			ylabel = (j - 1) % 6 == 0 ? "Reaction time (ms)" : "")
		eta = [post.b0[s] + post[s, "r.$j.1"] + (post.b[s] + post[s, "r.$j.2"]) * x for s in 1:nrow(post), x in xs]
		Ey = lognormal ? exp.(eta .+ post.sigma .^ 2 ./ 2) : eta
		band!(ax, xs, [quantile(c, 0.025) for c in eachcol(Ey)], [quantile(c, 0.975) for c in eachcol(Ey)]; color = (:steelblue, 0.3))
		lines!(ax, xs, [median(c) for c in eachcol(Ey)]; color = :steelblue)
		dj = sleep[sleep.j .== j, :]
		scatter!(ax, dj.days, dj.reaction; color = :black, markersize = 5)
		ylims!(ax, 150, 500)
	end
	f
end;

# ╔═╡ eaf82d3f-5873-5ab3-8d91-d784e3bdc69e
md"
### Prior predictive checks
Reusing the priors of the linear model on the log scale gives, on the original scale, reaction times of ``e^{250}`` ms and more. The plots show the mean prior prediction per observation (over the finite draws) against the observed reaction time, both on a log scale.

#### Figure 17.8: priors ln1 (those of the linear model) and ln2.
"

# ╔═╡ 5884fafb-2572-5eb6-93bb-635be5fc3692
begin
	fit_ln1_prior = fit_sleep(; family = 2, prior_only = 1)
	fit_ln2_prior = fit_sleep(; family = 2, prior_int_mean = 5.0, prior_int_sd = 0.55, prior_b_sd = 0.2, prior_sigma_rate = 3.0, prior_only = 1)
	ln1_prior, ln2_prior = fit_ln1_prior.post, fit_ln2_prior.post
	# log10 of the mean of the finite prior predictive draws, computed on the log scale
	log10_mean_finite(c) = let c = filter(isfinite, c); let l = log.(c), m = maximum(l); (m + log(mean(exp.(l .- m)))) / log(10) end end
	f = Figure(; size = (900, 400))
	for (i, (post, t)) in enumerate([(ln1_prior, "prior ln1"), (ln2_prior, "prior ln2")])
		m = [log10_mean_finite(post[:, "y_rep.$n"]) for n in 1:nrow(sleep)]
		ax = Axis(f[1, i]; xlabel = "log₁₀ y", ylabel = "log₁₀ mean yrep", title = t)
		scatter!(ax, log10.(sleep.reaction), m; color = :black, markersize = 5)
	end
	f
end

# ╔═╡ dad67ead-51d9-5119-8d1f-e0c48aea06ab
md"
With prior ln1 the mean predictions are hundreds of orders of magnitude off. Prior ln2, ``b^c_0 \sim \text{normal}(5, 0.55)``, ``b_1 \sim \text{normal}(0, 0.2)``, ``\sigma \sim \text{exponential}(3)``, gives mean predictions of the right magnitude: ``e^5 \approx 150`` ms, with ``\pm 2 \times 0.55`` on the log scale covering roughly 50 to 450 ms.
"

# ╔═╡ 178010c7-793a-57a8-affa-fb1813a8121a
begin
	fit_ln2 = fit_sleep(; family = 2, prior_int_mean = 5.0, prior_int_sd = 0.55, prior_b_sd = 0.2, prior_sigma_rate = 3.0)
	brms_summary(fit_ln2, ["b0", "b", "sigma"])
end

# ╔═╡ 18168891-75e0-5309-9f4e-19fa18e10d8a
md"
The book: Intercept 5.53 (0.02), Days 0.03 (0.00), ``\sigma`` 0.16 (0.01). The book's intercept is the one for all ten days of data (the least squares fit to the unfiltered data gives 5.53); with day 2 as day 0 it is 5.59, as for the multilevel model below. A slope of 0.035 on the log scale means about 3.5% slower reactions per day of sleep deprivation.
"

# ╔═╡ ce16efc0-871a-5550-8067-01359c3c226c
powerscale_plot(fit_ln2.post, ["b0", "b", "sigma"]; title = "Prior sensitivity, lognormal regression")

# ╔═╡ cc1916b1-42fc-5db3-95d2-f5c3d502c041
md"
### Lognormal multilevel model
Priors: ``b^c_0 \sim \text{normal}(5, 0.55)``, ``b_1 \sim \text{normal}(0, 0.2)``, ``\sigma \sim \text{exponential}(6)``, ``\tau_0 \sim \text{exponential}(6)``, ``\tau_1 \sim \text{exponential}(10)`` and LKJ(1).
"

# ╔═╡ 5fb08624-b4b0-5bbb-87f8-8053abb37414
begin
	fit5 = fit_sleep(; family = 2, K = 2, prior_int_mean = 5.0, prior_int_sd = 0.55, prior_b_sd = 0.2, prior_sigma_rate = 6.0, prior_sd_rate = [6.0, 10.0])
	brms_summary(fit5, ["sd_subj.1", "sd_subj.2", "cor", "b0", "b", "sigma"])
end

# ╔═╡ 0d6fe98c-9ade-5b1d-96f0-6c5206d10e97
tree_summary(fit5.r)

# ╔═╡ 6344dd0e-03ba-514c-b113-6834b081a1bb
md"
The book: sd(Intercept) 0.13 (0.03), sd(Days) 0.02 (0.01), cor 0.04 (0.28), Intercept 5.59 (0.03), Days 0.04 (0.01), ``\sigma`` 0.08 (0.01).
"

# ╔═╡ 2978bb8c-d81e-51fc-9cb0-39380ffcab1a
md" #### Figure 17.9: person-specific lines of the lognormal multilevel model (posterior expected reaction time ``e^{\mu + \sigma^2/2}``)."

# ╔═╡ 7f0f8af2-fe53-53e5-adae-314f4048e36b
person_lines(fit5; lognormal = true, title = "Lognormal model with varying intercepts and slopes")

# ╔═╡ 33267303-67ed-513d-8e41-1ecca6f7f60b
md"
The lines hardly differ from those of the linear multilevel model (notebook 17.02): for 0 to 7 days the effect of sleep deprivation is roughly linear, and all reaction times are far from the lower bound of zero.
"

# ╔═╡ b8bf85be-f7e4-5349-bd6f-102d440d46ce
powerscale_table(fit5.post, ["b0", "b", "sd_subj.1", "sd_subj.2", "cor", "sigma"])

# ╔═╡ c918f9cf-f68a-571e-960c-c6cd6a40deb0
md"
None of the parameters, the hyperparameters included, is sensitive to power scaling of the prior: the particular hyperpriors do not matter much, as long as they are in a reasonable range.
"

# ╔═╡ 887adcb8-476b-5c4d-be39-a0959c415ff1
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl for each model, and both posteriors side by side: the parameters, `b0`, `cor` and the person effects `r` (the standardized effects `z` and the Cholesky factor are compared through `r` and `cor`). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ f1012c8b-9f11-5d16-9b76-1363642c2ae5
stan_sleep = "
functions {
  // pointwise log likelihood: 1 normal, 2 lognormal, 3 Student t
  vector pointwise_ll(vector y, vector mu, real sigma, int family, real nu) {
    int N = rows(y);
    vector[N] ll;
    for (n in 1:N) {
      if (family == 1) ll[n] = normal_lpdf(y[n] | mu[n], sigma);
      else if (family == 2) ll[n] = lognormal_lpdf(y[n] | mu[n], sigma);
      else ll[n] = student_t_lpdf(y[n] | nu, mu[n], sigma);
    }
    return ll;
  }
}
data {
  int<lower=1> N;
  int<lower=1> J;
  array[N] int<lower=1, upper=J> subj;
  vector[N] x;                         // days of sleep deprivation
  vector[N] y;                         // reaction time (or its log)
  int<lower=1, upper=3> family;        // 1 normal, 2 lognormal, 3 Student t
  int<lower=0, upper=2> K;             // varying effects: none, intercept, intercept and slope
  real prior_int_mean;
  real<lower=0> prior_int_sd;
  real<lower=0> prior_b_sd;
  int<lower=0, upper=1> prior_b_t;     // 0: normal, 1: Student t with 7 degrees of freedom
  real<lower=0> prior_sigma_rate;
  vector<lower=0>[2] prior_sd_rate;
  int<lower=0, upper=1> prior_only;
  vector<lower=0, upper=1>[N] w;       // 0 leaves an observation out of the likelihood
}
transformed data {
  real xbar = mean(x);
  vector[N] xc = x - xbar;
}
parameters {
  real Intercept;                      // intercept at the mean of x
  real b;
  real<lower=0> sigma;
  array[family == 3 ? 1 : 0] real<lower=1> nu;
  vector<lower=0>[K] sd_subj;
  cholesky_factor_corr[K] L;
  matrix[K, J] z;
}
transformed parameters {
  matrix[J, K] r = (diag_pre_multiply(sd_subj, L) * z)';
  vector[N] mu = Intercept + b * xc;
  real lprior = normal_lpdf(Intercept | prior_int_mean, prior_int_sd)
                + (prior_b_t == 1 ? student_t_lpdf(b | 7, 0, prior_b_sd) : normal_lpdf(b | 0, prior_b_sd))
                + exponential_lpdf(sigma | prior_sigma_rate);
  if (K >= 1) {
    mu += r[subj, 1];
    lprior += exponential_lpdf(sd_subj | prior_sd_rate[1:K]);
  }
  if (K == 2) {
    mu += r[subj, 2] .* x;
    lprior += lkj_corr_cholesky_lpdf(L | 1);
  }
  if (family == 3) lprior += gamma_lpdf(nu[1] | 2, 0.1);
}
model {
  target += lprior;
  to_vector(z) ~ std_normal();
  if (!prior_only) target += dot_product(w, pointwise_ll(y, mu, sigma, family, family == 3 ? nu[1] : 1));
}
generated quantities {
  real b0 = Intercept - b * xbar;      // intercept at day 0
  real cor = K == 2 ? multiply_lower_tri_self_transpose(L)[1, 2] : 0;
  vector[N] log_lik = pointwise_ll(y, mu, sigma, family, family == 3 ? nu[1] : 1);
  vector[N] y_rep;
  for (n in 1:N) {
    if (family == 1) y_rep[n] = normal_rng(mu[n], sigma);
    else if (family == 2) {
      real ly = normal_rng(mu[n], sigma);
      y_rep[n] = ly < 700 ? exp(ly) : positive_infinity();
    } else y_rep[n] = student_t_rng(nu[1], mu[n], sigma);
  }
}
";

# ╔═╡ 06464663-6af3-536c-9a87-6d602490db05
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ fc07d4a4-dce0-5344-96b0-8ad27bfe9300
if compare_stan
	using CmdStan
end

# ╔═╡ 22a42508-7d57-5b8e-8143-fdc6b472ee63
# the parameters to compare; cor is the constant 0 unless K = 2
stan_params(m) = m.K == 2 ? [:Intercept, :b, :sigma, :nu, :sd_subj, :b0, :cor, :r] : [:Intercept, :b, :sigma, :nu, :sd_subj, :b0, :r];

# ╔═╡ 46258f66-9e96-51fb-bfe2-7ca03c216343
if compare_stan
	res_ln1_prior = compare_with_stan("ln1_prior", stan_sleep, sleep_data(; family = 2, prior_only = 1), fit_ln1_prior.post; seed = 1234, params = stan_params(fit_ln1_prior.m))
	res_ln1_prior.comparison
end

# ╔═╡ 47b81b40-2d45-5b4c-a90c-54ea5f21a338
if compare_stan
	res_ln2_prior = compare_with_stan("ln2_prior", stan_sleep, sleep_data(; family = 2, prior_int_mean = 5.0, prior_int_sd = 0.55, prior_b_sd = 0.2, prior_sigma_rate = 3.0, prior_only = 1), fit_ln2_prior.post; seed = 1234, params = stan_params(fit_ln2_prior.m))
	res_ln2_prior.comparison
end

# ╔═╡ 6498f4c7-a99d-52a3-91dd-9e0c745c56e7
if compare_stan
	res_ln2 = compare_with_stan("fit_ln2", stan_sleep, sleep_data(; family = 2, prior_int_mean = 5.0, prior_int_sd = 0.55, prior_b_sd = 0.2, prior_sigma_rate = 3.0), fit_ln2.post; seed = 1234, params = stan_params(fit_ln2.m))
	res_ln2.comparison
end

# ╔═╡ 004619bd-ec3c-54d3-b267-77e42e33e19d
if compare_stan
	res_fit5 = compare_with_stan("fit5", stan_sleep, sleep_data(; family = 2, K = 2, prior_int_mean = 5.0, prior_int_sd = 0.55, prior_b_sd = 0.2, prior_sigma_rate = 6.0, prior_sd_rate = [6.0, 10.0]), fit5.post; seed = 1234, params = stan_params(fit5.m))
	res_fit5.comparison
end

# ╔═╡ b37fdaa3-98fe-585d-8ebd-b754c9eb09ac
if compare_stan
	stan_comparison = vcat(res_ln1_prior.comparison, res_ln2_prior.comparison, res_ln2.comparison, res_fit5.comparison; cols = :union)
	(largest_abs_z = maximum(abs, stan_comparison.z),)
end

# ╔═╡ 74c153d2-2d59-57c1-a29c-94fa744a4e71
md"
###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another; the first run of a model includes Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`), and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable).
"

# ╔═╡ f0baf719-409e-5ed1-afcf-cb1a863df07d
if compare_stan
	stan_timing = DataFrame([res_ln1_prior.timing, res_ln2_prior.timing, res_ln2.timing, res_fit5.timing])
end

# ╔═╡ Cell order:
# ╠═d8231e77-0abd-5efe-aaf8-bcbfb82b8f63
# ╠═b1692ec3-1f7f-503e-bb3a-b288d34b7432
# ╠═44585269-7815-5a31-a0b7-520d77183a07
# ╟─9d75d291-1504-531c-868c-f1baef65b6b3
# ╟─c09c2b9f-5f94-5a3d-9c04-44d8cc4d57a0
# ╠═9852d18d-094e-5600-b093-05f2d5a0d983
# ╟─8a199963-14bc-570d-9f3c-7f1a52522d37
# ╠═45678714-3bc0-5c72-b9c2-ea0a07f98195
# ╟─24dd99d8-8d34-5bcf-bd0d-af385963496b
# ╟─ddd00f9b-8572-56e2-accd-cb89b805f14a
# ╠═2d76cbec-ea8a-56a0-a04a-9d89f867faac
# ╠═c0543f6a-cfb7-5d53-87d7-63eb347f87cf
# ╠═9e5ae355-c039-5c3a-9312-2193654a3f10
# ╠═c0af8d18-7c60-5e85-b7cf-9517133893a3
# ╟─eaf82d3f-5873-5ab3-8d91-d784e3bdc69e
# ╠═5884fafb-2572-5eb6-93bb-635be5fc3692
# ╟─dad67ead-51d9-5119-8d1f-e0c48aea06ab
# ╠═178010c7-793a-57a8-affa-fb1813a8121a
# ╟─18168891-75e0-5309-9f4e-19fa18e10d8a
# ╠═ce16efc0-871a-5550-8067-01359c3c226c
# ╟─cc1916b1-42fc-5db3-95d2-f5c3d502c041
# ╠═5fb08624-b4b0-5bbb-87f8-8053abb37414
# ╠═0d6fe98c-9ade-5b1d-96f0-6c5206d10e97
# ╟─6344dd0e-03ba-514c-b113-6834b081a1bb
# ╟─2978bb8c-d81e-51fc-9cb0-39380ffcab1a
# ╠═7f0f8af2-fe53-53e5-adae-314f4048e36b
# ╟─33267303-67ed-513d-8e41-1ecca6f7f60b
# ╠═b8bf85be-f7e4-5349-bd6f-102d440d46ce
# ╟─c918f9cf-f68a-571e-960c-c6cd6a40deb0
# ╟─887adcb8-476b-5c4d-be39-a0959c415ff1
# ╠═f1012c8b-9f11-5d16-9b76-1363642c2ae5
# ╠═06464663-6af3-536c-9a87-6d602490db05
# ╠═fc07d4a4-dce0-5344-96b0-8ad27bfe9300
# ╠═22a42508-7d57-5b8e-8143-fdc6b472ee63
# ╠═46258f66-9e96-51fb-bfe2-7ca03c216343
# ╠═47b81b40-2d45-5b4c-a90c-54ea5f21a338
# ╠═6498f4c7-a99d-52a3-91dd-9e0c745c56e7
# ╠═004619bd-ec3c-54d3-b267-77e42e33e19d
# ╠═b37fdaa3-98fe-585d-8ebd-b754c9eb09ac
# ╟─74c153d2-2d59-57c1-a29c-94fa744a4e71
# ╠═f0baf719-409e-5ed1-afcf-cb1a863df07d
