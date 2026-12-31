### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 4076d7f7-f64f-5294-8794-bf8c5f3ae8ff
using Pkg

# ╔═╡ 6f8c38c2-4e6a-5c28-9e95-2b60deb8f085
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 8d626d9d-32e8-5b77-9c0c-56f228c64f43
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ 9b304fe7-088b-5bd4-966f-c7565a9b0ae9
md" ## Chapter 17.1 - Prior specification for regression models, a sleep study: priors for linear models."

# ╔═╡ d3f9510a-0260-5553-ba27-e8b560bc6eff
md" ##### Set page layout for notebook."

# ╔═╡ 2a9f25a4-a711-547a-b820-f80a8a6c0e41
notebook_layout()

# ╔═╡ d7e1e2d0-e0eb-5043-8799-a4b36f614974
md"""
Section 17.1 of the book (`sleep_study/sleep_study.R`): reaction times of 18 people under sleep deprivation, a linear regression on the number of days with weakly informative priors, a prior predictive check, and prior sensitivity analysis for a weak, a narrow normal and a narrow ``t_7`` prior on the slope. The book uses `brms` and `priorsense`; here one model and `importance_weights` do the same.

The models are fitted with DynamicHMC.jl; the Stan program of the CmdStan notebook is shown with its translation and run at the end of the notebook, to compare the posteriors.
"""

# ╔═╡ 3ea02a00-56a5-5955-aef2-98d90bdbae3b
begin
	sleep = CSV.read(bw_datadir("sleepstudy", "sleepstudy.csv"), DataFrame)
	# days 0-1 were adaptation and training, day 2 the baseline: drop days 0-1, day 2 becomes day 0
	sleep = filter(:days => >=(2), sleep)
	sleep.days .-= 2
	subjects = unique(sleep.subj)
	sleep.j = indexin(sleep.subj, subjects)
	(N = nrow(sleep), people = length(subjects), days = extrema(sleep.days))
end

# ╔═╡ 61f42c12-c639-5960-bdf9-d5293c756ff4
md"
All models of the chapter are fitted with one Stan program, which plays the role of the `brms` formulas of the book: a normal, lognormal or Student ``t`` data model (`family`), no varying effects, varying intercepts, or varying intercepts and slopes per person (`K`), and the prior parameters as data. As in `brms`, the predictor is centered, `Intercept` is the intercept at the mean number of days, and `b0` the intercept at day 0. The log prior density `lprior` and the pointwise log likelihood `log_lik` are saved for power-scaling sensitivity analysis and cross validation; `w` can leave observations out of the likelihood.
"

# ╔═╡ c37dadd6-09ac-5451-befb-7bafc111b089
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

# ╔═╡ 034205aa-4142-55ac-8a06-d5d06f10e882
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

# ╔═╡ f44c4282-0fda-5efb-85ef-2e088f54a426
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

# ╔═╡ 6c639efc-5e1d-5a90-8509-e6df4babab5d
md" #### Figure 17.1: the sleep deprivation data."

# ╔═╡ 6042b073-a6f2-5f79-a38b-3043373a8a80
let
	f = Figure(; size = (1100, 520))
	for (j, s) in enumerate(subjects)
		ax = Axis(f[(j - 1) ÷ 6 + 1, (j - 1) % 6 + 1]; title = string(s), xticks = 0:2:7, ylabel = (j - 1) % 6 == 0 ? "Reaction time (ms)" : "")
		dj = sleep[sleep.j .== j, :]
		scatter!(ax, dj.days, dj.reaction; color = :black, markersize = 6)
		ylims!(ax, 150, 500)
	end
	f
end

# ╔═╡ dfce70e9-3d50-5bfb-9bb7-112827ab7ec4
md"
### The first model

``y_n \sim \text{normal}(b^c_0 + b_1 (x_n - \bar x), \sigma)`` with ``b^c_0 \sim \text{normal}(250, 100)``, ``b_1 \sim \text{normal}(0, 20)`` and ``\sigma \sim \text{exponential}(1/50)``. The 95% central interval of the exponential(1/50) prior:
"

# ╔═╡ 3e230aed-b193-50cf-b340-0f32e01097e9
quantile.(Exponential(50), [0.025, 0.975])

# ╔═╡ c869fae1-78d0-563f-9099-5a6e04ff0fe5
md" #### Figure 17.2: prior predictive check with 100 prior draws."

# ╔═╡ e4a716f2-829d-57f0-81af-a2591ad93001
md"
As in the CmdStan notebook the prior is sampled with the same model and `prior_only = 1` (NUTS on the prior); `y_rep` is computed from the prior draws.
"

# ╔═╡ 772cdd3c-d84f-53d0-a8e9-f236120e92c5
begin
	fit1_prior = fit_sleep(; prior_only = 1)
	let yrep = draws_of(fit1_prior.post, "y_rep", nrow(sleep))
		f = Figure(; size = (650, 380))
		ax = Axis(f[1, 1]; xlabel = "Reaction time (ms)", title = "Prior predictive check")
		hideydecorations!(ax)
		for s in 1:40:4000
			d = kde(yrep[s, :])
			lines!(ax, d.x, d.density; color = (:lightblue, 0.6))
		end
		d = kde(sleep.reaction)
		lines!(ax, d.x, d.density; color = :darkblue, linewidth = 2)
		xlims!(ax, -600, 1000)
		ylims!(ax, 0, 0.02)
		f
	end
end

# ╔═╡ 9af12625-f372-59db-a33e-a08691b19e13
md"
The prior predictive distribution is wider than the data, but does not include absurd reaction times such as seconds; it does include some negative ones.
"

# ╔═╡ 1b7bfee9-f37c-56af-8c83-e3ff6b9d60c9
begin
	fit1 = fit_sleep()
	brms_summary(fit1, ["b0", "b", "sigma"])
end

# ╔═╡ c866f617-7ba9-5b91-96d5-b118a9a080a1
tree_summary(fit1.r)

# ╔═╡ 36f284c6-e44e-5214-9054-ea30deeb1ed2
md"
The book reports ``b_0`` (Intercept) 268.17 (7.80), 95% interval (253.03, 283.38), ``b_1`` (Days) 11.34 (1.88), (7.62, 15.10), and ``\sigma`` 51.21 (3.14).
"

# ╔═╡ 2a244053-6ea5-5773-9cd4-c89a62e001f6
let post = fit1.post
	f = Figure(; size = (650, 400))
	ax = Axis(f[1, 1]; xlabel = "Days of sleep deprivation", ylabel = "Reaction time (ms)")
	xs = 0:0.1:7
	mu = [post.b0[s] + post.b[s] * x for s in 1:nrow(post), x in xs]
	band!(ax, xs, [quantile(c, 0.025) for c in eachcol(mu)], [quantile(c, 0.975) for c in eachcol(mu)]; color = (:steelblue, 0.3))
	lines!(ax, xs, vec(median(mu; dims = 1)); color = :steelblue)
	scatter!(ax, sleep.days, sleep.reaction; color = :black, markersize = 5)
	f
end

# ╔═╡ 0d7e05aa-6269-5932-95de-317e3301bcd4
md"
### Prior sensitivity

Figures 17.3 and 17.4: the posterior under power-scaled priors (``\alpha = 0.8`` weakens, ``\alpha = 1.25`` strengthens the prior), for the weakly informative prior, a narrow ``b_1 \sim \text{normal}(0, 1)`` and a narrow but thick-tailed ``b_1 \sim t_7(0, 1)``. The numerical summary is the change of the posterior mean between ``\alpha = 0.8`` and 1.25 in posterior standard deviations, a simpler measure than `priorsense`'s cumulative Jensen-Shannon distance (see also notebook 08.05).
"

# ╔═╡ a8e0de28-a905-5d74-95dc-3ade72630278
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

# ╔═╡ b9beffa3-c2fb-5d32-860f-e1b5e7e877d1
begin
	fit2 = fit_sleep(; prior_b_sd = 1.0)
	fit2b = fit_sleep(; prior_b_sd = 1.0, prior_b_t = 1)
	ps_fits = ["normal(0, 20)" => fit1.post, "normal(0, 1)" => fit2.post, "t7(0, 1)" => fit2b.post]
	DataFrame([(prior_b1 = l, b0 = mean(p.b0), b1 = mean(p.b), b1_q025 = quantile(p.b, 0.025), b1_q975 = quantile(p.b, 0.975), sigma = mean(p.sigma)) for (l, p) in ps_fits])
end

# ╔═╡ 72d563c9-f0ef-58be-ad7b-fc11a8c21e10
powerscale_plot(fit1.post, ["b", "b0", "sigma"]; title = "Figure 17.3: weakly informative priors")

# ╔═╡ a7dd8512-408e-575f-8449-4bfa3c62d995
powerscale_plot(fit2.post, ["b", "b0", "sigma"]; title = "Figure 17.4: narrow normal(0, 1) prior on b₁")

# ╔═╡ 76f0f7dd-cbd4-53e6-92cc-eb552a39f2d5
powerscale_plot(fit2b.post, ["b", "b0", "sigma"]; title = "Narrow t₇(0, 1) prior on b₁")

# ╔═╡ f7044863-4ec3-5542-8fe3-17cd3193d790
reduce(vcat, [insertcols!(powerscale_table(p, ["b0", "b", "sigma"]), 1, :prior_b1 => l) for (l, p) in ps_fits])

# ╔═╡ 48551c31-7a3e-5fcf-b16a-2d98e62da5cc
md"
With the weakly informative priors the posterior does not react to power scaling of the prior. The narrow normal prior pulls the slope to about 2.3 ms per day, and the slope (and with it the intercept and ``\sigma``) is sensitive to both the prior and the likelihood: a prior-data conflict. With the ``t_7(0, 1)`` prior, which is close to a normal(0, 1.2) in the center but has thicker tails, the likelihood takes over much of the way: the slope is about 8.

The book reports a slope of 3.8 (2.0, 5.4) for the normal(0, 1) prior and 9.2 (6.6, 11.7) for the ``t_7(0, 1)`` prior. Those numbers are reproduced (3.8 and 9.2) when the models are fitted to all ten days of the data instead of days 2-9 (see the CmdStan notebook): the book apparently fitted these two models to the unfiltered data, where the longer range of days makes the likelihood for the slope about twice as informative. With the filtered data used here, the ``t_7`` posterior is still sensitive to the prior: the thick tails let the data pull the slope away from 0, but 8 days of data are not enough to escape the prior completely.
"

# ╔═╡ 4afffda0-9138-52ea-b2e1-45874facd094
let
	x = -4:0.01:4
	f = Figure(; size = (600, 350))
	ax = Axis(f[1, 1]; xlabel = "b₁", ylabel = "Density")
	lines!(ax, x, pdf.(Normal(0, 1), x); label = "normal(0, 1)")
	lines!(ax, x, pdf.(TDist(7), x); label = "Student-t(7, 0, 1)")
	axislegend(ax)
	f
end

# ╔═╡ 63fb31d8-ddd4-5e6e-b15d-c62479692fe2
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl for each model, and both posteriors side by side: the parameters, `b0`, `cor` and the person effects `r` (the standardized effects `z` and the Cholesky factor are compared through `r` and `cor`). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ aec36337-951c-53b5-aefd-0a6b2d827c5d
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

# ╔═╡ 449bfe2a-f6ca-5e57-8ed3-13c5f05f09be
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 4347eab9-26ca-5022-aacd-4690007bf19e
if compare_stan
	using CmdStan
end

# ╔═╡ 04513f63-9985-568c-93c9-93a4a5928680
# the parameters to compare; cor is the constant 0 unless K = 2
stan_params(m) = m.K == 2 ? [:Intercept, :b, :sigma, :nu, :sd_subj, :b0, :cor, :r] : [:Intercept, :b, :sigma, :nu, :sd_subj, :b0, :r];

# ╔═╡ 929d246f-795c-5d25-b24d-a39d1a3f83ce
if compare_stan
	res_prior1 = compare_with_stan("fit1_prior", stan_sleep, sleep_data(; prior_only = 1), fit1_prior.post; seed = 1234, params = stan_params(fit1_prior.m))
	res_prior1.comparison
end

# ╔═╡ 4ace5146-01cc-5995-bfb1-ccc014072b24
if compare_stan
	res_fit1 = compare_with_stan("fit1", stan_sleep, sleep_data(), fit1.post; seed = 1234, params = stan_params(fit1.m))
	res_fit1.comparison
end

# ╔═╡ 9b61eb60-8b6b-5f1e-8586-6157b0795f9e
if compare_stan
	res_fit2 = compare_with_stan("fit2", stan_sleep, sleep_data(; prior_b_sd = 1.0), fit2.post; seed = 1234, params = stan_params(fit2.m))
	res_fit2.comparison
end

# ╔═╡ 2f49fdc8-4c38-563a-b325-e94ac53d4398
if compare_stan
	res_fit2b = compare_with_stan("fit2b", stan_sleep, sleep_data(; prior_b_sd = 1.0, prior_b_t = 1), fit2b.post; seed = 1234, params = stan_params(fit2b.m))
	res_fit2b.comparison
end

# ╔═╡ 2934f124-8b46-536b-99be-2541483a262d
if compare_stan
	stan_comparison = vcat(res_prior1.comparison, res_fit1.comparison, res_fit2.comparison, res_fit2b.comparison; cols = :union)
	(largest_abs_z = maximum(abs, stan_comparison.z),)
end

# ╔═╡ 11f763f8-62cb-5bae-a77e-3938732d8298
md"
###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another; the first run of a model includes Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`), and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable).
"

# ╔═╡ c91cf201-c795-5e49-b54e-176f8953ed77
if compare_stan
	stan_timing = DataFrame([res_prior1.timing, res_fit1.timing, res_fit2.timing, res_fit2b.timing])
end

# ╔═╡ Cell order:
# ╠═4076d7f7-f64f-5294-8794-bf8c5f3ae8ff
# ╠═6f8c38c2-4e6a-5c28-9e95-2b60deb8f085
# ╠═8d626d9d-32e8-5b77-9c0c-56f228c64f43
# ╟─9b304fe7-088b-5bd4-966f-c7565a9b0ae9
# ╟─d3f9510a-0260-5553-ba27-e8b560bc6eff
# ╠═2a9f25a4-a711-547a-b820-f80a8a6c0e41
# ╟─d7e1e2d0-e0eb-5043-8799-a4b36f614974
# ╠═3ea02a00-56a5-5955-aef2-98d90bdbae3b
# ╟─61f42c12-c639-5960-bdf9-d5293c756ff4
# ╟─c37dadd6-09ac-5451-befb-7bafc111b089
# ╠═034205aa-4142-55ac-8a06-d5d06f10e882
# ╠═f44c4282-0fda-5efb-85ef-2e088f54a426
# ╟─6c639efc-5e1d-5a90-8509-e6df4babab5d
# ╠═6042b073-a6f2-5f79-a38b-3043373a8a80
# ╟─dfce70e9-3d50-5bfb-9bb7-112827ab7ec4
# ╠═3e230aed-b193-50cf-b340-0f32e01097e9
# ╟─c869fae1-78d0-563f-9099-5a6e04ff0fe5
# ╟─e4a716f2-829d-57f0-81af-a2591ad93001
# ╠═772cdd3c-d84f-53d0-a8e9-f236120e92c5
# ╟─9af12625-f372-59db-a33e-a08691b19e13
# ╠═1b7bfee9-f37c-56af-8c83-e3ff6b9d60c9
# ╠═c866f617-7ba9-5b91-96d5-b118a9a080a1
# ╟─36f284c6-e44e-5214-9054-ea30deeb1ed2
# ╠═2a244053-6ea5-5773-9cd4-c89a62e001f6
# ╟─0d7e05aa-6269-5932-95de-317e3301bcd4
# ╠═a8e0de28-a905-5d74-95dc-3ade72630278
# ╠═b9beffa3-c2fb-5d32-860f-e1b5e7e877d1
# ╠═72d563c9-f0ef-58be-ad7b-fc11a8c21e10
# ╠═a7dd8512-408e-575f-8449-4bfa3c62d995
# ╠═76f0f7dd-cbd4-53e6-92cc-eb552a39f2d5
# ╠═f7044863-4ec3-5542-8fe3-17cd3193d790
# ╟─48551c31-7a3e-5fcf-b16a-2d98e62da5cc
# ╠═4afffda0-9138-52ea-b2e1-45874facd094
# ╟─63fb31d8-ddd4-5e6e-b15d-c62479692fe2
# ╠═aec36337-951c-53b5-aefd-0a6b2d827c5d
# ╠═449bfe2a-f6ca-5e57-8ed3-13c5f05f09be
# ╠═4347eab9-26ca-5022-aacd-4690007bf19e
# ╠═04513f63-9985-568c-93c9-93a4a5928680
# ╠═929d246f-795c-5d25-b24d-a39d1a3f83ce
# ╠═4ace5146-01cc-5995-bfb1-ccc014072b24
# ╠═9b61eb60-8b6b-5f1e-8586-6157b0795f9e
# ╠═2f49fdc8-4c38-563a-b325-e94ac53d4398
# ╠═2934f124-8b46-536b-99be-2541483a262d
# ╟─11f763f8-62cb-5bae-a77e-3938732d8298
# ╠═c91cf201-c795-5e49-b54e-176f8953ed77
