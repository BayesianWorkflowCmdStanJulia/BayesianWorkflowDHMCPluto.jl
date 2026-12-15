### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 470c081f-fe31-4d9f-9bc3-85e08e05c7c6
using Pkg

# ╔═╡ 99fc4450-0412-4fd5-9ddf-1496532020e1
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 1c68cf93-2c02-4116-8e0a-befa7b6e7e6d
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ f94edae6-b040-4367-bbcc-2754d9cea009
md" ## Chapter 21.1-21.2 - Posterior predictive checking, stochastic learning in dogs: a series of models."

# ╔═╡ 65a89d3b-2dec-484d-9062-6d3f82169059
md" ##### Set page layout for notebook."

# ╔═╡ 03abe6ad-9e6c-444b-9774-e70fc1ff5309
notebook_layout()

# ╔═╡ 9df95d4e-3e40-42c5-a430-87bf54d896f0
md"""
Sections 21.1 and 21.2 of the book (`dogs/dogs_stan.R` and `dogs/dogs.R`): 30 dogs, 25 trials each, shocked unless they jump in time. Bush and Mosteller (1955) modeled ``\Pr(\text{shock}) = a^{\#\text{ previous shocks}}\, b^{\#\text{ previous avoidances}}`` and checked the fit by simulating "stat-dogs". Here a series of models, from logistic regression to a hierarchical two-parameter logarithmic model, compared with posterior predictive simulations (Figure 21.4) and PSIS-LOO.

In this DynamicHMC.jl version of the notebook each Stan program is shown as Stan code, followed by its DynamicHMC translation; the Stan programs themselves are run only in the comparison section at the end.
"""

# ╔═╡ 3dd8a76e-189f-49b1-8a29-32cea15c8691
begin
	dog_lines = filter(!isempty ∘ strip, readlines(bw_datadir("dogs", "dogs.dat"))[3:end])
	# 30 dogs × 25 trials, 1 = shock, 0 = avoidance
	shock = reduce(vcat, [permutedims(Int.(split(l)[2:26] .== "S")) for l in dog_lines])
	J, T = size(shock)
	dogs_data = (J = J, T = T, y = shock, T_obs = T)
	(dogs = J, trials = T, shocks = sum(shock))
end

# ╔═╡ 52cc88df-6414-49f1-8bfb-36ca122cd952
begin
	# y_rep draws as an array draws × dogs × trials
	function yrep_array(post, J, T)
		Y = Array{Int}(undef, nrow(post), J, T)
		for j in 1:J, t in 1:T
			Y[:, j, t] = post[:, "y_rep.$j.$t"]
		end
		Y
	end
	# draws × observations matrices, observations (dog, trial) for trials 2..T, dog fastest
	obs_names(name, J, T; shift = 0) = ["$name.$j.$(t - shift)" for t in 2:T for j in 1:J]
	loglik_matrix(post, J, T) = Matrix(post[:, obs_names("log_lik", J, T; shift = 1)])
	p_matrix(post, J, T) = Matrix(post[:, obs_names("p", J, T)])
	# a heat map of shocks (dark) and avoidances, dogs ordered by the trial of their last shock
	function plot_dogs!(ax, y)
		last_shock = [findlast(==(1), y[j, :]) for j in axes(y, 1)]
		yo = y[sortperm(last_shock), :]
		heatmap!(ax, 1:size(yo, 2), 1:size(yo, 1), permutedims(yo); colormap = [:lightyellow, :darkred])
		hidedecorations!(ax)
		ax
	end
end;

# ╔═╡ 9f681228-6a6d-4db6-9aae-4ba0fb8562ce
md"
###### The DynamicHMC models share the data of the Stan programs, including their `transformed data` (the numbers of previous shocks and avoidances), in a `DogsData` struct, and `dogs_post`, which computes Stan's generated quantities `p`, `log_lik` and `y_rep` from the draws (columns named as in the Stan fits, so the code below is that of the CmdStan notebook). The Bernoulli log likelihood is written on the scale of its predictor: ``y\,\eta - \log(1 + e^\eta)`` for the logistic models and ``y \log p + (1 - y) \log(1 - p)`` with ``\log(1 - p)`` computed from ``\log p`` for the logarithmic models.
"

# ╔═╡ af783b7d-5084-44b0-9eef-802b16b13050
# Helper, candidate for the support package: the dogs data and models of chapter 21
begin
	# The data of the Stan programs and their transformed data: the numbers of previous
	# shocks (prev_shock) and avoidances (prev_avoid) before each trial, time centered
	# at tbar = 13.5, and the outcomes of trials 2..T_obs (those in the likelihood).
	struct DogsData
		J::Int
		T::Int
		T_obs::Int
		y::Matrix{Int}                # J × T, 1 = shock
		Y::Matrix{Float64}            # J × (T_obs - 1): y[:, 2:T_obs]
		PS::Matrix{Float64}           # J × T, prev_shock
		PA::Matrix{Float64}           # J × T, prev_avoid
		tc::Vector{Float64}           # t - tbar, t = 1..T
	end
	function DogsData(y::AbstractMatrix{<:Integer}, T_obs::Integer = size(y, 2))
		J, T = size(y)
		PS, PA = zeros(J, T), zeros(J, T)
		for t in 2:T
			PS[:, t] = PS[:, t - 1] .+ y[:, t - 1]
			PA[:, t] = PA[:, t - 1] .+ 1 .- y[:, t - 1]
		end
		DogsData(J, T, T_obs, Matrix{Int}(y), Float64.(y[:, 2:T_obs]), PS, PA, collect((1:T) .- 13.5))
	end
	DogsData(data::NamedTuple) = DogsData(data.y, data.T_obs)
	# the trials in the likelihood
	obs_trials(d::DogsData) = 2:d.T_obs
	# sum of Bernoulli log probabilities of the outcomes Y, from the linear predictor (logit p)
	# or from log p; log(-expm1(x)) is log(1 - exp(x)), accurate for x close to 0
	bernoulli_logit_sum(Y, eta) = sum(Y .* eta .- log1pexp.(eta))
	log1m_exp(x) = log(-expm1(x))
	bernoulli_log_sum(Y, lp) = sum(Y .* lp .+ (1 .- Y) .* log1m_exp.(lp))
	# Stan's student_t_lpdf(x | 3, 0, s)
	student_t3_lpdf(x, s) = logpdf(TDist(3), x / s) - log(s)
	# simulate the dogs of the logarithmic model trial by trial, given each dog's a and b
	function simulate_dogs(a, b, T; rng)
		y = zeros(Int, length(a), T)
		for j in eachindex(a)
			ps, pa = 0, 0
			y[j, 1] = 1
			for t in 2:T
				ps += y[j, t - 1]
				pa += 1 - y[j, t - 1]
				y[j, t] = rand(rng) < a[j]^ps * b[j]^pa
			end
		end
		y
	end
	# Stan's generated quantities: each model has a method `dogs_p(m, θ)` (the J × T matrix of
	# shock probabilities p) and `dogs_gq(m, θ)` (a NamedTuple of the other quantities);
	# y_rep is drawn from p, or trial by trial by `dogs_yrep` for the logarithmic models.
	dogs_yrep(m, θ, p, rng) = (y = Int.(rand(rng, size(p)...) .< p); y[:, 1] .= 1; y)
	# the draws with the generated quantities as columns named as in the Stan fit:
	# those of `dogs_gq` and, with `trials = true`, p.j.t, log_lik.j.(t - 1) and y_rep.j.t
	function dogs_post(r, m; rng = Xoshiro(1), trials = true)
		post = posterior_df(r)
		θs = [TransformVariables.transform(r.transformation, q) for ch in r.chains for q in eachcol(ch.posterior_matrix)]
		d = m.d
		J, T = d.J, d.T
		for (k, v) in pairs(dogs_gq(m, first(θs)))
			vals = [dogs_gq(m, θ)[k] for θ in θs]
			if v isa Real
				post[!, string(k)] = vals
			else
				for j in eachindex(v)
					post[!, "$k.$j"] = [x[j] for x in vals]
				end
			end
		end
		trials || return post
		P = Array{Float64}(undef, length(θs), J, T)
		LL = Array{Float64}(undef, length(θs), J, T - 1)
		YR = Array{Float64}(undef, length(θs), J, T)
		for (s, θ) in enumerate(θs)
			p = dogs_p(m, θ)
			P[s, :, :] = p
			LL[s, :, :] = d.y[:, 2:T] .* log.(p[:, 2:T]) .+ (1 .- d.y[:, 2:T]) .* log1p.(.-p[:, 2:T])
			YR[s, :, :] = dogs_yrep(m, θ, p, rng)
		end
		for t in 1:T, j in 1:J
			post[!, "p.$j.$t"] = P[:, j, t]
		end
		for t in 1:(T - 1), j in 1:J
			post[!, "log_lik.$j.$t"] = LL[:, j, t]
		end
		for t in 1:T, j in 1:J
			post[!, "y_rep.$j.$t"] = YR[:, j, t]
		end
		post
	end
end;

# ╔═╡ 1eeacadd-245f-4a3b-a09a-3f936b67dac3
dogs = DogsData(dogs_data);

# ╔═╡ 3bc65e7a-08d6-49aa-9dd6-f1e876242de9
md" #### The data, dogs ordered by the trial of their last shock (dark: shock)"

# ╔═╡ 38494094-1c14-4c39-95b6-f228d320064f
let f = Figure(; size = (500, 400))
	plot_dogs!(Axis(f[1, 1]; title = "Real dogs"), shock)
	f
end

# ╔═╡ 330a2a5f-3341-4a40-86fc-1abca6df47e2
md"""
Ordering the dogs by the time of their last shock (as in Figure 21.3) shows patterns, such as dogs that are shocked several times in a row and then suddenly figure it out.

### The models

The book fits the logistic regressions and the hierarchical logarithmic models with `brms`, and also gives Stan programs. Here all six are Stan programs with the `brms` priors. The first trial is always a shock, so the likelihood is over trials 2 to 25 (720 observations), as in `dogs.R`; `T_obs` allows fitting only the first trials (for leave-future-out cross validation in notebook 21.02). Each program saves the shock probabilities `p`, the pointwise `log_lik` and replicated data `y_rep`, simulated trial by trial for the logarithmic models.

**Model 0**, logistic regression: ``\Pr(\text{shock}) = \text{logit}^{-1}(\alpha + \beta t)``, with ``t_3(0, 2.5)`` on the intercept for centered time and ``\beta \sim \text{normal}(0, 1)``.

###### The Stan program (`stan_dogs_m0`):
```stan
data {
  int<lower=1> J;
  int<lower=2> T;
  array[J, T] int<lower=0, upper=1> y;   // 1 = shock; trial 1 is always a shock
  int<lower=1, upper=T> T_obs;            // trials 2..T_obs are in the likelihood
}
transformed data {
  matrix[J, T] prev_shock;                // shocks before trial t
  matrix[J, T] prev_avoid;                // avoidances before trial t
  for (j in 1:J) {
    prev_shock[j, 1] = 0;
    prev_avoid[j, 1] = 0;
    for (t in 2:T) {
      prev_shock[j, t] = prev_shock[j, t - 1] + y[j, t - 1];
      prev_avoid[j, t] = prev_avoid[j, t - 1] + 1 - y[j, t - 1];
    }
  }
  real tbar = 13.5;                       // mean of trials 2..25, to center time as brms does
}
parameters {
  real Intercept;
  real beta;
}
transformed parameters {
  matrix[J, T] p;
  for (j in 1:J) for (t in 1:T) p[j, t] = inv_logit(Intercept + beta * (t - tbar));
}
model {
  Intercept ~ student_t(3, 0, 2.5);
  beta ~ normal(0, 1);
  for (j in 1:J) y[j, 2:T_obs] ~ bernoulli(p[j, 2:T_obs]);
}
generated quantities {
  real alpha = Intercept - beta * tbar;
  matrix[J, T - 1] log_lik;
  array[J, T] int y_rep;
  for (j in 1:J) {
    y_rep[j, 1] = 1;
    for (t in 2:T) {
      log_lik[j, t - 1] = bernoulli_lpmf(y[j, t] | p[j, t]);
      y_rep[j, t] = bernoulli_rng(p[j, t]);
    }
  }
}
```
###### The DynamicHMC translation: the linear predictor is the same for all dogs, a row of the trials that is broadcast over the dogs. `alpha` (generated quantities) is computed by `dogs_gq`.
"""

# ╔═╡ 37eadb68-c2ec-4527-bea8-5e40590703fc
begin
	struct DogsM0
		d::DogsData
	end
	dogs_eta(m::DogsM0, θ, ts) = (θ.Intercept .+ θ.beta .* m.d.tc[ts])'
	(m::DogsM0)(θ) = student_t3_lpdf(θ.Intercept, 2.5) + logpdf(Normal(0, 1), θ.beta) +
		bernoulli_logit_sum(m.d.Y, dogs_eta(m, θ, obs_trials(m.d)))
	dogs_p(m::DogsM0, θ) = repeat(logistic.(dogs_eta(m, θ, 1:m.d.T)), m.d.J)
	dogs_gq(m::DogsM0, θ) = (alpha = θ.Intercept - θ.beta * 13.5,)
	t_dogs_m0 = as((Intercept = asℝ, beta = asℝ))
end;

# ╔═╡ 373f8099-b921-497c-a479-4bb8b716b562
md"""
**Model 0h**, hierarchical logistic regression: ``(\alpha_j, \beta_j)`` bivariate normal, with ``t_3^+(0, 2.5)`` priors on the scales and LKJ(1) on the correlation.

###### The Stan program (`stan_dogs_m0h`):
```stan
data {
  int<lower=1> J;
  int<lower=2> T;
  array[J, T] int<lower=0, upper=1> y;   // 1 = shock; trial 1 is always a shock
  int<lower=1, upper=T> T_obs;            // trials 2..T_obs are in the likelihood
}
transformed data {
  matrix[J, T] prev_shock;                // shocks before trial t
  matrix[J, T] prev_avoid;                // avoidances before trial t
  for (j in 1:J) {
    prev_shock[j, 1] = 0;
    prev_avoid[j, 1] = 0;
    for (t in 2:T) {
      prev_shock[j, t] = prev_shock[j, t - 1] + y[j, t - 1];
      prev_avoid[j, t] = prev_avoid[j, t - 1] + 1 - y[j, t - 1];
    }
  }
  real tbar = 13.5;                       // mean of trials 2..25, to center time as brms does
}
parameters {
  real Intercept;
  real beta;
  vector<lower=0>[2] sd_dog;
  cholesky_factor_corr[2] L;
  matrix[2, J] z;
}
transformed parameters {
  matrix[J, 2] r = (diag_pre_multiply(sd_dog, L) * z)';
  matrix[J, T] p;
  for (j in 1:J) for (t in 1:T) p[j, t] = inv_logit(Intercept + r[j, 1] + (beta + r[j, 2]) * (t - tbar));
  real lprior = student_t_lpdf(Intercept | 3, 0, 2.5) + normal_lpdf(beta | 0, 1)
                + student_t_lpdf(sd_dog | 3, 0, 2.5) + lkj_corr_cholesky_lpdf(L | 1);
}
model {
  target += lprior;
  to_vector(z) ~ std_normal();
  for (j in 1:J) y[j, 2:T_obs] ~ bernoulli(p[j, 2:T_obs]);
}
generated quantities {
  real cor_dog = L[2, 1];
  matrix[J, T - 1] log_lik;
  array[J, T] int y_rep;
  for (j in 1:J) {
    y_rep[j, 1] = 1;
    for (t in 2:T) {
      log_lik[j, t - 1] = bernoulli_lpmf(y[j, t] | p[j, t]);
      y_rep[j, t] = bernoulli_rng(p[j, t]);
    }
  }
}
```
###### The DynamicHMC translation: `cholesky_factor_corr[2] L` becomes `U = CorrCholeskyFactor(2)`, its upper triangular transpose (``L = U^T``), so `cor_dog = L[2, 1]` is `U[1, 2]` and the dog effects are ``r_{j1} = \sigma_1 z_{1j}`` and ``r_{j2} = \sigma_2 (U_{12} z_{1j} + U_{22} z_{2j})``. For a ``2 \times 2`` matrix `lkj_corr_cholesky_lpdf(L | 1)` is the constant ``\log(1/2)``. With 64 parameters the model is sampled with `ad = :ReverseDiff` (a compiled tape; the log density is written with vectors and has no branches that depend on the parameters).
"""

# ╔═╡ fe3139cc-1abd-4d25-8a21-c17b51fa5e66
begin
	struct DogsM0h
		d::DogsData
	end
	function dogs_eta(m::DogsM0h, θ, ts)
		(; Intercept, beta, sd_dog, U, z) = θ
		r1 = sd_dog[1] .* z[1, :]
		r2 = sd_dog[2] .* (U[1, 2] .* z[1, :] .+ U[2, 2] .* z[2, :])
		(Intercept .+ r1) .+ (beta .+ r2) .* m.d.tc[ts]'
	end
	dogs_lprior(m::DogsM0h, θ) = student_t3_lpdf(θ.Intercept, 2.5) + logpdf(Normal(0, 1), θ.beta) +
		student_t3_lpdf(θ.sd_dog[1], 2.5) + student_t3_lpdf(θ.sd_dog[2], 2.5) + log(1 / 2)
	(m::DogsM0h)(θ) = dogs_lprior(m, θ) - dot(θ.z, θ.z) / 2 +
		bernoulli_logit_sum(m.d.Y, dogs_eta(m, θ, obs_trials(m.d)))
	dogs_p(m::DogsM0h, θ) = logistic.(dogs_eta(m, θ, 1:m.d.T))
	dogs_gq(m::DogsM0h, θ) = (cor_dog = θ.U[1, 2], lprior = dogs_lprior(m, θ))
	t_dogs_m0h(J) = as((Intercept = asℝ, beta = asℝ, sd_dog = as(Vector, asℝ₊, 2),
		U = CorrCholeskyFactor(2), z = as(Array, 2, J)))
end;

# ╔═╡ 3e677201-bd44-4a08-9b27-8e80963b9933
md"""
**Model 1**, one-parameter logarithmic model: ``\Pr(\text{shock}) = a^{t - 1}``, ``a \sim \text{uniform}(0, 1)``.

###### The Stan program (`stan_dogs_m1`):
```stan
data {
  int<lower=1> J;
  int<lower=2> T;
  array[J, T] int<lower=0, upper=1> y;   // 1 = shock; trial 1 is always a shock
  int<lower=1, upper=T> T_obs;            // trials 2..T_obs are in the likelihood
}
transformed data {
  matrix[J, T] prev_shock;                // shocks before trial t
  matrix[J, T] prev_avoid;                // avoidances before trial t
  for (j in 1:J) {
    prev_shock[j, 1] = 0;
    prev_avoid[j, 1] = 0;
    for (t in 2:T) {
      prev_shock[j, t] = prev_shock[j, t - 1] + y[j, t - 1];
      prev_avoid[j, t] = prev_avoid[j, t - 1] + 1 - y[j, t - 1];
    }
  }
  real tbar = 13.5;                       // mean of trials 2..25, to center time as brms does
}
parameters {
  real<lower=0, upper=1> a;
}
transformed parameters {
  matrix[J, T] p;
  for (j in 1:J) for (t in 1:T) p[j, t] = a^(t - 1);
}
model {
  for (j in 1:J) y[j, 2:T_obs] ~ bernoulli(p[j, 2:T_obs]);
}
generated quantities {
  matrix[J, T - 1] log_lik;
  array[J, T] int y_rep;
  for (j in 1:J) {
    y_rep[j, 1] = 1;
    for (t in 2:T) {
      log_lik[j, t - 1] = bernoulli_lpmf(y[j, t] | p[j, t]);
      y_rep[j, t] = bernoulli_rng(p[j, t]);
    }
  }
}
```
###### The DynamicHMC translation: `real<lower=0, upper=1> a` is `as(Real, 0, 1)`; with its Jacobian the implied prior is uniform, as in Stan. ``\log p = (t - 1) \log a``.
"""

# ╔═╡ 114bf63f-c9ef-4463-91e1-9373d181653f
begin
	struct DogsM1
		d::DogsData
	end
	dogs_logp(m::DogsM1, θ, ts) = (log(θ.a) .* (ts .- 1))'
	(m::DogsM1)(θ) = bernoulli_log_sum(m.d.Y, dogs_logp(m, θ, obs_trials(m.d)))
	dogs_p(m::DogsM1, θ) = repeat(exp.(dogs_logp(m, θ, 1:m.d.T)), m.d.J)
	dogs_gq(m::DogsM1, θ) = NamedTuple()
	t_dogs_m1 = as((a = as(Real, 0, 1),))
end;

# ╔═╡ 1b2399f2-e61e-43cc-8189-de0815e42adb
md"""
**Model 2**, the two-parameter logarithmic model of Bush and Mosteller, ``\Pr(\text{shock}) = a^{x_{1jt}} b^{x_{2jt}}`` with ``x_1`` and ``x_2`` the numbers of previous shocks and avoidances, uniform priors.

###### The Stan program (`stan_dogs_m2`):
```stan
data {
  int<lower=1> J;
  int<lower=2> T;
  array[J, T] int<lower=0, upper=1> y;   // 1 = shock; trial 1 is always a shock
  int<lower=1, upper=T> T_obs;            // trials 2..T_obs are in the likelihood
}
transformed data {
  matrix[J, T] prev_shock;                // shocks before trial t
  matrix[J, T] prev_avoid;                // avoidances before trial t
  for (j in 1:J) {
    prev_shock[j, 1] = 0;
    prev_avoid[j, 1] = 0;
    for (t in 2:T) {
      prev_shock[j, t] = prev_shock[j, t - 1] + y[j, t - 1];
      prev_avoid[j, t] = prev_avoid[j, t - 1] + 1 - y[j, t - 1];
    }
  }
  real tbar = 13.5;                       // mean of trials 2..25, to center time as brms does
}
parameters {
  real<lower=0, upper=1> a;
  real<lower=0, upper=1> b;
}
transformed parameters {
  matrix[J, T] p;
  for (j in 1:J) for (t in 1:T) p[j, t] = a^prev_shock[j, t] * b^prev_avoid[j, t];
}
model {
  for (j in 1:J) y[j, 2:T_obs] ~ bernoulli(p[j, 2:T_obs]);
}
generated quantities {
  matrix[J, T - 1] log_lik;
  array[J, T] int y_rep;
  for (j in 1:J) {
    real ps = 0;
    real pa = 0;
    y_rep[j, 1] = 1;
    for (t in 2:T) {
      log_lik[j, t - 1] = bernoulli_lpmf(y[j, t] | p[j, t]);
      ps += y_rep[j, t - 1];
      pa += 1 - y_rep[j, t - 1];
      y_rep[j, t] = bernoulli_rng(a^ps * b^pa);
    }
  }
}
```
###### The DynamicHMC translation: ``\log p = x_1 \log a + x_2 \log b``; `y_rep` is simulated trial by trial with `simulate_dogs`, as in the generated quantities.
"""

# ╔═╡ b19682df-ca73-4098-81d2-a15a0629c733
begin
	struct DogsM2
		d::DogsData
	end
	dogs_logp(m::DogsM2, θ, ts) = log(θ.a) .* m.d.PS[:, ts] .+ log(θ.b) .* m.d.PA[:, ts]
	(m::DogsM2)(θ) = bernoulli_log_sum(m.d.Y, dogs_logp(m, θ, obs_trials(m.d)))
	dogs_p(m::DogsM2, θ) = exp.(dogs_logp(m, θ, 1:m.d.T))
	dogs_gq(m::DogsM2, θ) = NamedTuple()
	dogs_yrep(m::DogsM2, θ, p, rng) = simulate_dogs(fill(θ.a, m.d.J), fill(θ.b, m.d.J), m.d.T; rng)
	t_dogs_m2 = as((a = as(Real, 0, 1), b = as(Real, 0, 1)))
end;

# ╔═╡ 0d2141a3-e147-40a3-869f-24d0cba61e76
md"""
**Model 3**, hierarchical one-parameter logarithmic model: ``\text{logit}(a_j) \sim \text{normal}(\mu, \sigma)``.

###### The Stan program (`stan_dogs_m3`):
```stan
data {
  int<lower=1> J;
  int<lower=2> T;
  array[J, T] int<lower=0, upper=1> y;   // 1 = shock; trial 1 is always a shock
  int<lower=1, upper=T> T_obs;            // trials 2..T_obs are in the likelihood
}
transformed data {
  matrix[J, T] prev_shock;                // shocks before trial t
  matrix[J, T] prev_avoid;                // avoidances before trial t
  for (j in 1:J) {
    prev_shock[j, 1] = 0;
    prev_avoid[j, 1] = 0;
    for (t in 2:T) {
      prev_shock[j, t] = prev_shock[j, t - 1] + y[j, t - 1];
      prev_avoid[j, t] = prev_avoid[j, t - 1] + 1 - y[j, t - 1];
    }
  }
  real tbar = 13.5;                       // mean of trials 2..25, to center time as brms does
}
parameters {
  real mu_logit_a;
  real<lower=0> sigma_logit_a;
  vector<offset=mu_logit_a, multiplier=sigma_logit_a>[J] logit_a;
}
transformed parameters {
  vector[J] a = inv_logit(logit_a);
  matrix[J, T] p;
  for (j in 1:J) for (t in 1:T) p[j, t] = a[j]^(t - 1);
}
model {
  mu_logit_a ~ student_t(3, 0, 2.5);
  sigma_logit_a ~ student_t(3, 0, 2.5);
  logit_a ~ normal(mu_logit_a, sigma_logit_a);
  for (j in 1:J) y[j, 2:T_obs] ~ bernoulli(p[j, 2:T_obs]);
}
generated quantities {
  matrix[J, T - 1] log_lik;
  array[J, T] int y_rep;
  for (j in 1:J) {
    y_rep[j, 1] = 1;
    for (t in 2:T) {
      log_lik[j, t - 1] = bernoulli_lpmf(y[j, t] | p[j, t]);
      y_rep[j, t] = bernoulli_rng(p[j, t]);
    }
  }
}
```
###### The DynamicHMC translation: Stan's `offset`/`multiplier` is the non-centered parameterization, so the sampler works with ``z_j = (\text{logit}(a_j) - \mu) / \sigma \sim \text{normal}(0, 1)`` (the same density on the unconstrained scale) and `logit_a` and `a` are computed from the draws. ``\log a_j = -\log(1 + e^{-\text{logit}(a_j)})``. Sampled with `ad = :ReverseDiff`.
"""

# ╔═╡ c4f4f547-a5cc-4083-a12d-e499024d8b24
begin
	struct DogsM3
		d::DogsData
	end
	function dogs_logp(m::DogsM3, θ, ts)
		logit_a = θ.mu_logit_a .+ θ.sigma_logit_a .* θ.z
		(.-log1pexp.(.-logit_a)) .* (ts .- 1)'
	end
	(m::DogsM3)(θ) = student_t3_lpdf(θ.mu_logit_a, 2.5) + student_t3_lpdf(θ.sigma_logit_a, 2.5) -
		dot(θ.z, θ.z) / 2 + bernoulli_log_sum(m.d.Y, dogs_logp(m, θ, obs_trials(m.d)))
	dogs_p(m::DogsM3, θ) = exp.(dogs_logp(m, θ, 1:m.d.T))
	function dogs_gq(m::DogsM3, θ)
		logit_a = θ.mu_logit_a .+ θ.sigma_logit_a .* θ.z
		(logit_a = logit_a, a = logistic.(logit_a))
	end
	t_dogs_m3(J) = as((mu_logit_a = asℝ, sigma_logit_a = asℝ₊, z = as(Vector, J)))
end;

# ╔═╡ e029e0cc-a1e2-423c-b3f7-ad4d433ff246
md"""
**Model 4**, hierarchical two-parameter logarithmic model: ``(\text{logit}(a_j), \text{logit}(b_j))`` bivariate normal with ``t_3(0, 2.5)`` priors on the means, ``t_3^+(0, 2.5)`` on the scales and LKJ(1), non-centered. The book's `dogs_5.stan` computes `z * diag_pre_multiply(sigma, L)`, which gives the rows the covariance ``L^T \text{diag}(\sigma^2) L`` instead of ``\text{diag}(\sigma) L L^T \text{diag}(\sigma)``; here the product is transposed, so that `sigma_logit_ab` and `rho_logit_ab` are the scales and the correlation.

###### The Stan program (`stan_dogs_m4`):
```stan
data {
  int<lower=1> J;
  int<lower=2> T;
  array[J, T] int<lower=0, upper=1> y;   // 1 = shock; trial 1 is always a shock
  int<lower=1, upper=T> T_obs;            // trials 2..T_obs are in the likelihood
}
transformed data {
  matrix[J, T] prev_shock;                // shocks before trial t
  matrix[J, T] prev_avoid;                // avoidances before trial t
  for (j in 1:J) {
    prev_shock[j, 1] = 0;
    prev_avoid[j, 1] = 0;
    for (t in 2:T) {
      prev_shock[j, t] = prev_shock[j, t - 1] + y[j, t - 1];
      prev_avoid[j, t] = prev_avoid[j, t - 1] + 1 - y[j, t - 1];
    }
  }
  real tbar = 13.5;                       // mean of trials 2..25, to center time as brms does
}
parameters {
  vector[2] mu_logit_ab;
  vector<lower=0>[2] sigma_logit_ab;
  cholesky_factor_corr[2] L_logit_ab;
  matrix[J, 2] z;
}
transformed parameters {
  matrix[J, 2] logit_ab = rep_vector(1, J) * mu_logit_ab' + z * diag_pre_multiply(sigma_logit_ab, L_logit_ab)';
  vector[J] a = inv_logit(logit_ab[, 1]);
  vector[J] b = inv_logit(logit_ab[, 2]);
  matrix[J, T] p;
  for (j in 1:J) for (t in 1:T) p[j, t] = a[j]^prev_shock[j, t] * b[j]^prev_avoid[j, t];
  real lprior = student_t_lpdf(mu_logit_ab | 3, 0, 2.5) + student_t_lpdf(sigma_logit_ab | 3, 0, 2.5)
                + lkj_corr_cholesky_lpdf(L_logit_ab | 1);
}
model {
  target += lprior;
  to_vector(z) ~ std_normal();
  for (j in 1:J) y[j, 2:T_obs] ~ bernoulli(p[j, 2:T_obs]);
}
generated quantities {
  real rho_logit_ab = L_logit_ab[2, 1];
  matrix[J, T - 1] log_lik;
  array[J, T] int y_rep;
  for (j in 1:J) {
    real ps = 0;
    real pa = 0;
    y_rep[j, 1] = 1;
    for (t in 2:T) {
      log_lik[j, t - 1] = bernoulli_lpmf(y[j, t] | p[j, t]);
      ps += y_rep[j, t - 1];
      pa += 1 - y_rep[j, t - 1];
      y_rep[j, t] = bernoulli_rng(a[j]^ps * b[j]^pa);
    }
  }
}
```
###### The DynamicHMC translation: with ``L = U^T`` (`U = CorrCholeskyFactor(2)`), `z * diag_pre_multiply(sigma, L)'` is `z * U * Diagonal(sigma)`, written out per column. Sampled with `ad = :ReverseDiff`.
"""

# ╔═╡ 7d14be75-a2df-43ef-b31c-fdd842548326
begin
	struct DogsM4
		d::DogsData
	end
	function dogs_logit_ab(m::DogsM4, θ)
		(; mu_logit_ab, sigma_logit_ab, U, z) = θ
		logit_a = mu_logit_ab[1] .+ sigma_logit_ab[1] .* z[:, 1]
		logit_b = mu_logit_ab[2] .+ sigma_logit_ab[2] .* (U[1, 2] .* z[:, 1] .+ U[2, 2] .* z[:, 2])
		(logit_a, logit_b)
	end
	function dogs_logp(m::DogsM4, θ, ts)
		logit_a, logit_b = dogs_logit_ab(m, θ)
		(.-log1pexp.(.-logit_a)) .* m.d.PS[:, ts] .+ (.-log1pexp.(.-logit_b)) .* m.d.PA[:, ts]
	end
	dogs_lprior(m::DogsM4, θ) = sum(x -> student_t3_lpdf(x, 2.5), θ.mu_logit_ab) +
		sum(x -> student_t3_lpdf(x, 2.5), θ.sigma_logit_ab) + log(1 / 2)
	(m::DogsM4)(θ) = dogs_lprior(m, θ) - dot(θ.z, θ.z) / 2 +
		bernoulli_log_sum(m.d.Y, dogs_logp(m, θ, obs_trials(m.d)))
	dogs_p(m::DogsM4, θ) = exp.(dogs_logp(m, θ, 1:m.d.T))
	function dogs_gq(m::DogsM4, θ)
		logit_a, logit_b = dogs_logit_ab(m, θ)
		(rho_logit_ab = θ.U[1, 2], a = logistic.(logit_a), b = logistic.(logit_b), lprior = dogs_lprior(m, θ))
	end
	function dogs_yrep(m::DogsM4, θ, p, rng)
		logit_a, logit_b = dogs_logit_ab(m, θ)
		simulate_dogs(logistic.(logit_a), logistic.(logit_b), m.d.T; rng)
	end
	t_dogs_m4(J) = as((mu_logit_ab = as(Vector, 2), sigma_logit_ab = as(Vector, asℝ₊, 2),
		U = CorrCholeskyFactor(2), z = as(Array, J, 2)))
end;

# ╔═╡ f1bd7e86-edb1-47b7-80c9-d4654d1227f0
md" ###### Sampling: the small models with ForwardDiff, the hierarchical ones with ReverseDiff (Stan's `seed = 1234` becomes `Xoshiro(1234)`)."

# ╔═╡ 2adc1113-b25d-4ec1-b21a-0e402b687a17
begin
	r_m0 = dhmc_sample(DogsM0(dogs), t_dogs_m0; rng = Xoshiro(1234))
	r_m0h = dhmc_sample(DogsM0h(dogs), t_dogs_m0h(J); rng = Xoshiro(1234), ad = :ReverseDiff)
	r_m1 = dhmc_sample(DogsM1(dogs), t_dogs_m1; rng = Xoshiro(1234))
	r_m2 = dhmc_sample(DogsM2(dogs), t_dogs_m2; rng = Xoshiro(1234))
	r_m3 = dhmc_sample(DogsM3(dogs), t_dogs_m3(J); rng = Xoshiro(1234), ad = :ReverseDiff)
	r_m4 = dhmc_sample(DogsM4(dogs), t_dogs_m4(J); rng = Xoshiro(1234), ad = :ReverseDiff)
end;

# ╔═╡ 48ed25a2-b510-47e3-8424-00090488d4b7
[n => tree_summary(r) for (n, r) in ["m0" => r_m0, "m0h" => r_m0h, "m1" => r_m1, "m2" => r_m2, "m3" => r_m3, "m4" => r_m4]]

# ╔═╡ c5446279-587d-489c-bd82-81561d2b1ae7
begin
	post_m0 = dogs_post(r_m0, DogsM0(dogs))
	post_m0h = dogs_post(r_m0h, DogsM0h(dogs))
	post_m1 = dogs_post(r_m1, DogsM1(dogs))
	post_m2 = dogs_post(r_m2, DogsM2(dogs))
	post_m3 = dogs_post(r_m3, DogsM3(dogs))
	post_m4 = dogs_post(r_m4, DogsM4(dogs))
end;

# ╔═╡ 52642cac-8e73-47ea-86a5-1eea1e3052e4
DataFrame([(parameter = v, mean = mean(p[:, v]), sd = std(p[:, v]), q025 = quantile(p[:, v], 0.025), q975 = quantile(p[:, v], 0.975))
	for (v, p) in [("alpha", post_m0), ("beta", post_m0), ("a", post_m1), ("a", post_m2), ("b", post_m2), ("mu_logit_a", post_m3),
		("sigma_logit_a", post_m3), ("mu_logit_ab.1", post_m4), ("mu_logit_ab.2", post_m4), ("sigma_logit_ab.1", post_m4),
		("sigma_logit_ab.2", post_m4), ("rho_logit_ab", post_m4)]])

# ╔═╡ 9f7d0689-4231-40b1-b287-1b68e0f4742b
md"
The book: ``\hat\alpha = 2.18 \pm 0.23``, ``\hat\beta = -0.28 \pm 0.02`` for model 0 (rows 1-2), and ``(\hat a, \hat b) = (0.92 \pm 0.01, 0.79 \pm 0.02)`` for model 2, the estimates of Bush and Mosteller: each shock reduces the probability of a future shock by 8%, each avoidance by 21%.

#### Figure 21.4: the real dogs (top) and five posterior predictive simulations from each model.
"

# ╔═╡ b98c8162-ee55-4e1a-b8b9-9fde8e16dfea
let
	models = [("Model 0: logit", post_m0), ("Model 0h: hier. logit", post_m0h), ("Model 1: 1-par log", post_m1),
		("Model 2: 2-par log", post_m2), ("Model 3: hier. 1-par log", post_m3), ("Model 4: hier. 2-par log", post_m4)]
	f = Figure(; size = (1100, 1250))
	plot_dogs!(Axis(f[1, 2]; title = "Real dogs"), shock)
	for (r, (label, post)) in enumerate(models)
		Y = yrep_array(post, J, T)
		Label(f[r + 1, 1], label; tellheight = false, width = 130)
		for (c, s) in enumerate((1, 801, 1601, 2401, 3201))
			plot_dogs!(Axis(f[r + 1, c + 1]), Y[s, :, :])
		end
	end
	f
end

# ╔═╡ 1a9db5a3-1916-4aed-af28-b28a1688ac95
md"
### PSIS-LOO comparisons
"

# ╔═╡ a77f1321-d5d9-4db5-b2fd-b6b05c8ee49d
begin
	loos = Dict(n => psisloo(loglik_matrix(p, J, T))[2] for (n, p) in
		["bfit_0" => post_m0, "bfit_0h" => post_m0h, "bfit_1" => post_m1, "bfit_2" => post_m2, "bfit_3" => post_m3, "bfit_4" => post_m4])
	max_k = Dict(n => maximum(psisloo(loglik_matrix(p, J, T))[3]) for (n, p) in ["bfit_0h" => post_m0h, "bfit_4" => post_m4])
	(max_k = max_k, all = loo_compare([n => loos[n] for n in ["bfit_0h", "bfit_4", "bfit_2", "bfit_3", "bfit_0", "bfit_1"]]))
end

# ╔═╡ 37f264ee-3bb4-4dff-a198-f58303195c9e
vcat([loo_compare(["bfit_0h" => loos["bfit_0h"], m => loos[m]]) for m in ("bfit_0", "bfit_2", "bfit_4")]...)

# ╔═╡ 124eb14f-4dc2-458c-af1b-4b604559ea8e
md"
The book: bfit_0 ``-12.2`` (se 5.7), bfit_2 ``-4.4`` (4.3) and bfit_4 ``-3.5`` (3.1), each relative to the hierarchical logistic regression bfit_0h; here ``-11.9`` (5.5), ``-3.8`` (4.1) and ``-3.0`` (3.0), as in the CmdStan notebook (``-12.0``, ``-3.9``, ``-3.0``).

Allowing the logistic regression to vary by dog clearly helps: some dogs learn faster than others. The two-parameter logarithmic model predicts about as well as the hierarchical logistic regression, and making it hierarchical does not improve it: the counts of previous shocks and avoidances already carry information on each dog's behavior. The one-parameter models are worse.
"

# ╔═╡ a0bea3a6-f796-4192-8398-24b841494b13
md" ### Comparison with Stan.

###### The six Stan programs, run with CmdStan.jl, and both posteriors side by side for the parameters and the transformed parameters and generated quantities that are not per trial. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 4be4b6aa-8a5a-462d-98b4-f46b75f4dfff
stan_dogs_m0 = "
data {
  int<lower=1> J;
  int<lower=2> T;
  array[J, T] int<lower=0, upper=1> y;   // 1 = shock; trial 1 is always a shock
  int<lower=1, upper=T> T_obs;            // trials 2..T_obs are in the likelihood
}
transformed data {
  matrix[J, T] prev_shock;                // shocks before trial t
  matrix[J, T] prev_avoid;                // avoidances before trial t
  for (j in 1:J) {
    prev_shock[j, 1] = 0;
    prev_avoid[j, 1] = 0;
    for (t in 2:T) {
      prev_shock[j, t] = prev_shock[j, t - 1] + y[j, t - 1];
      prev_avoid[j, t] = prev_avoid[j, t - 1] + 1 - y[j, t - 1];
    }
  }
  real tbar = 13.5;                       // mean of trials 2..25, to center time as brms does
}
parameters {
  real Intercept;
  real beta;
}
transformed parameters {
  matrix[J, T] p;
  for (j in 1:J) for (t in 1:T) p[j, t] = inv_logit(Intercept + beta * (t - tbar));
}
model {
  Intercept ~ student_t(3, 0, 2.5);
  beta ~ normal(0, 1);
  for (j in 1:J) y[j, 2:T_obs] ~ bernoulli(p[j, 2:T_obs]);
}
generated quantities {
  real alpha = Intercept - beta * tbar;
  matrix[J, T - 1] log_lik;
  array[J, T] int y_rep;
  for (j in 1:J) {
    y_rep[j, 1] = 1;
    for (t in 2:T) {
      log_lik[j, t - 1] = bernoulli_lpmf(y[j, t] | p[j, t]);
      y_rep[j, t] = bernoulli_rng(p[j, t]);
    }
  }
}
";

# ╔═╡ 30c0110f-3cde-4b54-8a43-f469b59f6431
stan_dogs_m0h = "
data {
  int<lower=1> J;
  int<lower=2> T;
  array[J, T] int<lower=0, upper=1> y;   // 1 = shock; trial 1 is always a shock
  int<lower=1, upper=T> T_obs;            // trials 2..T_obs are in the likelihood
}
transformed data {
  matrix[J, T] prev_shock;                // shocks before trial t
  matrix[J, T] prev_avoid;                // avoidances before trial t
  for (j in 1:J) {
    prev_shock[j, 1] = 0;
    prev_avoid[j, 1] = 0;
    for (t in 2:T) {
      prev_shock[j, t] = prev_shock[j, t - 1] + y[j, t - 1];
      prev_avoid[j, t] = prev_avoid[j, t - 1] + 1 - y[j, t - 1];
    }
  }
  real tbar = 13.5;                       // mean of trials 2..25, to center time as brms does
}
parameters {
  real Intercept;
  real beta;
  vector<lower=0>[2] sd_dog;
  cholesky_factor_corr[2] L;
  matrix[2, J] z;
}
transformed parameters {
  matrix[J, 2] r = (diag_pre_multiply(sd_dog, L) * z)';
  matrix[J, T] p;
  for (j in 1:J) for (t in 1:T) p[j, t] = inv_logit(Intercept + r[j, 1] + (beta + r[j, 2]) * (t - tbar));
  real lprior = student_t_lpdf(Intercept | 3, 0, 2.5) + normal_lpdf(beta | 0, 1)
                + student_t_lpdf(sd_dog | 3, 0, 2.5) + lkj_corr_cholesky_lpdf(L | 1);
}
model {
  target += lprior;
  to_vector(z) ~ std_normal();
  for (j in 1:J) y[j, 2:T_obs] ~ bernoulli(p[j, 2:T_obs]);
}
generated quantities {
  real cor_dog = L[2, 1];
  matrix[J, T - 1] log_lik;
  array[J, T] int y_rep;
  for (j in 1:J) {
    y_rep[j, 1] = 1;
    for (t in 2:T) {
      log_lik[j, t - 1] = bernoulli_lpmf(y[j, t] | p[j, t]);
      y_rep[j, t] = bernoulli_rng(p[j, t]);
    }
  }
}
";

# ╔═╡ ec6e98db-40a1-4eaf-9035-08c15d48ee5b
stan_dogs_m1 = "
data {
  int<lower=1> J;
  int<lower=2> T;
  array[J, T] int<lower=0, upper=1> y;   // 1 = shock; trial 1 is always a shock
  int<lower=1, upper=T> T_obs;            // trials 2..T_obs are in the likelihood
}
transformed data {
  matrix[J, T] prev_shock;                // shocks before trial t
  matrix[J, T] prev_avoid;                // avoidances before trial t
  for (j in 1:J) {
    prev_shock[j, 1] = 0;
    prev_avoid[j, 1] = 0;
    for (t in 2:T) {
      prev_shock[j, t] = prev_shock[j, t - 1] + y[j, t - 1];
      prev_avoid[j, t] = prev_avoid[j, t - 1] + 1 - y[j, t - 1];
    }
  }
  real tbar = 13.5;                       // mean of trials 2..25, to center time as brms does
}
parameters {
  real<lower=0, upper=1> a;
}
transformed parameters {
  matrix[J, T] p;
  for (j in 1:J) for (t in 1:T) p[j, t] = a^(t - 1);
}
model {
  for (j in 1:J) y[j, 2:T_obs] ~ bernoulli(p[j, 2:T_obs]);
}
generated quantities {
  matrix[J, T - 1] log_lik;
  array[J, T] int y_rep;
  for (j in 1:J) {
    y_rep[j, 1] = 1;
    for (t in 2:T) {
      log_lik[j, t - 1] = bernoulli_lpmf(y[j, t] | p[j, t]);
      y_rep[j, t] = bernoulli_rng(p[j, t]);
    }
  }
}
";

# ╔═╡ 9e056f1f-c932-4eca-9137-81e5904fb20b
stan_dogs_m2 = "
data {
  int<lower=1> J;
  int<lower=2> T;
  array[J, T] int<lower=0, upper=1> y;   // 1 = shock; trial 1 is always a shock
  int<lower=1, upper=T> T_obs;            // trials 2..T_obs are in the likelihood
}
transformed data {
  matrix[J, T] prev_shock;                // shocks before trial t
  matrix[J, T] prev_avoid;                // avoidances before trial t
  for (j in 1:J) {
    prev_shock[j, 1] = 0;
    prev_avoid[j, 1] = 0;
    for (t in 2:T) {
      prev_shock[j, t] = prev_shock[j, t - 1] + y[j, t - 1];
      prev_avoid[j, t] = prev_avoid[j, t - 1] + 1 - y[j, t - 1];
    }
  }
  real tbar = 13.5;                       // mean of trials 2..25, to center time as brms does
}
parameters {
  real<lower=0, upper=1> a;
  real<lower=0, upper=1> b;
}
transformed parameters {
  matrix[J, T] p;
  for (j in 1:J) for (t in 1:T) p[j, t] = a^prev_shock[j, t] * b^prev_avoid[j, t];
}
model {
  for (j in 1:J) y[j, 2:T_obs] ~ bernoulli(p[j, 2:T_obs]);
}
generated quantities {
  matrix[J, T - 1] log_lik;
  array[J, T] int y_rep;
  for (j in 1:J) {
    real ps = 0;
    real pa = 0;
    y_rep[j, 1] = 1;
    for (t in 2:T) {
      log_lik[j, t - 1] = bernoulli_lpmf(y[j, t] | p[j, t]);
      ps += y_rep[j, t - 1];
      pa += 1 - y_rep[j, t - 1];
      y_rep[j, t] = bernoulli_rng(a^ps * b^pa);
    }
  }
}
";

# ╔═╡ ab3e2250-2691-4f46-b1e1-ef30fa8455e8
stan_dogs_m3 = "
data {
  int<lower=1> J;
  int<lower=2> T;
  array[J, T] int<lower=0, upper=1> y;   // 1 = shock; trial 1 is always a shock
  int<lower=1, upper=T> T_obs;            // trials 2..T_obs are in the likelihood
}
transformed data {
  matrix[J, T] prev_shock;                // shocks before trial t
  matrix[J, T] prev_avoid;                // avoidances before trial t
  for (j in 1:J) {
    prev_shock[j, 1] = 0;
    prev_avoid[j, 1] = 0;
    for (t in 2:T) {
      prev_shock[j, t] = prev_shock[j, t - 1] + y[j, t - 1];
      prev_avoid[j, t] = prev_avoid[j, t - 1] + 1 - y[j, t - 1];
    }
  }
  real tbar = 13.5;                       // mean of trials 2..25, to center time as brms does
}
parameters {
  real mu_logit_a;
  real<lower=0> sigma_logit_a;
  vector<offset=mu_logit_a, multiplier=sigma_logit_a>[J] logit_a;
}
transformed parameters {
  vector[J] a = inv_logit(logit_a);
  matrix[J, T] p;
  for (j in 1:J) for (t in 1:T) p[j, t] = a[j]^(t - 1);
}
model {
  mu_logit_a ~ student_t(3, 0, 2.5);
  sigma_logit_a ~ student_t(3, 0, 2.5);
  logit_a ~ normal(mu_logit_a, sigma_logit_a);
  for (j in 1:J) y[j, 2:T_obs] ~ bernoulli(p[j, 2:T_obs]);
}
generated quantities {
  matrix[J, T - 1] log_lik;
  array[J, T] int y_rep;
  for (j in 1:J) {
    y_rep[j, 1] = 1;
    for (t in 2:T) {
      log_lik[j, t - 1] = bernoulli_lpmf(y[j, t] | p[j, t]);
      y_rep[j, t] = bernoulli_rng(p[j, t]);
    }
  }
}
";

# ╔═╡ c0ec2a57-552f-43b0-bb78-e49de7862d84
stan_dogs_m4 = "
data {
  int<lower=1> J;
  int<lower=2> T;
  array[J, T] int<lower=0, upper=1> y;   // 1 = shock; trial 1 is always a shock
  int<lower=1, upper=T> T_obs;            // trials 2..T_obs are in the likelihood
}
transformed data {
  matrix[J, T] prev_shock;                // shocks before trial t
  matrix[J, T] prev_avoid;                // avoidances before trial t
  for (j in 1:J) {
    prev_shock[j, 1] = 0;
    prev_avoid[j, 1] = 0;
    for (t in 2:T) {
      prev_shock[j, t] = prev_shock[j, t - 1] + y[j, t - 1];
      prev_avoid[j, t] = prev_avoid[j, t - 1] + 1 - y[j, t - 1];
    }
  }
  real tbar = 13.5;                       // mean of trials 2..25, to center time as brms does
}
parameters {
  vector[2] mu_logit_ab;
  vector<lower=0>[2] sigma_logit_ab;
  cholesky_factor_corr[2] L_logit_ab;
  matrix[J, 2] z;
}
transformed parameters {
  matrix[J, 2] logit_ab = rep_vector(1, J) * mu_logit_ab' + z * diag_pre_multiply(sigma_logit_ab, L_logit_ab)';
  vector[J] a = inv_logit(logit_ab[, 1]);
  vector[J] b = inv_logit(logit_ab[, 2]);
  matrix[J, T] p;
  for (j in 1:J) for (t in 1:T) p[j, t] = a[j]^prev_shock[j, t] * b[j]^prev_avoid[j, t];
  real lprior = student_t_lpdf(mu_logit_ab | 3, 0, 2.5) + student_t_lpdf(sigma_logit_ab | 3, 0, 2.5)
                + lkj_corr_cholesky_lpdf(L_logit_ab | 1);
}
model {
  target += lprior;
  to_vector(z) ~ std_normal();
  for (j in 1:J) y[j, 2:T_obs] ~ bernoulli(p[j, 2:T_obs]);
}
generated quantities {
  real rho_logit_ab = L_logit_ab[2, 1];
  matrix[J, T - 1] log_lik;
  array[J, T] int y_rep;
  for (j in 1:J) {
    real ps = 0;
    real pa = 0;
    y_rep[j, 1] = 1;
    for (t in 2:T) {
      log_lik[j, t - 1] = bernoulli_lpmf(y[j, t] | p[j, t]);
      ps += y_rep[j, t - 1];
      pa += 1 - y_rep[j, t - 1];
      y_rep[j, t] = bernoulli_rng(a[j]^ps * b[j]^pa);
    }
  }
}
";

# ╔═╡ 4235aa99-5873-4b6c-9943-30a02d0f3c74
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ f0e0baab-d391-4580-900b-7fafbbe95400
if compare_stan
	using CmdStan
end

# ╔═╡ 090925bb-1651-458c-b3f2-71ef46385d20
if compare_stan
	begin
		res_m0 = compare_with_stan("dogs_m0", stan_dogs_m0, dogs_data, post_m0; seed = 1234,
			params = [:Intercept, :beta, :alpha])
		res_m0h = compare_with_stan("dogs_m0h", stan_dogs_m0h, dogs_data, post_m0h; seed = 1234,
			params = [:Intercept, :beta, :sd_dog, :cor_dog, :lprior])
		res_m1 = compare_with_stan("dogs_m1", stan_dogs_m1, dogs_data, post_m1; seed = 1234, params = [:a])
		res_m2 = compare_with_stan("dogs_m2", stan_dogs_m2, dogs_data, post_m2; seed = 1234, params = [:a, :b])
		res_m3 = compare_with_stan("dogs_m3", stan_dogs_m3, dogs_data, post_m3; seed = 1234,
			params = [:mu_logit_a, :sigma_logit_a, :a])
		res_m4 = compare_with_stan("dogs_m4", stan_dogs_m4, dogs_data, post_m4; seed = 1234,
			params = [:mu_logit_ab, :sigma_logit_ab, :rho_logit_ab, :a, :b, :lprior])
		stan_comparison = vcat(res_m0.comparison, res_m0h.comparison, res_m1.comparison, res_m2.comparison,
			res_m3.comparison, res_m4.comparison; cols = :union)
	end
end

# ╔═╡ 7f98b589-2c83-4f30-882e-a042f63d287c
if compare_stan
	(largest_abs_z = maximum(abs, stan_comparison.z), parameter = stan_comparison[argmax(abs.(stan_comparison.z)), [:model, :parameters]])
end

# ╔═╡ 305f8960-8185-41c3-8e14-e9f1600ba45e
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, including Julia's compilation of the model on its first run), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable it built before)."

# ╔═╡ 7a1df71b-b2e6-44c5-9441-0d37bd1e22e4
if compare_stan
	stan_timing = DataFrame([res_m0.timing, res_m0h.timing, res_m1.timing, res_m2.timing, res_m3.timing, res_m4.timing])
end

# ╔═╡ Cell order:
# ╠═470c081f-fe31-4d9f-9bc3-85e08e05c7c6
# ╠═99fc4450-0412-4fd5-9ddf-1496532020e1
# ╠═1c68cf93-2c02-4116-8e0a-befa7b6e7e6d
# ╟─f94edae6-b040-4367-bbcc-2754d9cea009
# ╟─65a89d3b-2dec-484d-9062-6d3f82169059
# ╠═03abe6ad-9e6c-444b-9774-e70fc1ff5309
# ╟─9df95d4e-3e40-42c5-a430-87bf54d896f0
# ╠═3dd8a76e-189f-49b1-8a29-32cea15c8691
# ╠═52cc88df-6414-49f1-8bfb-36ca122cd952
# ╟─9f681228-6a6d-4db6-9aae-4ba0fb8562ce
# ╠═af783b7d-5084-44b0-9eef-802b16b13050
# ╠═1eeacadd-245f-4a3b-a09a-3f936b67dac3
# ╟─3bc65e7a-08d6-49aa-9dd6-f1e876242de9
# ╠═38494094-1c14-4c39-95b6-f228d320064f
# ╟─330a2a5f-3341-4a40-86fc-1abca6df47e2
# ╠═37eadb68-c2ec-4527-bea8-5e40590703fc
# ╟─373f8099-b921-497c-a479-4bb8b716b562
# ╠═fe3139cc-1abd-4d25-8a21-c17b51fa5e66
# ╟─3e677201-bd44-4a08-9b27-8e80963b9933
# ╠═114bf63f-c9ef-4463-91e1-9373d181653f
# ╟─1b2399f2-e61e-43cc-8189-de0815e42adb
# ╠═b19682df-ca73-4098-81d2-a15a0629c733
# ╟─0d2141a3-e147-40a3-869f-24d0cba61e76
# ╠═c4f4f547-a5cc-4083-a12d-e499024d8b24
# ╟─e029e0cc-a1e2-423c-b3f7-ad4d433ff246
# ╠═7d14be75-a2df-43ef-b31c-fdd842548326
# ╟─f1bd7e86-edb1-47b7-80c9-d4654d1227f0
# ╠═2adc1113-b25d-4ec1-b21a-0e402b687a17
# ╠═48ed25a2-b510-47e3-8424-00090488d4b7
# ╠═c5446279-587d-489c-bd82-81561d2b1ae7
# ╠═52642cac-8e73-47ea-86a5-1eea1e3052e4
# ╟─9f7d0689-4231-40b1-b287-1b68e0f4742b
# ╠═b98c8162-ee55-4e1a-b8b9-9fde8e16dfea
# ╟─1a9db5a3-1916-4aed-af28-b28a1688ac95
# ╠═a77f1321-d5d9-4db5-b2fd-b6b05c8ee49d
# ╠═37f264ee-3bb4-4dff-a198-f58303195c9e
# ╟─124eb14f-4dc2-458c-af1b-4b604559ea8e
# ╟─a0bea3a6-f796-4192-8398-24b841494b13
# ╠═4be4b6aa-8a5a-462d-98b4-f46b75f4dfff
# ╠═30c0110f-3cde-4b54-8a43-f469b59f6431
# ╠═ec6e98db-40a1-4eaf-9035-08c15d48ee5b
# ╠═9e056f1f-c932-4eca-9137-81e5904fb20b
# ╠═ab3e2250-2691-4f46-b1e1-ef30fa8455e8
# ╠═c0ec2a57-552f-43b0-bb78-e49de7862d84
# ╠═4235aa99-5873-4b6c-9943-30a02d0f3c74
# ╠═f0e0baab-d391-4580-900b-7fafbbe95400
# ╠═090925bb-1651-458c-b3f2-71ef46385d20
# ╠═7f98b589-2c83-4f30-882e-a042f63d287c
# ╟─305f8960-8185-41c3-8e14-e9f1600ba45e
# ╠═7a1df71b-b2e6-44c5-9441-0d37bd1e22e4
