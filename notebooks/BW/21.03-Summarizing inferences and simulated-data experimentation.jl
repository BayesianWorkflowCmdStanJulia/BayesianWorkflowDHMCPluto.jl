### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 7c655a64-a1d0-4ddb-a525-f590120b03fa
using Pkg

# ╔═╡ bcea68d7-485c-4c46-9fb2-1f5d4b61dc8a
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 274a79f9-c1b2-4daa-bc27-356c88ff526c
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 1bccee7a-c994-47e5-a4de-cfcafb8391b5
md" ## Chapter 21.4-21.5 - Posterior predictive checking, stochastic learning in dogs: summarizing inferences and simulated-data experimentation."

# ╔═╡ 7ad96cc4-24d3-42da-9730-41d567ae7936
md" ##### Set page layout for notebook."

# ╔═╡ b65ca2c5-ce67-4fa1-ad57-9d47594d0a0e
notebook_layout()

# ╔═╡ b21684a3-f076-4135-9cd5-06168492837a
md"""
Sections 21.4 and 21.5 of the book: posterior simulations of the dog parameters of the hierarchical logarithmic model (Figures 21.10, 21.11), the model fitted to data simulated from the hierarchical logistic regression (Figure 21.12), and fits to simulated data with 30 dogs and 25 trials, 50 trials, and 300 dogs (Figures 21.13, 21.14).

In this DynamicHMC.jl version of the notebook each Stan program is shown as Stan code, followed by its DynamicHMC translation (as in notebook 21.01); the Stan programs themselves are run only in the comparison section at the end.
"""

# ╔═╡ 33c995d9-4071-49b7-bf88-812442a98bf6
begin
	dog_lines = filter(!isempty ∘ strip, readlines(bw_datadir("dogs", "dogs.dat"))[3:end])
	# 30 dogs × 25 trials, 1 = shock, 0 = avoidance
	shock = reduce(vcat, [permutedims(Int.(split(l)[2:26] .== "S")) for l in dog_lines])
	J, T = size(shock)
	dogs_data = (J = J, T = T, y = shock, T_obs = T)
	(dogs = J, trials = T, shocks = sum(shock))
end

# ╔═╡ b4e2f620-b876-416a-85af-90256ca5d7a6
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

# ╔═╡ d5ff0d89-69d9-4697-9578-c3188f910839
md"
###### The DynamicHMC models share the data of the Stan programs, including their `transformed data`, in a `DogsData` struct, and `dogs_post` computes Stan's generated quantities from the draws (see notebook 21.01); with `trials = false` it skips the per-trial `p`, `log_lik` and `y_rep`, which the fits to simulated data do not need. `simulate_dogs`, used below to simulate new dogs, is part of this cell (in the CmdStan notebook it is defined with the simulation).
"

# ╔═╡ 8c786099-6832-4fa4-a664-2329a88c2f90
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

# ╔═╡ 5a3d18b0-a642-42d9-a3b3-c640679aef9f
dogs = DogsData(dogs_data);

# ╔═╡ b3f46238-7125-4486-918b-f86087325f5a
md"""
**Model 0h**, hierarchical logistic regression.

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
###### The DynamicHMC translation (as in notebook 21.01): `U = CorrCholeskyFactor(2)` is ``L^T``, `lkj_corr_cholesky_lpdf(L | 1)` is ``\log(1/2)``.
"""

# ╔═╡ e5e13323-8ee8-44e4-8bae-6adbfe0bd703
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

# ╔═╡ 765ca737-9c95-45ce-9a4a-83a7a9323a78
md"""
**Model 4**, hierarchical two-parameter logarithmic model (with the transposed product of `dogs_5.stan`, see notebook 21.01).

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
###### The DynamicHMC translation (as in notebook 21.01):
"""

# ╔═╡ 8e68b730-3816-49b3-9e3f-5926d1a94bb9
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

# ╔═╡ eee7e520-97f6-4252-8a2d-8a9caa747bb6
begin
	r_m0h = dhmc_sample(DogsM0h(dogs), t_dogs_m0h(J); rng = Xoshiro(1234), ad = :ReverseDiff)
	r_m4 = dhmc_sample(DogsM4(dogs), t_dogs_m4(J); rng = Xoshiro(1234), ad = :ReverseDiff)
	post_m0h = dogs_post(r_m0h, DogsM0h(dogs))
	post_m4 = dogs_post(r_m4, DogsM4(dogs))
end;

# ╔═╡ 60dfd6c7-0920-4a79-a81e-82e34e46cd3c
md" #### Figure 21.10: 10 posterior simulations of the parameters ``(a_j, b_j)`` of the 30 dogs."

# ╔═╡ 9d3fc19b-d4e0-4fc1-bcc6-b91f71caa52b
let
	f = Figure(; size = (1100, 480))
	Label(f[0, 1:5], "10 posterior simulations of the parameters of the 30 dogs")
	for (k, s) in enumerate(round.(Int, range(1, nrow(post_m4); length = 10)))
		ax = Axis(f[(k - 1) ÷ 5 + 1, (k - 1) % 5 + 1]; xlabel = "a", ylabel = "b", aspect = 1)
		lines!(ax, [0.55, 1], [0.55, 1]; color = :grey, linewidth = 0.5)
		scatter!(ax, [post_m4[s, "a.$j"] for j in 1:J], [post_m4[s, "b.$j"] for j in 1:J]; color = :black, markersize = 4)
		limits!(ax, 0.55, 1, 0.55, 1)
	end
	f
end

# ╔═╡ 51513624-3f56-488d-8db7-11a38e6e9bf4
md"
The ten graphs look quite different: the hyperparameters are uncertain. The data are consistent with little variation among dogs, or with variation in only one of the two parameters, or in both. For most dogs ``b_j < a_j``: dogs learn more from avoidances than from shocks.

#### Figure 21.11: posterior medians of ``(a_j, b_j)``; it would be a mistake to take these point estimates too seriously.
"

# ╔═╡ 2e8988b5-fb1a-42c1-93e7-37f9a7f41ccd
let
	f = Figure(; size = (450, 450))
	ax = Axis(f[1, 1]; xlabel = "â", ylabel = "b̂", title = "Posterior medians from fitted model", aspect = 1)
	lines!(ax, [0.55, 1], [0.55, 1]; color = :grey, linewidth = 0.5)
	scatter!(ax, [median(post_m4[:, "a.$j"]) for j in 1:J], [median(post_m4[:, "b.$j"]) for j in 1:J]; color = :black, markersize = 6)
	limits!(ax, 0.55, 1, 0.55, 1)
	f
end

# ╔═╡ c62c24ab-5385-487b-9879-6bdc8fb2fad3
md"
### Fitting the model to data simulated from another model

Does ``a \neq b`` mean that dogs learn different amounts from shocks and avoidances? Simulate one dataset from the hierarchical logistic regression (model 0h), which has only one parameter for the change over time per dog, and fit model 4 to it. (The simulated dataset is the first `y_rep` draw of model 0h, so it differs from that of the CmdStan notebook.)

#### Figure 21.12: posterior of the population values ``a = \text{logit}^{-1}(\mu_{\text{logit}(a)})`` and ``b = \text{logit}^{-1}(\mu_{\text{logit}(b)})``, model 4 fitted to the real data and to data simulated from model 0h.
"

# ╔═╡ 57fd35ae-48bb-4c47-9a35-b5dceb458260
begin
	y_sim0h = yrep_array(post_m0h, J, T)[1, :, :]
	sim0h_data = merge(dogs_data, (y = y_sim0h,))
	r_m4_sim = dhmc_sample(DogsM4(DogsData(sim0h_data)), t_dogs_m4(J); rng = Xoshiro(1234), ad = :ReverseDiff)
	post_m4_sim = dogs_post(r_m4_sim, DogsM4(DogsData(sim0h_data)); trials = false)
	let f = Figure(; size = (700, 500))
		for (r, (label, post)) in enumerate([("Model 4: hier. log, fitted to the original data", post_m4),
				("Model 4: hier. log, fitted to Model 0h simulation", post_m4_sim)])
			ax = Axis(f[r, 1]; title = label, yticks = ([1, 2], ["a", "b"]))
			for (k, v) in enumerate(["mu_logit_ab.1", "mu_logit_ab.2"])
				x = logistic.(post[:, v])
				d = kde(x)
				band!(ax, d.x, fill(k, length(d.x)), k .+ 0.8 .* d.density ./ maximum(d.density); color = (:steelblue, 0.6))
			end
			xlims!(ax, 0.65, 0.97)
		end
		f
	end
end

# ╔═╡ e76a20a3-03c9-4bc6-9ca0-3cf22b380dd3
md"
There is no practical difference: the data simulated from the logistic model also give ``b < a``. Time correlates highly with both the number of previous shocks and the number of previous avoidances, so this difference cannot be read as evidence of different learning from shocks and avoidances.

### Fitting the model to data simulated from the same model

Hyperparameters close to the posterior medians of model 4: ``\mu_{\text{logit}(ab)} = (2.4, 1.3)``, ``\sigma_{\text{logit}(ab)} = (0.32, 0.40)``, and correlation 0 (it does not seem reasonable that dogs that learn more from shocks learn less from avoidances). The simulated data are those of the CmdStan notebook (same random numbers).
"

# ╔═╡ 41e6f434-29c2-4075-9c0a-4b0e14d617bf
begin
	rng = Xoshiro(123)
	sim_ab(n) = (logistic.(2.4 .+ 0.32 .* randn(rng, n)), logistic.(1.3 .+ 0.40 .* randn(rng, n)))
	a_true, b_true = sim_ab(30)
	y_new = simulate_dogs(a_true, b_true, 25; rng)
	new_data = (J = 30, T = 25, y = y_new, T_obs = 25)
	r_new = dhmc_sample(DogsM4(DogsData(new_data)), t_dogs_m4(30); rng = Xoshiro(1234), ad = :ReverseDiff)
	post_new = dogs_post(r_new, DogsM4(DogsData(new_data)); trials = false)
end;

# ╔═╡ 60828197-305a-4246-af42-4c2506b41f8f
function calibration_check!(ax, post, a, b)
	lines!(ax, [0.55, 1], [0.55, 1]; color = :grey, linewidth = 0.5)
	for (v, truth, color) in [("a", a, :blue), ("b", b, :red)]
		for j in eachindex(truth)
			x = post[:, "$v.$j"]
			lines!(ax, [quantile(x, 0.25), quantile(x, 0.75)], [truth[j], truth[j]]; color, linewidth = 0.7)
		end
		scatter!(ax, [median(post[:, "$v.$j"]) for j in eachindex(truth)], truth; color, markersize = 5)
	end
	limits!(ax, 0.55, 1, 0.55, 1)
	ax
end;

# ╔═╡ 338ab446-1cc9-4289-baa6-a72288076d84
md" #### Figure 21.13: (a) simulated parameters, (b) simulated data, (c) true values against posterior medians and 50% intervals (blue ``a_j``, red ``b_j``)."

# ╔═╡ 6ad9b60b-a7ad-4d7d-bf1d-bdf556aa0c5d
let f = Figure(; size = (1100, 400))
	ax = Axis(f[1, 1]; xlabel = "a", ylabel = "b", title = "Simulated parameters", aspect = 1)
	lines!(ax, [0.55, 1], [0.55, 1]; color = :grey, linewidth = 0.5)
	scatter!(ax, a_true, b_true; color = :black, markersize = 5)
	limits!(ax, 0.55, 1, 0.55, 1)
	plot_dogs!(Axis(f[1, 2]; title = "Simulated data"), y_new)
	calibration_check!(Axis(f[1, 3]; xlabel = "Posterior inference", ylabel = "True parameter value",
		title = "Calibration check of posterior intervals", aspect = 1), post_new, a_true, b_true)
	f
end

# ╔═╡ 59a60fe8-4def-4f2b-b147-c8351737b2a4
coverage_50 = (coverage_50_a = mean([quantile(post_new[:, "a.$j"], 0.25) <= a_true[j] <= quantile(post_new[:, "a.$j"], 0.75) for j in 1:30]),
 coverage_50_b = mean([quantile(post_new[:, "b.$j"], 0.25) <= b_true[j] <= quantile(post_new[:, "b.$j"], 0.75) for j in 1:30]))

# ╔═╡ 1d06f8b9-d043-42a4-a25d-ee7ece05839d
md"
The estimates are close to the true values, but the posterior medians are pooled strongly: 25 trials are not enough to tell the dogs apart. The book finds about half of the 50% intervals containing the true values; in this simulation (the same data as in the CmdStan notebook) it is 30% for ``a`` and a third for ``b``, as with Stan. With one dataset of 30 dogs, whose parameters are also correlated through the shared hyperparameters, the coverage of a single check varies a lot; to really check the fitting procedure the simulation would have to be repeated many times (as in Chapter 14).

#### Figure 21.14: the same dogs with 50 trials.
"

# ╔═╡ 4f225d95-610b-471d-bedf-1ffb0de30fa6
begin
	y_50 = simulate_dogs(a_true, b_true, 50; rng)
	data_50 = (J = 30, T = 50, y = y_50, T_obs = 50)
	r_50 = dhmc_sample(DogsM4(DogsData(data_50)), t_dogs_m4(30); rng = Xoshiro(1234), ad = :ReverseDiff)
	post_50 = dogs_post(r_50, DogsM4(DogsData(data_50)); trials = false)
	let f = Figure(; size = (800, 400))
		plot_dogs!(Axis(f[1, 1]; title = "Simulated data: 50 trials"), y_50)
		calibration_check!(Axis(f[1, 2]; xlabel = "Posterior inference", ylabel = "True parameter value",
			title = "Calibration check based on 50 trials", aspect = 1), post_50, a_true, b_true)
		f
	end
end

# ╔═╡ f0684d50-4c6f-49f0-a220-aecb9f10c88c
md"
No better: trials 26-50 are almost all avoidances and carry essentially no information, so there is an inherent limit to what can be learned about each dog.

### 300 dogs

###### With 605 parameters and 7200 observations this is the largest fit of the chapter; it uses ReverseDiff with a compiled tape, as the other hierarchical fits.
"

# ╔═╡ 2e987104-1fe9-40db-b059-bfbe4bccfd7e
begin
	a_300, b_300 = sim_ab(300)
	y_300 = simulate_dogs(a_300, b_300, 25; rng)
	data_300 = (J = 300, T = 25, y = y_300, T_obs = 25)
	r_300 = dhmc_sample(DogsM4(DogsData(data_300)), t_dogs_m4(300); rng = Xoshiro(1234), ad = :ReverseDiff)
	post_300 = dogs_post(r_300, DogsM4(DogsData(data_300)); trials = false)
	(true_a12 = round.(a_300[1:2]; digits = 2), true_b12 = round.(b_300[1:2]; digits = 2),
	 summary = DataFrame([(variable = v, mean = mean(post_300[:, v]), sd = std(post_300[:, v]), q05 = quantile(post_300[:, v], 0.05), q95 = quantile(post_300[:, v], 0.95))
		for v in ["mu_logit_ab.1", "mu_logit_ab.2", "sigma_logit_ab.1", "sigma_logit_ab.2", "rho_logit_ab", "a.1", "a.2", "b.1", "b.2"]]))
end

# ╔═╡ e168055e-b2bb-4dd5-9435-37ad915ff5fc
["m0h" => tree_summary(r_m0h), "m4" => tree_summary(r_m4), "m4 on m0h simulation" => tree_summary(r_m4_sim),
	"m4, 30 new dogs" => tree_summary(r_new), "m4, 50 trials" => tree_summary(r_50), "m4, 300 dogs" => tree_summary(r_300)]

# ╔═╡ 3383eba5-dfd0-4995-b6b2-f8b7ffc253b1
md"
The book (for its simulation): ``\mu = (2.40, 1.28)`` with sd 0.06 and 0.05, ``\sigma = (0.30, 0.40)``, and a correlation of ``-0.02`` with 90% interval ``(-0.39, 0.45)``. Here (true values ``\mu = (2.4, 1.3)``, ``\sigma = (0.32, 0.40)``, correlation 0): ``\mu = (2.35, 1.21)`` with sd 0.06 and 0.05, ``\sigma = (0.33, 0.42)`` and a correlation of 0.17 with 90% interval ``(-0.35, 0.79)``. With 300 dogs the population means and scales are estimated precisely (the 90% interval of ``\mu_{\text{logit}(b)}``, ``(1.13, 1.30)``, just reaches the true 1.3; with Stan it just misses it), the individual dogs are not, and even 300 dogs are not enough to identify the correlation (true value 0).
"

# ╔═╡ d1f11f85-d732-4604-996f-101dbc7f47c1
md" ### Comparison with Stan.

###### The two Stan programs, run with CmdStan.jl on the same six datasets, and both posteriors side by side for the parameters and the transformed parameters and generated quantities that are not per trial (for 300 dogs only the first two dogs). The largest difference, ``z \approx 0.10`` for `sigma_logit_ab.2` of the fit to the model 0h simulation, is Monte Carlo error: the scales have a bulk ESS of the order of 1000 (about 900 for this one in the fit to the real data), so the difference of two independent estimates of a mean has a standard deviation of about 0.05 posterior sds. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ ea97d0a7-3d42-446e-bbe4-82b0c7d37843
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

# ╔═╡ d970d12b-6f65-43c6-9b84-cc01c0196ac5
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

# ╔═╡ 1dc7a2cf-ced6-4515-833d-049624f102e9
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 1e8d7ae4-d574-4818-8e9d-f4dec3198a58
if compare_stan
	using CmdStan
end

# ╔═╡ c81f052d-0378-425c-bb90-1c3be6e533b2
if compare_stan
	begin
		pars_m4 = [:mu_logit_ab, :sigma_logit_ab, :rho_logit_ab, :a, :b]
		res_m0h = compare_with_stan("dogs_m0h", stan_dogs_m0h, dogs_data, post_m0h; seed = 1234,
			params = [:Intercept, :beta, :sd_dog, :cor_dog, :lprior])
		res_m4 = compare_with_stan("dogs_m4", stan_dogs_m4, dogs_data, post_m4; seed = 1234, params = [pars_m4; :lprior])
		res_m4_sim = compare_with_stan("dogs_m4 sim0h", stan_dogs_m4, sim0h_data, post_m4_sim; seed = 1234, params = pars_m4)
		res_new = compare_with_stan("dogs_m4 new dogs", stan_dogs_m4, new_data, post_new; seed = 1234, params = pars_m4)
		res_50 = compare_with_stan("dogs_m4 50 trials", stan_dogs_m4, data_50, post_50; seed = 1234, params = pars_m4)
		res_300 = compare_with_stan("dogs_m4 300 dogs", stan_dogs_m4, data_300, post_300; seed = 1234,
			params = [:mu_logit_ab, :sigma_logit_ab, :rho_logit_ab, "a.1", "a.2", "b.1", "b.2"])
		stan_comparison = vcat(res_m0h.comparison, res_m4.comparison, res_m4_sim.comparison, res_new.comparison,
			res_50.comparison, res_300.comparison; cols = :union)
	end
end

# ╔═╡ e44e36d6-03e1-4994-833c-9dc1a55a43eb
if compare_stan
	(largest_abs_z = maximum(abs, stan_comparison.z), parameter = stan_comparison[argmax(abs.(stan_comparison.z)), [:model, :parameters]])
end

# ╔═╡ 1a3c9c40-0c4f-42d2-9990-a7eaae44e2f8
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, including Julia's compilation of the model on its first run), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable it built before)."

# ╔═╡ 82c603b5-254f-45e1-977a-d59465666cd8
if compare_stan
	stan_timing = DataFrame([res_m0h.timing, res_m4.timing, res_m4_sim.timing, res_new.timing, res_50.timing, res_300.timing])
end

# ╔═╡ Cell order:
# ╠═7c655a64-a1d0-4ddb-a525-f590120b03fa
# ╠═bcea68d7-485c-4c46-9fb2-1f5d4b61dc8a
# ╠═274a79f9-c1b2-4daa-bc27-356c88ff526c
# ╟─1bccee7a-c994-47e5-a4de-cfcafb8391b5
# ╟─7ad96cc4-24d3-42da-9730-41d567ae7936
# ╠═b65ca2c5-ce67-4fa1-ad57-9d47594d0a0e
# ╟─b21684a3-f076-4135-9cd5-06168492837a
# ╠═33c995d9-4071-49b7-bf88-812442a98bf6
# ╠═b4e2f620-b876-416a-85af-90256ca5d7a6
# ╟─d5ff0d89-69d9-4697-9578-c3188f910839
# ╠═8c786099-6832-4fa4-a664-2329a88c2f90
# ╠═5a3d18b0-a642-42d9-a3b3-c640679aef9f
# ╟─b3f46238-7125-4486-918b-f86087325f5a
# ╠═e5e13323-8ee8-44e4-8bae-6adbfe0bd703
# ╟─765ca737-9c95-45ce-9a4a-83a7a9323a78
# ╠═8e68b730-3816-49b3-9e3f-5926d1a94bb9
# ╠═eee7e520-97f6-4252-8a2d-8a9caa747bb6
# ╟─60dfd6c7-0920-4a79-a81e-82e34e46cd3c
# ╠═9d3fc19b-d4e0-4fc1-bcc6-b91f71caa52b
# ╟─51513624-3f56-488d-8db7-11a38e6e9bf4
# ╠═2e8988b5-fb1a-42c1-93e7-37f9a7f41ccd
# ╟─c62c24ab-5385-487b-9879-6bdc8fb2fad3
# ╠═57fd35ae-48bb-4c47-9a35-b5dceb458260
# ╟─e76a20a3-03c9-4bc6-9ca0-3cf22b380dd3
# ╠═41e6f434-29c2-4075-9c0a-4b0e14d617bf
# ╠═60828197-305a-4246-af42-4c2506b41f8f
# ╟─338ab446-1cc9-4289-baa6-a72288076d84
# ╠═6ad9b60b-a7ad-4d7d-bf1d-bdf556aa0c5d
# ╠═59a60fe8-4def-4f2b-b147-c8351737b2a4
# ╟─1d06f8b9-d043-42a4-a25d-ee7ece05839d
# ╠═4f225d95-610b-471d-bedf-1ffb0de30fa6
# ╟─f0684d50-4c6f-49f0-a220-aecb9f10c88c
# ╠═2e987104-1fe9-40db-b059-bfbe4bccfd7e
# ╠═e168055e-b2bb-4dd5-9435-37ad915ff5fc
# ╟─3383eba5-dfd0-4995-b6b2-f8b7ffc253b1
# ╟─d1f11f85-d732-4604-996f-101dbc7f47c1
# ╠═ea97d0a7-3d42-446e-bbe4-82b0c7d37843
# ╠═d970d12b-6f65-43c6-9b84-cc01c0196ac5
# ╠═1dc7a2cf-ced6-4515-833d-049624f102e9
# ╠═1e8d7ae4-d574-4818-8e9d-f4dec3198a58
# ╠═c81f052d-0378-425c-bb90-1c3be6e533b2
# ╠═e44e36d6-03e1-4994-833c-9dc1a55a43eb
# ╟─1a3c9c40-0c4f-42d2-9990-a7eaae44e2f8
# ╠═82c603b5-254f-45e1-977a-d59465666cd8
