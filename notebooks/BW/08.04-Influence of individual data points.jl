### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ c90e6ecd-8ea9-43f5-b668-a555fa02eef4
using Pkg

# ╔═╡ 649c68a5-d996-4de5-8547-cb4e82d8675b
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ be4cda63-5fae-4a50-8144-6d653ed51d21
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ f4934d04-e086-459c-b1a4-fdcdf8576bfe
md" ## Chapter 8.4 - Visualizing and checking fitted models: the influence of individual data points."

# ╔═╡ 0599bc21-a39d-48d2-a7bc-a13f1d7e7487
md" ##### Set page layout for notebook."

# ╔═╡ a9c400cc-8435-43e4-8e31-cf93e3a8bd12
notebook_layout()

# ╔═╡ 29b00cb3-b3ca-471d-b30a-35ec94f563a0
md"""
Section 8.4 of the book: pointwise LOO comparison of two logistic regressions for the arsenic wells data (Figure 8.10), following `misc/chapter_08/section_08_04/arsenic_loo.R`, and a simulated example of the influence of moving and of removing a data point in a linear regression, written from the text.

The Stan programs of the CmdStan notebook are shown as Stan code, each followed by its DynamicHMC.jl translation. The Stan programs themselves run in the comparison section at the end of the notebook (set `BWP_STAN=true`).
"""

# ╔═╡ 96bb1b20-9784-4999-9ae4-cd573807a099
md" ### Pointwise LOO comparison: switching wells in Bangladesh."

# ╔═╡ f0fc1498-e4bb-4f91-a884-3a13efe9e662
begin
	wells = CSV.read(bw_datadir("arsenic", "wells.csv"), DataFrame)
	first(wells, 4)
end

# ╔═╡ a55c530e-2465-430d-86cd-c905a0ad0d74
md"
Model 1: `switch ~ dist100 + arsenic`; model 2: `switch ~ dist100 + log10(arsenic)`, logistic regressions with priors like those of `stan_glm`. The log likelihood matrix (4000 draws × 3020 households) is computed in Julia from the draws.
"

# ╔═╡ 1756f6ff-e64b-4224-a459-545405a5f7e4
md"""
In the DynamicHMC translation `bernoulli_logit` is `BernoulliLogit` of Distributions.jl, and Stan's vectorized prior `beta ~ normal(0, prior_scale)` a sum over the coefficients.

```stan
data {
  int<lower=0> N, K;
  matrix[N, K] X;
  array[N] int<lower=0, upper=1> y;
  vector<lower=0>[K] prior_scale;
}
parameters {
  real alpha;
  vector[K] beta;
}
model {
  alpha ~ normal(0, 2.5);
  beta ~ normal(0, prior_scale);
  y ~ bernoulli_logit(alpha + X * beta);
}
```
"""

# ╔═╡ 45516557-3cba-45df-8470-9bce4f926cb5
begin
	struct LogisticGLM
		X::Matrix{Float64}
		y::Vector{Int}
		prior_scale::Vector{Float64}
	end
	function (m::LogisticGLM)(θ)
		(; alpha, beta) = θ
		eta = alpha .+ m.X * beta
		logpdf(Normal(0, 2.5), alpha) + sum(logpdf.(Normal.(0, m.prior_scale), beta)) +
			sum(logpdf.(BernoulliLogit.(eta), m.y))
	end
	t_logistic_glm(K) = as((alpha = asℝ, beta = as(Vector, K)))
end;

# ╔═╡ 946bcabf-df55-4fa8-8a24-57ec20d80de7
function fit_logistic(X, y; seed = 1)
	data = (N = length(y), K = size(X, 2), X = X, y = y, prior_scale = 2.5 ./ vec(std(X; dims = 1)))
	post = posterior_df(dhmc_sample(LogisticGLM(X, y, data.prior_scale), t_logistic_glm(data.K); rng = Xoshiro(seed)))
	β = Matrix(select(post, r"^beta\."))
	η = post.alpha' .+ X * β'                       # observations × draws
	ll = permutedims(@. ifelse($(y) == 1, -log1p(exp(-η)), -log1p(exp(η))))
	(post = post, log_lik = ll, data = data)
end;

# ╔═╡ 4acf299e-f337-493c-b8eb-631d0846f4c4
begin
	fit1 = fit_logistic(hcat(wells.dist100, wells.arsenic), wells.switch)
	fit2 = fit_logistic(hcat(wells.dist100, log10.(wells.arsenic)), wells.switch; seed = 2)
	loo1, loo2 = psisloo(fit1.log_lik), psisloo(fit2.log_lik)
	d = loo2[2] .- loo1[2]
	(elpd_loo_1 = loo1[1], elpd_loo_2 = loo2[1], elpd_diff = sum(d), se_diff = sqrt(length(d)) * std(d),
	 pareto_k_1 = pk_qualify(loo1[3]), pareto_k_2 = pk_qualify(loo2[3]))
end

# ╔═╡ f47c20dc-0ea6-4488-afda-b3185ef55d3f
md"
The book gets a difference of 16.4 with standard error 4.4 in favor of the log model.
"

# ╔═╡ d2ba3d9f-68ae-49fa-b370-82b36ebf116d
md" #### Figure 8.10: pointwise LOO log predictive densities."

# ╔═╡ 7c88134b-630e-4d9b-b613-a73c0f5985a1
let
	f = Figure(; size = (1000, 450))
	sw = wells.switch .== 1
	ax = Axis(f[1, 1]; xlabel = "LOO₁ (arsenic)", ylabel = "LOO₂ (log10 arsenic)", aspect = 1)
	ablines!(ax, 0, 1; color = :grey)
	scatter!(ax, loo1[2][.!sw], loo2[2][.!sw]; color = :transparent, strokecolor = :blue, strokewidth = 1, label = "Didn't switch")
	scatter!(ax, loo1[2][sw], loo2[2][sw]; marker = '+', color = :red, label = "Switched")
	axislegend(ax; position = :rb)
	ax = Axis(f[1, 2]; xlabel = "log10(arsenic)", ylabel = "LOO₁ − LOO₂")
	hlines!(ax, [0]; color = :grey)
	scatter!(ax, log10.(wells.arsenic[.!sw]), (loo1[2] .- loo2[2])[.!sw]; color = :transparent, strokecolor = :blue, strokewidth = 1)
	scatter!(ax, log10.(wells.arsenic[sw]), (loo1[2] .- loo2[2])[sw]; marker = '+', color = :red)
	f
end

# ╔═╡ 8192e8d4-dc5f-482c-8632-e43e4ea79ecd
let
	worst = sortperm(loo1[2] .- loo2[2])[1:12]
	DataFrame(household = worst, switch = wells.switch[worst], arsenic = wells.arsenic[worst],
		dist = round.(wells.dist[worst]; digits = 1), loo_1 = loo1[2][worst], loo_2 = loo2[2][worst])
end

# ╔═╡ 252cfdf6-6d0c-4432-868b-3f41ed87083c
md"
The points that drive the difference are non-switchers with very high arsenic levels: model 1, linear in arsenic, predicts that they almost surely switch, so it pays a high price for each of them. (The book's caption attributes the poor predictions to model 2; with the models labeled as in the book's code, it is the linear-arsenic model.)
"

# ╔═╡ c7317931-c8ee-411d-930e-74bca9527e32
md" ### Influence of moving or removing a data point."

# ╔═╡ 2b607ca4-7236-4130-82c6-71df73a9a7f7
md"
A least squares regression ``y = a + bx`` with ``x`` spread evenly over 0 to 10. The influence of moving point ``i``, ``d\hat{b}/dy_i = (x_i - \bar{x})/\sum_j (x_j - \bar{x})^2``, does not depend on ``y_i``; the effect of removing it, ``\hat{b} - \hat{b}_{(-i)}``, does.
"

# ╔═╡ bf82749d-2570-4eae-990c-3af695ed86c9
begin
	rng_r = Xoshiro(10)
	x_r = collect(0:0.5:10)
	n_r = length(x_r)
	y_r = 1 .+ 0.5 .* x_r .+ randn(rng_r, n_r)
	X_r = hcat(ones(n_r), x_r)
	b_hat = (X_r \ y_r)[2]
	move = (x_r .- mean(x_r)) ./ sum(abs2, x_r .- mean(x_r))
	remove = [b_hat - (X_r[Not(i), :] \ y_r[Not(i)])[2] for i in 1:n_r]
	residual = y_r .- X_r * (X_r \ y_r)
end;

# ╔═╡ 89aa045e-9ae7-4bf0-86bf-3c5211dd9526
md"
In a Bayesian fit, the effect of removing a point on the posterior mean can be estimated without refitting, with leave-one-out importance weights, or with the derivative with respect to a weight ``\alpha_i`` on that point's log likelihood (the approach of Giordano, Broderick and Jordan): ``d \, E(b)/d\alpha_i = \text{cov}(b, \log p(y_i | \theta))``. With flat priors the posterior mean of ``b`` equals the least squares estimate, so the exact answer is known.
"

# ╔═╡ 2440d43c-c7b8-4461-816b-d6c4cb8985f5
md"""
In the DynamicHMC translation the flat priors add nothing to the log density, which is the sum of `loglik_terms` (Stan's `log_lik`). Stan's `num_samples = 4000` is `ndraws = 4000` per chain.

```stan
data {
  int<lower=0> N;
  vector[N] x, y;
}
parameters {
  real a;
  real b;
  real<lower=0> sigma;
}
model {
  y ~ normal(a + b * x, sigma);
}
generated quantities {
  vector[N] log_lik;
  for (i in 1:N) log_lik[i] = normal_lpdf(y[i] | a + b * x[i], sigma);
}
```
"""

# ╔═╡ f5de8307-d928-48d4-9257-c2d320f77561
begin
	struct LinRegFlat
		x::Vector{Float64}
		y::Vector{Float64}
	end
	loglik_terms(m::LinRegFlat, θ) =
		[logpdf(Normal(θ.a + θ.b * m.x[i], θ.sigma), m.y[i]) for i in eachindex(m.y)]
	(m::LinRegFlat)(θ) = sum(loglik_terms(m, θ))
	t_linreg_flat = as((a = asℝ, b = asℝ, sigma = asℝ₊))
end;

# ╔═╡ d604b670-36e3-424f-9eae-9c370f1d181b
begin
	m_r = LinRegFlat(x_r, y_r)
	r_r = dhmc_sample(m_r, t_linreg_flat; ndraws = 4000, rng = Xoshiro(1))
	post_r = posterior_df(r_r)
	ll_r = pointwise_loglik(θ -> loglik_terms(m_r, θ), r_r)
	w_r, k_r = psis_weights(ll_r)
	remove_psis = mean(post_r.b) .- vec(sum(w_r .* post_r.b; dims = 1))
	remove_gradient = [cov(post_r.b, ll_r[:, i]) for i in 1:n_r]
	(max_pareto_k = maximum(k_r), posterior_mean_b = mean(post_r.b), least_squares_b = b_hat)
end

# ╔═╡ daf0a716-e911-4bae-8678-7b2d866d0c6d
let
	f = Figure(; size = (1000, 420))
	ax = Axis(f[1, 1]; xlabel = "x", ylabel = "d b̂ / d yᵢ", title = "Moving a point")
	scatter!(ax, x_r, move; color = :black)
	ax = Axis(f[1, 2]; xlabel = "x", ylabel = "b̂ − b̂₍₋ᵢ₎", title = "Removing a point")
	hlines!(ax, [0]; color = :grey)
	scatter!(ax, x_r, remove; color = :black, markersize = 12, label = "exact (least squares)")
	scatter!(ax, x_r, remove_psis; color = :red, marker = :x, markersize = 12, label = "PSIS-LOO")
	scatter!(ax, x_r, remove_gradient; color = :blue, marker = :diamond, markersize = 8, label = "cov(b, log lik)")
	axislegend(ax; position = :lt)
	f
end

# ╔═╡ e9ed0995-7f0e-475f-8d04-556b4b0d3909
md"
The effect of removal is the product of leverage and residual: points at the ends of the range with large residuals matter, while a point near the line has little effect wherever it is. The importance-sampling and gradient approximations follow the exact values closely here; they are less reliable for points with large Pareto k.
"

# ╔═╡ a9a92dbe-8d52-4580-a31f-b19194a57b32
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, and the posteriors of the DynamicHMC translations side by side (`z` is the difference of the means in Stan posterior sds). Set `BWP_STAN=true` (and have a CmdStan installation) to run them."

# ╔═╡ b197341c-27a5-4f18-859b-ac3598adccb5
stan_logistic_glm = "
data {
  int<lower=0> N, K;
  matrix[N, K] X;
  array[N] int<lower=0, upper=1> y;
  vector<lower=0>[K] prior_scale;
}
parameters {
  real alpha;
  vector[K] beta;
}
model {
  alpha ~ normal(0, 2.5);
  beta ~ normal(0, prior_scale);
  y ~ bernoulli_logit(alpha + X * beta);
}
";

# ╔═╡ 54e13096-277f-4055-bc62-4d2117964422
stan_linreg_flat = "
data {
  int<lower=0> N;
  vector[N] x, y;
}
parameters {
  real a;
  real b;
  real<lower=0> sigma;
}
model {
  y ~ normal(a + b * x, sigma);
}
generated quantities {
  vector[N] log_lik;
  for (i in 1:N) log_lik[i] = normal_lpdf(y[i] | a + b * x[i], sigma);
}
";

# ╔═╡ 4c078270-ed49-488d-8f4f-a0e908509c49
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ b3417398-18ad-4041-8d4b-c3e8cbc3b403
if compare_stan
	using CmdStan
end

# ╔═╡ 4420559b-c80f-4719-b9ed-3a9a1e865eb9
if compare_stan
	res_glm1 = compare_with_stan("logistic_arsenic", stan_logistic_glm, fit1.data, fit1.post; seed = 1)
	res_glm2 = compare_with_stan("logistic_log10_arsenic", stan_logistic_glm, fit2.data, fit2.post; seed = 1)
	vcat(res_glm1.comparison, res_glm2.comparison)
end

# ╔═╡ 2c35ade3-f4f0-47cc-bfa6-99f0512de40f
if compare_stan
	res_flat = compare_with_stan("linreg_flat", stan_linreg_flat, (N = n_r, x = x_r, y = y_r), post_r;
		method = Sample(; num_samples = 4000), seed = 1)
	res_flat.comparison
end

# ╔═╡ 05f1a3e6-4ba2-4597-8c6d-ad8f5b7437f2
if compare_stan
	stan_comparison = vcat(res_glm1.comparison, res_glm2.comparison, res_flat.comparison; cols = :union)
end

# ╔═╡ 8ed0e155-3967-4842-9d66-5dc52e8864a5
md"
###### Elapsed times in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, the number to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"

# ╔═╡ 308b6a1a-073f-4752-bfb8-f9d0a56b5fa1
if compare_stan
	stan_timing = DataFrame([res_glm1.timing, res_glm2.timing, res_flat.timing])
end

# ╔═╡ Cell order:
# ╠═c90e6ecd-8ea9-43f5-b668-a555fa02eef4
# ╠═649c68a5-d996-4de5-8547-cb4e82d8675b
# ╠═be4cda63-5fae-4a50-8144-6d653ed51d21
# ╟─f4934d04-e086-459c-b1a4-fdcdf8576bfe
# ╟─0599bc21-a39d-48d2-a7bc-a13f1d7e7487
# ╠═a9c400cc-8435-43e4-8e31-cf93e3a8bd12
# ╟─29b00cb3-b3ca-471d-b30a-35ec94f563a0
# ╟─96bb1b20-9784-4999-9ae4-cd573807a099
# ╠═f0fc1498-e4bb-4f91-a884-3a13efe9e662
# ╟─a55c530e-2465-430d-86cd-c905a0ad0d74
# ╟─1756f6ff-e64b-4224-a459-545405a5f7e4
# ╠═45516557-3cba-45df-8470-9bce4f926cb5
# ╠═946bcabf-df55-4fa8-8a24-57ec20d80de7
# ╠═4acf299e-f337-493c-b8eb-631d0846f4c4
# ╟─f47c20dc-0ea6-4488-afda-b3185ef55d3f
# ╟─d2ba3d9f-68ae-49fa-b370-82b36ebf116d
# ╠═7c88134b-630e-4d9b-b613-a73c0f5985a1
# ╠═8192e8d4-dc5f-482c-8632-e43e4ea79ecd
# ╟─252cfdf6-6d0c-4432-868b-3f41ed87083c
# ╟─c7317931-c8ee-411d-930e-74bca9527e32
# ╟─2b607ca4-7236-4130-82c6-71df73a9a7f7
# ╠═bf82749d-2570-4eae-990c-3af695ed86c9
# ╟─89aa045e-9ae7-4bf0-86bf-3c5211dd9526
# ╟─2440d43c-c7b8-4461-816b-d6c4cb8985f5
# ╠═f5de8307-d928-48d4-9257-c2d320f77561
# ╠═d604b670-36e3-424f-9eae-9c370f1d181b
# ╠═daf0a716-e911-4bae-8678-7b2d866d0c6d
# ╟─e9ed0995-7f0e-475f-8d04-556b4b0d3909
# ╟─a9a92dbe-8d52-4580-a31f-b19194a57b32
# ╠═b197341c-27a5-4f18-859b-ac3598adccb5
# ╠═54e13096-277f-4055-bc62-4d2117964422
# ╠═4c078270-ed49-488d-8f4f-a0e908509c49
# ╠═b3417398-18ad-4041-8d4b-c3e8cbc3b403
# ╠═4420559b-c80f-4719-b9ed-3a9a1e865eb9
# ╠═2c35ade3-f4f0-47cc-bfa6-99f0512de40f
# ╠═05f1a3e6-4ba2-4597-8c6d-ad8f5b7437f2
# ╟─8ed0e155-3967-4842-9d66-5dc52e8864a5
# ╠═308b6a1a-073f-4752-bfb8-f9d0a56b5fa1
