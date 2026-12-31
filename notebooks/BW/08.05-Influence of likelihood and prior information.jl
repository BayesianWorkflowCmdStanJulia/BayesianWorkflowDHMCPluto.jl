### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ e48864a4-a1ee-475f-b753-d06ef0f1ca9f
using Pkg

# ╔═╡ 04c5bf63-2be5-4643-8de0-f94619516913
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ adcaaec5-36ba-4239-8af5-546084124bf8
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ 0b256ec0-fb06-4971-ad6f-ac73e89d9d38
md" ## Chapter 8.5 - Visualizing and checking fitted models: influence of likelihood and prior information."

# ╔═╡ cab2d3b4-8fb4-426c-a416-65d87f1084ca
md" ##### Set page layout for notebook."

# ╔═╡ 77d691a4-9b29-4f50-9f0b-047d99f32df6
notebook_layout()

# ╔═╡ 3b7c96e5-f6d2-4e6f-8e05-0badfc19acdc
md"""
Section 8.5 of the book: power-scaling prior and likelihood sensitivity (Figure 8.11) for a linear regression of the sleep study data, a static sensitivity analysis with importance reweighting, the implied prior on ``R^2`` (Figure 8.13), and the scale of a t distribution. The book uses the `priorsense` R package; the power scaling is done here directly with `importance_weights`. The sensitivity measure is a simpler one than `priorsense`'s.

The Stan programs of the CmdStan notebook are shown as Stan code, each followed by its DynamicHMC.jl translation. The Stan programs themselves run in the comparison section at the end of the notebook (set `BWP_STAN=true`).
"""

# ╔═╡ ca009dfc-a6c9-4289-9a68-a11c40f9846d
md" ### Power-scaling sensitivity (Figure 8.11)."

# ╔═╡ ef3287a1-37ca-4c70-868d-fa73593fd660
md"
As in the book's sleep study case (Chapter 17): reaction times from day 2 on, with days counted from day 2, and a linear regression with priors normal(250, 100) on the intercept at the mean number of days, exponential(0.02) on ``\sigma``, and either normal(0, 20) (weakly informative) or normal(0, 1) (narrow) on the slope. `b_Intercept` is the intercept at day 0, as in `brms`.
"

# ╔═╡ 7ebe57ae-2ca5-4694-a817-a6c8a04bb5fa
begin
	sleep = filter(:days => >=(2), CSV.read(bw_datadir("sleepstudy", "sleepstudy.csv"), DataFrame))
	sleep.days .-= 2
	nrow(sleep)
end

# ╔═╡ 71921b5e-9786-444c-b3dc-b452a6feaec4
md"""
In the DynamicHMC translation the log prior and the log likelihood are separate functions, so that the generated quantities `log_prior` and `log_lik`, used for the power scaling, are the same terms as in the log density. The `transformed data` (the mean of ``x``) is computed when the model is constructed; Stan's `exponential(0.02)` (a rate) is `Exponential(50)` (a scale).

```stan
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
  real<lower=0> slope_sd;
}
transformed data {
  real x_mean = mean(x);
}
parameters {
  real Intercept;          // at the mean of x
  real b_Days;
  real<lower=0> sigma;
}
model {
  target += normal_lpdf(Intercept | 250, 100) + normal_lpdf(b_Days | 0, slope_sd) + exponential_lpdf(sigma | 0.02);
  y ~ normal(Intercept + b_Days * (x - x_mean), sigma);
}
generated quantities {
  real b_Intercept = Intercept - b_Days * x_mean;
  real log_prior = normal_lpdf(Intercept | 250, 100) + normal_lpdf(b_Days | 0, slope_sd) + exponential_lpdf(sigma | 0.02);
  real log_lik = normal_lpdf(y | Intercept + b_Days * (x - x_mean), sigma);
}
```
"""

# ╔═╡ efdd828f-ba96-442b-a22a-cbcb66ecc465
begin
	struct SleepLin
		x::Vector{Float64}
		y::Vector{Float64}
		slope_sd::Float64
		x_mean::Float64          # transformed data
	end
	SleepLin(x, y, slope_sd) = SleepLin(x, y, slope_sd, mean(x))
	log_prior(m::SleepLin, θ) = logpdf(Normal(250, 100), θ.Intercept) + logpdf(Normal(0, m.slope_sd), θ.b_Days) +
		logpdf(Exponential(1 / 0.02), θ.sigma)
	log_lik(m::SleepLin, θ) =
		sum(logpdf(Normal(θ.Intercept + θ.b_Days * (m.x[i] - m.x_mean), θ.sigma), m.y[i]) for i in eachindex(m.y))
	(m::SleepLin)(θ) = log_prior(m, θ) + log_lik(m, θ)
	t_sleep_lin = as((Intercept = asℝ, b_Days = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 48b148ee-5f0b-4ab4-9f55-24b664985495
begin
	sleep_data = Dict(label => (N = nrow(sleep), x = Float64.(sleep.days), y = Float64.(sleep.reaction), slope_sd = sd)
		for (label, sd) in [("weakly informative", 20.0), ("narrow", 1.0)])
	sleep_fits = Dict(map(collect(sleep_data)) do (label, d)
		m = SleepLin(d.x, d.y, d.slope_sd)
		r = dhmc_sample(m, t_sleep_lin; rng = Xoshiro(1))
		post = posterior_df(r)
		# generated quantities
		θs = [(Intercept = post.Intercept[s], b_Days = post.b_Days[s], sigma = post.sigma[s]) for s in 1:nrow(post)]
		post.b_Intercept = post.Intercept .- post.b_Days .* m.x_mean
		post.log_prior = [log_prior(m, θ) for θ in θs]
		post.log_lik = [log_lik(m, θ) for θ in θs]
		label => post
	end)
	DataFrame([(prior = l, b_Intercept = mean(p.b_Intercept), b_Days = mean(p.b_Days), b_Days_sd = std(p.b_Days),
		sigma = mean(p.sigma)) for (l, p) in sleep_fits])
end

# ╔═╡ 22e87677-9e56-4eba-9072-add8606e1639
md"
Power scaling a component by ``\alpha`` multiplies the posterior by that component to the power ``\alpha - 1``, so the draws can be reweighted with log ratios ``(\alpha - 1) \log p(\theta)`` for the prior and ``(\alpha - 1) \log p(y | \theta)`` for the likelihood. Pareto smoothing stabilizes the weights, and its k tells whether the reweighting can be trusted (k < 0.7).
"

# ╔═╡ 24ec5c75-7aeb-404c-873c-0fc222b3912e
powerscale(post, component, α) = importance_weights((α - 1) .* (component == :prior ? post.log_prior : post.log_lik));

# ╔═╡ 336337ef-cd0c-4363-9d38-f3d601822c76
let
	vars = [:b_Days, :b_Intercept, :sigma]
	f = Figure(; size = (1100, 620))
	for (row, label) in enumerate(["weakly informative", "narrow"])
		post = sleep_fits[label]
		Label(f[row, 0], label; rotation = π / 2, tellheight = false)
		for (j, v) in enumerate(vars)
			ax = Axis(f[row, j]; title = row == 1 ? string(v) : "")
			hideydecorations!(ax)
			for (α, color) in [(0.8, :red), (1.0, :black), (1.25, :blue)]
				w, k = powerscale(post, :prior, α)
				d = kde(post[:, v]; weights = Weights(w))
				lines!(ax, d.x, d.density; color, label = "α = $α" * (α == 1 ? "" : ", k = $(round(k; digits = 2))"))
			end
			axislegend(ax; position = :rt, labelsize = 10)
		end
	end
	f
end

# ╔═╡ 4fdd57af-6580-45a2-a47e-5151d166e4c9
md"
A simple numerical summary: the change in the posterior mean between ``\alpha = 0.8`` and ``\alpha = 1.25``, in posterior standard deviations, for prior and for likelihood power scaling. Sensitivity to both suggests prior-data conflict.
"

# ╔═╡ d8a8f53e-1fea-4279-9d61-d679825a007c
DataFrame(reduce(vcat, map(collect(sleep_fits)) do (label, post)
	map([:b_Intercept, :b_Days, :sigma]) do v
		shift(c) = (sum(powerscale(post, c, 1.25)[1] .* post[:, v]) - sum(powerscale(post, c, 0.8)[1] .* post[:, v])) / std(post[:, v])
		ps, ls = shift(:prior), shift(:likelihood)
		(prior = label, variable = v, prior_sensitivity = round(ps; digits = 3), likelihood_sensitivity = round(ls; digits = 3),
		 diagnosis = abs(ps) > 0.1 && abs(ls) > 0.1 ? "possible prior-data conflict" : abs(ps) > 0.1 ? "prior sensitive" : "-")
	end
end))

# ╔═╡ 1197ba20-feb3-4177-af6b-6bdcc6969ffe
md"
With the weakly informative prior the posterior hardly changes. With the narrow normal(0, 1) prior on the slope (the data say about 11 ms per day), the posterior slope is pulled to about 2, and the slope, the intercept and ``\sigma`` (which absorbs the misfit) are all sensitive to both prior and likelihood: a prior-data conflict.
"

# ╔═╡ 607bd720-0fac-4cb4-be21-7d0683557064
md" ### Static sensitivity analysis and reweighting."

# ╔═╡ 52509a77-1cdf-47e4-af6b-a047b2007833
md"
Plotting a quantity of interest against a parameter shows how a change in the prior for that parameter would move the inference: a new prior reweights the points. For the 8 schools with a flat prior on ``\tau``, the effects in schools A and C against ``\tau``; then the weights for two other priors on ``\tau``.
"

# ╔═╡ c15207ce-49a7-4e82-ae21-df2684e17717
md"""
In the DynamicHMC translation the flat priors on ``\mu`` and ``\tau`` add nothing to the log density, and `theta` (transformed parameters) is computed from the draws. Stan's `Sample(num_samples = 4000, delta = 0.95)` is `ndraws = 4000` per chain and a target acceptance rate of 0.95.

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
  eta ~ std_normal();
  y ~ normal(theta, sigma);
}
```
"""

# ╔═╡ b759e034-243c-46b5-8f20-1ddc472fb060
begin
	struct Schools
		y::Vector{Float64}
		sigma::Vector{Float64}
	end
	function (m::Schools)(θ)
		(; mu, tau, eta) = θ
		lp = sum(e -> logpdf(Normal(0, 1), e), eta)
		for j in eachindex(m.y)
			lp += logpdf(Normal(mu + tau * eta[j], m.sigma[j]), m.y[j])
		end
		lp
	end
	t_schools = as((mu = asℝ, tau = asℝ₊, eta = as(Vector, 8)))
end;

# ╔═╡ fe694025-2f5f-4833-858f-62e7f3a15d13
begin
	schools = CSV.read(bw_datadir("eight_schools", "eight_schools.csv"), DataFrame)
	schools_data = (J = 8, y = Float64.(schools.y), sigma = Float64.(schools.sigma))
	post_s = posterior_df(dhmc_sample(Schools(schools_data.y, schools_data.sigma), t_schools; ndraws = 4000,
		rng = Xoshiro(1), warmup_stages = default_warmup_stages(; stepsize_adaptation = DualAveraging(δ = 0.95))))
	for j in 1:8
		post_s[!, "theta.$j"] = post_s.mu .+ post_s.tau .* post_s[!, "eta.$j"]
	end
	let
		f = Figure(; size = (1000, 400))
		for (j, s) in enumerate([1, 3])
			ax = Axis(f[1, j]; xlabel = "τ", ylabel = "θ$(s) (school $(schools.school[s]))")
			scatter!(ax, post_s.tau, post_s[:, "theta.$s"]; markersize = 2, color = (:black, 0.3))
			xlims!(ax, 0, 40)
		end
		f
	end
end

# ╔═╡ ad980807-6ffb-418d-a282-07b6cd9a5554
DataFrame(map([("flat (as fitted)", τ -> 0.0), ("half-normal(0, 5)", τ -> logpdf(Normal(0, 5), τ)),
		("half-Cauchy(0, 25)", τ -> logpdf(Cauchy(0, 25), τ))]) do (prior, logp)
	w, k = importance_weights(logp.(post_s.tau))
	(prior_on_tau = prior, E_tau = sum(w .* post_s.tau), E_theta_A = sum(w .* post_s[:, "theta.1"]),
	 E_theta_C = sum(w .* post_s[:, "theta.3"]), pareto_k = k)
end)

# ╔═╡ be6e870f-89f9-4c3b-9074-df6a16fa898a
md"
A tighter prior on ``\tau`` pulls school A down toward the average and school C up, as the scatterplots predict: the estimates depend on ``\tau`` in opposite directions.
"

# ╔═╡ 9b5947d7-ba7c-423f-9e94-1afea64b6010
md" ### Weak priors on coefficients can be a strong prior on ``R^2`` (Figure 8.13)."

# ╔═╡ c5d4e7e8-2eb4-410c-9354-14d443b6a52b
md"
Prior predictive simulation of the Bayesian ``R^2 = \text{var}(X\beta) / (\text{var}(X\beta) + \sigma^2)`` for 26 standardized predictors and 300 observations, with the outcome on a unit scale and ``\sigma \sim \text{exponential}(1)``: (a) independent normal(0, 2.5) priors, like the default of `stan_glm`; (b) normal priors scaled with the number of predictors, sd ``\sqrt{0.3/26}``; (c) a regularized horseshoe with 6 expected relevant predictors. (The book also shows the posteriors for the student grades data of Chapter 28.)
"

# ╔═╡ 2f325f28-00ad-4eca-b45a-2468f6955041
function prior_R2(draw_beta; n = 300, p = 26, S = 4000, rng = Xoshiro(4))
	X = randn(rng, n, p)
	map(1:S) do _
		σ = rand(rng, Exponential(1))
		μ = X * draw_beta(rng, p, σ, n)
		var(μ) / (var(μ) + σ^2)
	end
end;

# ╔═╡ 22f4b29f-52b6-46bc-b43d-2386494aa81d
begin
	horseshoe(rng, p, σ, n; p0 = 6) = begin
		τ = p0 / (p - p0) * σ / sqrt(n) * abs(rand(rng, Cauchy()))
		λ = abs.(rand(rng, Cauchy(), p))
		c2 = 2.5^2 * rand(rng, InverseGamma(2, 2))
		λt = sqrt.(c2 .* λ .^ 2 ./ (c2 .+ τ^2 .* λ .^ 2))
		τ .* λt .* randn(rng, p)
	end
	priors_R2 = [("(a) normal(0, 2.5)", (rng, p, σ, n) -> 2.5 .* randn(rng, p)),
		("(b) normal(0, √(0.3/26))", (rng, p, σ, n) -> sqrt(0.3 / p) .* randn(rng, p)),
		("(c) regularized horseshoe", horseshoe)]
	let
		f = Figure(; size = (1000, 320))
		for (j, (label, draw)) in enumerate(priors_R2)
			ax = Axis(f[1, j]; title = label, xlabel = "Bayesian R²")
			hist!(ax, prior_R2(draw); bins = 40, color = (:steelblue, 0.7))
			hideydecorations!(ax); xlims!(ax, 0, 1)
		end
		f
	end
end

# ╔═╡ ad24af63-9dca-44e5-89ab-d9d989ac4d57
md"
Each coefficient's normal(0, 2.5) prior looks weak, but together they say that ``R^2`` is almost certainly close to 1. Scaling the priors with the number of predictors, or a horseshoe, gives a prior on ``R^2`` that leaves room for a weak fit.
"

# ╔═╡ cce5370b-c061-4e25-8b90-3f0baa143e86
md" ### Priors need to be understood jointly: the scale of a t distribution."

# ╔═╡ cefbb707-03c5-402f-9e0c-6f28186f7895
md"
For ``t_\nu(\mu, \sigma)`` the standard deviation is ``\sigma \sqrt{\nu/(\nu - 2)}``, so for small ``\nu`` the same prior on ``\sigma`` means larger residual variation than in a normal model:
"

# ╔═╡ 40a61556-03d7-422e-a038-ab479bd8afa4
DataFrame(nu = [3, 4, 5, 10, 30], sd_over_sigma = round.(sqrt.([3, 4, 5, 10, 30] ./ ([3, 4, 5, 10, 30] .- 2)); digits = 2))

# ╔═╡ 92b31273-9cb4-4986-810c-e0753e084300
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, and the posteriors of the DynamicHMC translations side by side (`z` is the difference of the means in Stan posterior sds). Set `BWP_STAN=true` (and have a CmdStan installation) to run them."

# ╔═╡ b38c7a64-ed37-4386-a367-834b6cbfcc01
stan_sleep_lin = "
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
  real<lower=0> slope_sd;
}
transformed data {
  real x_mean = mean(x);
}
parameters {
  real Intercept;          // at the mean of x
  real b_Days;
  real<lower=0> sigma;
}
model {
  target += normal_lpdf(Intercept | 250, 100) + normal_lpdf(b_Days | 0, slope_sd) + exponential_lpdf(sigma | 0.02);
  y ~ normal(Intercept + b_Days * (x - x_mean), sigma);
}
generated quantities {
  real b_Intercept = Intercept - b_Days * x_mean;
  real log_prior = normal_lpdf(Intercept | 250, 100) + normal_lpdf(b_Days | 0, slope_sd) + exponential_lpdf(sigma | 0.02);
  real log_lik = normal_lpdf(y | Intercept + b_Days * (x - x_mean), sigma);
}
";

# ╔═╡ a1915c7a-36f9-4bda-925f-6419e096bec8
stan_schools = "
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
  eta ~ std_normal();
  y ~ normal(theta, sigma);
}
";

# ╔═╡ a7683ebf-6fa3-4457-898f-a8864b6deeab
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 20d36e8d-e15b-450e-b754-9548980aa129
if compare_stan
	using CmdStan
end

# ╔═╡ 1ecf2bb5-9533-4b7e-9f9f-8aae35f9db52
if compare_stan
	res_sleep_wi = compare_with_stan("sleep_lin_weakly_informative", stan_sleep_lin, sleep_data["weakly informative"],
		sleep_fits["weakly informative"]; seed = 1)
	res_sleep_narrow = compare_with_stan("sleep_lin_narrow", stan_sleep_lin, sleep_data["narrow"],
		sleep_fits["narrow"]; seed = 1)
	vcat(res_sleep_wi.comparison, res_sleep_narrow.comparison)
end

# ╔═╡ d9490dc6-bd24-43a0-8eae-af916de9210f
if compare_stan
	res_schools = compare_with_stan("schools", stan_schools, schools_data, post_s;
		method = Sample(; num_samples = 4000, delta = 0.95), seed = 1)
	res_schools.comparison
end

# ╔═╡ 0fdcedc0-670d-4d9c-b9ec-038bb8fbe6ea
if compare_stan
	stan_comparison = vcat(res_sleep_wi.comparison, res_sleep_narrow.comparison, res_schools.comparison; cols = :union)
end

# ╔═╡ 76f19a8e-31ab-4f9e-8efe-25c8b04cbb71
md"
###### Elapsed times in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, the number to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"

# ╔═╡ 7e7105ab-a55b-4e01-91c7-0503972037d7
if compare_stan
	stan_timing = DataFrame([res_sleep_wi.timing, res_sleep_narrow.timing, res_schools.timing])
end

# ╔═╡ Cell order:
# ╠═e48864a4-a1ee-475f-b753-d06ef0f1ca9f
# ╠═04c5bf63-2be5-4643-8de0-f94619516913
# ╠═adcaaec5-36ba-4239-8af5-546084124bf8
# ╟─0b256ec0-fb06-4971-ad6f-ac73e89d9d38
# ╟─cab2d3b4-8fb4-426c-a416-65d87f1084ca
# ╠═77d691a4-9b29-4f50-9f0b-047d99f32df6
# ╟─3b7c96e5-f6d2-4e6f-8e05-0badfc19acdc
# ╟─ca009dfc-a6c9-4289-9a68-a11c40f9846d
# ╟─ef3287a1-37ca-4c70-868d-fa73593fd660
# ╠═7ebe57ae-2ca5-4694-a817-a6c8a04bb5fa
# ╟─71921b5e-9786-444c-b3dc-b452a6feaec4
# ╠═efdd828f-ba96-442b-a22a-cbcb66ecc465
# ╠═48b148ee-5f0b-4ab4-9f55-24b664985495
# ╟─22e87677-9e56-4eba-9072-add8606e1639
# ╠═24ec5c75-7aeb-404c-873c-0fc222b3912e
# ╠═336337ef-cd0c-4363-9d38-f3d601822c76
# ╟─4fdd57af-6580-45a2-a47e-5151d166e4c9
# ╠═d8a8f53e-1fea-4279-9d61-d679825a007c
# ╟─1197ba20-feb3-4177-af6b-6bdcc6969ffe
# ╟─607bd720-0fac-4cb4-be21-7d0683557064
# ╟─52509a77-1cdf-47e4-af6b-a047b2007833
# ╟─c15207ce-49a7-4e82-ae21-df2684e17717
# ╠═b759e034-243c-46b5-8f20-1ddc472fb060
# ╠═fe694025-2f5f-4833-858f-62e7f3a15d13
# ╠═ad980807-6ffb-418d-a282-07b6cd9a5554
# ╟─be6e870f-89f9-4c3b-9074-df6a16fa898a
# ╟─9b5947d7-ba7c-423f-9e94-1afea64b6010
# ╟─c5d4e7e8-2eb4-410c-9354-14d443b6a52b
# ╠═2f325f28-00ad-4eca-b45a-2468f6955041
# ╠═22f4b29f-52b6-46bc-b43d-2386494aa81d
# ╟─ad24af63-9dca-44e5-89ab-d9d989ac4d57
# ╟─cce5370b-c061-4e25-8b90-3f0baa143e86
# ╟─cefbb707-03c5-402f-9e0c-6f28186f7895
# ╠═40a61556-03d7-422e-a038-ab479bd8afa4
# ╟─92b31273-9cb4-4986-810c-e0753e084300
# ╠═b38c7a64-ed37-4386-a367-834b6cbfcc01
# ╠═a1915c7a-36f9-4bda-925f-6419e096bec8
# ╠═a7683ebf-6fa3-4457-898f-a8864b6deeab
# ╠═20d36e8d-e15b-450e-b754-9548980aa129
# ╠═1ecf2bb5-9533-4b7e-9f9f-8aae35f9db52
# ╠═d9490dc6-bd24-43a0-8eae-af916de9210f
# ╠═0fdcedc0-670d-4d9c-b9ec-038bb8fbe6ea
# ╟─76f19a8e-31ab-4f9e-8efe-25c8b04cbb71
# ╠═7e7105ab-a55b-4e01-91c7-0503972037d7
