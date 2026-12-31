### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 019720ad-424a-56e5-a7e2-6db35aca650f
using Pkg

# ╔═╡ 325f01aa-4443-5112-904d-5056c59b914c
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ ee17bc8b-b082-5847-a506-cbd8c7b9bac1
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ 903c855e-eb80-5133-86e8-fd6cfc7804b2
md" ## Chapter 13.1 - Approximate algorithms: approximations based on joint and conditional posterior modes."

# ╔═╡ 6e3575f6-457d-5957-a298-a4a019e725eb
md" ##### Set page layout for notebook."

# ╔═╡ 2be59943-8a21-5bf7-9cb6-d70d84562f22
notebook_layout()

# ╔═╡ d0e842ca-ca6b-5d6a-a03a-44adb3584cec
md"""
Section 13.1 of the book has no code; this notebook illustrates it. A Laplace approximation of the bioassay posterior (Section 3.5) is checked with the Pareto ``\hat{k}`` of the importance ratios and improved by Pareto-smoothed importance sampling. For the 8 schools, the joint posterior mode is degenerate, while integrating out the local parameters gives the marginal posterior of the group-level scale.

The CmdStan notebook uses CmdStan's optimizer and its `Laplace` method. Here the Laplace approximation is `dhmc_quap` (Optim.jl's L-BFGS for the mode, the inverse negative Hessian from ForwardDiff for the covariance) on the log density written for DynamicHMC.jl, and the MCMC runs are DynamicHMC's NUTS. The Stan programs are shown as Stan code, each followed by its DynamicHMC.jl translation; they run in the comparison section at the end of the notebook (set `BWP_STAN=true`).
"""

# ╔═╡ be966d90-8a42-5617-8d6b-5190b8d240c2
md" ### The Laplace approximation for the bioassay model."

# ╔═╡ c56e2c2e-0d0b-53f6-9abc-535621e4c4e0
begin
	bioassay = CSV.read(bw_datadir("bioassay", "bioassay.csv"), DataFrame)
	bioassay_data = (J = nrow(bioassay), x = bioassay.dose, N = bioassay.batch_size, y = bioassay.deaths)
end;

# ╔═╡ 4701a0c6-3173-5b14-b397-ea6c4d572336
md"""###### The Stan program of the CmdStan notebook (`stan_bioassay`):
```stan
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=0> N;
  array[J] int<lower=0> y;
}
parameters {
  real alpha;
  real beta;
}
model {
  alpha ~ normal(0, 5);
  beta ~ normal(0, 10);
  y ~ binomial_logit(N, alpha + beta * x);
}
```
###### The DynamicHMC translation: `binomial_logit_lpmf` works on the logit scale, as Stan's `binomial_logit`. Both parameters are unconstrained."""

# ╔═╡ efb14acf-faa5-5d68-aab8-72583608ba4a
begin
	struct Bioassay
		x::Vector{Float64}
		N::Vector{Int}
		y::Vector{Int}
	end
	function (m::Bioassay)(θ)
		(; alpha, beta) = θ
		logpdf(Normal(0, 5), alpha) + logpdf(Normal(0, 10), beta) +
			sum(binomial_logit_lpmf.(m.y, m.N, alpha .+ beta .* m.x))
	end
	m_bio = Bioassay(bioassay_data.x, bioassay_data.N, bioassay_data.y)
	t_bio = as((alpha = asℝ, beta = asℝ))
end;

# ╔═╡ cba01d3d-d794-54db-a70f-2585bd184a3b
begin
	r_bio = dhmc_sample(m_bio, t_bio; ndraws = 4000, rng = Xoshiro(1))
	nuts = posterior_df(r_bio)
	q_bio = dhmc_quap(m_bio, t_bio)
	# 4000 draws from the normal approximation at the mode, with their log densities
	# under the posterior (log_p__) and under the approximation (log_q__), as CmdStan's Laplace method
	lap = let rng = Xoshiro(1)
		X = rand(rng, distr(q_bio), 4000)
		DataFrame(alpha = X[1, :], beta = X[2, :],
			log_p__ = [m_bio((alpha = a, beta = b)) for (a, b) in eachcol(X)],
			log_q__ = logpdf(distr(q_bio), X))
	end
	log_ratio = lap.log_p__ .- lap.log_q__
	w_lap, k_lap = importance_weights(log_ratio)
	(pareto_k = k_lap, mode = (alpha = q_bio.mode[1], beta = q_bio.mode[2]))
end

# ╔═╡ bd182d31-9e74-597c-87d3-513865e65267
md"
CmdStan's Laplace method takes the mode with `jacobian = true`, on the unconstrained scale where the normal approximation is made; `dhmc_quap` takes it on the scale of the parameters. Here both parameters are unconstrained, so the two are the same. ``\hat{k}`` is about 0.6 (0.7 in the CmdStan notebook; it varies with the 4000 random draws, see the comparison section), below the limit of 0.7 up to which the importance weights can correct the approximation. Means, sds and the 5% and 95% quantiles of ``\beta`` under MCMC, the Laplace approximation, and the PSIS-reweighted Laplace draws:
"

# ╔═╡ db4168d4-7373-5a5f-a0e4-2c3c5069acab
let
	wq(x, w, p) = (o = sortperm(x); c = cumsum(w[o]); x[o][findfirst(>=(p), c)])
	b = lap.beta
	DataFrame(method = ["NUTS", "Laplace", "Laplace + PSIS"],
		mean = [mean(nuts.beta), mean(b), sum(w_lap .* b)],
		sd = [std(nuts.beta), std(b), sqrt(sum(w_lap .* (b .- sum(w_lap .* b)) .^ 2))],
		q5 = [quantile(nuts.beta, 0.05), quantile(b, 0.05), wq(b, w_lap, 0.05)],
		q95 = [quantile(nuts.beta, 0.95), quantile(b, 0.95), wq(b, w_lap, 0.95)])
end

# ╔═╡ 405e5ad4-3860-5c23-954c-4452442bfe17
let
	f = Figure(; size = (1000, 400))
	for (j, (label, d)) in enumerate([("NUTS", nuts), ("Laplace approximation", lap)])
		ax = Axis(f[1, j]; title = label, xlabel = "alpha", ylabel = "beta")
		scatter!(ax, d.alpha, d.beta; markersize = 3, color = (:steelblue, 0.4))
		xlims!(ax, -4, 8); ylims!(ax, -10, 40)
	end
	f
end

# ╔═╡ fde4cdc6-255d-59fa-8e19-203b3377c818
md"
The posterior of ``\beta`` is skewed (it has a long right tail); the normal approximation is symmetric and misses that, and the importance weights correct most of it.
"

# ╔═╡ 1b1682a4-32a6-551b-b141-873552a4853b
md" ### Hierarchical models: the joint mode is degenerate."

# ╔═╡ da1603f3-a4d7-5eef-a90b-c7dd7eb11c81
begin
	schools = CSV.read(bw_datadir("eight_schools", "eight_schools.csv"), DataFrame)
	sd = (J = nrow(schools), y = Float64.(schools.y), sigma = Float64.(schools.sigma))
end;

# ╔═╡ 4ba1d0a7-44f5-56bd-9d96-12a2a104e2c4
md"""###### The Stan program of the CmdStan notebook (`stan_schools`), the centered 8 schools model:
```stan
data {
  int<lower=0> J;
  vector[J] y;
  vector<lower=0>[J] sigma;
}
parameters {
  real mu;
  real<lower=0> tau;
  vector[J] theta;
}
model {
  mu ~ normal(0, 5);
  tau ~ normal(0, 5);
  theta ~ normal(mu, tau);
  y ~ normal(theta, sigma);
}
```
###### The DynamicHMC translation: Stan's `<lower=0>` on `tau` becomes `asℝ₊`, which makes its normal(0, 5) prior a half-normal (the truncation constant does not matter)."""

# ╔═╡ be43d275-6bfa-5e09-8292-8c9feb8a1cad
begin
	struct Schools
		y::Vector{Float64}
		sigma::Vector{Float64}
	end
	function (m::Schools)(θ)
		(; mu, tau, theta) = θ
		logpdf(Normal(0, 5), mu) + logpdf(Normal(0, 5), tau) +
			sum(logpdf.(Normal(mu, tau), theta)) + sum(logpdf.(Normal.(theta, m.sigma), m.y))
	end
	m_schools = Schools(sd.y, sd.sigma)
	t_schools = as((mu = asℝ, tau = asℝ₊, theta = as(Vector, sd.J)))
end;

# ╔═╡ c8179918-98a4-545a-944d-4cc7b8e5a477
let
	# joint log density (without constants) at theta_j = mu = weighted mean of y, as tau -> 0
	μ = sum(sd.y ./ sd.sigma .^ 2) / sum(1 ./ sd.sigma .^ 2)
	lp(τ) = logpdf(Normal(0, 5), μ) + logpdf(truncated(Normal(0, 5); lower = 0), τ) +
		sum(logpdf.(Normal(μ, τ), fill(μ, sd.J))) + sum(logpdf.(Normal.(fill(μ, sd.J), sd.sigma), sd.y))
	DataFrame(tau = [1.0, 0.1, 0.01, 1e-4, 1e-8], log_joint_density = lp.([1.0, 0.1, 0.01, 1e-4, 1e-8]))
end

# ╔═╡ 23ce151b-6347-5797-9b4f-bfc9d2e66d49
md"
The CmdStan notebook maximizes the joint density with Stan's optimizer (L-BFGS). Here `dhmc_quap` does the same with Optim.jl's L-BFGS, started at ``\tau = 1``:
"

# ╔═╡ 6cb60b44-f714-58b2-9cc6-f8a8d783fd21
q_schools = try
	q = dhmc_quap(m_schools, t_schools; init = (mu = 0.0, tau = 1.0, theta = zeros(sd.J)))
	(mu = q.mode[1], tau = q.mode[2], converged = q.converged)
catch e
	"the optimizer stopped with an error: $(sprint(showerror, e))"
end

# ╔═╡ 10dd8b50-a300-50e6-a623-1727688bdd74
md"
The joint density increases without bound as ``\tau \to 0`` with all ``\theta_j = \mu``, so there is no joint mode: L-BFGS heads to ``\tau = 0`` and stops, not converged, at ``\tau \approx 4 \times 10^{-17}`` (Stan's optimizer, in the CmdStan notebook, at ``\tau \approx 10^{-17}``). The joint mode says nothing useful about the group-level variation.

Instead, integrate out the local parameters. With a normal data model this is exact: ``y_j | \mu, \tau \sim \text{normal}(\mu, \sqrt{\sigma_j^2 + \tau^2})``, and ``\mu`` can be integrated out too (BDA, Section 5.4), giving ``p(\tau|y)`` on a grid; then ``\mu`` and ``\theta`` are drawn from their conditional normal posteriors. With the normal(0, 5) prior on ``\mu`` and half-normal(0, 5) on ``\tau``:
"

# ╔═╡ 5476b255-7775-5ca6-86de-477daf110a3d
begin
	function log_p_tau(τ; y = sd.y, σ = sd.sigma, m0 = 0.0, s0 = 5.0)
		v = σ .^ 2 .+ τ^2
		prec = sum(1 ./ v) + 1 / s0^2
		μhat = (sum(y ./ v) + m0 / s0^2) / prec
		logpdf(truncated(Normal(0, 5); lower = 0), τ) - 0.5 * log(prec) - 0.5 * sum(log.(v)) -
			0.5 * (sum((y .- μhat) .^ 2 ./ v) + (μhat - m0)^2 / s0^2)
	end
	τ_grid = range(0.001, 20; length = 2000)
	lp_tau = log_p_tau.(τ_grid)
	p_tau = exp.(lp_tau .- maximum(lp_tau)); p_tau ./= sum(p_tau)
	# exact draws: tau from the grid, then mu | tau, y, then theta | mu, tau, y
	rng = Xoshiro(3)
	draws_tau = τ_grid[rand(rng, Distributions.Categorical(p_tau), 4000)]
	draws_theta1 = map(draws_tau) do τ
		v = sd.sigma .^ 2 .+ τ^2
		prec = sum(1 ./ v) + 1 / 25
		μ = rand(rng, Normal(sum(sd.y ./ v) / prec, sqrt(1 / prec)))
		pθ = 1 / sd.sigma[1]^2 + 1 / τ^2
		rand(rng, Normal((sd.y[1] / sd.sigma[1]^2 + μ / τ^2) / pθ, sqrt(1 / pθ)))
	end
end;

# ╔═╡ 631cfee7-b62f-59d8-8efb-b9b7c7d22e77
md"""###### The Stan program of the CmdStan notebook (`stan_schools_nc`), the non-centered 8 schools model:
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
  mu ~ normal(0, 5);
  tau ~ normal(0, 5);
  eta ~ std_normal();
  y ~ normal(theta, sigma);
}
```
###### The DynamicHMC translation: `theta` is computed in the log density, and again from the draws (Stan's `transformed parameters`)."""

# ╔═╡ e8762d96-b018-5a00-82ae-12b9d31646f3
begin
	struct SchoolsNC
		y::Vector{Float64}
		sigma::Vector{Float64}
	end
	function (m::SchoolsNC)(θ)
		(; mu, tau, eta) = θ
		theta = mu .+ tau .* eta
		logpdf(Normal(0, 5), mu) + logpdf(Normal(0, 5), tau) +
			sum(logpdf.(Normal(), eta)) + sum(logpdf.(Normal.(theta, m.sigma), m.y))
	end
	m_schools_nc = SchoolsNC(sd.y, sd.sigma)
	t_schools_nc = as((mu = asℝ, tau = asℝ₊, eta = as(Vector, sd.J)))
end;

# ╔═╡ 8cbbeb99-8925-5d55-81b2-0c1cd970c1ac
begin
	r_nc = dhmc_sample(m_schools_nc, t_schools_nc; rng = Xoshiro(3))
	post_nc = posterior_df(r_nc)
	for j in 1:sd.J
		post_nc[!, "theta.$j"] = post_nc.mu .+ post_nc.tau .* post_nc[!, "eta.$j"]
	end
	DataFrame(quantity = ["tau", "theta[1]"],
		marginalized_mean = [mean(draws_tau), mean(draws_theta1)], mcmc_mean = [mean(post_nc.tau), mean(post_nc[:, "theta.1"])],
		marginalized_q95 = [quantile(draws_tau, 0.95), quantile(draws_theta1, 0.95)],
		mcmc_q95 = [quantile(post_nc.tau, 0.95), quantile(post_nc[:, "theta.1"], 0.95)])
end

# ╔═╡ 5862fbc9-f8a6-5bbd-80da-94704bd6ec48
let
	f = Figure(; size = (700, 350))
	ax = Axis(f[1, 1]; xlabel = "τ", ylabel = "density")
	hist!(ax, post_nc.tau; bins = 60, normalization = :pdf, color = (:grey, 0.5), label = "MCMC")
	lines!(ax, τ_grid, p_tau ./ step(τ_grid); color = :red, linewidth = 2, label = "p(τ|y), local parameters integrated out")
	xlims!(ax, 0, 15); axislegend(ax)
	f
end

# ╔═╡ cd41d7ea-3abe-56a8-a600-3c4c9256142a
md"
With a non-normal data model the integral over the local parameters is not available in closed form, and a Laplace approximation of ``p(\theta|\tau, y)`` takes its place: the idea of INLA and TMB (see exercise 13.1).
"

# ╔═╡ 62d7474b-4fde-52eb-b6d7-b50a0f5b7912
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, and the posteriors side by side (`z`: difference of the means in Stan posterior sds). The centered 8 schools model is only optimized in the CmdStan notebook; its Stan optimizer result is shown next to the one of Optim.jl. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 6b8f14a8-985d-58d3-b94c-f1d766750131
stan_bioassay = "
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=0> N;
  array[J] int<lower=0> y;
}
parameters {
  real alpha;
  real beta;
}
model {
  alpha ~ normal(0, 5);
  beta ~ normal(0, 10);
  y ~ binomial_logit(N, alpha + beta * x);
}
";

# ╔═╡ 30fe0da4-9067-52a9-9de9-6dcf636b2cb6
stan_schools = "
data {
  int<lower=0> J;
  vector[J] y;
  vector<lower=0>[J] sigma;
}
parameters {
  real mu;
  real<lower=0> tau;
  vector[J] theta;
}
model {
  mu ~ normal(0, 5);
  tau ~ normal(0, 5);
  theta ~ normal(mu, tau);
  y ~ normal(theta, sigma);
}
";

# ╔═╡ a1a0ebdd-db16-5497-a348-889f101f17ec
stan_schools_nc = "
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
  mu ~ normal(0, 5);
  tau ~ normal(0, 5);
  eta ~ std_normal();
  y ~ normal(theta, sigma);
}
";

# ╔═╡ e90605f0-0d68-545d-942d-b4baca416471
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ d036cecc-1048-5f3e-aaa8-1e5679647b6c
if compare_stan
	using CmdStan
end

# ╔═╡ d9554987-a84f-5b5b-9ecd-dc5c56aa05c3
if compare_stan
	res_bio = compare_with_stan("bioassay", stan_bioassay, bioassay_data, nuts;
		method = Sample(; num_samples = 4000), seed = 1)
	res_bio.comparison
end

# ╔═╡ bcbf5346-905f-58f5-803f-f8a0c78b2ba5
md" ###### CmdStan's Laplace method (mode with `jacobian = true`) as in the CmdStan notebook, and the Pareto ``\hat{k}`` of its importance ratios, next to that of `dhmc_quap`:"

# ╔═╡ a66028ae-7ffa-50b5-ac48-a194ea93d66d
if compare_stan
	let
		opt = stan(res_bio.model, Optimize(; jacobian = true); data = bioassay_data, seed = 1)
		lap_stan = DataFrame(stan(res_bio.model, CmdStan.Laplace(; mode = opt, draws = 4000); data = bioassay_data, seed = 1))
		DataFrame(method = ["dhmc_quap", "CmdStan Laplace"],
			mode_alpha = [q_bio.mode[1], DataFrame(opt).alpha[1]], mode_beta = [q_bio.mode[2], DataFrame(opt).beta[1]],
			sd_beta = [std(lap.beta), std(lap_stan.beta)],
			pareto_k = [k_lap, importance_weights(lap_stan.log_p__ .- lap_stan.log_q__)[2]])
	end
end

# ╔═╡ 1c463be0-8d6a-5a1d-8882-a9c3c76e0097
if compare_stan
	let
		fit = stan(StanModel("schools_13", stan_schools), Optimize(); data = sd, seed = 2, throw_on_error = false)
		(optim_jl = q_schools, stan = nrow(DataFrame(fit)) > 0 ? DataFrame(fit)[1, [:mu, :tau]] : "the optimizer stopped with an error")
	end
end

# ╔═╡ 0673529e-b04f-5d5b-8455-40ad6e06c107
if compare_stan
	res_nc = compare_with_stan("schools_nc", stan_schools_nc, sd, post_nc; seed = 3)
	res_nc.comparison
end

# ╔═╡ e110edf6-648b-577e-b2eb-9f33e6710423
if compare_stan
	stan_comparison = vcat(res_bio.comparison, res_nc.comparison; cols = :union)
end

# ╔═╡ 31588a31-dfb7-5e5e-945a-e5ee1f51f96a
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ 79e83ec2-5daf-5dde-aab3-a0d8817f14ff
if compare_stan
	stan_timing = DataFrame([res_bio.timing, res_nc.timing])
end

# ╔═╡ Cell order:
# ╠═019720ad-424a-56e5-a7e2-6db35aca650f
# ╠═325f01aa-4443-5112-904d-5056c59b914c
# ╠═ee17bc8b-b082-5847-a506-cbd8c7b9bac1
# ╟─903c855e-eb80-5133-86e8-fd6cfc7804b2
# ╟─6e3575f6-457d-5957-a298-a4a019e725eb
# ╠═2be59943-8a21-5bf7-9cb6-d70d84562f22
# ╟─d0e842ca-ca6b-5d6a-a03a-44adb3584cec
# ╟─be966d90-8a42-5617-8d6b-5190b8d240c2
# ╠═c56e2c2e-0d0b-53f6-9abc-535621e4c4e0
# ╟─4701a0c6-3173-5b14-b397-ea6c4d572336
# ╠═efb14acf-faa5-5d68-aab8-72583608ba4a
# ╠═cba01d3d-d794-54db-a70f-2585bd184a3b
# ╟─bd182d31-9e74-597c-87d3-513865e65267
# ╠═db4168d4-7373-5a5f-a0e4-2c3c5069acab
# ╠═405e5ad4-3860-5c23-954c-4452442bfe17
# ╟─fde4cdc6-255d-59fa-8e19-203b3377c818
# ╟─1b1682a4-32a6-551b-b141-873552a4853b
# ╠═da1603f3-a4d7-5eef-a90b-c7dd7eb11c81
# ╟─4ba1d0a7-44f5-56bd-9d96-12a2a104e2c4
# ╠═be43d275-6bfa-5e09-8292-8c9feb8a1cad
# ╠═c8179918-98a4-545a-944d-4cc7b8e5a477
# ╟─23ce151b-6347-5797-9b4f-bfc9d2e66d49
# ╠═6cb60b44-f714-58b2-9cc6-f8a8d783fd21
# ╟─10dd8b50-a300-50e6-a623-1727688bdd74
# ╠═5476b255-7775-5ca6-86de-477daf110a3d
# ╟─631cfee7-b62f-59d8-8efb-b9b7c7d22e77
# ╠═e8762d96-b018-5a00-82ae-12b9d31646f3
# ╠═8cbbeb99-8925-5d55-81b2-0c1cd970c1ac
# ╠═5862fbc9-f8a6-5bbd-80da-94704bd6ec48
# ╟─cd41d7ea-3abe-56a8-a600-3c4c9256142a
# ╟─62d7474b-4fde-52eb-b6d7-b50a0f5b7912
# ╠═6b8f14a8-985d-58d3-b94c-f1d766750131
# ╠═30fe0da4-9067-52a9-9de9-6dcf636b2cb6
# ╠═a1a0ebdd-db16-5497-a348-889f101f17ec
# ╠═e90605f0-0d68-545d-942d-b4baca416471
# ╠═d036cecc-1048-5f3e-aaa8-1e5679647b6c
# ╠═d9554987-a84f-5b5b-9ecd-dc5c56aa05c3
# ╟─bcbf5346-905f-58f5-803f-f8a0c78b2ba5
# ╠═a66028ae-7ffa-50b5-ac48-a194ea93d66d
# ╠═1c463be0-8d6a-5a1d-8882-a9c3c76e0097
# ╠═0673529e-b04f-5d5b-8455-40ad6e06c107
# ╠═e110edf6-648b-577e-b2eb-9f33e6710423
# ╟─31588a31-dfb7-5e5e-945a-e5ee1f51f96a
# ╠═79e83ec2-5daf-5dde-aab3-a0d8817f14ff
