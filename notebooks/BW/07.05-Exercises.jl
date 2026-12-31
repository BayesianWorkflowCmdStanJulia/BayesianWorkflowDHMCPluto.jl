### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ fa210092-0361-4fbf-a1fc-060a152f9564
using Pkg

# ╔═╡ e39d0211-0d41-46b2-8ea2-a78d1ce4f1a3
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 07032a3b-401f-444d-b00d-aa57dbd12a71
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ 4d73e393-0d1e-449a-b09d-18375a13b4f8
md" ## Chapter 7.5 - Prediction, generalization, and causal inference: exercises."

# ╔═╡ 3d47c876-198f-4bf3-9be0-75d36fcced39
md" ##### Set page layout for notebook."

# ╔═╡ d1cca790-95f0-49e5-9a1c-336c27f97ec7
notebook_layout()

# ╔═╡ 46eed3f0-d505-4590-9490-33ea1e03de7d
md"""
Worked versions of exercise 7.2 (type S and type M errors under selection on statistical significance) and exercise 7.4 (survey incentives, data from Singer et al. via the book's `exercises/chapter_07`). These are not in the book's code. The two Stan models of the CmdStan notebook are translated to DynamicHMC.jl; the Stan programs themselves run at the end of the notebook, for comparison.
"""

# ╔═╡ 009c68ce-276e-4539-9c29-6a2ec4dfade5
md" ### Exercise 7.2: selection on statistical significance."

# ╔═╡ 7970db75-6451-45c2-8394-f5b2daa65d8a
md"
True effects ``\theta_j \sim \text{normal}(\mu, \sigma)``, estimates ``\hat{\theta}_j \sim \text{normal}(\theta_j, 1)`` (so the estimate is the z-score), two-sided p-values. (a) The distributions of z-scores and p-values for a few ``(\mu, \sigma)``:
"

# ╔═╡ ac0ef676-f90a-4052-a62e-72f57122c24b
let
	rng = Xoshiro(1)
	settings = [(0.0, 0.0), (0.0, 1.0), (1.0, 0.5), (2.0, 2.0)]
	f = Figure(; size = (1100, 480))
	for (i, (μ, σ)) in enumerate(settings)
		zs = μ .+ σ .* randn(rng, 100_000) .+ randn(rng, 100_000)
		p = 2 .* ccdf.(Normal(), abs.(zs))
		ax = Axis(f[1, i]; title = "μ = $μ, σ = $σ", xlabel = "z")
		hist!(ax, clamp.(zs, -8, 8); bins = 60, color = :steelblue)
		hideydecorations!(ax)
		ax = Axis(f[2, i]; xlabel = "p-value")
		hist!(ax, p; bins = 20, color = :grey)
		hideydecorations!(ax)
	end
	f
end

# ╔═╡ cba1e5c4-36ff-45fc-b25c-3db9615c6805
md"
(b) Publish only the results with ``|z| > 1.96``. Type S error: the probability that a published estimate has the wrong sign. Type M error: the exaggeration factor, here the average ``|\hat{\theta}|`` over the average ``|\theta|`` among published results (the average of the ratios is unstable when ``\theta`` is near zero).
"

# ╔═╡ fd1804f6-2aa9-4343-bd5e-3c73908ef61f
function type_s_m(μ, σ; S = 200_000, rng = Xoshiro(2))
	θ = μ .+ σ .* randn(rng, S)
	est = θ .+ randn(rng, S)
	pub = abs.(est) .> 1.96
	(published = mean(pub), type_S = mean(sign.(est[pub]) .!= sign.(θ[pub])),
	 type_M = mean(abs.(est[pub])) / mean(abs.(θ[pub])))
end;

# ╔═╡ 0b0b7b32-c7bc-47bf-a2d8-32e5c2ffdd81
let
	σs = 0.1:0.1:3
	f = Figure(; size = (1000, 400))
	axS = Axis(f[1, 1]; xlabel = "σ (sd of true effects)", ylabel = "type S error")
	axM = Axis(f[1, 2]; xlabel = "σ (sd of true effects)", ylabel = "exaggeration (type M)", yscale = log10)
	for μ in (0.0, 0.5, 1.0, 2.0)
		r = type_s_m.(μ, σs)
		lines!(axS, σs, getfield.(r, :type_S); label = "μ = $μ")
		lines!(axM, σs, getfield.(r, :type_M); label = "μ = $μ")
	end
	axislegend(axS)
	f
end

# ╔═╡ beb2beb9-1798-4d5c-a6a4-32d6e16218f5
md"
When true effects are small compared with the standard error, the published estimates are badly exaggerated, and a sizable share has the wrong sign.
"

# ╔═╡ 20c16c03-4d4a-45b7-ba48-54b69e13a015
md" ### Exercise 7.4: the effects of survey incentives."

# ╔═╡ fdc769f1-84d1-4160-9c57-2368cf3a9f48
begin
	incentives = CSV.read(bw_datadir("incentives", "incentives.csv"), DataFrame)
	incentives.survey = groupindices(groupby(incentives, :sid))
	(conditions = nrow(incentives), surveys = maximum(incentives.survey))
end

# ╔═╡ 02fd980d-fde8-44a2-b06c-d51ab7a7a502
md"
(a) The increase in response rate over the lowest-value condition in the same survey, against the increase in incentive value, by mode:
"

# ╔═╡ 6526df6a-6df7-47d8-bc64-6ec1f62f71fa
let
	d = dropmissing(incentives, [:r_dif, :v_dif])
	f = Figure(; size = (750, 420))
	ax = Axis(f[1, 1]; xlabel = "Increase in incentive value (1999 dollars)", ylabel = "Increase in response rate")
	for (m, label, color) in [(-0.5, "telephone", :blue), (0.5, "face-to-face", :red)]
		s = d[d.m .== m, :]
		scatter!(ax, s.v_dif, s.r_dif; color, label)
	end
	hlines!(ax, [0]; color = :grey)
	axislegend(ax; position = :rb)
	f
end

# ╔═╡ 940f6c5b-5555-4dbf-b8ce-4dd4be52d1ef
md"
(b) A hierarchical linear model for all 101 conditions: a varying intercept for each survey and an incentive effect that depends on value (per \$10), timing, form, mode and burden, plus the value × mode interaction. The data-level sd combines the binomial sampling variance ``r(1-r)/n`` with extra variation ``\sigma``. Strong priors, normal(0, 0.1) on all effects (response rates change by a few percentage points), keep the estimates stable.
"

# ╔═╡ 5ccc28cf-b50d-4a84-982e-45eccbce653d
incentive_data = (N = nrow(incentives), J = maximum(incentives.survey), survey = incentives.survey,
	r = incentives.r, n = Float64.(incentives.basen), I = Float64.(incentives.I), v = incentives.v,
	t = incentives.t, f = incentives.f, m = incentives.m, b = incentives.b);

# ╔═╡ e1617647-ed7e-4de8-b272-b5cb9622e5df
md"""###### The DynamicHMC translation: the `transformed data` (`se` and the design matrix `X`) are computed once, when the struct is built; the varying intercepts are non-centered, as in Stan. `transformed parameters` `a` is computed in the log density and again from the draws. Stan's `Sample(; delta = 0.95)` becomes a target acceptance rate of 0.95 in DynamicHMC's step size adaptation.
```stan
data {
  int<lower=0> N, J;
  array[N] int<lower=1, upper=J> survey;
  vector[N] r, n, I, v, t, f, m, b;
}
transformed data {
  vector[N] se = sqrt(r .* (1 - r) ./ n);
  matrix[N, 7] X = append_col(append_col(append_col(I, I .* v / 10), append_col(I .* t, I .* f)),
                              append_col(append_col(I .* m, I .* b), I .* v / 10 .* m));
}
parameters {
  real mu_a;
  real<lower=0> tau_a;
  vector[J] z_a;
  vector[7] beta;
  real<lower=0> sigma;
}
transformed parameters {
  vector[J] a = mu_a + tau_a * z_a;
}
model {
  mu_a ~ normal(0.5, 0.3);
  tau_a ~ normal(0, 0.3);
  z_a ~ std_normal();
  beta ~ normal(0, 0.1);
  sigma ~ normal(0, 0.1);
  r ~ normal(a[survey] + X * beta, sqrt(square(sigma) + square(se)));
}
```
"""

# ╔═╡ 0c65cbf3-e5d6-4ccd-90ac-7139fddca719
begin
	# Stan's transformed data: the incentive design matrix, value per $10
	incentive_X(I, v, t, f, m, b) =
		hcat(I, I .* v ./ 10, I .* t, I .* f, I .* m, I .* b, I .* v ./ 10 .* m)
	struct IncentivesLinear
		survey::Vector{Int}
		r::Vector{Float64}
		se::Vector{Float64}
		X::Matrix{Float64}
	end
	IncentivesLinear(d) = IncentivesLinear(d.survey, d.r, sqrt.(d.r .* (1 .- d.r) ./ d.n),
		incentive_X(d.I, d.v, d.t, d.f, d.m, d.b))
	function (m::IncentivesLinear)(θ)
		(; mu_a, tau_a, z_a, beta, sigma) = θ
		a = mu_a .+ tau_a .* z_a
		mu = a[m.survey] .+ m.X * beta
		logpdf(Normal(0.5, 0.3), mu_a) + logpdf(Normal(0, 0.3), tau_a) +
			sum(z -> logpdf(Normal(), z), z_a) + sum(b -> logpdf(Normal(0, 0.1), b), beta) +
			logpdf(Normal(0, 0.1), sigma) +
			sum(logpdf.(Normal.(mu, sqrt.(sigma^2 .+ m.se .^ 2)), m.r))
	end
	t_inc(J) = as((mu_a = asℝ, tau_a = asℝ₊, z_a = as(Vector, J), beta = as(Vector, 7), sigma = asℝ₊))
end;

# ╔═╡ b4db5ff0-3f1a-4b22-bc0d-849ffb99b14a
begin
	m_inc = IncentivesLinear(incentive_data)
	r_inc = dhmc_sample(m_inc, t_inc(incentive_data.J); rng = Xoshiro(1),
		warmup_stages = default_warmup_stages(; stepsize_adaptation = DualAveraging(δ = 0.95)))
	post_inc = posterior_df(r_inc)
	# transformed parameters a
	for j in 1:incentive_data.J
		post_inc[!, "a.$j"] = post_inc.mu_a .+ post_inc.tau_a .* post_inc[:, "z_a.$j"]
	end
	names_beta = ["incentive", "value per \$10", "timing (before − after)", "form (cash − gift)",
		"mode (face-to-face − phone)", "burden (high − low)", "value × mode"]
	let
		s = dhmc_summary(r_inc)
		bs = ["beta.$k" for k in 1:7]
		DataFrame(effect = names_beta, mean = [mean(post_inc[:, b]) for b in bs], sd = [std(post_inc[:, b]) for b in bs],
			q05 = [quantile(post_inc[:, b], 0.05) for b in bs], q95 = [quantile(post_inc[:, b], 0.95) for b in bs],
			R_hat = [s.rhat[findfirst(==(b), s.parameters)] for b in bs])
	end
end

# ╔═╡ 092fde21-8bab-42b8-989c-bc0a47337b51
tree_summary(r_inc)

# ╔═╡ 5cd92c9b-8dd4-4220-99ab-76d468e2a51f
md"
Incentives raise response rates by a few percentage points, more for higher values (about 1.4 points per \$10) and when given before the survey rather than promised. The estimates for form (cash versus gift) and mode are uncertain even in sign. Gelman, Stevens and Chan (2003) found cash better than gifts; with these strong priors and this simple model the data do not settle it. The priors keep the interactions from producing wild estimates.

(c) A nonlinear version: the number of respondents (``r \times n``, rounded) is binomial on the logit scale, with a normal error term per condition for overdispersion. The incentive effect on the probability scale depends on the baseline response rate, so it is summarized as an average predictive comparison over the incentive conditions (Section 7.1):
"

# ╔═╡ 1df85e3c-1c9d-4b45-a9c7-a0588fdb61c8
md"""###### The DynamicHMC translation: `binomial_logit` is `binomial_logit_lpmf` of BayesianWorkflow.jl; the error terms `eps` are 101 more parameters. The generated quantity `apc_incentive` is computed from the draws.
```stan
data {
  int<lower=0> N, J;
  array[N] int<lower=1, upper=J> survey;
  array[N] int<lower=0> n, y;
  vector[N] I, v, t, f, m, b;
}
transformed data {
  matrix[N, 7] X = append_col(append_col(append_col(I, I .* v / 10), append_col(I .* t, I .* f)),
                              append_col(append_col(I .* m, I .* b), I .* v / 10 .* m));
}
parameters {
  real mu_a;
  real<lower=0> tau_a;
  vector[J] z_a;
  vector[7] beta;
  real<lower=0> sigma;
  vector[N] eps;
}
transformed parameters {
  vector[J] a = mu_a + tau_a * z_a;
  vector[N] eta = a[survey] + X * beta + sigma * eps;
}
model {
  mu_a ~ normal(0, 1.5);
  tau_a ~ normal(0, 1.5);
  z_a ~ std_normal();
  beta ~ normal(0, 0.5);
  sigma ~ normal(0, 0.5);
  eps ~ std_normal();
  y ~ binomial_logit(n, eta);
}
generated quantities {
  real apc_incentive;
  {
    vector[N] diff = inv_logit(eta) - inv_logit(eta - X * beta);
    apc_incentive = dot_product(diff, I) / sum(I);
  }
}
```
"""

# ╔═╡ 0a0b43f9-fddd-47de-8e56-28bc44ba8465
begin
	struct IncentivesLogit
		survey::Vector{Int}
		n::Vector{Int}
		y::Vector{Int}
		X::Matrix{Float64}
	end
	function (m::IncentivesLogit)(θ)
		(; mu_a, tau_a, z_a, beta, sigma, eps) = θ
		a = mu_a .+ tau_a .* z_a
		eta = a[m.survey] .+ m.X * beta .+ sigma .* eps
		logpdf(Normal(0, 1.5), mu_a) + logpdf(Normal(0, 1.5), tau_a) +
			sum(z -> logpdf(Normal(), z), z_a) + sum(b -> logpdf(Normal(0, 0.5), b), beta) +
			logpdf(Normal(0, 0.5), sigma) + sum(e -> logpdf(Normal(), e), eps) +
			sum(binomial_logit_lpmf.(m.y, m.n, eta))
	end
	t_inc_logit(J, N) = as((mu_a = asℝ, tau_a = asℝ₊, z_a = as(Vector, J), beta = as(Vector, 7),
		sigma = asℝ₊, eps = as(Vector, N)))
end;

# ╔═╡ ee3316d6-4859-4782-bb42-bb60111bfdf2
begin
	logit_data = (N = incentive_data.N, J = incentive_data.J, survey = incentives.survey, n = incentives.basen,
		y = round.(Int, incentives.r .* incentives.basen), I = incentive_data.I, v = incentives.v,
		t = incentives.t, f = incentives.f, m = incentives.m, b = incentives.b)
	m_inc_logit = IncentivesLogit(logit_data.survey, logit_data.n, logit_data.y,
		incentive_X(logit_data.I, logit_data.v, logit_data.t, logit_data.f, logit_data.m, logit_data.b))
	r_inc_logit = dhmc_sample(m_inc_logit, t_inc_logit(logit_data.J, logit_data.N); rng = Xoshiro(1),
		warmup_stages = default_warmup_stages(; stepsize_adaptation = DualAveraging(δ = 0.95)))
	post_inc_logit = posterior_df(r_inc_logit)
	# generated quantity: the average predictive comparison of the incentives as given
	post_inc_logit.apc_incentive = let
		X, I = m_inc_logit.X, logit_data.I
		map(1:nrow(post_inc_logit)) do s
			row = post_inc_logit[s, :]
			a = row.mu_a .+ row.tau_a .* [row["z_a.$j"] for j in 1:logit_data.J]
			beta = [row["beta.$k"] for k in 1:7]
			eps = [row["eps.$i"] for i in 1:logit_data.N]
			eta = a[logit_data.survey] .+ X * beta .+ row.sigma .* eps
			sum(I .* (logistic.(eta) .- logistic.(eta .- X * beta))) / sum(I)
		end
	end
	let
		s = dhmc_summary(post_inc_logit)
		ps = [["beta.$k" for k in 1:7]; "sigma"; "apc_incentive"]
		DataFrame(name = ps, mean = [mean(post_inc_logit[:, p]) for p in ps], sd = [std(post_inc_logit[:, p]) for p in ps],
			q05 = [quantile(post_inc_logit[:, p], 0.05) for p in ps], q95 = [quantile(post_inc_logit[:, p], 0.95) for p in ps],
			R_hat = [s.rhat[findfirst(==(p), s.parameters)] for p in ps])
	end
end

# ╔═╡ 4c512639-2e1c-45db-ab8a-44588687c803
tree_summary(r_inc_logit)

# ╔═╡ 3835efe5-0725-45f9-af31-630915db7183
md"
`apc_incentive` is the average increase in response probability due to the incentives as given, over the 65 incentive conditions; it is close to the linear model's estimates, while the logit model keeps every prediction between 0 and 1.
"

# ╔═╡ bf82f1ee-3b33-4e66-bdcc-dc65887402c7
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, and both posteriors side by side (for the logit model also the generated quantity `apc_incentive`). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ f3f8e1c2-dbf0-411a-aca4-d3fba5ec7cb9
stan_incentives_linear = "
data {
  int<lower=0> N, J;
  array[N] int<lower=1, upper=J> survey;
  vector[N] r, n, I, v, t, f, m, b;
}
transformed data {
  vector[N] se = sqrt(r .* (1 - r) ./ n);
  matrix[N, 7] X = append_col(append_col(append_col(I, I .* v / 10), append_col(I .* t, I .* f)),
                              append_col(append_col(I .* m, I .* b), I .* v / 10 .* m));
}
parameters {
  real mu_a;
  real<lower=0> tau_a;
  vector[J] z_a;
  vector[7] beta;
  real<lower=0> sigma;
}
transformed parameters {
  vector[J] a = mu_a + tau_a * z_a;
}
model {
  mu_a ~ normal(0.5, 0.3);
  tau_a ~ normal(0, 0.3);
  z_a ~ std_normal();
  beta ~ normal(0, 0.1);
  sigma ~ normal(0, 0.1);
  r ~ normal(a[survey] + X * beta, sqrt(square(sigma) + square(se)));
}
";

# ╔═╡ a4d860d0-6f36-4879-b77f-23a19aacdf38
stan_incentives_logit = "
data {
  int<lower=0> N, J;
  array[N] int<lower=1, upper=J> survey;
  array[N] int<lower=0> n, y;
  vector[N] I, v, t, f, m, b;
}
transformed data {
  matrix[N, 7] X = append_col(append_col(append_col(I, I .* v / 10), append_col(I .* t, I .* f)),
                              append_col(append_col(I .* m, I .* b), I .* v / 10 .* m));
}
parameters {
  real mu_a;
  real<lower=0> tau_a;
  vector[J] z_a;
  vector[7] beta;
  real<lower=0> sigma;
  vector[N] eps;
}
transformed parameters {
  vector[J] a = mu_a + tau_a * z_a;
  vector[N] eta = a[survey] + X * beta + sigma * eps;
}
model {
  mu_a ~ normal(0, 1.5);
  tau_a ~ normal(0, 1.5);
  z_a ~ std_normal();
  beta ~ normal(0, 0.5);
  sigma ~ normal(0, 0.5);
  eps ~ std_normal();
  y ~ binomial_logit(n, eta);
}
generated quantities {
  real apc_incentive;
  {
    vector[N] diff = inv_logit(eta) - inv_logit(eta - X * beta);
    apc_incentive = dot_product(diff, I) / sum(I);
  }
}
";

# ╔═╡ dd5fd8bd-2cf5-459c-8246-e555fa3a992e
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 02bba690-067f-47eb-a044-bc9cc511f369
if compare_stan
	using CmdStan
end

# ╔═╡ 9e270051-97bf-4fa5-9f11-b5c4cd1faa6d
if compare_stan
	res_inc = compare_with_stan("incentives_linear", stan_incentives_linear, incentive_data, post_inc;
		seed = 1, method = Sample(; delta = 0.95))
	res_inc_logit = compare_with_stan("incentives_logit", stan_incentives_logit, logit_data, post_inc_logit;
		seed = 1, method = Sample(; delta = 0.95))
	stan_comparison = vcat(res_inc.comparison, res_inc_logit.comparison; cols = :union)
end

# ╔═╡ 5b0091e6-8736-47c3-b40a-8cf58544c941
md"
###### Elapsed times in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, the number to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"

# ╔═╡ feb01489-9763-4e35-8d41-d1c07818b286
if compare_stan
	stan_timing = DataFrame([res_inc.timing, res_inc_logit.timing])
end

# ╔═╡ Cell order:
# ╠═fa210092-0361-4fbf-a1fc-060a152f9564
# ╠═e39d0211-0d41-46b2-8ea2-a78d1ce4f1a3
# ╠═07032a3b-401f-444d-b00d-aa57dbd12a71
# ╟─4d73e393-0d1e-449a-b09d-18375a13b4f8
# ╟─3d47c876-198f-4bf3-9be0-75d36fcced39
# ╠═d1cca790-95f0-49e5-9a1c-336c27f97ec7
# ╟─46eed3f0-d505-4590-9490-33ea1e03de7d
# ╟─009c68ce-276e-4539-9c29-6a2ec4dfade5
# ╟─7970db75-6451-45c2-8394-f5b2daa65d8a
# ╠═ac0ef676-f90a-4052-a62e-72f57122c24b
# ╟─cba1e5c4-36ff-45fc-b25c-3db9615c6805
# ╠═fd1804f6-2aa9-4343-bd5e-3c73908ef61f
# ╠═0b0b7b32-c7bc-47bf-a2d8-32e5c2ffdd81
# ╟─beb2beb9-1798-4d5c-a6a4-32d6e16218f5
# ╟─20c16c03-4d4a-45b7-ba48-54b69e13a015
# ╠═fdc769f1-84d1-4160-9c57-2368cf3a9f48
# ╟─02fd980d-fde8-44a2-b06c-d51ab7a7a502
# ╠═6526df6a-6df7-47d8-bc64-6ec1f62f71fa
# ╟─940f6c5b-5555-4dbf-b8ce-4dd4be52d1ef
# ╠═5ccc28cf-b50d-4a84-982e-45eccbce653d
# ╟─e1617647-ed7e-4de8-b272-b5cb9622e5df
# ╠═0c65cbf3-e5d6-4ccd-90ac-7139fddca719
# ╠═b4db5ff0-3f1a-4b22-bc0d-849ffb99b14a
# ╠═092fde21-8bab-42b8-989c-bc0a47337b51
# ╟─5cd92c9b-8dd4-4220-99ab-76d468e2a51f
# ╟─1df85e3c-1c9d-4b45-a9c7-a0588fdb61c8
# ╠═0a0b43f9-fddd-47de-8e56-28bc44ba8465
# ╠═ee3316d6-4859-4782-bb42-bb60111bfdf2
# ╠═4c512639-2e1c-45db-ab8a-44588687c803
# ╟─3835efe5-0725-45f9-af31-630915db7183
# ╟─bf82f1ee-3b33-4e66-bdcc-dc65887402c7
# ╠═f3f8e1c2-dbf0-411a-aca4-d3fba5ec7cb9
# ╠═a4d860d0-6f36-4879-b77f-23a19aacdf38
# ╠═dd5fd8bd-2cf5-459c-8246-e555fa3a992e
# ╠═02bba690-067f-47eb-a044-bc9cc511f369
# ╠═9e270051-97bf-4fa5-9f11-b5c4cd1faa6d
# ╟─5b0091e6-8736-47c3-b40a-8cf58544c941
# ╠═feb01489-9763-4e35-8d41-d1c07818b286
