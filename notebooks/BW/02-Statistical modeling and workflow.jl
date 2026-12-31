### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 384b9d2e-2275-41e0-a989-4a30a4b88e6a
using Pkg

# ╔═╡ 8bbd19fb-698c-4089-bdeb-7d320747fd17
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ d2219471-557d-4a6f-ab01-d767c271cd19
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ ec22aaa9-0cf3-461a-87b1-d7bdd544ada2
md" ## Chapter 2 - Statistical modeling and workflow."

# ╔═╡ e7935905-b983-4752-8afa-3a8ae31964fb
md" ##### Set page layout for notebook."

# ╔═╡ 82d02773-f0b1-43aa-aeec-793272f889b1
notebook_layout()

# ╔═╡ efd98fca-fe9e-427e-92a5-29554dadd9ff
md"
Chapter 2 has no code or data in the book's repository. This notebook illustrates three of its ideas with simulated data:

* Section 2.1: a joint distribution of predictions, as a matrix of simulations, answers questions that separate predictions cannot.
* Section 2.3: the four modeling scenarios, from a model that contains the true process to a model with a programming error.
* Exercise 2.4: the cell cultures in dishes, analysed with 30 or with 5 observations per treatment, and with a hierarchical model.

The Stan models of the CmdStan notebook are translated to DynamicHMC.jl; the Stan programs themselves run at the end of the notebook, to compare the posteriors.
"

# ╔═╡ 13195107-c0af-48ca-9fa2-1030ee1f5c8f
md" ### 2.1 A joint distribution as a matrix of simulations."

# ╔═╡ 19227cea-c677-445a-8286-a53297a45078
md"
The book's example is a forecast of the electoral votes in a U.S. presidential election. The state outcomes are dependent, so the national result cannot be built from 50 separate state forecasts. The numbers below are **invented** (50 imaginary states); only the structure matters.

The forecast vote share in state ``j`` is ``\tilde{y}_j = \mu_j + \delta + \epsilon_j``, with a national error ``\delta`` shared by all states and a state error ``\epsilon_j``. Each row of the matrix of simulations is one draw of all 50 state outcomes, and the electoral votes of the candidate are ``\sum_j E_j \, 1(\tilde{y}_j > 0.5)``.
"

# ╔═╡ 4c930efd-fe7e-4693-815b-47c9ca67fc2c
begin
	Random.seed!(2)
	n_states = 50
	E = rand(3:40, n_states)                      # invented electoral votes
	μ = clamp.(0.5 .+ 0.08 .* randn(n_states), 0.3, 0.7)    # invented forecast means
	σ_national, σ_state = 0.025, 0.025
	n_draws = 10_000
end;

# ╔═╡ 15f4c084-f162-400c-a66c-b14ab85cb9df
begin
	# Joint simulations: one shared national error per draw
	δ = σ_national .* randn(n_draws)
	y_joint = μ' .+ δ .+ σ_state .* randn(n_draws, n_states)

	# Wrong: the same marginal uncertainty for every state, but independent states
	σ_total = sqrt(σ_national^2 + σ_state^2)
	y_indep = μ' .+ σ_total .* randn(n_draws, n_states)

	ev_joint = vec(sum((y_joint .> 0.5) .* E'; dims = 2))
	ev_indep = vec(sum((y_indep .> 0.5) .* E'; dims = 2))
	majority = sum(E) ÷ 2 + 1
end;

# ╔═╡ a3377442-3128-4bff-8927-af775e3d5ebc
DataFrame(
	simulation = ["joint", "independent states"],
	mean_ev = [mean(ev_joint), mean(ev_indep)],
	sd_ev = [std(ev_joint), std(ev_indep)],
	pr_majority = [mean(ev_joint .>= majority), mean(ev_indep .>= majority)])

# ╔═╡ b3c250c1-ce50-4dbc-90a6-39c3860b159c
let
	f = Figure(; size = default_figure_resolution)
	for (i, (ev, title)) in enumerate([(ev_joint, "Joint simulations of the 50 states"),
			(ev_indep, "Treating the states as independent")])
		ax = Axis(f[1, i]; title, xlabel = "Electoral votes", ylabel = "Draws")
		xlims!(ax, extrema(vcat(ev_joint, ev_indep))...)
		hist!(ax, ev; bins = 50, color = :lightgrey, strokewidth = 1, strokecolor = :grey)
		vlines!(ax, [majority]; color = :red)
	end
	f
end

# ╔═╡ bb0fa815-7479-4a51-9f8b-6d64043050b3
md"
Both sets of simulations have the same forecast for every single state, but ignoring the shared national error makes the forecast of the total far too certain.
"

# ╔═╡ f50dc082-3eae-4733-ad90-9e3ae74763c0
md" ### 2.3 Four modeling scenarios."

# ╔═╡ 158df6f2-2308-42b9-b613-b15dc36aa611
md"
All four scenarios use the same kind of data: ``y`` depends on ``x`` through a quadratic curve. The truth is known because we simulate it.

1. The model includes the process that generated the data.
2. The model does not contain the true process, but reproduces the important aspects of the data.
3. The model misses an important aspect of the data.
4. The coded model is not the model we meant to fit.
"

# ╔═╡ fe5b7493-e08c-4a40-8259-f73da021a2b7
true_pars = (a = 1.0, b = 2.0, c = -0.8, sigma = 0.5);

# ╔═╡ e653452f-b098-4b4b-ad4c-3d615d0a8886
function simulate_data(n; noise = :normal, seed = 1)
	rng = Xoshiro(seed)
	x = sort(4 .* rand(rng, n) .- 2)
	e = noise === :normal ? randn(rng, n) : rand(rng, TDist(4), n) ./ sqrt(2)
	y = true_pars.a .+ true_pars.b .* x .+ true_pars.c .* x .^ 2 .+ true_pars.sigma .* e
	DataFrame(; x, y)
end

# ╔═╡ 13af4b5f-46eb-4e13-bd6e-8dce76337e31
md" ##### The models: a quadratic and a linear regression."

# ╔═╡ 74d330fe-898f-42cd-8d07-4313d7d43b59
md"""###### The Stan model of the quadratic regression (`stan_quadratic`):
```stan
data {
  int N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real a, b, c;
  real<lower=0> sigma;
}
model {
  {a, b, c} ~ normal(0, 5);
  sigma ~ exponential(1);
  y ~ normal(a + b * x + c * square(x), sigma);
}
generated quantities {
  vector[N] log_lik;
  array[N] real y_rep;
  for (i in 1:N) {
    real mu_i = a + b * x[i] + c * square(x[i]);
    log_lik[i] = normal_lpdf(y[i] | mu_i, sigma);
    y_rep[i] = normal_rng(mu_i, sigma);
  }
}
```
###### The DynamicHMC translation. `mu` is the linear predictor of an observation; `loglik_terms` is Stan's `log_lik`, and the log density is the prior plus its sum. The `generated quantities` (`log_lik`, `y_rep`) are computed from the draws in `fit_model` below, for all three models."""

# ╔═╡ efd9ff88-14fd-4477-a38c-67e126f2c2e8
begin
	struct Quadratic
		x::Vector{Float64}
		y::Vector{Float64}
	end
	mu(::Quadratic, θ, x) = θ.a + θ.b * x + θ.c * x^2
	loglik_terms(m, θ) = [logpdf(Normal(mu(m, θ, m.x[i]), θ.sigma), m.y[i]) for i in eachindex(m.y)]
	(m::Quadratic)(θ) = logpdf(Normal(0, 5), θ.a) + logpdf(Normal(0, 5), θ.b) + logpdf(Normal(0, 5), θ.c) +
		logpdf(Exponential(1), θ.sigma) + sum(loglik_terms(m, θ))
	t_quadratic = as((a = asℝ, b = asℝ, c = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 993664bb-3c96-49c0-955a-b01ccf5cc281
md"""###### The Stan model of the linear regression (`stan_linear`):
```stan
data {
  int N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real a, b;
  real<lower=0> sigma;
}
model {
  {a, b} ~ normal(0, 5);
  sigma ~ exponential(1);
  y ~ normal(a + b * x, sigma);
}
generated quantities {
  vector[N] log_lik;
  array[N] real y_rep;
  for (i in 1:N) {
    log_lik[i] = normal_lpdf(y[i] | a + b * x[i], sigma);
    y_rep[i] = normal_rng(a + b * x[i], sigma);
  }
}
```
###### The DynamicHMC translation, with `loglik_terms` of the quadratic model:"""

# ╔═╡ 60e3a3f0-cdae-4e5d-b7fa-854c3c0b6356
begin
	struct Linear
		x::Vector{Float64}
		y::Vector{Float64}
	end
	mu(::Linear, θ, x) = θ.a + θ.b * x
	(m::Linear)(θ) = logpdf(Normal(0, 5), θ.a) + logpdf(Normal(0, 5), θ.b) +
		logpdf(Exponential(1), θ.sigma) + sum(loglik_terms(m, θ))
	t_linear = as((a = asℝ, b = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 9e3db823-86aa-4cc6-a037-c5c10159ecf5
md"
The model for scenario 4 is the quadratic model with a typical slip: the scale of the normal distribution is written as ``\sigma^2``, as in the ``\text{normal}(\mu, \sigma^2)`` notation of many textbooks, while Stan expects the standard deviation. In the CmdStan notebook the slip is made with `replace` on the program text of `stan_quadratic`, which changes only the `model` block: the `generated quantities` (`log_lik`, `y_rep`) still use ``\sigma``.
"

# ╔═╡ 0077ed02-3ceb-4505-99e0-8ae171953cdc
md"""###### The Stan model of scenario 4 (`stan_buggy`), as it results from the `replace`:
```stan
data {
  int N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real a, b, c;
  real<lower=0> sigma;
}
model {
  {a, b, c} ~ normal(0, 5);
  sigma ~ exponential(1);
  y ~ normal(a + b * x + c * square(x), sigma^2);
}
generated quantities {
  vector[N] log_lik;
  array[N] real y_rep;
  for (i in 1:N) {
    real mu_i = a + b * x[i] + c * square(x[i]);
    log_lik[i] = normal_lpdf(y[i] | mu_i, sigma);
    y_rep[i] = normal_rng(mu_i, sigma);
  }
}
```
###### The DynamicHMC translation makes the same slip in its log density; `loglik_terms` (the generated `log_lik`) keeps ``\sigma``, as the Stan program does."""

# ╔═╡ f3630769-7c33-4662-bda5-441c63e0aaba
begin
	struct QuadraticBuggy
		x::Vector{Float64}
		y::Vector{Float64}
	end
	mu(::QuadraticBuggy, θ, x) = θ.a + θ.b * x + θ.c * x^2
	(m::QuadraticBuggy)(θ) = logpdf(Normal(0, 5), θ.a) + logpdf(Normal(0, 5), θ.b) + logpdf(Normal(0, 5), θ.c) +
		logpdf(Exponential(1), θ.sigma) +
		sum(logpdf(Normal(mu(m, θ, m.x[i]), θ.sigma^2), m.y[i]) for i in eachindex(m.y))
end;

# ╔═╡ dc62f48b-8f6c-4678-8109-2b6c628c8489
md"
`fit_model` samples a model with DynamicHMC.jl and computes Stan's `generated quantities` from the draws: `log_lik` with `pointwise_loglik` and `y_rep` with a seeded random number generator.
"

# ╔═╡ f4c08e3a-5749-40e8-8f06-19b3bb23feca
function fit_model(M, t, df; seed = 1)
	m = M(df.x, df.y)
	r = dhmc_sample(m, t; rng = Xoshiro(seed))
	pars = posterior_df(r)
	log_lik = pointwise_loglik(θ -> loglik_terms(m, θ), r)
	rng = Xoshiro(seed + 1)
	y_rep = [rand(rng, Normal(mu(m, pars[d, :], m.x[i]), pars.sigma[d])) for d in 1:nrow(pars), i in eachindex(m.x)]
	(; r, pars, log_lik, y_rep, loo = psisloo(log_lik))
end

# ╔═╡ fc2606aa-afdf-4aa7-9d21-9ab46930f8bb
function recovery(pars)
	df = model_summary(pars, names(pars))
	truth = [getproperty(true_pars, Symbol(p)) for p in df.parameters]
	lower = [quantile(pars[:, p], 0.05) for p in df.parameters]
	upper = [quantile(pars[:, p], 0.95) for p in df.parameters]
	DataFrame(parameter = df.parameters, truth = truth, median = df.median,
		q05 = lower, q95 = upper, covered = lower .<= truth .<= upper)
end

# ╔═╡ 484d85ef-dde0-423f-91e1-5fdb6d63b7a0
md" #### Scenario 1: the model includes the process that generated the data."

# ╔═╡ 2f62a7e3-1bcb-44e0-98c9-ce4f51f888ff
begin
	d1 = simulate_data(100; noise = :normal, seed = 1)
	s1 = fit_model(Quadratic, t_quadratic, d1)
	recovery(s1.pars)
end

# ╔═╡ c31611e9-d12c-40a5-9e87-35cd0018576d
md"
All 90% intervals cover the values used to simulate the data. This is the only scenario in which we can check that directly, which is why simulated-data experiments are so useful for building trust in a model and its computation.
"

# ╔═╡ 3e5fbd4d-72be-4e84-8624-aadb9c5079c9
md" #### Scenario 2: a good model that is not the true model."

# ╔═╡ e4fe6a59-ef88-49f3-8f4c-0c6288a50b78
md"
Now the errors come from a Student-t distribution with 4 degrees of freedom, scaled so that their standard deviation is ``\sigma`` again. The quadratic model with normal errors does not contain this process.
"

# ╔═╡ fa345296-93f8-495a-a997-698882a0812c
begin
	d2 = simulate_data(100; noise = :t, seed = 2)
	s2 = fit_model(Quadratic, t_quadratic, d2)
	recovery(s2.pars)
end

# ╔═╡ d1e77ee4-79c6-4093-8b0a-91fa947038cc
md" #### Scenario 3: a model that misses an important aspect of the data."

# ╔═╡ 59652dc2-c521-4a01-abc1-d5c3d5a16aec
begin
	s3 = fit_model(Linear, t_linear, d1)
	model_summary(s3.pars, names(s3.pars))
end

# ╔═╡ 1f2b4dfa-a9a6-442d-b32d-eaf3255e50ad
md"
The linear model fits without any computational problem, so the fit alone tells us nothing. A posterior predictive check shows the misfit: the replicated data from the linear model cannot reproduce the curvature in the data.
"

# ╔═╡ 77e2d432-a050-41df-a961-4a495f8387b4
function ppc_plot!(f, pos, d, s, title)
	ax = Axis(f[pos...]; title, xlabel = "x", ylabel = "y")
	for i in 1:25
		scatter!(ax, d.x, s.y_rep[i, :]; color = (:grey, 0.15), markersize = 4)
	end
	scatter!(ax, d.x, d.y; color = :black, markersize = 6)
	ax
end

# ╔═╡ f899ac25-da12-44d9-8e68-5963171e4cab
let
	f = Figure(; size = default_figure_resolution)
	ppc_plot!(f, (1, 1), d1, s1, "Scenario 1: quadratic model")
	ppc_plot!(f, (1, 2), d2, s2, "Scenario 2: quadratic model, t errors")
	ppc_plot!(f, (1, 3), d1, s3, "Scenario 3: linear model")
	f
end

# ╔═╡ b11a5fb3-735c-4dc7-ace4-bae1e5e14c0f
md"
A numerical check: the mean of ``y`` among the 20% of observations with the largest ``|x|``, for the data and for each replicated dataset. The posterior predictive p-value is the share of replications with a smaller value than the data.
"

# ╔═╡ 3abf7632-c74c-4c99-96b8-240aa5c19400
let
	idx(d) = sortperm(abs.(d.x); rev = true)[1:20]
	T(d, yy) = mean(yy[idx(d)])
	rows = map([("scenario 1", d1, s1), ("scenario 2", d2, s2), ("scenario 3", d1, s3)]) do (name, d, s)
		t_rep = [T(d, s.y_rep[i, :]) for i in 1:size(s.y_rep, 1)]
		(scenario = name, T_data = T(d, d.y), T_rep_mean = mean(t_rep), p_value = mean(t_rep .< T(d, d.y)))
	end
	DataFrame(rows)
end

# ╔═╡ 0e1264ab-7926-4445-a581-710ea981ceff
md"
Leave-one-out cross validation (PSIS-LOO) of the two models fitted to the same data says the same thing in terms of predictive performance:
"

# ╔═╡ 413c4084-2cf1-40da-b291-8e51413f0b23
DataFrame(model = ["quadratic", "linear"],
	elpd_loo = [s1.loo[1], s3.loo[1]],
	pareto_k = [pk_qualify(s1.loo[3]), pk_qualify(s3.loo[3])])

# ╔═╡ 8e2dcf08-0e9e-432a-bd5f-f06c0bdb9945
md" #### Scenario 4: the coded model is not the model we meant to fit."

# ╔═╡ 89100d87-42a8-47c6-830e-221e5b8b82b4
begin
	s4 = fit_model(QuadraticBuggy, t_quadratic, d1)
	recovery(s4.pars)
end

# ╔═╡ 3c1e5b85-ed3b-4759-8c7b-2911b2e6a26d
md"
Again the fit runs without any warning, and a posterior predictive check would even look fine, as the model still fits the data (with ``\sigma^2`` playing the role of the standard deviation). Only the comparison with the known value used to simulate the data shows the problem: the interval for ``\sigma`` does not contain 0.5, because the posterior of ``\sigma`` is near ``\sqrt{0.5} \approx 0.71``. This is the reason to fit a new model to simulated data first.
"

# ╔═╡ 89974f72-1a3f-4831-a714-ae67bce6bbb2
md" ### Exercise 2.4: cell cultures in dishes."

# ╔═╡ 9d89d176-2b65-4d0a-a629-f9298f7beb36
md"
Two treatments, five dishes per treatment and six cultures per dish. The classical estimate of the treatment effect is the difference of the two averages under either analysis; only its standard error differs:

1. ``n = 30`` per treatment, treating all cultures as independent.
2. ``n = 5`` per treatment, using the dish means.

Simulate the experiment many times, with and without dish effects (standard deviation ``\tau`` of the dish effects), and count how often the 95% interval of each analysis covers the true effect.
"

# ╔═╡ dbec9292-348f-4002-bba9-5b6f9d77a753
function simulate_dishes(; effect = 1.0, tau = 0.0, sigma = 1.0, n_dish = 5, n_cult = 6, rng = Random.default_rng())
	dish_effects = tau .* randn(rng, 2n_dish)
	treat = repeat([0, 1]; inner = n_dish)
	rows = [(dish = j, treat = treat[j], y = effect * treat[j] + dish_effects[j] + sigma * randn(rng))
		for j in 1:2n_dish for _ in 1:n_cult]
	DataFrame(rows)
end

# ╔═╡ 21806945-b8ae-4fbb-89a5-704c8f718ba0
function classical(df)
	y0, y1 = df.y[df.treat .== 0], df.y[df.treat .== 1]
	est = mean(y1) - mean(y0)
	se_30 = sqrt(var(y1) / length(y1) + var(y0) / length(y0))
	dm = combine(groupby(df, [:dish, :treat]), :y => mean => :y)
	m0, m1 = dm.y[dm.treat .== 0], dm.y[dm.treat .== 1]
	se_5 = sqrt(var(m1) / length(m1) + var(m0) / length(m0))
	(; est, se_30, se_5)
end

# ╔═╡ 0cc900d9-8970-4a40-b53b-93469cc6a44d
dish_coverage = let
	rng = Xoshiro(24)
	rows = []
	for tau in [0.0, 0.25, 0.5, 1.0]
		res = [classical(simulate_dishes(; tau, rng)) for _ in 1:2000]
		cover(se, q) = mean(abs(r.est - 1.0) <= q * getproperty(r, se) for r in res)
		push!(rows, (tau = tau,
			mean_se_n30 = mean(r.se_30 for r in res), mean_se_n5 = mean(r.se_5 for r in res),
			sd_estimate = std([r.est for r in res]),
			coverage_n30 = cover(:se_30, quantile(TDist(58), 0.975)),
			coverage_n5 = cover(:se_5, quantile(TDist(8), 0.975))))
	end
	DataFrame(rows)
end

# ╔═╡ eb2a639e-7095-4a56-af2b-5d508adab406
md"
Without dish effects both analyses give about 95% coverage, and the dish-mean analysis loses little: its standard error is close to that of the 30-observation analysis. With dish effects, the analysis that treats the 30 cultures as independent gives standard errors that are too small, and its intervals undercover. Analysis (ii) is the safer one and costs little when there are no dish effects.
"

# ╔═╡ 85a21f2c-5a96-4b88-bb88-f1bd9735e829
md" #### A Bayesian model: dish effects as part of the model (exercise 2.4(b))."

# ╔═╡ ff93f974-37f7-40f4-a94f-6dcfda959555
md"
``y_{ij} \sim \text{normal}(\mu + \theta \, \text{treat}_j + \alpha_j, \sigma)``, ``\alpha_j \sim \text{normal}(0, \tau)``, written with a non-centered parameterization of the dish effects. The data tell us how large ``\tau`` is, instead of us choosing between ``\tau = 0`` (analysis i) and leaving ``\tau`` unconstrained (analysis ii).
"

# ╔═╡ 2d08ff30-cecd-4500-a2e9-547ca440bb0f
md"""###### The Stan model (`stan_dishes`):
```stan
data {
  int N;
  int J;
  array[N] int<lower=1, upper=J> dish;
  vector[J] treat;
  vector[N] y;
}
parameters {
  real mu;
  real theta;
  real<lower=0> tau;
  real<lower=0> sigma;
  vector[J] z;
}
transformed parameters {
  vector[J] alpha = tau * z;
}
model {
  mu ~ normal(0, 5);
  theta ~ normal(0, 5);
  tau ~ normal(0, 1);
  sigma ~ exponential(1);
  z ~ std_normal();
  y ~ normal(mu + theta * treat[dish] + alpha[dish], sigma);
}
```
###### The DynamicHMC translation. `vector[J] z` becomes `as(Vector, J)`; the transformed parameter `alpha` is computed inside the log density, and from the draws afterwards (columns `alpha.1`, …). `tau ~ normal(0, 1)` with `<lower=0>` is a half-normal prior; its normalizing constant does not depend on the parameters."""

# ╔═╡ 49fdfa62-5c83-413b-bc4f-1bbcf758a6ff
begin
	struct Dishes
		dish::Vector{Int}
		treat::Vector{Float64}
		y::Vector{Float64}
	end
	function (m::Dishes)(θ)
		(; mu, theta, tau, sigma, z) = θ
		lp = logpdf(Normal(0, 5), mu) + logpdf(Normal(0, 5), theta) + logpdf(Normal(0, 1), tau) +
			logpdf(Exponential(1), sigma) + sum(zj -> logpdf(Normal(), zj), z)
		for i in eachindex(m.y)
			j = m.dish[i]
			lp += logpdf(Normal(mu + theta * m.treat[j] + tau * z[j], sigma), m.y[i])
		end
		lp
	end
	t_dishes = as((mu = asℝ, theta = asℝ, tau = asℝ₊, sigma = asℝ₊, z = as(Vector, 10)))
end;

# ╔═╡ ee63d28b-16f0-4f78-8d03-49763798db5e
begin
	dishes = simulate_dishes(; tau = 0.5, rng = Xoshiro(3))
	dish_data = (N = nrow(dishes), J = 10, dish = dishes.dish,
		treat = Float64.(repeat([0, 1]; inner = 5)), y = dishes.y)
	m_dishes = Dishes(dish_data.dish, dish_data.treat, dish_data.y)
	r_dishes = dhmc_sample(m_dishes, t_dishes; rng = Xoshiro(3))
	post_dishes = posterior_df(r_dishes)
	for j in 1:10
		post_dishes[!, "alpha.$j"] = post_dishes.tau .* post_dishes[!, "z.$j"]
	end
	filter(row -> row.parameters in ("mu", "theta", "tau", "sigma"), dhmc_summary(r_dishes))
end

# ╔═╡ 16601455-8234-4c03-b679-8b8450c6d342
let
	c = classical(dishes)
	DataFrame(analysis = ["(i) n = 30", "(ii) n = 5", "hierarchical model"],
		estimate = [c.est, c.est, mean(post_dishes.theta)],
		std_err = [c.se_30, c.se_5, std(post_dishes.theta)])
end

# ╔═╡ b9c2b585-2c4a-4736-ada2-1da67b73d04a
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl with the same data and seeds, and both posteriors side by side: the quadratic model for scenarios 1 and 2, the linear model (scenario 3), the buggy model (scenario 4) and the dish model (with its transformed parameter `alpha`). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ c8d71413-b2ae-4070-9d5b-a742413a5c4f
stan_quadratic = "
data {
  int N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real a, b, c;
  real<lower=0> sigma;
}
model {
  {a, b, c} ~ normal(0, 5);
  sigma ~ exponential(1);
  y ~ normal(a + b * x + c * square(x), sigma);
}
generated quantities {
  vector[N] log_lik;
  array[N] real y_rep;
  for (i in 1:N) {
    real mu_i = a + b * x[i] + c * square(x[i]);
    log_lik[i] = normal_lpdf(y[i] | mu_i, sigma);
    y_rep[i] = normal_rng(mu_i, sigma);
  }
}
";

# ╔═╡ bbc66792-ed4b-4651-9b63-766a81a2b19b
stan_linear = "
data {
  int N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real a, b;
  real<lower=0> sigma;
}
model {
  {a, b} ~ normal(0, 5);
  sigma ~ exponential(1);
  y ~ normal(a + b * x, sigma);
}
generated quantities {
  vector[N] log_lik;
  array[N] real y_rep;
  for (i in 1:N) {
    log_lik[i] = normal_lpdf(y[i] | a + b * x[i], sigma);
    y_rep[i] = normal_rng(a + b * x[i], sigma);
  }
}
";

# ╔═╡ 30744966-d9f6-4c57-9133-f147abb384dd
stan_buggy = replace(stan_quadratic, "c * square(x), sigma);" => "c * square(x), sigma^2);");

# ╔═╡ 292a0de0-873c-4283-b4fd-6ba8721590b3
stan_dishes = "
data {
  int N;
  int J;
  array[N] int<lower=1, upper=J> dish;
  vector[J] treat;
  vector[N] y;
}
parameters {
  real mu;
  real theta;
  real<lower=0> tau;
  real<lower=0> sigma;
  vector[J] z;
}
transformed parameters {
  vector[J] alpha = tau * z;
}
model {
  mu ~ normal(0, 5);
  theta ~ normal(0, 5);
  tau ~ normal(0, 1);
  sigma ~ exponential(1);
  z ~ std_normal();
  y ~ normal(mu + theta * treat[dish] + alpha[dish], sigma);
}
";

# ╔═╡ a56569d7-6f41-409a-989a-a08e0c82e148
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ f5f65ae7-025d-4f6a-bea7-26dfa8104ce4
if compare_stan
	using CmdStan
end

# ╔═╡ 99d726e0-6133-48fb-8162-a118abdb6b71
if compare_stan
	xy_data(d) = (N = nrow(d), x = d.x, y = d.y)
	res_s1 = compare_with_stan("quadratic_scenario1", stan_quadratic, xy_data(d1), s1.pars; seed = 1)
	res_s2 = compare_with_stan("quadratic_scenario2", stan_quadratic, xy_data(d2), s2.pars; seed = 1)
	res_s3 = compare_with_stan("linear_scenario3", stan_linear, xy_data(d1), s3.pars; seed = 1)
	res_s4 = compare_with_stan("quadratic_buggy", stan_buggy, xy_data(d1), s4.pars; seed = 1)
	res_dishes = compare_with_stan("dishes", stan_dishes, dish_data, post_dishes; seed = 3)
	stan_comparison = vcat(res_s1.comparison, res_s2.comparison, res_s3.comparison,
		res_s4.comparison, res_dishes.comparison; cols = :union)
end

# ╔═╡ 8d5ecf51-8631-47a0-8cd1-9b3cc38a7212
md"
###### Elapsed times in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, the number to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"

# ╔═╡ c58897ca-d660-4c34-82c5-27a812b2d2cd
if compare_stan
	stan_timing = DataFrame([res_s1.timing, res_s2.timing, res_s3.timing, res_s4.timing, res_dishes.timing])
end

# ╔═╡ Cell order:
# ╠═384b9d2e-2275-41e0-a989-4a30a4b88e6a
# ╠═8bbd19fb-698c-4089-bdeb-7d320747fd17
# ╠═d2219471-557d-4a6f-ab01-d767c271cd19
# ╟─ec22aaa9-0cf3-461a-87b1-d7bdd544ada2
# ╟─e7935905-b983-4752-8afa-3a8ae31964fb
# ╠═82d02773-f0b1-43aa-aeec-793272f889b1
# ╟─efd98fca-fe9e-427e-92a5-29554dadd9ff
# ╟─13195107-c0af-48ca-9fa2-1030ee1f5c8f
# ╟─19227cea-c677-445a-8286-a53297a45078
# ╠═4c930efd-fe7e-4693-815b-47c9ca67fc2c
# ╠═15f4c084-f162-400c-a66c-b14ab85cb9df
# ╠═a3377442-3128-4bff-8927-af775e3d5ebc
# ╠═b3c250c1-ce50-4dbc-90a6-39c3860b159c
# ╟─bb0fa815-7479-4a51-9f8b-6d64043050b3
# ╟─f50dc082-3eae-4733-ad90-9e3ae74763c0
# ╟─158df6f2-2308-42b9-b613-b15dc36aa611
# ╠═fe5b7493-e08c-4a40-8259-f73da021a2b7
# ╠═e653452f-b098-4b4b-ad4c-3d615d0a8886
# ╟─13af4b5f-46eb-4e13-bd6e-8dce76337e31
# ╟─74d330fe-898f-42cd-8d07-4313d7d43b59
# ╠═efd9ff88-14fd-4477-a38c-67e126f2c2e8
# ╟─993664bb-3c96-49c0-955a-b01ccf5cc281
# ╠═60e3a3f0-cdae-4e5d-b7fa-854c3c0b6356
# ╟─9e3db823-86aa-4cc6-a037-c5c10159ecf5
# ╟─0077ed02-3ceb-4505-99e0-8ae171953cdc
# ╠═f3630769-7c33-4662-bda5-441c63e0aaba
# ╟─dc62f48b-8f6c-4678-8109-2b6c628c8489
# ╠═f4c08e3a-5749-40e8-8f06-19b3bb23feca
# ╠═fc2606aa-afdf-4aa7-9d21-9ab46930f8bb
# ╟─484d85ef-dde0-423f-91e1-5fdb6d63b7a0
# ╠═2f62a7e3-1bcb-44e0-98c9-ce4f51f888ff
# ╟─c31611e9-d12c-40a5-9e87-35cd0018576d
# ╟─3e5fbd4d-72be-4e84-8624-aadb9c5079c9
# ╟─e4fe6a59-ef88-49f3-8f4c-0c6288a50b78
# ╠═fa345296-93f8-495a-a997-698882a0812c
# ╟─d1e77ee4-79c6-4093-8b0a-91fa947038cc
# ╠═59652dc2-c521-4a01-abc1-d5c3d5a16aec
# ╟─1f2b4dfa-a9a6-442d-b32d-eaf3255e50ad
# ╠═77e2d432-a050-41df-a961-4a495f8387b4
# ╠═f899ac25-da12-44d9-8e68-5963171e4cab
# ╟─b11a5fb3-735c-4dc7-ace4-bae1e5e14c0f
# ╠═3abf7632-c74c-4c99-96b8-240aa5c19400
# ╟─0e1264ab-7926-4445-a581-710ea981ceff
# ╠═413c4084-2cf1-40da-b291-8e51413f0b23
# ╟─8e2dcf08-0e9e-432a-bd5f-f06c0bdb9945
# ╠═89100d87-42a8-47c6-830e-221e5b8b82b4
# ╟─3c1e5b85-ed3b-4759-8c7b-2911b2e6a26d
# ╟─89974f72-1a3f-4831-a714-ae67bce6bbb2
# ╟─9d89d176-2b65-4d0a-a629-f9298f7beb36
# ╠═dbec9292-348f-4002-bba9-5b6f9d77a753
# ╠═21806945-b8ae-4fbb-89a5-704c8f718ba0
# ╠═0cc900d9-8970-4a40-b53b-93469cc6a44d
# ╟─eb2a639e-7095-4a56-af2b-5d508adab406
# ╟─85a21f2c-5a96-4b88-bb88-f1bd9735e829
# ╟─ff93f974-37f7-40f4-a94f-6dcfda959555
# ╟─2d08ff30-cecd-4500-a2e9-547ca440bb0f
# ╠═49fdfa62-5c83-413b-bc4f-1bbcf758a6ff
# ╠═ee63d28b-16f0-4f78-8d03-49763798db5e
# ╠═16601455-8234-4c03-b679-8b8450c6d342
# ╟─b9c2b585-2c4a-4736-ada2-1da67b73d04a
# ╠═c8d71413-b2ae-4070-9d5b-a742413a5c4f
# ╠═bbc66792-ed4b-4651-9b63-766a81a2b19b
# ╠═30744966-d9f6-4c57-9133-f147abb384dd
# ╠═292a0de0-873c-4283-b4fd-6ba8721590b3
# ╠═a56569d7-6f41-409a-989a-a08e0c82e148
# ╠═f5f65ae7-025d-4f6a-bea7-26dfa8104ce4
# ╠═99d726e0-6133-48fb-8162-a118abdb6b71
# ╟─8d5ecf51-8631-47a0-8cd1-9b3cc38a7212
# ╠═c58897ca-d660-4c34-82c5-27a812b2d2cd
