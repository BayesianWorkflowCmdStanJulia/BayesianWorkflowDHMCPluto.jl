### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ a84c1d1a-a73f-4ccd-a567-534bd8290cbb
using Pkg

# ╔═╡ e4477c9e-540c-4197-aac1-0046fc10a219
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ c11352fd-2b6d-4211-a379-82f58f0a84f9
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ 7cb362b5-bbfa-4d9d-b154-4637a4bd5d47
md" ## Chapter 7.2 - Prediction, generalization, and causal inference: causal inference as generalization."

# ╔═╡ 87c78f2a-4b72-49c2-962b-2ffa40eb4b34
md" ##### Set page layout for notebook."

# ╔═╡ 3e967d19-d03b-44a1-a850-71674fd246d0
notebook_layout()

# ╔═╡ c1153930-d46d-469a-900b-52d182dd9377
md"""
Section 7.2 of the book, following `misc/chapter_07/section_07_02` and its three Stan programs: sample and population average treatment effects (SATE and PATE) by regression and poststratification (Figures 7.7 and 7.8), the same for a logistic regression, and a series of four logistic models. The example of direct and indirect effects and exercise 7.1 are not in the book's code; they are written here from the text. The Stan models of the CmdStan notebook are translated to DynamicHMC.jl; the Stan programs themselves run at the end of the notebook, for comparison.
"""

# ╔═╡ a3515f57-298a-4419-b928-bbaec35408bf
md" ### Simulated data with an interaction and unbalanced treatment assignment."

# ╔═╡ 5a04df3a-84d8-4cd2-a2c9-a7a21b6bb265
md"
``y_i \sim \text{normal}(b_1 + b_2 x_i + b_3 z_i + b_4 x_i z_i, \sigma)`` with ``b = (0.1, 0.2, -3, 0.4)`` and ``\sigma = 0.5``; ``x`` is uniform on (0, 10), and units with higher ``x`` are more likely to be treated: ``\Pr(z = 1) = \text{logit}^{-1}(x - 5)``. The population for poststratification has ``x \sim \text{normal}(6, 2)``, deliberately different from the sample.
"

# ╔═╡ b236a3d3-b8a4-40c8-951d-8a30429c4c90
begin
	rng = Xoshiro(123)
	N = 200
	x = 10 .* rand(rng, N)
	z = Float64.(rand(rng, N) .< logistic.(x .- 5))
	b_true = [0.1, 0.2, -3, 0.4]
	y = b_true[1] .+ b_true[2] .* x .+ b_true[3] .* z .+ b_true[4] .* x .* z .+ 0.5 .* randn(rng, N)
	N_pop = 5000
	x_pop = 6 .+ 2 .* randn(rng, N_pop)
	n_pop = ones(N_pop)
	(true_SATE = b_true[3] + b_true[4] * mean(x), true_PATE = b_true[3] + b_true[4] * mean(x_pop))
end

# ╔═╡ 563bfc0f-5ba7-4d27-8c8e-bc537d10d0e1
md" #### Figure 7.7: the simulated data; open circles are treated, dots are controls."

# ╔═╡ 9599de2b-bed6-4571-b963-bcec84c33ed7
let
	f = Figure(; size = (650, 450))
	ax = Axis(f[1, 1]; xlabel = "Pre-treatment predictor, x", ylabel = "Outcome, y")
	scatter!(ax, x[z .== 0], y[z .== 0]; color = :black, markersize = 6, label = "control")
	scatter!(ax, x[z .== 1], y[z .== 1]; color = :white, strokecolor = :black, strokewidth = 1, markersize = 7, label = "treated")
	axislegend(ax; position = :lt)
	f
end

# ╔═╡ ac6e4b25-b1e5-4e7e-a642-5ef1e57d100f
md" ### Estimating the population average treatment effect using regression and poststratification."

# ╔═╡ 6e8466f8-f5db-477c-b70b-ee9867c9d2cd
md"""###### The DynamicHMC translation of the Stan program below: Stan's function `Ey` becomes a Julia function of one unit, the data the fields of `MRPDemo` (which also holds `Ey`, so the quadratic model below can reuse the struct). The program has no priors, so `b` and `sigma` get flat priors, as in Stan. The generated quantities SATE and PATE are computed from the draws by `ate_columns!`.
```stan
functions {
  vector Ey(vector b, vector x, vector z) {
    return b[1] + b[2]*x + b[3]*z + b[4]*x.*z;
  }
}
data {
  int<lower=0> N, K;
  vector[N] x, y, z;
  int N_pop;
  vector[N_pop] x_pop, n_pop;
}
parameters {
  vector[K] b;
  real<lower=0> sigma;
}
model {
  y ~ normal(Ey(b, x, z), sigma);
}
generated quantities {
  real SATE = mean(Ey(b, x, rep_vector(1, N)) - Ey(b, x, rep_vector(0, N)));
  real PATE = sum(n_pop .* (Ey(b, x_pop, rep_vector(1, N_pop)) -
                            Ey(b, x_pop, rep_vector(0, N_pop)))) / sum(n_pop);
}
```
"""

# ╔═╡ ab84d24e-8ee9-44ac-a3b5-83e594b2ba0e
begin
	Ey_linear(b, x, z) = b[1] + b[2] * x + b[3] * z + b[4] * x * z
	struct MRPDemo{F}
		Ey::F
		K::Int
		x::Vector{Float64}
		y::Vector{Float64}
		z::Vector{Float64}
	end
	(m::MRPDemo)(θ) = sum(i -> logpdf(Normal(m.Ey(θ.b, m.x[i], m.z[i]), θ.sigma), m.y[i]), eachindex(m.y))
	demo_transformation(m::MRPDemo) = as((b = as(Vector, m.K), sigma = asℝ₊))
	m_linear = MRPDemo(Ey_linear, 4, x, y, z)
end;

# ╔═╡ 77405108-a46d-41df-ab52-9e099d776dce
begin
	# Stan's generated quantities SATE and PATE, added as columns to the draws
	function ate_columns!(post, Ey, K)
		B = Matrix(post[:, ["b.$k" for k in 1:K]])
		ate(b, xs, ns) = sum(ns .* (Ey.(Ref(b), xs, 1.0) .- Ey.(Ref(b), xs, 0.0))) / sum(ns)
		post.SATE = [ate(B[s, :], x, ones(N)) for s in axes(B, 1)]
		post.PATE = [ate(B[s, :], x_pop, n_pop) for s in axes(B, 1)]
		post
	end
	causal_data = (N = N, K = 4, x = x, y = y, z = z, N_pop = N_pop, x_pop = x_pop, n_pop = n_pop)
	r_linear = dhmc_sample(m_linear, demo_transformation(m_linear); rng = Xoshiro(1))
	post_linear = ate_columns!(posterior_df(r_linear), Ey_linear, 4)
	dhmc_summary(post_linear)
end

# ╔═╡ 3a61cd07-7226-46f9-9f3d-b80ab312e3aa
md"
The book gets SATE ``-0.96 \pm 0.10`` and PATE ``-0.60 \pm 0.11`` for its simulated data; compare the estimates here with the true values above for these data. In the population ``x`` is larger on average, where the treatment effect ``b_3 + b_4 x`` is closer to zero.

Adding quadratic terms in ``x``, also interacted with ``z`` (``K = 6``):
"

# ╔═╡ 710d505d-4fbc-4639-bfe3-335cf11e5312
md"""###### In Julia only `Ey` and `K` change:
```stan
functions {
  vector Ey(vector b, vector x, vector z) {
    return b[1] + b[2]*x + b[3]*z + b[4]*x.*z + b[5]*(x^2) + b[6]*(x^2).*z;
  }
}
data {
  int<lower=0> N, K;
  vector[N] x, y, z;
  int N_pop;
  vector[N_pop] x_pop, n_pop;
}
parameters {
  vector[K] b;
  real<lower=0> sigma;
}
model {
  y ~ normal(Ey(b, x, z), sigma);
}
generated quantities {
  real SATE = mean(Ey(b, x, rep_vector(1, N)) - Ey(b, x, rep_vector(0, N)));
  real PATE = sum(n_pop .* (Ey(b, x_pop, rep_vector(1, N_pop)) -
                            Ey(b, x_pop, rep_vector(0, N_pop)))) / sum(n_pop);
}
```
"""

# ╔═╡ 626de185-2860-4521-aeeb-d39585e9f650
begin
	Ey_quadratic(b, x, z) = b[1] + b[2] * x + b[3] * z + b[4] * x * z + b[5] * x^2 + b[6] * x^2 * z
	m_quadratic = MRPDemo(Ey_quadratic, 6, x, y, z)
end;

# ╔═╡ 6a4963ca-1d78-4a35-b96b-530f48c862d0
begin
	r_quadratic = dhmc_sample(m_quadratic, demo_transformation(m_quadratic); rng = Xoshiro(1))
	post_quadratic = ate_columns!(posterior_df(r_quadratic), Ey_quadratic, 6)
	dhmc_summary(post_quadratic)
end

# ╔═╡ b6881f11-df29-499b-835a-326411a23a1d
md"
The book gets ``-1.01 \pm 0.14`` and ``-0.61 \pm 0.13``: similar estimates with larger uncertainties.
"

# ╔═╡ dba1e591-f037-4e8d-befc-7ba73d32fc28
md" #### Figure 7.8: the posterior correlation of ``\beta_6`` (the ``x^2 z`` interaction) with SATE and PATE."

# ╔═╡ e2faa661-7083-469a-9566-55b17bba964b
let
	f = Figure(; size = (1000, 380))
	ax = Axis(f[1, 1]; xlabel = "β₆", ylabel = "SATE")
	scatter!(ax, post_quadratic[:, "b.6"], post_quadratic.SATE; color = (:blue, 0.4), markersize = 2)
	ax = Axis(f[1, 2]; xlabel = "β₆", ylabel = "PATE")
	scatter!(ax, post_quadratic[:, "b.6"], post_quadratic.PATE; color = (:red, 0.4), markersize = 2)
	f
end

# ╔═╡ 05a23f7b-dc13-4e52-b9af-c838e567fcc3
md" ### Estimating average treatment effects for a nonlinear model."

# ╔═╡ 3c908b60-b78b-434e-ab0c-e8f010ec6450
md"
The same with a binary outcome, ``y > 0``, and a logistic regression with flat priors (`mrp_demo_logit.stan`). The book gets SATE ``-0.42 \pm 0.02`` and PATE ``-0.29 \pm 0.03`` on the probability scale; its ``b_3`` is about -20, because the treated and control groups are nearly separated.
"

# ╔═╡ 3fa60a6b-999b-43b1-9548-809797b55092
md"""###### In Julia, `bernoulli(inv_logit(eta))` is written as `BernoulliLogit(eta)`, which stays finite where `inv_logit(eta)` rounds to 0 or 1; flat priors on `b`, as in Stan.
```stan
functions {
  vector Ey(vector b, vector x, vector z) {
    return inv_logit(b[1] + b[2]*x + b[3]*z + b[4]*x.*z);
  }
}
data {
  int<lower=0> N, K;
  vector[N] x, z;
  array[N] int y;
  int N_pop;
  vector[N_pop] x_pop, n_pop;
}
parameters {
  vector[K] b;
}
model {
  y ~ bernoulli(Ey(b, x, z));
}
generated quantities{
  real SATE = mean(Ey(b, x, rep_vector(1, N)) - Ey(b, x, rep_vector(0, N)));
  real PATE = sum(n_pop .* (Ey(b, x_pop, rep_vector(1, N_pop)) -
                            Ey(b, x_pop, rep_vector(0, N_pop)))) / sum(n_pop);
}
```
"""

# ╔═╡ 81755457-d2cc-42b4-b687-fd993bf91010
begin
	struct MRPDemoLogit
		x::Vector{Float64}
		y::Vector{Int}
		z::Vector{Float64}
	end
	(m::MRPDemoLogit)(θ) =
		sum(i -> logpdf(BernoulliLogit(Ey_linear(θ.b, m.x[i], m.z[i])), m.y[i]), eachindex(m.y))
	t_logit = as((b = as(Vector, 4),))
end;

# ╔═╡ 273559dd-e772-4c29-a214-5393c5ff5959
begin
	y_binary = Int.(y .> 0)
	m_logit = MRPDemoLogit(x, y_binary, z)
	r_logit = dhmc_sample(m_logit, t_logit; rng = Xoshiro(1))
	post_logit = ate_columns!(posterior_df(r_logit), (b, x, z) -> logistic(Ey_linear(b, x, z)), 4)
	dhmc_summary(post_logit)
end

# ╔═╡ 03cfe6c0-d42f-4b8b-a37f-e38971c2918d
tree_summary(r_logit)

# ╔═╡ f8780418-c83f-40f0-b942-f9fe96aa98f7
md" #### A series of four logistic models."

# ╔═╡ 89b3d47b-f905-4538-b6f7-c6ff93177563
md"
As in the book's code: ``z`` only; ``x + z``; ``x * z``; ``(x + x^2) * z``, here as one Stan program with a design matrix and weakly informative priors in the style of `stan_glm` (normal(0, 2.5) on the intercept, normal(0, ``2.5/\text{sd}(X_k)``) on the coefficients). SATE and PATE are computed from the draws, averaging ``\text{logit}^{-1}(X_1\beta) - \text{logit}^{-1}(X_0\beta)`` over the sample and over the population.
"

# ╔═╡ b988f901-efb1-4c5d-845b-462726ef4870
md"""###### One struct `LogisticGLM` serves the four design matrices. These fits are fast, so DynamicHMC draws 4000 per chain (Stan 1000), which makes the comparison with Stan less noisy:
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

# ╔═╡ 55c92caf-17e4-41f1-bfd8-09163e55018a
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
	glm_transformation(m::LogisticGLM) = as((alpha = asℝ, beta = as(Vector, size(m.X, 2))))
end;

# ╔═╡ 3d9910e1-f82a-40d3-ad3b-1876b39162f7
begin
	designs = [
		(xx, zz) -> hcat(zz),
		(xx, zz) -> hcat(xx, zz),
		(xx, zz) -> hcat(xx, zz, xx .* zz),
		(xx, zz) -> hcat(xx, xx .^ 2, zz, xx .* zz, xx .^ 2 .* zz)]
	function ate_draws(design, post, xx)
		α = post.alpha
		β = Matrix(select(post, r"^beta\."))
		X1, X0 = design(xx, ones(length(xx))), design(xx, zeros(length(xx)))
		vec(mean(logistic.(α' .+ X1 * β') .- logistic.(α' .+ X0 * β'); dims = 1))
	end
	glm_data = map(designs) do design
		X = design(x, z)
		(N = N, K = size(X, 2), X = X, y = y_binary, prior_scale = 2.5 ./ vec(std(X; dims = 1)))
	end
	glm_posts = map(enumerate(glm_data)) do (i, d)
		m = LogisticGLM(d.X, d.y, d.prior_scale)
		# 4000 draws per chain: these fits are fast, and more draws make the
		# comparison with Stan less noisy (model 1 has a bulk ESS of only about 1100 per 4000 draws)
		posterior_df(dhmc_sample(m, glm_transformation(m); rng = Xoshiro(i), ndraws = 4000))
	end
	ate_table = DataFrame(map(1:4) do i
		post = glm_posts[i]
		sate, pate = ate_draws(designs[i], post, x), ate_draws(designs[i], post, x_pop)
		(model = i, SATE = mean(sate), SATE_sd = std(sate), PATE = mean(pate), PATE_sd = std(pate))
	end)
end

# ╔═╡ 57f3b434-1c9c-461d-8292-02e84622e796
let
	f = Figure(; size = (650, 420))
	ax = Axis(f[1, 1]; xlabel = "Model", ylabel = "Estimated treatment effects", xticks = 1:4)
	for (col, sd, color, shift) in [(:SATE, :SATE_sd, :blue, -0.03), (:PATE, :PATE_sd, :red, 0.03)]
		xs = (1:4) .+ shift
		for i in 1:4
			m, s = ate_table[i, col], ate_table[i, sd]
			lines!(ax, [xs[i], xs[i]], [m - 2s, m + 2s]; color, linewidth = 0.7)
			lines!(ax, [xs[i], xs[i]], [m - s, m + s]; color, linewidth = 3)
		end
		scatterlines!(ax, xs, ate_table[:, col]; color, label = string(col))
	end
	axislegend(ax)
	f
end

# ╔═╡ 8c4bcf4b-fe08-4a29-b0ff-0655e8f44b9b
md"
Model 1 ignores ``x``: the treated units have higher ``x``, and hence higher outcomes, which hides the negative effect of the treatment, so the estimate is near zero. Adjusting for ``x`` (model 2) recovers it, and SATE and PATE differ because the population has larger values of ``x``. In the logistic models, SATE and PATE differ even without an interaction (model 2), since the effect on the probability scale depends on where on the curve a unit is.
"

# ╔═╡ ed80b247-34c7-403f-baf2-b3d1890108ff
md" ### Direct and indirect effects."

# ╔═╡ 8ed69300-5823-4e64-8bdd-b38e1e19466c
md"
A simulated example of the procedure in the book: the treatment ``z`` affects ``y`` directly and through a mediator ``u``:

``u = 1 + 2z + 0.5x + \text{normal}(0, 1)``, ``\quad y = 0.5 + z + 0.8u + 0.3x + \text{normal}(0, 1)``,

so the direct effect is 1 and the total effect ``1 + 0.8 \times 2 = 2.6``. For each posterior draw, the generated quantities simulate ``u`` under control and then ``y`` under control and under treatment with that same ``u`` (the direct effect), and ``y`` under treatment with ``u`` simulated under treatment (the total effect).
"

# ╔═╡ 2283ccb0-6356-4e3c-8689-e5483da157fe
begin
	rng_med = Xoshiro(7)
	n_med = 500
	x_m = randn(rng_med, n_med)
	z_m = Float64.(rand(rng_med, n_med) .< 0.5)
	u_m = 1 .+ 2 .* z_m .+ 0.5 .* x_m .+ randn(rng_med, n_med)
	y_m = 0.5 .+ z_m .+ 0.8 .* u_m .+ 0.3 .* x_m .+ randn(rng_med, n_med)
end;

# ╔═╡ ce06b50c-6105-4834-b50a-25065eed0b96
md"""###### The two regressions in one log density; Stan's `exponential(1)` is `Exponential(1)` (rate and scale both 1). The generated quantities, which use `normal_rng`, are simulated in Julia from the draws, with a seeded random number generator.
```stan
data {
  int<lower=0> N;
  vector[N] x, z, u, y;
}
parameters {
  vector[3] c;      // u ~ c1 + c2 z + c3 x
  vector[4] d;      // y ~ d1 + d2 z + d3 u + d4 x
  real<lower=0> sigma_u, sigma_y;
}
model {
  c ~ normal(0, 5);
  d ~ normal(0, 5);
  sigma_u ~ exponential(1);
  sigma_y ~ exponential(1);
  u ~ normal(c[1] + c[2] * z + c[3] * x, sigma_u);
  y ~ normal(d[1] + d[2] * z + d[3] * u + d[4] * x, sigma_y);
}
generated quantities {
  real direct_effect;
  real total_effect;
  {
    vector[N] u0, u1, y0, y1_direct, y1_total;
    for (i in 1:N) {
      u0[i] = normal_rng(c[1] + c[3] * x[i], sigma_u);
      u1[i] = normal_rng(c[1] + c[2] + c[3] * x[i], sigma_u);
      y0[i] = normal_rng(d[1] + d[3] * u0[i] + d[4] * x[i], sigma_y);
      y1_direct[i] = normal_rng(d[1] + d[2] + d[3] * u0[i] + d[4] * x[i], sigma_y);
      y1_total[i] = normal_rng(d[1] + d[2] + d[3] * u1[i] + d[4] * x[i], sigma_y);
    }
    direct_effect = mean(y1_direct - y0);
    total_effect = mean(y1_total - y0);
  }
}
```
"""

# ╔═╡ 33087324-2860-48a2-a847-693d9cfbc096
begin
	struct Mediation
		x::Vector{Float64}
		z::Vector{Float64}
		u::Vector{Float64}
		y::Vector{Float64}
	end
	function (m::Mediation)(θ)
		(; c, d, sigma_u, sigma_y) = θ
		lp = sum(v -> logpdf(Normal(0, 5), v), c) + sum(v -> logpdf(Normal(0, 5), v), d) +
			logpdf(Exponential(1), sigma_u) + logpdf(Exponential(1), sigma_y)
		for i in eachindex(m.y)
			lp += logpdf(Normal(c[1] + c[2] * m.z[i] + c[3] * m.x[i], sigma_u), m.u[i]) +
				logpdf(Normal(d[1] + d[2] * m.z[i] + d[3] * m.u[i] + d[4] * m.x[i], sigma_y), m.y[i])
		end
		lp
	end
	t_med = as((c = as(Vector, 3), d = as(Vector, 4), sigma_u = asℝ₊, sigma_y = asℝ₊))
end;

# ╔═╡ e51d7a30-85c8-44bd-88a7-5d62ac9bd7a3
begin
	m_med = Mediation(x_m, z_m, u_m, y_m)
	r_med = dhmc_sample(m_med, t_med; rng = Xoshiro(1))
	post_med = posterior_df(r_med)
	# generated quantities: direct and total effect, simulated for each draw
	let rng = Xoshiro(2)
		direct, total = zeros(nrow(post_med)), zeros(nrow(post_med))
		for s in 1:nrow(post_med)
			c = [post_med[s, "c.$k"] for k in 1:3]
			d = [post_med[s, "d.$k"] for k in 1:4]
			σu, σy = post_med.sigma_u[s], post_med.sigma_y[s]
			u0 = c[1] .+ c[3] .* x_m .+ σu .* randn(rng, n_med)
			u1 = c[1] + c[2] .+ c[3] .* x_m .+ σu .* randn(rng, n_med)
			y0 = d[1] .+ d[3] .* u0 .+ d[4] .* x_m .+ σy .* randn(rng, n_med)
			y1_direct = d[1] + d[2] .+ d[3] .* u0 .+ d[4] .* x_m .+ σy .* randn(rng, n_med)
			y1_total = d[1] + d[2] .+ d[3] .* u1 .+ d[4] .* x_m .+ σy .* randn(rng, n_med)
			direct[s], total[s] = mean(y1_direct .- y0), mean(y1_total .- y0)
		end
		post_med.direct_effect = direct
		post_med.total_effect = total
	end
	DataFrame(map(["direct_effect", "total_effect"]) do p
		v = post_med[:, p]
		(name = p, mean = mean(v), sd = std(v), q05 = quantile(v, 0.05), q95 = quantile(v, 0.95))
	end)
end

# ╔═╡ 9a69b496-4154-4712-9a88-364271d67ad0
md"
The estimates are within about 1.5 posterior sd of the true values 1 and 2.6. A regression of ``y`` on ``z`` and ``x`` alone would estimate the total effect; including the mediator ``u`` as a predictor and reading off the coefficient of ``z`` gives the direct effect. The simulation procedure gives both, and works the same way when the models are nonlinear and no single coefficient is the answer.
"

# ╔═╡ 8a37d753-197c-4ace-8e45-826dfc3b32ae
md" ### Exercise 7.1: a superpopulation average treatment effect by bootstrapping the predictors."

# ╔═╡ b93914b2-77ef-41af-9393-e7042eef0aa0
md"
For the linear model above, recompute the average treatment effect for each posterior draw over a bootstrap resample of the sample's ``x`` values. The point estimate stays the same as the SATE, while the uncertainty grows to include the sampling variation of ``x``.
"

# ╔═╡ caa6c351-ca01-48d4-82a4-40afc0572e25
let
	post = post_linear
	rng = Xoshiro(11)
	super = [post[s, "b.3"] + post[s, "b.4"] * mean(x[rand(rng, 1:N, N)]) for s in 1:nrow(post)]
	(SATE = (mean = mean(post.SATE), sd = std(post.SATE)), superpopulation = (mean = mean(super), sd = std(super)))
end

# ╔═╡ c10d19e1-1db0-4df0-b571-cd28bc0af00d
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, and both posteriors side by side, including the generated quantities SATE and PATE and the direct and total effects (the last two are simulated, so they also differ by Monte Carlo noise). The logistic GLM is run once per design matrix. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ bf72f950-8ac7-44e4-8db8-d3e690eab9f3
stan_mrp_demo = "
functions {
  vector Ey(vector b, vector x, vector z) {
    return b[1] + b[2]*x + b[3]*z + b[4]*x.*z;
  }
}
data {
  int<lower=0> N, K;
  vector[N] x, y, z;
  int N_pop;
  vector[N_pop] x_pop, n_pop;
}
parameters {
  vector[K] b;
  real<lower=0> sigma;
}
model {
  y ~ normal(Ey(b, x, z), sigma);
}
generated quantities {
  real SATE = mean(Ey(b, x, rep_vector(1, N)) - Ey(b, x, rep_vector(0, N)));
  real PATE = sum(n_pop .* (Ey(b, x_pop, rep_vector(1, N_pop)) -
                            Ey(b, x_pop, rep_vector(0, N_pop)))) / sum(n_pop);
}
";

# ╔═╡ 57182dbd-a20c-46c2-9e9b-40f305fe764e
stan_mrp_demo_quadratic = "
functions {
  vector Ey(vector b, vector x, vector z) {
    return b[1] + b[2]*x + b[3]*z + b[4]*x.*z + b[5]*(x^2) + b[6]*(x^2).*z;
  }
}
data {
  int<lower=0> N, K;
  vector[N] x, y, z;
  int N_pop;
  vector[N_pop] x_pop, n_pop;
}
parameters {
  vector[K] b;
  real<lower=0> sigma;
}
model {
  y ~ normal(Ey(b, x, z), sigma);
}
generated quantities {
  real SATE = mean(Ey(b, x, rep_vector(1, N)) - Ey(b, x, rep_vector(0, N)));
  real PATE = sum(n_pop .* (Ey(b, x_pop, rep_vector(1, N_pop)) -
                            Ey(b, x_pop, rep_vector(0, N_pop)))) / sum(n_pop);
}
";

# ╔═╡ 048a6a8d-ec35-44f5-8e79-2c87bd7279ea
stan_mrp_demo_logit = "
functions {
  vector Ey(vector b, vector x, vector z) {
    return inv_logit(b[1] + b[2]*x + b[3]*z + b[4]*x.*z);
  }
}
data {
  int<lower=0> N, K;
  vector[N] x, z;
  array[N] int y;
  int N_pop;
  vector[N_pop] x_pop, n_pop;
}
parameters {
  vector[K] b;
}
model {
  y ~ bernoulli(Ey(b, x, z));
}
generated quantities{
  real SATE = mean(Ey(b, x, rep_vector(1, N)) - Ey(b, x, rep_vector(0, N)));
  real PATE = sum(n_pop .* (Ey(b, x_pop, rep_vector(1, N_pop)) -
                            Ey(b, x_pop, rep_vector(0, N_pop)))) / sum(n_pop);
}
";

# ╔═╡ d0658e08-7e9e-4ae7-afc2-184b6c908143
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

# ╔═╡ 1cbc63ef-0baf-4d5e-ac8b-739b10a71368
stan_mediation = "
data {
  int<lower=0> N;
  vector[N] x, z, u, y;
}
parameters {
  vector[3] c;      // u ~ c1 + c2 z + c3 x
  vector[4] d;      // y ~ d1 + d2 z + d3 u + d4 x
  real<lower=0> sigma_u, sigma_y;
}
model {
  c ~ normal(0, 5);
  d ~ normal(0, 5);
  sigma_u ~ exponential(1);
  sigma_y ~ exponential(1);
  u ~ normal(c[1] + c[2] * z + c[3] * x, sigma_u);
  y ~ normal(d[1] + d[2] * z + d[3] * u + d[4] * x, sigma_y);
}
generated quantities {
  real direct_effect;
  real total_effect;
  {
    vector[N] u0, u1, y0, y1_direct, y1_total;
    for (i in 1:N) {
      u0[i] = normal_rng(c[1] + c[3] * x[i], sigma_u);
      u1[i] = normal_rng(c[1] + c[2] + c[3] * x[i], sigma_u);
      y0[i] = normal_rng(d[1] + d[3] * u0[i] + d[4] * x[i], sigma_y);
      y1_direct[i] = normal_rng(d[1] + d[2] + d[3] * u0[i] + d[4] * x[i], sigma_y);
      y1_total[i] = normal_rng(d[1] + d[2] + d[3] * u1[i] + d[4] * x[i], sigma_y);
    }
    direct_effect = mean(y1_direct - y0);
    total_effect = mean(y1_total - y0);
  }
}
";

# ╔═╡ 951979a2-243f-416a-b69d-8823892ea1a2
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 0b00dacd-f62d-499a-b19e-73199e70d1a4
if compare_stan
	using CmdStan
end

# ╔═╡ 4f49b955-bbef-4b5f-867c-ef38e78b2ead
if compare_stan
	res_linear = compare_with_stan("mrp_demo", stan_mrp_demo, causal_data, post_linear; seed = 1)
	res_quadratic = compare_with_stan("mrp_demo_quadratic", stan_mrp_demo_quadratic,
		merge(causal_data, (K = 6,)), post_quadratic; seed = 1)
	res_logit = compare_with_stan("mrp_demo_logit", stan_mrp_demo_logit,
		merge(causal_data, (y = y_binary,)), post_logit; seed = 1)
	# one Stan program for the four designs; label the results by design
	res_glm = map(1:4) do i
		res = compare_with_stan("logistic_glm", stan_logistic_glm, glm_data[i], glm_posts[i]; seed = i)
		res.comparison.model .= "logistic_glm $i"
		merge(res, (timing = merge(res.timing, (model = "logistic_glm $i",)),))
	end
	res_med = compare_with_stan("mediation", stan_mediation,
		(N = n_med, x = x_m, z = z_m, u = u_m, y = y_m), post_med; seed = 1)
	stan_comparison = vcat(res_linear.comparison, res_quadratic.comparison, res_logit.comparison,
		[r.comparison for r in res_glm]..., res_med.comparison; cols = :union)
end

# ╔═╡ 83f18389-2965-4d05-bdcf-d6a45c73d974
md"
###### Elapsed times in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, the number to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"

# ╔═╡ a4cea5bc-92ec-4fdf-bafb-2f3778dccf74
if compare_stan
	stan_timing = DataFrame([res_linear.timing, res_quadratic.timing, res_logit.timing,
		[r.timing for r in res_glm]..., res_med.timing])
end

# ╔═╡ Cell order:
# ╠═a84c1d1a-a73f-4ccd-a567-534bd8290cbb
# ╠═e4477c9e-540c-4197-aac1-0046fc10a219
# ╠═c11352fd-2b6d-4211-a379-82f58f0a84f9
# ╟─7cb362b5-bbfa-4d9d-b154-4637a4bd5d47
# ╟─87c78f2a-4b72-49c2-962b-2ffa40eb4b34
# ╠═3e967d19-d03b-44a1-a850-71674fd246d0
# ╟─c1153930-d46d-469a-900b-52d182dd9377
# ╟─a3515f57-298a-4419-b928-bbaec35408bf
# ╟─5a04df3a-84d8-4cd2-a2c9-a7a21b6bb265
# ╠═b236a3d3-b8a4-40c8-951d-8a30429c4c90
# ╟─563bfc0f-5ba7-4d27-8c8e-bc537d10d0e1
# ╠═9599de2b-bed6-4571-b963-bcec84c33ed7
# ╟─ac6e4b25-b1e5-4e7e-a642-5ef1e57d100f
# ╟─6e8466f8-f5db-477c-b70b-ee9867c9d2cd
# ╠═ab84d24e-8ee9-44ac-a3b5-83e594b2ba0e
# ╠═77405108-a46d-41df-ab52-9e099d776dce
# ╟─3a61cd07-7226-46f9-9f3d-b80ab312e3aa
# ╟─710d505d-4fbc-4639-bfe3-335cf11e5312
# ╠═626de185-2860-4521-aeeb-d39585e9f650
# ╠═6a4963ca-1d78-4a35-b96b-530f48c862d0
# ╟─b6881f11-df29-499b-835a-326411a23a1d
# ╟─dba1e591-f037-4e8d-befc-7ba73d32fc28
# ╠═e2faa661-7083-469a-9566-55b17bba964b
# ╟─05a23f7b-dc13-4e52-b9af-c838e567fcc3
# ╟─3c908b60-b78b-434e-ab0c-e8f010ec6450
# ╟─3fa60a6b-999b-43b1-9548-809797b55092
# ╠═81755457-d2cc-42b4-b687-fd993bf91010
# ╠═273559dd-e772-4c29-a214-5393c5ff5959
# ╠═03cfe6c0-d42f-4b8b-a37f-e38971c2918d
# ╟─f8780418-c83f-40f0-b942-f9fe96aa98f7
# ╟─89b3d47b-f905-4538-b6f7-c6ff93177563
# ╟─b988f901-efb1-4c5d-845b-462726ef4870
# ╠═55c92caf-17e4-41f1-bfd8-09163e55018a
# ╠═3d9910e1-f82a-40d3-ad3b-1876b39162f7
# ╠═57f3b434-1c9c-461d-8292-02e84622e796
# ╟─8c4bcf4b-fe08-4a29-b0ff-0655e8f44b9b
# ╟─ed80b247-34c7-403f-baf2-b3d1890108ff
# ╟─8ed69300-5823-4e64-8bdd-b38e1e19466c
# ╠═2283ccb0-6356-4e3c-8689-e5483da157fe
# ╟─ce06b50c-6105-4834-b50a-25065eed0b96
# ╠═33087324-2860-48a2-a847-693d9cfbc096
# ╠═e51d7a30-85c8-44bd-88a7-5d62ac9bd7a3
# ╟─9a69b496-4154-4712-9a88-364271d67ad0
# ╟─8a37d753-197c-4ace-8e45-826dfc3b32ae
# ╟─b93914b2-77ef-41af-9393-e7042eef0aa0
# ╠═caa6c351-ca01-48d4-82a4-40afc0572e25
# ╟─c10d19e1-1db0-4df0-b571-cd28bc0af00d
# ╠═bf72f950-8ac7-44e4-8db8-d3e690eab9f3
# ╠═57182dbd-a20c-46c2-9e9b-40f305fe764e
# ╠═048a6a8d-ec35-44f5-8e79-2c87bd7279ea
# ╠═d0658e08-7e9e-4ae7-afc2-184b6c908143
# ╠═1cbc63ef-0baf-4d5e-ac8b-739b10a71368
# ╠═951979a2-243f-416a-b69d-8823892ea1a2
# ╠═0b00dacd-f62d-499a-b19e-73199e70d1a4
# ╠═4f49b955-bbef-4b5f-867c-ef38e78b2ead
# ╟─83f18389-2965-4d05-bdcf-d6a45c73d974
# ╠═a4cea5bc-92ec-4fdf-bafb-2f3778dccf74
