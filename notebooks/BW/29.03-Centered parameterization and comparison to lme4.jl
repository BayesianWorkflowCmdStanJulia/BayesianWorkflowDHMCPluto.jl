### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 5442d5ab-6eaa-4315-bd2a-5bd5dbf7448b
using Pkg

# ╔═╡ 09c8f277-71e0-4f8c-941c-bdf1dfffdf71
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 22a64cf5-a444-4b93-8b08-ae3dc9630441
begin
	using CairoMakie
	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ f68ebc5b-b74c-4502-8692-025cd5a057a3
md" ## Chapter 29.4-29.5 - Sampling problems with latent variables, no vehicles in the park: centered parameterization and comparison to lme4."

# ╔═╡ ce0c5e55-83b0-4c16-bf24-6009a12a20e9
md" ##### Set page layout for notebook."

# ╔═╡ 1b6b2084-5fb2-430a-bc19-7d9c7b9d8a1a
notebook_layout()

# ╔═╡ 15a7138c-db77-42bb-8d80-daa4ed5ceefc
md"""
With sum-to-zero constraints, the centered parameterization and centered predictors the model samples well (here with DynamicHMC.jl). The book then compares the full Bayesian inferences to the marginal maximum likelihood fit of lme4 (here MixedModels.jl, as in the CmdStan notebook).
"""

# ╔═╡ 80331b9d-76dd-4b79-ae8b-d68410464537
using MixedModels

# ╔═╡ 0724fb4d-7a7b-41ff-83c6-7147c3e1a836
begin
	park = CSV.read(bw_datadir("park", "park.csv"), DataFrame)
	item_names = [match(r"^\((\d+),'([^']*)'", l)[2] for l in readlines(bw_datadir("park", "park.txt"))]
	N = nrow(park)
	respondent_ids = sort(unique(park.submission_id))
	J = length(respondent_ids)
	K = length(item_names)
	respondent = Int.(indexin(park.submission_id, respondent_ids))
	item = park.question_id
	y = park.answer
	n_responses = [count(==(j), respondent) for j in 1:J]
	data_park = DataFrame(; y, respondent, item, male_name = park.male, white_name = park.white,
		n_responses_full = n_responses[respondent], n_skipped_full = K .- n_responses[respondent])
	(; N, J, K, all_27_answered = round(mean(n_responses .== K); digits = 2), fewest = minimum(n_responses), mean_y = round(mean(y); digits = 2))
end

# ╔═╡ c8efe485-5130-4efc-8235-1a7e84b1d024
park_data = (; N, J, K, L = 3, y, respondent, item,
	X = Float64.(Matrix(data_park[:, [:male_name, :white_name, :n_skipped_full]])));

# ╔═╡ d3d16fad-e8c3-47b7-be2d-c70f704bbf03
# posterior summary of a table of draws (chains stacked), with the columns of CmdStan's summary
function summary_park(post, names; nchains = 4)
	n = nrow(post) ÷ nchains
	DataFrame(map(names) do p
		s = draws_summary(reshape(post[!, p], n, nchains))
		(name = p, Mean = round(s.mean; sigdigits = 3), StdDev = round(s.sd; sigdigits = 2), R_hat = round(s.rhat; digits = 2),
			ESS_bulk = round(Int, s.ess_bulk), ESS_tail = round(Int, s.ess_tail))
	end)
end;

# ╔═╡ 95cc132c-e260-40c7-a68f-d4a5d16f415a
md"""
###### Stan's `sum_to_zero_vector[K]` is a vector of ``K - 1`` free parameters ``x`` mapped to ``K`` values ``a = Hx`` that sum to zero, with ``H`` the ``K \times (K - 1)`` Helmert matrix (orthonormal columns that sum to zero, as Stan's isometric transform; any such basis gives the same distribution of ``a``). With ``J = 2409`` respondents ``H`` is not formed: `sum_to_zero` computes ``Hx`` and `sum_to_zero_adjoint` computes ``H^T g`` (for the gradient) in ``O(K)`` operations. The transform has a constant Jacobian, and ``\sum a_i^2 = \sum x_i^2``.
"""

# ╔═╡ ad7d6868-3341-4def-bbef-b4a607ae724c
begin
	# Helper, candidate for the support package: a = H x, H the K × (K - 1) Helmert basis, O(K)
	function sum_to_zero(x)
		K = length(x) + 1
		a = zeros(eltype(x), K)
		s = zero(eltype(x))
		for j in K-1:-1:1
			c = x[j] / sqrt(j * (j + 1))
			s += c
			a[j] += s
			a[j+1] -= j * c
		end
		a
	end
	# H' g
	function sum_to_zero_adjoint(g)
		K = length(g)
		x = zeros(eltype(g), K - 1)
		s = zero(eltype(g))
		for j in 1:K-1
			s += g[j]
			x[j] = (s - j * g[j+1]) / sqrt(j * (j + 1))
		end
		x
	end
end;

# ╔═╡ f1686911-b2dd-48d6-bf8b-ed24ef2259b5
let x = randn(Xoshiro(1), 9), a = sum_to_zero(x), g = randn(Xoshiro(2), 10)
	(sum_a = sum(a), norm_a_minus_norm_x = norm(a) - norm(x), adjoint_check = dot(g, a) - dot(sum_to_zero_adjoint(g), x))
end

# ╔═╡ 0b15801f-a792-4b5a-b72f-b74fc47a7d00
md" #### Centered parameterization"

# ╔═╡ a8dab89c-68f6-4a30-8ab2-2d0f29429564
md"""
###### The third Stan model (`stan_park_3`): sum-to-zero constraints and the centered parameterization, `a_respondent ~ normal(0, sigma_respondent)` on all ``J`` elements.
###### The DynamicHMC translation (cell below) is the one of notebook 29.02, which serves all models of chapter 29.4: `param` selects the parameterization, here `:centered_stz`, ``a = Hx`` with ``a \sim \text{normal}(0, \sigma)`` (the log density has ``-J \log \sigma - \sum x_i^2 / 2\sigma^2``, as ``\sum a_i^2 = \sum x_i^2``). The free parameters are `x_respondent` and `x_item`; `park_post` (below) adds `a_respondent` and `a_item` to the draws, with Stan's names. Stan's `bernoulli_logit_glm(X, alpha, b)` is the Bernoulli log likelihood with logit ``\alpha + Xb``; `a` has no prior (flat), as in the Stan program. With ``N = 51953`` observations and 2442 parameters, the log density and its gradient are written out by hand in one loop over the observations (`park_logpost_grad`, `ad = :manual` below); the callable struct is the plain version of the same log density, used to check the gradient.
```stan
data {
  int<lower=0> N, J, K, L;
  array[N] int<lower=0, upper=1> y;
  array[N] int<lower=1, upper=J> respondent;
  array[N] int<lower=1, upper=K> item;
  matrix[N, L] X;
}
parameters {
  real a;
  vector[L] b;
  real<lower=0> sigma_respondent, sigma_item;
  sum_to_zero_vector[J] a_respondent;
  sum_to_zero_vector[K] a_item;
}
model {
  a_respondent ~ normal(0, sigma_respondent);
  a_item ~ normal(0, sigma_item);
  b ~ normal(0, 1);
  {sigma_respondent, sigma_item} ~ normal(0, 3);
  y ~ bernoulli_logit_glm(X, a + a_respondent[respondent] + a_item[item], b);
}
```
"""

# ╔═╡ 95ae4263-c975-4dcc-83ca-9cde33dd4df2
begin
	struct ParkIRT
		y::Vector{Int}
		respondent::Vector{Int}
		item::Vector{Int}
		X::Matrix{Float64}
		J::Int
		K::Int
		param::Symbol   # :noncentered, :noncentered_stz or :centered_stz
	end
	ParkIRT(d, param) = ParkIRT(d.y, d.respondent, d.item, d.X, d.J, d.K, param)
	function park_transformation(m::ParkIRT)
		nr, ni = m.param === :noncentered ? (m.J, m.K) : (m.J - 1, m.K - 1)
		as((a = asℝ, b = as(Vector, size(m.X, 2)), sigma_respondent = asℝ₊, sigma_item = asℝ₊,
			x_respondent = as(Vector, nr), x_item = as(Vector, ni)))
	end
	# the varying intercepts a_respondent and a_item
	function park_effects(m::ParkIRT, θ)
		(; sigma_respondent, sigma_item, x_respondent, x_item) = θ
		m.param === :noncentered && return (sigma_respondent .* x_respondent, sigma_item .* x_item)
		m.param === :noncentered_stz &&
			return (sigma_respondent .* sum_to_zero(x_respondent), sigma_item .* sum_to_zero(x_item))
		(sum_to_zero(x_respondent), sum_to_zero(x_item))
	end
	# the log density, written as the Stan program
	function (m::ParkIRT)(θ)
		(; a, b, sigma_respondent, sigma_item, x_respondent, x_item) = θ
		a_r, a_i = park_effects(m, θ)
		lp = sum(bk -> logpdf(Normal(0, 1), bk), b) + logpdf(Normal(0, 3), sigma_respondent) + logpdf(Normal(0, 3), sigma_item)
		if m.param === :centered_stz
			lp += sum(v -> logpdf(Normal(0, sigma_respondent), v), a_r) + sum(v -> logpdf(Normal(0, sigma_item), v), a_i)
		else
			lp += sum(v -> logpdf(Normal(0, 1), v), x_respondent) + sum(v -> logpdf(Normal(0, 1), v), x_item)
		end
		eta = a .+ a_r[m.respondent] .+ a_i[m.item] .+ m.X * b
		lp + sum(m.y .* eta .- log1pexp.(eta))
	end
	# the same log density and its gradient with respect to θ (a Dict keyed like θ)
	function park_logpost_grad(m::ParkIRT, θ)
		(; a, b, sigma_respondent, sigma_item, x_respondent, x_item) = θ
		a_r, a_i = park_effects(m, θ)
		L = length(b)
		g_r = zeros(m.J); g_i = zeros(m.K); g_b = zeros(L)
		g_a = 0.0
		lp = 0.0
		@inbounds for n in eachindex(m.y)
			η = a + a_r[m.respondent[n]] + a_i[m.item[n]]
			for l in 1:L
				η += m.X[n, l] * b[l]
			end
			e = exp(-abs(η))                       # log1pexp(η) and logistic(η) with one exp
			lp += m.y[n] * η - (max(η, 0.0) + log1p(e))
			ge = m.y[n] - (η > 0 ? 1 / (1 + e) : e / (1 + e))
			g_a += ge
			g_r[m.respondent[n]] += ge
			g_i[m.item[n]] += ge
			for l in 1:L
				g_b[l] += m.X[n, l] * ge
			end
		end
		σr, σi = sigma_respondent, sigma_item
		lp += sum(bk -> logpdf(Normal(0, 1), bk), b) + logpdf(Normal(0, 3), σr) + logpdf(Normal(0, 3), σi)
		g = Dict{Symbol, Any}(:a => g_a, :b => g_b .- b)
		gσr, gσi = -σr / 9, -σi / 9
		if m.param === :centered_stz
			lp += -m.J * (log(σr) + 0.5 * log(2π)) - sum(abs2, x_respondent) / (2σr^2) -
				m.K * (log(σi) + 0.5 * log(2π)) - sum(abs2, x_item) / (2σi^2)
			g[:x_respondent] = sum_to_zero_adjoint(g_r) .- x_respondent ./ σr^2
			g[:x_item] = sum_to_zero_adjoint(g_i) .- x_item ./ σi^2
			gσr += -m.J / σr + sum(abs2, x_respondent) / σr^3
			gσi += -m.K / σi + sum(abs2, x_item) / σi^3
		else
			lp += -0.5 * (sum(abs2, x_respondent) + sum(abs2, x_item)) - 0.5 * log(2π) * (length(x_respondent) + length(x_item))
			if m.param === :noncentered
				g[:x_respondent] = σr .* g_r .- x_respondent
				g[:x_item] = σi .* g_i .- x_item
			else
				g[:x_respondent] = σr .* sum_to_zero_adjoint(g_r) .- x_respondent
				g[:x_item] = σi .* sum_to_zero_adjoint(g_i) .- x_item
			end
			gσr += dot(a_r, g_r) / σr
			gσi += dot(a_i, g_i) / σi
		end
		g[:sigma_respondent] = gσr
		g[:sigma_item] = gσi
		lp, g
	end
	# Stan's init = 0.1 is uniform(-0.1, 0.1) around this point on the unconstrained scale
	park_init(m::ParkIRT) = (a = 0.0, b = zeros(size(m.X, 2)), sigma_respondent = 1.0, sigma_item = 1.0,
		x_respondent = zeros(m.param === :noncentered ? m.J : m.J - 1),
		x_item = zeros(m.param === :noncentered ? m.K : m.K - 1))
	m_park_3 = ParkIRT(park_data, :centered_stz)
end;

# ╔═╡ fb7fabcc-5258-41d1-b91e-2446bd1810ab
md"""
###### The hand-written gradient on the unconstrained scale (as in notebook 27.01). `manual_logdensity_and_gradient(f, t, x)` takes a function returning the log density and its gradient with respect to the parameters, and adds the chain rule and the log Jacobian of the `exp` of the positive parameters (`asℝ₊`); the other parameters are unconstrained. `ADgradient(:manual, …)` returns it for this model.
"""

# ╔═╡ 2b77ab93-d253-4d88-a1fb-d7390fbdaa6c
# Helper, candidate for the support package: a log density with a hand-written gradient.
# f(θ) returns (log density, Dict of d/dθ); t is a NamedTuple transformation of asℝ, asℝ₊,
# as(Vector, n) and as(Vector, asℝ₊, n) components.
begin
	const LDP = LogDensityProblems
	function manual_logdensity_and_gradient(f, t, x)
		all(isfinite, x) || return -Inf, zeros(length(x))
		θ = TransformVariables.transform(t, x)
		lp, g = f(θ)
		G = Float64[]
		for k in keys(θ)
			tr = getfield(t, :inner)[k]
			if tr isa TransformVariables.TVExp || tr isa TransformVariables.ArrayTransformation{<:TransformVariables.TVExp}
				lp += sum(log, θ[k])                     # log Jacobian of exp
				append!(G, g[k] .* θ[k] .+ 1)
			else
				append!(G, g[k])
			end
		end
		isfinite(lp) || return -Inf, zeros(length(x))
		lp, G
	end
	struct ManualGradient{L, F}
		ℓ::L
		f::F
	end
	LDP.capabilities(::Type{<:ManualGradient}) = LDP.LogDensityOrder{1}()
	LDP.dimension(g::ManualGradient) = LDP.dimension(g.ℓ)
	LDP.logdensity(g::ManualGradient, x) = LDP.logdensity(g.ℓ, x)
	LDP.logdensity_and_gradient(g::ManualGradient, x) = manual_logdensity_and_gradient(g.f, g.ℓ.transformation, x)
	BayesianWorkflowDHMCPlutoSupport.ADgradient(::Val{:manual}, ℓ::TransformedLogDensity{<:Any, ParkIRT}) =
		ManualGradient(ℓ, θ -> park_logpost_grad(ℓ.log_density_function, θ))
end;

# ╔═╡ 8f4ba348-275e-4065-8ca9-dc2fc1e9d1d5
md" ###### The hand-written gradient against ForwardDiff, at a random point (largest differences of the log density and of the gradient):"

# ╔═╡ 597e0bd7-5eeb-47ef-96b9-8e1900e64273
let m = m_park_3
	ℓ = TransformedLogDensity(park_transformation(m), m)
	x = 0.3 .* randn(Xoshiro(1), LDP.dimension(ℓ))
	lp, G = LDP.logdensity_and_gradient(BayesianWorkflowDHMCPlutoSupport.ADgradient(:manual, ℓ), x)
	lp_fd, G_fd = LDP.logdensity_and_gradient(BayesianWorkflowDHMCPlutoSupport.ADgradient(:ForwardDiff, ℓ), x)
	(max_diff_logdensity = abs(lp - lp_fd), max_rel_diff_gradient = maximum(abs, G .- G_fd) / maximum(abs, G_fd))
end

# ╔═╡ 6649e431-11c8-4331-9b2d-7a9751136037
md"""
###### Sampling. DynamicHMC's warmup starts with a unit metric; for this posterior (standard deviations from 0.003 for `b[3]` to more than 1 for some respondent intercepts) its first stage then needs trees of depth 10 and takes more than a minute per chain. `park_sample` therefore starts the warmup with a diagonal metric from the curvature of the log density: the mode of all parameters but the two standard deviations (fixed at 2; the joint mode of the centered model is at ``\sigma = 0``), found with Optim.jl's L-BFGS, and the diagonal of the Hessian there by finite differences of the gradient (a few seconds, included in the elapsed time of the first chain). Each chain starts, as Stan's `init = 0.1`, uniformly within 0.1 of ``a = 0``, ``b = 0``, ``\sigma = 1``, ``x = 0`` on the unconstrained scale. `short_warmup` has 200 warmup iterations (75 + 25 + 50 + 50), Stan's `num_warmup = 200`. `park_post` adds the varying intercepts to the draws, with Stan's names.
"""

# ╔═╡ fbe3f4b3-8d2a-4048-a215-cf55771d9cf7
# Helpers for this chapter
begin
	function park_sample(m::ParkIRT; ndraws = 1000, nchains = 4, rng = Xoshiro(1),
			warmup_stages = default_warmup_stages(), init_radius = 0.1)
		t = park_transformation(m)
		∇ℓ = BayesianWorkflowDHMCPlutoSupport.ADgradient(:manual, TransformedLogDensity(t, m))
		fg(x) = LDP.logdensity_and_gradient(∇ℓ, x)
		t0 = time_ns()
		# initial metric: the inverse of the diagonal of the Hessian at the mode of the other
		# parameters, with sigma_respondent = sigma_item = 2
		q̂ = collect(TransformVariables.inverse(t, merge(park_init(m), (sigma_respondent = 2.0, sigma_item = 2.0))))
		free = setdiff(eachindex(q̂), (2:3) .+ size(m.X, 2))
		full(z) = (q = copy(q̂); q[free] .= z; q)
		opt = BayesianWorkflowDHMCPlutoSupport.Optim.optimize(z -> -fg(full(z))[1],
			(G, z) -> (G .= .-fg(full(z))[2][free]), q̂[free], BayesianWorkflowDHMCPlutoSupport.Optim.LBFGS())
		q̂ = full(BayesianWorkflowDHMCPlutoSupport.Optim.minimizer(opt))
		g0 = fg(q̂)[2]
		δ = 1e-5
		h = map(eachindex(q̂)) do i
			q = copy(q̂); q[i] += δ
			max(-(fg(q)[2][i] - g0[i]) / δ, 1e-8)
		end
		κ = GaussianKineticEnergy(Diagonal(1 ./ h))
		t_metric = (time_ns() - t0) / 1e9
		q0 = collect(TransformVariables.inverse(t, park_init(m)))
		elapsed = Float64[]
		chains = map(1:nchains) do c
			t1 = time_ns()
			q = q0 .+ init_radius .* (2 .* rand(rng, length(q0)) .- 1)
			ch = mcmc_with_warmup(rng, ∇ℓ, ndraws; warmup_stages, initialization = (; q, κ))
			push!(elapsed, (time_ns() - t1) / 1e9 + (c == 1 ? t_metric : 0.0))
			ch
		end
		names = BayesianWorkflowDHMCPlutoSupport.flat_names(TransformVariables.transform(t, first(chains).posterior_matrix[:, 1]))
		BayesianWorkflowDHMCPlutoSupport.DHMCResult(t, names, chains, elapsed)
	end
	# the draws with Stan's names: a, b, the sigmas, (z_respondent, z_item,) a_respondent, a_item
	function park_post(r, m::ParkIRT)
		p = posterior_df(r)
		post = select(p, :a, r"^b\.", :sigma_respondent, :sigma_item)
		Xr, Xi = Matrix(p[:, r"^x_respondent\."]), Matrix(p[:, r"^x_item\."])
		if m.param === :noncentered
			A_r, A_i = p.sigma_respondent .* Xr, p.sigma_item .* Xi
		else
			Z_r = permutedims(reduce(hcat, sum_to_zero.(eachrow(Xr))))
			Z_i = permutedims(reduce(hcat, sum_to_zero.(eachrow(Xi))))
			if m.param === :noncentered_stz
				post = hcat(post, DataFrame(Z_r, ["z_respondent.$j" for j in 1:m.J]), DataFrame(Z_i, ["z_item.$k" for k in 1:m.K]))
				A_r, A_i = p.sigma_respondent .* Z_r, p.sigma_item .* Z_i
			else
				A_r, A_i = Z_r, Z_i
			end
		end
		post = hcat(post, DataFrame(A_r, ["a_respondent.$j" for j in 1:m.J]), DataFrame(A_i, ["a_item.$k" for k in 1:m.K]))
		metadata!(post, "dhmc_elapsed", dhmc_elapsed(r); style = :note)
	end
	short_warmup = default_warmup_stages(; init_steps = 75, middle_steps = 25, doubling_stages = 2, terminating_steps = 50)
end;

# ╔═╡ fa60c157-c87d-46e9-8dd8-49bd10652c41
begin
	r_3 = park_sample(m_park_3; ndraws = 200, warmup_stages = short_warmup, rng = Xoshiro(1))
	post_3 = park_post(r_3, m_park_3)
	(seconds = round(dhmc_elapsed(r_3)), chain_seconds = round.(r_3.elapsed))
end

# ╔═╡ 5f48f799-8b46-4565-ab24-e3021ac45d4e
tree_summary(r_3)

# ╔═╡ 6daefc14-f764-4684-bc07-214085edbda0
summary_park(post_3, ["a", "b.1", "b.2", "b.3", "sigma_respondent", "sigma_item"])

# ╔═╡ aa128448-b95e-49b2-ac64-057144387381
md"
Book: a -2.6 (0.06), ``\hat{R}`` 1.01, bulk ESS 742; sigma_item 2.4 (0.33), ``\hat{R}`` 1.00, bulk ESS 1905. The book's model has a fourth predictor (its summaries show `b[4]`; the book's code has three), so its ``a`` differs from the -2.4 here.
"

# ╔═╡ 8f6544e3-2bca-4bd0-a327-e9d62b012d98
md" #### Centering predictors"

# ╔═╡ e1c2ea65-8145-49b4-bfb9-aeb9bc21d338
md"""
###### The fourth Stan model (`stan_park_4`): as the third, with the predictors centered in `transformed data`. The DynamicHMC model (cell below) is `ParkIRT` with the centered predictor matrix.
```stan
data {
  int<lower=0> N, J, K, L;
  array[N] int<lower=0, upper=1> y;
  array[N] int<lower=1, upper=J> respondent;
  array[N] int<lower=1, upper=K> item;
  matrix[N, L] X;
}
transformed data {
  matrix[N, L] X_c;
  for (l in 1:L) {
    X_c[, l] = X[, l] - mean(X[, l]);
  }
}
parameters {
  real a;
  vector[L] b;
  real<lower=0> sigma_respondent, sigma_item;
  sum_to_zero_vector[J] a_respondent;
  sum_to_zero_vector[K] a_item;
}
model {
  a_respondent ~ normal(0, sigma_respondent);
  a_item ~ normal(0, sigma_item);
  b ~ normal(0, 1);
  {sigma_respondent, sigma_item} ~ normal(0, 3);
  y ~ bernoulli_logit_glm(X_c, a + a_respondent[respondent] + a_item[item], b);
}
```
"""

# ╔═╡ 39cf6ff6-7f25-4404-a0a2-e6e0ccf9cd46
m_park_4 = ParkIRT(merge(park_data, (X = park_data.X .- mean(park_data.X; dims = 1),)), :centered_stz);

# ╔═╡ b3b1326a-b047-4957-964f-e2f7219f323a
begin
	r_4 = park_sample(m_park_4; ndraws = 200, warmup_stages = short_warmup, rng = Xoshiro(1))
	post_4 = park_post(r_4, m_park_4)
	(seconds = round(dhmc_elapsed(r_4)), chain_seconds = round.(r_4.elapsed))
end

# ╔═╡ 6c8d58d9-d72f-4b10-9e25-deab288b7c4c
tree_summary(r_4)

# ╔═╡ 8217d8b7-c687-4fc5-962a-03c8cc48cd25
summary_park(post_4, ["a", "b.1", "b.2", "b.3", "sigma_respondent", "sigma_item"])

# ╔═╡ 0087607b-5467-4521-babe-3dbba0df2afd
md"
With centered predictors, ``a`` is the intercept for an average case. The final model with DynamicHMC's default warmup (900 iterations; Stan's default is 1000) and 1000 draws per chain:
"

# ╔═╡ 0a52ad51-8c7e-4491-a98d-784ddcc1aceb
begin
	r_final = park_sample(m_park_4; ndraws = 1000, rng = Xoshiro(1))
	post_final = park_post(r_final, m_park_4)
	(seconds = round(dhmc_elapsed(r_final)), seconds_short = round(dhmc_elapsed(r_4)), ratio = round(dhmc_elapsed(r_final) / dhmc_elapsed(r_4); digits = 2))
end

# ╔═╡ 671bc3ad-7502-427b-8a13-d297ff845c4e
tree_summary(r_final)

# ╔═╡ 1aef4361-a664-4253-9c95-4b2652ee6313
summary_park(post_final, ["a", "b.1", "b.2", "b.3", "sigma_respondent", "sigma_item"])

# ╔═╡ 925553a1-894b-4de7-9a33-7eccf9dd51cc
md"
Book: with 5 times more iterations the sampling time increases only about 50%, as most time is spent in warmup.
"

# ╔═╡ 3675139d-ed14-4584-96a3-42936fe647c3
md" #### Comparison to lme4"

# ╔═╡ 3dcf5736-e69e-40d4-9d02-788de3e60ddb
md"
The book compares these posteriors with lme4's `glmer` fit; here MixedModels.jl is used, which also maximizes the Laplace approximation of the marginal likelihood (lme4's default `nAGQ = 1`).
"

# ╔═╡ b83bb9a1-8903-45e3-829c-bfc59847a0de
begin
	groups = Dict(:item => Grouping(), :respondent => Grouping())
	t_lme4 = @elapsed fit_lme4 = fit(MixedModel,
		@formula(y ~ 1 + male_name + white_name + n_skipped_full + (1 | item) + (1 | respondent)),
		data_park, Bernoulli(); contrasts = groups, progress = false)
	(seconds = round(t_lme4; digits = 1),)
end

# ╔═╡ bbd08ade-afd9-47db-aad5-02a147b0f956
# conditional modes of the varying intercepts, by level
function ranef_by_level(m, g)
	t = DataFrame(raneftables(m)[g])
	v = zeros(nrow(t)); v[t[:, g]] .= t[:, 2]
	v
end;

# ╔═╡ b7df0dca-4820-4175-8531-aca3fb431471
# conditional standard deviations of the varying intercepts from the Laplace approximation:
# the square root of the diagonal of the inverse of Z'WZ + diag(1 / sigma^2)
function cond_sd(m)
	mu = fitted(m); w = mu .* (1 .- mu)
	s = VarCorr(m).σρ
	P = zeros(J + K, J + K)
	for i in eachindex(w)
		r, k = respondent[i], J + item[i]
		P[r, r] += w[i]; P[k, k] += w[i]; P[r, k] += w[i]; P[k, r] += w[i]
	end
	for r in 1:J P[r, r] += 1 / s.respondent.σ[1]^2 end
	for k in 1:K P[J + k, J + k] += 1 / s.item.σ[1]^2 end
	v = sqrt.(diag(inv(Symmetric(P))))
	(respondent = v[1:J], item = v[J+1:end])
end;

# ╔═╡ 8ce24304-b78d-465f-b4ba-0cb4f3873caf
sd_lme4 = cond_sd(fit_lme4);

# ╔═╡ b29f7f64-ba1f-4603-962e-c3bb09229463
(dhmc_seconds = round(dhmc_elapsed(r_final)), lme4_seconds = round(t_lme4; digits = 1), ratio = round(dhmc_elapsed(r_final) / t_lme4; digits = 1))

# ╔═╡ c76ae0da-91c4-4fb8-b8f6-850c084b0a67
let
	f = Figure(; size = (1000, 450))
	z = quantile(Normal(), 0.95)
	for (i, (g, n)) in enumerate([(:item, K), (:respondent, J)])
		m = ranef_by_level(fit_lme4, g); se = getproperty(sd_lme4, g)
		A = Matrix(post_final[:, ["a_$g.$k" for k in 1:n]])
		q = [quantile(c, [0.05, 0.95]) for c in eachcol(A)]
		pm = vec(mean(A; dims = 1))
		ax = Axis(f[1, i]; title = "a_$g", xlabel = "lme4 (MixedModels)", ylabel = "DynamicHMC")
		k = i == 1 ? (1:n) : (1:50)
		rangebars!(ax, m[k], first.(q[k]), last.(q[k]); color = (:steelblue, 0.6))
		rangebars!(ax, pm[k], m[k] .- z .* se[k], m[k] .+ z .* se[k]; direction = :x, color = (:red, 0.5))
		scatter!(ax, m[k], pm[k]; color = :black, markersize = 5)
		ablines!(ax, 0, 1; color = :grey, linestyle = :dash)
	end
	f
end

# ╔═╡ 7e2ffe36-26fa-486b-bb6a-aea4117ba28f
md"
Figure 29.5: point estimates (conditional modes for MixedModels, posterior means for DynamicHMC) and 90% intervals (normal approximation, red, horizontal; central posterior intervals, blue, vertical) for (a) the item intercepts and (b) the first 50 respondent intercepts. The average widths of the intervals:
"

# ╔═╡ 0bbab632-c422-4f3e-94e6-a576a3176856
let
	w(g, n) = mean(k -> diff(quantile(post_final[!, "a_$g.$k"], [0.05, 0.95]))[1], 1:n)
	(width_item_dhmc = round(w("item", K); digits = 2), width_item_lme4 = round(2 * 1.645 * mean(sd_lme4.item); digits = 2),
	 width_respondent_dhmc = round(w("respondent", J); digits = 2), width_respondent_lme4 = round(2 * 1.645 * mean(sd_lme4.respondent); digits = 2))
end

# ╔═╡ 7d71f210-6823-46a8-b5da-6e610cfddd93
md"
The book finds the Bayesian intervals slightly wider, as they also average over the uncertainty in sigma_item and sigma_respondent. Here that holds for the respondent intercepts (average width 2.64 against 2.52), but the item intercepts' posterior intervals are slightly narrower (0.32 against 0.34). A likely reason, not checked: the posterior item intercepts sum to zero, so their common shift is in ``a``, while the conditional modes need not sum to zero (here they sum to about 4). That also moves the points of panel (a) off the diagonal (the largest difference between a posterior mean and a conditional mode is 0.68).
"

# ╔═╡ da8e254f-f123-44cc-834c-1b72e533a937
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl (`init = 0.1`, seed 1, as there), and both posteriors side by side: the third model with 200 warmup and 200 sampling iterations, the fourth with the defaults (1000 + 1000), against the final DynamicHMC run. The short run of the fourth model (the same program) is not repeated. Set `BWP_STAN=true` (and have a CmdStan installation) to run it. The comparison covers ``a``, ``b``, the standard deviations and the item intercepts; the 2409 respondent intercepts are summarized separately."

# ╔═╡ cc3a0bf9-2fd2-4534-81bd-2b67fd229069
stan_park_3 = "
data {
  int<lower=0> N, J, K, L;
  array[N] int<lower=0, upper=1> y;
  array[N] int<lower=1, upper=J> respondent;
  array[N] int<lower=1, upper=K> item;
  matrix[N, L] X;
}
parameters {
  real a;
  vector[L] b;
  real<lower=0> sigma_respondent, sigma_item;
  sum_to_zero_vector[J] a_respondent;
  sum_to_zero_vector[K] a_item;
}
model {
  a_respondent ~ normal(0, sigma_respondent);
  a_item ~ normal(0, sigma_item);
  b ~ normal(0, 1);
  {sigma_respondent, sigma_item} ~ normal(0, 3);
  y ~ bernoulli_logit_glm(X, a + a_respondent[respondent] + a_item[item], b);
}
";

# ╔═╡ af5bc0a8-de8f-42df-9f94-d9a98b491bd1
stan_park_4 = "
data {
  int<lower=0> N, J, K, L;
  array[N] int<lower=0, upper=1> y;
  array[N] int<lower=1, upper=J> respondent;
  array[N] int<lower=1, upper=K> item;
  matrix[N, L] X;
}
transformed data {
  matrix[N, L] X_c;
  for (l in 1:L) {
    X_c[, l] = X[, l] - mean(X[, l]);
  }
}
parameters {
  real a;
  vector[L] b;
  real<lower=0> sigma_respondent, sigma_item;
  sum_to_zero_vector[J] a_respondent;
  sum_to_zero_vector[K] a_item;
}
model {
  a_respondent ~ normal(0, sigma_respondent);
  a_item ~ normal(0, sigma_item);
  b ~ normal(0, 1);
  {sigma_respondent, sigma_item} ~ normal(0, 3);
  y ~ bernoulli_logit_glm(X_c, a + a_respondent[respondent] + a_item[item], b);
}
";

# ╔═╡ d9f8ec1c-b8d3-458f-bf25-3b667ed15c95
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ f54e909e-1bbc-4da8-bff1-fed2242cc240
if compare_stan
	using CmdStan
end

# ╔═╡ ec16778a-27fd-4a7b-90af-c776dd951a2c
if compare_stan
	res_3 = compare_with_stan("park_3", stan_park_3, park_data, post_3;
		method = Sample(; num_warmup = 200, num_samples = 200), seed = 1, init = 0.1,
		params = [:a, :b, :sigma_respondent, :sigma_item, :a_item])
	res_3.comparison
end

# ╔═╡ 65086b48-223f-4b45-9e3e-657a35cb99e5
if compare_stan
	res_4 = compare_with_stan("park_4", stan_park_4, park_data, post_final; seed = 1, init = 0.1,
		params = [:a, :b, :sigma_respondent, :sigma_item, :a_item])
	res_4.comparison
end

# ╔═╡ c3b4480c-ade6-4d23-8a3b-a511cb89bda7
md" ###### The respondent intercepts: the largest and the 95% quantile of ``|z|`` over the 2409 respondents."

# ╔═╡ 1cca27ab-cb08-4501-acf0-e955e1057e15
if compare_stan
	DataFrame(map([("park_3", res_3, post_3), ("park_4", res_4, post_final)]) do (name, res, post)
		z = abs.(compare_posteriors(post, posterior_df(res.fit), [:a_respondent]).z)
		(model = name, max_abs_z = round(maximum(z); digits = 2), q95_abs_z = round(quantile(z, 0.95); digits = 2))
	end)
end

# ╔═╡ 5c35bf87-f4a6-43c1-882e-a66983f4cccc
md" ###### The average widths of the 90% posterior intervals of the varying intercepts, final DynamicHMC run and Stan's run with the defaults:"

# ╔═╡ 2750d25d-d777-45b6-81bb-e33fa9bc2a59
if compare_stan
	let p_stan = posterior_df(res_4.fit)
		w(p, g, n) = round(mean(k -> diff(quantile(p[!, "a_$g.$k"], [0.05, 0.95]))[1], 1:n); digits = 2)
		DataFrame(fit = ["DynamicHMC", "Stan"], width_item = [w(post_final, "item", K), w(p_stan, "item", K)],
			width_respondent = [w(post_final, "respondent", J), w(p_stan, "respondent", J)])
	end
end

# ╔═╡ e358768b-f422-4a12-9230-933310526b2b
if compare_stan
	stan_comparison = vcat(res_3.comparison, res_4.comparison; cols = :union)
end

# ╔═╡ cf895a80-0910-4ac5-9250-36369f8e2293
md"
###### Elapsed times in seconds: `dhmc_s` the DynamicHMC run (4 chains one after another, including the initial metric and, for the first model, Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`), `stan_compile_s` compiling the Stan program.
"

# ╔═╡ 25ac494d-1659-466a-afb5-34f80acaf301
if compare_stan
	stan_timing = DataFrame([res_3.timing, res_4.timing])
end

# ╔═╡ Cell order:
# ╠═5442d5ab-6eaa-4315-bd2a-5bd5dbf7448b
# ╠═09c8f277-71e0-4f8c-941c-bdf1dfffdf71
# ╠═22a64cf5-a444-4b93-8b08-ae3dc9630441
# ╟─f68ebc5b-b74c-4502-8692-025cd5a057a3
# ╟─ce0c5e55-83b0-4c16-bf24-6009a12a20e9
# ╠═1b6b2084-5fb2-430a-bc19-7d9c7b9d8a1a
# ╟─15a7138c-db77-42bb-8d80-daa4ed5ceefc
# ╠═80331b9d-76dd-4b79-ae8b-d68410464537
# ╠═0724fb4d-7a7b-41ff-83c6-7147c3e1a836
# ╠═c8efe485-5130-4efc-8235-1a7e84b1d024
# ╠═d3d16fad-e8c3-47b7-be2d-c70f704bbf03
# ╟─95cc132c-e260-40c7-a68f-d4a5d16f415a
# ╠═ad7d6868-3341-4def-bbef-b4a607ae724c
# ╠═f1686911-b2dd-48d6-bf8b-ed24ef2259b5
# ╟─0b15801f-a792-4b5a-b72f-b74fc47a7d00
# ╟─a8dab89c-68f6-4a30-8ab2-2d0f29429564
# ╠═95ae4263-c975-4dcc-83ca-9cde33dd4df2
# ╟─fb7fabcc-5258-41d1-b91e-2446bd1810ab
# ╠═2b77ab93-d253-4d88-a1fb-d7390fbdaa6c
# ╟─8f4ba348-275e-4065-8ca9-dc2fc1e9d1d5
# ╠═597e0bd7-5eeb-47ef-96b9-8e1900e64273
# ╟─6649e431-11c8-4331-9b2d-7a9751136037
# ╠═fbe3f4b3-8d2a-4048-a215-cf55771d9cf7
# ╠═fa60c157-c87d-46e9-8dd8-49bd10652c41
# ╠═5f48f799-8b46-4565-ab24-e3021ac45d4e
# ╠═6daefc14-f764-4684-bc07-214085edbda0
# ╟─aa128448-b95e-49b2-ac64-057144387381
# ╟─8f6544e3-2bca-4bd0-a327-e9d62b012d98
# ╟─e1c2ea65-8145-49b4-bfb9-aeb9bc21d338
# ╠═39cf6ff6-7f25-4404-a0a2-e6e0ccf9cd46
# ╠═b3b1326a-b047-4957-964f-e2f7219f323a
# ╠═6c8d58d9-d72f-4b10-9e25-deab288b7c4c
# ╠═8217d8b7-c687-4fc5-962a-03c8cc48cd25
# ╟─0087607b-5467-4521-babe-3dbba0df2afd
# ╠═0a52ad51-8c7e-4491-a98d-784ddcc1aceb
# ╠═671bc3ad-7502-427b-8a13-d297ff845c4e
# ╠═1aef4361-a664-4253-9c95-4b2652ee6313
# ╟─925553a1-894b-4de7-9a33-7eccf9dd51cc
# ╟─3675139d-ed14-4584-96a3-42936fe647c3
# ╟─3dcf5736-e69e-40d4-9d02-788de3e60ddb
# ╠═b83bb9a1-8903-45e3-829c-bfc59847a0de
# ╠═bbd08ade-afd9-47db-aad5-02a147b0f956
# ╠═b7df0dca-4820-4175-8531-aca3fb431471
# ╠═8ce24304-b78d-465f-b4ba-0cb4f3873caf
# ╠═b29f7f64-ba1f-4603-962e-c3bb09229463
# ╠═c76ae0da-91c4-4fb8-b8f6-850c084b0a67
# ╟─7e2ffe36-26fa-486b-bb6a-aea4117ba28f
# ╠═0bbab632-c422-4f3e-94e6-a576a3176856
# ╟─7d71f210-6823-46a8-b5da-6e610cfddd93
# ╟─da8e254f-f123-44cc-834c-1b72e533a937
# ╠═cc3a0bf9-2fd2-4534-81bd-2b67fd229069
# ╠═af5bc0a8-de8f-42df-9f94-d9a98b491bd1
# ╠═d9f8ec1c-b8d3-458f-bf25-3b667ed15c95
# ╠═f54e909e-1bbc-4da8-bff1-fed2242cc240
# ╠═ec16778a-27fd-4a7b-90af-c776dd951a2c
# ╠═65086b48-223f-4b45-9e3e-657a35cb99e5
# ╟─c3b4480c-ade6-4d23-8a3b-a511cb89bda7
# ╠═1cca27ab-cb08-4501-acf0-e955e1057e15
# ╟─5c35bf87-f4a6-43c1-882e-a66983f4cccc
# ╠═2750d25d-d777-45b6-81bb-e33fa9bc2a59
# ╠═e358768b-f422-4a12-9230-933310526b2b
# ╟─cf895a80-0910-4ac5-9250-36369f8e2293
# ╠═25ac494d-1659-466a-afb5-34f80acaf301
