### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 73a65d66-ec37-4288-a981-fb4461e3daca
using Pkg

# ╔═╡ b5754d23-2d37-467d-ba50-66b156dc6382
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 60fd0c0b-8981-4dcf-9e34-ff40a9b0bc12
begin
	using CairoMakie
	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 15a333e6-17c7-4899-ba50-d744bf8d1c15
md" ## Chapter 29.4 - Sampling problems with latent variables, no vehicles in the park: non-centered parameterizations."

# ╔═╡ fdcb359d-8ad7-4b0c-aefa-b2c5680b775e
md" ##### Set page layout for notebook."

# ╔═╡ ddf9ef31-9f48-495f-bfc8-d28f7649bf3e
notebook_layout()

# ╔═╡ 8f189ab6-94c2-412e-993f-3fffc57067be
md"""
The Bayesian item-response model, sampled with DynamicHMC.jl, with short runs (about 200 warmup and 200 sampling iterations, as in the book): the non-centered parameterization mixes poorly, first because the intercepts are not identified, and with sum-to-zero constraints because the likelihood for each item is strong.
"""

# ╔═╡ 9b7511c1-80a9-44ce-a536-ca5284ea6d40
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

# ╔═╡ bee05bf1-d474-4f52-82fd-bc7feae81c0d
park_data = (; N, J, K, L = 3, y, respondent, item,
	X = Float64.(Matrix(data_park[:, [:male_name, :white_name, :n_skipped_full]])));

# ╔═╡ b4c25f60-39bf-4266-8b8b-379885a4d3d4
# posterior summary of a table of draws (chains stacked), with the columns of CmdStan's summary
function summary_park(post, names; nchains = 4)
	n = nrow(post) ÷ nchains
	DataFrame(map(names) do p
		s = draws_summary(reshape(post[!, p], n, nchains))
		(name = p, Mean = round(s.mean; sigdigits = 3), StdDev = round(s.sd; sigdigits = 2), R_hat = round(s.rhat; digits = 2),
			ESS_bulk = round(Int, s.ess_bulk), ESS_tail = round(Int, s.ess_tail))
	end)
end;

# ╔═╡ 5c8f2d83-dd08-4f05-ad6c-b258e825caa4
md"""
###### Stan's `sum_to_zero_vector[K]` is a vector of ``K - 1`` free parameters ``x`` mapped to ``K`` values ``a = Hx`` that sum to zero, with ``H`` the ``K \times (K - 1)`` Helmert matrix (orthonormal columns that sum to zero, as Stan's isometric transform; any such basis gives the same distribution of ``a``). With ``J = 2409`` respondents ``H`` is not formed: `sum_to_zero` computes ``Hx`` and `sum_to_zero_adjoint` computes ``H^T g`` (for the gradient) in ``O(K)`` operations. The transform has a constant Jacobian, and ``\sum a_i^2 = \sum x_i^2``.
"""

# ╔═╡ fd08a44a-749a-43a3-9d29-e583b0b6070b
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

# ╔═╡ 7ad2fa65-cfd2-4b89-af08-6bdb9da491f9
let x = randn(Xoshiro(1), 9), a = sum_to_zero(x), g = randn(Xoshiro(2), 10)
	(sum_a = sum(a), norm_a_minus_norm_x = norm(a) - norm(x), adjoint_check = dot(g, a) - dot(sum_to_zero_adjoint(g), x))
end

# ╔═╡ 5a8d122c-2b7e-4915-bc33-83d25c9fe4ba
md" #### Non-centered parameterization"

# ╔═╡ 0ce4a620-f696-492b-985e-1cc6bd30cd8f
md"""
###### The first Stan model (`stan_park_1`): the varying intercepts with a `multiplier`, i.e. sampled as ``a = \sigma x`` with ``x \sim \text{normal}(0, 1)``.
###### The DynamicHMC translation (cell below) serves all four Stan models of chapter 29.4: `param` selects the parameterization, `:noncentered` (this model: ``a = \sigma x``), `:noncentered_stz` (``a = \sigma Hx``, the next model) or `:centered_stz` (``a = Hx`` with ``a \sim \text{normal}(0, \sigma)``, notebook 29.03). The free parameters are `x_respondent` and `x_item`; `park_post` (below) adds `a_respondent`, `a_item` (and `z_respondent`, `z_item`) to the draws, with Stan's names. Stan's `bernoulli_logit_glm(X, alpha, b)` is the Bernoulli log likelihood with logit ``\alpha + Xb``; `a` has no prior (flat), as in the Stan program. With ``N = 51953`` observations and 2442 (or 2444) parameters, the log density and its gradient are written out by hand in one loop over the observations (`park_logpost_grad`, `ad = :manual` below); the callable struct is the plain version of the same log density, used to check the gradient.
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
  vector<multiplier=sigma_respondent>[J] a_respondent;
  vector<multiplier=sigma_item>[K] a_item;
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

# ╔═╡ 412fec50-a69d-42f6-b00a-1b34654d2fb9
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
	m_park_1 = ParkIRT(park_data, :noncentered)
end;

# ╔═╡ 0e19f8a2-34bc-44ab-aeff-45c968ce538b
md"""
###### The hand-written gradient on the unconstrained scale (as in notebook 27.01). `manual_logdensity_and_gradient(f, t, x)` takes a function returning the log density and its gradient with respect to the parameters, and adds the chain rule and the log Jacobian of the `exp` of the positive parameters (`asℝ₊`); the other parameters are unconstrained. `ADgradient(:manual, …)` returns it for this model.
"""

# ╔═╡ 40c0bc69-2c7a-4b03-b481-1d3a4597a4f2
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

# ╔═╡ 92433522-db22-4603-9aff-f038ddd75082
md" ###### The hand-written gradient against ForwardDiff, at a random point, for the parameterizations of this notebook (largest differences of the log density and of the gradient):"

# ╔═╡ f14748eb-6586-4090-a622-36e3b91ca3f8
DataFrame(map((:noncentered, :noncentered_stz)) do p
	m = ParkIRT(park_data, p)
	ℓ = TransformedLogDensity(park_transformation(m), m)
	x = 0.3 .* randn(Xoshiro(1), LDP.dimension(ℓ))
	lp, G = LDP.logdensity_and_gradient(BayesianWorkflowDHMCPlutoSupport.ADgradient(:manual, ℓ), x)
	lp_fd, G_fd = LDP.logdensity_and_gradient(BayesianWorkflowDHMCPlutoSupport.ADgradient(:ForwardDiff, ℓ), x)
	(param = p, max_diff_logdensity = abs(lp - lp_fd), max_rel_diff_gradient = maximum(abs, G .- G_fd) / maximum(abs, G_fd))
end)

# ╔═╡ 357931b1-289f-4fbf-9541-907018f1939c
md"""
###### Sampling. DynamicHMC's warmup starts with a unit metric; for this posterior (standard deviations from 0.003 for `b[3]` to more than 1 for some respondent intercepts) its first stage then needs trees of depth 10 and takes more than a minute per chain. `park_sample` therefore starts the warmup with a diagonal metric from the curvature of the log density: the mode of all parameters but the two standard deviations (fixed at 2; the joint mode of the centered model is at ``\sigma = 0``), found with Optim.jl's L-BFGS, and the diagonal of the Hessian there by finite differences of the gradient (a few seconds, included in the elapsed time of the first chain). Each chain starts, as Stan's `init = 0.1`, uniformly within 0.1 of ``a = 0``, ``b = 0``, ``\sigma = 1``, ``x = 0`` on the unconstrained scale. `short_warmup` has 200 warmup iterations (75 + 25 + 50 + 50), Stan's `num_warmup = 200`. `park_post` adds the varying intercepts to the draws, with Stan's names.
"""

# ╔═╡ 86954fbe-ca47-4793-b193-058a81c89200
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

# ╔═╡ 96340a4b-0057-4fda-aa1a-c942c5ebd1a3
begin
	r_1 = park_sample(m_park_1; ndraws = 200, warmup_stages = short_warmup, rng = Xoshiro(1))
	post_1 = park_post(r_1, m_park_1)
	(seconds = round(dhmc_elapsed(r_1)), chain_seconds = round.(r_1.elapsed))
end

# ╔═╡ 22725aa2-3436-43df-8e75-90fbe6ededa6
tree_summary(r_1)

# ╔═╡ 4bde24eb-3038-4efd-a8f6-b47561ffeaf4
summary_park(post_1, ["a", "b.1", "b.2", "b.3", "sigma_respondent", "sigma_item", "a_item.1", "a_item.2", "a_item.3", "a_item.4", "a_respondent.1", "a_respondent.2", "a_respondent.3"])

# ╔═╡ 8f080973-4d53-4c54-b305-49ef13bcc706
md"
Book: a -2.8 (0.43), ``\hat{R}`` 1.09, bulk ESS 49; a_item[1] 8.56 (0.49), ``\hat{R}`` 1.08, ESS 66; high ESS for the respondent intercepts. DynamicHMC shows the same problem: ``a`` and the item intercepts mix poorly (``\hat{R}`` above 1.05, ESS a few dozen), the respondent intercepts and ``b`` mix well. With 200 draws per chain where ``a`` is not identified, the posterior means of ``a`` and the item intercepts depend on the run (compare with Stan's in the comparison section).
"

# ╔═╡ ea6abf59-b3d6-4c29-842f-2dc264870f2c
let
	f = Figure(; size = (1000, 380))
	n = nrow(post_1) ÷ 4
	ax1 = Axis(f[1, 1]; title = "a) trace of a", xlabel = "Iteration", ylabel = "a")
	for c in 1:4
		lines!(ax1, 1:n, post_1.a[(c - 1) * n .+ (1:n)]; label = "chain $c")
	end
	ax2 = Axis(f[1, 2]; title = "b) draws of a and sum(a_item)", xlabel = "a", ylabel = "sum(a_item)")
	scatter!(ax2, post_1.a, vec(sum(Matrix(post_1[:, ["a_item.$k" for k in 1:K]]); dims = 2)); color = (:black, 0.4), markersize = 4)
	f
end

# ╔═╡ c1e53c07-3ee7-4dd0-8bb7-32ac2e0057b8
md"
Figure 29.3: (a) the high autocorrelation of ``a``, and (b) its strong correlation with the sum of the item intercepts: ``a``, `a_respondent` and `a_item` all shift the total intercept, so they are not well identified separately.
"

# ╔═╡ 9c29ed64-ce97-40fa-bb8a-300df673ff56
md" #### Sum-to-zero constraint"

# ╔═╡ d4209b1d-512b-40d3-ac54-84ae727f3e73
md"""
###### The second Stan model (`stan_park_2`): sum-to-zero constraints, non-centered with explicit latent values `z_respondent` and `z_item`. The DynamicHMC model (cell below) is `ParkIRT` with `param = :noncentered_stz`: ``z = Hx``, `z ~ std_normal()` on all elements (``\sum z_i^2 = \sum x_i^2``), and ``a = \sigma z``.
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
  sum_to_zero_vector[J] z_respondent;
  sum_to_zero_vector[K] z_item;
}
transformed parameters {
  vector[J] a_respondent = z_respondent * sigma_respondent;
  vector[K] a_item = z_item * sigma_item;
}
model {
  z_respondent ~ std_normal();
  z_item ~ std_normal();
  b ~ normal(0, 1);
  {sigma_respondent, sigma_item} ~ normal(0, 3);
  y ~ bernoulli_logit_glm(X, a + a_respondent[respondent] + a_item[item], b);
}
```
"""

# ╔═╡ f3974f95-9811-4dd8-b9b4-f901944cfcdd
m_park_2 = ParkIRT(park_data, :noncentered_stz);

# ╔═╡ baf98923-c713-4bed-9b44-f2a229fc5266
begin
	r_2 = park_sample(m_park_2; ndraws = 200, warmup_stages = short_warmup, rng = Xoshiro(1))
	post_2 = park_post(r_2, m_park_2)
	(seconds = round(dhmc_elapsed(r_2)), chain_seconds = round.(r_2.elapsed))
end

# ╔═╡ 9fd856d4-ee25-4af8-9e88-b28bab4376af
tree_summary(r_2)

# ╔═╡ 01127355-c5e6-40f5-93fc-e0919eebdee7
summary_park(post_2, ["a", "b.1", "b.2", "b.3", "sigma_respondent", "sigma_item", "z_item.1", "z_item.2", "z_item.3"])

# ╔═╡ 9ee19b2d-ba2c-4523-9aa7-af0af018b2a5
md"
Book: a -2.6 (0.06), ``\hat{R}`` 1.01; sigma_item 2.5 (0.37), ``\hat{R}`` 1.14, bulk ESS 28; z_item[1] 3.47 (0.52), ``\hat{R}`` 1.14, ESS 29. The book's model has a fourth predictor (its summaries show `b[4]`; the book's code has three), so its ``a`` differs from the -2.4 here. Its `z_item` values depend on the order of the items.
"

# ╔═╡ be292e03-5ee9-4e49-b5f1-55d4016e03a5
let
	f = Figure(; size = (1000, 380))
	ax1 = Axis(f[1, 1]; title = "a)", xlabel = "a_item[1]", ylabel = "sigma_item")
	scatter!(ax1, post_2[:, "a_item.1"], post_2.sigma_item; color = (:black, 0.4), markersize = 4)
	ax2 = Axis(f[1, 2]; title = "b)", xlabel = "z_item[1]", ylabel = "log(sigma_item)")
	scatter!(ax2, post_2[:, "z_item.1"], log.(post_2.sigma_item); color = (:black, 0.4), markersize = 4)
	f
end

# ╔═╡ adf999c3-1b94-4692-b2b3-1fefad95bd35
md"
Figure 29.4: (a) no sign of a funnel for a_item[1] and sigma_item, but (b) the sampled parameters z_item[1] and log(sigma_item) are strongly correlated: with many observations per item the likelihood is strong, and the centered parameterization is a better choice.
"

# ╔═╡ 2eb2b90f-cc83-4acc-96f4-aec237432d33
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl (200 warmup and 200 sampling iterations, `init = 0.1`, seed 1, as there), and both posteriors side by side. Set `BWP_STAN=true` (and have a CmdStan installation) to run it. The comparison covers ``a``, ``b``, the standard deviations, the item intercepts (and `z_item`); the 2409 respondent intercepts are summarized separately. With 200 draws per chain and poorly mixing parameters, the Monte Carlo error of the means is large: for the first model, where ``a`` and the item intercepts are not identified separately, the two runs need not agree for those."

# ╔═╡ 9ce0b01c-a300-4330-b2e9-e4d39fc418f5
stan_park_1 = "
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
  vector<multiplier=sigma_respondent>[J] a_respondent;
  vector<multiplier=sigma_item>[K] a_item;
}
model {
  a_respondent ~ normal(0, sigma_respondent);
  a_item ~ normal(0, sigma_item);
  b ~ normal(0, 1);
  {sigma_respondent, sigma_item} ~ normal(0, 3);
  y ~ bernoulli_logit_glm(X, a + a_respondent[respondent] + a_item[item], b);
}
";

# ╔═╡ b1236a70-acb0-4b59-861a-fdb3c8fc732e
stan_park_2 = "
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
  sum_to_zero_vector[J] z_respondent;
  sum_to_zero_vector[K] z_item;
}
transformed parameters {
  vector[J] a_respondent = z_respondent * sigma_respondent;
  vector[K] a_item = z_item * sigma_item;
}
model {
  z_respondent ~ std_normal();
  z_item ~ std_normal();
  b ~ normal(0, 1);
  {sigma_respondent, sigma_item} ~ normal(0, 3);
  y ~ bernoulli_logit_glm(X, a + a_respondent[respondent] + a_item[item], b);
}
";

# ╔═╡ 62f92fae-f90b-4602-bf66-4071934cfb89
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 56d7a6fe-fb86-4b53-846d-ef85eb9b931e
if compare_stan
	using CmdStan
end

# ╔═╡ 42e93d6f-ea1f-4f66-877e-9f317318aeb8
if compare_stan
	res_1 = compare_with_stan("park_1", stan_park_1, park_data, post_1;
		method = Sample(; num_warmup = 200, num_samples = 200), seed = 1, init = 0.1,
		params = [:a, :b, :sigma_respondent, :sigma_item, :a_item])
	res_1.comparison
end

# ╔═╡ 0bc01c19-d4d2-4602-aba9-5bc6b9e93fbc
if compare_stan
	res_2 = compare_with_stan("park_2", stan_park_2, park_data, post_2;
		method = Sample(; num_warmup = 200, num_samples = 200), seed = 1, init = 0.1,
		params = [:a, :b, :sigma_respondent, :sigma_item, :z_item, :a_item])
	res_2.comparison
end

# ╔═╡ 38df4668-dba5-48af-8728-8e60c4ec3681
md" ###### The respondent intercepts: the largest and the 95% quantile of ``|z|`` over the 2409 respondents."

# ╔═╡ d1e0545d-2bcc-4a43-a01b-d19588c886ed
if compare_stan
	DataFrame(map([("park_1", res_1, post_1), ("park_2", res_2, post_2)]) do (name, res, post)
		z = abs.(compare_posteriors(post, posterior_df(res.fit), [:a_respondent]).z)
		(model = name, max_abs_z = round(maximum(z); digits = 2), q95_abs_z = round(quantile(z, 0.95); digits = 2))
	end)
end

# ╔═╡ d8f3074a-0efc-45f9-8b1e-14f181bd2843
if compare_stan
	stan_comparison = vcat(res_1.comparison, res_2.comparison; cols = :union)
end

# ╔═╡ afeeee23-673c-46e9-a7e8-0b5694dcc4a6
md"
###### Elapsed times in seconds: `dhmc_s` the DynamicHMC run (4 chains one after another, including the initial metric and, for the first model, Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`), `stan_compile_s` compiling the Stan program.
"

# ╔═╡ d49c8a95-8aa0-4bf8-bd31-675bb97f9b5e
if compare_stan
	stan_timing = DataFrame([res_1.timing, res_2.timing])
end

# ╔═╡ Cell order:
# ╠═73a65d66-ec37-4288-a981-fb4461e3daca
# ╠═b5754d23-2d37-467d-ba50-66b156dc6382
# ╠═60fd0c0b-8981-4dcf-9e34-ff40a9b0bc12
# ╟─15a333e6-17c7-4899-ba50-d744bf8d1c15
# ╟─fdcb359d-8ad7-4b0c-aefa-b2c5680b775e
# ╠═ddf9ef31-9f48-495f-bfc8-d28f7649bf3e
# ╟─8f189ab6-94c2-412e-993f-3fffc57067be
# ╠═9b7511c1-80a9-44ce-a536-ca5284ea6d40
# ╠═bee05bf1-d474-4f52-82fd-bc7feae81c0d
# ╠═b4c25f60-39bf-4266-8b8b-379885a4d3d4
# ╟─5c8f2d83-dd08-4f05-ad6c-b258e825caa4
# ╠═fd08a44a-749a-43a3-9d29-e583b0b6070b
# ╠═7ad2fa65-cfd2-4b89-af08-6bdb9da491f9
# ╟─5a8d122c-2b7e-4915-bc33-83d25c9fe4ba
# ╟─0ce4a620-f696-492b-985e-1cc6bd30cd8f
# ╠═412fec50-a69d-42f6-b00a-1b34654d2fb9
# ╟─0e19f8a2-34bc-44ab-aeff-45c968ce538b
# ╠═40c0bc69-2c7a-4b03-b481-1d3a4597a4f2
# ╟─92433522-db22-4603-9aff-f038ddd75082
# ╠═f14748eb-6586-4090-a622-36e3b91ca3f8
# ╟─357931b1-289f-4fbf-9541-907018f1939c
# ╠═86954fbe-ca47-4793-b193-058a81c89200
# ╠═96340a4b-0057-4fda-aa1a-c942c5ebd1a3
# ╠═22725aa2-3436-43df-8e75-90fbe6ededa6
# ╠═4bde24eb-3038-4efd-a8f6-b47561ffeaf4
# ╟─8f080973-4d53-4c54-b305-49ef13bcc706
# ╠═ea6abf59-b3d6-4c29-842f-2dc264870f2c
# ╟─c1e53c07-3ee7-4dd0-8bb7-32ac2e0057b8
# ╟─9c29ed64-ce97-40fa-bb8a-300df673ff56
# ╟─d4209b1d-512b-40d3-ac54-84ae727f3e73
# ╠═f3974f95-9811-4dd8-b9b4-f901944cfcdd
# ╠═baf98923-c713-4bed-9b44-f2a229fc5266
# ╠═9fd856d4-ee25-4af8-9e88-b28bab4376af
# ╠═01127355-c5e6-40f5-93fc-e0919eebdee7
# ╟─9ee19b2d-ba2c-4523-9aa7-af0af018b2a5
# ╠═be292e03-5ee9-4e49-b5f1-55d4016e03a5
# ╟─adf999c3-1b94-4692-b2b3-1fefad95bd35
# ╟─2eb2b90f-cc83-4acc-96f4-aec237432d33
# ╠═9ce0b01c-a300-4330-b2e9-e4d39fc418f5
# ╠═b1236a70-acb0-4b59-861a-fdb3c8fc732e
# ╠═62f92fae-f90b-4602-bf66-4071934cfb89
# ╠═56d7a6fe-fb86-4b53-846d-ef85eb9b931e
# ╠═42e93d6f-ea1f-4f66-877e-9f317318aeb8
# ╠═0bc01c19-d4d2-4602-aba9-5bc6b9e93fbc
# ╟─38df4668-dba5-48af-8728-8e60c4ec3681
# ╠═d1e0545d-2bcc-4a43-a01b-d19588c886ed
# ╠═d8f3074a-0efc-45f9-8b1e-14f181bd2843
# ╟─afeeee23-673c-46e9-a7e8-0b5694dcc4a6
# ╠═d49c8a95-8aa0-4bf8-bd31-675bb97f9b5e
