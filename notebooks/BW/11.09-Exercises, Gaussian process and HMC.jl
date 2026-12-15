### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 7b926547-f724-4e3f-9445-68eb6348b80a
using Pkg

# ╔═╡ 8a20b848-995f-488a-93a4-4644a0874e6d
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 05971e4f-d2bb-4327-9f93-ed81e86e569b
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ ac46ac9d-a873-416b-b39d-4ad0901af1a7
md" ## Chapter 11.8 - Fitting statistical models: exercises 11.3, 11.4, 11.6 and 11.7."

# ╔═╡ 5d2a23a3-fd49-43ee-b163-1b9f150e75e4
md" ##### Set page layout for notebook."

# ╔═╡ e851460c-121f-4621-b43d-4c26d0a197d4
notebook_layout()

# ╔═╡ f5949889-6988-4857-8be6-6cfbe94b81a6
md"""
Worked versions of exercises 11.3 and 11.4 (a Gaussian process for the share of people knowing someone gay, by age and sex, in the 2004 National Annenberg Election Survey) and 11.6 and 11.7 (a Hamiltonian Monte Carlo sampler written in Julia). The Stan model of the CmdStan notebook is translated to DynamicHMC.jl; the Stan program runs at the end of the notebook, to compare the posteriors.
"""

# ╔═╡ 350ad009-6e5d-49f6-b1d8-83727029c115
md" ### Exercise 11.3: a Gaussian process by age and sex."

# ╔═╡ 9289cbbe-591b-4449-b462-aab2b79a0500
begin
	naes = CSV.read(bw_datadir("naes04", "naes04.csv"), DataFrame; missingstring = "NA")
	know = dropmissing(naes[:, [:age, :gender, :gayKnowSomeone]])
	(respondents = nrow(naes), with_answer = nrow(know), ages = extrema(know.age))
end

# ╔═╡ a404d2ab-92e1-4c18-84e1-7a9b7958a6ce
function aggregate_ages(df, binwidth)
	d = DataFrames.transform(df, :age => (a -> binwidth == 1 ? a : 20 .+ binwidth .* floor.(Int, (a .- 18) ./ binwidth)) => :agebin)
	g = combine(groupby(d, [:agebin, :gender]), :gayKnowSomeone => (k -> count(==("Yes"), k)) => :y, nrow => :n)
	ages = sort(unique(g.agebin))
	n = zeros(Int, length(ages), 2); y = zeros(Int, length(ages), 2)
	for r in eachrow(g)
		j = findfirst(==(r.agebin), ages); s = r.gender == "Female" ? 1 : 2
		n[j, s] = r.n; y[j, s] = r.y
	end
	(ages = ages, n = n, y = y)
end;

# ╔═╡ b5fb751f-afbd-4841-920b-7e3703b8acc7
agg5 = aggregate_ages(know, 5);

# ╔═╡ d38dff52-b393-4bc9-b406-26952a5f79e4
md"
(a) With age bins ``j = 1, \dots, J`` (centered and in decades, ``x_j = (\text{age}_j - 50)/10``) and sex ``s`` (1 = female, 2 = male), ``y_{js}`` of ``n_{js}`` respondents know someone gay:

``y_{js} \sim \text{binomial}(n_{js}, \text{logit}^{-1}(f_{js}))``, ``f_{\cdot s} = \mu_s + g_s``, ``g_s \sim \text{GP}(0, k)``, ``k(x, x') = \alpha^2 \exp(-(x - x')^2/(2\rho^2))``,

``\mu_s \sim \text{normal}(0, 2)``, ``\rho \sim \text{inv-gamma}(5, 5)``, ``\alpha \sim \text{normal}^+(0, 1)``.

With the noncentered parameterization ``g_s = L z_s``, ``L L^T = K``, ``z_s \sim \text{normal}(0, I)``, the unnormalized joint posterior density is

``p(\mu, \rho, \alpha, z | y) \propto \prod_s \text{normal}(\mu_s|0, 2) \, \text{inv-gamma}(\rho|5, 5) \, \text{normal}^+(\alpha|0, 1) \prod_{s} \text{normal}(z_s|0, I) \prod_{j,s} \text{logit}^{-1}(f_{js})^{y_{js}} (1 - \text{logit}^{-1}(f_{js}))^{n_{js} - y_{js}}``.
"

# ╔═╡ 3866f9eb-f94b-4872-9b2b-f444a34dbcef
md"""###### The Stan model of the CmdStan notebook (`stan_gp`):
```stan
data {
  int<lower=1> J;
  array[J] real x;
  array[J, 2] int<lower=0> n;
  array[J, 2] int<lower=0> y;
}
parameters {
  vector[2] mu;
  real<lower=0> rho;
  real<lower=0> alpha;
  matrix[J, 2] z;
}
transformed parameters {
  matrix[J, 2] f;
  {
    matrix[J, J] K = add_diag(gp_exp_quad_cov(x, alpha, rho), 1e-8);
    matrix[J, J] L = cholesky_decompose(K);
    for (s in 1:2) f[:, s] = mu[s] + L * z[:, s];
  }
}
model {
  mu ~ normal(0, 2);
  rho ~ inv_gamma(5, 5);
  alpha ~ normal(0, 1);
  to_vector(z) ~ std_normal();
  for (s in 1:2) y[:, s] ~ binomial_logit(n[:, s], f[:, s]);
}
generated quantities {
  matrix[J, 2] p = inv_logit(f);
}
```
###### The DynamicHMC translation: `matrix[J, 2] z` becomes `as(Array, J, 2)` (draws named `z.j.s`, as in Stan), `gp_exp_quad_cov` is written out, and `binomial_logit` is `binomial_logit_lpmf`. The transformed parameters `f` and the generated quantities `p` are computed from the draws by `gp_gq!`."""

# ╔═╡ 7bd1835d-d455-4cb4-a782-7fd7907d780c
begin
	struct NaesGP
		x::Vector{Float64}       # centered age in decades
		n::Matrix{Int}           # J × 2 (women, men)
		y::Matrix{Int}
	end
	gp_cholesky(x, rho, alpha) =
		cholesky(Symmetric([alpha^2 * exp(-(a - b)^2 / (2rho^2)) for a in x, b in x] + 1e-8I); check = false)
	gp_chol(x, rho, alpha) = gp_cholesky(x, rho, alpha).L
	function (m::NaesGP)(θ)
		(; mu, rho, alpha, z) = θ
		C = gp_cholesky(m.x, rho, alpha)
		# as Stan's cholesky_decompose: reject when K is not positive definite numerically
		issuccess(C) || return -Inf
		F = mu' .+ C.L * z
		sum(logpdf.(Normal(0, 2), mu)) + logpdf(InverseGamma(5, 5), rho) + logpdf(Normal(0, 1), alpha) +
			sum(logpdf.(Normal(), z)) + sum(binomial_logit_lpmf.(m.y, m.n, F))
	end
	gp_transformation(J) = as((mu = as(Vector, 2), rho = asℝ₊, alpha = asℝ₊, z = as(Array, J, 2)))
	gp_model(a) = NaesGP((a.ages .- 50) ./ 10, a.n, a.y)
	# transformed parameters f and generated quantities p, per draw
	function gp_gq!(post, m::NaesGP)
		J = length(m.x)
		F = map(eachrow(post)) do d
			Z = [d["z.$j.$s"] for j in 1:J, s in 1:2]
			[d["mu.1"] d["mu.2"]] .+ gp_chol(m.x, d.rho, d.alpha) * Z
		end
		for s in 1:2, j in 1:J
			post[!, "f.$j.$s"] = [f[j, s] for f in F]
		end
		for s in 1:2, j in 1:J
			post[!, "p.$j.$s"] = logistic.(post[!, "f.$j.$s"])
		end
		post
	end
end;

# ╔═╡ 743b55a8-50da-430b-b852-ada13013e708
md"
The posterior of this model needs long trajectories: DynamicHMC's NUTS uses trees of depth 8 (256 leapfrog steps) for almost every draw. Every leapfrog step needs the gradient, through the Cholesky factor of ``K``. ForwardDiff's dual numbers carry chunks of the partial derivatives through the factorization (for the 164 parameters of the single-year model, 14 passes of an 80 × 80 factorization), and ReverseDiff is no faster. A gradient written by hand is much faster: the gradients with respect to ``\mu`` and ``z`` are those of a linear model, and the derivative of the Cholesky factor ``L`` of ``K`` in the direction ``dK`` is ``L\,\Phi(L^{-1}\,dK\,L^{-T})``, with ``\Phi`` the lower triangle with the diagonal halved. (Stan computes this gradient by reverse-mode automatic differentiation, with its own rule for `cholesky_decompose`.) Both fits below use it; it is checked against ForwardDiff in exercise 11.4.
"

# ╔═╡ b541128e-b981-407e-98be-37e728fc1bdc
# Helper (for this model only): the log density of `NaesGP` on the unconstrained
# scale of `gp_transformation` with a hand-written gradient. `dhmc_sample(m, t; ad = :manual)`
# uses it, through the `ADgradient(::Val{:manual}, …)` method at the end of this cell.
# The work arrays are allocated once (the chains run one after another).
begin
	struct GPGradient{T}
		ℓ::T
		D2::Matrix{Float64}      # squared distances of the ages
		E::Matrix{Float64}
		L::Matrix{Float64}
		P::Matrix{Float64}
		F::Matrix{Float64}
		gF::Matrix{Float64}
		W::Matrix{Float64}
	end
	function GPGradient(ℓ::TransformedLogDensity{<:Any, NaesGP})
		x = ℓ.log_density_function.x
		J = length(x)
		GPGradient(ℓ, [(a - b)^2 for a in x, b in x], zeros(J, J), zeros(J, J), zeros(J, J),
			zeros(J, 2), zeros(J, 2), zeros(J, 2))
	end
	LogDensityProblems.capabilities(::Type{<:GPGradient}) = LogDensityProblems.LogDensityOrder{1}()
	LogDensityProblems.dimension(g::GPGradient) = LogDensityProblems.dimension(g.ℓ)
	LogDensityProblems.logdensity(g::GPGradient, q) = LogDensityProblems.logdensity(g.ℓ, q)
	function LogDensityProblems.logdensity_and_gradient(g::GPGradient, q::AbstractVector)
		m = g.ℓ.log_density_function
		J = length(m.x)
		(; D2, E, P, F, gF, W) = g
		# the layout of gp_transformation(J): mu, log(rho), log(alpha), vec(z)
		mu1, mu2, lr, la = q[1], q[2], q[3], q[4]
		rho, alpha = exp(lr), exp(la)
		Z = reshape(view(q, 5:length(q)), J, 2)
		(isfinite(rho) && isfinite(alpha) && rho > 0 && alpha > 0) || return -Inf, zeros(length(q))
		@. E = exp(-D2 / (2rho^2))
		@. g.L = alpha^2 * E
		for j in 1:J
			g.L[j, j] += 1e-8
		end
		C = cholesky!(Symmetric(g.L, :L); check = false)
		issuccess(C) || return -Inf, zeros(length(q))
		L = LowerTriangular(g.L)
		mul!(F, L, Z)
		F[:, 1] .+= mu1
		F[:, 2] .+= mu2
		lp = logpdf(Normal(0, 2), mu1) + logpdf(Normal(0, 2), mu2) + logpdf(InverseGamma(5, 5), rho) +
			logpdf(Normal(0, 1), alpha) + lr + la
		for k in eachindex(F)
			lp += logpdf(Normal(), Z[k]) + binomial_logit_lpmf(m.y[k], m.n[k], F[k])
			gF[k] = m.y[k] - m.n[k] * logistic(F[k])    # d lp / d F
		end
		# d lp / d L = gF Zᵀ; with dL = L Φ(L⁻¹ dK L⁻ᵀ), d lp = ⟨S, dK⟩ for
		# S = L⁻ᵀ Φ(Lᵀ gF Zᵀ) L⁻¹ (Φ: the lower triangle, diagonal halved)
		mul!(W, L', gF)
		mul!(P, W, transpose(Z))
		for j in 1:J, i in 1:J
			P[i, j] = i > j ? P[i, j] : i == j ? P[i, j] / 2 : 0.0
		end
		ldiv!(L', P)
		rdiv!(P, L)
		# chain rule through rho = exp(lr) and alpha = exp(la), with the log Jacobian
		dlr = -6 + 5 / rho + 1
		dla = -alpha^2 + 1
		for k in eachindex(P)
			dlr += P[k] * alpha^2 * E[k] * D2[k] / rho^2
			dla += P[k] * 2alpha^2 * E[k]
		end
		grad = similar(q, Float64)
		grad[1] = -mu1 / 4 + sum(view(gF, :, 1))
		grad[2] = -mu2 / 4 + sum(view(gF, :, 2))
		grad[3], grad[4] = dlr, dla
		for k in eachindex(W)
			grad[4 + k] = W[k] - Z[k]
		end
		lp, grad
	end
	BayesianWorkflowDHMCPlutoSupport.ADgradient(::Val{:manual}, ℓ::TransformedLogDensity{<:Any, NaesGP}) =
		GPGradient(ℓ)
	# for these small matrices one BLAS thread is fastest (several threads can be
	# many times slower, in particular on a busy machine)
	BLAS.set_num_threads(1)
end;

# ╔═╡ f5a20911-efa0-40a3-97dd-1d8528d0525d
md"
(b) The log of the unnormalized posterior density in Julia, on Stan's unconstrained scale (``\log \rho``, ``\log \alpha``, including the log Jacobian):
"

# ╔═╡ 9740346c-9d30-4bb8-8476-c9f635bb3fad
function log_post(mu, log_rho, log_alpha, Z; x, n, y)
	rho, alpha = exp(log_rho), exp(log_alpha)
	K = [alpha^2 * exp(-(a - b)^2 / (2rho^2)) for a in x, b in x] + 1e-8I
	F = mu' .+ cholesky(Symmetric(K)).L * Z
	lp = sum(logpdf.(Normal(0, 2), mu)) + logpdf(InverseGamma(5, 5), rho) +
		logpdf(truncated(Normal(0, 1); lower = 0), alpha) + sum(logpdf.(Normal(), Z))
	lp += sum(@. y * F - n * log1p(exp(F)))
	lp + log_rho + log_alpha
end;

# ╔═╡ 5bb8d1d7-60a1-45dd-9dad-ae89ad9e259d
md" (c) The fit (36 parameters for the 16 age bins), with the hand-written gradient:"

# ╔═╡ cc54fe4c-5652-4df3-be49-be5fa8b94bbe
# Helper, copied from 05.01-Initial models and assumptions
function post_summary(post::DataFrame, pars)
	cols = filter(n -> any(p -> n == string(p) || startswith(n, string(p) * "."), pars), names(post))
	DataFrame(:name => cols,
		:Mean => [mean(post[!, c]) for c in cols], :StdDev => [std(post[!, c]) for c in cols],
		Symbol("5%") => [quantile(post[!, c], 0.05) for c in cols],
		Symbol("50%") => [quantile(post[!, c], 0.5) for c in cols],
		Symbol("95%") => [quantile(post[!, c], 0.95) for c in cols])
end;

# ╔═╡ 3a3d9e80-1ea0-4f3b-8c31-72a80afd76a2
begin
	gp_data(a) = (J = length(a.ages), x = (a.ages .- 50) ./ 10, n = a.n, y = a.y)
	m_gp5, t_gp5 = gp_model(agg5), gp_transformation(length(agg5.ages))
	r_gp5 = dhmc_sample(m_gp5, t_gp5; ad = :manual, rng = Xoshiro(113))
	post_gp5 = gp_gq!(posterior_df(r_gp5), m_gp5)
	post_summary(post_gp5, [:mu, :rho, :alpha])
end

# ╔═╡ a4c0e7a7-52cc-4d31-8ae5-e2798c3b59d6
md"
A check of `log_post` against the log density DynamicHMC samples (`TransformedLogDensity`, on the same unconstrained scale and including the log Jacobian): the two differ in constants only, so differences between draws must agree.
"

# ╔═╡ dc6dcfe7-f317-47f0-8fff-08465ed35207
let
	ℓ = TransformedLogDensity(t_gp5, m_gp5)
	d = gp_data(agg5)
	Q = r_gp5.chains[1].posterior_matrix[:, 1:20]
	lp_dhmc = [LogDensityProblems.logdensity(ℓ, q) for q in eachcol(Q)]
	lpj = map(eachcol(Q)) do q
		θ = TransformVariables.transform(t_gp5, q)
		log_post(θ.mu, log(θ.rho), log(θ.alpha), θ.z; x = d.x, n = d.n, y = d.y)
	end
	maximum(abs.((lpj .- lpj[1]) .- (lp_dhmc .- lp_dhmc[1])))
end

# ╔═╡ 2f8837e6-a5d5-4bb7-a114-7b1a90b46b3d
md" (d) The estimated share knowing someone gay, with 50% and 90% intervals, and the data:"

# ╔═╡ e28cd152-664c-4b7e-9dce-8c9b0ffd598c
function plot_gp(post, a; title = "")
	J = length(a.ages)
	f = Figure(; size = (900, 400))
	ax = Axis(f[1, 1]; title, xlabel = "Age", ylabel = "Share who know someone gay")
	for (s, label, color) in [(1, "women", :red), (2, "men", :blue)]
		P = [post[:, "p.$j.$s"] for j in 1:J]
		band!(ax, a.ages, quantile.(P, 0.05), quantile.(P, 0.95); color = (color, 0.15))
		band!(ax, a.ages, quantile.(P, 0.25), quantile.(P, 0.75); color = (color, 0.3))
		lines!(ax, a.ages, median.(P); color, label)
		ok = a.n[:, s] .> 0
		scatter!(ax, a.ages[ok], a.y[ok, s] ./ a.n[ok, s]; color, markersize = 5)
	end
	axislegend(ax; position = :rt)
	f
end;

# ╔═╡ 7b3c0ec5-3d97-4906-9b53-16e025bb42f6
plot_gp(post_gp5, agg5; title = "5-year age bins")

# ╔═╡ 531c64e7-016a-466a-94f4-5e822c0711e0
md" ### Exercise 11.4: single-year ages."

# ╔═╡ 9fb953d3-63a3-4e61-8522-b54d4a45ce64
agg1 = aggregate_ages(know, 1); (bins = length(agg1.ages), smallest_n = minimum(sum(agg1.n; dims = 2)))

# ╔═╡ acb91aac-f877-4ab6-b452-f98d964105f0
md"
With about 80 ages the model has 164 parameters, and every gradient needs the 80 × 80 Cholesky factor and its derivatives. The hand-written gradient against ForwardDiff, at a random point (relative to the largest gradient element), and the time per gradient of both:
"

# ╔═╡ 4d54fb7b-2519-480d-8569-de8199f8d33a
begin
	m_gp1, t_gp1 = gp_model(agg1), gp_transformation(length(agg1.ages))
	let
		ℓ = TransformedLogDensity(t_gp1, m_gp1)
		g_manual = BayesianWorkflowDHMCPlutoSupport.ADgradient(:manual, ℓ)
		g_fd = BayesianWorkflowDHMCPlutoSupport.ADgradient(:ForwardDiff, ℓ)
		q = 0.3 .* randn(Xoshiro(1), LogDensityProblems.dimension(ℓ))
		lp1, g1 = LogDensityProblems.logdensity_and_gradient(g_manual, q)
		lp2, g2 = LogDensityProblems.logdensity_and_gradient(g_fd, q)
		LogDensityProblems.logdensity_and_gradient(g_manual, q)
		ms_manual = 1000 * @elapsed LogDensityProblems.logdensity_and_gradient(g_manual, q)
		ms_fd = 1000 * @elapsed LogDensityProblems.logdensity_and_gradient(g_fd, q)
		(parameters = length(q), lp_difference = lp1 - lp2,
		 max_relative_gradient_difference = maximum(abs.(g1 .- g2)) / maximum(abs.(g2)),
		 ms_manual = ms_manual, ms_forwarddiff = ms_fd)
	end
end

# ╔═╡ d84aec42-4d8b-414e-a6b2-6a412ffb501e
md"
With the hand-written gradient MCMC takes a few minutes (with ForwardDiff it would take more than half an hour). The CmdStan notebook compares MCMC with Pathfinder, a fast approximate method of Stan, which has no DynamicHMC counterpart. Here a Laplace approximation takes its place: a normal distribution at the mode of the log density on the unconstrained scale (including the log Jacobian, as Pathfinder and Stan's `laplace` with `jacobian = true` approximate the posterior there), with the covariance from the Hessian, and 4000 draws from it transformed back. Like Pathfinder it is a quick look rather than the final fit:
"

# ╔═╡ 37901711-467e-470a-afec-c3cd11c1bfd6
import Optim

# ╔═╡ ee870b2e-b881-466d-99f4-62752c0dd799
# Helper, candidate for the support package: a Laplace approximation on the
# unconstrained scale of `t` (Stan's `laplace` with `jacobian = true`), using the
# gradient of `ad`; the Hessian by central differences of the gradient.
function dhmc_laplace(model, t; ad = :ForwardDiff, ndraws = 4000, rng = Random.default_rng(), h = 1e-5)
	∇ℓ = BayesianWorkflowDHMCPlutoSupport.ADgradient(ad, TransformedLogDensity(t, model))
	grad(x) = LogDensityProblems.logdensity_and_gradient(∇ℓ, x)[2]
	f(x) = -LogDensityProblems.logdensity(∇ℓ, x)
	g!(G, x) = (G .= .-grad(x))
	res = Optim.optimize(f, g!, zeros(TransformVariables.dimension(t)), Optim.LBFGS(),
		Optim.Options(iterations = 10_000))
	x̂ = Optim.minimizer(res)
	d = length(x̂)
	H = reduce(hcat, [(grad(x̂ .+ h .* (1:d .== i)) .- grad(x̂ .- h .* (1:d .== i))) ./ 2h for i in 1:d])
	Σ = inv(Symmetric(-(H + H') / 2))
	X = rand(rng, MvNormal(x̂, Σ), ndraws)
	θs = [TransformVariables.transform(t, x) for x in eachcol(X)]
	names = BayesianWorkflowDHMCPlutoSupport.flat_names(first(θs))
	vals = reduce(hcat, BayesianWorkflowDHMCPlutoSupport.flat_values.(θs))
	(post = DataFrame(permutedims(vals), names), converged = Optim.converged(res))
end;

# ╔═╡ 3395c290-dfbb-45cb-a21a-2cda322e7173
begin
	t_mcmc = @elapsed r_gp1 = dhmc_sample(m_gp1, t_gp1; ad = :manual, rng = Xoshiro(114))
	t_la = @elapsed la_gp1 = dhmc_laplace(m_gp1, t_gp1; ad = :manual, rng = Xoshiro(114))
	pm = gp_gq!(posterior_df(r_gp1), m_gp1)
	pl = gp_gq!(la_gp1.post, m_gp1)
	(seconds_mcmc = t_mcmc, seconds_laplace = t_la, laplace_converged = la_gp1.converged,
	 rho_mcmc = median(pm.rho), rho_laplace = median(pl.rho),
	 max_abs_diff_median_p = maximum(abs(median(pm[:, c]) - median(pl[:, c])) for c in names(pm, r"^p\.")),
	 rhat_max = maximum(rhat(draws_matrix(r_gp1, v)) for v in ["mu.1", "mu.2", "rho", "alpha"]))
end

# ╔═╡ b771a883-090b-448d-97be-cabc3e1db71b
md"
The Laplace approximation is fast (a few seconds against several minutes), but here it fails badly: at the mode of the joint density of ``z`` and the hyperparameters the Gaussian process follows the noise of the single-year shares, with a length scale ``\rho`` of about 0.12 (decades) against a posterior median of 2.3 from MCMC, and shares that differ by up to 0.45 from the MCMC medians. Pathfinder in the CmdStan notebook also underestimates ``\rho``, but much less (its shares are within 0.07): it builds its normal approximations along the optimization path and picks the best one, instead of using the mode. The mode of a hierarchical posterior is not representative of it; here MCMC is needed.
"

# ╔═╡ 12feda48-824a-480e-98bb-f03fe59a8748
plot_gp(pm, agg1; title = "Single-year ages (MCMC)")

# ╔═╡ 6c46280c-daf5-434c-8c9f-db3600512058
md"
Women and younger people more often know someone gay; the share falls steeply after about age 50.
"

# ╔═╡ 4fcd0799-bcdb-41ed-840e-f28c63130d61
md" ### Exercise 11.6: a Hamiltonian Monte Carlo sampler."

# ╔═╡ 860268bf-a51d-43a1-b97c-53dcd367ea86
function hmc(rng, logp, grad, θ0; ϵ, L, n_iter, jitter = false)
	d = length(θ0)
	θ = copy(θ0)
	draws = zeros(n_iter, d)
	n_grad = 0
	accepted = 0
	for it in 1:n_iter
		p = randn(rng, d)
		Lit = jitter ? rand(rng, 1:L) : L
		θn, pn = copy(θ), p .+ ϵ / 2 .* grad(θ)
		for l in 1:Lit
			θn .+= ϵ .* pn
			g = grad(θn)
			pn .+= (l == Lit ? ϵ / 2 : ϵ) .* g
		end
		n_grad += Lit + 1
		if log(rand(rng)) < logp(θn) - sum(abs2, pn) / 2 - logp(θ) + sum(abs2, p) / 2
			θ = θn
			accepted += 1
		end
		draws[it, :] = θ
	end
	(draws = draws, n_grad = n_grad, accept = accepted / n_iter)
end;

# ╔═╡ 1bad8ec2-beba-40a3-9793-b37f91d8de9d
md" (b) A standard normal target, 4 chains:"

# ╔═╡ c838c742-16e3-4336-b4f7-010edbbe7867
let
	rng = Xoshiro(116)
	r = [hmc(rng, θ -> -θ[1]^2 / 2, θ -> -θ, [4 * rand(rng) - 2]; ϵ = 0.1, L = 20, n_iter = 2000) for _ in 1:4]
	x = reduce(hcat, [c.draws[1001:end, 1] for c in r])
	(mean = mean(x), sd = std(vec(x)), rhat = rhat(x), ess_bulk = ess_bulk(x), acceptance = mean(c.accept for c in r))
end

# ╔═╡ d55b74e9-a96f-46d0-b6ff-939583589eda
md" ### Exercise 11.7: a 5-dimensional normal target."

# ╔═╡ b954554c-7101-467e-b773-c57a8d41ddbf
md"
The covariance matrix as printed is not symmetric; swapping its last two rows makes it symmetric and positive definite, and that is the matrix used here.
"

# ╔═╡ ceb24e65-ed97-4408-a881-eee4493f4bc3
begin
	Σ = [2.82 2.71 0.18 2.42 -1.87;
	     2.71 7.35 -4.02 -1.17 -1.05;
	     0.18 -4.02 8.85 1.64 3.81;
	     2.42 -1.17 1.64 5.94 -3.95;
	     -1.87 -1.05 3.81 -3.95 6.40]
	Σinv = inv(Σ)
	logp5(θ) = -dot(θ, Σinv * θ) / 2
	grad5(θ) = -(Σinv * θ)
	(symmetric = issymmetric(Σ), eigenvalues = eigvals(Σ))
end

# ╔═╡ 3fd54b5d-9d48-4ab3-9e17-776fc2c16309
function run_hmc5(L; jitter = false, seed = 117, ϵ = 0.05)
	rng = Xoshiro(seed)
	chains = [hmc(rng, logp5, grad5, 4 .* rand(rng, 5) .- 2; ϵ, L, n_iter = 1000, jitter) for _ in 1:4]
	draws = [reduce(hcat, [c.draws[501:end, i] for c in chains]) for i in 1:5]
	(draws = draws, n_grad = sum(c.n_grad for c in chains), accept = mean(c.accept for c in chains))
end;

# ╔═╡ 0175d2b3-1bb1-43a6-b181-e5b3d2ba2174
md" (a, b) ``\epsilon = 0.05``, ``L = 10``, 1000 iterations per chain, half discarded as warmup:"

# ╔═╡ a90759c5-2741-450b-8fdd-9f85eac31958
begin
	h10 = run_hmc5(10)
	DataFrame(map(1:5) do i
		x = h10.draws[i]
		v = vec(x)
		(dim = i, true_sd = sqrt(Σ[i, i]), mean = mean(v), median = median(v), sd = std(v),
		 q5 = quantile(v, 0.05), q95 = quantile(v, 0.95), rhat = rhat(x), ess_bulk = ess_bulk(x))
	end)
end

# ╔═╡ 868a7b6a-cb71-47c1-a8ca-5e7dc891c45e
md"
With ``L = 10`` a trajectory has length ``0.5``, far shorter than the scale of the distribution (sd up to 3): the chain moves like a random walk, ``\hat{R}`` is far from 1 and the ESS small.

(c, d) Longer trajectories: ``L = 80``, ``L^*`` with ``L^*\epsilon = 2.25 \max_i \Sigma_{ii}`` as printed (``L^* = 398``), and ``L`` drawn uniformly from ``1, \dots, L^*`` at each iteration:
"

# ╔═╡ b34adc73-8fd5-4cef-8a8b-3d681b72b464
begin
	Lstar = round(Int, 2.25 * maximum(diag(Σ)) / 0.05)
	DataFrame(map([(10, false), (80, false), (Lstar, false), (Lstar, true)]) do (L, jit)
		h = L == 10 && !jit ? h10 : run_hmc5(L; jitter = jit)
		ess = [ess_bulk(x) for x in h.draws]
		(L = L, jitter = jit, max_rhat = maximum(rhat.(h.draws)), min_ess = minimum(ess),
		 min_ess_per_1000_grad = 1000 * minimum(ess) / h.n_grad, acceptance = h.accept)
	end)
end

# ╔═╡ c82f2237-e978-4747-8db6-c672faab9894
md"
Longer trajectories mix far better per iteration. A fixed ``L^*`` can still be inefficient for some dimensions, because a fixed trajectory length can return close to its starting point for some combinations of scales (periodicity); jittering the length removes that and gives the best ESS per gradient here.
"

# ╔═╡ 74db89ec-86d9-481d-9a87-e37088072efc
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl, for both age groupings, and the DynamicHMC posteriors side by side (`z`: difference of the means in Stan posterior sds), for all parameters, the transformed parameters `f` and the generated quantities `p`. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 1e20a630-4e45-46c1-bef4-b28a23a8bef7
stan_gp = "
data {
  int<lower=1> J;
  array[J] real x;
  array[J, 2] int<lower=0> n;
  array[J, 2] int<lower=0> y;
}
parameters {
  vector[2] mu;
  real<lower=0> rho;
  real<lower=0> alpha;
  matrix[J, 2] z;
}
transformed parameters {
  matrix[J, 2] f;
  {
    matrix[J, J] K = add_diag(gp_exp_quad_cov(x, alpha, rho), 1e-8);
    matrix[J, J] L = cholesky_decompose(K);
    for (s in 1:2) f[:, s] = mu[s] + L * z[:, s];
  }
}
model {
  mu ~ normal(0, 2);
  rho ~ inv_gamma(5, 5);
  alpha ~ normal(0, 1);
  to_vector(z) ~ std_normal();
  for (s in 1:2) y[:, s] ~ binomial_logit(n[:, s], f[:, s]);
}
generated quantities {
  matrix[J, 2] p = inv_logit(f);
}
";

# ╔═╡ df3d6176-027b-4a1a-8306-07ad9ff0bdf9
# Set to true to fit the Stan model and compare it with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 7f408e4f-ec89-4b15-a407-a45409d967ee
if compare_stan
	using CmdStan
end

# ╔═╡ ea7718fe-0d0f-4193-8b2b-23d2465060dd
if compare_stan
	res_gp5 = compare_with_stan("naes_gp_5year", stan_gp, gp_data(agg5), post_gp5; seed = 113)
	sort(res_gp5.comparison, :z; by = abs, rev = true)
end

# ╔═╡ 28e9c3ac-0692-4ce9-96dc-409cd1e3486d
if compare_stan
	res_gp1 = compare_with_stan("naes_gp_1year", stan_gp, gp_data(agg1), pm; seed = 114)
	sort(res_gp1.comparison, :z; by = abs, rev = true)
end

# ╔═╡ 031a4e0e-71f9-4a24-a997-7ff92a850436
if compare_stan
	stan_comparison = vcat(res_gp5.comparison, res_gp1.comparison; cols = :union)
end

# ╔═╡ 79102fe5-8d38-469d-9787-217c4d53530b
md"
###### The elapsed times in seconds: `dhmc_s` for the DynamicHMC run (4 chains one after another, the first run of a model includes Julia's compilation), `stan_s` for the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`), and `stan_compile_s` for compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"

# ╔═╡ bed51264-fc25-40d5-92db-d7421b7dcd5a
if compare_stan
	stan_timing = DataFrame([res_gp5.timing, res_gp1.timing])
end

# ╔═╡ Cell order:
# ╠═7b926547-f724-4e3f-9445-68eb6348b80a
# ╠═8a20b848-995f-488a-93a4-4644a0874e6d
# ╠═05971e4f-d2bb-4327-9f93-ed81e86e569b
# ╟─ac46ac9d-a873-416b-b39d-4ad0901af1a7
# ╟─5d2a23a3-fd49-43ee-b163-1b9f150e75e4
# ╠═e851460c-121f-4621-b43d-4c26d0a197d4
# ╟─f5949889-6988-4857-8be6-6cfbe94b81a6
# ╟─350ad009-6e5d-49f6-b1d8-83727029c115
# ╠═9289cbbe-591b-4449-b462-aab2b79a0500
# ╠═a404d2ab-92e1-4c18-84e1-7a9b7958a6ce
# ╠═b5fb751f-afbd-4841-920b-7e3703b8acc7
# ╟─d38dff52-b393-4bc9-b406-26952a5f79e4
# ╟─3866f9eb-f94b-4872-9b2b-f444a34dbcef
# ╠═7bd1835d-d455-4cb4-a782-7fd7907d780c
# ╟─743b55a8-50da-430b-b852-ada13013e708
# ╠═b541128e-b981-407e-98be-37e728fc1bdc
# ╟─f5a20911-efa0-40a3-97dd-1d8528d0525d
# ╠═9740346c-9d30-4bb8-8476-c9f635bb3fad
# ╟─5bb8d1d7-60a1-45dd-9dad-ae89ad9e259d
# ╠═cc54fe4c-5652-4df3-be49-be5fa8b94bbe
# ╠═3a3d9e80-1ea0-4f3b-8c31-72a80afd76a2
# ╟─a4c0e7a7-52cc-4d31-8ae5-e2798c3b59d6
# ╠═dc6dcfe7-f317-47f0-8fff-08465ed35207
# ╟─2f8837e6-a5d5-4bb7-a114-7b1a90b46b3d
# ╠═e28cd152-664c-4b7e-9dce-8c9b0ffd598c
# ╠═7b3c0ec5-3d97-4906-9b53-16e025bb42f6
# ╟─531c64e7-016a-466a-94f4-5e822c0711e0
# ╠═9fb953d3-63a3-4e61-8522-b54d4a45ce64
# ╟─acb91aac-f877-4ab6-b452-f98d964105f0
# ╠═4d54fb7b-2519-480d-8569-de8199f8d33a
# ╟─d84aec42-4d8b-414e-a6b2-6a412ffb501e
# ╠═37901711-467e-470a-afec-c3cd11c1bfd6
# ╠═ee870b2e-b881-466d-99f4-62752c0dd799
# ╠═3395c290-dfbb-45cb-a21a-2cda322e7173
# ╟─b771a883-090b-448d-97be-cabc3e1db71b
# ╠═12feda48-824a-480e-98bb-f03fe59a8748
# ╟─6c46280c-daf5-434c-8c9f-db3600512058
# ╟─4fcd0799-bcdb-41ed-840e-f28c63130d61
# ╠═860268bf-a51d-43a1-b97c-53dcd367ea86
# ╟─1bad8ec2-beba-40a3-9793-b37f91d8de9d
# ╠═c838c742-16e3-4336-b4f7-010edbbe7867
# ╟─d55b74e9-a96f-46d0-b6ff-939583589eda
# ╟─b954554c-7101-467e-b773-c57a8d41ddbf
# ╠═ceb24e65-ed97-4408-a881-eee4493f4bc3
# ╠═3fd54b5d-9d48-4ab3-9e17-776fc2c16309
# ╟─0175d2b3-1bb1-43a6-b181-e5b3d2ba2174
# ╠═a90759c5-2741-450b-8fdd-9f85eac31958
# ╟─868a7b6a-cb71-47c1-a8ca-5e7dc891c45e
# ╠═b34adc73-8fd5-4cef-8a8b-3d681b72b464
# ╟─c82f2237-e978-4747-8db6-c672faab9894
# ╟─74db89ec-86d9-481d-9a87-e37088072efc
# ╠═1e20a630-4e45-46c1-bef4-b28a23a8bef7
# ╠═df3d6176-027b-4a1a-8306-07ad9ff0bdf9
# ╠═7f408e4f-ec89-4b15-a407-a45409d967ee
# ╠═ea7718fe-0d0f-4193-8b2b-23d2465060dd
# ╠═28e9c3ac-0692-4ce9-96dc-409cd1e3486d
# ╠═031a4e0e-71f9-4a24-a997-7ff92a850436
# ╟─79102fe5-8d38-469d-9787-217c4d53530b
# ╠═bed51264-fc25-40d5-92db-d7421b7dcd5a
