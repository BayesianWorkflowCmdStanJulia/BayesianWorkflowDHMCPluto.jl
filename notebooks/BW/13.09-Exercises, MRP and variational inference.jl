### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ e0252b65-55cd-54c8-a676-b9ab14448c0e
using Pkg

# ╔═╡ 9cdd9092-ea61-5512-a2a8-c9f7f362ca38
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ ea4d3ff3-68c3-524d-8bdb-bac393258fc9
begin
	# Graphics related packages
	using CairoMakie

	# Optimization (L-BFGS)
	using Optim

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 065d6423-f584-540e-beb8-257729953847
md" ## Chapter 13.7 - Approximate algorithms: exercises 13.3 and 13.5 to 13.7."

# ╔═╡ 553ebb71-b5c4-5188-9c75-81ed7e93de68
md" ##### Set page layout for notebook."

# ╔═╡ 0058f2ce-c3bf-5a73-b90f-02d06447f45a
notebook_layout()

# ╔═╡ 367e6336-e663-597f-9609-3bb4a35c5080
md"""
Exercise 13.3 (MRP with 5000 simulated respondents and ways to speed the computation) and exercises 13.5 to 13.7 (what mean-field variational inference gets right and wrong for a multivariate normal target). Exercise 7.3 (MRP with the poststratification table of Lopez-Martin, Phillips, and Gelman) was not done in the chapter 7 notebooks; here the population, the poststratification table and a state-level predictor are simulated.

The CmdStan notebook fits the models with Stan and uses CmdStan's ADVI for exercise 13.7. Here the models are DynamicHMC.jl translations, and ADVI is the small mean-field implementation of notebook 13.02 (the ELBO estimated with a fixed set of draws and maximized with L-BFGS; no ADVI package is part of this project). The Stan programs are shown as Stan code, each followed by its DynamicHMC.jl translation; they run in the comparison section at the end (set `BWP_STAN=true`), where CmdStan's ADVI is shown as well.
"""

# ╔═╡ c3ab3789-d76e-5c8f-8d25-57d71bab7537
# Helper, candidate for the support package (as in notebook 13.02)
begin
	const FD = BayesianWorkflowDHMCPlutoSupport.ForwardDiff

	"""
	    unconstrained_logdensity(model, t)

	The log density of `model` on the unconstrained scale of transformation `t`,
	the log Jacobian included (Stan's `lp__`), as a function of a vector.
	"""
	unconstrained_logdensity(model, t) = x -> begin
		θ, lj = TransformVariables.transform_and_logjac(t, x)
		model(θ) + lj
	end

	# draws (columns of X, unconstrained) as a DataFrame of the parameters, Stan's names
	function draws_df(t, X)
		θs = [TransformVariables.transform(t, x) for x in eachcol(X)]
		names = BayesianWorkflowDHMCPlutoSupport.flat_names(first(θs))
		DataFrame(permutedims(reduce(hcat, BayesianWorkflowDHMCPlutoSupport.flat_values.(θs))), names)
	end

	"""
	    advi(model, t; family = :meanfield, draws = 4000, n_mc = 1000, rng)

	ADVI: the normal approximation (on the unconstrained scale of `t`) that maximizes
	the ELBO, mean-field (`family = :meanfield`, diagonal covariance) or full-rank
	(`:fullrank`). The ELBO is estimated with `n_mc` fixed standard normal draws and
	maximized with L-BFGS. Returns `draws` draws of the parameters, with `log_p__`
	(the log density) and `log_g__` (the approximation's log density), as CmdStan's
	`Variational`, and the approximation itself as metadata `"q"`.
	"""
	function advi(model, t; family = :meanfield, draws = 4000, n_mc = 1000, rng = Random.default_rng())
		lp = unconstrained_logdensity(model, t)
		d = TransformVariables.dimension(t)
		E = randn(rng, d, n_mc)
		lower = [(i, j) for j in 1:d for i in j:d]
		function scale(p)
			family == :meanfield && return Diagonal(exp.(p[d+1:2d]))
			L = zeros(eltype(p), d, d)
			for (k, (i, j)) in enumerate(lower)
				L[i, j] = i == j ? exp(p[d+k]) : p[d+k]
			end
			LowerTriangular(L)
		end
		function negelbo(p)
			μ, L = p[1:d], scale(p)
			v = -(sum(lp(μ .+ L * E[:, s]) for s in 1:n_mc) / n_mc + sum(log, diag(L)))
			isfinite(v) ? v : oftype(v, Inf)
		end
		p0 = zeros(family == :meanfield ? 2d : d + length(lower))
		res = Optim.optimize(negelbo, (G, p) -> FD.gradient!(G, negelbo, p), p0, Optim.LBFGS())
		p̂ = Optim.minimizer(res)
		L = Matrix(scale(p̂))
		q = MvNormal(p̂[1:d], Symmetric(L * L'))
		X = rand(rng, q, draws)
		df = draws_df(t, X)
		df.log_p__ = [lp(x) for x in eachcol(X)]
		df.log_g__ = logpdf(q, X)
		metadata!(df, "q", q)
	end

end;

# ╔═╡ 4e407136-a760-5423-995e-0d8d372f4f1b
# Helper, candidate for the support package (copied from notebook 04)
"""
    divergences(r::DHMCResult)

The number of divergent transitions of all chains.
"""
divergences(r::DHMCResult) = count(ts -> DynamicHMC.is_divergent(ts.termination),
	reduce(vcat, [c.tree_statistics for c in r.chains]))

# ╔═╡ d7b166eb-2de3-5cbc-aa9d-4f3e926146c0
md" ### Exercise 13.3: MRP and faster computation."

# ╔═╡ 66d54750-9304-5e8b-887d-7c5ffe564ec5
md"
A simulated population: 50 states with a state-level predictor ``z_s`` (think: previous vote share), and in each state 4 age groups × 4 ethnic groups × 2 sexes = 32 cells with random population sizes. The outcome probability depends on all of them; the survey oversamples some groups, so the raw state means are biased.
"

# ╔═╡ 67e69fb4-d14e-5587-a4e4-e2bae9afd00e
begin
	rng3 = Xoshiro(1303)
	S, A, E = 50, 4, 4
	z_state = rand(rng3, S) .- 0.5
	a_state_true = 1.5 .* z_state .+ 0.3 .* randn(rng3, S)
	a_age_true = [-0.4, -0.1, 0.1, 0.4]
	a_eth_true = [0.0, -0.8, 0.5, -0.3]
	b_male_true = -0.2
	cells = DataFrame([(state = s, age = a, eth = e, male = m) for s in 1:S for a in 1:A for e in 1:E for m in 0:1])
	eth_share = [0.6, 0.15, 0.15, 0.1]
	cells.N = [round(Int, rand(rng3, Gamma(2, 500)) * eth_share[r.eth] * 4 * (0.5 + rand(rng3))) + 1 for r in eachrow(cells)]
	cells.p_true = logistic.(-0.2 .+ a_state_true[cells.state] .+ a_age_true[cells.age] .+ a_eth_true[cells.eth] .+ b_male_true .* cells.male)
	truth = combine(groupby(cells, :state), [:N, :p_true] => ((n, p) -> sum(n .* p) / sum(n)) => :truth).truth
	# survey: selection probability higher for older people and for ethnic group 1
	sel = cells.N .* [0.5, 0.8, 1.2, 1.6][cells.age] .* [1.5, 0.6, 0.6, 0.6][cells.eth]
	resp = rand(rng3, Distributions.Categorical(sel ./ sum(sel)), 5000)
	survey = cells[resp, [:state, :age, :eth, :male]]
	survey.y = Int.(rand(rng3, 5000) .< cells.p_true[resp])
	nrow(survey)
end

# ╔═╡ 8cdbb0d8-dee1-51ec-96c7-0b26dac0762e
md"""###### The Stan program of the CmdStan notebook (`stan_mrp`):
```stan
data {
  int<lower=0> N;
  int<lower=1> S;
  int<lower=1> A;
  int<lower=1> E;
  array[N] int<lower=1, upper=S> state;
  array[N] int<lower=1, upper=A> age;
  array[N] int<lower=1, upper=E> eth;
  vector[N] male;
  array[N] int<lower=0, upper=1> y;
  vector[S] z;
  int<lower=0, upper=1> fix_sigma;
  vector<lower=0>[3] sigma_fixed;
  // poststratification table
  int<lower=0> P;
  array[P] int<lower=1, upper=S> p_state;
  array[P] int<lower=1, upper=A> p_age;
  array[P] int<lower=1, upper=E> p_eth;
  vector[P] p_male;
  vector[P] p_N;
}
parameters {
  real alpha;
  real b_z;
  real b_male;
  array[fix_sigma ? 0 : 1] vector<lower=0>[3] sigma_par;
  vector[S] eta_state;
  vector[A] eta_age;
  vector[E] eta_eth;
}
transformed parameters {
  vector[3] sigma = fix_sigma ? sigma_fixed : sigma_par[1];
  vector[S] a_state = b_z * z + sigma[1] * eta_state;
  vector[A] a_age = sigma[2] * eta_age;
  vector[E] a_eth = sigma[3] * eta_eth;
}
model {
  alpha ~ normal(0, 2);
  b_z ~ normal(0, 2);
  b_male ~ normal(0, 1);
  if (!fix_sigma) sigma_par[1] ~ normal(0, 1);
  eta_state ~ std_normal();
  eta_age ~ std_normal();
  eta_eth ~ std_normal();
  y ~ bernoulli_logit(alpha + a_state[state] + a_age[age] + a_eth[eth] + b_male * male);
}
generated quantities {
  vector[S] theta_state;
  {
    vector[P] p = inv_logit(alpha + a_state[p_state] + a_age[p_age] + a_eth[p_eth] + b_male * p_male);
    vector[S] num = rep_vector(0, S);
    vector[S] den = rep_vector(0, S);
    for (i in 1:P) {
      num[p_state[i]] += p_N[i] * p[i];
      den[p_state[i]] += p_N[i];
    }
    theta_state = num ./ den;
  }
}
```
###### The DynamicHMC translation, vectorized for ReverseDiff (66 parameters, 63 with the scales fixed). With `fix_sigma` the transformation has no `sigma` and the fixed values are used. The poststratification (`generated quantities`) is `state_draws`, computed from the draws; `sigma` is added to the draws for the fixed scales, as Stan's transformed parameter."""

# ╔═╡ 056de7cd-74ec-5cd3-8d11-26e07869ce94
begin
	struct MRP
		state::Vector{Int}
		age::Vector{Int}
		eth::Vector{Int}
		male::Vector{Float64}
		y::Vector{Int}
		z::Vector{Float64}
		fix_sigma::Bool
		sigma_fixed::Vector{Float64}
	end
	normal_lpdf(y, mu, sigma) = -0.5 * abs2((y - mu) / sigma) - log(sigma) - 0.5 * log(2π)
	function (m::MRP)(θ)
		(; alpha, b_z, b_male, eta_state, eta_age, eta_eth) = θ
		sigma = m.fix_sigma ? m.sigma_fixed : θ.sigma
		a_state = b_z .* m.z .+ sigma[1] .* eta_state
		a_age = sigma[2] .* eta_age
		a_eth = sigma[3] .* eta_eth
		η = alpha .+ a_state[m.state] .+ a_age[m.age] .+ a_eth[m.eth] .+ b_male .* m.male
		lp = normal_lpdf(alpha, 0, 2) + normal_lpdf(b_z, 0, 2) + normal_lpdf(b_male, 0, 1) +
			sum(normal_lpdf.(eta_state, 0, 1)) + sum(normal_lpdf.(eta_age, 0, 1)) + sum(normal_lpdf.(eta_eth, 0, 1)) +
			sum(m.y .* η .- log1pexp.(η))
		m.fix_sigma ? lp : lp + sum(normal_lpdf.(sigma, 0, 1))
	end
	t_mrp(m::MRP) = m.fix_sigma ?
		as((alpha = asℝ, b_z = asℝ, b_male = asℝ, eta_state = as(Vector, S), eta_age = as(Vector, A), eta_eth = as(Vector, E))) :
		as((alpha = asℝ, b_z = asℝ, b_male = asℝ, sigma = as(Vector, asℝ₊, 3),
			eta_state = as(Vector, S), eta_age = as(Vector, A), eta_eth = as(Vector, E)))
end;

# ╔═╡ 586cd772-f49f-5e14-9be2-7ce1380e158c
begin
	mrp_data(rows; fix_sigma = 0, sigma_fixed = [1.0, 1.0, 1.0]) = (N = length(rows), S = S, A = A, E = E,
		state = survey.state[rows], age = survey.age[rows], eth = survey.eth[rows], male = Float64.(survey.male[rows]), y = survey.y[rows],
		z = z_state, fix_sigma = fix_sigma, sigma_fixed = sigma_fixed,
		P = nrow(cells), p_state = cells.state, p_age = cells.age, p_eth = cells.eth, p_male = Float64.(cells.male), p_N = Float64.(cells.N))
	# Stan's generated quantities: the poststratified state estimates, draws × states
	function state_draws(post)
		cols(name, n) = Matrix(post[:, ["$name.$i" for i in 1:n]])
		sig = cols("sigma", 3)
		a_state = post.b_z .* z_state' .+ sig[:, 1] .* cols("eta_state", S)
		a_age = sig[:, 2] .* cols("eta_age", A)
		a_eth = sig[:, 3] .* cols("eta_eth", E)
		p = logistic.(post.alpha .+ a_state[:, cells.state] .+ a_age[:, cells.age] .+ a_eth[:, cells.eth] .+
			post.b_male .* cells.male')
		W = zeros(nrow(cells), S)                 # population of each cell, by state
		for (i, s) in enumerate(cells.state)
			W[i, s] = cells.N[i]
		end
		(p * W) ./ sum(W; dims = 1)
	end
	function fit_mrp(rows; fix_sigma = 0, sigma_fixed = [1.0, 1.0, 1.0], seed = 31, kwargs...)
		d = mrp_data(rows; fix_sigma, sigma_fixed)
		m = MRP(d.state, d.age, d.eth, d.male, d.y, d.z, fix_sigma == 1, d.sigma_fixed)
		r = dhmc_sample(m, t_mrp(m); rng = Xoshiro(seed), ad = :ReverseDiff, kwargs...)
		post = posterior_df(r)
		if fix_sigma == 1
			for i in 1:3
				post[!, "sigma.$i"] = fill(sigma_fixed[i], nrow(post))
			end
		end
		est = state_draws(post)
		for s in 1:S
			post[!, "theta_state.$s"] = est[:, s]
		end
		(; r, post, est, data = d)
	end
	t_brute = @elapsed fit_brute = fit_mrp(1:5000; seed = 31)
	est_brute = fit_brute.est
end;

# ╔═╡ 465960bc-0aa6-5743-9304-2e80b004b8a6
md"
(a) MRP estimates (posterior mean and 90% interval) and raw survey means against the true state values:
"

# ╔═╡ 538b7c03-5197-5ab3-b899-bf5df31c2e47
begin
	mrp_mean = vec(mean(est_brute; dims = 1))
	lo = [quantile(est_brute[:, s], 0.05) for s in 1:S]; hi = [quantile(est_brute[:, s], 0.95) for s in 1:S]
	raw = [mean(survey.y[survey.state .== s]) for s in 1:S]
	n_state = [count(==(s), survey.state) for s in 1:S]
	(rmse_mrp = sqrt(mean((mrp_mean .- truth) .^ 2)), rmse_raw = sqrt(mean((raw .- truth) .^ 2)),
	 coverage_90 = mean(lo .< truth .< hi), seconds = t_brute, divergent = divergences(fit_brute.r))
end

# ╔═╡ d935d9a2-1e12-5054-a528-3f8876c4c56b
let
	f = Figure(; size = (1000, 420))
	ax = Axis(f[1, 1]; xlabel = "true state value", ylabel = "estimate")
	ablines!(ax, 0, 1; color = :grey)
	scatter!(ax, truth, raw; color = (:orange, 0.8), label = "raw survey mean")
	rangebars!(ax, truth, lo, hi; color = (:steelblue, 0.5))
	scatter!(ax, truth, mrp_mean; color = :steelblue, label = "MRP (90% interval)")
	axislegend(ax; position = :lt)
	ax2 = Axis(f[1, 2]; xlabel = "respondents in state", ylabel = "MRP estimate − truth")
	hlines!(ax2, 0; color = :grey)
	rangebars!(ax2, n_state, lo .- truth, hi .- truth; color = (:steelblue, 0.5))
	scatter!(ax2, n_state, mrp_mean .- truth; color = :steelblue)
	f
end

# ╔═╡ 28c595cb-0da6-5741-85e0-d81774045047
md"
(b) Three ways to speed the computation, compared with the brute-force run in time and in distance from the brute-force estimates and from the truth:
* five subsets of 1000 respondents, each fit separately, with the state estimates combined by precision weighting on the logit scale;
* 100 warmup and 100 sampling iterations per chain (DynamicHMC's warmup stages shortened to 20 + 20 + 40 steps of step-size and metric adaptation and 20 final steps of step-size adaptation);
* the group-level scales fixed at their brute-force posterior medians.
"

# ╔═╡ 452d7f61-f7d9-5335-9e9c-361b3e850ec6
speedup_table = begin
	logit(p) = log(p / (1 - p))
	t_sub = @elapsed subs = [fit_mrp(k:5:5000; seed = 31 + k).est for k in 1:5]
	sub_m = [vec(mean(logit.(d); dims = 1)) for d in subs]
	sub_v = [vec(var(logit.(d); dims = 1)) for d in subs]
	prec = sum(1 ./ v for v in sub_v)
	est_sub = logistic.(sum(m ./ v for (m, v) in zip(sub_m, sub_v)) ./ prec)
	short_warmup = default_warmup_stages(; init_steps = 20, middle_steps = 20, doubling_stages = 2, terminating_steps = 20)
	t_short = @elapsed est_short = fit_mrp(1:5000; seed = 32, ndraws = 100, warmup_stages = short_warmup).est
	sig_med = [median(fit_brute.post[:, "sigma.$i"]) for i in 1:3]
	t_fixed = @elapsed fit_fixed = fit_mrp(1:5000; fix_sigma = 1, sigma_fixed = sig_med, seed = 33)
	est_fixed = fit_fixed.est
	cmp(est) = (rmse_vs_truth = sqrt(mean((est .- truth) .^ 2)), max_diff_vs_brute_force = maximum(abs.(est .- mrp_mean)))
	DataFrame([(method = "brute force (default warmup + 1000)", seconds = t_brute, cmp(mrp_mean)...),
		(method = "5 subsets combined", seconds = t_sub, cmp(est_sub)...),
		(method = "100 warmup + 100 draws", seconds = t_short, cmp(vec(mean(est_short; dims = 1)))...),
		(method = "group-level scales fixed", seconds = t_fixed, cmp(vec(mean(est_fixed; dims = 1)))...)])
end

# ╔═╡ 77b67756-3d83-5e8d-9f38-9b5540df9748
md"
The short run (about 8 times faster) and the fixed scales (about 2 times faster) give practically the brute-force answer, and their errors against the truth are the same. The subset approach does worst: each subset has only about 20 respondents per state, so its group-level scales are poorly estimated, and the precision-weighted combination of the five posteriors counts the prior (the state-level regression) five times. Its estimates differ from the brute-force ones by up to 6 percentage points. Its time is for the five fits one after the other; run in parallel, they would take about a fifth of it. (The times are DynamicHMC's, chains one after another, the first fit including the compilation of the model; the comparison section at the end has Stan's.)
"

# ╔═╡ a587ab5e-14f4-5c07-80aa-fdb2b267fb44
md" ### Exercises 13.5 and 13.6: mean-field VI for a multivariate normal."

# ╔═╡ d01f6c6d-6138-55a7-abaa-c79debc8fede
md"
**13.5** (a) By Jensen's inequality, ``-\text{KL}(q||p) = E_q \log(p/q) \le \log E_q(p/q) = \log 1 = 0``, with equality only if ``p/q`` is constant ``q``-almost everywhere, that is ``p = q``.

(b) ``\text{KL}(q||p) = E_q \log q - E_q \log p``. With ``q = \text{MVN}(\nu, \Psi)``, ``E_q \log q = -\frac{d}{2}\log(2\pi e) - \frac{1}{2}\log|\Psi|``, and ``-E_q \log p = \frac{d}{2}\log 2\pi + \frac{1}{2}\log|\Sigma| + \frac{1}{2}\left[(\nu - \mu)^T\Sigma^{-1}(\nu - \mu) + \text{tr}(\Sigma^{-1}\Psi)\right]``. For diagonal ``\Psi``, ``\text{tr}(\Sigma^{-1}\Psi) = \sum_i (\Sigma^{-1})_{ii}\Psi_{ii}``, which gives (13.3) with ``K = \frac{1}{2}(\log|\Sigma| - d)``.

(c) The quadratic term is minimized at ``\nu = \mu``; the derivative with respect to ``\Psi_{ii}`` is ``-\frac{1}{2\Psi_{ii}} + \frac{1}{2}(\Sigma^{-1})_{ii} = 0``, so ``\Psi_{ii} = 1/(\Sigma^{-1})_{ii}``.

(d) The conditional variance of ``z_i`` given the others in a multivariate normal is the inverse of the ``i``-th diagonal element of the precision matrix (by the block inverse, it is the Schur complement ``\Sigma_{ii} - \Sigma_{i,-i}\Sigma_{-i,-i}^{-1}\Sigma_{-i,i}``, and ``(\Sigma^{-1})_{ii}`` is its inverse).

(e) The conditional variance is at most the marginal variance, ``\Psi_{ii} = \text{var}(z_i | z_{-i}) \le \Sigma_{ii}``, with equality only if ``\Sigma_{i,-i} = 0``. A non-diagonal ``\Sigma`` has a nonzero ``\Sigma_{ij}``, ``i \ne j``, so the inequality is strict for both ``i`` and ``j``.

**13.6** (a) ``H(p) = \frac{1}{2}\log\left((2\pi e)^d |\Sigma|\right)``. (The book's formula, ``\log |\Sigma| (2\pi e)^{d/2}``, misses the square root on ``|\Sigma|``.)

(b) At the optimum, ``\nu = \mu`` and ``\sum_i(\Sigma^{-1})_{ii}\Psi_{ii} = d``, so (13.3) with the constant gives ``\text{KL} = \frac{1}{2}(\log|\Sigma| - \log|\Psi|) = H(p) - H(q)``.

(c) Since KL ≥ 0, ``H(q) \le H(p)``: the variational approximation underestimates the entropy, strictly unless ``\Sigma`` is diagonal.

A numerical check with a random 10-dimensional covariance matrix:
"

# ╔═╡ 8e3b0464-ef10-5f6d-8eea-9f9c86b8ea82
begin
	rng5 = Xoshiro(135)
	d5 = 10
	Lr = randn(rng5, d5, d5)
	Σ5 = Lr * Lr' ./ d5 + 0.1I
	Λ5 = inv(Σ5)
	Ψopt = 1 ./ diag(Λ5)
	entropy_mvn(Σ) = 0.5 * (size(Σ, 1) * log(2π * ℯ) + logdet(Σ))
	kl(ψ) = 0.5 * (sum(diag(Λ5) .* ψ) - d5 + logdet(Σ5) - sum(log.(ψ)))
	# KL at the optimum, and after random perturbations of the optimum
	perturbed = minimum(kl(Ψopt .* exp.(0.1 .* randn(rng5, d5))) for _ in 1:1000)
	(kl_at_optimum = kl(Ψopt), H_p_minus_H_q = entropy_mvn(Σ5) - entropy_mvn(Diagonal(Ψopt)), smallest_kl_perturbed = perturbed,
	 all_Psi_below_Sigma = all(Ψopt .< diag(Σ5)))
end

# ╔═╡ 625b173b-13c8-50e6-86bc-c51e856f700b
md" ### Exercise 13.7: ADVI on a 10-dimensional normal."

# ╔═╡ d8a2d1aa-1a48-57c4-9ed8-2de9ecde53fc
md"""###### The Stan program of the CmdStan notebook (`stan_mvn10`):
```stan
data {
  int<lower=1> d;
  vector[d] mu;
  cov_matrix[d] Sigma;
}
parameters {
  vector[d] z;
}
model {
  z ~ multi_normal(mu, Sigma);
}
```
###### The DynamicHMC translation: the multivariate normal log density of `z`."""

# ╔═╡ cd4d4a03-9cdb-50c1-afa8-3866c6a51a6e
begin
	struct MVN
		mu::Vector{Float64}
		Sigma::Matrix{Float64}
	end
	(m::MVN)(θ) = logpdf(MvNormal(m.mu, m.Sigma), θ.z)
	m_mvn10 = MVN(zeros(d5), Σ5)
	t_mvn10 = as((z = as(Vector, d5),))
end;

# ╔═╡ 1db69d03-0df3-58ff-bb38-1ad5d2ea4ccd
begin
	advi_mf = advi(m_mvn10, t_mvn10; family = :meanfield, draws = 20_000, n_mc = 2000, rng = Xoshiro(16))
	Zq = Matrix(advi_mf[:, ["z.$i" for i in 1:d5]])
	var_advi = vec(var(Zq; dims = 1))
	var_advi_q = diag(cov(metadata(advi_mf, "q")))
	DataFrame(coordinate = 1:d5, Sigma_ii = diag(Σ5), conditional_var = Ψopt, advi_var = var_advi_q, advi_mean = vec(mean(Zq; dims = 1)))
end

# ╔═╡ 64dc851a-f184-55d4-9a53-3cf1a41f4282
(entropy_p = entropy_mvn(Σ5), entropy_optimal_q = entropy_mvn(Diagonal(Ψopt)), entropy_advi = entropy_mvn(Diagonal(var_advi_q)))

# ╔═╡ 2bf3304e-e499-5aaf-a06b-556db8fd126c
let
	f = Figure(; size = (700, 380))
	ax = Axis(f[1, 1]; xlabel = "coordinate", ylabel = "variance", xticks = 1:d5)
	scatter!(ax, 1:d5, diag(Σ5); color = :black, markersize = 12, label = "marginal variance Σᵢᵢ")
	scatter!(ax, 1:d5, Ψopt; color = :red, marker = :diamond, markersize = 12, label = "1 / (Σ⁻¹)ᵢᵢ")
	scatter!(ax, 1:d5, var_advi_q; color = :steelblue, marker = :xcross, markersize = 12, label = "ADVI mean-field")
	axislegend(ax; position = :lt)
	f
end

# ╔═╡ 6fae4810-8b0e-5eeb-b16c-932e17e8f03f
md"
The ADVI of this notebook (the ELBO estimated with 2000 fixed draws and maximized with L-BFGS) lands at the theoretical optimum up to the Monte Carlo error of that estimate: its variances are within -3% to +9% of the conditional variances ``1/(\Sigma^{-1})_{ii}``, and far below the marginal variances ``\Sigma_{ii}``, by a factor of 2 to 6. The entropy is underestimated too: 10.0 against the true 12.7 (the optimal ``q`` has 9.8). CmdStan's ADVI, in the comparison section, has variances 3% to 22% above the conditional variances: its stochastic optimization is noisy and stops early.
"

# ╔═╡ d0197616-6b64-5d40-acc3-97f5d34e31e1
md"
###### Not in the CmdStan notebook: the 10-dimensional normal sampled with DynamicHMC, for the comparison with Stan at the end.
"

# ╔═╡ 8cc39040-1365-5638-95a6-1f25cdecd5e8
begin
	r_mvn10 = dhmc_sample(m_mvn10, t_mvn10; rng = Xoshiro(16))
	post_mvn10 = posterior_df(r_mvn10)
	DataFrame(coordinate = 1:d5, Sigma_ii = diag(Σ5), nuts_var = [var(post_mvn10[:, "z.$i"]) for i in 1:d5])
end

# ╔═╡ 30f5e138-10f1-52b1-82c9-dc79d160ca68
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, and the posteriors side by side (`z`: difference of the means in Stan posterior sds). The MRP program is compared for the brute-force fit and for the fit with fixed group-level scales; CmdStan's ADVI for exercise 13.7, as run in the CmdStan notebook, is shown next to the version above. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 9f18f2c7-188e-5a67-a010-1c95bbf8184b
stan_mrp = "
data {
  int<lower=0> N;
  int<lower=1> S;
  int<lower=1> A;
  int<lower=1> E;
  array[N] int<lower=1, upper=S> state;
  array[N] int<lower=1, upper=A> age;
  array[N] int<lower=1, upper=E> eth;
  vector[N] male;
  array[N] int<lower=0, upper=1> y;
  vector[S] z;
  int<lower=0, upper=1> fix_sigma;
  vector<lower=0>[3] sigma_fixed;
  // poststratification table
  int<lower=0> P;
  array[P] int<lower=1, upper=S> p_state;
  array[P] int<lower=1, upper=A> p_age;
  array[P] int<lower=1, upper=E> p_eth;
  vector[P] p_male;
  vector[P] p_N;
}
parameters {
  real alpha;
  real b_z;
  real b_male;
  array[fix_sigma ? 0 : 1] vector<lower=0>[3] sigma_par;
  vector[S] eta_state;
  vector[A] eta_age;
  vector[E] eta_eth;
}
transformed parameters {
  vector[3] sigma = fix_sigma ? sigma_fixed : sigma_par[1];
  vector[S] a_state = b_z * z + sigma[1] * eta_state;
  vector[A] a_age = sigma[2] * eta_age;
  vector[E] a_eth = sigma[3] * eta_eth;
}
model {
  alpha ~ normal(0, 2);
  b_z ~ normal(0, 2);
  b_male ~ normal(0, 1);
  if (!fix_sigma) sigma_par[1] ~ normal(0, 1);
  eta_state ~ std_normal();
  eta_age ~ std_normal();
  eta_eth ~ std_normal();
  y ~ bernoulli_logit(alpha + a_state[state] + a_age[age] + a_eth[eth] + b_male * male);
}
generated quantities {
  vector[S] theta_state;
  {
    vector[P] p = inv_logit(alpha + a_state[p_state] + a_age[p_age] + a_eth[p_eth] + b_male * p_male);
    vector[S] num = rep_vector(0, S);
    vector[S] den = rep_vector(0, S);
    for (i in 1:P) {
      num[p_state[i]] += p_N[i] * p[i];
      den[p_state[i]] += p_N[i];
    }
    theta_state = num ./ den;
  }
}
";

# ╔═╡ cb56ba31-eaed-5f98-b4ce-ca1fbfb5959a
stan_mvn10 = "
data {
  int<lower=1> d;
  vector[d] mu;
  cov_matrix[d] Sigma;
}
parameters {
  vector[d] z;
}
model {
  z ~ multi_normal(mu, Sigma);
}
";

# ╔═╡ 9fa492dc-aaaf-59e6-b8f7-dd3a44b852fe
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ c943fc97-ed60-5f83-997f-5173a0e657c2
if compare_stan
	using CmdStan
end

# ╔═╡ 2d6ab170-925c-5e44-9dc3-c77781c1806a
if compare_stan
	res_mrp = compare_with_stan("mrp", stan_mrp, fit_brute.data, fit_brute.post; seed = 31)
	res_mrp_fixed = compare_with_stan("mrp_fixed_sigma", stan_mrp, fit_fixed.data, fit_fixed.post; seed = 33,
		params = filter(n -> !startswith(n, "sigma"), names(fit_fixed.post)))
	let cmp = vcat(res_mrp.comparison, res_mrp_fixed.comparison)
		sort(cmp, :z; by = abs, rev = true)[1:10, :]
	end
end

# ╔═╡ 7f00f9ca-28b0-5b81-a57f-db873fe10dd1
if compare_stan
	res_mvn10 = compare_with_stan("mvn10", stan_mvn10, (d = d5, mu = zeros(d5), Sigma = Σ5), post_mvn10; seed = 16)
	res_mvn10.comparison
end

# ╔═╡ 36f3888e-e69b-519d-9bd6-90ad8c179a28
advi_cmdstan = if compare_stan
	let
		advi_stan = DataFrame(stan(res_mvn10.model,
			Variational(; algorithm = :meanfield, iter = 50_000, tol_rel_obj = 1e-4, output_samples = 20_000);
			data = (d = d5, mu = zeros(d5), Sigma = Σ5), seed = 16))
		v = vec(var(Matrix(advi_stan[:, ["z.$i" for i in 1:d5]]); dims = 1))
		DataFrame(coordinate = 1:d5, conditional_var = Ψopt, advi_var = var_advi_q, advi_var_cmdstan = v,
			ratio = var_advi_q ./ Ψopt, ratio_cmdstan = v ./ Ψopt)
	end
end

# ╔═╡ 92c501f3-d3a1-5c9c-a473-acd3219296f1
if compare_stan
	stan_comparison = vcat(res_mrp.comparison, res_mrp_fixed.comparison, res_mvn10.comparison; cols = :union)
end

# ╔═╡ 8d20b06f-28fd-5c27-a1ec-7a9bd4432f3f
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ 6368b3a2-43b0-5e43-a6d4-fd17cf5902ed
if compare_stan
	stan_timing = DataFrame([res_mrp.timing, res_mrp_fixed.timing, res_mvn10.timing])
end

# ╔═╡ Cell order:
# ╠═e0252b65-55cd-54c8-a676-b9ab14448c0e
# ╠═9cdd9092-ea61-5512-a2a8-c9f7f362ca38
# ╠═ea4d3ff3-68c3-524d-8bdb-bac393258fc9
# ╟─065d6423-f584-540e-beb8-257729953847
# ╟─553ebb71-b5c4-5188-9c75-81ed7e93de68
# ╠═0058f2ce-c3bf-5a73-b90f-02d06447f45a
# ╟─367e6336-e663-597f-9609-3bb4a35c5080
# ╠═c3ab3789-d76e-5c8f-8d25-57d71bab7537
# ╠═4e407136-a760-5423-995e-0d8d372f4f1b
# ╟─d7b166eb-2de3-5cbc-aa9d-4f3e926146c0
# ╟─66d54750-9304-5e8b-887d-7c5ffe564ec5
# ╠═67e69fb4-d14e-5587-a4e4-e2bae9afd00e
# ╟─8cdbb0d8-dee1-51ec-96c7-0b26dac0762e
# ╠═056de7cd-74ec-5cd3-8d11-26e07869ce94
# ╠═586cd772-f49f-5e14-9be2-7ce1380e158c
# ╟─465960bc-0aa6-5743-9304-2e80b004b8a6
# ╠═538b7c03-5197-5ab3-b899-bf5df31c2e47
# ╠═d935d9a2-1e12-5054-a528-3f8876c4c56b
# ╟─28c595cb-0da6-5741-85e0-d81774045047
# ╠═452d7f61-f7d9-5335-9e9c-361b3e850ec6
# ╟─77b67756-3d83-5e8d-9f38-9b5540df9748
# ╟─a587ab5e-14f4-5c07-80aa-fdb2b267fb44
# ╟─d01f6c6d-6138-55a7-abaa-c79debc8fede
# ╠═8e3b0464-ef10-5f6d-8eea-9f9c86b8ea82
# ╟─625b173b-13c8-50e6-86bc-c51e856f700b
# ╟─d8a2d1aa-1a48-57c4-9ed8-2de9ecde53fc
# ╠═cd4d4a03-9cdb-50c1-afa8-3866c6a51a6e
# ╠═1db69d03-0df3-58ff-bb38-1ad5d2ea4ccd
# ╠═64dc851a-f184-55d4-9a53-3cf1a41f4282
# ╠═2bf3304e-e499-5aaf-a06b-556db8fd126c
# ╟─6fae4810-8b0e-5eeb-b16c-932e17e8f03f
# ╟─d0197616-6b64-5d40-acc3-97f5d34e31e1
# ╠═8cc39040-1365-5638-95a6-1f25cdecd5e8
# ╟─30f5e138-10f1-52b1-82c9-dc79d160ca68
# ╠═9f18f2c7-188e-5a67-a010-1c95bbf8184b
# ╠═cb56ba31-eaed-5f98-b4ce-ca1fbfb5959a
# ╠═9fa492dc-aaaf-59e6-b8f7-dd3a44b852fe
# ╠═c943fc97-ed60-5f83-997f-5173a0e657c2
# ╠═2d6ab170-925c-5e44-9dc3-c77781c1806a
# ╠═7f00f9ca-28b0-5b81-a57f-db873fe10dd1
# ╠═36f3888e-e69b-519d-9bd6-90ad8c179a28
# ╠═92c501f3-d3a1-5c9c-a473-acd3219296f1
# ╟─8d20b06f-28fd-5c27-a1ec-7a9bd4432f3f
# ╠═6368b3a2-43b0-5e43-a6d4-fd17cf5902ed
