### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 1b5d6716-c1ce-4c03-a75e-9a9b4fc6f527
using Pkg

# ╔═╡ 8c69356f-2509-429c-9126-28be5edc1793
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 2768fa01-17cf-454c-9152-c9bae5af6aa2
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 140bd5d1-d3b2-4562-8aa0-eb0a274f3d8d
md" ## Chapter 24.3-24.4 - Leave-one-out cross validation model checking and comparison, roaches: Poisson model with varying intercepts."

# ╔═╡ 862f74b4-44de-4042-b5b1-90f4f733254d
md" ##### Set page layout for notebook."

# ╔═╡ 6d30a493-1205-4673-a07a-586e7ef90857
notebook_layout()

# ╔═╡ 3c48095b-49ba-45fd-8474-7208cd4883df
md"""
Sections 24.3 and 24.4 of the book: overdispersion modeled with a varying intercept for each apartment. PSIS-LOO fails for this flexible model, ``K``-fold cross validation works, and integrating each varying intercept out with one-dimensional quadrature makes PSIS-LOO work again.

The Stan program of the CmdStan notebook is translated to a DynamicHMC.jl model (shown below the Stan code); the Stan program itself runs only in the comparison section at the end of the notebook (`BWP_STAN=true`).
"""

# ╔═╡ 2f7ed2b9-b093-40ea-89c8-a9bff3d68a9e
begin
	roaches = CSV.read(bw_datadir("roaches", "roaches.csv"), DataFrame)
	roaches.sqrt_roach1 = sqrt.(roaches.roach1)
	X_full = hcat(roaches.sqrt_roach1, roaches.treatment, roaches.senior)
	y = roaches.y
	N = length(y)
	(apartments = N, zeros = mean(y .== 0), max = maximum(y))
end

# ╔═╡ 5dab8a89-8436-47c3-8dae-51aa2c125481
md"
### The models

One Stan program for the four models of the chapter, with `brms`-like priors: ``t_3(0, 2.5)`` on the intercept for centered predictors, normal(0, 1) on the coefficients, inverse-gamma(0.4, 0.3) on the negative binomial shape, ``t_3^+(0, 2.5)`` on the scale of the varying intercepts, and normal(0, 1) on the zero-inflation intercept and coefficients. The log of the exposure is an offset (also in the zero-inflation part, as in the book's `brms` formula). The likelihood weights `w` allow leaving observations out for exact LOO and ``K``-fold cross validation. For the varying-intercept model, `log_lik` integrates each intercept out with `integrate_1d` (Section 24.4) and `log_lik_cond` is conditional on it; `y_loorep` draws a new intercept. `ratio` is the expected number of roaches with vs. without treatment, over the 262 apartments.
"

# ╔═╡ e28e2c73-0e33-44b2-9c48-b62bc5761ee8
md"""###### The Stan program of the CmdStan notebook (`stan_roaches`, run in the comparison section at the end):
```stan
functions {
  // normal prior of a varying intercept times its Poisson likelihood, to integrate the intercept out
  real integrand(real z, real notused, array[] real theta, array[] real X_i, array[] int y_i) {
    real p = exp(normal_lpdf(z | 0, theta[1]) + poisson_log_lpmf(y_i[1] | z + theta[2]));
    return (is_inf(p) || is_nan(p)) ? 0 : p;
  }
  // Poisson and negative binomial draws, with the rate capped below the limit of poisson_rng
  int pois_rng(real eta) {
    return poisson_rng(fmin(exp(eta), 1e9));
  }
  int nb_rng(real eta, real shape) {
    return poisson_rng(fmin(gamma_rng(shape, shape / exp(eta)), 1e9));
  }
  real roach_lpmf(int y, int family, real eta, real shape, real eta_zi) {
    if (family == 1 || family == 3) return poisson_log_lpmf(y | eta);
    if (family == 2) return neg_binomial_2_log_lpmf(y | eta, shape);
    if (y == 0)
      return log_sum_exp(log_inv_logit(eta_zi), log1m_inv_logit(eta_zi) + neg_binomial_2_log_lpmf(0 | eta, shape));
    return log1m_inv_logit(eta_zi) + neg_binomial_2_log_lpmf(y | eta, shape);
  }
}
data {
  int<lower=1, upper=4> family;   // 1 Poisson, 2 negative binomial, 3 Poisson with varying intercepts, 4 zero-inflated negative binomial
  int<lower=1> N;
  int<lower=0> K;
  matrix[N, K] X;
  array[N] int<lower=0> y;
  vector[N] offs;                  // log(exposure2)
  vector<lower=0>[N] w;            // likelihood weights, 0 leaves an observation out
  int<lower=0, upper=K> k_treat;   // column of the treatment indicator (0: none)
  real<lower=0> reltol;            // relative tolerance of integrate_1d
}
transformed data {
  int is_nb = family == 2 || family == 4;
  int is_vi = family == 3;
  int is_zi = family == 4;
  row_vector[K] Xmean;
  matrix[N, K] Xc;
  for (k in 1:K) {
    Xmean[k] = mean(X[, k]);
    Xc[, k] = X[, k] - Xmean[k];
  }
}
parameters {
  real Intercept;                        // for centered predictors, as brms
  vector[K] b;
  array[is_nb] real<lower=0> shape;
  array[is_vi] real<lower=0> sd_id;
  vector[is_vi ? N : 0] z_id;
  array[is_zi] real zi_Intercept;
  vector[is_zi ? K : 0] b_zi;
}
transformed parameters {
  vector[N] eta_fixed = Intercept + Xc * b + offs;
  vector[N] eta = is_vi ? eta_fixed + sd_id[1] * z_id : eta_fixed;
  vector[N] eta_zi = is_zi ? zi_Intercept[1] + Xc * b_zi + offs : rep_vector(0, N);
  real shape_ = is_nb ? shape[1] : 1;
  real lprior = student_t_lpdf(Intercept | 3, 0, 2.5) + normal_lpdf(b | 0, 1);
  if (is_nb) lprior += inv_gamma_lpdf(shape[1] | 0.4, 0.3);
  if (is_vi) lprior += student_t_lpdf(sd_id[1] | 3, 0, 2.5);
  if (is_zi) lprior += normal_lpdf(zi_Intercept[1] | 0, 1) + normal_lpdf(b_zi | 0, 1);
}
model {
  target += lprior;
  z_id ~ std_normal();
  for (i in 1:N) target += w[i] * roach_lpmf(y[i] | family, eta[i], shape_, eta_zi[i]);
}
generated quantities {
  real b_Intercept = Intercept - Xmean * b;
  vector[N] log_lik;           // for family 3 with the varying intercept integrated out
  vector[N] log_lik_cond;      // conditional on the varying intercepts
  array[N] int y_rep;
  array[N] int y_loorep;       // family 3: a new varying intercept, for integrated LOO
  real ratio = 0;              // expected roaches with vs without treatment
  for (i in 1:N) {
    log_lik_cond[i] = roach_lpmf(y[i] | family, eta[i], shape_, eta_zi[i]);
    if (is_vi) {
      log_lik[i] = log(integrate_1d(integrand, negative_infinity(), positive_infinity(),
                                    {sd_id[1], eta_fixed[i]}, {0.0}, {y[i]}, reltol));
      y_loorep[i] = pois_rng(normal_rng(0, sd_id[1]) + eta_fixed[i]);
    } else {
      log_lik[i] = log_lik_cond[i];
    }
    if (family == 1 || family == 3) y_rep[i] = pois_rng(eta[i]);
    else if (is_zi && bernoulli_logit_rng(eta_zi[i])) y_rep[i] = 0;
    else y_rep[i] = nb_rng(eta[i], shape_);
    if (!is_vi) y_loorep[i] = y_rep[i];
  }
  if (k_treat > 0) {
    real e0 = 0;
    real e1 = 0;
    for (i in 1:N) {
      real d = -b[k_treat] * X[i, k_treat];
      real p0 = is_zi ? 1 - inv_logit(eta_zi[i] - b_zi[k_treat] * X[i, k_treat]) : 1;
      real p1 = is_zi ? 1 - inv_logit(eta_zi[i] + b_zi[k_treat] * (1 - X[i, k_treat])) : 1;
      e0 += p0 * exp(eta[i] + d);
      e1 += p1 * exp(eta[i] + d + b[k_treat]);
    }
    ratio = e1 / e0;
  }
}
```
###### The DynamicHMC translation (below): the data are the NamedTuple that is passed to Stan (`roach_data`), and `Roach(data)` does the `transformed data` block (centering the predictors). Stan's arrays of length 0 or 1 become vectors of length 1 in the transformation `t_roach(m)`, which includes only the parameters of the family, so the draws are named `shape.1`, `sd_id.1`, `z_id.1`, …, `zi_Intercept.1` and `b_zi.1`, … as in Stan. `poisson_log_lpmf` and `neg_binomial_2_log_lpmf` come with the support package; Stan's `log_inv_logit(x)` is `-log1pexp(-x)` and `log1m_inv_logit(x)` is `-log1pexp(x)`; `student_t(3, 0, 2.5)` is `LocationScale(0, 2.5, TDist(3))` and `inv_gamma(0.4, 0.3)` is `InverseGamma(0.4, 0.3)`. The Poisson, negative binomial and zero-inflated models (4 to 9 parameters) use ForwardDiff and a loop over the apartments; the varying-intercept model (266 parameters) writes its log density with vectors and uses ReverseDiff with a compiled tape (the `if`s depend on the data only). `loglik_terms` is Stan's `log_lik_cond`. The `transformed parameters` and `generated quantities` are computed from the draws by `roach_gq` (in `fit_roach`, below the model); Stan's `integrate_1d` becomes adaptive Gauss-Hermite quadrature (`log_lik_integrated`), as the project has no quadrature package."""

# ╔═╡ ffecc3c0-516c-4acf-9993-9939517f84b3
begin
	struct Roach
		family::Int             # 1 Poisson, 2 negative binomial, 3 Poisson with varying intercepts, 4 zero-inflated NB
		X::Matrix{Float64}
		Xc::Matrix{Float64}     # centered predictors (transformed data)
		Xmean::Vector{Float64}
		y::Vector{Int}
		offs::Vector{Float64}   # log(exposure2)
		w::Vector{Float64}      # likelihood weights, 0 leaves an observation out
		k_treat::Int            # column of the treatment indicator (0: none)
	end
	# the data and transformed data blocks, from the data passed to Stan
	function Roach(d::NamedTuple)
		Xmean = vec(mean(d.X; dims = 1))
		Roach(d.family, d.X, d.X .- Xmean', Xmean, d.y, d.offs, d.w, d.k_treat)
	end
	with_weights(m::Roach, w) = Roach(m.family, m.X, m.Xc, m.Xmean, m.y, m.offs, w, m.k_treat)
	log_inv_logit(x) = -log1pexp(-x)
	log1m_inv_logit(x) = -log1pexp(x)
	function roach_lpmf(y, family, eta, shape, eta_zi)
		(family == 1 || family == 3) && return poisson_log_lpmf(y, eta)
		family == 2 && return neg_binomial_2_log_lpmf(y, eta, shape)
		y == 0 && return logaddexp(log_inv_logit(eta_zi),
			log1m_inv_logit(eta_zi) + neg_binomial_2_log_lpmf(0, eta, shape))
		log1m_inv_logit(eta_zi) + neg_binomial_2_log_lpmf(y, eta, shape)
	end
	# transformed parameters
	eta_fixed(m::Roach, θ) = θ.Intercept .+ m.Xc * θ.b .+ m.offs
	eta_all(m::Roach, θ) = m.family == 3 ? eta_fixed(m, θ) .+ θ.sd_id[1] .* θ.z_id : eta_fixed(m, θ)
	eta_zi(m::Roach, θ) = m.family == 4 ? θ.zi_Intercept[1] .+ m.Xc * θ.b_zi .+ m.offs : zeros(length(m.y))
	shape_(m::Roach, θ) = m.family in (2, 4) ? θ.shape[1] : 1.0
	function lprior(m::Roach, θ)
		lp = logpdf(LocationScale(0, 2.5, TDist(3)), θ.Intercept) + sum(bk -> logpdf(Normal(0, 1), bk), θ.b)
		m.family in (2, 4) && (lp += logpdf(InverseGamma(0.4, 0.3), θ.shape[1]))
		m.family == 3 && (lp += logpdf(LocationScale(0, 2.5, TDist(3)), θ.sd_id[1]))
		m.family == 4 && (lp += logpdf(Normal(0, 1), θ.zi_Intercept[1]) +
			sum(bk -> logpdf(Normal(0, 1), bk), θ.b_zi))
		lp
	end
	# Stan's log_lik_cond (conditional on the varying intercepts)
	function loglik_terms(m::Roach, θ)
		eta, ezi, shape = eta_all(m, θ), eta_zi(m, θ), shape_(m, θ)
		[roach_lpmf(m.y[i], m.family, eta[i], shape, ezi[i]) for i in eachindex(m.y)]
	end
	function (m::Roach)(θ)
		lp = lprior(m, θ)
		if m.family == 3
			# Poisson with varying intercepts, with vectors for ReverseDiff
			# (the constant -loggamma(y + 1) of the Poisson log probability is left out)
			eta = eta_all(m, θ)
			return lp - dot(θ.z_id, θ.z_id) / 2 + dot(m.w .* m.y, eta) - dot(m.w, exp.(eta))
		end
		lp + dot(m.w, loglik_terms(m, θ))
	end
	function t_roach(m::Roach)
		N, K = size(m.X)
		p = (Intercept = asℝ, b = as(Vector, K))
		m.family in (2, 4) && (p = merge(p, (shape = as(Vector, asℝ₊, 1),)))
		m.family == 3 && (p = merge(p, (sd_id = as(Vector, asℝ₊, 1), z_id = as(Vector, N))))
		m.family == 4 && (p = merge(p, (zi_Intercept = as(Vector, 1), b_zi = as(Vector, K))))
		as(p)
	end
end;

# ╔═╡ 53350a1d-91b3-4c85-9be0-a61693327343
# Helper, candidate for the support package: Stan's integrate_1d for this integrand.
# log ∫ normal(z | 0, sd) poisson_log(y | z + eta) dz by adaptive Gauss-Hermite quadrature:
# 30 nodes, centered at the mode of the (concave) log integrand and scaled by its curvature.
begin
	function gauss_hermite(n)
		E = eigen(SymTridiagonal(zeros(n), [sqrt(k / 2) for k in 1:n-1]))   # Golub-Welsch
		E.values, sqrt(π) .* E.vectors[1, :] .^ 2
	end
	gh_nodes = gauss_hermite(30)
	function log_lik_integrated(y, sd, eta; gh = gh_nodes)
		f(z) = -z^2 / (2sd^2) - log(sd) - log(2π) / 2 + poisson_log_lpmf(y, z + eta)
		# Newton steps (halved while they do not increase f) to the mode
		z = y > 0 ? clamp(log(y) - eta, -10sd, 10sd) : 0.0
		for _ in 1:100
			step = (-z / sd^2 + y - exp(z + eta)) / (-1 / sd^2 - exp(z + eta))
			while f(z - step) < f(z) - 1e-12 && abs(step) > 1e-12
				step /= 2
			end
			z -= step
			abs(step) < 1e-10 && break
		end
		s = sqrt(2) / sqrt(1 / sd^2 + exp(z + eta))
		# log of the sum of exp(log(w_k) + x_k^2 + f(z + s x_k)), accumulated without allocating
		mx, acc = -Inf, 0.0
		for (x, w) in zip(gh...)
			v = log(w) + x^2 + f(z + s * x)
			v > mx ? (acc = acc * exp(mx - v) + 1; mx = v) : (acc += exp(v - mx))
		end
		mx + log(acc) + log(s)
	end
end;

# ╔═╡ 05e051d1-bdcc-48d6-959f-301631bff5d7
# Helper, candidate for the support package
"""
    post_means(post, t)

The posterior means of the columns of `post` as a NamedTuple of the shape of
transformation `t` (scalars and vectors only), e.g. as `init` for `dhmc_sample`.
"""
function post_means(post::DataFrame, t)
	template = TransformVariables.transform(t, zeros(TransformVariables.dimension(t)))
	vals = map(keys(template), values(template)) do k, v
		v isa Real ? mean(post[!, string(k)]) : [mean(post[!, "$k.$i"]) for i in eachindex(v)]
	end
	NamedTuple{keys(template)}(vals)
end;

# ╔═╡ 55e054c7-aaa9-41a8-ac96-349168345817
begin
	# the data passed to Stan; `Roach(data)` is the DynamicHMC model
	roach_data(family; X = X_full, k_treat = 2) = (family = family, N = N, K = size(X, 2), X = X, y = y,
		offs = log.(roaches.exposure2), w = ones(N), k_treat = k_treat, reltol = 1e-6)
	lme(x) = maximum(x) + log(mean(exp.(x .- maximum(x))))
	# Stan's pois_rng and nb_rng: the rate capped below the limit of poisson_rng
	pois_rng(rng, eta) = rand(rng, Poisson(min(exp(eta), 1e9)))
	nb_rng(rng, eta, shape) = rand(rng, Poisson(min(rand(rng, Gamma(shape, exp(eta) / shape)), 1e9)))
	# Stan's generated quantities for one draw θ
	function roach_gq(m::Roach, θ, rng)
		eta, ezi, shape = eta_all(m, θ), eta_zi(m, θ), shape_(m, θ)
		log_lik_cond = loglik_terms(m, θ)
		log_lik = m.family == 3 ?
			[log_lik_integrated(m.y[i], θ.sd_id[1], ef) for (i, ef) in enumerate(eta_fixed(m, θ))] : log_lik_cond
		y_rep = map(eachindex(m.y)) do i
			m.family in (1, 3) && return pois_rng(rng, eta[i])
			m.family == 4 && rand(rng) < logistic(ezi[i]) && return 0
			nb_rng(rng, eta[i], shape)
		end
		y_loorep = m.family == 3 ?
			[pois_rng(rng, rand(rng, Normal(0, θ.sd_id[1])) + ef) for ef in eta_fixed(m, θ)] : y_rep
		ratio = 0.0
		if m.k_treat > 0
			k, e0, e1 = m.k_treat, 0.0, 0.0
			for i in eachindex(m.y)
				x = m.X[i, k]
				d = -θ.b[k] * x
				p0 = m.family == 4 ? 1 - logistic(ezi[i] - θ.b_zi[k] * x) : 1.0
				p1 = m.family == 4 ? 1 - logistic(ezi[i] + θ.b_zi[k] * (1 - x)) : 1.0
				e0 += p0 * exp(eta[i] + d)
				e1 += p1 * exp(eta[i] + d + θ.b[k])
			end
			ratio = e1 / e0
		end
		(b_Intercept = θ.Intercept - dot(m.Xmean, θ.b), lprior = lprior(m, θ), ratio = ratio,
		 log_lik = log_lik, log_lik_cond = log_lik_cond, y_rep = y_rep, y_loorep = y_loorep)
	end
	# fit a model and compute its generated quantities: the draws (with b_Intercept, lprior and
	# ratio added), the draws × observations matrices and the PSIS-LOO values of log_lik
	function fit_roach(data; seed = 1, kwargs...)
		m = Roach(data)
		ad = m.family == 3 ? :ReverseDiff : :ForwardDiff
		r = dhmc_sample(m, t_roach(m); rng = Xoshiro(seed), ad, kwargs...)
		post = posterior_df(r)
		rng = Xoshiro(seed + 1000)
		gq = [roach_gq(m, TransformVariables.transform(r.transformation, q), rng)
			for ch in r.chains for q in eachcol(ch.posterior_matrix)]
		for v in (:b_Intercept, :lprior, :ratio)
			post[!, v] = getfield.(gq, v)
		end
		mat(v) = permutedims(reduce(hcat, getfield.(gq, v)))
		log_lik = mat(:log_lik)
		_, loos, ks = psisloo(log_lik)
		(m = m, r = r, post = post, log_lik = log_lik, log_lik_cond = mat(:log_lik_cond),
		 y_rep = mat(:y_rep), y_loorep = mat(:y_loorep), loos = loos, ks = ks)
	end
	# exact refits (as reloo in brms) for the observations with Pareto k above 0.7; every chain
	# starts at the posterior means of the fit to all data
	function reloo(fit; threshold = 0.7, seed = 1, kwargs...)
		bad = findall(>(threshold), fit.ks)
		loos = copy(fit.loos)
		t = t_roach(fit.m)
		init = post_means(fit.post, t)
		for i in bad
			w = ones(N); w[i] = 0
			mi = with_weights(fit.m, w)
			r = dhmc_sample(mi, t; rng = Xoshiro(seed), init, kwargs...)
			loos[i] = lme(pointwise_loglik(θ -> [loglik_terms(mi, θ)[i]], r)[:, 1])
		end
		(loos = loos, refits = length(bad))
	end
	# K-fold cross validation with random folds (the same folds as the CmdStan notebook)
	function kfold(data; K = 10, seed = 1, kwargs...)
		fold = shuffle(Xoshiro(seed), repeat(1:K; outer = cld(N, K))[1:N])
		elpds = zeros(N)
		for k in 1:K
			fit = fit_roach(merge(data, (w = Float64.(fold .!= k),)); seed, kwargs...)
			out = findall(==(k), fold)
			elpds[out] = [lme(c) for c in eachcol(fit.log_lik[:, out])]
		end
		(elpds = elpds,)
	end
end;

# ╔═╡ cdb9557b-b291-425c-b459-24c093cc6d99
begin
	# randomized PIT values of discrete observations, with weights (one column per observation)
	function pit_discrete(yrep, y, W; rng = Xoshiro(1))
		[sum(W[:, i] .* (yrep[:, i] .< y[i])) + rand(rng) * sum(W[:, i] .* (yrep[:, i] .== y[i])) for i in eachindex(y)]
	end
	function pit_ecdf!(ax, pit)
		z, lo, hi = pit_ecdf_band(length(pit))
		band!(ax, z, lo .- z, hi .- z; color = (:steelblue, 0.25))
		lines!(ax, z, [count(<=(zi), pit) / length(pit) for zi in z] .- z; color = :black)
		ax
	end
	uniform_weights(n_draws) = fill(1 / n_draws, n_draws, N)
	# kernel density estimates of the data and 20 replicated datasets, square root scale on x
	function dens_overlay!(ax, yrep, y)
		for s in round.(Int, range(1, size(yrep, 1); length = 20))
			d = kde(Float64.(yrep[s, :]); boundary = (0, 450))
			lines!(ax, d.x, d.density; color = (:lightblue, 0.6))
		end
		d = kde(Float64.(y); boundary = (0, 450))
		lines!(ax, d.x, d.density; color = :darkblue, linewidth = 2)
		xlims!(ax, 0, 400)
		ax
	end
	# discrete rootogram: frequencies of each count in the replicates (mean and 95% interval) and in the data
	function rootogram!(ax, yrep, y; maxy = 400)
		vals = 0:maxy
		F = zeros(size(yrep, 1), length(vals))
		for s in axes(yrep, 1), v in yrep[s, :]
			v <= maxy && (F[s, v + 1] += 1)
		end
		obs = [count(==(v), y) for v in vals]
		lo = [quantile(c, 0.025) for c in eachcol(F)]
		hi = [quantile(c, 0.975) for c in eachcol(F)]
		inside = lo .<= obs .<= hi
		rangebars!(ax, vals, lo, hi; color = (:steelblue, 0.5))
		scatter!(ax, vals, vec(mean(F; dims = 1)); color = :steelblue, markersize = 4)
		keep = obs .> 0
		scatter!(ax, vals[keep], obs[keep]; color = ifelse.(inside[keep], :black, :red), markersize = 6)
		ax
	end
	# observations and 50% and 90% posterior predictive intervals, square root scale
	function intervals!(ax, yrep, y)
		q(p) = [quantile(c, p) for c in eachcol(yrep)]
		rangebars!(ax, 1:N, q(0.05), q(0.95); color = (:lightblue, 0.7))
		rangebars!(ax, 1:N, q(0.25), q(0.75); color = :steelblue, linewidth = 2)
		scatter!(ax, 1:N, y; color = :black, markersize = 4)
		ax
	end
	# densities of the coefficients
	function coef_densities!(ax, post, vars)
		for (k, v) in enumerate(vars)
			d = kde(post[:, v])
			band!(ax, d.x, fill(k, length(d.x)), k .+ 0.8 .* d.density ./ maximum(d.density); color = (:steelblue, 0.6))
		end
		vlines!(ax, 0; color = :grey)
		ax.yticks = (1:length(vars), vars)
		ax
	end
	# LOO probability of a nonzero count, from (replicated) draws and PSIS weights
	loo_nonzero(yrep, W) = vec(sum(W .* (yrep .> 0); dims = 1))
end;

# ╔═╡ 492f9728-a2d3-409b-8e29-ee2dac265c5a
begin
	# isotonic regression by pool-adjacent-violators, for y sorted by the predictions
	function pav(y)
		v, wt = Float64[], Int[]
		for yi in y
			push!(v, yi); push!(wt, 1)
			while length(v) > 1 && v[end - 1] > v[end]
				w = wt[end - 1] + wt[end]
				v[end - 1] = (v[end - 1] * wt[end - 1] + v[end] * wt[end]) / w
				wt[end - 1] = w
				pop!(v); pop!(wt)
			end
		end
		reduce(vcat, fill.(v, wt))
	end
	# CORP reliability diagram (Dimitriadis, Gneiting and Jordan 2021): the PAV-recalibrated
	# probabilities (red) and a 90% consistency band from resampling under calibration (blue)
	function reliability_diagram!(ax, p, y; nsim = 1000, rng = Xoshiro(1))
		o = sortperm(p)
		ps, ys = p[o], y[o]
		cal = pav(ys)
		sims = reduce(hcat, [pav(rand(rng, length(ps)) .< ps) for _ in 1:nsim])
		band!(ax, ps, [quantile(r, 0.05) for r in eachrow(sims)], [quantile(r, 0.95) for r in eachrow(sims)]; color = (:steelblue, 0.4))
		lines!(ax, [0, 1], [0, 1]; color = :grey)
		stairs!(ax, ps, cal; color = :red, step = :post)
		hist!(ax, ps; bins = 0:0.02:1, normalization = :probability, scale_to = 0.15, offset = -0.2, color = :grey)
		limits!(ax, -0.02, 1.02, -0.22, 1.02)
		ax
	end
end;

# ╔═╡ 8a848ae3-7562-4742-b0df-9ceb0f565666
md"""###### The varying-intercept model has 266 parameters. With DynamicHMC's default diagonal metric (mass matrix) its bulk ESS for the coefficients and `sd_id` was only about 200 to 400 for 4 × 1000 draws, so it is sampled with a dense metric (`M = Symmetric` in the warmup stages): 4 × 1000 draws with a bulk ESS above 1000 for every parameter. The CmdStan notebook (as the book) takes 4 × 4000 draws thinned by 4 instead."""

# ╔═╡ 549555ab-41c7-419c-baf4-682c9cc44f5a
begin
	ws_vi = default_warmup_stages(; M = Symmetric)
	fit_pvi = fit_roach(roach_data(3); warmup_stages = ws_vi)
	fit_nb = fit_roach(roach_data(2))
	elpd_cond, loos_cond, ks_cond = psisloo(fit_pvi.log_lik_cond)
	(elpd_loo = elpd_cond, p_loo = sum(lme.(eachcol(fit_pvi.log_lik_cond))) - elpd_cond,
	 k_good = count(<=(0.7), ks_cond), k_bad = count(x -> 0.7 < x <= 1, ks_cond), k_very_bad = count(>(1), ks_cond))
end

# ╔═╡ f1a4c30f-5227-4730-9034-b271cfc2843f
let s = dhmc_summary(fit_pvi.r)
	(min_ess = minimum(s.ess), max_rhat = maximum(s.rhat), tree = tree_summary(fit_pvi.r))
end

# ╔═╡ 25455ac6-f952-4cb2-9091-3b90cb3b21b3
md"
The book: ``-625.3`` (se 23.9), ``p_\text{loo} = 161.2``, and 68 good, 175 bad and 19 very bad ``\hat k`` values. Here ``-632.6`` (24.3), ``p_\text{loo} = 168.1``, and 61 good, 157 bad and 44 very bad (the CmdStan notebook: 198 high ``\hat k``). Removing one observation changes the posterior of its own intercept so much that importance sampling fails. With 194 high ``\hat k`` values exact refits are not an option (the book's moment matching reduces them to 46).

### ``K``-fold cross validation

10 refits, each leaving out 10% of the apartments. For a left-out apartment the predictive density integrates over a new intercept from its prior (`log_lik`).
"

# ╔═╡ 834a050f-7f84-4c36-8b94-7f3ebdee1b72
begin
	t_kfold = @elapsed begin
		kcv_pvi = kfold(roach_data(3); warmup_stages = ws_vi).elpds
		kcv_nb = kfold(roach_data(2)).elpds
	end
	(seconds = round(t_kfold), elpd_kfold_nb = sum(kcv_nb), elpd_kfold_pvi = sum(kcv_pvi),
	 psis_loo_nb_vs_kfold_pvi = loo_compare(["Negative binomial" => fit_nb.loos, "Poisson varying intercepts" => kcv_pvi]),
	 kfold_both = loo_compare(["Negative binomial" => kcv_nb, "Poisson varying intercepts" => kcv_pvi]))
end

# ╔═╡ 20e06995-cc3e-419b-9c11-34fd07e51f92
md"
The book: ``-0.7`` (7.3) and ``-0.6`` (7.1) for the negative binomial model, and ``\text{elpd\_kfold} = -881.9`` for it. Here ``-4.6`` (7.7) and ``-1.6`` (7.1), and ``\text{elpd\_kfold} = -878.7`` (37.9) for the negative binomial model (the CmdStan notebook: ``-4.8`` (7.7) and ``-1.7`` (7.1)). The Gauss-Hermite quadrature that replaces `integrate_1d` gives a finite value for every draw (in the CmdStan notebook `integrate_1d` failed for a single draw in a few folds). The refits of the varying-intercept model use the dense metric and 4 × 1000 draws, as the fit to all data. The predictive density of a left-out apartment integrates over its new intercept exactly, where `brms` `kfold` draws one new intercept per posterior draw; either way, there is little difference between the two models. Ignoring the high ``\hat k`` warnings would have been badly misleading:
"

# ╔═╡ f048e571-2384-426e-b7f2-96f3e478a110
loo_compare(["fit_pvi (failing PSIS-LOO)" => loos_cond, "fit_nb" => fit_nb.loos])

# ╔═╡ 9ac04882-413d-49f5-96b9-9ea295ed4069
md"
The book: ``-275.0`` (18.5) for the negative binomial model, and ``-310.6`` with WAIC; here ``-249.1`` (17.3), and ``-308.3`` with WAIC (not shown).

#### Figures 24.12-24.15: discrete rootogram, PIT-ECDF, predictive intervals and (failing) LOO-PIT-ECDF of the varying-intercept model.
"

# ╔═╡ 7ee13b38-c201-435c-9b5e-ae04c8ad2412
let f = Figure(; size = (1100, 800))
	yrep = fit_pvi.y_rep
	rootogram!(Axis(f[1, 1]; xscale = sqrt, xticks = [0, 10, 50, 100, 200, 400], xlabel = "y", ylabel = "Count", title = "Discrete rootogram"), yrep, y)
	pit_ecdf!(Axis(f[1, 2]; title = "PIT", xlabel = "PIT", ylabel = "ECDF difference"), pit_discrete(yrep, y, uniform_weights(size(yrep, 1))))
	intervals!(Axis(f[2, 1]; yscale = sqrt, xlabel = "Data point (index)", title = "Observations and predictive intervals"), yrep, y)
	pit_ecdf!(Axis(f[2, 2]; title = "LOO-PIT (PSIS failing)", xlabel = "LOO-PIT", ylabel = "ECDF difference"),
		pit_discrete(yrep, y, psis_weights(fit_pvi.log_lik_cond)[1]))
	f
end

# ╔═╡ f30063bb-8ac5-43e5-aa34-0bfeecf4d2ef
md"
The rootogram looks good, but with one parameter per observation the model can represent the observed data; the PIT values pile up near 0.5 (many observations in the middle of their intervals). Posterior predictive checks are likely to fail for flexible models with a large ``p_\text{loo}``, and the LOO-PIT is misleading here because PSIS-LOO fails.

### Integrated LOO

`log_lik` integrates each varying intercept out with `integrate_1d`, and `y_loorep` draws the left-out apartment's intercept from its prior, so the importance ratios no longer depend on the observation's own intercept.
"

# ╔═╡ 443ab100-895e-4e23-b0ad-9d86ab122934
begin
	elpd_int, loos_int, ks_int = psisloo(fit_pvi.log_lik)
	(elpd_loo = elpd_int, p_loo = sum(lme.(eachcol(fit_pvi.log_lik))) - elpd_int, max_k = maximum(ks_int),
	 comparison = loo_compare(["Poisson varying intercepts w. int-LOO" => loos_int, "Negative binomial" => fit_nb.loos]))
end

# ╔═╡ c9f9942d-b4a3-48a2-95f1-29fca48f5b9e
md"
The book: ``-878.4`` (se 38.2), ``p_\text{loo} = 4.7``, all ``\hat k`` good, and the negative binomial model ``-3.7`` (7.6). Here ``-878.5`` (38.2), ``p_\text{loo} = 4.8``, largest ``\hat k`` 0.26, and ``-3.2`` (7.6): close to ``K``-fold cross validation, and only a slight improvement over the negative binomial model.

#### Figures 24.16 and 24.17: LOO-PIT-ECDF and PAV-adjusted reliability diagram (probability of a nonzero count) with integrated LOO.
"

# ╔═╡ 5ecbfc8a-24ea-4427-be13-50b0868677b1
let f = Figure(; size = (1000, 450))
	W = psis_weights(fit_pvi.log_lik)[1]
	yloo = fit_pvi.y_loorep
	pit_ecdf!(Axis(f[1, 1]; title = "LOO-PIT, integrated LOO", xlabel = "LOO-PIT", ylabel = "ECDF difference"), pit_discrete(yloo, y, W))
	reliability_diagram!(Axis(f[1, 2]; xlabel = "Predicted probability of non-zero", ylabel = "Conditional event probabilities", aspect = 1),
		loo_nonzero(yloo, W), y .> 0)
	f
end

# ╔═╡ 7a7eea9a-eb06-46a5-ba58-d74d8e813d04
md"
The LOO-PIT looks good now, and the calibration of the nonzero probabilities is better than for the negative binomial model.
"

# ╔═╡ 84bf9285-bac7-4676-9b8f-89ec3c754ddc
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl for the varying-intercept model (4 × 4000 draws thinned by 4, as in the CmdStan notebook) and the negative binomial model, and the posteriors (parameters, `b_Intercept`, `lprior` and `ratio`) side by side. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 686b5961-a675-4c72-bcff-d73f92ffd15b
stan_roaches = "
functions {
  // normal prior of a varying intercept times its Poisson likelihood, to integrate the intercept out
  real integrand(real z, real notused, array[] real theta, array[] real X_i, array[] int y_i) {
    real p = exp(normal_lpdf(z | 0, theta[1]) + poisson_log_lpmf(y_i[1] | z + theta[2]));
    return (is_inf(p) || is_nan(p)) ? 0 : p;
  }
  // Poisson and negative binomial draws, with the rate capped below the limit of poisson_rng
  int pois_rng(real eta) {
    return poisson_rng(fmin(exp(eta), 1e9));
  }
  int nb_rng(real eta, real shape) {
    return poisson_rng(fmin(gamma_rng(shape, shape / exp(eta)), 1e9));
  }
  real roach_lpmf(int y, int family, real eta, real shape, real eta_zi) {
    if (family == 1 || family == 3) return poisson_log_lpmf(y | eta);
    if (family == 2) return neg_binomial_2_log_lpmf(y | eta, shape);
    if (y == 0)
      return log_sum_exp(log_inv_logit(eta_zi), log1m_inv_logit(eta_zi) + neg_binomial_2_log_lpmf(0 | eta, shape));
    return log1m_inv_logit(eta_zi) + neg_binomial_2_log_lpmf(y | eta, shape);
  }
}
data {
  int<lower=1, upper=4> family;   // 1 Poisson, 2 negative binomial, 3 Poisson with varying intercepts, 4 zero-inflated negative binomial
  int<lower=1> N;
  int<lower=0> K;
  matrix[N, K] X;
  array[N] int<lower=0> y;
  vector[N] offs;                  // log(exposure2)
  vector<lower=0>[N] w;            // likelihood weights, 0 leaves an observation out
  int<lower=0, upper=K> k_treat;   // column of the treatment indicator (0: none)
  real<lower=0> reltol;            // relative tolerance of integrate_1d
}
transformed data {
  int is_nb = family == 2 || family == 4;
  int is_vi = family == 3;
  int is_zi = family == 4;
  row_vector[K] Xmean;
  matrix[N, K] Xc;
  for (k in 1:K) {
    Xmean[k] = mean(X[, k]);
    Xc[, k] = X[, k] - Xmean[k];
  }
}
parameters {
  real Intercept;                        // for centered predictors, as brms
  vector[K] b;
  array[is_nb] real<lower=0> shape;
  array[is_vi] real<lower=0> sd_id;
  vector[is_vi ? N : 0] z_id;
  array[is_zi] real zi_Intercept;
  vector[is_zi ? K : 0] b_zi;
}
transformed parameters {
  vector[N] eta_fixed = Intercept + Xc * b + offs;
  vector[N] eta = is_vi ? eta_fixed + sd_id[1] * z_id : eta_fixed;
  vector[N] eta_zi = is_zi ? zi_Intercept[1] + Xc * b_zi + offs : rep_vector(0, N);
  real shape_ = is_nb ? shape[1] : 1;
  real lprior = student_t_lpdf(Intercept | 3, 0, 2.5) + normal_lpdf(b | 0, 1);
  if (is_nb) lprior += inv_gamma_lpdf(shape[1] | 0.4, 0.3);
  if (is_vi) lprior += student_t_lpdf(sd_id[1] | 3, 0, 2.5);
  if (is_zi) lprior += normal_lpdf(zi_Intercept[1] | 0, 1) + normal_lpdf(b_zi | 0, 1);
}
model {
  target += lprior;
  z_id ~ std_normal();
  for (i in 1:N) target += w[i] * roach_lpmf(y[i] | family, eta[i], shape_, eta_zi[i]);
}
generated quantities {
  real b_Intercept = Intercept - Xmean * b;
  vector[N] log_lik;           // for family 3 with the varying intercept integrated out
  vector[N] log_lik_cond;      // conditional on the varying intercepts
  array[N] int y_rep;
  array[N] int y_loorep;       // family 3: a new varying intercept, for integrated LOO
  real ratio = 0;              // expected roaches with vs without treatment
  for (i in 1:N) {
    log_lik_cond[i] = roach_lpmf(y[i] | family, eta[i], shape_, eta_zi[i]);
    if (is_vi) {
      log_lik[i] = log(integrate_1d(integrand, negative_infinity(), positive_infinity(),
                                    {sd_id[1], eta_fixed[i]}, {0.0}, {y[i]}, reltol));
      y_loorep[i] = pois_rng(normal_rng(0, sd_id[1]) + eta_fixed[i]);
    } else {
      log_lik[i] = log_lik_cond[i];
    }
    if (family == 1 || family == 3) y_rep[i] = pois_rng(eta[i]);
    else if (is_zi && bernoulli_logit_rng(eta_zi[i])) y_rep[i] = 0;
    else y_rep[i] = nb_rng(eta[i], shape_);
    if (!is_vi) y_loorep[i] = y_rep[i];
  }
  if (k_treat > 0) {
    real e0 = 0;
    real e1 = 0;
    for (i in 1:N) {
      real d = -b[k_treat] * X[i, k_treat];
      real p0 = is_zi ? 1 - inv_logit(eta_zi[i] - b_zi[k_treat] * X[i, k_treat]) : 1;
      real p1 = is_zi ? 1 - inv_logit(eta_zi[i] + b_zi[k_treat] * (1 - X[i, k_treat])) : 1;
      e0 += p0 * exp(eta[i] + d);
      e1 += p1 * exp(eta[i] + d + b[k_treat]);
    }
    ratio = e1 / e0;
  }
}
";

# ╔═╡ bb2f0f59-eba4-417a-a53a-f03c6845acce
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ da68819b-96f2-4e31-bfdd-25d615e39023
if compare_stan
	using CmdStan
end

# ╔═╡ 1fbfd536-0da5-499a-af34-8c5abd19cfa4
if compare_stan
	# the parameters and scalar generated quantities of the DynamicHMC draws (`ratio` only with a treatment)
	stan_params(post) = filter(c -> std(post[!, c]) > 0, names(post))
	res_pvi = compare_with_stan("Poisson varying intercepts", stan_roaches, roach_data(3), fit_pvi.post;
		params = stan_params(fit_pvi.post), method = Sample(; num_samples = 4000, thin = 4), seed = 1)
	res_nb = compare_with_stan("Negative binomial", stan_roaches, roach_data(2), fit_nb.post;
		params = stan_params(fit_nb.post), seed = 1)
	stan_comparison = vcat(res_pvi.comparison, res_nb.comparison; cols = :union)
end

# ╔═╡ 719a2de9-6ea3-4c8d-9e05-03e1f99fd6c3
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run of a model on all data (4 chains one after another, the first run of a model including Julia's compilation; refits and generated quantities are not included), `stan_s` the CmdStan run (4 chains in parallel, generated quantities included), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ ce8977be-5b35-42eb-8fdc-0fdd97a19d5e
if compare_stan
	stan_timing = DataFrame([r.timing for r in [res_pvi, res_nb]])
end

# ╔═╡ Cell order:
# ╠═1b5d6716-c1ce-4c03-a75e-9a9b4fc6f527
# ╠═8c69356f-2509-429c-9126-28be5edc1793
# ╠═2768fa01-17cf-454c-9152-c9bae5af6aa2
# ╟─140bd5d1-d3b2-4562-8aa0-eb0a274f3d8d
# ╟─862f74b4-44de-4042-b5b1-90f4f733254d
# ╠═6d30a493-1205-4673-a07a-586e7ef90857
# ╟─3c48095b-49ba-45fd-8474-7208cd4883df
# ╠═2f7ed2b9-b093-40ea-89c8-a9bff3d68a9e
# ╟─5dab8a89-8436-47c3-8dae-51aa2c125481
# ╟─e28e2c73-0e33-44b2-9c48-b62bc5761ee8
# ╠═ffecc3c0-516c-4acf-9993-9939517f84b3
# ╠═53350a1d-91b3-4c85-9be0-a61693327343
# ╠═05e051d1-bdcc-48d6-959f-301631bff5d7
# ╠═55e054c7-aaa9-41a8-ac96-349168345817
# ╠═cdb9557b-b291-425c-b459-24c093cc6d99
# ╠═492f9728-a2d3-409b-8e29-ee2dac265c5a
# ╟─8a848ae3-7562-4742-b0df-9ceb0f565666
# ╠═549555ab-41c7-419c-baf4-682c9cc44f5a
# ╠═f1a4c30f-5227-4730-9034-b271cfc2843f
# ╟─25455ac6-f952-4cb2-9091-3b90cb3b21b3
# ╠═834a050f-7f84-4c36-8b94-7f3ebdee1b72
# ╟─20e06995-cc3e-419b-9c11-34fd07e51f92
# ╠═f048e571-2384-426e-b7f2-96f3e478a110
# ╟─9ac04882-413d-49f5-96b9-9ea295ed4069
# ╠═7ee13b38-c201-435c-9b5e-ae04c8ad2412
# ╟─f30063bb-8ac5-43e5-aa34-0bfeecf4d2ef
# ╠═443ab100-895e-4e23-b0ad-9d86ab122934
# ╟─c9f9942d-b4a3-48a2-95f1-29fca48f5b9e
# ╠═5ecbfc8a-24ea-4427-be13-50b0868677b1
# ╟─7a7eea9a-eb06-46a5-ba58-d74d8e813d04
# ╟─84bf9285-bac7-4676-9b8f-89ec3c754ddc
# ╠═686b5961-a675-4c72-bcff-d73f92ffd15b
# ╠═bb2f0f59-eba4-417a-a53a-f03c6845acce
# ╠═da68819b-96f2-4e31-bfdd-25d615e39023
# ╠═1fbfd536-0da5-499a-af34-8c5abd19cfa4
# ╟─719a2de9-6ea3-4c8d-9e05-03e1f99fd6c3
# ╠═ce8977be-5b35-42eb-8fdc-0fdd97a19d5e
