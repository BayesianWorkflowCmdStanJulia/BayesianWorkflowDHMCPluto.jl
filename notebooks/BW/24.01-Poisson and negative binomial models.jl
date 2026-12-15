### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 112e6801-d642-482e-a4b7-3a8dec42e97c
using Pkg

# ╔═╡ 9ad6c29b-63a4-4fdd-aad2-b2051e804e45
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 4431fda5-cc34-4f40-b4e2-7978520e7ed3
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 628177c9-051e-4e59-908c-a87b57e0e87b
md" ## Chapter 24.1-24.2 - Leave-one-out cross validation model checking and comparison, roaches: Poisson and negative binomial models."

# ╔═╡ c642010f-7b95-45b5-b189-033965349b31
md" ##### Set page layout for notebook."

# ╔═╡ 9cea5801-2d75-4e11-8043-2352bede23cb
notebook_layout()

# ╔═╡ ffd34079-fc43-43b8-b60c-cb5edb375724
md"""
Sections 24.1 and 24.2 of the book (`roaches/roaches.R`): the number of roaches caught in traps in 262 apartments, with the square root of the pre-treatment count, a treatment indicator and an indicator for senior buildings as predictors and the log of the trapping days as offset. A Poisson and a negative binomial regression, checked with posterior and LOO predictive checks and compared with PSIS-LOO. The book uses moment matching for the observations with high Pareto ``\hat k``; here those observations are refit exactly (as `reloo`).

The Stan program of the CmdStan notebook is translated to a DynamicHMC.jl model (shown below the Stan code); the Stan program itself runs only in the comparison section at the end of the notebook (`BWP_STAN=true`).
"""

# ╔═╡ 4b1d69fb-59db-4e5e-9463-88a0d9e5ebf9
begin
	roaches = CSV.read(bw_datadir("roaches", "roaches.csv"), DataFrame)
	roaches.sqrt_roach1 = sqrt.(roaches.roach1)
	X_full = hcat(roaches.sqrt_roach1, roaches.treatment, roaches.senior)
	y = roaches.y
	N = length(y)
	(apartments = N, zeros = mean(y .== 0), max = maximum(y))
end

# ╔═╡ c1cb4db8-30a0-4295-a53f-c1c5c1b06274
md"
### The models

One Stan program for the four models of the chapter, with `brms`-like priors: ``t_3(0, 2.5)`` on the intercept for centered predictors, normal(0, 1) on the coefficients, inverse-gamma(0.4, 0.3) on the negative binomial shape, ``t_3^+(0, 2.5)`` on the scale of the varying intercepts, and normal(0, 1) on the zero-inflation intercept and coefficients. The log of the exposure is an offset (also in the zero-inflation part, as in the book's `brms` formula). The likelihood weights `w` allow leaving observations out for exact LOO and ``K``-fold cross validation. For the varying-intercept model, `log_lik` integrates each intercept out with `integrate_1d` (Section 24.4) and `log_lik_cond` is conditional on it; `y_loorep` draws a new intercept. `ratio` is the expected number of roaches with vs. without treatment, over the 262 apartments.
"

# ╔═╡ 6a275104-e224-49d2-97d9-ab379d29deac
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

# ╔═╡ f52174bf-9648-4002-a5e6-915c4b3b6c6d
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

# ╔═╡ 98bd7bc5-354f-4b7f-95a4-1cf6d93014a5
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

# ╔═╡ fa71f2f7-b84d-4f42-ab40-7a413c3baba7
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

# ╔═╡ 293a16ea-606f-45f6-a789-e622fe93a9ec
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

# ╔═╡ 4bf3046c-6631-42bd-8dc6-1b882b10754f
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

# ╔═╡ 7d5f2a15-a45a-49f7-8e15-4edc458c3502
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

# ╔═╡ 32fb5df9-e54b-461a-b3d3-629951d59773
md" ### Poisson model"

# ╔═╡ 0035eacc-3303-44dd-8419-3b8776ae70ac
begin
	fit_p = fit_roach(roach_data(1))
	reloo_p = reloo(fit_p)
	(high_k = count(>(0.7), fit_p.ks), elpd_psis = sum(fit_p.loos), elpd_reloo = sum(reloo_p.loos),
	 p_loo = sum(lme.(eachcol(fit_p.log_lik))) - sum(reloo_p.loos))
end

# ╔═╡ 6573ad12-3685-425a-ad46-4a36d883d5e1
md"
The book (with moment matching): ``\text{elpd\_loo} = -5477.1`` (se 699.9), ``p_\text{loo} = 273.5``. Here, with 13 exact refits: ``-5488.7`` (se 703.1), ``p_\text{loo} = 282.4`` (PSIS-LOO without refits ``-5452.6``; the CmdStan notebook ``-5501``). For an observation with high ``\hat k`` the refit's log predictive density is itself dominated by a few draws, so these totals vary by tens between runs. The estimated ``p_\text{loo}`` is far above the 4 parameters: the model is misspecified.

#### Figure 24.1: marginal posteriors of the Poisson coefficients.
"

# ╔═╡ 32b2cad9-e839-42a4-af45-0ec22728eb9c
let f = Figure(; size = (600, 300))
	coef_densities!(Axis(f[1, 1]), fit_p.post, ["b.1", "b.2", "b.3"])
	f.content[1].yticks = (1:3, ["b_sqrt_roach1", "b_treatment", "b_senior"])
	f
end

# ╔═╡ 025c9909-e49d-4896-988f-1645716b091e
md" #### Figures 24.2 and 24.3: kernel density estimates (square root scale) and discrete rootogram (red: observed frequency outside the 95% interval) for the Poisson model."

# ╔═╡ 694c0c03-a69b-498a-a4e8-6df70f455c38
let f = Figure(; size = (1100, 400))
	yrep = fit_p.y_rep
	dens_overlay!(Axis(f[1, 1]; xscale = sqrt, xticks = [0, 1, 3, 10, 30, 100, 300], title = "Poisson: y (dark) and yrep"), yrep, y)
	rootogram!(Axis(f[1, 2]; xscale = sqrt, xticks = [0, 10, 50, 100, 200, 400], xlabel = "y", ylabel = "Count", title = "Poisson: discrete rootogram"), yrep, y)
	f
end

# ╔═╡ c416e2d6-e012-4ee2-9ebc-30c9fc69dcc8
md"
The replicated data are much less dispersed than the observed data.

#### Comparing Poisson models without one of the predictors

Ignoring the failed posterior predictive check, as the book does for demonstration:
"

# ╔═╡ b98f46de-01ff-4afc-93d7-49ffba4eae0e
begin
	poisson_sub = map([("Poisson full model", [1, 2, 3]), ("Poisson without senior", [1, 2]),
			("Poisson without treatment", [1, 3]), ("Poisson without sqrt(roach1)", [2, 3])]) do (name, ks)
		data = roach_data(1; X = X_full[:, ks], k_treat = something(findfirst(==(2), ks), 0))
		# the full model is the one fitted above
		ks == [1, 2, 3] && return name => (data = data, fit = fit_p, loos = reloo_p.loos)
		fit = fit_roach(data)
		name => (data = data, fit = fit, loos = reloo(fit).loos)
	end
	loo_compare([name => s.loos for (name, s) in poisson_sub])
end

# ╔═╡ 708b8a44-c8dc-4658-8e69-9ea7f10e26c7
md"
The book: without senior 0, full model ``-9.8`` (se 180.7), without treatment ``-213.4`` (228.1), without sqrt(roach1) ``-2749.6`` (637.9). Here, relative to the full model, which comes out on top: without senior ``-3.9`` (94.0), without treatment ``-223.3`` (202.6), without sqrt(roach1) ``-2996.5`` (692.7), with 10 to 13 refits per model. The full model and the model without senior are far within each other's uncertainty in both. Only `sqrt_roach1` seems clearly relevant; the huge standard errors come from the misspecification.

### Negative binomial model
"

# ╔═╡ 99200ff5-a3e4-432d-a705-83880e71430c
begin
	fit_nb = fit_roach(roach_data(2))
	reloo_nb = reloo(fit_nb)
	(high_k = count(>(0.7), fit_nb.ks), elpd_psis = sum(fit_nb.loos), elpd_reloo = sum(reloo_nb.loos),
	 p_loo = sum(lme.(eachcol(fit_nb.log_lik))) - sum(reloo_nb.loos))
end

# ╔═╡ 96209b2f-2e5c-4434-a7be-fcf00e66ff57
md"
The book: ``-882.1`` (se 38.3), ``p_\text{loo} = 8.6``; here ``-881.9`` (38.4) and ``p_\text{loo} = 8.4``, with one refit; slightly larger than the 5 parameters.

#### Figure 24.4: marginal posteriors of the negative binomial coefficients, much wider than for the Poisson model.
"

# ╔═╡ 3631fd85-813d-4262-af41-ed8fd5468f89
let f = Figure(; size = (600, 300))
	coef_densities!(Axis(f[1, 1]), fit_nb.post, ["b.1", "b.2", "b.3"])
	f.content[1].yticks = (1:3, ["b_sqrt_roach1", "b_treatment", "b_senior"])
	f
end

# ╔═╡ 61021a11-85de-4010-b5a1-9d12d8008c1d
md" #### Figures 24.5-24.7: kernel density estimates, discrete rootogram and predictive intervals (50% and 90%, square root scale) for the negative binomial model."

# ╔═╡ 0199a6d6-d7b3-4329-8a00-2b6c32770ea8
let f = Figure(; size = (1100, 750))
	yrep = fit_nb.y_rep
	dens_overlay!(Axis(f[1, 1]; xscale = sqrt, xticks = [0, 1, 3, 10, 30, 100, 300], title = "Negative binomial: y (dark) and yrep"), yrep, y)
	rootogram!(Axis(f[1, 2]; xscale = sqrt, xticks = [0, 10, 50, 100, 200, 400], xlabel = "y", ylabel = "Count", title = "Negative binomial: discrete rootogram"), yrep, y)
	intervals!(Axis(f[2, 1:2]; yscale = sqrt, xlabel = "Data point (index)", title = "Observations and predictive intervals"), yrep, y)
	f
end

# ╔═╡ ce907296-6ce0-4958-a8a5-c3fde6fe704d
md" #### Figures 24.8 and 24.9: PIT-ECDF and LOO-PIT-ECDF (randomized for the discrete counts, as ECDF differences with 95% simultaneous bands)."

# ╔═╡ f85d6ecf-a7c9-44e0-b703-cee792f32275
let f = Figure(; size = (1000, 380))
	yrep = fit_nb.y_rep
	W_loo = psis_weights(fit_nb.log_lik)[1]
	pit_ecdf!(Axis(f[1, 1]; title = "Negative binomial: PIT", xlabel = "PIT", ylabel = "ECDF difference"), pit_discrete(yrep, y, uniform_weights(size(yrep, 1))))
	pit_ecdf!(Axis(f[1, 2]; title = "Negative binomial: LOO-PIT", xlabel = "LOO-PIT"), pit_discrete(yrep, y, W_loo))
	f
end

# ╔═╡ adc96d7b-26d1-4d98-9cf2-25c643193dd4
md"
For this rigid model, the PIT and LOO-PIT look the same, and both look fine.

#### PSIS-LOO comparison, with and without the exact refits
"

# ╔═╡ e14b758b-0787-4c73-bed6-7c1c1af6e52a
(with_refits = loo_compare(["Poisson full model" => reloo_p.loos, "Negative binomial full model" => reloo_nb.loos]),
 psis_only = loo_compare(["Poisson full model" => fit_p.loos, "Negative binomial full model" => fit_nb.loos]))

# ╔═╡ d8a99b07-6ecf-4b3d-97fd-60bb224283d5
md"
The book: ``-4595.1`` (679.8) with moment matching and ``-4574.4`` (674.5) without; here ``-4606.8`` (682.9) with the refits and ``-4570.9`` (673.5) without. The difference is so much larger than any bias from the failing computation that the high ``\hat k`` values do not matter.

#### Figure 24.10: posterior of the negative binomial shape parameter; small values mean much overdispersion, far from Poisson.
"

# ╔═╡ 91f26230-0c84-49a0-b263-8b3e305651d1
let f = Figure(; size = (600, 300))
	ax = Axis(f[1, 1]; xlabel = "shape")
	hideydecorations!(ax)
	d = kde(fit_nb.post[:, "shape.1"])
	band!(ax, d.x, zero(d.x), d.density; color = (:steelblue, 0.5))
	f
end

# ╔═╡ 1af1f968-8edb-4459-bab7-cbbc17117031
md" #### Figure 24.11: PAV-adjusted reliability diagram of the LOO predictive probabilities of a nonzero count, negative binomial model."

# ╔═╡ 0619c23a-f89a-4da6-adf7-a8847949b118
let f = Figure(; size = (500, 500))
	W_loo = psis_weights(fit_nb.log_lik)[1]
	reliability_diagram!(Axis(f[1, 1]; xlabel = "Predicted probability of non-zero", ylabel = "Conditional event probabilities", aspect = 1),
		loo_nonzero(fit_nb.y_rep, W_loo), y .> 0)
	f
end

# ╔═╡ 7b1cf4f0-c14b-456d-a39b-8f84049f6d18
md"
36% of the counts are zero; the predicted probabilities of a nonzero count show some miscalibration, which motivates the zero-inflated model of notebook 24.03.
"

# ╔═╡ 15a44ec7-e479-435d-9f4c-a57885087b14
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl for the four Poisson models and the negative binomial model, and the posteriors (parameters, `b_Intercept`, `lprior` and `ratio`) side by side. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 9717a6bd-b57c-474b-a123-72ace9972542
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

# ╔═╡ 8f7aa2e9-3bfd-4b8a-b17a-d4be09d9b376
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ a261c6e2-0e8d-43cf-9ef9-3c57920e6df6
if compare_stan
	using CmdStan
end

# ╔═╡ 7d587a13-228b-418c-8c97-d3efb515f578
if compare_stan
	# the parameters and scalar generated quantities of the DynamicHMC draws (`ratio` only with a treatment)
	stan_params(post) = filter(c -> std(post[!, c]) > 0, names(post))
	res_roach = [compare_with_stan(name, stan_roaches, data, fit.post; params = stan_params(fit.post), seed = 1)
		for (name, data, fit) in vcat([(name, s.data, s.fit) for (name, s) in poisson_sub],
			[("Negative binomial full model", roach_data(2), fit_nb)])]
	stan_comparison = vcat([r.comparison for r in res_roach]...; cols = :union)
end

# ╔═╡ e162dcf5-be7d-471b-b165-d1eeb92e2ae9
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run of a model on all data (4 chains one after another, the first run of a model including Julia's compilation; refits and generated quantities are not included), `stan_s` the CmdStan run (4 chains in parallel, generated quantities included), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ a180f5a8-670c-4838-8c88-5d38f0afca3c
if compare_stan
	stan_timing = DataFrame([r.timing for r in res_roach])
end

# ╔═╡ Cell order:
# ╠═112e6801-d642-482e-a4b7-3a8dec42e97c
# ╠═9ad6c29b-63a4-4fdd-aad2-b2051e804e45
# ╠═4431fda5-cc34-4f40-b4e2-7978520e7ed3
# ╟─628177c9-051e-4e59-908c-a87b57e0e87b
# ╟─c642010f-7b95-45b5-b189-033965349b31
# ╠═9cea5801-2d75-4e11-8043-2352bede23cb
# ╟─ffd34079-fc43-43b8-b60c-cb5edb375724
# ╠═4b1d69fb-59db-4e5e-9463-88a0d9e5ebf9
# ╟─c1cb4db8-30a0-4295-a53f-c1c5c1b06274
# ╟─6a275104-e224-49d2-97d9-ab379d29deac
# ╠═f52174bf-9648-4002-a5e6-915c4b3b6c6d
# ╠═98bd7bc5-354f-4b7f-95a4-1cf6d93014a5
# ╠═fa71f2f7-b84d-4f42-ab40-7a413c3baba7
# ╠═293a16ea-606f-45f6-a789-e622fe93a9ec
# ╠═4bf3046c-6631-42bd-8dc6-1b882b10754f
# ╠═7d5f2a15-a45a-49f7-8e15-4edc458c3502
# ╟─32fb5df9-e54b-461a-b3d3-629951d59773
# ╠═0035eacc-3303-44dd-8419-3b8776ae70ac
# ╟─6573ad12-3685-425a-ad46-4a36d883d5e1
# ╠═32b2cad9-e839-42a4-af45-0ec22728eb9c
# ╟─025c9909-e49d-4896-988f-1645716b091e
# ╠═694c0c03-a69b-498a-a4e8-6df70f455c38
# ╟─c416e2d6-e012-4ee2-9ebc-30c9fc69dcc8
# ╠═b98f46de-01ff-4afc-93d7-49ffba4eae0e
# ╟─708b8a44-c8dc-4658-8e69-9ea7f10e26c7
# ╠═99200ff5-a3e4-432d-a705-83880e71430c
# ╟─96209b2f-2e5c-4434-a7be-fcf00e66ff57
# ╠═3631fd85-813d-4262-af41-ed8fd5468f89
# ╟─61021a11-85de-4010-b5a1-9d12d8008c1d
# ╠═0199a6d6-d7b3-4329-8a00-2b6c32770ea8
# ╟─ce907296-6ce0-4958-a8a5-c3fde6fe704d
# ╠═f85d6ecf-a7c9-44e0-b703-cee792f32275
# ╟─adc96d7b-26d1-4d98-9cf2-25c643193dd4
# ╠═e14b758b-0787-4c73-bed6-7c1c1af6e52a
# ╟─d8a99b07-6ecf-4b3d-97fd-60bb224283d5
# ╠═91f26230-0c84-49a0-b263-8b3e305651d1
# ╟─1af1f968-8edb-4459-bab7-cbbc17117031
# ╠═0619c23a-f89a-4da6-adf7-a8847949b118
# ╟─7b1cf4f0-c14b-456d-a39b-8f84049f6d18
# ╟─15a44ec7-e479-435d-9f4c-a57885087b14
# ╠═9717a6bd-b57c-474b-a123-72ace9972542
# ╠═8f7aa2e9-3bfd-4b8a-b17a-d4be09d9b376
# ╠═a261c6e2-0e8d-43cf-9ef9-3c57920e6df6
# ╠═7d587a13-228b-418c-8c97-d3efb515f578
# ╟─e162dcf5-be7d-471b-b165-d1eeb92e2ae9
# ╠═a180f5a8-670c-4838-8c88-5d38f0afca3c
