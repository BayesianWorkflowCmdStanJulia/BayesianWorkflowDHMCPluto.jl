### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 9ea2c39e-bc27-40ca-899a-07eae2622398
using Pkg

# ╔═╡ 73841363-38bb-4a4f-acd6-ca1e1275d0ca
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 18185fc3-2090-4f42-a456-f96ae7bedfb6
begin
	using CairoMakie
	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 190b2bef-afa2-4419-bb9f-521175d7fdea
md" ## Chapter 18.2 - Predictive model checking and comparison, a clinical trial: model extension and sensitivity analysis."

# ╔═╡ 441f2c79-6493-4a70-a04f-5bc27ba747b9
md" ##### Set page layout for notebook."

# ╔═╡ 95fc0221-b044-4cef-997e-b2385058aff0
notebook_layout()

# ╔═╡ 505d4974-47f4-403d-aced-c002734e5201
md"""
Section 18.2 of the book: posterior predictive and LOO-PIT checks of the binomial and normal models (Figures 18.3, 18.4), the overdispersed beta-binomial model (Figure 18.5), reliability diagrams for 0 and 28 days (Figure 18.6), and prior sensitivity (Figure 18.7) leading to wider priors.
"""

# ╔═╡ 28bc85f3-ef8e-448d-b573-e6a3fc81c06a
begin
	cu_all = CSV.read(bw_datadir("nabiximols", "nabiximols.csv"), DataFrame)
	cu_df = dropmissing(cu_all, :cu)          # rows with missing cu are not used by the models
	ids = unique(cu_df.id)
	(rows = nrow(cu_df), participants = length(ids), missing_removed = nrow(cu_all) - nrow(cu_df))
end

# ╔═╡ f8f43804-a956-4c3a-a551-9352ca08fb1e
md"
All models are fitted with one DynamicHMC.jl model, the translation of the one Stan program of the CmdStan notebook, in place of the `brms` formulas of the book: a normal, binomial or beta-binomial (logit link) data model, an optional varying intercept per participant, and priors as data. As in `brms`, the predictors are centered, the prior for `Intercept` is for the centered predictors, and `b_Intercept` is the intercept for the original predictors. As the Stan program, it gives the log prior density `lprior`, the pointwise log likelihood `log_lik` and replicated data `y_rep`; `w` can leave observations out of the likelihood for exact leave-one-out refits. Those refits run 2 chains of 500 draws after a shorter warmup, started at the posterior means of the full-data fit (the CmdStan notebook runs 4 chains of 1000 draws for them, like all its fits).
"

# ╔═╡ d2e54439-93d9-4188-a4b0-b5f19bd14935
md"""###### The DynamicHMC translation of the Stan program of the CmdStan notebook (`stan_cannabis_use`, run in the comparison section at the end). The data are the same NamedTuple that is passed to Stan (`cu_data` below); `CannabisUse(data)` does the `transformed data` block (centering the predictors). Stan's arrays of length 0 or 1 (`sigma`, `phi`, `sd_id`) become vectors of length 0 or 1 in the transformation, so the draws are named `sigma.1`, `phi.1` and `sd_id.1`, as in Stan. The `if`s depend on the data only, so the gradient can use ReverseDiff with a compiled tape (`ad = :ReverseDiff`, about 140 parameters), and the likelihood is written with vectors. The beta-binomial log probability is written with `loggamma`: with `logpdf(BetaBinomial(...))` a gradient takes about 7 times longer. `w` multiplies the pointwise log likelihood, so `w[n] = 0` leaves an observation out. Stan's `eta`, `lprior` and the `generated quantities` (`b_Intercept`, `log_lik`, `y_rep`) are computed from the draws (`cu_post` below).

```stan
data {
  int<lower=1> N;
  int<lower=0> P;
  matrix[N, P] X;                      // predictors, without the intercept
  array[N] int<lower=0> y;             // days of cannabis use
  array[N] int<lower=0> trials;        // days asked about
  int<lower=1, upper=3> family;        // 1 normal, 2 binomial, 3 beta-binomial
  vector[N] y_real;                    // the outcome for the normal model (possibly scaled)
  int<lower=0, upper=1> varying;       // varying intercept per person
  int<lower=1> J;
  array[N] int<lower=1, upper=J> id;
  real prior_int_mean;
  real<lower=0> prior_int_sd;
  real<lower=0> prior_b_sd;
  int<lower=1, upper=3> prior_sd_family;  // half Cauchy(loc, scale), half normal(0, scale), half t3(0, scale)
  real prior_sd_loc;
  real<lower=0> prior_sd_scale;
  real<lower=0> prior_sigma_scale;     // half t3(0, scale), the brms default
  vector<lower=0, upper=1>[N] w;       // 0 leaves an observation out of the likelihood
}
transformed data {
  // center the predictors as brms does: the prior on Intercept is for the centered predictors
  row_vector[P] means_X;
  matrix[N, P] Xc;
  for (p in 1:P) {
    means_X[p] = mean(X[:, p]);
    Xc[:, p] = X[:, p] - means_X[p];
  }
}
parameters {
  real Intercept;
  vector[P] b;
  array[family == 1 ? 1 : 0] real<lower=0> sigma;
  array[family == 3 ? 1 : 0] real<lower=0> phi;
  array[varying] real<lower=0> sd_id;
  vector[varying * J] z;
}
transformed parameters {
  vector[N] eta = Intercept + Xc * b;
  real lprior = normal_lpdf(Intercept | prior_int_mean, prior_int_sd) + normal_lpdf(b | 0, prior_b_sd);
  if (varying) {
    eta += sd_id[1] * z[id];
    if (prior_sd_family == 1) lprior += cauchy_lpdf(sd_id[1] | prior_sd_loc, prior_sd_scale);
    else if (prior_sd_family == 2) lprior += normal_lpdf(sd_id[1] | 0, prior_sd_scale);
    else lprior += student_t_lpdf(sd_id[1] | 3, 0, prior_sd_scale);
  }
  if (family == 1) lprior += student_t_lpdf(sigma[1] | 3, 0, prior_sigma_scale);
  if (family == 3) lprior += gamma_lpdf(phi[1] | 0.01, 0.01);
}
model {
  target += lprior;
  z ~ std_normal();
  for (n in 1:N) {
    if (w[n] > 0) {
      if (family == 1) target += normal_lpdf(y_real[n] | eta[n], sigma[1]);
      else if (family == 2) target += binomial_logit_lpmf(y[n] | trials[n], eta[n]);
      else target += beta_binomial_lpmf(y[n] | trials[n], inv_logit(eta[n]) * phi[1], (1 - inv_logit(eta[n])) * phi[1]);
    }
  }
}
generated quantities {
  real b_Intercept = Intercept - means_X * b;   // intercept for the uncentered predictors
  vector[N] log_lik;
  array[N] real y_rep;
  for (n in 1:N) {
    if (family == 1) {
      log_lik[n] = normal_lpdf(y_real[n] | eta[n], sigma[1]);
      y_rep[n] = normal_rng(eta[n], sigma[1]);
    } else if (family == 2) {
      log_lik[n] = binomial_logit_lpmf(y[n] | trials[n], eta[n]);
      y_rep[n] = binomial_rng(trials[n], inv_logit(eta[n]));
    } else {
      real mu = inv_logit(eta[n]);
      log_lik[n] = beta_binomial_lpmf(y[n] | trials[n], mu * phi[1], (1 - mu) * phi[1]);
      y_rep[n] = beta_binomial_rng(trials[n], mu * phi[1], (1 - mu) * phi[1]);
    }
  }
}
```
"""

# ╔═╡ 0359c3c9-1cd0-49e7-9117-8e980249819c
begin
	using Distributions: loggamma
	# Helper, candidate for the support package: Stan's beta_binomial_lpmf(k | n, a, b) without
	# the binomial coefficient log(n choose k), which does not depend on the parameters
	beta_binomial_kernel(k, n, a, b) =
		loggamma(k + a) + loggamma(n - k + b) - loggamma(n + a + b) - loggamma(a) - loggamma(b) + loggamma(a + b)

	struct CannabisUse{D <: NamedTuple}
		d::D                          # the data of the Stan program (see cu_data below)
		Xc::Matrix{Float64}           # transformed data: the centered predictors
		means_X::Vector{Float64}
		id::Vector{Int}
		lchoose::Vector{Float64}      # log(trials choose y)
	end
	function CannabisUse(d::NamedTuple)
		means_X = vec(mean(d.X; dims = 1))
		lchoose = [loggamma(n + 1) - loggamma(k + 1) - loggamma(n - k + 1) for (k, n) in zip(d.y, d.trials)]
		CannabisUse(d, d.X .- means_X', means_X, Int.(d.id), lchoose)
	end
	# parameters: Stan's arrays of length 0 or 1 become vectors of length 0 or 1
	t_cu(m::CannabisUse) = as((Intercept = asℝ, b = as(Vector, m.d.P),
		sigma = as(Vector, asℝ₊, m.d.family == 1 ? 1 : 0), phi = as(Vector, asℝ₊, m.d.family == 3 ? 1 : 0),
		sd_id = as(Vector, asℝ₊, m.d.varying), z = as(Vector, m.d.varying * m.d.J)))
	# transformed parameters: eta and lprior
	function eta_cu(m::CannabisUse, θ)
		eta = θ.Intercept .+ m.Xc * θ.b
		m.d.varying == 1 ? eta .+ θ.sd_id[1] .* θ.z[m.id] : eta
	end
	function lprior_cu(m::CannabisUse, θ)
		d = m.d
		lp = logpdf(Normal(d.prior_int_mean, d.prior_int_sd), θ.Intercept) + sum(logpdf.(Normal(0, d.prior_b_sd), θ.b))
		if d.varying == 1
			s = θ.sd_id[1]
			lp += d.prior_sd_family == 1 ? logpdf(Cauchy(d.prior_sd_loc, d.prior_sd_scale), s) :
				d.prior_sd_family == 2 ? logpdf(Normal(0, d.prior_sd_scale), s) :
				logpdf(LocationScale(0.0, d.prior_sd_scale, TDist(3)), s)
		end
		d.family == 1 && (lp += logpdf(LocationScale(0.0, d.prior_sigma_scale, TDist(3)), θ.sigma[1]))
		d.family == 3 && (lp += logpdf(Gamma(0.01, 100), θ.phi[1]))     # Stan's gamma(0.01, 0.01): rate 0.01
		lp
	end
	# the pointwise log likelihood (Stan's log_lik)
	function loglik_terms(m::CannabisUse, θ)
		d = m.d
		eta = eta_cu(m, θ)
		if d.family == 1
			logpdf.(Normal.(eta, θ.sigma[1]), d.y_real)
		elseif d.family == 2
			d.y .* eta .- d.trials .* log1pexp.(eta) .+ m.lchoose      # binomial_logit_lpmf
		else
			phi = θ.phi[1]
			m.lchoose .+ beta_binomial_kernel.(d.y, d.trials, logistic.(eta) .* phi, logistic.(.-eta) .* phi)
		end
	end
	# the model block: z ~ std_normal() drops the constant, as Stan's ~ does
	(m::CannabisUse)(θ) = lprior_cu(m, θ) - sum(abs2, θ.z) / 2 + dot(m.d.w, loglik_terms(m, θ))
end;

# ╔═╡ 317c0d23-bbbd-4a1c-8ded-aef2769de9fc
# Helper, candidate for the support package (as in notebook 09.04)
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

# ╔═╡ 302e0989-7785-4ae2-bece-f9c466a15246
begin
	# design matrix of group * week (+ extra columns), with week 0 (or the first week present) as reference
	function design(df; group = true, weeks = sort(unique(df.week))[2:end], extra = String[])
		nab = Float64.(df.group .== "nabiximols")
		cols = Pair{String, Vector{Float64}}[]
		group && push!(cols, "group" => nab)
		for k in weeks
			push!(cols, "week$k" => Float64.(df.week .== k))
		end
		for e in extra
			push!(cols, e => Float64.(df[:, e]))
		end
		if group
			for k in weeks
				push!(cols, "group:week$k" => nab .* (df.week .== k))
			end
		end
		(names = first.(cols), X = reduce(hcat, last.(cols)))
	end
	# brms default scale for sigma and sd priors: max(2.5, mad(y))
	brms_scale(y) = max(2.5, round(1.4826 * median(abs.(y .- median(y))); digits = 1))
	# data for the model (and for the Stan program)
	function cu_data(df, X; y = df.cu, trials = fill(28, nrow(df)), family = 3, y_real = Float64.(y), varying = 1,
			prior_int_mean = 0.0, prior_int_sd = 3.0, prior_b_sd = 3.0, prior_sd_family = 3, prior_sd_loc = 0.0,
			prior_sd_scale = 2.5, prior_sigma_scale = brms_scale(y), w = ones(nrow(df)))
		idx = varying == 1 ? indexin(df.id, unique(df.id)) : ones(Int, nrow(df))
		(N = nrow(df), P = size(X, 2), X, y, trials, family, y_real, varying, J = maximum(idx), id = idx,
		 prior_int_mean, prior_int_sd, prior_b_sd, prior_sd_family, prior_sd_loc, prior_sd_scale, prior_sigma_scale, w)
	end
	# the draws as one row per draw, as NamedTuples
	draws_nt(r) = [TransformVariables.transform(r.transformation, ch.posterior_matrix[:, s])
		for ch in r.chains for s in axes(ch.posterior_matrix, 2)]
	# the draws with Stan's eta, lprior and generated quantities b_Intercept, log_lik and y_rep
	function cu_post(m::CannabisUse, r; rng = Xoshiro(1))
		d, θs = m.d, draws_nt(r)
		post = posterior_df(r)
		E = permutedims(reduce(hcat, [eta_cu(m, θ) for θ in θs]))
		LL = permutedims(reduce(hcat, [loglik_terms(m, θ) for θ in θs]))
		yrep = [d.family == 1 ? rand(rng, Normal(E[s, n], θs[s].sigma[1])) :
			d.family == 2 ? rand(rng, Binomial(d.trials[n], logistic(E[s, n]))) :
			rand(rng, BetaBinomial(d.trials[n], logistic(E[s, n]) * θs[s].phi[1], logistic(-E[s, n]) * θs[s].phi[1]))
			for s in eachindex(θs), n in 1:d.N]
		post.b_Intercept = [θ.Intercept - dot(m.means_X, θ.b) for θ in θs]
		post.lprior = [lprior_cu(m, θ) for θ in θs]
		res = hcat(post, DataFrame(E, ["eta.$i" for i in 1:d.N]), DataFrame(LL, ["log_lik.$i" for i in 1:d.N]),
			DataFrame(Float64.(yrep), ["y_rep.$i" for i in 1:d.N]))
		metadata!(res, "dhmc_elapsed", dhmc_elapsed(r); style = :note)
	end
	function fit_cu(data; seed = 1234)
		m = CannabisUse(data)
		cu_post(m, dhmc_sample(m, t_cu(m); rng = Xoshiro(seed), ad = :ReverseDiff); rng = Xoshiro(seed))
	end
	draws_of(post, name, n) = Matrix(post[:, ["$name.$i" for i in 1:n]])
	# PSIS-LOO; observations with Pareto k > kmax are refitted without the observation:
	# 2 chains of 500 draws after a shorter warmup, started at the posterior means of the full-data fit
	refit_warmup = default_warmup_stages(; init_steps = 50, doubling_stages = 3)
	function loo_reloo(post, data; kmax = 0.7, reloo = true)
		_, loos, ks = psisloo(draws_of(post, "log_lik", data.N))
		loos = copy(loos)
		bad = reloo ? findall(>(kmax), ks) : Int[]
		init = post_means(post, t_cu(CannabisUse(data)))
		for i in bad
			w = ones(data.N); w[i] = 0
			m = CannabisUse(merge(data, (; w)))
			r = dhmc_sample(m, t_cu(m); rng = Xoshiro(1234), ad = :ReverseDiff, init, nchains = 2, ndraws = 500,
				warmup_stages = refit_warmup)
			lli = [loglik_terms(m, θ)[i] for θ in draws_nt(r)]
			loos[i] = maximum(lli) + log(mean(exp.(lli .- maximum(lli))))
		end
		(loos = loos, ks = ks, refits = length(bad), high_k = count(>(kmax), ks))
	end
end;

# ╔═╡ 0a9009f6-99a1-493b-8d2b-112c335f6d73
begin
	# ECDF of PIT values with a 95% simultaneous band for uniformity
	function pit_ecdf!(ax, pit)
		z, lo, hi = pit_ecdf_band(length(pit))
		band!(ax, z, lo, hi; color = (:grey, 0.3))
		lines!(ax, [0, 1], [0, 1]; color = :grey)
		e = ecdf(pit)
		lines!(ax, z, e.(z); color = :black)
		ax
	end
	# randomized LOO-PIT for discrete outcomes (Czado, Gneiting and Held 2009)
	function loo_pit_discrete(yrep, y, w; rng = Xoshiro(1))
		map(eachindex(y)) do i
			lo = sum(w[:, i] .* (yrep[:, i] .< y[i]))
			hi = lo + sum(w[:, i] .* (yrep[:, i] .== y[i]))
			lo + rand(rng) * (hi - lo)
		end
	end
	# marginal PIT: each observation against all posterior predictive draws
	function marginal_pit(y, yrep; rng = Xoshiro(1))
		v = vec(yrep)
		map(y) do yi
			lo = mean(v .< yi)
			hi = lo + mean(v .== yi)
			lo + rand(rng) * (hi - lo)
		end
	end
	# data and 3 replicated datasets
	function ppc_hist(post, y; title = "")
		yrep = draws_of(post, "y_rep", length(y))
		f = Figure(; size = (1000, 230))
		Label(f[0, 1:4], title)
		for (k, (v, l)) in enumerate([(y, "y"), [(yrep[s, :], "yrep $s") for s in (1, 1000, 2000)]...])
			ax = Axis(f[1, k]; title = l, xticks = [0, 10, 20, 28])
			hideydecorations!(ax)
			hist!(ax, v; bins = -0.5:1:28.5, color = k == 1 ? :darkblue : :lightblue)
		end
		f
	end
	# observed counts of each value and the median and 90% interval of the replicated counts
	function ppc_bars!(ax, post, y)
		yrep = round.(Int, draws_of(post, "y_rep", length(y)))
		counts = [count(==(v), r) for r in eachrow(yrep), v in 0:28]
		barplot!(ax, 0:28, [count(==(v), y) for v in 0:28]; color = :lightblue, label = "y")
		rangebars!(ax, 0:28, [quantile(c, 0.05) for c in eachcol(counts)], [quantile(c, 0.95) for c in eachcol(counts)]; color = :darkblue)
		scatter!(ax, 0:28, [median(c) for c in eachcol(counts)]; color = :darkblue, markersize = 6, label = "yrep")
		axislegend(ax; position = :ct)
		ax
	end
end;

# ╔═╡ 7aba0e8a-9d21-412d-bd5e-3ca4ff2396c7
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
	# LOO predictive probability of y > th
	loo_prob(post, w, th, n) = min.(vec(sum(w .* (draws_of(post, "y_rep", n) .> th); dims = 1)), 1)
end;

# ╔═╡ 3da1bb7f-7d40-4c46-baaa-cae7674c0831
begin
	# power-scaling sensitivity (Section 8.5): change of the posterior mean of x between α = 0.8 and
	# α = 1.25 in posterior sds, for power scaling the prior and the likelihood
	function powerscale_shift(x, lprior, loglik)
		shift(lr) = (sum(importance_weights(0.25 .* lr)[1] .* x) - sum(importance_weights(-0.2 .* lr)[1] .* x)) / std(x)
		ps, ls = shift(lprior), shift(loglik)
		(prior = round(ps; digits = 3), likelihood = round(ls; digits = 3),
		 diagnosis = abs(ps) > 0.1 && abs(ls) > 0.1 ? "possible prior-data conflict" : abs(ps) > 0.1 ? "prior sensitive" : "-")
	end
	function powerscale_table(post, vars, N)
		ll = vec(sum(draws_of(post, "log_lik", N); dims = 2))
		DataFrame([(variable = v, powerscale_shift(post[:, v], post.lprior, ll)...) for v in vars])
	end
end;

# ╔═╡ 38515d63-3ce8-4600-ab9c-86074fb1edbb
begin
	d1 = design(cu_df)
	# the models of the question that started the case study
	data_normal = cu_data(cu_df, d1.X; family = 1, prior_int_mean = 14.0, prior_int_sd = 1.5, prior_b_sd = 11.0, prior_sd_family = 1, prior_sd_loc = 1.0, prior_sd_scale = 2.0)
	data_binomial = cu_data(cu_df, d1.X; family = 2, prior_int_mean = 0.0, prior_int_sd = 1.5, prior_b_sd = 1.0, prior_sd_family = 1, prior_sd_loc = 0.0, prior_sd_scale = 2.0)
	fit_normal = fit_cu(data_normal)
	fit_binomial = fit_cu(data_binomial)
end;

# ╔═╡ 4d2488af-95e7-4071-981e-4a2ada29eaf2
md" ### Model checking of the binomial and normal models"

# ╔═╡ ef1a2da8-c42d-44a4-9b5e-57e16ee46077
ppc_hist(fit_binomial, cu_df.cu; title = "Figure 18.3a: binomial model, data and replicated data")

# ╔═╡ 47308229-fb26-4639-b157-e98893478fc0
begin
	N = nrow(cu_df)
	# LOO-PIT with PSIS weights, randomized for the discrete outcome
	loo_pit_of(post) = loo_pit_discrete(draws_of(post, "y_rep", N), cu_df.cu, psis_weights(draws_of(post, "log_lik", N))[1])
	let f = Figure(; size = (1000, 400))
		ppc_bars!(Axis(f[1, 1]; title = "Figure 18.3b: binomial, marginal counts", xticks = [0, 10, 20, 28]), fit_binomial, cu_df.cu)
		pit_ecdf!(Axis(f[1, 2]; title = "Figure 18.3c: binomial, LOO-PIT", xlabel = "LOO-PIT", ylabel = "ECDF", aspect = 1), loo_pit_of(fit_binomial))
		f
	end
end

# ╔═╡ 57212ba8-7fac-44e5-953c-b8e32696d828
md"
The binomial model predicts too few 0s and 28s, and the S-shaped LOO-PIT ECDF (too many PIT values near 0 and 1) shows that its predictive distributions are too narrow: the varying intercept does not capture the overdispersion.
"

# ╔═╡ 6d723090-dc1c-4970-81ca-d1df1cde64fa
ppc_hist(fit_normal, cu_df.cu; title = "Figure 18.4a: normal model, data and replicated data")

# ╔═╡ c2c0a8f4-6113-4d39-9604-9a94988579be
let f = Figure(; size = (1000, 400))
	pit_ecdf!(Axis(f[1, 1]; title = "Figure 18.4b: normal, LOO-PIT", xlabel = "LOO-PIT", ylabel = "ECDF", aspect = 1), loo_pit_of(fit_normal))
	pit_ecdf!(Axis(f[1, 2]; title = "Normal, marginal posterior PIT", xlabel = "Marginal posterior PIT", ylabel = "ECDF", aspect = 1),
		marginal_pit(cu_df.cu, draws_of(fit_normal, "y_rep", N)))
	f
end

# ╔═╡ 810ce994-e4bb-4a71-8e73-66b3e4753543
md"
The normal model predicts values below 0 and above 28, and looks even less like the data, but it gives more probability to 0 and 28 than the binomial, which is why it wins the LOO comparison. Its LOO-PIT ECDF shows too few values near 0.5 while the miscalibration at the two ends partly cancels; the marginal PIT shows the miscalibration clearly.

### Beta-binomial model

The beta-binomial is an overdispersed binomial, with ``\text{logit}(\mu)`` linear and a precision ``\phi`` (``\text{gamma}(0.01, 0.01)`` prior, the `brms` default); the other priors are those of the binomial model.
"

# ╔═╡ 8458fc8c-72d9-4919-ae97-08d27544a910
begin
	data_bb = merge(data_binomial, (family = 3,))
	fit_bb = fit_cu(data_bb)
	# observations with Pareto k > 0.7 are refitted without them (the book uses moment matching)
	loo_n = loo_reloo(fit_normal, data_normal)
	loo_b = loo_reloo(fit_binomial, data_binomial; reloo = false)
	loo_bb = loo_reloo(fit_bb, data_bb)
	(refits = (normal = loo_n.refits, betabinomial = loo_bb.refits), binomial_high_k = loo_b.high_k,
	 comparison = loo_compare(["fit_betabinomial" => loo_bb.loos, "fit_normal" => loo_n.loos, "fit_binomial" => loo_b.loos]))
end

# ╔═╡ 2399681a-95bf-488b-b681-e21a1396b6db
md"
The book: fit_normal ``-538.5`` (se 33.5) relative to the beta-binomial. The difference is so large that the remaining high Pareto ``k`` values of the binomial model do not matter.
"

# ╔═╡ c1f33cb5-47c6-4a58-baa1-a5105413b0fd
ppc_hist(fit_bb, cu_df.cu; title = "Figure 18.5a: beta-binomial model, data and replicated data")

# ╔═╡ a21a3a6a-ca64-4560-8caf-b467e28d0ca0
let f = Figure(; size = (1000, 400))
	ppc_bars!(Axis(f[1, 1]; title = "Beta-binomial, marginal counts", xticks = [0, 10, 20, 28]), fit_bb, cu_df.cu)
	pit_ecdf!(Axis(f[1, 2]; title = "Figure 18.5b: beta-binomial, LOO-PIT", xlabel = "LOO-PIT", ylabel = "ECDF", aspect = 1), loo_pit_of(fit_bb))
	f
end

# ╔═╡ cfcd9a21-c475-49b7-8dbc-5f63542fef70
md"
The replicated data look like the data and the LOO-PIT is well calibrated. PIT values computed in-sample, from the posterior predictive distribution instead of the LOO predictive distribution, show the effect of using the data twice: too many values near 0.5.
"

# ╔═╡ 897fca57-c4c4-4809-86a5-cd3c4454d999
let f = Figure(; size = (500, 420))
	w_post = fill(1 / nrow(fit_bb), nrow(fit_bb), N)
	pit_ecdf!(Axis(f[1, 1]; title = "Beta-binomial, in-sample PIT", xlabel = "PIT", ylabel = "ECDF", aspect = 1),
		loo_pit_discrete(draws_of(fit_bb, "y_rep", N), cu_df.cu, w_post))
	f
end

# ╔═╡ e4bd7faa-95bb-4bf2-980f-ad87a49c9831
md" #### Figure 18.6: reliability diagrams for the LOO predictive probabilities of a nonzero count and of 28 days, beta-binomial model."

# ╔═╡ abe32643-1509-498b-8e9a-c758e3e61a2f
let w = psis_weights(draws_of(fit_bb, "log_lik", N))[1]
	f = Figure(; size = (1000, 480))
	reliability_diagram!(Axis(f[1, 1]; xlabel = "Predicted probability of non-zero", ylabel = "Conditional event probabilities", aspect = 1),
		loo_prob(fit_bb, w, 0, N), cu_df.cu .> 0)
	reliability_diagram!(Axis(f[1, 2]; xlabel = "Predicted probability of 28", ylabel = "Conditional event probabilities", aspect = 1),
		loo_prob(fit_bb, w, 27, N), cu_df.cu .> 27)
	f
end

# ╔═╡ a1219530-6397-4e33-8f84-c56db4f9f69c
md"
The recalibrated probabilities (red) stay mostly within the 90% consistency band (blue): the predicted probabilities of 0 and 28 are reasonably well calibrated, and there is no need for zero or 28 inflation.

### Prior sensitivity

#### Figure 18.7: power-scaling sensitivity of the beta-binomial model.

Change of the posterior mean between ``\alpha = 0.8`` and ``\alpha = 1.25`` in posterior sds (a simpler measure than `priorsense`'s cumulative Jensen-Shannon distance; see notebook 08.05).
"

# ╔═╡ f64d3708-0f9b-4201-b75b-d27ecdf7c144
begin
	ps_vars = ["b_Intercept"; ["b.$p" for p in 1:7]; "sd_id.1"; "phi.1"; "Intercept"]
	insertcols!(powerscale_table(fit_bb, ps_vars, N), 2, :coefficient => ["Intercept"; d1.names; "sd(Intercept)"; "phi"; "Intercept (centered)"])
end

# ╔═╡ 39cb711b-51a1-48e3-8eb9-47b6490e838f
md"
As in the book, all parameters show potential prior-likelihood conflict (in the CmdStan notebook the last interaction shows only prior sensitivity; here its prior shift is 0.27); it is strongest for the intercept, the week effects, ``\sigma_{id}`` and ``\phi``. The priors are narrow, so we try wider ones: ``\text{normal}(0, 3)`` for the intercept, the coefficients and the standard deviation.
"

# ╔═╡ e18c11a2-204a-4607-9112-a6a41fa31850
begin
	data_bb2 = merge(data_bb, (prior_int_sd = 3.0, prior_b_sd = 3.0, prior_sd_family = 2, prior_sd_scale = 3.0))
	fit_bb2 = fit_cu(data_bb2)
	insertcols!(powerscale_table(fit_bb2, ps_vars, N), 2, :coefficient => ["Intercept"; d1.names; "sd(Intercept)"; "phi"; "Intercept (centered)"])
end

# ╔═╡ 74b63f3e-6572-41a8-8f12-82f95f09c5dc
begin
	loo_bb2 = loo_reloo(fit_bb2, data_bb2)
	loo_compare(["fit_betabinomial" => loo_bb.loos, "fit_betabinomial2" => loo_bb2.loos])
end

# ╔═╡ c6d3ff68-6304-4ba0-a905-658bcf389177
md"
With the wider priors the prior sensitivity is gone, except a small one for ``\phi`` with this measure (the book finds none), and the predictive performance is slightly better, although the difference is too small to matter.
"

# ╔═╡ 83fac92c-f06a-49f8-b7fa-1781897a00df
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl for every model of this notebook (not for the leave-one-out refits), and both posteriors side by side: the parameters, `b_Intercept` and `lprior`. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 91b5cddb-0623-4b59-8cd6-d641c7b8fdc2
stan_cannabis_use = "
data {
  int<lower=1> N;
  int<lower=0> P;
  matrix[N, P] X;                      // predictors, without the intercept
  array[N] int<lower=0> y;             // days of cannabis use
  array[N] int<lower=0> trials;        // days asked about
  int<lower=1, upper=3> family;        // 1 normal, 2 binomial, 3 beta-binomial
  vector[N] y_real;                    // the outcome for the normal model (possibly scaled)
  int<lower=0, upper=1> varying;       // varying intercept per person
  int<lower=1> J;
  array[N] int<lower=1, upper=J> id;
  real prior_int_mean;
  real<lower=0> prior_int_sd;
  real<lower=0> prior_b_sd;
  int<lower=1, upper=3> prior_sd_family;  // half Cauchy(loc, scale), half normal(0, scale), half t3(0, scale)
  real prior_sd_loc;
  real<lower=0> prior_sd_scale;
  real<lower=0> prior_sigma_scale;     // half t3(0, scale), the brms default
  vector<lower=0, upper=1>[N] w;       // 0 leaves an observation out of the likelihood
}
transformed data {
  // center the predictors as brms does: the prior on Intercept is for the centered predictors
  row_vector[P] means_X;
  matrix[N, P] Xc;
  for (p in 1:P) {
    means_X[p] = mean(X[:, p]);
    Xc[:, p] = X[:, p] - means_X[p];
  }
}
parameters {
  real Intercept;
  vector[P] b;
  array[family == 1 ? 1 : 0] real<lower=0> sigma;
  array[family == 3 ? 1 : 0] real<lower=0> phi;
  array[varying] real<lower=0> sd_id;
  vector[varying * J] z;
}
transformed parameters {
  vector[N] eta = Intercept + Xc * b;
  real lprior = normal_lpdf(Intercept | prior_int_mean, prior_int_sd) + normal_lpdf(b | 0, prior_b_sd);
  if (varying) {
    eta += sd_id[1] * z[id];
    if (prior_sd_family == 1) lprior += cauchy_lpdf(sd_id[1] | prior_sd_loc, prior_sd_scale);
    else if (prior_sd_family == 2) lprior += normal_lpdf(sd_id[1] | 0, prior_sd_scale);
    else lprior += student_t_lpdf(sd_id[1] | 3, 0, prior_sd_scale);
  }
  if (family == 1) lprior += student_t_lpdf(sigma[1] | 3, 0, prior_sigma_scale);
  if (family == 3) lprior += gamma_lpdf(phi[1] | 0.01, 0.01);
}
model {
  target += lprior;
  z ~ std_normal();
  for (n in 1:N) {
    if (w[n] > 0) {
      if (family == 1) target += normal_lpdf(y_real[n] | eta[n], sigma[1]);
      else if (family == 2) target += binomial_logit_lpmf(y[n] | trials[n], eta[n]);
      else target += beta_binomial_lpmf(y[n] | trials[n], inv_logit(eta[n]) * phi[1], (1 - inv_logit(eta[n])) * phi[1]);
    }
  }
}
generated quantities {
  real b_Intercept = Intercept - means_X * b;   // intercept for the uncentered predictors
  vector[N] log_lik;
  array[N] real y_rep;
  for (n in 1:N) {
    if (family == 1) {
      log_lik[n] = normal_lpdf(y_real[n] | eta[n], sigma[1]);
      y_rep[n] = normal_rng(eta[n], sigma[1]);
    } else if (family == 2) {
      log_lik[n] = binomial_logit_lpmf(y[n] | trials[n], eta[n]);
      y_rep[n] = binomial_rng(trials[n], inv_logit(eta[n]));
    } else {
      real mu = inv_logit(eta[n]);
      log_lik[n] = beta_binomial_lpmf(y[n] | trials[n], mu * phi[1], (1 - mu) * phi[1]);
      y_rep[n] = beta_binomial_rng(trials[n], mu * phi[1], (1 - mu) * phi[1]);
    }
  }
}
";

# ╔═╡ c864e29e-4eee-4494-9552-94c7b7f398ad
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ d23392e5-3e59-469e-b5de-8ff16af2aae2
if compare_stan
	using CmdStan
end

# ╔═╡ 89e9987c-4e63-476c-84f1-27d15a041798
stan_params = [:Intercept, :b, :sigma, :phi, :sd_id, :z, :b_Intercept, :lprior];

# ╔═╡ ca82e547-3ecb-43df-a880-1bbb03ce0e94
if compare_stan
	res_fit_normal = compare_with_stan("fit_normal", stan_cannabis_use, data_normal, fit_normal; seed = 1234, params = stan_params)
	res_fit_normal.comparison
end

# ╔═╡ 59eae74a-c4a6-4b23-a65f-d8cb3ae6b723
if compare_stan
	res_fit_binomial = compare_with_stan("fit_binomial", stan_cannabis_use, data_binomial, fit_binomial; seed = 1234, params = stan_params)
	res_fit_binomial.comparison
end

# ╔═╡ f677671e-0a7f-4c27-b963-6457a0638b4d
if compare_stan
	res_fit_betabinomial = compare_with_stan("fit_betabinomial", stan_cannabis_use, data_bb, fit_bb; seed = 1234, params = stan_params)
	res_fit_betabinomial.comparison
end

# ╔═╡ 4e9576c8-19bf-4372-9ad2-6b0feb518d4c
if compare_stan
	res_fit_betabinomial2 = compare_with_stan("fit_betabinomial2", stan_cannabis_use, data_bb2, fit_bb2; seed = 1234, params = stan_params)
	res_fit_betabinomial2.comparison
end

# ╔═╡ b70b68bb-b720-48f0-91c1-4652b4e4a5c4
if compare_stan
	stan_comparison = vcat(res_fit_normal.comparison, res_fit_binomial.comparison, res_fit_betabinomial.comparison, res_fit_betabinomial2.comparison; cols = :union)
	(largest_abs_z = maximum(abs, stan_comparison.z), parameter = stan_comparison[argmax(abs.(stan_comparison.z)), [:model, :parameters]])
end

# ╔═╡ 32192c6d-0a4f-431b-91d5-822404e3b277
md"
###### The means agree within 0.1 posterior sd (``|z| < 0.1``) for the normal and beta-binomial models. For the binomial model, `sd_id.1` (``|z|`` 0.12) and some of the 128 person effects `z` (largest ``|z|`` about 0.14) differ a little more: in that model the data determine ``\text{Intercept} + \text{sd}_{id} z_j`` much better than its parts, so the non-centered `Intercept` and `z` are strongly correlated and their bulk ESS is only about 80-300 of 4000 draws, in Stan's fit as well (see notebook 18.01). With such ESS on both sides, the Monte Carlo error of ``z`` is about 0.1.
"

# ╔═╡ 1ed36936-8931-4dbf-90ef-dbe6aa3f38f4
md"
###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another; the first run of a model includes Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`), and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable).
"

# ╔═╡ fa38a091-6914-4b41-90e4-bcc3fb0747c6
if compare_stan
	stan_timing = DataFrame([res_fit_normal.timing, res_fit_binomial.timing, res_fit_betabinomial.timing, res_fit_betabinomial2.timing])
end

# ╔═╡ Cell order:
# ╠═9ea2c39e-bc27-40ca-899a-07eae2622398
# ╠═73841363-38bb-4a4f-acd6-ca1e1275d0ca
# ╠═18185fc3-2090-4f42-a456-f96ae7bedfb6
# ╟─190b2bef-afa2-4419-bb9f-521175d7fdea
# ╟─441f2c79-6493-4a70-a04f-5bc27ba747b9
# ╠═95fc0221-b044-4cef-997e-b2385058aff0
# ╟─505d4974-47f4-403d-aced-c002734e5201
# ╠═28bc85f3-ef8e-448d-b573-e6a3fc81c06a
# ╟─f8f43804-a956-4c3a-a551-9352ca08fb1e
# ╟─d2e54439-93d9-4188-a4b0-b5f19bd14935
# ╠═0359c3c9-1cd0-49e7-9117-8e980249819c
# ╠═317c0d23-bbbd-4a1c-8ded-aef2769de9fc
# ╠═302e0989-7785-4ae2-bece-f9c466a15246
# ╠═0a9009f6-99a1-493b-8d2b-112c335f6d73
# ╠═7aba0e8a-9d21-412d-bd5e-3ca4ff2396c7
# ╠═3da1bb7f-7d40-4c46-baaa-cae7674c0831
# ╠═38515d63-3ce8-4600-ab9c-86074fb1edbb
# ╟─4d2488af-95e7-4071-981e-4a2ada29eaf2
# ╠═ef1a2da8-c42d-44a4-9b5e-57e16ee46077
# ╠═47308229-fb26-4639-b157-e98893478fc0
# ╟─57212ba8-7fac-44e5-953c-b8e32696d828
# ╠═6d723090-dc1c-4970-81ca-d1df1cde64fa
# ╠═c2c0a8f4-6113-4d39-9604-9a94988579be
# ╟─810ce994-e4bb-4a71-8e73-66b3e4753543
# ╠═8458fc8c-72d9-4919-ae97-08d27544a910
# ╟─2399681a-95bf-488b-b681-e21a1396b6db
# ╠═c1f33cb5-47c6-4a58-baa1-a5105413b0fd
# ╠═a21a3a6a-ca64-4560-8caf-b467e28d0ca0
# ╟─cfcd9a21-c475-49b7-8dbc-5f63542fef70
# ╠═897fca57-c4c4-4809-86a5-cd3c4454d999
# ╟─e4bd7faa-95bb-4bf2-980f-ad87a49c9831
# ╠═abe32643-1509-498b-8e9a-c758e3e61a2f
# ╟─a1219530-6397-4e33-8f84-c56db4f9f69c
# ╠═f64d3708-0f9b-4201-b75b-d27ecdf7c144
# ╟─39cb711b-51a1-48e3-8eb9-47b6490e838f
# ╠═e18c11a2-204a-4607-9112-a6a41fa31850
# ╠═74b63f3e-6572-41a8-8f12-82f95f09c5dc
# ╟─c6d3ff68-6304-4ba0-a905-658bcf389177
# ╟─83fac92c-f06a-49f8-b7fa-1781897a00df
# ╠═91b5cddb-0623-4b59-8cd6-d641c7b8fdc2
# ╠═c864e29e-4eee-4494-9552-94c7b7f398ad
# ╠═d23392e5-3e59-469e-b5de-8ff16af2aae2
# ╠═89e9987c-4e63-476c-84f1-27d15a041798
# ╠═ca82e547-3ecb-43df-a880-1bbb03ce0e94
# ╠═59eae74a-c4a6-4b23-a65f-d8cb3ae6b723
# ╠═f677671e-0a7f-4c27-b963-6457a0638b4d
# ╠═4e9576c8-19bf-4372-9ad2-6b0feb518d4c
# ╠═b70b68bb-b720-48f0-91c1-4652b4e4a5c4
# ╟─32192c6d-0a4f-431b-91d5-822404e3b277
# ╟─1ed36936-8931-4dbf-90ef-dbe6aa3f38f4
# ╠═fa38a091-6914-4b41-90e4-bcc3fb0747c6
