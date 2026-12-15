### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ a0697e79-eeed-46b8-a214-314f992478c3
using Pkg

# ╔═╡ f6b98b81-52cb-43e7-842b-93f101b77fa6
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ f50452e7-4a2f-4c32-b9f1-c030a67bc6d3
begin
	using CairoMakie
	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ d3462bce-08df-40de-9ba9-5a5b6ddc4463
md" ## Chapter 18.3 - Predictive model checking and comparison, a clinical trial: model refinement and inference for the treatment effect."

# ╔═╡ a992118e-2e9e-4537-996f-3ce984e69ff9
md" ##### Set page layout for notebook."

# ╔═╡ d94552dc-1555-474b-8051-b051e84f89c6
notebook_layout()

# ╔═╡ c007cabc-0617-4960-be9d-9f407b129edd
md"""
Section 18.2 (model refinement) and Section 18.3 of the book: the baseline measurement becomes a predictor (Figure 18.8), and the treatment effect for a new participant, with (Figures 18.9, 18.10) and without (Figure 18.11) the aleatoric uncertainty; the prior sensitivity of the treatment effect (Section 18.4).
"""

# ╔═╡ 63e0037e-400c-4dd5-9546-385e76963feb
begin
	cu_all = CSV.read(bw_datadir("nabiximols", "nabiximols.csv"), DataFrame)
	cu_df = dropmissing(cu_all, :cu)          # rows with missing cu are not used by the models
	ids = unique(cu_df.id)
	(rows = nrow(cu_df), participants = length(ids), missing_removed = nrow(cu_all) - nrow(cu_df))
end

# ╔═╡ 1d4b7e38-87d2-4042-be9f-35dedb669e98
md"
All models are fitted with one DynamicHMC.jl model, the translation of the one Stan program of the CmdStan notebook, in place of the `brms` formulas of the book: a normal, binomial or beta-binomial (logit link) data model, an optional varying intercept per participant, and priors as data. As in `brms`, the predictors are centered, the prior for `Intercept` is for the centered predictors, and `b_Intercept` is the intercept for the original predictors. As the Stan program, it gives the log prior density `lprior`, the pointwise log likelihood `log_lik` and replicated data `y_rep`; `w` can leave observations out of the likelihood for exact leave-one-out refits. Those refits run 2 chains of 500 draws after a shorter warmup, started at the posterior means of the full-data fit (the CmdStan notebook runs 4 chains of 1000 draws for them, like all its fits).
"

# ╔═╡ c26b1f2d-c829-4fce-85f3-a104f6c4b218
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

# ╔═╡ 29587844-e02f-453b-b11d-937e4d2f6e89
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

# ╔═╡ d5a6084b-c1df-44cd-a68f-67054173fd3e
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

# ╔═╡ 1d082505-8232-42af-8cbf-374e7b21ace9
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

# ╔═╡ d32916d7-6a89-4a72-8b33-38b988605437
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

# ╔═╡ e8907e79-4d5f-4062-8daf-0e44eb2e94c4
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

# ╔═╡ 4af9706a-1d7a-4b0f-ad29-7ed3a395f211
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

# ╔═╡ f6c75b9d-40e7-4bad-a394-bbbf6876115b
md"
### Model refinement

The earlier models let the group affect the outcome at week 0, before the treatment. As in the published analysis, the week 0 count becomes a pre-treatment predictor: `cu ~ group*week + cu_baseline + (1 | id)` for weeks 4, 8 and 12, with ``\text{normal}(0, 3)`` priors on the intercept and the coefficients (and the `brms` default half-``t_3(0, 2.5)`` for the standard deviation).
"

# ╔═╡ bc5735f0-b309-4506-b3bd-7db408ca8734
begin
	# week 0 becomes a pre-treatment covariate cu_baseline
	cu_df_b = filter(:week => !=(0), cu_df)
	cu_df_b.cu_baseline = [only(cu_df.cu[(cu_df.id .== i) .& (cu_df.week .== 0)]) for i in cu_df_b.id]
	N_b = nrow(cu_df_b)
	d2b = design(cu_df_b; extra = ["cu_baseline"])
	data_bb2b = cu_data(cu_df_b, d2b.X)
	fit_bb2b = fit_cu(data_bb2b)
	(rows = N_b, coefficients = d2b.names)
end

# ╔═╡ 2b4cace7-29ee-41e4-842d-8e349d667b0a
begin
	d1 = design(cu_df)
	data_bb2 = cu_data(cu_df, d1.X; prior_sd_family = 2, prior_sd_scale = 3.0)
	fit_bb2 = fit_cu(data_bb2)
	loo_bb2 = loo_reloo(fit_bb2, data_bb2)
	loo_bb2b = loo_reloo(fit_bb2b, data_bb2b)
	# the earlier model's pointwise elpds without week 0, same rows and order as cu_df_b
	loos_bb2_post = loo_bb2.loos[cu_df.week .!= 0]
	(refits = (bb2 = loo_bb2.refits, bb2b = loo_bb2b.refits),
	 comparison = loo_compare(["fit_betabinomial2b" => loo_bb2b.loos, "fit_betabinomial2" => loos_bb2_post]))
end

# ╔═╡ a9811118-1873-40f9-9fdc-7e838d1cde8a
md"
The book: fit_betabinomial2 ``-34.3`` (se 9.9). The new model is clearly better. Its estimated overdispersion is smaller (larger ``\phi``):
"

# ╔═╡ 1b2660b3-f090-403d-987d-2a230c479f72
DataFrame([(model = m, phi_mean = mean(p[:, "phi.1"]), phi_q05 = quantile(p[:, "phi.1"], 0.05), phi_q95 = quantile(p[:, "phi.1"], 0.95))
	for (m, p) in ["fit_betabinomial2" => fit_bb2, "fit_betabinomial2b" => fit_bb2b]])

# ╔═╡ 135bd10b-e02e-4b2c-8cc7-d6f0c0af814b
let f = Figure(; size = (1000, 400))
	ppc_bars!(Axis(f[1, 1]; title = "fit_betabinomial2b, marginal counts", xticks = [0, 10, 20, 28]), fit_bb2b, cu_df_b.cu)
	w = psis_weights(draws_of(fit_bb2b, "log_lik", N_b))[1]
	pit_ecdf!(Axis(f[1, 2]; title = "fit_betabinomial2b, LOO-PIT", xlabel = "LOO-PIT", ylabel = "ECDF", aspect = 1),
		loo_pit_discrete(draws_of(fit_bb2b, "y_rep", N_b), cu_df_b.cu, w))
	f
end

# ╔═╡ e4e2fa31-567f-4197-bf99-3d08ad3fda3d
md" #### Figure 18.8: reliability diagrams for the model with the baseline as a predictor."

# ╔═╡ 07a595d9-1e07-42d2-9378-337ac5303eed
let w = psis_weights(draws_of(fit_bb2b, "log_lik", N_b))[1]
	f = Figure(; size = (1000, 480))
	reliability_diagram!(Axis(f[1, 1]; xlabel = "Predicted probability of non-zero", ylabel = "Conditional event probabilities", aspect = 1),
		loo_prob(fit_bb2b, w, 0, N_b), cu_df_b.cu .> 0)
	reliability_diagram!(Axis(f[1, 2]; xlabel = "Predicted probability of 28", ylabel = "Conditional event probabilities", aspect = 1),
		loo_prob(fit_bb2b, w, 27, N_b), cu_df_b.cu .> 27)
	f
end

# ╔═╡ 75667f36-685a-430b-a05f-3d1f906feaad
md"
The predicted probabilities have a wider range than with the earlier model, and the recalibration line stays almost completely within the band.

### Inference for the treatment effect

The treatment enters through an interaction, so one coefficient does not tell whether it helps. Instead we predict cu for a new participant with `cu_baseline = 28` (the median), in either group. The posterior predictive distribution includes the aleatoric uncertainty: a new varying intercept (drawn here from the normal population distribution; `brms`'s default instead resamples the existing participants' intercepts) and the beta-binomial variation. For the difference between the groups, the same new participant is compared in both: the varying intercept is shared, the beta-binomial draws are not.
"

# ╔═╡ 8c13a918-f46e-4cc9-b08f-124d266ad066
begin
	# predictors of a new participant with cu_baseline = 28, in the order of the design matrix
	function new_x(names, group, week)
		map(names) do nm
			nm == "group" ? Float64(group == "nabiximols") :
			nm == "cu_baseline" ? 28.0 :
			startswith(nm, "group:week") ? Float64(group == "nabiximols" && nm == "group:week$week") :
			startswith(nm, "week") ? Float64(nm == "week$week") : error(nm)
		end
	end
	# linear predictor for a new participant without the varying intercept
	eta_new(post, names, group, week) = post.b_Intercept .+ draws_of(post, "b", length(names)) * new_x(names, group, week)
	# expected cu (epistemic uncertainty only) and predicted cu (with a new varying intercept and the beta-binomial)
	epred_new(post, names, group, week; trials = 28) = trials .* logistic.(eta_new(post, names, group, week))
	# a new participant's varying intercept, one per draw, shared by the two counterfactual groups
	new_intercepts(post; rng = Xoshiro(1)) = post[:, "sd_id.1"] .* randn(rng, nrow(post))
	function pred_new(post, names, group, week, u; trials = 28, rng = Xoshiro(1))
		mu = logistic.(eta_new(post, names, group, week) .+ u)
		[rand(rng, BetaBinomial(trials, m * phi, (1 - m) * phi)) for (m, phi) in zip(mu, post[:, "phi.1"])]
	end
end;

# ╔═╡ e3cf58e5-3caa-4f0f-8b9b-862bde811023
md" #### Figure 18.9: posterior predictive distribution of cu for a new participant, and the difference nabiximols - placebo."

# ╔═╡ 6341803f-9a1f-4df7-af23-017c9ef6d856
begin
	u_new = new_intercepts(fit_bb2b)
	pred_diff(wk) = pred_new(fit_bb2b, d2b.names, "nabiximols", wk, u_new; rng = Xoshiro(2)) .- pred_new(fit_bb2b, d2b.names, "placebo", wk, u_new; rng = Xoshiro(3))
	f = Figure(; size = (1000, 560))
	for (r, g) in enumerate(["placebo", "nabiximols"]), (c, wk) in enumerate([4, 8, 12])
		ax = Axis(f[r, c]; title = r == 1 ? "week: $wk" : "", ylabel = c == 1 ? g : "", xticks = [0, 10, 20, 28])
		hideydecorations!(ax; label = false)
		hist!(ax, pred_new(fit_bb2b, d2b.names, g, wk, u_new); bins = -0.5:1:28.5, color = :steelblue)
	end
	for (c, wk) in enumerate([4, 8, 12])
		diff = pred_diff(wk)
		ax = Axis(f[3, c]; xlabel = "Difference in cu, nabiximols - placebo")
		hideydecorations!(ax)
		hist!(ax, diff; bins = -28.5:1:28.5, color = :steelblue)
		vlines!(ax, 0; color = (:red, 0.4), linewidth = 2)
	end
	f
end

# ╔═╡ ff66a590-10d2-45cc-8707-2b8a73a8b911
DataFrame([(week = wk, p_smaller = mean(d .< 0), p_equal = mean(d .== 0), p_not_larger = mean(d .<= 0)) for wk in (4, 8, 12) for d in [pred_diff(wk)]])

# ╔═╡ d911b80f-34c9-474c-9ded-db83018aea48
md"
The difference is largest at week 12. The book reports a 90% probability of smaller cu with nabiximols for a new individual; that matches the probability of a count that is not larger, ``P(\text{diff} \le 0) \approx 0.9``. Strictly smaller is much less likely, because a participant who uses cannabis on all 28 days (or none) is likely to do so in both groups: many differences are exactly 0. With 4000 draws, a histogram with bins of width 1 shows the spike at 0; the book compares dot plots, two kernel density estimates and a histogram for this (Figure 18.10). A default kernel density estimate oversmooths the spike:
"

# ╔═╡ e9911a6c-ff96-470a-8e45-08445cf45d49
let
	diff = pred_diff(12)
	f = Figure(; size = (1000, 300))
	ax1 = Axis(f[1, 1]; title = "KDE, default bandwidth")
	d = kde(Float64.(diff))
	band!(ax1, d.x, zero(d.density), d.density; color = :steelblue)
	ax2 = Axis(f[1, 2]; title = "KDE, bandwidth 0.5")
	d = kde(Float64.(diff); bandwidth = 0.5)
	band!(ax2, d.x, zero(d.density), d.density; color = :steelblue)
	ax3 = Axis(f[1, 3]; title = "Histogram, bins of width 1")
	hist!(ax3, diff; bins = -28.5:1:28.5, color = :steelblue)
	for ax in (ax1, ax2, ax3)
		hideydecorations!(ax)
		vlines!(ax, 0; color = (:red, 0.4), linewidth = 2)
		xlims!(ax, -28, 28)
	end
	Label(f[2, 1:3], "Difference in cu given placebo vs nabiximols, week 12")
	f
end

# ╔═╡ 4f9f53b4-67c4-4552-87b0-f23770faa4de
md" #### Figure 18.11: the expected cu for a new participant (epistemic uncertainty only), and the expected difference."

# ╔═╡ 07fc3291-799c-44e0-97b7-26635e47b428
let
	f = Figure(; size = (1000, 600))
	for (r, g) in enumerate(["placebo", "nabiximols"]), (c, wk) in enumerate([4, 8, 12])
		ax = Axis(f[r, c]; title = r == 1 ? "week: $wk" : "", ylabel = c == 1 ? g : "", xticks = [0, 10, 20, 28])
		hideydecorations!(ax; label = false)
		hist!(ax, epred_new(fit_bb2b, d2b.names, g, wk); bins = 0:0.25:28, color = :steelblue)
		xlims!(ax, -0.5, 28.5)
	end
	ax = Axis(f[3, 1:3]; xlabel = "Difference in expected cu, nabiximols - placebo", ylabel = "Week", yticks = ([4, 8, 12], ["4", "8", "12"]))
	for wk in (4, 8, 12)
		diff = epred_new(fit_bb2b, d2b.names, "nabiximols", wk) .- epred_new(fit_bb2b, d2b.names, "placebo", wk)
		d = kde(diff)
		band!(ax, d.x, fill(wk, length(d.x)), wk .+ 3 .* d.density ./ maximum(d.density); color = (:steelblue, 0.7))
		rangebars!(ax, [wk], [quantile(diff, 0.05)], [quantile(diff, 0.95)]; direction = :x, color = :black)
	end
	vlines!(ax, 0; color = (:red, 0.4), linewidth = 2)
	f
end

# ╔═╡ 7ac2c475-f9ee-4e01-aa45-79982b3fe264
DataFrame([(week = wk, mean_difference = mean(d), q05 = quantile(d, 0.05), q95 = quantile(d, 0.95), p_smaller_cu = mean(d .< 0))
	for wk in (4, 8, 12) for d in [epred_new(fit_bb2b, d2b.names, "nabiximols", wk) .- epred_new(fit_bb2b, d2b.names, "placebo", wk)]])

# ╔═╡ bfb746af-1255-46ea-affd-700bb95dbfe4
md"
The book: a 99% probability of smaller expected cu with nabiximols at week 12.

### Prior sensitivity of the treatment effects

Power scaling can be applied to any quantity computed from the draws, here the expected treatment effects.
"

# ╔═╡ 14355e49-8c6c-4580-99fd-34123e887500
let ll = vec(sum(draws_of(fit_bb2b, "log_lik", N_b); dims = 2))
	DataFrame([(quantity = "nabiximols - placebo week $wk",
		powerscale_shift(epred_new(fit_bb2b, d2b.names, "nabiximols", wk) .- epred_new(fit_bb2b, d2b.names, "placebo", wk), fit_bb2b.lprior, ll)...)
		for wk in (4, 8, 12)])
end

# ╔═╡ 708f8d3c-5b95-4c02-83b3-e6f5d995a705
md"
The treatment effects are not sensitive to the prior; they are informed by the likelihood.
"

# ╔═╡ 6c555100-fa76-4a0c-a1ad-4bafe62d2b5b
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl for every model of this notebook (not for the leave-one-out refits), and both posteriors side by side: the parameters, `b_Intercept` and `lprior`. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 63c943d2-a9c0-4b68-af88-7c99b27077d4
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

# ╔═╡ 00230eeb-51cc-4546-bac1-eb8aab591a89
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ c56bbfec-1e39-4210-bf13-adae13d06471
if compare_stan
	using CmdStan
end

# ╔═╡ cbf3e229-6861-43c5-8357-b9cc487dd351
stan_params = [:Intercept, :b, :sigma, :phi, :sd_id, :z, :b_Intercept, :lprior];

# ╔═╡ 1a8e5bb9-62ef-4baf-b1a5-637789f48d1b
if compare_stan
	res_fit_betabinomial2b = compare_with_stan("fit_betabinomial2b", stan_cannabis_use, data_bb2b, fit_bb2b; seed = 1234, params = stan_params)
	res_fit_betabinomial2b.comparison
end

# ╔═╡ 60113ae4-30dc-42ee-8ef9-7293eab3fb4f
if compare_stan
	res_fit_betabinomial2 = compare_with_stan("fit_betabinomial2", stan_cannabis_use, data_bb2, fit_bb2; seed = 1234, params = stan_params)
	res_fit_betabinomial2.comparison
end

# ╔═╡ a5452e57-83f8-4f09-b7a8-be6419c5c817
if compare_stan
	stan_comparison = vcat(res_fit_betabinomial2b.comparison, res_fit_betabinomial2.comparison; cols = :union)
	(largest_abs_z = maximum(abs, stan_comparison.z), parameter = stan_comparison[argmax(abs.(stan_comparison.z)), [:model, :parameters]])
end

# ╔═╡ 5954fd41-17aa-4f98-9105-a4126c5443e6
md"
###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another; the first run of a model includes Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`), and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable).
"

# ╔═╡ bc8e0876-f7b1-4a5c-adf9-0a2aaf03c23a
if compare_stan
	stan_timing = DataFrame([res_fit_betabinomial2b.timing, res_fit_betabinomial2.timing])
end

# ╔═╡ Cell order:
# ╠═a0697e79-eeed-46b8-a214-314f992478c3
# ╠═f6b98b81-52cb-43e7-842b-93f101b77fa6
# ╠═f50452e7-4a2f-4c32-b9f1-c030a67bc6d3
# ╟─d3462bce-08df-40de-9ba9-5a5b6ddc4463
# ╟─a992118e-2e9e-4537-996f-3ce984e69ff9
# ╠═d94552dc-1555-474b-8051-b051e84f89c6
# ╟─c007cabc-0617-4960-be9d-9f407b129edd
# ╠═63e0037e-400c-4dd5-9546-385e76963feb
# ╟─1d4b7e38-87d2-4042-be9f-35dedb669e98
# ╟─c26b1f2d-c829-4fce-85f3-a104f6c4b218
# ╠═29587844-e02f-453b-b11d-937e4d2f6e89
# ╠═d5a6084b-c1df-44cd-a68f-67054173fd3e
# ╠═1d082505-8232-42af-8cbf-374e7b21ace9
# ╠═d32916d7-6a89-4a72-8b33-38b988605437
# ╠═e8907e79-4d5f-4062-8daf-0e44eb2e94c4
# ╠═4af9706a-1d7a-4b0f-ad29-7ed3a395f211
# ╟─f6c75b9d-40e7-4bad-a394-bbbf6876115b
# ╠═bc5735f0-b309-4506-b3bd-7db408ca8734
# ╠═2b4cace7-29ee-41e4-842d-8e349d667b0a
# ╟─a9811118-1873-40f9-9fdc-7e838d1cde8a
# ╠═1b2660b3-f090-403d-987d-2a230c479f72
# ╠═135bd10b-e02e-4b2c-8cc7-d6f0c0af814b
# ╟─e4e2fa31-567f-4197-bf99-3d08ad3fda3d
# ╠═07a595d9-1e07-42d2-9378-337ac5303eed
# ╟─75667f36-685a-430b-a05f-3d1f906feaad
# ╠═8c13a918-f46e-4cc9-b08f-124d266ad066
# ╟─e3cf58e5-3caa-4f0f-8b9b-862bde811023
# ╠═6341803f-9a1f-4df7-af23-017c9ef6d856
# ╠═ff66a590-10d2-45cc-8707-2b8a73a8b911
# ╟─d911b80f-34c9-474c-9ded-db83018aea48
# ╠═e9911a6c-ff96-470a-8e45-08445cf45d49
# ╟─4f9f53b4-67c4-4552-87b0-f23770faa4de
# ╠═07fc3291-799c-44e0-97b7-26635e47b428
# ╠═7ac2c475-f9ee-4e01-aa45-79982b3fe264
# ╟─bfb746af-1255-46ea-affd-700bb95dbfe4
# ╠═14355e49-8c6c-4580-99fd-34123e887500
# ╟─708f8d3c-5b95-4c02-83b3-e6f5d995a705
# ╟─6c555100-fa76-4a0c-a1ad-4bafe62d2b5b
# ╠═63c943d2-a9c0-4b68-af88-7c99b27077d4
# ╠═00230eeb-51cc-4546-bac1-eb8aab591a89
# ╠═c56bbfec-1e39-4210-bf13-adae13d06471
# ╠═cbf3e229-6861-43c5-8357-b9cc487dd351
# ╠═1a8e5bb9-62ef-4baf-b1a5-637789f48d1b
# ╠═60113ae4-30dc-42ee-8ef9-7293eab3fb4f
# ╠═a5452e57-83f8-4f09-b7a8-be6419c5c817
# ╟─5954fd41-17aa-4f98-9105-a4126c5443e6
# ╠═bc8e0876-f7b1-4a5c-adf9-0a2aaf03c23a
