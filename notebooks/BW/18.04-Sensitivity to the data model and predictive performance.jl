### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ f65a78f7-98bc-4087-afdf-b99fc07661be
using Pkg

# ╔═╡ edf74435-d207-4bfb-bcba-b1ef5fee70b0
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 634fe3a3-0f73-4f37-bf6b-e89ca6100bec
begin
	using CairoMakie
	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ fdab3b1b-7c82-4390-b246-cf3e82699ca8
md" ## Chapter 18.4 - Predictive model checking and comparison, a clinical trial: sensitivity to the data model and comparing predictive performance."

# ╔═╡ f158520c-0890-4260-8ebb-97bdafc1bce7
md" ##### Set page layout for notebook."

# ╔═╡ 84ddbd38-47d5-4fa4-92c9-99399894a4e3
notebook_layout()

# ╔═╡ 83f11106-f78c-4bde-9bdf-458565f95318
md"""
Sections 18.4 and 18.5 of the book: the treatment effect under normal and beta-binomial models for the 4-week counts and for the 12-week totals (Figure 18.12), and whether the treatment improves predictive performance: log score and absolute error of LOO predictions.
"""

# ╔═╡ 98c74223-1c89-4cd5-8d10-799b49902408
begin
	cu_all = CSV.read(bw_datadir("nabiximols", "nabiximols.csv"), DataFrame)
	cu_df = dropmissing(cu_all, :cu)          # rows with missing cu are not used by the models
	ids = unique(cu_df.id)
	(rows = nrow(cu_df), participants = length(ids), missing_removed = nrow(cu_all) - nrow(cu_df))
end

# ╔═╡ a560e763-5525-484f-b718-cac92ea31bd3
md"
All models are fitted with one DynamicHMC.jl model, the translation of the one Stan program of the CmdStan notebook, in place of the `brms` formulas of the book: a normal, binomial or beta-binomial (logit link) data model, an optional varying intercept per participant, and priors as data. As in `brms`, the predictors are centered, the prior for `Intercept` is for the centered predictors, and `b_Intercept` is the intercept for the original predictors. As the Stan program, it gives the log prior density `lprior`, the pointwise log likelihood `log_lik` and replicated data `y_rep`; `w` can leave observations out of the likelihood for exact leave-one-out refits. Those refits run 2 chains of 500 draws after a shorter warmup, started at the posterior means of the full-data fit (the CmdStan notebook runs 4 chains of 1000 draws for them, like all its fits).
"

# ╔═╡ b75effac-3702-4e8e-a1c2-90b65f4a9e29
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

# ╔═╡ 00f899ba-5398-40b3-9cf9-ae8ada6263b8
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

# ╔═╡ 3e50167a-b886-42cd-a755-909a1658eb4e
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

# ╔═╡ 55da99c2-0397-456c-bc8e-21ce834f98a9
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

# ╔═╡ cc5daf6d-3c86-4309-8979-eb1a905d3cf5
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

# ╔═╡ d7560fd7-99a0-438e-828b-f7ed388f5351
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

# ╔═╡ d121de5a-099f-40d7-8d62-2484448c9bf5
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

# ╔═╡ e6986ed9-7661-45ff-8b2e-70070a6901c5
md"
### Normal model for the 4-week counts

`cu ~ group*week + cu_baseline + (1 | id)` with a normal data model and the same priors.
"

# ╔═╡ 7a8b8921-f34a-4ecc-929c-ff46890efccc
begin
	data_n2b = cu_data(cu_df_b, d2b.X; family = 1, prior_sd_scale = brms_scale(cu_df_b.cu))
	fit_n2b = fit_cu(data_n2b)
	loo_n2b = loo_reloo(fit_n2b, data_n2b)
	loo_bb2b = loo_reloo(fit_bb2b, data_bb2b)
	loo_compare(["fit_betabinomial2b" => loo_bb2b.loos, "fit_normal2b" => loo_n2b.loos])
end

# ╔═╡ 4fdc9125-d223-441f-8408-9e05077c7df0
md"
The book: fit_normal2b ``-269.4`` (se 23.6). The normal model is also miscalibrated:
"

# ╔═╡ ea12d8e7-b8c9-481a-a8c5-0319e2fae02b
let f = Figure(; size = (1000, 400))
	w = psis_weights(draws_of(fit_n2b, "log_lik", N_b))[1]
	pit_ecdf!(Axis(f[1, 1]; title = "fit_normal2b, LOO-PIT", xlabel = "LOO-PIT", ylabel = "ECDF", aspect = 1),
		[sum(w[:, i] .* (draws_of(fit_n2b, "y_rep", N_b)[:, i] .<= cu_df_b.cu[i])) for i in 1:N_b])
	pit_ecdf!(Axis(f[1, 2]; title = "fit_normal2b, marginal posterior PIT", xlabel = "Marginal posterior PIT", ylabel = "ECDF", aspect = 1),
		marginal_pit(cu_df_b.cu, draws_of(fit_n2b, "y_rep", N_b)))
	f
end

# ╔═╡ 162a7615-d27a-4db7-be76-63a35ef9c65c
md"
### Models for the total over 12 weeks

Closer to the published analysis: the total cu over weeks 1-12, `cu_total ~ group + cu_baseline`, without week and without varying intercepts (the site factor of the paper is not available).
"

# ╔═╡ 398f30c1-d2b8-4eca-9493-4aa9564c3fea
begin
	cu_df_c = combine(groupby(cu_df_b, [:id, :group, :cu_baseline]), :cu => sum => :cu_total, :cu => (c -> 28 * length(c)) => :set_total)
	d2c = design(cu_df_c; weeks = Int[], extra = ["cu_baseline"])
	data_n2c = cu_data(cu_df_c, d2c.X; y = cu_df_c.cu_total, trials = cu_df_c.set_total, family = 1, varying = 0)
	data_bb2c = cu_data(cu_df_c, d2c.X; y = cu_df_c.cu_total, trials = cu_df_c.set_total, family = 3, varying = 0)
	fit_n2c, fit_bb2c = fit_cu(data_n2c), fit_cu(data_bb2c)
	loo_n2c, loo_bb2c = loo_reloo(fit_n2c, data_n2c), loo_reloo(fit_bb2c, data_bb2c)
	(participants = nrow(cu_df_c), comparison = loo_compare(["fit_betabinomial2c" => loo_bb2c.loos, "fit_normal2c" => loo_n2c.loos]))
end

# ╔═╡ 0cf46dd0-a653-4784-a14c-d4a4531018a7
md"
The book: fit_normal2c ``-152.9`` (se 17.1). The models for the 12-week totals cannot be compared with those for the 4-week counts with LOO-CV, as the targets differ.

#### Figure 18.12: the expected difference in cu, nabiximols - placebo, for weeks 9-12 (4-week models) or weeks 1-12 (total models), for a new participant with cu_baseline = 28.
"

# ╔═╡ a2700bbb-3f57-4984-8282-45645b6e7b74
begin
	effects = [
		"beta-binomial model\nweeks 9-12" => epred_new(fit_bb2b, d2b.names, "nabiximols", 12) .- epred_new(fit_bb2b, d2b.names, "placebo", 12),
		"normal model\nweeks 9-12" => eta_new(fit_n2b, d2b.names, "nabiximols", 12) .- eta_new(fit_n2b, d2b.names, "placebo", 12),
		"beta-binomial model\nweeks 1-12" => epred_new(fit_bb2c, d2c.names, "nabiximols", 0; trials = 84) .- epred_new(fit_bb2c, d2c.names, "placebo", 0; trials = 84),
		"normal model\nweeks 1-12" => eta_new(fit_n2c, d2c.names, "nabiximols", 0) .- eta_new(fit_n2c, d2c.names, "placebo", 0)]
	let f = Figure(; size = (800, 450))
		ax = Axis(f[1, 1]; xlabel = "Difference in expected cu given placebo vs nabiximols", yticks = (1:4, first.(effects)))
		for (k, (_, d)) in enumerate(effects)
			kd = kde(d)
			band!(ax, kd.x, fill(k, length(kd.x)), k .+ 0.8 .* kd.density ./ maximum(kd.density); color = (:steelblue, 0.7))
			rangebars!(ax, [k], [quantile(d, 0.05)], [quantile(d, 0.95)]; direction = :x, color = :black)
		end
		vlines!(ax, 0; color = (:red, 0.4), linewidth = 2)
		f
	end
end

# ╔═╡ f7bda205-7cfc-4158-9cf7-a8644bf8c840
DataFrame([(model = replace(m, "\n" => ", "), mean = mean(d), q05 = quantile(d, 0.05), q95 = quantile(d, 0.95), p_negative = mean(d .< 0)) for (m, d) in effects])

# ╔═╡ e0d4a8b2-11f2-4d41-a2be-9f456ec34170
md"
The normal models underestimate the size of the effect and have narrower posteriors. For weeks 9-12 the conclusion that nabiximols helps is the same with both data models; for the 12-week totals the normal model is much less certain. The beta-binomial models predict much better and match the data, so the normal models can be dropped; focusing on the last four weeks gives a sharper posterior, plausible as the effect seems to grow over time.

### Comparing predictive performance with and without the treatment

`cu ~ week + cu_baseline + (1 | id)`, with an ``\text{normal}(0, 9)`` prior on the intercept:
"

# ╔═╡ 74019f7d-0f86-48d6-94ba-3cc8d316985b
begin
	d3b = design(cu_df_b; group = false, extra = ["cu_baseline"])
	data_bb3b = cu_data(cu_df_b, d3b.X; prior_int_sd = 9.0)
	fit_bb3b = fit_cu(data_bb3b)
	loo_bb3b = loo_reloo(fit_bb3b, data_bb3b)
	loo_compare(["fit_betabinomial3b" => loo_bb3b.loos, "fit_betabinomial2b" => loo_bb2b.loos])
end

# ╔═╡ 802b0d76-db2a-4c92-95c5-a1ee1a945226
md"
The book: fit_betabinomial2b ``-0.9`` (se 2.3) relative to the model without treatment; here ``-1.0`` (se 3.0; the CmdStan notebook about ``-3``, se 2.8), with refits for the about 25 observations with high Pareto ``k`` in each model where the book uses moment matching. Either way the difference in the log score is small and uncertain: the effect is not far from zero compared with the large aleatoric uncertainty of a new 4-week count, and the wide, U-shaped predictive distributions make the log score insensitive.

The absolute error of the LOO predictive means can drop the aleatoric part: the expected count without the varying intercept, ``28\, \text{logit}^{-1}(\eta)``, weighted with the PSIS-LOO weights.
"

# ╔═╡ cd2faf91-33c6-4bd8-9aa1-0e3be385a95a
begin
	function loo_abs_error(post, d, df)
		epred = 28 .* logistic.(post.b_Intercept .+ draws_of(post, "b", length(d.names)) * d.X')
		w = psis_weights(draws_of(post, "log_lik", nrow(df)))[1]
		abs.(df.cu .- vec(sum(w .* epred; dims = 1)))
	end
	ae2 = loo_abs_error(fit_bb2b, d2b, cu_df_b)
	ae3 = loo_abs_error(fit_bb3b, d3b, cu_df_b)
	(mae_with_group = mean(ae2), mae_without_group = mean(ae3),
	 p_smaller_error_with_group = cdf(Normal(mean(ae2 .- ae3), std(ae2 .- ae3) / sqrt(N_b)), 0))
end

# ╔═╡ d4412c74-3029-49f7-8894-ee0b9b8125cd
md"
The book: 95% probability that the LOO predictive absolute error is smaller with the treatment group in the model. Without the aleatoric part, the predictive benefit of the treatment variable shows. (The book also computes a Bayes factor of 0.5 with bridge sampling; that is not done here.)
"

# ╔═╡ 5f29258b-c7f0-4939-a83b-823ef70ee84f
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl for every model of this notebook (not for the leave-one-out refits), and both posteriors side by side: the parameters, `b_Intercept` and `lprior`. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ a3d3a1f3-7a83-4a28-91fc-4f59fd665244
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

# ╔═╡ 765534f9-b13a-4c19-bd27-31d9f55608fb
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 2dfa6701-a6ae-49cb-9021-f3ec16a480ec
if compare_stan
	using CmdStan
end

# ╔═╡ 5e5ccd5a-b214-4612-86df-50024a161394
stan_params = [:Intercept, :b, :sigma, :phi, :sd_id, :z, :b_Intercept, :lprior];

# ╔═╡ c8c59528-d801-4e5e-b017-5d8a66dfd8e1
if compare_stan
	res_fit_betabinomial2b = compare_with_stan("fit_betabinomial2b", stan_cannabis_use, data_bb2b, fit_bb2b; seed = 1234, params = stan_params)
	res_fit_betabinomial2b.comparison
end

# ╔═╡ 7c91160e-80b1-41cc-bcb6-6499996e2202
if compare_stan
	res_fit_normal2b = compare_with_stan("fit_normal2b", stan_cannabis_use, data_n2b, fit_n2b; seed = 1234, params = stan_params)
	res_fit_normal2b.comparison
end

# ╔═╡ 80a7785b-ffb4-4ce5-a74b-dbc9d0e05776
if compare_stan
	res_fit_normal2c = compare_with_stan("fit_normal2c", stan_cannabis_use, data_n2c, fit_n2c; seed = 1234, params = stan_params)
	res_fit_normal2c.comparison
end

# ╔═╡ 4c745964-15b7-4fb1-b1e1-046754ca2c9f
if compare_stan
	res_fit_betabinomial2c = compare_with_stan("fit_betabinomial2c", stan_cannabis_use, data_bb2c, fit_bb2c; seed = 1234, params = stan_params)
	res_fit_betabinomial2c.comparison
end

# ╔═╡ f556ebdf-64f2-46b6-b2de-5faa123da1c3
if compare_stan
	res_fit_betabinomial3b = compare_with_stan("fit_betabinomial3b", stan_cannabis_use, data_bb3b, fit_bb3b; seed = 1234, params = stan_params)
	res_fit_betabinomial3b.comparison
end

# ╔═╡ 0ce73d1d-61ce-4d1d-a2e9-e5ba68a2fe5b
if compare_stan
	stan_comparison = vcat(res_fit_betabinomial2b.comparison, res_fit_normal2b.comparison, res_fit_normal2c.comparison, res_fit_betabinomial2c.comparison, res_fit_betabinomial3b.comparison; cols = :union)
	(largest_abs_z = maximum(abs, stan_comparison.z), parameter = stan_comparison[argmax(abs.(stan_comparison.z)), [:model, :parameters]])
end

# ╔═╡ 8e00adc9-a847-44fe-8758-deb42f3e93c0
md"
###### The means agree within about 0.1 posterior sd, with two exceptions of Monte Carlo size: `sd_id.1` of fit_normal2b (``|z|`` 0.12) and `Intercept` of fit_betabinomial3b (``|z|`` 0.13). Their bulk ESS is only about 350-500 of 4000 draws in both fits (DynamicHMC and Stan; `Intercept` is correlated with the person effects `z`), so the Monte Carlo error of ``z`` is about 0.07 and these differences are within 2 of its standard deviations.
"

# ╔═╡ 71158ecc-3ba7-4fb6-9faa-0b8d9ef36610
md"
###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another; the first run of a model includes Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`), and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable).
"

# ╔═╡ 74ebc07f-c6b8-4ba1-855d-56ab75507249
if compare_stan
	stan_timing = DataFrame([res_fit_betabinomial2b.timing, res_fit_normal2b.timing, res_fit_normal2c.timing, res_fit_betabinomial2c.timing, res_fit_betabinomial3b.timing])
end

# ╔═╡ Cell order:
# ╠═f65a78f7-98bc-4087-afdf-b99fc07661be
# ╠═edf74435-d207-4bfb-bcba-b1ef5fee70b0
# ╠═634fe3a3-0f73-4f37-bf6b-e89ca6100bec
# ╟─fdab3b1b-7c82-4390-b246-cf3e82699ca8
# ╟─f158520c-0890-4260-8ebb-97bdafc1bce7
# ╠═84ddbd38-47d5-4fa4-92c9-99399894a4e3
# ╟─83f11106-f78c-4bde-9bdf-458565f95318
# ╠═98c74223-1c89-4cd5-8d10-799b49902408
# ╟─a560e763-5525-484f-b718-cac92ea31bd3
# ╟─b75effac-3702-4e8e-a1c2-90b65f4a9e29
# ╠═00f899ba-5398-40b3-9cf9-ae8ada6263b8
# ╠═3e50167a-b886-42cd-a755-909a1658eb4e
# ╠═55da99c2-0397-456c-bc8e-21ce834f98a9
# ╠═cc5daf6d-3c86-4309-8979-eb1a905d3cf5
# ╠═d7560fd7-99a0-438e-828b-f7ed388f5351
# ╠═d121de5a-099f-40d7-8d62-2484448c9bf5
# ╟─e6986ed9-7661-45ff-8b2e-70070a6901c5
# ╠═7a8b8921-f34a-4ecc-929c-ff46890efccc
# ╟─4fdc9125-d223-441f-8408-9e05077c7df0
# ╠═ea12d8e7-b8c9-481a-a8c5-0319e2fae02b
# ╟─162a7615-d27a-4db7-be76-63a35ef9c65c
# ╠═398f30c1-d2b8-4eca-9493-4aa9564c3fea
# ╟─0cf46dd0-a653-4784-a14c-d4a4531018a7
# ╠═a2700bbb-3f57-4984-8282-45645b6e7b74
# ╠═f7bda205-7cfc-4158-9cf7-a8644bf8c840
# ╟─e0d4a8b2-11f2-4d41-a2be-9f456ec34170
# ╠═74019f7d-0f86-48d6-94ba-3cc8d316985b
# ╟─802b0d76-db2a-4c92-95c5-a1ee1a945226
# ╠═cd2faf91-33c6-4bd8-9aa1-0e3be385a95a
# ╟─d4412c74-3029-49f7-8894-ee0b9b8125cd
# ╟─5f29258b-c7f0-4939-a83b-823ef70ee84f
# ╠═a3d3a1f3-7a83-4a28-91fc-4f59fd665244
# ╠═765534f9-b13a-4c19-bd27-31d9f55608fb
# ╠═2dfa6701-a6ae-49cb-9021-f3ec16a480ec
# ╠═5e5ccd5a-b214-4612-86df-50024a161394
# ╠═c8c59528-d801-4e5e-b017-5d8a66dfd8e1
# ╠═7c91160e-80b1-41cc-bcb6-6499996e2202
# ╠═80a7785b-ffb4-4ce5-a74b-dbc9d0e05776
# ╠═4c745964-15b7-4fb1-b1e1-046754ca2c9f
# ╠═f556ebdf-64f2-46b6-b2de-5faa123da1c3
# ╠═0ce73d1d-61ce-4d1d-a2e9-e5ba68a2fe5b
# ╟─8e00adc9-a847-44fe-8758-deb42f3e93c0
# ╟─71158ecc-3ba7-4fb6-9faa-0b8d9ef36610
# ╠═74ebc07f-c6b8-4ba1-855d-56ab75507249
