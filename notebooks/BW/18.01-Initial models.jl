### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 93cfe9e2-3479-4eeb-a127-f9b481edb92f
using Pkg

# ╔═╡ 77f874e5-77b3-40ba-8072-91e44772f482
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ c4daa255-628b-4ef3-ad1f-346b2f84e268
begin
	using CairoMakie
	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 19713f4a-1e10-4faf-b609-3064fa01c9eb
md" ## Chapter 18.1 - Predictive model checking and comparison, a clinical trial: initial models."

# ╔═╡ dffc601d-8e70-4ef3-ab78-98d6ecbf1523
md" ##### Set page layout for notebook."

# ╔═╡ 92560e99-a31f-4452-a8ef-748dd0a6486e
notebook_layout()

# ╔═╡ 363a0de1-411b-4026-8625-c2d00f90f608
md"""
Section 18.1 of the book (`nabiximols/nabiximols.R`): days of cannabis use in the previous 28 days, at baseline and after 4, 8 and 12 weeks of treatment with nabiximols or placebo, for 128 participants. A normal and a binomial model with a varying intercept per participant, and how a continuous and a discrete data model can be compared with LOO-CV by discretizing the density (Figure 18.2).
"""

# ╔═╡ b8af1a09-7405-44b7-ac5c-b91992eac543
begin
	cu_all = CSV.read(bw_datadir("nabiximols", "nabiximols.csv"), DataFrame)
	cu_df = dropmissing(cu_all, :cu)          # rows with missing cu are not used by the models
	ids = unique(cu_df.id)
	(rows = nrow(cu_df), participants = length(ids), missing_removed = nrow(cu_all) - nrow(cu_df))
end

# ╔═╡ 4f8b37ad-70f5-4180-b420-f19132a976b4
md"
All models are fitted with one DynamicHMC.jl model, the translation of the one Stan program of the CmdStan notebook, in place of the `brms` formulas of the book: a normal, binomial or beta-binomial (logit link) data model, an optional varying intercept per participant, and priors as data. As in `brms`, the predictors are centered, the prior for `Intercept` is for the centered predictors, and `b_Intercept` is the intercept for the original predictors. As the Stan program, it gives the log prior density `lprior`, the pointwise log likelihood `log_lik` and replicated data `y_rep`; `w` can leave observations out of the likelihood for exact leave-one-out refits. Those refits run 2 chains of 500 draws after a shorter warmup, started at the posterior means of the full-data fit (the CmdStan notebook runs 4 chains of 1000 draws for them, like all its fits).
"

# ╔═╡ 132f4193-8d38-4290-a30a-11c50aee5833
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

# ╔═╡ 989eefa4-b01e-44be-a7b6-248730c80090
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

# ╔═╡ 38cba8e2-12ef-4321-82a5-5616abb3fd2a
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

# ╔═╡ dbc56f95-160e-4b35-8efb-7db75ae17dea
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

# ╔═╡ 97b22b37-d5ad-4b2a-b685-5c0aee71b3cb
md" #### Figure 18.1: days of cannabis use (cu) by group and week."

# ╔═╡ 1c18301c-fb68-450b-9484-6292052d9bc8
let
	f = Figure(; size = (1000, 450))
	for (r, g) in enumerate(["placebo", "nabiximols"]), (c, wk) in enumerate([0, 4, 8, 12])
		ax = Axis(f[r, c]; title = r == 1 ? "week: $wk" : "", ylabel = c == 1 ? g : "", xticks = [0, 10, 20, 28])
		hideydecorations!(ax; label = false)
		hist!(ax, cu_df.cu[(cu_df.group .== g) .& (cu_df.week .== wk)]; bins = -0.5:1:28.5, color = :grey)
	end
	f
end

# ╔═╡ 40f37ecf-cb59-4e86-a7b6-ec9cb3942406
md"
### Normal and binomial models

`cu ~ group*week + (1 | id)`: a normal model with priors ``\text{normal}(14, 1.5)`` on the intercept, ``\text{normal}(0, 11)`` on the coefficients and a half-Cauchy(1, 2) on the standard deviation of the participant intercepts, and a binomial model with 28 trials and priors ``\text{normal}(0, 1.5)``, ``\text{normal}(0, 1)`` and half-Cauchy(0, 2).
"

# ╔═╡ 0567f368-4dd1-4830-8e66-0e3c32a21ba8
begin
	d1 = design(cu_df)
	# the models of the question that started the case study
	data_normal = cu_data(cu_df, d1.X; family = 1, prior_int_mean = 14.0, prior_int_sd = 1.5, prior_b_sd = 11.0, prior_sd_family = 1, prior_sd_loc = 1.0, prior_sd_scale = 2.0)
	data_binomial = cu_data(cu_df, d1.X; family = 2, prior_int_mean = 0.0, prior_int_sd = 1.5, prior_b_sd = 1.0, prior_sd_family = 1, prior_sd_loc = 0.0, prior_sd_scale = 2.0)
	fit_normal = fit_cu(data_normal)
	fit_binomial = fit_cu(data_binomial)
end;

# ╔═╡ 14181d1a-d30b-4e2e-9da8-e22a645960df
begin
	loo_normal = loo_reloo(fit_normal, data_normal; reloo = false)
	loo_binomial = loo_reloo(fit_binomial, data_binomial; reloo = false)
	(high_k_normal = loo_normal.high_k, high_k_binomial = loo_binomial.high_k,
	 comparison = loo_compare(["fit_normal" => loo_normal.loos, "fit_binomial" => loo_binomial.loos]))
end

# ╔═╡ 122d116f-e087-4648-97c1-ac5e6b9d5fba
md"
The book: fit_binomial ``-304.8`` (se 118.5). Many Pareto ``k`` values are high, so the PSIS-LOO estimates are not reliable (the binomial model has a high ``k`` for most observations); we come back to that in notebook 18.02. But is it valid at all to compare a model for counts (probabilities) with a model for continuous values (densities)?

### Comparing probabilities and densities

#### Figure 18.2: posterior predictive distributions for the second observation (cu = 12) under the binomial model (probabilities) and the normal model (density, and the density at the integers as bars of width 1).
"

# ╔═╡ 081273df-75fb-4790-b9e7-0c52a304f411
let i = 2
	y_i = cu_df.cu[i]
	eta_b = fit_binomial[:, "eta.$i"]
	p_binomial = [mean(pdf.(Binomial.(28, logistic.(eta_b)), k)) for k in 0:28]
	eta_n, sigma = fit_normal[:, "eta.$i"], fit_normal[:, "sigma.1"]
	dens(x) = mean(pdf.(Normal.(eta_n, sigma), x))
	xs = range(-0.5, 28.5; length = 300)
	f = Figure(; size = (1000, 380))
	ax1 = Axis(f[1, 1]; title = "Binomial model: probabilities", xticks = [0, 10, 20, 28], ylabel = "Probability")
	barplot!(ax1, 0:28, p_binomial; gap = 0, color = :white, strokecolor = :blue, strokewidth = 1)
	barplot!(ax1, [y_i], [p_binomial[y_i + 1]]; gap = 0, color = :grey, strokecolor = :blue, strokewidth = 1)
	ax2 = Axis(f[1, 2]; title = "Normal model: density and discretized probabilities", xticks = [0, 10, 20, 28], ylabel = "Density")
	barplot!(ax2, 0:28, dens.(0:28); gap = 0, color = :white, strokecolor = :blue, strokewidth = 1)
	barplot!(ax2, [y_i], [dens(y_i)]; gap = 0, color = :grey, strokecolor = :blue, strokewidth = 1)
	lines!(ax2, xs, dens.(xs); color = (:lightblue, 0.9), linewidth = 2)
	f
end

# ╔═╡ 01fadbd9-df06-4894-b3a4-3d2de632b9f0
md"
The probability of the interval ``(11.5, 12.5)`` is approximately the density at its midpoint times the width of the interval, 1. So for integer counts the density at the observed value *is* (approximately) the discretized probability, and the LOO-ELPD comparison of the normal and binomial models is valid. The normal model also gives probability to values outside ``[0, 28]``, so its discretized probabilities for ``0, \dots, 28`` do not sum to 1:
"

# ╔═╡ 6d620643-14f6-49f6-bd7d-4d59d23a84b8
let i = 2
	eta_n, sigma = fit_normal[:, "eta.$i"], fit_normal[:, "sigma.1"]
	(sum_of_probabilities = sum(mean(pdf.(Normal.(eta_n, sigma), k)) for k in 0:28),)
end

# ╔═╡ 2b4e7094-2480-487d-a57a-8e38f8a5ed61
md"
### A scaled outcome

When the outcome is scaled, ``(y - \bar y)/s_y``, the bins of the integers have width ``1/s_y``, and the densities must be multiplied by that width before the comparison: add ``-N \log s_y`` to the ``\text{elpd}`` of the scaled model.
"

# ╔═╡ 4438d208-28f2-4039-9fc6-8c51596543fd
begin
	s_cu = std(cu_df.cu)
	data_scaled = cu_data(cu_df, d1.X; family = 1, y_real = (cu_df.cu .- mean(cu_df.cu)) ./ s_cu, prior_int_mean = 0.0, prior_int_sd = 1.5,
		prior_b_sd = 11.0, prior_sd_family = 1, prior_sd_loc = 1.0, prior_sd_scale = 2.0, prior_sigma_scale = 2.5)
	fit_scaled = fit_cu(data_scaled)
	loo_scaled = loo_reloo(fit_scaled, data_scaled; reloo = false)
	DataFrame(model = ["fit_normal", "fit_normal_scaled", "fit_normal_scaled, adjusted"],
		elpd_loo = [sum(loo_normal.loos), sum(loo_scaled.loos), sum(loo_scaled.loos) - nrow(cu_df) * log(s_cu)])
end

# ╔═╡ deb22fe3-bc5d-4ecd-ac00-e0f88ca9db5a
md"
Unadjusted, the scaled model looks hundreds of units of elpd better; after the adjustment (``N \log s_y``, with bin width ``1/s_y \approx 0.093``) the two models are almost the same. The small difference comes from not scaling the priors.
"

# ╔═╡ 385fd0d1-8272-412e-8913-7bcbb9652b31
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl for every model of this notebook (not for the leave-one-out refits), and both posteriors side by side: the parameters, `b_Intercept` and `lprior`. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 3cfe9973-f03a-49fc-9d1f-a4e9bcd1517b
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

# ╔═╡ 5a7ae420-7b55-4431-aa36-b2d1854b65fc
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ a5036bc9-ac20-40ed-a2f7-a3674f75cd3a
if compare_stan
	using CmdStan
end

# ╔═╡ bdaef297-ffff-4216-bc8c-10dc2710179f
stan_params = [:Intercept, :b, :sigma, :phi, :sd_id, :z, :b_Intercept, :lprior];

# ╔═╡ f33305a3-0b01-4ed6-b479-79243129ec9a
if compare_stan
	res_fit_normal = compare_with_stan("fit_normal", stan_cannabis_use, data_normal, fit_normal; seed = 1234, params = stan_params)
	res_fit_normal.comparison
end

# ╔═╡ 859ee54f-99a4-46f0-8d41-bf4e2790a26f
if compare_stan
	res_fit_binomial = compare_with_stan("fit_binomial", stan_cannabis_use, data_binomial, fit_binomial; seed = 1234, params = stan_params)
	res_fit_binomial.comparison
end

# ╔═╡ 12ba13b1-0322-47f6-bd69-d257a6f350bd
if compare_stan
	res_fit_normal_scaled = compare_with_stan("fit_normal_scaled", stan_cannabis_use, data_scaled, fit_scaled; seed = 1234, params = stan_params)
	res_fit_normal_scaled.comparison
end

# ╔═╡ 2f243d07-71cc-4933-a752-253f1d232e00
if compare_stan
	stan_comparison = vcat(res_fit_normal.comparison, res_fit_binomial.comparison, res_fit_normal_scaled.comparison; cols = :union)
	(largest_abs_z = maximum(abs, stan_comparison.z), parameter = stan_comparison[argmax(abs.(stan_comparison.z)), [:model, :parameters]])
end

# ╔═╡ d104b691-aeb0-4a74-9409-a5486cc79ad8
md"
###### The means agree within 0.1 posterior sd (``|z| < 0.1``), except some of the 128 person effects `z` of the binomial model (largest ``|z|`` about 0.14). In that model the data determine ``\text{Intercept} + \text{sd}_{id} z_j`` much better than its parts, so the non-centered `Intercept` and `z` are strongly correlated: their bulk ESS is only about 80-300 of 4000 draws, in Stan's fit as well. With such ESS on both sides, the Monte Carlo error of ``z`` is about 0.1.
"

# ╔═╡ 3f90bfe1-d493-4f85-ae03-4e36d7a1bfa6
md"
###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another; the first run of a model includes Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`), and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable).
"

# ╔═╡ 81ca880c-a64a-4d86-88db-6123138fc117
if compare_stan
	stan_timing = DataFrame([res_fit_normal.timing, res_fit_binomial.timing, res_fit_normal_scaled.timing])
end

# ╔═╡ Cell order:
# ╠═93cfe9e2-3479-4eeb-a127-f9b481edb92f
# ╠═77f874e5-77b3-40ba-8072-91e44772f482
# ╠═c4daa255-628b-4ef3-ad1f-346b2f84e268
# ╟─19713f4a-1e10-4faf-b609-3064fa01c9eb
# ╟─dffc601d-8e70-4ef3-ab78-98d6ecbf1523
# ╠═92560e99-a31f-4452-a8ef-748dd0a6486e
# ╟─363a0de1-411b-4026-8625-c2d00f90f608
# ╠═b8af1a09-7405-44b7-ac5c-b91992eac543
# ╟─4f8b37ad-70f5-4180-b420-f19132a976b4
# ╟─132f4193-8d38-4290-a30a-11c50aee5833
# ╠═989eefa4-b01e-44be-a7b6-248730c80090
# ╠═38cba8e2-12ef-4321-82a5-5616abb3fd2a
# ╠═dbc56f95-160e-4b35-8efb-7db75ae17dea
# ╟─97b22b37-d5ad-4b2a-b685-5c0aee71b3cb
# ╠═1c18301c-fb68-450b-9484-6292052d9bc8
# ╟─40f37ecf-cb59-4e86-a7b6-ec9cb3942406
# ╠═0567f368-4dd1-4830-8e66-0e3c32a21ba8
# ╠═14181d1a-d30b-4e2e-9da8-e22a645960df
# ╟─122d116f-e087-4648-97c1-ac5e6b9d5fba
# ╠═081273df-75fb-4790-b9e7-0c52a304f411
# ╟─01fadbd9-df06-4894-b3a4-3d2de632b9f0
# ╠═6d620643-14f6-49f6-bd7d-4d59d23a84b8
# ╟─2b4e7094-2480-487d-a57a-8e38f8a5ed61
# ╠═4438d208-28f2-4039-9fc6-8c51596543fd
# ╟─deb22fe3-bc5d-4ecd-ac00-e0f88ca9db5a
# ╟─385fd0d1-8272-412e-8913-7bcbb9652b31
# ╠═3cfe9973-f03a-49fc-9d1f-a4e9bcd1517b
# ╠═5a7ae420-7b55-4431-aa36-b2d1854b65fc
# ╠═a5036bc9-ac20-40ed-a2f7-a3674f75cd3a
# ╠═bdaef297-ffff-4216-bc8c-10dc2710179f
# ╠═f33305a3-0b01-4ed6-b479-79243129ec9a
# ╠═859ee54f-99a4-46f0-8d41-bf4e2790a26f
# ╠═12ba13b1-0322-47f6-bd69-d257a6f350bd
# ╠═2f243d07-71cc-4933-a752-253f1d232e00
# ╟─d104b691-aeb0-4a74-9409-a5486cc79ad8
# ╟─3f90bfe1-d493-4f85-ae03-4e36d7a1bfa6
# ╠═81ca880c-a64a-4d86-88db-6123138fc117
