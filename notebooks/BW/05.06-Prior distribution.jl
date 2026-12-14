### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 925fd018-343a-442d-85e1-6846b030eaaa
using Pkg

# ╔═╡ 05949291-7618-4958-a0ea-2a6631144b82
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 0fc6e3fc-2141-4478-9abc-8e1babc56635
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 29a21818-e309-4175-9bb0-99ce3e362260
md" ## Chapter 5.6 - Building statistical models: the prior distribution."

# ╔═╡ b2d928dc-200f-4f13-9ff9-f2c5a11d3a3c
md" ##### Set page layout for notebook."

# ╔═╡ 5792fc0e-ff2d-41fd-9582-4789f8b7bdea
notebook_layout()

# ╔═╡ 41f82243-0661-4468-92ac-a371195cae75
md"""
Section 5.6 of the book: flat priors on different scales, an informative prior for a noisy estimate, default priors from meta-analyses of z-scores (Figure 5.4, from `misc/chapter_05/section_05_06`), and the LKJ prior for correlation matrices. The data for Figure 5.4 are the 86 replication z-values of the Open Science Collaboration (CC0) and one primary-efficacy z-value from each of 178 phase 3 placebo-controlled trials in the Cochrane database (Schwab, 2020, CC BY 4.0), prepared as in the book's `z-scores.Rmd`.

The Stan programs of the CmdStan notebook are shown as Stan code, each followed by its DynamicHMC.jl translation. The Stan programs themselves run in the comparison section at the end of the notebook (set `BWP_STAN=true`).
"""

# ╔═╡ bd61bf8f-f5dd-4139-9718-7a982d6f0225
# Helper, candidate for the support package: mean, sd and 5%, 50%, 95% quantiles of
# the draws of the parameters `pars` (`:b` selects `b.1`, `b.2`, …), the columns of
# CmdStan's summary that the CmdStan notebooks show with `fit_summary`.
function post_summary(post::DataFrame, pars)
	cols = filter(n -> any(p -> n == string(p) || startswith(n, string(p) * "."), pars), names(post))
	DataFrame(:name => cols,
		:Mean => [mean(post[!, c]) for c in cols], :StdDev => [std(post[!, c]) for c in cols],
		Symbol("5%") => [quantile(post[!, c], 0.05) for c in cols],
		Symbol("50%") => [quantile(post[!, c], 0.5) for c in cols],
		Symbol("95%") => [quantile(post[!, c], 0.95) for c in cols])
end;

# ╔═╡ 1830305b-b3b8-4da6-a857-277091cc4309
md" ### Noninformative priors depend on the parameterization."

# ╔═╡ 15c21f57-9b44-48bd-8d30-d034c2ba9011
md"
``y \sim \text{binomial}(n, \theta)`` with ``n = 100`` and a uniform prior on ``\theta`` gives the posterior beta(``y+1, n-y+1``). For ``y = 3``, the book gives mean 0.04, sd 0.02 and 90% interval (0.014, 0.075); for ``y = 0``, mean 0.01, sd 0.01 and interval (0.001, 0.029):
"

# ╔═╡ 66e63cd2-9791-452b-9d8d-dba6a2d0249e
[(y = y, mean = mean(Beta(y + 1, 101 - y)), sd = std(Beta(y + 1, 101 - y)),
	interval_90 = quantile.(Beta(y + 1, 101 - y), [0.05, 0.95])) for y in (3, 0)]

# ╔═╡ 5fbaab3e-e78f-4577-a41f-0d9c49a29f11
md"
Now a uniform prior on ``\phi = \text{logit}(\theta)`` instead, with the book's Stan program. In the DynamicHMC translation `binomial_logit` is `binomial_logit_lpmf` of the support package, and the generated quantity `theta` is computed from the draws.
"

# ╔═╡ 4945a770-413f-4bb7-94bf-cc2431e98dbe
md"""
```stan
data {
  int y, n;
}
parameters {
  real phi;
}
model {
  y ~ binomial_logit(n, phi);
}
generated quantities {
  real theta = inv_logit(phi);
}
```
"""

# ╔═╡ 2b6fd00a-fb93-4499-8034-06a162853513
begin
	struct LogitFlat
		y::Int
		n::Int
	end
	(m::LogitFlat)(θ) = binomial_logit_lpmf(m.y, m.n, θ.phi)
	t_phi = as((phi = asℝ,))
end;

# ╔═╡ e678834b-e56b-47fb-a474-b3b530e08f07
begin
	post_y3 = posterior_df(dhmc_sample(LogitFlat(3, 100), t_phi; rng = Xoshiro(1)))
	post_y3.theta = logistic.(post_y3.phi)
	post_summary(post_y3, [:phi, :theta])
end

# ╔═╡ fc326aab-d0f4-4061-818c-f55e0d244127
md"
For ``y = 3`` the book gives mean 0.03, sd 0.017 and 90% interval (0.008, 0.061) for ``\theta``: close to the beta(4, 98) result. With ``y = 0`` the posterior is improper: ``\phi`` drifts toward ``-\infty`` and the chains do not converge (Section 12.3 shows the diagnostics in detail). With DynamicHMC the sampler fails as well: ``\phi`` drifts off toward ``-\infty`` during warmup until the position is no longer finite, and DynamicHMC stops with an error, shown below (should a run finish instead, its summary and the chain means of ``\phi`` are shown, which do not agree):
"

# ╔═╡ 064ebd98-9851-4770-a266-b771e98c7b90
r_y0 = try
	dhmc_sample(LogitFlat(0, 100), t_phi; rng = Xoshiro(1))
catch e
	e
end;

# ╔═╡ 048294e4-9f1e-4600-92fa-a3eadca81d22
if r_y0 isa DHMCResult
	(summary = dhmc_summary(r_y0),
	 chain_means = [mean(draws_matrix(r_y0, "phi")[:, c]) for c in 1:4],
	 diagnostics = tree_summary(r_y0))
else
	Base.Text(sprint(showerror, r_y0))
end

# ╔═╡ c2d33bc9-869a-4510-89e2-167b6f1e6a33
md"
A proper but very broad prior, ``\phi \sim \text{normal}(0, 100)``, gives a proper posterior that is dominated by the prior. The book reports a 90% interval of (-193, -72) for ``\phi``, a ridiculous ``(10^{-85}, 10^{-32})`` for ``\theta``:
"

# ╔═╡ 1d61d250-fbc4-46bb-8a6f-80d8bc455798
md"""
```stan
data {
  int y, n;
  real<lower=0> prior_sd;
}
parameters {
  real phi;
}
model {
  phi ~ normal(0, prior_sd);
  y ~ binomial_logit(n, phi);
}
```
"""

# ╔═╡ 53ac014c-270f-4a21-b08b-6edefd25dfbc
begin
	struct LogitNormal
		y::Int
		n::Int
		prior_sd::Float64
	end
	(m::LogitNormal)(θ) = logpdf(Normal(0, m.prior_sd), θ.phi) + binomial_logit_lpmf(m.y, m.n, θ.phi)
end;

# ╔═╡ 5bb94e7b-db96-487b-a69c-407c15ea19da
begin
	post_y0_100 = posterior_df(dhmc_sample(LogitNormal(0, 100, 100.0), t_phi; rng = Xoshiro(1)))
	phi_0 = post_y0_100.phi
	(phi_interval_90 = quantile(phi_0, [0.05, 0.95]),
	 log10_theta_interval_90 = quantile(phi_0, [0.05, 0.95]) ./ log(10))
end

# ╔═╡ 2662b053-e19e-4157-bde6-c54402d8f4ef
md"
(For very negative ``\phi``, ``\log_{10} \theta \approx \phi / \log 10``.) The lower end agrees with the book, the upper end does not: here it is about -11, not -72. A direct numerical computation of the posterior, below, gives the same interval, with a median of about -71, so the book's upper value may be the median. With ``y = 0`` the likelihood ``(1 + e^\\phi)^{-100}`` is close to 1 for ``\\phi`` below about -5 and falls to 0 above, so the posterior is close to the negative half of the normal(0, 100) prior:
"

# ╔═╡ 02a36f9e-d59e-4ee1-aa34-ff3ff60a526f
let
	φ = range(-500, 5; length = 200_001)
	logpost = logpdf.(Normal(0, 100), φ) .- 100 .* log1p.(exp.(φ))
	w = exp.(logpost .- maximum(logpost))
	cdf = cumsum(w) ./ sum(w)
	(numerical_interval_90 = [φ[findfirst(>=(0.05), cdf)], φ[findfirst(>=(0.95), cdf)]], numerical_median = φ[findfirst(>=(0.5), cdf)])
end

# ╔═╡ e9da81eb-f9fa-4f07-8a21-8f1ecc5046a9
md" ### Including prior information."

# ╔═╡ b4c9e4b0-0e70-4e42-a628-9ab90c1b9526
md"
An early-childhood intervention was estimated to increase adult earnings by 42%, with a standard error of 20%. Combining this with a normal(0, 0.10) prior from the literature (precision weighting):
"

# ╔═╡ e39e7943-7701-4ea3-bb6b-4b17af072b91
let
	w_prior, w_data = 1 / 0.10^2, 1 / 0.20^2
	(posterior_mean = (w_prior * 0 + w_data * 0.42) / (w_prior + w_data), posterior_sd = sqrt(1 / (w_prior + w_data)))
end

# ╔═╡ 147f2a3f-e7b9-4693-bdd1-d1051d8338e2
md" ### Using meta-analysis to estimate a default prior: Figure 5.4."

# ╔═╡ a795c07d-0ff6-43e3-aaf5-4a530c113626
begin
	osc = CSV.read(bw_datadir("z_scores", "osc_replications.csv"), DataFrame)
	cochrane = CSV.read(bw_datadir("z_scores", "cochrane_phase3.csv"), DataFrame)
	(osc = nrow(osc), cochrane = nrow(cochrane))
end

# ╔═╡ c39f5974-dfa7-40cd-b7b4-a346b1d4d9ed
md"
The z-values are modeled as a mixture of two zero-mean normals; with ``z \sim \text{normal}(\text{SNR}, 1)``, the signal-to-noise ratio then has the same mixture weights and standard deviations ``\tau_i = \sqrt{s_i^2 - 1}`` (deconvolution). The book's code fits this by maximum likelihood (`flexmix`); here it is a Stan program with a weak lognormal prior on the scales. For the OSC data only absolute z-values are available; a zero-mean mixture has the same likelihood shape for ``|z|``.

In the DynamicHMC translation, Stan's `positive_ordered[2] s` is written as ``s_1 > 0`` and an increment ``d > 0``, with ``s_2 = s_1 + d``: both `asℝ₊`, which is exactly Stan's transform (``s_1 = e^{x_1}``, ``s_2 = s_1 + e^{x_2}``), and the map from ``(s_1, d)`` to ``(s_1, s_2)`` has Jacobian 1. Stan's `log_mix` is `logaddexp` of the two weighted terms; `s` and `tau` are computed from the draws.
"

# ╔═╡ ea9da8f2-be4d-4245-812b-14d45ec1a4c6
md"""
```stan
data {
  int<lower=0> N;
  vector[N] z;
}
parameters {
  real<lower=0, upper=1> p;
  positive_ordered[2] s;
}
model {
  s ~ lognormal(1, 1);
  for (n in 1:N)
    target += log_mix(p, normal_lpdf(z[n] | 0, s[1]), normal_lpdf(z[n] | 0, s[2]));
}
generated quantities {
  vector[2] tau = sqrt(fmax(square(s) - 1, 0));
}
```
"""

# ╔═╡ 743c3cac-39e2-4c63-b7bd-7fa1fbf4a1a3
begin
	struct ZMix
		z::Vector{Float64}
	end
	function (m::ZMix)(θ)
		(; p, s1, d) = θ
		s2 = s1 + d
		lp = logpdf(LogNormal(1, 1), s1) + logpdf(LogNormal(1, 1), s2)
		for zn in m.z
			lp += logaddexp(log(p) + logpdf(Normal(0, s1), zn), log1p(-p) + logpdf(Normal(0, s2), zn))
		end
		lp
	end
	t_zmix = as((p = as𝕀, s1 = asℝ₊, d = asℝ₊))
	# The draws with Stan's names: s.1, s.2 and the generated quantities tau.1, tau.2
	function zmix_post(r)
		post = posterior_df(r)
		post[!, "s.1"] = post.s1
		post[!, "s.2"] = post.s1 .+ post.d
		post[!, "tau.1"] = sqrt.(max.(post[!, "s.1"] .^ 2 .- 1, 0))
		post[!, "tau.2"] = sqrt.(max.(post[!, "s.2"] .^ 2 .- 1, 0))
		select!(post, "p", r"^s\.", r"^tau\.")
	end
end;

# ╔═╡ 61dd2c07-032e-4ae1-8047-a64597039170
begin
	post_osc = zmix_post(dhmc_sample(ZMix(osc.abs_z), t_zmix; rng = Xoshiro(1)))
	post_cochrane = zmix_post(dhmc_sample(ZMix(Float64.(cochrane.z)), t_zmix; rng = Xoshiro(1)))
	vcat([insertcols!(post_summary(p, [:p, :s, :tau])[:, [:name, :Mean, Symbol("50%"), Symbol("5%"), Symbol("95%")]],
			1, :corpus => c) for (c, p) in ["OSC" => post_osc, "Cochrane" => post_cochrane]]...)
end

# ╔═╡ 9c5ee9cd-d145-4228-a46a-dd8badf18779
md"
The book gives, for the Cochrane trials, z-value standard deviations 1.8 and 3.7 with proportions 0.42 and 0.58, hence a signal-to-noise distribution 0.42 normal(0, 1.5) + 0.58 normal(0, 3.5); and for the OSC experiments 0.57 normal(0, 1.2) + 0.43 normal(0, 4.1). The posterior medians here are close for OSC (the supplementary code of van Zwet and Gelman uses 0.57 normal(0, 0.7) + 0.43 normal(0, 4.0)) and somewhat different for Cochrane. The Cochrane values depend on which outcome is drawn for each trial (here a seeded random choice, as `sample_n` in the book's code), and posterior medians are not maximum likelihood estimates.
"

# ╔═╡ 38a2d39a-465d-4c4a-94b1-0c3d7e01c176
function mixture_density(post, x; snr = false)
	p, s1, s2 = median(post.p), median(post[:, snr ? "tau.1" : "s.1"]), median(post[:, snr ? "tau.2" : "s.2"])
	p .* pdf.(Normal(0, s1), x) .+ (1 - p) .* pdf.(Normal(0, s2), x)
end;

# ╔═╡ 5e606ddc-7d24-45c9-b4b6-f318b66bfbd3
let
	post_o, post_c = post_osc, post_cochrane
	xs = range(-10, 10; length = 400)
	f = Figure(; size = (1200, 380))
	ax = Axis(f[1, 1]; title = "(a) z-values from OSC replications (n = $(nrow(osc)))")
	hist!(ax, [-osc.abs_z; osc.abs_z]; bins = range(-10, 10; length = 31), normalization = :pdf, color = (:grey, 0.4), strokewidth = 1, strokecolor = :grey)
	lines!(ax, xs, mixture_density(post_o, xs); color = :black)
	ax = Axis(f[1, 2]; title = "(b) z-values from phase 3 RCTs (n = $(nrow(cochrane)))")
	hist!(ax, clamp.(cochrane.z, -10, 10); bins = range(-10, 10; length = 31), normalization = :pdf, color = (:grey, 0.4), strokewidth = 1, strokecolor = :grey)
	lines!(ax, xs, mixture_density(post_c, xs); color = :black)
	ax = Axis(f[1, 3]; title = "(c) Estimated distributions of the SNR")
	lines!(ax, xs, mixture_density(post_o, xs; snr = true); color = :black, label = "OSC")
	lines!(ax, xs, mixture_density(post_c, xs; snr = true); color = :grey, linewidth = 3, label = "Cochrane")
	axislegend(ax)
	f
end

# ╔═╡ b51dca1f-f4cc-4a86-a82e-07408bbfc6be
md" ### Priors for covariance matrices: the LKJ distribution."

# ╔═╡ 42247411-7458-4eae-8eec-3cc4cd4ee3d5
md"
LKJ(1) is uniform over correlation matrices, but the marginal distribution of a single correlation concentrates toward zero as the dimension ``K`` grows, because of the positive-definite constraint. The marginal of one correlation is a beta``(\eta - 1 + K/2, \eta - 1 + K/2)`` distribution on ``(-1, 1)``. Sampling from the prior in Stan, and with DynamicHMC.

In the DynamicHMC translation `corr_matrix[K] Omega` is its Cholesky factor ``U`` (`CorrCholeskyFactor(K)`, upper triangular, ``\Omega = U^T U``). The density of ``\Omega`` under `lkj_corr(eta)` then becomes the density of Stan's `lkj_corr_cholesky(eta)` for ``U``, which includes the Jacobian of ``U \to \Omega``: ``\sum_{i=2}^K (K - i + 2\eta - 2) \log U_{ii}``. ``\Omega`` and `r12` are computed from the draws.
"

# ╔═╡ efeb3cb8-7320-4115-aa39-093f16fdbcb1
md"""
```stan
data {
  int<lower=2> K;
  real<lower=0> eta;
}
parameters {
  corr_matrix[K] Omega;
}
model {
  Omega ~ lkj_corr(eta);
}
generated quantities {
  real r12 = Omega[1, 2];
}
```
"""

# ╔═╡ 4e4cda42-f205-4707-b705-1493749024bf
begin
	struct LKJPrior
		K::Int
		eta::Float64
	end
	function (m::LKJPrior)(θ)
		U = θ.U
		sum((m.K - i + 2 * m.eta - 2) * log(U[i, i]) for i in 2:m.K)
	end
	t_lkj(K) = as((U = CorrCholeskyFactor(K),))
	# The draws of the off-diagonal elements Omega.i.j (i < j) and of r12
	function lkj_post(r, K)
		post = posterior_df(r)
		for j in 1:K, i in 1:(j - 1)
			post[!, "Omega.$i.$j"] = [sum(post[d, "U.$k.$i"] * post[d, "U.$k.$j"] for k in 1:i) for d in 1:nrow(post)]
		end
		post.r12 = post[!, "Omega.1.2"]
		select!(post, r"^Omega", "r12")
	end
end;

# ╔═╡ 0ecca220-a62f-462b-aee2-9d21639df8cd
post_lkj = Dict(K => lkj_post(dhmc_sample(LKJPrior(K, 1.0), t_lkj(K); rng = Xoshiro(K)), K) for K in (2, 4, 10));

# ╔═╡ 35ddf78f-42c0-48cc-a579-7b7dc87c2d6c
let
	f = Figure(; size = (1000, 330))
	for (i, K) in enumerate((2, 4, 10))
		r = post_lkj[K].r12
		ax = Axis(f[1, i]; title = "LKJ(1), K = $K", xlabel = "correlation")
		hist!(ax, r; bins = 40, normalization = :pdf, color = (:steelblue, 0.5))
		a = K / 2
		xs = range(-0.99, 0.99; length = 200)
		lines!(ax, xs, pdf.(Beta(a, a), (xs .+ 1) ./ 2) ./ 2; color = :black)
	end
	f
end

# ╔═╡ 9fa35798-14c4-4e6e-8cb5-8b03de0f1c81
md" ### Comparison with Stan.

###### The Stan programs of this notebook, run with CmdStan.jl with the same data and seeds, and both posteriors side by side (`z` is the difference of the means in units of Stan's posterior sd). Set `BWP_STAN=true` (and have a CmdStan installation) to run them. The fit with ``y = 0`` and a flat prior on ``\phi`` is not compared: its posterior is improper, and neither sampler converges. For the LKJ prior the off-diagonal elements of ``\Omega`` are compared (the diagonal is 1)."

# ╔═╡ d591cd83-2ffd-4229-8454-efd172778fcd
stan_logit_flat = "
data {
  int y, n;
}
parameters {
  real phi;
}
model {
  y ~ binomial_logit(n, phi);
}
generated quantities {
  real theta = inv_logit(phi);
}
";

# ╔═╡ 0aac7eda-2067-4b51-a8b3-e28b7e2147e5
stan_logit_normal = "
data {
  int y, n;
  real<lower=0> prior_sd;
}
parameters {
  real phi;
}
model {
  phi ~ normal(0, prior_sd);
  y ~ binomial_logit(n, phi);
}
";

# ╔═╡ 9962e0c3-3359-4edf-977f-98cf4cf726cc
stan_zmix = "
data {
  int<lower=0> N;
  vector[N] z;
}
parameters {
  real<lower=0, upper=1> p;
  positive_ordered[2] s;
}
model {
  s ~ lognormal(1, 1);
  for (n in 1:N)
    target += log_mix(p, normal_lpdf(z[n] | 0, s[1]), normal_lpdf(z[n] | 0, s[2]));
}
generated quantities {
  vector[2] tau = sqrt(fmax(square(s) - 1, 0));
}
";

# ╔═╡ 19b4e829-608a-419d-abea-c7339b40e7b3
stan_lkj = "
data {
  int<lower=2> K;
  real<lower=0> eta;
}
parameters {
  corr_matrix[K] Omega;
}
model {
  Omega ~ lkj_corr(eta);
}
generated quantities {
  real r12 = Omega[1, 2];
}
";

# ╔═╡ 87cde6ba-67cb-4ff6-8f86-24995f3c509f
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ eb786cdc-5356-4dcd-abee-53a1de2dca44
if compare_stan
	using CmdStan
end

# ╔═╡ 83d25abd-a633-4d6a-bf4b-d32b196a7433
if compare_stan
	res_y3 = compare_with_stan("logit_flat_y3", stan_logit_flat, (y = 3, n = 100), post_y3; seed = 1)
	res_y0_100 = compare_with_stan("logit_normal_y0", stan_logit_normal, (y = 0, n = 100, prior_sd = 100.0),
		post_y0_100; seed = 1)
	vcat(res_y3.comparison, res_y0_100.comparison)
end

# ╔═╡ 449694b1-1ba2-43fd-8660-f73843d0cb6a
if compare_stan
	res_osc = compare_with_stan("zmix_osc", stan_zmix, (N = nrow(osc), z = osc.abs_z), post_osc; seed = 1)
	res_cochrane = compare_with_stan("zmix_cochrane", stan_zmix, (N = nrow(cochrane), z = Float64.(cochrane.z)),
		post_cochrane; seed = 1)
	vcat(res_osc.comparison, res_cochrane.comparison)
end

# ╔═╡ c992abed-ffc6-495c-8b38-8e0c04d26c5c
if compare_stan
	res_lkj = [compare_with_stan("lkj_K$K", stan_lkj, (K = K, eta = 1.0), post_lkj[K]; seed = K) for K in (2, 4, 10)]
	vcat([r.comparison for r in res_lkj]...)
end

# ╔═╡ 12094a5a-e3b2-41b5-96bf-f2aa5f75fab7
if compare_stan
	stan_comparison = vcat(res_y3.comparison, res_y0_100.comparison, res_osc.comparison, res_cochrane.comparison,
		[r.comparison for r in res_lkj]...; cols = :union)
end

# ╔═╡ 7d64b431-1134-4dc1-a8c2-69a909846ac0
md"
###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another; the first run of a model includes Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`), and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable).
"

# ╔═╡ cbb5de41-4402-49a4-849a-430ae60f076b
if compare_stan
	stan_timing = DataFrame([res_y3.timing, res_y0_100.timing, res_osc.timing, res_cochrane.timing,
		[r.timing for r in res_lkj]...])
end

# ╔═╡ Cell order:
# ╠═925fd018-343a-442d-85e1-6846b030eaaa
# ╠═05949291-7618-4958-a0ea-2a6631144b82
# ╠═0fc6e3fc-2141-4478-9abc-8e1babc56635
# ╟─29a21818-e309-4175-9bb0-99ce3e362260
# ╟─b2d928dc-200f-4f13-9ff9-f2c5a11d3a3c
# ╠═5792fc0e-ff2d-41fd-9582-4789f8b7bdea
# ╟─41f82243-0661-4468-92ac-a371195cae75
# ╠═bd61bf8f-f5dd-4139-9718-7a982d6f0225
# ╟─1830305b-b3b8-4da6-a857-277091cc4309
# ╟─15c21f57-9b44-48bd-8d30-d034c2ba9011
# ╠═66e63cd2-9791-452b-9d8d-dba6a2d0249e
# ╟─5fbaab3e-e78f-4577-a41f-0d9c49a29f11
# ╟─4945a770-413f-4bb7-94bf-cc2431e98dbe
# ╠═2b6fd00a-fb93-4499-8034-06a162853513
# ╠═e678834b-e56b-47fb-a474-b3b530e08f07
# ╟─fc326aab-d0f4-4061-818c-f55e0d244127
# ╠═064ebd98-9851-4770-a266-b771e98c7b90
# ╠═048294e4-9f1e-4600-92fa-a3eadca81d22
# ╟─c2d33bc9-869a-4510-89e2-167b6f1e6a33
# ╟─1d61d250-fbc4-46bb-8a6f-80d8bc455798
# ╠═53ac014c-270f-4a21-b08b-6edefd25dfbc
# ╠═5bb94e7b-db96-487b-a69c-407c15ea19da
# ╟─2662b053-e19e-4157-bde6-c54402d8f4ef
# ╠═02a36f9e-d59e-4ee1-aa34-ff3ff60a526f
# ╟─e9da81eb-f9fa-4f07-8a21-8f1ecc5046a9
# ╟─b4c9e4b0-0e70-4e42-a628-9ab90c1b9526
# ╠═e39e7943-7701-4ea3-bb6b-4b17af072b91
# ╟─147f2a3f-e7b9-4693-bdd1-d1051d8338e2
# ╠═a795c07d-0ff6-43e3-aaf5-4a530c113626
# ╟─c39f5974-dfa7-40cd-b7b4-a346b1d4d9ed
# ╟─ea9da8f2-be4d-4245-812b-14d45ec1a4c6
# ╠═743c3cac-39e2-4c63-b7bd-7fa1fbf4a1a3
# ╠═61dd2c07-032e-4ae1-8047-a64597039170
# ╟─9c5ee9cd-d145-4228-a46a-dd8badf18779
# ╠═38a2d39a-465d-4c4a-94b1-0c3d7e01c176
# ╠═5e606ddc-7d24-45c9-b4b6-f318b66bfbd3
# ╟─b51dca1f-f4cc-4a86-a82e-07408bbfc6be
# ╟─42247411-7458-4eae-8eec-3cc4cd4ee3d5
# ╟─efeb3cb8-7320-4115-aa39-093f16fdbcb1
# ╠═4e4cda42-f205-4707-b705-1493749024bf
# ╠═0ecca220-a62f-462b-aee2-9d21639df8cd
# ╠═35ddf78f-42c0-48cc-a579-7b7dc87c2d6c
# ╟─9fa35798-14c4-4e6e-8cb5-8b03de0f1c81
# ╠═d591cd83-2ffd-4229-8454-efd172778fcd
# ╠═0aac7eda-2067-4b51-a8b3-e28b7e2147e5
# ╠═9962e0c3-3359-4edf-977f-98cf4cf726cc
# ╠═19b4e829-608a-419d-abea-c7339b40e7b3
# ╠═87cde6ba-67cb-4ff6-8f86-24995f3c509f
# ╠═eb786cdc-5356-4dcd-abee-53a1de2dca44
# ╠═83d25abd-a633-4d6a-bf4b-d32b196a7433
# ╠═449694b1-1ba2-43fd-8660-f73843d0cb6a
# ╠═c992abed-ffc6-495c-8b38-8e0c04d26c5c
# ╠═12094a5a-e3b2-41b5-96bf-f2aa5f75fab7
# ╟─7d64b431-1134-4dc1-a8c2-69a909846ac0
# ╠═cbb5de41-4402-49a4-849a-430ae60f076b
