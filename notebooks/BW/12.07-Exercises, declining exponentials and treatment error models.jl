### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 12c88b23-1dd3-4d3e-a1bc-0d597223a1e2
using Pkg

# ╔═╡ bd864ff2-b88f-4b3b-9313-74120e1e445f
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 2a005235-b788-42b1-99a9-e89185ad16d1
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 4855925a-63ab-4a3d-8cc3-f06c7bf902d1
md" ## Chapter 12.6 - Diagnosing and fixing problems with fitting: exercises 12.2, 12.3 and 12.8-12.10."

# ╔═╡ 3a6c921a-ddf3-410e-b86d-5227a8faee0f
md" ##### Set page layout for notebook."

# ╔═╡ b32e7a31-d32c-423e-ab3d-efc9488e07f9
notebook_layout()

# ╔═╡ 35373758-dc9c-4e80-85fa-8b27c39c7423
md"""
Worked versions of exercises 12.2 and 12.3 (when the sum of declining exponentials can be fit, and how strong the prior must be) and 12.8-12.10 (treatment error models in before-after studies). The Stan programs of the CmdStan notebook are translated to DynamicHMC.jl models; the Stan programs are run in the comparison section at the end.
"""

# ╔═╡ b2ef3feb-d572-46cc-9c05-ec2ef31769bd
# Helper, candidate for the support package.
# Convergence summary of a DynamicHMC result for some variables: R-hat, bulk and tail ESS,
# and the numbers of divergent transitions and of transitions that hit the maximum tree
# depth (10, DynamicHMC's default as Stan's), as the CmdStan notebook's `diagnostics(fit, vars)`.
function diagnostics(r, vars)
	A = draws_array(r)
	ts = reduce(vcat, [c.tree_statistics for c in r.chains])
	ndiv = count(t -> DynamicHMC.is_divergent(t.termination), ts)
	nmax = count(t -> t.termination == DynamicHMC.REACHED_MAX_DEPTH, ts)
	DataFrame(map(vars) do v
		x = A[:, :, findfirst(==(v), r.names)]
		(variable = v, mean = mean(x), sd = std(vec(x)), q5 = quantile(vec(x), 0.05), q95 = quantile(vec(x), 0.95),
		 rhat = rhat(x), ess_bulk = ess_bulk(x), ess_tail = ess_tail(x),
		 divergent = ndiv, treedepth_hits = nmax)
	end)
end;

# ╔═╡ 2a037a9a-a233-4383-ba44-d589e74085a6
md" ### Exercise 12.2: mapping where the sum of exponentials can be fit."

# ╔═╡ 2d6df951-6305-485a-adda-07936d607ce5
md"""###### The Stan program (`sum_exp_known`): the sum of exponentials of the previous notebook, with the option of known ``b``'s:
```stan
data {
  int<lower=0> N;
  vector[N] x;
  vector<lower=0>[N] y;
  int<lower=0, upper=1> known_b;
  vector[2] b_known;
  int<lower=0, upper=1> use_prior;
  real<lower=0> prior_scale;
}
parameters {
  vector<lower=0>[2] a;
  positive_ordered[known_b ? 0 : 2] b_free;
  real<lower=0> sigma;
}
transformed parameters {
  vector[2] b = known_b ? b_known : b_free;
}
model {
  if (use_prior) {
    a ~ normal(0, prior_scale);
    b_free ~ normal(0, prior_scale);
    sigma ~ normal(0, prior_scale);
  }
  y ~ lognormal(log(a[1] * exp(-b[1] * x) + a[2] * exp(-b[2] * x)), sigma);
}
```
###### The DynamicHMC translation: with known ``b``'s the transformation has only `a` and `sigma`; otherwise Stan's `positive_ordered[2]` is ``b_1 > 0`` and an increment ``d > 0`` with ``b_2 = b_1 + d`` (Stan's own transform, Jacobian 1). `prior_scale = Inf` stands for `use_prior = 0`. `add_b!` adds the transformed parameters `b.1` and `b.2` to the draws."""

# ╔═╡ e4596feb-94bc-4a43-a50a-cd272d0452d0
begin
	struct SumExpKnown
		x::Vector{Float64}
		y::Vector{Float64}
		b_known::Union{Nothing, Vector{Float64}}   # nothing: b is a parameter
		prior_scale::Float64                      # Inf: flat priors
	end
	sum_exp_b(m::SumExpKnown, θ) = isnothing(m.b_known) ? (θ.b1, θ.b1 + θ.db) : (m.b_known[1], m.b_known[2])
	function (m::SumExpKnown)(θ)
		(; a, sigma) = θ
		b1, b2 = sum_exp_b(m, θ)
		s = m.prior_scale
		lp = !isfinite(s) ? 0.0 : isnothing(m.b_known) ?
			sum(v -> logpdf(Normal(0, s), v), (a[1], a[2], b1, b2, sigma)) :
			sum(v -> logpdf(Normal(0, s), v), (a[1], a[2], sigma))
		lp + sum(logpdf.(LogNormal.(log.(a[1] .* exp.(-b1 .* m.x) .+ a[2] .* exp.(-b2 .* m.x)), sigma), m.y))
	end
	transformation(m::SumExpKnown) = isnothing(m.b_known) ?
		as((a = as(Vector, asℝ₊, 2), b1 = asℝ₊, db = asℝ₊, sigma = asℝ₊)) :
		as((a = as(Vector, asℝ₊, 2), sigma = asℝ₊))
	function add_b!(m::SumExpKnown, post)
		if isnothing(m.b_known)
			post[!, "b.1"] = post.b1
			post[!, "b.2"] = post.b1 .+ post.db
		else
			post[!, "b.1"] .= m.b_known[1]
			post[!, "b.2"] .= m.b_known[2]
		end
		post
	end
end;

# ╔═╡ a7d17671-7eff-4f92-80cb-4d6cdd7f541b
begin
	function sum_exp_data(a, b, σ; N = 1000, xmax = 10, seed = 15)
		rng = Xoshiro(seed)
		x = collect(range(0, xmax; length = N))
		(N = N, x = x, y = (a[1] .* exp.(-b[1] .* x) .+ a[2] .* exp.(-b[2] .* x)) .* exp.(σ .* randn(rng, N)))
	end
	# Fit with DynamicHMC; `post` holds the draws with b.1 and b.2, `stats` the summary of the CmdStan notebook
	function sum_exp_run(a, b, σ; known_b = false, use_prior = false, prior_scale = 1.0, N = 1000, xmax = 10)
		d = sum_exp_data(a, b, σ; N, xmax)
		m = SumExpKnown(d.x, d.y, known_b ? b : nothing, use_prior ? prior_scale : Inf)
		r = dhmc_sample(m, transformation(m); rng = Xoshiro(15))
		post = add_b!(m, posterior_df(r))
		mat(c) = reshape(post[!, c], :, length(r.chains))
		free = known_b ? ["a.1", "a.2"] : ["a.1", "a.2", "b.1", "b.2"]        # known b's are constants: no R-hat
		ndiv = count(t -> DynamicHMC.is_divergent(t.termination), reduce(vcat, [c.tree_statistics for c in r.chains]))
		stats = (max_rhat = maximum(c -> rhat(mat(c)), free), min_ess = minimum(c -> ess_bulk(mat(c)), free), divergent = ndiv,
			a2_mean = mean(post[!, "a.2"]), a2_sd = std(post[!, "a.2"]), b2_q5 = quantile(post[!, "b.2"], 0.05), b2_q95 = quantile(post[!, "b.2"], 0.95))
		(; stats, post, data = merge(d, (known_b = Int(known_b), b_known = b, use_prior = Int(use_prior), prior_scale = prior_scale)))
	end
end;

# ╔═╡ 5ced0f8c-9737-4dc5-8927-981bc0d03b6e
md"
(a) With ``b = (0.1, 2.0)`` known and flat priors on ``a`` and ``\sigma``, for a range of ``a_2`` (with ``a_1 = 1``) and ``\sigma``:
"

# ╔═╡ bb3e74dd-27cf-4de2-9c22-d12ebdb3017a
begin
	runs_a = [(a2 = a2, sigma = σ) => sum_exp_run([1.0, a2], [0.1, 2.0], σ; known_b = true) for a2 in [0.01, 0.1, 0.8], σ in [0.2, 1.0]] |> vec
	DataFrame([merge(k, v.stats) for (k, v) in runs_a])
end

# ╔═╡ af06d779-7eac-40c5-88dd-82d87c36db08
md"
With the ``b``'s known the fit is always stable (``\hat{R}`` at most 1.005, no divergent transitions); only the precision of ``a_2`` changes. When ``a_2`` is small relative to the noise it is not distinguishable from 0, and the positivity constraint pulls its estimate up (0.34 ± 0.22 for a true 0.01 with ``\sigma = 1``).

(b) All parameters free, flat priors, for different ratios ``b_2/b_1``:
"

# ╔═╡ 82544683-8032-47a5-bd66-9daa2616a1a9
begin
	runs_b = [(b2 = b2, sigma = σ) => sum_exp_run([1.0, 0.8], [0.1, b2], σ) for b2 in [0.2, 0.5, 2.0, 10.0], σ in [0.05, 0.2]] |> vec
	DataFrame([merge(k, v.stats) for (k, v) in runs_b])
end

# ╔═╡ e78c15de-f9d0-49d5-8349-637e159db9eb
md"
With flat priors the fit fails for ``b_2 = 0.2``, the book's case: with ``\sigma = 0.2`` ``b_2`` drifts to infinity, with 3950 divergent transitions (Stan, in the comparison section: 3570). With less noise (``\sigma = 0.05``) Stan's run fits even ``b_2 = 0.2`` (no divergent transitions, ``\hat{R}`` 1.01), but the DynamicHMC run fails here too (``\hat{R}`` 1.6, bulk-ESS 7, 1001 divergent transitions, ``b_2`` up to ``10^{307}``): the posterior is at the edge of what can be fit, and whether a run succeeds depends on the sampler and its random numbers. With ``b_2 = 10`` the fast component shows only in the first few points, so ``b_2`` is uncertain (about 5.6 to 17 with ``\sigma = 0.2``), but the fit is stable. What matters is whether the data separate the two components: the ratio of the rates relative to the noise.

(c) A larger sample or smaller noise narrows the likelihood and lets a weaker prior suffice; a range of ``x`` that covers both decay scales (``x`` up to several times ``1/b_1``, with points dense enough near 0 to see ``1/b_2``) matters more than the sample size. With fewer points or a narrower range of ``x``, a more precise prior is needed.
"

# ╔═╡ 3f9a962e-c48b-4260-9ec7-8ac6b8e0084f
md" ### Exercise 12.3: how strong must the prior be for ``b = (0.1, 0.2)``?"

# ╔═╡ f486b8d9-77f0-489f-90ae-f4c75dbd06b1
begin
	runs_c = [(prior_scale = s,) => sum_exp_run([1.0, 0.8], [0.1, 0.2], 0.2; use_prior = true, prior_scale = s) for s in [0.25, 0.5, 1.0, 2.0, 5.0, 100.0]]
	DataFrame([merge(k, v.stats) for (k, v) in runs_c])
end

# ╔═╡ 5d74a14c-52cb-4c3a-81c9-f9e906cbd59f
md"
With prior scales 0.25 and 0.5 the fit is clean (1 and 0 divergent transitions) and close to the truth; with 1 there are some divergences (16 here, 35 in Stan's run); with 2 the chains do not mix well (``\hat{R}`` 1.05, bulk-ESS 148 here; Stan: ``\hat{R}`` 1.17 and 190 divergent transitions). With wider priors the sampler mixes again, but the posterior has moved to another explanation of the data: a fast second component (``b_2`` from about 0.4 to 9 with scale 5, from about 5 to 180 with scale 100) with a small ``a_2`` that only affects the first few points, while the first component absorbs the rest. What the prior must do is rule out the ridge along which the second exponential becomes redundant or merges with the first; here that takes a prior about as precise as normal(0, 0.5) on these unit-scale parameters, saying that both rates are of order 0.1 to 1.
"

# ╔═╡ 819564cc-d6c8-4ee0-af85-620b2d328fba
md" ### Exercises 12.8-12.10: treatment error models."

# ╔═╡ 7cf627f9-9dfd-4ae3-9149-41e36050b35a
md"
Pre-test ``x_i = \delta_0 + \alpha_i + \gamma_{i0} + \epsilon_{i0}`` and post-test ``y_i = \delta_1 + \alpha_i + \theta z_i + \gamma_{i1} + \epsilon_{i1}``, with ``\alpha_i \sim \text{normal}(0, \sigma_\alpha)``, ``\epsilon \sim \text{normal}(0, \sigma_\epsilon)``, and for the controls ``\gamma_{i0} = \gamma_{i1}``. In the replacement model, ``\gamma_{i0}`` and ``\gamma_{i1}`` are independent ``\text{normal}(0, \sigma_\gamma)`` for the treated; in the additive model ``\gamma_{i0} \equiv 0``; in the subtractive model ``\gamma_{i1} \equiv 0``.

With two measurements per unit, the unit-level terms are best integrated out: ``(x_i, y_i)`` is bivariate normal with mean ``(\delta_0, \delta_1 + \theta z_i)`` and a covariance matrix that depends on the model and on ``z_i``:

| | control: var x, var y, cov | treated: var x, var y, cov |
|---|---|---|
| replacement | ``V_\alpha + V_\gamma + V_\epsilon``, same, ``V_\alpha + V_\gamma`` | ``V_\alpha + V_\gamma + V_\epsilon``, same, ``V_\alpha`` |
| additive | ``V_\alpha + V_\epsilon``, same, ``V_\alpha`` | ``V_\alpha + V_\epsilon``, ``V_\alpha + V_\gamma + V_\epsilon``, ``V_\alpha`` |
| subtractive | ``V_\alpha + V_\epsilon``, same, ``V_\alpha`` | ``V_\alpha + V_\gamma + V_\epsilon``, ``V_\alpha + V_\epsilon``, ``V_\alpha`` |

(In the additive and subtractive models, ``\gamma`` is zero at one time and equal at both times for controls, so it is zero for them.)
"

# ╔═╡ 1f20580e-7514-4d82-92f4-a218fc10f7d7
md"""###### The Stan program (`treat_err`):
```stan
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
  array[N] int<lower=0, upper=1> z;
  int<lower=1, upper=3> type;   // 1 replacement, 2 additive, 3 subtractive
  real<lower=0> prior_scale;
}
parameters {
  real delta0;
  real delta1;
  real theta;
  real<lower=0> sigma_alpha;
  real<lower=0> sigma_gamma;
  real<lower=0> sigma_eps;
}
model {
  real Va = square(sigma_alpha);
  real Vg = square(sigma_gamma);
  real Ve = square(sigma_eps);
  matrix[2, 2] S0;
  matrix[2, 2] S1;
  if (type == 1) {
    S0 = [[Va + Vg + Ve, Va + Vg], [Va + Vg, Va + Vg + Ve]];
    S1 = [[Va + Vg + Ve, Va], [Va, Va + Vg + Ve]];
  } else if (type == 2) {
    S0 = [[Va + Ve, Va], [Va, Va + Ve]];
    S1 = [[Va + Ve, Va], [Va, Va + Vg + Ve]];
  } else {
    S0 = [[Va + Ve, Va], [Va, Va + Ve]];
    S1 = [[Va + Vg + Ve, Va], [Va, Va + Ve]];
  }
  delta0 ~ normal(75, 25);
  delta1 ~ normal(75, 25);
  theta ~ normal(0, 10);
  sigma_alpha ~ normal(0, prior_scale);
  sigma_gamma ~ normal(0, prior_scale);
  sigma_eps ~ normal(0, prior_scale);
  for (i in 1:N)
    [x[i], y[i]]' ~ multi_normal([delta0, delta1 + theta * z[i]]', z[i] == 1 ? S1 : S0);
}
```
###### The DynamicHMC translation: the covariance matrices as tuples (var x, cov, var y), and the bivariate normal log density written out, without its constant term (as Stan's `~`)."""

# ╔═╡ cbcc8622-d53c-44e4-8284-65efea4c6d45
begin
	struct TreatErr
		x::Vector{Float64}
		y::Vector{Float64}
		z::Vector{Int}
		type::Int               # 1 replacement, 2 additive, 3 subtractive
		prior_scale::Float64
	end
	# log density of (d1, d2) under a bivariate normal with mean 0 and covariance (s11, s12, s22), without the constant
	# (-Inf when rounding makes the determinant non-positive, far out during warmup: Stan rejects such a point)
	binormal_lpdf(d1, d2, (s11, s12, s22)) = (det = s11 * s22 - s12^2;
		det > 0 ? -log(det) / 2 - (s22 * d1^2 - 2 * s12 * d1 * d2 + s11 * d2^2) / (2 * det) : -Inf)
	function (m::TreatErr)(θ)
		(; delta0, delta1, theta, sigma_alpha, sigma_gamma, sigma_eps) = θ
		Va, Vg, Ve = sigma_alpha^2, sigma_gamma^2, sigma_eps^2
		S0, S1 = m.type == 1 ? ((Va + Vg + Ve, Va + Vg, Va + Vg + Ve), (Va + Vg + Ve, Va, Va + Vg + Ve)) :
			m.type == 2 ? ((Va + Ve, Va, Va + Ve), (Va + Ve, Va, Va + Vg + Ve)) :
			((Va + Ve, Va, Va + Ve), (Va + Vg + Ve, Va, Va + Ve))
		lp = logpdf(Normal(75, 25), delta0) + logpdf(Normal(75, 25), delta1) + logpdf(Normal(0, 10), theta) +
			logpdf(Normal(0, m.prior_scale), sigma_alpha) + logpdf(Normal(0, m.prior_scale), sigma_gamma) +
			logpdf(Normal(0, m.prior_scale), sigma_eps)
		for i in eachindex(m.y)
			lp += binormal_lpdf(m.x[i] - delta0, m.y[i] - delta1 - theta * m.z[i], m.z[i] == 1 ? S1 : S0)
		end
		lp
	end
	t_treat_err = as((delta0 = asℝ, delta1 = asℝ, theta = asℝ, sigma_alpha = asℝ₊, sigma_gamma = asℝ₊, sigma_eps = asℝ₊))
end;

# ╔═╡ 1b2d0f09-f37e-4feb-b9ed-448c21525da1
begin
	function simulate_te(type; n = 1000, δ0 = 70.0, δ1 = 72.0, θ = 5.0, σα = 8.0, σγ = 5.0, σϵ = 3.0, seed = 16)
		rng = Xoshiro(seed)
		z = Int.(rand(rng, n) .< 0.5)
		α = σα .* randn(rng, n)
		g0, g1 = zeros(n), zeros(n)
		for i in 1:n
			if type == :replacement
				g0[i] = σγ * randn(rng)
				g1[i] = z[i] == 1 ? σγ * randn(rng) : g0[i]
			elseif type == :additive
				g1[i] = z[i] == 1 ? σγ * randn(rng) : 0.0
			else
				g0[i] = z[i] == 1 ? σγ * randn(rng) : 0.0
			end
		end
		x = δ0 .+ α .+ g0 .+ σϵ .* randn(rng, n)
		y = δ1 .+ α .+ θ .* z .+ g1 .+ σϵ .* randn(rng, n)
		(N = n, x = x, y = y, z = z)
	end
	ols_theta(d) = (X = hcat(ones(d.N), d.x, d.z); b = X \ d.y; r = d.y - X * b;
		(estimate = b[3], se = sqrt(sum(abs2, r) / (d.N - 3) * inv(X' * X)[3, 3])))
	types = [:replacement, :additive, :subtractive]
	fit_te(d, type, prior_scale, seed) = dhmc_sample(TreatErr(d.x, d.y, d.z, type, prior_scale), t_treat_err; rng = Xoshiro(seed))
end;

# ╔═╡ d0243ba9-3613-41ed-b507-fc5b4156ee06
md" (12.8) Data simulated from each model (1000 students, true ``\theta = 5``), fit with the same model and with the regression of ``y`` on ``x`` and ``z``:"

# ╔═╡ 79ce9c26-93ac-4404-be89-eef79bc52019
begin
	post_te = [posterior_df(fit_te(simulate_te(t), k, 20.0, 16)) for (k, t) in enumerate(types)]
	DataFrame(map(enumerate(types)) do (k, t)
		d = simulate_te(t)
		p = post_te[k]
		o = ols_theta(d)
		(model = t, theta_model = mean(p.theta), se_model = std(p.theta), sigma_gamma = mean(p.sigma_gamma),
		 theta_regression = o.estimate, se_regression = o.se)
	end)
end

# ╔═╡ bffb1178-0c9e-4e03-9b48-1b92bb1ccbc7
md"
The structured models and the simple regression give practically the same estimate and standard error for ``\theta`` (randomization makes the regression valid too); the estimates are within about one standard error of the true 5. The structured models also estimate how the treatment changes the variance and correlation (``\sigma_\gamma``, true value 5).

(12.9) With the unit-level terms integrated out, even 50 students give a stable fit; ``\sigma_\gamma`` is just uncertain, and a tighter half-normal(0, 10) prior changes little. The version with latent ``\alpha_i`` and ``\gamma_i`` as parameters would be much harder to fit with few students (it has the funnels of the measurement error model in the previous notebook):
"

# ╔═╡ 633fbe55-34a0-4ff3-9ee4-e847663c69d1
begin
	runs_129 = [(n = n, prior_scale = s) => fit_te(simulate_te(:replacement; n, seed = 17), 1, s, 17) for n in [50, 200], s in [20.0, 10.0]] |> vec
	DataFrame(map(runs_129) do ((; n, prior_scale), r)
		g = diagnostics(r, ["theta", "sigma_gamma"])
		(n = n, prior_scale = prior_scale, theta = g.mean[1], theta_sd = g.sd[1], sigma_gamma = g.mean[2], sigma_gamma_sd = g.sd[2],
		 max_rhat = maximum(g.rhat), divergent = g.divergent[1])
	end)
end

# ╔═╡ 6e3ecbdf-ae51-4ed6-ad4f-dfeaeb5a5cef
md" (12.10) Data from the simple additive model ``y = 20 + 0.75 x + 5 z + \text{normal}(0, 4)``, fit with the three treatment error models:"

# ╔═╡ 902e4172-8af5-4c55-a8cd-51037ff1e48a
begin
	d_1210 = let
		rng = Xoshiro(18)
		n = 1000
		z = Int.(rand(rng, n) .< 0.5)
		x = 70 .+ 9 .* randn(rng, n)
		y = 20 .+ 0.75 .* x .+ 5 .* z .+ 4 .* randn(rng, n)
		(N = n, x = x, y = y, z = z)
	end
	post_1210 = [posterior_df(fit_te(d_1210, k, 20.0, 18)) for k in 1:3]
	o = ols_theta(d_1210)
	DataFrame(vcat([(model = "regression (true model)", theta = o.estimate, se = o.se)],
		[(model = string(t), theta = mean(post_1210[k].theta), se = std(post_1210[k].theta)) for (k, t) in enumerate(types)]))
end

# ╔═╡ 1ff89ba4-039a-4a0d-9169-3c0a627406cd
md"
The treatment error models assume that ``x`` and ``y`` share the unit effect with coefficient 1, which is wrong here (``b = 0.75``); still, because of randomization, they give practically the same estimate of ``\theta`` as the true regression model, with standard errors about 10% larger.
"

# ╔═╡ 15da99b1-5bdb-48ab-b92b-b0ce6827e752
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl with the data and seeds of the CmdStan notebook, and the DynamicHMC posteriors side by side (`z`: difference of the means in Stan posterior sds). Set `BWP_STAN=true` (and have a CmdStan installation) to run it.

All 20 fits of the sum of exponentials and the 10 fits of the treatment error model are compared. The Stan program of each is compiled once (`compare_with_stan` with the same name), and the rows are labeled afterwards. Where ``|z| < 0.1`` is not meaningful: `free_b2_0.2_sigma_0.2` (both samplers fail, ``b_2`` drifts to infinity, `z` NaN for ``b_2`` and up to 0.2 for the other parameters), `free_b2_0.2_sigma_0.05` (the DynamicHMC run fails where Stan's run succeeds, see exercise 12.2(b); ``|z|`` up to 0.43), `prior_2.0` (neither run mixes, ``|z|`` up to 0.53) and `prior_1.0` (divergent transitions in both runs and a bulk-ESS of about 320 here, ``|z|`` up to 0.15). All other comparisons agree within ``|z| < 0.1`` (largest about 0.06)."

# ╔═╡ bd41f11d-94ab-458a-a17b-2ab35f6e5a46
stan_sum_exp = "
data {
  int<lower=0> N;
  vector[N] x;
  vector<lower=0>[N] y;
  int<lower=0, upper=1> known_b;
  vector[2] b_known;
  int<lower=0, upper=1> use_prior;
  real<lower=0> prior_scale;
}
parameters {
  vector<lower=0>[2] a;
  positive_ordered[known_b ? 0 : 2] b_free;
  real<lower=0> sigma;
}
transformed parameters {
  vector[2] b = known_b ? b_known : b_free;
}
model {
  if (use_prior) {
    a ~ normal(0, prior_scale);
    b_free ~ normal(0, prior_scale);
    sigma ~ normal(0, prior_scale);
  }
  y ~ lognormal(log(a[1] * exp(-b[1] * x) + a[2] * exp(-b[2] * x)), sigma);
}
";

# ╔═╡ b7970a16-53f7-409a-9f77-d36d08e6abac
stan_treat_err = "
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
  array[N] int<lower=0, upper=1> z;
  int<lower=1, upper=3> type;   // 1 replacement, 2 additive, 3 subtractive
  real<lower=0> prior_scale;
}
parameters {
  real delta0;
  real delta1;
  real theta;
  real<lower=0> sigma_alpha;
  real<lower=0> sigma_gamma;
  real<lower=0> sigma_eps;
}
model {
  real Va = square(sigma_alpha);
  real Vg = square(sigma_gamma);
  real Ve = square(sigma_eps);
  matrix[2, 2] S0;
  matrix[2, 2] S1;
  if (type == 1) {
    S0 = [[Va + Vg + Ve, Va + Vg], [Va + Vg, Va + Vg + Ve]];
    S1 = [[Va + Vg + Ve, Va], [Va, Va + Vg + Ve]];
  } else if (type == 2) {
    S0 = [[Va + Ve, Va], [Va, Va + Ve]];
    S1 = [[Va + Ve, Va], [Va, Va + Vg + Ve]];
  } else {
    S0 = [[Va + Ve, Va], [Va, Va + Ve]];
    S1 = [[Va + Vg + Ve, Va], [Va, Va + Ve]];
  }
  delta0 ~ normal(75, 25);
  delta1 ~ normal(75, 25);
  theta ~ normal(0, 10);
  sigma_alpha ~ normal(0, prior_scale);
  sigma_gamma ~ normal(0, prior_scale);
  sigma_eps ~ normal(0, prior_scale);
  for (i in 1:N)
    [x[i], y[i]]' ~ multi_normal([delta0, delta1 + theta * z[i]]', z[i] == 1 ? S1 : S0);
}
";

# ╔═╡ 7a4c2ee5-4f05-4f3c-a0c9-27bf4ea38a8b
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 70ffdb37-7785-4dd1-a684-78df044e9f71
if compare_stan
	using CmdStan
end

# ╔═╡ ee0b7c62-d305-4256-9bc8-2f3a3c61f1a2
if compare_stan
	vars_se = ["a.1", "a.2", "b.1", "b.2", "sigma"]
	# compile each Stan program once: run it under one name, then label the results
	function relabel(res, label)
		res.comparison.model .= label
		(; res..., timing = merge(res.timing, (model = label,)))
	end
	cmp_se(label, run) = relabel(compare_with_stan("sum_exp_known", stan_sum_exp, run.data, run.post; seed = 15,
		params = run.data.known_b == 1 ? ["a.1", "a.2", "sigma"] : vars_se), "sum_exp_" * label)
	res_se = vcat([cmp_se("known_a2_$(k.a2)_sigma_$(k.sigma)", v) for (k, v) in runs_a],
		[cmp_se("free_b2_$(k.b2)_sigma_$(k.sigma)", v) for (k, v) in runs_b],
		[cmp_se("prior_$(k.prior_scale)", v) for (k, v) in runs_c])
	vcat([res.comparison for res in res_se]...)
end

# ╔═╡ 30febe6a-4287-436c-84fd-2157834c9847
if compare_stan
	res_te = vcat([relabel(compare_with_stan("treat_err", stan_treat_err, merge(simulate_te(t), (type = k, prior_scale = 20.0)), post_te[k]; seed = 16), "treat_err_$(t)")
			for (k, t) in enumerate(types)],
		[relabel(compare_with_stan("treat_err", stan_treat_err, merge(simulate_te(:replacement; n, seed = 17), (type = 1, prior_scale = s)),
			posterior_df(r); seed = 17), "treat_err_n$(n)_prior$(Int(s))") for ((; n, prior_scale), r) in runs_129 for s in (prior_scale,)],
		[relabel(compare_with_stan("treat_err", stan_treat_err, merge(d_1210, (type = k, prior_scale = 20.0)), post_1210[k]; seed = 18), "treat_err_1210_$(t)")
			for (k, t) in enumerate(types)])
	vcat([res.comparison for res in res_te]...)
end

# ╔═╡ 185b2736-c152-49be-a657-e5ba86170607
if compare_stan
	stan_comparison = vcat([res.comparison for res in vcat(res_se, res_te)]...; cols = :union)
end

# ╔═╡ d54ee52c-b8a9-4c80-8846-32f40b6ba4a4
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ 67e96ff7-32eb-4b85-86e0-9d7aadc7cae9
if compare_stan
	stan_timing = DataFrame([res.timing for res in vcat(res_se, res_te)])
end

# ╔═╡ Cell order:
# ╠═12c88b23-1dd3-4d3e-a1bc-0d597223a1e2
# ╠═bd864ff2-b88f-4b3b-9313-74120e1e445f
# ╠═2a005235-b788-42b1-99a9-e89185ad16d1
# ╟─4855925a-63ab-4a3d-8cc3-f06c7bf902d1
# ╟─3a6c921a-ddf3-410e-b86d-5227a8faee0f
# ╠═b32e7a31-d32c-423e-ab3d-efc9488e07f9
# ╟─35373758-dc9c-4e80-85fa-8b27c39c7423
# ╠═b2ef3feb-d572-46cc-9c05-ec2ef31769bd
# ╟─2a037a9a-a233-4383-ba44-d589e74085a6
# ╟─2d6df951-6305-485a-adda-07936d607ce5
# ╠═e4596feb-94bc-4a43-a50a-cd272d0452d0
# ╠═a7d17671-7eff-4f92-80cb-4d6cdd7f541b
# ╟─5ced0f8c-9737-4dc5-8927-981bc0d03b6e
# ╠═bb3e74dd-27cf-4de2-9c22-d12ebdb3017a
# ╟─af06d779-7eac-40c5-88dd-82d87c36db08
# ╠═82544683-8032-47a5-bd66-9daa2616a1a9
# ╟─e78c15de-f9d0-49d5-8349-637e159db9eb
# ╟─3f9a962e-c48b-4260-9ec7-8ac6b8e0084f
# ╠═f486b8d9-77f0-489f-90ae-f4c75dbd06b1
# ╟─5d74a14c-52cb-4c3a-81c9-f9e906cbd59f
# ╟─819564cc-d6c8-4ee0-af85-620b2d328fba
# ╟─7cf627f9-9dfd-4ae3-9149-41e36050b35a
# ╟─1f20580e-7514-4d82-92f4-a218fc10f7d7
# ╠═cbcc8622-d53c-44e4-8284-65efea4c6d45
# ╠═1b2d0f09-f37e-4feb-b9ed-448c21525da1
# ╟─d0243ba9-3613-41ed-b507-fc5b4156ee06
# ╠═79ce9c26-93ac-4404-be89-eef79bc52019
# ╟─bffb1178-0c9e-4e03-9b48-1b92bb1ccbc7
# ╠═633fbe55-34a0-4ff3-9ee4-e847663c69d1
# ╟─6e3ecbdf-ae51-4ed6-ad4f-dfeaeb5a5cef
# ╠═902e4172-8af5-4c55-a8cd-51037ff1e48a
# ╟─1ff89ba4-039a-4a0d-9169-3c0a627406cd
# ╟─15da99b1-5bdb-48ab-b92b-b0ce6827e752
# ╠═bd41f11d-94ab-458a-a17b-2ab35f6e5a46
# ╠═b7970a16-53f7-409a-9f77-d36d08e6abac
# ╠═7a4c2ee5-4f05-4f3c-a0c9-27bf4ea38a8b
# ╠═70ffdb37-7785-4dd1-a684-78df044e9f71
# ╠═ee0b7c62-d305-4256-9bc8-2f3a3c61f1a2
# ╠═30febe6a-4287-436c-84fd-2157834c9847
# ╠═185b2736-c152-49be-a657-e5ba86170607
# ╟─d54ee52c-b8a9-4c80-8846-32f40b6ba4a4
# ╠═67e96ff7-32eb-4b85-86e0-9d7aadc7cae9
