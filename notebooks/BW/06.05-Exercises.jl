### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 3acfda01-fdc9-442e-9336-da5de944cc21
using Pkg

# ╔═╡ c65464f0-455f-4dc2-b4e8-ab7f317b04fb
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ f89cff53-c203-4846-9d2c-088017f5640e
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ f94f96f4-ac1e-4060-bb6b-371e2da74527
md" ## Chapter 6.5 - Using simulations: exercises."

# ╔═╡ 5ec345d4-73d3-44c6-af2a-0ea09d3d1201
md" ##### Set page layout for notebook."

# ╔═╡ 21d067ea-8ed1-4d39-b673-0b299c4bdfda
notebook_layout()

# ╔═╡ ee26a3fe-57fb-4c92-8b99-e226c3061df8
md"""
Worked versions of exercises 6.4 (a linear model fit to data with ``t_4`` errors), 6.6 (exact, rounded and censored observations) and 6.7-6.8 (a Latin square experiment, on the original and the log scale). These are not in the book's code.

The Stan models of the CmdStan notebook are fitted here with DynamicHMC.jl; their `transformed parameters` and `generated quantities` are computed in Julia from the draws. The Stan programs themselves run in the comparison section at the end.
"""

# ╔═╡ c9c7d248-cbcf-4638-9f74-27a4d3d3efc0
md" ### Exercise 6.4: coverage of 50% intervals when the errors are ``t_4``."

# ╔═╡ efb45380-a921-40fb-bca9-73d7ab33d9bb
md"""
``y = 3 + 0.1 x_1 + 0.5 x_2 + \text{error}``, with ``x_1 = 1, \ldots, 100``, ``x_2`` equally likely 0 or 1, and errors ``t_4`` with scale 5, fit with a normal linear regression (flat priors):
```stan
data {
  int<lower=0> N;
  vector[N] x1;
  vector[N] x2;
  vector[N] y;
}
parameters {
  real b0, b1, b2;
  real<lower=0> sigma;
}
model {
  y ~ normal(b0 + b1 * x1 + b2 * x2, sigma);
}
```
###### The DynamicHMC translation:"""

# ╔═╡ ea4ff4f4-817b-4224-8548-95407fb9408b
begin
	struct Linear2
		x1::Vector{Float64}
		x2::Vector{Float64}
		y::Vector{Float64}
	end
	(m::Linear2)(θ) = sum(logpdf.(Normal.(θ.b0 .+ θ.b1 .* m.x1 .+ θ.b2 .* m.x2, θ.sigma), m.y))
	t_linear2 = as((b0 = asℝ, b1 = asℝ, b2 = asℝ, sigma = asℝ₊))
end;

# ╔═╡ c6eca1de-2fe6-4c96-b212-96863910ffea
md" ###### As in the CmdStan notebook (`num_samples = 500`), each fit has 4 chains of 500 draws."

# ╔═╡ 94e775cc-9d41-4924-b504-de67fae25c97
begin
	truth = (b0 = 3.0, b1 = 0.1, b2 = 0.5)
	function simulate_t(seed)
		rng = Xoshiro(seed)
		x1 = collect(1.0:100.0)
		x2 = Float64.(rand(rng, Bool, 100))
		(N = 100, x1 = x1, x2 = x2, y = truth.b0 .+ truth.b1 .* x1 .+ truth.b2 .* x2 .+ 5 .* rand(rng, TDist(4), 100))
	end
	function fit_t4(seed)
		d = simulate_t(seed)
		posterior_df(dhmc_sample(Linear2(d.x1, d.x2, d.y), t_linear2; ndraws = 500, rng = Xoshiro(seed)))
	end
	function covered_50(seed)
		post = fit_t4(seed)
		NamedTuple(k => quantile(post[:, string(k)], 0.25) <= v <= quantile(post[:, string(k)], 0.75) for (k, v) in pairs(truth))
	end
end;

# ╔═╡ 3963d0d9-427b-4369-8fdd-9d39a88719c0
md"
(a) One simulated dataset:
"

# ╔═╡ d0a1bda9-0b34-4fee-a31b-a892e8d4577b
covered_50(1)

# ╔═╡ 6967e473-6c63-484f-a44f-e3b8ac950579
md"
(b) 100 replications; with correct coverage each share would be near 0.5 (± 0.05 from simulation variability):
"

# ╔═╡ 5dead375-c255-4d52-a068-70228afc591e
coverage_t4 = combine(DataFrame(covered_50.(1:100)), All() .=> mean; renamecols = false)

# ╔═╡ 27c115a0-98ea-4c0d-8ab8-8f856cbbde5e
md"
The coverage of the coefficients stays close to nominal: with 100 data points the least-squares coefficients are close to normal even when the errors are not.
"

# ╔═╡ 8e95c822-15ce-4590-8e13-bd2a61f52cea
md" ### Exercise 6.6: exact, rounded and censored observations."

# ╔═╡ 2781caf3-51b7-48c3-afc6-2beba11bde38
md"
``y_i \sim \text{normal}(\alpha + \beta x_i, \sigma)`` with flat priors. Exact values contribute the normal density, rounded values the probability of their rounding interval, censored values the probability beyond the bound.
"

# ╔═╡ 9afb32ac-9109-4527-84d0-ac1fbcfd09ec
begin
	exact = (x = [0.0, 1, 2, 3, 7], y = [108.0, 124, 142, 138, 163])
	rounded = (x = [2.0, 7], lower = [125.0, 155], upper = [135.0, 165])
	below = (x = [6.0], U = [150.0])          # y less than U
	above = (x = [11.0, 15], L = [200.0, 200])  # y more than L
end;

# ╔═╡ 18f8b267-5886-4176-b930-b4b553480845
md"""###### The Stan model `mixed_obs`:
```stan
data {
  int N_exact, N_round, N_below, N_above;
  vector[N_exact] x_exact;
  vector[N_exact] y_exact;
  vector[N_round] x_round;
  vector[N_round] lo;
  vector[N_round] hi;
  vector[N_below] x_below;
  vector[N_below] U;
  vector[N_above] x_above;
  vector[N_above] L;
}
parameters {
  real alpha, beta;
  real<lower=0> sigma;
}
model {
  y_exact ~ normal(alpha + beta * x_exact, sigma);
  for (i in 1:N_round)
    target += log_diff_exp(normal_lcdf(hi[i] | alpha + beta * x_round[i], sigma),
                           normal_lcdf(lo[i] | alpha + beta * x_round[i], sigma));
  for (i in 1:N_below)
    target += normal_lcdf(U[i] | alpha + beta * x_below[i], sigma);
  for (i in 1:N_above)
    target += normal_lccdf(L[i] | alpha + beta * x_above[i], sigma);
}
```
###### The DynamicHMC translation: Stan's `normal_lcdf` and `normal_lccdf` are `logcdf` and `logccdf` of a `Normal`, and `log_diff_exp(u, v)` is ``u + \log(1 - e^{v - u})``, `u + log1mexp(v - u)`."""

# ╔═╡ 6947cea1-49a8-4304-a1f7-191a8da5d89a
begin
	struct MixedObs
		x_exact::Vector{Float64}
		y_exact::Vector{Float64}
		x_round::Vector{Float64}
		lo::Vector{Float64}
		hi::Vector{Float64}
		x_below::Vector{Float64}
		U::Vector{Float64}
		x_above::Vector{Float64}
		L::Vector{Float64}
	end
	function (m::MixedObs)(θ)
		(; alpha, beta, sigma) = θ
		lp = sum(logpdf.(Normal.(alpha .+ beta .* m.x_exact, sigma), m.y_exact))
		for i in eachindex(m.x_round)
			d = Normal(alpha + beta * m.x_round[i], sigma)
			u, v = logcdf(d, m.hi[i]), logcdf(d, m.lo[i])
			lp += u + log1mexp(v - u)
		end
		for i in eachindex(m.x_below)
			lp += logcdf(Normal(alpha + beta * m.x_below[i], sigma), m.U[i])
		end
		for i in eachindex(m.x_above)
			lp += logccdf(Normal(alpha + beta * m.x_above[i], sigma), m.L[i])
		end
		lp
	end
	t_mixed_obs = as((alpha = asℝ, beta = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 1b3a520a-d348-4ae8-8fe9-c021c37c0566
md" ###### As in the CmdStan notebook (`num_samples = 250`): 4 chains of 250 draws. At DynamicHMC's random starting points near zero the probability of a rounding interval underflows to 0 (log density `-Inf`); Stan then retries another random start, DynamicHMC stops. The chains therefore start at a plausible point, ``\alpha = 100``, ``\beta = 5``, ``\sigma = 10``."

# ╔═╡ e3d44cf9-ebb8-4cec-8b35-4a018d3373e8
begin
	mixed_data = (N_exact = 5, N_round = 2, N_below = 1, N_above = 2,
		x_exact = exact.x, y_exact = exact.y, x_round = rounded.x, lo = rounded.lower, hi = rounded.upper,
		x_below = below.x, U = below.U, x_above = above.x, L = above.L)
	m_mixed = MixedObs(exact.x, exact.y, rounded.x, rounded.lower, rounded.upper, below.x, below.U, above.x, above.L)
	r_mixed = dhmc_sample(m_mixed, t_mixed_obs; ndraws = 250, rng = Xoshiro(1),
		init = (alpha = 100.0, beta = 5.0, sigma = 10.0))
	post_mixed = posterior_df(r_mixed)
	DataFrame(parameter = ["alpha", "beta", "sigma"],
		median = [median(post_mixed[:, p]) for p in ("alpha", "beta", "sigma")],
		q25 = [quantile(post_mixed[:, p], 0.25) for p in ("alpha", "beta", "sigma")],
		q75 = [quantile(post_mixed[:, p], 0.75) for p in ("alpha", "beta", "sigma")])
end

# ╔═╡ 1110b9b4-8bc3-490d-867e-39d8064348ae
md"
(1000 draws: 4 chains of 250.) The two observations above 200 at ``x = 11`` and ``15`` pull the slope up compared with a fit to the exact values alone:
"

# ╔═╡ 0cc0f651-4cf3-4052-856a-f8cfd4a14334
let
	X = [ones(5) exact.x]
	(least_squares_exact_only = X \ exact.y,)
end

# ╔═╡ 837bdc93-792b-4d57-93b6-f10deaadcbb2
md" ### Exercises 6.7-6.8: a Latin square experiment."

# ╔═╡ 808bd2ef-7a2a-40dc-8047-f8c719d3b40b
md"
Millet yields (grams per inch of spacing) in a 5 × 5 Latin square (Snedecor and Cochran, 1989); treatments A-E are row spacings of 2, 4, 6, 8 and 10 inches.
"

# ╔═╡ 700aa396-0606-4694-b592-fc2dcfcb0d95
millet = let
	layout = ["B" "E" "A" "C" "D"; "D" "A" "E" "B" "C"; "E" "B" "C" "D" "A"; "A" "C" "D" "E" "B"; "C" "D" "B" "A" "E"]
	yields = [257 230 279 287 202; 245 283 245 280 260; 182 252 280 246 250; 203 204 227 193 259; 231 271 266 334 338]
	DataFrame(row = vec(repeat(1:5, 1, 5)), col = vec(repeat((1:5)', 5, 1)),
		treatment = vec(layout), spacing = 2 .* (Int.(first.(vec(layout))) .- Int('A') .+ 1), y = Float64.(vec(yields)))
end

# ╔═╡ 7dc4770c-1aed-4006-840d-e0e7e94d744d
md"""
``y_i \sim \text{normal}(\mu + r_{\text{row}[i]} + c_{\text{col}[i]} + t_{\text{trt}[i]}, \sigma)``, with each batch of effects normal(0, ``s_{\text{batch}}``). Priors: ``\mu \sim \text{normal}(250, 100)`` and all scales half-normal(0, 50), weak given yields of about 250 that vary by tens. Non-centered parameterization. The generated quantities give the pointwise log likelihood for LOO; a `log_scale` flag fits the model to ``\log y`` instead, with priors scaled to match (sd 50 on the original scale is about 0.2 on the log scale near 250), and adds the Jacobian ``-\log y`` so that both models are compared on the scale of ``y``.
```stan
data {
  int<lower=0> N;
  array[N] int<lower=1, upper=5> row, col, trt;
  vector<lower=0>[N] y;
  int<lower=0, upper=1> log_scale;
}
transformed data {
  vector[N] y_model = log_scale ? log(y) : y;
  real loc = log_scale ? log(250) : 250;
  real scale = log_scale ? 0.2 : 50;
}
parameters {
  real mu;
  vector<lower=0>[4] s;  // rows, columns, treatments, residual
  vector[5] r_raw, c_raw, t_raw;
}
transformed parameters {
  vector[5] r = s[1] * r_raw;
  vector[5] c = s[2] * c_raw;
  vector[5] t = s[3] * t_raw;
}
model {
  mu ~ normal(loc, 2 * scale);
  s ~ normal(0, scale);
  r_raw ~ std_normal();
  c_raw ~ std_normal();
  t_raw ~ std_normal();
  y_model ~ normal(mu + r[row] + c[col] + t[trt], s[4]);
}
generated quantities {
  vector[N] log_lik;
  for (i in 1:N)
    log_lik[i] = normal_lpdf(y_model[i] | mu + r[row[i]] + c[col[i]] + t[trt[i]], s[4])
                 - (log_scale ? log(y[i]) : 0);
}
```
###### The DynamicHMC translation: the `transformed data` are computed by the constructor `LatinSquare(d, log_scale)`, `loglik_terms` is `log_lik`, and the log density is the prior plus its sum (the Jacobian term ``-\log y`` is a constant there). `latin_tp` adds the `transformed parameters` to the draws."""

# ╔═╡ 8506c93d-cf81-4998-8f3d-bea51bf09bc3
begin
	struct LatinSquare
		row::Vector{Int}
		col::Vector{Int}
		trt::Vector{Int}
		y::Vector{Float64}
		log_scale::Bool
		y_model::Vector{Float64}
		loc::Float64
		scale::Float64
	end
	LatinSquare(row, col, trt, y, log_scale::Bool) = LatinSquare(row, col, trt, y, log_scale,
		log_scale ? log.(y) : y, log_scale ? log(250) : 250.0, log_scale ? 0.2 : 50.0)
	function loglik_terms(m::LatinSquare, θ)
		(; mu, s, r_raw, c_raw, t_raw) = θ
		[logpdf(Normal(mu + s[1] * r_raw[m.row[i]] + s[2] * c_raw[m.col[i]] + s[3] * t_raw[m.trt[i]], s[4]), m.y_model[i]) -
			(m.log_scale ? log(m.y[i]) : 0.0) for i in eachindex(m.y)]
	end
	function (m::LatinSquare)(θ)
		(; mu, s, r_raw, c_raw, t_raw) = θ
		logpdf(Normal(m.loc, 2 * m.scale), mu) + sum(x -> logpdf(Normal(0, m.scale), x), s) +
			sum(x -> logpdf(Normal(), x), r_raw) + sum(x -> logpdf(Normal(), x), c_raw) +
			sum(x -> logpdf(Normal(), x), t_raw) + sum(loglik_terms(m, θ))
	end
	t_latin_square = as((mu = asℝ, s = as(Vector, asℝ₊, 4), r_raw = as(Vector, 5), c_raw = as(Vector, 5), t_raw = as(Vector, 5)))
	# transformed parameters r, c and t, added to the draws
	function latin_tp!(post)
		for (name, k) in (("r", 1), ("c", 2), ("t", 3)), j in 1:5
			post[!, "$name.$j"] = post[:, "s.$k"] .* post[:, "$(name)_raw.$j"]
		end
		post
	end
end;

# ╔═╡ afb0833f-7662-4517-8473-cfb60b801cc5
md" ###### Stan's `Sample(delta = 0.99)` is a target acceptance rate of 0.99 in the step size adaptation:"

# ╔═╡ 5348a545-10d7-4d69-8d04-2e9c7c0f444e
begin
	latin_data(log_scale) = (N = 25, row = millet.row, col = millet.col,
		trt = Int.(first.(millet.treatment)) .- Int('A') .+ 1, y = millet.y, log_scale = log_scale)
	latin_model(log_scale) = let d = latin_data(log_scale)
		LatinSquare(d.row, d.col, d.trt, d.y, log_scale == 1)
	end
	delta_99 = default_warmup_stages(; stepsize_adaptation = DualAveraging(δ = 0.99))
	m_latin, m_latin_log = latin_model(0), latin_model(1)
	r_latin = dhmc_sample(m_latin, t_latin_square; rng = Xoshiro(1), warmup_stages = delta_99)
	r_latin_log = dhmc_sample(m_latin_log, t_latin_square; rng = Xoshiro(1), warmup_stages = delta_99)
	post_latin = latin_tp!(posterior_df(r_latin))
	post_latin_log = latin_tp!(posterior_df(r_latin_log))
	let s = dhmc_summary(post_latin)
		s = s[occursin.(r"^(mu|s\.|t\.)", s.parameters), :]
		s[!, "5%"] = [quantile(post_latin[!, p], 0.05) for p in s.parameters]
		s[!, "95%"] = [quantile(post_latin[!, p], 0.95) for p in s.parameters]
		s[:, [:parameters, :mean, :std, Symbol("5%"), Symbol("95%"), :ess, :rhat]]
	end
end

# ╔═╡ 86b278c7-3568-4674-b074-fcc2eb697959
tree_summary(r_latin)

# ╔═╡ c390736d-90f9-4fd0-8902-3f4a1754452d
let
	post = post_latin
	f = Figure(; size = (1000, 400))
	ax = Axis(f[1, 1]; title = "Treatment effects (posterior median, 50% and 90%)", xlabel = "Spacing (inches)", ylabel = "Effect on yield")
	for k in 1:5
		t = post[:, "t.$k"]
		lines!(ax, [2k, 2k], quantile(t, [0.05, 0.95]); color = :red, linewidth = 1)
		lines!(ax, [2k, 2k], quantile(t, [0.25, 0.75]); color = :red, linewidth = 4)
	end
	scatter!(ax, 2 .* (1:5), [median(post[:, "t.$k"]) for k in 1:5]; color = :black)
	ax = Axis(f[1, 2]; title = "Data and fitted values", xlabel = "Fitted yield", ylabel = "Observed yield")
	fitted = [median(post.mu .+ post[:, "r.$(r.row)"] .+ post[:, "c.$(r.col)"] .+ post[:, "t.$(Int(r.treatment[1]) - Int('A') + 1)"]) for r in eachrow(millet)]
	scatter!(ax, fitted, millet.y; color = :black)
	text!(ax, fitted, millet.y; text = millet.treatment, offset = (4, 0), fontsize = 11)
	ablines!(ax, 0, 1; color = :grey, linestyle = :dash)
	f
end

# ╔═╡ 2e99c22d-e24d-4ce0-9064-d9f2300d9855
md"
The scale of the treatment effects is small compared with the rows, columns and residual: 25 plots say little about spacing. Comparing the two scales with PSIS-LOO (on the scale of ``y``, thanks to the Jacobian):
"

# ╔═╡ 5410c773-6ab6-4bb8-8997-c9c21be99879
let
	rows = map(["original scale" => (m_latin, r_latin), "log scale" => (m_latin_log, r_latin_log)]) do (name, (m, r))
		ll = pointwise_loglik(θ -> loglik_terms(m, θ), r)
		loo, loos, ks = psisloo(ll)
		(model = name, elpd_loo = loo, max_pareto_k = maximum(ks))
	end
	DataFrame(rows)
end

# ╔═╡ 27c55f78-8ce6-4a41-94e2-05e0f44a43e3
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, and the DynamicHMC posteriors side by side (`z`: difference of the means in Stan posterior sds). `linear2` is compared for the first simulated dataset of exercise 6.4; `latin_square` on both scales, including the transformed parameters `r`, `c` and `t`. `mixed_obs` and `latin_square` on the log scale are compared with longer runs on both sides, 4 chains of 5000 draws: with the notebook's runs (4 × 250 draws for `mixed_obs`, 4 × 1000 for `latin_square`) the Monte Carlo error of the two runs gives \|z\| up to 0.17 (`mixed_obs` `beta`) and 0.11 (log-scale `s.4`), with the longer runs it is below 0.1. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 485cb23c-26a5-49d6-bd0c-449cd0611d5a
stan_linear2 = "
data {
  int<lower=0> N;
  vector[N] x1;
  vector[N] x2;
  vector[N] y;
}
parameters {
  real b0, b1, b2;
  real<lower=0> sigma;
}
model {
  y ~ normal(b0 + b1 * x1 + b2 * x2, sigma);
}
";

# ╔═╡ 356b55d2-0851-44db-adb8-efc469d382cd
stan_mixed_obs = "
data {
  int N_exact, N_round, N_below, N_above;
  vector[N_exact] x_exact;
  vector[N_exact] y_exact;
  vector[N_round] x_round;
  vector[N_round] lo;
  vector[N_round] hi;
  vector[N_below] x_below;
  vector[N_below] U;
  vector[N_above] x_above;
  vector[N_above] L;
}
parameters {
  real alpha, beta;
  real<lower=0> sigma;
}
model {
  y_exact ~ normal(alpha + beta * x_exact, sigma);
  for (i in 1:N_round)
    target += log_diff_exp(normal_lcdf(hi[i] | alpha + beta * x_round[i], sigma),
                           normal_lcdf(lo[i] | alpha + beta * x_round[i], sigma));
  for (i in 1:N_below)
    target += normal_lcdf(U[i] | alpha + beta * x_below[i], sigma);
  for (i in 1:N_above)
    target += normal_lccdf(L[i] | alpha + beta * x_above[i], sigma);
}
";

# ╔═╡ fd957720-3a75-4eca-b969-c77df5aa8df2
stan_latin_square = "
data {
  int<lower=0> N;
  array[N] int<lower=1, upper=5> row, col, trt;
  vector<lower=0>[N] y;
  int<lower=0, upper=1> log_scale;
}
transformed data {
  vector[N] y_model = log_scale ? log(y) : y;
  real loc = log_scale ? log(250) : 250;
  real scale = log_scale ? 0.2 : 50;
}
parameters {
  real mu;
  vector<lower=0>[4] s;  // rows, columns, treatments, residual
  vector[5] r_raw, c_raw, t_raw;
}
transformed parameters {
  vector[5] r = s[1] * r_raw;
  vector[5] c = s[2] * c_raw;
  vector[5] t = s[3] * t_raw;
}
model {
  mu ~ normal(loc, 2 * scale);
  s ~ normal(0, scale);
  r_raw ~ std_normal();
  c_raw ~ std_normal();
  t_raw ~ std_normal();
  y_model ~ normal(mu + r[row] + c[col] + t[trt], s[4]);
}
generated quantities {
  vector[N] log_lik;
  for (i in 1:N)
    log_lik[i] = normal_lpdf(y_model[i] | mu + r[row[i]] + c[col[i]] + t[trt[i]], s[4])
                 - (log_scale ? log(y[i]) : 0);
}
";

# ╔═╡ 5e84cb1e-f835-4aa8-8e39-eeac5d2c524d
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 1ae434fb-0d43-4d4d-a5bf-7d7c61e198f3
if compare_stan
	using CmdStan
end

# ╔═╡ 72967037-d0f3-4eaa-b3e9-01625d08edd0
if compare_stan
	res_linear2 = compare_with_stan("linear2", stan_linear2, simulate_t(1), fit_t4(1);
		method = Sample(; num_samples = 500), seed = 1)
	res_linear2.comparison
end

# ╔═╡ 1fbd196e-2329-4784-a114-df9565a69ef6
if compare_stan
	res_mixed = let
		post_long = posterior_df(dhmc_sample(m_mixed, t_mixed_obs; ndraws = 5000, rng = Xoshiro(1),
			init = (alpha = 100.0, beta = 5.0, sigma = 10.0)))
		compare_with_stan("mixed_obs", stan_mixed_obs, mixed_data, post_long;
			method = Sample(; num_samples = 5000), seed = 1)
	end
	res_mixed.comparison
end

# ╔═╡ 4d6d395b-a7db-40ba-a11b-e7a2a0c3b67d
if compare_stan
	res_latin = compare_with_stan("latin_square", stan_latin_square, latin_data(0), post_latin;
		method = Sample(; delta = 0.99), seed = 1)
	res_latin.comparison
end

# ╔═╡ da34b1f7-4fe3-4752-9c9b-4344c5df764f
if compare_stan
	res_latin_log = let
		post_long = latin_tp!(posterior_df(dhmc_sample(m_latin_log, t_latin_square; ndraws = 5000,
			rng = Xoshiro(1), warmup_stages = delta_99)))
		compare_with_stan("latin_square_log", stan_latin_square, latin_data(1), post_long;
			method = Sample(; num_samples = 5000, delta = 0.99), seed = 1)
	end
	res_latin_log.comparison
end

# ╔═╡ 508c29dc-3dd4-4455-8cb7-176fd0e3e965
if compare_stan
	stan_comparison = vcat(res_linear2.comparison, res_mixed.comparison, res_latin.comparison,
		res_latin_log.comparison; cols = :union)
end

# ╔═╡ fb0f4ec2-837b-4ac8-8c0f-f1bd1bc6853a
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ f3004b8d-aff8-42b0-87f9-ec050859d1e6
if compare_stan
	stan_timing = DataFrame([res_linear2.timing, res_mixed.timing, res_latin.timing, res_latin_log.timing])
end

# ╔═╡ Cell order:
# ╠═3acfda01-fdc9-442e-9336-da5de944cc21
# ╠═c65464f0-455f-4dc2-b4e8-ab7f317b04fb
# ╠═f89cff53-c203-4846-9d2c-088017f5640e
# ╟─f94f96f4-ac1e-4060-bb6b-371e2da74527
# ╟─5ec345d4-73d3-44c6-af2a-0ea09d3d1201
# ╠═21d067ea-8ed1-4d39-b673-0b299c4bdfda
# ╟─ee26a3fe-57fb-4c92-8b99-e226c3061df8
# ╟─c9c7d248-cbcf-4638-9f74-27a4d3d3efc0
# ╟─efb45380-a921-40fb-bca9-73d7ab33d9bb
# ╠═ea4ff4f4-817b-4224-8548-95407fb9408b
# ╟─c6eca1de-2fe6-4c96-b212-96863910ffea
# ╠═94e775cc-9d41-4924-b504-de67fae25c97
# ╟─3963d0d9-427b-4369-8fdd-9d39a88719c0
# ╠═d0a1bda9-0b34-4fee-a31b-a892e8d4577b
# ╟─6967e473-6c63-484f-a44f-e3b8ac950579
# ╠═5dead375-c255-4d52-a068-70228afc591e
# ╟─27c115a0-98ea-4c0d-8ab8-8f856cbbde5e
# ╟─8e95c822-15ce-4590-8e13-bd2a61f52cea
# ╟─2781caf3-51b7-48c3-afc6-2beba11bde38
# ╠═9afb32ac-9109-4527-84d0-ac1fbcfd09ec
# ╟─18f8b267-5886-4176-b930-b4b553480845
# ╠═6947cea1-49a8-4304-a1f7-191a8da5d89a
# ╟─1b3a520a-d348-4ae8-8fe9-c021c37c0566
# ╠═e3d44cf9-ebb8-4cec-8b35-4a018d3373e8
# ╟─1110b9b4-8bc3-490d-867e-39d8064348ae
# ╠═0cc0f651-4cf3-4052-856a-f8cfd4a14334
# ╟─837bdc93-792b-4d57-93b6-f10deaadcbb2
# ╟─808bd2ef-7a2a-40dc-8047-f8c719d3b40b
# ╠═700aa396-0606-4694-b592-fc2dcfcb0d95
# ╟─7dc4770c-1aed-4006-840d-e0e7e94d744d
# ╠═8506c93d-cf81-4998-8f3d-bea51bf09bc3
# ╟─afb0833f-7662-4517-8473-cfb60b801cc5
# ╠═5348a545-10d7-4d69-8d04-2e9c7c0f444e
# ╠═86b278c7-3568-4674-b074-fcc2eb697959
# ╠═c390736d-90f9-4fd0-8902-3f4a1754452d
# ╟─2e99c22d-e24d-4ce0-9064-d9f2300d9855
# ╠═5410c773-6ab6-4bb8-8997-c9c21be99879
# ╟─27c55f78-8ce6-4a41-94e2-05e0f44a43e3
# ╠═485cb23c-26a5-49d6-bd0c-449cd0611d5a
# ╠═356b55d2-0851-44db-adb8-efc469d382cd
# ╠═fd957720-3a75-4eca-b969-c77df5aa8df2
# ╠═5e84cb1e-f835-4aa8-8e39-eeac5d2c524d
# ╠═1ae434fb-0d43-4d4d-a5bf-7d7c61e198f3
# ╠═72967037-d0f3-4eaa-b3e9-01625d08edd0
# ╠═1fbd196e-2329-4784-a114-df9565a69ef6
# ╠═4d6d395b-a7db-40ba-a11b-e7a2a0c3b67d
# ╠═da34b1f7-4fe3-4752-9c9b-4344c5df764f
# ╠═508c29dc-3dd4-4455-8cb7-176fd0e3e965
# ╟─fb0f4ec2-837b-4ac8-8c0f-f1bd1bc6853a
# ╠═f3004b8d-aff8-42b0-87f9-ec050859d1e6
