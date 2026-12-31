### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 9a83ffda-f596-48bd-b175-7f547157b6f7
using Pkg

# ╔═╡ bf6d72da-3bef-410b-ac9b-65104be03a02
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 883b57e4-f170-4688-8e59-6f16e4356025
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ 64c06299-0f13-4f6c-abe1-19d14fe45349
md" ## Chapter 9.7 - Comparing and improving models: model expansion."

# ╔═╡ 34d49b91-4053-4efd-a246-821dc9ca2d50
md" ##### Set page layout for notebook."

# ╔═╡ 7f3e57d1-2fba-4234-a0d6-546c3cbc3d46
notebook_layout()

# ╔═╡ fe9ba924-078b-4f2c-adf8-587de4d645ea
md"""
Section 9.7 of the book: building a multilevel model one level at a time (complete pooling, no pooling, varying intercepts, varying intercepts and slopes) for the sleep study, the t distribution as a continuous expansion of the normal model, and prior predictive consistency of an R2D2 prior on regression coefficients. Not in the book's code. The multilevel models are DynamicHMC.jl translations of the Stan program of the CmdStan notebook, compared with Stan at the end of the notebook.
"""

# ╔═╡ bf5b5c62-f832-4523-acc9-5859e1003f08
md" ### Building up a multilevel model."

# ╔═╡ dc8f5ec4-fb3c-494d-9b36-6ce94d661256
begin
	sleep = filter(:days => >=(2), CSV.read(bw_datadir("sleepstudy", "sleepstudy.csv"), DataFrame))
	subjects = unique(sleep.subj)
	sleep_data = (N = nrow(sleep), J = length(subjects), subj = Int.(indexin(sleep.subj, subjects)),
		days = Float64.(sleep.days .- 2), y = Float64.(sleep.reaction))
end;

# ╔═╡ 64b916bc-e3fc-4e48-bf93-8a08114477c5
md"
Complete pooling and no pooling (a separate least squares line for each subject) are quick to compute; the multilevel models with normal and t data models are fit with DynamicHMC.jl, with the same priors as in Section 9.4.
"

# ╔═╡ 6bbe4f2e-05d3-4639-b228-38d1fe2242a6
md"""###### The Stan model of the CmdStan notebook (`stan_sleep_ml`), one program for the four multilevel models:
```stan
data {
  int<lower=0> N, J;
  array[N] int<lower=1, upper=J> subj;
  vector[N] days;
  vector[N] y;
  int<lower=1, upper=2> varying;    // 1: intercept, 2: intercept and slope
  int<lower=0, upper=1> student;
}
parameters {
  real Intercept;
  real b;
  real<lower=0> sigma;
  array[student] real<lower=1> nu;
  vector<lower=0>[varying] sd_subj;
  matrix[varying, J] z;
  cholesky_factor_corr[2] L;
}
transformed parameters {
  matrix[J, 2] r = rep_matrix(0, J, 2);
  if (varying == 1) r[:, 1] = (sd_subj[1] * z[1])';
  if (varying == 2) r = (diag_pre_multiply(sd_subj, L) * z)';
}
model {
  vector[N] mu = Intercept + r[subj, 1] + (b + r[subj, 2]) .* days;
  Intercept ~ student_t(3, 290, 60);
  b ~ normal(0, 50);
  sigma ~ normal(0, 60);
  nu ~ gamma(2, 0.1);
  sd_subj ~ normal(0, 60);
  to_vector(z) ~ std_normal();
  L ~ lkj_corr_cholesky(1);
  if (student) y ~ student_t(nu[1], mu, sigma);
  else y ~ normal(mu, sigma);
}
generated quantities {
  vector[J] subject_slope = b + r[:, 2];
}
```
###### The DynamicHMC translation: the flags `varying` and `student` are fields of the struct, and `t_sleep_ml(m)` includes only the parameters the model uses; `L` is left out of the varying-intercept models, where it does not enter the likelihood and has a uniform prior. TransformVariables' `corr_cholesky_factor(2)` gives the upper triangular factor `U`, so Stan's lower triangular `L` is `U'`. `sleep_r(m, θ)` is Stan's `r`; `subject_slope` is computed from the draws below. Stan's `gamma(2, 0.1)` has rate 0.1, Julia's `Gamma(2, 10)` scale 10."""

# ╔═╡ 98ea7970-d4b8-45a9-94e5-affa2e4a45cc
begin
	struct SleepML
		subj::Vector{Int}
		days::Vector{Float64}
		y::Vector{Float64}
		J::Int
		varying::Int    # 1: intercept, 2: intercept and slope
		student::Int    # 1: t data model
	end
	# Stan's r: varying intercepts (column 1) and slopes (column 2), diag(sd_subj) * L * z with L = U'
	function sleep_r(m::SleepML, θ)
		r1 = θ.sd_subj[1] .* θ.z[1, :]
		r2 = m.varying == 2 ? θ.sd_subj[2] .* (θ.U[1, 2] .* θ.z[1, :] .+ θ.U[2, 2] .* θ.z[2, :]) : zeros(m.J)
		hcat(r1, r2)
	end
	function (m::SleepML)(θ)
		(; Intercept, b, sigma) = θ
		r = sleep_r(m, θ)
		mu = [Intercept + r[m.subj[i], 1] + (b + r[m.subj[i], 2]) * m.days[i] for i in eachindex(m.y)]
		lp = logpdf(TDist(3), (Intercept - 290) / 60) - log(60) + logpdf(Normal(0, 50), b) +
			logpdf(Normal(0, 60), sigma) + sum(s -> logpdf(Normal(0, 60), s), θ.sd_subj) +
			sum(v -> logpdf(Normal(), v), θ.z)
		m.varying == 2 && (lp += logpdf(LKJCholesky(2, 1, 'U'), Cholesky(θ.U)))
		if m.student == 1
			nu = θ.nu[1]
			lp += logpdf(Gamma(2, 10), nu) + sum(logpdf(TDist(nu), (m.y[i] - mu[i]) / sigma) for i in eachindex(m.y)) -
				length(m.y) * log(sigma)
		else
			lp += sum(logpdf(Normal(mu[i], sigma), m.y[i]) for i in eachindex(m.y))
		end
		lp
	end
	function t_sleep_ml(m::SleepML)
		p = (Intercept = asℝ, b = asℝ, sigma = asℝ₊)
		m.student == 1 && (p = merge(p, (nu = as(Vector, as(Real, 1, ∞), 1),)))
		p = merge(p, (sd_subj = as(Vector, asℝ₊, m.varying), z = as(Array, m.varying, m.J)))
		m.varying == 2 && (p = merge(p, (U = corr_cholesky_factor(2),)))
		as(p)
	end
end;

# ╔═╡ c8903025-7848-4e63-b7cc-3307d12e9e30
md"
Stan's `Sample(delta = 0.95)` is DynamicHMC's `DualAveraging(δ = 0.95)`. The fits use 2000 draws per chain (Stan 1000): the intercept and the mean of the varying intercepts are strongly correlated, and with 1000 draws (bulk ESS of the intercept about 500) the Monte Carlo error of the intercept in M2t was 0.1-0.2 posterior sd. The generated quantity `subject_slope` (and, for the varying-slope models, Stan's `L[2, 1]` and `L[2, 2]`) are added to the draws.
"

# ╔═╡ eeadbff9-e9d3-41d4-ba68-41a0f9b2bc94
begin
	ws_ml = default_warmup_stages(; stepsize_adaptation = DualAveraging(δ = 0.95))
	function fit_ml(v, t)
		m = SleepML(sleep_data.subj, sleep_data.days, sleep_data.y, sleep_data.J, v, t)
		tr = t_sleep_ml(m)
		r = dhmc_sample(m, tr; ndraws = 2000, rng = Xoshiro(1), warmup_stages = ws_ml)
		post = posterior_df(r)
		draws = draws_array(r)
		slopes = map(1:size(draws, 1) * size(draws, 2)) do d
			c, k = divrem(d - 1, size(draws, 1))
			θ = TransformVariables.transform(tr, r.chains[c + 1].posterior_matrix[:, k + 1])
			θ.b .+ sleep_r(m, θ)[:, 2]
		end
		for j in 1:sleep_data.J
			post[!, "subject_slope.$j"] = [s[j] for s in slopes]
		end
		if v == 2
			post[!, "L.2.1"] = post[!, "U.1.2"]
			post[!, "L.2.2"] = post[!, "U.2.2"]
		end
		post
	end
	fits_ml = Dict("$(v == 1 ? "M2" : "M3")$(t == 1 ? "t" : "")" => fit_ml(v, t) for v in 1:2, t in 0:1)
	no_pool = [let d = sleep[sleep.subj .== s, :]; (hcat(ones(nrow(d)), d.days .- 2) \ Float64.(d.reaction))[2] end for s in subjects]
	complete_pool = (hcat(ones(sleep_data.N), sleep_data.days) \ sleep_data.y)[2]
end;

# ╔═╡ de813f79-7baf-4038-b52d-98b781c23f3d
let
	partial = [mean(fits_ml["M3"][:, "subject_slope.$j"]) for j in 1:length(subjects)]
	partial_t = [mean(fits_ml["M3t"][:, "subject_slope.$j"]) for j in 1:length(subjects)]
	o = sortperm(no_pool)
	f = Figure(; size = (800, 450))
	ax = Axis(f[1, 1]; xlabel = "Subject (ordered by no-pooling slope)", ylabel = "Slope (ms per day)",
		xticks = (1:length(subjects), string.(subjects[o])), xticklabelrotation = π / 3)
	hlines!(ax, [complete_pool]; color = :grey, linestyle = :dash, label = "complete pooling (M1)")
	scatter!(ax, 1:length(subjects), no_pool[o]; color = :black, label = "no pooling")
	scatter!(ax, 1:length(subjects), partial[o]; color = :blue, marker = :diamond, label = "varying slopes, normal (M3)")
	scatter!(ax, 1:length(subjects), partial_t[o]; color = :red, marker = :xcross, label = "varying slopes, t (M3t)")
	axislegend(ax; position = :lt)
	f
end

# ╔═╡ 917c24ce-7636-4ae9-836b-e4ba8e9743ce
md"
Each step adds one feature that can be checked: the varying-slope models pull the no-pooling slopes toward the average, most for the extreme subjects. Model M2 (varying intercepts only) has the common slope:
"

# ╔═╡ a54f7673-2764-4035-9f35-2d84d6ae2fd5
DataFrame([(model = k, slope = mean(p.b), sd_intercepts = mean(p[:, "sd_subj.1"]),
	sd_slopes = k in ("M3", "M3t") ? mean(p[:, "sd_subj.2"]) : missing, sigma = mean(p.sigma)) for (k, p) in [(k, fits_ml[k]) for k in sort(collect(keys(fits_ml)))]])

# ╔═╡ 9ffc8288-ae20-44f7-98b5-1fa6c44757f9
md" ### Continuous model expansion: the normal model inside the t model."

# ╔═╡ e7e7e748-cfff-443c-80df-a9bdfed0ab8e
md"
Instead of choosing between a normal and a long-tailed data model, the t model contains the normal as the limit ``\nu \to \infty``; its posterior for ``\nu`` tells how far from normal the data are:
"

# ╔═╡ bd271069-fed2-4215-8881-dc2c504f3bf5
let
	ν = fits_ml["M3t"][:, "nu.1"]
	f = Figure(; size = (600, 300))
	ax = Axis(f[1, 1]; xlabel = "ν (degrees of freedom), model M3t")
	hist!(ax, ν; bins = 50, color = (:steelblue, 0.7)); hideydecorations!(ax)
	display(f)
	(median = median(ν), q05 = quantile(ν, 0.05), q95 = quantile(ν, 0.95))
end

# ╔═╡ 9889661c-05fa-411a-8e02-70c90f76ece3
md" ### Prior predictive consistency: independent normal priors versus R2D2."

# ╔═╡ c16fa053-a2ed-437e-bb8e-0e647e6f28f3
md"
As predictors are added, independent normal(0, 1) priors on standardized coefficients push the prior on ``R^2`` toward 1 (Figure 8.13). An R2D2 prior (Zhang et al. 2022) puts the prior on ``R^2`` directly, here ``R^2 \sim \text{beta}(1, 2)`` (mean 1/3), and divides the explained variance ``\sigma^2 R^2/(1 - R^2)`` among the coefficients with a Dirichlet(1, ..., 1) split, so the prior on ``R^2`` stays the same for any number of predictors:
"

# ╔═╡ 9edc92c9-d741-4f46-a79f-e86afc9e221b
function prior_R2(draw; p, n = 500, S = 4000, rng = Xoshiro(7))
	X = randn(rng, n, p)
	map(1:S) do _
		β = draw(rng, p)
		μ = X * β
		var(μ) / (var(μ) + 1)          # σ = 1
	end
end;

# ╔═╡ 7a143027-4f5d-4f88-8786-96fd34cbb6bc
let
	normal_prior(rng, p) = randn(rng, p)
	r2d2(rng, p) = (R2 = rand(rng, Beta(1, 2)); φ = rand(rng, Dirichlet(p, 1.0)); sqrt.(R2 / (1 - R2) .* φ) .* randn(rng, p))
	f = Figure(; size = (1000, 450))
	for (i, (label, draw)) in enumerate([("normal(0, 1) on each coefficient", normal_prior), ("R2D2, R² ~ beta(1, 2)", r2d2)])
		for (j, p) in enumerate([2, 10, 50])
			ax = Axis(f[i, j]; title = "$label, $p predictors", titlesize = 12, xlabel = "R²")
			hist!(ax, prior_R2(draw; p); bins = 40, color = (:steelblue, 0.7))
			hideydecorations!(ax); xlims!(ax, 0, 1)
		end
	end
	f
end

# ╔═╡ 59b50fba-2146-462b-91d6-9b8c0e06a66f
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl for the four multilevel models, and the DynamicHMC posteriors side by side, including `subject_slope` (`z`: difference of the means in Stan posterior sds). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ ddc20aea-28d5-47f7-bab9-8bd88b6bcd3f
stan_sleep_ml = "
data {
  int<lower=0> N, J;
  array[N] int<lower=1, upper=J> subj;
  vector[N] days;
  vector[N] y;
  int<lower=1, upper=2> varying;    // 1: intercept, 2: intercept and slope
  int<lower=0, upper=1> student;
}
parameters {
  real Intercept;
  real b;
  real<lower=0> sigma;
  array[student] real<lower=1> nu;
  vector<lower=0>[varying] sd_subj;
  matrix[varying, J] z;
  cholesky_factor_corr[2] L;
}
transformed parameters {
  matrix[J, 2] r = rep_matrix(0, J, 2);
  if (varying == 1) r[:, 1] = (sd_subj[1] * z[1])';
  if (varying == 2) r = (diag_pre_multiply(sd_subj, L) * z)';
}
model {
  vector[N] mu = Intercept + r[subj, 1] + (b + r[subj, 2]) .* days;
  Intercept ~ student_t(3, 290, 60);
  b ~ normal(0, 50);
  sigma ~ normal(0, 60);
  nu ~ gamma(2, 0.1);
  sd_subj ~ normal(0, 60);
  to_vector(z) ~ std_normal();
  L ~ lkj_corr_cholesky(1);
  if (student) y ~ student_t(nu[1], mu, sigma);
  else y ~ normal(mu, sigma);
}
generated quantities {
  vector[J] subject_slope = b + r[:, 2];
}
";

# ╔═╡ 80bfc61c-9032-4e12-b289-de98929b4479
# Set to true to fit the Stan model and compare it with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 4a6ddad9-d086-4c71-84a8-fb41c2951eba
if compare_stan
	using CmdStan
end

# ╔═╡ 743fb631-c59b-4f82-97b9-b7c35d2e6248
if compare_stan
	res_ml = [compare_with_stan("sleep_ml $k", stan_sleep_ml,
		merge(sleep_data, (varying = k in ("M2", "M2t") ? 1 : 2, student = endswith(k, "t") ? 1 : 0)), fits_ml[k];
		method = Sample(; delta = 0.95), seed = 1) for k in ["M2", "M2t", "M3", "M3t"]]
	stan_comparison = vcat([r.comparison for r in res_ml]...; cols = :union)
end

# ╔═╡ c7694ff2-80aa-4c7a-947c-fabc1a192729
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ 133df09e-b1c9-44c4-b44c-4d8c98514b5f
if compare_stan
	stan_timing = DataFrame([r.timing for r in res_ml])
end

# ╔═╡ Cell order:
# ╠═9a83ffda-f596-48bd-b175-7f547157b6f7
# ╠═bf6d72da-3bef-410b-ac9b-65104be03a02
# ╠═883b57e4-f170-4688-8e59-6f16e4356025
# ╟─64c06299-0f13-4f6c-abe1-19d14fe45349
# ╟─34d49b91-4053-4efd-a246-821dc9ca2d50
# ╠═7f3e57d1-2fba-4234-a0d6-546c3cbc3d46
# ╟─fe9ba924-078b-4f2c-adf8-587de4d645ea
# ╟─bf5b5c62-f832-4523-acc9-5859e1003f08
# ╠═dc8f5ec4-fb3c-494d-9b36-6ce94d661256
# ╟─64b916bc-e3fc-4e48-bf93-8a08114477c5
# ╟─6bbe4f2e-05d3-4639-b228-38d1fe2242a6
# ╠═98ea7970-d4b8-45a9-94e5-affa2e4a45cc
# ╟─c8903025-7848-4e63-b7cc-3307d12e9e30
# ╠═eeadbff9-e9d3-41d4-ba68-41a0f9b2bc94
# ╠═de813f79-7baf-4038-b52d-98b781c23f3d
# ╟─917c24ce-7636-4ae9-836b-e4ba8e9743ce
# ╠═a54f7673-2764-4035-9f35-2d84d6ae2fd5
# ╟─9ffc8288-ae20-44f7-98b5-1fa6c44757f9
# ╟─e7e7e748-cfff-443c-80df-a9bdfed0ab8e
# ╠═bd271069-fed2-4215-8881-dc2c504f3bf5
# ╟─9889661c-05fa-411a-8e02-70c90f76ece3
# ╟─c16fa053-a2ed-437e-bb8e-0e647e6f28f3
# ╠═9edc92c9-d741-4f46-a79f-e86afc9e221b
# ╠═7a143027-4f5d-4f88-8786-96fd34cbb6bc
# ╟─59b50fba-2146-462b-91d6-9b8c0e06a66f
# ╠═ddc20aea-28d5-47f7-bab9-8bd88b6bcd3f
# ╠═80bfc61c-9032-4e12-b289-de98929b4479
# ╠═4a6ddad9-d086-4c71-84a8-fb41c2951eba
# ╠═743fb631-c59b-4f82-97b9-b7c35d2e6248
# ╟─c7694ff2-80aa-4c7a-947c-fabc1a192729
# ╠═133df09e-b1c9-44c4-b44c-4d8c98514b5f
