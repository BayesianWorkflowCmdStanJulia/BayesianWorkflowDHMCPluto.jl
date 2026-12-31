### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ f5db5ae2-d83a-4ac4-a495-deb337bed30d
using Pkg

# ╔═╡ 00295c7f-1e55-467f-bfae-2463461f6756
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 1e5576aa-7241-4893-8eca-ec373d545e3f
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ 92c34fdf-dc7f-462b-a46c-176562c0f92e
md" ## Chapter 15.1 - Statistical modeling as software development: writing code for single or multiple uses."

# ╔═╡ d8f03b8e-eb05-4db2-8b6d-b9bdf8e7bae1
md" ##### Set page layout for notebook."

# ╔═╡ 525a6710-1b0f-4463-9c95-6eaabe0da3b5
notebook_layout()

# ╔═╡ f11ac63e-acf2-47a5-b573-fe19b900c16d
md"""
Chapter 15 of the book has no code. Section 15.1 distinguishes a method that works once for one problem, one we can use in our own applied research, and one that can be used by strangers in unforeseen settings. Code and models developed in one setting get used "off label" elsewhere, and at each step away from the original use new problems can arise: the book's examples are a logarithm that fails on negative data, and a prior whose strength changes with the dimension of the problem. This notebook works through a single-use model against a general one, both of the book's examples, and a notebook line turned into a function that says what it does and which inputs it accepts. Any code is implicitly bounded by the cases where it should be applied, and we understand code by breaking it.

The CmdStan notebook shows this with two Stan programs; here each is followed by its DynamicHMC translation, which makes the same distinction in Julia: a model whose data size and prior are part of its type and code, and one where they are data.
"""

# ╔═╡ 689e3bb9-97bd-4b52-9eaf-093795112a2d
md" ### A single-use model."

# ╔═╡ 08562c6d-b947-4096-b3ad-3fd39cf59a4c
md"""
A model for 20 exam scores, written for exactly this dataset: the number of observations and the prior are part of the program.

```stan
data {
  vector[20] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(50, 10);
  sigma ~ exponential(0.1);
  y ~ normal(mu, sigma);
}
```
###### The DynamicHMC translation keeps the single use: the data are a tuple of exactly 20 values (Stan's `vector[20]`), and the prior is written into the log density. Stan's `exponential(0.1)` is a rate, Julia's `Exponential(10)` a scale.
"""

# ╔═╡ 6a939cac-fd33-454d-8fa7-154b950df078
begin
	struct ExamSingle
		y::NTuple{20, Float64}
	end
	(m::ExamSingle)(θ) = logpdf(Normal(50, 10), θ.mu) + logpdf(Exponential(10), θ.sigma) +
		sum(yi -> logpdf(Normal(θ.mu, θ.sigma), yi), m.y)
	t_normal = as((mu = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 2ec42352-cd0b-4eef-986e-eb7fe33c75a8
md"""
The same model written for more than one use: the size of the data and the prior parameters are data, and the declarations state the constraints.

```stan
data {
  int<lower=0> N;
  vector[N] y;
  real mu_prior_mean;
  real<lower=0> mu_prior_sd;
  real<lower=0> sigma_prior_rate;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(mu_prior_mean, mu_prior_sd);
  sigma ~ exponential(sigma_prior_rate);
  y ~ normal(mu, sigma);
}
```
###### In Julia the data and prior parameters are the fields of the struct; the inner constructor checks the constraints that Stan's `data` block declares (`N` is `length(y)`).
"""

# ╔═╡ 22289b7e-d435-4ecc-92ea-27e3534b40d5
begin
	struct NormalGeneral
		y::Vector{Float64}
		mu_prior_mean::Float64
		mu_prior_sd::Float64
		sigma_prior_rate::Float64
		function NormalGeneral(y, mu_prior_mean, mu_prior_sd, sigma_prior_rate)
			mu_prior_sd > 0 || throw(ArgumentError("mu_prior_sd must be positive, got $mu_prior_sd"))
			sigma_prior_rate > 0 || throw(ArgumentError("sigma_prior_rate must be positive, got $sigma_prior_rate"))
			new(y, mu_prior_mean, mu_prior_sd, sigma_prior_rate)
		end
	end
	NormalGeneral(d::NamedTuple) = NormalGeneral(d.y, d.mu_prior_mean, d.mu_prior_sd, d.sigma_prior_rate)
	(m::NormalGeneral)(θ) = logpdf(Normal(m.mu_prior_mean, m.mu_prior_sd), θ.mu) +
		logpdf(Exponential(1 / m.sigma_prior_rate), θ.sigma) +
		sum(yi -> logpdf(Normal(θ.mu, θ.sigma), yi), m.y)
end;

# ╔═╡ 5d23e6a9-ea4a-4e51-bded-a6be2a7041c5
begin
	y_exam = 62 .+ 12 .* randn(Xoshiro(1501), 20)
	exam_data = (N = 20, y = y_exam, mu_prior_mean = 50.0, mu_prior_sd = 10.0, sigma_prior_rate = 0.1)
	r_single = dhmc_sample(ExamSingle(Tuple(y_exam)), t_normal; rng = Xoshiro(1))
	r_exam = dhmc_sample(NormalGeneral(exam_data), t_normal; rng = Xoshiro(1))
	ps, pg = posterior_df(r_single), posterior_df(r_exam)
	DataFrame(program = ["single use", "general"],
		mean_mu = [mean(ps.mu), mean(pg.mu)], sd_mu = [std(ps.mu), std(pg.mu)],
		mean_sigma = [mean(ps.sigma), mean(pg.sigma)], sd_sigma = [std(ps.sigma), std(pg.sigma)])
end

# ╔═╡ 6995fa54-54e2-4c90-be3f-1c73cb72f93e
md"
For the exam data the two models define the same posterior and give the same results (with the same seed and the same log density, draw for draw). The difference shows when the code is used again, here for 35 heights in centimeters with a prior centered at 170 cm. The single-use model cannot take the new data without being edited:
"

# ╔═╡ 2d2cf2c2-b8f9-4c32-9993-f7a35c29aaaf
y_height = 172 .+ 9 .* randn(Xoshiro(1502), 35);

# ╔═╡ 3b1982dc-085b-4cc1-bec8-347b0dbb655e
try
	ExamSingle(Tuple(y_height))
	"no error"
catch e
	Base.Text(first(sprint(showerror, e), 400))
end

# ╔═╡ c37edbc1-46ee-4435-bcbd-ae7abdfe8934
md"
Editing it would mean changing three numbers, one of which (the prior scale for ``\mu``) is easy to forget, and the result would be a second copy to keep in sync with the first. The general model only needs new data:
"

# ╔═╡ 87842137-b40a-4864-b4c1-d95029622f3c
begin
	height_data = (N = 35, y = y_height, mu_prior_mean = 170.0, mu_prior_sd = 20.0, sigma_prior_rate = 0.1)
	r_height = dhmc_sample(NormalGeneral(height_data), t_normal; rng = Xoshiro(1))
	ph = posterior_df(r_height)
end;

# ╔═╡ ec3f0a41-54d6-42a0-99a4-6388f384d26c
md" ### Off-label use: a logarithm."

# ╔═╡ 43e4121f-c043-4a4c-a7c6-89c6c682e4a0
md"
A function written for analyses of positive measurements (incomes, concentrations, reaction times) works on the log scale:
"

# ╔═╡ 4abb677a-a405-4969-8ec2-77f56ab3f93f
log_scale_summary_v1(y) = (mean_log = mean(log.(y)), sd_log = std(log.(y)), geometric_mean = exp(mean(log.(y))));

# ╔═╡ f1bdf288-c8b9-4771-a573-1b3ba954e819
md"
Applied off label, to data that can be zero (a count, a measurement below the detection limit) or negative (a change score), it fails in two different ways: a zero gives ``-\infty`` and a result without an error, a negative value stops with a `DomainError`.
"

# ╔═╡ 3177c808-b8f8-426c-b2ee-926afa0e2469
DataFrame(map([("positive", [2.0, 5, 3, 8]), ("with a zero", [2.0, 0, 3, 8]), ("with a negative value", [2.0, -1, 3, 8])]) do (name, y)
	result = try
		string(map(x -> round(x; digits = 3), log_scale_summary_v1(y)))
	catch e
		sprint(showerror, e)[1:min(end, 90)]
	end
	(data = name, result = result)
end)

# ╔═╡ bc1fc64d-ebeb-4dc5-b872-612aa87966b2
md"
The silent failure is the dangerous one: ``-\infty`` (or `NaN` after further arithmetic) percolates into later steps, or into a log density as a puzzling sampler failure. A version for wider use states its domain and refuses input outside it; what to do with zeros (drop them, add a constant, use a different model) is a modeling decision that belongs to the user, not something to decide silently inside the function.
"

# ╔═╡ 7968e9f2-bb02-48dc-b1b8-b4c9f5f340f9
"""
    log_scale_summary(y)

Mean and sd of `log.(y)` and the geometric mean of `y`. All values of `y`
must be positive and finite; zeros and negative values give an `ArgumentError`.
"""
function log_scale_summary(y)
	all(x -> isfinite(x) && x > 0, y) || throw(ArgumentError(
		"log_scale_summary needs positive, finite values; got minimum $(minimum(y)). Decide how zeros or negative values should be handled before taking logs."))
	ly = log.(y)
	(mean_log = mean(ly), sd_log = std(ly), geometric_mean = exp(mean(ly)))
end;

# ╔═╡ 64d9ed14-5b85-40ab-b2c1-26b63c191ba0
try
	log_scale_summary([2.0, 0, 3, 8])
catch e
	Base.Text(sprint(showerror, e))
end

# ╔═╡ ce35cab2-6efe-4725-b364-7a3515b4fbcb
md" ### A prior whose strength changes with the dimension."

# ╔═╡ 703e8732-e3fa-4405-96ea-e9c552fc13ff
md"
A logistic regression with ``K`` standardized predictors and the default-looking prior ``\beta_k \sim \text{normal}(0, 1)`` for every coefficient. With one predictor the prior is weak. But the linear predictor ``\eta = \sum_k \beta_k x_k`` has prior sd ``\sqrt{K}``, so with many predictors the same per-coefficient prior says that almost every probability is close to 0 or 1, a strong and probably unintended statement. The prior predictive distribution of ``\Pr(y = 1)`` for one observation:
"

# ╔═╡ ef50d875-4f9b-41f3-a5b6-54a16910b2a4
prior_dimension = let rng = Xoshiro(1503)
	DataFrame(map([1, 5, 20, 100]) do K
		p = map(1:20_000) do _
			logistic(dot(randn(rng, K), randn(rng, K)))
		end
		(K = K, prior_sd_eta = sqrt(K), share_below_0_01_or_above_0_99 = mean((p .< 0.01) .| (p .> 0.99)),
		 share_between_0_2_and_0_8 = mean(0.2 .< p .< 0.8))
	end)
end

# ╔═╡ e94df52f-0f7c-417b-9730-0bd976ad27ea
let
	fig = Figure(; size = (1000, 350))
	for (i, K) in enumerate([1, 5, 20, 100])
		rng = Xoshiro(1503 + K)
		p = [logistic(dot(randn(rng, K), randn(rng, K))) for _ in 1:20_000]
		ax = Axis(fig[1, i]; title = "K = $K", xlabel = "prior Pr(y = 1)")
		hist!(ax, p; bins = 40)
	end
	fig
end

# ╔═╡ 31471805-bdea-48fc-a075-4e4b884c83d6
md"
The same code, written and checked for a model with a few predictors, behaves differently when it is reused with many. Scaling the prior with the dimension, for example ``\beta_k \sim \text{normal}(0, 1/\sqrt{K})``, keeps the prior on ``\eta`` the same for every ``K``; priors on derived quantities such as ``R^2`` are another way (see Sections 5.6 and 5.9 on prior distributions and prior predictive checking). Prior predictive checks like this one are how such problems are found.
"

# ╔═╡ 3fd04dd5-44e9-4947-b550-1d5a8b523c91
md" ### From a notebook cell to a function."

# ╔═╡ 490aa6db-7baf-4023-9339-7bdbebd6d9e8
md"
The same holds for the Julia code around the fits. To answer one question, a line in a cell is enough, here a 90% interval for ``\mu`` in the exam fit:
"

# ╔═╡ e3d6d231-0cdf-4de9-b40b-61d877ff2bdb
quantile(posterior_df(r_exam).mu, [0.05, 0.5, 0.95])

# ╔═╡ 4ae90ad5-4c85-49b6-b886-4bcc112afc1a
md"
Used for several fits and parameters, the line becomes a function with a docstring, keyword arguments with defaults, and checks that turn mistakes into clear errors:
"

# ╔═╡ 42e6a454-5e39-4bd4-aeb9-ab5a77109c60
"""
    interval_table(r, pars; prob = 0.9)

Posterior median and central `prob` interval of each parameter in `pars`
(Symbols or Strings) for a DynamicHMC result `r` (or its `posterior_df`), as a `DataFrame`.
"""
function interval_table(r, pars; prob = 0.9)
	0 < prob < 1 || throw(ArgumentError("prob must be between 0 and 1, got $prob"))
	post = r isa DataFrame ? r : posterior_df(r)
	unknown = setdiff(string.(pars), names(post))
	isempty(unknown) || throw(ArgumentError("not in the fit: $(join(unknown, ", "))"))
	a = (1 - prob) / 2
	DataFrame(map(string.(pars)) do p
		v = post[!, p]
		(parameter = p, median = median(v), lower = quantile(v, a), upper = quantile(v, 1 - a))
	end)
end;

# ╔═╡ 9228c228-7890-433f-b217-a72c65d73e05
vcat(
	insertcols!(interval_table(r_exam, [:mu, :sigma]), 1, :data => "exam"),
	insertcols!(interval_table(r_height, [:mu, :sigma]; prob = 0.5), 1, :data => "height (50%)"))

# ╔═╡ 76da4d18-bda5-4ed6-8424-b61b3fc4b436
try
	interval_table(r_exam, [:mu, :tau])
catch e
	Base.Text(sprint(showerror, e))
end

# ╔═╡ 70403f50-336b-4b48-870f-3f9428ed994d
md"
A function that is used in more than one notebook moves into BayesianWorkflow.jl, the package that the notebook projects share, where it is tested once (in its `test/` folder) instead of being copied: `dhmc_sample`, `posterior_df`, `pointwise_loglik` and the SBC helpers of Chapter 14 went that way. Not every cell needs this. Generalizing code that is run once costs time and adds options nobody uses; the point is to notice when code starts being reused, and to generalize it then rather than make a second copy.
"

# ╔═╡ 9d83989a-5e38-4b63-be76-d511e19e7356
md" ### Comparison with Stan.

###### The Stan programs of this notebook, run with CmdStan.jl with the same data and seeds, and both posteriors side by side (`z` is the difference of the means in units of Stan's posterior sd). Set `BWP_STAN=true` (and have a CmdStan installation) to run them."

# ╔═╡ 5dcd0e22-8e55-4732-9e89-8d400ec9a48e
stan_single = "
data {
  vector[20] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(50, 10);
  sigma ~ exponential(0.1);
  y ~ normal(mu, sigma);
}
";

# ╔═╡ 0aaf46fe-a1d5-4ab4-a774-287fe5b813a1
stan_general = "
data {
  int<lower=0> N;
  vector[N] y;
  real mu_prior_mean;
  real<lower=0> mu_prior_sd;
  real<lower=0> sigma_prior_rate;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(mu_prior_mean, mu_prior_sd);
  sigma ~ exponential(sigma_prior_rate);
  y ~ normal(mu, sigma);
}
";

# ╔═╡ cd7b52ac-f52e-4a69-8dc0-3b19104e2d76
# Set to true to fit the Stan programs and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 7008fa59-8734-4dbf-9cf2-698e390b9223
if compare_stan
	using CmdStan
end

# ╔═╡ 5d2d8437-aaaf-437f-99a5-19f696ab3ecf
if compare_stan
	res_single = compare_with_stan("single_use", stan_single, (y = y_exam,), ps; seed = 1)
	res_single.comparison
end

# ╔═╡ 913b9c7a-568f-44ff-b8d4-7518323a2540
if compare_stan
	res_exam = compare_with_stan("general_exam", stan_general, exam_data, pg; seed = 1)
	res_exam.comparison
end

# ╔═╡ e276bc42-eb54-434a-b096-0f24ce896b62
if compare_stan
	res_height = compare_with_stan("general_heights", stan_general, height_data, ph; seed = 1)
	res_height.comparison
end

# ╔═╡ e4b8a8ac-f814-443f-8bb6-5bd6fa2ce13f
if compare_stan
	stan_comparison = vcat(res_single.comparison, res_exam.comparison, res_height.comparison; cols = :union)
end

# ╔═╡ f06d1676-bf45-43fd-b2d8-940ba8e8ac47
md"
###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another; the first run of a model includes Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`), and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable).
"

# ╔═╡ f846c9c9-90cf-476f-8820-0e0c5ee7331e
if compare_stan
	stan_timing = DataFrame([res_single.timing, res_exam.timing, res_height.timing])
end

# ╔═╡ Cell order:
# ╠═f5db5ae2-d83a-4ac4-a495-deb337bed30d
# ╠═00295c7f-1e55-467f-bfae-2463461f6756
# ╠═1e5576aa-7241-4893-8eca-ec373d545e3f
# ╟─92c34fdf-dc7f-462b-a46c-176562c0f92e
# ╟─d8f03b8e-eb05-4db2-8b6d-b9bdf8e7bae1
# ╠═525a6710-1b0f-4463-9c95-6eaabe0da3b5
# ╟─f11ac63e-acf2-47a5-b573-fe19b900c16d
# ╟─689e3bb9-97bd-4b52-9eaf-093795112a2d
# ╟─08562c6d-b947-4096-b3ad-3fd39cf59a4c
# ╠═6a939cac-fd33-454d-8fa7-154b950df078
# ╟─2ec42352-cd0b-4eef-986e-eb7fe33c75a8
# ╠═22289b7e-d435-4ecc-92ea-27e3534b40d5
# ╠═5d23e6a9-ea4a-4e51-bded-a6be2a7041c5
# ╟─6995fa54-54e2-4c90-be3f-1c73cb72f93e
# ╠═2d2cf2c2-b8f9-4c32-9993-f7a35c29aaaf
# ╠═3b1982dc-085b-4cc1-bec8-347b0dbb655e
# ╟─c37edbc1-46ee-4435-bcbd-ae7abdfe8934
# ╠═87842137-b40a-4864-b4c1-d95029622f3c
# ╟─ec3f0a41-54d6-42a0-99a4-6388f384d26c
# ╟─43e4121f-c043-4a4c-a7c6-89c6c682e4a0
# ╠═4abb677a-a405-4969-8ec2-77f56ab3f93f
# ╟─f1bdf288-c8b9-4771-a573-1b3ba954e819
# ╠═3177c808-b8f8-426c-b2ee-926afa0e2469
# ╟─bc1fc64d-ebeb-4dc5-b872-612aa87966b2
# ╠═7968e9f2-bb02-48dc-b1b8-b4c9f5f340f9
# ╠═64d9ed14-5b85-40ab-b2c1-26b63c191ba0
# ╟─ce35cab2-6efe-4725-b364-7a3515b4fbcb
# ╟─703e8732-e3fa-4405-96ea-e9c552fc13ff
# ╠═ef50d875-4f9b-41f3-a5b6-54a16910b2a4
# ╠═e94df52f-0f7c-417b-9730-0bd976ad27ea
# ╟─31471805-bdea-48fc-a075-4e4b884c83d6
# ╟─3fd04dd5-44e9-4947-b550-1d5a8b523c91
# ╟─490aa6db-7baf-4023-9339-7bdbebd6d9e8
# ╠═e3d6d231-0cdf-4de9-b40b-61d877ff2bdb
# ╟─4ae90ad5-4c85-49b6-b886-4bcc112afc1a
# ╠═42e6a454-5e39-4bd4-aeb9-ab5a77109c60
# ╠═9228c228-7890-433f-b217-a72c65d73e05
# ╠═76da4d18-bda5-4ed6-8424-b61b3fc4b436
# ╟─70403f50-336b-4b48-870f-3f9428ed994d
# ╟─9d83989a-5e38-4b63-be76-d511e19e7356
# ╠═5dcd0e22-8e55-4732-9e89-8d400ec9a48e
# ╠═0aaf46fe-a1d5-4ab4-a774-287fe5b813a1
# ╠═cd7b52ac-f52e-4a69-8dc0-3b19104e2d76
# ╠═7008fa59-8734-4dbf-9cf2-698e390b9223
# ╠═5d2d8437-aaaf-437f-99a5-19f696ab3ecf
# ╠═913b9c7a-568f-44ff-b8d4-7518323a2540
# ╠═e276bc42-eb54-434a-b096-0f24ce896b62
# ╠═e4b8a8ac-f814-443f-8bb6-5bd6fa2ce13f
# ╟─f06d1676-bf45-43fd-b2d8-940ba8e8ac47
# ╠═f846c9c9-90cf-476f-8820-0e0c5ee7331e
