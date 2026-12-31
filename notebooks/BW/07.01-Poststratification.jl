### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 6bf6d0a0-c925-4699-9aa5-a28d333bdbc2
using Pkg

# ╔═╡ accb56ec-73ce-4201-ad72-71f72b0500f8
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ a6eb9342-04b4-4db9-bff5-2a54ee32259c
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ ee5f0d41-3bff-4b9d-880e-b72c1dd1c94c
md" ## Chapter 7.1 - Prediction, generalization, and causal inference: poststratification."

# ╔═╡ 923fdf05-0cc2-4131-878a-e33bf070ad43
md" ##### Set page layout for notebook."

# ╔═╡ 334f2298-bd04-4306-86c8-556cb11dec56
notebook_layout()

# ╔═╡ aef6a393-fa03-46d7-8bda-22d9d850bd58
md"""
Section 7.1 of the book: average predictive comparisons (Figure 7.1, from `misc/chapter_07/section_07_01`) and multilevel regression and poststratification (MRP). The book's MRP example (school vouchers) uses survey data that are not in its repository, so the MRP part here is a small simulated example with a fictional poststratification table like Figures 7.4-7.6. The Stan model of the CmdStan notebook is translated to DynamicHMC.jl; the Stan program itself runs at the end of the notebook, for comparison.
"""

# ╔═╡ f650e4ba-dfab-4d5b-9b58-2002a685483d
md" ### Average predictive comparisons: Figure 7.1."

# ╔═╡ 01144b31-a486-4c8b-957f-590e707b4d11
md"
A logistic regression ``E(y | u, v) = \text{logit}^{-1}(v - 1)`` for ``u = 1`` and ``\text{logit}^{-1}(v - 2)`` for ``u = 0``. The predictive comparison of ``u`` averaged over the data values of ``v`` can differ a lot from the comparison at the average of ``v``. The book gets 0.03 versus 0.24 (left) and 0.11 versus 0.03 (right) for its random draws of ``v``.
"

# ╔═╡ fbb364ff-d390-4fb6-b6ed-48268d0f4c02
function apc_panel(ax, v)
	xs = range(-7, 8; length = 300)
	lines!(ax, xs, logistic.(xs .- 1); color = :black)
	lines!(ax, xs, logistic.(xs .- 2); color = :black)
	text!(ax, 1.2, 0.85; text = "u = 1"); text!(ax, 4.6, 0.88; text = "u = 0")
	scatter!(ax, v, fill(0.02, length(v)); marker = '|', markersize = 18, color = :black)
	ape = mean(logistic.(v .- 1) .- logistic.(v .- 2))
	pe_central = logistic(mean(v) - 1) - logistic(mean(v) - 2)
	text!(ax, 1.0, 0.5; text = "avg pred effect = $(round(ape; digits = 2))")
	text!(ax, 0.5, 0.3; text = "pred effect at E(v) = $(round(pe_central; digits = 2))")
	limits!(ax, -7, 8, 0, 1)
	(average_predictive_comparison = ape, comparison_at_mean_v = pe_central)
end;

# ╔═╡ d3b55e8c-67a3-442b-a38a-8a0bdd5d3850
let
	rng = Xoshiro(1)
	f = Figure(; size = (1100, 420))
	left = apc_panel(Axis(f[1, 1]; xlabel = "v", ylabel = "E(y | u, v)"), [-2 .+ 0.7 .* randn(rng, 20); 5 .+ 0.7 .* randn(rng, 20)])
	right = apc_panel(Axis(f[1, 2]; xlabel = "v", ylabel = "E(y | u, v)"), [1.5 .+ 0.7 .* randn(rng, 20); -6 .+ 0.7 .* randn(rng, 20)])
	f
end

# ╔═╡ ab324555-e8d2-4965-8a15-3fb9ae46b2a3
md" ### Multilevel regression and poststratification: a simulated example."

# ╔═╡ 0a43d98d-3db4-46cd-ba8d-9a636a49687b
md"
A fictional population in 32 cells: 4 age groups × 4 education levels × 2 sexes, with known cell sizes ``N_j`` (the poststratification table, Figure 7.4), and a true probability of a binary opinion ``y = 1`` in each cell. A survey of 2000 people is drawn with nonresponse: older people respond much more often, so the sample does not look like the population, and since older people are less likely to say yes, the raw sample mean is biased.
"

# ╔═╡ d442a757-736d-4d98-853f-94a8ff1b8bbd
begin
	ages = ["18-29", "30-44", "45-64", "65+"]
	educations = ["No HS", "HS only", "Some college", "College grad"]
	sexes = ["Male", "Female"]
	rng_pop = Xoshiro(2025)
	poststrat = DataFrame([(age = a, education = e, sex = s) for s in 1:2 for e in 1:4 for a in 1:4])
	poststrat.N = rand(rng_pop, 500:3000, nrow(poststrat))
	true_age = [0.6, 0.2, -0.2, -0.6]
	true_edu = [-0.5, -0.2, 0.2, 0.5]
	poststrat.p_true = logistic.(-0.2 .+ true_age[poststrat.age] .+ true_edu[poststrat.education] .+ 0.3 .* (poststrat.sex .== 2))
	poststrat.response_rate = logistic.(-3.5 .+ 0.8 .* poststrat.age)
	# DataFrames.transform: TransformVariables also exports a `transform`
	first(DataFrames.transform(poststrat, :age => ByRow(i -> ages[i]) => :age_group,
		:education => ByRow(i -> educations[i]) => :education_level,
		:sex => ByRow(i -> sexes[i]) => :sex_label)[:, [:age_group, :education_level, :sex_label, :N]], 6)
end

# ╔═╡ 581fca56-878e-466f-bb05-d6558827cc02
begin
	# draw respondents with probability proportional to N_j × response rate
	w = poststrat.N .* poststrat.response_rate
	cells = [findfirst(cumsum(w) ./ sum(w) .>= u) for u in rand(rng_pop, 2000)]
	y_survey = rand(rng_pop, 2000) .< poststrat.p_true[cells]
	survey = combine(groupby(DataFrame(cell = cells, y = y_survey), :cell), nrow => :n, :y => sum => :y)
	survey = leftjoin(DataFrame(cell = 1:nrow(poststrat)), survey; on = :cell)
	survey.n = coalesce.(survey.n, 0); survey.y = coalesce.(survey.y, 0)
	sort!(survey, :cell)
	(respondents = sum(survey.n), empty_cells = count(==(0), survey.n),
	 share_young_sample = sum(survey.n[poststrat.age .== 1]) / 2000,
	 share_young_population = sum(poststrat.N[poststrat.age .== 1]) / sum(poststrat.N))
end

# ╔═╡ aabc2e39-5e38-4bc1-8c31-dacc8f720298
md"
A multilevel logistic regression with varying intercepts for age and education and a coefficient for sex, fit to the counts in each cell. The generated quantities give the predicted probability ``\theta_j`` for every cell of the poststratification table, one value per posterior draw (Figure 7.6).
"

# ╔═╡ f9885e74-7ec6-4c34-8504-3657698c2dfa
md"""###### The DynamicHMC translation of the Stan program below: the data become the fields of `MRP`, the `model` block its log density. Stan's `binomial_logit` is `binomial_logit_lpmf` of BayesianWorkflow.jl, `<lower=0>` is `asℝ₊`. The transformed parameters (`a_age`, `a_edu`, `eta`) are computed inside the log density, and the generated quantities `theta` from the draws below. Stan's `Sample(; delta = 0.95)` becomes a target acceptance rate of 0.95 in DynamicHMC's step size adaptation.
```stan
data {
  int<lower=1> J;
  array[J] int<lower=1, upper=4> age, edu;
  vector[J] female;
  array[J] int<lower=0> n, y;
}
parameters {
  real alpha;
  real beta_female;
  real<lower=0> sigma_age, sigma_edu;
  vector[4] z_age, z_edu;
}
transformed parameters {
  vector[4] a_age = sigma_age * z_age;
  vector[4] a_edu = sigma_edu * z_edu;
  vector[J] eta = alpha + a_age[age] + a_edu[edu] + beta_female * female;
}
model {
  alpha ~ normal(0, 2);
  beta_female ~ normal(0, 1);
  sigma_age ~ normal(0, 1);
  sigma_edu ~ normal(0, 1);
  z_age ~ std_normal();
  z_edu ~ std_normal();
  y ~ binomial_logit(n, eta);
}
generated quantities {
  vector[J] theta = inv_logit(eta);
}
```
"""

# ╔═╡ 0a39807a-3ea2-4017-aa52-4137f235e754
begin
	struct MRP
		age::Vector{Int}
		edu::Vector{Int}
		female::Vector{Float64}
		n::Vector{Int}
		y::Vector{Int}
	end
	# the linear predictor of cell j (Stan's transformed parameter eta)
	mrp_eta(m::MRP, θ, j) = θ.alpha + θ.sigma_age * θ.z_age[m.age[j]] +
		θ.sigma_edu * θ.z_edu[m.edu[j]] + θ.beta_female * m.female[j]
	function (m::MRP)(θ)
		(; alpha, beta_female, sigma_age, sigma_edu, z_age, z_edu) = θ
		lp = logpdf(Normal(0, 2), alpha) + logpdf(Normal(0, 1), beta_female) +
			logpdf(Normal(0, 1), sigma_age) + logpdf(Normal(0, 1), sigma_edu) +
			sum(z -> logpdf(Normal(), z), z_age) + sum(z -> logpdf(Normal(), z), z_edu)
		for j in eachindex(m.y)
			lp += binomial_logit_lpmf(m.y[j], m.n[j], mrp_eta(m, θ, j))
		end
		lp
	end
	t_mrp = as((alpha = asℝ, beta_female = asℝ, sigma_age = asℝ₊, sigma_edu = asℝ₊,
		z_age = as(Vector, 4), z_edu = as(Vector, 4)))
end;

# ╔═╡ fd7fd8fe-9df1-486e-bf5e-d00cd9c43acc
begin
	mrp_data = (J = nrow(poststrat), age = poststrat.age, edu = poststrat.education,
		female = Float64.(poststrat.sex .== 2), n = survey.n, y = survey.y)
	m_mrp = MRP(mrp_data.age, mrp_data.edu, mrp_data.female, mrp_data.n, mrp_data.y)
	r_mrp = dhmc_sample(m_mrp, t_mrp; rng = Xoshiro(1),
		warmup_stages = default_warmup_stages(; stepsize_adaptation = DualAveraging(δ = 0.95)))
	post_mrp = posterior_df(r_mrp)
	# generated quantities: theta_j = inv_logit(eta_j) for every draw
	theta = let
		draws = [TransformVariables.transform(t_mrp, ch.posterior_matrix[:, d])
			for ch in r_mrp.chains for d in axes(ch.posterior_matrix, 2)]
		[logistic(mrp_eta(m_mrp, θ, j)) for θ in draws, j in 1:nrow(poststrat)]   # draws × cells
	end
	for j in 1:nrow(poststrat)
		post_mrp[!, "theta.$j"] = theta[:, j]
	end
	filter(row -> row.parameters in ("alpha", "beta_female", "sigma_age", "sigma_edu"), dhmc_summary(r_mrp))
end

# ╔═╡ 5fe48c52-ed4d-4d04-97e5-39bb695db18a
tree_summary(r_mrp)

# ╔═╡ 9a378142-67e3-47b9-89dd-c7d92137e406
md"
Poststratification, equations (7.1) and (7.2): for each posterior draw, the population-weighted average of the cell probabilities, over the whole population or over a subgroup such as the 18-29 year olds. The quantiles of these draws give the uncertainty.
"

# ╔═╡ 3549bd9d-11ab-4501-aa59-f83ff254ec46
poststratify(theta, N, cells = trues(length(N))) = theta[:, cells] * N[cells] ./ sum(N[cells]);

# ╔═╡ 7d32fbea-3942-42df-bc03-d96455a88488
let
	rows = map([("everyone", trues(nrow(poststrat))), ("age 18-29", poststrat.age .== 1), ("age 65+", poststrat.age .== 4),
			("college graduates", poststrat.education .== 4)]) do (name, A)
		est = poststratify(theta, poststrat.N, A)
		(group = name,
		 truth = sum(poststrat.N[A] .* poststrat.p_true[A]) / sum(poststrat.N[A]),
		 raw_sample_mean = sum(survey.y[A]) / max(sum(survey.n[A]), 1),
		 mrp_median = median(est), mrp_q05 = quantile(est, 0.05), mrp_q95 = quantile(est, 0.95))
	end
	DataFrame(rows)
end

# ╔═╡ 8892ba7d-b2ea-4db1-b33b-fb86aa0d7dbf
md"
The raw sample mean is pulled toward the opinions of the over-represented older respondents; MRP corrects for this through the poststratification table, and its intervals propagate the posterior uncertainty. With one simulated survey, some 90% intervals will miss the truth: here the college graduates who responded happen to say yes more often than college graduates in the population (each of their cells lies above the diagonal in the left plot below), which no model of these data can detect. The young respondents are few (about 150 of 2000), so their estimate is uncertain.
"

# ╔═╡ 94a4b012-c377-4966-97c7-0c0cd68bce15
let
	est = [median(theta[:, j]) for j in 1:nrow(poststrat)]
	raw = survey.y ./ max.(survey.n, 1)
	f = Figure(; size = (1000, 420))
	ax = Axis(f[1, 1]; title = "Cell estimates against the truth", xlabel = "true Pr(y = 1) in cell", ylabel = "estimate")
	scatter!(ax, poststrat.p_true[survey.n .> 0], raw[survey.n .> 0]; color = :grey, label = "raw cell mean")
	scatter!(ax, poststrat.p_true, est; color = :red, label = "multilevel model")
	ablines!(ax, 0, 1; color = :black, linestyle = :dash)
	axislegend(ax; position = :lt)
	ax = Axis(f[1, 2]; title = "Population estimate", xlabel = "Pr(y = 1) in the population")
	hideydecorations!(ax)
	density!(ax, poststratify(theta, poststrat.N); color = (:red, 0.4))
	vlines!(ax, [sum(poststrat.N .* poststrat.p_true) / sum(poststrat.N)]; color = :black, label = "truth")
	vlines!(ax, [sum(survey.y) / sum(survey.n)]; color = :grey, linestyle = :dash, label = "raw sample mean")
	axislegend(ax)
	f
end

# ╔═╡ 8e02904a-e175-4df7-a673-a3672269b1ad
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl, and both posteriors side by side (the parameters and the generated quantities `theta`). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 3ed9dc0c-e436-4e6b-a46f-8fc05b9ef7ae
stan_mrp = "
data {
  int<lower=1> J;
  array[J] int<lower=1, upper=4> age, edu;
  vector[J] female;
  array[J] int<lower=0> n, y;
}
parameters {
  real alpha;
  real beta_female;
  real<lower=0> sigma_age, sigma_edu;
  vector[4] z_age, z_edu;
}
transformed parameters {
  vector[4] a_age = sigma_age * z_age;
  vector[4] a_edu = sigma_edu * z_edu;
  vector[J] eta = alpha + a_age[age] + a_edu[edu] + beta_female * female;
}
model {
  alpha ~ normal(0, 2);
  beta_female ~ normal(0, 1);
  sigma_age ~ normal(0, 1);
  sigma_edu ~ normal(0, 1);
  z_age ~ std_normal();
  z_edu ~ std_normal();
  y ~ binomial_logit(n, eta);
}
generated quantities {
  vector[J] theta = inv_logit(eta);
}
";

# ╔═╡ 08a0f412-a79b-4d9c-ba92-6e118c1255f4
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ c9b3fcce-bbf4-484d-b3fb-6b17be1693f7
if compare_stan
	using CmdStan
end

# ╔═╡ 9e85608e-b415-4671-8412-25381e28b263
if compare_stan
	res_mrp = compare_with_stan("mrp", stan_mrp, mrp_data, post_mrp; seed = 1, method = Sample(; delta = 0.95))
	stan_comparison = vcat(res_mrp.comparison; cols = :union)
end

# ╔═╡ a49ede7c-c84b-4a81-9543-5fcedca19530
md"
###### Elapsed times in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, the number to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"

# ╔═╡ 8ef5da6b-33be-4ae2-9293-4feff858f654
if compare_stan
	stan_timing = DataFrame([res_mrp.timing])
end

# ╔═╡ Cell order:
# ╠═6bf6d0a0-c925-4699-9aa5-a28d333bdbc2
# ╠═accb56ec-73ce-4201-ad72-71f72b0500f8
# ╠═a6eb9342-04b4-4db9-bff5-2a54ee32259c
# ╟─ee5f0d41-3bff-4b9d-880e-b72c1dd1c94c
# ╟─923fdf05-0cc2-4131-878a-e33bf070ad43
# ╠═334f2298-bd04-4306-86c8-556cb11dec56
# ╟─aef6a393-fa03-46d7-8bda-22d9d850bd58
# ╟─f650e4ba-dfab-4d5b-9b58-2002a685483d
# ╟─01144b31-a486-4c8b-957f-590e707b4d11
# ╠═fbb364ff-d390-4fb6-b6ed-48268d0f4c02
# ╠═d3b55e8c-67a3-442b-a38a-8a0bdd5d3850
# ╟─ab324555-e8d2-4965-8a15-3fb9ae46b2a3
# ╟─0a43d98d-3db4-46cd-ba8d-9a636a49687b
# ╠═d442a757-736d-4d98-853f-94a8ff1b8bbd
# ╠═581fca56-878e-466f-bb05-d6558827cc02
# ╟─aabc2e39-5e38-4bc1-8c31-dacc8f720298
# ╟─f9885e74-7ec6-4c34-8504-3657698c2dfa
# ╠═0a39807a-3ea2-4017-aa52-4137f235e754
# ╠═fd7fd8fe-9df1-486e-bf5e-d00cd9c43acc
# ╠═5fe48c52-ed4d-4d04-97e5-39bb695db18a
# ╟─9a378142-67e3-47b9-89dd-c7d92137e406
# ╠═3549bd9d-11ab-4501-aa59-f83ff254ec46
# ╠═7d32fbea-3942-42df-bc03-d96455a88488
# ╟─8892ba7d-b2ea-4db1-b33b-fb86aa0d7dbf
# ╠═94a4b012-c377-4966-97c7-0c0cd68bce15
# ╟─8e02904a-e175-4df7-a673-a3672269b1ad
# ╠═3ed9dc0c-e436-4e6b-a46f-8fc05b9ef7ae
# ╠═08a0f412-a79b-4d9c-ba92-6e118c1255f4
# ╠═c9b3fcce-bbf4-484d-b3fb-6b17be1693f7
# ╠═9e85608e-b415-4671-8412-25381e28b263
# ╟─a49ede7c-c84b-4a81-9543-5fcedca19530
# ╠═8ef5da6b-33be-4ae2-9293-4feff858f654
