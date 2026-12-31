### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 6219cd72-2a8d-41ee-91c4-e311e695d7db
using Pkg

# ╔═╡ 55f32500-f2de-4f84-abe5-8cd906704f5b
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 43aa9d26-e344-4e00-8dfe-bf892750100e
begin
	using CairoMakie
	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ a03fb2e5-facc-4642-9f28-68daa855381e
using MixedModels

# ╔═╡ ffb30851-95c8-445e-b3d8-40ef08f5c970
md" ## Chapter 29.1-29.3 - Sampling problems with latent variables, no vehicles in the park: fitting and understanding the model."

# ╔═╡ a76cc934-760f-4178-b6e7-132ad5b88d62
md" ##### Set page layout for notebook."

# ╔═╡ 01ecb238-1a70-4355-9fa5-27a2f4199442
notebook_layout()

# ╔═╡ e7017af6-0cb5-41ba-9c16-9c08c6b700de
md"""
51,953 yes/no answers of 2409 respondents to 27 questions on whether a vehicle violates the rule "No vehicles in the park". A logistic item-response model with varying intercepts for respondents and items, first fitted with marginal maximum likelihood (MixedModels.jl, as lme4 in the book).

This section of the book has no Stan models (the Bayesian fits follow in 29.02 and 29.03), so this notebook is the same as the CmdStan notebook, apart from the project and the packages it loads.
"""

# ╔═╡ 633f10e5-c530-4be6-ac76-a2d77118b7b2
begin
	park = CSV.read(bw_datadir("park", "park.csv"), DataFrame)
	item_names = [match(r"^\((\d+),'([^']*)'", l)[2] for l in readlines(bw_datadir("park", "park.txt"))]
	N = nrow(park)
	respondent_ids = sort(unique(park.submission_id))
	J = length(respondent_ids)
	K = length(item_names)
	respondent = indexin(park.submission_id, respondent_ids)
	item = park.question_id
	y = park.answer
	n_responses = [count(==(j), respondent) for j in 1:J]
	data_park = DataFrame(; y, respondent, item, male_name = park.male, white_name = park.white,
		n_responses_full = n_responses[respondent], n_skipped_full = K .- n_responses[respondent])
	(; N, J, K, all_27_answered = round(mean(n_responses .== K); digits = 2), fewest = minimum(n_responses), mean_y = round(mean(y); digits = 2))
end

# ╔═╡ a09c3ce1-4281-4d26-93e5-73594d2056d0
logit(p) = log(p / (1 - p));

# ╔═╡ 191467e3-a8c6-48bf-b9e9-b14587975141
md" ### 29.1 Fitting a model."

# ╔═╡ 47bfb9f3-f08d-44ee-b7dc-755a12714daa
md"
The book fits the models with lme4's `glmer`. Here MixedModels.jl is used, which also maximizes the Laplace approximation of the marginal likelihood (lme4's default `nAGQ = 1`).
"

# ╔═╡ 8c12d506-f137-4e52-bdde-b3a28cd75faa
begin
	groups = Dict(:item => Grouping(), :respondent => Grouping())
	fit_lme4_1 = fit(MixedModel,
		@formula(y ~ 1 + male_name + white_name + n_responses_full + (1 | item) + (1 | respondent)),
		data_park, Bernoulli(); contrasts = groups, progress = false)
end

# ╔═╡ 882a3565-ea7d-42f0-a96c-ad6546d23250
md"
Book: intercept -1.50 (0.46), male_name 0.07 (0.03), white_name 0.08 (0.03), n_responses_full -0.03 (0.01); standard deviations 1.92 (respondents) and 2.31 (items). The intercept here is about 0.2 higher, and the item standard deviation 2.40; the fit with `n_skipped_full` below reproduces the book's values (with the uncentered `n_responses_full` the optimization is harder).
"

# ╔═╡ 396405bb-937c-4e70-8d54-cb42cf481f80
md" ### 29.2 Understanding the fitted model."

# ╔═╡ f908ca9b-8592-4747-9d4d-edface46a40d
begin
	t_lme4 = @elapsed fit_lme4 = fit(MixedModel,
		@formula(y ~ 1 + male_name + white_name + n_skipped_full + (1 | item) + (1 | respondent)),
		data_park, Bernoulli(); contrasts = groups, progress = false)
	fit_lme4
end

# ╔═╡ bf2dad3e-3d47-4ec3-9903-6b423f0c5759
t_lme4

# ╔═╡ 848b42b3-262c-49ac-988d-ca10cd93aabe
let b = coef(fit_lme4), d = data_park
	baseline = (d.male_name .== 0) .& (d.white_name .== 0) .& (d.n_skipped_full .== 0)
	(Pr_baseline = round(logistic(b[1]); digits = 2), mean_y = round(mean(d.y); digits = 2),
	 mean_y_baseline = round(mean(d.y[baseline]); digits = 2), n_baseline = sum(baseline),
	 Pr_average_case = round(logistic(b[1] + b[2] * mean(d.male_name) + b[3] * mean(d.white_name) + b[4] * mean(d.n_skipped_full)); digits = 2),
	 mean_fitted = round(mean(fitted(fit_lme4)); digits = 2))
end

# ╔═╡ c0c0f097-90a3-423d-95bc-cde0cb201feb
md"
Book: ``\text{logit}^{-1}(-2.42) = 0.08``, but the mean of ``y`` is 0.24, 0.22 for the 10,748 baseline cases, 0.09 for the average case and 0.23 for the mean of the fitted probabilities. With large variation on the logit scale and predictions near 0, the mean probability is much higher than the probability of the mean.

A fake-data check: simulate varying intercepts and responses from the fitted model, and refit (with `n_responses_full`, as in the book's code).
"

# ╔═╡ c6545417-c102-49b4-907a-2e5a8fc4df29
begin
	fit_lme4_sim = let rng = Xoshiro(123)
		s = VarCorr(fit_lme4).σρ
		a_resp = randn(rng, J) .* s.respondent.σ[1]
		a_item = randn(rng, K) .* s.item.σ[1]
		X = [ones(N) data_park.male_name data_park.white_name data_park.n_skipped_full]
		p = logistic.(a_resp[respondent] .+ a_item[item] .+ X * coef(fit_lme4))
		d = copy(data_park); d.y_sim = Float64.(rand(rng, N) .< p)
		fit(MixedModel, @formula(y_sim ~ 1 + male_name + white_name + n_responses_full + (1 | item) + (1 | respondent)),
			d, Bernoulli(); contrasts = groups, progress = false)
	end
end

# ╔═╡ 63fde8e5-cca3-497b-9219-bd70b68b1144
md"
Book (with other simulated values): intercept -1.88 (0.53), 0.06, 0.12, -0.04, standard deviations 1.87 and 2.65. The estimates are within about a standard error of those of the data.
"

# ╔═╡ e21560c9-c884-4b64-b04c-655b6dd74ecc
md" ### 29.3 Near-collinearity in the posterior distribution."

# ╔═╡ 7e386213-5c43-43bd-bcbd-74a6db96f3f2
# conditional modes of the varying intercepts, by level, and (for 29.03) their conditional variances from the
# Laplace approximation: the diagonal of the inverse of Z'WZ + diag(1 / sigma^2)
function ranef_by_level(m, g)
	t = DataFrame(raneftables(m)[g])
	v = zeros(nrow(t)); v[t[:, g]] .= t[:, 2]
	v
end;

# ╔═╡ 5910ffc9-384c-4152-8a0f-d32c247cdec6
begin
	a_item_hat = ranef_by_level(fit_lme4, :item)
	a_resp_hat = ranef_by_level(fit_lme4, :respondent)
	item_avg = [mean(y[item .== k]) for k in 1:K]
	respondent_avg = [mean(y[respondent .== j]) for j in 1:J]
	o = sortperm(a_item_hat)
	DataFrame(item = item_names[o], a_item = round.(a_item_hat[o]; digits = 1), Pr_yes = round.(item_avg[o]; digits = 2))
end

# ╔═╡ d21cf239-0c63-499b-b285-99ea69e3db3a
let
	f = Figure(; size = (1000, 450))
	ax1 = Axis(f[1, 1]; xlabel = "Proportion of Yes responses for item", ylabel = "Estimated item intercept")
	scatter!(ax1, item_avg, a_item_hat; color = :black)
	ax2 = Axis(f[1, 2]; xlabel = "logit of proportion of Yes responses for item", ylabel = "Estimated item intercept")
	text!(ax2, logit.(item_avg), a_item_hat; text = item_names, fontsize = 9, align = (:center, :center))
	xlims!(ax2, -4.5, 5.5)
	f
end

# ╔═╡ 09e4e3b8-4830-4435-8f04-13c95eb2f64b
md"
Figure 29.1: the estimated item intercepts vs (a) the proportion and (b) the logit of the proportion of Yes responses for each item. The raw rates range from 2% (kite) to 99% (car).
"

# ╔═╡ e1cf5262-214f-46d9-bb3e-507a894ad7fc
let
	f = Figure(; size = (600, 450))
	ax = Axis(f[1, 1]; xlabel = "Proportion of Yes responses for respondent", ylabel = "Estimated respondent intercept")
	scatter!(ax, respondent_avg, a_resp_hat; color = (:black, 0.3), markersize = 4)
	f
end

# ╔═╡ 07c832b2-380a-4dfd-8891-99a857af4e7c
(all_yes = sum(respondent_avg .== 1), all_no = sum(respondent_avg .== 0))

# ╔═╡ 77cec64a-e32d-429f-a86c-1df85ef18923
md"
Figure 29.2: the estimated respondent intercepts vs the proportion of Yes responses of each respondent. 38 people answered Yes and 10 No to all their items (book: 38 and 10). The scatter comes mostly from the number of items answered: fewer answers mean more partial pooling.
"

# ╔═╡ 6c1c3308-f6c1-4105-b8ad-1d3948976ab7
let b = coef(fit_lme4), p0 = mean(y)
	(male_name = round(logistic(logit(p0) + b[2]); digits = 3), white_name_increase = round(logistic(logit(p0) + b[3]) - p0; digits = 3),
	 skipped_10 = round(logistic(logit(p0) + 10 * b[4]); digits = 2),
	 minus_plus_2 = round.(logistic.(logit(p0) .+ [-2, 2]); digits = 2))
end

# ╔═╡ d9d03647-8282-4e4c-bcaf-f6a1f9fc8b3b
md"
Book: male name 0.253, white name about 1.5 percentage points more, 10 skipped questions 0.30, and ``\pm 2`` on the logit scale from 0.24 gives 0.04 and 0.70.
"

# ╔═╡ Cell order:
# ╠═6219cd72-2a8d-41ee-91c4-e311e695d7db
# ╠═55f32500-f2de-4f84-abe5-8cd906704f5b
# ╠═43aa9d26-e344-4e00-8dfe-bf892750100e
# ╟─ffb30851-95c8-445e-b3d8-40ef08f5c970
# ╟─a76cc934-760f-4178-b6e7-132ad5b88d62
# ╠═01ecb238-1a70-4355-9fa5-27a2f4199442
# ╟─e7017af6-0cb5-41ba-9c16-9c08c6b700de
# ╠═a03fb2e5-facc-4642-9f28-68daa855381e
# ╠═633f10e5-c530-4be6-ac76-a2d77118b7b2
# ╠═a09c3ce1-4281-4d26-93e5-73594d2056d0
# ╟─191467e3-a8c6-48bf-b9e9-b14587975141
# ╟─47bfb9f3-f08d-44ee-b7dc-755a12714daa
# ╠═8c12d506-f137-4e52-bdde-b3a28cd75faa
# ╟─882a3565-ea7d-42f0-a96c-ad6546d23250
# ╟─396405bb-937c-4e70-8d54-cb42cf481f80
# ╠═f908ca9b-8592-4747-9d4d-edface46a40d
# ╠═bf2dad3e-3d47-4ec3-9903-6b423f0c5759
# ╠═848b42b3-262c-49ac-988d-ca10cd93aabe
# ╟─c0c0f097-90a3-423d-95bc-cde0cb201feb
# ╠═c6545417-c102-49b4-907a-2e5a8fc4df29
# ╟─63fde8e5-cca3-497b-9219-bd70b68b1144
# ╟─e21560c9-c884-4b64-b04c-655b6dd74ecc
# ╠═7e386213-5c43-43bd-bcbd-74a6db96f3f2
# ╠═5910ffc9-384c-4152-8a0f-d32c247cdec6
# ╠═d21cf239-0c63-499b-b285-99ea69e3db3a
# ╟─09e4e3b8-4830-4435-8f04-13c95eb2f64b
# ╠═e1cf5262-214f-46d9-bb3e-507a894ad7fc
# ╠═07c832b2-380a-4dfd-8891-99a857af4e7c
# ╟─77cec64a-e32d-429f-a86c-1df85ef18923
# ╠═6c1c3308-f6c1-4105-b8ad-1d3948976ab7
# ╟─d9d03647-8282-4e4c-bcaf-f6a1f9fc8b3b
