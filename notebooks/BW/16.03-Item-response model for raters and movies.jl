### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ c656a415-ee9f-031a-1c7a-22a9275badb7
using Pkg

# ╔═╡ 8238d38d-5e2a-3a16-c829-56ee8b89db5e
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 17cecb14-a394-7e70-7894-100551c9e378
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ ad51ba0f-2e1e-81ce-f022-e8be4f297133
md" ## Chapter 16.3 - Coding a series of models, simulated movie ratings: item-response model with parameters for raters and for movies."

# ╔═╡ 24be7c4a-4dfd-3498-7b29-fab1e21b9630
md" ##### Set page layout for notebook."

# ╔═╡ d5946527-f5f7-8e50-2f9f-624dfdcf213b
notebook_layout()

# ╔═╡ 99ebfbd8-47bc-32ca-7252-d449cb4d3e62
md"""
Section 16.3 of the book (`ratings_3.stan`): each rating depends on the movie (``a_j = \mu + \sigma_a \alpha_j``) and on the rater (``\sigma_b \beta_k``, positive ``\beta_k`` for difficult raters), first with every rater rating every movie (balanced, Figure 16.3), then with difficult raters more likely to rate crime movies and nice raters more likely to rate romantic comedies (Figures 16.4 and 16.5).

The model is fitted with DynamicHMC.jl; the Stan program of the CmdStan notebook is shown with its translation and run at the end of the notebook, for both data sets, to compare the posteriors.
"""

# ╔═╡ 209f1116-bc5d-088f-79ac-f34b6f66a17b
# true values against posterior medians with 50% (thick) and 95% (thin) intervals
function calibration_axis!(ax, draws::AbstractMatrix, truth; groups = nothing, markers = (:circle, :circle), labels = nothing)
	q = [quantile(draws[:, j], p) for j in axes(draws, 2), p in (0.025, 0.25, 0.5, 0.75, 0.975)]
	lo, hi = extrema([vec(q[:, [1, 5]]); truth])
	lines!(ax, [lo, hi], [lo, hi]; color = :grey)
	for j in eachindex(truth)
		lines!(ax, [q[j, 2], q[j, 4]], [truth[j], truth[j]]; color = :black, linewidth = 2)
		lines!(ax, [q[j, 1], q[j, 5]], [truth[j], truth[j]]; color = :black, linewidth = 0.5)
	end
	if groups === nothing
		scatter!(ax, q[:, 3], truth; color = :black, markersize = 6)
	else
		for (g, m, l) in zip((false, true), markers, labels)
			idx = groups .== g
			scatter!(ax, q[idx, 3], truth[idx]; marker = m, color = g ? :black : :white, strokecolor = :black, strokewidth = 1, markersize = 8, label = l)
		end
		axislegend(ax; position = :rb, framevisible = false)
	end
	ax
end;

# ╔═╡ b87268df-85e6-64f4-8602-632d0115d234
coverage(draws, truth) = (cover_50 = mean([quantile(draws[:, j], 0.25) <= truth[j] <= quantile(draws[:, j], 0.75) for j in eachindex(truth)]),
	cover_95 = mean([quantile(draws[:, j], 0.025) <= truth[j] <= quantile(draws[:, j], 0.975) for j in eachindex(truth)]));

# ╔═╡ 26dda801-16a7-b996-9dcf-a5e3b2ca0feb
# Helper (as in notebook 12.03): the normal log density of a vector, up to a constant
# (as Stan's `~` statement); `dot(r, r)` keeps the automatic differentiation cheap.
normal_lpdf_sum(y, mu, sigma::Real) = (r = y .- mu; -dot(r, r) / (2 * sigma^2) - length(y) * log(sigma));

# ╔═╡ 6dfd3217-bb62-5dfb-cf02-9d8042a75d6d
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

# ╔═╡ b5d6a517-71a1-2a2e-e400-773fb662b22e
md"""
###### The Stan program (`ratings_3`):
```stan
data {
  int N;
  vector[N] y;
  int J;
  int K;
  array[N] int<lower=1, upper=J> movie;
  array[N] int<lower=1, upper=K> rater;
}
parameters {
  vector[J] alpha;
  vector[K] beta;
  real mu;
  real<lower=0> sigma_a;
  real<lower=0> sigma_b;
  real<lower=0> sigma_y;
}
transformed parameters {
  vector[J] a = mu + sigma_a * alpha;
}
model {
  y ~ normal(a[movie] - sigma_b * beta[rater], sigma_y);
  alpha ~ normal(0, 1);
  beta ~ normal(0, 1);
  mu ~ normal(3, 5);
  sigma_a ~ normal(0, 5);
  sigma_b ~ normal(0, 5);
  sigma_y ~ normal(0, 5);
}
```
###### The DynamicHMC translation: the model has 144 parameters and up to 4000 ratings, so it is written with vectors, as in the Stan program, and sampled with `ad = :ReverseDiff` (a compiled tape; the log density has no branches that depend on the parameters). The `normal(0, 1)` priors of `alpha` and `beta` are ``-\frac{1}{2}(\alpha \cdot \alpha + \beta \cdot \beta)``, up to a constant. Stan's transformed parameter `a` is computed in the log density and, after sampling, from the draws (`add_a!`).
"""

# ╔═╡ 4d564c23-b3f5-b9b2-9ff2-1f508ed3b799
begin
	struct Ratings3
		y::Vector{Float64}
		movie::Vector{Int}
		rater::Vector{Int}
	end
	function (m::Ratings3)(θ)
		(; alpha, beta, mu, sigma_a, sigma_b, sigma_y) = θ
		a = mu .+ sigma_a .* alpha
		normal_lpdf_sum(m.y, a[m.movie] .- sigma_b .* beta[m.rater], sigma_y) -
			(dot(alpha, alpha) + dot(beta, beta)) / 2 + logpdf(Normal(3, 5), mu) +
			logpdf(Normal(0, 5), sigma_a) + logpdf(Normal(0, 5), sigma_b) + logpdf(Normal(0, 5), sigma_y)
	end
	t_ratings_3(J, K) = as((alpha = as(Vector, J), beta = as(Vector, K), mu = asℝ,
		sigma_a = asℝ₊, sigma_b = asℝ₊, sigma_y = asℝ₊))
	# Stan's transformed parameters a, from the draws
	function add_a!(post, J)
		for j in 1:J
			post[!, "a.$j"] = post.mu .+ post.sigma_a .* post[!, "alpha.$j"]
		end
		post
	end
end;

# ╔═╡ eba3ca79-a2ae-c79b-58ce-9ac7dea9dde3
md" ### Balanced data."

# ╔═╡ 128c5a93-e22a-4165-7271-0922ac62e660
begin
	rng = Xoshiro(1234)
	J, K = 40, 100
	movie = repeat(1:J; inner = K)
	rater = repeat(1:K; outer = J)
	mu, sigma_a, sigma_b, sigma_y = 3.0, 0.5, 0.5, 2.0
	alpha = randn(rng, J)
	beta = randn(rng, K)
	y = mu .+ sigma_a .* alpha[movie] .- sigma_b .* beta[rater] .+ sigma_y .* randn(rng, J * K)
	data_3 = (N = J * K, J = J, K = K, movie = movie, rater = rater, y = y)
	r_3 = dhmc_sample(Ratings3(y, movie, rater), t_ratings_3(J, K); rng = Xoshiro(1234), ad = :ReverseDiff)
	post_3 = add_a!(posterior_df(r_3), J)
	post_summary(post_3, [:mu, :sigma_a, :sigma_b, :sigma_y])
end

# ╔═╡ fdaab17b-af71-1385-f8b9-4fa1907ade7e
tree_summary(r_3)

# ╔═╡ 0e753e2d-bf7d-6ecc-a3d7-a8df2054db39
md"
The book reports ``\mu`` 3.19 (sd 0.11), ``\sigma_a`` 0.54, ``\sigma_b`` 0.52, ``\sigma_y`` 2.03, for true values 3, 0.5, 0.5 and 2. The scale parameters are estimated accurately; the mean level ``\mu`` is harder to pin down, because it depends on the average of only 40 movies and 100 raters.
"

# ╔═╡ b88e1d25-f889-a0e8-c3dd-f5b21d4de2aa
md" #### Figure 16.3: checking the ``\alpha_j``s and ``\beta_k``s."

# ╔═╡ da0062a4-3a85-116b-f671-6521870d13a1
begin
	alpha_post = Matrix(post_3[:, ["alpha.$j" for j in 1:J]])
	beta_post = Matrix(post_3[:, ["beta.$k" for k in 1:K]])
	f = Figure(; size = (1000, 480))
	calibration_axis!(Axis(f[1, 1]; xlabel = "Posterior median, 50%, and 95% interval", ylabel = "True parameter value", title = "Checking the αⱼ's", aspect = 1), alpha_post, alpha)
	calibration_axis!(Axis(f[1, 2]; xlabel = "Posterior median, 50%, and 95% interval", ylabel = "True parameter value", title = "Checking the βₖ's", aspect = 1), beta_post, beta)
	f
end

# ╔═╡ a16b7b4f-2304-f734-ae23-d11a3e7322d8
DataFrame([(parameters = "alpha", coverage(alpha_post, alpha)...), (parameters = "beta", coverage(beta_post, beta)...)])

# ╔═╡ 9322a819-19a1-dc3e-4930-d4129b43a512
md" ### Unbalanced data: difficult raters prefer crime movies."

# ╔═╡ cd01daf7-f35f-3d16-c78f-b7ceab0191cb
md"
Half the movies are romantic comedies, half crime movies. A difficult rater (``\beta_k > 0``) rates a crime movie with probability 0.7 and a romantic comedy with probability 0.2; for a nice rater it is the other way around. The ratings themselves are those of the balanced simulation. The model is the same `Ratings3`, with the selected ratings as data.
"

# ╔═╡ 9723097a-5066-4568-38ae-b0423b05c749
begin
	genre = [fill("romantic", J ÷ 2); fill("crime", J - J ÷ 2)]
	prob_rated = ifelse.(beta[rater] .> 0, ifelse.(genre[movie] .== "romantic", 0.2, 0.7), ifelse.(genre[movie] .== "romantic", 0.7, 0.2))
	rated = rand(rng, J * K) .< prob_rated
	data_3a = (N = sum(rated), J = J, K = K, movie = movie[rated], rater = rater[rated], y = y[rated])
	r_3a = dhmc_sample(Ratings3(y[rated], movie[rated], rater[rated]), t_ratings_3(J, K); rng = Xoshiro(1234), ad = :ReverseDiff)
	post_3a = add_a!(posterior_df(r_3a), J)
	(ratings = sum(rated), summary = post_summary(post_3a, [:mu, :sigma_a, :sigma_b, :sigma_y]))
end

# ╔═╡ 80838fca-8efb-4bf9-2e81-837c064bcf10
md"
The book reports ``\mu`` 3.19, ``\sigma_a`` 0.55, ``\sigma_b`` 0.61 and ``\sigma_y`` 2.01 for its simulation.
"

# ╔═╡ e343a8ed-d7b2-6d0f-e989-4aa07279cab9
md" #### Figure 16.4: checking the fit with unbalanced data."

# ╔═╡ 60dc8c5f-b3ae-5f2c-101c-1a9d3c1f1c00
begin
	alpha_post_a = Matrix(post_3a[:, ["alpha.$j" for j in 1:J]])
	beta_post_a = Matrix(post_3a[:, ["beta.$k" for k in 1:K]])
	f4 = Figure(; size = (1000, 500))
	Label(f4[0, 1:2], "Checking fits for model when difficult reviewers were more likely to rate certain genres"; fontsize = 15)
	calibration_axis!(Axis(f4[1, 1]; xlabel = "Posterior median, 50%, and 95% interval", ylabel = "True parameter value", title = "Checking the αⱼ's", aspect = 1),
		alpha_post_a, alpha; groups = genre .== "crime", labels = ("Romantic comedies", "Crime movies"))
	calibration_axis!(Axis(f4[1, 2]; xlabel = "Posterior median, 50%, and 95% interval", ylabel = "True parameter value", title = "Checking the βₖ's", aspect = 1),
		beta_post_a, beta; groups = beta .> 0, labels = ("Nice raters", "Difficult raters"))
	f4
end

# ╔═╡ 56eaf2cd-a32f-3bed-fe75-162e66ee10f9
DataFrame([(parameters = "alpha", coverage(alpha_post_a, alpha)...), (parameters = "beta", coverage(beta_post_a, beta)...)])

# ╔═╡ 3705a272-afa4-9b30-d0b5-d96298fc7bf1
md"
The intervals still cover most true values, but less well than with balanced data, and the scale estimates have moved: in this simulation ``\sigma_a`` is overestimated (0.71) and ``\sigma_b`` underestimated (0.34) (true values 0.5 and 0.5; the book's run gave 0.55 and 0.61; Stan gives the same values for these data, see the comparison at the end). Each rater now rates mostly one genre, so a rater's severity and the quality of the genre's movies are partly confounded: the data separate them only through the minority of ratings that cross genres, and part of the rater differences ends up in the movie parameters.
"

# ╔═╡ de04e233-836c-26f1-3433-e96e2d9647ca
md" #### Figure 16.5: raw averages against model-based estimates."

# ╔═╡ be92623f-f269-1dcc-402d-f89747e1333f
begin
	ybar = [mean(y[(movie .== j) .& rated]) for j in 1:J]
	a_true = mu .+ sigma_a .* alpha
	a_post_median = [median(post_3a[:, "a.$j"]) for j in 1:J]
	f5 = Figure(; size = (1000, 500))
	Label(f5[0, 1:2], "Problems with raw averages when difficult reviewers were more likely to rate certain genres"; fontsize = 15)
	lo, hi = extrema([a_post_median; ybar; a_true])
	for (i, (x, xl, t)) in enumerate([(ybar, "Raw average rating for movie j", "Problems with raw averaging"),
			(a_post_median, "Posterior median estimate for movie j", "Model-based estimates do better")])
		ax = Axis(f5[1, i]; xlabel = xl, ylabel = "True aⱼ", title = t, aspect = 1)
		lines!(ax, [lo, hi], [lo, hi]; color = :grey)
		r = genre .== "romantic"
		scatter!(ax, x[r], a_true[r]; color = :white, strokecolor = :black, strokewidth = 1, label = "Romantic comedies")
		scatter!(ax, x[.!r], a_true[.!r]; color = :black, label = "Crime movies")
		axislegend(ax; position = :rb, framevisible = false)
	end
	f5
end

# ╔═╡ b246e3f6-2ad4-cfcf-93d5-c0265de95df6
DataFrame(estimate = ["raw average", "posterior median"],
	mean_error_romantic = [mean((ybar .- a_true)[genre .== "romantic"]), mean((a_post_median .- a_true)[genre .== "romantic"])],
	mean_error_crime = [mean((ybar .- a_true)[genre .== "crime"]), mean((a_post_median .- a_true)[genre .== "crime"])],
	rmse = [sqrt(mean((ybar .- a_true) .^ 2)), sqrt(mean((a_post_median .- a_true) .^ 2))])

# ╔═╡ 6a5d506a-533e-cea2-6a1f-47cfcb8a8f0e
md"
The raw averages overrate romantic comedies (rated mostly by nice raters) and underrate crime movies (rated mostly by difficult raters). The model estimates each rater's severity from all the movies they rated and does better: it reduces the genre bias by roughly 40% and the root mean squared error from 0.42 to 0.31. It does not remove the bias completely here, for the confounding described above; with more ratings per rater, or more ratings across genres, it would.
"

# ╔═╡ 440a05ee-f49a-c2e3-5aac-1241b35cbe48
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl for both data sets, and both posteriors side by side (including the transformed parameters `a`). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 0b4e6ebe-a47c-2f18-699f-4e7f4959e995
stan_ratings_3 = "
data {
  int N;
  vector[N] y;
  int J;
  int K;
  array[N] int<lower=1, upper=J> movie;
  array[N] int<lower=1, upper=K> rater;
}
parameters {
  vector[J] alpha;
  vector[K] beta;
  real mu;
  real<lower=0> sigma_a;
  real<lower=0> sigma_b;
  real<lower=0> sigma_y;
}
transformed parameters {
  vector[J] a = mu + sigma_a * alpha;
}
model {
  y ~ normal(a[movie] - sigma_b * beta[rater], sigma_y);
  alpha ~ normal(0, 1);
  beta ~ normal(0, 1);
  mu ~ normal(3, 5);
  sigma_a ~ normal(0, 5);
  sigma_b ~ normal(0, 5);
  sigma_y ~ normal(0, 5);
}
";

# ╔═╡ 008a3069-ac02-807e-4db6-d6694e3bbb99
# Set to true to fit the Stan model and compare it with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 130f458e-9748-74d9-3627-626914612852
if compare_stan
	using CmdStan
end

# ╔═╡ bcfe1062-0b0c-41c6-2ab8-d5fa3ef09ec7
if compare_stan
	res_3 = compare_with_stan("ratings_3", stan_ratings_3, data_3, post_3; seed = 1234)
	res_3.comparison
end

# ╔═╡ 9446b6fd-c36b-fa92-3d59-0fdd138fc6cb
if compare_stan
	res_3a = compare_with_stan("ratings_3a", stan_ratings_3, data_3a, post_3a; seed = 1234)
	res_3a.comparison
end

# ╔═╡ 1fb1b440-f5d2-7f45-9cff-19aac045e29f
if compare_stan
	stan_comparison = vcat(res_3.comparison, res_3a.comparison; cols = :union)
end

# ╔═╡ dd4a5a08-c9dd-3412-bc5d-089806667fc1
md"
###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another; the first run of a model includes Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`), and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable).
"

# ╔═╡ 1a86f8b0-a19c-9af8-a248-53a8cac9e8e4
if compare_stan
	stan_timing = DataFrame([res_3.timing, res_3a.timing])
end

# ╔═╡ Cell order:
# ╠═c656a415-ee9f-031a-1c7a-22a9275badb7
# ╠═8238d38d-5e2a-3a16-c829-56ee8b89db5e
# ╠═17cecb14-a394-7e70-7894-100551c9e378
# ╟─ad51ba0f-2e1e-81ce-f022-e8be4f297133
# ╟─24be7c4a-4dfd-3498-7b29-fab1e21b9630
# ╠═d5946527-f5f7-8e50-2f9f-624dfdcf213b
# ╟─99ebfbd8-47bc-32ca-7252-d449cb4d3e62
# ╠═209f1116-bc5d-088f-79ac-f34b6f66a17b
# ╠═b87268df-85e6-64f4-8602-632d0115d234
# ╠═26dda801-16a7-b996-9dcf-a5e3b2ca0feb
# ╠═6dfd3217-bb62-5dfb-cf02-9d8042a75d6d
# ╟─b5d6a517-71a1-2a2e-e400-773fb662b22e
# ╠═4d564c23-b3f5-b9b2-9ff2-1f508ed3b799
# ╟─eba3ca79-a2ae-c79b-58ce-9ac7dea9dde3
# ╠═128c5a93-e22a-4165-7271-0922ac62e660
# ╠═fdaab17b-af71-1385-f8b9-4fa1907ade7e
# ╟─0e753e2d-bf7d-6ecc-a3d7-a8df2054db39
# ╟─b88e1d25-f889-a0e8-c3dd-f5b21d4de2aa
# ╠═da0062a4-3a85-116b-f671-6521870d13a1
# ╠═a16b7b4f-2304-f734-ae23-d11a3e7322d8
# ╟─9322a819-19a1-dc3e-4930-d4129b43a512
# ╟─cd01daf7-f35f-3d16-c78f-b7ceab0191cb
# ╠═9723097a-5066-4568-38ae-b0423b05c749
# ╟─80838fca-8efb-4bf9-2e81-837c064bcf10
# ╟─e343a8ed-d7b2-6d0f-e989-4aa07279cab9
# ╠═60dc8c5f-b3ae-5f2c-101c-1a9d3c1f1c00
# ╠═56eaf2cd-a32f-3bed-fe75-162e66ee10f9
# ╟─3705a272-afa4-9b30-d0b5-d96298fc7bf1
# ╟─de04e233-836c-26f1-3433-e96e2d9647ca
# ╠═be92623f-f269-1dcc-402d-f89747e1333f
# ╠═b246e3f6-2ad4-cfcf-93d5-c0265de95df6
# ╟─6a5d506a-533e-cea2-6a1f-47cfcb8a8f0e
# ╟─440a05ee-f49a-c2e3-5aac-1241b35cbe48
# ╠═0b4e6ebe-a47c-2f18-699f-4e7f4959e995
# ╠═008a3069-ac02-807e-4db6-d6694e3bbb99
# ╠═130f458e-9748-74d9-3627-626914612852
# ╠═bcfe1062-0b0c-41c6-2ab8-d5fa3ef09ec7
# ╠═9446b6fd-c36b-fa92-3d59-0fdd138fc6cb
# ╠═1fb1b440-f5d2-7f45-9cff-19aac045e29f
# ╟─dd4a5a08-c9dd-3412-bc5d-089806667fc1
# ╠═1a86f8b0-a19c-9af8-a248-53a8cac9e8e4
