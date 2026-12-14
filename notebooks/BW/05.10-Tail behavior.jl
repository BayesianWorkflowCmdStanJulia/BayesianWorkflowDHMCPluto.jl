### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 4d44534b-0323-4398-8bce-85caa7bde434
using Pkg

# ╔═╡ ca7f935c-b980-4f93-a3bb-8cf389e6011b
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 7b3fa097-55e1-481f-b974-a1100a229c49
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 3c815f19-8474-4cbd-bbed-c1d5dd7a9b8e
md" ## Chapter 5.10 - Building statistical models: tail behavior and how the prior and likelihood combine."

# ╔═╡ ea031571-f2d4-4feb-98eb-3f0c4640d95f
md" ##### Set page layout for notebook."

# ╔═╡ b7eaf3f3-5dd9-485b-83f3-773151e7bc38
notebook_layout()

# ╔═╡ 726d6c3e-9f20-4199-8c45-31c087bcc637
md"""
Section 5.10 of the book, following `misc/chapter_05/section_05_10` and its three Stan programs: logistic priors on the logit scale (Figure 5.9), prior-likelihood conflict with a normal prior (Figure 5.10), a Cauchy prior (Figures 5.11 and 5.12), and a model with a bias term (Figure 5.13).

The Stan programs of the CmdStan notebook are shown as Stan code, each followed by its DynamicHMC.jl translation. The Stan programs themselves run in the comparison section at the end of the notebook (set `BWP_STAN=true`).
"""

# ╔═╡ c306ac3d-24dd-424c-b5fd-66672e611616
md" ### Priors under transformation of parameters: Figure 5.9."

# ╔═╡ 115defef-3958-4b70-88ca-634190a58472
md"
A logistic(0, ``\sigma``) prior on ``\phi = \text{logit}(p)`` and the implied prior on ``p``. ``\sigma = 1`` gives a uniform prior on ``p``; for ``\sigma = 4`` the prior looks weak on the logit scale but piles up its mass near 0 and 1 on the probability scale.
"

# ╔═╡ 9219632c-87d5-4149-be26-d60874663c36
let
	φ = range(-20, 20; length = 2000)
	p = range(0.01, 0.99; length = 500)
	f = Figure(; size = (900, 900))
	Label(f[0, 1], "Logit scale"); Label(f[0, 2], "Probability scale")
	for (i, σ) in enumerate((0.25, 0.5, 1, 2, 4))
		ax = Axis(f[i, 1]; ylabel = "σ = $σ", xlabel = i == 5 ? "φ" : "")
		hideydecorations!(ax; label = false)
		lines!(ax, φ, pdf.(Logistic(0, σ), φ); color = :black)
		ax = Axis(f[i, 2]; xlabel = i == 5 ? "p" : "")
		hideydecorations!(ax)
		lines!(ax, p, pdf.(Logistic(0, σ), log.(p ./ (1 .- p))) ./ (p .* (1 .- p)); color = :black)
	end
	f
end

# ╔═╡ 640519a9-0a12-439b-8eac-cb847959bfdc
md" ### Prior-likelihood conflict in a simple linear model."

# ╔═╡ deae1001-eb6c-4b1d-bfc2-dd4ed4ae33f5
md"
``N = 100`` observations ``y_i \sim \text{normal}(\theta, \sigma)`` with ``\sigma = 10``, so that ``\sigma / \sqrt{N} = 1`` and prior and data carry equal information, and ``\theta \sim \text{normal}(0, 1)``. As in the book's code the simulated data are shifted to have mean exactly 2, and later 10.
"

# ╔═╡ 1edc3e57-26b9-4439-8749-360dccf8d494
begin
	y_sim = let y = 2 .+ 10 .* randn(Xoshiro(123), 100)
		(y .- mean(y)) ./ std(y) .* 10
	end
	with_mean(ybar) = (N = 100, y = y_sim .+ ybar)
end;

# ╔═╡ 037fe90a-a235-452d-9c65-218d2f88e7d3
md"
The three Stan programs of the book share their data and their data model; in the DynamicHMC translation one struct with the data serves all three, with the prior as a field: normal(0, 1) or Cauchy(0, 1) on ``\theta``. The flat prior on ``\sigma`` adds nothing to the log density.
"

# ╔═╡ 27c9d48f-50bd-4d2d-b804-517ac73a9bc1
md"""
```stan
data {
  int N;
  vector[N] y;
}
parameters {
  real theta;
  real<lower=0> sigma;
}
model {
  theta ~ normal(0, 1);
  y ~ normal(theta, sigma);
}
```
"""

# ╔═╡ 03ee2c9f-2965-4d47-aa99-437a8d9c6888
begin
	struct PriorConflict{D}
		y::Vector{Float64}
		theta_prior::D
	end
	(m::PriorConflict)(θ) = logpdf(m.theta_prior, θ.theta) + loglikelihood(Normal(θ.theta, θ.sigma), m.y)
	t_conflict = as((theta = asℝ, sigma = asℝ₊))
	normal_prior_model(ybar) = PriorConflict(with_mean(ybar).y, Normal(0, 1))
end;

# ╔═╡ eb2e671f-14ba-458c-8e82-7a057a27b056
md"""
```stan
data {
  int N;
  vector[N] y;
}
parameters {
  real theta;
  real<lower=0> sigma;
}
model {
  theta ~ cauchy(0, 1);
  y ~ normal(theta, sigma);
}
```
"""

# ╔═╡ cc954d8c-1673-4573-b121-2492f1bbe2d9
cauchy_prior_model(ybar) = PriorConflict(with_mean(ybar).y, Cauchy(0, 1));

# ╔═╡ 3a90a1cb-e7b8-4928-a745-f16a2e3b2797
md"
The third program adds a bias term with a Cauchy(0, 0.1) prior.
"

# ╔═╡ aef79096-16b5-4bb9-8fcb-27b7ad588559
md"""
```stan
data {
  int N;
  vector[N] y;
}
parameters {
  real theta, bias;
  real<lower=0> sigma;
}
model {
  theta ~ normal(0, 1);
  y ~ normal(theta + bias, sigma);
  bias ~ cauchy(0, 0.1);
}
```
"""

# ╔═╡ 493e4a06-a286-4bfd-9461-c17d7c945290
begin
	struct BiasModel
		y::Vector{Float64}
	end
	(m::BiasModel)(θ) = logpdf(Normal(0, 1), θ.theta) +
		loglikelihood(Normal(θ.theta + θ.bias, θ.sigma), m.y) + logpdf(Cauchy(0, 0.1), θ.bias)
	t_bias = as((theta = asℝ, bias = asℝ, sigma = asℝ₊))
end;

# ╔═╡ f088dac1-f984-429c-a709-ac483c0c88a0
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

# ╔═╡ e5263a6c-147e-4e1f-9e44-012bebf2147d
summ(post, pars) = post_summary(post, pars)[:, [:name, :Mean, :StdDev, Symbol("5%"), Symbol("95%")]];

# ╔═╡ 9b9db44a-f9d4-4f21-b39c-3068998b7772
post_normal = Dict(ybar => posterior_df(dhmc_sample(normal_prior_model(ybar), t_conflict; rng = Xoshiro(1)))
	for ybar in (2, 10));

# ╔═╡ e4c02302-20e9-4b6b-b7fb-aee3569955d4
let
	rows = map((2, 10)) do ybar
		post = post_normal[ybar].theta
		(ybar = ybar, mean = mean(post), sd = std(post), analytic_mean = ybar / 2, analytic_sd = sqrt(0.5))
	end
	DataFrame(rows)
end

# ╔═╡ 39c54016-3572-4270-ac60-ae812251aaec
md"
The posterior is normal(``0.5 \bar{y}, 0.71``) in both cases. For ``\bar{y} = 10`` the posterior, centered at 5, contradicts both the prior and the likelihood, but nothing in the posterior itself signals the conflict.
"

# ╔═╡ 28505416-f975-4cd0-a2d3-655753633f9b
function conflict_plot(prior, ybar, title; xr = (-4.1, ybar + 4.1))
	θ = range(xr...; length = 1000)
	post = pdf.(prior, θ) .* pdf.(Normal(ybar, 1), θ)
	post ./= sum(post) * step(θ)
	ax_fig = Figure(; size = (650, 280))
	ax = Axis(ax_fig[1, 1]; title, xlabel = "θ")
	hideydecorations!(ax)
	lines!(ax, θ, pdf.(prior, θ); color = :black, label = "prior")
	lines!(ax, θ, pdf.(Normal(ybar, 1), θ); color = :grey, label = "likelihood")
	lines!(ax, θ, post; color = :red, label = "posterior")
	axislegend(ax; position = :lt)
	ax_fig
end;

# ╔═╡ 9d6341ee-54f3-43ce-8b48-bb7d500dd912
md" #### Figure 5.10: normal prior, ``\bar{y} = 2`` and ``\bar{y} = 10``."

# ╔═╡ 2b14f8cb-8345-4106-95af-3ace9bd2cd50
conflict_plot(Normal(0, 1), 2, "(a) normal prior, ȳ = 2")

# ╔═╡ bdc9c736-8e57-4ee3-8ea1-3cec1a904e0b
conflict_plot(Normal(0, 1), 10, "(b) normal prior, ȳ = 10")

# ╔═╡ 0d06f067-d88a-44de-a657-8290695a3847
md"
With a Cauchy(0, 1) prior, the book gives posterior mean 1.3 and sd 0.9 for ``\bar{y} = 2``, and mean 9.8 and sd 1.0 for ``\bar{y} = 10``: when the data conflict with the prior, the long-tailed prior gives way.
"

# ╔═╡ 97d97257-3ed1-4dd2-9bbb-b326a7ee848f
post_cauchy = Dict(ybar => posterior_df(dhmc_sample(cauchy_prior_model(ybar), t_conflict; rng = Xoshiro(1)))
	for ybar in (2, 10));

# ╔═╡ e3d326a8-c314-45c7-a166-8aa5ff3d2459
vcat([insertcols!(summ(post_cauchy[ybar], [:theta]), 1, :ybar => ybar) for ybar in (2, 10)]...)

# ╔═╡ 5ed252bf-2a11-493b-8fe7-3b74c3d887d7
md" #### Figure 5.11: Cauchy prior, ``\bar{y} = 2`` and ``\bar{y} = 10``."

# ╔═╡ fc5404dd-d2b2-4794-8164-ed5bc15466d6
conflict_plot(Cauchy(0, 1), 2, "(a) Cauchy prior, ȳ = 2")

# ╔═╡ c409af99-4ee5-43d2-840c-b0d1abac9057
conflict_plot(Cauchy(0, 1), 10, "(b) Cauchy prior, ȳ = 10")

# ╔═╡ b6f5b3bd-4b2c-402a-917e-e9f23830a88c
md" #### Figure 5.12: the shrinkage factor ``1 - E(\theta|y)/\bar{y}``, computed on a grid as in the book's code."

# ╔═╡ b8dcc68f-b72a-4305-97fb-332fde1ff869
function post_mean_cauchy(ybar)
	θ = range(-5, ybar + 5; step = 0.01)
	w = pdf.(Cauchy(0, 1), θ) .* pdf.(Normal(ybar, 1), θ)
	sum(w .* θ) / sum(w)
end;

# ╔═╡ 9e4eca2a-a5f1-449e-a22e-3919cafb5dfd
let
	ys = range(0.05, 10; step = 0.05)
	f = Figure(; size = (700, 330))
	ax = Axis(f[1, 1]; xlabel = "ȳ", ylabel = "Shrinkage factor")
	hlines!(ax, [0.5]; color = :black)
	lines!(ax, ys, 1 .- post_mean_cauchy.(ys) ./ ys; color = :red)
	text!(ax, 7, 0.45; text = "normal-normal model")
	text!(ax, 7, 0.1; text = "normal-Cauchy model", color = :red)
	ylims!(ax, 0, 0.55)
	f
end

# ╔═╡ dcd9d71c-6ce3-4477-9722-979d13e414ca
md" ### Adding a bias term."

# ╔═╡ 6869aba3-ffff-4fc4-9746-547e483f84a6
md"
``y \sim \text{normal}(\theta + \text{bias}, \sigma)`` with ``\theta \sim \text{normal}(0, 1)`` and ``\text{bias} \sim \text{Cauchy}(0, 0.1)``. The book gives, for ``\bar{y} = 2``, posterior means 0.9 for ``\theta`` and 0.2 for the bias (sd 0.6); for ``\bar{y} = 10``, 0.2 and 9.6.
"

# ╔═╡ dbb21d13-ee97-4710-a411-6d0f9f6f3c36
post_bias = Dict(ybar => posterior_df(dhmc_sample(BiasModel(with_mean(ybar).y), t_bias; rng = Xoshiro(1)))
	for ybar in (2, 10));

# ╔═╡ 4df27be0-f248-4600-b178-2f88de7ec83f
vcat([insertcols!(summ(post_bias[ybar], [:theta, :bias]), 1, :ybar => ybar) for ybar in (2, 10)]...)

# ╔═╡ 9feb7932-2088-442a-adfd-81684bba35af
md" #### Figure 5.13: posterior means of ``\theta`` and the bias as functions of ``\bar{y}``."

# ╔═╡ 9df50faa-d286-4355-8738-d48c10aca703
bias_grid = let
	rows = map(0.5:0.5:10) do ybar
		post = posterior_df(dhmc_sample(BiasModel(with_mean(ybar).y), t_bias; ndraws = 2500, rng = Xoshiro(1)))
		(ybar = ybar, theta = mean(post.theta), bias = mean(post.bias))
	end
	DataFrame(rows)
end;

# ╔═╡ f23892c5-c2ee-4dcb-bc38-fb5a02b7cc7b
let
	f = Figure(; size = (700, 400))
	ax = Axis(f[1, 1]; xlabel = "ȳ", ylabel = "Posterior mean")
	lines!(ax, [0; bias_grid.ybar], [0; bias_grid.theta]; color = :black, label = "θ")
	lines!(ax, [0; bias_grid.ybar], [0; bias_grid.bias]; color = :red, label = "bias")
	axislegend(ax; position = :lt)
	f
end

# ╔═╡ 8f0a7c43-715b-4d50-87f5-82451363e7bd
md"
``E(\theta | y)`` first grows with ``\bar{y}`` and then falls back toward 0: once the data are far from the prior, the discrepancy is attributed to the bias.
"

# ╔═╡ 74643f4e-7a02-495d-a6b4-b69617c2a464
md" ### Comparison with Stan.

###### The Stan programs of this notebook, run with CmdStan.jl with the same data and seeds, and both posteriors side by side (`z` is the difference of the means in units of Stan's posterior sd). Set `BWP_STAN=true` (and have a CmdStan installation) to run them. Each program is compared for ``\bar{y} = 2`` and ``\bar{y} = 10``; the 20 fits of the bias model for Figure 5.13 use the same program and are not compared one by one."

# ╔═╡ cdbeb5e8-1041-4226-9379-07c91df8be09
stan_normal = "
data {
  int N;
  vector[N] y;
}
parameters {
  real theta;
  real<lower=0> sigma;
}
model {
  theta ~ normal(0, 1);
  y ~ normal(theta, sigma);
}
";

# ╔═╡ 4d573623-bfce-4719-8337-bef644e1bc84
stan_cauchy = "
data {
  int N;
  vector[N] y;
}
parameters {
  real theta;
  real<lower=0> sigma;
}
model {
  theta ~ cauchy(0, 1);
  y ~ normal(theta, sigma);
}
";

# ╔═╡ 9ae246c5-a157-446b-b26d-2c1a92ea47f1
stan_bias = "
data {
  int N;
  vector[N] y;
}
parameters {
  real theta, bias;
  real<lower=0> sigma;
}
model {
  theta ~ normal(0, 1);
  y ~ normal(theta + bias, sigma);
  bias ~ cauchy(0, 0.1);
}
";

# ╔═╡ 5df7aa0e-628c-4878-8e28-dcf0f2bf57e9
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ c5f9dcf6-bcb2-4d85-825d-fc7bdb11ec8e
if compare_stan
	using CmdStan
end

# ╔═╡ 6a7a7917-15e5-49b6-b0b7-1bd3abe6d771
if compare_stan
	res_conflict = [compare_with_stan("$(name)_ybar$ybar", prog, with_mean(ybar), posts[ybar]; seed = 1)
		for (name, prog, posts) in [("normal_prior", stan_normal, post_normal),
			("cauchy_prior", stan_cauchy, post_cauchy), ("bias", stan_bias, post_bias)]
		for ybar in (2, 10)]
	stan_comparison = vcat([r.comparison for r in res_conflict]...; cols = :union)
end

# ╔═╡ b4cc301e-d8f8-4032-85bc-660967d63fc9
md"
###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another; the first run of a model includes Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`), and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable).
"

# ╔═╡ 41432720-11a3-463f-97da-b8561ae0096d
if compare_stan
	stan_timing = DataFrame([r.timing for r in res_conflict])
end

# ╔═╡ Cell order:
# ╠═4d44534b-0323-4398-8bce-85caa7bde434
# ╠═ca7f935c-b980-4f93-a3bb-8cf389e6011b
# ╠═7b3fa097-55e1-481f-b974-a1100a229c49
# ╟─3c815f19-8474-4cbd-bbed-c1d5dd7a9b8e
# ╟─ea031571-f2d4-4feb-98eb-3f0c4640d95f
# ╠═b7eaf3f3-5dd9-485b-83f3-773151e7bc38
# ╟─726d6c3e-9f20-4199-8c45-31c087bcc637
# ╟─c306ac3d-24dd-424c-b5fd-66672e611616
# ╟─115defef-3958-4b70-88ca-634190a58472
# ╠═9219632c-87d5-4149-be26-d60874663c36
# ╟─640519a9-0a12-439b-8eac-cb847959bfdc
# ╟─deae1001-eb6c-4b1d-bfc2-dd4ed4ae33f5
# ╠═1edc3e57-26b9-4439-8749-360dccf8d494
# ╟─037fe90a-a235-452d-9c65-218d2f88e7d3
# ╟─27c9d48f-50bd-4d2d-b804-517ac73a9bc1
# ╠═03ee2c9f-2965-4d47-aa99-437a8d9c6888
# ╟─eb2e671f-14ba-458c-8e82-7a057a27b056
# ╠═cc954d8c-1673-4573-b121-2492f1bbe2d9
# ╟─3a90a1cb-e7b8-4928-a745-f16a2e3b2797
# ╟─aef79096-16b5-4bb9-8fcb-27b7ad588559
# ╠═493e4a06-a286-4bfd-9461-c17d7c945290
# ╠═f088dac1-f984-429c-a709-ac483c0c88a0
# ╠═e5263a6c-147e-4e1f-9e44-012bebf2147d
# ╠═9b9db44a-f9d4-4f21-b39c-3068998b7772
# ╠═e4c02302-20e9-4b6b-b7fb-aee3569955d4
# ╟─39c54016-3572-4270-ac60-ae812251aaec
# ╠═28505416-f975-4cd0-a2d3-655753633f9b
# ╟─9d6341ee-54f3-43ce-8b48-bb7d500dd912
# ╠═2b14f8cb-8345-4106-95af-3ace9bd2cd50
# ╠═bdc9c736-8e57-4ee3-8ea1-3cec1a904e0b
# ╟─0d06f067-d88a-44de-a657-8290695a3847
# ╠═97d97257-3ed1-4dd2-9bbb-b326a7ee848f
# ╠═e3d326a8-c314-45c7-a166-8aa5ff3d2459
# ╟─5ed252bf-2a11-493b-8fe7-3b74c3d887d7
# ╠═fc5404dd-d2b2-4794-8164-ed5bc15466d6
# ╠═c409af99-4ee5-43d2-840c-b0d1abac9057
# ╟─b6f5b3bd-4b2c-402a-917e-e9f23830a88c
# ╠═b8dcc68f-b72a-4305-97fb-332fde1ff869
# ╠═9e4eca2a-a5f1-449e-a22e-3919cafb5dfd
# ╟─dcd9d71c-6ce3-4477-9722-979d13e414ca
# ╟─6869aba3-ffff-4fc4-9746-547e483f84a6
# ╠═dbb21d13-ee97-4710-a411-6d0f9f6f3c36
# ╠═4df27be0-f248-4600-b178-2f88de7ec83f
# ╟─9feb7932-2088-442a-adfd-81684bba35af
# ╠═9df50faa-d286-4355-8738-d48c10aca703
# ╠═f23892c5-c2ee-4dcb-bc38-fb5a02b7cc7b
# ╟─8f0a7c43-715b-4d50-87f5-82451363e7bd
# ╟─74643f4e-7a02-495d-a6b4-b69617c2a464
# ╠═cdbeb5e8-1041-4226-9379-07c91df8be09
# ╠═4d573623-bfce-4719-8337-bef644e1bc84
# ╠═9ae246c5-a157-446b-b26d-2c1a92ea47f1
# ╠═5df7aa0e-628c-4878-8e28-dcf0f2bf57e9
# ╠═c5f9dcf6-bcb2-4d85-825d-fc7bdb11ec8e
# ╠═6a7a7917-15e5-49b6-b0b7-1bd3abe6d771
# ╟─b4cc301e-d8f8-4032-85bc-660967d63fc9
# ╠═41432720-11a3-463f-97da-b8561ae0096d
