### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ ff636a57-dea3-400a-abad-ce7ce0b5ce7b
using Pkg

# ╔═╡ f7657fab-e2ad-4283-b1f9-62ce4c1979e9
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 10de956a-de77-4a0c-b7c5-123e05a0ae2f
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ 87e6df93-ac17-4332-9a0b-4c123204fc2f
md" ## Chapter 5.9 - Building statistical models: prior predictive checking."

# ╔═╡ 23092c16-303d-419f-ad96-13ab074f767b
md" ##### Set page layout for notebook."

# ╔═╡ 6d18a74d-2060-4c63-a4f2-84015d61e3ab
notebook_layout()

# ╔═╡ 015cb2e0-827e-44dd-bdf0-5be3c885169b
md"""
Section 5.9 of the book, following `misc/chapter_05/section_05_09`: prior predictive simulations for a logistic regression (Figure 5.5), for the linear model of the Kilpisjärvi temperatures (Figure 5.7), and for logistic regressions with more and more predictors (Figure 5.8, and exercise 5.4). These need no Stan or DynamicHMC model: simulating from the prior and the data model is direct, so this notebook is the same as the CmdStan one apart from the packages it loads.
"""

# ╔═╡ b22e1bbd-f921-4dcb-acc8-be36d209fede
md" ### Prior predictive scatterplots for logistic regression: Figure 5.5."

# ╔═╡ 953b0567-7cff-4bec-bf68-0c99ec2bf315
md"
``\Pr(y_i = 1) = \text{logit}^{-1}(a + b x_i)`` for 32 students with standardized abilities ``x_i``, with three priors for ``a`` and ``b``. Each panel is one simulated dataset, or equivalently one simulated exam item.
"

# ╔═╡ 7d4e3086-c0b8-4aaa-a6e8-6ea546d3292f
x_students = randn(Xoshiro(123), 32);

# ╔═╡ 7234bbc8-2517-4edc-b999-0ff94df23333
function prior_predictive_grid(x, sigma; seed = 1)
	rng = Xoshiro(seed)
	f = Figure(; size = (1100, 330))
	Label(f[0, 1:5], "10 prior predictive simulations with a ~ normal(0, $sigma) and b ~ normal(0, $sigma)")
	for p in 1:10
		a, b = sigma * randn(rng), sigma * randn(rng)
		y = rand(rng, length(x)) .< logistic.(a .+ b .* x)
		row, col = fldmod1(p, 5)
		ax = Axis(f[row, col]; xlabel = row == 2 ? "x" : "", ylabel = col == 1 ? "y" : "", yticks = [0, 1],
			xticklabelsvisible = row == 2)
		ylims!(ax, -0.1, 1.1)
		scatter!(ax, x, 0.5 .+ 0.96 .* (y .- 0.5); color = :blue, markersize = 5)
	end
	f
end;

# ╔═╡ c5c2936a-9420-4505-a3ae-55c096c8388b
md"
normal(0, 0.5) is too strong: proportions near 50% and almost no relation between ``x`` and ``y``.
"

# ╔═╡ fecafed6-a9a6-4163-8285-d92a6e2be3cc
prior_predictive_grid(x_students, 0.5; seed = 1)

# ╔═╡ 4a410163-06f9-4bdd-baad-e385d9415aea
md"
normal(0, 5) is weakly informative: easy and hard items, and items with strong and weak (sometimes negative) discrimination.
"

# ╔═╡ cb893d0a-1635-4905-b385-f394babe78e6
prior_predictive_grid(x_students, 5; seed = 2)

# ╔═╡ 24a943ed-3cdb-453b-a5f1-1c802c84f364
md"
normal(0, 50) is weak on ``(a, b)`` but strong on ``y``: almost every simulated item shows perfect discrimination at some threshold.
"

# ╔═╡ 9307e4e8-3775-47e8-83ab-8367c8f07d2c
prior_predictive_grid(x_students, 50; seed = 3)

# ╔═╡ 46cfca30-3a88-46f1-b956-1fdd4f14db4c
md"
A numerical summary over many simulations: the proportion of simulated items whose data are completely separated (all ``y = 1`` above some threshold of ``x`` and all ``y = 0`` below it, or the reverse):
"

# ╔═╡ 57f1258d-1985-4dfc-979d-52229f915d1d
function separated(x, y)
	o = sortperm(x)
	ys = y[o]
	issorted(ys) || issorted(ys; rev = true)
end;

# ╔═╡ 99e74de6-6e61-4437-9296-668575d32cea
let
	rng = Xoshiro(4)
	map((0.5, 5, 50)) do sigma
		sep = map(1:4000) do _
			a, b = sigma * randn(rng), sigma * randn(rng)
			separated(x_students, rand(rng, 32) .< logistic.(a .+ b .* x_students))
		end
		(prior_sd = sigma, share_separated = mean(sep))
	end |> DataFrame
end

# ╔═╡ 400736e9-b61a-4732-8b20-2fcdffe0835b
md" ### Prior predictive simulations for simple linear regression: Figure 5.7."

# ╔═╡ 533b6060-398d-4fe5-a2f8-7eec281f18c1
kilpis = CSV.read(bw_datadir("kilpisjarvi", "kilpisjarvi-summer-temp.csv"), DataFrame; delim = ';');

# ╔═╡ 7843fa67-f6bc-4324-8dd6-628ead8bd67d
md"
Lines ``a + b x`` with the year centered (``x = 0`` in the middle of the data). Left: ``a, b \sim \text{normal}(0, 100)``. Right, as in the book's code: ``a \sim \text{normal}(10, 10)`` and ``b \sim \text{normal}(0, 0.1/3)``, so that the average summer temperature is unlikely to change by more than a degree in 10 years; the data are added on the right.
"

# ╔═╡ 8f0802b1-64b8-44de-bea0-ecd61c5454bc
let
	rng = Xoshiro(5)
	xm = mean(kilpis.year)
	xs = [-31.0, 31.0]
	f = Figure(; size = (1100, 380))
	ax1 = Axis(f[1, 1]; title = "(a) a, b ~ normal(0, 100)", xlabel = "Year")
	for _ in 1:100
		a, b = 100 * randn(rng), 100 * randn(rng)
		lines!(ax1, xs .+ xm, a .+ b .* xs; color = (:black, 0.3), linewidth = 0.6)
	end
	ylims!(ax1, -10_000, 10_000)
	ax2 = Axis(f[1, 2]; title = "(b) a ~ normal(10, 10), b ~ normal(0, 0.1/3)", xlabel = "Year", ylabel = "Summer temperature (°C)")
	for _ in 1:100
		a, b = 10 + 10 * randn(rng), 0.1 / 3 * randn(rng)
		lines!(ax2, xs .+ xm, a .+ b .* xs; color = (:black, 0.3), linewidth = 0.6)
	end
	scatter!(ax2, kilpis.year, kilpis[:, "temp.summer"]; color = :red, markersize = 5)
	ylims!(ax2, -20, 40)
	f
end

# ╔═╡ a8aec1d3-4250-46d0-9a38-c8ac13efbbfe
md" ### Implications of the prior as the dimension increases: Figure 5.8."

# ╔═╡ 763dacfa-9e89-4f26-97c5-f24ee487ffd6
md"
A logistic regression with ``k`` binary predictors (each 0 or 1 with probability 0.5) and independent normal(0, 1) priors on the intercept and the ``k`` coefficients. The prior predictive probability for a random case piles up near 0 and 1 as ``k`` grows.
"

# ╔═╡ bada1ee7-dd63-4f5f-8dca-6560f81d8670
prior_draws(k, S; sd = 1.0, rng = Xoshiro(k)) =
	[logistic(sd * randn(rng) + sum(sd * randn(rng) * rand(rng, Bool) for _ in 1:k)) for _ in 1:S];

# ╔═╡ 99d91633-621e-44bd-a288-5fb2cdeb7930
function prior_probability_plot(sds; title = "")
	f = Figure(; size = (1100, 300))
	Label(f[0, 1:3], title)
	for (i, k) in enumerate((2, 4, 15))
		ax = Axis(f[1, i]; title = "$k predictors", xlabel = "Prior predictive probability")
		hideydecorations!(ax)
		hist!(ax, prior_draws(k, 100_000; sd = sds[i]); bins = 100, color = :grey60)
	end
	f
end;

# ╔═╡ 035069ca-e561-4e23-8d20-4444f6860652
prior_probability_plot((1.0, 1.0, 1.0); title = "normal(0, 1) priors")

# ╔═╡ 215bec03-677f-42aa-baa8-4a7a62ca8d7b
md"
#### Exercise 5.4: tuning the prior scale.

The linear predictor has variance ``s^2 (1 + k/2)`` for prior scale ``s``, since ``E(x^2) = 1/2`` for each binary predictor. The inverse logit of a logistic(0, 1) variable is uniform; a normal approximation with the same standard deviation, ``\pi/\sqrt{3} \approx 1.8``, is close to that. So the scale ``s = 1.8 / \sqrt{1 + k/2}`` gives a nearly uniform prior predictive distribution for each ``k``:
"

# ╔═╡ dae9b1cd-a8a4-47eb-8c96-bfc25185d774
tuned_sds = [1.8 / sqrt(1 + k / 2) for k in (2, 4, 15)]

# ╔═╡ cc17ef38-3d86-4b20-a56b-28c9a4562ce8
prior_probability_plot(tuned_sds; title = "normal(0, s) priors with s = 1.8 / sqrt(1 + k/2)")

# ╔═╡ Cell order:
# ╠═ff636a57-dea3-400a-abad-ce7ce0b5ce7b
# ╠═f7657fab-e2ad-4283-b1f9-62ce4c1979e9
# ╠═10de956a-de77-4a0c-b7c5-123e05a0ae2f
# ╟─87e6df93-ac17-4332-9a0b-4c123204fc2f
# ╟─23092c16-303d-419f-ad96-13ab074f767b
# ╠═6d18a74d-2060-4c63-a4f2-84015d61e3ab
# ╟─015cb2e0-827e-44dd-bdf0-5be3c885169b
# ╟─b22e1bbd-f921-4dcb-acc8-be36d209fede
# ╟─953b0567-7cff-4bec-bf68-0c99ec2bf315
# ╠═7d4e3086-c0b8-4aaa-a6e8-6ea546d3292f
# ╠═7234bbc8-2517-4edc-b999-0ff94df23333
# ╟─c5c2936a-9420-4505-a3ae-55c096c8388b
# ╠═fecafed6-a9a6-4163-8285-d92a6e2be3cc
# ╟─4a410163-06f9-4bdd-baad-e385d9415aea
# ╠═cb893d0a-1635-4905-b385-f394babe78e6
# ╟─24a943ed-3cdb-453b-a5f1-1c802c84f364
# ╠═9307e4e8-3775-47e8-83ab-8367c8f07d2c
# ╟─46cfca30-3a88-46f1-b956-1fdd4f14db4c
# ╠═57f1258d-1985-4dfc-979d-52229f915d1d
# ╠═99e74de6-6e61-4437-9296-668575d32cea
# ╟─400736e9-b61a-4732-8b20-2fcdffe0835b
# ╠═533b6060-398d-4fe5-a2f8-7eec281f18c1
# ╟─7843fa67-f6bc-4324-8dd6-628ead8bd67d
# ╠═8f0802b1-64b8-44de-bea0-ecd61c5454bc
# ╟─a8aec1d3-4250-46d0-9a38-c8ac13efbbfe
# ╟─763dacfa-9e89-4f26-97c5-f24ee487ffd6
# ╠═bada1ee7-dd63-4f5f-8dca-6560f81d8670
# ╠═99d91633-621e-44bd-a288-5fb2cdeb7930
# ╠═035069ca-e561-4e23-8d20-4444f6860652
# ╟─215bec03-677f-42aa-baa8-4a7a62ca8d7b
# ╠═dae9b1cd-a8a4-47eb-8c96-bfc25185d774
# ╠═cc17ef38-3d86-4b20-a56b-28c9a4562ce8
