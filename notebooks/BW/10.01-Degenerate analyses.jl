### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 82772aff-ea49-4fcd-bea9-f0fd4df4702a
using Pkg

# ╔═╡ 76fa5569-fccd-48cd-8d66-b203900da883
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 6da4b138-13bd-4172-be4d-56c68620001e
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ d836dd73-a7e2-4267-9e50-aefe54b86417
md" ## Chapter 10.1 - Statistical inference and scientific inference: degenerate analyses."

# ╔═╡ ad2430a8-fa8c-4716-b569-9499f0ff349f
md" ##### Set page layout for notebook."

# ╔═╡ dfa3bf78-2d2a-4852-93ad-8961731177dc
notebook_layout()

# ╔═╡ 521dc637-4669-460a-a9e9-f6228d721bae
md"""
Section 10.1 of the book describes scientifically degenerate analyses: statistically valid procedures that do not answer the scientific question. The section has no code; this notebook illustrates two of its examples with simulations: stratifying a randomized experiment on a post-treatment variable (such as an attention check), and reporting the coefficients of control variables as causal effects (the \"Table 2 fallacy\" of Westreich and Greenland 2013).

The notebook has no Stan models; it is the CmdStan notebook run with the DynamicHMC support package.
"""

# ╔═╡ 011e2674-b1db-4950-a63c-9d3dbfcb5b91
md" ### Conditioning on a post-treatment variable."

# ╔═╡ 9e325745-4c53-4437-9402-878d20b598a7
md"
A randomized experiment: treatment ``z`` raises the outcome by 1. Each participant has a motivation ``u`` that raises the outcome and the chance of passing an attention check. The treatment also makes passing the check easier, so the check is a post-treatment variable. Three estimates of the treatment effect: the difference in means for everyone, the difference among those who pass the check, and a regression that adjusts for passing.
"

# ╔═╡ 5653bcb9-d27a-465b-9f2d-bf5d94dbfb41
function attention_experiment(rng; n = 1000)
	z = rand(rng, n) .< 0.5
	u = randn(rng, n)
	passed = (u .+ 1.0 .* z .+ randn(rng, n)) .> 0.5
	y = 1.0 .* z .+ 2 .* u .+ randn(rng, n)
	X = hcat(ones(n), z, passed)
	(all = mean(y[z]) - mean(y[.!z]),
	 passed_only = mean(y[z .& passed]) - mean(y[.!z .& passed]),
	 adjusted = (X \ y)[2])
end;

# ╔═╡ a5a9e8d3-9c91-4874-b05e-11d423cc6227
attention = DataFrame([attention_experiment(Xoshiro(s)) for s in 1:1000]);

# ╔═╡ 1db0b977-603f-4656-b355-5f15338394ef
DataFrame(estimate = ["difference in means, everyone", "difference among those who passed", "regression adjusting for passing"],
	mean = [mean(attention.all), mean(attention.passed_only), mean(attention.adjusted)],
	sd = [std(attention.all), std(attention.passed_only), std(attention.adjusted)])

# ╔═╡ a5ece16d-9f7b-4203-bb1e-aaf2cd2863f5
let
	f = Figure(; size = (800, 330))
	ax = Axis(f[1, 1]; xlabel = "Estimated treatment effect (true effect 1) over 1000 simulated experiments")
	for (col, label, color) in [(:all, "everyone", :black), (:passed_only, "passed check only", :red), (:adjusted, "adjusted for passing", :blue)]
		density!(ax, attention[:, col]; color = (color, 0.25), strokecolor = color, strokewidth = 1, label = label)
	end
	vlines!(ax, [1]; color = :grey, linestyle = :dash)
	axislegend(ax; position = :lt); hideydecorations!(ax)
	f
end

# ╔═╡ 708d5573-ac24-4624-83e5-181cbc8fc8db
md"
The treated people who pass the check include some who passed only because of the treatment, and they are less motivated on average than the control people who pass. Stratifying on the check compares unlike groups, and the estimate of the effect is biased downward. Nothing is wrong with any regression here; the estimator just does not match the estimand.
"

# ╔═╡ 161862a2-4c04-41f4-bbc8-d791ce182f65
md" ### Control variables are not causal effects."

# ╔═╡ 65428ffb-d4eb-4220-bdfe-a302b72d1c59
md"
A confounder ``c`` affects both the treatment ``x`` and the outcome ``y``: ``x = 0.8 c + \text{error}``, ``y = 1.0 x + 0.5 c + \text{error}``. Adjusting for ``c`` is needed to estimate the effect of ``x``, and the regression does that. But the coefficient of ``c`` in the same regression is only its direct effect, 0.5; the total effect of ``c``, including the path through ``x``, is ``0.5 + 0.8 \times 1.0 = 1.3``:
"

# ╔═╡ 244b1f65-0697-47cf-9d51-5aec62213247
let
	rng = Xoshiro(2)
	n = 10_000
	c = randn(rng, n)
	x = 0.8 .* c .+ randn(rng, n)
	y = 1.0 .* x .+ 0.5 .* c .+ randn(rng, n)
	both = hcat(ones(n), x, c) \ y
	c_only = hcat(ones(n), c) \ y
	(coefficient_of_x = both[2], coefficient_of_c_adjusted_for_x = both[3], total_effect_of_c = c_only[2])
end

# ╔═╡ f38cccbf-9b4f-4472-99e4-75226e4a7e84
md"
Reporting both coefficients of the adjusted regression as causal effects, as is often done in a paper's \"Table 2\", would understate the effect of ``c`` by more than half. Which coefficients can be interpreted causally depends on the assumed causal structure, not on the regression.
"

# ╔═╡ Cell order:
# ╠═82772aff-ea49-4fcd-bea9-f0fd4df4702a
# ╠═76fa5569-fccd-48cd-8d66-b203900da883
# ╠═6da4b138-13bd-4172-be4d-56c68620001e
# ╟─d836dd73-a7e2-4267-9e50-aefe54b86417
# ╟─ad2430a8-fa8c-4716-b569-9499f0ff349f
# ╠═dfa3bf78-2d2a-4852-93ad-8961731177dc
# ╟─521dc637-4669-460a-a9e9-f6228d721bae
# ╟─011e2674-b1db-4950-a63c-9d3dbfcb5b91
# ╟─9e325745-4c53-4437-9402-878d20b598a7
# ╠═5653bcb9-d27a-465b-9f2d-bf5d94dbfb41
# ╠═a5a9e8d3-9c91-4874-b05e-11d423cc6227
# ╠═1db0b977-603f-4656-b355-5f15338394ef
# ╠═a5ece16d-9f7b-4203-bb1e-aaf2cd2863f5
# ╟─708d5573-ac24-4624-83e5-181cbc8fc8db
# ╟─161862a2-4c04-41f4-bbc8-d791ce182f65
# ╟─65428ffb-d4eb-4220-bdfe-a302b72d1c59
# ╠═244b1f65-0697-47cf-9d51-5aec62213247
# ╟─f38cccbf-9b4f-4472-99e4-75226e4a7e84
