### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 6f727733-6c2d-4de7-bbf0-3dbeb753876b
using Pkg

# ╔═╡ 2962d20b-023a-40c4-a23b-eaf9fc070492
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 8e6c3a09-dd11-4576-a44d-601ab6b0f4da
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ 4c0981bf-e32e-4419-b7a0-d956de9043f8
md" ## Chapter 11.1 - Fitting statistical models: the typical set."

# ╔═╡ b989ba00-64bf-42b2-877b-40b1e5299d51
md" ##### Set page layout for notebook."

# ╔═╡ 4c613176-791f-4637-9516-507e00e50d13
notebook_layout()

# ╔═╡ 442777e0-ee2b-4e49-894c-fbd0b7b24832
md"""
Section 11.1 of the book, following `misc/chapter_11/section_11_01/typical_set.R`: the distribution of the log density of a 100-dimensional unit normal, its 99% typical set (Figure 11.1), and how the typical set changes under a nonlinear transformation.

This section has no Stan model; the notebook is the same as the CmdStan version.
"""

# ╔═╡ 586f7512-a607-40d2-a878-f4661a6fce1b
begin
	rng = Xoshiro(123)
	d = 100
	n_sims = 10_000
	theta = randn(rng, n_sims, d)
	lp = [-0.5 * (d * log(2π) + sum(abs2, view(theta, i, :))) for i in 1:n_sims]
	H = -mean(lp)
	(entropy_simulated = H, entropy_exact = 0.5d * (log(2π) + 1), lp_at_mode = -0.5d * log(2π))
end

# ╔═╡ 10639a59-0c9e-48ed-94fa-feb6cbed45d4
md"
The entropy is 141.9 (book: 141.9) and the log density at the mode is -91.9: the mode is far from typical. The 99% typical set, from the simulations and directly from the ``\chi^2_d`` distribution of ``\sum \theta_i^2`` (book: (-162.0, -125.6)):
"

# ╔═╡ 59f995d9-ad68-45ed-80c5-af69d8cb2637
begin
	lp_typ = quantile(lp, [0.005, 0.995])
	lp_exact = -0.5 .* (d * log(2π) .+ quantile.(Chisq(d), [0.995, 0.005]))
	typical = lp_typ[1] .< lp .< lp_typ[2]
	(simulated = lp_typ, exact = lp_exact, share_typical = mean(typical))
end

# ╔═╡ 149a7b4e-e1e7-4210-a3bd-c6d06d1d6178
md"
The distance of the typical draws from the mode: an annulus around ``\sqrt{d} = 10``.
"

# ╔═╡ 7dafa99d-b381-4b56-b4b1-637658d16b2d
let
	r = sqrt.(vec(sum(abs2, theta[typical, :]; dims = 2)))
	(min = minimum(r), median = median(r), max = maximum(r))
end

# ╔═╡ 570b5c1b-0dfc-4180-98e9-6268d2ebe1d2
md" #### Figure 11.1: the 99% typical set of a 100-dimensional normal, as a central interval of the log density."

# ╔═╡ 344222e8-d5b7-4235-89de-a82df11a2225
let
	lp_of(p) = -0.5 * (d * log(2π) + quantile(Chisq(d), p))
	dens(x) = pdf(Chisq(d), -2x - d * log(2π)) * 2
	xs = range(-185, -91.9; length = 600)
	f = Figure(; size = (800, 350))
	ax = Axis(f[1, 1]; xlabel = "log p(θ|y)", xticks = round.([-180, lp_exact[1], -H, lp_exact[2], -91.9]; digits = 1))
	lines!(ax, xs, dens.(xs); color = :black)
	xt = range(lp_exact...; length = 400)
	band!(ax, xt, zero.(xt), dens.(xt); color = (:grey, 0.5))
	text!(ax, -146, 0.3 * dens(-141); text = "99%\ntypical set")
	hideydecorations!(ax); hidespines!(ax, :t, :r, :l)
	ylims!(ax, 0, nothing)
	f
end

# ╔═╡ 9e9aac9c-5a72-40c3-93e8-ddfa6661c1b9
md"
#### The typical set is not invariant to nonlinear transformations

With ``\phi = \exp(\theta)`` elementwise, the log density of ``\phi`` is ``lp_\phi = lp - \log|\det J| = lp - \sum \theta_i``. The typical sets of ``\theta`` and of ``\phi`` are inverse images of different functions, so they select different draws:
"

# ╔═╡ 4ec63903-c0a1-4f85-9a52-8424f4d93aa6
let
	lp_phi = lp .- vec(sum(theta; dims = 2))
	q = quantile(lp_phi, [0.005, 0.995])
	typical_phi = q[1] .< lp_phi .< q[2]
	(cor_lp_lp_phi = cor(lp, lp_phi), in_both = mean(typical .& typical_phi),
	 in_theta_only = mean(typical .& .!typical_phi), in_phi_only = mean(.!typical .& typical_phi))
end

# ╔═╡ 972d2299-4414-4927-ac1c-48aaf1968972
md"
Each set holds 99% of the draws, but almost 1% of the draws are in the typical set of ``\theta`` and not in that of ``\phi`` (and as many the other way around). Changing the parameterization changes the geometry, and so the typical set.
"

# ╔═╡ Cell order:
# ╠═6f727733-6c2d-4de7-bbf0-3dbeb753876b
# ╠═2962d20b-023a-40c4-a23b-eaf9fc070492
# ╠═8e6c3a09-dd11-4576-a44d-601ab6b0f4da
# ╟─4c0981bf-e32e-4419-b7a0-d956de9043f8
# ╟─b989ba00-64bf-42b2-877b-40b1e5299d51
# ╠═4c613176-791f-4637-9516-507e00e50d13
# ╟─442777e0-ee2b-4e49-894c-fbd0b7b24832
# ╠═586f7512-a607-40d2-a878-f4661a6fce1b
# ╟─10639a59-0c9e-48ed-94fa-feb6cbed45d4
# ╠═59f995d9-ad68-45ed-80c5-af69d8cb2637
# ╟─149a7b4e-e1e7-4210-a3bd-c6d06d1d6178
# ╠═7dafa99d-b381-4b56-b4b1-637658d16b2d
# ╟─570b5c1b-0dfc-4180-98e9-6268d2ebe1d2
# ╠═344222e8-d5b7-4235-89de-a82df11a2225
# ╟─9e9aac9c-5a72-40c3-93e8-ddfa6661c1b9
# ╠═4ec63903-c0a1-4f85-9a52-8424f4d93aa6
# ╟─972d2299-4414-4927-ac1c-48aaf1968972
