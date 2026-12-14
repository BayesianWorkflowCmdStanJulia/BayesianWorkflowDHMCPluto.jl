### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 2907c270-c431-43ba-843d-bf7b98eb2931
using Pkg

# ╔═╡ 33067246-dddd-404f-ba2a-9f666ae015f3
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ dfa4179a-46d3-431a-a3fc-5ad673288e25
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ a9dfee6c-4163-46da-ba93-22d2cdaab389
md" ## Chapter 10.6 - Statistical inference and scientific inference: exercises."

# ╔═╡ 652307f2-c443-4b0b-90cb-d7a81c882fa8
md" ##### Set page layout for notebook."

# ╔═╡ 8081c5eb-1294-44b1-9d9c-ab9ca98a9d78
notebook_layout()

# ╔═╡ 1b3aa631-544e-42c8-a6b4-9e695a349ee0
md"""
Worked versions of exercises 10.1 (posterior for the signal-to-noise ratio with the prior from the Open Science Collaboration corpus), 10.2 (the statistical significance filter run to steady state) and 10.3 (the hot hand simulation for different numbers of shots). These are not in the book's code.

The notebook has no Stan models; it is the CmdStan notebook run with the DynamicHMC support package.
"""

# ╔═╡ fbef5a99-aca3-4407-ad82-a2c218bde2a9
md" ### Exercise 10.1: the signal-to-noise ratio."

# ╔═╡ 729e359b-3e3d-41be-ad95-dd5bf9d63638
md"
(a) With ``z = \hat{\theta}/s \sim \text{normal}(\text{SNR}, 1)``, the flat prior gives ``\text{SNR} | z \sim \text{normal}(z, 1)``. The OSC prior of Section 5.6 is ``0.57 \, \text{normal}(0, 1.2) + 0.43 \, \text{normal}(0, 4.1)``; each component updates as a normal-normal model and the weights by the marginal density of ``z``:
"

# ╔═╡ b73b0043-349e-4a2c-9d73-f3da7eb7cf5e
function snr_posterior(z; w = [0.57, 0.43], τ = [1.2, 4.1])
	q = w .* pdf.(Normal.(0, sqrt.(τ .^ 2 .+ 1)), z); q ./= sum(q)
	MixtureModel(Normal.(z .* τ .^ 2 ./ (τ .^ 2 .+ 1), sqrt.(τ .^ 2 ./ (τ .^ 2 .+ 1))), q)
end;

# ╔═╡ aa5ff578-5ce6-4e21-b6f0-190c4fc12b31
DataFrame(map([0.0, 0.5, 1.0, 2.0]) do z
	p = snr_posterior(z)
	(theta_hat_over_s = z, flat_mean = z, flat_sd = 1.0, osc_mean = mean(p), osc_sd = std(p),
	 shrinkage = z == 0 ? missing : 1 - mean(p) / z)
end)

# ╔═╡ 5edec82c-69c9-4488-9949-41fa0fd1b3a0
md"
The OSC prior pulls small estimates strongly toward zero: an estimate two standard errors from zero is shrunk by about a third.

(b) A prior on ``\theta / s`` implies a prior on ``\theta`` that scales with the standard error of the new study: a larger study, with smaller ``s``, implies smaller plausible effects. That is not generative, since the effect should not depend on how precisely it is measured. It still makes sense as a description of a corpus of studies, where designs were chosen with the expected effect sizes in mind, so that ``s`` carries information about ``\theta``. A fully generative version would model the effect ``\theta`` and the study design (the choice of ``s`` given anticipated effects) jointly, so that the dependence arises from the model of how studies are planned.
"

# ╔═╡ d7f8b939-9abc-4e20-b6a1-2020fd1f250b
md" ### Exercise 10.2: the significance filter, run to steady state."

# ╔═╡ 5127c53c-ebac-43b0-b683-1ab59bd7d227
md"
True effects ``\theta \sim \text{normal}(0, 1)``. Each generation of researchers plans for 80% power given the effect size they anticipate, ``E``: standard error ``s = E/2.8``. Estimates are ``\text{normal}(\theta, s)``, only those beyond ``k`` standard errors are reported, and the mean absolute reported estimate becomes the next generation's ``E``. Starting from ``E = 0.5``:
"

# ╔═╡ 3614df9c-b18b-4c62-bf4c-d3bbf52ce73b
function significance_filter(k; E0 = 0.5, generations = 30, n = 20_000, rng = Xoshiro(102))
	E = E0
	map(1:generations) do g
		s = E / 2.8
		θ = randn(rng, n)
		est = θ .+ s .* randn(rng, n)
		rep = abs.(est) .> k * s
		res = (generation = g, anticipated = E, se = s, reported = mean(rep),
			exaggeration = mean(abs.(est[rep])) / mean(abs.(θ[rep])), type_S = mean(sign.(est[rep]) .!= sign.(θ[rep])))
		E = mean(abs.(est[rep]))
		res
	end |> DataFrame
end;

# ╔═╡ 333fee04-c69b-4249-a82d-ca77494ffbe0
filters = Dict(k => significance_filter(k) for k in (0.0, 1.0, 1.96, 3.0));

# ╔═╡ c7d4a052-871f-4869-80a4-7e343eb65a71
let
	f = Figure(; size = (1000, 380))
	ax1 = Axis(f[1, 1]; xlabel = "Generation", ylabel = "Anticipated effect size E", yscale = log10)
	ax2 = Axis(f[1, 2]; xlabel = "Generation", ylabel = "Exaggeration of reported estimates")
	for k in (0.0, 1.0, 1.96, 3.0)
		d = filters[k]
		lines!(ax1, d.generation, d.anticipated; label = k == 0 ? "all reported" : "threshold $k se")
		lines!(ax2, d.generation, d.exaggeration)
	end
	axislegend(ax1; position = :rb)
	f
end

# ╔═╡ 01d7ef19-60b4-4028-8465-2e3b4738103f
DataFrame([(threshold = k, steady_E = filters[k].anticipated[end], steady_se = filters[k].se[end],
	share_reported = filters[k].reported[end], exaggeration = filters[k].exaggeration[end], type_S = filters[k].type_S[end])
	for k in (0.0, 1.0, 1.96, 3.0)])

# ╔═╡ f8bfcfed-bd89-4591-8619-49cd1efc5719
md"
With all results reported, the anticipated effect settles near the true average absolute effect (``\sqrt{2/\pi} \approx 0.8``). With a threshold of 1 or 1.96 standard errors it settles at a larger value (about 1.1 and 2.0), so studies are planned with larger standard errors than needed, only a quarter of the results pass the 1.96 filter, and the reported estimates stay exaggerated by about 50%: the filter sustains itself. With a threshold of 3 standard errors, stricter than the 2.8 that the 80%-power design assumes, there is no steady state: every generation reports larger estimates than it expected, the anticipated effect grows without bound and the reported estimates become pure noise, with about half of them of the wrong sign.
"

# ╔═╡ 780429bc-3c85-4c3c-b3e0-1bbf6bd7a324
md" ### Exercise 10.3: the hot hand for different numbers of shots."

# ╔═╡ ccd0f2ed-54e8-4584-9824-cefaf5af0f50
# Average success rate after k straight hits and after k straight misses, over the players
# who have at least one of each; p is a probability or a vector of probabilities, one per shot.
function expt(rng; n_players = 26, n_shots = 100, p = 0.5, k = 3)
	after_hits, after_misses = Float64[], Float64[]
	for _ in 1:n_players
		shots = rand(rng, n_shots) .< p
		before = [sum(view(shots, t - k:t - 1)) for t in k + 1:n_shots]
		after = shots[k + 1:n_shots]
		h, m = after[before .== k], after[before .== 0]
		if !isempty(h) && !isempty(m)
			push!(after_hits, mean(h)); push!(after_misses, mean(m))
		end
	end
	(mean(after_hits), mean(after_misses))
end;

# ╔═╡ 496bac89-a838-436a-ad23-75e15c30ffd5
begin
	n_shots_grid = [20, 30, 50, 100, 200, 500]
	hot_curve(n) = 0.5 .+ 0.115 .* sin.((1:n) .* 2π ./ n)
	hh = DataFrame(reduce(vcat, map(Iterators.product([:coin, :hot], n_shots_grid, 1:3)) do (model, n, k)
		rng = Xoshiro(1000n + 10k + (model == :hot))
		r = [expt(rng; n_shots = n, k, p = model == :coin ? 0.5 : hot_curve(n)) for _ in 1:400]
		r = filter(x -> !isnan(x[1]) && !isnan(x[2]), r)
		d = first.(r) .- last.(r)
		[(model = model, n_shots = n, k = k, after_hits = mean(first.(r)), after_misses = mean(last.(r)),
		  difference = mean(d), se = std(d))]
	end))
end;

# ╔═╡ ce2ef969-b2fa-461a-8a3a-f9d6725c7a53
let
	f = Figure(; size = (1000, 700))
	for (i, model) in enumerate([:coin, :hot])
		ax1 = Axis(f[i, 1]; xscale = log10, xlabel = "Number of shots per player", ylabel = "Expected success rate",
			title = model == :coin ? "Coin flips" : "Hot hand, 0.5 ± 0.115")
		ax2 = Axis(f[i, 2]; xscale = log10, xlabel = "Number of shots per player", ylabel = "Hits minus misses (± 1 sd)")
		for (k, color) in zip(1:3, [:blue, :orange, :red])
			d = filter(r -> r.model == model && r.k == k, hh)
			scatterlines!(ax1, d.n_shots, d.after_hits; color, label = "after $k hits")
			scatterlines!(ax1, d.n_shots, d.after_misses; color, linestyle = :dash, label = "after $k misses")
			band!(ax2, d.n_shots, d.difference .- d.se, d.difference .+ d.se; color = (color, 0.15))
			scatterlines!(ax2, d.n_shots, d.difference; color, label = "k = $k")
		end
		hlines!(ax2, [0]; color = :grey)
		i == 1 && axislegend(ax1; position = :rb, nbanks = 2, labelsize = 10)
		i == 1 && axislegend(ax2; position = :rb)
	end
	f
end

# ╔═╡ 98662138-d991-40ba-b25f-7c18db605fae
md"
(a, b) The bias of the naive estimate is largest for short sequences and longer streaks, and shrinks as the number of shots grows; the standard error shrinks too, and with 100 shots it (0.045 for ``k = 3``) is of the same order as the bias (0.076). (c) With the hot hand (one full cycle over the sequence), the true dependence and the bias nearly cancel at about 100 shots, while for long sequences the estimate approaches the true effect. (d) With 100 shots and ``k = 3``, the expected naive estimate as a function of the amplitude of the hot hand:
"

# ╔═╡ b4e2b9c0-2a3d-471f-a61b-6264b3d3c758
let
	amps = 0:0.025:0.25
	d = map(amps) do a
		rng = Xoshiro(round(Int, 1000a))
		r = [expt(rng; p = 0.5 .+ a .* sin.((1:100) .* 2π ./ 100)) for _ in 1:400]
		mean(first.(r) .- last.(r))
	end
	f = Figure(; size = (600, 350))
	ax = Axis(f[1, 1]; xlabel = "Amplitude of the hot hand", ylabel = "Expected naive estimate (k = 3)")
	scatterlines!(ax, collect(amps), d); hlines!(ax, [0]; color = :grey)
	f
end

# ╔═╡ Cell order:
# ╠═2907c270-c431-43ba-843d-bf7b98eb2931
# ╠═33067246-dddd-404f-ba2a-9f666ae015f3
# ╠═dfa4179a-46d3-431a-a3fc-5ad673288e25
# ╟─a9dfee6c-4163-46da-ba93-22d2cdaab389
# ╟─652307f2-c443-4b0b-90cb-d7a81c882fa8
# ╠═8081c5eb-1294-44b1-9d9c-ab9ca98a9d78
# ╟─1b3aa631-544e-42c8-a6b4-9e695a349ee0
# ╟─fbef5a99-aca3-4407-ad82-a2c218bde2a9
# ╟─729e359b-3e3d-41be-ad95-dd5bf9d63638
# ╠═b73b0043-349e-4a2c-9d73-f3da7eb7cf5e
# ╠═aa5ff578-5ce6-4e21-b6f0-190c4fc12b31
# ╟─5edec82c-69c9-4488-9949-41fa0fd1b3a0
# ╟─d7f8b939-9abc-4e20-b6a1-2020fd1f250b
# ╟─5127c53c-ebac-43b0-b683-1ab59bd7d227
# ╠═3614df9c-b18b-4c62-bf4c-d3bbf52ce73b
# ╠═333fee04-c69b-4249-a82d-ca77494ffbe0
# ╠═c7d4a052-871f-4869-80a4-7e343eb65a71
# ╠═01d7ef19-60b4-4028-8465-2e3b4738103f
# ╟─f8bfcfed-bd89-4591-8619-49cd1efc5719
# ╟─780429bc-3c85-4c3c-b3e0-1bbf6bd7a324
# ╠═ccd0f2ed-54e8-4584-9824-cefaf5af0f50
# ╠═496bac89-a838-436a-ad23-75e15c30ffd5
# ╠═ce2ef969-b2fa-461a-8a3a-f9d6725c7a53
# ╟─98662138-d991-40ba-b25f-7c18db605fae
# ╠═b4e2b9c0-2a3d-471f-a61b-6264b3d3c758
