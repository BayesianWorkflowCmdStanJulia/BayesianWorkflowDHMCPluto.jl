### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 43603e13-120e-462b-9016-b47aa961bc20
using Pkg

# ╔═╡ 8eb5c972-6d71-4c73-beb4-f54462f87fc0
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ ff1db2b5-0041-4931-9360-a88c7c29f86f
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 20e3abbd-6747-4e5d-a156-7fd54dfb3589
md" ## Chapter 14.2 - Simulation-based calibration checking: visual and numerical diagnostics."

# ╔═╡ 08f660ea-99bf-420c-9323-8ecbea4b8ad5
md" ##### Set page layout for notebook."

# ╔═╡ f95e385c-4f6b-4392-8fd5-5fea772dd3e8
notebook_layout()

# ╔═╡ 1702fd1f-3aab-49e3-82de-96e2f30eb4af
md"""
Figures 14.3 and 14.4 and the ``\gamma`` statistic of eq. (14.1). The book's code uses `SBC_example_results(\"visualizations\")` of the R package SBC; here the six scenarios are simulated directly. The notebook has no Stan models (no fits at all), so it is the CmdStan notebook with the DynamicHMC support package. The true value is drawn from ``\text{normal}(0, 1)``, and the 99 \"posterior\" draws come from a distribution that is right (exact match) or wrong in a specific way.
"""

# ╔═╡ 5c591941-01ce-400a-a74e-4b44ac40fb1b
begin
	M, S = 99, 1000
	scenarios = [
		"Exact match" => (rng, θ) -> randn(rng, M),
		"Model overestimating" => (rng, θ) -> 0.5 .+ randn(rng, M),
		"Model too certain" => (rng, θ) -> 0.7 .* randn(rng, M),
		"Model too uncertain" => (rng, θ) -> 1.5 .* randn(rng, M),
		"Model underestimating" => (rng, θ) -> -0.5 .+ randn(rng, M),
		"Some extra-low estimates" => (rng, θ) -> rand(rng) < 0.1 ? -3 .+ randn(rng, M) : randn(rng, M)]
	rng = Xoshiro(142)
	ranks_sc = DataFrame([(variable = name, rank = sbc_rank(θ, g(rng, θ); rng)) for (name, g) in scenarios for θ in randn(rng, S)])
end;

# ╔═╡ 448bf015-a5af-40b8-9cc6-8a5c70c91370
md" #### Figure 14.3: rank histograms."

# ╔═╡ 56be05ec-e5b2-4021-9057-727cb1258884
sbc_plot(ranks_sc; M, kind = :hist, bins = 25)

# ╔═╡ 666e36e2-b85e-47cb-9574-920e8abeac42
md" #### Figure 14.4: ECDF differences with 95% simultaneous bands."

# ╔═╡ 43be1414-14cf-4fc2-90d4-9d5d2e0feefc
sbc_plot(ranks_sc; M)

# ╔═╡ e5435629-3f94-4265-bfa5-f9faad9ffc40
md"
Overestimating means the true values tend to be below the posterior draws (low ranks, ECDF difference above zero); too certain means true values fall in the tails (both ends of the histogram, an S-shaped ECDF difference); too uncertain means they cluster in the middle.
"

# ╔═╡ b86ca970-4fcb-44fc-bf44-fd4e15354f60
md" ### The ``\gamma`` statistic."

# ╔═╡ 5037248c-034c-4a6f-a024-f90eb4bfcb7b
md"
``\gamma`` is twice the smallest binomial tail probability of the ECDF of the ranks over the points ``z_i = i/(M+1)`` (eq. 14.1). The ECDF plot leaves its ``1 - \alpha`` band if and only if ``\gamma`` is below the ``\alpha`` quantile of ``\gamma`` under uniform ranks; ordering by ``\gamma`` puts the worst variables first:
"

# ╔═╡ f04b1b61-21e7-43fc-b1f1-a4012fa2c6fa
let
	thr = sbc_gamma_threshold(S, M)
	g = sort(DataFrame([(scenario = name, gamma = sbc_gamma(ranks_sc.rank[ranks_sc.variable .== name], M)) for (name, _) in scenarios]), :gamma)
	g.fails = g.gamma .< thr
	(threshold_95 = thr, table = g)
end

# ╔═╡ d1aa6ce7-0e8b-4d6a-91f4-84ce8b1e860a
md"
With fewer simulations the same miscalibrations are harder to detect. ``\gamma`` for the \"model overestimating\" scenario with ``S = 50, 100, 200, 1000``, each repeated 200 times; the fraction of repetitions that fail at the 5% level is the power of the check:
"

# ╔═╡ b7d139a2-cbc1-4df2-a9f6-a34dda27b5b8
let
	rng = Xoshiro(143)
	g = scenarios[2].second
	DataFrame(map([50, 100, 200, 1000]) do S
		thr = sbc_gamma_threshold(S, M; nsim = 1000)
		power = mean(1:200) do _
			sbc_gamma([sbc_rank(θ, g(rng, θ); rng) for θ in randn(rng, S)], M) < thr
		end
		(simulations = S, threshold_95 = thr, power = power)
	end)
end

# ╔═╡ Cell order:
# ╠═43603e13-120e-462b-9016-b47aa961bc20
# ╠═8eb5c972-6d71-4c73-beb4-f54462f87fc0
# ╠═ff1db2b5-0041-4931-9360-a88c7c29f86f
# ╟─20e3abbd-6747-4e5d-a156-7fd54dfb3589
# ╟─08f660ea-99bf-420c-9323-8ecbea4b8ad5
# ╠═f95e385c-4f6b-4392-8fd5-5fea772dd3e8
# ╟─1702fd1f-3aab-49e3-82de-96e2f30eb4af
# ╠═5c591941-01ce-400a-a74e-4b44ac40fb1b
# ╟─448bf015-a5af-40b8-9cc6-8a5c70c91370
# ╠═56be05ec-e5b2-4021-9057-727cb1258884
# ╟─666e36e2-b85e-47cb-9574-920e8abeac42
# ╠═43be1414-14cf-4fc2-90d4-9d5d2e0feefc
# ╟─e5435629-3f94-4265-bfa5-f9faad9ffc40
# ╟─b86ca970-4fcb-44fc-bf44-fd4e15354f60
# ╟─5037248c-034c-4a6f-a024-f90eb4bfcb7b
# ╠═f04b1b61-21e7-43fc-b1f1-a4012fa2c6fa
# ╟─d1aa6ce7-0e8b-4d6a-91f4-84ce8b1e860a
# ╠═b7d139a2-cbc1-4df2-a9f6-a34dda27b5b8
