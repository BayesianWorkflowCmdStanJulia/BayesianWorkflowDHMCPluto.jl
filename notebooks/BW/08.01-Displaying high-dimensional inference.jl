### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ c91aa63a-9bd5-418b-b3e0-14168e227a1f
using Pkg

# ╔═╡ c3465dbc-1fab-469e-a626-8706c63b3710
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 7af6c112-25a8-47c7-97b6-37ba63fd3220
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ d88c4346-bc5c-4b77-8461-3d70e4d4b1a4
md" ## Chapter 8.1 - Visualizing and checking fitted models: displaying high-dimensional inference."

# ╔═╡ 9762a959-ee57-4317-af67-de384d29d2d2
md" ##### Set page layout for notebook."

# ╔═╡ a0eee2bf-6b76-47e9-a446-deb97c438718
notebook_layout()

# ╔═╡ e4583366-c525-4392-95d8-821d6a6ee848
md"""
Section 8.1 of the book, following `misc/chapter_08/section_08_01/reverse_engineering.R`: exploring the 40,000 simulations of the Fivethirtyeight forecast of the 2020 U.S. presidential election (Figures 8.3 and 8.4). Figures 8.1 and 8.2 come from a published analysis whose data are not in the book's repository.

This section has no Stan models: the notebook is the CmdStan notebook, run with the DynamicHMC support package.
"""

# ╔═╡ 8ec1d92a-3f75-46fa-84ec-153c71a139dd
md"
Each simulation gives a forecast vote margin, Trump minus Biden in percentage points, for the 50 states, D.C., and the congressional districts of Maine (M1, M2) and Nebraska (N1-N3). Trump's share of the two-party vote is ``(\text{margin}/100 + 1)/2``.
"

# ╔═╡ c809e22b-ca21-40ed-b31f-ac4532b4dc69
begin
	fte = CSV.read(bw_datadir("fivethirtyeight", "fte2020_simulations.csv.gz"), DataFrame)
	states = names(fte)[3:end]
	margin = Matrix{Float64}(fte[:, states])
	trump_share = (margin ./ 100 .+ 1) ./ 2
	trump_wins = margin .> 0
	biden_wins = margin .< 0
	st(s) = findfirst(==(s), states)
	(simulations = size(margin, 1), states_and_districts = length(states))
end

# ╔═╡ f2184862-f8b3-462a-b900-76fa9ce74a59
md"
Biden's probability of winning each state, and the same if Biden loses New Jersey (about 1% of the simulations). The book gets, for example, 0.20 and 0.42 for Alaska.
"

# ╔═╡ df98911f-d7ed-4927-a743-8064d2364bdf
let
	lose_nj = trump_wins[:, st("NJ")]
	DataFrame(state = states, biden_wins = round.(vec(mean(biden_wins; dims = 1)); digits = 2),
		if_biden_loses_NJ = round.(vec(mean(biden_wins[lose_nj, :]; dims = 1)); digits = 2))
end

# ╔═╡ f6b9cf42-da13-4f45-afbf-ba07fb9f6238
md"
Conditional probabilities and correlations for the pairs of states in the book: if Biden lost New Jersey, his chance in Pennsylvania drops only from 0.87 to 0.61; if Trump won Washington, his chance in Mississippi would be 0.31 instead of 0.90.
"

# ╔═╡ 85ed47bb-0b31-4cff-a94f-a3ef744600bd
let
	cp(target, given) = round(mean(target[given]); digits = 2)
	r(a, b) = round(cor(trump_share[:, st(a)], trump_share[:, st(b)]); digits = 2)
	DataFrame(
		comparison = ["Biden wins AK | Biden loses NJ", "Biden wins AK | Biden wins NJ",
			"Biden wins PA | Biden loses NJ", "Biden wins PA | Biden wins NJ",
			"Trump wins MS | Trump wins WA", "Trump wins MS | Biden wins WA"],
		probability = [cp(biden_wins[:, st("AK")], trump_wins[:, st("NJ")]), cp(biden_wins[:, st("AK")], biden_wins[:, st("NJ")]),
			cp(biden_wins[:, st("PA")], trump_wins[:, st("NJ")]), cp(biden_wins[:, st("PA")], biden_wins[:, st("NJ")]),
			cp(trump_wins[:, st("MS")], trump_wins[:, st("WA")]), cp(trump_wins[:, st("MS")], biden_wins[:, st("WA")])],
		pair = ["NJ-AK", "NJ-AK", "NJ-PA", "NJ-PA", "WA-MS", "WA-MS"],
		correlation = [r("NJ", "AK"), r("NJ", "AK"), r("NJ", "PA"), r("NJ", "PA"), r("WA", "MS"), r("WA", "MS")])
end

# ╔═╡ ce79b8b1-714b-49c8-b42b-a94ccecae06a
md" #### Figures 8.3 and 8.4: scatterplots of the simulations for pairs of states; the shaded area is where Trump wins the state on the horizontal axis."

# ╔═╡ 72e46b1b-e1e6-4081-91db-2424985d8432
function state_pair!(ax, sx, sy)
	x, y = trump_share[:, st(sx)], trump_share[:, st(sy)]
	lo, hi = extrema(vcat(x, y))
	poly!(ax, Point2f[(0.5, lo), (hi, lo), (hi, hi), (0.5, hi)]; color = (:pink, 0.7))
	scatter!(ax, x, y; markersize = 1.5, color = :black)
	limits!(ax, lo, hi, lo, hi)
	ax.title = "cor = $(round(cor(x, y); digits = 2))"
end;

# ╔═╡ 5cb5a53e-ba01-41ba-a112-6e8c2b04a344
let
	names_ = Dict("NJ" => "New Jersey", "AK" => "Alaska", "PA" => "Pennsylvania", "WI" => "Wisconsin",
		"WA" => "Washington", "MS" => "Mississippi")
	f = Figure(; size = (1000, 1000))
	for (i, (sx, sy)) in enumerate([("NJ", "AK"), ("NJ", "PA"), ("WI", "PA"), ("WA", "MS")])
		ax = Axis(f[(i - 1) ÷ 2 + 1, (i - 1) % 2 + 1]; aspect = 1,
			xlabel = "Trump vote share in $(names_[sx])", ylabel = "Trump vote share in $(names_[sy])")
		state_pair!(ax, sx, sy)
	end
	f
end

# ╔═╡ 242865b5-0c85-44a0-b7d6-47b4f36dec5d
md"
The correlations among some states, with a mean over all pairs of states:
"

# ╔═╡ cb4bcba5-d2b0-46e1-af03-c6b679f77a7b
let
	some = ["AK", "WA", "WI", "OH", "PA", "NJ", "VA", "GA", "FL", "AL", "MS"]
	R = cor(trump_share[:, st.(some)])
	f = Figure(; size = (600, 520))
	ax = Axis(f[1, 1]; xticks = (1:11, some), yticks = (1:11, some), yreversed = true,
		title = "mean correlation over all pairs: $(round(mean(cor(trump_share)); digits = 2))")
	hm = heatmap!(ax, R; colormap = :RdBu, colorrange = (-1, 1))
	Colorbar(f[1, 2], hm)
	f
end

# ╔═╡ 63fee199-5615-4cec-a122-6ea62d48e2c6
md" ### Why independent wide-tailed errors give odd conditional forecasts."

# ╔═╡ b523644f-be85-40d4-81eb-75ebdd7a2f85
md"
A small simulation of the conjecture in the text: two states share a national swing (sd 2.5 points of vote share) and each has its own error. With normal state errors, a big Trump result in the Democratic-leaning state comes with a national swing, and the swing state goes along. With wide-tailed state errors (a ``t_2``), extreme results are mostly flukes of the state's own error and tell little about the national swing, even though the overall correlation is still positive.
"

# ╔═╡ de7698a5-6c78-4247-b765-85b9693b9d46
let
	rng = Xoshiro(3)
	S = 40_000
	swing = 0.025 .* randn(rng, S)
	f = Figure(; size = (1000, 480))
	res = map(enumerate([("normal state errors", () -> 0.02 .* randn(rng, S)),
			("t₂ state errors", () -> 0.01 .* rand(rng, TDist(2), S))])) do (i, (label, err))
		x = 0.42 .+ swing .+ err()     # a Democratic-leaning state
		y = 0.49 .+ swing .+ err()     # a swing state
		ax = Axis(f[1, i]; title = label, aspect = 1, xlabel = "Trump share, Democratic-leaning state",
			ylabel = "Trump share, swing state")
		poly!(ax, Point2f[(0.5, 0.25), (0.75, 0.25), (0.75, 0.75), (0.5, 0.75)]; color = (:pink, 0.7))
		scatter!(ax, x, y; markersize = 1.5, color = :black)
		limits!(ax, 0.25, 0.75, 0.25, 0.75)
		(errors = label, correlation = cor(x, y), pr_first_state = mean(x .> 0.5),
		 pr_swing_state_given_first = mean(y[x .> 0.5] .> 0.5), pr_swing_state = mean(y .> 0.5))
	end
	display(f)
	DataFrame(res)
end

# ╔═╡ Cell order:
# ╠═c91aa63a-9bd5-418b-b3e0-14168e227a1f
# ╠═c3465dbc-1fab-469e-a626-8706c63b3710
# ╠═7af6c112-25a8-47c7-97b6-37ba63fd3220
# ╟─d88c4346-bc5c-4b77-8461-3d70e4d4b1a4
# ╟─9762a959-ee57-4317-af67-de384d29d2d2
# ╠═a0eee2bf-6b76-47e9-a446-deb97c438718
# ╟─e4583366-c525-4392-95d8-821d6a6ee848
# ╟─8ec1d92a-3f75-46fa-84ec-153c71a139dd
# ╠═c809e22b-ca21-40ed-b31f-ac4532b4dc69
# ╟─f2184862-f8b3-462a-b900-76fa9ce74a59
# ╠═df98911f-d7ed-4927-a743-8064d2364bdf
# ╟─f6b9cf42-da13-4f45-afbf-ba07fb9f6238
# ╠═85ed47bb-0b31-4cff-a94f-a3ef744600bd
# ╟─ce79b8b1-714b-49c8-b42b-a94ccecae06a
# ╠═72e46b1b-e1e6-4081-91db-2424985d8432
# ╠═5cb5a53e-ba01-41ba-a112-6e8c2b04a344
# ╟─242865b5-0c85-44a0-b7d6-47b4f36dec5d
# ╠═cb4bcba5-d2b0-46e1-af03-c6b679f77a7b
# ╟─63fee199-5615-4cec-a122-6ea62d48e2c6
# ╟─b523644f-be85-40d4-81eb-75ebdd7a2f85
# ╠═de7698a5-6c78-4247-b765-85b9693b9d46
