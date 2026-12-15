### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 5bbe657c-2765-4389-a7e4-527581136e5f
using Pkg

# ╔═╡ a71247d3-b8ae-4667-9904-fae11ec694d9
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 26556e86-f895-4eca-9976-7644e32458a8
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 01072a26-945f-44d3-aa89-931f24f0b0ac
md" ## Chapter 15.3 - Statistical modeling as software development: testing as you go."

# ╔═╡ 0195b74d-c558-4193-91c1-687609a563ee
md" ##### Set page layout for notebook."

# ╔═╡ 9be11b69-1a4a-4732-8afd-25b3d7597b6f
notebook_layout()

# ╔═╡ b3aeee6a-ed51-485a-9592-9eaf329d715e
md"""
Chapter 15 of the book has no code. This notebook works through the two examples of Section 15.3: a standardization function, where the choice of ``n`` or ``n - 1`` in the sd matters and a vector of length 1 needs a decision, and a higher-level function (an Euler solver for a differential equation) tested against an exact solution. The tests are \"controlled experiments run on the implementation code\".

The notebook has no Stan models; it is the CmdStan notebook run with the DynamicHMC support package.
"""

# ╔═╡ ded605bf-0dd9-4366-83d8-c556924a2889
# A minimal test helper: runs each named check and reports pass, fail or error.
function run_checks(checks::Vector{<:Pair})
	DataFrame(map(checks) do (name, f)
		result = try
			f() ? "pass" : "FAIL"
		catch e
			"error: " * sprint(showerror, e)[1:min(end, 80)]
		end
		(check = name, result = result)
	end)
end;

# ╔═╡ fb64e04c-6a73-4486-86db-30c24eb082ba
md" ### A low-level function: standardization."

# ╔═╡ ea07858b-c691-4834-93ea-bb1bec67272c
md"
A first version, using `std` (which divides by ``n - 1``):
"

# ╔═╡ 3c557ae6-73b0-459e-9894-25ea26596e59
standardize_v1(v) = (v .- mean(v)) ./ std(v);

# ╔═╡ aa33b06a-158f-415c-8342-0276238acbe0
md"
Tests that do not rely on `std` itself: hand-computed values, the defining properties, invariance to shifting and scaling, and what happens at the edges of the input space:
"

# ╔═╡ 4598ffe6-b393-46a7-b101-b94848b12434
run_checks([
	"hand-computed: [1, 2, 3] → [-1, 0, 1]" => () -> standardize_v1([1, 2, 3]) ≈ [-1, 0, 1],
	"mean 0" => () -> abs(mean(standardize_v1(randn(Xoshiro(1), 100)))) < 1e-12,
	"sd 1 with the n - 1 convention" => () -> sqrt(sum(standardize_v1([2.0, 4, 9]) .^ 2) / 2) ≈ 1,
	"invariant to v → 3v + 7" => () -> (v = randn(Xoshiro(2), 20); standardize_v1(3v .+ 7) ≈ standardize_v1(v)),
	"length 1 gives a clear error" => () -> (try standardize_v1([5.0]); false catch; true end),
	"constant vector gives a clear error" => () -> (try standardize_v1([2.0, 2.0]); false catch; true end),
	"missing values give a clear error" => () -> (try standardize_v1([1.0, missing]); false catch; true end),
])

# ╔═╡ 53869813-ce04-4750-a1d9-9a1c35aab8e4
md"
The first four pass. The edge cases fail silently: `std` of a single number is `NaN`, a constant vector divides 0 by 0, and a `missing` value turns everything `missing`. These would percolate into a model fit as mysterious errors. A second version decides what to do and says so:
"

# ╔═╡ 396fd8ba-804e-426a-8815-a611c97bf971
"""
    standardize(v; denominator = :n_minus_1)

`(v .- mean(v)) ./ sd(v)`, where `sd` divides by `n - 1` (default) or by `n`
(`denominator = :n`). Throws an `ArgumentError` for vectors with fewer than two
values, constant vectors and vectors with missing or non-finite values.
"""
function standardize(v::AbstractVector; denominator::Symbol = :n_minus_1)
	denominator in (:n, :n_minus_1) || throw(ArgumentError("denominator must be :n or :n_minus_1"))
	any(ismissing, v) && throw(ArgumentError("v has missing values"))
	all(isfinite, v) || throw(ArgumentError("v has non-finite values"))
	n = length(v)
	n >= 2 || throw(ArgumentError("v needs at least two values to standardize, got $n"))
	m = sum(v) / n
	ss = sum(abs2, v .- m)
	ss > 0 || throw(ArgumentError("v is constant, so it has no scale"))
	(v .- m) ./ sqrt(ss / (denominator == :n ? n : n - 1))
end;

# ╔═╡ 09b2c98e-b90b-4462-a29b-5e178dab9bb9
run_checks([
	"hand-computed: [1, 2, 3] → [-1, 0, 1]" => () -> standardize([1, 2, 3]) ≈ [-1, 0, 1],
	"hand-computed, denominator n: [1, 3] → [-1, 1]" => () -> standardize([1, 3]; denominator = :n) ≈ [-1, 1],
	"the two conventions differ by sqrt(n / (n - 1))" => () -> (v = [1.0, 4, 6, 7]; standardize(v; denominator = :n) ≈ standardize(v) .* sqrt(4 / 3)),
	"mean 0" => () -> abs(mean(standardize(randn(Xoshiro(1), 100)))) < 1e-12,
	"invariant to v → 3v + 7" => () -> (v = randn(Xoshiro(2), 20); standardize(3v .+ 7) ≈ standardize(v)),
	"length 1 gives a clear error" => () -> (try standardize([5.0]); false catch e; e isa ArgumentError end),
	"constant vector gives a clear error" => () -> (try standardize([2.0, 2.0]); false catch e; e isa ArgumentError end),
	"missing values give a clear error" => () -> (try standardize([1.0, missing]); false catch e; e isa ArgumentError end),
	"Inf gives a clear error" => () -> (try standardize([1.0, Inf]); false catch e; e isa ArgumentError end),
	"agrees with the first version on ordinary input" => () -> (v = randn(Xoshiro(3), 50); standardize(v) ≈ standardize_v1(v)),
])

# ╔═╡ 310df562-9af7-4e09-be88-c3f9ef3a2d22
md"
How much does the convention matter? The two versions of a standardized predictor differ by the factor ``\sqrt{n/(n-1)}``, so a coefficient estimated on one scale and applied on the other is off by that factor: 5% for ``n = 10``, negligible for ``n = 1000``. A small bias, which is why it should be settled in a tested function rather than discovered during inference.
"

# ╔═╡ ac7e5bc9-b46c-4928-a5a2-ba53527117a7
DataFrame(n = [3, 10, 30, 100, 1000], relative_difference = [sqrt(n / (n - 1)) - 1 for n in [3, 10, 30, 100, 1000]])

# ╔═╡ 5b9126f8-2c2f-4eb8-96b2-b774285f8f16
md" ### A higher-level function: an Euler solver."

# ╔═╡ 6fb2fd12-6de3-4f31-8560-38b0a87841ed
md"
An explicit Euler solver for ``du/dt = f(u, t)``, tested against the exact solution of the logistic equation ``du/dt = r u (1 - u)``, ``u(t) = 1 / (1 + (1/u_0 - 1) e^{-rt})``. Two kinds of test: the error is small for a small step, and it shrinks in proportion to the step size (Euler is a first-order method). The second test catches mistakes the first can miss, for example evaluating ``f`` at the wrong time point.
"

# ╔═╡ fb541d60-5b81-4b3a-83b5-2bdbc9c48449
function euler(f, u0, ts)
	u = similar(ts, typeof(float(u0)))
	u[1] = u0
	for i in 2:length(ts)
		u[i] = u[i - 1] + (ts[i] - ts[i - 1]) * f(u[i - 1], ts[i - 1])
	end
	u
end;

# ╔═╡ cd3c643f-1742-415c-afa8-d4427941f68c
begin
	r, u0 = 1.5, 0.1
	logistic_rhs(u, t) = r * u * (1 - u)
	exact(t) = 1 / (1 + (1 / u0 - 1) * exp(-r * t))
	errors = map([0.1, 0.05, 0.025, 0.0125, 0.00625]) do h
		ts = collect(0:h:5)
		(step = h, max_error = maximum(abs.(euler(logistic_rhs, u0, ts) .- exact.(ts))))
	end |> DataFrame
	errors.order = [missing; log2.(errors.max_error[1:end-1] ./ errors.max_error[2:end])]
	errors
end

# ╔═╡ 58e28c96-6e2c-4999-bdd6-f4974d64fc21
run_checks([
	"error below 0.005 for step 0.00625" => () -> errors.max_error[end] < 0.005,
	"first-order convergence (order between 0.9 and 1.1)" => () -> all(0.9 .< errors.order[2:end] .< 1.1),
	"stays at the fixed point u = 1" => () -> all(euler(logistic_rhs, 1.0, collect(0:0.1:5)) .== 1),
	"time-dependent rhs: du/dt = t gives t²/2 within O(h)" => () -> abs(euler((u, t) -> t, 0.0, collect(0:0.001:1))[end] - 0.5) < 0.001,
])

# ╔═╡ 32811529-9f3c-47de-a827-fbc7d54a140e
md"
The same experiment-on-the-implementation logic is what simulation-based calibration checking (Chapter 14) does for a model (a Stan program, or its DynamicHMC translation): simulate from the generative model, fit, and test that the inferences have the properties they must have.
"

# ╔═╡ Cell order:
# ╠═5bbe657c-2765-4389-a7e4-527581136e5f
# ╠═a71247d3-b8ae-4667-9904-fae11ec694d9
# ╠═26556e86-f895-4eca-9976-7644e32458a8
# ╟─01072a26-945f-44d3-aa89-931f24f0b0ac
# ╟─0195b74d-c558-4193-91c1-687609a563ee
# ╠═9be11b69-1a4a-4732-8afd-25b3d7597b6f
# ╟─b3aeee6a-ed51-485a-9592-9eaf329d715e
# ╠═ded605bf-0dd9-4366-83d8-c556924a2889
# ╟─fb64e04c-6a73-4486-86db-30c24eb082ba
# ╟─ea07858b-c691-4834-93ea-bb1bec67272c
# ╠═3c557ae6-73b0-459e-9894-25ea26596e59
# ╟─aa33b06a-158f-415c-8342-0276238acbe0
# ╠═4598ffe6-b393-46a7-b101-b94848b12434
# ╟─53869813-ce04-4750-a1d9-9a1c35aab8e4
# ╠═396fd8ba-804e-426a-8815-a611c97bf971
# ╠═09b2c98e-b90b-4462-a29b-5e178dab9bb9
# ╟─310df562-9af7-4e09-be88-c3f9ef3a2d22
# ╠═ac7e5bc9-b46c-4928-a5a2-ba53527117a7
# ╟─5b9126f8-2c2f-4eb8-96b2-b774285f8f16
# ╟─6fb2fd12-6de3-4f31-8560-38b0a87841ed
# ╠═fb541d60-5b81-4b3a-83b5-2bdbc9c48449
# ╠═cd3c643f-1742-415c-afa8-d4427941f68c
# ╠═58e28c96-6e2c-4999-bdd6-f4974d64fc21
# ╟─32811529-9f3c-47de-a827-fbc7d54a140e
