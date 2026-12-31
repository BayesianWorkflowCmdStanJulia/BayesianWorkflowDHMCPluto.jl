### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 5bfd9085-2905-4a92-9b05-0c10242e250a
using Pkg

# ╔═╡ 72dd1de4-9da3-4296-ac5e-af9fccc8a70d
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ ffc19c71-8edb-496e-a51c-2bfeeb041137
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ ce4e2739-95ca-4bb7-b337-84ac0cdc9451
md" ## Chapter 9.3 - Comparing and improving models: visualizing models in relation to each other."

# ╔═╡ f7c10382-dca7-4215-89dc-85e94ecdcd7e
md" ##### Set page layout for notebook."

# ╔═╡ 1ff5cbb8-2c25-4626-abab-b95839f76e72
notebook_layout()

# ╔═╡ be82bc11-9959-47ec-81e4-5f944ab193c1
md"""
Section 9.3 of the book: Figure 9.1, the sample and population average treatment effects (SATE and PATE) from a series of logistic regressions fit to the simulated data of Section 7.2 (the book reuses the code of `misc/chapter_07/section_07_02`), and a small multiverse analysis in the spirit of Figure 9.2, whose data are not in the book's repository.

The logistic regressions are DynamicHMC.jl models, translated from the Stan program of the CmdStan notebook; both are compared at the end of the notebook.
"""

# ╔═╡ 843fd95b-4ebe-4c29-8372-363c72788390
md"
The data of Figure 7.7: ``x`` uniform on (0, 10), treatment more likely for larger ``x``, and the binary outcome ``y > 0``. The models: (1) ``z``; (2) ``x + z``; (3) ``x * z``; (4) ``(x + x^2) * z``, with `stan_glm`-like priors. SATE and PATE are computed from the draws by averaging ``\text{logit}^{-1}(X_1\beta) - \text{logit}^{-1}(X_0\beta)`` over the sample and over the new population, ``x \sim \text{normal}(6, 2)``.
"

# ╔═╡ 4fb862a0-2655-4841-ac2b-7f046fabb4ac
begin
	rng = Xoshiro(123)
	N = 200
	x = 10 .* rand(rng, N)
	z = Float64.(rand(rng, N) .< logistic.(x .- 5))
	y = 0.1 .+ 0.2 .* x .- 3 .* z .+ 0.4 .* x .* z .+ 0.5 .* randn(rng, N)
	y_binary = Int.(y .> 0)
	x_pop = 6 .+ 2 .* randn(rng, 5000)
end;

# ╔═╡ d4f8a7a5-a222-4b98-92cf-38259733ecd3
md"""###### The Stan model of the CmdStan notebook (`stan_logistic_glm`), used for all four designs:
```stan
data {
  int<lower=0> N, K;
  matrix[N, K] X;
  array[N] int<lower=0, upper=1> y;
  vector<lower=0>[K] prior_scale;
}
parameters {
  real alpha;
  vector[K] beta;
}
model {
  alpha ~ normal(0, 2.5);
  beta ~ normal(0, prior_scale);
  y ~ bernoulli_logit(alpha + X * beta);
}
```
###### The DynamicHMC translation: the design matrix, the outcome and the prior scales are the fields of the struct; `y ~ bernoulli_logit(...)` becomes `BernoulliLogit`."""

# ╔═╡ 92ed980f-ff8c-4113-a952-df0c630f6e09
begin
	struct LogisticGLM
		X::Matrix{Float64}
		y::Vector{Int}
		prior_scale::Vector{Float64}
	end
	function (m::LogisticGLM)(θ)
		(; alpha, beta) = θ
		eta = alpha .+ m.X * beta
		logpdf(Normal(0, 2.5), alpha) + sum(logpdf.(Normal.(0, m.prior_scale), beta)) +
			sum(logpdf.(BernoulliLogit.(eta), m.y))
	end
	t_logistic_glm(K) = as((alpha = asℝ, beta = as(Vector, K)))
end;

# ╔═╡ e907abb2-a845-4b4c-aceb-cfe53a009f65
begin
	designs = [
		(xx, zz) -> hcat(zz),
		(xx, zz) -> hcat(xx, zz),
		(xx, zz) -> hcat(xx, zz, xx .* zz),
		(xx, zz) -> hcat(xx, xx .^ 2, zz, xx .* zz, xx .^ 2 .* zz)]
	function ate_draws(design, post, xx)
		β = Matrix(select(post, r"^beta\."))
		X1, X0 = design(xx, ones(length(xx))), design(xx, zeros(length(xx)))
		vec(mean(logistic.(post.alpha' .+ X1 * β') .- logistic.(post.alpha' .+ X0 * β'); dims = 1))
	end
	function fit_ate(i; scale = 2.5)
		X = designs[i](x, z)
		prior_scale = scale ./ vec(std(X; dims = 1))
		m = LogisticGLM(X, y_binary, prior_scale)
		post = posterior_df(dhmc_sample(m, t_logistic_glm(size(X, 2)); ndraws = 2000, rng = Xoshiro(i)))
		data = (N = N, K = size(X, 2), X = X, y = y_binary, prior_scale = prior_scale)
		(sate = ate_draws(designs[i], post, x), pate = ate_draws(designs[i], post, x_pop), post = post, data = data)
	end
end;

# ╔═╡ 3591f679-1a77-46c5-8ca4-3399ad90e6b7
ates = [fit_ate(i) for i in 1:4];

# ╔═╡ b02bea2f-b292-4f4f-bb46-cb9e7d32ba61
md" #### Figure 9.1: estimates with ±1 and ±2 posterior standard deviations."

# ╔═╡ 6c1b0907-9dca-4f1e-b96b-2c7ce0538ee8
let
	f = Figure(; size = (650, 420))
	ax = Axis(f[1, 1]; xlabel = "Model", ylabel = "Estimated treatment effects", xticks = 1:4)
	for (key, color, shift) in [(:pate, :red, -0.05), (:sate, :blue, 0.05)]
		m = [mean(getfield(a, key)) for a in ates]; s = [std(getfield(a, key)) for a in ates]
		xs = (1:4) .+ shift
		rangebars!(ax, xs, m .- 2s, m .+ 2s; color, linewidth = 1)
		rangebars!(ax, xs, m .- s, m .+ s; color, linewidth = 4)
		scatter!(ax, xs, m; color, label = uppercase(string(key)))
	end
	hlines!(ax, [0]; color = :grey, linestyle = :dash)
	axislegend(ax; position = :rt)
	f
end

# ╔═╡ 109cbc79-a5e8-4c02-8cda-64faa34f0349
DataFrame([(model = i, SATE = mean(a.sate), SATE_sd = std(a.sate), PATE = mean(a.pate), PATE_sd = std(a.pate)) for (i, a) in enumerate(ates)])

# ╔═╡ 450f3663-b68e-4172-b162-df7b64b73881
md"
The simple comparison (model 1) is far off, because the treated units have larger ``x``; adjusting for ``x`` (model 2) changes the estimates the most, and further terms change them little. The point of the display is to see how the inference moves as information is added, not to pick a model.
"

# ╔═╡ 671ffe81-6762-40b4-a220-3177c8fe1bd1
md" ### A small multiverse."

# ╔═╡ f4bad963-ae5c-4d8d-9810-6e152b060a44
md"
The same four models, each with three prior scales for the coefficients (0.5, 2.5 and 10 divided by the predictor's sd), and the posterior probability that the PATE is negative and its posterior mean. If the conclusion is the same across the reasonable models, choosing the \"best\" one matters less.
"

# ╔═╡ 7f90b48a-2895-4265-ba4a-f98a7c013b0f
multiverse = DataFrame(reduce(vcat, map(1:4) do i
	map([0.5, 2.5, 10.0]) do s
		a = s == 2.5 ? ates[i] : fit_ate(i; scale = s)
		(model = i, prior_scale = s, PATE = mean(a.pate), pr_PATE_negative = mean(a.pate .< 0))
	end
end))

# ╔═╡ 62f84780-e6d9-425b-9ff3-4249cca6fcc0
let
	f = Figure(; size = (700, 330))
	ax = Axis(f[1, 1]; xlabel = "Model", ylabel = "Prior scale", xticks = 1:4, yticks = (1:3, ["0.5", "2.5", "10"]),
		title = "Pr(PATE < 0)")
	M = reshape(multiverse.pr_PATE_negative, 3, 4)'
	hm = heatmap!(ax, 1:4, 1:3, M; colormap = :viridis, colorrange = (0, 1))
	for i in 1:4, j in 1:3
		text!(ax, i, j; text = string(round(M[i, j]; digits = 2)), align = (:center, :center), color = :white)
	end
	Colorbar(f[1, 2], hm)
	f
end

# ╔═╡ 034589db-02fd-485c-a154-abbe01313173
md"
Only the unadjusted comparison disagrees; all the adjusted models, under all three priors, agree that the treatment lowers the probability of a positive outcome in the new population.
"

# ╔═╡ 8f3de893-e2ad-4def-974a-a1e5f16be704
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl for the four designs (prior scale 2.5; the multiverse fits use the same program), and the DynamicHMC posteriors side by side (`z`: difference of the means in Stan posterior sds). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ a63841d9-c742-465e-89df-ecb6fd85a4b8
stan_logistic_glm = "
data {
  int<lower=0> N, K;
  matrix[N, K] X;
  array[N] int<lower=0, upper=1> y;
  vector<lower=0>[K] prior_scale;
}
parameters {
  real alpha;
  vector[K] beta;
}
model {
  alpha ~ normal(0, 2.5);
  beta ~ normal(0, prior_scale);
  y ~ bernoulli_logit(alpha + X * beta);
}
";

# ╔═╡ f5cddaa3-a2a5-4341-99b9-e6f5e76015bb
# Set to true to fit the Stan model and compare it with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ c01c0dc8-16c9-4edf-b693-5ce3438d5a03
if compare_stan
	using CmdStan
end

# ╔═╡ 29395273-56c1-4aa8-9c21-fd49455fbcf2
if compare_stan
	res_glm = [compare_with_stan("logistic_glm model $i", stan_logistic_glm, ates[i].data, ates[i].post; seed = i)
		for i in 1:4]
	stan_comparison = vcat([r.comparison for r in res_glm]...; cols = :union)
end

# ╔═╡ dfccf7e8-5bd0-4043-b729-1e178d9c7537
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ ac7d6009-8c6c-4038-ade2-0e606bc41a2f
if compare_stan
	stan_timing = DataFrame([r.timing for r in res_glm])
end

# ╔═╡ Cell order:
# ╠═5bfd9085-2905-4a92-9b05-0c10242e250a
# ╠═72dd1de4-9da3-4296-ac5e-af9fccc8a70d
# ╠═ffc19c71-8edb-496e-a51c-2bfeeb041137
# ╟─ce4e2739-95ca-4bb7-b337-84ac0cdc9451
# ╟─f7c10382-dca7-4215-89dc-85e94ecdcd7e
# ╠═1ff5cbb8-2c25-4626-abab-b95839f76e72
# ╟─be82bc11-9959-47ec-81e4-5f944ab193c1
# ╟─843fd95b-4ebe-4c29-8372-363c72788390
# ╠═4fb862a0-2655-4841-ac2b-7f046fabb4ac
# ╟─d4f8a7a5-a222-4b98-92cf-38259733ecd3
# ╠═92ed980f-ff8c-4113-a952-df0c630f6e09
# ╠═e907abb2-a845-4b4c-aceb-cfe53a009f65
# ╠═3591f679-1a77-46c5-8ca4-3399ad90e6b7
# ╟─b02bea2f-b292-4f4f-bb46-cb9e7d32ba61
# ╠═6c1b0907-9dca-4f1e-b96b-2c7ce0538ee8
# ╠═109cbc79-a5e8-4c02-8cda-64faa34f0349
# ╟─450f3663-b68e-4172-b162-df7b64b73881
# ╟─671ffe81-6762-40b4-a220-3177c8fe1bd1
# ╟─f4bad963-ae5c-4d8d-9810-6e152b060a44
# ╠═7f90b48a-2895-4265-ba4a-f98a7c013b0f
# ╠═62f84780-e6d9-425b-9ff3-4249cca6fcc0
# ╟─034589db-02fd-485c-a154-abbe01313173
# ╟─8f3de893-e2ad-4def-974a-a1e5f16be704
# ╠═a63841d9-c742-465e-89df-ecb6fd85a4b8
# ╠═f5cddaa3-a2a5-4341-99b9-e6f5e76015bb
# ╠═c01c0dc8-16c9-4edf-b693-5ce3438d5a03
# ╠═29395273-56c1-4aa8-9c21-fd49455fbcf2
# ╟─dfccf7e8-5bd0-4043-b729-1e178d9c7537
# ╠═ac7d6009-8c6c-4038-ade2-0e606bc41a2f
