### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ a1288c46-0e47-41e8-958e-d5cabf74d919
using Pkg

# ╔═╡ d8a9591b-4d55-4579-a053-b122efcd72db
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 55a0a8c4-9db6-4c2a-8171-f3409546c0d3
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ 057d6e77-f867-45d1-804d-40ed081149e3
md" ## Chapter 6.4 - Using simulations: simulating a process, data collection, and inference."

# ╔═╡ 43b1d68e-1ea8-4b94-96b6-74d8334c6cd9
md" ##### Set page layout for notebook."

# ╔═╡ 5491b005-f033-4958-9232-23b73bed7a9a
notebook_layout()

# ╔═╡ ee7a8403-9b92-4229-b8ee-2d848fe515c9
md"""
Section 6.4 of the book, following `misc/chapter_06/section_06_04/intro_causal.R`: midterm and final exam scores for 500 students, a treatment that adds 10 points to the final, balanced and unbalanced treatment assignment, and a linear or nonlinear relation between the two exams (Figures 6.4-6.6). The book's code uses `stan_glm`; here the same regression is the small Stan program of the CmdStan notebook, with weak priors, fitted with DynamicHMC.jl. The Stan program itself runs in the comparison section at the end.

The text says the exam scores are drawn with sd 10 around the true ability, but the book's code, and the numbers in the text, use sd 5; this notebook follows the code. The code also gives the treatment preferentially to the weaker students, ``\Pr(z = 1) = \text{logit}^{-1}(-(x - 50)/10)``, as the text describes; the formula in the text is missing the minus sign.
"""

# ╔═╡ dc32fa2a-b996-4c03-8f51-c01708e6b1fd
begin
	rng = Xoshiro(123)
	n = 500
	true_ability = 50 .+ 20 .* randn(rng, n)
	midterm = true_ability .+ 5 .* randn(rng, n)
	final_0 = true_ability .+ 5 .* randn(rng, n)
	b_true = 20^2 / (20^2 + 5^2)
	a_true = 50 - 50 * b_true
	theta = 10
	z_randomized = rand(rng, n) .< 0.5
	z_unbalanced = rand(rng, n) .< logistic.(-(midterm .- 50) ./ 10)
	(cor_midterm_final = cor(midterm, final_0), b_true = b_true, a_true = a_true,
	 share_treated = (randomized = mean(z_randomized), unbalanced = mean(z_unbalanced)))
end

# ╔═╡ 668a39db-0859-4da6-95a3-7baeee340b34
md"""###### The Stan model `regression`:
```stan
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] z;
  vector[N] y;
}
parameters {
  real a, b, theta;
  real<lower=0> sigma;
}
model {
  a ~ normal(50, 50);
  b ~ normal(0, 5);
  theta ~ normal(0, 50);
  sigma ~ exponential(0.05);
  y ~ normal(a + b * x + theta * z, sigma);
}
```
###### The DynamicHMC translation: Stan's `exponential(0.05)` (a rate) is `Exponential(20)` (a scale)."""

# ╔═╡ 455a2e87-fdd4-413f-9de2-0ab273aaa1d7
begin
	struct ExamRegression
		x::Vector{Float64}
		z::Vector{Float64}
		y::Vector{Float64}
	end
	function (m::ExamRegression)(θ)
		(; a, b, theta, sigma) = θ
		logpdf(Normal(50, 50), a) + logpdf(Normal(0, 5), b) + logpdf(Normal(0, 50), theta) +
			logpdf(Exponential(20), sigma) +
			sum(logpdf.(Normal.(a .+ b .* m.x .+ theta .* m.z, sigma), m.y))
	end
	t_regression = as((a = asℝ, b = asℝ, theta = asℝ, sigma = asℝ₊))
end;

# ╔═╡ aacf0473-be68-40a4-ae45-9cdc28c923ba
function estimates(y, z)
	d = mean(y[z]) - mean(y[.!z])
	se = sqrt(var(y[z]) / count(z) + var(y[.!z]) / count(.!z))
	post = posterior_df(dhmc_sample(ExamRegression(midterm, Float64.(z), y), t_regression; rng = Xoshiro(1)))
	(difference = d, difference_se = se, regression = mean(post.theta), regression_sd = std(post.theta), post = post)
end;

# ╔═╡ c0700b5e-b9fb-4d7e-94c1-c4b67e7a13b9
function exam_plot(ax, y, z; curve = x -> a_true + b_true * x)
	scatter!(ax, midterm[.!z], y[.!z]; color = :blue, markersize = 4)
	scatter!(ax, midterm[z], y[z]; color = :red, markersize = 4)
	xs = range(0, 100; length = 100)
	lines!(ax, xs, curve.(xs); color = :blue)
	lines!(ax, xs, curve.(xs) .+ theta; color = :red)
	limits!(ax, 0, 100, 0, 100)
end;

# ╔═╡ 5658afce-3400-4e9a-83a6-10288d4c606b
md" #### Figure 6.4: (a) the exam scores if nobody gets the treatment; (b) balanced (randomized) treatment assignment."

# ╔═╡ 884226d9-5091-4255-8e98-cdb30a73713d
let
	f = Figure(; size = (900, 450))
	ax = Axis(f[1, 1]; title = "If nobody gets the treatment", xlabel = "Midterm exam score", ylabel = "Final exam score", aspect = 1)
	exam_plot(ax, final_0, falses(n))
	ax = Axis(f[1, 2]; title = "Balanced treatment assignment", xlabel = "Midterm exam score", ylabel = "Final exam score", aspect = 1)
	exam_plot(ax, final_0 .+ theta .* z_randomized, z_randomized)
	f
end

# ╔═╡ db919abe-ba89-4f21-83cd-1ea85549992a
md" #### Figure 6.5: (a) unbalanced assignment, the weaker students are more likely to be treated; (b) the exam scores."

# ╔═╡ 5a1e41d9-ede7-4969-9153-0bd820483465
let
	f = Figure(; size = (1000, 430))
	ax = Axis(f[1, 1]; xlabel = "Pre-test score", ylabel = "Pr (z=1)", yticks = [0, 0.5, 1])
	scatter!(ax, midterm, ifelse.(z_unbalanced, 0.99, 0.01); color = :black, markersize = 4)
	xs = range(0, 100; length = 100)
	lines!(ax, xs, logistic.(-(xs .- 50) ./ 10); color = :black)
	text!(ax, 30, 0.9; text = "(assigned to treatment group, z=1)", color = :gray30)
	text!(ax, 40, 0.06; text = "(assigned to control group, z=0)", color = :gray30)
	ylims!(ax, 0, 1)
	ax = Axis(f[1, 2]; title = "Unbalanced treatment assignment", xlabel = "Midterm exam score", ylabel = "Final exam score", aspect = 1)
	exam_plot(ax, final_0 .+ theta .* z_unbalanced, z_unbalanced)
	f
end

# ╔═╡ 3da56c10-419e-4f05-9b2e-9fd6eecb7a07
md" #### Figure 6.6: a nonlinear relation between the exams, with balanced and unbalanced assignment."

# ╔═╡ 104734e3-0502-4c29-a43e-9caa88fd9c27
begin
	final_nl = 5 .+ 90 .* logistic.((final_0 .- 50) ./ 15)
	curve_nl(x) = 5 + 90 * logistic((a_true + b_true * x - 50) / 15)
end;

# ╔═╡ 14910c4b-016d-44a5-8c6b-709b65894f78
let
	f = Figure(; size = (900, 450))
	ax = Axis(f[1, 1]; title = "Nonlinear model, balanced assignment", xlabel = "Midterm exam score", ylabel = "Final exam score", aspect = 1)
	exam_plot(ax, final_nl .+ theta .* z_randomized, z_randomized; curve = curve_nl)
	ax = Axis(f[1, 2]; title = "Nonlinear model, unbalanced assignment", xlabel = "Midterm exam score", ylabel = "Final exam score", aspect = 1)
	exam_plot(ax, final_nl .+ theta .* z_unbalanced, z_unbalanced; curve = curve_nl)
	f
end

# ╔═╡ e70b31ab-1b05-4fb4-b61a-7723399e0169
md" ### The estimates of the treatment effect (true value 10)."

# ╔═╡ fa6d1fa1-02a5-48d3-9b1f-a6c787710bf2
md"
The simple difference in means (± its standard error) and the regression on midterm score and treatment (posterior mean ± sd). The book's values for its simulated data are listed alongside.
"

# ╔═╡ 0421a623-bbb7-4dd3-a01e-2ada5a3f05ab
begin
	scenarios = [
		("linear, balanced", final_0 .+ theta .* z_randomized, z_randomized, "10.7 ± 1.8", "9.7 ± 0.6"),
		("linear, unbalanced", final_0 .+ theta .* z_unbalanced, z_unbalanced, "-13.8 ± 1.5", "9.7 ± 0.8"),
		("nonlinear, balanced", final_nl .+ theta .* z_randomized, z_randomized, "", "10.5 ± 0.8"),
		("nonlinear, unbalanced", final_nl .+ theta .* z_unbalanced, z_unbalanced, "", "7.3 ± 0.9")]
	scenario_estimates = [estimates(y, z) for (_, y, z, _, _) in scenarios]
end;

# ╔═╡ 6faa6970-dc06-41e7-818e-363dc4f23790
DataFrame(map(zip(scenarios, scenario_estimates)) do ((name, y, z, book_diff, book_reg), e)
	(scenario = name, difference = round(e.difference; digits = 1), se = round(e.difference_se; digits = 1),
	 book_difference = book_diff, regression = round(e.regression; digits = 1), sd = round(e.regression_sd; digits = 1),
	 book_regression = book_reg)
end)

# ╔═╡ 066860a6-5c63-4c0a-8c14-79563cb0efb7
md"
With balanced assignment both estimates are fine. With unbalanced assignment the raw difference is badly wrong, and the linear regression on the midterm fixes it when the relation is linear.

For the nonlinear relation with unbalanced assignment, the book's simulated dataset gives 7.3 ± 0.9, but this one gives about 9.7 ± 1.0. A single simulated dataset is one draw. Repeating the whole simulation 1000 times shows what is systematic. Least squares gives the same point estimate as the regression above, and it is fast:
"

# ╔═╡ 1239af76-4214-46ce-92f9-3c27d873dc29
function replicate_scenarios(seed)
	rng = Xoshiro(seed)
	ability = 50 .+ 20 .* randn(rng, n)
	mid = ability .+ 5 .* randn(rng, n)
	fin = ability .+ 5 .* randn(rng, n)
	zr = rand(rng, n) .< 0.5
	zu = rand(rng, n) .< logistic.(-(mid .- 50) ./ 10)
	fnl = 5 .+ 90 .* logistic.((fin .- 50) ./ 15)
	est(y, z) = ([ones(n) mid z] \ y)[3]
	[est(fin .+ theta .* zr, zr), est(fin .+ theta .* zu, zu), est(fnl .+ theta .* zr, zr), est(fnl .+ theta .* zu, zu)]
end;

# ╔═╡ 6f538821-35dd-4f86-9851-71380ed006df
let
	E = reduce(hcat, replicate_scenarios.(1:1000))
	DataFrame(scenario = ["linear, balanced", "linear, unbalanced", "nonlinear, balanced", "nonlinear, unbalanced"],
		mean_regression_estimate = vec(mean(E; dims = 2)), sd_over_replications = vec(std(E; dims = 2)))
end

# ╔═╡ e8ac982f-2696-4d89-bf59-8d00f26692d3
md"
On average, the regression estimate is unbiased in the first three scenarios. With a nonlinear relation and unbalanced assignment it is biased toward about 8: the estimate depends on the functional form of the adjustment.
"

# ╔═╡ e7196859-16ab-4e36-98f7-10b52bb29e48
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl for each of the four scenarios, and the DynamicHMC posteriors side by side (`z`: difference of the means in Stan posterior sds). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ cc5f82da-7db7-4794-95fe-3dd01297a15e
stan_regression = "
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] z;
  vector[N] y;
}
parameters {
  real a, b, theta;
  real<lower=0> sigma;
}
model {
  a ~ normal(50, 50);
  b ~ normal(0, 5);
  theta ~ normal(0, 50);
  sigma ~ exponential(0.05);
  y ~ normal(a + b * x + theta * z, sigma);
}
";

# ╔═╡ 38786ebe-423d-41b9-b689-b9bb04c42544
# Set to true to fit the Stan model and compare it with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 8675d673-f575-4028-8e7d-a397526a777a
if compare_stan
	using CmdStan
end

# ╔═╡ 0c7d671f-fc74-4fca-ac08-8fc53f07c4e2
if compare_stan
	res_scenarios = map(zip(scenarios, scenario_estimates)) do ((name, y, z, _, _), e)
		compare_with_stan("regression " * replace(name, ", " => "/"), stan_regression,
			(N = n, x = midterm, z = Float64.(z), y = y), e.post; seed = 1)
	end
	stan_comparison = vcat([r.comparison for r in res_scenarios]...; cols = :union)
end

# ╔═╡ 80bb97cf-5701-49fb-ab15-58d56f6a6599
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ cac7692d-8283-4a89-a752-7aebbd76b74e
if compare_stan
	stan_timing = DataFrame([r.timing for r in res_scenarios])
end

# ╔═╡ Cell order:
# ╠═a1288c46-0e47-41e8-958e-d5cabf74d919
# ╠═d8a9591b-4d55-4579-a053-b122efcd72db
# ╠═55a0a8c4-9db6-4c2a-8171-f3409546c0d3
# ╟─057d6e77-f867-45d1-804d-40ed081149e3
# ╟─43b1d68e-1ea8-4b94-96b6-74d8334c6cd9
# ╠═5491b005-f033-4958-9232-23b73bed7a9a
# ╟─ee7a8403-9b92-4229-b8ee-2d848fe515c9
# ╠═dc32fa2a-b996-4c03-8f51-c01708e6b1fd
# ╟─668a39db-0859-4da6-95a3-7baeee340b34
# ╠═455a2e87-fdd4-413f-9de2-0ab273aaa1d7
# ╠═aacf0473-be68-40a4-ae45-9cdc28c923ba
# ╠═c0700b5e-b9fb-4d7e-94c1-c4b67e7a13b9
# ╟─5658afce-3400-4e9a-83a6-10288d4c606b
# ╠═884226d9-5091-4255-8e98-cdb30a73713d
# ╟─db919abe-ba89-4f21-83cd-1ea85549992a
# ╠═5a1e41d9-ede7-4969-9153-0bd820483465
# ╟─3da56c10-419e-4f05-9b2e-9fd6eecb7a07
# ╠═104734e3-0502-4c29-a43e-9caa88fd9c27
# ╠═14910c4b-016d-44a5-8c6b-709b65894f78
# ╟─e70b31ab-1b05-4fb4-b61a-7723399e0169
# ╟─fa6d1fa1-02a5-48d3-9b1f-a6c787710bf2
# ╠═0421a623-bbb7-4dd3-a01e-2ada5a3f05ab
# ╠═6faa6970-dc06-41e7-818e-363dc4f23790
# ╟─066860a6-5c63-4c0a-8c14-79563cb0efb7
# ╠═1239af76-4214-46ce-92f9-3c27d873dc29
# ╠═6f538821-35dd-4f86-9851-71380ed006df
# ╟─e8ac982f-2696-4d89-bf59-8d00f26692d3
# ╟─e7196859-16ab-4e36-98f7-10b52bb29e48
# ╠═cc5f82da-7db7-4794-95fe-3dd01297a15e
# ╠═38786ebe-423d-41b9-b689-b9bb04c42544
# ╠═8675d673-f575-4028-8e7d-a397526a777a
# ╠═0c7d671f-fc74-4fca-ac08-8fc53f07c4e2
# ╟─80bb97cf-5701-49fb-ab15-58d56f6a6599
# ╠═cac7692d-8283-4a89-a752-7aebbd76b74e
