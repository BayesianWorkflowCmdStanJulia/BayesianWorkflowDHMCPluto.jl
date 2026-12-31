### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 89224acf-3a53-445e-9984-7ecb97968431
using Pkg

# ╔═╡ 4335787f-277e-431d-92d0-7f2efe08cb3d
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ ed61f45d-64be-4f0e-aeff-ecf23e471660
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ 63a08bc3-ae68-496c-96c1-086ac996c816
md" ## Chapter 25.1-25.3 - Model building and expansion, golf putting: logistic regression, a model from first principles, and new data."

# ╔═╡ 07cb6d63-6e0c-477d-bd7b-bca4488a444e
md" ##### Set page layout for notebook."

# ╔═╡ dfe294a1-e7ab-4b56-af1b-9e7be7eca555
notebook_layout()

# ╔═╡ 22f89b2b-f359-49bb-8edb-60e5e9840065
md"""
Sections 25.1-25.3 of the book (`golf/golf.R` and the Stan programs in `golf`): the success rate of putts of professional golfers as a function of the distance from the hole, modeled with a logistic regression and with a one-parameter model based on the geometry of the shot, then checked against newer and much larger data.

The Stan programs of the CmdStan notebook are translated to DynamicHMC.jl models (each shown below its Stan code); the Stan programs themselves run only in the comparison section at the end of the notebook (`BWP_STAN=true`).
"""

# ╔═╡ 0bebc7f7-ceb6-464d-81e7-8670efcb1a79
begin
	read_golf(file) = CSV.read(bw_datadir("golf", file), DataFrame; header = 3, delim = ' ', ignorerepeated = true)
	golf = read_golf("golf_data.txt")
	golf_new = read_golf("golf_data_new.txt")
	r, R = (1.68 / 2) / 12, (4.25 / 2) / 12     # radii of ball and hole in feet
	golf_data = (J = nrow(golf), x = Float64.(golf.x), n = golf.n, y = golf.y, r = r, R = R)
	golf_new_data = (J = nrow(golf_new), x = golf_new.x, n = golf_new.n, y = golf_new.y, r = r, R = R,
		overshot = 1.0, distance_tolerance = 3.0)
	(old = nrow(golf), new = nrow(golf_new), new_putts = sum(golf_new.n))
end

# ╔═╡ abee30da-d2b3-4df9-b592-525414026faa
begin
	# mean, sd, R-hat and bulk ESS of the draws of `vars` (columns computed from the draws included)
	gsummary(post, vars) = filter(row -> row.parameters in vars, dhmc_summary(post))
	p_angle(x, sigma_angle) = 2 * cdf(Normal(), asin((R - r) / x) / sigma_angle) - 1
	# data with ± 1 se bars
	function golf_points!(ax, d; color = :black)
		p = d.y ./ d.n
		rangebars!(ax, d.x, p .- sqrt.(p .* (1 .- p) ./ d.n), p .+ sqrt.(p .* (1 .- p) ./ d.n); color)
		scatter!(ax, d.x, p; color, markersize = 6)
		ax
	end
	golf_axis(f; title = "", xmax = 21) = Axis(f; title, xlabel = "Distance from hole (feet)", ylabel = "Probability of success",
		limits = ((0, xmax), (0, 1.02)))
end;

# ╔═╡ 724ac8c1-ce9d-44bf-89e9-b1c9b03c4cdf
md" #### Figure 25.1: success rates of putts (Berry 1996), with ± 1 standard error bars and the counts."

# ╔═╡ 55cb3c07-0cc1-497f-8896-99533ad5ad62
let f = Figure(; size = (650, 450))
	ax = golf_axis(f[1, 1]; title = "Data on putts in pro golf")
	golf_points!(ax, golf_data)
	text!(ax, golf.x, golf.y ./ golf.n; text = ["$(golf.y[j])/$(golf.n[j])" for j in 1:nrow(golf)], fontsize = 9, offset = (4, 4))
	f
end

# ╔═╡ eae0d2eb-68d4-44db-bc06-8bf1072bc3a5
md"""
### Logistic regression

```math
y_j \sim \text{binomial}(n_j, \text{logit}^{-1}(a + b x_j)),
```

with a uniform prior on ``(a, b)``.

###### The Stan program of the CmdStan notebook (`stan_logistic`):
```stan
data {
  int J;
  vector[J] x;
  array[J] int n;
  array[J] int y;
}
parameters {
  real a;
  real b;
}
model {
  y ~ binomial_logit(n, a + b*x);
}
```
###### The DynamicHMC translation: no prior statements, so the log density is the log likelihood alone (a uniform prior). `binomial_logit_lpmf` of BayesianWorkflow.jl is Stan's `binomial_logit`.
"""

# ╔═╡ 2277601b-c447-4391-9e9f-d787699f7a78
begin
	struct GolfLogistic
		x::Vector{Float64}
		n::Vector{Int}
		y::Vector{Int}
	end
	(m::GolfLogistic)(θ) = sum(binomial_logit_lpmf(m.y[j], m.n[j], θ.a + θ.b * m.x[j]) for j in eachindex(m.y))
	t_logistic = as((a = asℝ, b = asℝ))
end;

# ╔═╡ 0333be67-a983-4276-b10b-69e7de3a479e
begin
	r_1 = dhmc_sample(GolfLogistic(golf_data.x, golf_data.n, golf_data.y), t_logistic; rng = Xoshiro(1))
	post_1 = posterior_df(r_1)
	gsummary(post_1, ["a", "b"])
end

# ╔═╡ fd6570a5-b14c-45b7-b6e9-a4795052e58f
md" #### Figure 25.2: the fitted logistic regression (posterior mean) and 10 posterior draws of the curve. The book: ``a = 2.23``, ``b = -0.26``."

# ╔═╡ 87b57a1a-34de-4fc4-9640-686d41a6cef1
let f = Figure(; size = (650, 450))
	ax = golf_axis(f[1, 1]; title = "Fitted logistic regression")
	xg = range(0, 21; length = 200)
	for s in rand(Xoshiro(1), 1:nrow(post_1), 10)
		lines!(ax, xg, logistic.(post_1.a[s] .+ post_1.b[s] .* xg); color = (:grey, 0.5))
	end
	lines!(ax, xg, logistic.(mean(post_1.a) .+ mean(post_1.b) .* xg); color = :black)
	golf_points!(ax, golf_data)
	text!(ax, 10, 0.6; text = "Logistic regression,\na = $(round(mean(post_1.a); digits = 2)), b = $(round(mean(post_1.b); digits = 2))")
	f
end

# ╔═╡ c4df1bd0-ef05-4036-b9da-7e6fed8431f8
md"""
### Modeling from first principles

The ball (radius ``r``) goes in if the angle of the shot is within ``\sin^{-1}((R - r)/x)`` of the center of the hole (radius ``R``). With a normal error of sd ``\sigma`` in the angle,

```math
\Pr(\text{success}) = 2 \Phi\left(\frac{\sin^{-1}((R - r)/x)}{\sigma}\right) - 1.
```

###### The Stan program of the CmdStan notebook (`stan_angle_binomial`):
```stan
data {
  int J;
  vector[J] x;
  array[J] int n;
  array[J] int y;
  real r, R;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
}
parameters {
  real<lower=0> sigma;
}
model {
  vector[J] p;
  p = 2*Phi(threshold_angle / sigma) - 1;
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma * 180 / pi();
}
```
###### The DynamicHMC translation: the `transformed data` are computed when the model is built, and the flat prior on ``\sigma > 0`` leaves the log likelihood alone (`TransformedLogDensity` adds the Jacobian of `asℝ₊`). `check_args = false` lets `Binomial` take a probability that rounds to 0 or 1 (log density ``-\infty``, as in Stan). `sigma_degrees` is computed from the draws below.
"""

# ╔═╡ cf99ec90-9efc-4e2c-9638-68fcd670f5f4
begin
	struct GolfAngle
		n::Vector{Int}
		y::Vector{Int}
		threshold_angle::Vector{Float64}
	end
	GolfAngle(d) = GolfAngle(d.n, d.y, asin.((d.R - d.r) ./ d.x))
	(m::GolfAngle)(θ) = sum(logpdf(Binomial(m.n[j], 2 * cdf(Normal(), m.threshold_angle[j] / θ.sigma) - 1; check_args = false), m.y[j])
		for j in eachindex(m.y))
	t_angle = as((sigma = asℝ₊,))
end;

# ╔═╡ fbfce8af-1971-4bc9-bbc2-7a091a65a427
begin
	r_2 = dhmc_sample(GolfAngle(golf_data), t_angle; rng = Xoshiro(1))
	post_2 = posterior_df(r_2)
	post_2.sigma_degrees = post_2.sigma .* 180 ./ π      # generated quantities
	gsummary(post_2, ["sigma", "sigma_degrees"])
end

# ╔═╡ 617b60c0-049e-4134-ae7b-6f48d4f65283
md" The book: ``\hat\sigma = 1.53`` degrees, standard error 0.02. #### Figure 25.4: the two models fit to the golf data."

# ╔═╡ 8da1db47-0aab-4a21-9d2b-1ae17c4f0456
let f = Figure(; size = (650, 450))
	ax = golf_axis(f[1, 1]; title = "Two models fit to the golf putting data")
	xg = range(R - r + 0.001, 21; length = 300)
	lines!(ax, xg, logistic.(mean(post_1.a) .+ mean(post_1.b) .* xg); color = :black, label = "Logistic regression")
	lines!(ax, [0; R - r; xg], [1; 1; p_angle.(xg, mean(post_2.sigma))]; color = :red, label = "Geometry-based model")
	golf_points!(ax, golf_data)
	axislegend(ax; position = :rt)
	f
end

# ╔═╡ 2758e83a-3569-499f-8fe7-3180d972f301
md"
The one-parameter geometry-based model fits much better than the two-parameter logistic regression.

### Testing the fitted model on new data

#### Figure 25.5: the new data (Broadie 2018, red), the old data (black) and the already-fit geometry-based model, extended to 75 feet.
"

# ╔═╡ e51a28d9-54cd-450f-9b27-509463bc284a
let f = Figure(; size = (700, 450))
	ax = golf_axis(f[1, 1]; title = "Checking already-fit model to new data", xmax = 82)
	xg = range(R - r + 0.001, 82; length = 500)
	lines!(ax, [0; R - r; xg], [1; 1; p_angle.(xg, mean(post_2.sigma))]; color = :black)
	scatter!(ax, golf.x, golf.y ./ golf.n; color = :black, markersize = 7, label = "Old data")
	scatter!(ax, golf_new.x, golf_new.y ./ golf_new.n; color = :red, markersize = 7, label = "New data")
	axislegend(ax; position = :rt)
	f
end

# ╔═╡ 0dcebfdd-e041-457c-aa9a-752e856658ac
md"
In the range 0-20 feet, the new success rates are much higher for short putts; beyond 20 feet they fall below the old model's predictions. Longer putts are harder than the angle alone explains.
"

# ╔═╡ 66c588ea-e76b-44da-b39b-a61cd63ccab4
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, and the posteriors side by side. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 27518e15-7537-4ebe-9d4b-15640aa3f274
stan_logistic = "
data {
  int J;
  vector[J] x;
  array[J] int n;
  array[J] int y;
}
parameters {
  real a;
  real b;
}
model {
  y ~ binomial_logit(n, a + b*x);
}
";

# ╔═╡ 5f6898db-31a6-4eb1-a4c9-16687c37765e
stan_angle_binomial = "
data {
  int J;
  vector[J] x;
  array[J] int n;
  array[J] int y;
  real r, R;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
}
parameters {
  real<lower=0> sigma;
}
model {
  vector[J] p;
  p = 2*Phi(threshold_angle / sigma) - 1;
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma * 180 / pi();
}
";

# ╔═╡ ad89f11c-997c-4d7d-9527-c97a64f1c28b
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 04e86239-a7f6-4faa-8fdc-90b73d43f076
if compare_stan
	using CmdStan
end

# ╔═╡ 5c2e8f52-969e-44c2-833e-9af5870f78fd
if compare_stan
	res_1 = compare_with_stan("golf_logistic", stan_logistic, golf_data, post_1; seed = 1)
	res_2 = compare_with_stan("golf_angle_binomial", stan_angle_binomial, golf_data, post_2; seed = 1)
	stan_comparison = vcat(res_1.comparison, res_2.comparison; cols = :union)
end

# ╔═╡ f9c3cd6d-7b15-4c54-a8a9-5656f7d63e08
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable it built before)."

# ╔═╡ 55786e4e-f5fe-4fad-a64a-ce76ef8c1c8d
if compare_stan
	stan_timing = DataFrame([res_1.timing, res_2.timing])
end

# ╔═╡ Cell order:
# ╠═89224acf-3a53-445e-9984-7ecb97968431
# ╠═4335787f-277e-431d-92d0-7f2efe08cb3d
# ╠═ed61f45d-64be-4f0e-aeff-ecf23e471660
# ╟─63a08bc3-ae68-496c-96c1-086ac996c816
# ╟─07cb6d63-6e0c-477d-bd7b-bca4488a444e
# ╠═dfe294a1-e7ab-4b56-af1b-9e7be7eca555
# ╟─22f89b2b-f359-49bb-8edb-60e5e9840065
# ╠═0bebc7f7-ceb6-464d-81e7-8670efcb1a79
# ╠═abee30da-d2b3-4df9-b592-525414026faa
# ╟─724ac8c1-ce9d-44bf-89e9-b1c9b03c4cdf
# ╠═55cb3c07-0cc1-497f-8896-99533ad5ad62
# ╟─eae0d2eb-68d4-44db-bc06-8bf1072bc3a5
# ╠═2277601b-c447-4391-9e9f-d787699f7a78
# ╠═0333be67-a983-4276-b10b-69e7de3a479e
# ╟─fd6570a5-b14c-45b7-b6e9-a4795052e58f
# ╠═87b57a1a-34de-4fc4-9640-686d41a6cef1
# ╟─c4df1bd0-ef05-4036-b9da-7e6fed8431f8
# ╠═cf99ec90-9efc-4e2c-9638-68fcd670f5f4
# ╠═fbfce8af-1971-4bc9-bbc2-7a091a65a427
# ╟─617b60c0-049e-4134-ae7b-6f48d4f65283
# ╠═8da1db47-0aab-4a21-9d2b-1ae17c4f0456
# ╟─2758e83a-3569-499f-8fe7-3180d972f301
# ╠═e51a28d9-54cd-450f-9b27-509463bc284a
# ╟─0dcebfdd-e041-457c-aa9a-752e856658ac
# ╟─66c588ea-e76b-44da-b39b-a61cd63ccab4
# ╠═27518e15-7537-4ebe-9d4b-15640aa3f274
# ╠═5f6898db-31a6-4eb1-a4c9-16687c37765e
# ╠═ad89f11c-997c-4d7d-9527-c97a64f1c28b
# ╠═04e86239-a7f6-4faa-8fdc-90b73d43f076
# ╠═5c2e8f52-969e-44c2-833e-9af5870f78fd
# ╟─f9c3cd6d-7b15-4c54-a8a9-5656f7d63e08
# ╠═55786e4e-f5fe-4fad-a64a-ce76ef8c1c8d
