### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 8ff8b491-d72e-49f8-894f-d50f5af01045
using Pkg

# ╔═╡ 2e08940d-8098-4619-a698-005dd8e0429f
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 9174c47c-53b9-4110-9f41-d3bd364a77f4
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ a5e815ec-48d0-4eca-8b9b-c3dbf9e181a6
md" ## Chapter 15.5 - Statistical modeling as software development: making it readable and maintainable."

# ╔═╡ 09b94563-eb3e-4d9c-ad85-cfb3c1640a16
md" ##### Set page layout for notebook."

# ╔═╡ 0f532c33-44d5-4523-94bf-34c807b74f42
notebook_layout()

# ╔═╡ 6eed5fa1-0891-40c6-945d-75d2f90224c4
md"""
The Stan examples of Section 15.5: declarations that document themselves, and `normal_lpdf` instead of a hand-written log density (checking that the two give the same posterior), and sharing code between a series of models through a Stan `functions` block, so that a fix is made in one place.

In the DynamicHMC translation the same points apply to the Julia code: the transformation plays the role of Stan's constrained declarations, `logpdf(Normal(...))` that of `normal_lpdf`, and the Stan `functions` block becomes ordinary Julia functions that both log densities call.
"""

# ╔═╡ 0cff0734-78c9-4964-b7ac-5f0472374c92
md" ### Self-documenting declarations and library functions."

# ╔═╡ d9895a48-f3e9-471b-b746-d2040369bc0b
md"""
The opaque version:
```stan
data {
  int N;
  vector[N] y;
}
parameters {
  real x17; // oxygen level, should be positive
  real s;
}
model {
  x17 ~ normal(10, 5);
  s ~ exponential(1);
  for (n in 1:N) {
    target += -0.5 * (y[n] - x17)^2 / s^2 - log(s); // y distributed normal(x17, s)
  }
}
```
###### The literal DynamicHMC translation: both parameters unconstrained (`asℝ`), the log density written out by hand. Stan rejects a proposal with ``s < 0`` because `exponential_lpdf` of a negative value is an error; in Julia `log(s)` would throw a `DomainError` and stop the sampler, so the translation has to make that rejection explicit (`s > 0 || return -Inf`). The constraint the opaque program leaves to a comment ends up as code anyway.
"""

# ╔═╡ b74ee605-f90c-43fb-87ae-ab26ed6b4c09
begin
	struct Opaque
		y::Vector{Float64}
	end
	function (m::Opaque)(θ)
		(; x17, s) = θ
		s > 0 || return -Inf
		lp = logpdf(Normal(10, 5), x17) + logpdf(Exponential(1), s)
		for n in eachindex(m.y)
			lp += -0.5 * (m.y[n] - x17)^2 / s^2 - log(s) # y distributed normal(x17, s)
		end
		lp
	end
	t_opaque = as((x17 = asℝ, s = asℝ))
end;

# ╔═╡ 55405ec4-38cd-48bf-9245-5fd22f184949
md"""
The readable version:
```stan
data {
  int<lower=0> N;
  vector[N] oxygen_measurement;
}
parameters {
  real<lower=0> oxygen_level;
  real<lower=0> measurement_sd;
}
model {
  oxygen_level ~ normal(10, 5);
  measurement_sd ~ exponential(1);
  oxygen_measurement ~ normal(oxygen_level, measurement_sd);
}
```
###### In Julia the names and the constraints (`asℝ₊`) carry the meaning, and `loglikelihood(Normal(...), ...)` replaces the hand-written density.
"""

# ╔═╡ bfe06bc3-8b38-438b-b915-469dbb21efd1
begin
	struct OxygenModel
		oxygen_measurement::Vector{Float64}
	end
	(m::OxygenModel)(θ) = logpdf(Normal(10, 5), θ.oxygen_level) + logpdf(Exponential(1), θ.measurement_sd) +
		loglikelihood(Normal(θ.oxygen_level, θ.measurement_sd), m.oxygen_measurement)
	t_oxygen = as((oxygen_level = asℝ₊, measurement_sd = asℝ₊))
end;

# ╔═╡ e39e5f56-797b-49de-8934-4054e6f3296b
md"
The opaque version does not declare that ``x_{17}`` and ``s`` are positive, so the comment is all that says so; a negative ``s`` gives the same density as a positive one (``s^2``) but ``\log(s)`` is undefined. Stan's pedantic mode notices some of this: it warns that `s` gets an exponential prior without being constrained to be positive, and has nothing to say about the readable version (its output is in the comparison section at the end, as it needs the Stan compiler). Julia has no such compiler check; here the `DomainError` of `log(s)` is what forces the constraint into the code.

With data where the oxygen level is clearly positive, both give the same posterior, but the opaque version needs luck with the sign of ``s`` (and rejects proposals with ``s < 0``). As in the CmdStan notebook, every chain of the opaque version starts at 1 for both parameters:
"

# ╔═╡ fdd9376a-2f38-4803-a589-677cad21e74e
begin
	y_ox = 8 .+ 1.5 .* randn(Xoshiro(151), 25)
	r_op = dhmc_sample(Opaque(y_ox), t_opaque; rng = Xoshiro(1), init = (x17 = 1.0, s = 1.0))
	r_rd = dhmc_sample(OxygenModel(y_ox), t_oxygen; rng = Xoshiro(1))
	po, pr = posterior_df(r_op), posterior_df(r_rd)
	DataFrame(version = ["opaque", "readable"],
		mean_level = [mean(po.x17), mean(pr.oxygen_level)], sd_level = [std(po.x17), std(pr.oxygen_level)],
		mean_sd = [mean(po.s), mean(pr.measurement_sd)], ess_bulk_level = [ess_bulk(draws_matrix(r_op, "x17")), ess_bulk(draws_matrix(r_rd, "oxygen_level"))])
end

# ╔═╡ 56f67741-fcd8-465a-8a72-29e158c0ef89
tree_summary(r_op)

# ╔═╡ 55389cbd-87c4-4437-a7fd-6b0aadc3e348
md"
Here the chains stayed at positive ``s`` (the initial values were positive and the density goes to zero at ``s = 0``), so the results agree. Started at a negative ``s``, a chain of the opaque version would have no finite density to start from (with the explicit rejection), or would mirror the positive solution if the rejection were left out and the logarithm written as ``\log |s|``.
"

# ╔═╡ 733d7ef7-3a32-4286-af26-6b44bd4e5375
md" ### Sharing code between models."

# ╔═╡ dd828c1d-791e-4db2-a07a-5d87a1097389
md"""
A series of logistic regressions that share a link function and prior. In the CmdStan notebook the shared pieces are written once, as a Stan `functions` block in a Julia string, and spliced into each model. Here the link includes the guessing floor of the exam model of Chapter 4: if it has to change (say to a floor of 0.2 for five answer options), it changes in one place.

```stan
functions {
  // probability of a correct answer: guessing floor plus logistic ability
  vector p_correct(vector eta) {
    return 0.25 + (1 - 0.25) * inv_logit(eta);
  }
  real coef_prior_lpdf(vector beta) {
    return normal_lpdf(beta | 0, 2.5);
  }
}
```
###### On the DynamicHMC side the `functions` block is a set of Julia functions, defined once and called by both log densities below. The floor is a keyword argument with a default, the counterpart of the `floor` argument of the Julia function that writes the Stan block.
"""

# ╔═╡ 2c1c93fc-867b-4665-9ed7-348586b9594d
begin
	# probability of a correct answer: guessing floor plus logistic ability
	p_correct(eta; floor = 0.25) = floor + (1 - floor) * logistic(eta)
	coef_prior_logpdf(beta) = sum(b -> logpdf(Normal(0, 2.5), b), beta)
	bernoulli_logpdf(y, p) = y == 1 ? log(p) : log1p(-p)
end;

# ╔═╡ df8085df-9c4a-4f50-b015-6e7aac360885
md"""
The first model, one predictor:
```stan
data {
  int<lower=0> N;
  vector[N] x;
  array[N] int<lower=0, upper=1> y;
}
parameters {
  vector[2] beta;
}
model {
  beta ~ coef_prior();
  y ~ bernoulli(p_correct(beta[1] + beta[2] * x));
}
```
"""

# ╔═╡ 3b0cb7ed-1e2c-4dc1-9de1-8bd071159d30
begin
	struct Shared1
		x::Vector{Float64}
		y::Vector{Int}
	end
	(m::Shared1)(θ) = coef_prior_logpdf(θ.beta) +
		sum(bernoulli_logpdf(m.y[i], p_correct(θ.beta[1] + θ.beta[2] * m.x[i])) for i in eachindex(m.y))
	t_shared_1 = as((beta = as(Vector, 2),))
end;

# ╔═╡ 18cff5ec-7bde-4773-9b1c-8401ce7bc2b1
md"""
The second model adds a predictor ``z``:
```stan
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] z;
  array[N] int<lower=0, upper=1> y;
}
parameters {
  vector[3] beta;
}
model {
  beta ~ coef_prior();
  y ~ bernoulli(p_correct(beta[1] + beta[2] * x + beta[3] * z));
}
```
"""

# ╔═╡ 5b6cba85-09ed-4609-a5c1-f4e96dc2a293
begin
	struct Shared2
		x::Vector{Float64}
		z::Vector{Float64}
		y::Vector{Int}
	end
	(m::Shared2)(θ) = coef_prior_logpdf(θ.beta) +
		sum(bernoulli_logpdf(m.y[i], p_correct(θ.beta[1] + θ.beta[2] * m.x[i] + θ.beta[3] * m.z[i]))
			for i in eachindex(m.y))
	t_shared_2 = as((beta = as(Vector, 3),))
end;

# ╔═╡ eec5a2f2-5c52-42cd-bed3-32dec40e9b89
begin
	rng_s = Xoshiro(152)
	x_s, z_s = randn(rng_s, 300), randn(rng_s, 300)
	y_s = Int.(rand(rng_s, 300) .< 0.25 .+ 0.75 .* logistic.(0.3 .+ 1.2 .* x_s .- 0.5 .* z_s))
	r_s1 = dhmc_sample(Shared1(x_s, y_s), t_shared_1; rng = Xoshiro(2))
	r_s2 = dhmc_sample(Shared2(x_s, z_s, y_s), t_shared_2; rng = Xoshiro(2))
	p1, p2 = posterior_df(r_s1), posterior_df(r_s2)
	DataFrame(coefficient = ["beta.1", "beta.2", "beta.3"], truth = [0.3, 1.2, -0.5],
		model_1_mean = [mean(p1[:, "beta.1"]), mean(p1[:, "beta.2"]), missing],
		model_2_mean = [mean(p2[:, "beta.$i"]) for i in 1:3],
		model_2_rhat = [rhat(draws_matrix(r_s2, "beta.$i")) for i in 1:3])
end

# ╔═╡ f14e6700-4cbb-4c73-89c7-6015654ef1e6
md"
The data were simulated with coefficients (0.3, 1.2, -0.5). Both models estimate the coefficient of ``x`` at about 1.0 and the second puts ``z`` at about -0.3: with 300 binary answers and a guessing floor, the coefficients are only roughly determined, and leaving out ``z`` changes little here. BayesianWorkflow.jl, the package that the notebook projects share, is the same idea on a larger scale: functions used in many notebooks are written and tested once.
"

# ╔═╡ 1b766053-22ec-4c38-8d55-d2fa67a10cdb
md" ### Comparison with Stan.

###### The Stan programs of this notebook, run with CmdStan.jl with the same data and seeds, and both posteriors side by side (`z` is the difference of the means in units of Stan's posterior sd). Set `BWP_STAN=true` (and have a CmdStan installation) to run them."

# ╔═╡ fd6ab4a6-d5eb-459a-8ee8-c5b208bfe09b
stan_opaque = "
data {
  int N;
  vector[N] y;
}
parameters {
  real x17; // oxygen level, should be positive
  real s;
}
model {
  x17 ~ normal(10, 5);
  s ~ exponential(1);
  for (n in 1:N) {
    target += -0.5 * (y[n] - x17)^2 / s^2 - log(s); // y distributed normal(x17, s)
  }
}
";

# ╔═╡ bd0f1866-92b2-4bb4-87bf-5b1275144e7a
stan_readable = "
data {
  int<lower=0> N;
  vector[N] oxygen_measurement;
}
parameters {
  real<lower=0> oxygen_level;
  real<lower=0> measurement_sd;
}
model {
  oxygen_level ~ normal(10, 5);
  measurement_sd ~ exponential(1);
  oxygen_measurement ~ normal(oxygen_level, measurement_sd);
}
";

# ╔═╡ 446b2769-c181-44c8-925f-9f3b32b70c7a
md"
The Stan programs of the shared-code example are assembled in Julia: the `functions` block is written once, by a function, and spliced in front of each model.
"

# ╔═╡ f74238cd-4381-4a35-a8a6-4d4975b744b9
shared_functions(; floor = 0.25) = """
functions {
  // probability of a correct answer: guessing floor plus logistic ability
  vector p_correct(vector eta) {
    return $floor + (1 - $floor) * inv_logit(eta);
  }
  real coef_prior_lpdf(vector beta) {
    return normal_lpdf(beta | 0, 2.5);
  }
}
""";

# ╔═╡ 2e3d3670-62b3-4bef-b908-d084fc4968ad
begin
	model_body_1 = """
data {
  int<lower=0> N;
  vector[N] x;
  array[N] int<lower=0, upper=1> y;
}
parameters {
  vector[2] beta;
}
model {
  beta ~ coef_prior();
  y ~ bernoulli(p_correct(beta[1] + beta[2] * x));
}
"""
	model_body_2 = """
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] z;
  array[N] int<lower=0, upper=1> y;
}
parameters {
  vector[3] beta;
}
model {
  beta ~ coef_prior();
  y ~ bernoulli(p_correct(beta[1] + beta[2] * x + beta[3] * z));
}
"""
	stan_shared_1 = shared_functions() * model_body_1
	stan_shared_2 = shared_functions() * model_body_2
	Base.Text(stan_shared_1)
end

# ╔═╡ 2dc01516-a00b-4cf0-ab41-c8c378906e72
# Set to true to fit the Stan programs and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ fc57f053-2f2f-4217-91c2-a36e33c87c74
if compare_stan
	using CmdStan
end

# ╔═╡ 7c291ec5-2e0a-40ff-b349-5238b77484e2
md"
Stan's pedantic mode on the two oxygen programs (`stanc --warn-pedantic`, through `stanc_warnings`): a warning for the opaque version, none for the readable one.
"

# ╔═╡ 9ab80965-98f0-4073-8031-f17d28d87d59
if compare_stan
	Base.Text(stanc_warnings(stan_opaque))
end

# ╔═╡ 008b9333-d410-4ce7-97f2-a6114f2dbb45
if compare_stan
	Base.Text(stanc_warnings(stan_readable))
end

# ╔═╡ 9a333106-5075-4006-ab5d-2e81979eccf2
if compare_stan
	res_opaque = compare_with_stan("opaque", stan_opaque, (N = 25, y = y_ox), po; seed = 1, init = 1.0)
	res_opaque.comparison
end

# ╔═╡ 3de91f78-5ec2-4b4c-b6aa-966ce122d0a3
if compare_stan
	res_readable = compare_with_stan("readable", stan_readable, (N = 25, oxygen_measurement = y_ox), pr; seed = 1)
	res_readable.comparison
end

# ╔═╡ a51f3c23-5faf-4ebd-b9b8-90319904df57
if compare_stan
	res_shared_1 = compare_with_stan("shared_1", stan_shared_1, (N = 300, x = x_s, y = y_s), p1; seed = 2)
	res_shared_1.comparison
end

# ╔═╡ 6aeececd-a174-48bf-8677-47c0b316c62b
if compare_stan
	res_shared_2 = compare_with_stan("shared_2", stan_shared_2, (N = 300, x = x_s, z = z_s, y = y_s), p2; seed = 2)
	res_shared_2.comparison
end

# ╔═╡ 06e98585-34af-4088-b7f5-94a5616a97ed
if compare_stan
	stan_comparison = vcat(res_opaque.comparison, res_readable.comparison, res_shared_1.comparison,
		res_shared_2.comparison; cols = :union)
end

# ╔═╡ d10ed186-55ec-49a6-aa7e-9805691d6953
md"
###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another; the first run of a model includes Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`), and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable).
"

# ╔═╡ d0ff2472-5d94-47d6-b636-384a81c86c02
if compare_stan
	stan_timing = DataFrame([res_opaque.timing, res_readable.timing, res_shared_1.timing, res_shared_2.timing])
end

# ╔═╡ Cell order:
# ╠═8ff8b491-d72e-49f8-894f-d50f5af01045
# ╠═2e08940d-8098-4619-a698-005dd8e0429f
# ╠═9174c47c-53b9-4110-9f41-d3bd364a77f4
# ╟─a5e815ec-48d0-4eca-8b9b-c3dbf9e181a6
# ╟─09b94563-eb3e-4d9c-ad85-cfb3c1640a16
# ╠═0f532c33-44d5-4523-94bf-34c807b74f42
# ╟─6eed5fa1-0891-40c6-945d-75d2f90224c4
# ╟─0cff0734-78c9-4964-b7ac-5f0472374c92
# ╟─d9895a48-f3e9-471b-b746-d2040369bc0b
# ╠═b74ee605-f90c-43fb-87ae-ab26ed6b4c09
# ╟─55405ec4-38cd-48bf-9245-5fd22f184949
# ╠═bfe06bc3-8b38-438b-b915-469dbb21efd1
# ╟─e39e5f56-797b-49de-8934-4054e6f3296b
# ╠═fdd9376a-2f38-4803-a589-677cad21e74e
# ╠═56f67741-fcd8-465a-8a72-29e158c0ef89
# ╟─55389cbd-87c4-4437-a7fd-6b0aadc3e348
# ╟─733d7ef7-3a32-4286-af26-6b44bd4e5375
# ╟─dd828c1d-791e-4db2-a07a-5d87a1097389
# ╠═2c1c93fc-867b-4665-9ed7-348586b9594d
# ╟─df8085df-9c4a-4f50-b015-6e7aac360885
# ╠═3b0cb7ed-1e2c-4dc1-9de1-8bd071159d30
# ╟─18cff5ec-7bde-4773-9b1c-8401ce7bc2b1
# ╠═5b6cba85-09ed-4609-a5c1-f4e96dc2a293
# ╠═eec5a2f2-5c52-42cd-bed3-32dec40e9b89
# ╟─f14e6700-4cbb-4c73-89c7-6015654ef1e6
# ╟─1b766053-22ec-4c38-8d55-d2fa67a10cdb
# ╠═fd6ab4a6-d5eb-459a-8ee8-c5b208bfe09b
# ╠═bd0f1866-92b2-4bb4-87bf-5b1275144e7a
# ╟─446b2769-c181-44c8-925f-9f3b32b70c7a
# ╠═f74238cd-4381-4a35-a8a6-4d4975b744b9
# ╠═2e3d3670-62b3-4bef-b908-d084fc4968ad
# ╠═2dc01516-a00b-4cf0-ab41-c8c378906e72
# ╠═fc57f053-2f2f-4217-91c2-a36e33c87c74
# ╟─7c291ec5-2e0a-40ff-b349-5238b77484e2
# ╠═9ab80965-98f0-4073-8031-f17d28d87d59
# ╠═008b9333-d410-4ce7-97f2-a6114f2dbb45
# ╠═9a333106-5075-4006-ab5d-2e81979eccf2
# ╠═3de91f78-5ec2-4b4c-b6aa-966ce122d0a3
# ╠═a51f3c23-5faf-4ebd-b9b8-90319904df57
# ╠═6aeececd-a174-48bf-8677-47c0b316c62b
# ╠═06e98585-34af-4088-b7f5-94a5616a97ed
# ╟─d10ed186-55ec-49a6-aa7e-9805691d6953
# ╠═d0ff2472-5d94-47d6-b636-384a81c86c02
