### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ c525221e-960c-4da2-ba5b-ea9bdce9d3e5
using Pkg

# ╔═╡ 32cb6ecb-17da-4da6-acce-8e5be3eba9f2
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ ee6c0b6b-c8b3-4870-ba91-f35f78da2a14
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 6dd832da-9ace-4756-bd0f-24db2f213a6c
md" ## Chapter 6.2 - Using simulations: point estimates and uncertainties."

# ╔═╡ d1b96ede-cb5f-4e2e-ba7b-40dd609f5d6b
md" ##### Set page layout for notebook."

# ╔═╡ f38f76ad-62bd-4d92-9afc-18b896b318aa
notebook_layout()

# ╔═╡ 08028ec1-4212-423d-b19a-30afcce0bd23
md"""
Section 6.2 of the book, following `misc/chapter_06/section_06_02` and its three Stan programs for the rat poison (bioassay) data of Chapter 3: the posterior mode versus posterior draws, the posterior mean curve versus the curve at the posterior mean (Figure 6.2), and univariate summaries.

The Stan models of the CmdStan notebook are fitted here with DynamicHMC.jl; the Stan programs themselves run in the comparison section at the end.
"""

# ╔═╡ 57b6bd25-6cd2-465c-9d19-f6df2f88c8f2
begin
	rats = CSV.read(bw_datadir("bioassay", "bioassay.csv"), DataFrame)
	rats_data = (J = nrow(rats), x = rats.dose, n = rats.batch_size, y = rats.deaths)
end

# ╔═╡ 79c156b6-379a-4be9-9a1e-d7bae51e024b
md"""###### The Stan model `logistic_1.stan`:
```stan
data {
  int J;  
  vector[J] x;
  array[J] int n, y;
}
parameters {
  real a, b;
}
model {
  y ~ binomial_logit(n, a + b*x);
}
```
###### The DynamicHMC translation (flat priors):"""

# ╔═╡ 9e881109-2a00-4d9e-a4d3-60a3beaf6fa2
begin
	struct Logistic1
		x::Vector{Float64}
		n::Vector{Int}
		y::Vector{Int}
	end
	(m::Logistic1)(θ) = sum(binomial_logit_lpmf.(m.y, m.n, θ.a .+ θ.b .* m.x))
	t_logistic_1 = as((a = asℝ, b = asℝ))
end;

# ╔═╡ 655734b3-6eec-443d-93cf-099f88a7a909
md"""###### The Stan model `logistic_2.stan`, with normal priors whose locations and scales are data:
```stan
data {
  int J;  
  vector[J] x;
  array[J] int n, y;
  real mu_a, mu_b, sigma_a, sigma_b;
}
parameters {
  real a, b;
}
model {
  a ~ normal(mu_a, sigma_a);
  b ~ normal(mu_b, sigma_b);
  y ~ binomial_logit(n, a + b*x);
}
```
###### The DynamicHMC translation:"""

# ╔═╡ a732e397-0c97-49d9-88a4-87fa164288f6
begin
	struct Logistic2
		x::Vector{Float64}
		n::Vector{Int}
		y::Vector{Int}
		mu_a::Float64
		mu_b::Float64
		sigma_a::Float64
		sigma_b::Float64
	end
	(m::Logistic2)(θ) = logpdf(Normal(m.mu_a, m.sigma_a), θ.a) + logpdf(Normal(m.mu_b, m.sigma_b), θ.b) +
		sum(binomial_logit_lpmf.(m.y, m.n, θ.a .+ θ.b .* m.x))
	t_logistic_2 = as((a = asℝ, b = asℝ))
end;

# ╔═╡ e1569746-4f3d-4521-a03a-93c8f5eb3390
md"""###### The Stan model `logistic_3.stan`: as `logistic_2.stan`, with a positive slope:
```stan
data {
  int J;  
  vector[J] x;
  array[J] int n, y;
  real mu_a, mu_b, sigma_a, sigma_b;
}
parameters {
  real a;
  real<lower=0> b;
}
model {
  a ~ normal(mu_a, sigma_a);
  b ~ normal(mu_b, sigma_b);
  y ~ binomial_logit(n, a + b*x);
}
```
###### The DynamicHMC translation: the log density of `Logistic2`, with `b` positive in the transformation."""

# ╔═╡ 888ac450-77a7-4948-867d-bdc49b4b5819
t_logistic_3 = as((a = asℝ, b = asℝ₊));

# ╔═╡ 0705b772-2ded-4d7e-85df-3c2c1ad2fbf6
md" ##### Helper: mean, sd and central 90% interval of the draws, the columns of the CmdStan notebook's `fit_summary`."

# ╔═╡ 9c783bdc-10ba-4b73-b1d5-aa4c9c102364
# Helper, candidate for the support package
summary_90(post, pars) = DataFrame(name = string.(pars),
	Mean = [mean(post[!, p]) for p in pars], StdDev = [std(post[!, p]) for p in pars],
	var"5%" = [quantile(post[!, p], 0.05) for p in pars], var"95%" = [quantile(post[!, p], 0.95) for p in pars]);

# ╔═╡ 726274dd-020d-4a9c-8e52-585d69f38ea3
md" ### Flat prior: the posterior mode (maximum likelihood) and the posterior draws."

# ╔═╡ 0690e0ca-e76c-49ff-98d3-6db91d301d30
md"
The CmdStan notebook finds the mode with Stan's `optimize`; here `dhmc_quap` finds it, without the Jacobian of the transformation, as Stan's `optimize` does by default. With flat priors the mode is the maximum likelihood estimate.
"

# ╔═╡ 9f3f0089-eb25-42bd-986f-ba10012f5f40
begin
	m_1 = Logistic1(rats_data.x, rats_data.n, rats_data.y)
	r_1 = dhmc_sample(m_1, t_logistic_1; rng = Xoshiro(1))
	post_1 = posterior_df(r_1)
	mle_1 = dhmc_quap(m_1, t_logistic_1)
	(summary = summary_90(post_1, [:a, :b]),
	 mode = (a = mle_1.mode[1], b = mle_1.mode[2]))
end

# ╔═╡ 15be474f-6ac0-42ac-9b1d-6a06ba73adf3
function curves_plot(post, a_hat, b_hat, title)
	f = Figure(; size = (650, 380))
	ax = Axis(f[1, 1]; title, xlabel = "dose (log g/ml)", ylabel = "Pr (death)")
	xs = range(-1, 1; length = 100)
	for s in rand(Xoshiro(5), 1:nrow(post), 20)
		lines!(ax, xs, logistic.(post.a[s] .+ post.b[s] .* xs); color = (:red, 0.5), linewidth = 0.5)
	end
	lines!(ax, xs, logistic.(a_hat .+ b_hat .* xs); color = :blue, linewidth = 2)
	scatter!(ax, rats.dose, rats.deaths ./ rats.batch_size; color = :black, markersize = 12)
	f
end;

# ╔═╡ 521fa0ac-b3d1-47e6-a39f-c7602ba6fbf4
curves_plot(post_1, mle_1.mode[1], mle_1.mode[2], "Flat prior: 20 posterior draws (red) and the posterior mode (blue)")

# ╔═╡ 282df304-6e62-49a8-b2bb-2e778b69f0bb
md" ### Weakly informative prior, normal(0, 5) on ``a`` and ``b``."

# ╔═╡ e2f0bf2b-0054-490c-84b0-c2f9e87bef93
begin
	prior_5 = (mu_a = 0.0, mu_b = 0.0, sigma_a = 5.0, sigma_b = 5.0)
	m_2 = Logistic2(rats_data.x, rats_data.n, rats_data.y, prior_5...)
	r_2 = dhmc_sample(m_2, t_logistic_2; rng = Xoshiro(1))
	post_2 = posterior_df(r_2)
	summary_90(post_2, [:a, :b])
end

# ╔═╡ 40cdd398-1c4b-4005-92b3-d94d15bac84c
curves_plot(post_2, mean(post_2.a), mean(post_2.b), "normal(0, 5) priors: posterior draws and the curve at the posterior mean")

# ╔═╡ c930b138-18da-4181-ab7d-54cbedf64440
md" ### Constraining the slope to be positive."

# ╔═╡ 348ce046-d24a-4919-9392-593779aac4a8
md"
`logistic_3.stan` declares `real<lower=0> b`: the toxin cannot make death less likely.
"

# ╔═╡ 71cdc84d-c18e-442a-a610-6e606b7f1c89
begin
	r_3 = dhmc_sample(m_2, t_logistic_3; rng = Xoshiro(1))
	post_3 = posterior_df(r_3)
	summary_90(post_3, [:a, :b])
end

# ╔═╡ d2854a7a-9994-4b12-b0b9-58f754830e4a
md" #### Figure 6.2: (a) posterior draws and the posterior mean of ``(a, b)``; (b) the curve at the posterior mean (blue) and the posterior mean of the curve, ``E(y | x, \text{data})`` (red)."

# ╔═╡ 22ac1fca-0fe2-4f8b-95fe-6b62f67ed226
let
	xs = range(-1, 1; length = 201)
	Ey = [mean(logistic.(post_3.a .+ post_3.b .* x)) for x in xs]
	f = Figure(; size = (1100, 420))
	ax = Axis(f[1, 1]; xlabel = "a", ylabel = "b", aspect = 1)
	scatter!(ax, post_3.a, post_3.b; color = (:red, 0.3), markersize = 2)
	scatter!(ax, [mean(post_3.a)], [mean(post_3.b)]; color = :blue, markersize = 14)
	ax = Axis(f[1, 2]; xlabel = "dose (log g/ml)", ylabel = "Pr (death)")
	lines!(ax, xs, logistic.(mean(post_3.a) .+ mean(post_3.b) .* xs); color = :blue, label = "logit⁻¹(â + b̂ x)")
	lines!(ax, xs, Ey; color = :red, label = "E(y | x, data)")
	scatter!(ax, rats.dose, rats.deaths ./ rats.batch_size; color = :black, markersize = 12)
	axislegend(ax; position = :lt)
	f
end

# ╔═╡ fe0dccc7-f89a-4d1d-b469-ac39fff3ed02
md"
The posterior mean curve is shallower than the curve at the posterior mean of the parameters, because the inverse logit is nonlinear: simulate first, summarize last.
"

# ╔═╡ d7cb4b79-46ba-4178-a94a-4e9f40b45952
md" ### Univariate summaries."

# ╔═╡ 58443a9a-b594-46ef-adab-8b5393460b08
md"
Mean and sd, median and mad sd (``1.483 \times`` the median absolute deviation), the central 90% interval and the shortest 90% interval of the slope. The posterior of ``b`` is skewed, so the summaries differ; the shortest interval sits lower than the central one.
"

# ╔═╡ b2f7854b-3515-4fcc-9070-a00cfb02dd34
let
	b = post_3.b
	(mean = mean(b), sd = std(b), median = median(b), mad_sd = 1.483 * median(abs.(b .- median(b))),
	 central_90 = quantile(b, [0.05, 0.95]), shortest_90 = hpdi(b; alpha = 0.10))
end

# ╔═╡ 81ebcc7c-7818-4301-8f68-28262011d66f
md"""
For a parameter whose posterior butts up against a boundary, the central interval never reaches the boundary, while the shortest interval can. The LD50 does not; a good example is the amount of between-group variation in a hierarchical model with few groups, such as ``\tau`` in the 8 schools model:
```stan
data {
  int<lower=0> J;
  vector[J] y;
  vector<lower=0>[J] sigma;
}
parameters {
  real mu;
  real<lower=0> tau;
  vector[J] eta;
}
model {
  eta ~ std_normal();
  y ~ normal(mu + tau * eta, sigma);
}
```
###### The DynamicHMC translation (flat priors on ``\mu`` and ``\tau``):"""

# ╔═╡ 8b864b60-77a5-43f6-8a21-d136db48cf77
begin
	struct EightSchools
		y::Vector{Float64}
		sigma::Vector{Float64}
	end
	function (m::EightSchools)(θ)
		(; mu, tau, eta) = θ
		lp = sum(e -> logpdf(Normal(), e), eta)
		for j in eachindex(m.y)
			lp += logpdf(Normal(mu + tau * eta[j], m.sigma[j]), m.y[j])
		end
		lp
	end
	t_schools = as((mu = asℝ, tau = asℝ₊, eta = as(Vector, 8)))
end;

# ╔═╡ 224ec488-b7c8-4ac7-8ee7-181ce438b5cc
begin
	schools = CSV.read(bw_datadir("eight_schools", "eight_schools.csv"), DataFrame)
	r_schools = dhmc_sample(EightSchools(schools.y, schools.sigma), t_schools; rng = Xoshiro(1),
		warmup_stages = default_warmup_stages(; stepsize_adaptation = DualAveraging(δ = 0.95)))
	post_schools = posterior_df(r_schools)
	tau = post_schools.tau
	(central_90 = quantile(tau, [0.05, 0.95]), shortest_90 = hpdi(tau; alpha = 0.10))
end

# ╔═╡ 3afcb8c9-81d7-4da4-8335-356a66c3566f
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, and the DynamicHMC posteriors side by side (`z`: difference of the means in Stan posterior sds). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 07e69611-99e3-4df9-8e7e-dc9639cd29a4
stan_logistic_1 = "
data {
  int J;  
  vector[J] x;
  array[J] int n, y;
}
parameters {
  real a, b;
}
model {
  y ~ binomial_logit(n, a + b*x);
}
";

# ╔═╡ a4af4ea5-da37-41e0-b530-5cd91fd35cb8
stan_logistic_2 = "
data {
  int J;  
  vector[J] x;
  array[J] int n, y;
  real mu_a, mu_b, sigma_a, sigma_b;
}
parameters {
  real a, b;
}
model {
  a ~ normal(mu_a, sigma_a);
  b ~ normal(mu_b, sigma_b);
  y ~ binomial_logit(n, a + b*x);
}
";

# ╔═╡ 75809154-ec93-4f21-a085-a219b01df629
stan_logistic_3 = "
data {
  int J;  
  vector[J] x;
  array[J] int n, y;
  real mu_a, mu_b, sigma_a, sigma_b;
}
parameters {
  real a;
  real<lower=0> b;
}
model {
  a ~ normal(mu_a, sigma_a);
  b ~ normal(mu_b, sigma_b);
  y ~ binomial_logit(n, a + b*x);
}
";

# ╔═╡ 116153a5-a596-4af9-a945-daf3c9590189
stan_schools = "
data {
  int<lower=0> J;
  vector[J] y;
  vector<lower=0>[J] sigma;
}
parameters {
  real mu;
  real<lower=0> tau;
  vector[J] eta;
}
model {
  eta ~ std_normal();
  y ~ normal(mu + tau * eta, sigma);
}
";

# ╔═╡ bd36d8de-a646-43e4-a5fe-d693db04b188
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ defaa053-3814-4d17-97a9-33a53713f689
if compare_stan
	using CmdStan
end

# ╔═╡ 749eef04-b68a-4e5b-8415-b9ec8598b983
if compare_stan
	res_1 = compare_with_stan("logistic_1", stan_logistic_1, rats_data, post_1; seed = 1)
	res_1.comparison
end

# ╔═╡ 37d3ddc3-8eda-4a67-bca6-272f2487cf6b
md" ###### The mode of `logistic_1` with Stan's `optimize` (maximum likelihood), against `dhmc_quap`:"

# ╔═╡ 0b5e18af-ae6c-4e5b-8d68-c5fa9764c2ca
if compare_stan
	let
		mle_stan = DataFrame(stan(res_1.model, Optimize(); data = rats_data, seed = 1))
		DataFrame(parameter = ["a", "b"], dhmc_quap = mle_1.mode, stan_optimize = [mle_stan.a[1], mle_stan.b[1]])
	end
end

# ╔═╡ 40ef8e8c-7182-4776-bf51-09016cb9f2f2
if compare_stan
	res_2 = compare_with_stan("logistic_2", stan_logistic_2, merge(rats_data, prior_5), post_2; seed = 1)
	res_2.comparison
end

# ╔═╡ 44a981fe-be3b-42cf-9242-69d6c53c54a8
if compare_stan
	res_3 = compare_with_stan("logistic_3", stan_logistic_3, merge(rats_data, prior_5), post_3; seed = 1)
	res_3.comparison
end

# ╔═╡ 73e1185b-0f60-44d9-831a-42544549929f
if compare_stan
	res_schools = compare_with_stan("eight_schools", stan_schools,
		(J = 8, y = schools.y, sigma = schools.sigma), post_schools; method = Sample(; delta = 0.95), seed = 1)
	res_schools.comparison
end

# ╔═╡ f94a5661-b4a7-491d-94c1-a9850c55606b
if compare_stan
	stan_comparison = vcat(res_1.comparison, res_2.comparison, res_3.comparison,
		res_schools.comparison; cols = :union)
end

# ╔═╡ 90977429-cc14-4996-88d9-28d08f5e4a84
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ 0a371748-8b20-46f2-96e1-4724a5a795c9
if compare_stan
	stan_timing = DataFrame([res_1.timing, res_2.timing, res_3.timing, res_schools.timing])
end

# ╔═╡ Cell order:
# ╠═c525221e-960c-4da2-ba5b-ea9bdce9d3e5
# ╠═32cb6ecb-17da-4da6-acce-8e5be3eba9f2
# ╠═ee6c0b6b-c8b3-4870-ba91-f35f78da2a14
# ╟─6dd832da-9ace-4756-bd0f-24db2f213a6c
# ╟─d1b96ede-cb5f-4e2e-ba7b-40dd609f5d6b
# ╠═f38f76ad-62bd-4d92-9afc-18b896b318aa
# ╟─08028ec1-4212-423d-b19a-30afcce0bd23
# ╠═57b6bd25-6cd2-465c-9d19-f6df2f88c8f2
# ╟─79c156b6-379a-4be9-9a1e-d7bae51e024b
# ╠═9e881109-2a00-4d9e-a4d3-60a3beaf6fa2
# ╟─655734b3-6eec-443d-93cf-099f88a7a909
# ╠═a732e397-0c97-49d9-88a4-87fa164288f6
# ╟─e1569746-4f3d-4521-a03a-93c8f5eb3390
# ╠═888ac450-77a7-4948-867d-bdc49b4b5819
# ╟─0705b772-2ded-4d7e-85df-3c2c1ad2fbf6
# ╠═9c783bdc-10ba-4b73-b1d5-aa4c9c102364
# ╟─726274dd-020d-4a9c-8e52-585d69f38ea3
# ╟─0690e0ca-e76c-49ff-98d3-6db91d301d30
# ╠═9f3f0089-eb25-42bd-986f-ba10012f5f40
# ╠═15be474f-6ac0-42ac-9b1d-6a06ba73adf3
# ╠═521fa0ac-b3d1-47e6-a39f-c7602ba6fbf4
# ╟─282df304-6e62-49a8-b2bb-2e778b69f0bb
# ╠═e2f0bf2b-0054-490c-84b0-c2f9e87bef93
# ╠═40cdd398-1c4b-4005-92b3-d94d15bac84c
# ╟─c930b138-18da-4181-ab7d-54cbedf64440
# ╟─348ce046-d24a-4919-9392-593779aac4a8
# ╠═71cdc84d-c18e-442a-a610-6e606b7f1c89
# ╟─d2854a7a-9994-4b12-b0b9-58f754830e4a
# ╠═22ac1fca-0fe2-4f8b-95fe-6b62f67ed226
# ╟─fe0dccc7-f89a-4d1d-b469-ac39fff3ed02
# ╟─d7cb4b79-46ba-4178-a94a-4e9f40b45952
# ╟─58443a9a-b594-46ef-adab-8b5393460b08
# ╠═b2f7854b-3515-4fcc-9070-a00cfb02dd34
# ╟─81ebcc7c-7818-4301-8f68-28262011d66f
# ╠═8b864b60-77a5-43f6-8a21-d136db48cf77
# ╠═224ec488-b7c8-4ac7-8ee7-181ce438b5cc
# ╟─3afcb8c9-81d7-4da4-8335-356a66c3566f
# ╠═07e69611-99e3-4df9-8e7e-dc9639cd29a4
# ╠═a4af4ea5-da37-41e0-b530-5cd91fd35cb8
# ╠═75809154-ec93-4f21-a085-a219b01df629
# ╠═116153a5-a596-4af9-a945-daf3c9590189
# ╠═bd36d8de-a646-43e4-a5fe-d693db04b188
# ╠═defaa053-3814-4d17-97a9-33a53713f689
# ╠═749eef04-b68a-4e5b-8415-b9ec8598b983
# ╟─37d3ddc3-8eda-4a67-bca6-272f2487cf6b
# ╠═0b5e18af-ae6c-4e5b-8d68-c5fa9764c2ca
# ╠═40ef8e8c-7182-4776-bf51-09016cb9f2f2
# ╠═44a981fe-be3b-42cf-9242-69d6c53c54a8
# ╠═73e1185b-0f60-44d9-831a-42544549929f
# ╠═f94a5661-b4a7-491d-94c1-a9850c55606b
# ╟─90977429-cc14-4996-88d9-28d08f5e4a84
# ╠═0a371748-8b20-46f2-96e1-4724a5a795c9
