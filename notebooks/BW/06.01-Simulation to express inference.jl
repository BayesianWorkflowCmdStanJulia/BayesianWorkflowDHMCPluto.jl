### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ af99d243-6531-46f7-b0a1-22f8fd43c1a8
using Pkg

# ╔═╡ 3139c4ca-99b1-4630-a86f-7db676a894a3
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 21556025-6176-4b11-8637-5c14e2ee4ae8
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ fe8ae1f8-bb98-4d22-a598-88e01d067cf9
md" ## Chapter 6.1 - Using simulations: simulation to express modeling and inference."

# ╔═╡ d7ac546d-c9c5-4e8b-9a90-0fc8c0917e62
md" ##### Set page layout for notebook."

# ╔═╡ febe07bb-f375-423e-8313-7f71a19d06e1
notebook_layout()

# ╔═╡ cf69eed7-6d3b-4c91-bfb5-21eb0e49ed99
md"""
Section 6.1 of the book, following `misc/chapter_06/section_06_01`: propagating uncertainty with posterior draws for a linear regression fit to simulated data (Figure 6.1), and the three ways to simulate new data from a hierarchical model, for the 8 schools. The 8 schools simulations are not in the book's code; they are written here from the text.

The Stan models of the CmdStan notebook are fitted here with DynamicHMC.jl; their `generated quantities` are computed in Julia from the draws. The Stan programs themselves run in the comparison section at the end.
"""

# ╔═╡ 581a15bb-522f-4a0c-899b-4e041f008aee
md" ### Using simulations to propagate uncertainty."

# ╔═╡ c5f518ac-cf4d-4374-9b37-3c3264b8b8a5
md"
100 data points simulated from ``y = 50 + 2x + \text{error}``, with ``x`` uniform on (0, 10) and error sd 10, fit with the book's `linear.stan` (flat priors).
"

# ╔═╡ 6504eff7-00a9-4004-ae90-6b482f086027
begin
	rng = Xoshiro(123)
	N = 100
	x = 10 .* rand(rng, N)
	y = 50 .+ 2 .* x .+ 10 .* randn(rng, N)
	fake = (N = N, x = x, y = y)
end;

# ╔═╡ 098c7982-5edf-4f29-8124-7ce742689c31
md"""###### The Stan model `linear.stan`:
```stan
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real a, b;
  real<lower=0> sigma;
}
model {
  y ~ normal(a + b*x, sigma);
}
```
###### The DynamicHMC translation: no prior statements, so the priors are flat (improper), as in Stan."""

# ╔═╡ ed192215-dfd5-4f06-b8a9-96c1597b4375
begin
	struct Linear
		x::Vector{Float64}
		y::Vector{Float64}
	end
	(m::Linear)(θ) = sum(logpdf.(Normal.(θ.a .+ θ.b .* m.x, θ.sigma), m.y))
	t_linear = as((a = asℝ, b = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 50e66871-4751-484c-a5b5-779ec0a2e319
begin
	m_linear = Linear(x, y)
	r_linear = dhmc_sample(m_linear, t_linear; rng = Xoshiro(1))
	sims = posterior_df(r_linear)
	dhmc_summary(r_linear)
end

# ╔═╡ e2b61dbe-c19c-4752-a9dc-b31a36aa508b
md"
80% intervals for ``a``, ``b`` and their ratio ``a/b``, each computed from the draws. The book gets (47.6, 52.3), (1.5, 2.3) and (20.6, 34.8) for its simulated data:
"

# ╔═╡ 23c3adfc-f3b1-47f6-9563-f2218be3040e
DataFrame(quantity = ["a", "b", "a/b"],
	q10 = [quantile(v, 0.1) for v in (sims.a, sims.b, sims.a ./ sims.b)],
	q90 = [quantile(v, 0.9) for v in (sims.a, sims.b, sims.a ./ sims.b)])

# ╔═╡ 6aa02b95-43cf-4103-91c1-85bb60d6ccfc
md"
The ratio of the posterior means is not the posterior mean of the ratio:
"

# ╔═╡ d06f9cd8-01e5-4eb0-8cea-ffeeae16769a
(ratio_of_means = mean(sims.a) / mean(sims.b), mean_of_ratio = mean(sims.a ./ sims.b),
	cor_a_b = cor(sims.a, sims.b))

# ╔═╡ a9242aff-9cb3-4c7e-b58e-6a208c421ff4
md"
Predicting a new outcome at ``\tilde{x} = 20``, one draw of ``\tilde{y}`` per posterior draw:
"

# ╔═╡ 6fe80107-2bb0-49e2-846d-91ffbbbe4144
let
	rng = Xoshiro(2)
	y_tilde = sims.a .+ sims.b .* 20 .+ sims.sigma .* randn(rng, nrow(sims))
	quantile(y_tilde, [0.1, 0.9])
end

# ╔═╡ e458d7c2-18b3-4ef8-a4d9-187874747cc8
md"""
Or inside Stan, in the generated quantities block of `linear_with_pred.stan`:
```stan
data {
  int N;
  vector[N] x;
  vector[N] y;
  int N_tilde;
  vector[N_tilde] x_tilde;
}
parameters {
  real a, b;
  real<lower=0> sigma;
}
model {
  y ~ normal(a + b*x, sigma); 
}
generated quantities {
  array[N_tilde] real y_tilde = normal_rng(a + b*x_tilde, sigma);
}
```
###### The DynamicHMC translation: the model block is that of `linear.stan`, so the draws of `m_linear` are used; the `generated quantities` become a Julia function of the draws, a draws × `N_tilde` matrix. The CmdStan notebook fits this program twice more (seeds 2 and 3); here the generated quantities are computed from the one fit above, with seeds 2 and 3 for the simulation of ``\tilde{y}``."""

# ╔═╡ 4ad3aa96-ed6a-44df-b980-f528da185ef3
y_tilde_draws(post, x_tilde; rng) =
	[rand(rng, Normal(post.a[d] + post.b[d] * x_tilde[j], post.sigma[d])) for d in 1:nrow(post), j in eachindex(x_tilde)];

# ╔═╡ 11e587f6-5a0b-43e0-85ac-82231f9c77f0
begin
	y_tilde_20 = y_tilde_draws(sims, [20.0]; rng = Xoshiro(2))
	quantile(y_tilde_20[:, 1], [0.1, 0.9])
end

# ╔═╡ af7237fa-c716-4ba8-b936-cc76cefcdc79
md" #### Figure 6.1: (a) the data and 50 posterior draws of the regression line; (b) 80% predictive intervals for ``\tilde{x}`` from -20 to 20."

# ╔═╡ 104c85b0-aad7-4f9a-b5bd-5be90cafe8ae
begin
	x_tilde = collect(range(-20, 20; length = 100))
	y_tilde_3 = y_tilde_draws(sims, x_tilde; rng = Xoshiro(3))
end;

# ╔═╡ c45a169f-7136-4ae1-88f3-e76ee769a1e0
let
	f = Figure(; size = (1100, 420))
	ax = Axis(f[1, 1]; title = "Data and posterior draws of fitted regression line", xlabel = "x", ylabel = "y")
	for s in rand(Xoshiro(4), 1:nrow(sims), 50)
		lines!(ax, [0, 10], sims.a[s] .+ sims.b[s] .* [0, 10]; color = (:blue, 0.4), linewidth = 0.5)
	end
	scatter!(ax, x, y; color = :black, markersize = 5)
	ax = Axis(f[1, 2]; title = "Data and 80% predictive intervals", xlabel = "x̃", ylabel = "Simulated 80% predictive intervals for ỹ")
	q = [quantile(y_tilde_3[:, i], [0.1, 0.9]) for i in 1:100]
	lines!(ax, x_tilde, getindex.(q, 1); color = :red)
	lines!(ax, x_tilde, getindex.(q, 2); color = :red)
	scatter!(ax, x, y; color = :black, markersize = 5)
	f
end

# ╔═╡ 3f1bd727-de2d-49e1-80ae-0c055674fe17
md" ### Uncertainty and variation in hierarchical models: three kinds of replication."

# ╔═╡ 8c633544-c157-487a-99aa-59b43700ba85
md"
For the 8 schools: new data from the existing schools (posterior predictive), new data from new schools in the same population (partial predictive), and new data from a new population (prior predictive). The last needs a proper prior for ``\mu`` and ``\tau``, so here the model gets weak priors ``\mu \sim \text{normal}(0, 50)`` and ``\tau \sim \text{normal}^+(0, 25)``. A new school also needs a standard error, unmodeled data; here ``\tilde{\sigma} = 12``, about the average in the data.
"

# ╔═╡ 37b386ca-8de7-4491-8863-e257b58dfa49
schools = CSV.read(bw_datadir("eight_schools", "eight_schools.csv"), DataFrame);

# ╔═╡ 65ff0367-ad17-425a-9118-1243fc46e9e9
md"""###### The Stan model `schools_pred`:
```stan
data {
  int<lower=0> J;
  vector[J] y;
  vector<lower=0>[J] sigma;
  real<lower=0> sigma_new;
}
parameters {
  real mu;
  real<lower=0> tau;
  vector[J] eta;
}
transformed parameters {
  vector[J] theta = mu + tau * eta;
}
model {
  mu ~ normal(0, 50);
  tau ~ normal(0, 25);
  eta ~ std_normal();
  y ~ normal(theta, sigma);
}
generated quantities {
  // new data from the existing schools
  array[J] real y_rep = normal_rng(theta, sigma);
  // a new school from the existing population
  real theta_new = normal_rng(mu, tau);
  real y_new = normal_rng(theta_new, sigma_new);
  // a new school from a new population, drawn from the prior
  real mu_prior = normal_rng(0, 50);
  real tau_prior = abs(normal_rng(0, 25));
  real y_prior = normal_rng(normal_rng(mu_prior, tau_prior), sigma_new);
}
```
###### The DynamicHMC translation: the half-normal prior of ``\tau`` is `Normal(0, 25)` on ``\tau > 0`` (`asℝ₊`); the truncation only adds a constant. `schools_gq` computes the `transformed parameters` and `generated quantities` from the draws."""

# ╔═╡ 70697df3-0e88-41a9-823e-0a1e4b6081f7
begin
	struct SchoolsPred
		y::Vector{Float64}
		sigma::Vector{Float64}
	end
	function (m::SchoolsPred)(θ)
		(; mu, tau, eta) = θ
		lp = logpdf(Normal(0, 50), mu) + logpdf(Normal(0, 25), tau) + sum(e -> logpdf(Normal(), e), eta)
		for j in eachindex(m.y)
			lp += logpdf(Normal(mu + tau * eta[j], m.sigma[j]), m.y[j])
		end
		lp
	end
	t_schools_pred = as((mu = asℝ, tau = asℝ₊, eta = as(Vector, 8)))
	# transformed parameters and generated quantities, one row per draw
	function schools_gq(post, sigma, sigma_new; rng)
		J = length(sigma)
		theta = [post.mu[d] + post.tau[d] * post[d, "eta.$j"] for d in 1:nrow(post), j in 1:J]
		y_rep = [rand(rng, Normal(theta[d, j], sigma[j])) for d in 1:nrow(post), j in 1:J]
		theta_new = [rand(rng, Normal(post.mu[d], post.tau[d])) for d in 1:nrow(post)]
		y_new = [rand(rng, Normal(t, sigma_new)) for t in theta_new]
		mu_prior = rand(rng, Normal(0, 50), nrow(post))
		tau_prior = abs.(rand(rng, Normal(0, 25), nrow(post)))
		y_prior = [rand(rng, Normal(rand(rng, Normal(mu_prior[d], tau_prior[d])), sigma_new)) for d in 1:nrow(post)]
		hcat(DataFrame(theta, ["theta.$j" for j in 1:J]), DataFrame(y_rep, ["y_rep.$j" for j in 1:J]),
			DataFrame(; theta_new, y_new, mu_prior, tau_prior, y_prior))
	end
end;

# ╔═╡ da6b4002-87c2-4a85-b204-d9a6cda0fa57
md" ###### Stan's `Sample(delta = 0.95)` is a target acceptance rate of 0.95 in the step size adaptation:"

# ╔═╡ 45d4b1be-3e5c-48ed-acab-8b719f80ba9d
begin
	m_schools_pred = SchoolsPred(schools.y, schools.sigma)
	r_schools_pred = dhmc_sample(m_schools_pred, t_schools_pred; rng = Xoshiro(1),
		warmup_stages = default_warmup_stages(; stepsize_adaptation = DualAveraging(δ = 0.95)))
	post_schools = posterior_df(r_schools_pred)
	for (k, v) in pairs(eachcol(schools_gq(post_schools, schools.sigma, 12.0; rng = Xoshiro(2))))
		post_schools[!, k] = v
	end
	DataFrame(simulation = ["school A again", "new school, same population", "new school, new population"],
		median = [median(post_schools[:, c]) for c in ("y_rep.1", "y_new", "y_prior")],
		q05 = [quantile(post_schools[:, c], 0.05) for c in ("y_rep.1", "y_new", "y_prior")],
		q95 = [quantile(post_schools[:, c], 0.95) for c in ("y_rep.1", "y_new", "y_prior")])
end

# ╔═╡ 345a66ca-d157-461e-a72f-3ffcb074529f
tree_summary(r_schools_pred)

# ╔═╡ 5b5a980c-98ae-4652-9cde-0aaba6664ddc
let
	f = Figure(; size = (800, 350))
	ax = Axis(f[1, 1]; xlabel = "Simulated estimated treatment effect")
	hideydecorations!(ax)
	density!(ax, post_schools[:, "y_rep.1"]; color = (:red, 0.4), label = "school A again")
	density!(ax, post_schools.y_new; color = (:blue, 0.4), label = "new school, same population")
	density!(ax, filter(v -> abs(v) < 150, post_schools.y_prior); color = (:grey, 0.4), label = "new school, new population")
	axislegend(ax)
	f
end

# ╔═╡ 2ebd8e5b-9611-4200-a694-0f509158b1db
md"
None of the three is right or wrong: they answer different questions about hypothetical replications.
"

# ╔═╡ 9a77b952-8f8a-46f1-beb4-7e482edadf89
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, and the DynamicHMC posteriors side by side (`z`: difference of the means in Stan posterior sds). For `linear_with_pred` the DynamicHMC column `y_tilde.1` is the generated quantity at ``\tilde{x} = 20`` above; for `schools_pred` the comparison covers the parameters and `theta`. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 9937be8d-3907-4cd2-8ac5-5c89bc1fa857
stan_linear = "
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real a, b;
  real<lower=0> sigma;
}
model {
  y ~ normal(a + b*x, sigma);
}
";

# ╔═╡ 7449b155-f7f3-4535-8e4a-38a172421dd4
stan_linear_with_pred = "
data {
  int N;
  vector[N] x;
  vector[N] y;
  int N_tilde;
  vector[N_tilde] x_tilde;
}
parameters {
  real a, b;
  real<lower=0> sigma;
}
model {
  y ~ normal(a + b*x, sigma); 
}
generated quantities {
  array[N_tilde] real y_tilde = normal_rng(a + b*x_tilde, sigma);
}
";

# ╔═╡ c2f65959-210e-4ba6-86de-1d5264e186d6
stan_schools_pred = "
data {
  int<lower=0> J;
  vector[J] y;
  vector<lower=0>[J] sigma;
  real<lower=0> sigma_new;
}
parameters {
  real mu;
  real<lower=0> tau;
  vector[J] eta;
}
transformed parameters {
  vector[J] theta = mu + tau * eta;
}
model {
  mu ~ normal(0, 50);
  tau ~ normal(0, 25);
  eta ~ std_normal();
  y ~ normal(theta, sigma);
}
generated quantities {
  // new data from the existing schools
  array[J] real y_rep = normal_rng(theta, sigma);
  // a new school from the existing population
  real theta_new = normal_rng(mu, tau);
  real y_new = normal_rng(theta_new, sigma_new);
  // a new school from a new population, drawn from the prior
  real mu_prior = normal_rng(0, 50);
  real tau_prior = abs(normal_rng(0, 25));
  real y_prior = normal_rng(normal_rng(mu_prior, tau_prior), sigma_new);
}
";

# ╔═╡ 4acf8ee4-ded6-4ef7-a75f-5dfa6512be13
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 1d7e0dd7-52f4-4d29-986c-62fa1423a060
if compare_stan
	using CmdStan
end

# ╔═╡ 51d21436-9495-414b-9230-57785a63408b
if compare_stan
	res_linear = compare_with_stan("linear", stan_linear, fake, sims; seed = 1)
	res_linear.comparison
end

# ╔═╡ 7d002d40-23b0-4ec7-aa34-87b10251ce4d
if compare_stan
	begin
		sims_pred = copy(sims)
		sims_pred[!, "y_tilde.1"] = y_tilde_20[:, 1]
		res_linear_with_pred = compare_with_stan("linear_with_pred", stan_linear_with_pred,
			merge(fake, (N_tilde = 1, x_tilde = [20.0])), sims_pred; seed = 2)
		res_linear_with_pred.comparison
	end
end

# ╔═╡ 139dbae7-b1fd-437e-bed4-ab3327866dd4
if compare_stan
	res_schools_pred = compare_with_stan("schools_pred", stan_schools_pred,
		(J = 8, y = schools.y, sigma = schools.sigma, sigma_new = 12.0), post_schools;
		params = [:mu, :tau, :eta, :theta], method = Sample(; delta = 0.95), seed = 1)
	res_schools_pred.comparison
end

# ╔═╡ c73001b7-3356-426d-88ab-e7a49fc38ea7
if compare_stan
	stan_comparison = vcat(res_linear.comparison, res_linear_with_pred.comparison,
		res_schools_pred.comparison; cols = :union)
end

# ╔═╡ cedfb22b-d58c-4916-b935-7961ff4d78d6
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program. `linear` and `linear_with_pred` share the one DynamicHMC run."

# ╔═╡ ca3b84a0-416d-4896-b6eb-f7215ecbc2fc
if compare_stan
	stan_timing = DataFrame([res_linear.timing, res_linear_with_pred.timing, res_schools_pred.timing])
end

# ╔═╡ Cell order:
# ╠═af99d243-6531-46f7-b0a1-22f8fd43c1a8
# ╠═3139c4ca-99b1-4630-a86f-7db676a894a3
# ╠═21556025-6176-4b11-8637-5c14e2ee4ae8
# ╟─fe8ae1f8-bb98-4d22-a598-88e01d067cf9
# ╟─d7ac546d-c9c5-4e8b-9a90-0fc8c0917e62
# ╠═febe07bb-f375-423e-8313-7f71a19d06e1
# ╟─cf69eed7-6d3b-4c91-bfb5-21eb0e49ed99
# ╟─581a15bb-522f-4a0c-899b-4e041f008aee
# ╟─c5f518ac-cf4d-4374-9b37-3c3264b8b8a5
# ╠═6504eff7-00a9-4004-ae90-6b482f086027
# ╟─098c7982-5edf-4f29-8124-7ce742689c31
# ╠═ed192215-dfd5-4f06-b8a9-96c1597b4375
# ╠═50e66871-4751-484c-a5b5-779ec0a2e319
# ╟─e2b61dbe-c19c-4752-a9dc-b31a36aa508b
# ╠═23c3adfc-f3b1-47f6-9563-f2218be3040e
# ╟─6aa02b95-43cf-4103-91c1-85bb60d6ccfc
# ╠═d06f9cd8-01e5-4eb0-8cea-ffeeae16769a
# ╟─a9242aff-9cb3-4c7e-b58e-6a208c421ff4
# ╠═6fe80107-2bb0-49e2-846d-91ffbbbe4144
# ╟─e458d7c2-18b3-4ef8-a4d9-187874747cc8
# ╠═4ad3aa96-ed6a-44df-b980-f528da185ef3
# ╠═11e587f6-5a0b-43e0-85ac-82231f9c77f0
# ╟─af7237fa-c716-4ba8-b936-cc76cefcdc79
# ╠═104c85b0-aad7-4f9a-b5bd-5be90cafe8ae
# ╠═c45a169f-7136-4ae1-88f3-e76ee769a1e0
# ╟─3f1bd727-de2d-49e1-80ae-0c055674fe17
# ╟─8c633544-c157-487a-99aa-59b43700ba85
# ╠═37b386ca-8de7-4491-8863-e257b58dfa49
# ╟─65ff0367-ad17-425a-9118-1243fc46e9e9
# ╠═70697df3-0e88-41a9-823e-0a1e4b6081f7
# ╟─da6b4002-87c2-4a85-b204-d9a6cda0fa57
# ╠═45d4b1be-3e5c-48ed-acab-8b719f80ba9d
# ╠═345a66ca-d157-461e-a72f-3ffcb074529f
# ╠═5b5a980c-98ae-4652-9cde-0aaba6664ddc
# ╟─2ebd8e5b-9611-4200-a694-0f509158b1db
# ╟─9a77b952-8f8a-46f1-beb4-7e482edadf89
# ╠═9937be8d-3907-4cd2-8ac5-5c89bc1fa857
# ╠═7449b155-f7f3-4535-8e4a-38a172421dd4
# ╠═c2f65959-210e-4ba6-86de-1d5264e186d6
# ╠═4acf8ee4-ded6-4ef7-a75f-5dfa6512be13
# ╠═1d7e0dd7-52f4-4d29-986c-62fa1423a060
# ╠═51d21436-9495-414b-9230-57785a63408b
# ╠═7d002d40-23b0-4ec7-aa34-87b10251ce4d
# ╠═139dbae7-b1fd-437e-bed4-ab3327866dd4
# ╠═c73001b7-3356-426d-88ab-e7a49fc38ea7
# ╟─cedfb22b-d58c-4916-b935-7961ff4d78d6
# ╠═ca3b84a0-416d-4896-b6eb-f7215ecbc2fc
