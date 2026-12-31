### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 78c45ca0-9912-4b7c-8551-5b6901b34e13
using Pkg

# ╔═╡ 2d4b669c-8392-4a1d-953f-b2adad1a55f9
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 2a99e40a-1598-4c13-afd9-b0ad9368a504
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ bfc611e4-3ce3-4e86-8529-28307bff2b87
md" ## Chapter 3 - Computational tools."

# ╔═╡ 58d1ea61-f89d-4af0-bede-f2b83c421344
md" ##### Set page layout for notebook."

# ╔═╡ 5b9056e1-548d-4b19-bf51-5d3df123fa16
notebook_layout()

# ╔═╡ 1907a62e-48bb-47a4-8570-db97551a4363
md"
Sections 3.1 to 3.4 describe statistical programming environments, probabilistic programming and notation. Here they are Julia, DynamicHMC.jl (with the log densities written as plain Julia functions), and Pluto notebooks; the Stan programs of the book are shown next to their translations and run with CmdStan.jl at the end of the notebook, to compare the posteriors. This notebook follows Section 3.5, *A simple example of probabilistic programming*: the bioassay case study of the book (`bioassay/bioassay.R`, `bioassay0.stan` and `bioassay1.stan`), then exercises 3.1, 3.2 and 3.4.
"

# ╔═╡ 3ecc8fea-0c1c-49c9-8155-5794ec6c9530
md" ### 3.5 A simple example of probabilistic programming."

# ╔═╡ 807ebdba-7511-4b6d-b797-1ceea1c8bfec
md"
An experiment on 20 rats: five rats at each of four doses of a toxin (Racine-Poon et al. 1986, also in Section 2.8 of *Bayesian Data Analysis*). The model is a logistic regression for the probability of death,

``y_j \sim \text{binomial}(n_j, \text{logit}^{-1}(a + b x_j)), \quad j = 1, \ldots, 4.``
"

# ╔═╡ e856ac0c-fa8a-421d-a180-af05027a3d3c
bioassay = CSV.read(bw_datadir("bioassay", "bioassay.csv"), DataFrame)

# ╔═╡ 4b685acc-29ef-4a9c-8d16-581db3e74f9c
bioassay_data = (J = nrow(bioassay), x = bioassay.dose, N = bioassay.batch_size, y = bioassay.deaths);

# ╔═╡ a7eafb1f-8cb3-4cd6-b7a3-1370bc58812d
let
	f = Figure(; size = (700, 400))
	ax = Axis(f[1, 1]; xlabel = "Dose log(g/ml)", ylabel = "# of deaths")
	scatter!(ax, bioassay.dose, bioassay.deaths; color = :black, markersize = 14)
	f
end

# ╔═╡ 9aaaa169-4e13-4240-8585-f88d951ed57d
md" #### A first program, without priors."

# ╔═╡ aa9462d1-7ab0-45b5-989b-9dfa0e3de086
md"
In Stan, the bounds on the data document and check the inputs: Stan stops with an error if a count of deaths is negative or larger than the number of rats. `binomial_logit` combines the distribution and the inverse logit link in a numerically more stable computation; BayesianWorkflow.jl's `binomial_logit_lpmf` does the same in Julia.

The book compiles every model in *pedantic mode*, which catches common oversights. A Julia log density has no such compiler check; the stanc warnings of the Stan programs are shown in the comparison section at the end (`stanc_warnings` needs CmdStan).
"

# ╔═╡ 82bd5dd9-cbaf-4ed4-9176-91b7b97bd6c9
md"""###### The Stan model (`bioassay0.stan`):
```stan
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=0> N;
  array[J] int<lower=0, upper=N> y;
}
parameters {
  real a;
  real b;
}
model {
  y ~ binomial_logit(N, a + b * x);
}
```
###### The DynamicHMC translation. The checks of the data bounds become an assertion in the constructor; no prior statements means a flat prior on ``(a, b)``."""

# ╔═╡ c98b446f-0a5f-4163-a9bd-0c882fec843e
begin
	struct Bioassay0
		x::Vector{Float64}
		N::Vector{Int}
		y::Vector{Int}
		function Bioassay0(x, N, y)
			all(0 .<= y .<= N) || throw(ArgumentError("need 0 <= y <= N"))
			new(x, N, y)
		end
	end
	(m::Bioassay0)(θ) = sum(binomial_logit_lpmf(m.y[j], m.N[j], θ.a + θ.b * m.x[j]) for j in eachindex(m.y))
	t_bioassay0 = as((a = asℝ, b = asℝ))
end;

# ╔═╡ 1a2f0a95-a4be-45ac-aedc-0a39387bcc12
md"
No prior means a uniform, improper prior on ``(a, b)``. With these data the posterior is proper, and we can sample from it:
"

# ╔═╡ 72c38bd0-d293-4179-b95d-75a4acd22345
begin
	m_bioassay0 = Bioassay0(bioassay.dose, bioassay.batch_size, bioassay.deaths)
	r_bioassay0 = dhmc_sample(m_bioassay0, t_bioassay0; rng = Xoshiro(1))
	post0 = posterior_df(r_bioassay0)
	dhmc_summary(r_bioassay0)
end

# ╔═╡ 5ab9014c-eee3-4b0a-b57f-dc71988c34d7
md" #### Adding prior information."

# ╔═╡ b7fdad4b-e95a-4d16-b5d9-abb93e3385fa
md"
``x`` is the log dose, so a slope ``b`` shifts the log odds of death by ``b`` when the dose is multiplied by ``e \approx 2.7``. What do slopes of 1 and 10 mean on the probability scale? And how extreme is a value of ``\pm 10`` for the intercept, the log odds of death at ``x = 0`` (1 g/ml, near the middle of the data)?
"

# ╔═╡ 0145f870-0755-4a8c-a4a7-17a0ea613faa
DataFrame(
	quantity = ["b = 1: Pr(death) from logit⁻¹(-0.5) to logit⁻¹(0.5)",
		"b = 10: Pr(death) from logit⁻¹(-5) to logit⁻¹(5)",
		"a = ±10: Pr(death) at x = 0"],
	from = [logistic(-0.5), logistic(-5), logistic(-10)],
	to = [logistic(0.5), logistic(5), logistic(10)])

# ╔═╡ 8b64b16a-1be1-4e1f-a1a5-6199f8dd6a23
md"
A slope of 1 is plausible for a toxin; a slope of 10 is at the edge of plausibility. So the book uses ``a, b \sim \text{normal}(0, 5)``, a soft constraint keeping ``|b|`` mostly below 10, and constrains ``b`` to be positive, as the probability of death should increase with the dose of a toxin. That also makes the LD50 below well defined.
"

# ╔═╡ 6af18023-319c-48b3-acea-5f40428fb2bc
md"""###### The Stan model (`bioassay1.stan`):
```stan
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=0> N;
  array[J] int<lower=0, upper=N> y;
}
parameters {
  real a;
  real<lower=0> b;
}
model {
  {a, b} ~ normal(0, 5);
  y ~ binomial_logit(N, a + b * x);
}
```
###### The DynamicHMC translation, with the data of `Bioassay0`. `<lower=0>` on `b` becomes `asℝ₊`; Stan drops the constant of the truncated prior on `b`, which does not change the posterior."""

# ╔═╡ 1ba73437-89d8-4ffc-a377-a6cf8c0dcdae
begin
	struct Bioassay1
		x::Vector{Float64}
		N::Vector{Int}
		y::Vector{Int}
	end
	(m::Bioassay1)(θ) = logpdf(Normal(0, 5), θ.a) + logpdf(Normal(0, 5), θ.b) +
		sum(binomial_logit_lpmf(m.y[j], m.N[j], θ.a + θ.b * m.x[j]) for j in eachindex(m.y))
	t_bioassay1 = as((a = asℝ, b = asℝ₊))
end;

# ╔═╡ b10d10f6-97e9-435d-8668-2f06f32821c8
md" #### Printing and graphing the fitted model."

# ╔═╡ 0326e876-dbb1-41da-bd8e-2593a4f699ad
begin
	m_bioassay1 = Bioassay1(bioassay.dose, bioassay.batch_size, bioassay.deaths)
	r_bioassay1 = dhmc_sample(m_bioassay1, t_bioassay1; rng = Xoshiro(1))
	dhmc_summary(r_bioassay1)
end

# ╔═╡ 57c75e4e-5cc1-4c9b-90ce-c9eae5b021d4
md"
The book's summary is ``a``: mean 0.64, sd 0.76, and ``b``: mean 6.50, sd 2.52. The values differ a little from run to run. Before using the draws, check that the sampler explored the posterior well: ``\widehat{R}`` below 1.01 and bulk and tail effective sample sizes above 400, and no divergent transitions. The CmdStan notebook shows Stan's `lp__` and CmdStan's diagnostics; here `tree_summary` gives DynamicHMC's tree statistics (acceptance rate, tree depth, divergences) and `draws_summary` the R̂, ESS and MCSE:
"

# ╔═╡ 15b357e6-7e13-4a61-8977-1f0a61d52299
tree_summary(r_bioassay1)

# ╔═╡ 09dcba25-c78d-45ba-b2d6-91a4dd8e9c29
DataFrame(map(["a", "b"]) do p
	s = draws_summary(draws_matrix(r_bioassay1, p))
	(parameter = p, mean = s.mean, sd = s.sd, rhat = s.rhat, ess_bulk = s.ess_bulk,
		ess_tail = s.ess_tail, mcse_mean = s.mcse_mean)
end)

# ╔═╡ ab0db6c4-b886-4505-aa4b-9f54e1a225ce
post1 = posterior_df(r_bioassay1);

# ╔═╡ 72460356-24a2-45c2-b360-c8f423328e9a
md" #### Figure 3.1: the data, 20 posterior draws of the curve and the curve at the posterior mean."

# ╔═╡ 02829225-f5db-415f-bb2b-5cbea5093eae
let
	xs = range(-1, 1; length = 100)
	f = Figure(; size = (700, 450))
	ax = Axis(f[1, 1]; xlabel = "Dose log(g/ml)", ylabel = "Pr(death)")
	Random.seed!(1)
	for s in rand(1:nrow(post1), 20)
		lines!(ax, xs, logistic.(post1.a[s] .+ post1.b[s] .* xs); color = (:red, 0.5), linewidth = 1)
	end
	lines!(ax, xs, logistic.(mean(post1.a) .+ mean(post1.b) .* xs); color = :blue, linewidth = 3)
	scatter!(ax, bioassay.dose, bioassay.deaths ./ bioassay.batch_size; color = :black, markersize = 14)
	f
end

# ╔═╡ fa20a505-02d6-484f-9c07-8df049393b41
md" #### Derived quantities: the LD50."

# ╔═╡ 8d63eac7-214e-41fb-a071-b4b9f3be662b
md"
The lethal dose 50% (LD50) is the dose with a probability of death of 0.5: ``\text{logit}^{-1}(a + b x) = 0.5`` gives ``x_\text{LD50} = -a/b``. Posterior draws of any function of the parameters come from applying the function to the draws.
"

# ╔═╡ 9f58b62f-50b4-4332-a1f9-a4f42d64f8c0
begin
	post1.LD50_log_g_ml = -post1.a ./ post1.b
	post1.LD50_mg_ml = 1000 .* exp.(post1.LD50_log_g_ml)
	model_summary(post1, [:LD50_log_g_ml, :LD50_mg_ml])
end

# ╔═╡ 720c49c3-435c-4d07-b96f-e69f69d799d5
md"
The book reports a mean of -0.083 and a 90% interval of (-0.277, 0.146) for the LD50 on the log scale.

The 1983 Swiss poison regulation puts substances in hazard categories by their LD50 in mg/ml: category 3 below 500, category 4 from 500 to 2000, category 5 above 2000.
"

# ╔═╡ f6239b45-5454-41ba-a84e-0079db39f48b
(pr_category_3 = mean(post1.LD50_mg_ml .< 500),
 pr_category_4 = mean(500 .<= post1.LD50_mg_ml .< 2000),
 pr_category_5 = mean(post1.LD50_mg_ml .>= 2000))

# ╔═╡ ff58e6b7-e21b-4b1a-858a-acfd95982179
md" #### Figure 3.2: quantile dot plot of the LD50 with the category boundaries."

# ╔═╡ 4ba074c6-bd37-4d5f-a851-9135c7455511
md"
A quantile dot plot shows 100 quantiles of the posterior as dots, stacked in bins; each dot is a 1% chance.
"

# ╔═╡ 5691dd56-c894-4647-ae40-381b2a9de7cf
let
	q = log10.(quantile(post1.LD50_mg_ml, ((1:100) .- 0.5) ./ 100))
	width = 0.012                                  # bin width in log10 units
	bins = round.(Int, q ./ width)
	xs, ys = Float64[], Float64[]
	for b in unique(bins)
		k = count(==(b), bins)
		append!(xs, fill(b * width, k)); append!(ys, 1:k)
	end
	f = Figure(; size = (900, 350))
	ax = Axis(f[1, 1]; xlabel = "LD50 mg/ml", xticks = (log10.([500, 1000, 2000]), ["500", "1000", "2000"]))
	hideydecorations!(ax); hidespines!(ax, :l, :r, :t)
	xlims!(ax, log10(375), log10(2700)); ylims!(ax, 0, maximum(ys) + 3)
	vlines!(ax, log10.([500, 2000]); color = (:black, 0.2))
	scatter!(ax, xs, ys; color = :grey30, markersize = 9)
	for (x, label) in [(log10(500) - 0.02, "Category 3"), (log10(1000), "Category 4"), (log10(2000) + 0.02, "Category 5")]
		text!(ax, x, maximum(ys) + 1.5; text = label, align = (x < log10(500) ? :right : x > log10(2000) ? :left : :center, :center))
	end
	f
end

# ╔═╡ a5b2b7a3-90a6-4758-8174-225bdf776cad
md"
We can be confident that the toxin belongs to category 4, so no further experiments are needed for its classification.
"

# ╔═╡ 0774a81b-b91b-4d1e-9829-5cf3a0d7118c
md" #### A centered predictor, as brms does."

# ╔═╡ e73b191e-0097-439e-80cd-0b594585a892
md"
The book also fits the model with brms, which centers the predictors and puts the prior on the intercept at the average dose. This removes the posterior correlation between intercept and slope, which makes sampling more efficient.
"

# ╔═╡ ba344b67-7add-47d7-a0f6-62b7a20ee647
md"""###### The same model in Stan (`stan_bioassay1c`):
```stan
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=0> N;
  array[J] int<lower=0, upper=N> y;
}
transformed data {
  real x_mean = mean(x);
  vector[J] x_c = x - x_mean;
}
parameters {
  real a_c;
  real<lower=0> b;
}
model {
  a_c ~ normal(0, 5);
  b ~ normal(0, 5);
  y ~ binomial_logit(N, a_c + b * x_c);
}
generated quantities {
  real a = a_c - b * x_mean;
}
```
###### The DynamicHMC translation: the `transformed data` are computed in the constructor, the generated quantity `a` from the draws."""

# ╔═╡ 9f3ee907-d405-41ef-bb9e-bf20be50d97d
begin
	struct Bioassay1c
		x_mean::Float64
		x_c::Vector{Float64}
		N::Vector{Int}
		y::Vector{Int}
	end
	Bioassay1c(x, N, y) = Bioassay1c(mean(x), x .- mean(x), N, y)
	(m::Bioassay1c)(θ) = logpdf(Normal(0, 5), θ.a_c) + logpdf(Normal(0, 5), θ.b) +
		sum(binomial_logit_lpmf(m.y[j], m.N[j], θ.a_c + θ.b * m.x_c[j]) for j in eachindex(m.y))
	t_bioassay1c = as((a_c = asℝ, b = asℝ₊))
end;

# ╔═╡ b9eb5e77-6b57-4e70-b5a5-5c99ddf89c23
begin
	m_bioassay1c = Bioassay1c(bioassay.dose, bioassay.batch_size, bioassay.deaths)
	r_bioassay1c = dhmc_sample(m_bioassay1c, t_bioassay1c; rng = Xoshiro(1))
	post1c = posterior_df(r_bioassay1c)
	post1c.a = post1c.a_c .- post1c.b .* m_bioassay1c.x_mean
	dhmc_summary(post1c)
end

# ╔═╡ c0638d7d-37b1-4b0c-95e8-ba1fccd469a9
md"
The book's brms results are an intercept of 0.61 (sd 0.79) and a slope of 6.37 (sd 2.58), close to the model above. The prior is now on ``a_c`` rather than ``a``, so the two models are not identical. The posterior correlation between intercept and slope:
"

# ╔═╡ 29713db6-36c6-4390-87e8-6f39af71da81
(uncentered = cor(post1.a, post1.b), centered = cor(post1c.a_c, post1c.b))

# ╔═╡ 567db57b-7409-4445-a9cf-ba9a231c9523
md" ### Exercise 3.4: fitting the model to simulated data."

# ╔═╡ 665a4f4f-0a68-44fa-85ec-11c93ea22147
md"
The book's next step, not shown in Section 3.5, is to check the computation by fitting the model to data simulated from it. Here we simulate 100 datasets with the same doses and batch sizes, from ``a = 0.6`` and ``b = 6.5`` (close to the posterior means), fit the model to each, and check how often the 90% posterior intervals contain these values. A single fit tells us little; the coverage over many fits tells us whether the inference is calibrated (for parameters drawn from the prior it would be exactly 90%, see Chapter 14). The simulated datasets are those of the CmdStan notebook (same random number generator and seed); the fits use DynamicHMC.jl with seed `k` for fit `k`, so the coverage can differ by a fit or two.
"

# ╔═╡ 2996081f-21d8-4a2f-8dd1-d8835abb6a04
sim_check = let
	rng = Xoshiro(34)
	a_true, b_true = 0.6, 6.5
	p = logistic.(a_true .+ b_true .* bioassay.dose)
	rows = map(1:100) do k
		y_sim = rand.(rng, Binomial.(bioassay.batch_size, p))
		m = Bioassay1(bioassay.dose, bioassay.batch_size, y_sim)
		post = posterior_df(dhmc_sample(m, t_bioassay1; rng = Xoshiro(k)))
		(a_in = quantile(post.a, 0.05) <= a_true <= quantile(post.a, 0.95),
		 b_in = quantile(post.b, 0.05) <= b_true <= quantile(post.b, 0.95),
		 b_median = median(post.b))
	end
	DataFrame(rows)
end;

# ╔═╡ 8346e558-3d1f-47c3-8b75-0717fe1c0d1a
(coverage_a = mean(sim_check.a_in), coverage_b = mean(sim_check.b_in),
 median_of_b_medians = median(sim_check.b_median))

# ╔═╡ 7bf0feb1-0e5d-47e3-9de0-ade8089ef924
md" ### Exercises 3.1 and 3.2: the random allocation game."

# ╔═╡ 15c3244f-38f0-49f2-bf68-bb7cfe4aa449
md"
Each participant rolls a die in private and wins a prize on a 4, 5 or 6. Of 171 participants, 111 claim the prize. An honest participant claims with probability 1/2, a dishonest one always claims. With a proportion ``p`` of honest participants, the probability of a claim is ``\theta = p/2 + (1 - p) = 1 - p/2``. With a uniform prior on ``p``:
"

# ╔═╡ 2646dc76-8c11-4c21-83d6-139fb1a0806d
md"""###### The Stan model (`stan_honesty`):
```stan
data {
  int<lower=0> n;
  int<lower=0, upper=n> y;
  int<lower=0> n_next;
}
parameters {
  real<lower=0, upper=1> p;
}
model {
  p ~ uniform(0, 1);
  y ~ binomial(n, 1 - p / 2);
}
generated quantities {
  int y_next = binomial_rng(n_next, 1 - p / 2);
}
```
###### The DynamicHMC translation. `<lower=0, upper=1>` becomes `as𝕀`, and the uniform prior is constant on it. `check_args = false` lets `Binomial` accept a probability that rounds to 1 during warmup (the step is then rejected, as in Stan). The generated quantity `y_next` is drawn from the posterior draws with a seeded random number generator."""

# ╔═╡ 6c0004b2-cdf7-42e1-93b7-9e3eafee0bc3
begin
	struct Honesty
		n::Int
		y::Int
	end
	(m::Honesty)(θ) = logpdf(Uniform(0, 1), θ.p) + logpdf(Binomial(m.n, 1 - θ.p / 2; check_args = false), m.y)
	t_honesty = as((p = as𝕀,))
end;

# ╔═╡ 44d3023f-5982-47d6-aed3-f703a89be850
begin
	honesty_data = (n = 171, y = 111, n_next = 10)
	r_honesty = dhmc_sample(Honesty(honesty_data.n, honesty_data.y), t_honesty; rng = Xoshiro(1))
	post_honesty = posterior_df(r_honesty)
	post_honesty.y_next = let rng = Xoshiro(2)
		[rand(rng, Binomial(honesty_data.n_next, 1 - p / 2)) for p in post_honesty.p]
	end
	dhmc_summary(post_honesty)
end

# ╔═╡ 0fc8b27e-9b8c-48dc-b374-414d1537e6cb
md"
Exercise 3.2 asks to compare with a grid approximation, evaluating the posterior at ``p = 0, 0.01, \ldots, 1``:
"

# ╔═╡ fc76eece-a689-4f0d-8e82-4128ef60837b
grid_honesty = let
	p = 0:0.01:1
	logpost = logpdf.(Binomial.(171, 1 .- p ./ 2), 111)
	w = exp.(logpost .- maximum(logpost)); w ./= sum(w)
	(p = collect(p), w = w)
end;

# ╔═╡ 43966bce-c5ce-4983-b6c7-dbe90d0f439f
let
	gm = sum(grid_honesty.p .* grid_honesty.w)
	gsd = sqrt(sum((grid_honesty.p .- gm) .^ 2 .* grid_honesty.w))
	cdf = cumsum(grid_honesty.w)
	gq(q) = grid_honesty.p[findfirst(>=(q), cdf)]
	mcse = mcse_mean(draws_matrix(r_honesty, "p"))
	DataFrame(method = ["DynamicHMC (NUTS)", "grid"],
		mean = [mean(post_honesty.p), gm], sd = [std(post_honesty.p), gsd],
		q05 = [quantile(post_honesty.p, 0.05), gq(0.05)], q95 = [quantile(post_honesty.p, 0.95), gq(0.95)],
		mcse_of_mean = [mcse, missing])
end

# ╔═╡ 64457a60-1bfa-4ffb-91ba-777ba6b9459c
md"
The two means differ by about the Monte Carlo standard error of the NUTS estimate (the grid also has a discretization error of its own). The posterior predictive distribution of the number of claims among the next 10 participants (exercise 3.1(b)) comes from the generated quantity `y_next`:
"

# ╔═╡ 83343071-942b-4b42-9b17-8092502cae45
let
	f = Figure(; size = (700, 400))
	ax = Axis(f[1, 1]; xlabel = "Prize claims among the next 10 participants", ylabel = "Probability", xticks = 0:10)
	counts = [mean(post_honesty.y_next .== k) for k in 0:10]
	barplot!(ax, 0:10, counts; color = :grey60)
	f
end

# ╔═╡ 6e1ee449-82ef-4bc1-9db5-c11a09ab320a
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl with the same data and seeds, and both posteriors side by side (for `bioassay1c` also the generated `a`, for `honesty` also `y_next`). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 42472c85-4763-4048-a6f1-a7e7bbf407af
stan_bioassay0 = "
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=0> N;
  array[J] int<lower=0, upper=N> y;
}
parameters {
  real a;
  real b;
}
model {
  y ~ binomial_logit(N, a + b * x);
}
";

# ╔═╡ dc027329-6c4d-4520-a145-fe3109990cbe
stan_bioassay1 = "
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=0> N;
  array[J] int<lower=0, upper=N> y;
}
parameters {
  real a;
  real<lower=0> b;
}
model {
  {a, b} ~ normal(0, 5);
  y ~ binomial_logit(N, a + b * x);
}
";

# ╔═╡ 772d55ca-2991-4ac1-93fa-c6734a6b8ba7
stan_bioassay1c = "
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=0> N;
  array[J] int<lower=0, upper=N> y;
}
transformed data {
  real x_mean = mean(x);
  vector[J] x_c = x - x_mean;
}
parameters {
  real a_c;
  real<lower=0> b;
}
model {
  a_c ~ normal(0, 5);
  b ~ normal(0, 5);
  y ~ binomial_logit(N, a_c + b * x_c);
}
generated quantities {
  real a = a_c - b * x_mean;
}
";

# ╔═╡ 65fe10a7-5c5a-4a3b-be5a-1328c1e7bd91
stan_honesty = "
data {
  int<lower=0> n;
  int<lower=0, upper=n> y;
  int<lower=0> n_next;
}
parameters {
  real<lower=0, upper=1> p;
}
model {
  p ~ uniform(0, 1);
  y ~ binomial(n, 1 - p / 2);
}
generated quantities {
  int y_next = binomial_rng(n_next, 1 - p / 2);
}
";

# ╔═╡ da7bf4fa-f41f-499f-a2fa-8be952d41bfc
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ a57efb57-709f-4b80-92ad-d235df71aa59
if compare_stan
	using CmdStan
end

# ╔═╡ 6ca17807-7529-4f25-9d71-7d55da537d50
md"
###### The pedantic-mode warnings of stanc (Section 3.5): for `bioassay0` it warns about the missing priors, `bioassay1` has none.
"

# ╔═╡ 2cd4cb02-1598-4f8a-ad21-04c2daa352fb
if compare_stan
	Base.Text(stanc_warnings(stan_bioassay0))
end

# ╔═╡ a5c84ecc-76cb-4cfd-8be6-bf0e32f0a8ce
if compare_stan
	Base.Text(isempty(stanc_warnings(stan_bioassay1)) ? "No pedantic warnings." : stanc_warnings(stan_bioassay1))
end

# ╔═╡ 2b15c30e-efe2-4b2e-bc2f-a79fce8322d2
if compare_stan
	res_bioassay0 = compare_with_stan("bioassay0", stan_bioassay0, bioassay_data, post0; seed = 1)
	res_bioassay1 = compare_with_stan("bioassay1", stan_bioassay1, bioassay_data,
		select(post1, :a, :b); seed = 1)
	res_bioassay1c = compare_with_stan("bioassay1c", stan_bioassay1c, bioassay_data, post1c; seed = 1)
	res_honesty = compare_with_stan("honesty", stan_honesty, honesty_data, post_honesty; seed = 1)
	stan_comparison = vcat(res_bioassay0.comparison, res_bioassay1.comparison,
		res_bioassay1c.comparison, res_honesty.comparison; cols = :union)
end

# ╔═╡ 9e6c2a05-1256-4f86-b51e-5f0bc9091be2
md"
###### Elapsed times in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, the number to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"

# ╔═╡ a0652515-d448-4edb-ba55-3e090730df72
if compare_stan
	stan_timing = DataFrame([res_bioassay0.timing, res_bioassay1.timing, res_bioassay1c.timing, res_honesty.timing])
end

# ╔═╡ Cell order:
# ╠═78c45ca0-9912-4b7c-8551-5b6901b34e13
# ╠═2d4b669c-8392-4a1d-953f-b2adad1a55f9
# ╠═2a99e40a-1598-4c13-afd9-b0ad9368a504
# ╟─bfc611e4-3ce3-4e86-8529-28307bff2b87
# ╟─58d1ea61-f89d-4af0-bede-f2b83c421344
# ╠═5b9056e1-548d-4b19-bf51-5d3df123fa16
# ╟─1907a62e-48bb-47a4-8570-db97551a4363
# ╟─3ecc8fea-0c1c-49c9-8155-5794ec6c9530
# ╟─807ebdba-7511-4b6d-b797-1ceea1c8bfec
# ╠═e856ac0c-fa8a-421d-a180-af05027a3d3c
# ╠═4b685acc-29ef-4a9c-8d16-581db3e74f9c
# ╠═a7eafb1f-8cb3-4cd6-b7a3-1370bc58812d
# ╟─9aaaa169-4e13-4240-8585-f88d951ed57d
# ╟─aa9462d1-7ab0-45b5-989b-9dfa0e3de086
# ╟─82bd5dd9-cbaf-4ed4-9176-91b7b97bd6c9
# ╠═c98b446f-0a5f-4163-a9bd-0c882fec843e
# ╟─1a2f0a95-a4be-45ac-aedc-0a39387bcc12
# ╠═72c38bd0-d293-4179-b95d-75a4acd22345
# ╟─5ab9014c-eee3-4b0a-b57f-dc71988c34d7
# ╟─b7fdad4b-e95a-4d16-b5d9-abb93e3385fa
# ╠═0145f870-0755-4a8c-a4a7-17a0ea613faa
# ╟─8b64b16a-1be1-4e1f-a1a5-6199f8dd6a23
# ╟─6af18023-319c-48b3-acea-5f40428fb2bc
# ╠═1ba73437-89d8-4ffc-a377-a6cf8c0dcdae
# ╟─b10d10f6-97e9-435d-8668-2f06f32821c8
# ╠═0326e876-dbb1-41da-bd8e-2593a4f699ad
# ╟─57c75e4e-5cc1-4c9b-90ce-c9eae5b021d4
# ╠═15b357e6-7e13-4a61-8977-1f0a61d52299
# ╠═09dcba25-c78d-45ba-b2d6-91a4dd8e9c29
# ╠═ab0db6c4-b886-4505-aa4b-9f54e1a225ce
# ╟─72460356-24a2-45c2-b360-c8f423328e9a
# ╠═02829225-f5db-415f-bb2b-5cbea5093eae
# ╟─fa20a505-02d6-484f-9c07-8df049393b41
# ╟─8d63eac7-214e-41fb-a071-b4b9f3be662b
# ╠═9f58b62f-50b4-4332-a1f9-a4f42d64f8c0
# ╟─720c49c3-435c-4d07-b96f-e69f69d799d5
# ╠═f6239b45-5454-41ba-a84e-0079db39f48b
# ╟─ff58e6b7-e21b-4b1a-858a-acfd95982179
# ╟─4ba074c6-bd37-4d5f-a851-9135c7455511
# ╠═5691dd56-c894-4647-ae40-381b2a9de7cf
# ╟─a5b2b7a3-90a6-4758-8174-225bdf776cad
# ╟─0774a81b-b91b-4d1e-9829-5cf3a0d7118c
# ╟─e73b191e-0097-439e-80cd-0b594585a892
# ╟─ba344b67-7add-47d7-a0f6-62b7a20ee647
# ╠═9f3ee907-d405-41ef-bb9e-bf20be50d97d
# ╠═b9eb5e77-6b57-4e70-b5a5-5c99ddf89c23
# ╟─c0638d7d-37b1-4b0c-95e8-ba1fccd469a9
# ╠═29713db6-36c6-4390-87e8-6f39af71da81
# ╟─567db57b-7409-4445-a9cf-ba9a231c9523
# ╟─665a4f4f-0a68-44fa-85ec-11c93ea22147
# ╠═2996081f-21d8-4a2f-8dd1-d8835abb6a04
# ╠═8346e558-3d1f-47c3-8b75-0717fe1c0d1a
# ╟─7bf0feb1-0e5d-47e3-9de0-ade8089ef924
# ╟─15c3244f-38f0-49f2-bf68-bb7cfe4aa449
# ╟─2646dc76-8c11-4c21-83d6-139fb1a0806d
# ╠═6c0004b2-cdf7-42e1-93b7-9e3eafee0bc3
# ╠═44d3023f-5982-47d6-aed3-f703a89be850
# ╟─0fc8b27e-9b8c-48dc-b374-414d1537e6cb
# ╠═fc76eece-a689-4f0d-8e82-4128ef60837b
# ╠═43966bce-c5ce-4983-b6c7-dbe90d0f439f
# ╟─64457a60-1bfa-4ffb-91ba-777ba6b9459c
# ╠═83343071-942b-4b42-9b17-8092502cae45
# ╟─6e1ee449-82ef-4bc1-9db5-c11a09ab320a
# ╠═42472c85-4763-4048-a6f1-a7e7bbf407af
# ╠═dc027329-6c4d-4520-a145-fe3109990cbe
# ╠═772d55ca-2991-4ac1-93fa-c6734a6b8ba7
# ╠═65fe10a7-5c5a-4a3b-be5a-1328c1e7bd91
# ╠═da7bf4fa-f41f-499f-a2fa-8be952d41bfc
# ╠═a57efb57-709f-4b80-92ad-d235df71aa59
# ╟─6ca17807-7529-4f25-9d71-7d55da537d50
# ╠═2cd4cb02-1598-4f8a-ad21-04c2daa352fb
# ╠═a5c84ecc-76cb-4cfd-8be6-bf0e32f0a8ce
# ╠═2b15c30e-efe2-4b2e-bc2f-a79fce8322d2
# ╟─9e6c2a05-1256-4f86-b51e-5f0bc9091be2
# ╠═a0652515-d448-4edb-ba55-3e090730df72
