### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 72e4a83a-4e90-456e-8b6c-fd51f50fa4e2
using Pkg

# ╔═╡ c0a7ff72-eafc-4693-b0e4-4b3521e6d70a
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ fd1e7fd8-b5be-4552-a41d-87dabead3a08
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ d27332ca-fefb-46aa-8268-0736599421ec
md" ## Chapter 19.5 - Building up to a hierarchical model, coronavirus testing: extensions of the model, MRP."

# ╔═╡ 8986c4b5-a657-4673-9b51-a1f0eba5d38b
md" ##### Set page layout for notebook."

# ╔═╡ 535ecc5f-1255-4bf7-bcba-b16dbd9e7ef1
notebook_layout()

# ╔═╡ 56cec4ea-9600-40af-8677-997bacc29fce
md"""
Section 19.5 of the book: multilevel regression and poststratification (MRP) to adjust for differences between the sample and the population of Santa Clara County, with prevalence varying by sex, ethnicity, age and zip code. The individual data are not available, so, as in the book, the model is fitted to simulated data to check that it runs.

The Stan program of the CmdStan notebook is translated to DynamicHMC.jl; the Stan program itself runs in the comparison section at the end of the notebook.
"""

# ╔═╡ 3e68cd4d-2115-4a2a-9436-4367bae0a235
# shortest posterior interval (Liu, Gelman and Zheng 2015), optionally including bounds of the parameter space
function spin(x; lower = nothing, upper = nothing, conf = 0.95)
	x = sort(vec(x))
	lower === nothing || (x = [lower; x])
	upper === nothing || (x = [x; upper])
	n = length(x)
	gap = round(Int, conf * n)
	width = x[(gap + 1):n] .- x[1:(n - gap)]
	i = argmin(width)
	(x[i], x[i + gap])
end;

# ╔═╡ ad985647-1aeb-4a2c-a441-1c0ba2738b3c
begin
	"""
	    add_affine!(post, name, raw, n; offset = 0.0, multiplier = 1.0)

	Stan's `vector<offset = mu, multiplier = sigma>[n] x`: adds the columns `x.1`, …, `x.n`,
	`x = offset + multiplier * x_raw`, to the draws `post`. `offset` and `multiplier` are
	numbers or the names of columns of `post`.
	"""
	function add_affine!(post, name, raw, n; offset = 0.0, multiplier = 1.0)
		col(v) = v isa AbstractString ? post[!, v] : v
		for i in 1:n
			post[!, "$name.$i"] = col(offset) .+ col(multiplier) .* post[!, "$raw.$i"]
		end
		post
	end

	"""
	    divergences(r::DHMCResult)

	The number of divergent transitions of all chains.
	"""
	divergences(r::DHMCResult) = count(ts -> DynamicHMC.is_divergent(ts.termination),
		reduce(vcat, [c.tree_statistics for c in r.chains]))
end;

# ╔═╡ 25f10028-ba23-4b9a-bf74-4e9f972992bb
md"
``\pi_i = \text{logit}^{-1}(\beta_1 + \beta_2\, \text{male}_i + \beta_3\, x^{\text{zip}}_{\text{zip}[i]} + \alpha^{\text{eth}}_{\text{eth}[i]} + \alpha^{\text{age}}_{\text{age}[i]} + \alpha^{\text{zip}}_{\text{zip}[i]})``, with ``\text{normal}^+(0, 0.5)`` priors on the scales of the varying intercepts, a unit logistic prior on the centered intercept, ``\beta_2 \sim \text{normal}(0, 0.5)`` and ``\beta_3 \sim \text{normal}(0, 0.5 / s_{\text{zip}})``, and the hierarchical specificity and sensitivity model with ``\tau = 0.3``. The population prevalence is ``p_{\text{avg}} = \sum_j N_j \pi_j / \sum_j N_j`` over the ``2 \times 4 \times 4 \times 58`` poststratification cells.
"

# ╔═╡ 39da9997-bf78-4d2d-96e3-8a3a6544b22b
md"""###### The Stan model of the CmdStan notebook (`stan_santa_clara_mrp`):
```stan
data {
  int<lower = 0> N;  // number of tests in the sample (3330 for Santa Clara)
  array[N] int<lower = 0, upper = 1> y;  // 1 if positive, 0 if negative
  vector<lower = 0, upper = 1>[N] male;  // 0 if female, 1 if male
  array[N] int<lower = 1, upper = 4> eth;  // 1=white, 2=asian, 3=hispanic, 4=other
  array[N] int<lower = 1, upper = 4> age;  // 1=0-4, 2=5-18, 3=19-64, 4=65+
  int<lower = 0> N_zip;  // number of zip codes (58 in this case)
  array[N] int<lower = 1, upper = N_zip> zip;  // zip codes 1 through 58
  vector[N_zip] x_zip;  // predictors at the zip code level
  int<lower = 0> J_spec;
  array[J_spec] int<lower = 0> y_spec;
  array[J_spec] int<lower = 0> n_spec;
  int<lower = 0> J_sens;
  array[J_sens] int<lower = 0> y_sens;
  array[J_sens] int<lower = 0> n_sens;
  int<lower = 0> J;  // number of population cells, J = 2*4*4*58
  vector<lower = 0>[J] N_pop;  // population sizes for poststratification
  real<lower = 0> coef_prior_scale;
  real<lower = 0> logit_spec_prior_scale;
  real<lower = 0> logit_sens_prior_scale;
}
parameters {
  real mu_logit_spec;
  real mu_logit_sens;
  real<lower = 0> sigma_logit_spec;
  real<lower = 0> sigma_logit_sens;
  vector<offset = mu_logit_spec, multiplier = sigma_logit_spec>[J_spec] logit_spec;
  vector<offset = mu_logit_sens, multiplier = sigma_logit_sens>[J_sens] logit_sens;
  vector[3] b;  // intercept, coef for male, and coef for x_zip
  real<lower = 0> sigma_eth;
  real<lower = 0> sigma_age;
  real<lower = 0> sigma_zip;
  vector<multiplier = sigma_eth>[4] a_eth;  // varying intercepts for ethnicity
  vector<multiplier = sigma_age>[4] a_age;  // varying intercepts for age category
  vector<multiplier = sigma_zip>[N_zip] a_zip;  // varying intercepts for zip code
}
transformed parameters {
  vector[J_spec] spec = inv_logit(logit_spec);
  vector[J_sens] sens = inv_logit(logit_sens);
}
model {
  vector[N] p = inv_logit(b[1]
                          + b[2] * male
                          + b[3] * x_zip[zip]
                          + a_eth[eth]
                          + a_age[age]
                          + a_zip[zip]);
  vector[N] p_sample = p * sens[1] + (1 - p) * (1 - spec[1]);
  y ~ bernoulli(p_sample);
  y_spec ~ binomial(n_spec, spec);
  y_sens ~ binomial(n_sens, sens);
  logit_spec ~ normal(mu_logit_spec, sigma_logit_spec);
  logit_sens ~ normal(mu_logit_sens, sigma_logit_sens);
  sigma_logit_spec ~ normal(0, logit_spec_prior_scale);
  sigma_logit_sens ~ normal(0, logit_sens_prior_scale);
  mu_logit_spec ~ normal(4, 2);  // weak prior on mean of distribution of spec
  mu_logit_sens ~ normal(4, 2);  // weak prior on mean of distribution of sens
  a_eth ~ normal(0, sigma_eth);
  a_age ~ normal(0, sigma_age);
  a_zip ~ normal(0, sigma_zip);
  // prior on centered intercept
  b[1] + b[2] * mean(male) + b[3] * mean(x_zip[zip]) ~ logistic(0, 1);
  b[2] ~ normal(0, coef_prior_scale);
  b[3] ~ normal(0, coef_prior_scale / sd(x_zip[zip]));  // prior on scaled coef
  sigma_eth ~ normal(0, coef_prior_scale);
  sigma_age ~ normal(0, coef_prior_scale);
  sigma_zip ~ normal(0, coef_prior_scale);
}
generated quantities {
  real p_avg;
  vector[J] p_pop;  // population prevalence in the J poststratification cells
  int count;
  count = 1;
  for (i_zip in 1:N_zip) {
    for (i_age in 1:4) {
      for (i_eth in 1:4) {
        for (i_male in 0:1) {
          p_pop[count] = inv_logit(b[1]
                                   + b[2] * i_male
                                   + b[3] * x_zip[i_zip]
                                   + a_eth[i_eth]
                                   + a_age[i_age]
                                   + a_zip[i_zip]);
          count += 1;
        }
      }
    }
  }
  p_avg = sum(N_pop .* p_pop) / sum(N_pop);
}
```
###### The DynamicHMC translation: the `offset`/`multiplier` vectors (`logit_spec`, `logit_sens`) and the `multiplier` vectors (`a_eth`, `a_age`, `a_zip`) are sampled as `*_raw` vectors with a normal(0, 1) prior (Stan's unconstrained scale, see notebook 19.02). The prior on the centered intercept is on an affine function of `b`, as in Stan (no Jacobian needed). `x_zip[zip]`, its mean and its sd (Stan's `sd` divides by ``N - 1``, as Julia's `std`) are computed once, in the constructor, as are `mean(male)`. The model has 94 parameters and 3330 observations; the log density is written with vectors and sampled with `ad = :ReverseDiff` (a compiled tape: no branches that depend on the parameters). The generated quantities `p_pop` and `p_avg` are computed from the draws by `mrp_p_pop`.
"""

# ╔═╡ 9c28c561-568e-4e6e-9d45-c04de5882064
begin
	struct MRP
		y::Vector{Int}
		male::Vector{Float64}
		eth::Vector{Int}
		age::Vector{Int}
		zip::Vector{Int}
		x_zip::Vector{Float64}
		x_zip_i::Vector{Float64}      # x_zip[zip]
		mean_male::Float64
		mean_x_zip_i::Float64
		sd_x_zip_i::Float64
		y_spec::Vector{Int}
		n_spec::Vector{Int}
		y_sens::Vector{Int}
		n_sens::Vector{Int}
		N_pop::Vector{Float64}
		coef_prior_scale::Float64
		logit_spec_prior_scale::Float64
		logit_sens_prior_scale::Float64
	end
	function MRP(d::NamedTuple)
		x_zip_i = d.x_zip[d.zip]
		MRP(d.y, d.male, d.eth, d.age, d.zip, d.x_zip, x_zip_i, mean(d.male), mean(x_zip_i), std(x_zip_i),
			d.y_spec, d.n_spec, d.y_sens, d.n_sens, d.N_pop,
			d.coef_prior_scale, d.logit_spec_prior_scale, d.logit_sens_prior_scale)
	end
	halfnormal(s) = truncated(Normal(0, s); lower = 0)
	function (m::MRP)(θ)
		(; mu_logit_spec, mu_logit_sens, sigma_logit_spec, sigma_logit_sens, logit_spec_raw, logit_sens_raw,
			b, sigma_eth, sigma_age, sigma_zip, a_eth_raw, a_age_raw, a_zip_raw) = θ
		logit_spec = mu_logit_spec .+ sigma_logit_spec .* logit_spec_raw
		logit_sens = mu_logit_sens .+ sigma_logit_sens .* logit_sens_raw
		a_eth = sigma_eth .* a_eth_raw
		a_age = sigma_age .* a_age_raw
		a_zip = sigma_zip .* a_zip_raw
		p = logistic.(b[1] .+ b[2] .* m.male .+ b[3] .* m.x_zip_i .+ a_eth[m.eth] .+ a_age[m.age] .+ a_zip[m.zip])
		sens_1, spec_1 = logistic(logit_sens[1]), logistic(logit_spec[1])
		p_sample = p .* sens_1 .+ (1 .- p) .* (1 - spec_1)
		cps = m.coef_prior_scale
		sum(m.y .* log.(p_sample) .+ (1 .- m.y) .* log1p.(-p_sample)) +             # y ~ bernoulli(p_sample)
			sum(binomial_logit_lpmf.(m.y_spec, m.n_spec, logit_spec)) +
			sum(binomial_logit_lpmf.(m.y_sens, m.n_sens, logit_sens)) -
			0.5 * (sum(abs2, logit_spec_raw) + sum(abs2, logit_sens_raw) +              # the *_raw vectors ~ normal(0, 1)
				sum(abs2, a_eth_raw) + sum(abs2, a_age_raw) + sum(abs2, a_zip_raw)) +
			logpdf(halfnormal(m.logit_spec_prior_scale), sigma_logit_spec) +
			logpdf(halfnormal(m.logit_sens_prior_scale), sigma_logit_sens) +
			logpdf(Normal(4, 2), mu_logit_spec) + logpdf(Normal(4, 2), mu_logit_sens) +
			logpdf(Logistic(0, 1), b[1] + b[2] * m.mean_male + b[3] * m.mean_x_zip_i) +     # centered intercept
			logpdf(Normal(0, cps), b[2]) + logpdf(Normal(0, cps / m.sd_x_zip_i), b[3]) +
			logpdf(halfnormal(cps), sigma_eth) + logpdf(halfnormal(cps), sigma_age) + logpdf(halfnormal(cps), sigma_zip)
	end
	t_mrp(d) = as((mu_logit_spec = asℝ, mu_logit_sens = asℝ, sigma_logit_spec = asℝ₊, sigma_logit_sens = asℝ₊,
		logit_spec_raw = as(Vector, d.J_spec), logit_sens_raw = as(Vector, d.J_sens), b = as(Vector, 3),
		sigma_eth = asℝ₊, sigma_age = asℝ₊, sigma_zip = asℝ₊,
		a_eth_raw = as(Vector, 4), a_age_raw = as(Vector, 4), a_zip_raw = as(Vector, d.N_zip)))

	# Stan's generated quantities: p_pop (draws × J, in the order of the loops of the Stan program) and p_avg
	function mrp_p_pop(post, m::MRP)
		N_zip = length(m.x_zip)
		cells = [(i_zip, i_age, i_eth, i_male) for i_zip in 1:N_zip for i_age in 1:4 for i_eth in 1:4 for i_male in 0:1]
		col(v, i) = post[!, "$v.$i"]
		p_pop = reduce(hcat, [logistic.(col("b", 1) .+ col("b", 2) .* i_male .+ col("b", 3) .* m.x_zip[i_zip] .+
			col("a_eth", i_eth) .+ col("a_age", i_age) .+ col("a_zip", i_zip)) for (i_zip, i_age, i_eth, i_male) in cells])
		p_avg = p_pop * m.N_pop ./ sum(m.N_pop)
		(; p_pop, p_avg)
	end
	# adds Stan's offset/multiplier vectors, transformed parameters, p_avg and p_pop.1 to p_pop.3 to the draws
	function add_mrp_gq!(post, m::MRP)
		add_affine!(post, "logit_spec", "logit_spec_raw", length(m.y_spec); offset = "mu_logit_spec", multiplier = "sigma_logit_spec")
		add_affine!(post, "logit_sens", "logit_sens_raw", length(m.y_sens); offset = "mu_logit_sens", multiplier = "sigma_logit_sens")
		add_affine!(post, "a_eth", "a_eth_raw", 4; multiplier = "sigma_eth")
		add_affine!(post, "a_age", "a_age_raw", 4; multiplier = "sigma_age")
		add_affine!(post, "a_zip", "a_zip_raw", length(m.x_zip); multiplier = "sigma_zip")
		for j in eachindex(m.y_spec)
			post[!, "spec.$j"] = logistic.(post[!, "logit_spec.$j"])
		end
		for j in eachindex(m.y_sens)
			post[!, "sens.$j"] = logistic.(post[!, "logit_sens.$j"])
		end
		(; p_pop, p_avg) = mrp_p_pop(post, m)
		post.p_avg = p_avg
		for j in 1:3
			post[!, "p_pop.$j"] = p_pop[:, j]
		end
		post
	end
end;

# ╔═╡ 93aa6215-032e-47e9-9bd9-873cb563a5ea
md"
Fake data: the 50 positive tests assigned at random to the 3330 people; sex, ethnicity and age assigned at random with the counts of the study; 58 equally likely zip codes; a zip code predictor with mean 50 and sd 20; and 1000 people in each poststratification cell.
"

# ╔═╡ 6d862ef5-4d13-4017-8786-0c8aee3768a9
md"
The default 1,000 draws per chain, as in the CmdStan notebook (Stan's `Sample()`), after DynamicHMC's default warmup.
"

# ╔═╡ 0d219789-4702-48cf-a866-14a81dfb50d4
begin
	rng = Xoshiro(1234)
	N = 3330
	N_zip = 58
	J = 2 * 4 * 4 * N_zip
	mrp_data = (N = N, y = shuffle(rng, [fill(0, N - 50); fill(1, 50)]),
		male = Float64.(shuffle(rng, [fill(0, 2101); fill(1, 1229)])),
		eth = shuffle(rng, vcat(fill.(1:4, [2118, 623, 266, 306 + 17])...)),
		age = shuffle(rng, vcat(fill.(1:4, [71, 550, 2542, 167])...)),
		N_zip = N_zip, zip = rand(rng, 1:N_zip, N), x_zip = 50 .+ 20 .* randn(rng, N_zip),
		J_spec = 14, y_spec = [0, 368, 30, 70, 1102, 300, 311, 500, 198, 99, 29, 146, 105, 50],
		n_spec = [0, 371, 30, 70, 1102, 300, 311, 500, 200, 99, 31, 150, 108, 52],
		J_sens = 4, y_sens = [0, 78, 27, 25], n_sens = [0, 85, 37, 35],
		logit_spec_prior_scale = 0.3, logit_sens_prior_scale = 0.3, coef_prior_scale = 0.5,
		J = J, N_pop = fill(1000.0, J))
	m_mrp = MRP(mrp_data)
	r_4 = dhmc_sample(m_mrp, t_mrp(mrp_data); rng = Xoshiro(1234), ad = :ReverseDiff)
	fit_4 = add_mrp_gq!(posterior_df(r_4), m_mrp)
	(divergent = divergences(r_4), max_rhat = maximum(dhmc_summary(r_4).rhat))
end

# ╔═╡ 1250c25f-af8a-49f3-9a5a-9e013ef23b90
DataFrame([(parameter = v, mean = mean(fit_4[:, v]), sd = std(fit_4[:, v]), q05 = quantile(fit_4[:, v], 0.05), q95 = quantile(fit_4[:, v], 0.95))
	for v in ["p_avg", "b.1", "b.2", "b.3", "sigma_eth", "sigma_age", "sigma_zip", "mu_logit_spec", "sigma_logit_spec",
		"mu_logit_sens", "sigma_logit_sens", "p_pop.1", "p_pop.2", "p_pop.3"]])

# ╔═╡ 282dc76a-8266-4c36-aef0-46706c72f5e8
(spin_p_avg = spin(fit_4.p_avg; lower = 0, upper = 1),)

# ╔═╡ 8a2eb7e3-deed-4852-85ff-bae00764911e
md"
The model runs and gives sensible results for the fake data: as the positive tests were assigned at random, the variation between groups is small, and the poststratified prevalence is close to the estimate of the hierarchical model of notebook 19.02. With real data, the zip code predictor (for example percent Latino or average income) matters, as otherwise the many zip code intercepts are mostly pooled to zero.
"

# ╔═╡ a00e4685-0820-4a4b-85f2-d575b452f8d5
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl with the settings of the CmdStan notebook (`Sample()`), and both posteriors side by side. Only the constrained parameters are compared (Stan does not save the unconstrained `*_raw` vectors), and of the generated quantities `p_avg` and `p_pop.1` to `p_pop.3`. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 00ad01ee-2318-46c5-a677-7b0f54a3934c
stan_santa_clara_mrp = "
data {
  int<lower = 0> N;  // number of tests in the sample (3330 for Santa Clara)
  array[N] int<lower = 0, upper = 1> y;  // 1 if positive, 0 if negative
  vector<lower = 0, upper = 1>[N] male;  // 0 if female, 1 if male
  array[N] int<lower = 1, upper = 4> eth;  // 1=white, 2=asian, 3=hispanic, 4=other
  array[N] int<lower = 1, upper = 4> age;  // 1=0-4, 2=5-18, 3=19-64, 4=65+
  int<lower = 0> N_zip;  // number of zip codes (58 in this case)
  array[N] int<lower = 1, upper = N_zip> zip;  // zip codes 1 through 58
  vector[N_zip] x_zip;  // predictors at the zip code level
  int<lower = 0> J_spec;
  array[J_spec] int<lower = 0> y_spec;
  array[J_spec] int<lower = 0> n_spec;
  int<lower = 0> J_sens;
  array[J_sens] int<lower = 0> y_sens;
  array[J_sens] int<lower = 0> n_sens;
  int<lower = 0> J;  // number of population cells, J = 2*4*4*58
  vector<lower = 0>[J] N_pop;  // population sizes for poststratification
  real<lower = 0> coef_prior_scale;
  real<lower = 0> logit_spec_prior_scale;
  real<lower = 0> logit_sens_prior_scale;
}
parameters {
  real mu_logit_spec;
  real mu_logit_sens;
  real<lower = 0> sigma_logit_spec;
  real<lower = 0> sigma_logit_sens;
  vector<offset = mu_logit_spec, multiplier = sigma_logit_spec>[J_spec] logit_spec;
  vector<offset = mu_logit_sens, multiplier = sigma_logit_sens>[J_sens] logit_sens;
  vector[3] b;  // intercept, coef for male, and coef for x_zip
  real<lower = 0> sigma_eth;
  real<lower = 0> sigma_age;
  real<lower = 0> sigma_zip;
  vector<multiplier = sigma_eth>[4] a_eth;  // varying intercepts for ethnicity
  vector<multiplier = sigma_age>[4] a_age;  // varying intercepts for age category
  vector<multiplier = sigma_zip>[N_zip] a_zip;  // varying intercepts for zip code
}
transformed parameters {
  vector[J_spec] spec = inv_logit(logit_spec);
  vector[J_sens] sens = inv_logit(logit_sens);
}
model {
  vector[N] p = inv_logit(b[1]
                          + b[2] * male
                          + b[3] * x_zip[zip]
                          + a_eth[eth]
                          + a_age[age]
                          + a_zip[zip]);
  vector[N] p_sample = p * sens[1] + (1 - p) * (1 - spec[1]);
  y ~ bernoulli(p_sample);
  y_spec ~ binomial(n_spec, spec);
  y_sens ~ binomial(n_sens, sens);
  logit_spec ~ normal(mu_logit_spec, sigma_logit_spec);
  logit_sens ~ normal(mu_logit_sens, sigma_logit_sens);
  sigma_logit_spec ~ normal(0, logit_spec_prior_scale);
  sigma_logit_sens ~ normal(0, logit_sens_prior_scale);
  mu_logit_spec ~ normal(4, 2);  // weak prior on mean of distribution of spec
  mu_logit_sens ~ normal(4, 2);  // weak prior on mean of distribution of sens
  a_eth ~ normal(0, sigma_eth);
  a_age ~ normal(0, sigma_age);
  a_zip ~ normal(0, sigma_zip);
  // prior on centered intercept
  b[1] + b[2] * mean(male) + b[3] * mean(x_zip[zip]) ~ logistic(0, 1);
  b[2] ~ normal(0, coef_prior_scale);
  b[3] ~ normal(0, coef_prior_scale / sd(x_zip[zip]));  // prior on scaled coef
  sigma_eth ~ normal(0, coef_prior_scale);
  sigma_age ~ normal(0, coef_prior_scale);
  sigma_zip ~ normal(0, coef_prior_scale);
}
generated quantities {
  real p_avg;
  vector[J] p_pop;  // population prevalence in the J poststratification cells
  int count;
  count = 1;
  for (i_zip in 1:N_zip) {
    for (i_age in 1:4) {
      for (i_eth in 1:4) {
        for (i_male in 0:1) {
          p_pop[count] = inv_logit(b[1]
                                   + b[2] * i_male
                                   + b[3] * x_zip[i_zip]
                                   + a_eth[i_eth]
                                   + a_age[i_age]
                                   + a_zip[i_zip]);
          count += 1;
        }
      }
    }
  }
  p_avg = sum(N_pop .* p_pop) / sum(N_pop);
}
";

# ╔═╡ 6d015789-37a2-4fce-b867-d57783ec5342
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ c87226d8-814a-4584-a47b-95218c38b281
if compare_stan
	using CmdStan
end

# ╔═╡ 613426a1-f917-4259-9239-eb0715b68c4c
if compare_stan
	begin
		res_mrp = compare_with_stan("santa_clara_mrp", stan_santa_clara_mrp, mrp_data, fit_4; seed = 1234)
		stan_comparison = res_mrp.comparison
	end
end

# ╔═╡ 3e54ab37-9c60-419e-bf20-8af96e7f8fd1
if compare_stan
	sort(stan_comparison, :z; by = abs, rev = true)[1:10, :]
end

# ╔═╡ c07e638f-2780-4765-9869-f98296bf29c5
if compare_stan
	(spin_p_avg_stan = spin(posterior_df(res_mrp.fit).p_avg; lower = 0, upper = 1),)
end

# ╔═╡ 59494a6d-448f-4edc-87c5-340937237b69
md"
The elapsed times of both runs, in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another; the first run of a model includes Julia's compilation of its code), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"

# ╔═╡ 49c9e63c-f747-4166-b369-260fdf9b1f29
if compare_stan
	stan_timing = DataFrame([res_mrp.timing])
end

# ╔═╡ Cell order:
# ╠═72e4a83a-4e90-456e-8b6c-fd51f50fa4e2
# ╠═c0a7ff72-eafc-4693-b0e4-4b3521e6d70a
# ╠═fd1e7fd8-b5be-4552-a41d-87dabead3a08
# ╟─d27332ca-fefb-46aa-8268-0736599421ec
# ╟─8986c4b5-a657-4673-9b51-a1f0eba5d38b
# ╠═535ecc5f-1255-4bf7-bcba-b16dbd9e7ef1
# ╟─56cec4ea-9600-40af-8677-997bacc29fce
# ╠═3e68cd4d-2115-4a2a-9436-4367bae0a235
# ╠═ad985647-1aeb-4a2c-a441-1c0ba2738b3c
# ╟─25f10028-ba23-4b9a-bf74-4e9f972992bb
# ╟─39da9997-bf78-4d2d-96e3-8a3a6544b22b
# ╠═9c28c561-568e-4e6e-9d45-c04de5882064
# ╟─93aa6215-032e-47e9-9bd9-873cb563a5ea
# ╟─6d862ef5-4d13-4017-8786-0c8aee3768a9
# ╠═0d219789-4702-48cf-a866-14a81dfb50d4
# ╠═1250c25f-af8a-49f3-9a5a-9e013ef23b90
# ╠═282dc76a-8266-4c36-aef0-46706c72f5e8
# ╟─8a2eb7e3-deed-4852-85ff-bae00764911e
# ╟─a00e4685-0820-4a4b-85f2-d575b452f8d5
# ╠═00ad01ee-2318-46c5-a677-7b0f54a3934c
# ╠═6d015789-37a2-4fce-b867-d57783ec5342
# ╠═c87226d8-814a-4584-a47b-95218c38b281
# ╠═613426a1-f917-4259-9239-eb0715b68c4c
# ╠═3e54ab37-9c60-419e-bf20-8af96e7f8fd1
# ╠═c07e638f-2780-4765-9869-f98296bf29c5
# ╟─59494a6d-448f-4edc-87c5-340937237b69
# ╠═49c9e63c-f747-4166-b369-260fdf9b1f29
