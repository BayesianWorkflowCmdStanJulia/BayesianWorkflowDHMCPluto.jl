### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 3ea4a0c6-525b-461a-8c74-de5a3cad1ef8
using Pkg

# ╔═╡ 99f4665f-dcae-4047-af91-b624e440dfd0
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 7c84b32d-4346-4b44-a074-4905a41859a7
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 88e7fe9f-269b-4b5d-ba00-339b087905b7
md" ## Chapter 5.1-5.5 - Building statistical models: initial models and their assumptions."

# ╔═╡ 2d689b4d-f960-42df-8be1-48df5850d7ab
md" ##### Set page layout for notebook."

# ╔═╡ 9de8f52f-2203-47dd-a8ea-6683f931a3d4
notebook_layout()

# ╔═╡ aec72d11-6118-42b4-9b10-7a2999bc7d65
md"""
Chapter 5 has code in several sections, so it is split over several notebooks. This one covers Sections 5.1 to 5.5: a first linear model for the Kilpisjärvi summer temperatures (Figure 5.1), the assumptions of the 8 schools model, how Stan adds up `~` statements, and data models beyond the likelihood (censoring, binomial versus negative-binomial sampling). The censoring and sampling simulations are not in the book's code; they are written here from the text.

The Stan programs of the CmdStan notebook are shown as Stan code, each followed by its DynamicHMC.jl translation. The Stan programs themselves run in the comparison section at the end of the notebook (set `BWP_STAN=true`).
"""

# ╔═╡ f5a0d070-4148-4b6e-a646-20ce191459b2
# Helper, candidate for the support package: mean, sd and 5%, 50%, 95% quantiles of
# the draws of the parameters `pars` (`:b` selects `b.1`, `b.2`, …), the columns of
# CmdStan's summary that the CmdStan notebooks show with `fit_summary`.
function post_summary(post::DataFrame, pars)
	cols = filter(n -> any(p -> n == string(p) || startswith(n, string(p) * "."), pars), names(post))
	DataFrame(:name => cols,
		:Mean => [mean(post[!, c]) for c in cols], :StdDev => [std(post[!, c]) for c in cols],
		Symbol("5%") => [quantile(post[!, c], 0.05) for c in cols],
		Symbol("50%") => [quantile(post[!, c], 0.5) for c in cols],
		Symbol("95%") => [quantile(post[!, c], 0.95) for c in cols])
end;

# ╔═╡ a823cd75-b5a3-44d0-8148-1cd79a7b88a9
md" ### 5.1 Choosing an initial model."

# ╔═╡ c5ff0fe3-13c7-4799-aa9b-e2b1954aa3c1
md"
Average summer (June-August) temperature at Kilpisjärvi in northwestern Finland, 1952-2013, from the Finnish Meteorological Institute (CC BY 4.0).
"

# ╔═╡ ce007d20-c0ce-4a30-94e7-f859a1d0feb2
kilpis = CSV.read(bw_datadir("kilpisjarvi", "kilpisjarvi-summer-temp.csv"), DataFrame; delim = ';')

# ╔═╡ fa760409-d965-401b-b092-8eca18fe4323
md"
The linear model ``y_i \sim \text{normal}(\alpha + \beta x_i, \sigma)``, with the year centered inside the Stan program. The program is `digits/linear.stan` of the book; its weakly informative priors say the average temperature is around 10 degrees, and that it is unlikely to change by more than a degree in 10 years (``\beta \sim \text{normal}(0, 0.1/3)``). In the DynamicHMC translation the `transformed data` (the centered year) is computed when the model is constructed, and the half-normal prior on ``\sigma`` is a normal density on the positive ``\sigma`` of `asℝ₊` (the factor 2 is a constant).
"

# ╔═╡ d2f2808a-2d11-4dd4-b464-ce7d304659a6
md"""
```stan
// Gaussian linear model with adjustable priors
data {
  int<lower=0> N; // number of data points
  vector[N] x;    // covariate / predictor
  vector[N] y;    // target
  real pmualpha_c;// prior mean for alpha_c
  real psalpha;   // prior std for alpha
  real pmubeta;   // prior mean for beta
  real psbeta;    // prior std for beta
  real pssigma;   // prior std for half-normal prior for sigma
}
transformed data {
  // centering the predictor makes the posterior easier to sample
  real xmean = mean(x);
  vector[N] x_c = x - xmean;
}
parameters {
  real alpha_c;        // intercept for centered x
  real beta;           // slope
  real<lower=0> sigma; // standard deviation is constrained to be positive
}
model {
  alpha_c ~ normal(pmualpha_c, psalpha);   // prior
  beta ~ normal(pmubeta, psbeta);          // prior
  sigma ~ normal(0, pssigma);              // as sigma is constrained to be positive,
                                           // this is same as half-normal prior
  y ~ normal(alpha_c + beta*x_c, sigma);   // data model
}
```
"""

# ╔═╡ 000af3b3-9977-4d82-939e-bd1bcf96eeec
begin
	struct KilpisLinear
		x_c::Vector{Float64}     # transformed data: the centered predictor
		y::Vector{Float64}
		pmualpha_c::Float64
		psalpha::Float64
		pmubeta::Float64
		psbeta::Float64
		pssigma::Float64
	end
	KilpisLinear(d::NamedTuple) =
		KilpisLinear(d.x .- mean(d.x), d.y, d.pmualpha_c, d.psalpha, d.pmubeta, d.psbeta, d.pssigma)
	function (m::KilpisLinear)(θ)
		(; alpha_c, beta, sigma) = θ
		logpdf(Normal(m.pmualpha_c, m.psalpha), alpha_c) + logpdf(Normal(m.pmubeta, m.psbeta), beta) +
			logpdf(Normal(0, m.pssigma), sigma) +
			sum(logpdf(Normal(alpha_c + beta * m.x_c[i], sigma), m.y[i]) for i in eachindex(m.y))
	end
	t_linear = as((alpha_c = asℝ, beta = asℝ, sigma = asℝ₊))
end;

# ╔═╡ ac04840b-48ec-4c20-ab8d-8ef8a1c0bbc6
begin
	kilpis_data = (N = nrow(kilpis), x = Float64.(kilpis.year), y = Float64.(kilpis[:, "temp.summer"]),
		pmualpha_c = 10.0, psalpha = 10.0, pmubeta = 0.0, psbeta = 0.1 / 3, pssigma = 1.0)
	r_kilpis = dhmc_sample(KilpisLinear(kilpis_data), t_linear; rng = Xoshiro(1))
	post_kilpis = posterior_df(r_kilpis)
	post_summary(post_kilpis, [:alpha_c, :beta, :sigma])
end

# ╔═╡ 4da9ac8a-5776-4826-91f2-231aa4c68175
let
	b = post_kilpis.beta .* 100
	(warming_per_century = median(b), interval_90 = quantile(b, [0.05, 0.95]), pr_warming = mean(b .> 0))
end

# ╔═╡ 79aae49b-5f17-42e7-97a3-7224474dd5cb
md" #### Figure 5.1: the data and the linear fit with its 90% posterior interval."

# ╔═╡ 637b9bb3-230d-4b1d-bba5-b6467e85757b
let
	post = post_kilpis
	xs = kilpis.year
	mu = [post.alpha_c .+ post.beta .* (x - mean(xs)) for x in xs]
	q = [quantile(m, [0.05, 0.5, 0.95]) for m in mu]
	f = Figure(; size = (800, 400))
	ax = Axis(f[1, 1]; xlabel = "Year", ylabel = "Summer temperature\nat Kilpisjärvi (°C)")
	band!(ax, xs, getindex.(q, 1), getindex.(q, 3); color = (:steelblue, 0.3))
	lines!(ax, xs, getindex.(q, 2); color = :steelblue, linewidth = 2)
	scatter!(ax, xs, kilpis_data.y; color = :black, markersize = 6)
	f
end

# ╔═╡ 62150e03-5224-4c56-a902-0bbcc14bda9f
md" ### 5.2 Relating a statistical model to subject-matter assumptions."

# ╔═╡ cc63f65f-25fd-42e1-91eb-ce8a335f57e0
md"
Figure 5.2: summary statistics of the 8 schools coaching experiments (Alderman and Powers, 1980).
"

# ╔═╡ 970c99a7-ead7-40ac-a5c9-a29da9627af7
schools = CSV.read(bw_datadir("eight_schools", "eight_schools.csv"), DataFrame)

# ╔═╡ d10375db-3d72-416f-a570-948404269e94
md"
The standard deviation of the eight estimates is about the same as their standard errors, so the data show no evidence of variation in the underlying effects:
"

# ╔═╡ d38eb43f-98a7-43cf-a664-381c19601c28
(sd_estimates = std(schools.y), rms_standard_errors = sqrt(mean(schools.sigma .^ 2)))

# ╔═╡ 2abfed69-4ad2-428c-a404-478f48da7617
md"
Rubin's model, ``y_j \sim \text{normal}(\theta_j, \sigma_j)``, ``\theta_j \sim \text{normal}(\mu, \tau)``, ``p(\mu, \tau) \propto 1``, here in the non-centered parameterization ``\theta_j = \mu + \tau \eta_j``. The generated quantities give the proportion of pooling of each school toward the mean, ``\sigma_j^2 / (\sigma_j^2 + \tau^2)``. In the DynamicHMC translation the flat priors on ``\mu`` and ``\tau`` add nothing to the log density; `theta` (transformed parameters) and `pooling` (generated quantities) are computed from the draws below. Stan's `Sample(delta = 0.95)` becomes a target acceptance rate of 0.95 in the warmup stages.
"

# ╔═╡ ed0c57f6-c3de-4d42-a6d6-07939772ee20
md"""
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
transformed parameters {
  vector[J] theta = mu + tau * eta;
}
model {
  eta ~ std_normal();
  y ~ normal(theta, sigma);
}
generated quantities {
  vector[J] pooling = square(sigma) ./ (square(sigma) + square(tau));
}
```
"""

# ╔═╡ 1197005b-fbfa-4bb1-a05d-7af1846f37f7
begin
	struct Schools
		y::Vector{Float64}
		sigma::Vector{Float64}
	end
	function (m::Schools)(θ)
		(; mu, tau, eta) = θ
		lp = sum(e -> logpdf(Normal(0, 1), e), eta)
		for j in eachindex(m.y)
			lp += logpdf(Normal(mu + tau * eta[j], m.sigma[j]), m.y[j])
		end
		lp
	end
	t_schools = as((mu = asℝ, tau = asℝ₊, eta = as(Vector, nrow(schools))))
end;

# ╔═╡ 657a8177-21d3-4dfe-aa95-3798b01656d9
warmup_095 = default_warmup_stages(; stepsize_adaptation = DualAveraging(δ = 0.95));

# ╔═╡ a297e3ce-505f-4ed6-89bb-e4b2cdb64d62
begin
	schools_data = (J = 8, y = Float64.(schools.y), sigma = Float64.(schools.sigma))
	r_schools = dhmc_sample(Schools(schools_data.y, schools_data.sigma), t_schools;
		rng = Xoshiro(1), warmup_stages = warmup_095)
	post_summary(posterior_df(r_schools), [:mu, :tau])
end

# ╔═╡ 8b408742-14b7-429d-be6d-91cfd3861fa3
tree_summary(r_schools)

# ╔═╡ 3a479306-07db-4ba2-b9f3-8cc5db4f63c4
md" ###### `theta` (transformed parameters) and `pooling` (generated quantities), computed from the draws:"

# ╔═╡ b224e6f9-2458-46a6-8e08-6ed716127031
post_schools = let post = posterior_df(r_schools)
	for j in 1:8
		post[!, "theta.$j"] = post.mu .+ post.tau .* post[!, "eta.$j"]
	end
	for j in 1:8
		post[!, "pooling.$j"] = schools_data.sigma[j]^2 ./ (schools_data.sigma[j]^2 .+ post.tau .^ 2)
	end
	post
end;

# ╔═╡ 58267b9b-144c-43d4-aae1-a9cb8612a2df
md"
The book gives a 95% posterior interval of approximately (0, 16) for ``\mu``. With the uniform prior on ``\tau`` the interval comes out somewhat wider, about (-2, 19):
"

# ╔═╡ 401fba49-1543-47af-bc53-33bca9b78708
quantile(post_schools.mu, [0.025, 0.975])

# ╔═╡ d36b16e3-20d4-43bb-8a28-98cde701b71e
DataFrame(school = schools.school, y = schools.y, sigma = schools.sigma,
	theta_median = [median(post_schools[:, "theta.$j"]) for j in 1:8],
	theta_mad_sd = [mad(post_schools[:, "theta.$j"]) for j in 1:8],
	pooling = [mean(post_schools[:, "pooling.$j"]) for j in 1:8])

# ╔═╡ 5ea5bcf8-455a-4db9-b8c3-59d02920a882
md"
School C (``\sigma_j = 16.3``) is pooled more toward the mean than school E (``\sigma_j = 9.4``). The raw estimates and the partially pooled estimates with their 50% intervals:
"

# ╔═╡ cbd1e9b6-1659-44db-b863-fdad227890fa
let
	f = Figure(; size = (800, 400))
	ax = Axis(f[1, 1]; xticks = (1:8, schools.school), xlabel = "School", ylabel = "Treatment effect")
	for j in 1:8
		t = post_schools[:, "theta.$j"]
		lines!(ax, [j, j] .+ 0.1, quantile(t, [0.25, 0.75]); color = :red, linewidth = 3)
		lines!(ax, [j, j] .- 0.1, schools.y[j] .+ [-0.6745, 0.6745] .* schools.sigma[j]; color = :grey, linewidth = 3)
	end
	scatter!(ax, (1:8) .- 0.1, schools.y; color = :black, label = "estimate y_j (± 0.67 σ_j)")
	scatter!(ax, (1:8) .+ 0.1, [median(post_schools[:, "theta.$j"]) for j in 1:8]; color = :red, label = "posterior θ_j (50% interval)")
	hlines!(ax, [median(post_schools.mu)]; color = :red, linestyle = :dash)
	axislegend(ax; position = :rt)
	f
end

# ╔═╡ 103ddd69-7062-4a3d-bf5d-42186014c425
md"
Expanding the model for the school effects (assumption 4 in the book): ``\theta_j \sim \text{normal}(a + b u_j, \tau)``, with ``u_j = 1`` for the private schools. With only 8 schools and no evidence of variation, the difference between public and private schools is poorly estimated:
"

# ╔═╡ b4ce5c00-a2a3-4ff0-868b-f19cb60fe26d
md"""
```stan
data {
  int<lower=0> J;
  vector[J] y;
  vector<lower=0>[J] sigma;
  vector[J] u;
}
parameters {
  real a;
  real b;
  real<lower=0> tau;
  vector[J] eta;
}
transformed parameters {
  vector[J] theta = a + b * u + tau * eta;
}
model {
  eta ~ std_normal();
  y ~ normal(theta, sigma);
}
```
"""

# ╔═╡ 9c5e0daa-b400-44fb-9d24-3d29040a0703
begin
	struct SchoolsType
		y::Vector{Float64}
		sigma::Vector{Float64}
		u::Vector{Float64}
	end
	function (m::SchoolsType)(θ)
		(; a, b, tau, eta) = θ
		lp = sum(e -> logpdf(Normal(0, 1), e), eta)
		for j in eachindex(m.y)
			lp += logpdf(Normal(a + b * m.u[j] + tau * eta[j], m.sigma[j]), m.y[j])
		end
		lp
	end
	t_schools_type = as((a = asℝ, b = asℝ, tau = asℝ₊, eta = as(Vector, nrow(schools))))
end;

# ╔═╡ 27a6a0e1-72ff-423c-adab-8ba732575715
begin
	schools_type_data = merge(schools_data, (u = Float64.(schools.type .== "Private"),))
	r_schools_type = dhmc_sample(SchoolsType(schools_type_data.y, schools_type_data.sigma, schools_type_data.u),
		t_schools_type; rng = Xoshiro(1), warmup_stages = warmup_095)
	post_schools_type = let post = posterior_df(r_schools_type)
		for j in 1:8
			post[!, "theta.$j"] = post.a .+ post.b .* schools_type_data.u[j] .+ post.tau .* post[!, "eta.$j"]
		end
		post
	end
	post_summary(post_schools_type, [:a, :b, :tau])
end

# ╔═╡ 34eca2a0-0f8d-4746-8191-6e776e6ef4df
md" ### 5.3 Expressing a Bayesian model using probability distributions."

# ╔═╡ 36775c1e-9f19-46e4-8b15-723b73d5b020
md"
Each `~` statement adds a term to the target, the log posterior density. Writing the same prior twice is not redundant: the two lines multiply to a normal(0, ``1/\sqrt{2}``) density. In the DynamicHMC translation the two statements are two terms of the returned log density.
"

# ╔═╡ c8d40c5f-d7ce-48c6-929f-ed37c4b04416
md"""
```stan
parameters {
  real theta;
}
model {
  theta ~ normal(0, 1);
  theta ~ normal(0, 1);
}
```
"""

# ╔═╡ 64159dd1-90ca-498f-b16b-6f4435c8bb9e
begin
	struct Twice end
	(m::Twice)(θ) = logpdf(Normal(0, 1), θ.theta) + logpdf(Normal(0, 1), θ.theta)
	t_twice = as((theta = asℝ,))
end;

# ╔═╡ 3c5136ed-cee9-44de-a22d-a915c1ac9e43
begin
	post_twice = posterior_df(dhmc_sample(Twice(), t_twice; ndraws = 5000, rng = Xoshiro(1)))
	(sd_theta = std(post_twice.theta), expected = 1 / sqrt(2))
end

# ╔═╡ e7b58f8e-28f9-473d-a6f6-b682e820e80e
md" ### 5.4 A data model is not just a likelihood: censored data."

# ╔═╡ e1774a13-97be-4b84-9a9c-92a1ffbb5926
md"
Observations above a threshold ``U`` are only known to be above ``U``. The censored values can be kept in the model as parameters constrained to be above ``U`` (the generative data model), or integrated out, leaving only the likelihood term ``\Pr(y_{\text{cens}} > U \mid \mu, \sigma)`` for each. The two programs give the same posterior for ``\mu`` and ``\sigma``. Here 100 values are simulated from normal(5, 2) and censored at 7.
"

# ╔═╡ 01c6ad1b-0b86-498b-9900-f30c05cada0f
begin
	rng_cens = Xoshiro(1)
	y_all = 5 .+ 2 .* randn(rng_cens, 100)
	U = 7.0
	y_obs = y_all[y_all .<= U]
	cens_data = (N_obs = length(y_obs), N_cens = count(>(U), y_all), y_obs = y_obs, U = U)
end

# ╔═╡ e5dcf256-31fc-45ad-8aa5-94b8fce96098
md"
In the DynamicHMC translation of the latent version, Stan's `vector<lower=U>[N_cens] y_cens` is a vector of `as(Real, U, ∞)` in the transformation.
"

# ╔═╡ 7b8fe192-d7c3-4fe1-8364-15ea6a5994a6
md"""
```stan
data {
  int<lower=0> N_obs;
  int<lower=0> N_cens;
  vector[N_obs] y_obs;
  real U;
}
parameters {
  real mu;
  real<lower=0> sigma;
  vector<lower=U>[N_cens] y_cens;
}
model {
  mu ~ normal(0, 10);
  sigma ~ normal(0, 10);
  y_obs ~ normal(mu, sigma);
  y_cens ~ normal(mu, sigma);
}
```
"""

# ╔═╡ aa99c979-a843-4906-8e52-4d1c0eab1625
begin
	struct CensoredLatent
		y_obs::Vector{Float64}
	end
	function (m::CensoredLatent)(θ)
		(; mu, sigma, y_cens) = θ
		logpdf(Normal(0, 10), mu) + logpdf(Normal(0, 10), sigma) +
			loglikelihood(Normal(mu, sigma), m.y_obs) + loglikelihood(Normal(mu, sigma), y_cens)
	end
	t_censored_latent(N_cens, U) = as((mu = asℝ, sigma = asℝ₊, y_cens = as(Vector, as(Real, U, ∞), N_cens)))
end;

# ╔═╡ ba2311dd-94f7-4138-8c52-bb7197622753
md"
Stan's `normal_lccdf(U | mu, sigma)` is `logccdf(Normal(mu, sigma), U)`.
"

# ╔═╡ 662e4781-350e-4fe4-9e78-3889107cdefb
md"""
```stan
data {
  int<lower=0> N_obs;
  int<lower=0> N_cens;
  vector[N_obs] y_obs;
  real U;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0, 10);
  sigma ~ normal(0, 10);
  y_obs ~ normal(mu, sigma);
  target += N_cens * normal_lccdf(U | mu, sigma);
}
```
"""

# ╔═╡ 97dc1424-05bf-467d-b52f-f321b8655af9
begin
	struct CensoredIntegrated
		y_obs::Vector{Float64}
		N_cens::Int
		U::Float64
	end
	function (m::CensoredIntegrated)(θ)
		(; mu, sigma) = θ
		logpdf(Normal(0, 10), mu) + logpdf(Normal(0, 10), sigma) +
			loglikelihood(Normal(mu, sigma), m.y_obs) + m.N_cens * logccdf(Normal(mu, sigma), m.U)
	end
	t_censored_integrated = as((mu = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 1575bfac-b8c4-4c96-9526-7f4010428254
begin
	post_latent = posterior_df(dhmc_sample(CensoredLatent(y_obs),
		t_censored_latent(cens_data.N_cens, U); rng = Xoshiro(1)))
	post_integrated = posterior_df(dhmc_sample(CensoredIntegrated(y_obs, cens_data.N_cens, U),
		t_censored_integrated; rng = Xoshiro(1)))
	post_dropped = posterior_df(dhmc_sample(CensoredIntegrated(y_obs, 0, U),
		t_censored_integrated; rng = Xoshiro(1)))
	vcat([insertcols!(post_summary(p, [:mu, :sigma])[:, [:name, :Mean, :StdDev, Symbol("5%"), Symbol("95%")]], 1, :model => m)
		for (m, p) in ["latent y_cens" => post_latent, "integrated out" => post_integrated,
			"censored values dropped" => post_dropped]]...)
end

# ╔═╡ 367400cf-1288-479d-b8e0-936ebe1a85b8
md"
The latent and integrated models agree (true values 5 and 2); dropping the censored values biases both parameters down. In the latent version, the posterior draws of `y_cens` are imputations of the censored values, which the integrated version does not provide.
"

# ╔═╡ 37aa9933-4113-4609-abd8-bdd830eb9275
md" ### 5.5 Generative and partially generative models: binomial or negative-binomial sampling."

# ╔═╡ d0282eb9-36c8-4abe-8d7d-42adadf8eaf5
md"
Suppose 7 successes were seen in 20 trials. Whether the number of trials was fixed (binomial) or sampling continued until the 7th success (negative binomial), the likelihoods are proportional, and with a uniform prior the posterior is beta(8, 14) either way. The replicated data differ, though: the binomial model replicates datasets with 20 trials, the negative-binomial model datasets with 7 successes.
"

# ╔═╡ b1d647f4-cd29-44de-ae73-0eaccd23ef98
let
	rng = Xoshiro(2)
	θ = rand(rng, Beta(8, 14), 10_000)
	y_rep = rand.(rng, Binomial.(20, θ))
	n_rep = 7 .+ rand.(rng, NegativeBinomial.(7, θ))
	f = Figure(; size = (900, 350))
	ax1 = Axis(f[1, 1]; title = "Binomial: successes in 20 trials", xlabel = "y_rep")
	hist!(ax1, y_rep; bins = -0.5:1:20.5, color = :steelblue)
	ax2 = Axis(f[1, 2]; title = "Negative binomial: trials until 7 successes", xlabel = "n_rep")
	hist!(ax2, n_rep[n_rep .<= 60]; bins = 6.5:1:60.5, color = :steelblue)
	ax3 = Axis(f[1, 3]; title = "Proportion of successes", xlabel = "y_rep / n_rep")
	density!(ax3, y_rep ./ 20; color = (:steelblue, 0.4), label = "binomial")
	density!(ax3, 7 ./ n_rep; color = (:red, 0.4), label = "negative binomial")
	axislegend(ax3)
	f
end

# ╔═╡ 9eec6f8a-f7fd-404c-b253-6c37122c06bd
md" ### Comparison with Stan.

###### The Stan programs of this notebook, run with CmdStan.jl with the same data and seeds, and both posteriors side by side (`z` is the difference of the means in units of Stan's posterior sd). Set `BWP_STAN=true` (and have a CmdStan installation) to run them."

# ╔═╡ e81a5bc0-6d0f-4691-8fb8-7726fcdac88e
stan_linear = "
// Gaussian linear model with adjustable priors
data {
  int<lower=0> N; // number of data points
  vector[N] x;    // covariate / predictor
  vector[N] y;    // target
  real pmualpha_c;// prior mean for alpha_c
  real psalpha;   // prior std for alpha
  real pmubeta;   // prior mean for beta
  real psbeta;    // prior std for beta
  real pssigma;   // prior std for half-normal prior for sigma
}
transformed data {
  // centering the predictor makes the posterior easier to sample
  real xmean = mean(x);
  vector[N] x_c = x - xmean;
}
parameters {
  real alpha_c;        // intercept for centered x
  real beta;           // slope
  real<lower=0> sigma; // standard deviation is constrained to be positive
}
model {
  alpha_c ~ normal(pmualpha_c, psalpha);   // prior
  beta ~ normal(pmubeta, psbeta);          // prior
  sigma ~ normal(0, pssigma);              // as sigma is constrained to be positive,
                                           // this is same as half-normal prior
  y ~ normal(alpha_c + beta*x_c, sigma);   // data model
}
";

# ╔═╡ 66e7dba4-9b42-436f-b2cf-46dfd1e064e6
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
transformed parameters {
  vector[J] theta = mu + tau * eta;
}
model {
  eta ~ std_normal();
  y ~ normal(theta, sigma);
}
generated quantities {
  vector[J] pooling = square(sigma) ./ (square(sigma) + square(tau));
}
";

# ╔═╡ 6d6a4a40-d76c-47fe-8c4b-d336c2d3ec2e
stan_schools_type = "
data {
  int<lower=0> J;
  vector[J] y;
  vector<lower=0>[J] sigma;
  vector[J] u;
}
parameters {
  real a;
  real b;
  real<lower=0> tau;
  vector[J] eta;
}
transformed parameters {
  vector[J] theta = a + b * u + tau * eta;
}
model {
  eta ~ std_normal();
  y ~ normal(theta, sigma);
}
";

# ╔═╡ 032ce961-5871-45f1-8bd8-c4fe80a0a2be
stan_twice = "
parameters {
  real theta;
}
model {
  theta ~ normal(0, 1);
  theta ~ normal(0, 1);
}
";

# ╔═╡ 189eacb3-1139-4d9b-96bf-7270e9349f98
stan_censored_latent = "
data {
  int<lower=0> N_obs;
  int<lower=0> N_cens;
  vector[N_obs] y_obs;
  real U;
}
parameters {
  real mu;
  real<lower=0> sigma;
  vector<lower=U>[N_cens] y_cens;
}
model {
  mu ~ normal(0, 10);
  sigma ~ normal(0, 10);
  y_obs ~ normal(mu, sigma);
  y_cens ~ normal(mu, sigma);
}
";

# ╔═╡ d61d1050-ecf9-4b88-9408-0d36d3470093
stan_censored_integrated = "
data {
  int<lower=0> N_obs;
  int<lower=0> N_cens;
  vector[N_obs] y_obs;
  real U;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0, 10);
  sigma ~ normal(0, 10);
  y_obs ~ normal(mu, sigma);
  target += N_cens * normal_lccdf(U | mu, sigma);
}
";

# ╔═╡ e1705e32-8bdd-4d87-810a-f4d57285c438
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 1cb78ffb-c9b7-4fea-b2f7-d83f4c981d49
if compare_stan
	using CmdStan
end

# ╔═╡ d7088b57-c0ff-4678-bd6b-88fe07e2c90d
if compare_stan
	res_linear = compare_with_stan("linear", stan_linear, kilpis_data, post_kilpis; seed = 1)
	res_linear.comparison
end

# ╔═╡ 0826f560-08a5-4831-8329-db5cf577540e
if compare_stan
	res_schools = compare_with_stan("eight_schools", stan_schools, schools_data, post_schools;
		method = Sample(; delta = 0.95), seed = 1)
	res_schools.comparison
end

# ╔═╡ 57272c7c-3ee1-43b5-b7c2-06e8a7b81e19
if compare_stan
	res_schools_type = compare_with_stan("eight_schools_type", stan_schools_type, schools_type_data,
		post_schools_type; method = Sample(; delta = 0.95), seed = 1)
	res_schools_type.comparison
end

# ╔═╡ 47939a55-56d2-4080-9c3b-4e0064c3f0ca
if compare_stan
	res_twice = compare_with_stan("twice", stan_twice, nothing, post_twice;
		method = Sample(; num_samples = 5000), seed = 1)
	res_twice.comparison
end

# ╔═╡ cf181baf-d7c5-4adb-97cf-d0c61195a848
if compare_stan
	res_latent = compare_with_stan("censored_latent", stan_censored_latent, cens_data, post_latent; seed = 1)
	res_latent.comparison
end

# ╔═╡ 650daf76-f09b-40b3-9db5-06b9f505fb1b
if compare_stan
	res_integrated = compare_with_stan("censored_integrated", stan_censored_integrated, cens_data,
		post_integrated; seed = 1)
	res_dropped = compare_with_stan("censored_dropped", stan_censored_integrated,
		merge(cens_data, (N_cens = 0,)), post_dropped; seed = 1)
	vcat(res_integrated.comparison, res_dropped.comparison)
end

# ╔═╡ 93da1fec-3ce8-45ac-a6f2-f87f4424f38c
if compare_stan
	stan_comparison = vcat(res_linear.comparison, res_schools.comparison, res_schools_type.comparison,
		res_twice.comparison, res_latent.comparison, res_integrated.comparison, res_dropped.comparison;
		cols = :union)
end

# ╔═╡ 5fbaae11-d5a3-4d43-b8db-cf08e8a5a234
md"
###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another; the first run of a model includes Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`), and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable).
"

# ╔═╡ 7c90367c-2dd4-410e-9c82-33009328a5e7
if compare_stan
	stan_timing = DataFrame([res_linear.timing, res_schools.timing, res_schools_type.timing, res_twice.timing,
		res_latent.timing, res_integrated.timing, res_dropped.timing])
end

# ╔═╡ Cell order:
# ╠═3ea4a0c6-525b-461a-8c74-de5a3cad1ef8
# ╠═99f4665f-dcae-4047-af91-b624e440dfd0
# ╠═7c84b32d-4346-4b44-a074-4905a41859a7
# ╟─88e7fe9f-269b-4b5d-ba00-339b087905b7
# ╟─2d689b4d-f960-42df-8be1-48df5850d7ab
# ╠═9de8f52f-2203-47dd-a8ea-6683f931a3d4
# ╟─aec72d11-6118-42b4-9b10-7a2999bc7d65
# ╠═f5a0d070-4148-4b6e-a646-20ce191459b2
# ╟─a823cd75-b5a3-44d0-8148-1cd79a7b88a9
# ╟─c5ff0fe3-13c7-4799-aa9b-e2b1954aa3c1
# ╠═ce007d20-c0ce-4a30-94e7-f859a1d0feb2
# ╟─fa760409-d965-401b-b092-8eca18fe4323
# ╟─d2f2808a-2d11-4dd4-b464-ce7d304659a6
# ╠═000af3b3-9977-4d82-939e-bd1bcf96eeec
# ╠═ac04840b-48ec-4c20-ab8d-8ef8a1c0bbc6
# ╠═4da9ac8a-5776-4826-91f2-231aa4c68175
# ╟─79aae49b-5f17-42e7-97a3-7224474dd5cb
# ╠═637b9bb3-230d-4b1d-bba5-b6467e85757b
# ╟─62150e03-5224-4c56-a902-0bbcc14bda9f
# ╟─cc63f65f-25fd-42e1-91eb-ce8a335f57e0
# ╠═970c99a7-ead7-40ac-a5c9-a29da9627af7
# ╟─d10375db-3d72-416f-a570-948404269e94
# ╠═d38eb43f-98a7-43cf-a664-381c19601c28
# ╟─2abfed69-4ad2-428c-a404-478f48da7617
# ╟─ed0c57f6-c3de-4d42-a6d6-07939772ee20
# ╠═1197005b-fbfa-4bb1-a05d-7af1846f37f7
# ╠═657a8177-21d3-4dfe-aa95-3798b01656d9
# ╠═a297e3ce-505f-4ed6-89bb-e4b2cdb64d62
# ╠═8b408742-14b7-429d-be6d-91cfd3861fa3
# ╟─3a479306-07db-4ba2-b9f3-8cc5db4f63c4
# ╠═b224e6f9-2458-46a6-8e08-6ed716127031
# ╟─58267b9b-144c-43d4-aae1-a9cb8612a2df
# ╠═401fba49-1543-47af-bc53-33bca9b78708
# ╠═d36b16e3-20d4-43bb-8a28-98cde701b71e
# ╟─5ea5bcf8-455a-4db9-b8c3-59d02920a882
# ╠═cbd1e9b6-1659-44db-b863-fdad227890fa
# ╟─103ddd69-7062-4a3d-bf5d-42186014c425
# ╟─b4ce5c00-a2a3-4ff0-868b-f19cb60fe26d
# ╠═9c5e0daa-b400-44fb-9d24-3d29040a0703
# ╠═27a6a0e1-72ff-423c-adab-8ba732575715
# ╟─34eca2a0-0f8d-4746-8191-6e776e6ef4df
# ╟─36775c1e-9f19-46e4-8b15-723b73d5b020
# ╟─c8d40c5f-d7ce-48c6-929f-ed37c4b04416
# ╠═64159dd1-90ca-498f-b16b-6f4435c8bb9e
# ╠═3c5136ed-cee9-44de-a22d-a915c1ac9e43
# ╟─e7b58f8e-28f9-473d-a6f6-b682e820e80e
# ╟─e1774a13-97be-4b84-9a9c-92a1ffbb5926
# ╠═01c6ad1b-0b86-498b-9900-f30c05cada0f
# ╟─e5dcf256-31fc-45ad-8aa5-94b8fce96098
# ╟─7b8fe192-d7c3-4fe1-8364-15ea6a5994a6
# ╠═aa99c979-a843-4906-8e52-4d1c0eab1625
# ╟─ba2311dd-94f7-4138-8c52-bb7197622753
# ╟─662e4781-350e-4fe4-9e78-3889107cdefb
# ╠═97dc1424-05bf-467d-b52f-f321b8655af9
# ╠═1575bfac-b8c4-4c96-9526-7f4010428254
# ╟─367400cf-1288-479d-b8e0-936ebe1a85b8
# ╟─37aa9933-4113-4609-abd8-bdd830eb9275
# ╟─d0282eb9-36c8-4abe-8d7d-42adadf8eaf5
# ╠═b1d647f4-cd29-44de-ae73-0eaccd23ef98
# ╟─9eec6f8a-f7fd-404c-b253-6c37122c06bd
# ╠═e81a5bc0-6d0f-4691-8fb8-7726fcdac88e
# ╠═66e7dba4-9b42-436f-b2cf-46dfd1e064e6
# ╠═6d6a4a40-d76c-47fe-8c4b-d336c2d3ec2e
# ╠═032ce961-5871-45f1-8bd8-c4fe80a0a2be
# ╠═189eacb3-1139-4d9b-96bf-7270e9349f98
# ╠═d61d1050-ecf9-4b88-9408-0d36d3470093
# ╠═e1705e32-8bdd-4d87-810a-f4d57285c438
# ╠═1cb78ffb-c9b7-4fea-b2f7-d83f4c981d49
# ╠═d7088b57-c0ff-4678-bd6b-88fe07e2c90d
# ╠═0826f560-08a5-4831-8329-db5cf577540e
# ╠═57272c7c-3ee1-43b5-b7c2-06e8a7b81e19
# ╠═47939a55-56d2-4080-9c3b-4e0064c3f0ca
# ╠═cf181baf-d7c5-4adb-97cf-d0c61195a848
# ╠═650daf76-f09b-40b3-9db5-06b9f505fb1b
# ╠═93da1fec-3ce8-45ac-a6f2-f87f4424f38c
# ╟─5fbaae11-d5a3-4d43-b8db-cf08e8a5a234
# ╠═7c90367c-2dd4-410e-9c82-33009328a5e7
