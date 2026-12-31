### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ d58b3bb4-241f-49c2-8794-a1f1109614d5
using Pkg

# ╔═╡ 97114cbc-4c02-460d-bc9c-1154009dafc0
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 9184247e-d4e0-4fd2-a8d8-f63ec0042e17
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ 668b97ce-6162-4f81-8e53-4d2890a4e93f
md" ## Chapter 15.6 - Statistical modeling as software development: exercises."

# ╔═╡ 1c3e3de0-3388-481b-a1bb-83071f900753
md" ##### Set page layout for notebook."

# ╔═╡ a03e0915-15d2-4cc4-a408-7432b838217d
notebook_layout()

# ╔═╡ 8f703f25-92e6-4bdd-8b4b-4275c2ff219c
md"""
Exercises 15.1 to 15.4: exercise 3.1 (the random allocation game) turned into a function with input checks, refactoring with unit tests, an unreadable version of a model, and Stan's pedantic mode.

The models are fitted with DynamicHMC.jl. Pedantic mode (exercise 15.4) is a check of the Stan compiler with no counterpart for a Julia log density; its warnings are produced in the comparison section at the end, where CmdStan is loaded, and the text below says how each pattern shows up in a DynamicHMC model.
"""

# ╔═╡ 8c8dd67f-e1d7-409f-9be0-de190857e663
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

# ╔═╡ 5584a085-153b-4f20-8ec7-f8126a103210
md" ### Exercise 15.1: the random allocation game as a function."

# ╔═╡ 3c3259c9-a2b9-410f-9cc5-ae6824474d7e
md"""
Exercise 3.1: ``n`` participants each roll a die in private and win a prize on 4, 5 or 6; an honest participant claims with probability 1/2, a dishonest one always. With a proportion ``p`` of honest participants, a claim has probability ``1 - p/2``; ``p \sim \text{uniform}(0, 1)``.

```stan
data {
  int<lower=0> n;
  int<lower=0, upper=n> y;
}
parameters {
  real<lower=0, upper=1> p;
}
model {
  p ~ uniform(0, 1);
  y ~ binomial(n, 1 - p / 2);
}
```
###### Stan's `real<lower=0, upper=1>` is `as𝕀`; `check_args = false` lets the `Binomial` take the dual numbers of the automatic differentiation without an argument check (see `docs/Translation.md`).
"""

# ╔═╡ 1f6d7845-fd5a-4744-b553-057be1ce5d9f
begin
	struct Honesty
		n::Int
		y::Int
	end
	(m::Honesty)(θ) = logpdf(Uniform(0, 1), θ.p) + logpdf(Binomial(m.n, 1 - θ.p / 2; check_args = false), m.y)
	t_honesty = as((p = as𝕀,))
end;

# ╔═╡ 05f85d35-daf8-4600-a8a3-b83b725ff104
md"
(a) and (b) The function checks its inputs before sampling and returns the posterior of ``p``:
"

# ╔═╡ d78ee5a9-5fb5-4d3d-92af-7415ea0a5a46
"""
    honesty(n, y; seed = 1)

Posterior summary of the proportion `p` of honest participants when `y` of `n`
participants claim the prize. `n` and `y` must be integers with `0 ≤ y ≤ n`.
Warns when `y` is far below `n / 2`, which the model cannot explain.
"""
function honesty(n, y; seed = 1)
	(n isa Integer && y isa Integer) || throw(ArgumentError("n and y must be integers, got n = $n, y = $y"))
	n >= 0 || throw(ArgumentError("n must be non-negative, got $n"))
	0 <= y <= n || throw(ArgumentError("y must be between 0 and n = $n, got $y"))
	warning = ""
	if n > 0
		# probability of y or fewer claims if everyone is honest (the most claims-averse case)
		pval = cdf(Binomial(n, 0.5), y)
		pval < 0.001 && (warning = "only $y of $n claims: probability $(round(pval; sigdigits = 2)) even if all are honest; check the data")
	end
	p = posterior_df(dhmc_sample(Honesty(n, y), t_honesty; rng = Xoshiro(seed))).p
	(n = n, y = y, mean = mean(p), q5 = quantile(p, 0.05), q95 = quantile(p, 0.95), warning = warning)
end;

# ╔═╡ 311f3292-f795-461b-898f-0615047c391b
DataFrame([honesty(171, 111), honesty(10, 0), honesty(10, 10), honesty(0, 0), honesty(10, 5), honesty(200, 50)])

# ╔═╡ d6ea90f5-3404-45c0-9c2d-83fa17f051fb
md"
The extreme cases give sensible answers: ``y = 0`` puts ``p`` near 1 (the model cannot go above 1, and the function also warns: no claims among 10 honest participants has probability 0.001), ``y = n`` pulls ``p`` toward 0 (posterior mean 0.17; ten claims are quite likely even with some honest players), and ``n = y = 0`` returns the uniform prior (mean 0.5, interval (0.05, 0.95)).
"

# ╔═╡ 05c9fb17-db47-4cf2-843e-a11204bc1aa2
run_checks([
	"negative n is rejected" => () -> (try honesty(-1, 0); false catch e; e isa ArgumentError end),
	"non-integer y is rejected" => () -> (try honesty(10, 2.5); false catch e; e isa ArgumentError end),
	"y > n is rejected" => () -> (try honesty(10, 11); false catch e; e isa ArgumentError end),
	"negative y is rejected" => () -> (try honesty(10, -1); false catch e; e isa ArgumentError end),
	"n = y = 0 returns the prior" => () -> (h = honesty(0, 0); abs(h.mean - 0.5) < 0.02),
	"posterior mean decreases with y" => () -> issorted([honesty(50, y).mean for y in 25:5:50]; rev = true),
])

# ╔═╡ 8f751193-3b71-48be-9901-8a257b03d144
md"
(c) ``n = 200`` and ``y = 50`` is possible under the binomial model only with a probability of about ``10^{-13}`` even if everyone is honest; the posterior simply piles up at ``p = 1``, which hides the problem. The function should not stop (a fit is still useful for debugging), but it should say loudly that the data contradict the model, as the `warning` field does. The threshold is a choice; here, a tail probability below 0.001 under the most favorable value ``p = 1``.
"

# ╔═╡ 6be64962-0404-43fb-9472-d661e56952a4
md" ### Exercise 15.2: making code more modular."

# ╔═╡ ae571c88-6ad5-44e2-9721-f51d1866becb
md"
The old code: the bioassay simulation and fit from the chapter 3 and 14 notebooks, written inline, with the design and the prior repeated wherever they are needed:
"

# ╔═╡ 85d9665a-df23-48b0-8871-964adde385b7
old_version = """
let
	rng = Xoshiro(1)
	a = 5randn(rng); b = abs(5randn(rng))
	y = rand.(rng, Binomial.(5, logistic.(a .+ b .* [-0.86, -0.3, -0.05, 0.73])))
	r = dhmc_sample(BioModel([-0.86, -0.3, -0.05, 0.73], fill(5, 4), y, 5.0), t_bio; rng = Xoshiro(1))
	p = posterior_df(r)
	(mean(p.a), mean(p.b))
end
""";

# ╔═╡ 9e8f3396-3741-4b82-9702-d6e39c49e68f
md"""
The new code separates the pieces: the design, a prior draw, the data model, packaging the data for the model, and the summary. Each has one job and can be tested on its own, without sampling. The bioassay model:

```stan
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=0> N;
  array[J] int<lower=0> y;
  real<lower=0> sigma0;
}
parameters {
  real a;
  real<lower=0> b;
}
model {
  a ~ normal(0, sigma0);
  b ~ normal(0, sigma0);
  y ~ binomial_logit(N, a + b * x);
}
```
"""

# ╔═╡ 037112d7-338b-4e37-8a7b-f7a24be0f98b
begin
	struct BioModel
		x::Vector{Float64}
		N::Vector{Int}
		y::Vector{Int}
		sigma0::Float64
	end
	BioModel(d::NamedTuple) = BioModel(d.x, d.N, d.y, d.sigma0)
	(m::BioModel)(θ) = logpdf(Normal(0, m.sigma0), θ.a) + logpdf(Normal(0, m.sigma0), θ.b) +
		sum(binomial_logit_lpmf(m.y[j], m.N[j], θ.a + θ.b * m.x[j]) for j in eachindex(m.y))
	t_bio = as((a = asℝ, b = asℝ₊))
end;

# ╔═╡ 67556ec2-5474-4e13-ba60-4fef951e9c51
begin
	const BIOASSAY_DOSES = [-0.86, -0.3, -0.05, 0.73]
	bioassay_design(; x = BIOASSAY_DOSES, n = fill(5, length(x))) =
		(length(x) == length(n) && all(>=(0), n)) ? (x = x, n = n) : throw(ArgumentError("x and n must have the same length and n ≥ 0"))
	draw_prior(rng; sigma0 = 5.0) = (a = sigma0 * randn(rng), b = abs(sigma0 * randn(rng)))
	death_probability(θ, x) = logistic.(θ.a .+ θ.b .* x)
	simulate_deaths(rng, θ, design) = rand.(rng, Binomial.(design.n, death_probability(θ, design.x)))
	bioassay_data(design, y; sigma0 = 5.0) = (J = length(design.x), x = design.x, N = design.n, y = y, sigma0 = sigma0)
	posterior_means(r) = (p = posterior_df(r); (a = mean(p.a), b = mean(p.b)))
	function simulate_and_fit(rng; design = bioassay_design(), sigma0 = 5.0)
		θ = draw_prior(rng; sigma0)
		y = simulate_deaths(rng, θ, design)
		r = dhmc_sample(BioModel(bioassay_data(design, y; sigma0)), t_bio; rng = Xoshiro(1))
		(truth = θ, estimate = posterior_means(r))
	end
end;

# ╔═╡ 1d7461ca-6f28-429c-8fe0-8c9a6f90ab16
md" (b) Unit tests for the components:"

# ╔═╡ 23f2133c-e7f1-41eb-b67f-b88a837d5729
run_checks([
	"design: default has 4 groups of 5" => () -> bioassay_design().n == fill(5, 4),
	"design: mismatched lengths are rejected" => () -> (try bioassay_design(; x = [0.0, 1.0], n = [5]); false catch e; e isa ArgumentError end),
	"prior: b is never negative" => () -> all(draw_prior(Xoshiro(i)).b >= 0 for i in 1:1000),
	"prior: sd of a is sigma0" => () -> (rng = Xoshiro(3); isapprox(std([draw_prior(rng; sigma0 = 2.0).a for _ in 1:20_000]), 2; rtol = 0.03)),
	"death probability: 1/2 at x = -a/b" => () -> death_probability((a = 1.0, b = 2.0), [-0.5])[1] ≈ 0.5,
	"death probability: increases with dose for b > 0" => () -> issorted(death_probability((a = 0.0, b = 3.0), sort(randn(10)))),
	"simulated deaths are within 0:n" => () -> (d = bioassay_design(); y = simulate_deaths(Xoshiro(4), (a = 0.0, b = 1.0), d); all(0 .<= y .<= d.n)),
	"simulated deaths: all die when b is huge and x > 0" => () -> simulate_deaths(Xoshiro(5), (a = 0.0, b = 1e6), bioassay_design(; x = [0.1, 0.5])) == [5, 5],
	"model data has the fields of the Stan data block" => () -> keys(bioassay_data(bioassay_design(), zeros(Int, 4))) == (:J, :x, :N, :y, :sigma0),
	"model data builds the model" => () -> BioModel(bioassay_data(bioassay_design(), zeros(Int, 4))) isa BioModel,
])

# ╔═╡ 2839e97d-bfac-4c40-82e3-ac1da381d0da
simulate_and_fit(Xoshiro(1))

# ╔═╡ 76e4169a-7146-4b69-9db9-481925b389ac
md"
The old version hard-codes the doses twice, the group size and the prior scale inside expressions; a change of design means editing several lines and hoping they stay consistent. The new version has one place for each decision, names that say what each step does, and tests that run in milliseconds without sampling. `simulate_and_fit` is also exactly the generator that SBC (Chapter 14) needs.
"

# ╔═╡ 3ee3aac5-bfa8-45f9-ab12-73b5071f92db
md" ### Exercise 15.3: a less readable model."

# ╔═╡ 1ef93ace-a618-477e-a9c0-4420926fe562
md"""
The bioassay program, rewritten to be fully functional but hard to read: meaningless names, no constraints declared (the positivity of ``b`` is done with `exp` by hand, so the prior needs a Jacobian term written out), a hand-coded log density instead of `binomial_logit`, and magic numbers:

```stan
data { int q; vector[q] w; array[q] int k; array[q] int h; real z; }
parameters { real t1; real t2; }
model {
  target += -0.5 * square(t1 / z) - 0.5 * square(exp(t2) / z) + t2;
  for (i in 1:q) target += h[i] * (t1 + exp(t2) * w[i]) - k[i] * log1p_exp(t1 + exp(t2) * w[i]);
}
generated quantities { real r = exp(t2); }
```
###### The unreadable translation is just as unreadable in Julia: both parameters unconstrained, the same hand-written density; the generated quantity `r` is computed from the draws.
"""

# ╔═╡ 7835fae9-6604-4127-afcd-a72484554cc6
begin
	struct U
		q::Int; w::Vector{Float64}; k::Vector{Int}; h::Vector{Int}; z::Float64
	end
	function (m::U)(θ)
		(; t1, t2) = θ
		lp = -0.5 * abs2(t1 / m.z) - 0.5 * abs2(exp(t2) / m.z) + t2
		for i in 1:m.q
			lp += m.h[i] * (t1 + exp(t2) * m.w[i]) - m.k[i] * log1pexp(t1 + exp(t2) * m.w[i])
		end
		lp
	end
	t_u = as((t1 = asℝ, t2 = asℝ))
end;

# ╔═╡ e2a579eb-5598-4b9d-afdf-03622c1d9cc2
begin
	bio = CSV.read(bw_datadir("bioassay", "bioassay.csv"), DataFrame)
	bio_data = (J = 4, x = Float64.(bio.dose), N = bio.batch_size, y = bio.deaths, sigma0 = 5.0)
	u_data = (q = 4, w = Float64.(bio.dose), k = bio.batch_size, h = bio.deaths, z = 5.0)
	post_readable = posterior_df(dhmc_sample(BioModel(bio_data), t_bio; ndraws = 4000, rng = Xoshiro(3)))
	post_unreadable = posterior_df(dhmc_sample(U(u_data...), t_u; ndraws = 4000, rng = Xoshiro(3)))
	post_unreadable.r = exp.(post_unreadable.t2)
	DataFrame(program = ["readable", "unreadable"], mean_a = [mean(post_readable.a), mean(post_unreadable.t1)],
		mean_b = [mean(post_readable.b), mean(post_unreadable.r)],
		sd_b = [std(post_readable.b), std(post_unreadable.r)],
		q95_b = [quantile(post_readable.b, 0.95), quantile(post_unreadable.r, 0.95)])
end

# ╔═╡ 8ec9897b-a890-4efd-a552-cffe8c979cde
md"
The same posterior. What was done: names (`q`, `w`, `k`, `h`, `z`, `t1`, `t2`) carry no meaning; data are declared without bounds, so wrong data are not caught when they are read; the constraint ``b > 0`` is a hand-made `exp` transform with its Jacobian (``+ t_2``) added by hand, an easy term to forget (in the readable Julia version `asℝ₊` adds it); the binomial log likelihood is written out (dropping the constant binomial coefficient, which is correct but not obvious); and the prior scale is just `z`. The readable program says all of this in its declarations and distribution names.
"

# ╔═╡ 78e21984-ad1b-4908-b174-ed7b93ff72a3
md" ### Exercise 15.4: pedantic mode."

# ╔═╡ bad1cbc3-0607-4895-a235-d9b0b3d02de7
md"
(a) Three patterns that pedantic mode flags (the warnings of `stanc --warn-pedantic`, through `stanc_warnings`, are in the comparison section at the end):

1. **A parameter without a prior, or declared but not used.** An improper flat prior is often unintended and can give an improper posterior; an unused parameter is usually a typo (for example `sigma_y` declared, `sigma` used), and it has an improper flat posterior that never converges. In a DynamicHMC model the same mistake is an element of the transformation that the log density never uses; nothing warns, and `dhmc_summary` shows a parameter that drifts without converging.
2. **A uniform distribution on a parameter without matching bounds.** A `uniform(0, 10)` prior on an unconstrained parameter makes the density zero outside the interval, which the sampler meets as hard rejections; usually the bounds were forgotten in the declaration, or a soft constraint was meant. In Julia: `logpdf(Uniform(0, 10), mu)` with `mu` from `asℝ` gives ``-\infty`` outside; the matching transformation is `as(Real, 0, 10)` (see `docs/Translation.md`).
3. **A non-linear transform of a parameter on the left of `~`.** `log(sigma) ~ normal(0, 1)` needs a Jacobian term to mean what it says; without it, the implied prior on `sigma` is not lognormal. In Julia `logpdf(Normal(0, 1), log(sigma))` has the same problem; `logpdf(LogNormal(0, 1), sigma)` says what is meant.
"

# ╔═╡ d4626938-800c-4ffc-a9cd-192c0fd3bea2
md"""
(b) A model that pedantic mode flags but that does what we want: a response that is symmetric in ``\mu``, written with an `if` on the parameter. Pedantic mode warns that control flow depends on a parameter (which can make the density discontinuous, but here both branches agree at ``\mu = 0``), and it calls the data `y` a parameter on the left of two `~` statements, which is a false positive:

```stan
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0, 1);
  sigma ~ normal(0, 1);
  if (mu > 0)
    y ~ normal(mu, sigma);
  else
    y ~ normal(-mu, sigma);
}
```
"""

# ╔═╡ 94f3c3db-1888-48ca-805f-50ab467831de
begin
	struct SymmetricIf
		y::Vector{Float64}
	end
	function (m::SymmetricIf)(θ)
		(; mu, sigma) = θ
		lp = logpdf(Normal(0, 1), mu) + logpdf(Normal(0, 1), sigma)
		if mu > 0
			lp + loglikelihood(Normal(mu, sigma), m.y)
		else
			lp + loglikelihood(Normal(-mu, sigma), m.y)
		end
	end
	t_symmetric = as((mu = asℝ, sigma = asℝ₊))
end;

# ╔═╡ da3f4771-1616-443b-b70d-44bad7d91f1a
md"""
The rewritten version, without the `if`:
```stan
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0, 1);
  sigma ~ normal(0, 1);
  y ~ normal(abs(mu), sigma);
}
```
"""

# ╔═╡ e72e661d-4f69-445c-b86e-c60c8e15f5b3
begin
	struct SymmetricAbs
		y::Vector{Float64}
	end
	(m::SymmetricAbs)(θ) = logpdf(Normal(0, 1), θ.mu) + logpdf(Normal(0, 1), θ.sigma) +
		loglikelihood(Normal(abs(θ.mu), θ.sigma), m.y)
end;

# ╔═╡ 35039793-3a3a-46e2-bb02-99a4a25ea4b2
begin
	y_sym = 1.5 .+ randn(Xoshiro(153), 30)
	r_f1 = dhmc_sample(SymmetricIf(y_sym), t_symmetric; rng = Xoshiro(4))
	r_f2 = dhmc_sample(SymmetricAbs(y_sym), t_symmetric; rng = Xoshiro(4))
	f1, f2 = posterior_df(r_f1), posterior_df(r_f2)
	DataFrame(version = ["if on mu", "abs(mu)"], mean_abs_mu = [mean(abs.(f1.mu)), mean(abs.(f2.mu))],
		mean_sigma = [mean(f1.sigma), mean(f2.sigma)], fraction_mu_positive = [mean(f1.mu .> 0), mean(f2.mu .> 0)])
end

# ╔═╡ 62d6e4dd-5494-465e-be39-159fe370cf16
DataFrame(version = ["if on mu", "abs(mu)"],
	fraction_mu_positive_per_chain = [[mean(c .> 0) for c in eachcol(draws_matrix(r, "mu"))] for r in [r_f1, r_f2]])

# ╔═╡ eb8bfd7c-6353-4de7-b921-101cd86a2f35
md"
The rewritten version gives the same posterior (bimodal in ``\mu``, symmetric around 0, with the same ``|\mu|`` and ``\sigma``). The two modes, near ``\pm 1.5``, are far apart compared with their width, so each chain stays in the mode where it started: the fraction of positive ``\mu`` is that of the chains that started positive, and it differs between runs and between samplers. Pedantic mode has no warnings for this version (see the comparison section).

(c) A common error that pedantic mode does not catch: passing a variance where Stan expects a standard deviation, as in `y ~ normal(mu, sigma2)` with `sigma2` meant as a variance, or `normal(0, tau^2)` for a prior meant to have variance ``\tau^2``. Stan's normal takes the sd, R's `dnorm` too, but BUGS and JAGS use the precision, so code translated between them is prone to this (Julia's `Normal(mu, sigma)` also takes the sd). Stan cannot know what a variable means, but a parser-level check can use names: flag a variable whose name marks it as a variance or precision (`sigma2`, `sigma_sq`, `sigmasq`, `var_*`, `*_var`, `tau2`, `prec*`) or a squared expression (`^2`, `square(...)`) used as the scale argument of `normal`, `student_t`, `cauchy`, `lognormal` or `double_exponential`. The definition, as code:
"

# ╔═╡ 650a7b17-b618-4011-b656-cf68bbb2ea4b
function check_variance_as_scale(src::AbstractString)
	dists = "normal|student_t|cauchy|lognormal|double_exponential"
	varname = raw"(?:sigma_?sq|sigma2|tau2|tau_?sq|var_\w+|\w+_var|prec\w*)"
	findings = String[]
	for m in eachmatch(Regex("\\b($dists)\\s*\\(([^;]*)\\)"), src)
		args = split(m.captures[2], ",")
		scale = strip(args[end])                       # the scale is the last argument
		if occursin(Regex("^$varname\$"), scale) || occursin(r"\^\s*2|square\(", scale)
			push!(findings, "$(m.captures[1]) has scale `$scale`, which looks like a variance or precision")
		end
	end
	isempty(findings) ? "no findings" : join(findings, "\n")
end;

# ╔═╡ a84407f5-ad52-49fc-a14a-a4fe9313fd16
variance_examples = [
	"variance as scale" => "parameters { real mu; real<lower=0> sigma2; } model { mu ~ normal(0, 1); sigma2 ~ normal(0, 1); y ~ normal(mu, sigma2); }",
	"squared prior scale" => "parameters { real<lower=0> tau; vector[8] theta; } model { theta ~ normal(0, tau^2); }",
	"correct code" => "parameters { real mu; real<lower=0> sigma; } model { mu ~ normal(0, 1); y ~ normal(mu, sigma); }"];

# ╔═╡ 8fccf098-abc1-4a1b-9650-75a67936109f
DataFrame(example = first.(variance_examples), variance_check = check_variance_as_scale.(last.(variance_examples)))

# ╔═╡ ae754a73-10ff-4cce-8e29-68da9382c960
md"
Pedantic mode is silent on all three (see the comparison section); the name-based check flags the first two and passes the third. Like pedantic mode it can give false positives (a variable named `tau2` might be an sd), so it should warn, not fail.
"

# ╔═╡ e596cb9d-701b-4308-a89c-b0fd3b337e73
md" ### Comparison with Stan.

###### The Stan programs of this notebook, run with CmdStan.jl with the same data and seeds, and both posteriors side by side (`z` is the difference of the means in units of Stan's posterior sd). Set `BWP_STAN=true` (and have a CmdStan installation) to run them."

# ╔═╡ 9839f8e4-4e96-4075-a6c7-00b0296a5423
stan_honesty = "
data {
  int<lower=0> n;
  int<lower=0, upper=n> y;
}
parameters {
  real<lower=0, upper=1> p;
}
model {
  p ~ uniform(0, 1);
  y ~ binomial(n, 1 - p / 2);
}
";

# ╔═╡ d0c7d7dc-65b0-43a3-b240-8a8e20cbd0d8
stan_bio = "
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=0> N;
  array[J] int<lower=0> y;
  real<lower=0> sigma0;
}
parameters {
  real a;
  real<lower=0> b;
}
model {
  a ~ normal(0, sigma0);
  b ~ normal(0, sigma0);
  y ~ binomial_logit(N, a + b * x);
}
";

# ╔═╡ 3a74a22d-fe98-44f7-ae43-ba4375b6545c
stan_unreadable = "
data { int q; vector[q] w; array[q] int k; array[q] int h; real z; }
parameters { real t1; real t2; }
model {
  target += -0.5 * square(t1 / z) - 0.5 * square(exp(t2) / z) + t2;
  for (i in 1:q) target += h[i] * (t1 + exp(t2) * w[i]) - k[i] * log1p_exp(t1 + exp(t2) * w[i]);
}
generated quantities { real r = exp(t2); }
";

# ╔═╡ 08da51a1-8554-4f01-b7ad-6fd4fdfab4f3
begin
	stan_flagged = "
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0, 1);
  sigma ~ normal(0, 1);
  if (mu > 0)
    y ~ normal(mu, sigma);
  else
    y ~ normal(-mu, sigma);
}
"
	stan_rewritten = replace(stan_flagged, "  if (mu > 0)\n    y ~ normal(mu, sigma);\n  else\n    y ~ normal(-mu, sigma);\n" => "  y ~ normal(abs(mu), sigma);\n")
end;

# ╔═╡ 047cbe91-e6cd-42ba-9d68-5705a68b60ed
# Set to true to fit the Stan programs and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ e5b638b2-df2b-46b1-95b9-a96a1734c8d1
if compare_stan
	using CmdStan
end

# ╔═╡ 6f5f90f4-441b-4ecf-8b04-41c65c9bf9cd
md"
Exercise 15.4: the warnings of Stan's pedantic mode (`stanc --warn-pedantic`, through `stanc_warnings`). (a) the three patterns and two more:
"

# ╔═╡ 5959a17c-fb6f-46f9-9645-a2846dae808d
pedantic_examples = [
	"no prior, unused parameter" => "data { int N; vector[N] y; } parameters { real mu; real<lower=0> sigma; real tau; } model { y ~ normal(mu, sigma); }",
	"uniform without bounds" => "data { int N; vector[N] y; } parameters { real mu; real<lower=0> sigma; } model { mu ~ uniform(0, 10); sigma ~ normal(0, 1); y ~ normal(mu, sigma); }",
	"transform on the left of ~" => "data { int N; vector[N] y; } parameters { real<lower=0> sigma; real mu; } model { log(sigma) ~ normal(0, 1); mu ~ normal(0, 1); y ~ normal(mu, sigma); }",
	"scale parameter without lower bound" => "data { int N; vector[N] y; } parameters { real mu; real sigma; } model { mu ~ normal(0, 1); sigma ~ normal(0, 1); y ~ normal(mu, sigma); }",
	"inverse-gamma(0.001, 0.001)" => "data { int N; vector[N] y; } parameters { real mu; real<lower=0> sigma; } model { mu ~ normal(0, 1); sigma ~ inv_gamma(0.001, 0.001); y ~ normal(mu, sigma); }",
];

# ╔═╡ 962e7508-25f4-4c36-ab71-b5f5218301c1
if compare_stan
	Base.Text(join(["== $name\n" * stanc_warnings(src) for (name, src) in pedantic_examples], "\n"))
end

# ╔═╡ d7c85ace-be0d-42c1-b87f-e262963e181c
md"
(b) the flagged program and its rewrite, and (c) pedantic mode on the variance-as-scale examples:
"

# ╔═╡ 344fde1d-ba6a-41e7-9e19-9da3b7298381
if compare_stan
	Base.Text("== flagged\n" * stanc_warnings(stan_flagged) * "\n== rewritten\n" * stanc_warnings(stan_rewritten))
end

# ╔═╡ 393fc695-5d02-4b02-b79f-0dd40a6049ea
if compare_stan
	DataFrame(example = first.(variance_examples),
		stanc_pedantic = [isempty(strip(stanc_warnings("data { int N; vector[N] y; } " * s))) ? "no warnings" : "warnings" for s in last.(variance_examples)],
		variance_check = check_variance_as_scale.(last.(variance_examples)))
end

# ╔═╡ ab88e488-24f9-44a3-a4f3-b0bb6e640816
md"
The posteriors. For the honesty model the data of the first row of exercise 15.1 (``n = 171``, ``y = 111``). The two symmetric models of exercise 15.4 (b) are compared on ``\sigma`` only: ``\mu`` is bimodal and its mean depends on how many chains happen to start in the positive mode, so it is compared through ``|\mu|`` below.
"

# ╔═╡ 088e0bfa-218d-42d0-95a7-c84be4a61bb2
if compare_stan
	post_honesty = posterior_df(dhmc_sample(Honesty(171, 111), t_honesty; rng = Xoshiro(1)))
	res_honesty = compare_with_stan("honesty", stan_honesty, (n = 171, y = 111), post_honesty; seed = 1)
	res_honesty.comparison
end

# ╔═╡ e38b4aa1-c3eb-4c98-9f5f-bd67e1b2f693
if compare_stan
	res_bio = compare_with_stan("bioassay", stan_bio, bio_data, post_readable;
		method = Sample(; num_samples = 4000), seed = 3)
	res_bio.comparison
end

# ╔═╡ 95810c19-d184-4a67-9b66-2f224bbc9010
if compare_stan
	res_unreadable = compare_with_stan("unreadable", stan_unreadable, u_data, post_unreadable;
		method = Sample(; num_samples = 4000), seed = 3)
	res_unreadable.comparison
end

# ╔═╡ e7a1a167-9e3a-49ef-b7f8-5aff09700d2f
if compare_stan
	res_flagged = compare_with_stan("flagged", stan_flagged, (N = 30, y = y_sym), f1; params = [:sigma], seed = 4)
	res_flagged.comparison
end

# ╔═╡ 7506fb7d-71bc-4a42-8d1e-f390e8adaa5e
if compare_stan
	res_rewritten = compare_with_stan("rewritten", stan_rewritten, (N = 30, y = y_sym), f2; params = [:sigma], seed = 4)
	res_rewritten.comparison
end

# ╔═╡ a429e893-081c-4867-b03c-d039a44292fe
if compare_stan
	DataFrame(map([("if on mu", f1, res_flagged), ("abs(mu)", f2, res_rewritten)]) do (name, f, res)
		mu_stan = posterior_df(res.fit).mu
		(version = name, mean_abs_mu_dhmc = mean(abs.(f.mu)), mean_abs_mu_stan = mean(abs.(mu_stan)),
		 z_abs_mu = (mean(abs.(f.mu)) - mean(abs.(mu_stan))) / std(abs.(mu_stan)),
		 fraction_mu_positive_dhmc = mean(f.mu .> 0), fraction_mu_positive_stan = mean(mu_stan .> 0))
	end)
end

# ╔═╡ 774867fe-2533-41bd-9278-4d02423dc33d
if compare_stan
	stan_comparison = vcat(res_honesty.comparison, res_bio.comparison, res_unreadable.comparison,
		res_flagged.comparison, res_rewritten.comparison; cols = :union)
end

# ╔═╡ 1b5e167b-dc9a-4f93-a17f-1f358062b046
md"
###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another; the first run of a model includes Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`), and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable).
"

# ╔═╡ b00a0af7-aa1e-4aa5-8829-0fc56384e4d5
if compare_stan
	stan_timing = DataFrame([res_honesty.timing, res_bio.timing, res_unreadable.timing, res_flagged.timing,
		res_rewritten.timing])
end

# ╔═╡ Cell order:
# ╠═d58b3bb4-241f-49c2-8794-a1f1109614d5
# ╠═97114cbc-4c02-460d-bc9c-1154009dafc0
# ╠═9184247e-d4e0-4fd2-a8d8-f63ec0042e17
# ╟─668b97ce-6162-4f81-8e53-4d2890a4e93f
# ╟─1c3e3de0-3388-481b-a1bb-83071f900753
# ╠═a03e0915-15d2-4cc4-a408-7432b838217d
# ╟─8f703f25-92e6-4bdd-8b4b-4275c2ff219c
# ╠═8c8dd67f-e1d7-409f-9be0-de190857e663
# ╟─5584a085-153b-4f20-8ec7-f8126a103210
# ╟─3c3259c9-a2b9-410f-9cc5-ae6824474d7e
# ╠═1f6d7845-fd5a-4744-b553-057be1ce5d9f
# ╟─05f85d35-daf8-4600-a8a3-b83b725ff104
# ╠═d78ee5a9-5fb5-4d3d-92af-7415ea0a5a46
# ╠═311f3292-f795-461b-898f-0615047c391b
# ╟─d6ea90f5-3404-45c0-9c2d-83fa17f051fb
# ╠═05c9fb17-db47-4cf2-843e-a11204bc1aa2
# ╟─8f751193-3b71-48be-9901-8a257b03d144
# ╟─6be64962-0404-43fb-9472-d661e56952a4
# ╟─ae571c88-6ad5-44e2-9721-f51d1866becb
# ╠═85d9665a-df23-48b0-8871-964adde385b7
# ╟─9e8f3396-3741-4b82-9702-d6e39c49e68f
# ╠═037112d7-338b-4e37-8a7b-f7a24be0f98b
# ╠═67556ec2-5474-4e13-ba60-4fef951e9c51
# ╟─1d7461ca-6f28-429c-8fe0-8c9a6f90ab16
# ╠═23f2133c-e7f1-41eb-b67f-b88a837d5729
# ╠═2839e97d-bfac-4c40-82e3-ac1da381d0da
# ╟─76e4169a-7146-4b69-9db9-481925b389ac
# ╟─3ee3aac5-bfa8-45f9-ab12-73b5071f92db
# ╟─1ef93ace-a618-477e-a9c0-4420926fe562
# ╠═7835fae9-6604-4127-afcd-a72484554cc6
# ╠═e2a579eb-5598-4b9d-afdf-03622c1d9cc2
# ╟─8ec9897b-a890-4efd-a552-cffe8c979cde
# ╟─78e21984-ad1b-4908-b174-ed7b93ff72a3
# ╟─bad1cbc3-0607-4895-a235-d9b0b3d02de7
# ╟─d4626938-800c-4ffc-a9cd-192c0fd3bea2
# ╠═94f3c3db-1888-48ca-805f-50ab467831de
# ╟─da3f4771-1616-443b-b70d-44bad7d91f1a
# ╠═e72e661d-4f69-445c-b86e-c60c8e15f5b3
# ╠═35039793-3a3a-46e2-bb02-99a4a25ea4b2
# ╠═62d6e4dd-5494-465e-be39-159fe370cf16
# ╟─eb8bfd7c-6353-4de7-b921-101cd86a2f35
# ╠═650a7b17-b618-4011-b656-cf68bbb2ea4b
# ╠═a84407f5-ad52-49fc-a14a-a4fe9313fd16
# ╠═8fccf098-abc1-4a1b-9650-75a67936109f
# ╟─ae754a73-10ff-4cce-8e29-68da9382c960
# ╟─e596cb9d-701b-4308-a89c-b0fd3b337e73
# ╠═9839f8e4-4e96-4075-a6c7-00b0296a5423
# ╠═d0c7d7dc-65b0-43a3-b240-8a8e20cbd0d8
# ╠═3a74a22d-fe98-44f7-ae43-ba4375b6545c
# ╠═08da51a1-8554-4f01-b7ad-6fd4fdfab4f3
# ╠═047cbe91-e6cd-42ba-9d68-5705a68b60ed
# ╠═e5b638b2-df2b-46b1-95b9-a96a1734c8d1
# ╟─6f5f90f4-441b-4ecf-8b04-41c65c9bf9cd
# ╠═5959a17c-fb6f-46f9-9645-a2846dae808d
# ╠═962e7508-25f4-4c36-ab71-b5f5218301c1
# ╟─d7c85ace-be0d-42c1-b87f-e262963e181c
# ╠═344fde1d-ba6a-41e7-9e19-9da3b7298381
# ╠═393fc695-5d02-4b02-b79f-0dd40a6049ea
# ╟─ab88e488-24f9-44a3-a4f3-b0bb6e640816
# ╠═088e0bfa-218d-42d0-95a7-c84be4a61bb2
# ╠═e38b4aa1-c3eb-4c98-9f5f-bd67e1b2f693
# ╠═95810c19-d184-4a67-9b66-2f224bbc9010
# ╠═e7a1a167-9e3a-49ef-b7f8-5aff09700d2f
# ╠═7506fb7d-71bc-4a42-8d1e-f390e8adaa5e
# ╠═a429e893-081c-4867-b03c-d039a44292fe
# ╠═774867fe-2533-41bd-9278-4d02423dc33d
# ╟─1b5e167b-dc9a-4f93-a17f-1f358062b046
# ╠═b00a0af7-aa1e-4aa5-8829-0fc56384e4d5
