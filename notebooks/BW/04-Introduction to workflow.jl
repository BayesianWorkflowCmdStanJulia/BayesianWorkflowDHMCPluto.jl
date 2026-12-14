### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 9379fa52-91b2-27f3-fd82-5ef8930eb3dd
using Pkg

# ╔═╡ 315b73f2-1d68-8799-2b37-a21f5220c577
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 6e9e1c13-b134-5849-ee7a-39efab40e079
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ abdea6ce-c59c-fcbe-939e-20922a67c919
md" ## Chapter 4 - Introduction to workflow: Modeling performance on a multiple choice exam."

# ╔═╡ f96e4112-e84b-b491-6cd5-0fd1b4c8bb9e
md" ##### Set page layout for notebook."

# ╔═╡ e87ff880-c7fd-0146-faae-30b4d411da7b
notebook_layout()

# ╔═╡ b14299d9-62d7-746c-9f71-70a13299a08e
md"
This notebook follows Chapter 4 and the case study `multiple_choice/multiple_choice.R` of the book. The data are the answers of 32 students to a 24-question multiple-choice exam (4 options per question). The goal is to check that each question discriminates between weaker and stronger students. The simulation experiment of Section 4.4 is not in the book's code; it is written here from the description in the text.

The Stan programs of the CmdStan notebook are shown as Stan code, each followed by its DynamicHMC.jl translation. The Stan programs themselves run only in the comparison section at the end of the notebook.
"

# ╔═╡ e6f3160f-7034-4cc7-88e9-cf56afb91492
md" ### The data."

# ╔═╡ df76cbd8-bec7-8bcd-118c-63f247068d2f
begin
	responses = CSV.read(bw_datadir("multiple_choice", "final_exam_responses.csv"), DataFrame)
	answers_0 = CSV.read(bw_datadir("multiple_choice", "final_exam_answers.csv"), DataFrame)
	J, K = size(responses)          # students, items
end

# ╔═╡ fbb8550f-28db-1ceb-b031-807c86823fc0
score_correct(answers) = Int.(Matrix(responses) .== Matrix(answers));

# ╔═╡ d1b45dec-a612-08c2-6a99-a94b87e8a327
begin
	correct_0 = score_correct(answers_0)
	score_0 = vec(sum(correct_0; dims = 2))
	(score_range = extrema(score_0), mean_score = mean(score_0),
	 correct_per_item = sort(vec(sum(correct_0; dims = 1))))
end

# ╔═╡ 789223d3-85c9-c52f-446a-587e58ecff5a
md"
Some helpers used throughout: a jittered score to avoid overplotting, the standardized score ``x^{\text{adj}} = (x - m)/s``, and the items in order of their number of correct answers (hardest first), labeled A to X by their position on the exam.
"

# ╔═╡ c709de34-3439-c842-72e8-673146a22005
begin
	Random.seed!(123)
	jitter = 0.6 .* rand(J) .- 0.3
	standardize(x) = (x .- mean(x)) ./ std(x)
	item_order(correct) = sortperm(vec(sum(correct; dims = 1)))
	item_letter = string.('A':'X')
end;

# ╔═╡ 4bfa67d6-99b2-f690-5662-5f3b0c6246c7
function curve_grid(title, xlab, xvar, ys, curves, labels; guess = 0.0, ndraws = 50,
		xrange = (minimum(xvar) - 0.3, maximum(xvar) + 0.3))
	# curves[k] = (a = draws, b = draws, a_hat, b_hat) for panel k, in plotting order
	f = Figure(; size = (1200, 800))
	Label(f[0, 1:6], title; fontsize = 18)
	xs = range(xrange...; length = 60)
	g(η) = guess + (1 - guess) * logistic(η)
	for (p, c) in enumerate(curves)
		row, col = fldmod1(p, 6)
		ax = Axis(f[row, col]; title = labels[p], titlesize = 12,
			xlabel = row == 4 ? xlab : "", ylabel = col == 1 ? "Pr (correct answer)" : "",
			yticks = [0, 0.5, 1], xticklabelsvisible = row == 4, yticklabelsvisible = col == 1)
		ylims!(ax, 0, 1)
		for s in round.(Int, range(1, length(c.a); length = ndraws))
			lines!(ax, xs, g.(c.a[s] .+ c.b[s] .* xs); color = (:red, 0.25), linewidth = 0.5)
		end
		lines!(ax, xs, g.(c.a_hat .+ c.b_hat .* xs); color = :blue, linewidth = 2)
		scatter!(ax, xvar, 0.5 .+ 0.96 .* (ys[p] .- 0.5); color = :black, markersize = 4)
	end
	f
end;

# ╔═╡ 0ca5126a-cda2-5487-a373-b2a4a5ad16db
md" ##### Helpers, candidates for the support package."

# ╔═╡ e7bf7875-a8e6-2bb3-e8a5-af1095fc1b50
# Helper, candidate for the support package
begin
	"""
	    guessing_lpmf(y, eta)

	Stan's `bernoulli_lpmf(y | 0.25 + 0.75 * inv_logit(eta))`, written on the scale of
	`eta` so that it stays finite where `logistic(eta)` rounds to 0 or 1.
	"""
	guessing_lpmf(y::Integer, η) = y == 1 ? log(0.25 + 0.75 * logistic(η)) : log(0.75) - log1pexp(η)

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

# ╔═╡ cc3d42bb-09d3-04d4-9fac-369ea40d4622
md"
Stan's `vector<offset=mu, multiplier=sigma>[K] a` (used from the multilevel model on) samples ``a`` on the unconstrained scale ``a^{\text{raw}} = (a - \mu)/\sigma``. The DynamicHMC models below do the same explicitly: they sample `a_raw` with a normal(0, 1) prior, which is ``a \sim \text{normal}(\mu, \sigma)`` plus the log Jacobian of ``a = \mu + \sigma a^{\text{raw}}``, and `add_affine!` adds ``a`` to the draws, with Stan's names `a.1`, `a.2`, ….
"

# ╔═╡ 9abcfa84-2032-f745-0074-3a189722ccc7
md" ### 4.1 Fitting a simple model to data."

# ╔═╡ 52ddc1d6-dd81-b67f-9658-76d01fa03fbd
md"""
A logistic regression for each question: ``y_j = 1`` if student ``j`` answered the question correctly, and the predictor ``x_j`` is the student's total score on the exam.

###### The Stan model of the CmdStan notebook (`stan_logit_0`):
```stan
data {
  int J;
  array[J] int<lower=0, upper=1> y;
  vector[J] x;
}
parameters {
  real a, b;
}
model {
  y ~ bernoulli_logit(a + b*x);
}
```
###### The DynamicHMC translation (flat priors, as in Stan without a prior statement):
"""

# ╔═╡ d800c1a3-bb88-e0ae-972b-30a8537fbef5
begin
	struct Logit0
		y::Vector{Int}
		x::Vector{Float64}
	end
	(m::Logit0)(θ) = sum(logpdf(BernoulliLogit(θ.a + θ.b * m.x[j]), m.y[j]) for j in eachindex(m.y))
	t_ab = as((a = asℝ, b = asℝ))
end;

# ╔═╡ 380f1f8c-90d7-49ff-8c17-adfa0084f011
begin
	r_A0 = dhmc_sample(Logit0(correct_0[:, 1], Float64.(score_0)), t_ab; rng = Xoshiro(1))
	post_A0 = posterior_df(r_A0)
	dhmc_summary(r_A0)
end

# ╔═╡ 01a8b137-fec4-6f88-7548-9cb3cc2b367c
function fit_figure(post, title, xlab, xvar, y; guess = 0.0)
	a_hat, b_hat = median(post.a), median(post.b)
	g(η) = guess + (1 - guess) * logistic(η)
	f = Figure(; size = (1000, 400))
	Label(f[0, 1:2], title; fontsize = 16)
	ax = Axis(f[1, 1]; xlabel = "a", ylabel = "b")
	scatter!(ax, post.a, post.b; color = (:red, 0.3), markersize = 3)
	scatter!(ax, [a_hat], [b_hat]; color = :blue, markersize = 10)
	ax = Axis(f[1, 2]; xlabel = xlab, ylabel = "Pr (correct answer)")
	xs = range(minimum(xvar) - 1, maximum(xvar) + 1; length = 100)
	for s in round.(Int, range(1, nrow(post); length = 100))
		lines!(ax, xs, g.(post.a[s] .+ post.b[s] .* xs); color = (:red, 0.3), linewidth = 0.5)
	end
	lines!(ax, xs, g.(a_hat .+ b_hat .* xs); color = :blue, linewidth = 2)
	scatter!(ax, xvar, 0.5 .+ 0.98 .* (y .- 0.5); color = :black, markersize = 6)
	text!(ax, mean(xvar), g(a_hat + b_hat * mean(xvar)) - 0.2;
		text = "y = invlogit($(round(a_hat; digits = 1)) + $(round(b_hat; digits = 1)) x)", color = :blue)
	f
end;

# ╔═╡ f2987f2a-0faa-b740-87db-0d80257629e5
md" #### Figure 4.2: fit to item A."

# ╔═╡ c34d71cd-0bfe-9ce2-9632-742f90cecbb6
fit_figure(post_A0, "Fit to item A on exam", "Score on exam", score_0 .+ jitter, correct_0[:, 1])

# ╔═╡ 658745fc-9f67-581d-3055-ed02fdc55121
md"
The book reports ``y = \text{logit}^{-1}(-11.3 + 0.8 x)``. Now the same model for every question. For questions that all students answered correctly the posterior is improper: the intercept can be arbitrarily large. The sampler drifts off, which shows in ``\widehat{R}`` and the effective sample sizes:
"

# ╔═╡ 57029d22-1630-a6c0-6df2-4110c84899bf
flat_fits = let
	rows = map(1:K) do k
		m = Logit0(correct_0[:, k], Float64.(score_0))
		r = try
			dhmc_sample(m, t_ab; rng = Xoshiro(k))
		catch e
			e
		end
		ok = r isa DHMCResult
		s = ok ? dhmc_summary(r) : nothing
		(item = item_letter[k], n_correct = sum(correct_0[:, k]), sampled = ok,
		 a_median = ok ? median(posterior_df(r).a) : missing,
		 max_R_hat = ok ? maximum(s.rhat) : missing,
		 min_ESS_bulk = ok ? minimum(s.ess) : missing,
		 fit = r)
	end
	sort(DataFrame(rows), [:sampled, :n_correct])
end;

# ╔═╡ 1872911f-3681-c8b2-83cf-1ad60572fe50
select(flat_fits, Not(:fit))

# ╔═╡ 46b7bb19-537b-d92c-71ca-0b77b5ff1917
md"
For the items that all 32 students answered correctly, DynamicHMC stops during warmup, as CmdStan does (CmdStan: \"Numerical overflow in metric adaptation\"). The error for one of them:
"

# ╔═╡ 0dcb1b25-ee3e-e856-32ae-3940ce65feaa
let
	e = flat_fits.fit[findfirst(!, flat_fits.sampled)]
	Base.Text(first(sprint(showerror, e), 200))
end

# ╔═╡ c0c81558-c494-56f9-74c7-fb07a917c444
md" ### 4.2 Expanding the model."

# ╔═╡ a445eaa2-7ed4-9990-cf32-8e5eac0a2b00
md"
With the standardized score as predictor, ``a`` is the logit of the probability that an average student answers correctly, and ``b`` the difference in that logit between a student one standard deviation above average and an average student. The weakly informative priors ``a, b \sim \text{normal}(0, 5)`` translate to probabilities between about 0.007 and 0.993:
"

# ╔═╡ f6bfc830-a406-c0db-abc6-5f1f125647eb
(logistic(-5), logistic(5))

# ╔═╡ f8b5a451-5639-9e17-5ef1-7bcd44446800
md"""
###### The Stan model of the CmdStan notebook (`stan_logit_prior`):
```stan
data {
  int J;
  array[J] int<lower=0, upper=1> y;
  vector[J] x;
  real mu_a, mu_b;
  real<lower=0> sigma_a, sigma_b;
}
transformed data {
  vector[J] x_adj = (x - mean(x))/sd(x);
}
parameters {
  real a, b;
}
model {
  a ~ normal(mu_a, sigma_a);
  b ~ normal(mu_b, sigma_b);
  y ~ bernoulli_logit(a + b*x_adj);
}
```
###### The DynamicHMC translation: the `transformed data` block goes into the constructor, which takes the score and the prior.
"""

# ╔═╡ ffb64ed8-52a1-edbb-9ff4-b6004c1684ed
begin
	struct LogitPrior
		y::Vector{Int}
		x_adj::Vector{Float64}
		mu_a::Float64
		sigma_a::Float64
		mu_b::Float64
		sigma_b::Float64
	end
	LogitPrior(y, x, prior) =
		LogitPrior(y, (x .- mean(x)) ./ std(x), prior.mu_a, prior.sigma_a, prior.mu_b, prior.sigma_b)
	(m::LogitPrior)(θ) = logpdf(Normal(m.mu_a, m.sigma_a), θ.a) + logpdf(Normal(m.mu_b, m.sigma_b), θ.b) +
		sum(logpdf(BernoulliLogit(θ.a + θ.b * m.x_adj[j]), m.y[j]) for j in eachindex(m.y))
end;

# ╔═╡ 2c29e83f-50e5-2cdc-4e45-9075dff8bc6d
begin
	prior_5 = (mu_a = 0.0, sigma_a = 5.0, mu_b = 0.0, sigma_b = 5.0)
	r_A1 = dhmc_sample(LogitPrior(correct_0[:, 1], Float64.(score_0), prior_5), t_ab; rng = Xoshiro(1))
	post_A1 = posterior_df(r_A1)
	dhmc_summary(r_A1)
end

# ╔═╡ 234895c8-dc6a-a374-d868-c8a470cb0b5d
md" #### Figure 4.3: item A with the rescaled predictor and weakly informative prior."

# ╔═╡ d429ad0f-bdfe-d2a9-755d-8a103b31b434
fit_figure(post_A1, "Fit to item A: rescaled predictor and weakly informative prior",
	"Standardized exam score", standardize(score_0) .+ jitter ./ std(score_0), correct_0[:, 1])

# ╔═╡ a8127130-2a0a-3363-e8db-29bcda338626
md"
The book reports ``y = \text{logit}^{-1}(1.7 + 1.8 x)``. The function below fits a single-item model (`M` is `LogitPrior` or, below, `LogitGuessing`) to each question and collects the draws for the grid of curves.
"

# ╔═╡ 7e02a5a0-b77d-0caf-df2f-764ceabc4383
function fit_items(M, correct, score, prior)
	map(item_order(correct)) do k
		post = posterior_df(dhmc_sample(M(correct[:, k], Float64.(score), prior), t_ab; rng = Xoshiro(k)))
		(k = k, a = post.a, b = post.b, a_hat = median(post.a), b_hat = median(post.b), post = post)
	end
end;

# ╔═╡ 40525c42-1197-765d-fd68-e40f440da209
md" #### Figure 4.4: all 24 items, hardest first."

# ╔═╡ 974caa36-0ef8-f055-2d80-956cbbc64fee
items_0 = fit_items(LogitPrior, correct_0, score_0, prior_5);

# ╔═╡ 342f20bf-701a-1e5a-a844-ca297f11a5b6
curve_grid("Rescaled predictor and weakly informative prior", "Standardized exam score",
	standardize(score_0) .+ jitter ./ std(score_0), [correct_0[:, c.k] for c in items_0],
	items_0, ["item " * item_letter[c.k] for c in items_0])

# ╔═╡ 2cb866a3-f017-977f-fabe-44ea1f5db3d9
DataFrame(item = [item_letter[c.k] for c in items_0], b_median = [c.b_hat for c in items_0],
	pr_b_negative = [mean(c.b .< 0) for c in items_0])

# ╔═╡ f80a46e6-a47e-b0b7-1299-ab33cb6ab79c
md"
Items N (negative discrimination) and E and R (about zero discrimination) look suspicious. Checking the exam showed three errors in the answer key: items E, N and Q.
"

# ╔═╡ dc4dea58-d3d6-0b17-e922-f30a700a28bc
md" #### Fixing the data problem."

# ╔═╡ 8f196ace-29b4-f783-6033-f0654c5a16a1
begin
	answers = copy(answers_0)
	answers[1, [5, 14, 17]] .= ["d", "d", "c"]
	correct = score_correct(answers)
	score = vec(sum(correct; dims = 2))
	x_adj_jitt = standardize(score) .+ jitter ./ std(score)
	item_id = invperm(item_order(correct))      # items renumbered by number of correct answers
end;

# ╔═╡ ddeb5c5b-7e16-9bd4-3da6-d1a36940ecc4
md" #### Figure 4.5: refit after fixing the answer key; items renumbered from hardest to easiest."

# ╔═╡ a0a92db8-3df0-226d-8386-71aec9ae2ecd
items_1 = fit_items(LogitPrior, correct, score, prior_5);

# ╔═╡ 169a642b-cbab-0503-ca7b-5fc3ffdaa4d5
curve_grid("After fixing the data problem", "Standardized exam score", x_adj_jitt,
	[correct[:, c.k] for c in items_1], items_1, ["item $(item_id[c.k])" for c in items_1])

# ╔═╡ 7661877b-750f-7ded-dbc2-c27a5ad82bde
md" #### Adding a model component for guessing."

# ╔═╡ 6cc5c193-2b06-5131-3d0d-ec42e45385dd
md"""
With four options, guessing gives a 25% chance of a correct answer, so the curve is bounded between 0.25 and 1.

###### The Stan model of the CmdStan notebook (`stan_logit_guessing`):
```stan
data {
  int J;
  array[J] int<lower=0, upper=1> y;
  vector[J] x;
  real mu_a, mu_b;
  real<lower=0> sigma_a, sigma_b;
}
transformed data {
  vector[J] x_adj = (x - mean(x))/sd(x);
}
parameters {
  real a, b;
}
model {
  a ~ normal(mu_a, sigma_a);
  b ~ normal(mu_b, sigma_b);
  y ~ bernoulli(0.25 + 0.75*inv_logit(a + b*x_adj));
}
```
###### The DynamicHMC translation, with `guessing_lpmf` (defined above) for the Bernoulli log probability:
"""

# ╔═╡ 98db7340-2ae6-ef18-bb8e-e614aafc5b9d
begin
	struct LogitGuessing
		y::Vector{Int}
		x_adj::Vector{Float64}
		mu_a::Float64
		sigma_a::Float64
		mu_b::Float64
		sigma_b::Float64
	end
	LogitGuessing(y, x, prior) =
		LogitGuessing(y, (x .- mean(x)) ./ std(x), prior.mu_a, prior.sigma_a, prior.mu_b, prior.sigma_b)
	(m::LogitGuessing)(θ) = logpdf(Normal(m.mu_a, m.sigma_a), θ.a) + logpdf(Normal(m.mu_b, m.sigma_b), θ.b) +
		sum(guessing_lpmf(m.y[j], θ.a + θ.b * m.x_adj[j]) for j in eachindex(m.y))
end;

# ╔═╡ 2f786ad7-3e7b-d433-747f-921c9eb6e46e
items_2 = fit_items(LogitGuessing, correct, score, prior_5);

# ╔═╡ ee631081-16de-95e4-7410-d1aa5e00eea6
md" #### Figure 4.6: guessing model fitted to each item."

# ╔═╡ 67991cc5-d781-a37d-3a39-989a522ea41f
curve_grid("Probabilities constrained to range from 0.25 to 1", "Standardized exam score", x_adj_jitt,
	[correct[:, c.k] for c in items_2], items_2, ["item $(item_id[c.k])" for c in items_2]; guess = 0.25)

# ╔═╡ ec88111c-0e5d-aa1a-c8d2-2e5e89d96059
md"
Several items now have a high posterior probability of negative discrimination: with only 32 students, the correct answers on a question could just possibly come from guessing alone.
"

# ╔═╡ 1183b887-fcdc-3e6f-57a4-9899d4afebe5
DataFrame(item = [item_id[c.k] for c in items_2], pr_b_negative = [mean(c.b .< 0) for c in items_2])

# ╔═╡ b1aade0b-a78d-481b-4d82-08a452a292f7
md" #### Hierarchical modeling: allowing the parameters to vary."

# ╔═╡ 66f221c1-f301-7797-fe6d-1cee8fb43c15
md"
``a_k \sim \text{normal}(\mu_a, \sigma_a)`` and ``b_k \sim \text{normal}(\mu_b, \sigma_b)``, with ``\mu_a, \mu_b \sim \text{normal}(0, 5)`` and ``\sigma_a, \sigma_b \sim \text{exponential}(1/5)`` (mean 5). The data now go in long format: one row per answer, with the student and item of the answer.
"

# ╔═╡ 3c7e061e-a650-0498-5aa3-1dad6c92105f
longdata = (N = J * K, J = J, K = K,
	student = repeat(1:J; inner = K), item = repeat(1:K; outer = J),
	y = vec(permutedims(correct)), x = Float64.(score));

# ╔═╡ 6cf7d159-c550-6c43-b343-0bbab1a80dd1
md"""
###### The Stan model of the CmdStan notebook (`stan_logit_guessing_multilevel`):
```stan
data {
  int N;   // number of observations
  int J;   // number of students
  int K;   // number of items on exam
  array[N] int<lower=0, upper=J> student;
  array[N] int<lower=0, upper=K> item;
  array[N] int<lower=0, upper=1> y;
  vector[J] x;
  real mu_mu_a, mu_mu_b;
  real<lower=0> sigma_mu_a, sigma_mu_b, mu_sigma_a, mu_sigma_b;
}
transformed data {
  vector[J] x_adj = (x - mean(x))/sd(x);
}
parameters {
  real mu_a, mu_b;
  real<lower=0> sigma_a, sigma_b;
  vector<offset=mu_a, multiplier=sigma_a>[K] a;
  vector<offset=mu_b, multiplier=sigma_b>[K] b;
}
model {
  a ~ normal(mu_a, sigma_a);
  b ~ normal(mu_b, sigma_b);
  mu_a ~ normal(mu_mu_a, sigma_mu_a);
  mu_b ~ normal(mu_mu_b, sigma_mu_b);
  sigma_a ~ exponential(1/mu_sigma_a);
  sigma_b ~ exponential(1/mu_sigma_b);
  y ~ bernoulli(0.25 + 0.75*inv_logit(a[item] + b[item] .* x_adj[student]));
}
```
###### The DynamicHMC translation: `a_raw` and `b_raw` are Stan's unconstrained `a` and `b` (see the note on `offset`/`multiplier` above). Stan's `exponential(1/mu)` (a rate) is `Exponential(mu)` (a scale). The model has 52 parameters and 768 observations; it is sampled with `ad = :ReverseDiff` (a compiled tape: the log density has no branches that depend on the parameters) and the likelihood is written with vectors, as in the Stan program, which makes ReverseDiff's tape short: a gradient takes some 20 times less time than with a loop over the observations.
"""

# ╔═╡ c35cc7aa-cd47-63eb-d734-55ad006414db
begin
	struct Multilevel{H <: NamedTuple}
		student::Vector{Int}
		item::Vector{Int}
		y::Vector{Int}
		x_adj::Vector{Float64}
		h::H                      # the hyperprior constants
	end
	Multilevel(d, h) = Multilevel(d.student, d.item, d.y, standardize(d.x), h)
	function (m::Multilevel)(θ)
		(; mu_a, mu_b, sigma_a, sigma_b, a_raw, b_raw) = θ
		h = m.h
		lp = logpdf(Normal(h.mu_mu_a, h.sigma_mu_a), mu_a) + logpdf(Normal(h.mu_mu_b, h.sigma_mu_b), mu_b) +
			logpdf(Exponential(h.mu_sigma_a), sigma_a) + logpdf(Exponential(h.mu_sigma_b), sigma_b) -
			0.5 * (sum(abs2, a_raw) + sum(abs2, b_raw))       # a_raw, b_raw ~ normal(0, 1)
		a = mu_a .+ sigma_a .* a_raw
		b = mu_b .+ sigma_b .* b_raw
		lp + sum(guessing_lpmf.(m.y, a[m.item] .+ b[m.item] .* m.x_adj[m.student]))
	end
	t_ml = as((mu_a = asℝ, mu_b = asℝ, sigma_a = asℝ₊, sigma_b = asℝ₊,
		a_raw = as(Vector, K), b_raw = as(Vector, K)))
end;

# ╔═╡ 5714bb18-ed87-11b2-897a-27acfea9744e
begin
	ml_hyper = (mu_mu_a = 0.0, sigma_mu_a = 5.0, mu_mu_b = 0.0, sigma_mu_b = 5.0,
		mu_sigma_a = 5.0, mu_sigma_b = 5.0)
	r_ml = dhmc_sample(Multilevel(longdata, ml_hyper), t_ml; rng = Xoshiro(1), ad = :ReverseDiff)
	post_ml = posterior_df(r_ml)
	add_affine!(post_ml, "a", "a_raw", K; offset = "mu_a", multiplier = "sigma_a")
	add_affine!(post_ml, "b", "b_raw", K; offset = "mu_b", multiplier = "sigma_b")
	dhmc_summary(select(post_ml, [:mu_a, :sigma_a, :mu_b, :sigma_b]))
end

# ╔═╡ 082e358b-b2da-ff61-ee4d-b96cf842e8ab
md"
The book reports means of 0.84 (``\mu_a``), 1.66 (``\sigma_a``), 1.09 (``\mu_b``) and 0.25 (``\sigma_b``).
"

# ╔═╡ 4c1469fb-dfa1-ebc9-e08d-8b16d55fc70a
function items_from_multilevel(post, correct)
	map(item_order(correct)) do k
		a, b = post[:, "a.$k"], post[:, "b.$k"]
		(k = k, a = a, b = b, a_hat = median(a), b_hat = median(b))
	end
end;

# ╔═╡ b53d0851-52de-f2ba-6376-315470db34d4
md" #### Figure 4.7: the multilevel model, partially pooling across the 24 questions."

# ╔═╡ 527d15a8-0725-b5ff-e92a-74c707bc8925
begin
	items_ml = items_from_multilevel(post_ml, correct)
	curve_grid("Multilevel model, partially pooling across the 24 exam questions", "Standardized exam score",
		x_adj_jitt, [correct[:, c.k] for c in items_ml], items_ml, ["item $(item_id[c.k])" for c in items_ml];
		guess = 0.25)
end

# ╔═╡ 9e7a96a4-1c64-e0c7-0159-fecd4f7dda41
md" #### Understanding the fitted model."

# ╔═╡ b5d09b3d-86fa-27aa-9a08-3962ce16e396
md"
With the posterior medians of the hyperparameters, the probabilities of knowing the answer (``\text{logit}^{-1}``) and of answering correctly (``0.25 + 0.75 \, \text{logit}^{-1}``) for an average student and item, for an easy and a hard item, and for a weak and a strong student:
"

# ╔═╡ 8f190f4e-ebb3-6dac-a15b-9c762a92608d
let
	μa, σa, μb = median(post_ml.mu_a), median(post_ml.sigma_a), median(post_ml.mu_b)
	cases = ["average student, average item" => μa,
		"average student, hard item (μa - σa)" => μa - σa, "average student, easy item (μa + σa)" => μa + σa,
		"weak student (-1 sd), average item" => μa - μb, "strong student (+1 sd), average item" => μa + μb]
	DataFrame(case = first.(cases), logit = last.(cases),
		pr_knows = logistic.(last.(cases)), pr_correct = 0.25 .+ 0.75 .* logistic.(last.(cases)))
end

# ╔═╡ d7841d8f-bdcf-d6ab-ad6b-2cb599d9002d
function coef_plot(post, correct, item_id; xname = "a", yname = "b", title = "")
	m(v) = [median(post[:, "$v.$k"]) for k in 1:K]
	s(v) = [mad(post[:, "$v.$k"]) for k in 1:K]
	x, y, sx, sy = m(xname), m(yname), s(xname), s(yname)
	f = Figure(; size = (650, 500))
	ax = Axis(f[1, 1]; xlabel = xname, ylabel = yname, title)
	for k in 1:K
		lines!(ax, [x[k] - sx[k], x[k] + sx[k]], [y[k], y[k]]; color = (:red, 0.6), linewidth = 0.7)
		lines!(ax, [x[k], x[k]], [y[k] - sy[k], y[k] + sy[k]]; color = (:red, 0.6), linewidth = 0.7)
	end
	text!(ax, x, y; text = string.(item_id), color = :blue, align = (:center, :center))
	f
end;

# ╔═╡ fa924d34-1eea-1a3f-a559-11e4eb3d5cbc
md" #### Figure 4.8: posterior medians ± mad sd of ``(a_k, b_k)``."

# ╔═╡ 96a1be1b-e885-f81c-3b74-8d4b5c6a2835
coef_plot(post_ml, correct, item_id)

# ╔═╡ ae62393b-077a-713b-df75-012e1935e65f
md" #### Expanding the model by allowing correlations."

# ╔═╡ d9cc928e-482c-9a15-2208-274abe54c137
md"""
A bivariate normal for ``(a_k, b_k)`` with an LKJ(1) prior on the correlation matrix, here in the Cholesky parameterization. As in the book's code, the hyperprior scales are 5 for ``a`` and 10 for ``b``.

###### The Stan model of the CmdStan notebook (`stan_bivariate_cholesky`):
```stan
data {
  int N;   // number of observations
  int J;   // number of students
  int K;   // number of items on exam
  array[N] int<lower=0, upper=J> student;
  array[N] int<lower=0, upper=K> item;
  array[N] int<lower=0, upper=1> y;
  vector[J] x;
  vector[2] mu_mu_ab;
  vector<lower=0>[2] sigma_mu_ab, mu_sigma_ab;
}
transformed data {
  vector[J] x_adj = (x - mean(x))/sd(x);
}
parameters {
  vector[2] mu_ab;
  vector<lower=0>[2] sigma_ab;
  array[K] vector[2] e_ab;
  cholesky_factor_corr[2] L_ab;
}
transformed parameters {
  vector[K] a;
  vector[K] b;
  for (k in 1:K) {
    a[k] = mu_ab[1] + sigma_ab[1] * e_ab[k][1];
    b[k] = mu_ab[2] + sigma_ab[2] * e_ab[k][2];
  }
}
model {
  e_ab ~ multi_normal_cholesky([0,0], L_ab);
  mu_ab ~ normal(mu_mu_ab, sigma_mu_ab);
  sigma_ab ~ exponential(1/mu_sigma_ab);
  L_ab ~ lkj_corr_cholesky(1);
  y ~ bernoulli(0.25 + 0.75*inv_logit(a[item] + b[item] .* x_adj[student]));
}
generated quantities {
  corr_matrix[2] Omega_ab = multiply_lower_tri_self_transpose(L_ab);
}
```
###### The DynamicHMC translation: `e_ab` is a K × 2 matrix (row `k` is Stan's `e_ab[k]`, so the draws get Stan's names `e_ab.k.j`). TransformVariables' `corr_cholesky_factor(2)` gives the upper triangular factor `U_ab = L_ab'`; for a 2 × 2 matrix ``L_{ab} = \begin{pmatrix} 1 & 0 \\ \rho & s \end{pmatrix}`` with ``s = \sqrt{1 - \rho^2}``, and the bivariate normal density is written out. `lkj_corr_cholesky(1)` is constant for a 2 × 2 matrix and is left out. The transformed parameters and `Omega_ab` are computed from the draws.
"""

# ╔═╡ 3bfb3e55-7b3f-699e-2709-23c78efed8d8
begin
	struct Bivariate
		student::Vector{Int}
		item::Vector{Int}
		y::Vector{Int}
		x_adj::Vector{Float64}
		mu_mu_ab::Vector{Float64}
		sigma_mu_ab::Vector{Float64}
		mu_sigma_ab::Vector{Float64}
	end
	Bivariate(d, h) = Bivariate(d.student, d.item, d.y, standardize(d.x), h.mu_mu_ab, h.sigma_mu_ab, h.mu_sigma_ab)
	function (m::Bivariate)(θ)
		(; mu_ab, sigma_ab, e_ab, U_ab) = θ
		ρ, s = U_ab[1, 2], U_ab[2, 2]                 # L_ab[2, 1] and L_ab[2, 2]
		lp = sum(logpdf(Normal(m.mu_mu_ab[i], m.sigma_mu_ab[i]), mu_ab[i]) +
			logpdf(Exponential(m.mu_sigma_ab[i]), sigma_ab[i]) for i in 1:2)
		# e_ab[k] ~ multi_normal_cholesky([0, 0], L_ab), for the K rows at once
		e1, e2 = e_ab[:, 1], e_ab[:, 2]
		lp += -0.5 * (sum(abs2, e1) + sum(abs2, (e2 .- ρ .* e1) ./ s)) - length(e1) * (log(s) + log(2π))
		a = mu_ab[1] .+ sigma_ab[1] .* e1
		b = mu_ab[2] .+ sigma_ab[2] .* e2
		lp + sum(guessing_lpmf.(m.y, a[m.item] .+ b[m.item] .* m.x_adj[m.student]))
	end
	t_bv = as((mu_ab = as(Vector, 2), sigma_ab = as(Vector, asℝ₊, 2), e_ab = as(Array, K, 2),
		U_ab = corr_cholesky_factor(2)))
end;

# ╔═╡ 0ff25e99-698d-96ff-e4a2-d77bacb61c57
begin
	bv_hyper = (mu_mu_ab = [0.0, 0.0], sigma_mu_ab = [5.0, 10.0], mu_sigma_ab = [5.0, 10.0])
	r_bv = dhmc_sample(Bivariate(longdata, bv_hyper), t_bv; rng = Xoshiro(1), ad = :ReverseDiff)
	post_bv = posterior_df(r_bv)
	for k in 1:K
		post_bv[!, "a.$k"] = post_bv[!, "mu_ab.1"] .+ post_bv[!, "sigma_ab.1"] .* post_bv[!, "e_ab.$k.1"]
		post_bv[!, "b.$k"] = post_bv[!, "mu_ab.2"] .+ post_bv[!, "sigma_ab.2"] .* post_bv[!, "e_ab.$k.2"]
	end
	post_bv[!, "L_ab.2.1"] = post_bv[!, "U_ab.1.2"]
	post_bv[!, "L_ab.2.2"] = post_bv[!, "U_ab.2.2"]
	post_bv[!, "Omega_ab.2.1"] = post_bv[!, "U_ab.1.2"]
	post_bv[!, "Omega_ab.1.2"] = post_bv[!, "U_ab.1.2"]
	dhmc_summary(select(post_bv, r"^mu_ab", r"^sigma_ab", "Omega_ab.2.1"))
end

# ╔═╡ dcade139-244c-1dbe-a69c-911b424883a6
md" #### Figure 4.9: posterior medians ± mad sd of ``(a_k, b_k)`` with a bivariate normal model."

# ╔═╡ 5969223c-f72f-cbc0-0ab7-cd8fb5729e4a
coef_plot(post_bv, correct, item_id)

# ╔═╡ 2b0dfe68-8b2b-83ec-4622-b388d52053f5
md" ### 4.3 Starting over with a fully generative model."

# ╔═╡ 067b29d9-6fee-4736-bbd9-c35f171a4518
md"""
The models above predict each answer from the total score, which itself depends on the answers. The item-response model replaces the score by a latent ability ``\alpha_j`` per student and a difficulty ``\beta_k`` per item:

``\Pr(y_i = 1) = 0.25 + 0.75 \, \text{logit}^{-1}(\alpha_{j[i]} - \beta_{k[i]})``,

with ``\alpha_j \sim \text{normal}(0, \sigma_\alpha)`` (the mean of 0 identifies the model), ``\beta_k \sim \text{normal}(\mu_\beta, \sigma_\beta)``, ``\mu_\beta \sim \text{normal}(0, 5)`` and ``\sigma_\alpha, \sigma_\beta \sim \text{exponential}(1/5)``.

###### The Stan model of the CmdStan notebook (`stan_irt_guessing`):
```stan
data {
  int N;   // number of observations
  int J;   // number of students
  int K;   // number of items on exam
  array[N] int<lower=0, upper=J> student;
  array[N] int<lower=0, upper=K> item;
  array[N] int<lower=0, upper=1> y;
  real mu_mu_beta;
  real<lower=0> sigma_mu_beta, mu_sigma_alpha, mu_sigma_beta;
}
parameters {
  real mu_beta;
  real<lower=0> sigma_alpha, sigma_beta;
  vector<offset=0, multiplier=sigma_alpha>[J] alpha;
  vector<offset=mu_beta, multiplier=sigma_beta>[K] beta;
}
model {
  alpha ~ normal(0, sigma_alpha);
  beta ~ normal(mu_beta, sigma_beta);
  mu_beta ~ normal(mu_mu_beta, sigma_mu_beta);
  sigma_alpha ~ exponential(1/mu_sigma_alpha);
  sigma_beta ~ exponential(1/mu_sigma_beta);
  y ~ bernoulli(0.25 + 0.75*inv_logit(alpha[student] - beta[item]));
}
```
###### The DynamicHMC translation, again with the unconstrained `alpha_raw` and `beta_raw`:
"""

# ╔═╡ 91adc3a6-1652-0893-6c72-218b5b1f1f11
begin
	struct IRT{H <: NamedTuple}
		student::Vector{Int}
		item::Vector{Int}
		y::Vector{Int}
		h::H
	end
	function (m::IRT)(θ)
		(; mu_beta, sigma_alpha, sigma_beta, alpha_raw, beta_raw) = θ
		h = m.h
		lp = logpdf(Normal(h.mu_mu_beta, h.sigma_mu_beta), mu_beta) +
			logpdf(Exponential(h.mu_sigma_alpha), sigma_alpha) + logpdf(Exponential(h.mu_sigma_beta), sigma_beta) -
			0.5 * (sum(abs2, alpha_raw) + sum(abs2, beta_raw))        # alpha_raw, beta_raw ~ normal(0, 1)
		α = sigma_alpha .* alpha_raw
		β = mu_beta .+ sigma_beta .* beta_raw
		lp + sum(guessing_lpmf.(m.y, α[m.student] .- β[m.item]))
	end
	t_irt(J, K) = as((mu_beta = asℝ, sigma_alpha = asℝ₊, sigma_beta = asℝ₊,
		alpha_raw = as(Vector, J), beta_raw = as(Vector, K)))
end;

# ╔═╡ 55f627a7-359a-7664-ad12-a534c30652b1
irt_prior = (mu_mu_beta = 0.0, sigma_mu_beta = 5.0, mu_sigma_alpha = 5.0, mu_sigma_beta = 5.0);

# ╔═╡ 11e0cb23-bc9e-78be-c431-eb41fdab552e
begin
	r_irt = dhmc_sample(IRT(longdata.student, longdata.item, longdata.y, irt_prior), t_irt(J, K);
		rng = Xoshiro(1), ad = :ReverseDiff)
	post_irt = posterior_df(r_irt)
	add_affine!(post_irt, "alpha", "alpha_raw", J; multiplier = "sigma_alpha")
	add_affine!(post_irt, "beta", "beta_raw", K; offset = "mu_beta", multiplier = "sigma_beta")
	dhmc_summary(select(post_irt, [:mu_beta, :sigma_alpha, :sigma_beta]))
end

# ╔═╡ cd7f3a06-564a-12b6-0aa7-91f4a2b0f6f0
function irt_grid(post, correct, item_id, title; has_gamma = false, ndraws = 50)
	α = [median(post[:, "alpha.$j"]) for j in 1:size(correct, 1)]
	xr = extrema(α)
	xs = range(xr[1] - 0.5, xr[2] + 0.5; length = 60)
	f = Figure(; size = (1200, 800))
	Label(f[0, 1:6], title; fontsize = 18)
	for (p, k) in enumerate(item_order(correct))
		row, col = fldmod1(p, 6)
		β = post[:, "beta.$k"]
		γ = has_gamma ? post[:, "gamma.$k"] : ones(nrow(post))
		ax = Axis(f[row, col]; title = "item $(item_id[k])", titlesize = 12,
			xlabel = row == 4 ? "Estimated student ability" : "", ylabel = col == 1 ? "Pr (correct answer)" : "",
			yticks = [0, 0.5, 1], xticklabelsvisible = row == 4, yticklabelsvisible = col == 1)
		ylims!(ax, 0, 1)
		for s in round.(Int, range(1, nrow(post); length = ndraws))
			lines!(ax, xs, 0.25 .+ 0.75 .* logistic.(γ[s] .* (xs .- β[s])); color = (:red, 0.25), linewidth = 0.5)
		end
		lines!(ax, xs, 0.25 .+ 0.75 .* logistic.(median(γ) .* (xs .- median(β))); color = :blue, linewidth = 2)
		scatter!(ax, α, 0.5 .+ 0.96 .* (correct[:, k] .- 0.5); color = :black, markersize = 4)
	end
	f
end;

# ╔═╡ 9a089f6d-630f-cf21-b84d-378bfc2e69c7
md" #### Figure 4.10: the item-response model."

# ╔═╡ 561c46f1-e69c-d517-aee3-3a742319a9fe
irt_grid(post_irt, correct, item_id, "Item-response model")

# ╔═╡ 5e95cf06-ef21-8697-4a6c-192220f62a3a
md" #### Expanding the model by adding discrimination parameters."

# ╔═╡ 43853df5-932e-dc8f-70e1-8ca70873312a
md"""
``\Pr(y_i = 1) = 0.25 + 0.75 \, \text{logit}^{-1}(\gamma_{k[i]} (\alpha_{j[i]} - \beta_{k[i]}))``, with ``\gamma_k \sim \text{normal}(1, \sigma_\gamma)`` and ``\sigma_\gamma \sim \text{exponential}(1/0.5)``. Fixing the mean of the ``\gamma``'s at 1 removes the multiplicative aliasing, and the normal distribution still allows negative discrimination. In the book's code the chains start from random values in ``(-0.1, 0.1)`` on the unconstrained scale (`init = 0.1`). `dhmc_sample` starts every chain at one point; here that is the centre of that region, 0 on the unconstrained scale (``\mu_\beta = 0``, all ``\sigma``'s 1, ``\alpha_j = 0``, ``\beta_k = 0``, ``\gamma_k = 1``). That matters for this model: its posterior can have a second mode for an item with little information, with ``\gamma_k`` negative and ``\beta_k`` on the other side of the abilities; started from the centre, the chains stay in the mode with positive discriminations (see the comparison with Stan at the end of the notebook).

###### The Stan model of the CmdStan notebook (`stan_irt_discrimination`):
```stan
data {
  int N;   // number of observations
  int J;   // number of students
  int K;   // number of items on exam
  array[N] int<lower=0, upper=J> student;
  array[N] int<lower=0, upper=K> item;
  array[N] int<lower=0, upper=1> y;
  real mu_mu_beta;
  real<lower=0> sigma_mu_beta, mu_sigma_alpha, mu_sigma_beta, mu_sigma_gamma;
}
parameters {
  real mu_beta;
  real<lower=0> sigma_alpha, sigma_beta, sigma_gamma;
  vector<offset=0, multiplier=sigma_alpha>[J] alpha;
  vector<offset=mu_beta, multiplier=sigma_beta>[K] beta;
  vector<offset=1, multiplier=sigma_gamma>[K] gamma;
}
model {
  alpha ~ normal(0, sigma_alpha);
  beta ~ normal(mu_beta, sigma_beta);
  gamma ~ normal(1, sigma_gamma);
  mu_beta ~ normal(mu_mu_beta, sigma_mu_beta);
  sigma_alpha ~ exponential(1/mu_sigma_alpha);
  sigma_beta ~ exponential(1/mu_sigma_beta);
  sigma_gamma ~ exponential(1/mu_sigma_gamma);
  y ~ bernoulli(0.25 + 0.75*inv_logit(gamma[item] .* (alpha[student] - beta[item])));
}
```
###### The DynamicHMC translation. `fit_irt_d` fits it to a dataset in the long format and adds `alpha`, `beta` and `gamma` to the draws; it is used again for the simulated exams below.
"""

# ╔═╡ a98797bf-8685-b3a3-9255-eaa780f746c2
begin
	struct IRTD{H <: NamedTuple}
		student::Vector{Int}
		item::Vector{Int}
		y::Vector{Int}
		h::H
	end
	function (m::IRTD)(θ)
		(; mu_beta, sigma_alpha, sigma_beta, sigma_gamma, alpha_raw, beta_raw, gamma_raw) = θ
		h = m.h
		lp = logpdf(Normal(h.mu_mu_beta, h.sigma_mu_beta), mu_beta) +
			logpdf(Exponential(h.mu_sigma_alpha), sigma_alpha) + logpdf(Exponential(h.mu_sigma_beta), sigma_beta) +
			logpdf(Exponential(h.mu_sigma_gamma), sigma_gamma) -
			0.5 * (sum(abs2, alpha_raw) + sum(abs2, beta_raw) + sum(abs2, gamma_raw))   # all ~ normal(0, 1)
		α = sigma_alpha .* alpha_raw
		β = mu_beta .+ sigma_beta .* beta_raw
		γ = 1 .+ sigma_gamma .* gamma_raw
		lp + sum(guessing_lpmf.(m.y, γ[m.item] .* (α[m.student] .- β[m.item])))
	end
	t_irt_d(J, K) = as((mu_beta = asℝ, sigma_alpha = asℝ₊, sigma_beta = asℝ₊, sigma_gamma = asℝ₊,
		alpha_raw = as(Vector, J), beta_raw = as(Vector, K), gamma_raw = as(Vector, K)))
	function fit_irt_d(d, prior; seed, ndraws = 1000)
		t = t_irt_d(d.J, d.K)
		init = TransformVariables.transform(t, zeros(TransformVariables.dimension(t)))
		r = dhmc_sample(IRTD(d.student, d.item, d.y, prior), t; rng = Xoshiro(seed), init, ndraws,
			ad = :ReverseDiff)
		post = posterior_df(r)
		add_affine!(post, "alpha", "alpha_raw", d.J; multiplier = "sigma_alpha")
		add_affine!(post, "beta", "beta_raw", d.K; offset = "mu_beta", multiplier = "sigma_beta")
		add_affine!(post, "gamma", "gamma_raw", d.K; offset = 1.0, multiplier = "sigma_gamma")
		(; r, post)
	end
end;

# ╔═╡ 5a218d45-d79c-b90a-a7ab-ca862bb220b5
begin
	irt_d_prior = merge(irt_prior, (mu_sigma_gamma = 0.5,))
	r_irt_d, post_irt_d = fit_irt_d(longdata, irt_d_prior; seed = 1)
	dhmc_summary(select(post_irt_d, [:mu_beta, :sigma_alpha, :sigma_beta, :sigma_gamma]))
end

# ╔═╡ f4bb4340-5a38-6690-1c69-b4614acdf5f6
(divergences = divergences(r_irt_d), tree_summary = tree_summary(r_irt_d))

# ╔═╡ 5fecdb7d-3c63-b133-bfe3-03683dcc4efc
md"
A few divergent transitions (here 4 of 4000, as many as CmdStan had in the CmdStan notebook) are a warning that the sampler had trouble in part of the posterior; Chapter 12 discusses what to do about them. The book gives posterior medians of -0.82 (``\mu_\beta``), 0.82 (``\sigma_\alpha``) and 1.56 (``\sigma_\beta``), and ``\sigma_\gamma`` about 0.3: the discriminations mostly fall between 0.7 and 1.3.
"

# ╔═╡ e937bef7-7188-afc1-141a-4f27a6d84c97
DataFrame(variable = ["mu_beta", "sigma_alpha", "sigma_beta", "sigma_gamma"],
	median = [median(post_irt_d[!, v]) for v in ["mu_beta", "sigma_alpha", "sigma_beta", "sigma_gamma"]])

# ╔═╡ 2dd11588-dddf-b59f-7dab-3c801e10460f
md" #### Figure 4.11: the item-response model with discrimination parameters."

# ╔═╡ 6b8cc972-3c62-76be-9b4a-0082b67bd241
irt_grid(post_irt_d, correct, item_id, "Item-response model with discrimination parameters"; has_gamma = true)

# ╔═╡ 2c8ca836-62a3-5958-64c6-77ff3ff1be69
md" #### Figure 4.12: abilities and difficulties (left), difficulty and discrimination (right)."

# ╔═╡ 14a47315-d316-0125-2562-0fe4fc1d8cdd
md"
Left: each marginal posterior approximated by a normal distribution with the posterior median and mad sd, abilities ``\alpha_j`` above and difficulties ``\beta_k`` (mirrored) below.
"

# ╔═╡ 471f7f6e-ed63-f6f6-7f35-1a94662970c5
let
	m(v, n) = [median(post_irt_d[:, "$v.$i"]) for i in 1:n]
	s(v, n) = [mad(post_irt_d[:, "$v.$i"]) for i in 1:n]
	αh, αs, βh, βs = m("alpha", J), s("alpha", J), m("beta", K), s("beta", K)
	xs = range(minimum([αh .- 3αs; βh .- 3βs]), maximum([αh .+ 3αs; βh .+ 3βs]); length = 300)
	f = Figure(; size = (1200, 450))
	ax = Axis(f[1, 1]; xlabel = "Posterior distributions for student abilities (above) and item difficulties (below)")
	hideydecorations!(ax)
	for j in 1:J
		lines!(ax, xs, pdf.(Normal(αh[j], αs[j]), xs); color = (:red, 0.6), linewidth = 0.8)
	end
	for k in 1:K
		lines!(ax, xs, -pdf.(Normal(βh[k], βs[k]), xs); color = (:red, 0.6), linewidth = 0.8)
	end
	coef_plot_ax = Axis(f[1, 2]; xlabel = "β_k", ylabel = "γ_k")
	γh, γs = m("gamma", K), s("gamma", K)
	for k in 1:K
		lines!(coef_plot_ax, [βh[k] - βs[k], βh[k] + βs[k]], [γh[k], γh[k]]; color = (:red, 0.6), linewidth = 0.7)
		lines!(coef_plot_ax, [βh[k], βh[k]], [γh[k] - γs[k], γh[k] + γs[k]]; color = (:red, 0.6), linewidth = 0.7)
	end
	text!(coef_plot_ax, βh, γh; text = string.(item_id), color = :blue, align = (:center, :center))
	f
end

# ╔═╡ ebea9350-b98c-2f3c-30d6-34cad1032318
md" ### 4.4 Performing a simulation experiment to understand the model."

# ╔═╡ 7a941436-bf47-8cea-76b0-4273562e5bcd
md"
Can the model find items with low or negative discrimination? Simulate a fake exam from the model, with ``\mu_\beta = -0.82``, ``\sigma_\alpha = 0.82`` and ``\sigma_\beta = 1.56`` (the posterior medians in the book) and ``\sigma_\gamma = 0.5``, so that a few items have discrimination near zero; then fit the model and compare the inferences with the true values.
"

# ╔═╡ da4c9a72-81c6-c915-2dbe-2f4f7b91116c
function simulate_exam(J, K; mu_beta = -0.82, sigma_alpha = 0.82, sigma_beta = 1.56, sigma_gamma = 0.5, seed = 1)
	rng = Xoshiro(seed)
	α = sigma_alpha .* randn(rng, J)
	β = mu_beta .+ sigma_beta .* randn(rng, K)
	γ = 1 .+ sigma_gamma .* randn(rng, K)
	student, item = repeat(1:J; inner = K), repeat(1:K; outer = J)
	p = 0.25 .+ 0.75 .* logistic.(γ[item] .* (α[student] .- β[item]))
	y = Int.(rand(rng, J * K) .< p)
	(data = (N = J * K, J = J, K = K, student = student, item = item, y = y),
	 truth = (alpha = α, beta = β, gamma = γ))
end;

# ╔═╡ 666ffb85-6f15-14c6-f1d5-842ec900fc5e
function calibration(post, truth)
	rows = []
	for v in (:alpha, :beta, :gamma), (i, t) in enumerate(getproperty(truth, v))
		d = post[:, "$v.$i"]
		q = quantile(d, [0.025, 0.25, 0.5, 0.75, 0.975])
		push!(rows, (variable = string(v), index = i, truth = t, median = q[3],
			q025 = q[1], q25 = q[2], q75 = q[4], q975 = q[5]))
	end
	DataFrame(rows)
end;

# ╔═╡ eb8b6697-623e-a69d-ed69-37d192105a8f
function calibration_plot(cal, title)
	f = Figure(; size = (1200, 420))
	Label(f[0, 1:3], title; fontsize = 16)
	for (i, v) in enumerate(["alpha", "beta", "gamma"])
		d = cal[cal.variable .== v, :]
		ax = Axis(f[1, i]; title = "Calibration plot of $v", xlabel = "Posterior inference", ylabel = "True value")
		for r in eachrow(d)
			lines!(ax, [r.q025, r.q975], [r.truth, r.truth]; color = (:red, 0.4), linewidth = 0.8)
			lines!(ax, [r.q25, r.q75], [r.truth, r.truth]; color = :red, linewidth = 2.5)
		end
		scatter!(ax, d.median, d.truth; color = :black, markersize = 5)
		lo, hi = extrema([d.q025; d.q975; d.truth])
		lines!(ax, [lo, hi], [lo, hi]; color = :grey, linestyle = :dash)
	end
	f
end;

# ╔═╡ 0e355ca3-074b-4210-4b9a-8620052e7b2a
coverage(cal) = combine(groupby(cal, :variable),
	[:truth, :q25, :q75] => ((t, l, u) -> mean(l .<= t .<= u)) => :covered_50,
	[:truth, :q025, :q975] => ((t, l, u) -> mean(l .<= t .<= u)) => :covered_95,
	[:truth, :median] => ((t, m) -> cor(t, m)) => :cor_truth_median);

# ╔═╡ 28eb85da-67f6-24b6-f883-cdea461d41e7
md" #### Fit to a simulated exam with 32 students."

# ╔═╡ 751f3ecb-d261-4602-8c55-9578e9c9a3c0
begin
	sim32 = simulate_exam(32, 24; seed = 4)
	r_sim32, post_sim32 = fit_irt_d(sim32.data, irt_d_prior; seed = 4)
	dhmc_summary(select(post_sim32, [:mu_beta, :sigma_alpha, :sigma_beta, :sigma_gamma]))
end

# ╔═╡ 7f216375-8073-f0e2-4eed-bcb5edab9640
sim_truth = (mu_beta = -0.82, sigma_alpha = 0.82, sigma_beta = 1.56, sigma_gamma = 0.5);

# ╔═╡ f91a3c71-b928-0d33-6906-e21329281ba9
DataFrame(variable = collect(string.(keys(sim_truth))), truth = collect(sim_truth),
	q05 = [quantile(post_sim32[:, string(k)], 0.05) for k in keys(sim_truth)],
	q95 = [quantile(post_sim32[:, string(k)], 0.95) for k in keys(sim_truth)],
	realized = [missing, std(sim32.truth.alpha), std(sim32.truth.beta), std(sim32.truth.gamma)])

# ╔═╡ 785ddd17-4f72-bc29-5620-2ccb4b668c74
md"
In the book's simulated exam all four 90% intervals contained the true values. In this one the intervals for ``\sigma_\alpha`` and ``\sigma_\beta`` lie above them; the 32 simulated abilities happen to vary more than their population (the `realized` column). A single simulated dataset is one draw: a 90% interval should miss the true value one time in ten. Repeating the experiment shows whether that is what happens:
"

# ╔═╡ 582426fc-4f66-ef55-5003-8fc37fa52fea
hyper_coverage, post_sim11 = let
	posts = map(11:30) do seed
		sim = simulate_exam(32, 24; seed)
		fit_irt_d(sim.data, irt_d_prior; seed).post
	end
	rows = map(posts) do p
		NamedTuple(k => quantile(p[:, string(k)], 0.05) <= t <= quantile(p[:, string(k)], 0.95)
			for (k, t) in pairs(sim_truth))
	end
	combine(DataFrame(rows), All() .=> mean; renamecols = false), posts[1]
end;

# ╔═╡ 79c81c98-d8c5-a93a-b01f-195342780257
hyper_coverage

# ╔═╡ 194d73fd-077f-9d5a-1da1-b6d8f62ff288
md"
Over 20 simulated exams the 90% intervals contain the true values close to 90% of the time. Chapter 14 makes this kind of check systematic (simulation-based calibration).
"

# ╔═╡ 230715cf-ab97-7753-10b6-c69c42dccf06
md" #### Figure 4.13: the fitted curves for the simulated exam."

# ╔═╡ adcea112-3635-922e-80f1-7d8eeaecbd6e
let
	c = reshape(sim32.data.y, 24, 32)'
	ids = invperm(item_order(c))
	irt_grid(post_sim32, c, ids, "Item-response model with discrimination parameters fit to simulated data"; has_gamma = true)
end

# ╔═╡ ea7b061b-f9aa-3964-04c5-dd805b7cef34
md" #### Figure 4.14: the simulated true values against the posterior medians and their 50% and 95% intervals."

# ╔═╡ 98d34133-defb-ac5d-b9fe-42c1ab67724b
cal32 = calibration(post_sim32, sim32.truth);

# ╔═╡ 481e6061-5cd9-026e-146c-9d01bbe64843
calibration_plot(cal32, "Simulated exam with 32 students")

# ╔═╡ 0e3fc67c-fcdf-703f-54ee-b90480f282a9
coverage(cal32)

# ╔═╡ 516c1d11-6360-d8b5-bb14-c07ee2d2ccff
md"
The model separates the items by difficulty well, the students by ability less so, and the discriminations only weakly: the estimates fall in a narrower range than the true values, because with sparse data they are pulled toward their population means.
"

# ╔═╡ a440eb45-266f-1349-62be-9afd85880824
md" #### Figure 4.15: the same with 100 students."

# ╔═╡ b0efc38d-4a08-904f-3a11-7f6697e9516c
begin
	sim100 = simulate_exam(100, 24; seed = 4)
	r_sim100, post_sim100 = fit_irt_d(sim100.data, irt_d_prior; seed = 4)
	cal100 = calibration(post_sim100, sim100.truth)
	calibration_plot(cal100, "Simulated exam with 100 students")
end

# ╔═╡ 2ad7da29-0229-f68d-0203-e838c1db9707
coverage(cal100)

# ╔═╡ 303a75f1-4c0a-d8ef-b696-6a904aae4919
md" ### 4.5 Breaking the model."

# ╔═╡ 4baf2f4c-5d4c-d5aa-1c18-4d11920ff3d7
md"""
The guessing model ``\Pr(y = 1) = 0.25 + 0.75 \, \text{logit}^{-1}(a + b x)`` for a single item, fit to 32 simulated students with scores uniform between 10 and 20 and true values ``a = -6``, ``b = 0.4`` (a student with score 15 is equally likely to know the answer as not), with very weak normal(0, 1000) priors and the uncentered score.

###### The Stan model of the CmdStan notebook (`stan_logit_guessing_uncentered`):
```stan
data {
  int J;
  array[J] int<lower=0, upper=1> y;
  vector[J] x;
  real mu_a, mu_b;
  real<lower=0> sigma_a, sigma_b;
}
parameters {
  real a, b;
}
model {
  a ~ normal(mu_a, sigma_a);
  b ~ normal(mu_b, sigma_b);
  y ~ bernoulli(0.25 + 0.75*inv_logit(a + b*x));
}
```
###### The DynamicHMC translation:
"""

# ╔═╡ 5cecf97d-3011-73ec-5e3f-e7f8584d5f34
begin
	struct LogitGuessingUncentered
		y::Vector{Int}
		x::Vector{Float64}
		mu_a::Float64
		sigma_a::Float64
		mu_b::Float64
		sigma_b::Float64
	end
	(m::LogitGuessingUncentered)(θ) = logpdf(Normal(m.mu_a, m.sigma_a), θ.a) + logpdf(Normal(m.mu_b, m.sigma_b), θ.b) +
		sum(guessing_lpmf(m.y[j], θ.a + θ.b * m.x[j]) for j in eachindex(m.y))
end;

# ╔═╡ a771ccde-e87c-8774-e8a3-02cd69b357dc
begin
	rng_break = Xoshiro(123)
	x_break = 10 .+ 10 .* rand(rng_break, 32)
	y_break = Int.(rand(rng_break, 32) .< 0.25 .+ 0.75 .* logistic.(-6 .+ 0.4 .* x_break))
	break_data = (J = 32, x = x_break, y = y_break, mu_a = 0.0, sigma_a = 1000.0, mu_b = 0.0, sigma_b = 1000.0)
	r_break = dhmc_sample(LogitGuessingUncentered(y_break, x_break, 0.0, 1000.0, 0.0, 1000.0), t_ab;
		rng = Xoshiro(123))
	post_break = posterior_df(r_break)
	let
		s = dhmc_summary(r_break)
		s.q05 = [quantile(post_break[!, p], 0.05) for p in s.parameters]
		s.q95 = [quantile(post_break[!, p], 0.95) for p in s.parameters]
		s
	end
end

# ╔═╡ ad3660de-89bb-8e52-1bf9-a0674f9965c6
md"
In the book the chains do not mix (``\widehat{R}`` of 1.15, effective sample sizes below 50) and the intervals for ``a`` and ``b`` are absurdly wide (90% intervals (-2531, -18) for ``a`` and (1.3, 162) for ``b``). The details differ for other simulated datasets; here the chains mix, but the intervals are just as absurd (even the sign of ``b`` is wrong) and more than half of the transitions are divergent, as with CmdStan in the CmdStan notebook:
"

# ╔═╡ 1bcd6211-0de3-8488-5234-ae850e08c46d
(divergences = divergences(r_break), tree_summary = tree_summary(r_break))

# ╔═╡ f03b221b-2879-b913-174f-1b735f2379ae
md" #### Figure 4.16: the simulated data, the true curve (black) and 20 posterior draws (red)."

# ╔═╡ 1ee8511c-2a83-1190-82b0-5c2c098c06df
let
	post = post_break
	xs = range(10, 20; length = 200)
	f = Figure(; size = (700, 450))
	ax = Axis(f[1, 1]; xlabel = "Exam score", ylabel = "Pr (correct answer)")
	ylims!(ax, 0, 1)
	for s in round.(Int, range(1, nrow(post); length = 20))
		lines!(ax, xs, 0.25 .+ 0.75 .* logistic.(post.a[s] .+ post.b[s] .* xs); color = (:red, 0.6), linewidth = 0.8)
	end
	lines!(ax, xs, 0.25 .+ 0.75 .* logistic.(-6 .+ 0.4 .* xs); color = :black, linewidth = 2)
	scatter!(ax, x_break, 0.5 .+ 0.985 .* (y_break .- 0.5); color = :black, markersize = 6)
	f
end

# ╔═╡ a041f121-4b19-7dec-c8ac-65ce2c8f4baa
md"
Several posterior curves are nearly step functions: pure guessing below some score and certain knowledge above it. The likelihood does not go to zero as the parameters go to infinity, so with a flat or very weak prior the posterior is (nearly) improper. The multilevel model fit to all 24 items at once was stable, because the other items rule out such extreme values.
"

# ╔═╡ 19445985-ac82-a473-72a0-6ec4600f3536
md" ### Exercise 4.2: a larger variation in discrimination, ``\sigma_\gamma = 1``."

# ╔═╡ 8cd6b29d-adbb-ccf1-1c11-24c67a4d560c
begin
	sim_g1 = simulate_exam(32, 24; sigma_gamma = 1.0, seed = 5)
	r_g1, post_g1 = fit_irt_d(sim_g1.data, irt_d_prior; seed = 5)
	cal_g1 = calibration(post_g1, sim_g1.truth)
	calibration_plot(cal_g1, "Simulated exam with 32 students and σ_γ = 1")
end

# ╔═╡ 198f9ec9-968c-2ab1-c47b-6c1b7bf7b7a3
let
	g = cal_g1[cal_g1.variable .== "gamma", :]
	(true_gammas_below_0_3 = count(<(0.3), g.truth), coverage = coverage(cal_g1),
	 sigma_gamma = (mean = mean(post_g1.sigma_gamma), q05 = quantile(post_g1.sigma_gamma, 0.05),
		q95 = quantile(post_g1.sigma_gamma, 0.95)))
end

# ╔═╡ 9e56f2e7-8b37-a04b-df08-ab136a17a2ca
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, and both posteriors side by side, for one fit of each kind: item A (flat prior and weakly informative prior), one item of the flat-prior loop, the hardest item of the refits with the corrected key (with and without guessing), the multilevel, bivariate and item-response models, the fits to the simulated exams (32 students, the first of the 20 repeated simulations, 100 students and σ_γ = 1) and the broken model. Set `BWP_STAN=true` (and have a CmdStan installation) to run it. For the models with `offset`/`multiplier` only the constrained parameters are compared (Stan does not save the unconstrained ones); for the bivariate model `e_ab`, `a`, `b`, `L_ab` and `Omega_ab`.
"

# ╔═╡ 3b58ba3e-9506-b016-da98-e6d40556a7dd
stan_logit_0 = "
data {
  int J;
  array[J] int<lower=0, upper=1> y;
  vector[J] x;
}
parameters {
  real a, b;
}
model {
  y ~ bernoulli_logit(a + b*x);
}
";

# ╔═╡ cd2193f9-cfb9-bd13-db61-eecd61ec1a84
stan_logit_prior = "
data {
  int J;
  array[J] int<lower=0, upper=1> y;
  vector[J] x;
  real mu_a, mu_b;
  real<lower=0> sigma_a, sigma_b;
}
transformed data {
  vector[J] x_adj = (x - mean(x))/sd(x);
}
parameters {
  real a, b;
}
model {
  a ~ normal(mu_a, sigma_a);
  b ~ normal(mu_b, sigma_b);
  y ~ bernoulli_logit(a + b*x_adj);
}
";

# ╔═╡ faafcbab-83c3-bf1f-017e-d8f129561bcb
stan_logit_guessing = "
data {
  int J;
  array[J] int<lower=0, upper=1> y;
  vector[J] x;
  real mu_a, mu_b;
  real<lower=0> sigma_a, sigma_b;
}
transformed data {
  vector[J] x_adj = (x - mean(x))/sd(x);
}
parameters {
  real a, b;
}
model {
  a ~ normal(mu_a, sigma_a);
  b ~ normal(mu_b, sigma_b);
  y ~ bernoulli(0.25 + 0.75*inv_logit(a + b*x_adj));
}
";

# ╔═╡ 2cffac2b-6063-87b3-81fc-30da687674be
stan_logit_guessing_multilevel = "
data {
  int N;   // number of observations
  int J;   // number of students
  int K;   // number of items on exam
  array[N] int<lower=0, upper=J> student;
  array[N] int<lower=0, upper=K> item;
  array[N] int<lower=0, upper=1> y;
  vector[J] x;
  real mu_mu_a, mu_mu_b;
  real<lower=0> sigma_mu_a, sigma_mu_b, mu_sigma_a, mu_sigma_b;
}
transformed data {
  vector[J] x_adj = (x - mean(x))/sd(x);
}
parameters {
  real mu_a, mu_b;
  real<lower=0> sigma_a, sigma_b;
  vector<offset=mu_a, multiplier=sigma_a>[K] a;
  vector<offset=mu_b, multiplier=sigma_b>[K] b;
}
model {
  a ~ normal(mu_a, sigma_a);
  b ~ normal(mu_b, sigma_b);
  mu_a ~ normal(mu_mu_a, sigma_mu_a);
  mu_b ~ normal(mu_mu_b, sigma_mu_b);
  sigma_a ~ exponential(1/mu_sigma_a);
  sigma_b ~ exponential(1/mu_sigma_b);
  y ~ bernoulli(0.25 + 0.75*inv_logit(a[item] + b[item] .* x_adj[student]));
}
";

# ╔═╡ 8cdbdb6d-b365-2679-48f8-1d2a02208cb2
stan_bivariate_cholesky = "
data {
  int N;   // number of observations
  int J;   // number of students
  int K;   // number of items on exam
  array[N] int<lower=0, upper=J> student;
  array[N] int<lower=0, upper=K> item;
  array[N] int<lower=0, upper=1> y;
  vector[J] x;
  vector[2] mu_mu_ab;
  vector<lower=0>[2] sigma_mu_ab, mu_sigma_ab;
}
transformed data {
  vector[J] x_adj = (x - mean(x))/sd(x);
}
parameters {
  vector[2] mu_ab;
  vector<lower=0>[2] sigma_ab;
  array[K] vector[2] e_ab;
  cholesky_factor_corr[2] L_ab;
}
transformed parameters {
  vector[K] a;
  vector[K] b;
  for (k in 1:K) {
    a[k] = mu_ab[1] + sigma_ab[1] * e_ab[k][1];
    b[k] = mu_ab[2] + sigma_ab[2] * e_ab[k][2];
  }
}
model {
  e_ab ~ multi_normal_cholesky([0,0], L_ab);
  mu_ab ~ normal(mu_mu_ab, sigma_mu_ab);
  sigma_ab ~ exponential(1/mu_sigma_ab);
  L_ab ~ lkj_corr_cholesky(1);
  y ~ bernoulli(0.25 + 0.75*inv_logit(a[item] + b[item] .* x_adj[student]));
}
generated quantities {
  corr_matrix[2] Omega_ab = multiply_lower_tri_self_transpose(L_ab);
}
";

# ╔═╡ dcb895d0-54a2-5d0b-133d-e4ddf12b658e
stan_irt_guessing = "
data {
  int N;   // number of observations
  int J;   // number of students
  int K;   // number of items on exam
  array[N] int<lower=0, upper=J> student;
  array[N] int<lower=0, upper=K> item;
  array[N] int<lower=0, upper=1> y;
  real mu_mu_beta;
  real<lower=0> sigma_mu_beta, mu_sigma_alpha, mu_sigma_beta;
}
parameters {
  real mu_beta;
  real<lower=0> sigma_alpha, sigma_beta;
  vector<offset=0, multiplier=sigma_alpha>[J] alpha;
  vector<offset=mu_beta, multiplier=sigma_beta>[K] beta;
}
model {
  alpha ~ normal(0, sigma_alpha);
  beta ~ normal(mu_beta, sigma_beta);
  mu_beta ~ normal(mu_mu_beta, sigma_mu_beta);
  sigma_alpha ~ exponential(1/mu_sigma_alpha);
  sigma_beta ~ exponential(1/mu_sigma_beta);
  y ~ bernoulli(0.25 + 0.75*inv_logit(alpha[student] - beta[item]));
}
";

# ╔═╡ ef04cad4-a459-9e5b-4017-7c5ef5c35759
stan_irt_discrimination = "
data {
  int N;   // number of observations
  int J;   // number of students
  int K;   // number of items on exam
  array[N] int<lower=0, upper=J> student;
  array[N] int<lower=0, upper=K> item;
  array[N] int<lower=0, upper=1> y;
  real mu_mu_beta;
  real<lower=0> sigma_mu_beta, mu_sigma_alpha, mu_sigma_beta, mu_sigma_gamma;
}
parameters {
  real mu_beta;
  real<lower=0> sigma_alpha, sigma_beta, sigma_gamma;
  vector<offset=0, multiplier=sigma_alpha>[J] alpha;
  vector<offset=mu_beta, multiplier=sigma_beta>[K] beta;
  vector<offset=1, multiplier=sigma_gamma>[K] gamma;
}
model {
  alpha ~ normal(0, sigma_alpha);
  beta ~ normal(mu_beta, sigma_beta);
  gamma ~ normal(1, sigma_gamma);
  mu_beta ~ normal(mu_mu_beta, sigma_mu_beta);
  sigma_alpha ~ exponential(1/mu_sigma_alpha);
  sigma_beta ~ exponential(1/mu_sigma_beta);
  sigma_gamma ~ exponential(1/mu_sigma_gamma);
  y ~ bernoulli(0.25 + 0.75*inv_logit(gamma[item] .* (alpha[student] - beta[item])));
}
";

# ╔═╡ b1398a6d-a214-ff6d-80ba-7545b61bd555
stan_logit_guessing_uncentered = "
data {
  int J;
  array[J] int<lower=0, upper=1> y;
  vector[J] x;
  real mu_a, mu_b;
  real<lower=0> sigma_a, sigma_b;
}
parameters {
  real a, b;
}
model {
  a ~ normal(mu_a, sigma_a);
  b ~ normal(mu_b, sigma_b);
  y ~ bernoulli(0.25 + 0.75*inv_logit(a + b*x));
}
";

# ╔═╡ 6043ed5d-8645-cb31-ab2d-e6cef30815e4
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ af0ba98f-23c5-5b8a-498b-6b80fb26877a
if compare_stan
	using CmdStan
end

# ╔═╡ 3d868a94-3e7a-3ae3-b22e-0ee5eb1b7025
if compare_stan
	begin
		item_data = (y, x) -> (J = J, x = Float64.(x), y = y)
		res_A0 = compare_with_stan("logit_0 item A", stan_logit_0,
			item_data(correct_0[:, 1], score_0), post_A0; seed = 1)
		k_flat = 2      # item B, one of the items that sampled
		res_flat = compare_with_stan("logit_0 item B", stan_logit_0,
			item_data(correct_0[:, k_flat], score_0), posterior_df(flat_fits.fit[findfirst(==("B"), flat_fits.item)]);
			seed = k_flat)
		res_A1 = compare_with_stan("logit_prior item A", stan_logit_prior,
			merge(item_data(correct_0[:, 1], score_0), prior_5), post_A1; seed = 1)
		res_items_1 = compare_with_stan("logit_prior item 1 (fixed key)", stan_logit_prior,
			merge(item_data(correct[:, items_1[1].k], score), prior_5), items_1[1].post; seed = items_1[1].k)
		res_items_2 = compare_with_stan("logit_guessing item 1", stan_logit_guessing,
			merge(item_data(correct[:, items_2[1].k], score), prior_5), items_2[1].post; seed = items_2[1].k)
		vcat(res_A0.comparison, res_flat.comparison, res_A1.comparison, res_items_1.comparison,
			res_items_2.comparison)
	end
end

# ╔═╡ 84cf8d36-1ad2-2040-3972-f4e6a435916d
if compare_stan
	begin
		res_ml = compare_with_stan("multilevel", stan_logit_guessing_multilevel,
			merge(longdata, ml_hyper), post_ml; seed = 1)
		res_bv = compare_with_stan("bivariate", stan_bivariate_cholesky,
			merge(longdata, bv_hyper), post_bv; seed = 1)
		res_irt = compare_with_stan("irt", stan_irt_guessing, merge(longdata, irt_prior), post_irt; seed = 1)
		res_irt_d = compare_with_stan("irt_discrimination", stan_irt_discrimination,
			merge(longdata, irt_d_prior), post_irt_d; init = 0.1, seed = 1)
		DataFrame([(model = r.comparison.model[1], n = nrow(r.comparison), max_abs_z = maximum(abs, r.comparison.z))
			for r in (res_ml, res_bv, res_irt, res_irt_d)])
	end
end

# ╔═╡ c4a46d70-f51c-d494-91bd-38dd9301a1de
if compare_stan
	begin
		res_sim32 = compare_with_stan("irt_discrimination sim32", stan_irt_discrimination,
			merge(sim32.data, irt_d_prior), post_sim32; init = 0.1, seed = 4)
		res_sim11 = compare_with_stan("irt_discrimination sim seed 11", stan_irt_discrimination,
			merge(simulate_exam(32, 24; seed = 11).data, irt_d_prior), post_sim11; init = 0.1, seed = 11)
		res_sim100 = compare_with_stan("irt_discrimination sim100", stan_irt_discrimination,
			merge(sim100.data, irt_d_prior), post_sim100; init = 0.1, seed = 4)
		res_g1 = compare_with_stan("irt_discrimination sigma_gamma 1", stan_irt_discrimination,
			merge(sim_g1.data, irt_d_prior), post_g1; init = 0.1, seed = 5)
		res_break = compare_with_stan("logit_guessing_uncentered", stan_logit_guessing_uncentered,
			break_data, post_break; seed = 123)
		DataFrame([(model = r.comparison.model[1], n = nrow(r.comparison), max_abs_z = maximum(abs, r.comparison.z))
			for r in (res_sim32, res_sim11, res_sim100, res_g1, res_break)])
	end
end

# ╔═╡ 1b003764-f599-5fa0-f28e-0178c62444db
if compare_stan
	res_break.comparison
end

# ╔═╡ 72e06f14-85fd-2998-7344-89fa969cc0e4
md"
For the broken model the posterior means of the two samplers differ by tens of units, but in units of the posterior sd (about 1000 for ``a``, 600 for ``b``) they agree: the posterior is nearly improper, and both samplers wander over the same huge range.
"

# ╔═╡ ac3a2e7d-93cc-cc82-fcfa-54c94d3580a4
md"
The item-response model with discrimination parameters does not reach ``|z| < 0.1`` on the simulated exams (largest ``|z|`` about 0.56, for 100 students and for ``\sigma_\gamma = 1``). This is not a difference between the samplers: the posterior of these datasets has a second mode, in which the discrimination ``\gamma_k`` of one or more items is negative and its difficulty ``\beta_k`` lies on the other side of the abilities. With `init = 0.1` some of the Stan chains end up in that mode (one of the four for 100 students, item 1), while the DynamicHMC chains, which all start at the centre of Stan's initial region, stay in the main mode. The means per chain show it (a DynamicHMC run with random initial values per chain also lands in both modes). The remaining differences, ``|z|`` up to about 0.2 for the real exam and the other simulated exams, are of the size expected from Monte Carlo error with the effective sample sizes of 250–1000 of these models.
"

# ╔═╡ e9c20496-98dc-43f9-792e-39c3852669be
if compare_stan
	let
		chain_means(post, v) = [round(mean(post[(c - 1) * 1000 + 1:c * 1000, v]); digits = 2) for c in 1:4]
		rows = [("100 students", res_sim100, post_sim100, "beta.1"), ("100 students", res_sim100, post_sim100, "gamma.1"),
			("σ_γ = 1", res_g1, post_g1, "beta.23"), ("σ_γ = 1", res_g1, post_g1, "gamma.23")]
		DataFrame(simulated_exam = first.(rows), parameter = last.(rows),
			stan_chain_means = [chain_means(posterior_df(r[2].fit), r[4]) for r in rows],
			dhmc_chain_means = [chain_means(r[3], r[4]) for r in rows])
	end
end

# ╔═╡ 1b0600cf-b003-27c4-ea77-12edfa101604
if compare_stan
	stan_comparison = vcat(res_A0.comparison, res_flat.comparison, res_A1.comparison, res_items_1.comparison,
		res_items_2.comparison, res_ml.comparison, res_bv.comparison, res_irt.comparison, res_irt_d.comparison,
		res_sim32.comparison, res_sim11.comparison, res_sim100.comparison, res_g1.comparison,
		res_break.comparison; cols = :union)
end;

# ╔═╡ deea0616-733e-56ef-97d3-53de437daff4
if compare_stan
	combine(groupby(stan_comparison, :model, sort = false), :z => (z -> maximum(abs, z)) => :max_abs_z)
end

# ╔═╡ 695e4034-cf64-b9e7-3f8c-9c3b0fbbb393
md"
The elapsed times of both runs, in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another; the first run of a model includes Julia's compilation of its code), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"

# ╔═╡ 9a572d99-8077-8b4f-361b-d59b57dc9ec7
if compare_stan
	stan_timing = DataFrame([res_A0.timing, res_flat.timing, res_A1.timing, res_items_1.timing,
		res_items_2.timing, res_ml.timing, res_bv.timing, res_irt.timing, res_irt_d.timing,
		res_sim32.timing, res_sim11.timing, res_sim100.timing, res_g1.timing, res_break.timing])
end

# ╔═╡ Cell order:
# ╠═9379fa52-91b2-27f3-fd82-5ef8930eb3dd
# ╠═315b73f2-1d68-8799-2b37-a21f5220c577
# ╠═6e9e1c13-b134-5849-ee7a-39efab40e079
# ╟─abdea6ce-c59c-fcbe-939e-20922a67c919
# ╟─f96e4112-e84b-b491-6cd5-0fd1b4c8bb9e
# ╠═e87ff880-c7fd-0146-faae-30b4d411da7b
# ╟─b14299d9-62d7-746c-9f71-70a13299a08e
# ╟─e6f3160f-7034-4cc7-88e9-cf56afb91492
# ╠═df76cbd8-bec7-8bcd-118c-63f247068d2f
# ╠═fbb8550f-28db-1ceb-b031-807c86823fc0
# ╠═d1b45dec-a612-08c2-6a99-a94b87e8a327
# ╟─789223d3-85c9-c52f-446a-587e58ecff5a
# ╠═c709de34-3439-c842-72e8-673146a22005
# ╠═4bfa67d6-99b2-f690-5662-5f3b0c6246c7
# ╟─0ca5126a-cda2-5487-a373-b2a4a5ad16db
# ╠═e7bf7875-a8e6-2bb3-e8a5-af1095fc1b50
# ╟─cc3d42bb-09d3-04d4-9fac-369ea40d4622
# ╟─9abcfa84-2032-f745-0074-3a189722ccc7
# ╟─52ddc1d6-dd81-b67f-9658-76d01fa03fbd
# ╠═d800c1a3-bb88-e0ae-972b-30a8537fbef5
# ╠═380f1f8c-90d7-49ff-8c17-adfa0084f011
# ╠═01a8b137-fec4-6f88-7548-9cb3cc2b367c
# ╟─f2987f2a-0faa-b740-87db-0d80257629e5
# ╠═c34d71cd-0bfe-9ce2-9632-742f90cecbb6
# ╟─658745fc-9f67-581d-3055-ed02fdc55121
# ╠═57029d22-1630-a6c0-6df2-4110c84899bf
# ╠═1872911f-3681-c8b2-83cf-1ad60572fe50
# ╟─46b7bb19-537b-d92c-71ca-0b77b5ff1917
# ╠═0dcb1b25-ee3e-e856-32ae-3940ce65feaa
# ╟─c0c81558-c494-56f9-74c7-fb07a917c444
# ╟─a445eaa2-7ed4-9990-cf32-8e5eac0a2b00
# ╠═f6bfc830-a406-c0db-abc6-5f1f125647eb
# ╟─f8b5a451-5639-9e17-5ef1-7bcd44446800
# ╠═ffb64ed8-52a1-edbb-9ff4-b6004c1684ed
# ╠═2c29e83f-50e5-2cdc-4e45-9075dff8bc6d
# ╟─234895c8-dc6a-a374-d868-c8a470cb0b5d
# ╠═d429ad0f-bdfe-d2a9-755d-8a103b31b434
# ╟─a8127130-2a0a-3363-e8db-29bcda338626
# ╠═7e02a5a0-b77d-0caf-df2f-764ceabc4383
# ╟─40525c42-1197-765d-fd68-e40f440da209
# ╠═974caa36-0ef8-f055-2d80-956cbbc64fee
# ╠═342f20bf-701a-1e5a-a844-ca297f11a5b6
# ╠═2cb866a3-f017-977f-fabe-44ea1f5db3d9
# ╟─f80a46e6-a47e-b0b7-1299-ab33cb6ab79c
# ╟─dc4dea58-d3d6-0b17-e922-f30a700a28bc
# ╠═8f196ace-29b4-f783-6033-f0654c5a16a1
# ╟─ddeb5c5b-7e16-9bd4-3da6-d1a36940ecc4
# ╠═a0a92db8-3df0-226d-8386-71aec9ae2ecd
# ╠═169a642b-cbab-0503-ca7b-5fc3ffdaa4d5
# ╟─7661877b-750f-7ded-dbc2-c27a5ad82bde
# ╟─6cc5c193-2b06-5131-3d0d-ec42e45385dd
# ╠═98db7340-2ae6-ef18-bb8e-e614aafc5b9d
# ╠═2f786ad7-3e7b-d433-747f-921c9eb6e46e
# ╟─ee631081-16de-95e4-7410-d1aa5e00eea6
# ╠═67991cc5-d781-a37d-3a39-989a522ea41f
# ╟─ec88111c-0e5d-aa1a-c8d2-2e5e89d96059
# ╠═1183b887-fcdc-3e6f-57a4-9899d4afebe5
# ╟─b1aade0b-a78d-481b-4d82-08a452a292f7
# ╟─66f221c1-f301-7797-fe6d-1cee8fb43c15
# ╠═3c7e061e-a650-0498-5aa3-1dad6c92105f
# ╟─6cf7d159-c550-6c43-b343-0bbab1a80dd1
# ╠═c35cc7aa-cd47-63eb-d734-55ad006414db
# ╠═5714bb18-ed87-11b2-897a-27acfea9744e
# ╟─082e358b-b2da-ff61-ee4d-b96cf842e8ab
# ╠═4c1469fb-dfa1-ebc9-e08d-8b16d55fc70a
# ╟─b53d0851-52de-f2ba-6376-315470db34d4
# ╠═527d15a8-0725-b5ff-e92a-74c707bc8925
# ╟─9e7a96a4-1c64-e0c7-0159-fecd4f7dda41
# ╟─b5d09b3d-86fa-27aa-9a08-3962ce16e396
# ╠═8f190f4e-ebb3-6dac-a15b-9c762a92608d
# ╠═d7841d8f-bdcf-d6ab-ad6b-2cb599d9002d
# ╟─fa924d34-1eea-1a3f-a559-11e4eb3d5cbc
# ╠═96a1be1b-e885-f81c-3b74-8d4b5c6a2835
# ╟─ae62393b-077a-713b-df75-012e1935e65f
# ╟─d9cc928e-482c-9a15-2208-274abe54c137
# ╠═3bfb3e55-7b3f-699e-2709-23c78efed8d8
# ╠═0ff25e99-698d-96ff-e4a2-d77bacb61c57
# ╟─dcade139-244c-1dbe-a69c-911b424883a6
# ╠═5969223c-f72f-cbc0-0ab7-cd8fb5729e4a
# ╟─2b0dfe68-8b2b-83ec-4622-b388d52053f5
# ╟─067b29d9-6fee-4736-bbd9-c35f171a4518
# ╠═91adc3a6-1652-0893-6c72-218b5b1f1f11
# ╠═55f627a7-359a-7664-ad12-a534c30652b1
# ╠═11e0cb23-bc9e-78be-c431-eb41fdab552e
# ╠═cd7f3a06-564a-12b6-0aa7-91f4a2b0f6f0
# ╟─9a089f6d-630f-cf21-b84d-378bfc2e69c7
# ╠═561c46f1-e69c-d517-aee3-3a742319a9fe
# ╟─5e95cf06-ef21-8697-4a6c-192220f62a3a
# ╟─43853df5-932e-dc8f-70e1-8ca70873312a
# ╠═a98797bf-8685-b3a3-9255-eaa780f746c2
# ╠═5a218d45-d79c-b90a-a7ab-ca862bb220b5
# ╠═f4bb4340-5a38-6690-1c69-b4614acdf5f6
# ╟─5fecdb7d-3c63-b133-bfe3-03683dcc4efc
# ╠═e937bef7-7188-afc1-141a-4f27a6d84c97
# ╟─2dd11588-dddf-b59f-7dab-3c801e10460f
# ╠═6b8cc972-3c62-76be-9b4a-0082b67bd241
# ╟─2c8ca836-62a3-5958-64c6-77ff3ff1be69
# ╟─14a47315-d316-0125-2562-0fe4fc1d8cdd
# ╠═471f7f6e-ed63-f6f6-7f35-1a94662970c5
# ╟─ebea9350-b98c-2f3c-30d6-34cad1032318
# ╟─7a941436-bf47-8cea-76b0-4273562e5bcd
# ╠═da4c9a72-81c6-c915-2dbe-2f4f7b91116c
# ╠═666ffb85-6f15-14c6-f1d5-842ec900fc5e
# ╠═eb8b6697-623e-a69d-ed69-37d192105a8f
# ╠═0e355ca3-074b-4210-4b9a-8620052e7b2a
# ╟─28eb85da-67f6-24b6-f883-cdea461d41e7
# ╠═751f3ecb-d261-4602-8c55-9578e9c9a3c0
# ╠═7f216375-8073-f0e2-4eed-bcb5edab9640
# ╠═f91a3c71-b928-0d33-6906-e21329281ba9
# ╟─785ddd17-4f72-bc29-5620-2ccb4b668c74
# ╠═582426fc-4f66-ef55-5003-8fc37fa52fea
# ╠═79c81c98-d8c5-a93a-b01f-195342780257
# ╟─194d73fd-077f-9d5a-1da1-b6d8f62ff288
# ╟─230715cf-ab97-7753-10b6-c69c42dccf06
# ╠═adcea112-3635-922e-80f1-7d8eeaecbd6e
# ╟─ea7b061b-f9aa-3964-04c5-dd805b7cef34
# ╠═98d34133-defb-ac5d-b9fe-42c1ab67724b
# ╠═481e6061-5cd9-026e-146c-9d01bbe64843
# ╠═0e3fc67c-fcdf-703f-54ee-b90480f282a9
# ╟─516c1d11-6360-d8b5-bb14-c07ee2d2ccff
# ╟─a440eb45-266f-1349-62be-9afd85880824
# ╠═b0efc38d-4a08-904f-3a11-7f6697e9516c
# ╠═2ad7da29-0229-f68d-0203-e838c1db9707
# ╟─303a75f1-4c0a-d8ef-b696-6a904aae4919
# ╟─4baf2f4c-5d4c-d5aa-1c18-4d11920ff3d7
# ╠═5cecf97d-3011-73ec-5e3f-e7f8584d5f34
# ╠═a771ccde-e87c-8774-e8a3-02cd69b357dc
# ╟─ad3660de-89bb-8e52-1bf9-a0674f9965c6
# ╠═1bcd6211-0de3-8488-5234-ae850e08c46d
# ╟─f03b221b-2879-b913-174f-1b735f2379ae
# ╠═1ee8511c-2a83-1190-82b0-5c2c098c06df
# ╟─a041f121-4b19-7dec-c8ac-65ce2c8f4baa
# ╟─19445985-ac82-a473-72a0-6ec4600f3536
# ╠═8cd6b29d-adbb-ccf1-1c11-24c67a4d560c
# ╠═198f9ec9-968c-2ab1-c47b-6c1b7bf7b7a3
# ╟─9e56f2e7-8b37-a04b-df08-ab136a17a2ca
# ╠═3b58ba3e-9506-b016-da98-e6d40556a7dd
# ╠═cd2193f9-cfb9-bd13-db61-eecd61ec1a84
# ╠═faafcbab-83c3-bf1f-017e-d8f129561bcb
# ╠═2cffac2b-6063-87b3-81fc-30da687674be
# ╠═8cdbdb6d-b365-2679-48f8-1d2a02208cb2
# ╠═dcb895d0-54a2-5d0b-133d-e4ddf12b658e
# ╠═ef04cad4-a459-9e5b-4017-7c5ef5c35759
# ╠═b1398a6d-a214-ff6d-80ba-7545b61bd555
# ╠═6043ed5d-8645-cb31-ab2d-e6cef30815e4
# ╠═af0ba98f-23c5-5b8a-498b-6b80fb26877a
# ╠═3d868a94-3e7a-3ae3-b22e-0ee5eb1b7025
# ╠═84cf8d36-1ad2-2040-3972-f4e6a435916d
# ╠═c4a46d70-f51c-d494-91bd-38dd9301a1de
# ╠═1b003764-f599-5fa0-f28e-0178c62444db
# ╟─72e06f14-85fd-2998-7344-89fa969cc0e4
# ╟─ac3a2e7d-93cc-cc82-fcfa-54c94d3580a4
# ╠═e9c20496-98dc-43f9-792e-39c3852669be
# ╠═1b0600cf-b003-27c4-ea77-12edfa101604
# ╠═deea0616-733e-56ef-97d3-53de437daff4
# ╟─695e4034-cf64-b9e7-3f8c-9c3b0fbbb393
# ╠═9a572d99-8077-8b4f-361b-d59b57dc9ec7
