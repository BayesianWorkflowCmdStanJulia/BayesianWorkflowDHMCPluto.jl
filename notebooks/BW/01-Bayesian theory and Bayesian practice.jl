### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ ac784d7e-f38c-4710-af73-70b2ca5394db
using Pkg

# ╔═╡ 12b9f2a8-cf07-428c-985f-df535957c626
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ f2ccf11c-45fd-411d-840a-3ca5d8bc3440
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ a54ed81f-0e02-4177-b991-6e8f2abf8e0f
md" ## Chapter 1 - Bayesian theory and Bayesian practice."

# ╔═╡ 5b03eaed-99d4-463b-b596-5b3d1d5d4c93
md" ##### Set page layout for notebook."

# ╔═╡ 6c2ebc26-4192-47ee-99ee-687174fbbcb5
notebook_layout()

# ╔═╡ 71e849ba-6a6b-4b97-84ae-3a9678c3feb1
md"
Chapter 1 is mostly conceptual. Its one worked example is in Section 1.3 (*There is no safe haven*): five data points relating the attractiveness of parents to the percentage of girls among their children (Figure 1.1). The book's code for it is `misc/chapter_10/section_10_05/sexratio.R` with the Stan models `sexratio_linear_0.stan` and `sexratio_linear_prior.stan`. Below, both Stan models are translated to DynamicHMC.jl; the Stan programs themselves run at the end of the notebook, to compare the posteriors.
"

# ╔═╡ 4b5fec0f-b752-4b7c-8ce4-f6ad6d5d97e8
md" ### 1.1 Why Bayes? A model can be run in both directions."

# ╔═╡ da4ac1b2-b3dd-4e39-82b5-7339d966d5e5
md"
A Bayesian model defines a joint distribution ``p(y, \theta) = p(\theta) p(y | \theta)``. We can go forward (draw ``\theta`` from the prior, then simulate ``y``) or backward (observe ``y``, then infer ``\theta``). Below, the sex-ratio example goes backward (fit the model to the data) and then forward (simulate data from an assumed parameter value).
"

# ╔═╡ 3192b3db-3042-4a82-82f9-a400f630800c
md" ### 1.3 An example with weak data and strong prior."

# ╔═╡ 44f51c88-160c-4b71-bae1-0aa61c8f1710
md"
Attractiveness was rated on a five-point scale, coded here as ``x = -2, \ldots, 2``. ``y`` is the percentage of girl births for parents in each category.
"

# ╔═╡ d3d1bc71-080f-4f79-98a5-536996cbc022
sexratio = DataFrame(x = -2.0:2.0, y = [50.0, 44.0, 50.0, 47.0, 56.0])

# ╔═╡ df7e0c89-875e-485f-9262-330175e3e410
md" #### The two models of the book: flat priors and informative priors."

# ╔═╡ 00bc68d6-6c57-45b5-bac5-3035b87fed3d
md"""###### The Stan model with flat priors (`sexratio_linear_0.stan`):
```stan
data {
  int N;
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
###### The DynamicHMC translation: no prior statements means flat (improper) priors, so the log density is the log likelihood alone. `sigma` gets the transformation `asℝ₊` (Stan's `<lower=0>`)."""

# ╔═╡ 7980e1dc-de4d-4a4c-9c8b-4035e13772a0
begin
	struct SexRatio0
		x::Vector{Float64}
		y::Vector{Float64}
	end
	(m::SexRatio0)(θ) = sum(logpdf(Normal(θ.a + θ.b * m.x[i], θ.sigma), m.y[i]) for i in eachindex(m.y))
	t_sexratio = as((a = asℝ, b = asℝ, sigma = asℝ₊))
end;

# ╔═╡ d09019db-b743-43c3-b554-7a55d4f30acf
md"""###### The Stan model with informative priors (`sexratio_linear_prior.stan`), the prior parameters passed as data:
```stan
data {
  int N;
  vector[N] x;
  vector[N] y;
  real mu_a, mu_b;
  real<lower=0> sigma_a, sigma_b;
}
parameters {
  real a, b;
  real<lower=0> sigma;
}
model {
  a ~ normal(mu_a, sigma_a);
  b ~ normal(mu_b, sigma_b);
  y ~ normal(a + b*x, sigma);
}
```
###### The DynamicHMC translation, with the same transformation `t_sexratio`. `sigma` keeps a flat prior."""

# ╔═╡ 78c7aa63-757b-4d08-a85e-2f527928eb09
begin
	struct SexRatioPrior
		x::Vector{Float64}
		y::Vector{Float64}
		mu_a::Float64
		sigma_a::Float64
		mu_b::Float64
		sigma_b::Float64
	end
	(m::SexRatioPrior)(θ) = logpdf(Normal(m.mu_a, m.sigma_a), θ.a) + logpdf(Normal(m.mu_b, m.sigma_b), θ.b) +
		sum(logpdf(Normal(θ.a + θ.b * m.x[i], θ.sigma), m.y[i]) for i in eachindex(m.y))
end;

# ╔═╡ df7732d6-a807-4d40-82f5-af2f46db48ae
begin
	sexratio_data = (N = nrow(sexratio), x = sexratio.x, y = sexratio.y)
	m_sexratio_0 = SexRatio0(sexratio.x, sexratio.y)
end;

# ╔═╡ 77a69d94-cd14-40ea-95d3-1534c73dd272
md" #### Least squares (maximum likelihood, i.e. flat priors)."

# ╔═╡ 67aef335-69d3-4fd5-bf90-b22f8aceec3d
md"
With flat priors the posterior mode is the least-squares estimate. The CmdStan notebook finds it with CmdStan's optimizer (`Optimize()`); here `dhmc_quap` finds the mode of the same log density with Optim.jl (L-BFGS, without the Jacobian of the transformation, as Stan's optimizer by default). The closed form ``(X^T X)^{-1} X^T y`` gives the same line.
"

# ╔═╡ 1db37262-e1d8-477a-95ba-b7f12ef33919
mle_0 = let
	q = dhmc_quap(m_sexratio_0, t_sexratio)
	DataFrame(permutedims(q.mode), q.names)
end

# ╔═╡ 8974bcc4-3144-4ae8-be49-3069918771c8
let
	X = [ones(nrow(sexratio)) sexratio.x]
	coefs = X \ sexratio.y
	resid = sexratio.y .- X * coefs
	s = sqrt(sum(abs2, resid) / (nrow(sexratio) - 2))
	se = s .* sqrt.(diag(inv(X' * X)))
	DataFrame(parameter = ["a", "b"], estimate = coefs, std_err = se)
end

# ╔═╡ d12a13d2-1f26-4ce9-9c9c-aec4a96a53c6
md"
The slope is 1.5 with a standard error of 1.4: with five data points the data say very little about ``b``. Sampling with flat priors gives a posterior for ``b`` that is even wider, because ``\sigma`` is also estimated from these five points.
"

# ╔═╡ ac945bc0-1ed7-4c4a-8c7b-480047f2d353
begin
	r_0 = dhmc_sample(m_sexratio_0, t_sexratio; rng = Xoshiro(123))
	post_0 = posterior_df(r_0)
	model_summary(post_0, [:a, :b, :sigma])
end

# ╔═╡ 977fae1d-8fda-4b5c-bc11-198fbcb2dfd2
md" #### Informative prior."

# ╔═╡ 7fc2a372-110b-41ff-b4e9-8b117a56e0a6
md"
Across many countries the percentage of girl births is very stable, roughly 48.5% to 49%. The book uses

* ``a \sim \text{normal}(48.8, 0.5)``: ``x`` is centered, so ``a`` is the percentage of girls for parents of average attractiveness.
* ``b \sim \text{normal}(0, 0.2)``: no expected sign, and at most about 0.8 percentage points difference between the lowest and highest category.

Note: the book's script `sexratio.R` passes `mu_a = 45.8`; the text (and the figure) use 48.8, as we do here.
"

# ╔═╡ 17d17354-d6a7-468e-8593-f15f50c3e89d
sexratio_prior = (mu_a = 48.8, sigma_a = 0.5, mu_b = 0.0, sigma_b = 0.2);

# ╔═╡ 06c7fccd-ba19-44e0-91bd-1173d786cd5f
begin
	m_sexratio_prior = SexRatioPrior(sexratio.x, sexratio.y, sexratio_prior...)
	r_1 = dhmc_sample(m_sexratio_prior, t_sexratio; rng = Xoshiro(123))
	post_1 = posterior_df(r_1)
	model_summary(post_1, [:a, :b, :sigma])
end

# ╔═╡ 3f881c6b-bd35-45be-9f5e-b812a59f7cda
dhmc_summary(r_1)

# ╔═╡ 42cd0b2c-739b-49bc-aca6-69ea2a57db4a
md"
The book reports a posterior mean of 0.02 and a standard deviation of 0.20 for ``b``: the data supply very little information compared with the prior.
"

# ╔═╡ 4163a958-599b-4bcd-b3f5-fd4bebd441d3
md" #### Figure 1.1"

# ╔═╡ eeabeaf6-597d-42b9-beb8-ac8a774535eb
let
	xs = range(-2.2, 2.2; length = 2)
	a_ls, b_ls = mle_0.a[1], mle_0.b[1]
	a_b, b_b = median(post_1.a), median(post_1.b)
	f = Figure(; size = (1100, 450))
	for (i, (title, a, b, ypos)) in enumerate([
			("Least-squares estimate", a_ls, b_ls, 49.2),
			("Bayes estimate with informative prior", a_b, b_b, 45.0)])
		ax = Axis(f[1, i]; title, xlabel = "Attractiveness of parent",
			ylabel = "Percentage of girl babies",
			yticks = ([45, 50, 55], ["45%", "50%", "55%"]))
		ylims!(ax, 43, 57)
		scatter!(ax, sexratio.x, sexratio.y; color = :black)
		lines!(ax, xs, a .+ b .* xs; color = :blue, linewidth = 2)
		text!(ax, 0.3, ypos; text = "y = $(round(a; digits = 1)) + $(round(b; digits = 2)) x", color = :blue)
	end
	f
end

# ╔═╡ 4fbeeb02-49fc-44a8-a211-87f3f728fd30
md" #### Posterior uncertainty under both priors."

# ╔═╡ 53143fa0-5dec-4c4a-a31b-6ae946fc8bc7
let
	xs = range(-2.2, 2.2; length = 2)
	f = Figure(; size = (1100, 800))
	for (row, (post, label)) in enumerate([(post_0, "flat priors"), (post_1, "informative prior")])
		ax = Axis(f[row, 1]; title = "Posterior draws of (a, b), $(label)", xlabel = "a", ylabel = "b")
		limits!(ax, 35, 65, -8, 8)
		scatter!(ax, post.a[1:400], post.b[1:400]; color = (:black, 0.4), markersize = 4)
		ax = Axis(f[row, 2]; title = "100 posterior regression lines, $(label)",
			xlabel = "Attractiveness of parent", ylabel = "Percentage of girl babies")
		ylims!(ax, 40, 60)
		for i in 1:100
			lines!(ax, xs, post.a[i] .+ post.b[i] .* xs; color = (:grey, 0.3))
		end
		scatter!(ax, sexratio.x, sexratio.y; color = :black)
	end
	f
end

# ╔═╡ c57e8cfb-6b4b-4559-a2d7-1ccbeb7d4529
md" #### Going forward: data simulated with no effect at all."

# ╔═╡ 33dda7f4-f8b6-43dd-9e81-668a027354e4
md"
The other direction of the model. Assume there is no effect (every category has a probability of 0.488 of a girl), split the 2792 parents over the five categories as in the survey, and simulate the percentages of girls (this simulation is also in `sexratio.R`). Fitting a least-squares line to each simulated dataset shows how easily five noisy percentages produce slopes like the one in the data.
"

# ╔═╡ 736f3c8e-483c-4a4c-bb02-a86653e44c2a
begin
	Random.seed!(123)
	n_cat = round.(Int, 2792 .* [0.02, 0.05, 0.45, 0.37, 0.11])
	p_girl = 0.488
	n_sims = 1000
	y_sim = [100 .* rand.(Binomial.(n_cat, p_girl)) ./ n_cat for _ in 1:n_sims]
	X_sim = [ones(5) collect(-2.0:2.0)]
	b_sim = [(X_sim \ y)[2] for y in y_sim]
end;

# ╔═╡ 3d231e7e-b0ea-4410-a723-10ec5426f2e6
let
	f = Figure(; size = (1100, 700))
	for k in 1:20
		ax = Axis(f[fldmod1(k, 5)...]; yticks = ([45, 50, 55], ["45%", "50%", "55%"]))
		ylims!(ax, 43, 57)
		scatter!(ax, -2:2, y_sim[k]; color = :black, markersize = 6)
		c = X_sim \ y_sim[k]
		lines!(ax, [-2, 2], c[1] .+ c[2] .* [-2, 2]; color = :blue)
	end
	f
end

# ╔═╡ f47babb9-89e3-4c38-aef3-889f623d1c35
(sd_slope_no_effect = std(b_sim), share_slope_above_1_5 = mean(abs.(b_sim) .>= 1.5))

# ╔═╡ 61fbcf78-5568-423e-aac4-8baadfe02faa
md" ### Exercise 1.3(b): sensitivity to the prior scale."

# ╔═╡ e25fd282-be96-45d3-8e9a-9c1085991493
md"
Refit the model for a range of prior scales for ``b`` and plot the posterior mean and 90% interval of ``b`` against the scale. With a small scale the prior dominates; only with very wide priors do we get back to the least-squares estimate and its large uncertainty.
"

# ╔═╡ 14da8d8f-2a0b-455c-8841-d23095f80c39
sens = let
	scales = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
	rows = map(scales) do s
		m = SexRatioPrior(sexratio.x, sexratio.y, 48.8, 0.5, 0.0, s)
		b = posterior_df(dhmc_sample(m, t_sexratio; rng = Xoshiro(123))).b
		(sigma_b = s, mean = mean(b), q05 = quantile(b, 0.05), q95 = quantile(b, 0.95))
	end
	DataFrame(rows)
end

# ╔═╡ cd02c051-bc16-4e14-8f88-45469419f373
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; xscale = log10, xlabel = "Prior scale of b, sigma_b",
		ylabel = "Posterior of b", title = "Posterior mean and 90% interval of the slope b")
	band!(ax, sens.sigma_b, sens.q05, sens.q95; color = (:blue, 0.2))
	lines!(ax, sens.sigma_b, sens.mean; color = :blue)
	scatter!(ax, sens.sigma_b, sens.mean; color = :blue)
	hlines!(ax, [mle_0.b[1]]; color = :black, linestyle = :dash)
	text!(ax, 0.06, mle_0.b[1] + 0.1; text = "least-squares estimate")
	f
end

# ╔═╡ 8b9f3e2c-d1d5-40e2-80a4-be2dd4cc125d
md" ### Comparison with Stan.

###### The two Stan programs of the CmdStan notebook, run with CmdStan.jl (same data and seed), and both posteriors side by side. Set `BWP_STAN=true` (and have a CmdStan installation) to run it.

With flat priors and five observations the posterior of `b` is a Student-t with 2 degrees of freedom and that of `sigma` has a tail like ``\sigma^{-3}``: their variances are infinite, so the sample means and sds (and with them `z`) vary much more from run to run than for the informative-prior model. Here `z` of `sigma` in the flat-prior model is about 0.1 (with sds of 12.6 and 8.7 from 4000 draws each); this is Monte Carlo noise of a heavy-tailed posterior, not a difference between the two models: the informative-prior model, whose posterior has light tails, agrees within |z| < 0.05."

# ╔═╡ f9339977-3906-4fbf-a5f1-82edcfd1ac1a
stan_sexratio_0 = "
data {
  int N;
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

# ╔═╡ 3122d01e-2565-43ed-953b-4b2f6a7deb9f
stan_sexratio_prior = "
data {
  int N;
  vector[N] x;
  vector[N] y;
  real mu_a, mu_b;
  real<lower=0> sigma_a, sigma_b;
}
parameters {
  real a, b;
  real<lower=0> sigma;
}
model {
  a ~ normal(mu_a, sigma_a);
  b ~ normal(mu_b, sigma_b);
  y ~ normal(a + b*x, sigma);
}
";

# ╔═╡ 7b372a6a-b5a7-4719-801e-d84f6b7330c4
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 03de787a-42c7-43b7-a5b0-a17feeeadb6f
if compare_stan
	using CmdStan
end

# ╔═╡ 4a94e11b-e786-4895-a944-8ad18f46c9eb
if compare_stan
	res_sexratio_0 = compare_with_stan("sexratio_linear_0", stan_sexratio_0, sexratio_data, post_0; seed = 123)
	res_sexratio_0.comparison
end

# ╔═╡ a0430e98-beff-4ab5-a7ed-45a9d4039cd0
if compare_stan
	res_sexratio_prior = compare_with_stan("sexratio_linear_prior", stan_sexratio_prior,
		merge(sexratio_data, sexratio_prior), post_1; seed = 123)
	res_sexratio_prior.comparison
end

# ╔═╡ 60623106-89d9-49a7-93dd-609f946ee41e
if compare_stan
	stan_comparison = vcat(res_sexratio_0.comparison, res_sexratio_prior.comparison; cols = :union)
end

# ╔═╡ b88ee70c-046c-4d8f-bef2-7335d4c08440
md"
###### Elapsed times in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, the number to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"

# ╔═╡ 0409365b-5bef-4e5d-aea5-8334cd1a639a
if compare_stan
	stan_timing = DataFrame([res_sexratio_0.timing, res_sexratio_prior.timing])
end

# ╔═╡ Cell order:
# ╠═ac784d7e-f38c-4710-af73-70b2ca5394db
# ╠═12b9f2a8-cf07-428c-985f-df535957c626
# ╠═f2ccf11c-45fd-411d-840a-3ca5d8bc3440
# ╟─a54ed81f-0e02-4177-b991-6e8f2abf8e0f
# ╟─5b03eaed-99d4-463b-b596-5b3d1d5d4c93
# ╠═6c2ebc26-4192-47ee-99ee-687174fbbcb5
# ╟─71e849ba-6a6b-4b97-84ae-3a9678c3feb1
# ╟─4b5fec0f-b752-4b7c-8ce4-f6ad6d5d97e8
# ╟─da4ac1b2-b3dd-4e39-82b5-7339d966d5e5
# ╟─3192b3db-3042-4a82-82f9-a400f630800c
# ╟─44f51c88-160c-4b71-bae1-0aa61c8f1710
# ╠═d3d1bc71-080f-4f79-98a5-536996cbc022
# ╟─df7e0c89-875e-485f-9262-330175e3e410
# ╟─00bc68d6-6c57-45b5-bac5-3035b87fed3d
# ╠═7980e1dc-de4d-4a4c-9c8b-4035e13772a0
# ╟─d09019db-b743-43c3-b554-7a55d4f30acf
# ╠═78c7aa63-757b-4d08-a85e-2f527928eb09
# ╠═df7732d6-a807-4d40-82f5-af2f46db48ae
# ╟─77a69d94-cd14-40ea-95d3-1534c73dd272
# ╟─67aef335-69d3-4fd5-bf90-b22f8aceec3d
# ╠═1db37262-e1d8-477a-95ba-b7f12ef33919
# ╠═8974bcc4-3144-4ae8-be49-3069918771c8
# ╟─d12a13d2-1f26-4ce9-9c9c-aec4a96a53c6
# ╠═ac945bc0-1ed7-4c4a-8c7b-480047f2d353
# ╟─977fae1d-8fda-4b5c-bc11-198fbcb2dfd2
# ╟─7fc2a372-110b-41ff-b4e9-8b117a56e0a6
# ╠═17d17354-d6a7-468e-8593-f15f50c3e89d
# ╠═06c7fccd-ba19-44e0-91bd-1173d786cd5f
# ╠═3f881c6b-bd35-45be-9f5e-b812a59f7cda
# ╟─42cd0b2c-739b-49bc-aca6-69ea2a57db4a
# ╟─4163a958-599b-4bcd-b3f5-fd4bebd441d3
# ╠═eeabeaf6-597d-42b9-beb8-ac8a774535eb
# ╟─4fbeeb02-49fc-44a8-a211-87f3f728fd30
# ╠═53143fa0-5dec-4c4a-a31b-6ae946fc8bc7
# ╟─c57e8cfb-6b4b-4559-a2d7-1ccbeb7d4529
# ╟─33dda7f4-f8b6-43dd-9e81-668a027354e4
# ╠═736f3c8e-483c-4a4c-bb02-a86653e44c2a
# ╠═3d231e7e-b0ea-4410-a723-10ec5426f2e6
# ╠═f47babb9-89e3-4c38-aef3-889f623d1c35
# ╟─61fbcf78-5568-423e-aac4-8baadfe02faa
# ╟─e25fd282-be96-45d3-8e9a-9c1085991493
# ╠═14da8d8f-2a0b-455c-8841-d23095f80c39
# ╠═cd02c051-bc16-4e14-8f88-45469419f373
# ╟─8b9f3e2c-d1d5-40e2-80a4-be2dd4cc125d
# ╠═f9339977-3906-4fbf-a5f1-82edcfd1ac1a
# ╠═3122d01e-2565-43ed-953b-4b2f6a7deb9f
# ╠═7b372a6a-b5a7-4719-801e-d84f6b7330c4
# ╠═03de787a-42c7-43b7-a5b0-a17feeeadb6f
# ╠═4a94e11b-e786-4895-a944-8ad18f46c9eb
# ╠═a0430e98-beff-4ab5-a7ed-45a9d4039cd0
# ╠═60623106-89d9-49a7-93dd-609f946ee41e
# ╟─b88ee70c-046c-4d8f-bef2-7335d4c08440
# ╠═0409365b-5bef-4e5d-aea5-8334cd1a639a
