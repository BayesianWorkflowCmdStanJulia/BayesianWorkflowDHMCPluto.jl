### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 5c9e6e3a-af64-4a6a-b02d-85775f9d8bf7
using Pkg

# ╔═╡ 3b6b7b5f-ac16-43ec-8878-08752c85aeef
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 150f656b-8669-4efb-89c3-18003997c409
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ 30d82720-d607-48ef-98ad-9b8b47e4ad76
md" ## Chapter 7.3 - Prediction, generalization, and causal inference: from inference to decision."

# ╔═╡ 7f1569f5-6ea4-47f7-a8c7-ccb8b55b5c99
md" ##### Set page layout for notebook."

# ╔═╡ 47f1e139-3841-41c4-b10a-3bb8e7eab91a
notebook_layout()

# ╔═╡ 2a6ff225-8b6b-4a5e-8fb5-288a282dee80
md"""
Section 7.3 of the book: posterior probabilities of the sign of an effect under flat and informative priors, an expected-value decision rule, and the ORBITA heart-stent study analyzed with a flat prior and with the default prior from the Cochrane database (Figure 5.4). None of this is in the book's code; it is written here from the text. The Stan model of the CmdStan notebook is translated to DynamicHMC.jl; the Stan program itself runs at the end of the notebook, for comparison.
"""

# ╔═╡ 30355ea2-4add-40c8-a1a0-2f1189e58e60
md" ### An estimate one standard error from zero."

# ╔═╡ 4c8dba6a-3468-4061-a83e-ebf227cd7822
md"
``\hat{\theta} = 0.1`` with standard error ``s = 0.1``. With a flat prior the posterior is normal(0.1, 0.1); with the prior ``\theta \sim \text{normal}(0, \sigma_0)`` it is normal with precision-weighted mean and variance. The book gives ``\Pr(\theta > 0)`` = 0.84 with the flat prior and ``\Phi(1/\sqrt{2})`` = 0.76 with ``\sigma_0 = 0.1``: odds of a positive effect of 5:1 and 3:1.
"

# ╔═╡ 5664eaa1-9b12-4861-b547-5a79d4f8319e
function normal_posterior(θ_hat, s, σ0)
	isinf(σ0) && return Normal(θ_hat, s)
	prec = 1 / s^2 + 1 / σ0^2
	Normal((θ_hat / s^2) / prec, sqrt(1 / prec))
end;

# ╔═╡ 3eb089f8-7747-4394-a1b0-392af312673c
DataFrame(map([Inf, 0.2, 0.1, 0.05]) do σ0
	post = normal_posterior(0.1, 0.1, σ0)
	p = 1 - cdf(post, 0)
	(prior_sd = σ0, posterior_mean = mean(post), posterior_sd = std(post), pr_positive = p, odds = p / (1 - p))
end)

# ╔═╡ e4175519-2f2a-41b7-9062-9f0dcba2b205
md" ### Incorporating inferential uncertainty into decisions."

# ╔═╡ 63406ed2-14cf-4f3c-aa74-ce5b47c273f5
md"
In an A/B test, ``\theta`` is the gain in dollars per potential customer from switching to B; the switch would reach ``b`` customers and cost ``c``. Switching is worthwhile if the expected net gain ``b \, E(\theta | y) - c`` is positive. With an estimate of 0.05 ± 0.05 dollars, ``b`` = 100 000 customers and a few priors for the effect size:
"

# ╔═╡ 3fc92b8e-a268-4c48-a752-94a398952a5f
let
	b, c = 100_000, 1_500
	DataFrame(map([Inf, 0.1, 0.05, 0.02]) do σ0
		post = normal_posterior(0.05, 0.05, σ0)
		(prior_sd = σ0, E_theta = mean(post), expected_net_gain = b * mean(post) - c,
		 decision = b * mean(post) - c > 0 ? "switch to B" : "keep A", pr_theta_positive = 1 - cdf(post, 0))
	end)
end

# ╔═╡ b58c37e1-8d74-4b7c-af70-60f26449fade
md"
The decision depends on the prior through ``E(\theta | y)``, not on whether the estimate is \"statistically significant\": none of these estimates is.
"

# ╔═╡ bef3c3f3-687d-4766-a0c3-3200307edd1c
md" ### Example: the ORBITA heart-stent study."

# ╔═╡ d690997c-aef3-4943-90c3-2c347da4011c
md"
An improved analysis of ORBITA gives an estimated increase in treadmill time of 21.3 seconds with standard error 12.6. With a flat prior, the book gives posterior probabilities 0.05, 0.71 and 0.24 that the effect is negative, between 0 and 30 seconds, and above 30 seconds:
"

# ╔═╡ afb20bba-01a0-4e4b-b98e-1374563c16de
begin
	θ_hat, s_orbita = 21.3, 12.6
	flat = Normal(θ_hat, s_orbita)
	(negative = cdf(flat, 0), small = cdf(flat, 30) - cdf(flat, 0), large = 1 - cdf(flat, 30))
end

# ╔═╡ fd22e32a-6624-43b4-84a2-720e75af5e6c
md"
With the default prior for the signal-to-noise ratio from the Cochrane phase 3 trials, ``\theta / s \sim 0.42 \, \text{normal}(0, 1.5) + 0.58 \, \text{normal}(0, 3.5)``, combined with the normal likelihood in Stan. The book gets 0.07, 0.80 and 0.13.
"

# ╔═╡ 96efe046-cd6a-47cd-8b76-30b82cf010bc
md"""###### The DynamicHMC translation: Stan's `log_mix(w1, lp1, lp2)` is `logaddexp(log(w1) + lp1, log(w2) + lp2)`. The transformed parameter `theta` and the indicators of the generated quantities are computed from the draws. As in the CmdStan notebook, 10 000 draws per chain.
```stan
data {
  real theta_hat;
  real<lower=0> s;
  vector<lower=0, upper=1>[2] w;
  vector<lower=0>[2] tau;
}
parameters {
  real snr;
}
transformed parameters {
  real theta = snr * s;
}
model {
  target += log_mix(w[1], normal_lpdf(snr | 0, tau[1]), normal_lpdf(snr | 0, tau[2]));
  theta_hat ~ normal(theta, s);
}
generated quantities {
  int negative = theta < 0;
  int small = theta >= 0 && theta <= 30;
  int large = theta > 30;
}
```
"""

# ╔═╡ e041a3ae-5dca-41f2-ad91-d96382aabf96
begin
	struct Orbita
		theta_hat::Float64
		s::Float64
		w::Vector{Float64}
		tau::Vector{Float64}
	end
	function (m::Orbita)(θ)
		(; snr) = θ
		logaddexp(log(m.w[1]) + logpdf(Normal(0, m.tau[1]), snr),
				log(m.w[2]) + logpdf(Normal(0, m.tau[2]), snr)) +
			logpdf(Normal(snr * m.s, m.s), m.theta_hat)
	end
	t_orbita = as((snr = asℝ,))
end;

# ╔═╡ cd26b8f8-40d2-4e26-93e4-89279a7bf7c5
begin
	orbita_data = (theta_hat = θ_hat, s = s_orbita, w = [0.42, 0.58], tau = [1.5, 3.5])
	m_orbita = Orbita(orbita_data...)
	r_orbita = dhmc_sample(m_orbita, t_orbita; rng = Xoshiro(1), ndraws = 10_000)
	post_orbita = posterior_df(r_orbita)
	# transformed parameter and generated quantities
	post_orbita.theta = post_orbita.snr .* s_orbita
	post_orbita.negative = Float64.(post_orbita.theta .< 0)
	post_orbita.small = Float64.(0 .<= post_orbita.theta .<= 30)
	post_orbita.large = Float64.(post_orbita.theta .> 30)
	(negative = mean(post_orbita.negative), small = mean(post_orbita.small), large = mean(post_orbita.large),
	 theta_mean = mean(post_orbita.theta), theta_sd = std(post_orbita.theta))
end

# ╔═╡ 6fb7f9d0-8011-46b0-8a98-802ea3ee7e8c
md"
A check by exact computation: with ``z = \hat{\theta}/s``, each mixture component gives a normal posterior for the SNR, ``\text{normal}(z \tau_i^2/(\tau_i^2 + 1), \sqrt{\tau_i^2/(\tau_i^2 + 1)})``, with weights proportional to ``w_i \, \text{normal}(z | 0, \sqrt{\tau_i^2 + 1})``.
"

# ╔═╡ bc332644-6007-496c-b51a-f17214b3b7c9
let
	z = θ_hat / s_orbita
	w, τ = [0.42, 0.58], [1.5, 3.5]
	q = w .* pdf.(Normal.(0, sqrt.(τ .^ 2 .+ 1)), z); q ./= sum(q)
	comps = Normal.(s_orbita .* z .* τ .^ 2 ./ (τ .^ 2 .+ 1), s_orbita .* sqrt.(τ .^ 2 ./ (τ .^ 2 .+ 1)))
	post = MixtureModel(comps, q)
	(posterior_weights = q, negative = cdf(post, 0), small = cdf(post, 30) - cdf(post, 0), large = 1 - cdf(post, 30))
end

# ╔═╡ ba81dade-d7e6-43eb-a40d-e7cc3bf136c9
let
	θ = range(-40, 80; length = 400)
	f = Figure(; size = (800, 350))
	ax = Axis(f[1, 1]; xlabel = "Average treatment effect on treadmill time (seconds)")
	hideydecorations!(ax)
	lines!(ax, θ, pdf.(flat, θ); color = :grey, label = "flat prior")
	density!(ax, post_orbita.theta; color = (:red, 0.3), strokecolor = :red, strokewidth = 1, label = "Cochrane default prior")
	vlines!(ax, [0, 30]; color = :black, linestyle = :dash)
	axislegend(ax)
	f
end

# ╔═╡ d7931b2e-b6fc-46fa-a7c0-c6e4f8b127c7
md"
Both analyses assign the highest probability to a small positive effect, a better summary than calling the study a null finding.
"

# ╔═╡ 8eef76f1-8c78-4956-bf91-7e3aa6eb53ee
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl, and both posteriors side by side (`snr`, `theta` and the three indicators). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 566df2ff-90f9-4365-96ee-5d578b57bcdd
stan_orbita = "
data {
  real theta_hat;
  real<lower=0> s;
  vector<lower=0, upper=1>[2] w;
  vector<lower=0>[2] tau;
}
parameters {
  real snr;
}
transformed parameters {
  real theta = snr * s;
}
model {
  target += log_mix(w[1], normal_lpdf(snr | 0, tau[1]), normal_lpdf(snr | 0, tau[2]));
  theta_hat ~ normal(theta, s);
}
generated quantities {
  int negative = theta < 0;
  int small = theta >= 0 && theta <= 30;
  int large = theta > 30;
}
";

# ╔═╡ db4ab3fe-177e-4146-b585-cf18aac3bd17
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 4f987331-fd6b-4a36-9203-f5108b1f8fa8
if compare_stan
	using CmdStan
end

# ╔═╡ 6f250d46-d168-45a1-a619-ce4312742e32
if compare_stan
	res_orbita = compare_with_stan("orbita", stan_orbita, orbita_data, post_orbita; seed = 1,
		method = Sample(; num_samples = 10_000))
	stan_comparison = vcat(res_orbita.comparison; cols = :union)
end

# ╔═╡ 66449524-aa21-4777-b78d-117c005c38b2
md"
###### Elapsed times in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, the number to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"

# ╔═╡ b3719a13-c114-41f2-b385-28e55afe9492
if compare_stan
	stan_timing = DataFrame([res_orbita.timing])
end

# ╔═╡ Cell order:
# ╠═5c9e6e3a-af64-4a6a-b02d-85775f9d8bf7
# ╠═3b6b7b5f-ac16-43ec-8878-08752c85aeef
# ╠═150f656b-8669-4efb-89c3-18003997c409
# ╟─30d82720-d607-48ef-98ad-9b8b47e4ad76
# ╟─7f1569f5-6ea4-47f7-a8c7-ccb8b55b5c99
# ╠═47f1e139-3841-41c4-b10a-3bb8e7eab91a
# ╟─2a6ff225-8b6b-4a5e-8fb5-288a282dee80
# ╟─30355ea2-4add-40c8-a1a0-2f1189e58e60
# ╟─4c8dba6a-3468-4061-a83e-ebf227cd7822
# ╠═5664eaa1-9b12-4861-b547-5a79d4f8319e
# ╠═3eb089f8-7747-4394-a1b0-392af312673c
# ╟─e4175519-2f2a-41b7-9062-9f0dcba2b205
# ╟─63406ed2-14cf-4f3c-aa74-ce5b47c273f5
# ╠═3fc92b8e-a268-4c48-a752-94a398952a5f
# ╟─b58c37e1-8d74-4b7c-af70-60f26449fade
# ╟─bef3c3f3-687d-4766-a0c3-3200307edd1c
# ╟─d690997c-aef3-4943-90c3-2c347da4011c
# ╠═afb20bba-01a0-4e4b-b98e-1374563c16de
# ╟─fd22e32a-6624-43b4-84a2-720e75af5e6c
# ╟─96efe046-cd6a-47cd-8b76-30b82cf010bc
# ╠═e041a3ae-5dca-41f2-ad91-d96382aabf96
# ╠═cd26b8f8-40d2-4e26-93e4-89279a7bf7c5
# ╟─6fb7f9d0-8011-46b0-8a98-802ea3ee7e8c
# ╠═bc332644-6007-496c-b51a-f17214b3b7c9
# ╠═ba81dade-d7e6-43eb-a40d-e7cc3bf136c9
# ╟─d7931b2e-b6fc-46fa-a7c0-c6e4f8b127c7
# ╟─8eef76f1-8c78-4956-bf91-7e3aa6eb53ee
# ╠═566df2ff-90f9-4365-96ee-5d578b57bcdd
# ╠═db4ab3fe-177e-4146-b585-cf18aac3bd17
# ╠═4f987331-fd6b-4a36-9203-f5108b1f8fa8
# ╠═6f250d46-d168-45a1-a619-ce4312742e32
# ╟─66449524-aa21-4777-b78d-117c005c38b2
# ╠═b3719a13-c114-41f2-b385-28e55afe9492
