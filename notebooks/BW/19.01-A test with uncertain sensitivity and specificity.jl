### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 3d5a4286-a8ec-4792-a05b-184d15c78494
using Pkg

# ╔═╡ d215bed3-b92b-4b39-8629-ab8fb3f4061e
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 6dda7acd-03ba-470d-8fd4-f7b81189ad5a
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ befc8297-8aca-4624-b3d4-e113d3b34a24
md" ## Chapter 19.2 - Building up to a hierarchical model, coronavirus testing: a test with uncertain sensitivity and specificity."

# ╔═╡ 1778e05e-e734-4e81-a001-63762ceacb0c
md" ##### Set page layout for notebook."

# ╔═╡ e63a05ca-db27-4385-a6c9-885b88e42f5e
notebook_layout()

# ╔═╡ 42b5bff3-13e2-4623-83fe-ad2aa3f6266b
md"""
Sections 19.1 and 19.2 of the book (`coronavirus/coronavirus.R`): in April 2020, 50 of 3330 residents of Santa Clara County tested positive for SARS-CoV-2 antibodies. With uncertain specificity and sensitivity of the test, what do the data say about the prevalence?

The Stan program of the CmdStan notebook is translated to DynamicHMC.jl; the Stan program itself runs in the comparison section at the end of the notebook.
"""

# ╔═╡ 6a980123-c6ca-46fd-bfaf-efddc7179a12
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

# ╔═╡ f55f4c48-e059-40ff-bd16-14164b144144
# posterior densities when the prior (top row) or the likelihood (bottom row) is power scaled by α
function powerscale_dens(post, vars; alphas = (0.5, 1.0, 2.0), xlims = nothing)
	f = Figure(; size = (1000, 480))
	for (r, (comp, lr)) in enumerate([("Prior power-scaling", post.lprior), ("Likelihood power-scaling", post.log_lik)])
		Label(f[r, 0], comp; rotation = π / 2, tellheight = false)
		for (c, v) in enumerate(vars)
			ax = Axis(f[r, c]; title = r == 1 ? v : "")
			hideydecorations!(ax)
			for (α, color) in zip(alphas, (:blue, :black, :red))
				w, k = importance_weights((α - 1) .* lr)
				d = kde(post[:, v]; weights = Weights(w))
				lines!(ax, d.x, d.density; color, label = "α = $α" * (α == 1 ? "" : ", k = $(round(k; digits = 2))"))
			end
			xlims === nothing || xlims!(ax, xlims[c]...)
			r == 1 && c == 1 && axislegend(ax; position = :rt, labelsize = 10)
		end
	end
	f
end;

# ╔═╡ c7b24541-e59f-4341-9015-4b685889c5c3
md"
### A classical estimate

With a raw positive rate of 1.5%, specificity 99.5% and sensitivity 80%, the estimate of the prevalence is ``(p + \gamma - 1)/(\delta + \gamma - 1)``, and its standard error from the binomial standard error of ``p`` alone:
"

# ╔═╡ 984f65d3-233e-4e5b-b648-903b08da46b1
let p = 50 / 3330, γ = 0.995, δ = 0.80
	(estimate = (p + γ - 1) / (δ + γ - 1), se = sqrt(p * (1 - p) / 3330) / (δ + γ - 1))
end

# ╔═╡ d2c94504-9293-4be3-88e1-0bb72d444dab
md"
This ignores the uncertainty in the specificity and sensitivity, which matters a lot here: with a specificity of 98.5%, false positives alone could explain all positive tests.

### The model

``y \sim \text{binomial}(n, p)``, ``p = (1 - \gamma)(1 - \pi) + \delta \pi``, with ``y_\gamma`` negative results in ``n_\gamma`` tests of known negatives and ``y_\delta`` positive results in ``n_\delta`` tests of known positives, and uniform priors on ``\pi``, ``\gamma`` and ``\delta``. The program of the book's repository saves `log_lik`, the log likelihood of the new data, and `lprior`, the binomial likelihood of the calibration data that serves as the prior for ``\gamma`` and ``\delta``.
"

# ╔═╡ 32bfcff3-2c18-4698-bef1-9f612b1d4996
md"""###### The Stan model of the CmdStan notebook (`stan_santa_clara`):
```stan
data {
  int<lower = 0> y_sample, n_sample, y_spec, n_spec, y_sens, n_sens;
}
parameters {
  real<lower=0, upper = 1> p, spec, sens;
}
transformed parameters {
  real p_sample = p * sens + (1 - p) * (1 - spec);
}
model {
  y_sample ~ binomial(n_sample, p_sample);
  y_spec ~ binomial(n_spec, spec);
  y_sens ~ binomial(n_sens, sens);
}
generated quantities {
  real log_lik = binomial_lpmf(y_sample | n_sample, p_sample);
  real lprior = binomial_lpmf(y_spec | n_spec, spec) +
       	        binomial_lpmf(y_sens | n_sens, sens);   
}
```
###### The DynamicHMC translation: `<lower=0, upper=1>` becomes `as𝕀`, and the uniform priors are implicit (a flat density on (0, 1)), as in Stan. The log density is the sum of `sc_log_lik` and `sc_lprior`, Stan's `log_lik` and `lprior`; `add_gq!` adds the transformed parameter `p_sample` and these two generated quantities to the draws. `check_args = false` lets a probability that rounds to 0 or 1 during warmup give a log density of `-Inf` instead of an error.
"""

# ╔═╡ 34ee2686-07a9-485a-923e-0be2ef4cbbe4
begin
	struct SantaClara
		y_sample::Int
		n_sample::Int
		y_spec::Int
		n_spec::Int
		y_sens::Int
		n_sens::Int
	end
	SantaClara(d::NamedTuple) = SantaClara(d.y_sample, d.n_sample, d.y_spec, d.n_spec, d.y_sens, d.n_sens)
	sc_p_sample(θ) = θ.p * θ.sens + (1 - θ.p) * (1 - θ.spec)
	# Stan's log_lik: the likelihood of the new data
	sc_log_lik(m::SantaClara, θ) = logpdf(Binomial(m.n_sample, sc_p_sample(θ); check_args = false), m.y_sample)
	# Stan's lprior: the likelihood of the calibration data, the prior of spec and sens
	sc_lprior(m::SantaClara, θ) = logpdf(Binomial(m.n_spec, θ.spec; check_args = false), m.y_spec) +
		logpdf(Binomial(m.n_sens, θ.sens; check_args = false), m.y_sens)
	(m::SantaClara)(θ) = sc_log_lik(m, θ) + sc_lprior(m, θ)
	t_sc = as((p = as𝕀, spec = as𝕀, sens = as𝕀))

	# the transformed parameter and generated quantities, from the draws
	function add_gq!(post, m::SantaClara)
		θs = [(p = r.p, spec = r.spec, sens = r.sens) for r in eachrow(post)]
		post.p_sample = sc_p_sample.(θs)
		post.log_lik = [sc_log_lik(m, θ) for θ in θs]
		post.lprior = [sc_lprior(m, θ) for θ in θs]
		post
	end
end;

# ╔═╡ bcf43a0e-ff48-4b2a-a4a6-e6ba46308e19
md"
As in the CmdStan notebook 10,000 draws per chain; DynamicHMC's default warmup (about 1,000 iterations) instead of Stan's 10,000 warmup iterations.
"

# ╔═╡ af067fa0-6edb-4dc3-8803-d91cdb178fbc
begin
	data_apr11 = (y_sample = 50, n_sample = 3330, y_spec = 369 + 30, n_spec = 371 + 30, y_sens = 25 + 78, n_sens = 37 + 85)
	m_apr11 = SantaClara(data_apr11)
	r_1 = dhmc_sample(m_apr11, t_sc; ndraws = 10_000, rng = Xoshiro(1234))
	fit_1 = add_gq!(posterior_df(r_1), m_apr11)
	DataFrame([(parameter = v, mean = mean(fit_1[:, v]), sd = std(fit_1[:, v]), q05 = quantile(fit_1[:, v], 0.05), q95 = quantile(fit_1[:, v], 0.95))
		for v in ["p", "spec", "sens", "p_sample"]])
end

# ╔═╡ 237f4ae3-75ec-4f93-9939-055da530c2d5
tree_summary(r_1)

# ╔═╡ efa3f584-76f6-4c43-acd3-0f317db9bec5
md" #### Figure 19.1: posterior draws of prevalence and specificity, and of prevalence, data of 11 April 2020."

# ╔═╡ 14cd1888-c488-4e91-b03f-80c7803f4059
let s = 1:40:nrow(fit_1)
	f = Figure(; size = (1000, 400))
	ax1 = Axis(f[1, 1]; xlabel = "Specificity, γ", ylabel = "Prevalence, π")
	scatter!(ax1, fit_1.spec[s], fit_1.p[s]; color = :black, markersize = 3)
	xlims!(ax1, nothing, 1); ylims!(ax1, 0, nothing)
	ax2 = Axis(f[1, 2]; xlabel = "Prevalence, π")
	hideydecorations!(ax2)
	hist!(ax2, fit_1.p; bins = range(0, 0.03; length = 30), color = :grey)
	f
end

# ╔═╡ 4125e6c5-69b5-4eba-8bca-3d79c4b7b3e7
md"
The uncertainty in the prevalence is largely driven by the uncertainty in the specificity. The posterior has a hard bound at 0, so the shortest posterior interval is a better summary than a central interval. The book: (0, 1.8%).
"

# ╔═╡ 61c0328c-5d2f-4904-bb16-067e461bf69e
(spin_p = spin(fit_1.p; lower = 0, upper = 1), central_95 = (quantile(fit_1.p, 0.025), quantile(fit_1.p, 0.975)))

# ╔═╡ 13699685-8272-4d31-9ed5-c6d6dbdfdf70
md" #### Figure 19.2: power-scaling prior and likelihood sensitivity, ``\alpha = 0.5`` (blue), 1 (black), 2 (red)."

# ╔═╡ 4b4b45ba-7c8f-4362-89d6-bfc791d88786
powerscale_dens(fit_1, ["p", "sens", "spec"]; xlims = [(0, 0.03), (0.65, 0.95), (0.98, 1.0)])

# ╔═╡ bcd9c6d9-e65e-403d-8c32-18573b91f0fb
md"
The likelihood of the new data is weakly informative and the prior (the calibration data) strongly informative about sensitivity and specificity; both are informative about the prevalence. That makes sense, as the calibration data are separate data about the test.

### The data of 27 April 2020

The revised report pooled more calibration studies: 3308 negatives of 3324 known negatives and 130 positives of 157 known positives.
"

# ╔═╡ 1ede2a38-a824-49d6-aa49-150abc9ff8ec
begin
	data_apr27 = (y_sample = 50, n_sample = 3330, y_spec = 3308, n_spec = 3324, y_sens = 130, n_sens = 157)
	m_apr27 = SantaClara(data_apr27)
	r_2 = dhmc_sample(m_apr27, t_sc; ndraws = 10_000, rng = Xoshiro(1234))
	fit_2 = add_gq!(posterior_df(r_2), m_apr27)
	(table = DataFrame([(parameter = v, mean = mean(fit_2[:, v]), sd = std(fit_2[:, v])) for v in ["p", "spec", "sens"]]),
	 spin_p = spin(fit_2.p; lower = 0, upper = 1))
end

# ╔═╡ ca2b5793-90b6-4c68-ac3b-904875f2a84d
powerscale_dens(fit_2, ["p", "sens", "spec"]; xlims = [(0, 0.03), (0.7, 0.92), (0.99, 1.0)])

# ╔═╡ e0375430-246c-4030-93f8-836d20a5e80d
md"
With the pooled calibration data the specificity is much better determined, and the interval for the prevalence excludes 0. But pooling assumes that all calibration studies have the same specificity and sensitivity, which is the subject of the next notebook.
"

# ╔═╡ 68b0419f-be8f-4f1f-85f4-3e624b296d7d
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl for both data sets with the settings of the CmdStan notebook (10,000 warmup iterations and 10,000 draws per chain), and both posteriors side by side. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 598ad9f0-049e-4441-a41b-4d9e4ead2347
stan_santa_clara = "
data {
  int<lower = 0> y_sample, n_sample, y_spec, n_spec, y_sens, n_sens;
}
parameters {
  real<lower=0, upper = 1> p, spec, sens;
}
transformed parameters {
  real p_sample = p * sens + (1 - p) * (1 - spec);
}
model {
  y_sample ~ binomial(n_sample, p_sample);
  y_spec ~ binomial(n_spec, spec);
  y_sens ~ binomial(n_sens, sens);
}
generated quantities {
  real log_lik = binomial_lpmf(y_sample | n_sample, p_sample);
  real lprior = binomial_lpmf(y_spec | n_spec, spec) +
       	        binomial_lpmf(y_sens | n_sens, sens);   
}
";

# ╔═╡ a9f8d79a-29b5-4fda-84d7-96284566e47e
# Set to true to fit the Stan model and compare it with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 5a488cdd-db90-4c26-96d8-2953e4e08e76
if compare_stan
	using CmdStan
end

# ╔═╡ 1c126e54-1cb6-485b-a48f-6848425c0070
if compare_stan
	begin
		res_apr11 = compare_with_stan("santa_clara_apr11", stan_santa_clara, data_apr11, fit_1;
			method = Sample(; num_samples = 10_000, num_warmup = 10_000), seed = 1234)
		res_apr27 = compare_with_stan("santa_clara_apr27", stan_santa_clara, data_apr27, fit_2;
			method = Sample(; num_samples = 10_000, num_warmup = 10_000), seed = 1234)
		stan_comparison = vcat(res_apr11.comparison, res_apr27.comparison; cols = :union)
	end
end

# ╔═╡ d8335e5e-fe84-4df5-96f7-5aef33bf09aa
if compare_stan
	(spin_p_stan_apr11 = spin(posterior_df(res_apr11.fit).p; lower = 0, upper = 1),
	 spin_p_stan_apr27 = spin(posterior_df(res_apr27.fit).p; lower = 0, upper = 1))
end

# ╔═╡ 5f7660f2-ef1e-46f4-bf02-74c52fd72142
md"
The elapsed times of both runs, in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another; the first run of a model includes Julia's compilation of its code), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"

# ╔═╡ 10a20fe3-109f-49db-a952-1d4c96380498
if compare_stan
	stan_timing = DataFrame([res_apr11.timing, res_apr27.timing])
end

# ╔═╡ Cell order:
# ╠═3d5a4286-a8ec-4792-a05b-184d15c78494
# ╠═d215bed3-b92b-4b39-8629-ab8fb3f4061e
# ╠═6dda7acd-03ba-470d-8fd4-f7b81189ad5a
# ╟─befc8297-8aca-4624-b3d4-e113d3b34a24
# ╟─1778e05e-e734-4e81-a001-63762ceacb0c
# ╠═e63a05ca-db27-4385-a6c9-885b88e42f5e
# ╟─42b5bff3-13e2-4623-83fe-ad2aa3f6266b
# ╠═6a980123-c6ca-46fd-bfaf-efddc7179a12
# ╠═f55f4c48-e059-40ff-bd16-14164b144144
# ╟─c7b24541-e59f-4341-9015-4b685889c5c3
# ╠═984f65d3-233e-4e5b-b648-903b08da46b1
# ╟─d2c94504-9293-4be3-88e1-0bb72d444dab
# ╟─32bfcff3-2c18-4698-bef1-9f612b1d4996
# ╠═34ee2686-07a9-485a-923e-0be2ef4cbbe4
# ╟─bcf43a0e-ff48-4b2a-a4a6-e6ba46308e19
# ╠═af067fa0-6edb-4dc3-8803-d91cdb178fbc
# ╠═237f4ae3-75ec-4f93-9939-055da530c2d5
# ╟─efa3f584-76f6-4c43-acd3-0f317db9bec5
# ╠═14cd1888-c488-4e91-b03f-80c7803f4059
# ╟─4125e6c5-69b5-4eba-8bca-3d79c4b7b3e7
# ╠═61c0328c-5d2f-4904-bb16-067e461bf69e
# ╟─13699685-8272-4d31-9ed5-c6d6dbdfdf70
# ╠═4b4b45ba-7c8f-4362-89d6-bfc791d88786
# ╟─bcd9c6d9-e65e-403d-8c32-18573b91f0fb
# ╠═1ede2a38-a824-49d6-aa49-150abc9ff8ec
# ╠═ca2b5793-90b6-4c68-ac3b-904875f2a84d
# ╟─e0375430-246c-4030-93f8-836d20a5e80d
# ╟─68b0419f-be8f-4f1f-85f4-3e624b296d7d
# ╠═598ad9f0-049e-4441-a41b-4d9e4ead2347
# ╠═a9f8d79a-29b5-4fda-84d7-96284566e47e
# ╠═5a488cdd-db90-4c26-96d8-2953e4e08e76
# ╠═1c126e54-1cb6-485b-a48f-6848425c0070
# ╠═d8335e5e-fe84-4df5-96f7-5aef33bf09aa
# ╟─5f7660f2-ef1e-46f4-bf02-74c52fd72142
# ╠═10a20fe3-109f-49db-a952-1d4c96380498
