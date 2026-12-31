### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 7423a459-2184-467d-b166-448ac6cbdbf5
using Pkg

# ╔═╡ 7f1d64a9-b835-4fa8-a53a-b39a3f5e34b6
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ b87d627b-229e-4882-9b99-edcf88cc7af5
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ b96179fe-eca3-451d-92e5-84b91cb48669
md" ## Chapter 12.2 - Diagnosing and fixing problems with fitting: discovering computational challenges by experimenting."

# ╔═╡ 694cc7d1-1f4e-45a3-98c4-2879d5d6905e
md" ##### Set page layout for notebook."

# ╔═╡ b818ccca-a0a5-4b24-85fb-d5ff77edbc5f
notebook_layout()

# ╔═╡ 0a63b918-9cd3-48e9-9617-a9a284086737
md"""
Section 12.2 of the book, following `misc/chapter_12/section_12_02` (`inits_for_optimization.R`, `logit_0.stan`): the dependence of maximum likelihood estimates of a logistic regression with only an intercept on the starting value, for iteratively weighted least squares (R's `glm`) and for an L-BFGS optimizer (Figures 12.2 and 12.3).

The CmdStan notebook uses Stan's optimizer (`Optimize()`, L-BFGS). Here the same log density, written for DynamicHMC.jl, is maximized with `dhmc_quap` (Optim.jl's L-BFGS) from every starting value; Stan's optimizer is run on the same grid in the comparison section at the end.
"""

# ╔═╡ a6dc12d3-b252-484c-afc8-13728fa31192
md"
Ten ones and five zeros; the maximum likelihood estimate is ``\text{logit}(10/15) = 0.693``.
"

# ╔═╡ 8f3d4111-1713-457c-8c4e-fc5d33abd07b
begin
	y_ones = vcat(ones(Int, 10), zeros(Int, 5))
	clean_estimate = log(10 / 5)
end

# ╔═╡ b1021df2-d4f3-4069-b47c-15884e0ed8cc
md"
R's `glm` fits by iteratively weighted least squares (Fisher scoring). For an intercept-only logistic regression each step is the weighted mean of the working response ``z = \eta + (y - \mu)/(\mu(1 - \mu))`` with weights ``\mu(1 - \mu)``, and `glm.fit` stops when the relative change of the deviance is below ``10^{-8}`` or after 25 iterations. This is a Julia version of that loop (without `glm.fit`'s step halving, which only applies when the deviance becomes infinite):
"

# ╔═╡ 5d5c83f4-abc0-41fe-b993-8f843038bee1
function irls(y, start; maxit = 25, epsilon = 1e-8)
	a = start
	dev(a) = -2 * sum(@. y * log(logistic(a)) + (1 - y) * log(1 - logistic(a)))
	devold = dev(a)
	for _ in 1:maxit
		mu = logistic(a)
		w = mu * (1 - mu)
		w == 0 && break
		z = a .+ (y .- mu) ./ w
		a = mean(z)                      # all weights are equal with only an intercept
		d = dev(a)
		(isfinite(d) && abs(d - devold) / (abs(d) + 0.1) < epsilon) && break
		devold = d
	end
	a
end;

# ╔═╡ cca6dda1-7dc0-4716-a8d4-a4a486f1970c
(start_0 = irls(y_ones, 0.0), start_2 = irls(y_ones, 2.0), start_minus_2 = irls(y_ones, -2.0), start_5 = irls(y_ones, 5.0))

# ╔═╡ 057b464a-1a19-4544-83fc-80ee7dd6db36
md"
The book reports 71.9 from `glm` for start ``-2`` and ``1.5 \times 10^{15}`` for start 5: a bad starting value sends the iterations far away, where the weights are almost zero and the steps huge. Our loop shows the same breakdown; the exact values depend on the details of the implementation.
"

# ╔═╡ 8e10c496-1ddf-44f2-a9af-e4fb731bd241
md"""###### The Stan program of the CmdStan notebook (`logit_0.stan`):
```stan
data {
  int<lower=0> N;
  array[N] int<lower=0, upper=1> y;
}
parameters {
  real a;
}
model {
  y ~ bernoulli_logit(a);
}
```
###### The DynamicHMC translation: a flat prior on `a` (as in the Stan program) and the Bernoulli likelihood on the logit scale. With 10 ones and 5 zeros the posterior is proper, so it can also be sampled."""

# ╔═╡ b2326d3f-dc57-4870-899c-9f316154a688
begin
	struct Logit0
		y::Vector{Int}
	end
	(m::Logit0)(θ) = sum(logpdf.(BernoulliLogit(θ.a), m.y))
	m_logit_0 = Logit0(y_ones)
	t_logit_0 = as((a = asℝ,))
end;

# ╔═╡ 32124176-c05a-4032-87c7-f66034a25ebc
begin
	start_grid = collect(-10:0.1:10)
	est_glm = irls.(Ref(y_ones), start_grid)
	est_optim = [dhmc_quap(m_logit_0, t_logit_0; init = (a = s,)).mode[1] for s in start_grid]
	(glm_range = extrema(est_glm), optim_range = extrema(est_optim))
end

# ╔═╡ fbc3a532-942c-4aae-8f77-a4f1eab18713
md" #### Figures 12.2 and 12.3: the estimates as a function of the starting point, and a close-up."

# ╔═╡ 24051d28-0600-4082-8324-eff326702271
let
	f = Figure(; size = (1000, 700))
	ax1 = Axis(f[1, 1]; title = "Iteratively weighted least squares", xlabel = "Initial value", ylabel = "Parameter estimate", yscale = log10)
	ok = est_glm .> 0
	lines!(ax1, start_grid[ok], est_glm[ok])
	ax2 = Axis(f[1, 2]; title = "L-BFGS (Optim.jl, dhmc_quap)", xlabel = "Initial value", ylabel = "Parameter estimate")
	lines!(ax2, start_grid, est_optim); ylims!(ax2, clean_estimate - 0.004, clean_estimate + 0.004)
	ax3 = Axis(f[2, 1]; title = "IWLS, close-up", xlabel = "Initial value", ylabel = "Parameter estimate")
	sel = -1.5 .<= start_grid .<= 2.2
	lines!(ax3, start_grid[sel], est_glm[sel]); ylims!(ax3, clean_estimate - 0.004, clean_estimate + 0.004)
	ax4 = Axis(f[2, 2]; title = "L-BFGS, close-up", xlabel = "Initial value", ylabel = "Parameter estimate")
	lines!(ax4, start_grid[sel], est_optim[sel]); ylims!(ax4, clean_estimate - 0.004, clean_estimate + 0.004)
	f
end

# ╔═╡ 8645890c-2261-4eb2-bd1e-1f2838bb01bb
md"
Started close enough to the mode, IWLS converges fast and precisely; from far away it breaks down. L-BFGS gets the answer from every starting point in the grid. Optim.jl's default tolerance (gradient below ``10^{-8}``) is much tighter than Stan's, so its curve is flat at 0.693 even in the close-up, while Stan's optimizer (in the comparison section below, and the book's Figure 12.3) stops anywhere within about 0.002 of the mode: a precise point estimate is not usually needed in Bayesian inference.
"

# ╔═╡ 7410434d-5d42-45d2-a964-250983e8b858
md"
###### Not in the CmdStan notebook: the posterior of `a` with the flat prior, sampled with DynamicHMC (4 chains of 1000 draws). Its mean is a little above the mode, as the posterior of a logit is skewed with 10 ones and 5 zeros.
"

# ╔═╡ 3eed26db-8004-4ba3-86a4-8a35f7afad09
begin
	r_logit_0 = dhmc_sample(m_logit_0, t_logit_0; rng = Xoshiro(1))
	post_logit_0 = posterior_df(r_logit_0)
	dhmc_summary(r_logit_0)
end

# ╔═╡ 621524e5-7338-46e2-bdcc-829331c4e731
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl: first its optimizer on the same grid of starting values (as in the CmdStan notebook), then its sampler, compared with the DynamicHMC posterior (`z`: difference of the means in Stan posterior sds). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 38d9f6da-4ccf-4e38-a61a-ca3ac28be9d9
stan_logit_0 = "
data {
  int<lower=0> N;
  array[N] int<lower=0, upper=1> y;
}
parameters {
  real a;
}
model {
  y ~ bernoulli_logit(a);
}
";

# ╔═╡ cc0ebc1a-ebb6-4876-89f3-be564f0ba83e
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ f02742e5-32d2-4107-8e73-b83966f3c606
if compare_stan
	using CmdStan
end

# ╔═╡ ccd11360-866b-4e2e-a816-a70a88162aa9
if compare_stan
	res_logit_0 = compare_with_stan("logit_0", stan_logit_0, (N = 15, y = y_ones), post_logit_0; seed = 1)
	res_logit_0.comparison
end

# ╔═╡ 81e21637-47bf-484c-aa52-e4332649d342
if compare_stan
	est_stan = map(start_grid) do s
		DataFrame(stan(res_logit_0.model, Optimize(); data = (N = 15, y = y_ones), init = (a = s,))).a[1]
	end
	(optim_range = extrema(est_optim), stan_range = extrema(est_stan))
end

# ╔═╡ cc26b41a-1cf2-4fbd-a0fd-921d9b2defe0
if compare_stan
	let
		f = Figure(; size = (1000, 350))
		for (j, (title, sel)) in enumerate([("All starting values", trues(length(start_grid))), ("Close-up", -1.5 .<= start_grid .<= 2.2)])
			ax = Axis(f[1, j]; title, xlabel = "Initial value", ylabel = "Parameter estimate")
			lines!(ax, start_grid[sel], est_stan[sel]; label = "Stan's optimizer")
			lines!(ax, start_grid[sel], est_optim[sel]; label = "Optim.jl (dhmc_quap)")
			ylims!(ax, clean_estimate - 0.004, clean_estimate + 0.004)
			j == 1 && axislegend(ax; position = :rb)
		end
		f
	end
end

# ╔═╡ 6048c34f-9521-4565-8d0f-5587c0af17f6
if compare_stan
	stan_comparison = vcat(res_logit_0.comparison; cols = :union)
end

# ╔═╡ 267f64cd-3582-44f4-bde9-5999dc5a8f94
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program."

# ╔═╡ 8a451154-a831-42e9-8307-7bbb5c005da6
if compare_stan
	stan_timing = DataFrame([res_logit_0.timing])
end

# ╔═╡ Cell order:
# ╠═7423a459-2184-467d-b166-448ac6cbdbf5
# ╠═7f1d64a9-b835-4fa8-a53a-b39a3f5e34b6
# ╠═b87d627b-229e-4882-9b99-edcf88cc7af5
# ╟─b96179fe-eca3-451d-92e5-84b91cb48669
# ╟─694cc7d1-1f4e-45a3-98c4-2879d5d6905e
# ╠═b818ccca-a0a5-4b24-85fb-d5ff77edbc5f
# ╟─0a63b918-9cd3-48e9-9617-a9a284086737
# ╟─a6dc12d3-b252-484c-afc8-13728fa31192
# ╠═8f3d4111-1713-457c-8c4e-fc5d33abd07b
# ╟─b1021df2-d4f3-4069-b47c-15884e0ed8cc
# ╠═5d5c83f4-abc0-41fe-b993-8f843038bee1
# ╠═cca6dda1-7dc0-4716-a8d4-a4a486f1970c
# ╟─057b464a-1a19-4544-83fc-80ee7dd6db36
# ╟─8e10c496-1ddf-44f2-a9af-e4fb731bd241
# ╠═b2326d3f-dc57-4870-899c-9f316154a688
# ╠═32124176-c05a-4032-87c7-f66034a25ebc
# ╟─fbc3a532-942c-4aae-8f77-a4f1eab18713
# ╠═24051d28-0600-4082-8324-eff326702271
# ╟─8645890c-2261-4eb2-bd1e-1f2838bb01bb
# ╟─7410434d-5d42-45d2-a964-250983e8b858
# ╠═3eed26db-8004-4ba3-86a4-8a35f7afad09
# ╟─621524e5-7338-46e2-bdcc-829331c4e731
# ╠═38d9f6da-4ccf-4e38-a61a-ca3ac28be9d9
# ╠═cc0ebc1a-ebb6-4876-89f3-be564f0ba83e
# ╠═f02742e5-32d2-4107-8e73-b83966f3c606
# ╠═ccd11360-866b-4e2e-a816-a70a88162aa9
# ╠═81e21637-47bf-484c-aa52-e4332649d342
# ╠═cc26b41a-1cf2-4fbd-a0fd-921d9b2defe0
# ╠═6048c34f-9521-4565-8d0f-5587c0af17f6
# ╟─267f64cd-3582-44f4-bde9-5999dc5a8f94
# ╠═8a451154-a831-42e9-8307-7bbb5c005da6
