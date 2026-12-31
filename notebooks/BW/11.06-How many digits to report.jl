### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 0f71f479-5530-43a0-a885-a63874fedced
using Pkg

# ╔═╡ 785e8cb7-f6a0-4d6d-84bb-25b6fe51007c
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 03ef1391-e627-4fb2-9b3e-1e6837410d34
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ 163ac307-da1f-49c3-9d12-05e937aefb57
md" ## Chapter 11.6 - Fitting statistical models: how many digits to report."

# ╔═╡ 05dabbcd-4aa0-4369-a6d9-97dee64d37bc
md" ##### Set page layout for notebook."

# ╔═╡ 6d3d61c8-8ca2-4966-bf41-f3ee1cfe7b44
notebook_layout()

# ╔═╡ 661cdbeb-e5ee-416a-8774-fe887db0e949
md"""
Sections 11.5 and 11.6 of the book: effective sample size and Monte Carlo standard error for the slope of the Kilpisjärvi summer temperature model of Section 5.1, the variation over repeated runs, how many digits to report, and Figure 11.3. The Stan model of the CmdStan notebook is translated to DynamicHMC.jl; the Stan program runs at the end of the notebook, to compare the posteriors.
"""

# ╔═╡ 32c7b398-da6a-4fd2-a9df-4fa302d48d1d
kilpis = CSV.read(bw_datadir("kilpisjarvi", "kilpisjarvi-summer-temp.csv"), DataFrame; delim = ';');

# ╔═╡ f2fc9337-0ea9-4bf8-8d1b-58b21f27127a
md"
The linear model of Section 5.1 (`digits/linear.stan` of the book), with the slope per century and the indicator of a positive slope as generated quantities. In the DynamicHMC translation the `transformed data` (the centered year) is computed when the model is constructed, the half-normal prior on ``\sigma`` is a normal density on the positive ``\sigma`` of `asℝ₊`, and the `generated quantities` are computed from the draws.
"

# ╔═╡ 2a89f01e-5fa3-4153-89a5-e3edd43c6270
md"""###### The Stan model of the CmdStan notebook (`stan_linear`):
```stan
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
  real pmualpha_c;
  real psalpha;
  real pmubeta;
  real psbeta;
  real pssigma;
}
transformed data {
  real xmean = mean(x);
  vector[N] x_c = x - xmean;
}
parameters {
  real alpha_c;
  real beta;
  real<lower=0> sigma;
}
model {
  alpha_c ~ normal(pmualpha_c, psalpha);
  beta ~ normal(pmubeta, psbeta);
  sigma ~ normal(0, pssigma);
  y ~ normal(alpha_c + beta*x_c, sigma);
}
generated quantities {
  real beta100 = beta * 100;
  int betapos = beta > 0;
}
```"""

# ╔═╡ 9346e1e4-06fa-4ca2-a6c0-2fc48abecf7f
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
	# the generated quantities, added to the draws
	function linear_gq!(post)
		post.beta100 = post.beta .* 100
		post.betapos = Int.(post.beta .> 0)
		post
	end
end;

# ╔═╡ 512a723c-d159-4500-8212-d44f0e86575f
begin
	kilpis_data = (N = nrow(kilpis), x = Float64.(kilpis.year), y = Float64.(kilpis[:, "temp.summer"]),
		pmualpha_c = 10.0, psalpha = 10.0, pmubeta = 0.0, psbeta = 0.1 / 3, pssigma = 1.0)
	m_linear = KilpisLinear(kilpis_data)
	r_linear = dhmc_sample(m_linear, t_linear; rng = Xoshiro(1))
	post_linear = linear_gq!(posterior_df(r_linear))
	# iterations × chains, as `draws_matrix`
	b100 = reshape(post_linear.beta100, :, length(r_linear.chains))
	s = draws_summary(b100)
	(mean = s.mean, q5 = s.q_lo, q95 = s.q_hi, rhat = s.rhat, ess_bulk = s.ess_bulk, ess_tail = s.ess_tail)
end

# ╔═╡ 5510992e-3959-493a-ae7d-a7fb2cdd5b52
md"
The book reports mean 1.97 and 90% interval (0.673, 3.24). Considering the width of the interval, 2.0 and (0.7, 3.2) are enough, or coarser: 1 to 3 degrees per century (book: 81% probability) or 0 to 4 (book: 99%):
"

# ╔═╡ 00efdd40-33bb-485c-ab89-1470a43a9783
let
	v = vec(b100)
	(pr_1_to_3 = mean(1 .< v .< 3), pr_0_to_4 = mean(0 .< v .< 4))
end

# ╔═╡ 0e3af1fb-f5a8-4d07-9948-e21eaa694ed5
md" ### How many digits to report based on Monte Carlo standard error."

# ╔═╡ ad9bf76c-1ceb-4771-b70c-2a511f15f7ce
md" Ten repetitions with different seeds:"

# ╔═╡ 32abb0af-d600-407b-9f72-d1cfc670258f
reps = DataFrame(map(1:10) do seed
	v = linear_gq!(posterior_df(dhmc_sample(m_linear, t_linear; rng = Xoshiro(100 + seed)))).beta100
	(seed = 100 + seed, mean = round(mean(v); digits = 2), q5 = round(quantile(v, 0.05); digits = 3), q95 = round(quantile(v, 0.95); digits = 2))
end)

# ╔═╡ 6f386473-ec19-47a7-a2d8-4439a798287a
(mean_range = extrema(reps.mean), q5_range = extrema(reps.q5), q95_range = extrema(reps.q95))

# ╔═╡ 2d8ff9a1-4955-4ec3-8a95-ab8a27b3b8ed
md"
The book's ten repetitions give means 1.92 to 1.96, 5% quantiles 0.580 to 0.677 and 95% quantiles 3.17 to 3.31; the DynamicHMC runs vary over the same ranges. The first run above (mean 1.94) is close to the middle of the book's repetitions; the book's first run (1.97) is at their upper end.
"

# ╔═╡ 1607827f-7f54-40f1-b6d0-586345f6b7c9
md"
Instead of repeating the computation, the MCSE estimates the same variation from one run (book: 0.0127, 0.0363, 0.0325; ESS 3816, 2525, 3153):
"

# ╔═╡ 5ab16e42-60f6-447f-80e9-96ad7d42760d
(mcse_mean = mcse_mean(b100), mcse_q5 = mcse_quantile(b100, 0.05), mcse_q95 = mcse_quantile(b100, 0.95),
 ess_mean = ess_mean(b100), ess_q5 = ess_quantile(b100, 0.05), ess_q95 = ess_quantile(b100, 0.95),
 sd_of_10_repeated_means = std(reps.mean), sd_of_10_repeated_q5 = std(reps.q5))

# ╔═╡ f64f9cda-ab4a-4175-a1ca-bab4fad5fc56
md"
Twice the MCSE gives the likely Monte Carlo variation: about ±0.02 for the mean, ±0.07 for the quantiles, in line with the repetitions. The probability of a positive slope (book: 0.993 with MCSE 0.00146), and of a warming of more than 4 degrees per century, a rare event with a larger relative error:
"

# ╔═╡ 53e260cd-f6e9-46df-8290-092a61326e89
let
	pos = Float64.(reshape(post_linear.betapos, size(b100)))
	gt4 = Float64.(b100 .> 4)
	(pr_positive = mean(pos), mcse_positive = mcse_mean(pos), ess_positive = ess_mean(pos),
	 pr_above_4 = mean(gt4), mcse_above_4 = mcse_mean(gt4), ess_above_4 = ess_mean(gt4))
end

# ╔═╡ e30e97d3-9102-4711-89d1-43a2660e0d5a
md"
#### Rough estimates for how many iterations to run

With ``S`` independent draws and posterior sd 1, the MCSE of the mean is ``1/\sqrt{S}``, and the estimate varies by about ±3 MCSE (99.7%):
"

# ╔═╡ d65e30ba-d5a2-4502-a6d7-f30950bb89a0
DataFrame([(draws = S, mcse = 1 / sqrt(S), variation_99_7 = 3 / sqrt(S)) for S in [10, 100, 2000, 10_000]])

# ╔═╡ 0f8444fb-52c7-40da-80cb-1d0faf8436e6
md" #### Figure 11.3: the posterior of the temperature increase, as a density estimate and as a quantile dot plot."

# ╔═╡ a4763d5c-3b41-4bed-b21d-5ee7c8b499b1
let
	v = vec(b100)
	q01, q10, q90, q99 = quantile(v, [0.005, 0.1, 0.9, 0.995])
	k = kde(v)
	f = Figure(; size = (1000, 360))
	ax1 = Axis(f[1, 1]; xlabel = "°C / 100 years")
	xs = range(q01, q99; length = 300)
	dens = pdf(k, xs)
	lines!(ax1, xs, dens; color = :black)
	x80 = range(q10, q90; length = 200)
	band!(ax1, x80, zero.(x80), pdf(k, x80); color = (:steelblue, 0.5))
	lines!(ax1, [mean(v), mean(v)], [0, pdf(k, mean(v))]; color = :blue, linewidth = 2)
	hideydecorations!(ax1); xlims!(ax1, -0.5, 4.5); ylims!(ax1, 0, nothing)
	# quantile dot plot: 100 quantiles, stacked in bins
	ax2 = Axis(f[1, 2]; xlabel = "°C / 100 years")
	qs = quantile(v, ((1:100) .- 0.5) ./ 100)
	w = 0.1
	bins = round.(qs ./ w) .* w
	ys = [count(==(bins[i]), bins[1:i]) for i in eachindex(bins)]
	scatter!(ax2, bins, ys .* 0.11 .+ 0.3; markersize = 9, color = :grey40)
	lines!(ax2, [q10, q90], [0.1, 0.1]; color = :black, linewidth = 4)
	lines!(ax2, [q01, q99], [0.1, 0.1]; color = :black, linewidth = 1)
	scatter!(ax2, [mean(v)], [0.1]; color = :black, markersize = 12)
	hideydecorations!(ax2); xlims!(ax2, -0.5, 4.5)
	f
end

# ╔═╡ d419a5cb-76c6-4394-8471-1ff4d2ab3605
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl, and the DynamicHMC posterior of the first run (seed 1) side by side (`z`: difference of the means in Stan posterior sds), including the generated quantities `beta100` and `betapos`. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 517b9d9c-6685-4fc3-86ce-2ec201ba57fa
stan_linear = "
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
  real pmualpha_c;
  real psalpha;
  real pmubeta;
  real psbeta;
  real pssigma;
}
transformed data {
  real xmean = mean(x);
  vector[N] x_c = x - xmean;
}
parameters {
  real alpha_c;
  real beta;
  real<lower=0> sigma;
}
model {
  alpha_c ~ normal(pmualpha_c, psalpha);
  beta ~ normal(pmubeta, psbeta);
  sigma ~ normal(0, pssigma);
  y ~ normal(alpha_c + beta*x_c, sigma);
}
generated quantities {
  real beta100 = beta * 100;
  int betapos = beta > 0;
}
";

# ╔═╡ 2a3d7dc1-bb94-4fe3-a48d-c3da3fc9284a
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ ca264682-a2bf-47df-a02c-89c795e9ab6d
if compare_stan
	using CmdStan
end

# ╔═╡ ef788098-6dbe-4f9c-8541-cf06a43ac1ee
if compare_stan
	res_linear = compare_with_stan("kilpis_linear", stan_linear, kilpis_data, post_linear; seed = 1)
	res_linear.comparison
end

# ╔═╡ 8eb22eff-203f-4318-81b4-926aa52f1a97
if compare_stan
	stan_comparison = vcat(res_linear.comparison; cols = :union)
end

# ╔═╡ 68653479-6623-4b75-a41d-6d48f563583a
md"
###### The elapsed times in seconds: `dhmc_s` for the DynamicHMC run (4 chains one after another, the first run of a model includes Julia's compilation), `stan_s` for the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`), and `stan_compile_s` for compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"

# ╔═╡ 64dfb1ba-2716-4cdb-8134-f457dcda3bd2
if compare_stan
	stan_timing = DataFrame([res_linear.timing])
end

# ╔═╡ Cell order:
# ╠═0f71f479-5530-43a0-a885-a63874fedced
# ╠═785e8cb7-f6a0-4d6d-84bb-25b6fe51007c
# ╠═03ef1391-e627-4fb2-9b3e-1e6837410d34
# ╟─163ac307-da1f-49c3-9d12-05e937aefb57
# ╟─05dabbcd-4aa0-4369-a6d9-97dee64d37bc
# ╠═6d3d61c8-8ca2-4966-bf41-f3ee1cfe7b44
# ╟─661cdbeb-e5ee-416a-8774-fe887db0e949
# ╠═32c7b398-da6a-4fd2-a9df-4fa302d48d1d
# ╟─f2fc9337-0ea9-4bf8-8d1b-58b21f27127a
# ╟─2a89f01e-5fa3-4153-89a5-e3edd43c6270
# ╠═9346e1e4-06fa-4ca2-a6c0-2fc48abecf7f
# ╠═512a723c-d159-4500-8212-d44f0e86575f
# ╟─5510992e-3959-493a-ae7d-a7fb2cdd5b52
# ╠═00efdd40-33bb-485c-ab89-1470a43a9783
# ╟─0e3af1fb-f5a8-4d07-9948-e21eaa694ed5
# ╟─ad9bf76c-1ceb-4771-b70c-2a511f15f7ce
# ╠═32abb0af-d600-407b-9f72-d1cfc670258f
# ╠═6f386473-ec19-47a7-a2d8-4439a798287a
# ╟─2d8ff9a1-4955-4ec3-8a95-ab8a27b3b8ed
# ╟─1607827f-7f54-40f1-b6d0-586345f6b7c9
# ╠═5ab16e42-60f6-447f-80e9-96ad7d42760d
# ╟─f64f9cda-ab4a-4175-a1ca-bab4fad5fc56
# ╠═53e260cd-f6e9-46df-8290-092a61326e89
# ╟─e30e97d3-9102-4711-89d1-43a2660e0d5a
# ╠═d65e30ba-d5a2-4502-a6d7-f30950bb89a0
# ╟─0f8444fb-52c7-40da-80cb-1d0faf8436e6
# ╠═a4763d5c-3b41-4bed-b21d-5ee7c8b499b1
# ╟─d419a5cb-76c6-4394-8471-1ff4d2ab3605
# ╠═517b9d9c-6685-4fc3-86ce-2ec201ba57fa
# ╠═2a3d7dc1-bb94-4fe3-a48d-c3da3fc9284a
# ╠═ca264682-a2bf-47df-a02c-89c795e9ab6d
# ╠═ef788098-6dbe-4f9c-8541-cf06a43ac1ee
# ╠═8eb22eff-203f-4318-81b4-926aa52f1a97
# ╟─68653479-6623-4b75-a41d-6d48f563583a
# ╠═64dfb1ba-2716-4cdb-8134-f457dcda3bd2
