### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 547be3d9-f1df-40fb-8c98-cbdb40fe62b3
using Pkg

# ╔═╡ ef12c601-d374-4f0e-8382-6da11ab758aa
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 1249e47f-f7e0-4de7-bda4-1f8351656739
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 965cb2a3-febe-4f9d-822e-6ab26285a0f0
md" ## Chapter 11.4 - Fitting statistical models: how many parallel chains and how many iterations."

# ╔═╡ 97fc0d6f-2f62-43b6-b156-3d7e5303e8d3
md" ##### Set page layout for notebook."

# ╔═╡ 4a896483-5379-488e-8260-f670361b80b6
notebook_layout()

# ╔═╡ e8d9c247-161c-42a6-8e59-df2f1b4f678c
md"""
Section 11.4 of the book: the variability of simulation-based intervals from independent draws (Figure 11.2), the accuracy of a few draws, and monitoring the mixing of several chains with ``\hat{R}``, the bulk and tail effective sample sizes, and the coverage of separate-chain intervals. The diagnostics (`rhat`, `ess_bulk`, `ess_tail`, `mcse_mean`, `mcse_quantile`) are implemented in BayesianWorkflowDHMCPlutoSupport following Vehtari, Gelman, Simpson, et al. (2021), as in the R package `posterior`. The two Stan models of the CmdStan notebook (the 8 schools) are translated to DynamicHMC.jl; the Stan programs run at the end of the notebook, to compare the posteriors.
"""

# ╔═╡ 4ba2f290-46a9-4c7a-8f37-9b765dbfb0a1
md" ### Developing intuition from independent draws."

# ╔═╡ 78c27424-b831-451e-a1b3-944b71c85538
md" #### Figure 11.2: five replications of a 95% interval for a unit normal from 100 and from 1000 independent draws, with the probability each interval actually covers."

# ╔═╡ 943823cb-4579-466a-a613-e0b317c28fae
let
	rng = Xoshiro(112)
	rows = map(1:5) do _
		i100 = quantile(randn(rng, 100), [0.025, 0.975])
		i1000 = quantile(randn(rng, 1000), [0.025, 0.975])
		cov(i) = cdf(Normal(), i[2]) - cdf(Normal(), i[1])
		(draws_100 = round.(i100; digits = 2), coverage_100 = round(cov(i100); digits = 3),
		 draws_1000 = round.(i1000; digits = 2), coverage_1000 = round(cov(i1000); digits = 3))
	end
	DataFrame(rows)
end

# ╔═╡ 92890bdd-3a93-4f72-8c61-5fea25ef215c
md"
The endpoints vary in the first decimal even with 1000 draws, but every interval has a coverage close to 95%. The standard deviation of the 2.5% quantile estimate over 2000 replications, against the asymptotic value ``\sqrt{p(1-p)/S}/\varphi(\Phi^{-1}(p))``:
"

# ╔═╡ 546b8ef1-e333-4476-9109-c7aad10a2e84
let
	rng = Xoshiro(113)
	DataFrame(map([10, 100, 1000, 10_000]) do S
		q = [quantile(randn(rng, S), 0.025) for _ in 1:2000]
		(draws = S, sd_simulated = std(q), sd_asymptotic = sqrt(0.025 * 0.975 / S) / pdf(Normal(), quantile(Normal(), 0.025)),
		 inflation_of_mean_uncertainty = sqrt(1 + 1 / S))
	end)
end

# ╔═╡ 1d6a3742-05f8-4cc7-85f2-8542c33f0b60
md"
The last column is the book's argument for the mean: with ``S`` independent draws the uncertainty about ``\theta`` is ``\sqrt{1 + 1/S}`` times the posterior sd, so already 10 draws are within 5% of the computational ideal.
"

# ╔═╡ 041aaf6f-24a4-4e9c-bfc6-4563f26b4f06
md" ### Monitoring convergence using multiple chains."

# ╔═╡ 8b06dda2-3992-4802-8e69-7fccb38fcabc
md"
The 8 schools model, centered and noncentered parameterizations (Section 5.6), 4 chains of 1000 draws each:
"

# ╔═╡ 1fabecf1-2cb2-495a-b1be-385b13e95cd5
schools = CSV.read(bw_datadir("eight_schools", "eight_schools.csv"), DataFrame);

# ╔═╡ 6f6b8a7c-a027-4671-a73e-f3ad05eaa989
md"""###### The centered parameterization (`stan_centered` of the CmdStan notebook):
```stan
data {
  int<lower=0> J;
  vector[J] y;
  vector<lower=0>[J] sigma;
}
parameters {
  real mu;
  real<lower=0> tau;
  vector[J] theta;
}
model {
  mu ~ normal(0, 5);
  tau ~ normal(0, 5);
  theta ~ normal(mu, tau);
  y ~ normal(theta, sigma);
}
```
###### The DynamicHMC translation: `tau ~ normal(0, 5)` with `<lower=0>` is a half-normal; `logpdf(Normal(0, 5), tau)` differs from its log density only by the constant ``\log 2``."""

# ╔═╡ e6bfc0ec-261f-45eb-970b-918326c22f8d
begin
	struct SchoolsCentered
		y::Vector{Float64}
		sigma::Vector{Float64}
	end
	function (m::SchoolsCentered)(θ)
		(; mu, tau, theta) = θ
		logpdf(Normal(0, 5), mu) + logpdf(Normal(0, 5), tau) +
			sum(t -> logpdf(Normal(mu, tau), t), theta) +
			sum(logpdf.(Normal.(theta, m.sigma), m.y))
	end
	t_centered = as((mu = asℝ, tau = asℝ₊, theta = as(Vector, nrow(schools))))
end;

# ╔═╡ cf8c7623-41eb-4dc8-850b-c23e84c62e87
md"""###### The noncentered parameterization (`stan_noncentered`):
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
  mu ~ normal(0, 5);
  tau ~ normal(0, 5);
  eta ~ std_normal();
  y ~ normal(theta, sigma);
}
```
###### The transformed parameter `theta` is computed in the log density, and added to the draws after sampling."""

# ╔═╡ 8801d5e4-d10c-4958-8cf3-c2229972b320
begin
	struct SchoolsNoncentered
		y::Vector{Float64}
		sigma::Vector{Float64}
	end
	function (m::SchoolsNoncentered)(θ)
		(; mu, tau, eta) = θ
		theta = mu .+ tau .* eta
		logpdf(Normal(0, 5), mu) + logpdf(Normal(0, 5), tau) +
			sum(e -> logpdf(Normal(), e), eta) +
			sum(logpdf.(Normal.(theta, m.sigma), m.y))
	end
	t_noncentered = as((mu = asℝ, tau = asℝ₊, eta = as(Vector, nrow(schools))))
end;

# ╔═╡ 76c79f17-6a24-4c4f-b2a2-87be8bbb14c3
begin
	schools_data = (J = nrow(schools), y = Float64.(schools.y), sigma = Float64.(schools.sigma))
	r_c = dhmc_sample(SchoolsCentered(schools_data.y, schools_data.sigma), t_centered; rng = Xoshiro(4))
	r_nc = dhmc_sample(SchoolsNoncentered(schools_data.y, schools_data.sigma), t_noncentered; rng = Xoshiro(4))
	post_c = posterior_df(r_c)
	post_nc = posterior_df(r_nc)
	for j in 1:schools_data.J
		post_nc[!, "theta.$j"] = post_nc.mu .+ post_nc.tau .* post_nc[!, "eta.$j"]
	end
end;

# ╔═╡ 946afe8e-9113-4f7e-8447-219fd0b89335
# Helper, copied from 04-Introduction to workflow
begin
	"""
	    divergences(r::DHMCResult)

	The number of divergent transitions of all chains.
	"""
	divergences(r::DHMCResult) = count(ts -> DynamicHMC.is_divergent(ts.termination),
		reduce(vcat, [c.tree_statistics for c in r.chains]))
end;

# ╔═╡ 55b57c72-8b8c-48c2-ba39-1ff4cb2c227e
md"
The nonparametric mixing check of the book: for each chain the central 80% interval, and its coverage of the draws of the other chains combined (about 80% at convergence).
"

# ╔═╡ 41837488-0330-4197-8bdc-e82fce1ddd11
function separate_chain_coverage(x; prob = 0.8)
	m = size(x, 2)
	mean(map(1:m) do j
		lo, hi = quantile(x[:, j], [(1 - prob) / 2, (1 + prob) / 2])
		others = vec(x[:, setdiff(1:m, j)])
		mean(lo .<= others .<= hi)
	end)
end;

# ╔═╡ b3cdc6d3-5a1e-4c4f-abb3-3d74f0f090a7
md"
The draws of a column of `posterior_df` (chains stacked) as an iterations × chains matrix, so the transformed parameter `theta` of the noncentered model is included:
"

# ╔═╡ 87b36dad-1668-4863-a5d8-4d7dd7197eb9
DataFrame(reduce(vcat, map([("centered", r_c, post_c), ("noncentered", r_nc, post_nc)]) do (label, r, post)
	map(["mu", "tau", "theta.1"]) do v
		x = reshape(post[!, v], :, length(r.chains))
		(model = label, variable = v, rhat = rhat(x), ess_bulk = ess_bulk(x), ess_tail = ess_tail(x),
		 coverage_80 = separate_chain_coverage(x), divergent = divergences(r))
	end
end))

# ╔═╡ 14ea61cd-afb6-49f4-ba4f-8323eeafe761
md"
In the centered model DynamicHMC has 145 divergent transitions (Stan in the comparison below: 105), ``\hat{R}`` of ``\tau`` 1.013 and a bulk ESS of ``\tau`` about 200 of 4000 draws (Stan: 1.036 and 141); the noncentered model has no divergences and ESS above 2000. The 80% separate-chain intervals cover close to 80% in both models: with 4 chains of 1000 draws, the centered chains get stuck in the same region often enough that this cruder check does not separate the two.
"

# ╔═╡ 2bafee96-778c-49eb-91b6-13bee6658f24
md"
The traceplots of ``\log \tau``: in the centered model the chains get stuck for long stretches at small ``\tau``.
"

# ╔═╡ 1ecbaaf4-3732-4d87-928f-e24c20518eb8
let
	f = Figure(; size = (1000, 400))
	for (j, (label, r)) in enumerate([("centered", r_c), ("noncentered", r_nc)])
		ax = Axis(f[1, j]; title = label, xlabel = "Iteration", ylabel = j == 1 ? "log τ" : "")
		x = draws_matrix(r, "tau")
		for c in 1:size(x, 2)
			lines!(ax, log.(x[:, c]); linewidth = 0.6)
		end
	end
	linkyaxes!(contents(f[1, :])...)
	f
end

# ╔═╡ ee50af78-585a-48c0-8c0d-96e673c66859
md"
``\hat{R}`` is itself stochastic. For 1000 quantities with perfectly mixing chains (independent normal draws, 4 chains of 1000), the share with ``\hat{R} > 1.01`` and the largest value; with 4000 draws none exceed 1.01, but with shorter chains (try 4 chains of 100) many would:
"

# ╔═╡ 1a2c033d-1358-4b01-87e3-038e7537e5e4
let
	rng = Xoshiro(114)
	r = [rhat(randn(rng, 1000, 4)) for _ in 1:1000]
	(share_above_1_01 = mean(r .> 1.01), max = maximum(r))
end

# ╔═╡ 9767daf0-e795-4215-b29a-c42931730a78
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, and the DynamicHMC posteriors side by side (`z`: difference of the means in Stan posterior sds), with the same 4 chains of 1000 draws. For the noncentered model the transformed parameters `theta` are compared too. The means of the centered model agree within the Monte Carlo error, but both samplers have divergent transitions there, so agreement does not mean that either explores the funnel at small ``\tau`` well. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 23f9e770-6f3b-4f44-ac38-0ea2889d7dfe
stan_centered = "
data {
  int<lower=0> J;
  vector[J] y;
  vector<lower=0>[J] sigma;
}
parameters {
  real mu;
  real<lower=0> tau;
  vector[J] theta;
}
model {
  mu ~ normal(0, 5);
  tau ~ normal(0, 5);
  theta ~ normal(mu, tau);
  y ~ normal(theta, sigma);
}
";

# ╔═╡ 8052ff11-6a33-412a-a77e-f7681b5238c5
stan_noncentered = "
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
  mu ~ normal(0, 5);
  tau ~ normal(0, 5);
  eta ~ std_normal();
  y ~ normal(theta, sigma);
}
";

# ╔═╡ 3c23ab8d-2c05-4398-b95c-34039c329344
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ e9cc3968-4f66-4bd7-9474-5e42a09abbe5
if compare_stan
	using CmdStan
end

# ╔═╡ d145c4e8-5751-4977-a4aa-1350604c224e
if compare_stan
	res_c = compare_with_stan("schools_centered", stan_centered, schools_data, post_c; seed = 4)
	res_c.comparison
end

# ╔═╡ 6f2bcdea-ff11-402d-8ba6-7b9f9d0a7487
if compare_stan
	res_nc = compare_with_stan("schools_noncentered", stan_noncentered, schools_data, post_nc; seed = 4)
	res_nc.comparison
end

# ╔═╡ c7294f52-0190-4d2e-99a6-569ee53f3fb4
if compare_stan
	(divergent_dhmc = (centered = divergences(r_c), noncentered = divergences(r_nc)),
	 divergent_stan = (centered = sum(sampler_diagnostics(res_c.fit).divergent),
		noncentered = sum(sampler_diagnostics(res_nc.fit).divergent)))
end

# ╔═╡ a2f97a26-e590-46b4-883d-2f37f5e6dd60
if compare_stan
	stan_comparison = vcat(res_c.comparison, res_nc.comparison; cols = :union)
end

# ╔═╡ d32a0307-4127-4f94-b0e1-b7ee462da448
md"
###### The elapsed times in seconds: `dhmc_s` for the DynamicHMC run (4 chains one after another, the first run of a model includes Julia's compilation), `stan_s` for the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`), and `stan_compile_s` for compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"

# ╔═╡ d11c04fa-d247-4898-9cc3-19bfd170afcc
if compare_stan
	stan_timing = DataFrame([res_c.timing, res_nc.timing])
end

# ╔═╡ Cell order:
# ╠═547be3d9-f1df-40fb-8c98-cbdb40fe62b3
# ╠═ef12c601-d374-4f0e-8382-6da11ab758aa
# ╠═1249e47f-f7e0-4de7-bda4-1f8351656739
# ╟─965cb2a3-febe-4f9d-822e-6ab26285a0f0
# ╟─97fc0d6f-2f62-43b6-b156-3d7e5303e8d3
# ╠═4a896483-5379-488e-8260-f670361b80b6
# ╟─e8d9c247-161c-42a6-8e59-df2f1b4f678c
# ╟─4ba2f290-46a9-4c7a-8f37-9b765dbfb0a1
# ╟─78c27424-b831-451e-a1b3-944b71c85538
# ╠═943823cb-4579-466a-a613-e0b317c28fae
# ╟─92890bdd-3a93-4f72-8c61-5fea25ef215c
# ╠═546b8ef1-e333-4476-9109-c7aad10a2e84
# ╟─1d6a3742-05f8-4cc7-85f2-8542c33f0b60
# ╟─041aaf6f-24a4-4e9c-bfc6-4563f26b4f06
# ╟─8b06dda2-3992-4802-8e69-7fccb38fcabc
# ╠═1fabecf1-2cb2-495a-b1be-385b13e95cd5
# ╟─6f6b8a7c-a027-4671-a73e-f3ad05eaa989
# ╠═e6bfc0ec-261f-45eb-970b-918326c22f8d
# ╟─cf8c7623-41eb-4dc8-850b-c23e84c62e87
# ╠═8801d5e4-d10c-4958-8cf3-c2229972b320
# ╠═76c79f17-6a24-4c4f-b2a2-87be8bbb14c3
# ╠═946afe8e-9113-4f7e-8447-219fd0b89335
# ╟─55b57c72-8b8c-48c2-ba39-1ff4cb2c227e
# ╠═41837488-0330-4197-8bdc-e82fce1ddd11
# ╟─b3cdc6d3-5a1e-4c4f-abb3-3d74f0f090a7
# ╠═87b36dad-1668-4863-a5d8-4d7dd7197eb9
# ╟─14ea61cd-afb6-49f4-ba4f-8323eeafe761
# ╟─2bafee96-778c-49eb-91b6-13bee6658f24
# ╠═1ecbaaf4-3732-4d87-928f-e24c20518eb8
# ╟─ee50af78-585a-48c0-8c0d-96e673c66859
# ╠═1a2c033d-1358-4b01-87e3-038e7537e5e4
# ╟─9767daf0-e795-4215-b29a-c42931730a78
# ╠═23f9e770-6f3b-4f44-ac38-0ea2889d7dfe
# ╠═8052ff11-6a33-412a-a77e-f7681b5238c5
# ╠═3c23ab8d-2c05-4398-b95c-34039c329344
# ╠═e9cc3968-4f66-4bd7-9474-5e42a09abbe5
# ╠═d145c4e8-5751-4977-a4aa-1350604c224e
# ╠═6f2bcdea-ff11-402d-8ba6-7b9f9d0a7487
# ╠═c7294f52-0190-4d2e-99a6-569ee53f3fb4
# ╠═a2f97a26-e590-46b4-883d-2f37f5e6dd60
# ╟─d32a0307-4127-4f94-b0e1-b7ee462da448
# ╠═d11c04fa-d247-4898-9cc3-19bfd170afcc
