### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ b6849847-ae61-4ca9-b3bd-357e23e428f9
using Pkg

# ╔═╡ 039f71b6-e7ac-46eb-8e10-76246aaddedb
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 3d4f1526-e813-42bd-835d-aca087bcaa1d
begin
	using CairoMakie
	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ b8f1692f-404b-42eb-9010-716002ee2371
md"## Getting started: a Bayesian Workflow model with DynamicHMC.jl

###### This project will translate the Stan models of the BayesianWorkflowCmdStanPluto notebooks to DynamicHMC.jl, one notebook at a time. The chapter notebooks are not there yet; this notebook shows the pattern they will follow, with the linear regression of `00-A first pass through the workflow`."

# ╔═╡ b2ef91b2-d92c-45d6-9f63-b391be83c73f
notebook_layout()

# ╔═╡ 440536de-f7c0-438c-b307-1e90abd943f4
md"
This notebook steps once through the workflow on simulated data: simulate data from a known model, check the priors by simulation, fit the model with DynamicHMC.jl, check the computation, check the fit against the data, and estimate out-of-sample predictive performance with PSIS-LOO.
"

# ╔═╡ 55daadc1-6182-4769-b842-6e3303c0fd5d
md" #### Simulate data from a known model."

# ╔═╡ 63e0a68a-c0a1-48c2-8c03-8c93d05312b5
begin
	Random.seed!(1)
	N = 100
	x = randn(N)
	true_pars = (a = 1.0, b = 0.5, sigma = 0.8)
	y = true_pars.a .+ true_pars.b .* x .+ true_pars.sigma .* randn(N)
	df = DataFrame(; x, y)
end;

# ╔═╡ 78dfde4f-5afd-4a7e-a074-eb61f50cf299
md" #### Prior predictive check."

# ╔═╡ 46f99215-37be-424e-b47c-543259401478
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; title = "100 regression lines drawn from the priors", xlabel = "x", ylabel = "y")
	xs = range(-3, 3; length = 2)
	for _ in 1:100
		a, b = rand(Normal(0, 2)), rand(Normal(0, 1))
		lines!(ax, xs, a .+ b .* xs; color = (:grey, 0.4))
	end
	scatter!(ax, df.x, df.y; color = :darkblue)
	f
end

# ╔═╡ 4799acd1-d91e-4aa6-a350-d6fb17ecfc40
md"""###### The Stan model of the CmdStan notebook (`stan_linreg`):
```stan
data {
  int N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real a;
  real b;
  real<lower=0> sigma;
}
model {
  a ~ normal(0, 2);
  b ~ normal(0, 1);
  sigma ~ exponential(1);
  y ~ normal(a + b * x, sigma);
}
generated quantities {
  vector[N] log_lik;
  array[N] real y_rep;
  for (i in 1:N) {
    log_lik[i] = normal_lpdf(y[i] | a + b * x[i], sigma);
    y_rep[i] = normal_rng(a + b * x[i], sigma);
  }
}
```
###### The DynamicHMC translation: the `data` block becomes the fields of a struct and the `model` block its log density, written as the prior plus the sum of `loglik_terms`, the pointwise log likelihood (Stan's `log_lik`). Stan's `<lower=0>` becomes `asℝ₊` in the transformation. Stan's `exponential` takes a rate, Julia's `Exponential` a scale (here both 1). The `generated quantities` are computed from the draws below."""

# ╔═╡ faf006b8-b5f6-4d64-bd1a-2edf345e146d
begin
	struct LinReg
		x::Vector{Float64}
		y::Vector{Float64}
	end
	loglik_terms(m::LinReg, θ) =
		[logpdf(Normal(θ.a + θ.b * m.x[i], θ.sigma), m.y[i]) for i in eachindex(m.y)]
	function (m::LinReg)(θ)
		(; a, b, sigma) = θ
		logpdf(Normal(0, 2), a) + logpdf(Normal(0, 1), b) + logpdf(Exponential(1), sigma) +
			sum(loglik_terms(m, θ))
	end
	t_linreg = as((a = asℝ, b = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 9edc487e-9707-4a90-80a5-926cea5f8dcd
begin
	m_linreg = LinReg(df.x, df.y)
	r_linreg = dhmc_sample(m_linreg, t_linreg; rng = Xoshiro(1))
end;

# ╔═╡ d772e37b-5749-4ded-b0ee-2274a6895481
md" #### Check the computation."

# ╔═╡ 06006888-40e1-4cb0-929b-0fdd443b5ed2
dhmc_summary(r_linreg)

# ╔═╡ 6751256d-04c8-43b8-ae16-1be5c9fdaf15
tree_summary(r_linreg)

# ╔═╡ 213a29f9-4d8d-4d69-a296-c660076f4298
md" ###### Rank-normalized split-R̂, bulk and tail ESS and the MCSE of the mean (as in the R `posterior` package), from the draws of each parameter as an iterations × chains matrix:"

# ╔═╡ 5d92539c-28ae-48df-af4c-2e13ed9fb50e
DataFrame(map(["a", "b", "sigma"]) do p
	s = draws_summary(draws_matrix(r_linreg, p))
	(parameter = p, mean = s.mean, sd = s.sd, rhat = s.rhat, ess_bulk = s.ess_bulk,
		ess_tail = s.ess_tail, mcse_mean = s.mcse_mean)
end)

# ╔═╡ 7fd4cec8-773f-405a-825e-cdbf8d0c31c0
post = posterior_df(r_linreg);

# ╔═╡ 2547f839-1620-4d46-b654-184b68cdfc88
trankplot(post, "b")

# ╔═╡ 7f4a4855-67e5-4e07-915a-b862eba0ced9
plot_chains(post, [:a, :b, :sigma])

# ╔═╡ 4be2a76c-2fde-4e25-a59b-bed2760bb12c
md" #### Compare the estimates with the values used to simulate the data."

# ╔═╡ e68e9b72-9a28-40fe-8f5c-e299c6acf9d1
let
	ms = model_summary(post, [:a, :b, :sigma])
	ms.true_value = [true_pars.a, true_pars.b, true_pars.sigma]
	ms
end

# ╔═╡ cb352049-6afd-4c41-949c-bdab172dd3ab
md" #### Posterior predictive check."

# ╔═╡ 25495679-9383-4f39-9493-51f2dd3a34cd
md" ###### Stan's `y_rep` (`generated quantities`), computed from the draws:"

# ╔═╡ 15b748a0-1d40-4b03-ba09-bc35e1d4e795
y_rep = let
	rng = Xoshiro(2)
	[rand(rng, Normal(post.a[d] + post.b[d] * x[i], post.sigma[d])) for d in 1:nrow(post), i in 1:N]
end;

# ╔═╡ cac1fd4a-b6aa-4484-b8e6-b16c02eee785
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; title = "Density of y (black) and of 50 replicated data sets (grey)", xlabel = "y")
	for i in 1:50
		density!(ax, y_rep[i, :]; color = :transparent, strokecolor = (:grey, 0.4), strokewidth = 1)
	end
	density!(ax, df.y; color = :transparent, strokecolor = :black, strokewidth = 3)
	f
end

# ╔═╡ ba6eb278-7565-4620-ba4a-ef3abc2f87df
md" #### Estimate out-of-sample predictive performance with PSIS-LOO."

# ╔═╡ 2924812b-6c1a-4a40-80ed-80547e6e27ae
md" ###### Stan's `log_lik`: `pointwise_loglik` evaluates `loglik_terms` for every draw (draws × observations)."

# ╔═╡ 1df5af06-9dcf-441e-9615-44b3b48d2ee0
log_lik = pointwise_loglik(θ -> loglik_terms(m_linreg, θ), r_linreg);

# ╔═╡ 25f35ae3-037f-4829-9d4a-93e256cb2670
let
	loo, loos, ks = psisloo(log_lik)
	(; elpd_loo = loo, pareto_k = pk_qualify(ks), waic = waic(log_lik).WAIC)
end

# ╔═╡ 95125732-5957-4ac1-b4f9-145a9a6549c3
md" ### Comparison with Stan.

###### The chapter notebooks will end like this: the Stan model of the CmdStan notebook, run with CmdStan.jl, and both posteriors side by side. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ c44fefaf-382f-4c5c-a532-26681510591c
stan_linreg = "
data {
  int N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real a;
  real b;
  real<lower=0> sigma;
}
model {
  a ~ normal(0, 2);
  b ~ normal(0, 1);
  sigma ~ exponential(1);
  y ~ normal(a + b * x, sigma);
}
generated quantities {
  vector[N] log_lik;
  array[N] real y_rep;
  for (i in 1:N) {
    log_lik[i] = normal_lpdf(y[i] | a + b * x[i], sigma);
    y_rep[i] = normal_rng(a + b * x[i], sigma);
  }
}
";

# ╔═╡ 7d8e49da-d692-4e49-9605-ccb1af9bd1a6
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 92fac5e2-17eb-44e1-82a8-18815bf5dc72
if compare_stan
	using CmdStan
end

# ╔═╡ 7209eeac-efec-4c4a-9767-9d8f9bf45cf3
if compare_stan
	begin
		data = (; N, x = df.x, y = df.y)
		res_linreg = compare_with_stan("linreg", stan_linreg, data, post; seed = 1)
		res_linreg.comparison
	end
end

# ╔═╡ 490ac495-34fa-47ee-b134-2fb4de2624c2
if compare_stan
	stan_timing = DataFrame([res_linreg.timing])
end

# ╔═╡ Cell order:
# ╠═b6849847-ae61-4ca9-b3bd-357e23e428f9
# ╠═039f71b6-e7ac-46eb-8e10-76246aaddedb
# ╠═3d4f1526-e813-42bd-835d-aca087bcaa1d
# ╟─b8f1692f-404b-42eb-9010-716002ee2371
# ╠═b2ef91b2-d92c-45d6-9f63-b391be83c73f
# ╟─440536de-f7c0-438c-b307-1e90abd943f4
# ╟─55daadc1-6182-4769-b842-6e3303c0fd5d
# ╠═63e0a68a-c0a1-48c2-8c03-8c93d05312b5
# ╟─78dfde4f-5afd-4a7e-a074-eb61f50cf299
# ╠═46f99215-37be-424e-b47c-543259401478
# ╟─4799acd1-d91e-4aa6-a350-d6fb17ecfc40
# ╠═faf006b8-b5f6-4d64-bd1a-2edf345e146d
# ╠═9edc487e-9707-4a90-80a5-926cea5f8dcd
# ╟─d772e37b-5749-4ded-b0ee-2274a6895481
# ╠═06006888-40e1-4cb0-929b-0fdd443b5ed2
# ╠═6751256d-04c8-43b8-ae16-1be5c9fdaf15
# ╟─213a29f9-4d8d-4d69-a296-c660076f4298
# ╠═5d92539c-28ae-48df-af4c-2e13ed9fb50e
# ╠═7fd4cec8-773f-405a-825e-cdbf8d0c31c0
# ╠═2547f839-1620-4d46-b654-184b68cdfc88
# ╠═7f4a4855-67e5-4e07-915a-b862eba0ced9
# ╟─4be2a76c-2fde-4e25-a59b-bed2760bb12c
# ╠═e68e9b72-9a28-40fe-8f5c-e299c6acf9d1
# ╟─cb352049-6afd-4c41-949c-bdab172dd3ab
# ╟─25495679-9383-4f39-9493-51f2dd3a34cd
# ╠═15b748a0-1d40-4b03-ba09-bc35e1d4e795
# ╠═cac1fd4a-b6aa-4484-b8e6-b16c02eee785
# ╟─ba6eb278-7565-4620-ba4a-ef3abc2f87df
# ╟─2924812b-6c1a-4a40-80ed-80547e6e27ae
# ╠═1df5af06-9dcf-441e-9615-44b3b48d2ee0
# ╠═25f35ae3-037f-4829-9d4a-93e256cb2670
# ╟─95125732-5957-4ac1-b4f9-145a9a6549c3
# ╠═c44fefaf-382f-4c5c-a532-26681510591c
# ╠═7d8e49da-d692-4e49-9605-ccb1af9bd1a6
# ╠═92fac5e2-17eb-44e1-82a8-18815bf5dc72
# ╠═7209eeac-efec-4c4a-9767-9d8f9bf45cf3
# ╠═490ac495-34fa-47ee-b134-2fb4de2624c2
