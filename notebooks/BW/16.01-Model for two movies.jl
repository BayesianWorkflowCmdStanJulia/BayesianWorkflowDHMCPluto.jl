### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 7ef4c83a-9ba6-232c-0d6c-93434d4e866a
using Pkg

# ╔═╡ cacb3bd8-cc54-980f-9622-bec721d4cf11
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 98c52f54-328c-111f-8026-01b6660376f6
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 5c0ac5fc-9c75-3cd2-6d06-25904e3551e8
md" ## Chapter 16.1 - Coding a series of models, simulated movie ratings: model for two movies."

# ╔═╡ 8569e353-d4ee-3fcf-fe1f-7d605b8ebfb9
md" ##### Set page layout for notebook."

# ╔═╡ 956a6ed4-c255-7c4c-778a-02fd5d80fee9
notebook_layout()

# ╔═╡ c4a64b99-1ba2-f6fd-a9b3-bab7b54e978f
md"""
Section 16.1 of the book (`movies/movies.R`, `ratings_1.stan`). Two movies both have average ratings of 4 stars: one from 2 ratings, the other from 100. Which should you go to see?

The models are fitted with DynamicHMC.jl; the Stan programs of the CmdStan notebook are shown with each translation and run at the end of the notebook, to compare the posteriors.
"""

# ╔═╡ 43ec0b66-05a1-93eb-3b49-4a05a88a2b1c
begin
	y_1 = [3.0, 5.0]
	y_2 = vcat(fill.(2.0:5.0, [10, 20, 30, 40])...)
	y = [y_1; y_2]
	movie = [fill(1, length(y_1)); fill(2, length(y_2))]
	movie_data = (N = length(y), y = y, movie = movie)
	(mean_movie_1 = mean(y_1), mean_movie_2 = mean(y_2), N = length(y))
end

# ╔═╡ bc4b5c9e-0df2-cced-cb75-443cc51f84f6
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

# ╔═╡ 712b59f2-82cb-aa3a-a6fa-b8c5b438b384
# Helper (as in notebook 12.03): the normal log density of a vector, up to a constant
# (as Stan's `~` statement); `dot(r, r)` keeps the automatic differentiation cheap.
normal_lpdf_sum(y, mu, sigma::Real) = (r = y .- mu; -dot(r, r) / (2 * sigma^2) - length(y) * log(sigma));

# ╔═╡ 84c49a14-a031-f344-bcf1-46edea455698
md"""
The Stan program as printed in the book; the file `ratings_1.stan` of the book's repository leaves out the ``\text{normal}^+(0, 2.5)`` prior on ``\sigma_y``, which the text includes.

###### The Stan program (`ratings_1`):
```stan
data {
  int N;
  vector[N] y;
  array[N] int<lower=1, upper=2> movie;
}
parameters {
  vector<lower=0, upper=5>[2] theta;
  real<lower=0> sigma_y;
}
model {
  theta ~ normal(3, 1);
  sigma_y ~ normal(0, 2.5);
  y ~ normal(theta[movie], sigma_y);
}
```
###### The DynamicHMC translation: the bounds ``[0, 5]`` of `theta` become `as(Real, 0, 5)` in the transformation; the truncation of the normal prior to ``[0, 5]`` only changes a constant, which Stan's `~` drops as well. The vectorized likelihood `y ~ normal(theta[movie], sigma_y)` is `normal_lpdf_sum(y, theta[movie], sigma_y)`.
"""

# ╔═╡ eb145687-e7d8-4e1d-c924-8090f892ade6
begin
	struct Ratings
		y::Vector{Float64}
		movie::Vector{Int}
	end
	(m::Ratings)(θ) = sum(t -> logpdf(Normal(3, 1), t), θ.theta) + logpdf(Normal(0, 2.5), θ.sigma_y) +
		normal_lpdf_sum(m.y, θ.theta[m.movie], θ.sigma_y)
	t_ratings(J) = as((theta = as(Vector, as(Real, 0, 5), J), sigma_y = asℝ₊))
end;

# ╔═╡ 666be649-2f14-7144-5cc7-7f6ff70379c5
begin
	r_1 = dhmc_sample(Ratings(y, movie), t_ratings(2); rng = Xoshiro(1234))
	post_1 = posterior_df(r_1)
	post_summary(post_1, [:theta, :sigma_y])
end

# ╔═╡ 9194537f-ce32-78ed-03b5-c93f0a3e820c
md"
The book reports ``\theta_1`` 3.63 (sd 0.55), ``\theta_2`` 3.99 (sd 0.10) and ``\sigma_y`` 1.02. With only two ratings, the estimate for movie 1 is pulled from its average of 4 toward the prior mean of 3, and it is much more uncertain. The probability that movie 2 is the better one:
"

# ╔═╡ e4d67aff-26c1-7261-6219-c81fdb30a750
(pr_movie_2_better = mean(post_1[:, "theta.2"] .> post_1[:, "theta.1"]),)

# ╔═╡ 150963f1-6264-8b59-9b90-8f805e4503da
md"""
The vectorized statement `y ~ normal(theta[movie], sigma_y)` is equivalent to a loop over `y[n] ~ normal(theta[movie[n]], sigma_y)` or `target += normal_lpdf(...)`, but faster: a smaller expression graph and shared computations such as ``\log \sigma_y``. A quick check that the loop gives the same posterior:

###### The Stan program with the loop (`ratings_1_loop`):
```stan
data {
  int N;
  vector[N] y;
  array[N] int<lower=1, upper=2> movie;
}
parameters {
  vector<lower=0, upper=5>[2] theta;
  real<lower=0> sigma_y;
}
model {
  theta ~ normal(3, 1);
  sigma_y ~ normal(0, 2.5);
  for (n in 1:N) {
    target += normal_lpdf(y[n] | theta[movie[n]], sigma_y);
  }
}
```
###### The DynamicHMC translation: the same transformation, with the likelihood as a loop of `logpdf` terms (which, like Stan's `target +=`, keep the constants).
"""

# ╔═╡ 08fcdd04-2d93-324e-4367-9ef4bcc1716a
begin
	struct RatingsLoop
		y::Vector{Float64}
		movie::Vector{Int}
	end
	function (m::RatingsLoop)(θ)
		lp = sum(t -> logpdf(Normal(3, 1), t), θ.theta) + logpdf(Normal(0, 2.5), θ.sigma_y)
		for n in eachindex(m.y)
			lp += logpdf(Normal(θ.theta[m.movie[n]], θ.sigma_y), m.y[n])
		end
		lp
	end
end;

# ╔═╡ 177e5676-4059-db85-da19-bdfbcfa63e9d
begin
	r_1_loop = dhmc_sample(RatingsLoop(y, movie), t_ratings(2); rng = Xoshiro(1234))
	post_1_loop = posterior_df(r_1_loop)
	DataFrame(version = ["vectorized", "loop"],
		theta_1 = [mean(post_1[:, "theta.1"]), mean(post_1_loop[:, "theta.1"])],
		theta_2 = [mean(post_1[:, "theta.2"]), mean(post_1_loop[:, "theta.2"])],
		sigma_y = [mean(post_1.sigma_y), mean(post_1_loop.sigma_y)],
		dhmc_s = [dhmc_elapsed(post_1), dhmc_elapsed(post_1_loop)])
end

# ╔═╡ e0291fbe-ff1d-353d-2dcb-643701b4bb3e
md"
In Julia the loop is not slower: the gradient is computed with ForwardDiff, whose cost here grows with the number of parameters (3) rather than with the size of the expression graph. The first run includes Julia's compilation of the model code.
"

# ╔═╡ 1c5faacd-f993-cbb1-f049-efe4bd984eef
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, and both posteriors side by side. Set `BWP_STAN=true` (and have a CmdStan installation) to run them."

# ╔═╡ be205649-a87a-6698-0532-4f43ba05f08a
stan_ratings_1 = "
data {
  int N;
  vector[N] y;
  array[N] int<lower=1, upper=2> movie;
}
parameters {
  vector<lower=0, upper=5>[2] theta;
  real<lower=0> sigma_y;
}
model {
  theta ~ normal(3, 1);
  sigma_y ~ normal(0, 2.5);
  y ~ normal(theta[movie], sigma_y);
}
";

# ╔═╡ b573755f-d41d-6176-10ef-867e7af14d19
stan_ratings_1_loop = "
data {
  int N;
  vector[N] y;
  array[N] int<lower=1, upper=2> movie;
}
parameters {
  vector<lower=0, upper=5>[2] theta;
  real<lower=0> sigma_y;
}
model {
  theta ~ normal(3, 1);
  sigma_y ~ normal(0, 2.5);
  for (n in 1:N) {
    target += normal_lpdf(y[n] | theta[movie[n]], sigma_y);
  }
}
";

# ╔═╡ 7eeb02b2-2742-d229-e915-a75b2f007cc4
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 2b9a1250-7397-4daa-c833-0a3a8b2cc865
if compare_stan
	using CmdStan
end

# ╔═╡ 77796921-98d8-214c-fdaf-b4148388c094
if compare_stan
	res_1 = compare_with_stan("ratings_1", stan_ratings_1, movie_data, post_1; seed = 1234)
	res_1.comparison
end

# ╔═╡ 98fadfcb-d7cb-5690-2589-ed9a5bc412ad
if compare_stan
	res_1_loop = compare_with_stan("ratings_1_loop", stan_ratings_1_loop, movie_data, post_1_loop; seed = 1234)
	res_1_loop.comparison
end

# ╔═╡ ca059721-74a2-2c5c-694d-a27dec8c27d2
if compare_stan
	stan_comparison = vcat(res_1.comparison, res_1_loop.comparison; cols = :union)
end

# ╔═╡ 7f8bb7cb-2b5f-1198-90d7-98abf64ac479
md"
###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another; the first run of a model includes Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`), and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable).
"

# ╔═╡ dfe565c7-37de-270d-f81b-00a1e8871110
if compare_stan
	stan_timing = DataFrame([res_1.timing, res_1_loop.timing])
end

# ╔═╡ Cell order:
# ╠═7ef4c83a-9ba6-232c-0d6c-93434d4e866a
# ╠═cacb3bd8-cc54-980f-9622-bec721d4cf11
# ╠═98c52f54-328c-111f-8026-01b6660376f6
# ╟─5c0ac5fc-9c75-3cd2-6d06-25904e3551e8
# ╟─8569e353-d4ee-3fcf-fe1f-7d605b8ebfb9
# ╠═956a6ed4-c255-7c4c-778a-02fd5d80fee9
# ╟─c4a64b99-1ba2-f6fd-a9b3-bab7b54e978f
# ╠═43ec0b66-05a1-93eb-3b49-4a05a88a2b1c
# ╠═bc4b5c9e-0df2-cced-cb75-443cc51f84f6
# ╠═712b59f2-82cb-aa3a-a6fa-b8c5b438b384
# ╟─84c49a14-a031-f344-bcf1-46edea455698
# ╠═eb145687-e7d8-4e1d-c924-8090f892ade6
# ╠═666be649-2f14-7144-5cc7-7f6ff70379c5
# ╟─9194537f-ce32-78ed-03b5-c93f0a3e820c
# ╠═e4d67aff-26c1-7261-6219-c81fdb30a750
# ╟─150963f1-6264-8b59-9b90-8f805e4503da
# ╠═08fcdd04-2d93-324e-4367-9ef4bcc1716a
# ╠═177e5676-4059-db85-da19-bdfbcfa63e9d
# ╟─e0291fbe-ff1d-353d-2dcb-643701b4bb3e
# ╟─1c5faacd-f993-cbb1-f049-efe4bd984eef
# ╠═be205649-a87a-6698-0532-4f43ba05f08a
# ╠═b573755f-d41d-6176-10ef-867e7af14d19
# ╠═7eeb02b2-2742-d229-e915-a75b2f007cc4
# ╠═2b9a1250-7397-4daa-c833-0a3a8b2cc865
# ╠═77796921-98d8-214c-fdaf-b4148388c094
# ╠═98fadfcb-d7cb-5690-2589-ed9a5bc412ad
# ╠═ca059721-74a2-2c5c-694d-a27dec8c27d2
# ╟─7f8bb7cb-2b5f-1198-90d7-98abf64ac479
# ╠═dfe565c7-37de-270d-f81b-00a1e8871110
