### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ cf649436-ad17-1549-c254-129776d1b7b0
using Pkg

# ╔═╡ 80ba96c1-a3a7-8eaf-9909-4d9bf94ba940
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 6e53bdd3-54af-c5d2-dc31-be1e45e1664f
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 15a1320a-5247-0cf9-623a-f6bf9aa4fcad
md" ## Chapter 16.2 - Coding a series of models, simulated movie ratings: extending the model to J movies."

# ╔═╡ 340644e0-6a01-b5f8-2aaf-3ac3d53bf4ea
md" ##### Set page layout for notebook."

# ╔═╡ 190400ee-5908-e079-237b-2df4ff5750b4
notebook_layout()

# ╔═╡ a217cd9b-c520-74b2-7f6b-a8a287ba3775
md"""
Section 16.2 of the book (`ratings_2.stan`): 40 movies with between 0 and 100 ratings each, simulated with true popularities ``\theta_j \sim \text{normal}(3, 0.5)`` and rating noise ``\sigma_y = 2``, then a check of the fit against the true values (Figures 16.1 and 16.2).

The model is fitted with DynamicHMC.jl; the Stan program of the CmdStan notebook is shown with its translation and run at the end of the notebook, to compare the posteriors.
"""

# ╔═╡ 7a4e7a43-af7b-7299-f1fe-07e978e118e5
# true values against posterior medians with 50% (thick) and 95% (thin) intervals
function calibration_axis!(ax, draws::AbstractMatrix, truth; groups = nothing, markers = (:circle, :circle), labels = nothing)
	q = [quantile(draws[:, j], p) for j in axes(draws, 2), p in (0.025, 0.25, 0.5, 0.75, 0.975)]
	lo, hi = extrema([vec(q[:, [1, 5]]); truth])
	lines!(ax, [lo, hi], [lo, hi]; color = :grey)
	for j in eachindex(truth)
		lines!(ax, [q[j, 2], q[j, 4]], [truth[j], truth[j]]; color = :black, linewidth = 2)
		lines!(ax, [q[j, 1], q[j, 5]], [truth[j], truth[j]]; color = :black, linewidth = 0.5)
	end
	if groups === nothing
		scatter!(ax, q[:, 3], truth; color = :black, markersize = 6)
	else
		for (g, m, l) in zip((false, true), markers, labels)
			idx = groups .== g
			scatter!(ax, q[idx, 3], truth[idx]; marker = m, color = g ? :black : :white, strokecolor = :black, strokewidth = 1, markersize = 8, label = l)
		end
		axislegend(ax; position = :rb, framevisible = false)
	end
	ax
end;

# ╔═╡ f8adbb33-c26a-f306-41ec-2a2ed0228e3c
coverage(draws, truth) = (cover_50 = mean([quantile(draws[:, j], 0.25) <= truth[j] <= quantile(draws[:, j], 0.75) for j in eachindex(truth)]),
	cover_95 = mean([quantile(draws[:, j], 0.025) <= truth[j] <= quantile(draws[:, j], 0.975) for j in eachindex(truth)]));

# ╔═╡ 05be2235-eca8-61f2-99cf-666b90c9a25e
# Helper (as in notebook 12.03): the normal log density of a vector, up to a constant
# (as Stan's `~` statement); `dot(r, r)` keeps the automatic differentiation cheap.
normal_lpdf_sum(y, mu, sigma::Real) = (r = y .- mu; -dot(r, r) / (2 * sigma^2) - length(y) * log(sigma));

# ╔═╡ abfa0326-121a-66f0-c13a-837576c72881
begin
	rng = Xoshiro(1234)
	J = 40
	N_ratings = rand(rng, 0:100, J)
	movie = vcat([fill(j, N_ratings[j]) for j in 1:J]...)
	theta = 3.0 .+ 0.5 .* randn(rng, J)
	y = theta[movie] .+ 2.0 .* randn(rng, length(movie))
	movie_data = (N = length(y), y = y, J = J, movie = movie)
	(N = length(y), movies_without_ratings = count(==(0), N_ratings))
end

# ╔═╡ 61cf8d68-7f2b-f507-4233-ee0c4383560b
md"""
###### The Stan program (`ratings_2`):
```stan
data {
  int N;
  vector[N] y;
  int J;
  array[N] int<lower=1, upper=J> movie;
}
parameters {
  vector<lower=0, upper=5>[J] theta;
  real<lower=0> sigma_y;
}
model {
  theta ~ normal(3, 1);
  sigma_y ~ normal(0, 2.5);
  y ~ normal(theta[movie], sigma_y);
}
```
###### The DynamicHMC translation, as in 16.01: the bounds of `theta` become `as(Real, 0, 5)`, and `J` sets the length of `theta` in the transformation. A movie without ratings keeps its (truncated) prior.
"""

# ╔═╡ fcfdc202-5df1-f09c-6cb5-4341ed354109
begin
	struct Ratings
		y::Vector{Float64}
		movie::Vector{Int}
	end
	(m::Ratings)(θ) = sum(t -> logpdf(Normal(3, 1), t), θ.theta) + logpdf(Normal(0, 2.5), θ.sigma_y) +
		normal_lpdf_sum(m.y, θ.theta[m.movie], θ.sigma_y)
	t_ratings(J) = as((theta = as(Vector, as(Real, 0, 5), J), sigma_y = asℝ₊))
end;

# ╔═╡ 52549673-4cd0-2b6f-4c63-3f0b196072f4
begin
	r_2 = dhmc_sample(Ratings(y, movie), t_ratings(J); rng = Xoshiro(1234))
	post_2 = posterior_df(r_2)
	theta_post = Matrix(post_2[:, ["theta.$j" for j in 1:J]])
	merge((Mean = mean(post_2.sigma_y), R_hat = rhat(draws_matrix(r_2, "sigma_y"))), coverage(theta_post, theta))
end

# ╔═╡ b490c7bc-10b5-3ef1-4cd0-1bc77ac439c2
tree_summary(r_2)

# ╔═╡ b6907ba8-d19d-1d4b-90c4-9235f562612d
md" #### Figure 16.1: true values against posterior medians, 50% and 95% intervals."

# ╔═╡ 362699c5-b27e-6fdd-9204-3012f513ad6d
let
	f = Figure(; size = (520, 500))
	ax = Axis(f[1, 1]; xlabel = "Posterior median, 50%, and 95% interval", ylabel = "True parameter value",
		title = "Comparing parameters θⱼ to their posterior inferences", aspect = 1)
	calibration_axis!(ax, theta_post, theta)
	f
end

# ╔═╡ 67efaa10-1239-64ba-0fb0-5e57fe71bf01
md"
Roughly half the 50% intervals and 95% of the 95% intervals contain the true values, as they should (the fractions are above).
"

# ╔═╡ c7c4bb39-73b4-e5af-26bf-c255ac84b9a7
md" #### Figure 16.2: posterior uncertainty against the number of ratings."

# ╔═╡ dd388ed0-be40-be8c-9a6c-af2ecddd7d4f
let
	width = [quantile(theta_post[:, j], 0.75) - quantile(theta_post[:, j], 0.25) for j in 1:J]
	f = Figure(; size = (650, 400))
	ax = Axis(f[1, 1]; xlabel = "Number of ratings", ylabel = "Width of 50% posterior interval",
		title = "Where you have more data, you have less uncertainty")
	scatter!(ax, N_ratings, width; color = :black)
	ylims!(ax, 0, nothing)
	f
end

# ╔═╡ 70be2757-182b-4437-d22f-ce5aa59e701a
md"
Movies without ratings have the width of the prior (truncated to ``[0, 5]``); the width falls roughly as ``1/\sqrt{n}``.
"

# ╔═╡ c9093a39-79ef-fb57-6d94-02f4dda1129f
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl, and both posteriors side by side. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ fa83a84b-c525-ebbe-5a6a-1e3143a539b8
stan_ratings_2 = "
data {
  int N;
  vector[N] y;
  int J;
  array[N] int<lower=1, upper=J> movie;
}
parameters {
  vector<lower=0, upper=5>[J] theta;
  real<lower=0> sigma_y;
}
model {
  theta ~ normal(3, 1);
  sigma_y ~ normal(0, 2.5);
  y ~ normal(theta[movie], sigma_y);
}
";

# ╔═╡ d723bae9-ef68-c640-8df0-83f6aca43b94
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ ceabd9db-bb46-fca5-f0f7-524c7b52e780
if compare_stan
	using CmdStan
end

# ╔═╡ ed5b5a44-a160-5186-4b5a-de47fc0daa6d
if compare_stan
	res_2 = compare_with_stan("ratings_2", stan_ratings_2, movie_data, post_2; seed = 1234)
	res_2.comparison
end

# ╔═╡ cbddc2cd-f94e-9047-1d05-32f33d0c1d39
if compare_stan
	stan_comparison = vcat(res_2.comparison; cols = :union)
end

# ╔═╡ 838ed2b8-becc-aae7-7d77-602b4bee9a7d
md"
###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another; the first run of a model includes Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`), and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable).
"

# ╔═╡ f9660b07-2bfb-fa1b-a270-b9da90c863bc
if compare_stan
	stan_timing = DataFrame([res_2.timing])
end

# ╔═╡ Cell order:
# ╠═cf649436-ad17-1549-c254-129776d1b7b0
# ╠═80ba96c1-a3a7-8eaf-9909-4d9bf94ba940
# ╠═6e53bdd3-54af-c5d2-dc31-be1e45e1664f
# ╟─15a1320a-5247-0cf9-623a-f6bf9aa4fcad
# ╟─340644e0-6a01-b5f8-2aaf-3ac3d53bf4ea
# ╠═190400ee-5908-e079-237b-2df4ff5750b4
# ╟─a217cd9b-c520-74b2-7f6b-a8a287ba3775
# ╠═7a4e7a43-af7b-7299-f1fe-07e978e118e5
# ╠═f8adbb33-c26a-f306-41ec-2a2ed0228e3c
# ╠═05be2235-eca8-61f2-99cf-666b90c9a25e
# ╠═abfa0326-121a-66f0-c13a-837576c72881
# ╟─61cf8d68-7f2b-f507-4233-ee0c4383560b
# ╠═fcfdc202-5df1-f09c-6cb5-4341ed354109
# ╠═52549673-4cd0-2b6f-4c63-3f0b196072f4
# ╠═b490c7bc-10b5-3ef1-4cd0-1bc77ac439c2
# ╟─b6907ba8-d19d-1d4b-90c4-9235f562612d
# ╠═362699c5-b27e-6fdd-9204-3012f513ad6d
# ╟─67efaa10-1239-64ba-0fb0-5e57fe71bf01
# ╟─c7c4bb39-73b4-e5af-26bf-c255ac84b9a7
# ╠═dd388ed0-be40-be8c-9a6c-af2ecddd7d4f
# ╟─70be2757-182b-4437-d22f-ce5aa59e701a
# ╟─c9093a39-79ef-fb57-6d94-02f4dda1129f
# ╠═fa83a84b-c525-ebbe-5a6a-1e3143a539b8
# ╠═d723bae9-ef68-c640-8df0-83f6aca43b94
# ╠═ceabd9db-bb46-fca5-f0f7-524c7b52e780
# ╠═ed5b5a44-a160-5186-4b5a-de47fc0daa6d
# ╠═cbddc2cd-f94e-9047-1d05-32f33d0c1d39
# ╟─838ed2b8-becc-aae7-7d77-602b4bee9a7d
# ╠═f9660b07-2bfb-fa1b-a270-b9da90c863bc
