### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ cf732c61-167c-4b69-a930-015ff4aba9d1
using Pkg

# ╔═╡ a078f60f-a1ef-45b9-bb2e-1a737aead998
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ f763e520-5a04-4721-9064-03caacae7d72
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ ce0035a9-9310-44d8-8d1f-852bde17177e
md" ## Chapter 28.3-28.4 - Models for regression coefficients and variable selection, student grades: marginal posteriors and model checking."

# ╔═╡ 172761c5-4f7f-4633-a2ac-77e86179c6ae
md" ##### Set page layout for notebook."

# ╔═╡ efb06feb-ebf8-4c57-85e8-1d2255f20693
notebook_layout()

# ╔═╡ 45fab8f8-4487-40fc-afdf-727f6a10e703
md"""
The model with the R2D2 prior for the median math exam scores: marginal posteriors of the coefficients, the joint posterior of two nearly collinear coefficients, and posterior predictive checks.

The Stan program of the CmdStan notebook is translated to a DynamicHMC.jl model (shown below the Stan code); the Stan program itself runs only in the comparison section at the end of the notebook (`BWP_STAN=true`).
"""

# ╔═╡ 404879b4-bff7-4257-84d2-5d0f308e559c
begin
	predictors = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu", "traveltime",
		"studytime", "failures", "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet",
		"romantic", "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences"]
	student = CSV.read(bw_datadir("student", "student-merged-all.csv"), DataFrame; missingstring = "NA")
	# median of the (up to 3) exam grades of a subject, a grade of 0 means the exam was not taken;
	# students with a missing predictor are dropped; the predictors are standardized
	function grades(subject)
		G = Matrix{Union{Missing, Float64}}(student[:, ["G$(k)$subject" for k in 1:3]])
		G[coalesce.(G .== 0, false)] .= missing
		g = [all(ismissing, r) ? NaN : median(skipmissing(r)) for r in eachrow(G)]
		keep = isfinite.(g) .& [all(!ismissing, r) for r in eachrow(student[:, predictors])]
		X = Float64.(Matrix(student[keep, predictors]))
		(y = g[keep], X = (X .- mean(X; dims = 1)) ./ std(X; dims = 1))
	end
	mat = grades("mat")
	por = grades("por")
	(n_math = length(mat.y), n_portuguese = length(por.y), sd_math = std(mat.y), sd_portuguese = std(por.y))
end

# ╔═╡ 90b16a25-32e5-4d18-b785-5bf573f065d9
# data for the Stan programs, with brms' default priors for the intercept and the residual scale
standata(d; kw...) = (N = length(d.y), K = size(d.X, 2), X = d.X, y = d.y, loc_alpha = median(d.y),
	scale_alpha = max(2.5, mad(d.y; normalize = true)), scale_sigma = max(2.5, mad(d.y; normalize = true)), kw...);

# ╔═╡ b036db12-eb23-46d6-bf83-c94a6dbf8255
r2d2_prior = (mean_R2 = 1 / 3, prec_R2 = 3.0, cons_D2 = 0.5);

# ╔═╡ 7d361c00-4a60-4bf5-a0fc-99c3e6b3f856
# Helpers, candidates for the support package:
# the normal log density of a vector without its constant term (as Stan's `~`); `dot(r, r)`
# keeps the automatic differentiation cheap (as in 12.03), and Stan's student_t_lpdf without
# its constant term
begin
	normal_lpdf_sum(y, mu, sigma::Real) = (r = y .- mu; -dot(r, r) / (2 * sigma^2) - length(y) * log(sigma))
	student_t_lpdf(x, nu, mu, s) = -(nu + 1) / 2 * log1p(((x - mu) / s)^2 / nu) - log(s)
end;

# ╔═╡ e1a7bb94-4f6f-4bd6-9a5c-b10c64d1cf1b
md"""###### The Stan program of the CmdStan notebook (`stan_r2d2`):
```stan
// linear regression with the R2D2 prior (as brms' R2D2(), for standardized predictors)
data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  vector[N] y;
  real<lower=0, upper=1> mean_R2;
  real<lower=0> prec_R2;
  real<lower=0> cons_D2;
  real loc_alpha;
  real<lower=0> scale_alpha;
  real<lower=0> scale_sigma;
}
parameters {
  real alpha;
  vector[K] z;
  real<lower=0, upper=1> R2_prior;   // the R2 of the prior, R2 / (1 - R2) = tau2 / sigma2
  simplex[K] phi;
  real<lower=0> sigma;
}
transformed parameters {
  vector[K] b = z .* sqrt(phi * R2_prior / (1 - R2_prior)) * sigma;
}
model {
  alpha ~ student_t(3, loc_alpha, scale_alpha);
  z ~ std_normal();
  R2_prior ~ beta(mean_R2 * prec_R2, (1 - mean_R2) * prec_R2);
  phi ~ dirichlet(rep_vector(cons_D2, K));
  sigma ~ student_t(3, 0, scale_sigma);
  y ~ normal_id_glm(X, alpha, b, sigma);
}
generated quantities {
  vector[N] log_lik;
  real R2;
  {
    vector[N] mu = alpha + X * b;
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | mu[n], sigma);
    R2 = variance(mu) / (variance(mu) + square(sigma));
  }
}
```
###### The DynamicHMC translation (as in 28.01): the struct holds the data NamedTuple that is also passed to Stan (`standata`), the normal log density of `y` replaces `normal_id_glm`, and `coefs(m, θ)` is the transformed parameter `b`. `simplex[K] phi` is `UnitSimplex(K)` and `R2_prior` (between 0 and 1) is `as𝕀`; the Dirichlet log density is ``(c - 1) \sum_k \log \phi_k`` up to a constant. 54 parameters, sampled with `ad = :ReverseDiff`."""

# ╔═╡ d63da476-9844-4e26-9249-8164ddbaa244
begin
	struct StudentR2D2{D}
		d::D
	end
	coefs(m::StudentR2D2, θ) = θ.z .* sqrt.(θ.phi .* (θ.R2_prior / (1 - θ.R2_prior))) .* θ.sigma
	function (m::StudentR2D2)(θ)
		(; alpha, z, R2_prior, phi, sigma) = θ
		d = m.d
		b = coefs(m, θ)
		student_t_lpdf(alpha, 3, d.loc_alpha, d.scale_alpha) - dot(z, z) / 2 +
			logpdf(Beta(d.mean_R2 * d.prec_R2, (1 - d.mean_R2) * d.prec_R2), R2_prior) +
			(d.cons_D2 - 1) * sum(log, phi) +
			student_t_lpdf(sigma, 3, 0, d.scale_sigma) + normal_lpdf_sum(d.y, alpha .+ d.X * b, sigma)
	end
	t_r2d2(K) = as((alpha = asℝ, z = as(Array, K), R2_prior = as𝕀, phi = UnitSimplex(K), sigma = asℝ₊))
end;

# ╔═╡ 282776b3-cda1-491e-9ed8-cbef275028e9
# Stan's generated quantities: the coefficients `b` (a transformed parameter) and `R2`, added to
# the draws; `mu_of` and `ll_of` give the linear predictor and `log_lik` (draws × observations)
begin
	mu_of(post, X) = post.alpha .+ Matrix(post[:, ["b.$k" for k in 1:size(X, 2)]]) * X'
	ll_of(post, d) = logpdf.(Normal.(mu_of(post, d.X), post.sigma), permutedims(d.y))
	function student_post(m, r)
		post = posterior_df(r)
		B = pointwise_loglik(θ -> coefs(m, θ), r)   # draws × K, in the order of posterior_df
		for k in axes(B, 2)
			post[!, "b.$k"] = B[:, k]
		end
		mu = mu_of(post, m.d.X)
		v = vec(var(mu; dims = 2))
		post.R2 = v ./ (v .+ post.sigma .^ 2)
		post
	end
	# the number of divergent transitions of all chains (as in 04)
	divergences(r::DHMCResult) = count(ts -> DynamicHMC.is_divergent(ts.termination),
		reduce(vcat, [c.tree_statistics for c in r.chains]))
end;

# ╔═╡ 4a887139-c563-4efc-9a84-a5b80e700bb8
begin
	m_m = StudentR2D2(standata(mat; r2d2_prior...))
	r_m = dhmc_sample(m_m, t_r2d2(26); rng = Xoshiro(1), ad = :ReverseDiff)
	post_m = student_post(m_m, r_m)
	B_m = Matrix(post_m[:, ["b.$k" for k in 1:26]])
	mu_m = post_m.alpha .+ B_m * mat.X'
	ll_m = ll_of(post_m, mat)
	(bayes_R2 = round(mean(post_m.R2); digits = 2), divergent = divergences(r_m))
end

# ╔═╡ eb41fbfc-eae3-4dc6-a5b5-989e6fa484e2
md" ### 28.3 Marginal posteriors."

# ╔═╡ f774d6a0-4a29-4be2-93af-637026e8c739
# marginal posteriors as densities scaled to the same height, as bayesplot's mcmc_areas (98% outer range)
function areas!(ax, draws::AbstractMatrix, names; prob = 0.5, prob_outer = 0.98)
	n = length(names)
	for (j, v) in enumerate(eachcol(draws))
		lo, hi = quantile(v, [(1 - prob_outer) / 2, (1 + prob_outer) / 2])
		k = kde(v)
		x = range(lo, hi; length = 200); dens = pdf(k, x); dens ./= maximum(dens) / 0.9
		base = n - j + 1
		band!(ax, x, fill(base, length(x)), base .+ dens; color = (:lightblue, 0.6))
		lines!(ax, x, base .+ dens; color = :steelblue)
		mi = median(v); lines!(ax, [mi, mi], [base, base + pdf(k, mi) / (maximum(pdf(k, x)) / 0.9)]; color = :darkblue)
	end
	vlines!(ax, [0]; color = :grey, linestyle = :dash)
	ax.yticks = (n:-1:1, names)
	ax
end;

# ╔═╡ af8e81e0-3b7d-4c40-b965-f0b3c7843994
let
	f = Figure(; size = (700, 650))
	ax = Axis(f[1, 1]; xlabel = "Coefficient")
	areas!(ax, B_m, predictors)
	xlims!(ax, -1.5, 1.5)
	f
end

# ╔═╡ 01762372-3967-4998-8c4b-e85a2da77b03
md"
Figure 28.4: marginal posteriors of the coefficients with the R2D2 prior. Many are shrunk toward 0.
"

# ╔═╡ 52918550-56ce-4680-a18d-6f723160050b
let
	f = Figure(; size = (450, 400))
	ax = Axis(f[1, 1]; xlabel = "Medu", ylabel = "Fedu")
	scatter!(ax, post_m[:, "b.7"], post_m[:, "b.8"]; color = (:black, 0.2), markersize = 3)
	vlines!(ax, [0]; color = :grey); hlines!(ax, [0]; color = :grey)
	f
end

# ╔═╡ 1b923107-9f98-4c41-b755-d9a9a0f1ee01
(posterior_correlation = round(cor(post_m[:, "b.7"], post_m[:, "b.8"]); digits = 2),
 correlation_Medu_Fedu = round(cor(mat.X[:, 7], mat.X[:, 8]); digits = 2),
 Pr_both_below_0_1 = mean(abs.(post_m[:, "b.7"]) .< 0.1 .&& abs.(post_m[:, "b.8"]) .< 0.1))

# ╔═╡ 9ad95bba-3957-467c-a843-5994ac3536b5
md"
Figure 28.5: posterior draws of the coefficients of mother's and father's education. The marginals overlap 0, but jointly there is little mass near (0, 0), because the two predictors are correlated.
"

# ╔═╡ 9a611ebe-ba60-45b7-8d7f-22b6c8f2c304
md" ### 28.4 Model checking."

# ╔═╡ 29237d48-fe59-40f1-9ca8-f3e42ecfea3e
function pit_ecdf!(ax, pit; difference = false, prob = 0.95)
	z, lo, hi = pit_ecdf_band(length(pit); prob)
	F = [mean(pit .<= zi) for zi in z]
	off = difference ? z : zero(z)
	band!(ax, z, lo .- off, hi .- off; color = (:grey, 0.3))
	difference ? hlines!(ax, [0]; color = :black, linestyle = :dash) :
		lines!(ax, [0, 1], [0, 1]; color = :black, linestyle = :dash)
	lines!(ax, z, F .- off; color = all(lo .<= F .<= hi) ? :blue : :red, linewidth = 2)
	all(lo .<= F .<= hi)
end;

# ╔═╡ 6a735a91-d4eb-4c8c-b41d-f711a4211455
begin
	yrep_m = let rng = Xoshiro(1)
		mu_m .+ post_m.sigma .* randn(rng, size(mu_m))
	end
	pit_m = loo_pit(yrep_m, mat.y, ll_m)
	(Pr_yrep_above_20 = round(mean(yrep_m .> 20); digits = 4), max_y = maximum(mat.y))
end

# ╔═╡ 9172067d-185e-4207-ba1a-af5ff3a33c03
let
	f = Figure(; size = (1000, 350))
	ax = Axis(f[1, 1]; title = "a) y and 5 draws of y_rep", xlabel = "Median math exam score")
	bins = range(0, 26; step = 1)
	hist!(ax, mat.y; bins, color = (:black, 0.6), label = "y")
	for s in 1:5
		stephist!(ax, yrep_m[s * 800, :]; bins, color = (:steelblue, 0.8), label = s == 1 ? "y_rep" : nothing)
	end
	vlines!(ax, [20]; color = :red, linestyle = :dash)
	axislegend(ax; position = :lt)
	ax2 = Axis(f[1, 2]; title = "b) LOO-PIT ECDF difference", xlabel = "LOO-PIT")
	pit_ecdf!(ax2, pit_m; difference = true)
	f
end

# ╔═╡ 5233cb00-9d04-4fe6-a3ff-c363dd71c940
md"
Figure 28.6: (a) draws from the posterior predictive distribution can exceed the maximum score of 20; (b) the LOO-PIT ECDF difference plot (95% simultaneous band) shows the normal model is otherwise approximately calibrated. The book uses the Pareto smoothed POT test of bayesplot (p = 0.27); here the band of `pit_ecdf_band` is used.
"

# ╔═╡ 5a4a15a9-c069-4118-886f-a857cb82e753
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl, and both posteriors side by side (parameters, the coefficients `b` and `R2`). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 5fd20a86-44de-4fce-90d1-a95ad0b2db49
stan_r2d2 = "
// linear regression with the R2D2 prior (as brms' R2D2(), for standardized predictors)
data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  vector[N] y;
  real<lower=0, upper=1> mean_R2;
  real<lower=0> prec_R2;
  real<lower=0> cons_D2;
  real loc_alpha;
  real<lower=0> scale_alpha;
  real<lower=0> scale_sigma;
}
parameters {
  real alpha;
  vector[K] z;
  real<lower=0, upper=1> R2_prior;   // the R2 of the prior, R2 / (1 - R2) = tau2 / sigma2
  simplex[K] phi;
  real<lower=0> sigma;
}
transformed parameters {
  vector[K] b = z .* sqrt(phi * R2_prior / (1 - R2_prior)) * sigma;
}
model {
  alpha ~ student_t(3, loc_alpha, scale_alpha);
  z ~ std_normal();
  R2_prior ~ beta(mean_R2 * prec_R2, (1 - mean_R2) * prec_R2);
  phi ~ dirichlet(rep_vector(cons_D2, K));
  sigma ~ student_t(3, 0, scale_sigma);
  y ~ normal_id_glm(X, alpha, b, sigma);
}
generated quantities {
  vector[N] log_lik;
  real R2;
  {
    vector[N] mu = alpha + X * b;
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | mu[n], sigma);
    R2 = variance(mu) / (variance(mu) + square(sigma));
  }
}
";

# ╔═╡ 6da2112e-311c-46b0-81f9-390726463806
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 9c77f204-7561-4280-98e2-744623e47ffd
if compare_stan
	using CmdStan
end

# ╔═╡ a6a4801a-3cf8-40e6-9b1f-1a296300146c
if compare_stan
	res_m = compare_with_stan("R2D2 math", stan_r2d2, m_m.d, post_m; seed = 1)
	stan_comparison = res_m.comparison
end

# ╔═╡ 10f6f64b-9d2f-4205-b155-ba858a0c008b
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, including Julia's compilation of the model), `stan_s` the CmdStan run (4 chains in parallel, generated quantities included), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable it built before)."

# ╔═╡ 8e50af6f-6d82-49a3-8713-a1cae74ff5cb
if compare_stan
	stan_timing = DataFrame([res_m.timing])
end

# ╔═╡ Cell order:
# ╠═cf732c61-167c-4b69-a930-015ff4aba9d1
# ╠═a078f60f-a1ef-45b9-bb2e-1a737aead998
# ╠═f763e520-5a04-4721-9064-03caacae7d72
# ╟─ce0035a9-9310-44d8-8d1f-852bde17177e
# ╟─172761c5-4f7f-4633-a2ac-77e86179c6ae
# ╠═efb06feb-ebf8-4c57-85e8-1d2255f20693
# ╟─45fab8f8-4487-40fc-afdf-727f6a10e703
# ╠═404879b4-bff7-4257-84d2-5d0f308e559c
# ╠═90b16a25-32e5-4d18-b785-5bf573f065d9
# ╠═b036db12-eb23-46d6-bf83-c94a6dbf8255
# ╠═7d361c00-4a60-4bf5-a0fc-99c3e6b3f856
# ╟─e1a7bb94-4f6f-4bd6-9a5c-b10c64d1cf1b
# ╠═d63da476-9844-4e26-9249-8164ddbaa244
# ╠═282776b3-cda1-491e-9ed8-cbef275028e9
# ╠═4a887139-c563-4efc-9a84-a5b80e700bb8
# ╟─eb41fbfc-eae3-4dc6-a5b5-989e6fa484e2
# ╠═f774d6a0-4a29-4be2-93af-637026e8c739
# ╠═af8e81e0-3b7d-4c40-b965-f0b3c7843994
# ╟─01762372-3967-4998-8c4b-e85a2da77b03
# ╠═52918550-56ce-4680-a18d-6f723160050b
# ╠═1b923107-9f98-4c41-b755-d9a9a0f1ee01
# ╟─9ad95bba-3957-467c-a843-5994ac3536b5
# ╟─9a611ebe-ba60-45b7-8d7f-22b6c8f2c304
# ╠═29237d48-fe59-40f1-9ca8-f3e42ecfea3e
# ╠═6a735a91-d4eb-4c8c-b41d-f711a4211455
# ╠═9172067d-185e-4207-ba1a-af5ff3a33c03
# ╟─5233cb00-9d04-4fe6-a3ff-c363dd71c940
# ╟─5a4a15a9-c069-4118-886f-a857cb82e753
# ╠═5fd20a86-44de-4fce-90d1-a95ad0b2db49
# ╠═6da2112e-311c-46b0-81f9-390726463806
# ╠═9c77f204-7561-4280-98e2-744623e47ffd
# ╠═a6a4801a-3cf8-40e6-9b1f-1a296300146c
# ╟─10f6f64b-9d2f-4205-b155-ba858a0c008b
# ╠═8e50af6f-6d82-49a3-8713-a1cae74ff5cb
