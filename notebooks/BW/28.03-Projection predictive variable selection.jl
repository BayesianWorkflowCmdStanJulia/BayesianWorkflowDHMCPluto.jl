### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ df9c6f85-1207-43fb-a46a-6543c9a86c83
using Pkg

# ╔═╡ c8ecc7c0-6402-4fac-b1c6-87e3b403d938
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ a789259e-f329-45d1-8135-ce7f0d365cab
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ ce5153d7-3c01-4f1d-bad7-9554c842e875
md" ## Chapter 28.5 - Models for regression coefficients and variable selection, student grades: projection predictive variable selection."

# ╔═╡ ea7a7d5a-98b5-487b-8bd7-88621b710900
md" ##### Set page layout for notebook."

# ╔═╡ 748d2821-57c5-4d87-9370-8cfb47c95af4
notebook_layout()

# ╔═╡ 262e353e-502c-4662-9f55-41e7c7cef2c2
md"""
The R2D2 models are the reference models. Projection predictive variable selection finds the smallest sets of predictors whose projected predictive distributions are close to that of the reference model, for the math and the Portuguese grades.

The Stan program of the CmdStan notebook is translated to a DynamicHMC.jl model (shown below the Stan code), fitted to both data sets; the Stan program itself runs only in the comparison section at the end of the notebook (`BWP_STAN=true`).
"""

# ╔═╡ fe575459-9f1c-4cf8-9ba1-64c64119a43d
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

# ╔═╡ 020bed4d-d96c-4f43-a83c-acb3adcae55f
# data for the Stan programs, with brms' default priors for the intercept and the residual scale
standata(d; kw...) = (N = length(d.y), K = size(d.X, 2), X = d.X, y = d.y, loc_alpha = median(d.y),
	scale_alpha = max(2.5, mad(d.y; normalize = true)), scale_sigma = max(2.5, mad(d.y; normalize = true)), kw...);

# ╔═╡ 2faa9386-15c3-4ccb-a430-a5b0dce769b7
r2d2_prior = (mean_R2 = 1 / 3, prec_R2 = 3.0, cons_D2 = 0.5);

# ╔═╡ bae8aa86-bfca-4a76-98e8-7b8b75d95d62
# Helpers, candidates for the support package:
# the normal log density of a vector without its constant term (as Stan's `~`); `dot(r, r)`
# keeps the automatic differentiation cheap (as in 12.03), and Stan's student_t_lpdf without
# its constant term
begin
	normal_lpdf_sum(y, mu, sigma::Real) = (r = y .- mu; -dot(r, r) / (2 * sigma^2) - length(y) * log(sigma))
	student_t_lpdf(x, nu, mu, s) = -(nu + 1) / 2 * log1p(((x - mu) / s)^2 / nu) - log(s)
end;

# ╔═╡ f76c6b55-eb0b-4d83-bd5e-36a2c9daada6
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

# ╔═╡ 7c0c3cee-23dc-4588-a398-4f6ae845dd68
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

# ╔═╡ 0e177015-b3f2-4972-9f1d-3b203cff7853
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

# ╔═╡ 80ef3fb2-85f9-48bb-9e20-b34cb1c68edf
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

# ╔═╡ d6771fc7-a39c-411d-b10e-1f4d215ece0a
md"
The book uses projpred. For a Gaussian reference model the projection of a posterior draw onto a submodel is the least squares fit of the submodel to that draw's linear predictor; the projected residual variance adds the mean squared difference to the reference residual variance. The functions below implement this with 400 thinned draws (projpred clusters the draws), forward search on the posterior mean fit, PSIS-LOO along the full-data search path, and a validated search with all leave-one-out folds (the book uses subsampling LOO with 50 folds and a difference estimator). The folds run one after another here; the CmdStan notebook runs them on Julia threads.
"

# ╔═╡ ec4c44d1-c0c4-438c-a2d4-4a0cdcb15131
begin
	# reference model: linear predictors M (N × S), residual scales, pointwise log-likelihoods and PSIS-LOO
	function reference(post, d; ndraws = 400)
		M = permutedims(post.alpha .+ Matrix(post[:, ["b.$k" for k in 1:size(d.X, 2)]]) * d.X')
		ll = ll_of(post, d)
		_, loos, _ = psisloo(ll)
		th = round.(Int, range(1, size(M, 2); length = ndraws))   # thinned draws used in the projections
		(; M, sigma = post.sigma, ll, loos, th, X = d.X, y = d.y)
	end
	# projection of the reference draws onto the submodel with the predictors vars, using the observations rows:
	# for a Gaussian model this is a least squares fit to each draw of the linear predictor
	function projection(ref, vars, rows = axes(ref.X, 1); cols = ref.th)
		Z = [ones(length(rows)) ref.X[rows, vars]]
		Mr = ref.M[rows, cols]
		beta = Z \ Mr
		sigma = sqrt.(ref.sigma[cols] .^ 2 .+ vec(mean(abs2, Mr .- Z * beta; dims = 1)))
		(; beta, sigma)
	end
	# forward search: add the predictor that brings the projection of the (weighted) mean fit closest to it
	function forward_search(ref, nmax, rows = axes(ref.X, 1); w = nothing)
		mu = w === nothing ? vec(mean(ref.M[rows, :]; dims = 2)) : ref.M[rows, ref.th] * w
		path = Int[]
		for _ in 1:nmax
			best, bj = Inf, 0
			for j in setdiff(axes(ref.X, 2), path)
				Z = [ones(length(rows)) ref.X[rows, [path; j]]]
				r = sum(abs2, mu .- Z * (Z \ mu))
				r < best && ((best, bj) = (r, j))
			end
			push!(path, bj)
		end
		path
	end
	function bb_R2(y, yhat; nb = 2000, rng = Xoshiro(1))
		e = y .- yhat
		map(1:nb) do _
			a = -log.(rand(rng, length(y))); a ./= sum(a)
			vw(v) = sum(a .* (v .- sum(a .* v)) .^ 2)
			1 - vw(e) / vw(y)
		end
	end
	summarize(k, name, dd, r2) = (size = k, predictor = name, elpd_diff = sum(dd), se = sqrt(length(dd) * var(dd)),
		R2 = mean(r2), R2_lo = quantile(r2, 0.05), R2_hi = quantile(r2, 0.95))
	# performance along the full-data search path, with PSIS-LOO of the projected draws (search not validated)
	function fast_varsel(ref, nmax)
		path = forward_search(ref, nmax)
		rows = map(0:nmax) do k
			vars = path[1:k]; p = projection(ref, vars)
			Z = [ones(length(ref.y)) ref.X[:, vars]]
			ll = permutedims(logpdf.(Normal.(Z * p.beta, permutedims(p.sigma)), ref.y))
			_, lo, _ = psisloo(ll)
			w, _ = psis_weights(ll)
			yhat = vec(sum(w .* (Z * p.beta)'; dims = 1))
			summarize(k, k == 0 ? "(Intercept)" : predictors[path[k]], lo .- ref.loos, bb_R2(ref.y, yhat))
		end
		(; path, table = DataFrame(rows))
	end
	# validated search: for each left-out observation, weight the reference draws with PSIS-LOO weights,
	# search and project without that observation, and predict it with the projected draws
	function loo_varsel(ref, nmax)
		N = length(ref.y)
		W, _ = psis_weights(ref.ll[ref.th, :])
		lpd = zeros(N, nmax + 1); yhat = zeros(N, nmax + 1); paths = Vector{Vector{Int}}(undef, N)
		for i in 1:N   # serially (the CmdStan notebook uses Threads.@threads)
			rows = setdiff(1:N, i); w = W[:, i]
			paths[i] = path = forward_search(ref, nmax, rows; w)
			for k in 0:nmax
				p = projection(ref, path[1:k], rows)
				m = p.beta' * [1; ref.X[i, path[1:k]]]
				lpd[i, k + 1] = log(sum(w .* pdf.(Normal.(m, p.sigma), ref.y[i])))
				yhat[i, k + 1] = sum(w .* m)
			end
		end
		path = forward_search(ref, nmax)
		rows = map(0:nmax) do k
			merge(summarize(k, k == 0 ? "(Intercept)" : predictors[path[k]], lpd[:, k + 1] .- ref.loos, bb_R2(ref.y, yhat[:, k + 1])),
				(same_path = k == 0 ? 1.0 : mean(q[1:k] == path[1:k] for q in paths),))
		end
		(; path, paths, table = DataFrame(rows))
	end
	# smallest size whose elpd difference to the reference is within one standard error of 0 (projpred's default)
	suggest_size(t) = t.size[findfirst(t.elpd_diff .+ t.se .>= 0)]
end;

# ╔═╡ 2d033238-3886-4220-80a9-73d2b2645f4b
function varsel_plot(vs, ref; title = "")
	t = vs.table
	ref_R2 = mean(bb_R2(ref.y, vec(sum(psis_weights(ref.ll)[1] .* ref.M'; dims = 1))))
	f = Figure(; size = (1000, 550))
	ax1 = Axis(f[1, 1]; title, ylabel = "elpd difference", xticks = (t.size, string.(t.size)))
	ax2 = Axis(f[2, 1]; ylabel = "R²", xlabel = "Submodel size (number of predictor terms)",
		xticks = (t.size, string.(t.size)))
	ax3 = Axis(f[2, 1]; xaxisposition = :top, xticks = (t.size, t.predictor), xticklabelrotation = pi / 4)
	hidespines!(ax3); hideydecorations!(ax3); linkxaxes!(ax2, ax3)
	z = 1.645
	hlines!(ax1, [0]; color = :red, linestyle = :dash)
	rangebars!(ax1, t.size, t.elpd_diff .- z .* t.se, t.elpd_diff .+ z .* t.se; color = :black)
	scatterlines!(ax1, t.size, t.elpd_diff; color = :black)
	hlines!(ax2, [ref_R2]; color = :red, linestyle = :dash)
	rangebars!(ax2, t.size, t.R2_lo, t.R2_hi; color = :black)
	scatterlines!(ax2, t.size, t.R2; color = :black)
	f
end;

# ╔═╡ ba042de1-e1fa-4737-9fea-def964743510
md" #### Math exam scores"

# ╔═╡ 99acf94b-d997-4f33-a08e-a1de97627461
begin
	m_m = StudentR2D2(standata(mat; r2d2_prior...))
	r_m = dhmc_sample(m_m, t_r2d2(26); rng = Xoshiro(1), ad = :ReverseDiff)
	post_m = student_post(m_m, r_m)
	ref_m = reference(post_m, mat)
	vs_m_fast = fast_varsel(ref_m, 26)
	predictors[vs_m_fast.path]
end

# ╔═╡ 0f53c173-9c14-437d-9362-6bdc26cdac54
varsel_plot(vs_m_fast, ref_m; title = "Math: full-data search, PSIS-LOO along the search path")

# ╔═╡ 0be0f167-e492-43d4-8917-bac4134fb0bb
md"
Figure 28.8: the order in which the predictors are added, the elpd difference to the reference model (90% intervals) and ``R^2``. Without validating the search, the estimates can go above the reference model. Ten or fewer predictors seem sufficient.
"

# ╔═╡ 1e9bc5d5-ca93-47f0-97d3-5eeadcf94d80
begin
	t_m = @elapsed vs_m = loo_varsel(ref_m, 10)
	(seconds = round(t_m; digits = 1), suggested_size = suggest_size(vs_m.table), full_data_suggestion = suggest_size(vs_m_fast.table))
end

# ╔═╡ 6b1cb6b3-ae05-425b-8c6a-512e4627469f
varsel_plot(vs_m, ref_m; title = "Math: validated search (all LOO folds)")

# ╔═╡ b4686ce5-b230-427b-bf86-042197ec4829
vs_m.table

# ╔═╡ 8d8def3c-b5e7-457a-949e-8c1397c632fa
md"
Figure 28.9: with a validated search, the performance estimates take the search into account. The column `same_path` gives the fraction of the leave-one-out searches that agree with the full-data search up to that size.

The dip at size 2 is a selection effect that only the validated search shows: `higher` is relevant because of the 18 students who do not want to continue to higher education. When one of them is left out, the search often picks another predictor second (13 of those 18 folds), and that student is then predicted poorly.

The book finds failures as the most relevant predictor and a suggested size of 4. In the data file of the book's repository, the course-related predictors (traveltime to absences) appear to be those of the Portuguese course, and the correlation between failures and the median math grade is only -0.17 (it is -0.37 in the original math data). Here mother's education comes first, and more predictors are needed.
"

# ╔═╡ 3e1689eb-66c5-4909-a461-a49cd8b5fe07
begin
	nsel_m = suggest_size(vs_m.table)
	proj_m = projection(ref_m, vs_m.path[1:nsel_m])
	let
		f = Figure(; size = (600, 60 + 45 * nsel_m))
		ax = Axis(f[1, 1]; xlabel = "Projected coefficient")
		areas!(ax, permutedims(proj_m.beta[2:end, :]), predictors[vs_m.path[1:nsel_m]])
		f
	end
end

# ╔═╡ ea44bba3-cb29-4667-a675-248f61114109
md"
Figure 28.10: projected marginal posteriors of the coefficients of the selected predictors.
"

# ╔═╡ 67687126-e9bc-454e-936b-4fad4f4c7b02
md" #### Portuguese exam scores"

# ╔═╡ b5a3fcfa-e5e6-489f-a255-7c3ceae4a86c
begin
	m_p = StudentR2D2(standata(por; r2d2_prior...))
	r_p = dhmc_sample(m_p, t_r2d2(26); rng = Xoshiro(1), ad = :ReverseDiff)
	post_p = student_post(m_p, r_p)
	ref_p = reference(post_p, por)
	r2_p = bb_R2(por.y, vec(sum(psis_weights(ref_p.ll)[1] .* ref_p.M'; dims = 1)))
	(bayes_R2 = round.([mean(post_p.R2), std(post_p.R2)]; digits = 2), bayes_R2_95 = round.(quantile(post_p.R2, [0.025, 0.975]); digits = 2),
	 loo_R2 = round.([mean(r2_p), std(r2_p)]; digits = 2), loo_R2_95 = round.(quantile(r2_p, [0.025, 0.975]); digits = 2))
end

# ╔═╡ 70071408-1d51-4be8-8225-b50033f225f1
md"
Book: Bayesian ``R^2`` 0.31 (0.04), 95% interval (0.23, 0.38); LOO-``R^2`` 0.27 (0.04), (0.20, 0.34).
"

# ╔═╡ ff1082af-693f-4a9b-a1d3-a6f00bc45bf0
let
	f = Figure(; size = (700, 650))
	ax = Axis(f[1, 1]; xlabel = "Coefficient")
	areas!(ax, Matrix(post_p[:, ["b.$k" for k in 1:26]]), predictors)
	xlims!(ax, -1.5, 1.5)
	f
end

# ╔═╡ c4d3a7c0-a63a-489e-b37c-cbe7584b2cd0
md"
Figure 28.11: marginal posteriors of the coefficients with the R2D2 prior, for the median Portuguese exam scores.
"

# ╔═╡ 86171bee-7082-4459-9331-02efcdf71e97
begin
	vs_p_fast = fast_varsel(ref_p, 26)
	varsel_plot(vs_p_fast, ref_p; title = "Portuguese: full-data search, PSIS-LOO along the search path")
end

# ╔═╡ 2e15eead-6e05-468a-9f39-730230a9e19f
md"
Figure 28.12: the full-data search for the Portuguese scores.
"

# ╔═╡ 0ee65b9b-9351-4876-ba90-0cab14d9abc3
begin
	t_p = @elapsed vs_p = loo_varsel(ref_p, 10)
	(seconds = round(t_p; digits = 1), suggested_size = suggest_size(vs_p.table), full_data_suggestion = suggest_size(vs_p_fast.table))
end

# ╔═╡ d45771dd-2b51-430b-afbb-8b2f8498e0a3
varsel_plot(vs_p, ref_p; title = "Portuguese: validated search (all LOO folds)")

# ╔═╡ b7a484d1-b9c1-41ea-89de-ee964b9a7de1
vs_p.table

# ╔═╡ 38dadfe0-f347-403e-9f3b-8288e558ebc5
md"
Figure 28.13: the validated search for the Portuguese scores. The book finds 7 predictors sufficient; the predictors selected for both subjects there are failures, Medu and schoolsup. Here the validated search suggests 8 (the full-data search 7, the CmdStan notebook 7): at size 7 the elpd difference is -6.0 (SE 5.1), just outside one standard error of the reference model, so this choice is borderline.
"

# ╔═╡ b44f7d14-6225-4654-86f7-292f2c845df6
begin
	nsel_p = suggest_size(vs_p.table)
	proj_p = projection(ref_p, vs_p.path[1:nsel_p])
	let
		f = Figure(; size = (600, 60 + 45 * nsel_p))
		ax = Axis(f[1, 1]; xlabel = "Projected coefficient")
		areas!(ax, permutedims(proj_p.beta[2:end, :]), predictors[vs_p.path[1:nsel_p]])
		f
	end
end

# ╔═╡ bd8a9f47-a4e0-4e2d-8d10-906b2410880b
md"
Figure 28.14: projected marginal posteriors of the coefficients of the selected predictors for the Portuguese scores. The projected posterior masses are all away from zero.
"

# ╔═╡ a895b892-3a3a-4c59-a7d0-5e995f5e5169
(math = predictors[vs_m.path[1:nsel_m]], portuguese = predictors[vs_p.path[1:nsel_p]],
 both = intersect(predictors[vs_m.path[1:nsel_m]], predictors[vs_p.path[1:nsel_p]]))

# ╔═╡ 6b428a71-d743-4d5b-8b78-b212c958f55c
md" ### Comparison with Stan.

###### The Stan program of the CmdStan notebook, run with CmdStan.jl for both data sets, and both posteriors side by side (parameters, the coefficients `b` and `R2`). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ ac697d4c-dfe2-4caf-be4f-1b9adc236e4c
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

# ╔═╡ 79bece85-7a37-4a4e-a281-68a3c6e52179
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 385f69cf-cb02-4496-b82a-dc8b441512d4
if compare_stan
	using CmdStan
end

# ╔═╡ 3beec758-d2ad-4686-b7b0-77080c133ae6
if compare_stan
	res_m = compare_with_stan("R2D2 math", stan_r2d2, m_m.d, post_m; seed = 1)
	res_p = compare_with_stan("R2D2 Portuguese", stan_r2d2, m_p.d, post_p; seed = 1)
	stan_comparison = vcat(res_m.comparison, res_p.comparison; cols = :union)
end

# ╔═╡ 82324109-9037-4006-9d82-f316c2108cb8
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of the model including Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel, generated quantities included), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable it built before)."

# ╔═╡ 399d8a40-fdc9-4536-9939-4eaaa92ebecd
if compare_stan
	stan_timing = DataFrame([res_m.timing, res_p.timing])
end

# ╔═╡ Cell order:
# ╠═df9c6f85-1207-43fb-a46a-6543c9a86c83
# ╠═c8ecc7c0-6402-4fac-b1c6-87e3b403d938
# ╠═a789259e-f329-45d1-8135-ce7f0d365cab
# ╟─ce5153d7-3c01-4f1d-bad7-9554c842e875
# ╟─ea7a7d5a-98b5-487b-8bd7-88621b710900
# ╠═748d2821-57c5-4d87-9370-8cfb47c95af4
# ╟─262e353e-502c-4662-9f55-41e7c7cef2c2
# ╠═fe575459-9f1c-4cf8-9ba1-64c64119a43d
# ╠═020bed4d-d96c-4f43-a83c-acb3adcae55f
# ╠═2faa9386-15c3-4ccb-a430-a5b0dce769b7
# ╠═bae8aa86-bfca-4a76-98e8-7b8b75d95d62
# ╟─f76c6b55-eb0b-4d83-bd5e-36a2c9daada6
# ╠═7c0c3cee-23dc-4588-a398-4f6ae845dd68
# ╠═0e177015-b3f2-4972-9f1d-3b203cff7853
# ╠═80ef3fb2-85f9-48bb-9e20-b34cb1c68edf
# ╟─d6771fc7-a39c-411d-b10e-1f4d215ece0a
# ╠═ec4c44d1-c0c4-438c-a2d4-4a0cdcb15131
# ╠═2d033238-3886-4220-80a9-73d2b2645f4b
# ╟─ba042de1-e1fa-4737-9fea-def964743510
# ╠═99acf94b-d997-4f33-a08e-a1de97627461
# ╠═0f53c173-9c14-437d-9362-6bdc26cdac54
# ╟─0be0f167-e492-43d4-8917-bac4134fb0bb
# ╠═1e9bc5d5-ca93-47f0-97d3-5eeadcf94d80
# ╠═6b1cb6b3-ae05-425b-8c6a-512e4627469f
# ╠═b4686ce5-b230-427b-bf86-042197ec4829
# ╟─8d8def3c-b5e7-457a-949e-8c1397c632fa
# ╠═3e1689eb-66c5-4909-a461-a49cd8b5fe07
# ╟─ea44bba3-cb29-4667-a675-248f61114109
# ╟─67687126-e9bc-454e-936b-4fad4f4c7b02
# ╠═b5a3fcfa-e5e6-489f-a255-7c3ceae4a86c
# ╟─70071408-1d51-4be8-8225-b50033f225f1
# ╠═ff1082af-693f-4a9b-a1d3-a6f00bc45bf0
# ╟─c4d3a7c0-a63a-489e-b37c-cbe7584b2cd0
# ╠═86171bee-7082-4459-9331-02efcdf71e97
# ╟─2e15eead-6e05-468a-9f39-730230a9e19f
# ╠═0ee65b9b-9351-4876-ba90-0cab14d9abc3
# ╠═d45771dd-2b51-430b-afbb-8b2f8498e0a3
# ╠═b7a484d1-b9c1-41ea-89de-ee964b9a7de1
# ╟─38dadfe0-f347-403e-9f3b-8288e558ebc5
# ╠═b44f7d14-6225-4654-86f7-292f2c845df6
# ╟─bd8a9f47-a4e0-4e2d-8d10-906b2410880b
# ╠═a895b892-3a3a-4c59-a7d0-5e995f5e5169
# ╟─6b428a71-d743-4d5b-8b78-b212c958f55c
# ╠═ac697d4c-dfe2-4caf-be4f-1b9adc236e4c
# ╠═79bece85-7a37-4a4e-a281-68a3c6e52179
# ╠═385f69cf-cb02-4496-b82a-dc8b441512d4
# ╠═3beec758-d2ad-4686-b7b0-77080c133ae6
# ╟─82324109-9037-4006-9d82-f316c2108cb8
# ╠═399d8a40-fdc9-4536-9939-4eaaa92ebecd
