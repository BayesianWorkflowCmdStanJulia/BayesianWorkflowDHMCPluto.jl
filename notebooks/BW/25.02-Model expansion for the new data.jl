### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 858246fb-a485-425a-9135-66396b820280
using Pkg

# ╔═╡ ea46f924-3d2e-4955-9f04-42cc3f6fc687
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ f55c5f93-101f-48ba-95c8-32703ead4d4c
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport

	# L-BFGS for the initial values (in place of Stan's Pathfinder)
	using Optim
	const FD = BayesianWorkflowDHMCPlutoSupport.ForwardDiff
end

# ╔═╡ fe12ad92-07a0-47f4-81e3-0a4a1366c350
md" ## Chapter 25.4-25.5 - Model building and expansion, golf putting: how hard the ball is hit, and a fudge factor."

# ╔═╡ 6e24340f-f7e7-406e-b4f3-6229b1a05251
md" ##### Set page layout for notebook."

# ╔═╡ 5143816d-33d5-4ed8-8f9d-40b0f1d9d4b3
notebook_layout()

# ╔═╡ 4bb9cab9-43be-43d9-8bd8-3ed87b848662
md"""
Sections 25.4 and 25.5 of the book: the geometric model with a second parameter for the control over distance (Broadie 2018), fit to the new data with more than 600,000 putts; the problems caused by the huge counts at short distances, fixed with an error term; integrated PSIS-LOO; and a simpler model with a constant probability of botching the shot.

The Stan programs of the CmdStan notebook are translated to DynamicHMC.jl models (each shown below its Stan code); the Stan programs themselves run only in the comparison section at the end of the notebook (`BWP_STAN=true`). Several models need good initial values, which the book (and the CmdStan notebook) get from Pathfinder. Pathfinder has no DynamicHMC counterpart in this project; here the initial values come from L-BFGS optimizations (Optim.jl) from several random starting points (see `optim_init` below), and the Stan runs of the comparison section start at the same values.
"""

# ╔═╡ d653e3f7-2c1a-434d-afe3-bcd40806e864
begin
	read_golf(file) = CSV.read(bw_datadir("golf", file), DataFrame; header = 3, delim = ' ', ignorerepeated = true)
	golf = read_golf("golf_data.txt")
	golf_new = read_golf("golf_data_new.txt")
	r, R = (1.68 / 2) / 12, (4.25 / 2) / 12     # radii of ball and hole in feet
	golf_data = (J = nrow(golf), x = Float64.(golf.x), n = golf.n, y = golf.y, r = r, R = R)
	golf_new_data = (J = nrow(golf_new), x = golf_new.x, n = golf_new.n, y = golf_new.y, r = r, R = R,
		overshot = 1.0, distance_tolerance = 3.0)
	(old = nrow(golf), new = nrow(golf_new), new_putts = sum(golf_new.n))
end

# ╔═╡ f9abbffc-79d3-44bc-b9fa-da968385d77e
begin
	# mean, sd, R-hat and bulk ESS of the draws of `vars` (columns computed from the draws included)
	gsummary(post, vars) = filter(row -> row.parameters in vars, dhmc_summary(post))
	p_angle(x, sigma_angle) = 2 * cdf(Normal(), asin((R - r) / x) / sigma_angle) - 1
	p_distance(x, sigma_distance, tol, over) =
		cdf(Normal(), (tol - over) / ((x + over) * sigma_distance)) - cdf(Normal(), -over / ((x + over) * sigma_distance))
	# data with ± 1 se bars
	function golf_points!(ax, d; color = :black)
		p = d.y ./ d.n
		rangebars!(ax, d.x, p .- sqrt.(p .* (1 .- p) ./ d.n), p .+ sqrt.(p .* (1 .- p) ./ d.n); color)
		scatter!(ax, d.x, p; color, markersize = 6)
		ax
	end
	golf_axis(f; title = "", xmax = 21) = Axis(f; title, xlabel = "Distance from hole (feet)", ylabel = "Probability of success",
		limits = ((0, xmax), (0, 1.02)))
	# fitted curve of the angle-and-distance model at the posterior means
	function fit_curve!(ax, post; xmax = 82, tol = nothing, over = nothing, color = :red)
		sa, sd = mean(post.sigma_angle), mean(post.sigma_distance)
		t = tol === nothing ? ("distance_tolerance" in names(post) ? mean(post.distance_tolerance) : 3.0) : tol
		o = over === nothing ? ("overshot" in names(post) ? mean(post.overshot) : 1.0) : over
		xg = range(R - r + 0.01, xmax; length = 500)
		lines!(ax, [0; R - r; xg], [1; 1; p_angle.(xg, sa) .* p_distance.(xg, sd, t, o)]; color)
		ax
	end
	function residuals!(ax, post)
		res = [mean(post[:, "residual.$j"]) for j in 1:nrow(golf_new)]
		hlines!(ax, 0; color = :grey)
		scatter!(ax, golf_new.x, res; color = :black, markersize = 6)
		ax
	end
	function fit_and_residuals(post, title = "Checking model fit")
		f = Figure(; size = (1000, 400))
		ax = golf_axis(f[1, 1]; title, xmax = 82)
		fit_curve!(ax, post)
		golf_points!(ax, golf_new_data)
		residuals!(Axis(f[1, 2]; title = "Residuals from fitted model", xlabel = "Distance from hole (feet)", ylabel = "y/n - fitted E(y/n)"), post)
		f
	end
end;

# ╔═╡ f6602900-aa15-44f0-a7fe-a7657f1d96a7
# Helper, candidate for the support package (in place of Stan's Pathfinder for initial values):
# L-BFGS on the unconstrained scale, with the log Jacobian of `t` (the target of Pathfinder and of
# Stan's lp__), from `starts` random starting points uniform on (-2, 2), as Stan's default inits, or
# from `init`. Returns the optimum with the highest log density, on the scale of the parameters.
function optim_init(model, t; starts = 10, init = nothing, rng = Xoshiro(1))
	function f(x)
		θ, logjac = TransformVariables.transform_and_logjac(t, x)
		v = model(θ) + logjac
		isfinite(v) ? -v : oftype(v, Inf)
	end
	g!(G, x) = FD.gradient!(G, f, x)
	x0s = isnothing(init) ? [4 .* rand(rng, TransformVariables.dimension(t)) .- 2 for _ in 1:starts] :
		[collect(Float64, TransformVariables.inverse(t, init))]
	fits = [Optim.optimize(f, g!, x0, Optim.LBFGS(), Optim.Options(iterations = 2000)) for x0 in x0s]
	best = fits[argmin(Optim.minimum.(fits))]
	TransformVariables.transform(t, Optim.minimizer(best))
end;

# ╔═╡ 4ce9e3d5-8513-4935-947f-30fcb403afe3
# Helper, candidate for the support package
"""
    post_means(post, t)

The posterior means of the columns of `post` as a NamedTuple of the shape of
transformation `t` (scalars and vectors only), e.g. as `init` for `dhmc_sample`.
"""
function post_means(post::DataFrame, t)
	template = TransformVariables.transform(t, zeros(TransformVariables.dimension(t)))
	vals = map(keys(template), values(template)) do k, v
		v isa Real ? mean(post[!, string(k)]) : [mean(post[!, "$k.$i"]) for i in eachindex(v)]
	end
	NamedTuple{keys(template)}(vals)
end;

# ╔═╡ cc1fc18e-4cdc-4819-81f9-f7483e011f2f
begin
	# Stan's generated quantities that are vectors (f(θ) returns one per draw): their
	# draws as columns "name.1", "name.2", … of `post`, and the draws × J matrix
	function add_draws!(f, post, name, res)
		M = pointwise_loglik(f, res)
		for j in axes(M, 2)
			post[!, "$name.$j"] = M[:, j]
		end
		M
	end
	sigma_degrees!(post) = (post.sigma_degrees = post.sigma_angle .* 180 ./ π; post)
end;

# ╔═╡ 6a2714e9-304c-4923-9837-09290f7089be
md"""
### A model accounting for how hard the ball is hit

The putt also needs the distance ``u`` the ball would travel to be between ``x`` and ``x + 3`` feet (`distance_tolerance`), with ``u \sim \text{normal}(x + 1, (x + 1) \sigma_\text{distance})`` (`overshot` 1 foot):

```math
\Pr(\text{success}) = \left(2 \Phi\left(\frac{\sin^{-1}((R - r)/x)}{\sigma_\text{angle}}\right) - 1\right)
\left(\Phi\left(\frac{2}{(x + 1) \sigma_\text{distance}}\right) - \Phi\left(\frac{-1}{(x + 1) \sigma_\text{distance}}\right)\right),
```

with half-normal(0, 1) priors.

###### The Stan program of the CmdStan notebook (`stan_angle_distance_binomial`):
```stan
data {
  int J;
  vector[J] x;
  array[J] int n;
  array[J] int y;
  real r, R;
  real overshot, distance_tolerance;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
}
model {
  [sigma_angle, sigma_distance] ~ normal(0, 1);
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance =
    Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) -
    Phi(-overshot ./ ((x + overshot)*sigma_distance));
  vector[J] p = p_angle .* p_distance;
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
}
```
###### The DynamicHMC translation. The data and `transformed data` of all models of this notebook are kept in a `GolfData` struct; each model is a struct holding it, with its own log density. `distance_tolerance` and `overshot` are data here and parameters in later models: `tolerance(d, θ)` and `overshoot(d, θ)` take them from the parameters when ``\theta`` has them. The log densities are sums over the 31 distances that allocate no vectors (with Julia 1.13, log densities with heavily allocating broadcasts, evaluated millions of times, crashed the garbage collector); `p_ad(d, θ, j)` is ``p_\text{angle} p_\text{distance}`` at distance ``j``, and Stan's `y ~ binomial(n, p)` is written out without its constant term as `binomial_term`. `sigma_degrees` is computed from the draws."""

# ╔═╡ 5ca1cb3a-67a8-4f80-b41d-f198857b4de1
begin
	# the data and transformed data, shared by the models of this notebook
	struct GolfData
		x::Vector{Float64}
		n::Vector{Float64}
		y::Vector{Float64}
		threshold_angle::Vector{Float64}
		raw_proportion::Vector{Float64}
		overshot::Float64
		distance_tolerance::Float64
	end
	GolfData(d) = GolfData(d.x, d.n, d.y, asin.((d.R - d.r) ./ d.x), d.y ./ d.n, d.overshot, d.distance_tolerance)
	# distance_tolerance and overshot: parameters when θ has them, else data
	tolerance(d::GolfData, θ) = haskey(θ, :distance_tolerance) ? θ.distance_tolerance : d.distance_tolerance
	overshoot(d::GolfData, θ) = haskey(θ, :overshot) ? θ.overshot : d.overshot
	# p_angle .* p_distance at distance j
	function p_ad(d::GolfData, θ, j)
		tol, over = tolerance(d, θ), overshoot(d, θ)
		s = (d.x[j] + over) * θ.sigma_distance
		(2 * cdf(Normal(), d.threshold_angle[j] / θ.sigma_angle) - 1) *
			(cdf(Normal(), (tol - over) / s) - cdf(Normal(), -over / s))
	end
	p_ad(d::GolfData, θ) = [p_ad(d, θ, j) for j in eachindex(d.x)]
	# Stan's y ~ binomial(n, p) at distance j, without the constant term
	binomial_term(d::GolfData, j, p) = d.y[j] * log(p) + (d.n[j] - d.y[j]) * log1p(-p)
	# [sigma_angle, sigma_distance] ~ normal(0, 1)
	sigma_prior(θ) = logpdf(Normal(0, 1), θ.sigma_angle) + logpdf(Normal(0, 1), θ.sigma_distance)

	struct GolfBinomial
		d::GolfData
	end
	(m::GolfBinomial)(θ) = sigma_prior(θ) + sum(j -> binomial_term(m.d, j, p_ad(m.d, θ, j)), eachindex(m.d.x))
	t_3 = as((sigma_angle = asℝ₊, sigma_distance = asℝ₊))
end;

# ╔═╡ 22736428-4603-4ef2-856e-103fbe9b3bb8
begin
	m_3 = GolfBinomial(GolfData(golf_new_data))
	r_3_default = dhmc_sample(m_3, t_3; rng = Xoshiro(1))
	init_3 = optim_init(m_3, t_3)
	r_3 = dhmc_sample(m_3, t_3; rng = Xoshiro(1), init = init_3)
	post_3_default = sigma_degrees!(posterior_df(r_3_default))
	post_3 = sigma_degrees!(posterior_df(r_3))
	(default_inits = gsummary(post_3_default, ["sigma_degrees", "sigma_distance"]),
	 optim_inits = gsummary(post_3, ["sigma_degrees", "sigma_distance"]))
end

# ╔═╡ 55473933-e4c3-423b-b8ba-806d5b867aba
md"
With the default random inits the chains do not mix (high ``\widehat R``, tiny ESS: multimodality), as in the book; starting all chains at the best of 10 L-BFGS optima (the book uses Pathfinder) solves this.

#### Figure 25.7: (a) the fit, (b) the data at the shortest distances.
"

# ╔═╡ 8a49cd31-1fa3-41eb-a090-b0dc8fcbc49a
let f = Figure(; size = (700, 450))
	ax = golf_axis(f[1, 1]; title = "Checking model fit", xmax = 82)
	fit_curve!(ax, post_3)
	golf_points!(ax, golf_new_data)
	f
end

# ╔═╡ d2b8703c-e3ce-4392-a80d-a36b9e335220
first(golf_new, 5)

# ╔═╡ 2d2702bf-b21e-40d4-a98d-d6f9a23a4ca8
md"""
The fit is poor in the middle of the curve: the huge counts at the shortest distances make the binomial likelihood fit those points almost exactly.

### Adding an error term

A normal approximation to the binomial with an added independent error: ``y_j / n_j \sim \text{normal}(p_j, \sqrt{p_j (1 - p_j)/n_j + \sigma_y^2})``.

###### The Stan program of the CmdStan notebook (`stan_angle_distance_normal_with_resids`):
```stan
data {
  int J;
  array[J] int n;
  vector[J] x;
  array[J] int y;
  real r;
  real R;
  real overshot;
  real distance_tolerance;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
  vector[J] raw_proportion = to_vector(y) ./ to_vector(n);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
  real<lower=0> sigma_y;
}
transformed parameters {
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance = Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) - 
               Phi((- overshot) ./ ((x + overshot)*sigma_distance));
  vector[J] p = p_angle .* p_distance;
}
model {
  [sigma_angle, sigma_distance, sigma_y] ~ normal(0, 1);
  raw_proportion ~ normal(p, sqrt(p .* (1-p) ./ to_vector(n) + sigma_y^2));
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
  vector[J] residual = raw_proportion - p;
}
```
###### The DynamicHMC translation; the `transformed parameters` `p` and the `residual` are computed from the draws below the fit."""

# ╔═╡ a72bcf1d-c3d8-4f62-94ed-49abb50011d6
begin
	struct GolfNormal
		d::GolfData
	end
	function (m::GolfNormal)(θ)
		d = m.d
		sigma_prior(θ) + logpdf(Normal(0, 1), θ.sigma_y) + sum(eachindex(d.x)) do j
			p = p_ad(d, θ, j)
			logpdf(Normal(p, sqrt(p * (1 - p) / d.n[j] + θ.sigma_y^2)), d.raw_proportion[j])
		end
	end
	t_4 = as((sigma_angle = asℝ₊, sigma_distance = asℝ₊, sigma_y = asℝ₊))
end;

# ╔═╡ 5608021a-8bdc-4b03-8b9d-44c013e60ca2
begin
	m_4 = GolfNormal(GolfData(golf_new_data))
	r_4 = dhmc_sample(m_4, t_4; rng = Xoshiro(1))
	post_4 = sigma_degrees!(posterior_df(r_4))
	add_draws!(θ -> m_4.d.raw_proportion .- p_ad(m_4.d, θ), post_4, "residual", r_4)
	gsummary(post_4, ["sigma_degrees", "sigma_distance", "sigma_y"])
end

# ╔═╡ b3e7cc44-13db-4882-ad58-69e229e1781b
md" The book: ``\sigma_\text{angle} = 1.02`` degrees, ``\sigma_\text{distance} = 0.08``, ``\sigma_y = 0.003``. #### Figure 25.8: fit and residuals of the model with the error term."

# ╔═╡ bff941d3-ed0a-457c-96a5-6002e85f33c6
fit_and_residuals(post_4)

# ╔═╡ fe1c66de-5a73-4d90-acbe-5d2cdf75068a
md"""
A good fit, with residuals below half a percentage point and no pattern.

### First try at fixing the hack: errors on the logit scale (failure)

###### The Stan program of the CmdStan notebook (`stan_angle_distance_binomial_with_logit_errors`):
```stan
data {
  int J;
  array[J] int n;
  vector[J] x;
  array[J] int y;
  real r;
  real R;
  real overshot;
  real distance_tolerance;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
  real<lower=0> sigma_eta;
  vector[J] eta;
}
model {
  eta ~ normal(0, 1);
  [sigma_angle, sigma_distance, sigma_eta] ~ normal(0, 1);
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance =
    Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) -
    Phi(-overshot ./ ((x + overshot)*sigma_distance));
  vector[J] p = inv_logit(logit(p_angle .* p_distance) + sigma_eta*eta);
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
}
```
###### The DynamicHMC translation. Stan's `y ~ binomial(n, inv_logit(eta))` is written on the logit scale, without its constant term: ``y \eta - n \log(1 + e^\eta)``."""

# ╔═╡ 3158c5ca-2333-4e0e-b825-eb3503eab273
begin
	struct GolfLogitErrors
		d::GolfData
	end
	function (m::GolfLogitErrors)(θ)
		d = m.d
		sigma_prior(θ) + logpdf(Normal(0, 1), θ.sigma_eta) + sum(eachindex(d.x)) do j
			q = p_ad(d, θ, j)
			eta = log(q) - log1p(-q) + θ.sigma_eta * θ.eta[j]
			-θ.eta[j]^2 / 2 + d.y[j] * eta - d.n[j] * log1pexp(eta)
		end
	end
	t_5 = as((sigma_angle = asℝ₊, sigma_distance = asℝ₊, sigma_eta = asℝ₊, eta = as(Vector, golf_new_data.J)))
end;

# ╔═╡ e4d5f069-0651-4435-9d18-602d84a9a0b4
begin
	m_5 = GolfLogitErrors(GolfData(golf_new_data))
	init_5 = optim_init(m_5, t_5)
	r_5 = dhmc_sample(m_5, t_5; rng = Xoshiro(1), init = init_5)
	post_5 = sigma_degrees!(posterior_df(r_5))
	gsummary(post_5, ["sigma_degrees", "sigma_distance", "sigma_eta"])
end

# ╔═╡ 61c13b5c-4787-4261-a2d1-bfb05114b6a9
let f = Figure(; size = (700, 450))
	ax = golf_axis(f[1, 1]; title = "Checking model fit (logit errors)", xmax = 82)
	fit_curve!(ax, post_5)
	golf_points!(ax, golf_new_data)
	f
end

# ╔═╡ 65583445-7b9c-4baf-8af5-54cfd4cbd1ed
md"""
Started at the L-BFGS optimum the chains mix, but the fit is bad in the low range of ``x``: the shortest putts need probabilities extremely close to 1, which additive errors on the logit scale cannot give.

### Second try: multiplicative errors (success)

``p_j = p_\text{angle} \, p_\text{distance} \, (1 - \epsilon_j)`` with ``\epsilon_j \sim \text{exponential}(1/\sigma_\epsilon)`` in ``(0, 1)``. The Stan programs here are the book's with a `log_lik` added to the generated quantities, integrating ``\epsilon_j`` out with `integrate_1d` as the book's `golf_log_lik.stan` (which the book runs as standalone generated quantities).

###### The Stan program of the CmdStan notebook (`stan_prop_1`):
```stan
functions {
  // exponential prior of epsilon times the binomial likelihood, to integrate epsilon out (golf_log_lik.stan)
  real integrand(real z, real notused, array[] real theta, array[] real X_j, array[] int data_j) {
    real sigma_epsilon = theta[1];
    real p_j = theta[2];
    real p = (z < 1) ? exp(exponential_lpdf(z | 1 / sigma_epsilon) + binomial_lpmf(data_j[2] | data_j[1], p_j * (1 - z))) : 0;
    return (is_inf(p) || is_nan(p)) ? 0 : p;
  }
}
data {
  int J;
  array[J] int n;
  vector[J] x;
  array[J] int y;
  real r;
  real R;
  real overshot;
  real distance_tolerance;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
  vector[J] raw_proportion = to_vector(y) ./ to_vector(n);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
  real<lower=0> sigma_epsilon;
  vector<lower=0, upper=1>[J] epsilon;
}
transformed parameters {
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance =
    Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) -
    Phi(-overshot ./ ((x + overshot)*sigma_distance));
  vector[J] p = p_angle .* p_distance .* (1 - epsilon);
}
model {
  [sigma_angle, sigma_distance] ~ normal(0, 1);
  epsilon ~ exponential(1/sigma_epsilon);
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
  vector[J] residual = raw_proportion - p_angle .* p_distance;
  vector[J] log_lik;   // epsilon integrated out, as golf_log_lik.stan
  for (j in 1:J) {
    log_lik[j] = log(integrate_1d(integrand, 0, positive_infinity(), {sigma_epsilon, p_angle[j] * p_distance[j]},
                                  {0.0}, {n[j], y[j]}, 1e-6));
  }
}
```
###### The DynamicHMC translation. `prop_lpdf` is the log density shared by the three models with multiplicative errors (`epsilon ~ exponential(1/sigma_epsilon)` is ``-\log\sigma_\epsilon - \epsilon_j/\sigma_\epsilon``); `as𝕀` is Stan's `<lower=0, upper=1>`. The `residual` and the integrated `log_lik` are computed from the draws below the fit; Stan's `integrate_1d` becomes Gauss-Legendre quadrature (`log_lik_epsilon`, in the cell below the fit)."""

# ╔═╡ 56cff6f0-1540-4430-8711-460cfaefed93
begin
	struct GolfProp1
		d::GolfData
	end
	function prop_lpdf(d::GolfData, θ)
		(; sigma_epsilon, epsilon) = θ
		sigma_prior(θ) + sum(eachindex(d.x)) do j
			-log(sigma_epsilon) - epsilon[j] / sigma_epsilon + binomial_term(d, j, p_ad(d, θ, j) * (1 - epsilon[j]))
		end
	end
	(m::GolfProp1)(θ) = prop_lpdf(m.d, θ)
	t_6 = as((sigma_angle = asℝ₊, sigma_distance = asℝ₊, sigma_epsilon = asℝ₊,
		epsilon = as(Vector, as𝕀, golf_new_data.J)))
end;

# ╔═╡ 99ecc2dd-ec27-4686-8ea7-797efabbced2
# Helper, candidate for the support package: Stan's integrate_1d for golf_log_lik.stan.
# log ∫₀¹ exponential(z | 1/σ_ϵ) binomial(y | n, p (1 - z)) dz by Gauss-Legendre quadrature
# (64 nodes) over the interval where the log integrand is within 40 of its maximum. The log
# integrand is concave in z, so its mode and the ends of the interval are found by bisection.
begin
	function gauss_legendre(n)
		E = eigen(SymTridiagonal(zeros(n), [k / sqrt(4k^2 - 1) for k in 1:n-1]))   # Golub-Welsch
		E.values, 2 .* E.vectors[1, :] .^ 2
	end
	gl_nodes = gauss_legendre(64)
	function log_lik_epsilon(y, n, p, sigma_epsilon; gl = gl_nodes, drop = 40.0)
		c = logpdf(Binomial(n, 0.5), y) - n * log(0.5) - log(sigma_epsilon)   # log binomial coefficient
		f(z) = c - z / sigma_epsilon + y * log(p * (1 - z)) + (n - y) * log1p(-p * (1 - z))
		df(z) = -1 / sigma_epsilon - y / (1 - z) + (n - y) * p / (1 - p * (1 - z))
		bisect(g, a, b) = (for _ in 1:100; m = (a + b) / 2; g(m) ? (a = m) : (b = m); end; (a + b) / 2)
		zmax = 1 - 1e-12
		zstar = df(0.0) <= 0 ? 0.0 : bisect(z -> df(z) > 0, 0.0, zmax)
		fstar = f(zstar)
		lo = f(0.0) >= fstar - drop ? 0.0 : bisect(z -> f(z) < fstar - drop, 0.0, zstar)
		hi = f(zmax) >= fstar - drop ? zmax : bisect(z -> f(z) >= fstar - drop, zstar, zmax)
		h = (hi - lo) / 2
		acc = 0.0
		for (x, w) in zip(gl...)
			acc += w * exp(f(lo + h * (x + 1)) - fstar)
		end
		fstar + log(acc * h)
	end
	# the generated quantities of the models with multiplicative errors: residual and integrated log_lik
	function prop_gq!(post, m, res)
		d = m.d
		add_draws!(θ -> d.raw_proportion .- p_ad(d, θ), post, "residual", res)
		add_draws!(post, "log_lik", res) do θ
			p = p_ad(d, θ)
			[log_lik_epsilon(Int(d.y[j]), Int(d.n[j]), p[j], θ.sigma_epsilon) for j in eachindex(p)]
		end
	end
end;

# ╔═╡ a7fc563a-e82b-41aa-8a81-4afcbfcab097
begin
	m_6 = GolfProp1(GolfData(golf_new_data))
	r_6 = dhmc_sample(m_6, t_6; rng = Xoshiro(1))
	post_6 = sigma_degrees!(posterior_df(r_6))
	log_lik_6 = prop_gq!(post_6, m_6, r_6)
	gsummary(post_6, ["sigma_degrees", "sigma_distance", "sigma_epsilon"])
end

# ╔═╡ 45f0b153-61cd-4594-aa14-33e885c6ca60
md" #### Figure 25.9: fit and residuals of the binomial model with multiplicative errors."

# ╔═╡ 26d39f2e-2194-458d-8a0b-8bdcfa0481ea
fit_and_residuals(post_6)

# ╔═╡ 25b736ee-f29f-464b-b760-db1cdd675aae
md"""
The model overestimates the probabilities of short putts. Next, `distance_tolerance` becomes a parameter with a lognormal(log(3), 0.2) prior (initialized at the means of the previous model, as the book initializes from its fit):

###### The Stan program of the CmdStan notebook (`stan_prop_2`):
```stan
functions {
  // exponential prior of epsilon times the binomial likelihood, to integrate epsilon out (golf_log_lik.stan)
  real integrand(real z, real notused, array[] real theta, array[] real X_j, array[] int data_j) {
    real sigma_epsilon = theta[1];
    real p_j = theta[2];
    real p = (z < 1) ? exp(exponential_lpdf(z | 1 / sigma_epsilon) + binomial_lpmf(data_j[2] | data_j[1], p_j * (1 - z))) : 0;
    return (is_inf(p) || is_nan(p)) ? 0 : p;
  }
}
data {
  int J;
  array[J] int n;
  vector[J] x;
  array[J] int y;
  real r;
  real R;
  real overshot;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
  vector[J] raw_proportion = to_vector(y) ./ to_vector(n);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
  real<lower=0> sigma_epsilon;
  vector<lower=0, upper=1>[J] epsilon;
  real<lower=0> distance_tolerance;
}
transformed parameters {
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance = Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) -
               Phi(-overshot ./ ((x + overshot)*sigma_distance));
  vector[J] p = p_angle .* p_distance .* (1 - epsilon);
}
model {
  [sigma_angle, sigma_distance] ~ normal(0, 1);
  distance_tolerance ~ lognormal(log(3), .2);
  epsilon ~ exponential(1/sigma_epsilon);
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
  vector[J] residual = raw_proportion - p_angle .* p_distance;
  vector[J] log_lik;   // epsilon integrated out, as golf_log_lik.stan
  for (j in 1:J) {
    log_lik[j] = log(integrate_1d(integrand, 0, positive_infinity(), {sigma_epsilon, p_angle[j] * p_distance[j]},
                                  {0.0}, {n[j], y[j]}, 1e-6));
  }
}
```
###### The DynamicHMC translation: the log density of the previous model (`distance_tolerance` now comes from the parameters) plus the prior of `distance_tolerance`."""

# ╔═╡ 6c183132-1375-45c4-af05-5da733bf9b8c
begin
	struct GolfProp2
		d::GolfData
	end
	(m::GolfProp2)(θ) = prop_lpdf(m.d, θ) + logpdf(LogNormal(log(3), 0.2), θ.distance_tolerance)
	t_7 = as((sigma_angle = asℝ₊, sigma_distance = asℝ₊, sigma_epsilon = asℝ₊,
		epsilon = as(Vector, as𝕀, golf_new_data.J), distance_tolerance = asℝ₊))
end;

# ╔═╡ 36eefff5-46f9-46cd-9164-01b379a49e3d
begin
	m_7 = GolfProp2(GolfData(golf_new_data))
	init_7 = merge(post_means(post_6, t_6), (distance_tolerance = 3.0,))
	r_7 = dhmc_sample(m_7, t_7; rng = Xoshiro(1), init = init_7)
	post_7 = sigma_degrees!(posterior_df(r_7))
	log_lik_7 = prop_gq!(post_7, m_7, r_7)
	gsummary(post_7, ["sigma_degrees", "sigma_distance", "sigma_epsilon", "distance_tolerance"])
end

# ╔═╡ 3fcc909e-89cd-4d39-a447-76dd66280594
md" #### Figure 25.10: fit and residuals with `distance_tolerance` estimated."

# ╔═╡ a65bc832-73b1-4a22-ad2d-b5c547075c1f
fit_and_residuals(post_7)

# ╔═╡ 15b22516-c2ae-43a6-a376-8f29f3eb6d82
(sd_residuals_model_6 = std([mean(post_6[:, "residual.$j"]) for j in 1:golf_new_data.J]),
 sd_residuals_model_7 = std([mean(post_7[:, "residual.$j"]) for j in 1:golf_new_data.J]))

# ╔═╡ 4905b2cf-fbeb-4aa3-8b3a-2adabdf2c39e
md"""
Smaller residuals (the book: the sd is halved). Finally `overshot` becomes a parameter too, lognormal(log(1), 0.2):

###### The Stan program of the CmdStan notebook (`stan_prop_3`):
```stan
functions {
  // exponential prior of epsilon times the binomial likelihood, to integrate epsilon out (golf_log_lik.stan)
  real integrand(real z, real notused, array[] real theta, array[] real X_j, array[] int data_j) {
    real sigma_epsilon = theta[1];
    real p_j = theta[2];
    real p = (z < 1) ? exp(exponential_lpdf(z | 1 / sigma_epsilon) + binomial_lpmf(data_j[2] | data_j[1], p_j * (1 - z))) : 0;
    return (is_inf(p) || is_nan(p)) ? 0 : p;
  }
}
data {
  int J;
  array[J] int n;
  vector[J] x;
  array[J] int y;
  real r;
  real R;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
  vector[J] raw_proportion = to_vector(y) ./ to_vector(n);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
  real<lower=0> sigma_epsilon;
  vector<lower=0, upper=1>[J] epsilon;
  real<lower=0> distance_tolerance;
  real<lower=0> overshot;
}
transformed parameters {
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance = Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) -
               Phi(-overshot ./ ((x + overshot)*sigma_distance));
  vector[J] p = p_angle .* p_distance .* (1 - epsilon);
}
model {
  [sigma_angle, sigma_distance] ~ normal(0, 1);
  distance_tolerance ~ lognormal(log(3), .2);
  overshot ~ lognormal(log(1), .2);
  epsilon ~ exponential(1/sigma_epsilon);
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
  vector[J] residual = raw_proportion - p_angle .* p_distance;
  vector[J] log_lik;   // epsilon integrated out, as golf_log_lik.stan
  for (j in 1:J) {
    log_lik[j] = log(integrate_1d(integrand, 0, positive_infinity(), {sigma_epsilon, p_angle[j] * p_distance[j]},
                                  {0.0}, {n[j], y[j]}, 1e-6));
  }
}
```
###### The DynamicHMC translation: the priors of both `distance_tolerance` and `overshot` are added to the shared log density."""

# ╔═╡ fbacb462-12fb-43be-a569-1616ea7ce487
begin
	struct GolfProp3
		d::GolfData
	end
	(m::GolfProp3)(θ) = prop_lpdf(m.d, θ) + logpdf(LogNormal(log(3), 0.2), θ.distance_tolerance) +
		logpdf(LogNormal(log(1), 0.2), θ.overshot)
	t_8 = as((sigma_angle = asℝ₊, sigma_distance = asℝ₊, sigma_epsilon = asℝ₊,
		epsilon = as(Vector, as𝕀, golf_new_data.J), distance_tolerance = asℝ₊, overshot = asℝ₊))
end;

# ╔═╡ 36bdaf19-e67f-4fd0-9ebe-c70d4b5cca79
md" The CmdStan notebook starts Pathfinder at the means of model 7 (with `overshot` 1); here the chains start at those values directly. With the strong dependence of `distance_tolerance` and `overshot` (below) the bulk ESS of `sigma_epsilon` and `overshot` is only about 600 for 1000 draws per chain, so this model is run with 2000 draws per chain (also in the comparison with Stan)."

# ╔═╡ 72da0703-dbdc-4e36-a573-40bdbca3ae91
begin
	m_8 = GolfProp3(GolfData(golf_new_data))
	init_8 = merge(post_means(post_7, t_7), (overshot = 1.0,))
	r_8 = dhmc_sample(m_8, t_8; rng = Xoshiro(1), init = init_8, ndraws = 2000)
	post_8 = sigma_degrees!(posterior_df(r_8))
	log_lik_8 = prop_gq!(post_8, m_8, r_8)
	gsummary(post_8, ["sigma_degrees", "sigma_distance", "sigma_epsilon", "distance_tolerance", "overshot"])
end

# ╔═╡ ade361db-38b3-4e9f-a252-9480e7b5b8a7
let f = Figure(; size = (1000, 400))
	ax = golf_axis(f[1, 1]; title = "Checking model fit", xmax = 82)
	fit_curve!(ax, post_8)
	golf_points!(ax, golf_new_data)
	scatter(f[1, 2], post_8.distance_tolerance, post_8.overshot; markersize = 3, color = (:steelblue, 0.4),
		axis = (xlabel = "distance_tolerance", ylabel = "overshot"))
	f
end

# ╔═╡ ea54b69e-99ef-4509-b272-5b5eb854f975
md"
`distance_tolerance` and `overshot` are strongly dependent in the posterior.

#### Integrated PSIS-LOO for the three models with multiplicative errors
"

# ╔═╡ 81ba35a0-3f41-4247-a924-4e604ac3134b
begin
	l6, l7, l8 = psisloo(log_lik_6), psisloo(log_lik_7), psisloo(log_lik_8)
	p_loo(ll, l) = sum(maximum(c) + log(mean(exp.(c .- maximum(c)))) for c in eachcol(ll)) - l[1]
	(max_k = maximum.(getindex.((l6, l7, l8), 3)), p_loo = (p_loo(log_lik_6, l6), p_loo(log_lik_7, l7), p_loo(log_lik_8, l8)),
	 comparison = loo_compare(["Distance tolerance and overshot parameters" => l8[2],
		"Distance tolerance parameter and overshot fixed" => l7[2], "Distance tolerance and overshot fixed" => l6[2]]))
end

# ╔═╡ e637843f-0031-47b5-a3c0-7d815bf3cee3
md"""
Here ``-0.5`` (0.2) and ``-12.9`` (4.5); the book: ``-0.6`` (0.3) and ``-13.0`` (4.5). Estimating `distance_tolerance` clearly helps; `overshot` adds little. With the ``\epsilon_j`` integrated out, ``p_\text{loo}`` is close to the number of remaining parameters (here about 3.1, 4.1 and 4.3 for 3, 4 and 5 parameters: `overshot` does not add an effective parameter, as the book notes).

### Simplifying the model: a constant error rate

``\epsilon`` constant over distances, the probability of botching the shot, with an exponential(10) prior. Three models again: `distance_tolerance` and `overshot` fixed, then estimated. The book initializes Pathfinder for the second and third models from the previous fits; here, as in the CmdStan notebook (where Pathfinder without inits worked for both), the second and third models start at the best of 10 L-BFGS optima from random starting points.

###### The Stan program of the CmdStan notebook (`stan_const_1`):
```stan
data {
  int J;
  array[J] int n;
  vector[J] x;
  array[J] int y;
  real r;
  real R;
  real overshot;
  real distance_tolerance;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
  vector[J] raw_proportion = to_vector(y) ./ to_vector(n);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
  real<lower=0, upper=1> epsilon;
}
transformed parameters {
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance =
    Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) -
    Phi(-overshot ./ ((x + overshot)*sigma_distance));
  vector[J] p = p_angle .* p_distance * (1 - epsilon);
}
model {
  [sigma_angle, sigma_distance] ~ normal(0, 1);
  epsilon ~ exponential(10);
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
  vector[J] residual = raw_proportion - p;
  vector[J] log_lik;
  for (j in 1:J) log_lik[j] = binomial_lpmf(y[j] | n[j], p[j]);
}
```
###### The DynamicHMC translation; `const_lpdf` is shared by the three models with a constant error rate."""

# ╔═╡ 78e1eae6-799c-4b6b-8e11-3aea6b4c1223
begin
	struct GolfConst1
		d::GolfData
	end
	p_const(d::GolfData, θ) = p_ad(d, θ) .* (1 - θ.epsilon)
	const_lpdf(d::GolfData, θ) = sigma_prior(θ) + logpdf(Exponential(1 / 10), θ.epsilon) +
		sum(j -> binomial_term(d, j, p_ad(d, θ, j) * (1 - θ.epsilon)), eachindex(d.x))
	(m::GolfConst1)(θ) = const_lpdf(m.d, θ)
	t_9 = as((sigma_angle = asℝ₊, sigma_distance = asℝ₊, epsilon = as𝕀))
end;

# ╔═╡ 0bafda84-1aa9-4b84-841e-0472bfbdf03f
md"""
###### The Stan program of the CmdStan notebook (`stan_const_2`):
```stan
data {
  int J;
  array[J] int n;
  vector[J] x;
  array[J] int y;
  real r;
  real R;
  real overshot;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
  vector[J] raw_proportion = to_vector(y) ./ to_vector(n);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
  real<lower=0, upper=1> epsilon;
  real<lower=0> distance_tolerance;
}
transformed parameters {
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance = Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) -
               Phi(-overshot ./ ((x + overshot)*sigma_distance));
  vector[J] p = p_angle .* p_distance * (1 - epsilon);
}
model {
  [sigma_angle, sigma_distance] ~ normal(0, 1);
  distance_tolerance ~ lognormal(log(3), .2);
  epsilon ~ exponential(10);
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
  vector[J] residual = raw_proportion - p;
  vector[J] log_lik;
  for (j in 1:J) log_lik[j] = binomial_lpmf(y[j] | n[j], p[j]);
}
```"""

# ╔═╡ 25988483-d9f2-4857-ac52-46b711881e8e
begin
	struct GolfConst2
		d::GolfData
	end
	(m::GolfConst2)(θ) = const_lpdf(m.d, θ) + logpdf(LogNormal(log(3), 0.2), θ.distance_tolerance)
	t_10 = as((sigma_angle = asℝ₊, sigma_distance = asℝ₊, epsilon = as𝕀, distance_tolerance = asℝ₊))
end;

# ╔═╡ 31fd0c75-8686-469a-a908-26c287b26063
md"""
###### The Stan program of the CmdStan notebook (`stan_const_3`):
```stan
data {
  int J;
  array[J] int n;
  vector[J] x;
  array[J] int y;
  real r;
  real R;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
  vector[J] raw_proportion = to_vector(y) ./ to_vector(n);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
  real<lower=0, upper=1> epsilon;  // epsilon is now a scalar, a single number for all distances!
  real<lower=0> distance_tolerance;
  real<lower=0> overshot;
}
transformed parameters {
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance = Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) -
               Phi(-overshot ./ ((x + overshot)*sigma_distance));
  vector[J] p = p_angle .* p_distance * (1 - epsilon);
}
model {
  [sigma_angle, sigma_distance] ~ normal(0, 1);
  distance_tolerance ~ lognormal(log(3), .2);
  overshot ~ lognormal(log(1), .2);
  epsilon ~ exponential(10);
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
  vector[J] residual = raw_proportion - p;
  vector[J] log_lik;
  for (j in 1:J) log_lik[j] = binomial_lpmf(y[j] | n[j], p[j]);
}
```"""

# ╔═╡ 06915425-398a-41af-9799-a7f1800adf12
begin
	struct GolfConst3
		d::GolfData
	end
	(m::GolfConst3)(θ) = const_lpdf(m.d, θ) + logpdf(LogNormal(log(3), 0.2), θ.distance_tolerance) +
		logpdf(LogNormal(log(1), 0.2), θ.overshot)
	t_11 = as((sigma_angle = asℝ₊, sigma_distance = asℝ₊, epsilon = as𝕀, distance_tolerance = asℝ₊, overshot = asℝ₊))
end;

# ╔═╡ c5b0f605-9877-44f2-8213-929ec3946571
begin
	d_new = GolfData(golf_new_data)
	m_9, m_10, m_11 = GolfConst1(d_new), GolfConst2(d_new), GolfConst3(d_new)
	r_9 = dhmc_sample(m_9, t_9; rng = Xoshiro(1))
	init_10 = optim_init(m_10, t_10)
	r_10 = dhmc_sample(m_10, t_10; rng = Xoshiro(1), init = init_10)
	init_11 = optim_init(m_11, t_11)
	r_11 = dhmc_sample(m_11, t_11; rng = Xoshiro(1), init = init_11)
	post_9, post_10, post_11 = [sigma_degrees!(posterior_df(rk)) for rk in (r_9, r_10, r_11)]
	# generated quantities: residual and log_lik (binomial_lpmf, with its constant)
	for (pk, rk) in ((post_9, r_9), (post_10, r_10), (post_11, r_11))
		add_draws!(θ -> d_new.raw_proportion .- p_const(d_new, θ), pk, "residual", rk)
	end
	log_lik_11 = add_draws!(post_11, "log_lik", r_11) do θ
		p = p_const(d_new, θ)
		[logpdf(Binomial(golf_new.n[j], p[j]), golf_new.y[j]) for j in eachindex(p)]
	end
	vars = ["sigma_degrees", "sigma_distance", "distance_tolerance", "overshot", "epsilon"]
	(model_9 = gsummary(post_9, vars), model_10 = gsummary(post_10, vars), model_11 = gsummary(post_11, vars))
end

# ╔═╡ abd6721e-b51e-4a88-87ba-1115aad4bd4e
md"
The book's final fit: ``\sigma_\text{degrees} = 0.873``, ``\sigma_\text{distance} = 0.133``, `distance_tolerance` 4.35, `overshot` 1.05, ``\epsilon = 0.0006``: shots to about 0.9 degrees in angle and 13% in distance, aiming 1 foot past the hole, with a 6 in 10,000 chance of botching the shot.
"

# ╔═╡ 347b13d9-2457-47c7-8ee1-32507d96c58d
fit_and_residuals(post_11, "Checking model fit (constant error)")

# ╔═╡ 9eb66ae2-cb7c-4731-abc2-50a0de81dd09
begin
	l11 = psisloo(log_lik_11)
	(max_k_11 = maximum(l11[3]),
	 comparison = loo_compare(["Model 8 with varying error terms" => l8[2], "Model 11 with constant error term" => l11[2]]))
end

# ╔═╡ 0fc8e569-271c-48f9-8a84-80b3e4630c2c
let f = Figure(; size = (650, 400))
	ax = Axis(f[1, 1]; xlabel = "Distance from hole (feet)", ylabel = "elpd_loo difference (model 8 - model 11)", xscale = log10)
	hlines!(ax, 0; color = :grey)
	scatter!(ax, golf_new.x, l8[2] .- l11[2]; color = :black)
	f
end

# ╔═╡ 606d6195-76f5-47c8-a9b9-bed9da0a2261
md"
The constant-error model predicts worse according to LOO (here about ``-33`` with se 18, ``\hat k`` up to 1.7; the CmdStan notebook: ``-30`` (17); the book gives no numbers): the differences in the predicted probabilities are tiny, but they count heavily at the shortest distances with their huge numbers of putts (the last plot). There is also a high ``\hat k`` for the constant-error model, so its elpd estimate is not reliable for that distance. Still, the simpler model is preferred for its interpretable parameters and because it is easier to expand, for example to let the parameters vary by golfer.
"

# ╔═╡ ec6ee362-de3d-421b-9521-a1520112d0f4
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl, and the posteriors (parameters, `sigma_degrees`, `residual` and `log_lik`) side by side. The Stan runs start at the same initial values as the DynamicHMC runs (for model 3, the L-BFGS run); the CmdStan notebook uses Pathfinder for models 3, 5, 10 and 11 and for model 8 (started at `init_8`). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 3aeb3044-5035-4c83-b0d1-3ec899dee728
stan_angle_distance_binomial = "
data {
  int J;
  vector[J] x;
  array[J] int n;
  array[J] int y;
  real r, R;
  real overshot, distance_tolerance;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
}
model {
  [sigma_angle, sigma_distance] ~ normal(0, 1);
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance =
    Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) -
    Phi(-overshot ./ ((x + overshot)*sigma_distance));
  vector[J] p = p_angle .* p_distance;
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
}
";

# ╔═╡ aafd6718-1f16-49ab-a350-052a55cc0748
stan_angle_distance_normal_with_resids = "
data {
  int J;
  array[J] int n;
  vector[J] x;
  array[J] int y;
  real r;
  real R;
  real overshot;
  real distance_tolerance;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
  vector[J] raw_proportion = to_vector(y) ./ to_vector(n);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
  real<lower=0> sigma_y;
}
transformed parameters {
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance = Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) - 
               Phi((- overshot) ./ ((x + overshot)*sigma_distance));
  vector[J] p = p_angle .* p_distance;
}
model {
  [sigma_angle, sigma_distance, sigma_y] ~ normal(0, 1);
  raw_proportion ~ normal(p, sqrt(p .* (1-p) ./ to_vector(n) + sigma_y^2));
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
  vector[J] residual = raw_proportion - p;
}
";

# ╔═╡ d2f463dd-7c19-4a6e-a226-4cd9b048981c
stan_angle_distance_binomial_with_logit_errors = "
data {
  int J;
  array[J] int n;
  vector[J] x;
  array[J] int y;
  real r;
  real R;
  real overshot;
  real distance_tolerance;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
  real<lower=0> sigma_eta;
  vector[J] eta;
}
model {
  eta ~ normal(0, 1);
  [sigma_angle, sigma_distance, sigma_eta] ~ normal(0, 1);
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance =
    Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) -
    Phi(-overshot ./ ((x + overshot)*sigma_distance));
  vector[J] p = inv_logit(logit(p_angle .* p_distance) + sigma_eta*eta);
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
}
";

# ╔═╡ 9293bf77-4dc6-4dd2-b2d0-fa76ba7e6469
stan_prop_1 = "
functions {
  // exponential prior of epsilon times the binomial likelihood, to integrate epsilon out (golf_log_lik.stan)
  real integrand(real z, real notused, array[] real theta, array[] real X_j, array[] int data_j) {
    real sigma_epsilon = theta[1];
    real p_j = theta[2];
    real p = (z < 1) ? exp(exponential_lpdf(z | 1 / sigma_epsilon) + binomial_lpmf(data_j[2] | data_j[1], p_j * (1 - z))) : 0;
    return (is_inf(p) || is_nan(p)) ? 0 : p;
  }
}
data {
  int J;
  array[J] int n;
  vector[J] x;
  array[J] int y;
  real r;
  real R;
  real overshot;
  real distance_tolerance;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
  vector[J] raw_proportion = to_vector(y) ./ to_vector(n);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
  real<lower=0> sigma_epsilon;
  vector<lower=0, upper=1>[J] epsilon;
}
transformed parameters {
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance =
    Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) -
    Phi(-overshot ./ ((x + overshot)*sigma_distance));
  vector[J] p = p_angle .* p_distance .* (1 - epsilon);
}
model {
  [sigma_angle, sigma_distance] ~ normal(0, 1);
  epsilon ~ exponential(1/sigma_epsilon);
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
  vector[J] residual = raw_proportion - p_angle .* p_distance;
  vector[J] log_lik;   // epsilon integrated out, as golf_log_lik.stan
  for (j in 1:J) {
    log_lik[j] = log(integrate_1d(integrand, 0, positive_infinity(), {sigma_epsilon, p_angle[j] * p_distance[j]},
                                  {0.0}, {n[j], y[j]}, 1e-6));
  }
}
";

# ╔═╡ 3149a7e5-1448-49ce-af7c-5cd15e590b5b
stan_prop_2 = "
functions {
  // exponential prior of epsilon times the binomial likelihood, to integrate epsilon out (golf_log_lik.stan)
  real integrand(real z, real notused, array[] real theta, array[] real X_j, array[] int data_j) {
    real sigma_epsilon = theta[1];
    real p_j = theta[2];
    real p = (z < 1) ? exp(exponential_lpdf(z | 1 / sigma_epsilon) + binomial_lpmf(data_j[2] | data_j[1], p_j * (1 - z))) : 0;
    return (is_inf(p) || is_nan(p)) ? 0 : p;
  }
}
data {
  int J;
  array[J] int n;
  vector[J] x;
  array[J] int y;
  real r;
  real R;
  real overshot;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
  vector[J] raw_proportion = to_vector(y) ./ to_vector(n);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
  real<lower=0> sigma_epsilon;
  vector<lower=0, upper=1>[J] epsilon;
  real<lower=0> distance_tolerance;
}
transformed parameters {
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance = Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) -
               Phi(-overshot ./ ((x + overshot)*sigma_distance));
  vector[J] p = p_angle .* p_distance .* (1 - epsilon);
}
model {
  [sigma_angle, sigma_distance] ~ normal(0, 1);
  distance_tolerance ~ lognormal(log(3), .2);
  epsilon ~ exponential(1/sigma_epsilon);
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
  vector[J] residual = raw_proportion - p_angle .* p_distance;
  vector[J] log_lik;   // epsilon integrated out, as golf_log_lik.stan
  for (j in 1:J) {
    log_lik[j] = log(integrate_1d(integrand, 0, positive_infinity(), {sigma_epsilon, p_angle[j] * p_distance[j]},
                                  {0.0}, {n[j], y[j]}, 1e-6));
  }
}
";

# ╔═╡ e85d6c79-8ff8-4653-8dbc-c37b188d8e70
stan_prop_3 = "
functions {
  // exponential prior of epsilon times the binomial likelihood, to integrate epsilon out (golf_log_lik.stan)
  real integrand(real z, real notused, array[] real theta, array[] real X_j, array[] int data_j) {
    real sigma_epsilon = theta[1];
    real p_j = theta[2];
    real p = (z < 1) ? exp(exponential_lpdf(z | 1 / sigma_epsilon) + binomial_lpmf(data_j[2] | data_j[1], p_j * (1 - z))) : 0;
    return (is_inf(p) || is_nan(p)) ? 0 : p;
  }
}
data {
  int J;
  array[J] int n;
  vector[J] x;
  array[J] int y;
  real r;
  real R;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
  vector[J] raw_proportion = to_vector(y) ./ to_vector(n);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
  real<lower=0> sigma_epsilon;
  vector<lower=0, upper=1>[J] epsilon;
  real<lower=0> distance_tolerance;
  real<lower=0> overshot;
}
transformed parameters {
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance = Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) -
               Phi(-overshot ./ ((x + overshot)*sigma_distance));
  vector[J] p = p_angle .* p_distance .* (1 - epsilon);
}
model {
  [sigma_angle, sigma_distance] ~ normal(0, 1);
  distance_tolerance ~ lognormal(log(3), .2);
  overshot ~ lognormal(log(1), .2);
  epsilon ~ exponential(1/sigma_epsilon);
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
  vector[J] residual = raw_proportion - p_angle .* p_distance;
  vector[J] log_lik;   // epsilon integrated out, as golf_log_lik.stan
  for (j in 1:J) {
    log_lik[j] = log(integrate_1d(integrand, 0, positive_infinity(), {sigma_epsilon, p_angle[j] * p_distance[j]},
                                  {0.0}, {n[j], y[j]}, 1e-6));
  }
}
";

# ╔═╡ 9dee520d-0b02-4549-82a0-748b24cf40d2
stan_const_1 = "
data {
  int J;
  array[J] int n;
  vector[J] x;
  array[J] int y;
  real r;
  real R;
  real overshot;
  real distance_tolerance;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
  vector[J] raw_proportion = to_vector(y) ./ to_vector(n);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
  real<lower=0, upper=1> epsilon;
}
transformed parameters {
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance =
    Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) -
    Phi(-overshot ./ ((x + overshot)*sigma_distance));
  vector[J] p = p_angle .* p_distance * (1 - epsilon);
}
model {
  [sigma_angle, sigma_distance] ~ normal(0, 1);
  epsilon ~ exponential(10);
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
  vector[J] residual = raw_proportion - p;
  vector[J] log_lik;
  for (j in 1:J) log_lik[j] = binomial_lpmf(y[j] | n[j], p[j]);
}
";

# ╔═╡ deb906ad-78f7-465b-bc68-6209549272da
stan_const_2 = "
data {
  int J;
  array[J] int n;
  vector[J] x;
  array[J] int y;
  real r;
  real R;
  real overshot;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
  vector[J] raw_proportion = to_vector(y) ./ to_vector(n);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
  real<lower=0, upper=1> epsilon;
  real<lower=0> distance_tolerance;
}
transformed parameters {
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance = Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) -
               Phi(-overshot ./ ((x + overshot)*sigma_distance));
  vector[J] p = p_angle .* p_distance * (1 - epsilon);
}
model {
  [sigma_angle, sigma_distance] ~ normal(0, 1);
  distance_tolerance ~ lognormal(log(3), .2);
  epsilon ~ exponential(10);
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
  vector[J] residual = raw_proportion - p;
  vector[J] log_lik;
  for (j in 1:J) log_lik[j] = binomial_lpmf(y[j] | n[j], p[j]);
}
";

# ╔═╡ 019648b8-9299-4b60-aa9b-b96e0de38f78
stan_const_3 = "
data {
  int J;
  array[J] int n;
  vector[J] x;
  array[J] int y;
  real r;
  real R;
}
transformed data {
  vector[J] threshold_angle = asin((R-r) ./ x);
  vector[J] raw_proportion = to_vector(y) ./ to_vector(n);
}
parameters {
  real<lower=0> sigma_angle;
  real<lower=0> sigma_distance;
  real<lower=0, upper=1> epsilon;  // epsilon is now a scalar, a single number for all distances!
  real<lower=0> distance_tolerance;
  real<lower=0> overshot;
}
transformed parameters {
  vector[J] p_angle = 2*Phi(threshold_angle / sigma_angle) - 1;
  vector[J] p_distance = Phi((distance_tolerance - overshot) ./ ((x + overshot)*sigma_distance)) -
               Phi(-overshot ./ ((x + overshot)*sigma_distance));
  vector[J] p = p_angle .* p_distance * (1 - epsilon);
}
model {
  [sigma_angle, sigma_distance] ~ normal(0, 1);
  distance_tolerance ~ lognormal(log(3), .2);
  overshot ~ lognormal(log(1), .2);
  epsilon ~ exponential(10);
  y ~ binomial(n, p);
}
generated quantities {
  real sigma_degrees = sigma_angle * 180 / pi();
  vector[J] residual = raw_proportion - p;
  vector[J] log_lik;
  for (j in 1:J) log_lik[j] = binomial_lpmf(y[j] | n[j], p[j]);
}
";

# ╔═╡ f2e9c2c3-18e0-4102-a0b5-464d3900f2bf
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ cbf682a0-b68a-4028-bc0a-1bedeeebfcf8
if compare_stan
	using CmdStan
end

# ╔═╡ d6fabe70-45d6-4417-be16-69865f7bdb0c
if compare_stan
	# the columns of the DynamicHMC draws that vary (the residual at the shortest distance is
	# constant in models 4 and 6, where p rounds to 1 there)
	stan_params(post) = filter(c -> std(post[!, c]) > 0, names(post))
	res_golf = [compare_with_stan(name, prog, golf_new_data, post; params = stan_params(post), seed = 1, init,
			method = Sample(num_samples = name == "golf_prop_3" ? 2000 : 1000))
		for (name, prog, post, init) in [
			("golf_angle_distance_binomial", stan_angle_distance_binomial, post_3, init_3),
			("golf_angle_distance_normal_with_resids", stan_angle_distance_normal_with_resids, post_4, nothing),
			("golf_angle_distance_binomial_with_logit_errors", stan_angle_distance_binomial_with_logit_errors, post_5, init_5),
			("golf_prop_1", stan_prop_1, post_6, nothing),
			("golf_prop_2", stan_prop_2, post_7, init_7),
			("golf_prop_3", stan_prop_3, post_8, init_8),
			("golf_const_1", stan_const_1, post_9, nothing),
			("golf_const_2", stan_const_2, post_10, init_10),
			("golf_const_3", stan_const_3, post_11, init_11)]]
	stan_comparison = vcat([r.comparison for r in res_golf]...; cols = :union)
end

# ╔═╡ 06cb2626-990d-45e8-bab4-77b20a8925ad
if compare_stan
	# the largest |z| of each model
	combine(groupby(stan_comparison, :model), :z => (z -> maximum(abs, z)) => :max_abs_z)
end

# ╔═╡ 95f06644-8a5e-4b53-9769-aa4f3767cfab
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another, the first run of a model including Julia's compilation; the L-BFGS initialization and the generated quantities are not included), `stan_s` the CmdStan run (4 chains in parallel, generated quantities included), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable it built before)."

# ╔═╡ 5df212fa-a657-48cb-aef7-8a8b07c7ed6a
if compare_stan
	stan_timing = DataFrame([r.timing for r in res_golf])
end

# ╔═╡ Cell order:
# ╠═858246fb-a485-425a-9135-66396b820280
# ╠═ea46f924-3d2e-4955-9f04-42cc3f6fc687
# ╠═f55c5f93-101f-48ba-95c8-32703ead4d4c
# ╟─fe12ad92-07a0-47f4-81e3-0a4a1366c350
# ╟─6e24340f-f7e7-406e-b4f3-6229b1a05251
# ╠═5143816d-33d5-4ed8-8f9d-40b0f1d9d4b3
# ╟─4bb9cab9-43be-43d9-8bd8-3ed87b848662
# ╠═d653e3f7-2c1a-434d-afe3-bcd40806e864
# ╠═f9abbffc-79d3-44bc-b9fa-da968385d77e
# ╠═f6602900-aa15-44f0-a7fe-a7657f1d96a7
# ╠═4ce9e3d5-8513-4935-947f-30fcb403afe3
# ╠═cc1fc18e-4cdc-4819-81f9-f7483e011f2f
# ╟─6a2714e9-304c-4923-9837-09290f7089be
# ╠═5ca1cb3a-67a8-4f80-b41d-f198857b4de1
# ╠═22736428-4603-4ef2-856e-103fbe9b3bb8
# ╟─55473933-e4c3-423b-b8ba-806d5b867aba
# ╠═8a49cd31-1fa3-41eb-a090-b0dc8fcbc49a
# ╠═d2b8703c-e3ce-4392-a80d-a36b9e335220
# ╟─2d2702bf-b21e-40d4-a98d-d6f9a23a4ca8
# ╠═a72bcf1d-c3d8-4f62-94ed-49abb50011d6
# ╠═5608021a-8bdc-4b03-8b9d-44c013e60ca2
# ╟─b3e7cc44-13db-4882-ad58-69e229e1781b
# ╠═bff941d3-ed0a-457c-96a5-6002e85f33c6
# ╟─fe1c66de-5a73-4d90-acbe-5d2cdf75068a
# ╠═3158c5ca-2333-4e0e-b825-eb3503eab273
# ╠═e4d5f069-0651-4435-9d18-602d84a9a0b4
# ╠═61c13b5c-4787-4261-a2d1-bfb05114b6a9
# ╟─65583445-7b9c-4baf-8af5-54cfd4cbd1ed
# ╠═56cff6f0-1540-4430-8711-460cfaefed93
# ╠═99ecc2dd-ec27-4686-8ea7-797efabbced2
# ╠═a7fc563a-e82b-41aa-8a81-4afcbfcab097
# ╟─45f0b153-61cd-4594-aa14-33e885c6ca60
# ╠═26d39f2e-2194-458d-8a0b-8bdcfa0481ea
# ╟─25b736ee-f29f-464b-b760-db1cdd675aae
# ╠═6c183132-1375-45c4-af05-5da733bf9b8c
# ╠═36eefff5-46f9-46cd-9164-01b379a49e3d
# ╟─3fcc909e-89cd-4d39-a447-76dd66280594
# ╠═a65bc832-73b1-4a22-ad2d-b5c547075c1f
# ╠═15b22516-c2ae-43a6-a376-8f29f3eb6d82
# ╟─4905b2cf-fbeb-4aa3-8b3a-2adabdf2c39e
# ╠═fbacb462-12fb-43be-a569-1616ea7ce487
# ╟─36bdaf19-e67f-4fd0-9ebe-c70d4b5cca79
# ╠═72da0703-dbdc-4e36-a573-40bdbca3ae91
# ╠═ade361db-38b3-4e9f-a252-9480e7b5b8a7
# ╟─ea54b69e-99ef-4509-b272-5b5eb854f975
# ╠═81ba35a0-3f41-4247-a924-4e604ac3134b
# ╟─e637843f-0031-47b5-a3c0-7d815bf3cee3
# ╠═78e1eae6-799c-4b6b-8e11-3aea6b4c1223
# ╟─0bafda84-1aa9-4b84-841e-0472bfbdf03f
# ╠═25988483-d9f2-4857-ac52-46b711881e8e
# ╟─31fd0c75-8686-469a-a908-26c287b26063
# ╠═06915425-398a-41af-9799-a7f1800adf12
# ╠═c5b0f605-9877-44f2-8213-929ec3946571
# ╟─abd6721e-b51e-4a88-87ba-1115aad4bd4e
# ╠═347b13d9-2457-47c7-8ee1-32507d96c58d
# ╠═9eb66ae2-cb7c-4731-abc2-50a0de81dd09
# ╠═0fc8e569-271c-48f9-8a84-80b3e4630c2c
# ╟─606d6195-76f5-47c8-a9b9-bed9da0a2261
# ╟─ec6ee362-de3d-421b-9521-a1520112d0f4
# ╠═3aeb3044-5035-4c83-b0d1-3ec899dee728
# ╠═aafd6718-1f16-49ab-a350-052a55cc0748
# ╠═d2f463dd-7c19-4a6e-a226-4cd9b048981c
# ╠═9293bf77-4dc6-4dd2-b2d0-fa76ba7e6469
# ╠═3149a7e5-1448-49ce-af7c-5cd15e590b5b
# ╠═e85d6c79-8ff8-4653-8dbc-c37b188d8e70
# ╠═9dee520d-0b02-4549-82a0-748b24cf40d2
# ╠═deb906ad-78f7-465b-bc68-6209549272da
# ╠═019648b8-9299-4b60-aa9b-b96e0de38f78
# ╠═f2e9c2c3-18e0-4102-a0b5-464d3900f2bf
# ╠═cbf682a0-b68a-4028-bc0a-1bedeeebfcf8
# ╠═d6fabe70-45d6-4417-be16-69865f7bdb0c
# ╠═06cb2626-990d-45e8-bab4-77b20a8925ad
# ╟─95f06644-8a5e-4b53-9769-aa4f3767cfab
# ╠═5df212fa-a657-48cb-aef7-8a8b07c7ed6a
