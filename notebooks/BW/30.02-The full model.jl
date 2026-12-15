### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ b36ad0dd-e9a2-4301-8ff4-d97ce259a46a
using Pkg

# ╔═╡ 2031c077-e3be-4e4b-8e71-f2e9248c3b17
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 1f042866-d1d3-4002-84ec-c54a577818d3
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport

	# L-BFGS for the initial values (in place of Stan's Pathfinder)
	using Optim
	const FD = BayesianWorkflowDHMCPlutoSupport.ForwardDiff
end

# ╔═╡ 0b216b09-0b85-4052-b7b4-38dcc4cc11e3
md" ## Chapter 30.4 - Challenge of multimodality, differential equation for planetary motion: the full model."

# ╔═╡ 6bc5d037-13f4-47a2-a21c-66060d4b5bc1
md" ##### Set page layout for notebook."

# ╔═╡ 82c22d73-6980-4937-adfd-4626ce53f84e
notebook_layout()

# ╔═╡ 210f240b-b428-4619-9a9e-5792d22f3976
md"""
The full model also estimates the initial position and momentum and the position of the star. The star's position has an effect similar to that of ``k``, which the conditional likelihood shows; Pathfinder initialization again gives well-mixing chains.

As in notebook 30.01: the Stan program is translated to a DynamicHMC.jl model (shown below its Stan code) and runs only in the comparison section at the end (`BWP_STAN=true`); the positions come from the closed-form solution of the Kepler problem (`kepler_positions`) instead of Stan's `ode_rk45_tol`; and L-BFGS optimizations from Stan's default initial values (`optim_runs`) take the place of Pathfinder.
"""

# ╔═╡ 8fcbe4dd-d2fd-4151-bfae-27104d433bd4
md" ### 30.4 Analyzing the full model."

# ╔═╡ 95575413-d44b-437e-8ef8-dba2fd8eb472
md"
The simulated data of notebook 30.01.
"

# ╔═╡ db0c3807-89e8-4dfd-8f4c-a1f51afc7677
begin
	q_data = CSV.read(bw_datadir("planetary", "q_obs.csv"), DataFrame)
	q_obs = [q_data.qx q_data.qy]
	ts = q_data.t
	size(q_obs)
end

# ╔═╡ 4c173b8b-c71e-4e5a-b7be-620b7acdcb1f
# leapfrog integration of Hamilton's equations (as `solve_trajectory` in the book's tools.R),
# positions at the observation times ts
function solve_trajectory(q0, p0, dt, k, m, ts; star = [0.0, 0.0])
	dp_dt(q) = -k .* (q .- star) ./ sqrt(sum(abs2, q .- star))^3
	q_s = fill(NaN, length(ts), 2)
	q = copy(q0); p = copy(p0); t = 0.0; n = 1
	while t <= ts[end] + dt / 2
		if n <= length(ts) && abs(t - ts[n]) < dt / 10
			q_s[n, :] .= q
			n += 1
		end
		p = p .+ 0.5 * dt .* dp_dt(q)
		q = q .+ p ./ m .* dt
		p = p .+ 0.5 * dt .* dp_dt(q)
		t += dt
	end
	q_s
end;

# ╔═╡ 3385c73c-9f67-4edb-8820-73b83bb14806
loglik(q_sim; sigma = 0.01) = sum(logpdf.(Normal.(q_sim[:, 1], sigma), q_obs[:, 1])) + sum(logpdf.(Normal.(q_sim[:, 2], sigma), q_obs[:, 2]));

# ╔═╡ 85deb67e-3ef6-4b34-a43f-19178c53afa8
begin
	star_x = -0.5:0.01:0.8
	lk_x = [loglik(solve_trajectory([1.0, 0.0], [0.0, 1.0], 0.001, 1.0, 1.0, ts; star = [x, 0.0])) for x in star_x]
	grid_x = -0.5:0.05:0.8; grid_y = -0.5:0.05:0.5
	lk_xy = [loglik(solve_trajectory([1.0, 0.0], [0.0, 1.0], 0.001, 1.0, 1.0, ts; star = [x, y])) for x in grid_x, y in grid_y]
	(maximum_at_x = star_x[argmax(lk_x)], maximum_at_xy = (grid_x[argmax(lk_xy)[1]], grid_y[argmax(lk_xy)[2]]))
end

# ╔═╡ 6132e9e0-c410-4a4a-845f-c92d1120e1d4
let
	f = Figure(; size = (1000, 400))
	ax1 = Axis(f[1, 1]; title = "a)", xlabel = "q*ˣ", ylabel = "Conditional log likelihood")
	lines!(ax1, star_x, lk_x; color = :black)
	ax2 = Axis(f[1, 2]; title = "b)", xlabel = "q*ˣ", ylabel = "q*ʸ")
	hm = heatmap!(ax2, grid_x, grid_y, lk_xy; colormap = :viridis)
	Colorbar(f[1, 3], hm; label = "log likelihood")
	f
end

# ╔═╡ 81e6072e-0196-4160-ba8b-2a81fc2c13d0
md"
Figure 30.4: the conditional log likelihood when varying the star's position with the other parameters fixed: (a) only the ``x``-coordinate, (b) both coordinates. The local modes support the conjecture that moving the star acts like changing ``k``.
"

# ╔═╡ d0a1a238-2c13-4698-a2b8-ae207763e76e
md"""
###### Helper: the closed-form solution of the Kepler problem. With ``\mu = k / m``, relative position ``R = q - q^*`` and velocity ``V = p / m``, the position at time ``t`` is ``R(t) = f R_0 + g V_0``, with the Lagrange coefficients ``f`` and ``g`` written in universal variables (valid for elliptic, parabolic and hyperbolic orbits). The universal anomaly ``\chi`` solves the universal Kepler equation, solved here by a safeguarded Newton iteration in Float64; one more Newton step in the number type of the parameters then gives the exact derivatives for ForwardDiff (implicit function theorem). It agrees with a leapfrog integration with a tiny time step (``10^{-5}``) to about ``10^{-10}`` for ``k = 1``.
"""

# ╔═╡ 40274e9d-5d09-406f-a890-e14b99d63506
begin
	# Helper (closed-form solution of the Kepler problem, in place of Stan's ODE solvers)
	# Stumpff functions S(z) and C(z)
	function stumpff(z)
		isfinite(z) || return (z * NaN, z * NaN)
		if z > 1e-2
			s = sqrt(z)
			((s - sin(s)) / s^3, (1 - cos(s)) / z)
		elseif z < -1e-2
			s = sqrt(-z)
			((sinh(s) - s) / s^3, (cosh(s) - 1) / -z)
		else
			(1 / 6 - z / 120 + z^2 / 5040 - z^3 / 362880, 1 / 2 - z / 24 + z^2 / 720 - z^3 / 40320)
		end
	end
	# the universal Kepler equation F(χ) = 0 at time Δt, and F'(χ) (= the distance r > 0)
	function kepler_F(χ, Δt, r0, σ0, α, sμ)
		z = α * χ^2
		S, C = stumpff(z)
		(σ0 * χ^2 * C + (1 - α * r0) * χ^3 * S + r0 * χ - sμ * Δt,
		 σ0 * χ * (1 - z * S) + (1 - α * r0) * χ^2 * C + r0)
	end
	# safeguarded Newton iteration (Float64): F is increasing, the root is kept in (lo, hi)
	function kepler_chi(Δt, r0, σ0, α, sμ, χ, lo)
		hi = Inf
		for _ in 1:200
			f, d = kepler_F(χ, Δt, r0, σ0, α, sμ)
			if !isfinite(f) || f > 0
				hi = χ
			else
				lo = χ
			end
			χn = isfinite(f) && isfinite(d) && d > 0 ? χ - f / d : NaN
			if !(lo < χn < hi)
				χn = isfinite(hi) ? (lo + hi) / 2 : 2 * χ + 1
			end
			abs(χn - χ) <= 1e-14 * (1 + abs(χ)) && return χn
			χ = χn
		end
		χ
	end
	# positions (length(ts) × 2) at times ts > 0 of a planet with q(0) = q0 and dq/dt(0) = v0,
	# attracted by a star fixed at `star`, with μ = k / m
	function kepler_positions(q0, v0, μ, star, ts)
		R0 = (q0[1] - star[1], q0[2] - star[2])
		V0 = (v0[1], v0[2])
		r0 = sqrt(R0[1]^2 + R0[2]^2)
		sμ = sqrt(μ)
		σ0 = (R0[1] * V0[1] + R0[2] * V0[2]) / sμ
		α = 2 / r0 - (V0[1]^2 + V0[2]^2) / μ
		out = Matrix{typeof(r0 * σ0 * α)}(undef, length(ts), 2)
		vals = FD.value.((r0, σ0, α, sμ))
		χp, tp = 0.0, 0.0
		for (n, t) in enumerate(ts)
			χ̂ = kepler_chi(t, vals..., χp + vals[4] * (t - tp) / vals[1], χp)
			f, d = kepler_F(χ̂, t, r0, σ0, α, sμ)
			χ = χ̂ - f / d       # one Newton step in the parameters' number type: exact derivatives
			S, C = stumpff(α * χ^2)
			fl = 1 - χ^2 / r0 * C
			gl = t - χ^3 * S / sμ
			out[n, 1] = fl * R0[1] + gl * V0[1] + star[1]
			out[n, 2] = fl * R0[2] + gl * V0[2] + star[2]
			χp, tp = χ̂, t
		end
		out
	end
end;

# ╔═╡ 5e32ca63-780d-461b-addd-b67daee18089
md"""
###### The Stan program (`stan_planetary_motion_star`) and its DynamicHMC translation below it. The ODE solution `y` is the closed-form `kepler_positions` (``m = 1``, so ``p_0`` is also the initial velocity). In Stan, `p0` is unconstrained and `p0[2] ~ lognormal(0, 1)` rejects non-positive values; the translation does the same (log density ``-\infty`` for ``p_{0,2} \le 0``), so the posterior is the same. The `generated quantities` are computed from the draws below.
```stan
functions {
  vector ode(real t, vector y, real k, vector star, real m) {
    vector[2] q = y[1:2];
    vector[2] p = y[3:4];
    
    real r_cube = pow(dot_self(q - star), 1.5);
    
    vector[4] dydt;
    dydt[1:2] = p / m;
    dydt[3:4] = -k * (q - star) / r_cube;
    
    return dydt;
  }
}
data {
  int N;
  array[N, 2] real q_obs;
  array[N] real time;
  
  real<lower=0> sigma;
}
transformed data {
  real t0 = 0;
  int N_coord = 2;
  real m = 1.0;
  
  real<lower=0> sigma_x = sigma;
  real<lower=0> sigma_y = sigma;
  
  // ODE solver parameters
  real rel_tol = 1e-6;
  real abs_tol = 1e-6;
  int max_steps = 1000;
}
parameters {
  real<lower=0> k;
  vector[N_coord] q0;
  vector[N_coord] p0;
  vector[N_coord] star;
}
transformed parameters {
  vector[N_coord * 2] y0 = append_row(q0, p0);
  array[N] vector[N_coord * 2] y =
    ode_rk45_tol(ode, y0, t0, time, rel_tol, abs_tol, max_steps, k, star, m);
}
model {
  k ~ normal(1, 0.001); // prior derive based on solar system 
  // (still pretty uninformative)
  
  p0[1] ~ normal(0, 1);
  p0[2] ~ lognormal(0, 1); // impose p0 to be positive.
  q0 ~ normal(0, 1);
  star ~ normal(0, 0.5);
  
  q_obs[ : , 1] ~ normal(y[ : , 1], sigma_x);
  q_obs[ : , 2] ~ normal(y[ : , 2], sigma_y);
}
generated quantities {
  array[N] real qx_pred;
  array[N] real qy_pred;
  
  qx_pred = normal_rng(y[ : , 1], sigma_x);
  qy_pred = normal_rng(y[ : , 2], sigma_y);
}
```
"""

# ╔═╡ d72b6659-bd6e-417a-8f5c-bfdf62bfe0eb
begin
	struct PlanetaryMotionStar
		q_obs::Matrix{Float64}     # N × 2
		time::Vector{Float64}
		sigma::Float64
	end
	# the positions y[:, 1:2] (m = 1)
	planet_positions(m::PlanetaryMotionStar, θ) = kepler_positions(θ.q0, θ.p0, θ.k, θ.star, m.time)
	function (m::PlanetaryMotionStar)(θ)
		(; k, q0, p0, star) = θ
		p0[2] > 0 || return -Inf
		y = planet_positions(m, θ)
		all(isfinite, y) || return -Inf
		logpdf(Normal(1, 0.001), k) + logpdf(Normal(0, 1), p0[1]) + logpdf(LogNormal(0, 1), p0[2]) +
			sum(logpdf.(Normal(0, 1), q0)) + sum(logpdf.(Normal(0, 0.5), star)) +
			sum(logpdf.(Normal.(y, m.sigma), m.q_obs))
	end
	t_planetary_motion_star = as((k = asℝ₊, q0 = as(Vector, 2), p0 = as(Vector, 2), star = as(Vector, 2)))
	data_star = (N = 40, q_obs, time = collect(ts), sigma = 0.01)
	m_star = PlanetaryMotionStar(q_obs, data_star.time, data_star.sigma)
end;

# ╔═╡ 88a6c728-d2d9-4f20-8d25-68805dba4391
md"
The book initializes 40 Pathfinder paths from uniform(-2, 2) and runs MCMC from Pathfinder draws. Here: 40 L-BFGS optimizations of the same target from uniform(-2, 2) starting points; a run that starts with ``p_{0,2} \le 0`` (outside the support) fails at once, as Pathfinder paths fail. In place of the Pareto ``\hat{k}`` of Pathfinder's importance sampling, the Pareto ``\hat{k}`` of importance sampling with a normal (Laplace) approximation at the best optimum as the proposal.
"

# ╔═╡ 6b7fe0d9-99f9-4a1a-a132-960c4380ff3f
# Helper, candidate for the support package (in place of multi-path Pathfinder; optim_init of 25.02
# returns only the best run): L-BFGS on the unconstrained scale, with the log Jacobian of `t` (the target
# of Pathfinder and of Stan's lp__), from `starts` random starting points uniform on (-2, 2), as Stan's
# default inits. One row per run: the log density at the end (-Inf: the run failed, e.g. it started
# outside the support), whether L-BFGS converged, and the end point on the scale of the parameters.
function optim_runs(model, t; starts = 40, rng = Xoshiro(1))
	function f(x)
		θ, logjac = TransformVariables.transform_and_logjac(t, x)
		v = model(θ) + logjac
		isfinite(v) ? -v : oftype(v, Inf)
	end
	g!(G, x) = FD.gradient!(G, f, x)
	fits = [Optim.optimize(f, g!, 4 .* rand(rng, TransformVariables.dimension(t)) .- 2, Optim.LBFGS(),
		Optim.Options(iterations = 2000)) for _ in 1:starts]
	DataFrame(run = 1:starts, lp = -Optim.minimum.(fits), converged = Optim.converged.(fits),
		θ = [TransformVariables.transform(t, Optim.minimizer(r)) for r in fits])
end;

# ╔═╡ ef34e6fa-9c1a-4a84-87c4-64175c827419
# Helper, candidate for the support package: a normal (Laplace) approximation on the unconstrained
# scale of `t` at the optimum θ̂ (Hessian by central differences of the gradient, as dhmc_laplace of
# 11.09), used as importance sampling proposal for the posterior, as Pathfinder uses its normal
# approximations. Returns the Pareto k of the importance ratios (k < 0.7: a good approximation).
function laplace_pareto_k(model, t, θ̂; ndraws = 1000, rng = Xoshiro(1), h = 1e-5)
	ℓ = TransformedLogDensity(t, model)
	∇ℓ = BayesianWorkflowDHMCPlutoSupport.ADgradient(:ForwardDiff, ℓ)
	grad(x) = LogDensityProblems.logdensity_and_gradient(∇ℓ, x)[2]
	x̂ = collect(Float64, TransformVariables.inverse(t, θ̂))
	d = length(x̂)
	H = reduce(hcat, [(grad(x̂ .+ h .* (1:d .== i)) .- grad(x̂ .- h .* (1:d .== i))) ./ 2h for i in 1:d])
	q = MvNormal(x̂, inv(Symmetric(-(H + H') / 2)))
	X = rand(rng, q, ndraws)
	importance_weights([LogDensityProblems.logdensity(ℓ, x) - logpdf(q, x) for x in eachcol(X)])[2]
end;

# ╔═╡ 03798c97-522e-4e34-a2fb-7f16a6c75163
begin
	t_opt2 = @elapsed opt2 = optim_runs(m_star, t_planetary_motion_star; starts = 40, rng = Xoshiro(123))
	init2 = opt2.θ[argmax(opt2.lp)]
	pareto_k = laplace_pareto_k(m_star, t_planetary_motion_star, init2; rng = Xoshiro(123))
	(seconds = round(t_opt2; digits = 1), failed = count(!isfinite, opt2.lp),
	 main_mode = count(lp -> lp > maximum(opt2.lp) - 10, opt2.lp),
	 minor_modes = count(lp -> isfinite(lp) && lp <= maximum(opt2.lp) - 10, opt2.lp),
	 pareto_k = round(pareto_k; digits = 2), init = init2)
end

# ╔═╡ 08a00da0-faad-4413-8d5a-f3f1e07133f5
# Helper, candidate for the support package.
# Convergence summary of a DynamicHMC result for some variables: R-hat, bulk and tail ESS,
# and the numbers of divergent transitions and of transitions that hit the maximum tree
# depth (10, DynamicHMC's default as Stan's), as the CmdStan notebook's `diagnostics(fit, vars)`.
function diagnostics(r, vars)
	A = draws_array(r)
	ts = reduce(vcat, [c.tree_statistics for c in r.chains])
	ndiv = count(t -> DynamicHMC.is_divergent(t.termination), ts)
	nmax = count(t -> t.termination == DynamicHMC.REACHED_MAX_DEPTH, ts)
	DataFrame(map(vars) do v
		x = A[:, :, findfirst(==(v), r.names)]
		(variable = v, mean = mean(x), sd = std(vec(x)), q5 = quantile(vec(x), 0.05), q95 = quantile(vec(x), 0.95),
		 rhat = rhat(x), ess_bulk = ess_bulk(x), ess_tail = ess_tail(x),
		 divergent = ndiv, treedepth_hits = nmax)
	end)
end;

# ╔═╡ a8d7ddd1-fbf3-4c9b-99ce-4fb9f57c1fb7
md"
8 chains with 500 warmup (DynamicHMC's stages shortened to Stan's 500 iterations) and 500 sampling iterations, all starting at the best optimum. The posterior has strong correlations (e.g. between the star's position and the initial state), so the chains use a dense metric (`M = Symmetric`): with Stan's diagonal metric the NUTS trees are about twice as deep (tree depth 7 instead of 4-5) and the run takes about twice as long.
"

# ╔═╡ 36688299-d1b5-4cfc-a5c9-415988626eed
begin
	warmup_500_dense = default_warmup_stages(; doubling_stages = 4, M = Symmetric)
	t_fit2p = @elapsed r2p = dhmc_sample(m_star, t_planetary_motion_star; nchains = 8, ndraws = 500,
		warmup_stages = warmup_500_dense, init = init2, rng = Xoshiro(123))
	post2p = posterior_df(r2p)
	(seconds = round(t_fit2p; digits = 1),
	 summary = diagnostics(r2p, ["k", "q0.1", "q0.2", "p0.1", "p0.2", "star.1", "star.2"]))
end

# ╔═╡ e50b805d-d78b-4230-ba63-2bf7ea888513
md"
Book: 40 Pathfinder paths take 3 seconds, 29 of 40 fail but fast, the Pareto ``\hat{k}`` diagnostic indicates a good approximation, and MCMC with 8 chains takes 25 seconds with good diagnostics.
"

# ╔═╡ 9490e1ce-a46f-4d4d-80e6-211d5e7c5e7c
# Stan's generated quantities qx_pred, qy_pred per draw, and their per-chain medians
function pred_medians(post, positions; rng = Xoshiro(2), sigma = 0.01)
	reduce(vcat, map(sort(unique(post.chain))) do c
		d = post[post.chain .== c, :]
		preds = [positions(row) .+ sigma .* randn(rng, 40, 2) for row in eachrow(d)]
		DataFrame(chain = c, t = 1:40,
			qx_pred_median = [median(p[t, 1] for p in preds) for t in 1:40],
			qy_pred_median = [median(p[t, 2] for p in preds) for t in 1:40])
	end)
end;

# ╔═╡ 13a374cd-49a7-4812-9e93-3b941c0a50d4
# observed positions and the per-chain posterior median predictions (as ppc_plot2D in the book's tools.R)
function ppc_per_chain(preds, q_obs; stars = nothing)
	f = Figure(; size = (900, 850))
	for c in 1:8
		d = preds[preds.chain .== c, :]
		ax = Axis(f[cld(c, 3), mod1(c, 3)]; title = "chain $c", aspect = DataAspect())
		scatter!(ax, q_obs[:, 1], q_obs[:, 2]; marker = :cross, color = (:black, 0.5), markersize = 8)
		lines!(ax, d.qx_pred_median, d.qy_pred_median; color = :steelblue, linewidth = 2)
		stars === nothing || scatter!(ax, [stars[c][1]], [stars[c][2]]; marker = :star5, color = :orange, markersize = 14)
	end
	f
end;

# ╔═╡ 2841da25-38af-475c-846f-08cbab1b408c
let
	post = insertcols(post2p, 1, :chain => repeat(1:8; inner = 500))
	preds = pred_medians(post, row -> planet_positions(m_star,
		(k = row.k, q0 = [row["q0.1"], row["q0.2"]], p0 = [row["p0.1"], row["p0.2"]], star = [row["star.1"], row["star.2"]])))
	stars = [[median(post[post.chain .== c, "star.1"]), median(post[post.chain .== c, "star.2"])] for c in 1:8]
	ppc_per_chain(preds, q_obs; stars)
end

# ╔═╡ dfda22ea-a70c-4365-808d-cf57081ff974
md"
Figure 30.5b: the data and the posterior median predictions of each chain for the full model with L-BFGS initialization (Pathfinder in the book), with the median position of the star: all chains agree with the observations.
"

# ╔═╡ fcd95189-9307-40e0-9502-720ed73dcfe1
md" ### Comparison with Stan.

###### The Stan program of the full model, run with CmdStan.jl from the same initial values (8 chains, 500 + 500 iterations, Stan's diagonal metric), against the DynamicHMC draws `post2p`. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 23f96719-1e1d-45b6-adb3-c531a35a5e62
stan_planetary_motion_star = "
functions {
  vector ode(real t, vector y, real k, vector star, real m) {
    vector[2] q = y[1:2];
    vector[2] p = y[3:4];
    
    real r_cube = pow(dot_self(q - star), 1.5);
    
    vector[4] dydt;
    dydt[1:2] = p / m;
    dydt[3:4] = -k * (q - star) / r_cube;
    
    return dydt;
  }
}
data {
  int N;
  array[N, 2] real q_obs;
  array[N] real time;
  
  real<lower=0> sigma;
}
transformed data {
  real t0 = 0;
  int N_coord = 2;
  real m = 1.0;
  
  real<lower=0> sigma_x = sigma;
  real<lower=0> sigma_y = sigma;
  
  // ODE solver parameters
  real rel_tol = 1e-6;
  real abs_tol = 1e-6;
  int max_steps = 1000;
}
parameters {
  real<lower=0> k;
  vector[N_coord] q0;
  vector[N_coord] p0;
  vector[N_coord] star;
}
transformed parameters {
  vector[N_coord * 2] y0 = append_row(q0, p0);
  array[N] vector[N_coord * 2] y =
    ode_rk45_tol(ode, y0, t0, time, rel_tol, abs_tol, max_steps, k, star, m);
}
model {
  k ~ normal(1, 0.001); // prior derive based on solar system 
  // (still pretty uninformative)
  
  p0[1] ~ normal(0, 1);
  p0[2] ~ lognormal(0, 1); // impose p0 to be positive.
  q0 ~ normal(0, 1);
  star ~ normal(0, 0.5);
  
  q_obs[ : , 1] ~ normal(y[ : , 1], sigma_x);
  q_obs[ : , 2] ~ normal(y[ : , 2], sigma_y);
}
generated quantities {
  array[N] real qx_pred;
  array[N] real qy_pred;
  
  qx_pred = normal_rng(y[ : , 1], sigma_x);
  qy_pred = normal_rng(y[ : , 2], sigma_y);
}
";

# ╔═╡ 2603913a-913f-444e-aa7d-848815640fbd
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ aaee5736-eee3-4b62-a049-4ebe69b7fdea
if compare_stan
	using CmdStan
end

# ╔═╡ c99d18be-042c-4695-8f2e-499e36b587bb
if compare_stan
	res_star = compare_with_stan("planetary_motion_star", stan_planetary_motion_star, data_star, post2p;
		seed = 123, init = init2, num_chains = 8, method = Sample(num_warmup = 500, num_samples = 500))
	stan_comparison = vcat(res_star.comparison; cols = :union)
end

# ╔═╡ 919906ff-5d8f-4a4c-9cff-399c73809556
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (8 chains one after another, including Julia's compilation of the model; the L-BFGS initialization is not included), `stan_s` the CmdStan run (8 chains in parallel, generated quantities included), `stan_chains_s` Stan's own time of the 8 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable it built before)."

# ╔═╡ 39f22a6e-1d7f-4c50-ab6e-c16badf1cd01
if compare_stan
	stan_timing = DataFrame([res_star.timing])
end

# ╔═╡ Cell order:
# ╠═b36ad0dd-e9a2-4301-8ff4-d97ce259a46a
# ╠═2031c077-e3be-4e4b-8e71-f2e9248c3b17
# ╠═1f042866-d1d3-4002-84ec-c54a577818d3
# ╟─0b216b09-0b85-4052-b7b4-38dcc4cc11e3
# ╟─6bc5d037-13f4-47a2-a21c-66060d4b5bc1
# ╠═82c22d73-6980-4937-adfd-4626ce53f84e
# ╟─210f240b-b428-4619-9a9e-5792d22f3976
# ╟─8fcbe4dd-d2fd-4151-bfae-27104d433bd4
# ╟─95575413-d44b-437e-8ef8-dba2fd8eb472
# ╠═db0c3807-89e8-4dfd-8f4c-a1f51afc7677
# ╠═4c173b8b-c71e-4e5a-b7be-620b7acdcb1f
# ╠═3385c73c-9f67-4edb-8820-73b83bb14806
# ╠═85deb67e-3ef6-4b34-a43f-19178c53afa8
# ╠═6132e9e0-c410-4a4a-845f-c92d1120e1d4
# ╟─81e6072e-0196-4160-ba8b-2a81fc2c13d0
# ╟─d0a1a238-2c13-4698-a2b8-ae207763e76e
# ╠═40274e9d-5d09-406f-a890-e14b99d63506
# ╟─5e32ca63-780d-461b-addd-b67daee18089
# ╠═d72b6659-bd6e-417a-8f5c-bfdf62bfe0eb
# ╟─88a6c728-d2d9-4f20-8d25-68805dba4391
# ╠═6b7fe0d9-99f9-4a1a-a132-960c4380ff3f
# ╠═ef34e6fa-9c1a-4a84-87c4-64175c827419
# ╠═03798c97-522e-4e34-a2fb-7f16a6c75163
# ╠═08a00da0-faad-4413-8d5a-f3f1e07133f5
# ╟─a8d7ddd1-fbf3-4c9b-99ce-4fb9f57c1fb7
# ╠═36688299-d1b5-4cfc-a5c9-415988626eed
# ╟─e50b805d-d78b-4230-ba63-2bf7ea888513
# ╠═9490e1ce-a46f-4d4d-80e6-211d5e7c5e7c
# ╠═13a374cd-49a7-4812-9e93-3b941c0a50d4
# ╠═2841da25-38af-475c-846f-08cbab1b408c
# ╟─dfda22ea-a70c-4365-808d-cf57081ff974
# ╟─fcd95189-9307-40e0-9502-720ed73dcfe1
# ╠═23f96719-1e1d-45b6-adb3-c531a35a5e62
# ╠═2603913a-913f-444e-aa7d-848815640fbd
# ╠═aaee5736-eee3-4b62-a049-4ebe69b7fdea
# ╠═c99d18be-042c-4695-8f2e-499e36b587bb
# ╟─919906ff-5d8f-4a4c-9cff-399c73809556
# ╠═39f22a6e-1d7f-4c50-ab6e-c16badf1cd01
