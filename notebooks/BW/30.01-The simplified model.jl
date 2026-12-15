### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 9db2c6ec-ea3a-462c-9120-72d925a1366d
using Pkg

# ╔═╡ 7a3503b3-a89f-4b50-99f7-0b2081b8f625
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 486f19b6-37f2-4d55-a43f-8a6e41038375
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport

	# L-BFGS for the initial values (in place of Stan's Pathfinder)
	using Optim
	const FD = BayesianWorkflowDHMCPlutoSupport.ForwardDiff
end

# ╔═╡ d0b49e11-46f9-47cd-a511-2b1a8c40809a
md" ## Chapter 30.1-30.3 - Challenge of multimodality, differential equation for planetary motion: the simplified model."

# ╔═╡ f074a6ba-57c7-4924-85ca-f7edf5e37af3
md" ##### Set page layout for notebook."

# ╔═╡ 006f8694-d7c9-49ae-9487-d498769350d8
notebook_layout()

# ╔═╡ d292fae7-54cd-4f17-be4e-f11f2901ac56
md"""
A planet's motion around a star, described by Hamilton's equations, with noisy observations of its position. With simulated data, a simplified model that only estimates the gravitational factor ``k`` shows chains stuck in minor modes. In the book (and the CmdStan notebook) these chains are also slow; Pathfinder initialization solves both problems.

The Stan programs of the CmdStan notebook are translated to DynamicHMC.jl models (each shown below its Stan code); the Stan programs themselves run only in the comparison section at the end of the notebook (`BWP_STAN=true`). Two differences with the CmdStan notebook:

* The project has no ODE solver package. Hamilton's equations for one planet and a fixed star (the Kepler problem) have a closed-form solution, so the positions are computed exactly (see `kepler_positions` below) instead of with Stan's numerical solvers (`ode_bdf_tol`, `ode_rk45_tol`, tolerances ``10^{-6}``). Its cost does not depend on ``k``.
* Pathfinder has no DynamicHMC counterpart in this project. In its place, 40 L-BFGS optimizations (Optim.jl) from Stan's default initial values give the modes, and the MCMC chains start at the best one (`optim_runs` below); the Stan runs of the comparison section start at the same values.
"""

# ╔═╡ 7cc45af1-703e-4550-bda1-ba75ec7c5bfe
md" ### 30.1 Mechanistic model of motion."

# ╔═╡ ff7dc604-a8a0-4cf5-b1ed-e9f816642f15
md"""
###### Helper: the closed-form solution of the Kepler problem. With ``\mu = k / m``, relative position ``R = q - q^*`` and velocity ``V = p / m``, the position at time ``t`` is ``R(t) = f R_0 + g V_0``, with the Lagrange coefficients ``f`` and ``g`` written in universal variables (valid for elliptic, parabolic and hyperbolic orbits). The universal anomaly ``\chi`` solves the universal Kepler equation, solved here by a safeguarded Newton iteration in Float64; one more Newton step in the number type of the parameters then gives the exact derivatives for ForwardDiff (implicit function theorem). It agrees with a leapfrog integration with a tiny time step (``10^{-5}``) to about ``10^{-10}`` for ``k = 1``.
"""

# ╔═╡ e290325e-1303-40d8-b428-1925f60e877e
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

# ╔═╡ 7a73cc6f-c920-4fc5-9d54-db569b78e468
md"
Simulated data: ``k = 1``, ``m = 1``, the star at ``(0, 0)``, ``q_0 = (1, 0)``, ``p_0 = (0, 1)``, 40 observations at ``t = 0.1, ..., 4`` with ``\sigma = 0.01``. The CmdStan notebook simulates them with the Stan program below (Stan's `ode_rk45` and `normal_rng`); Stan's random numbers cannot be reproduced in Julia, so the simulated observations are read from the support package (the CmdStan notebook checks that they are the ones Stan generates with seed 123). The Julia cell below the program computes the exact motion and compares it with the observations.
"

# ╔═╡ 7b961689-0b94-40ec-b68b-0a867bb071e9
md"""
```stan
// It's assumed that the planet orbits a star at position (0, 0),
// and that the mass of the planet is negligable next to that of
// the star (meaning the star doesn't move).

functions {
  vector ode(real t, vector y, real m, real k) {
    vector[2] q = y[1:2];
    vector[2] p = y[3:4];
    real r_cube = pow(dot_self(q), 1.5);
    
    vector[4] dydt;
    dydt[1:2] = p / m;
    dydt[3:4] = -k * q / r_cube;
    
    return dydt;
  }
}
data {
  int N;
  real<lower=0> sigma_x;
  real<lower=0> sigma_y;
}
transformed data {
  // intial state at t = 0
  real t0 = 0;
  int n_coord = 2;
  vector[n_coord] q0 = to_vector({1.0, 0.0});
  vector[n_coord] p0 = to_vector({0.0, 1.0});
  vector[n_coord * 2] y0 = append_row(q0, p0);
  
  // model parameters
  real m = 1.0;
  real k = 1.0;
  
  // exact motion
  array[N] real t;
  for (n in 1 : N) {
    t[n] = (n * 1.0) / 10;
  }
  array[2] real x_r = {m, k};
  array[N] vector[n_coord * 2] y = ode_rk45(ode, y0, t0, t, m, k);
}
parameters {
  real phi;
}
model {
  phi ~ normal(0, 1);
}
generated quantities {
  array[N, 2] real q_obs;
  
  q_obs[ : , 1] = normal_rng(y[ : , 1], sigma_x);
  q_obs[ : , 2] = normal_rng(y[ : , 2], sigma_y);
}
```
"""

# ╔═╡ 65ac7091-1b12-4193-8779-519ded366697
begin
	# the simulation in Julia: the exact motion (m = 1, k = 1), and the observations Stan simulated from it
	ts = (1:40) ./ 10
	q_exact = kepler_positions((1.0, 0.0), (0.0, 1.0), 1.0, (0.0, 0.0), ts)
	q_saved = CSV.read(bw_datadir("planetary", "q_obs.csv"), DataFrame)
	q_obs = [q_saved.qx q_saved.qy]
	(max_difference_saved_times = maximum(abs.(q_saved.t .- ts)),
	 residual_sd_over_sigma = round(std(vec(q_obs .- q_exact)) / 0.01; digits = 2))
end

# ╔═╡ b14b4159-5d7d-4533-9075-7fe73116d618
let
	f = Figure(; size = (500, 450))
	ax = Axis(f[1, 1]; xlabel = "q_x", ylabel = "q_y", aspect = DataAspect())
	scatter!(ax, q_obs[:, 1], q_obs[:, 2]; color = :black, markersize = 6)
	text!(ax, q_obs[1, 1], q_obs[1, 2]; text = "t=1", align = (:left, :center), offset = (6, 0))
	text!(ax, q_obs[40, 1], q_obs[40, 2]; text = "t=40", align = (:left, :center), offset = (6, 0))
	f
end

# ╔═╡ 2bffc060-6da8-43f8-aae9-b4b9a81b2d2b
md" ### 30.2 Analyzing a simplified model."

# ╔═╡ f445ad44-0a60-4d6c-9358-06a56da2c278
md"""
The simplified model estimates only ``k``, with a normal``^+(0, 1)`` prior.

###### The Stan program (`stan_planetary_motion`) and its DynamicHMC translation below it: the ODE solution `y` (a transformed parameter) is the closed-form `kepler_positions`; `real<lower=0> k` is `asℝ₊`. The `generated quantities` (`qx_pred`, `qy_pred`) are computed from the draws below.
```stan
functions {
  vector ode(real t, vector y, real k, real m) {
    vector[2] q = y[1:2];
    vector[2] p = y[3:4];
    
    real r_cube = pow(dot_self(q), 1.5);
    
    vector[4] dydt;
    dydt[1:2] = p / m;
    dydt[3:4] = -k * q / r_cube;
    
    return dydt;
  }
}
data {
  int N;
  array[N, 2] real q_obs;
}
transformed data {
  real t0 = 0;
  int N_coord = 2;
  vector[N_coord] q0 = to_vector({1.0, 0.0});
  vector[N_coord] p0 = to_vector({0.0, 1.0});
  vector[N_coord * 2] y0 = append_row(q0, p0);
  
  real m = 1.0;
  
  array[N] real t;
  for (n in 1:N) {
    t[n] = n * 1.0 / 10;
  }
  
  real<lower=0> sigma_x = 0.01;
  real<lower=0> sigma_y = 0.01;
  
  // ODE solver parameters
  real rel_tol = 1e-6;
  real abs_tol = 1e-6;
  int max_steps = 1000;
}
parameters {
  real<lower=0> k;
}
transformed parameters {
  array[N] vector[N_coord * 2] y =
    ode_bdf_tol(ode, y0, t0, t, rel_tol, abs_tol, max_steps, k, m);
}
model {
  k ~ normal(0, 1);
  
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

# ╔═╡ 1319d142-5ca4-4ae4-8592-140cddfe3b37
begin
	struct PlanetaryMotion
		q_obs::Matrix{Float64}     # N × 2
		t::Vector{Float64}
	end
	# the positions y[:, 1:2] (m = 1, q0 = (1, 0), p0 = (0, 1), star at (0, 0))
	planet_positions(m::PlanetaryMotion, k) = kepler_positions((1.0, 0.0), (0.0, 1.0), k, (0.0, 0.0), m.t)
	function (m::PlanetaryMotion)(θ)
		(; k) = θ
		y = planet_positions(m, k)
		all(isfinite, y) || return -Inf
		logpdf(Normal(0, 1), k) + sum(logpdf.(Normal.(y, 0.01), m.q_obs))
	end
	t_planetary_motion = as((k = asℝ₊,))
	m_planet = PlanetaryMotion(q_obs, collect(ts))
end;

# ╔═╡ e054be0b-1443-49e1-b7ab-3713eeaecca1
md"
8 chains with 500 warmup and 500 sampling iterations, from Stan's default initial values (``\log k^{(0)} \sim \text{uniform}(-2, 2)``). DynamicHMC's warmup is shortened to Stan's 500 iterations (`doubling_stages = 4`: 75 + 25 + 50 + 100 + 200 + 50), and `mcmc_keep_warmup` keeps the warmup draws for the trace plot. In the CmdStan notebook some chains take about an hour, so that run is read from saved draws; with the closed-form solution all chains are fast, and the run is done here.

`lp__` is DynamicHMC's log density on the unconstrained scale (Jacobian included, as Stan's `lp__`, but with the normalizing constants that Stan's `~` drops, so it is shifted by a constant).
"

# ╔═╡ 5df6adb3-94ff-4fd1-812a-09657982f041
begin
	warmup_500 = default_warmup_stages(; doubling_stages = 4)
	∇ℓ_planet = BayesianWorkflowDHMCPlutoSupport.ADgradient(:ForwardDiff, TransformedLogDensity(t_planetary_motion, m_planet))
	runs1 = let rng = Xoshiro(123)
		map(1:8) do c
			q = [4 * rand(rng) - 2]       # log k⁽⁰⁾ ~ uniform(-2, 2), Stan's default
			sec = @elapsed res = DynamicHMC.mcmc_keep_warmup(rng, ∇ℓ_planet, 500; initialization = (; q),
				warmup_stages = warmup_500, reporter = NoProgressReport())
			(; k0 = exp(q[1]), res, sec)
		end
	end
	# all iterations, warmup included
	draws1 = reduce(vcat, map(enumerate(runs1)) do (c, run)
		wm = [s[2] for s in run.res.warmup if s[2] !== nothing]
		lq = vcat([w.posterior_matrix[1, :] for w in wm]..., run.res.inference.posterior_matrix[1, :])
		lp = vcat([w.logdensities for w in wm]..., run.res.inference.logdensities)
		nw = length(lq) - 500
		DataFrame(chain = c, iteration = 1:length(lq), warmup = (1:length(lq)) .<= nw, lp__ = lp, k = exp.(lq))
	end)
	r1 = BayesianWorkflowDHMCPlutoSupport.DHMCResult(t_planetary_motion, ["k"],
		[run.res.inference for run in runs1], [run.sec for run in runs1])
	post1 = draws1[.!draws1.warmup, :]
	rhat_of(d, v) = let x = [d[d.chain .== c, v] for c in sort(unique(d.chain))], n = minimum(length, x)
		rhat(reduce(hcat, [xi[1:n] for xi in x]))
	end
	(rhat_lp = round(rhat_of(post1, :lp__); digits = 2), rhat_k = round(rhat_of(post1, :k); digits = 2))
end

# ╔═╡ ee7f8b25-c645-4888-b9d2-ea2cd09a46b2
leftjoin(combine(groupby(post1, :chain), :k => (x -> round(mean(x); digits = 3)) => :k, :lp__ => (x -> round(mean(x))) => :lp__),
	DataFrame(chain = 1:8, k_init = round.([run.k0 for run in runs1]; digits = 3), seconds = round.([run.sec for run in runs1]; digits = 2),
		mean_treedepth = [round(mean(t.depth for t in run.res.inference.tree_statistics); digits = 2) for run in runs1]); on = :chain)

# ╔═╡ 19fe105e-bae4-435a-84c5-a777a3d93713
md"
Book: run times from about 2 to 2000 seconds, and large ``\hat{R}`` values. The chains with the lowest log posterior density and the highest ``k`` are the slowest. Here too the chains converge to different modes (large ``\hat{R}``), but none is slow: the cost of the closed-form solution does not depend on ``k``, while Stan's ODE solver needs many more steps when the orbit is fast (large ``k``), and the tree depth of NUTS is about the same in every mode.
"

# ╔═╡ a140c953-5ccb-4e8b-a7a7-2e529757e5dd
let
	f = Figure(; size = (1000, 550))
	nw = count(draws1.warmup .& (draws1.chain .== 1))
	for (i, v) in enumerate([:lp__, :k])
		ax = Axis(f[i, 1]; ylabel = v == :lp__ ? "log-posterior" : "k", xlabel = i == 2 ? "Iteration" : "", yscale = v == :k ? log10 : identity)
		vspan!(ax, [0], [nw]; color = (:grey, 0.2))
		for c in 1:8
			d = draws1[draws1.chain .== c, :]
			lines!(ax, d.iteration, d[:, v]; label = "chain $c")
		end
		i == 1 && Legend(f[1:2, 2], ax)
	end
	f
end

# ╔═╡ 4d471ed1-7671-4b20-9ec5-2fc018314e12
md"
Figure 30.1: trace plots of the log posterior density and ``k``, including the warmup iterations (shaded). Each chain converges to a mode determined by its initial value; some modes are much less consistent with the data.
"

# ╔═╡ b27255d5-a2ab-48d0-8695-996ddf1051a6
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

# ╔═╡ ab09edd6-4559-4927-a429-db163eabdff0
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

# ╔═╡ 1c433e9e-6664-4279-8cbb-e2a3fedd254a
ppc_per_chain(pred_medians(post1, row -> planet_positions(m_planet, row.k)), q_obs)

# ╔═╡ c88f91ef-da4b-4fe1-a697-3dce2f69cbbc
md"
Figure 30.5a: the data (crosses) and the posterior median predictions of each chain: the chains in minor modes do not reproduce the observations.

The likelihood can be computed by quadrature for a grid of values of ``k``:
"

# ╔═╡ 53188c50-4966-44e0-b9aa-658b066098d6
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

# ╔═╡ 5e047dad-5116-44b2-ae5b-ce6cc2b27b35
loglik(q_sim; sigma = 0.01) = sum(logpdf.(Normal.(q_sim[:, 1], sigma), q_obs[:, 1])) + sum(logpdf.(Normal.(q_sim[:, 2], sigma), q_obs[:, 2]));

# ╔═╡ 7cb62291-14d5-408f-b1f8-8e8c157114fa
begin
	ks = 0.2:0.01:9.0
	t_quad = @elapsed lk = [loglik(solve_trajectory([1.0, 0.0], [0.0, 1.0], 0.001, k, 1.0, ts)) + logpdf(Normal(0, 1), k) for k in ks]
	# the same with the closed-form solution
	lk_exact = [loglik(planet_positions(m_planet, k)) + logpdf(Normal(0, 1), k) for k in ks]
	(seconds = round(t_quad; digits = 1), k_at_maximum = ks[argmax(lk)], k_at_maximum_closed_form = ks[argmax(lk_exact)],
	 max_rel_difference_leapfrog_closed_form = round(maximum(abs.(lk .- lk_exact) ./ abs.(lk_exact)); sigdigits = 2))
end

# ╔═╡ 46e09e01-14c9-4a87-8534-1909f5a37a47
let
	f = Figure(; size = (800, 350))
	ax = Axis(f[1, 1]; xlabel = "k", ylabel = "log joint")
	lines!(ax, ks, lk; color = :black)
	f
end

# ╔═╡ a8527c51-6a7e-40c9-bf9b-282c5dd86b34
md"
Figure 30.2: the log joint density for ``k``: a dominating mode near ``k = 1`` and local modes as ``k`` increases, due to the periodic trajectory.
"

# ╔═╡ 9abe7e46-91cf-43f7-b95b-7026c28ac36e
let
	f = Figure(; size = (600, 550))
	ax = Axis(f[1, 1]; xlabel = "q_x", ylabel = "q_y", aspect = DataAspect())
	sims = Dict(k => solve_trajectory([1.0, 0.0], [0.0, 1.0], 0.001, k, 1.0, ts) for k in [0.5, 1.6, 2.16, 3.0])
	scatter!(ax, q_obs[:, 1], q_obs[:, 2]; color = :black, markersize = 6, label = "k = 1.0 (data)")
	for (k, c) in zip([0.5, 1.6, 2.16, 3.0], [:red, :green, :blue, :purple])
		lines!(ax, sims[k][:, 1], sims[k][:, 2]; color = (c, 0.6), label = "k = $k")
		scatter!(ax, sims[k][:, 1], sims[k][:, 2]; color = c, marker = :cross, markersize = 7)
	end
	n = 35
	scatter!(ax, [q_obs[n, 1]], [q_obs[n, 2]]; color = :black, markersize = 14)
	for k in [1.6, 2.16]
		lines!(ax, [q_obs[n, 1], sims[k][n, 1]], [q_obs[n, 2], sims[k][n, 2]]; color = :black, linestyle = :dash)
	end
	xlims!(ax, -1.6, 1.6); ylims!(ax, -1.6, 1.6)
	axislegend(ax; position = :lb, labelsize = 10)
	f
end

# ╔═╡ 32c69933-0263-4665-8dc3-52b627e1bed1
let n = 35, s(k) = solve_trajectory([1.0, 0.0], [0.0, 1.0], 0.001, k, 1.0, ts)
	(distance_obs35_k_2_16 = round(sqrt(sum(abs2, q_obs[n, :] .- s(2.16)[n, :])); digits = 3),
	 distance_obs35_k_1_6 = round(sqrt(sum(abs2, q_obs[n, :] .- s(1.6)[n, :])); digits = 3))
end

# ╔═╡ 6fe2c76c-07cc-49f1-81f6-5c428ace9e95
md"
Figure 30.3: orbits simulated for several values of ``k``. As ``k`` changes, some simulated points get closer to their observed counterparts by chance: the 35th observation (large dot) is closer to the position simulated with ``k = 2.16`` than to the one with ``k = 1.6``. This creates the wiggles in the tail of the likelihood.
"

# ╔═╡ c9ff62ac-2682-4c1e-af54-9d2420a89902
md" ### 30.3 Improving the inference."

# ╔═╡ 29cda14d-3258-48f6-95b4-634d54412064
md"
The book runs Pathfinder with 40 paths from the default initial values, then MCMC initialized with Pathfinder draws. Here: 40 L-BFGS optimizations of the same target (the log density on the unconstrained scale, as Pathfinder's) from 40 draws of ``\log k^{(0)} \sim \text{uniform}(-2, 2)``; the runs that end in a minor mode are the counterpart of Pathfinder's paths whose draws get negligible importance weight. All 8 chains then start at the best optimum (Pathfinder gives each chain a different draw from the main mode).
"

# ╔═╡ aae1fbfa-9f06-4e49-a412-f718837087f8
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

# ╔═╡ 8e357085-47f9-4b6c-b45d-f49b4ebc3791
begin
	t_opt1 = @elapsed opt1 = optim_runs(m_planet, t_planetary_motion; starts = 40, rng = Xoshiro(123))
	init1 = opt1.θ[argmax(opt1.lp)]
	(seconds = round(t_opt1; digits = 1), failed = count(!isfinite, opt1.lp),
	 main_mode = count(lp -> lp > maximum(opt1.lp) - 10, opt1.lp), init = init1)
end

# ╔═╡ 3461026a-4375-4645-8505-0ec40539c7d4
# the modes the 40 runs end in
sort(combine(groupby(DataFrames.transform(opt1, :θ => ByRow(θ -> round(θ.k; digits = 2)) => :k), :k),
	nrow => :runs, :lp => (x -> round(maximum(x))) => :lp), :lp; rev = true)

# ╔═╡ aeb400b3-5b6e-4182-ba80-4d49ede3d87e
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

# ╔═╡ d8defe7b-96ad-4d30-a9ef-312b25d5379a
begin
	t_fit1p = @elapsed r1p = dhmc_sample(m_planet, t_planetary_motion; nchains = 8, ndraws = 500,
		warmup_stages = warmup_500, init = init1, rng = Xoshiro(123))
	post1p = posterior_df(r1p)
	(seconds = round(t_fit1p; digits = 1), summary = diagnostics(r1p, ["k"]))
end

# ╔═╡ 068413f9-7084-44eb-a5d5-1c0878d1cf8e
md"
Book: 40 Pathfinder paths take 15 seconds and 10 of 40 fail (fast); MCMC for all 8 chains then takes 1 second, and the convergence diagnostics look good. Here the 40 L-BFGS runs take a fraction of that (the closed-form solution is cheap), and MCMC from the best optimum mixes well (``\hat{R}`` close to 1).
"

# ╔═╡ 823988fe-a24b-4dd5-8068-7019b70f3b16
md" ### Comparison with Stan.

###### The Stan program of the simplified model, run with CmdStan.jl from the same initial value (8 chains, 500 + 500 iterations, as above), against the DynamicHMC draws `post1p`. The default-initialization run is not compared: its chains sit in different modes, in Stan as here. The simulation program has no parameters of interest (only `phi`). Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 7793b378-5406-47f2-b2b5-adfb08c5ad1a
stan_planetary_motion = "
functions {
  vector ode(real t, vector y, real k, real m) {
    vector[2] q = y[1:2];
    vector[2] p = y[3:4];
    
    real r_cube = pow(dot_self(q), 1.5);
    
    vector[4] dydt;
    dydt[1:2] = p / m;
    dydt[3:4] = -k * q / r_cube;
    
    return dydt;
  }
}
data {
  int N;
  array[N, 2] real q_obs;
}
transformed data {
  real t0 = 0;
  int N_coord = 2;
  vector[N_coord] q0 = to_vector({1.0, 0.0});
  vector[N_coord] p0 = to_vector({0.0, 1.0});
  vector[N_coord * 2] y0 = append_row(q0, p0);
  
  real m = 1.0;
  
  array[N] real t;
  for (n in 1:N) {
    t[n] = n * 1.0 / 10;
  }
  
  real<lower=0> sigma_x = 0.01;
  real<lower=0> sigma_y = 0.01;
  
  // ODE solver parameters
  real rel_tol = 1e-6;
  real abs_tol = 1e-6;
  int max_steps = 1000;
}
parameters {
  real<lower=0> k;
}
transformed parameters {
  array[N] vector[N_coord * 2] y =
    ode_bdf_tol(ode, y0, t0, t, rel_tol, abs_tol, max_steps, k, m);
}
model {
  k ~ normal(0, 1);
  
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

# ╔═╡ 44dadec9-7b2b-4f15-bbdb-c3d5e17c478e
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 13ac56e5-6662-488f-928e-c474bdd474d3
if compare_stan
	using CmdStan
end

# ╔═╡ e5dc435d-aaf6-4808-8b23-6a25d2c582b9
if compare_stan
	res_planet = compare_with_stan("planetary_motion", stan_planetary_motion, (N = 40, q_obs), post1p;
		seed = 123, init = init1, num_chains = 8, method = Sample(num_warmup = 500, num_samples = 500))
	stan_comparison = vcat(res_planet.comparison; cols = :union)
end

# ╔═╡ 464ed5f8-bb7c-4763-91f3-13ac3d292d40
md" ###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (8 chains one after another, including Julia's compilation of the model; the L-BFGS initialization is not included), `stan_s` the CmdStan run (8 chains in parallel, generated quantities included), `stan_chains_s` Stan's own time of the 8 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable it built before)."

# ╔═╡ 34bdceab-1695-4dc4-8ccc-ca97309f23a1
if compare_stan
	stan_timing = DataFrame([res_planet.timing])
end

# ╔═╡ Cell order:
# ╠═9db2c6ec-ea3a-462c-9120-72d925a1366d
# ╠═7a3503b3-a89f-4b50-99f7-0b2081b8f625
# ╠═486f19b6-37f2-4d55-a43f-8a6e41038375
# ╟─d0b49e11-46f9-47cd-a511-2b1a8c40809a
# ╟─f074a6ba-57c7-4924-85ca-f7edf5e37af3
# ╠═006f8694-d7c9-49ae-9487-d498769350d8
# ╟─d292fae7-54cd-4f17-be4e-f11f2901ac56
# ╟─7cc45af1-703e-4550-bda1-ba75ec7c5bfe
# ╟─ff7dc604-a8a0-4cf5-b1ed-e9f816642f15
# ╠═e290325e-1303-40d8-b428-1925f60e877e
# ╟─7a73cc6f-c920-4fc5-9d54-db569b78e468
# ╟─7b961689-0b94-40ec-b68b-0a867bb071e9
# ╠═65ac7091-1b12-4193-8779-519ded366697
# ╠═b14b4159-5d7d-4533-9075-7fe73116d618
# ╟─2bffc060-6da8-43f8-aae9-b4b9a81b2d2b
# ╟─f445ad44-0a60-4d6c-9358-06a56da2c278
# ╠═1319d142-5ca4-4ae4-8592-140cddfe3b37
# ╟─e054be0b-1443-49e1-b7ab-3713eeaecca1
# ╠═5df6adb3-94ff-4fd1-812a-09657982f041
# ╠═ee7f8b25-c645-4888-b9d2-ea2cd09a46b2
# ╟─19fe105e-bae4-435a-84c5-a777a3d93713
# ╠═a140c953-5ccb-4e8b-a7a7-2e529757e5dd
# ╟─4d471ed1-7671-4b20-9ec5-2fc018314e12
# ╠═b27255d5-a2ab-48d0-8695-996ddf1051a6
# ╠═ab09edd6-4559-4927-a429-db163eabdff0
# ╠═1c433e9e-6664-4279-8cbb-e2a3fedd254a
# ╟─c88f91ef-da4b-4fe1-a697-3dce2f69cbbc
# ╠═53188c50-4966-44e0-b9aa-658b066098d6
# ╠═5e047dad-5116-44b2-ae5b-ce6cc2b27b35
# ╠═7cb62291-14d5-408f-b1f8-8e8c157114fa
# ╠═46e09e01-14c9-4a87-8534-1909f5a37a47
# ╟─a8527c51-6a7e-40c9-bf9b-282c5dd86b34
# ╠═9abe7e46-91cf-43f7-b95b-7026c28ac36e
# ╠═32c69933-0263-4665-8dc3-52b627e1bed1
# ╟─6fe2c76c-07cc-49f1-81f6-5c428ace9e95
# ╟─c9ff62ac-2682-4c1e-af54-9d2420a89902
# ╟─29cda14d-3258-48f6-95b4-634d54412064
# ╠═aae1fbfa-9f06-4e49-a412-f718837087f8
# ╠═8e357085-47f9-4b6c-b45d-f49b4ebc3791
# ╠═3461026a-4375-4645-8505-0ec40539c7d4
# ╠═aeb400b3-5b6e-4182-ba80-4d49ede3d87e
# ╠═d8defe7b-96ad-4d30-a9ef-312b25d5379a
# ╟─068413f9-7084-44eb-a5d5-1c0878d1cf8e
# ╟─823988fe-a24b-4dd5-8068-7019b70f3b16
# ╠═7793b378-5406-47f2-b2b5-adfb08c5ad1a
# ╠═44dadec9-7b2b-4f15-bbdb-c3d5e17c478e
# ╠═13ac56e5-6662-488f-928e-c474bdd474d3
# ╠═e5dc435d-aaf6-4808-8b23-6a25d2c582b9
# ╟─464ed5f8-bb7c-4763-91f3-13ac3d292d40
# ╠═34bdceab-1695-4dc4-8ccc-ca97309f23a1
