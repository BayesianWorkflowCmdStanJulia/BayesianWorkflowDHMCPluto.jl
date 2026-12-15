### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 16c2fb78-4372-538e-a0cb-6dbc4faae273
using Pkg

# ╔═╡ 5b5a694d-8c10-5b4f-a1b7-4de1b7a42681
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ a5e0ff6b-58d5-5911-8526-cb76949f8831
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 06ea1fd0-6635-50dc-8806-bf30f20104a0
md" ## Chapter 27.4 - Model building, time-series decomposition for birthdays: special days and priors for the day-of-year effects."

# ╔═╡ 3a32d6bc-471a-5c7c-ae5f-4bdfad56cf1f
md" ##### Set page layout for notebook."

# ╔═╡ bf72f227-fa74-59b4-9a3f-5f462367e3cd
notebook_layout()

# ╔═╡ f4d954f0-a7b0-5b12-8fa2-fa4967d64c96
md"""
The model gets day-of-year effects with a regularized horseshoe prior (model 5), which is slow; dropping the time-varying day-of-week effects and using a normal prior (model 6) makes it easier to study the special days. Floating holidays (model 7), the time-varying day-of-week effects (model 8), and Student-t and regularized horseshoe priors follow, compared with PSIS-LOO. The Stan programs are translated to DynamicHMC.jl models (as in notebook 27.02); the Stan programs themselves run in the comparison section at the end.
"""

# ╔═╡ 628467a7-6e6f-57db-b44b-dff7d9b8a834
begin
	births = CSV.read(bw_datadir("birthdays", "births_usa_1969.csv"), DataFrame)
	births.relative = births.births ./ mean(births.births) .* 100     # relative number of births (%)
	births.t = 1969 .+ (births.id .- 0.5) ./ 365.25                   # time in years, for plotting
	y_births = log.(births.relative)
	ysd = std(y_births)
	xsd = std(births.id)
	# floating special days (as in the book's code)
	memorial_days = findall((births.month .== 5) .& (births.day_of_week .== 1) .& (births.day .>= 25))
	labor_days = let d = findall((births.month .== 9) .& (births.day_of_week .== 1) .& (births.day .<= 7)); [d; d .+ 1] end
	thanksgiving_days = let d = findall((births.month .== 11) .& (births.day_of_week .== 4) .& (22 .<= births.day .<= 28)); [d; d .+ 1] end
	(days = nrow(births), years = extrema(births.year), mean_births_per_day = round(mean(births.births)))
end

# ╔═╡ ae527759-ae82-5b30-b455-a7f441eae4b9
begin
	weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
	# day_of_year2: 1 March = 61 every year (day 60 is 29 February)
	month_starts = [1, 32, 61, 92, 122, 153, 183, 214, 245, 275, 306, 336]
	month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
	doy_axis(f; kw...) = Axis(f; xticks = (month_starts, month_names), xlabel = "Day of year", kw...)
	dow_axis(f; kw...) = Axis(f; xticks = (1:7, weekdays), xlabel = "Day of week", kw...)
	special_days = [(1, "New year"), (45, "Valentine's day"), (60, "Leap day"), (92, "April 1st"),
		(186, "Independence day"), (305, "Halloween"), (360, "Christmas")]
	thirteenths = month_starts .+ 12
end;

# ╔═╡ 05c339af-7ba3-5daf-ac78-870d322ed76e
begin
	data_1 = (x = Float64.(births.id), y = y_births, N = nrow(births), c_f1 = 1.5, M_f1 = 20)
	data_2 = merge(data_1, (J_f2 = 20,))
	data_3 = merge(data_2, (day_of_week = births.day_of_week,))
	data_4 = merge(data_3, (c_g3 = 1.5, M_g3 = 5))
	data_6 = merge(data_3, (day_of_year = births.day_of_year2,))
	data_7 = merge(data_6, (; memorial_days, labor_days, thanksgiving_days))
	data_8 = merge(data_7, (c_g3 = 1.5, M_g3 = 5))
	data_5 = merge(data_4, (day_of_year = births.day_of_year2, scale_global = 0.1))
	data_8rhs = merge(data_8, (scale_global = 0.1,))
end;

# ╔═╡ 641357d9-8414-5611-b2ce-86544cecb342
md"""
#### The DynamicHMC translation of the Gaussian process models.

All Stan programs of this chapter (`gpbf1.stan` to `gpbf8rhs.stan`) share one structure: on the standardized scale, ``y_n \sim \text{normal}(\mu_n, \sigma)`` with
``\mu = \Phi_{f_1} (s_{f_1} \circ \beta_{f_1}) + \Phi_{f_2} (s_{f_2} \circ \beta_{f_2}) + \text{intercept}``, the basis functions ``\Phi`` of the Hilbert space approximations (`PHI`, `PHI_periodic`), the square roots of the spectral densities ``s`` (`diagSPD_EQ`, `diagSPD_periodic`), and an `intercept` vector built from the day-of-week effects (times ``\exp(g_3(t))`` in models 4, 5 and 8), the day-of-year effects and the floating special days. One Julia struct, `GPBirths`, covers all of them; its keyword arguments select the components of each program, and `transformation(m)` gives the parameters of that program, with Stan's names. The cell below each Stan program is the `GPBirths(...)` call for that program.

* The functions of `gpbasisfun_functions.stan` are written out in Julia. Stan's `log_modified_bessel_first_kind(j, a)` (in `diagSPD_periodic`) is computed as `log(besselix(j, a)) + a`; for large ``a`` (very short periodic length scales, visited during warmup) `besselix` fails, and its asymptotic expansion is used.
* The callable struct is the log density of the Stan program, written plainly (`gp_components`, `gp_prior`): it is used for the generated quantities (`gp_gq`, `loglik_terms` for PSIS-LOO) and to check the gradient. As in Stan's `~` statements, constant terms are dropped.
* With 7305 days, up to 815 parameters and posteriors that need long NUTS trajectories, automatic differentiation is too slow (ForwardDiff needs one pass over the data per 12 parameters, ReverseDiff's tape of the vectorized model was not faster). The gradient is written out by hand (`gp_logpost_grad`, used by `dhmc_sample(...; ad = :manual)`). When the model has no ``g_3`` (models 1-3, 6 and 7) the mean is linear in all coefficients, ``\mu = L\beta``, and the likelihood only needs ``L^TL``, ``L^Ty`` and ``y^Ty``: a gradient takes microseconds instead of a pass over the data. With ``g_3`` (models 4, 5 and 8) every gradient takes one pass over the data (about 0.3 ms here).
* Model 5 uses Stan's `multiplier` for ``\beta_{f_4}``: it is sampled as ``z_{f_4} \sim \text{normal}(0, 1)``, with ``\beta_{f_4} = \text{scale} \cdot z_{f_4}`` added to the draws.
"""

# ╔═╡ 60ce83d1-f380-5bba-a93f-b35ce916d545
# The functions of gpbasisfun_functions.stan
begin
	const SF = Distributions.SpecialFunctions
	const FD = BayesianWorkflowDHMCPlutoSupport.ForwardDiff
	diagSPD_EQ(alpha, rho, L, M) = alpha .* sqrt(sqrt(2π) * rho) .* exp.(-0.25 .* (rho * π / 2 / L)^2 .* (1:M) .^ 2)
	# log(besselix(j, a)) = log(I_j(a)) - a and its derivative with respect to a. For large a
	# besselix fails (AMOS error), and the asymptotic expansion of I_j is used.
	function log_besselix_d(j, a::Float64)
		if a < 1000
			b = SF.besselix(j, a)
			log(b), (SF.besselix(j - 1, a) + SF.besselix(j + 1, a)) / (2b) - 1
		else
			μ = 4j^2
			S, dS, c = 1.0, 0.0, 1.0
			for k in 1:12
				c *= -(μ - (2k - 1)^2) / (k * 8a)
				S += c
				dS -= k * c / a
			end
			-0.5 * log(2π * a) + log(S), -0.5 / a + dS / S
		end
	end
	log_besselix(j, a::Float64) = first(log_besselix_d(j, a))
	function log_besselix(j, a::FD.Dual{T}) where {T}           # for the ForwardDiff check
		v, d = log_besselix_d(j, FD.value(a))
		FD.Dual{T}(v, d * FD.partials(a))
	end
	function diagSPD_periodic(alpha, rho, J)
		a = 1 / rho^2
		q = [alpha * sqrt(2 * exp(log_besselix(j, a))) for j in 1:J]   # exp(log(alpha) + 0.5 * (log(2) - a + log(I_j(a))))
		[q; q]
	end
	PHI(M, L, x) = [sin(π / (2L) * (xi + L) * j) / sqrt(L) for xi in x, j in 1:M]
	PHI_periodic(J, w0, x) = [[cos(w0 * xi * j) for xi in x, j in 1:J] [sin(w0 * xi * j) for xi in x, j in 1:J]]
end;

# ╔═╡ c77ccb30-5932-5a80-9a7f-25abdead7295
# The model family of gpbf1.stan - gpbf8rhs.stan
begin
	struct GPBirths
		y::Vector{Float64}          # log births (the data y)
		yn::Vector{Float64}         # standardized
		ymean::Float64
		ysd::Float64
		xsd::Float64
		PHI_f::Matrix{Float64}      # [PHI_f1 PHI_f2]
		PHI_g3::Matrix{Float64}
		M_f1::Int
		J_f2::Int
		M_g3::Int
		L_f1::Float64
		L_g3::Float64
		intercept::Bool
		dow::Vector{Int}            # day of week (empty: no day-of-week effects)
		doy::Vector{Int}            # day of year (empty: no day-of-year effects)
		mask::Vector{Float64}       # 0 on the floating special days, which overrule the other effects
		floats::Vector{Vector{Int}} # memorial_days, labor_days, thanksgiving_days
		f4::Symbol                  # prior of beta_f4: :none, :normal, :t, :rhs, :rhs_nc (non-centered)
		sigma_f1_sd::Float64        # sigma_f1 ~ normal(0, sigma_f1_sd)
		hs::NamedTuple              # regularized horseshoe constants
		gram::Matrix{Float64}       # L'L (models without g3)
		Lty::Vector{Float64}        # L'yn
		yty::Float64
	end

	"""
	    GPBirths(data; intercept = false, J_f2 = 0, M_g3 = 0, dow = false, doy = false, floats = false,
	             f4 = doy ? :normal : :none, sigma_f1_sd = 1.0, hs)

	The Stan programs gpbf1-gpbf8rhs for the data of the CmdStan notebook (`data_1`, ...): `intercept`
	(model 1 only), `J_f2 > 0` the periodic GP f2, `dow` the day-of-week effects, `M_g3 > 0` their
	time-varying magnitude exp(g3), `doy` the day-of-year effects with prior `f4`, `floats` the
	floating special days.
	"""
	function GPBirths(d; intercept = false, J_f2 = 0, M_g3 = 0, dow = false, doy = false, floats = false,
			f4 = doy ? :normal : :none, sigma_f1_sd = 1.0,
			hs = (scale_global = 0.1, nu_global = 1.0, nu_local = 1.0, slab_scale = 1.0, slab_df = 100.0))
		x, y = d.x, d.y
		N = length(y)
		xn = (x .- mean(x)) ./ std(x)
		yn = (y .- mean(y)) ./ std(y)
		L_f1 = d.c_f1 * maximum(xn)
		P = PHI(d.M_f1, L_f1, xn)
		J_f2 > 0 && (P = [P PHI_periodic(J_f2, 2π / (365.25 / std(x)), xn)])
		L_g3 = M_g3 > 0 ? d.c_g3 * maximum(xn) : 1.0
		G = M_g3 > 0 ? PHI(M_g3, L_g3, xn) : zeros(N, 0)
		mask = ones(N)
		fl = floats ? [d.memorial_days, d.labor_days, d.thanksgiving_days] : Vector{Int}[]
		for v in fl
			mask[v] .= 0
		end
		# without g3 the mean is linear in β = [s_f1 .* beta_f1; s_f2 .* beta_f2; intercept; beta_f3; beta_f4; beta_f5]:
		# yn ~ normal(L * β, sigma), and |yn - Lβ|² = yn'yn - 2β'L'yn + β'(L'L)β
		if M_g3 == 0
			L = copy(P)
			intercept && (L = [L ones(N)])
			dow && (L = [L [mask[n] * (d.day_of_week[n] == k) for n in 1:N, k in 2:7]])
			doy && (L = [L [mask[n] * (d.day_of_year[n] == k) for n in 1:N, k in 1:366]])
			floats && (L = [L [n in v ? 1.0 : 0.0 for n in 1:N, v in fl]])
			gram, Lty = L' * L, L' * yn
		else
			gram, Lty = zeros(0, 0), zeros(0)
		end
		GPBirths(y, yn, mean(y), std(y), std(x), P, G, d.M_f1, J_f2, M_g3, L_f1, L_g3, intercept,
			dow ? d.day_of_week : Int[], doy ? d.day_of_year : Int[], mask, fl, f4, sigma_f1_sd, hs,
			gram, Lty, dot(yn, yn))
	end

	# the parameters block of the Stan program
	function transformation(m::GPBirths)
		nt = (;)
		m.intercept && (nt = merge(nt, (intercept = asℝ,)))
		nt = merge(nt, (beta_f1 = as(Vector, m.M_f1),))
		m.J_f2 > 0 && (nt = merge(nt, (beta_f2 = as(Vector, 2m.J_f2),)))
		isempty(m.dow) || (nt = merge(nt, (beta_f3 = as(Vector, 6),)))
		m.M_g3 > 0 && (nt = merge(nt, (beta_g3 = as(Vector, m.M_g3),)))
		m.f4 == :rhs_nc && (nt = merge(nt, (z_f4 = as(Vector, 366),)))
		m.f4 in (:normal, :t, :rhs) && (nt = merge(nt, (beta_f4 = as(Vector, 366),)))
		isempty(m.floats) || (nt = merge(nt, (beta_f5 = as(Vector, 3),)))
		nt = merge(nt, (lengthscale_f1 = asℝ₊,))
		m.J_f2 > 0 && (nt = merge(nt, (lengthscale_f2 = asℝ₊,)))
		m.M_g3 > 0 && (nt = merge(nt, (lengthscale_g3 = asℝ₊,)))
		nt = merge(nt, (sigma_f1 = asℝ₊,))
		m.J_f2 > 0 && (nt = merge(nt, (sigma_f2 = asℝ₊,)))
		m.M_g3 > 0 && (nt = merge(nt, (sigma_g3 = asℝ₊,)))
		m.f4 in (:normal, :t, :rhs) && (nt = merge(nt, (sigma_f4 = asℝ₊,)))   # gpbf8rhs declares sigma_f4 (unused)
		m.f4 == :t && (nt = merge(nt, (nu_f4 = asℝ₊,)))
		m.f4 in (:rhs, :rhs_nc) && (nt = merge(nt, (tau_f4 = asℝ₊, lambda_f4 = as(Vector, asℝ₊, 366), caux_f4 = asℝ₊)))
		as(merge(nt, (sigma = asℝ₊,)))
	end

	# the regularized horseshoe scales of beta_f4
	function rhs_scale(m, θ)
		c2 = m.hs.slab_scale^2 * θ.caux_f4
		sqrt.(c2 .* θ.lambda_f4 .^ 2 ./ (c2 .+ θ.tau_f4^2 .* θ.lambda_f4 .^ 2)) .* θ.tau_f4
	end
	beta_f4(m, θ) = m.f4 == :rhs_nc ? rhs_scale(m, θ) .* θ.z_f4 : θ.beta_f4

	# f1 + f2 and the intercept vector, on the standardized scale
	function gp_components(m::GPBirths, θ)
		w = diagSPD_EQ(θ.sigma_f1, θ.lengthscale_f1, m.L_f1, m.M_f1) .* θ.beta_f1
		m.J_f2 > 0 && (w = [w; diagSPD_periodic(θ.sigma_f2, θ.lengthscale_f2, m.J_f2) .* θ.beta_f2])
		f12 = m.PHI_f * w
		N = length(m.yn)
		icpt = fill(m.intercept ? θ.intercept : zero(eltype(f12)), N)
		eg3 = m.M_g3 > 0 ? exp.(m.PHI_g3 * (diagSPD_EQ(θ.sigma_g3, θ.lengthscale_g3, m.L_g3, m.M_g3) .* θ.beta_g3)) : ones(N)
		if !isempty(m.dow)
			fdow = [0; θ.beta_f3]                # Monday effect set to 0
			b4 = m.f4 == :none ? zeros(366) : beta_f4(m, θ)
			doy = m.f4 == :none ? ones(Int, N) : m.doy
			# the floating days overrule day_of_week and day_of_year
			icpt = icpt .+ m.mask .* (eg3 .* fdow[m.dow] .+ b4[doy])
			for (k, v) in enumerate(m.floats)
				icpt[v] .+= θ.beta_f5[k]
			end
		end
		(; f12, icpt, eg3)
	end

	hn(x, s) = -0.5 * (x / s)^2                                   # normal(0, s), constants dropped
	lognormal_lp(x, mu) = -log(x) - 0.5 * (log(x) - mu)^2        # lognormal(mu, 1)

	function gp_prior(m::GPBirths, θ)
		lp = -0.5 * sum(abs2, θ.beta_f1) + lognormal_lp(θ.lengthscale_f1, log(700 / m.xsd)) +
			hn(θ.sigma_f1, m.sigma_f1_sd) + hn(θ.sigma, 0.5)
		m.intercept && (lp += -0.5 * θ.intercept^2)
		m.J_f2 > 0 && (lp += -0.5 * sum(abs2, θ.beta_f2) + hn(θ.lengthscale_f2, 0.1) + hn(θ.sigma_f2, 1))
		isempty(m.dow) || (lp += -0.5 * sum(abs2, θ.beta_f3))
		if m.M_g3 > 0
			lp += -0.5 * sum(abs2, θ.beta_g3) + lognormal_lp(θ.lengthscale_g3, log(7000 / m.xsd)) + hn(θ.sigma_g3, 0.1)
		end
		isempty(m.floats) || (lp += -0.5 * sum(abs2, θ.beta_f5))
		if m.f4 == :normal
			lp += sum(b -> logpdf(Normal(0, θ.sigma_f4), b), θ.beta_f4) + hn(θ.sigma_f4, 0.1)
		elseif m.f4 == :t
			# beta_f4 ~ student_t(nu_f4, 0, sigma_f4); nu_f4 ~ gamma(2, 0.1)
			lp += sum(b -> logpdf(TDist(θ.nu_f4), b / θ.sigma_f4) - log(θ.sigma_f4), θ.beta_f4) +
				hn(θ.sigma_f4, 0.1) + log(θ.nu_f4) - 0.1 * θ.nu_f4
		elseif m.f4 in (:rhs, :rhs_nc)
			h = m.hs
			s = rhs_scale(m, θ)
			# centered: beta_f4 ~ normal(0, s); non-centered (multiplier): z_f4 ~ normal(0, 1)
			lp += m.f4 == :rhs ? sum(logpdf.(Normal.(0, s), θ.beta_f4)) + hn(θ.sigma_f4, 0.1) : -0.5 * sum(abs2, θ.z_f4)
			lp += sum(l -> -log1p(l^2 / h.nu_local) * (h.nu_local + 1) / 2, θ.lambda_f4) -
				(h.nu_global + 1) / 2 * log1p((θ.tau_f4 / (2h.scale_global))^2 / h.nu_global) +
				logpdf(InverseGamma(h.slab_df / 2, h.slab_df / 2), θ.caux_f4)
		end
		lp
	end

	# the model block
	function (m::GPBirths)(θ)
		(; f12, icpt) = gp_components(m, θ)
		r = m.yn .- f12 .- icpt
		gp_prior(m, θ) - length(r) * log(θ.sigma) - dot(r, r) / (2θ.sigma^2)
	end

	# the generated quantities, on the scale of y: f1, f2, f3, f, f_day_of_week and log_lik
	function gp_gq(m::GPBirths, θ)
		(; f12, icpt, eg3) = gp_components(m, θ)
		f = (f12 .+ icpt) .* m.ysd .+ m.ymean
		f1 = m.PHI_f[:, 1:m.M_f1] * (diagSPD_EQ(θ.sigma_f1, θ.lengthscale_f1, m.L_f1, m.M_f1) .* θ.beta_f1) .* m.ysd
		f2 = f12 .* m.ysd .- f1
		fdow = isempty(m.dow) ? zeros(7) : [0; θ.beta_f3] .* m.ysd
		f3 = isempty(m.dow) ? zeros(length(f)) : eg3 .* fdow[m.dow]
		(; f, f1, f2, f3, f_day_of_week = fdow)
	end
	loglik_terms(m::GPBirths, θ) = logpdf.(Normal.(gp_gq(m, θ).f, θ.sigma * m.ysd), m.y)
end;

# ╔═╡ 9b030a29-64e8-5150-9960-11320d026ed5
md"""
###### The hand-written gradient. `gp_logpost_grad(m, θ)` returns the log density and its gradient with respect to the parameters (on their own scale): the derivative of the likelihood with respect to the mean (or, without ``g_3``, to ``\beta`` through ``L^TL``), then the chain rule through the products ``s \circ \beta``, the spectral densities (``\partial \log s_j / \partial \log \rho = \tfrac12 - \tfrac12 \rho^2 (\pi j / 2L)^2`` for `diagSPD_EQ`; the derivative of ``\log I_j(a)`` for the periodic one), ``\exp(g_3)``, and the priors (Student-t and regularized horseshoe included). `manual_logdensity_and_gradient` adds the chain rule and the log Jacobian of the `exp` of the positive parameters. It is checked against ForwardDiff of the plain log density below.
"""

# ╔═╡ dab520bd-f919-5982-9f48-1c4774cc6aaa
# Helper, candidate for the support package: a log density with a hand-written gradient.
# f(θ) returns (log density, Dict of d/dθ); t is a NamedTuple transformation of asℝ, asℝ₊,
# as(Vector, n) and as(Vector, asℝ₊, n) components.
begin
	const LDP = LogDensityProblems
	function manual_logdensity_and_gradient(f, t, x)
		all(isfinite, x) || return -Inf, zeros(length(x))
		θ = TransformVariables.transform(t, x)
		lp, g = f(θ)
		G = Float64[]
		for k in keys(θ)
			tr = getfield(t, :inner)[k]
			if tr isa TransformVariables.TVExp || tr isa TransformVariables.ArrayTransformation{<:TransformVariables.TVExp}
				lp += sum(log, θ[k])                     # log Jacobian of exp
				append!(G, g[k] .* θ[k] .+ 1)
			else
				append!(G, g[k])
			end
		end
		isfinite(lp) || return -Inf, zeros(length(x))
		lp, G
	end
	struct ManualGradient{L, F}
		ℓ::L
		f::F
	end
	LDP.capabilities(::Type{<:ManualGradient}) = LDP.LogDensityOrder{1}()
	LDP.dimension(g::ManualGradient) = LDP.dimension(g.ℓ)
	LDP.logdensity(g::ManualGradient, x) = LDP.logdensity(g.ℓ, x)
	LDP.logdensity_and_gradient(g::ManualGradient, x) = manual_logdensity_and_gradient(g.f, g.ℓ.transformation, x)
end;

# ╔═╡ 25e86281-363c-5696-866b-62413452244d
# The gradient of the GPBirths log density (for these models only)
begin
	# mu += mask .* (eg3 .* fdow[dow] .+ b4[doy]), and the gradient of that term
	function icpt_add!(mu, mask, dow, doy, eg3, fdow, b4)
		@inbounds for n in eachindex(mu)
			mu[n] += mask[n] * (eg3[n] * fdow[dow[n]] + b4[doy[n]])
		end
		mu
	end
	function icpt_grad!(gfdow, gu, gb4, gr, mask, dow, doy, eg3, fdow)
		@inbounds for n in eachindex(gr)
			gi = gr[n] * mask[n]
			gfdow[dow[n]] += gi * eg3[n]
			gu[n] = gi * fdow[dow[n]] * eg3[n]
			gb4[doy[n]] += gi
		end
	end
	function gp_logpost_grad(m::GPBirths, θ)
		N = length(m.yn)
		σ = θ.sigma
		g = Dict{Symbol, Any}()
		s1 = diagSPD_EQ(θ.sigma_f1, θ.lengthscale_f1, m.L_f1, m.M_f1)
		w = s1 .* θ.beta_f1
		if m.J_f2 > 0
			a = 1 / θ.lengthscale_f2^2
			lbd = [log_besselix_d(j, a) for j in 1:m.J_f2]
			q = θ.sigma_f2 .* sqrt.(2 .* exp.(first.(lbd)))
			s2 = [q; q]
			w = [w; s2 .* θ.beta_f2]
		end
		has_dow = !isempty(m.dow)
		fdow = has_dow ? [0; θ.beta_f3] : zeros(7)
		b4 = m.f4 == :none ? zeros(366) : beta_f4(m, θ)
		if m.M_g3 == 0
			# linear in β: through the Gram matrix
			β = copy(w)
			m.intercept && push!(β, θ.intercept)
			has_dow && append!(β, θ.beta_f3)
			m.f4 == :none || append!(β, b4)
			isempty(m.floats) || append!(β, θ.beta_f5)
			Gβ = m.gram * β
			rr = m.yty - 2 * dot(β, m.Lty) + dot(β, Gβ)
			gβ = (m.Lty .- Gβ) ./ σ^2
			k = length(w)
			gw = gβ[1:k]
			m.intercept && (g[:intercept] = gβ[k += 1])
			has_dow && (g[:beta_f3] = gβ[k+1:k+6]; k += 6)
			m.f4 == :none || (gb4 = gβ[k+1:k+366]; k += 366)
			isempty(m.floats) || (g[:beta_f5] = gβ[k+1:k+3])
		else
			# one pass over the data
			mu = m.PHI_f * w
			s3 = diagSPD_EQ(θ.sigma_g3, θ.lengthscale_g3, m.L_g3, m.M_g3)
			eg3 = exp.(m.PHI_g3 * (s3 .* θ.beta_g3))
			doy = m.f4 == :none ? ones(Int, N) : m.doy
			icpt_add!(mu, m.mask, m.dow, doy, eg3, fdow, b4)
			for (k, v) in enumerate(m.floats)
				mu[v] .+= θ.beta_f5[k]
			end
			r = m.yn .- mu
			rr = dot(r, r)
			gr = r ./ σ^2                                    # d loglik / d mu
			gw = m.PHI_f' * gr
			gfdow, gu, gb4 = zeros(7), zeros(N), zeros(366)
			icpt_grad!(gfdow, gu, gb4, gr, m.mask, m.dow, doy, eg3, fdow)
			g[:beta_f3] = gfdow[2:7]
			gw3 = m.PHI_g3' * gu
			g[:beta_g3] = s3 .* gw3
			gs3 = θ.beta_g3 .* gw3
			j2 = (π / 2 / m.L_g3)^2 .* (1:m.M_g3) .^ 2
			g[:sigma_g3] = dot(gs3, s3) / θ.sigma_g3
			g[:lengthscale_g3] = dot(gs3, s3 .* (0.5 / θ.lengthscale_g3 .- 0.5 .* θ.lengthscale_g3 .* j2))
			isempty(m.floats) || (g[:beta_f5] = [sum(view(gr, v)) for v in m.floats])
		end
		# the likelihood
		lp = -N * log(σ) - rr / (2σ^2) + gp_prior(m, θ)
		g[:sigma] = -N / σ + rr / σ^3
		# through w = s .* beta
		M1 = m.M_f1
		gw1 = gw[1:M1]
		g[:beta_f1] = s1 .* gw1
		gs1 = θ.beta_f1 .* gw1
		j1 = (π / 2 / m.L_f1)^2 .* (1:M1) .^ 2
		g[:sigma_f1] = dot(gs1, s1) / θ.sigma_f1
		g[:lengthscale_f1] = dot(gs1, s1 .* (0.5 / θ.lengthscale_f1 .- 0.5 .* θ.lengthscale_f1 .* j1))
		if m.J_f2 > 0
			gw2 = gw[M1+1:end]
			g[:beta_f2] = s2 .* gw2
			gs2 = θ.beta_f2 .* gw2
			gq = gs2[1:m.J_f2] .+ gs2[m.J_f2+1:end]
			g[:sigma_f2] = dot(gq, q) / θ.sigma_f2
			g[:lengthscale_f2] = dot(gq, q .* 0.5 .* last.(lbd)) * (-2 / θ.lengthscale_f2^3)
		end
		# the priors
		addg!(k, v) = (g[k] = g[k] .+ v)
		lnd(x, mu) = -1 / x - (log(x) - mu) / x
		addg!(:beta_f1, -θ.beta_f1)
		addg!(:lengthscale_f1, lnd(θ.lengthscale_f1, log(700 / m.xsd)))
		addg!(:sigma_f1, -θ.sigma_f1 / m.sigma_f1_sd^2)
		addg!(:sigma, -σ / 0.25)
		m.intercept && addg!(:intercept, -θ.intercept)
		if m.J_f2 > 0
			addg!(:beta_f2, -θ.beta_f2)
			addg!(:lengthscale_f2, -θ.lengthscale_f2 / 0.01)
			addg!(:sigma_f2, -θ.sigma_f2)
		end
		has_dow && addg!(:beta_f3, -θ.beta_f3)
		if m.M_g3 > 0
			addg!(:beta_g3, -θ.beta_g3)
			addg!(:lengthscale_g3, lnd(θ.lengthscale_g3, log(7000 / m.xsd)))
			addg!(:sigma_g3, -θ.sigma_g3 / 0.01)
		end
		isempty(m.floats) || addg!(:beta_f5, -θ.beta_f5)
		if m.f4 == :normal
			s4 = θ.sigma_f4
			g[:beta_f4] = gb4 .- θ.beta_f4 ./ s4^2
			g[:sigma_f4] = -366 / s4 + sum(abs2, θ.beta_f4) / s4^3 - s4 / 0.01
		elseif m.f4 == :t
			s4, ν = θ.sigma_f4, θ.nu_f4
			z = θ.beta_f4 ./ s4
			wz = 1 .+ z .^ 2 ./ ν
			g[:beta_f4] = gb4 .- (ν + 1) .* z ./ (ν * s4 .* wz)
			g[:sigma_f4] = sum(-1 / s4 .+ (ν + 1) .* z .^ 2 ./ (ν * s4 .* wz)) - s4 / 0.01
			g[:nu_f4] = sum(0.5 * SF.digamma((ν + 1) / 2) - 0.5 * SF.digamma(ν / 2) - 0.5 / ν .- 0.5 .* log.(wz) .+
				(ν + 1) / 2 .* (z .^ 2 ./ ν^2) ./ wz) + 1 / ν - 0.1
		elseif m.f4 in (:rhs, :rhs_nc)
			h = m.hs
			A = h.slab_scale^2 * θ.caux_f4                # c^2
			λ, τ = θ.lambda_f4, θ.tau_f4
			B = τ^2 .* λ .^ 2
			v = A .* B ./ (A .+ B)                          # scale^2
			if m.f4 == :rhs
				g[:beta_f4] = gb4 .- θ.beta_f4 ./ v
				g[:sigma_f4] = -θ.sigma_f4 / 0.01
				hv = -0.5 .+ 0.5 .* θ.beta_f4 .^ 2 ./ v      # d lp / d log(scale^2)
			else
				s = sqrt.(v)
				g[:z_f4] = s .* gb4 .- θ.z_f4
				hv = 0.5 .* s .* θ.z_f4 .* gb4
			end
			glogB = hv .* A ./ (A .+ B)
			νl, νg, sg = h.nu_local, h.nu_global, 2h.scale_global
			g[:caux_f4] = sum(hv .* B ./ (A .+ B)) / θ.caux_f4 - (h.slab_df / 2 + 1) / θ.caux_f4 + (h.slab_df / 2) / θ.caux_f4^2
			g[:lambda_f4] = 2 .* glogB ./ λ .- (νl + 1) .* λ ./ (νl .+ λ .^ 2)
			g[:tau_f4] = 2 * sum(glogB) / τ - (νg + 1) * τ / (νg * sg^2 + τ^2)
		end
		lp, g
	end
	BayesianWorkflowDHMCPlutoSupport.ADgradient(::Val{:manual}, ℓ::TransformedLogDensity{<:Any, GPBirths}) =
		ManualGradient(ℓ, θ -> gp_logpost_grad(ℓ.log_density_function, θ))
	# one BLAS thread: the products are small, and the machine may be busy
	BLAS.set_num_threads(1)
end;

# ╔═╡ 861f84c4-6461-5d15-8358-5f8240a5ea5e
md"""
###### The workflow helpers. Optimization, the Laplace approximation, Pathfinder and the short MCMC runs of the CmdStan notebook are CmdStan methods; their DynamicHMC-side versions:

* `gp_mode(m, t)`: L-BFGS (Optim.jl) on the unconstrained scale, with the log Jacobian (CmdStan's `Optimize(jacobian = true)`), from uniform(-0.1, 0.1) starting values (`init = 0.1`).
* `gp_laplace(m, t)`: the normal approximation at that mode on the unconstrained scale (covariance from the Hessian, by central differences of the gradient), its draws transformed back, and the Pareto ``\hat{k}`` of the ratios ``p/q`` (CmdStan's `Laplace`).
* Pathfinder has no counterpart in this project. Its role in the CmdStan notebook, starting points for the short MCMC runs, is played by draws from `gp_laplace` (`gp_inits`); when the Hessian at the mode is not negative definite, all chains start at the mode.
* `short_mcmc(m, t, inits)`: one chain per starting point (`nothing`: DynamicHMC's random uniform(-2, 2) start, as Stan's default), 100 draws after a warmup of 20 + 25 + 50 + 20 iterations (DynamicHMC's stages need at least 20 iterations; Stan's 100 warmup iterations use 15 + 25 + 50 + 10).
* `runs(r)` counts divergent transitions and trees that reached the maximum depth (10, as in Stan).
"""

# ╔═╡ 1e8ca32f-f97f-5a67-9ee9-68ec6d4a297b
begin
	import Optim
	function gp_mode(m, t; iterations = 1000, rng = Xoshiro(1))
		∇ℓ = BayesianWorkflowDHMCPlutoSupport.ADgradient(:manual, TransformedLogDensity(t, m))
		f(x) = -LDP.logdensity_and_gradient(∇ℓ, x)[1]
		g!(G, x) = (G .= .-LDP.logdensity_and_gradient(∇ℓ, x)[2])
		x0 = 0.2 .* rand(rng, LDP.dimension(∇ℓ)) .- 0.1
		res = Optim.optimize(f, g!, x0, Optim.LBFGS(), Optim.Options(; iterations))
		x̂ = Optim.minimizer(res)
		(x = x̂, θ = TransformVariables.transform(t, x̂), converged = Optim.converged(res), ∇ℓ)
	end
	function gp_laplace(m, t; ndraws = 400, rng = Xoshiro(1), h = 1e-5)
		(; x, θ, converged, ∇ℓ) = gp_mode(m, t; rng)
		grad(z) = LDP.logdensity_and_gradient(∇ℓ, z)[2]
		d = length(x)
		H = reduce(hcat, [(grad(x .+ h .* (1:d .== i)) .- grad(x .- h .* (1:d .== i))) ./ 2h for i in 1:d])
		P = Symmetric(-(H + H') / 2)
		isposdef(P) || return (; mode = θ, converged, posdef = false)
		q = MvNormal(x, inv(P))
		X = rand(rng, q, ndraws)
		lp = [LDP.logdensity(∇ℓ, z) for z in eachcol(X)]
		θs = [TransformVariables.transform(t, z) for z in eachcol(X)]
		post = DataFrame(permutedims(reduce(hcat, BayesianWorkflowDHMCPlutoSupport.flat_values.(θs))),
			BayesianWorkflowDHMCPlutoSupport.flat_names(θ))
		(; mode = θ, converged, posdef = true, post, draws = θs, pareto_k = importance_weights(lp .- logpdf(q, X))[2])
	end
	# starting points for 4 chains: draws of the Laplace approximation, or the mode
	function gp_inits(m, t; rng = Xoshiro(1))
		la = gp_laplace(m, t; ndraws = 4, rng)
		la.posdef ? la.draws : fill(la.mode, 4)
	end
	short_warmup = default_warmup_stages(; init_steps = 20, middle_steps = 25, doubling_stages = 2, terminating_steps = 20)
	function short_mcmc(m, t, inits; seed = 1, ndraws = 100, warmup_stages = short_warmup)
		rng = Xoshiro(seed)
		# a starting point may have more fields (e.g. a draw of a larger model): keep those of t
		select_init(θ) = isnothing(θ) ? θ : (ks = keys(getfield(t, :inner)); NamedTuple{ks}(map(k -> θ[k], ks)))
		rs = [dhmc_sample(m, t; ndraws, nchains = 1, ad = :manual, init = select_init(init), warmup_stages, rng) for init in inits]
		BayesianWorkflowDHMCPlutoSupport.DHMCResult(t, first(rs).names, reduce(vcat, [r.chains for r in rs]),
			reduce(vcat, [r.elapsed for r in rs]))
	end
	function runs(r)
		ts = reduce(vcat, [c.tree_statistics for c in r.chains])
		(divergent = count(s -> DynamicHMC.is_divergent(s.termination), ts),
		 treedepth_hits = count(s -> s.termination == DynamicHMC.REACHED_MAX_DEPTH, ts), draws = length(ts))
	end
	gsummary(r, vars) = filter(row -> row.parameters in vars, dhmc_summary(r))
	hyper(r) = filter(row -> any(p -> startswith(row.parameters, p), ("sigma", "lengthscale", "nu", "tau", "caux")), dhmc_summary(r))
	# the draws as NamedTuples, and the posterior means of the generated quantities
	gp_draws(r) = [TransformVariables.transform(r.transformation, c.posterior_matrix[:, d]) for c in r.chains
		for d in axes(c.posterior_matrix, 2)]
	function gp_means(m, r)
		gqs = [gp_gq(m, θ) for θ in gp_draws(r)]
		NamedTuple(k => mean(getfield.(gqs, k)) for k in keys(first(gqs)))
	end
	elpd(m, r) = psisloo(pointwise_loglik(θ -> loglik_terms(m, θ), r))
	function data_and_fit(f_mean; title = "")
		f = Figure(; size = (1000, 350))
		ax = Axis(f[1, 1]; title, xlabel = "Date", ylabel = "Relative number of births")
		scatter!(ax, births.t, births.relative; color = (:black, 0.3), markersize = 2)
		lines!(ax, births.t, exp.(f_mean); color = :steelblue, linewidth = 2)
		f
	end
end;

# ╔═╡ 94da63d3-d775-5f11-8540-55118a70dcc0
function doy_effects(post; floats = false, title = "")
	E = exp.(Matrix(post[:, ["beta_f4.$d" for d in 1:366]]) .* ysd)
	if floats
		# floating days at their dates in 1988, as in the book's code (day 6940 is 1 January 1988)
		F = exp.(Matrix(post[:, ["beta_f5.$k" for k in 1:3]]) .* ysd)
		for (day, k) in zip([memorial_days[20], labor_days[20], labor_days[40], thanksgiving_days[20], thanksgiving_days[40]] .- 6939,
				[1, 2, 2, 3, 3])
			E[:, day] .*= F[:, k]
		end
	end
	m = vec(median(E; dims = 1))
	lo, hi = vec(mapslices(x -> quantile(x, 0.05), E; dims = 1)), vec(mapslices(x -> quantile(x, 0.95), E; dims = 1))
	f = Figure(; size = (1000, 400))
	ax = doy_axis(f[1, 1]; title, ylabel = "Relative number of births")
	hlines!(ax, 1; color = :grey)
	rangebars!(ax, 1:366, lo, hi; color = (:steelblue, 0.5))
	scatter!(ax, 1:366, m; color = :black, markersize = 4)
	scatter!(ax, thirteenths, m[thirteenths]; color = :white, strokecolor = :black, strokewidth = 1, markersize = 7)
	labels = floats ? [special_days; [(memorial_days[20] - 6939, "Memorial day"), (labor_days[20] - 6939, "Labor day"),
		(thanksgiving_days[20] - 6939, "Thanksgiving")]] : special_days
	for (d, l) in labels
		text!(ax, d, m[d]; text = l, fontsize = 11, align = (:left, m[d] < 1 ? :top : :bottom), offset = (3, 0))
	end
	f
end

# ╔═╡ bfcac851-29d2-52a9-af74-decdd2058480
md"
### Model 5: special days with a regularized horseshoe prior.

Model 4 plus day-of-year effects ``\beta_{\text{day of year}}`` with a regularized horseshoe prior (non-centered, `gpbf5.stan`). The book found this model slow (100% of the iterations at the maximum treedepth). Every gradient of this model (812 parameters) needs a pass over the data; to keep the run time of the notebook down, it is run with 2 chains of 100 draws instead of 4.
"

# ╔═╡ b301cb0d-ac45-5b16-b66d-5214f219e1d1
md"""###### The Stan program of the CmdStan notebook (`stan_gpbf5`):
```stan
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
  array[N] int day_of_week;  // 
  array[N] int day_of_year;  // 
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
  int<lower=1> J_f2;   // number of cos and sin functions for periodic
  real<lower=0> c_g3;  // factor c to determine the boundary value L
  int<lower=1> M_g3;   // number of basis functions for smooth function
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  real xmax = max(x);
  vector[N] x1 = x/xmax;
  real scale_global = 0.1; // scale for the half-t prior for tau
  real nu_global = 1;	   // degrees of freedom for the half-t priors for tau
  real nu_local = 1;       // for the regularized horseshoe
  real slab_scale = 1;     // for the regularized horseshoe
  real slab_df = 100;      // for the regularized horseshoe
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
  // Basis functions for f2
  real period_year = 365.25/xsd;
  matrix[N,2*J_f2] PHI_f2 = PHI_periodic(N, J_f2, 2*pi()/period_year, xn);
  // Basis functions for g3
  real L_g3= c_g3*max(xn);
  matrix[N,M_g3] PHI_g3 = PHI(N, M_g3, L_g3, xn);
  // Concatenated basis functions for f1 and f2
  matrix[N,M_f1+2*J_f2] PHI_f = append_col(PHI_f1, PHI_f2);
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients for f1
  vector[2*J_f2] beta_f2;       // the basis functions coefficients for f2
  vector[6] beta_f3;            // day of week effect
  vector[M_g3] beta_g3;         // the basis functions coefficients for g3
  real<lower=0> lengthscale_f1; //
  real<lower=0> lengthscale_f2; //
  real<lower=0> lengthscale_g3; //
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma_f2;       // scale of f2
  real<lower=0> sigma_g3;       // scale of g3
  // regularized horseshoe
  real <lower=0> tau_f4;         // global shrinkage parameter
  vector <lower=0>[366] lambda_f4; // local shrinkage parameter
  real<lower=0> caux_f4;
  vector<multiplier=sqrt( (slab_scale * sqrt(caux_f4))^2 * square(lambda_f4) ./ ((slab_scale * sqrt(caux_f4))^2 + tau_f4^2*square(lambda_f4)))*tau_f4>[366] beta_f4;
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
  // day of week effect with increasing magnitude (Monday set to 0)
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] g3 = PHI_g3 * (diagSPD_g3 .* beta_g3);
  vector[N] intercept = 0.0 + exp(g3).*f_day_of_week[day_of_week];
  intercept += beta_f4[day_of_year];
  real c_f4 = slab_scale * sqrt(caux_f4); // slab scale
  // priors
  beta_f1 ~ normal(0, 1);
  beta_f2 ~ normal(0, 1);
  beta_f3 ~ normal(0, 1);
  beta_g3 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  lengthscale_f2 ~ normal(0, .1);
  lengthscale_g3 ~ lognormal(log(7000/xsd), 1);
  sigma_f1 ~ normal(0, 1);
  sigma_f2 ~ normal(0, 1);
  sigma_g3 ~ normal(0, 0.1);
  // regularized horseshoe
  beta_f4 ~ normal(0, sqrt( c_f4^2 * square(lambda_f4) ./ (c_f4^2 + tau_f4^2*square(lambda_f4)))*tau_f4);
  lambda_f4 ~ student_t(nu_local, 0, 1);
  tau_f4 ~ student_t(nu_global, 0, scale_global*2);
  caux_f4 ~ inv_gamma(0.5*slab_df, 0.5*slab_df);
  sigma ~ normal(0, 0.5);
  // model
  yn ~ normal_id_glm(PHI_f,
		     intercept,
		     append_row(diagSPD_f1 .* beta_f1, diagSPD_f2 .* beta_f2),
		     sigma);
}
generated quantities {
  vector[N] f1;
  vector[N] f2;
  vector[N] f3;
  vector[N] f;
  vector[7] f_day_of_week;
  vector[N] log_lik;
  {
    // spectral densities
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
    vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
    // day of week effect with increasing magnitude (Monday set to 0)
    vector[N] g3 = PHI_g3 * (diagSPD_g3 .* beta_g3);
    vector[7] f_day_of_week_n = append_row(0, beta_f3);
    // functions scaled back to original scale
    f1 = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd;
    f2 = (PHI_f2 * (diagSPD_f2 .* beta_f2))*ysd;
    f3 = exp(g3).*f_day_of_week_n[day_of_week]*ysd;
    f_day_of_week = f_day_of_week_n*ysd;
    f = f1 + f2 + f3 + beta_f4[day_of_year] + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
```"""

# ╔═╡ 93aacbbe-ead7-55f6-bf80-9221d121624d
begin
	m_5 = GPBirths(data_5; J_f2 = 20, dow = true, M_g3 = 5, doy = true, f4 = :rhs_nc)
	t_5 = transformation(m_5)
end;

# ╔═╡ 06800d45-9063-55cb-bc1e-2bb515857756
md" ###### The hand-written gradient against ForwardDiff of the plain log density, at a random point on the unconstrained scale (largest differences of the log density and of the gradient, relative to the largest gradient element), for model 5 and for the two other priors of the day-of-year effects (models 8 with the Student-t prior and the centered regularized horseshoe, defined below):"

# ╔═╡ b3bb7c19-8b6c-5b9b-8ee2-a174beac75d2
function gradient_check(m; rng = Xoshiro(1))
	ℓ = TransformedLogDensity(transformation(m), m)
	x = 0.3 .* randn(rng, LDP.dimension(ℓ))
	lp, G = LDP.logdensity_and_gradient(BayesianWorkflowDHMCPlutoSupport.ADgradient(:manual, ℓ), x)
	lp_fd, G_fd = LDP.logdensity_and_gradient(BayesianWorkflowDHMCPlutoSupport.ADgradient(:ForwardDiff, ℓ), x)
	(parameters = length(x), diff_logdensity = abs(lp - lp_fd), max_rel_diff_gradient = maximum(abs, G .- G_fd) / maximum(abs, G_fd))
end

# ╔═╡ 39e15895-80f9-5852-8297-4605362c3d35
gradient_check(m_5)

# ╔═╡ 896020ce-303b-518d-b358-f2063e8210ce
begin
	# the draws with beta_f4 = scale .* z_f4 (the multiplier of the Stan program)
	function add_beta_f4!(post, m, r)
		B = reduce(hcat, [beta_f4(m, θ) for θ in gp_draws(r)])'
		for d in 1:366
			post[!, "beta_f4.$d"] = B[:, d]
		end
		post
	end
	t_init_5 = @elapsed inits_5 = gp_inits(m_5, t_5)
	t_fit_5 = @elapsed fit_5 = short_mcmc(m_5, t_5, inits_5[1:2])
	post_5 = add_beta_f4!(posterior_df(fit_5), m_5, fit_5)
	(laplace_seconds = round(t_init_5; digits = 1), mcmc_seconds = round(t_fit_5; digits = 1), runs = runs(fit_5))
end

# ╔═╡ 3fa87fe3-99d4-5a39-a40e-c572c7225914
(elpd_loo = round(elpd(m_5, fit_5)[1]), max_rhat = round(maximum(filter(!isnan, dhmc_summary(fit_5).rhat)); digits = 2))

# ╔═╡ d205c181-95a7-5909-8ace-30e858f7525f
md"
In the book this model needs 100% of the iterations at the maximum treedepth (10) with Stan, and the CmdStan notebook shows the same. Here DynamicHMC, with its own adaptation of the diagonal metric, needed about 170 seconds for the 2 chains (on a busy machine), without reaching the maximum treedepth, but the short chains have not converged for all hyperparameters (``\hat{R}`` up to about 1.2 for ``\sigma_{f_2}`` and ``\tau``). The book therefore simplifies the model: without the time-varying day-of-week effects and with a normal prior for the day-of-year effects.
"

# ╔═╡ 530990d5-2e9b-5445-b864-0fb08064af3c
md"
### Model 6: day-of-year effects with a normal prior, without time-varying day-of-week effects.
"

# ╔═╡ 2867bc45-8179-56c5-a167-627837ac9e01
md"""###### The Stan program of the CmdStan notebook (`stan_gpbf6`):
```stan
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
  array[N] int day_of_week;  // 
  array[N] int day_of_year;  // 
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
  int<lower=1> J_f2;   // number of cos and sin functions for periodic
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
  // Basis functions for f2
  real period_year = 365.25/xsd;
  matrix[N,2*J_f2] PHI_f2 = PHI_periodic(N, J_f2, 2*pi()/period_year, xn);
  // Concatenated basis functions for f1 and f2
  matrix[N,M_f1+2*J_f2] PHI_f = append_col(PHI_f1, PHI_f2);
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients for f1
  vector[2*J_f2] beta_f2;       // the basis functions coefficients for f2
  vector[6] beta_f3;            // day of week effect
  vector[366] beta_f4;          // day of year effect
  real<lower=0> lengthscale_f1; //
  real<lower=0> lengthscale_f2; //
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma_f2;       // scale of f2
  real<lower=0> sigma_f4;       // scale of day of year effect
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1 and f2
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  // day of week and day of year effects
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] intercept = 0.0 + f_day_of_week[day_of_week] + beta_f4[day_of_year];
  // priors
  beta_f1 ~ normal(0, 1);
  beta_f2 ~ normal(0, 1);
  beta_f3 ~ normal(0, 1);
  beta_f4 ~ normal(0, sigma_f4);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  lengthscale_f2 ~ normal(0, .1);
  sigma_f1 ~ normal(0, 1);
  sigma_f2 ~ normal(0, 1);
  sigma_f4 ~ normal(0, 0.1);
  sigma ~ normal(0, 0.5);
  // model
  yn ~ normal_id_glm(PHI_f,
		     intercept,
		     append_row(diagSPD_f1 .* beta_f1, diagSPD_f2 .* beta_f2),
		     sigma);
}
generated quantities {
  vector[N] f1;
  vector[N] f2;
  vector[N] f;
  vector[7] f_day_of_week;
  vector[N] log_lik;
  {
    // spectral densities for f1 and f2
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  // day of week and day of year effects
    vector[7] f_day_of_week_n = append_row(0, beta_f3);
    vector[N] intercept = 0.0 + f_day_of_week_n[day_of_week] + beta_f4[day_of_year];
    f_day_of_week = f_day_of_week_n*ysd;
    // functions scaled back to original scale
    f1 = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd;
    f2 = (PHI_f2 * (diagSPD_f2 .* beta_f2))*ysd;
    f = f1 + f2 + (intercept-0.0)*ysd + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
```"""

# ╔═╡ ac8cb8e4-88ab-5880-8360-eec50dbdf5f9
begin
	m_6 = GPBirths(data_6; J_f2 = 20, dow = true, doy = true)
	t_6 = transformation(m_6)
end;

# ╔═╡ a7e60fe3-c134-51d9-a21e-b8db40a2616c
begin
	inits_6 = gp_inits(m_6, t_6)
	fit_6 = short_mcmc(m_6, t_6, inits_6)
	post_6 = posterior_df(fit_6)
	(hyper = hyper(fit_6), runs = runs(fit_6))
end

# ╔═╡ 07746e4b-cb78-5575-947d-b436287c767c
doy_effects(post_6; title = "Model 6: day-of-year effects (medians and 90% intervals)")

# ╔═╡ 532a30d1-2fa8-5c4a-b760-d73afb7adca9
md"
Figure 27.14: special days stand out, and the floating holidays (Memorial Day, Labor Day, Thanksgiving) show up as dips spread over a week. Open circles: the 13th of each month.

### Model 7: floating special days.
"

# ╔═╡ 0b9db8dc-a145-5e6d-9a8b-43d97d4c07b7
md"""###### The Stan program of the CmdStan notebook (`stan_gpbf7`):
```stan
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
  array[N] int day_of_week;  // 
  array[N] int day_of_year;  // 
  array[20] int memorial_days;
  array[40] int labor_days;
  array[40] int thanksgiving_days;
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
  int<lower=1> J_f2;   // number of cos and sin functions for periodic
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
  // Basis functions for f2
  real period_year = 365.25/xsd;
  matrix[N,2*J_f2] PHI_f2 = PHI_periodic(N, J_f2, 2*pi()/period_year, xn);
  // Concatenated basis functions for f1 and f2
  matrix[N,M_f1+2*J_f2] PHI_f = append_col(PHI_f1, PHI_f2);
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients for f1
  vector[2*J_f2] beta_f2;       // the basis functions coefficients for f2
  vector[6] beta_f3;            // day of week effect
  vector[366] beta_f4;          // day of year effect
  vector[3] beta_f5;            // floating special days effects
  real<lower=0> lengthscale_f1; //
  real<lower=0> lengthscale_f2; //
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma_f2;       // scale of f2
  real<lower=0> sigma_f4;       // scale of day of year effect
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1 and f2
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  // day of week and day of year effects
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] intercept = f_day_of_week[day_of_week] + beta_f4[day_of_year];
  // these floating days overrule day_of_week and day_of_year
  intercept[memorial_days] = rep_vector(beta_f5[1], size(memorial_days));
  intercept[labor_days] = rep_vector(beta_f5[2], size(labor_days));
  intercept[thanksgiving_days] = rep_vector(beta_f5[3], size(thanksgiving_days));
  intercept += 0.0;
  // priors
  beta_f1 ~ normal(0, 1);
  beta_f2 ~ normal(0, 1);
  beta_f3 ~ normal(0, 1);
  beta_f4 ~ normal(0, sigma_f4);
  beta_f5 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  lengthscale_f2 ~ normal(0, .1);
  sigma_f1 ~ normal(0, 1);
  sigma_f2 ~ normal(0, 1);
  sigma_f4 ~ normal(0, 0.1);
  sigma ~ normal(0, 0.5);
  // model
  yn ~ normal_id_glm(PHI_f,
		     intercept,
		     append_row(diagSPD_f1 .* beta_f1, diagSPD_f2 .* beta_f2),
		     sigma);
}
generated quantities {
  vector[N] f1;
  vector[N] f2;
  vector[N] f;
  vector[7] f_day_of_week;
  vector[N] log_lik;
  {
    // spectral densities for f1 and f2
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
    // day of week and day of year effects
    vector[7] f_day_of_week_n = append_row(0, beta_f3);
    vector[N] intercept = f_day_of_week_n[day_of_week] + beta_f4[day_of_year];
    // these floating days overrule day_of_week and day_of_year
    intercept[memorial_days] = rep_vector(beta_f5[1], size(memorial_days));
    intercept[labor_days] = rep_vector(beta_f5[2], size(labor_days));
    intercept[thanksgiving_days] = rep_vector(beta_f5[3], size(thanksgiving_days));
    intercept += 0.0;
    // functions scaled back to original scale
    f_day_of_week = f_day_of_week_n*ysd;
    f1 = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd;
    f2 = (PHI_f2 * (diagSPD_f2 .* beta_f2))*ysd;
    f = f1 + f2 + (intercept-0.0)*ysd + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
```"""

# ╔═╡ c95378ab-7b4b-5c82-863c-eac37c79109b
begin
	m_7 = GPBirths(data_7; J_f2 = 20, dow = true, doy = true, floats = true)
	t_7 = transformation(m_7)
end;

# ╔═╡ 0008392a-6424-54b8-8e55-6ad5e7572a8a
begin
	inits_7 = gp_inits(m_7, t_7)
	fit_7 = short_mcmc(m_7, t_7, inits_7)
	post_7 = posterior_df(fit_7)
	(hyper = hyper(fit_7), runs = runs(fit_7), floating = gsummary(fit_7, ["beta_f5.1", "beta_f5.2", "beta_f5.3"]))
end

# ╔═╡ d40542f1-4421-5755-9da5-64a49ba22ebf
doy_effects(post_7; floats = true, title = "Model 7: day-of-year and floating special-day effects")

# ╔═╡ 4961a2af-5870-584e-b9cb-b374a0da6617
md"
Figure 27.15: the floating days, shown at their 1988 dates (the book's code uses 1988; its caption says 1968), are now much more pronounced.

### Model 8: time-varying day-of-week effects again.
"

# ╔═╡ 26580f9d-67d7-5e08-84b5-a87d0b9b8572
md"""###### The Stan program of the CmdStan notebook (`stan_gpbf8`):
```stan
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
  array[N] int day_of_week;  // 
  array[N] int day_of_year;  // 
  array[20] int memorial_days;
  array[40] int labor_days;
  array[40] int thanksgiving_days;
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
  int<lower=1> J_f2;   // number of cos and sin functions for periodic
  real<lower=0> c_g3;  // factor c to determine the boundary value L
  int<lower=1> M_g3;   // number of basis functions for smooth function
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
  // Basis functions for f2
  real period_year = 365.25/xsd;
  matrix[N,2*J_f2] PHI_f2 = PHI_periodic(N, J_f2, 2*pi()/period_year, xn);
  // Basis functions for g3
  real L_g3= c_g3*max(xn);
  matrix[N,M_g3] PHI_g3 = PHI(N, M_g3, L_g3, xn);
  // Concatenated basis functions for f1 and f2
  matrix[N,M_f1+2*J_f2] PHI_f = append_col(PHI_f1, PHI_f2);
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients for f1
  vector[2*J_f2] beta_f2;       // the basis functions coefficients for f2
  vector[6] beta_f3;            // day of week effect
  vector[M_g3] beta_g3;         // the basis functions coefficients for g3
  vector[366] beta_f4;          // day of year effect
  vector[3] beta_f5;            // floating special days effects
  real<lower=0> lengthscale_f1; //
  real<lower=0> lengthscale_f2; //
  real<lower=0> lengthscale_g3; //
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma_f2;       // scale of f2
  real<lower=0> sigma_g3;       // scale of g3
  real<lower=0> sigma_f4;       // scale of day of year effect
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1, f2, and g3
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
  // day of week and day of year effects
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] eg3 = exp(PHI_g3 * (diagSPD_g3 .* beta_g3));
  vector[N] intercept = eg3.*f_day_of_week[day_of_week] + beta_f4[day_of_year];
  // these floating days overrule day_of_week and day_of_year
  intercept[memorial_days] = rep_vector(beta_f5[1], size(memorial_days));
  intercept[labor_days] = rep_vector(beta_f5[2], size(labor_days));
  intercept[thanksgiving_days] = rep_vector(beta_f5[3], size(thanksgiving_days));
  intercept += 0.0;
  // priors
  beta_f1 ~ normal(0, 1);
  beta_f2 ~ normal(0, 1);
  beta_f3 ~ normal(0, 1);
  beta_g3 ~ normal(0, 1);
  beta_f4 ~ normal(0, sigma_f4);
  beta_f5 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  lengthscale_f2 ~ normal(0, .1);
  lengthscale_g3 ~ lognormal(log(7000/xsd), 1);
  sigma_f1 ~ normal(0, 1);
  sigma_f2 ~ normal(0, 1);
  sigma_g3 ~ normal(0, 0.1);
  sigma_f4 ~ normal(0, 0.1);
  sigma ~ normal(0, 0.5);
  // model
  yn ~ normal_id_glm(PHI_f,
		     intercept,
		     append_row(diagSPD_f1 .* beta_f1, diagSPD_f2 .* beta_f2),
		     sigma);
}
generated quantities {
  vector[N] f1;
  vector[N] f2;
  vector[N] f3;
  vector[N] f;
  vector[7] f_day_of_week;
  vector[N] log_lik;
  {
    // spectral densities for f1, f2, and g3
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
    vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
    // day of week and day of year effects
    vector[7] f_day_of_week_n = append_row(0, beta_f3);
    vector[N] eg3 = exp(PHI_g3 * (diagSPD_g3 .* beta_g3));
    vector[N] intercept = eg3.*f_day_of_week_n[day_of_week] + beta_f4[day_of_year];
    // these floating days overrule day_of_week and day_of_year
    intercept[memorial_days] = rep_vector(beta_f5[1], size(memorial_days));
    intercept[labor_days] = rep_vector(beta_f5[2], size(labor_days));
    intercept[thanksgiving_days] = rep_vector(beta_f5[3], size(thanksgiving_days));
    // functions scaled back to original scale
    f3 = eg3.*f_day_of_week_n[day_of_week]*ysd;
    f_day_of_week = f_day_of_week_n*ysd;
    f1 = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd;
    f2 = (PHI_f2 * (diagSPD_f2 .* beta_f2))*ysd;
    f = f1 + f2 + intercept*ysd + ymean;
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
```"""

# ╔═╡ 0f5edcd4-eaf7-5543-aa16-0c5af15a334f
begin
	m_8 = GPBirths(data_8; J_f2 = 20, dow = true, M_g3 = 5, doy = true, floats = true)
	t_8 = transformation(m_8)
end;

# ╔═╡ bb1e3e0a-6954-5e35-82e4-60371c279dc1
begin
	inits_8 = gp_inits(m_8, t_8)
	fit_8 = short_mcmc(m_8, t_8, inits_8)
	post_8 = posterior_df(fit_8)
	(hyper = hyper(fit_8), runs = runs(fit_8))
end

# ╔═╡ 48a4441e-909d-57ec-95fd-344ba2cf2e37
md"
### Model 8 with a Student-t prior for the day-of-year effects.

The mode of this model (with the Jacobian) has ``\sigma_{f_4}`` near ``10^{-4}`` and ``\nu`` about 0.5, a corner of the posterior where the chains got stuck; the chains start instead at the last draws of model 8, with ``\sigma_{f_4} = 0.01`` and ``\nu = 1``. As model 5, it is run with 2 chains.
"

# ╔═╡ 0ac8310b-e1c3-5a2a-a80e-ddd6bcac7ad6
md"""###### The Stan program of the CmdStan notebook (`stan_gpbf8tnu`):
```stan
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
  array[N] int day_of_week;  // 
  array[N] int day_of_year;  // 
  array[20] int memorial_days;
  array[40] int labor_days;
  array[40] int thanksgiving_days;
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
  int<lower=1> J_f2;   // number of cos and sin functions for periodic
  real<lower=0> c_g3;  // factor c to determine the boundary value L
  int<lower=1> M_g3;   // number of basis functions for smooth function
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
  // Basis functions for f2
  real period_year = 365.25/xsd;
  matrix[N,2*J_f2] PHI_f2 = PHI_periodic(N, J_f2, 2*pi()/period_year, xn);
  // Basis functions for g3
  real L_g3= c_g3*max(xn);
  matrix[N,M_g3] PHI_g3 = PHI(N, M_g3, L_g3, xn);
  // Concatenated basis functions for f1 and f2
  matrix[N,M_f1+2*J_f2] PHI_f = append_col(PHI_f1, PHI_f2);
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients for f1
  vector[2*J_f2] beta_f2;       // the basis functions coefficients for f2
  vector[6] beta_f3;            // day of week effect
  vector[M_g3] beta_g3;         // the basis functions coefficients for g3
  vector[366] beta_f4;          // day of year effect
  vector[3] beta_f5;            // floating special days effects
  real<lower=0> lengthscale_f1; //
  real<lower=0> lengthscale_f2; //
  real<lower=0> lengthscale_g3; //
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma_f2;       // scale of f2
  real<lower=0> sigma_g3;       // scale of g3
  real<lower=0> sigma_f4;       // scale of day of year effect
  real<lower=0> nu_f4;
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1, f2, and g3
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
  // day of week and day of year effects
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] eg3 = exp(PHI_g3 * (diagSPD_g3 .* beta_g3));
  vector[N] intercept = eg3.*f_day_of_week[day_of_week] + beta_f4[day_of_year];
  // these floating days overrule day_of_week and day_of_year
  intercept[memorial_days] = rep_vector(beta_f5[1], size(memorial_days));
  intercept[labor_days] = rep_vector(beta_f5[2], size(labor_days));
  intercept[thanksgiving_days] = rep_vector(beta_f5[3], size(thanksgiving_days));
  intercept += 0.0;
  // priors
  beta_f1 ~ normal(0, 1);
  beta_f2 ~ normal(0, 1);
  beta_f3 ~ normal(0, 1);
  beta_g3 ~ normal(0, 1);
  beta_f4 ~ student_t(nu_f4, 0, sigma_f4);
  beta_f5 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  lengthscale_f2 ~ normal(0, .1);
  lengthscale_g3 ~ lognormal(log(7000/xsd), 1);
  sigma_f1 ~ normal(0, 1);
  sigma_f2 ~ normal(0, 1);
  sigma_g3 ~ normal(0, 0.1);
  sigma_f4 ~ normal(0, 0.1);
  nu_f4 ~ gamma(2, 0.1);
  sigma ~ normal(0, 0.5);
  // model
  yn ~ normal_id_glm(PHI_f,
		     intercept,
		     append_row(diagSPD_f1 .* beta_f1, diagSPD_f2 .* beta_f2),
		     sigma);
}
generated quantities {
  vector[N] f1;
  vector[N] f2;
  vector[N] f3;
  vector[N] f;
  vector[7] f_day_of_week;
  vector[N] log_lik;
  {
    // spectral densities for f1, f2, and g3
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
    vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
    // day of week and day of year effects
    vector[7] f_day_of_week_n = append_row(0, beta_f3);
    vector[N] eg3 = exp(PHI_g3 * (diagSPD_g3 .* beta_g3));
    vector[N] intercept = eg3.*f_day_of_week_n[day_of_week] + beta_f4[day_of_year];
    // these floating days overrule day_of_week and day_of_year
    intercept[memorial_days] = rep_vector(beta_f5[1], size(memorial_days));
    intercept[labor_days] = rep_vector(beta_f5[2], size(labor_days));
    intercept[thanksgiving_days] = rep_vector(beta_f5[3], size(thanksgiving_days));
    // functions scaled back to original scale
    f3 = eg3.*f_day_of_week_n[day_of_week]*ysd;
    f_day_of_week = f_day_of_week_n*ysd;
    f1 = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd;
    f2 = (PHI_f2 * (diagSPD_f2 .* beta_f2))*ysd;
    f = f1 + f2 + intercept*ysd + ymean;
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
```"""

# ╔═╡ f224bd19-66bd-54b6-95ed-40365d47eac8
begin
	m_8t = GPBirths(data_8; J_f2 = 20, dow = true, M_g3 = 5, doy = true, floats = true, f4 = :t)
	t_8t = transformation(m_8t)
end;

# ╔═╡ d2b96d38-c120-54b2-878d-f79627c902ef
gradient_check(m_8t)

# ╔═╡ a7b380ef-b47e-57a2-9804-274edfce10d3
begin
	# the last draw of each chain of model 8
	last_draws(r) = [TransformVariables.transform(r.transformation, c.posterior_matrix[:, end]) for c in r.chains]
	inits_8t = [merge(θ, (sigma_f4 = 0.01, nu_f4 = 1.0)) for θ in last_draws(fit_8)[1:2]]
	fit_8t = short_mcmc(m_8t, t_8t, inits_8t)
	post_8t = posterior_df(fit_8t)
	(hyper = hyper(fit_8t), runs = runs(fit_8t))
end

# ╔═╡ 81b2b5b5-cd78-5e6c-a8e1-9d74a072c870
md"
Book: ``\nu`` about 0.6 (heavy tails, a few large effects and many small ones). Here ``\nu`` is about 0.7 and ``\sigma_{f_4}`` about 0.004 (CmdStan notebook: ``\nu`` 0.71 in the final model, notebook 27.04); ``\sigma_{f_4}`` mixes slowly (``\hat{R}`` about 1.15 and an ESS of about 10 in these short chains), and some iterations reach the maximum treedepth.

### Model 8 with a regularized horseshoe prior (centered).

As model 8t, started from the last draws of model 8, with ``\tau = 0.01``, ``\lambda_d = \max(|\beta_d| / \tau, 0.5)`` and `caux` 1, and run with 2 chains.
"

# ╔═╡ 2c90fd96-8b98-5715-8bbf-9e006f02b7c6
md"""###### The Stan program of the CmdStan notebook (`stan_gpbf8rhs`):
```stan
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
  array[N] int day_of_week;  // 
  array[N] int day_of_year;  // 
  array[20] int memorial_days;
  array[40] int labor_days;
  array[40] int thanksgiving_days;
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
  int<lower=1> J_f2;   // number of cos and sin functions for periodic
  real<lower=0> c_g3;  // factor c to determine the boundary value L
  int<lower=1> M_g3;   // number of basis functions for smooth function
  real scale_global;   // scale for the half-t prior for tau
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
  // Basis functions for f2
  real period_year = 365.25/xsd;
  matrix[N,2*J_f2] PHI_f2 = PHI_periodic(N, J_f2, 2*pi()/period_year, xn);
  // Basis functions for g3
  real L_g3= c_g3*max(xn);
  matrix[N,M_g3] PHI_g3 = PHI(N, M_g3, L_g3, xn);
  // Concatenated basis functions for f1 and f2
  matrix[N,M_f1+2*J_f2] PHI_f = append_col(PHI_f1, PHI_f2);
  // Horseshoe
  real nu_global = 100;	   // degrees of freedom for the half-t priors for tau
  real nu_local = 1;       // for the regularized horseshoe
  real slab_scale = 2;     // for the regularized horseshoe
  real slab_df = 100;      // for the regularized horseshoe
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients for f1
  vector[2*J_f2] beta_f2;       // the basis functions coefficients for f2
  vector[6] beta_f3;            // day of week effect
  vector[M_g3] beta_g3;         // the basis functions coefficients for g3
  vector[366] beta_f4;          // day of year effect
  vector[3] beta_f5;            // floating special days effects
  real<lower=0> lengthscale_f1; //
  real<lower=0> lengthscale_f2; //
  real<lower=0> lengthscale_g3; //
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma_f2;       // scale of f2
  real<lower=0> sigma_g3;       // scale of g3
  real<lower=0> sigma_f4;       // scale of day of year effect
  real<lower=0> sigma;          // residual scale
  // horseshoe
  real <lower=0> tau_f4;           // global shrinkage parameter
  vector <lower=0>[366] lambda_f4; // local shrinkage parameter
  real<lower=0> caux_f4;           // auxiliary parameter
}
model {
  // spectral densities for f1, f2, and g3
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
  // day of week and day of year effects
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] eg3 = exp(PHI_g3 * (diagSPD_g3 .* beta_g3));
  vector[N] intercept = eg3.*f_day_of_week[day_of_week] + beta_f4[day_of_year];
  // these floating days overrule day_of_week and day_of_year
  intercept[memorial_days] = rep_vector(beta_f5[1], size(memorial_days));
  intercept[labor_days] = rep_vector(beta_f5[2], size(labor_days));
  intercept[thanksgiving_days] = rep_vector(beta_f5[3], size(thanksgiving_days));
  intercept += 0.0;
  // horseshoe
  real c_f4 = slab_scale * sqrt(caux_f4); // slab scale
  // priors
  beta_f1 ~ normal(0, 1);
  beta_f2 ~ normal(0, 1);
  beta_f3 ~ normal(0, 1);
  beta_g3 ~ normal(0, 1);
  // horseshoe
  beta_f4 ~ normal(0, sqrt( c_f4^2 * square(lambda_f4) ./ (c_f4^2 + tau_f4^2*square(lambda_f4)))*tau_f4);
  lambda_f4 ~ student_t(nu_local, 0, 1);
  tau_f4 ~ student_t(nu_global, 0, scale_global*2);
  caux_f4 ~ inv_gamma(0.5*slab_df, 0.5*slab_df);
  //
  beta_f5 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  lengthscale_f2 ~ normal(0, .1);
  lengthscale_g3 ~ lognormal(log(7000/xsd), 1);
  sigma_f1 ~ normal(0, 1);
  sigma_f2 ~ normal(0, 1);
  sigma_g3 ~ normal(0, 0.1);
  sigma_f4 ~ normal(0, 0.1);
  sigma ~ normal(0, 0.5);
  // model
  yn ~ normal_id_glm(PHI_f,
		     intercept,
		     append_row(diagSPD_f1 .* beta_f1, diagSPD_f2 .* beta_f2),
		     sigma);
}
generated quantities {
  vector[N] f1;
  vector[N] f2;
  vector[N] f3;
  vector[N] f;
  vector[7] f_day_of_week;
  vector[N] log_lik;
  {
    // spectral densities for f1, f2, and g3
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
    vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
    // day of week and day of year effects
    vector[7] f_day_of_week_n = append_row(0, beta_f3);
    vector[N] eg3 = exp(PHI_g3 * (diagSPD_g3 .* beta_g3));
    vector[N] intercept = eg3.*f_day_of_week_n[day_of_week] + beta_f4[day_of_year];
    // these floating days overrule day_of_week and day_of_year
    intercept[memorial_days] = rep_vector(beta_f5[1], size(memorial_days));
    intercept[labor_days] = rep_vector(beta_f5[2], size(labor_days));
    intercept[thanksgiving_days] = rep_vector(beta_f5[3], size(thanksgiving_days));
    // functions scaled back to original scale
    f3 = eg3.*f_day_of_week_n[day_of_week]*ysd;
    f_day_of_week = f_day_of_week_n*ysd;
    f1 = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd;
    f2 = (PHI_f2 * (diagSPD_f2 .* beta_f2))*ysd;
    f = f1 + f2 + intercept*ysd + ymean;
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
```"""

# ╔═╡ 688dbc60-bc4f-5297-8518-16464b2b82be
begin
	m_8r = GPBirths(data_8rhs; J_f2 = 20, dow = true, M_g3 = 5, doy = true, floats = true, f4 = :rhs,
		hs = (scale_global = data_8rhs.scale_global, nu_global = 100.0, nu_local = 1.0, slab_scale = 2.0, slab_df = 100.0))
	t_8r = transformation(m_8r)
end;

# ╔═╡ 0166ac12-e813-5562-b276-1a5f49506f2b
gradient_check(m_8r)

# ╔═╡ 461368e6-a8ff-5e31-9d57-515947978651
begin
	inits_8r = [(; θ..., tau_f4 = 0.01,
		lambda_f4 = max.(abs.(θ.beta_f4) ./ 0.01, 0.5), caux_f4 = 1.0) for θ in last_draws(fit_8)[1:2]]
	fit_8r = short_mcmc(m_8r, t_8r, inits_8r)
	post_8r = posterior_df(fit_8r)
	(hyper = hyper(fit_8r), runs = runs(fit_8r))
end

# ╔═╡ 67c14cee-c758-572d-a75a-fe51cbd0bcea
md"
### Comparing the models with PSIS-LOO.

All from the short MCMC runs (400 draws; 200 for the Student-t and horseshoe priors).
"

# ╔═╡ adf376e4-ba8e-513b-9486-6130fac95b41
loo_compare(["6" => elpd(m_6, fit_6)[2], "7" => elpd(m_7, fit_7)[2], "8" => elpd(m_8, fit_8)[2],
	"8 Student t" => elpd(m_8t, fit_8t)[2], "8 RHS" => elpd(m_8r, fit_8r)[2]])

# ╔═╡ 26c2bbbf-8cb5-590a-94fe-91a86aa1645d
md"
The special days (model 5 against model 4 in notebook 27.02: about 1200 points of elpd), the floating holidays (7 against 6) and the time-varying day-of-week effects (8 against 7) all improve the predictions a lot. The heavy-tailed priors are better than the normal prior for the day-of-year effects (about 110 points). Between the Student-t prior and the regularized horseshoe the difference is small (about 8 points, se about 5, here in favour of the horseshoe; the CmdStan notebook has the Student-t prior 12.5 points ahead, se 3.9), and the short horseshoe chains have not converged (``\hat{R}`` up to about 1.6, divergent transitions and many iterations at the maximum treedepth), so that difference is not reliable. The book continues with the Student-t prior (notebook 27.04).
"

# ╔═╡ 67e9d4a0-a8e5-5aa3-aed1-e49f12d1bc09
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl as there (Pathfinder, then short runs of 100 warmup and 100 sampling iterations in each of 4 chains, initialized from the Pathfinder draws), and both posteriors side by side. Set `BWP_STAN=true` (and have a CmdStan installation) to run it. Both sides are short runs that have not converged for all hyperparameters (in either), so large differences are expected. The largest ``|z|`` are for the local scales ``\lambda`` of the horseshoe (heavy-tailed, so a few extreme draws dominate a mean and sd of a few hundred draws: ``|z|`` up to 80 for model 8 RHS), for single high-frequency coefficients of the periodic basis functions that the data hardly determine (posterior sd about 1, ``|z|`` up to about 1.8), and for the hyperparameters of the horseshoe model 8 RHS, whose short chains have not converged in either (``|z|`` up to about 2.4 for ``\sigma_{f_1}``). The noise sd, the floating-day effects and the day-of-year scales agree well; see the hyperparameter rows below."

# ╔═╡ 4b7b2ddf-d3bb-54df-833a-93d6bbccd606
stan_gpbf5 = "
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
  array[N] int day_of_week;  // 
  array[N] int day_of_year;  // 
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
  int<lower=1> J_f2;   // number of cos and sin functions for periodic
  real<lower=0> c_g3;  // factor c to determine the boundary value L
  int<lower=1> M_g3;   // number of basis functions for smooth function
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  real xmax = max(x);
  vector[N] x1 = x/xmax;
  real scale_global = 0.1; // scale for the half-t prior for tau
  real nu_global = 1;	   // degrees of freedom for the half-t priors for tau
  real nu_local = 1;       // for the regularized horseshoe
  real slab_scale = 1;     // for the regularized horseshoe
  real slab_df = 100;      // for the regularized horseshoe
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
  // Basis functions for f2
  real period_year = 365.25/xsd;
  matrix[N,2*J_f2] PHI_f2 = PHI_periodic(N, J_f2, 2*pi()/period_year, xn);
  // Basis functions for g3
  real L_g3= c_g3*max(xn);
  matrix[N,M_g3] PHI_g3 = PHI(N, M_g3, L_g3, xn);
  // Concatenated basis functions for f1 and f2
  matrix[N,M_f1+2*J_f2] PHI_f = append_col(PHI_f1, PHI_f2);
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients for f1
  vector[2*J_f2] beta_f2;       // the basis functions coefficients for f2
  vector[6] beta_f3;            // day of week effect
  vector[M_g3] beta_g3;         // the basis functions coefficients for g3
  real<lower=0> lengthscale_f1; //
  real<lower=0> lengthscale_f2; //
  real<lower=0> lengthscale_g3; //
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma_f2;       // scale of f2
  real<lower=0> sigma_g3;       // scale of g3
  // regularized horseshoe
  real <lower=0> tau_f4;         // global shrinkage parameter
  vector <lower=0>[366] lambda_f4; // local shrinkage parameter
  real<lower=0> caux_f4;
  vector<multiplier=sqrt( (slab_scale * sqrt(caux_f4))^2 * square(lambda_f4) ./ ((slab_scale * sqrt(caux_f4))^2 + tau_f4^2*square(lambda_f4)))*tau_f4>[366] beta_f4;
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
  // day of week effect with increasing magnitude (Monday set to 0)
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] g3 = PHI_g3 * (diagSPD_g3 .* beta_g3);
  vector[N] intercept = 0.0 + exp(g3).*f_day_of_week[day_of_week];
  intercept += beta_f4[day_of_year];
  real c_f4 = slab_scale * sqrt(caux_f4); // slab scale
  // priors
  beta_f1 ~ normal(0, 1);
  beta_f2 ~ normal(0, 1);
  beta_f3 ~ normal(0, 1);
  beta_g3 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  lengthscale_f2 ~ normal(0, .1);
  lengthscale_g3 ~ lognormal(log(7000/xsd), 1);
  sigma_f1 ~ normal(0, 1);
  sigma_f2 ~ normal(0, 1);
  sigma_g3 ~ normal(0, 0.1);
  // regularized horseshoe
  beta_f4 ~ normal(0, sqrt( c_f4^2 * square(lambda_f4) ./ (c_f4^2 + tau_f4^2*square(lambda_f4)))*tau_f4);
  lambda_f4 ~ student_t(nu_local, 0, 1);
  tau_f4 ~ student_t(nu_global, 0, scale_global*2);
  caux_f4 ~ inv_gamma(0.5*slab_df, 0.5*slab_df);
  sigma ~ normal(0, 0.5);
  // model
  yn ~ normal_id_glm(PHI_f,
		     intercept,
		     append_row(diagSPD_f1 .* beta_f1, diagSPD_f2 .* beta_f2),
		     sigma);
}
generated quantities {
  vector[N] f1;
  vector[N] f2;
  vector[N] f3;
  vector[N] f;
  vector[7] f_day_of_week;
  vector[N] log_lik;
  {
    // spectral densities
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
    vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
    // day of week effect with increasing magnitude (Monday set to 0)
    vector[N] g3 = PHI_g3 * (diagSPD_g3 .* beta_g3);
    vector[7] f_day_of_week_n = append_row(0, beta_f3);
    // functions scaled back to original scale
    f1 = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd;
    f2 = (PHI_f2 * (diagSPD_f2 .* beta_f2))*ysd;
    f3 = exp(g3).*f_day_of_week_n[day_of_week]*ysd;
    f_day_of_week = f_day_of_week_n*ysd;
    f = f1 + f2 + f3 + beta_f4[day_of_year] + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
";

# ╔═╡ 97a55f7e-f3a6-5f4f-b482-c5770edf8dac
stan_gpbf6 = "
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
  array[N] int day_of_week;  // 
  array[N] int day_of_year;  // 
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
  int<lower=1> J_f2;   // number of cos and sin functions for periodic
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
  // Basis functions for f2
  real period_year = 365.25/xsd;
  matrix[N,2*J_f2] PHI_f2 = PHI_periodic(N, J_f2, 2*pi()/period_year, xn);
  // Concatenated basis functions for f1 and f2
  matrix[N,M_f1+2*J_f2] PHI_f = append_col(PHI_f1, PHI_f2);
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients for f1
  vector[2*J_f2] beta_f2;       // the basis functions coefficients for f2
  vector[6] beta_f3;            // day of week effect
  vector[366] beta_f4;          // day of year effect
  real<lower=0> lengthscale_f1; //
  real<lower=0> lengthscale_f2; //
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma_f2;       // scale of f2
  real<lower=0> sigma_f4;       // scale of day of year effect
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1 and f2
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  // day of week and day of year effects
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] intercept = 0.0 + f_day_of_week[day_of_week] + beta_f4[day_of_year];
  // priors
  beta_f1 ~ normal(0, 1);
  beta_f2 ~ normal(0, 1);
  beta_f3 ~ normal(0, 1);
  beta_f4 ~ normal(0, sigma_f4);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  lengthscale_f2 ~ normal(0, .1);
  sigma_f1 ~ normal(0, 1);
  sigma_f2 ~ normal(0, 1);
  sigma_f4 ~ normal(0, 0.1);
  sigma ~ normal(0, 0.5);
  // model
  yn ~ normal_id_glm(PHI_f,
		     intercept,
		     append_row(diagSPD_f1 .* beta_f1, diagSPD_f2 .* beta_f2),
		     sigma);
}
generated quantities {
  vector[N] f1;
  vector[N] f2;
  vector[N] f;
  vector[7] f_day_of_week;
  vector[N] log_lik;
  {
    // spectral densities for f1 and f2
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  // day of week and day of year effects
    vector[7] f_day_of_week_n = append_row(0, beta_f3);
    vector[N] intercept = 0.0 + f_day_of_week_n[day_of_week] + beta_f4[day_of_year];
    f_day_of_week = f_day_of_week_n*ysd;
    // functions scaled back to original scale
    f1 = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd;
    f2 = (PHI_f2 * (diagSPD_f2 .* beta_f2))*ysd;
    f = f1 + f2 + (intercept-0.0)*ysd + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
";

# ╔═╡ 285edde5-e775-5c90-b863-abc0edf1a4bd
stan_gpbf7 = "
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
  array[N] int day_of_week;  // 
  array[N] int day_of_year;  // 
  array[20] int memorial_days;
  array[40] int labor_days;
  array[40] int thanksgiving_days;
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
  int<lower=1> J_f2;   // number of cos and sin functions for periodic
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
  // Basis functions for f2
  real period_year = 365.25/xsd;
  matrix[N,2*J_f2] PHI_f2 = PHI_periodic(N, J_f2, 2*pi()/period_year, xn);
  // Concatenated basis functions for f1 and f2
  matrix[N,M_f1+2*J_f2] PHI_f = append_col(PHI_f1, PHI_f2);
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients for f1
  vector[2*J_f2] beta_f2;       // the basis functions coefficients for f2
  vector[6] beta_f3;            // day of week effect
  vector[366] beta_f4;          // day of year effect
  vector[3] beta_f5;            // floating special days effects
  real<lower=0> lengthscale_f1; //
  real<lower=0> lengthscale_f2; //
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma_f2;       // scale of f2
  real<lower=0> sigma_f4;       // scale of day of year effect
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1 and f2
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  // day of week and day of year effects
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] intercept = f_day_of_week[day_of_week] + beta_f4[day_of_year];
  // these floating days overrule day_of_week and day_of_year
  intercept[memorial_days] = rep_vector(beta_f5[1], size(memorial_days));
  intercept[labor_days] = rep_vector(beta_f5[2], size(labor_days));
  intercept[thanksgiving_days] = rep_vector(beta_f5[3], size(thanksgiving_days));
  intercept += 0.0;
  // priors
  beta_f1 ~ normal(0, 1);
  beta_f2 ~ normal(0, 1);
  beta_f3 ~ normal(0, 1);
  beta_f4 ~ normal(0, sigma_f4);
  beta_f5 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  lengthscale_f2 ~ normal(0, .1);
  sigma_f1 ~ normal(0, 1);
  sigma_f2 ~ normal(0, 1);
  sigma_f4 ~ normal(0, 0.1);
  sigma ~ normal(0, 0.5);
  // model
  yn ~ normal_id_glm(PHI_f,
		     intercept,
		     append_row(diagSPD_f1 .* beta_f1, diagSPD_f2 .* beta_f2),
		     sigma);
}
generated quantities {
  vector[N] f1;
  vector[N] f2;
  vector[N] f;
  vector[7] f_day_of_week;
  vector[N] log_lik;
  {
    // spectral densities for f1 and f2
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
    // day of week and day of year effects
    vector[7] f_day_of_week_n = append_row(0, beta_f3);
    vector[N] intercept = f_day_of_week_n[day_of_week] + beta_f4[day_of_year];
    // these floating days overrule day_of_week and day_of_year
    intercept[memorial_days] = rep_vector(beta_f5[1], size(memorial_days));
    intercept[labor_days] = rep_vector(beta_f5[2], size(labor_days));
    intercept[thanksgiving_days] = rep_vector(beta_f5[3], size(thanksgiving_days));
    intercept += 0.0;
    // functions scaled back to original scale
    f_day_of_week = f_day_of_week_n*ysd;
    f1 = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd;
    f2 = (PHI_f2 * (diagSPD_f2 .* beta_f2))*ysd;
    f = f1 + f2 + (intercept-0.0)*ysd + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
";

# ╔═╡ 6c718648-895a-5d7a-9263-840616488296
stan_gpbf8 = "
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
  array[N] int day_of_week;  // 
  array[N] int day_of_year;  // 
  array[20] int memorial_days;
  array[40] int labor_days;
  array[40] int thanksgiving_days;
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
  int<lower=1> J_f2;   // number of cos and sin functions for periodic
  real<lower=0> c_g3;  // factor c to determine the boundary value L
  int<lower=1> M_g3;   // number of basis functions for smooth function
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
  // Basis functions for f2
  real period_year = 365.25/xsd;
  matrix[N,2*J_f2] PHI_f2 = PHI_periodic(N, J_f2, 2*pi()/period_year, xn);
  // Basis functions for g3
  real L_g3= c_g3*max(xn);
  matrix[N,M_g3] PHI_g3 = PHI(N, M_g3, L_g3, xn);
  // Concatenated basis functions for f1 and f2
  matrix[N,M_f1+2*J_f2] PHI_f = append_col(PHI_f1, PHI_f2);
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients for f1
  vector[2*J_f2] beta_f2;       // the basis functions coefficients for f2
  vector[6] beta_f3;            // day of week effect
  vector[M_g3] beta_g3;         // the basis functions coefficients for g3
  vector[366] beta_f4;          // day of year effect
  vector[3] beta_f5;            // floating special days effects
  real<lower=0> lengthscale_f1; //
  real<lower=0> lengthscale_f2; //
  real<lower=0> lengthscale_g3; //
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma_f2;       // scale of f2
  real<lower=0> sigma_g3;       // scale of g3
  real<lower=0> sigma_f4;       // scale of day of year effect
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1, f2, and g3
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
  // day of week and day of year effects
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] eg3 = exp(PHI_g3 * (diagSPD_g3 .* beta_g3));
  vector[N] intercept = eg3.*f_day_of_week[day_of_week] + beta_f4[day_of_year];
  // these floating days overrule day_of_week and day_of_year
  intercept[memorial_days] = rep_vector(beta_f5[1], size(memorial_days));
  intercept[labor_days] = rep_vector(beta_f5[2], size(labor_days));
  intercept[thanksgiving_days] = rep_vector(beta_f5[3], size(thanksgiving_days));
  intercept += 0.0;
  // priors
  beta_f1 ~ normal(0, 1);
  beta_f2 ~ normal(0, 1);
  beta_f3 ~ normal(0, 1);
  beta_g3 ~ normal(0, 1);
  beta_f4 ~ normal(0, sigma_f4);
  beta_f5 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  lengthscale_f2 ~ normal(0, .1);
  lengthscale_g3 ~ lognormal(log(7000/xsd), 1);
  sigma_f1 ~ normal(0, 1);
  sigma_f2 ~ normal(0, 1);
  sigma_g3 ~ normal(0, 0.1);
  sigma_f4 ~ normal(0, 0.1);
  sigma ~ normal(0, 0.5);
  // model
  yn ~ normal_id_glm(PHI_f,
		     intercept,
		     append_row(diagSPD_f1 .* beta_f1, diagSPD_f2 .* beta_f2),
		     sigma);
}
generated quantities {
  vector[N] f1;
  vector[N] f2;
  vector[N] f3;
  vector[N] f;
  vector[7] f_day_of_week;
  vector[N] log_lik;
  {
    // spectral densities for f1, f2, and g3
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
    vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
    // day of week and day of year effects
    vector[7] f_day_of_week_n = append_row(0, beta_f3);
    vector[N] eg3 = exp(PHI_g3 * (diagSPD_g3 .* beta_g3));
    vector[N] intercept = eg3.*f_day_of_week_n[day_of_week] + beta_f4[day_of_year];
    // these floating days overrule day_of_week and day_of_year
    intercept[memorial_days] = rep_vector(beta_f5[1], size(memorial_days));
    intercept[labor_days] = rep_vector(beta_f5[2], size(labor_days));
    intercept[thanksgiving_days] = rep_vector(beta_f5[3], size(thanksgiving_days));
    // functions scaled back to original scale
    f3 = eg3.*f_day_of_week_n[day_of_week]*ysd;
    f_day_of_week = f_day_of_week_n*ysd;
    f1 = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd;
    f2 = (PHI_f2 * (diagSPD_f2 .* beta_f2))*ysd;
    f = f1 + f2 + intercept*ysd + ymean;
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
";

# ╔═╡ 159104f3-b751-5779-b8f2-61324bcef934
stan_gpbf8tnu = "
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
  array[N] int day_of_week;  // 
  array[N] int day_of_year;  // 
  array[20] int memorial_days;
  array[40] int labor_days;
  array[40] int thanksgiving_days;
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
  int<lower=1> J_f2;   // number of cos and sin functions for periodic
  real<lower=0> c_g3;  // factor c to determine the boundary value L
  int<lower=1> M_g3;   // number of basis functions for smooth function
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
  // Basis functions for f2
  real period_year = 365.25/xsd;
  matrix[N,2*J_f2] PHI_f2 = PHI_periodic(N, J_f2, 2*pi()/period_year, xn);
  // Basis functions for g3
  real L_g3= c_g3*max(xn);
  matrix[N,M_g3] PHI_g3 = PHI(N, M_g3, L_g3, xn);
  // Concatenated basis functions for f1 and f2
  matrix[N,M_f1+2*J_f2] PHI_f = append_col(PHI_f1, PHI_f2);
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients for f1
  vector[2*J_f2] beta_f2;       // the basis functions coefficients for f2
  vector[6] beta_f3;            // day of week effect
  vector[M_g3] beta_g3;         // the basis functions coefficients for g3
  vector[366] beta_f4;          // day of year effect
  vector[3] beta_f5;            // floating special days effects
  real<lower=0> lengthscale_f1; //
  real<lower=0> lengthscale_f2; //
  real<lower=0> lengthscale_g3; //
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma_f2;       // scale of f2
  real<lower=0> sigma_g3;       // scale of g3
  real<lower=0> sigma_f4;       // scale of day of year effect
  real<lower=0> nu_f4;
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1, f2, and g3
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
  // day of week and day of year effects
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] eg3 = exp(PHI_g3 * (diagSPD_g3 .* beta_g3));
  vector[N] intercept = eg3.*f_day_of_week[day_of_week] + beta_f4[day_of_year];
  // these floating days overrule day_of_week and day_of_year
  intercept[memorial_days] = rep_vector(beta_f5[1], size(memorial_days));
  intercept[labor_days] = rep_vector(beta_f5[2], size(labor_days));
  intercept[thanksgiving_days] = rep_vector(beta_f5[3], size(thanksgiving_days));
  intercept += 0.0;
  // priors
  beta_f1 ~ normal(0, 1);
  beta_f2 ~ normal(0, 1);
  beta_f3 ~ normal(0, 1);
  beta_g3 ~ normal(0, 1);
  beta_f4 ~ student_t(nu_f4, 0, sigma_f4);
  beta_f5 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  lengthscale_f2 ~ normal(0, .1);
  lengthscale_g3 ~ lognormal(log(7000/xsd), 1);
  sigma_f1 ~ normal(0, 1);
  sigma_f2 ~ normal(0, 1);
  sigma_g3 ~ normal(0, 0.1);
  sigma_f4 ~ normal(0, 0.1);
  nu_f4 ~ gamma(2, 0.1);
  sigma ~ normal(0, 0.5);
  // model
  yn ~ normal_id_glm(PHI_f,
		     intercept,
		     append_row(diagSPD_f1 .* beta_f1, diagSPD_f2 .* beta_f2),
		     sigma);
}
generated quantities {
  vector[N] f1;
  vector[N] f2;
  vector[N] f3;
  vector[N] f;
  vector[7] f_day_of_week;
  vector[N] log_lik;
  {
    // spectral densities for f1, f2, and g3
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
    vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
    // day of week and day of year effects
    vector[7] f_day_of_week_n = append_row(0, beta_f3);
    vector[N] eg3 = exp(PHI_g3 * (diagSPD_g3 .* beta_g3));
    vector[N] intercept = eg3.*f_day_of_week_n[day_of_week] + beta_f4[day_of_year];
    // these floating days overrule day_of_week and day_of_year
    intercept[memorial_days] = rep_vector(beta_f5[1], size(memorial_days));
    intercept[labor_days] = rep_vector(beta_f5[2], size(labor_days));
    intercept[thanksgiving_days] = rep_vector(beta_f5[3], size(thanksgiving_days));
    // functions scaled back to original scale
    f3 = eg3.*f_day_of_week_n[day_of_week]*ysd;
    f_day_of_week = f_day_of_week_n*ysd;
    f1 = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd;
    f2 = (PHI_f2 * (diagSPD_f2 .* beta_f2))*ysd;
    f = f1 + f2 + intercept*ysd + ymean;
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
";

# ╔═╡ 5db15c4c-0af2-526d-9de9-1e027bc23932
stan_gpbf8rhs = "
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
  array[N] int day_of_week;  // 
  array[N] int day_of_year;  // 
  array[20] int memorial_days;
  array[40] int labor_days;
  array[40] int thanksgiving_days;
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
  int<lower=1> J_f2;   // number of cos and sin functions for periodic
  real<lower=0> c_g3;  // factor c to determine the boundary value L
  int<lower=1> M_g3;   // number of basis functions for smooth function
  real scale_global;   // scale for the half-t prior for tau
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
  // Basis functions for f2
  real period_year = 365.25/xsd;
  matrix[N,2*J_f2] PHI_f2 = PHI_periodic(N, J_f2, 2*pi()/period_year, xn);
  // Basis functions for g3
  real L_g3= c_g3*max(xn);
  matrix[N,M_g3] PHI_g3 = PHI(N, M_g3, L_g3, xn);
  // Concatenated basis functions for f1 and f2
  matrix[N,M_f1+2*J_f2] PHI_f = append_col(PHI_f1, PHI_f2);
  // Horseshoe
  real nu_global = 100;	   // degrees of freedom for the half-t priors for tau
  real nu_local = 1;       // for the regularized horseshoe
  real slab_scale = 2;     // for the regularized horseshoe
  real slab_df = 100;      // for the regularized horseshoe
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients for f1
  vector[2*J_f2] beta_f2;       // the basis functions coefficients for f2
  vector[6] beta_f3;            // day of week effect
  vector[M_g3] beta_g3;         // the basis functions coefficients for g3
  vector[366] beta_f4;          // day of year effect
  vector[3] beta_f5;            // floating special days effects
  real<lower=0> lengthscale_f1; //
  real<lower=0> lengthscale_f2; //
  real<lower=0> lengthscale_g3; //
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma_f2;       // scale of f2
  real<lower=0> sigma_g3;       // scale of g3
  real<lower=0> sigma_f4;       // scale of day of year effect
  real<lower=0> sigma;          // residual scale
  // horseshoe
  real <lower=0> tau_f4;           // global shrinkage parameter
  vector <lower=0>[366] lambda_f4; // local shrinkage parameter
  real<lower=0> caux_f4;           // auxiliary parameter
}
model {
  // spectral densities for f1, f2, and g3
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
  // day of week and day of year effects
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] eg3 = exp(PHI_g3 * (diagSPD_g3 .* beta_g3));
  vector[N] intercept = eg3.*f_day_of_week[day_of_week] + beta_f4[day_of_year];
  // these floating days overrule day_of_week and day_of_year
  intercept[memorial_days] = rep_vector(beta_f5[1], size(memorial_days));
  intercept[labor_days] = rep_vector(beta_f5[2], size(labor_days));
  intercept[thanksgiving_days] = rep_vector(beta_f5[3], size(thanksgiving_days));
  intercept += 0.0;
  // horseshoe
  real c_f4 = slab_scale * sqrt(caux_f4); // slab scale
  // priors
  beta_f1 ~ normal(0, 1);
  beta_f2 ~ normal(0, 1);
  beta_f3 ~ normal(0, 1);
  beta_g3 ~ normal(0, 1);
  // horseshoe
  beta_f4 ~ normal(0, sqrt( c_f4^2 * square(lambda_f4) ./ (c_f4^2 + tau_f4^2*square(lambda_f4)))*tau_f4);
  lambda_f4 ~ student_t(nu_local, 0, 1);
  tau_f4 ~ student_t(nu_global, 0, scale_global*2);
  caux_f4 ~ inv_gamma(0.5*slab_df, 0.5*slab_df);
  //
  beta_f5 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  lengthscale_f2 ~ normal(0, .1);
  lengthscale_g3 ~ lognormal(log(7000/xsd), 1);
  sigma_f1 ~ normal(0, 1);
  sigma_f2 ~ normal(0, 1);
  sigma_g3 ~ normal(0, 0.1);
  sigma_f4 ~ normal(0, 0.1);
  sigma ~ normal(0, 0.5);
  // model
  yn ~ normal_id_glm(PHI_f,
		     intercept,
		     append_row(diagSPD_f1 .* beta_f1, diagSPD_f2 .* beta_f2),
		     sigma);
}
generated quantities {
  vector[N] f1;
  vector[N] f2;
  vector[N] f3;
  vector[N] f;
  vector[7] f_day_of_week;
  vector[N] log_lik;
  {
    // spectral densities for f1, f2, and g3
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
    vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
    // day of week and day of year effects
    vector[7] f_day_of_week_n = append_row(0, beta_f3);
    vector[N] eg3 = exp(PHI_g3 * (diagSPD_g3 .* beta_g3));
    vector[N] intercept = eg3.*f_day_of_week_n[day_of_week] + beta_f4[day_of_year];
    // these floating days overrule day_of_week and day_of_year
    intercept[memorial_days] = rep_vector(beta_f5[1], size(memorial_days));
    intercept[labor_days] = rep_vector(beta_f5[2], size(labor_days));
    intercept[thanksgiving_days] = rep_vector(beta_f5[3], size(thanksgiving_days));
    // functions scaled back to original scale
    f3 = eg3.*f_day_of_week_n[day_of_week]*ysd;
    f_day_of_week = f_day_of_week_n*ysd;
    f1 = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd;
    f2 = (PHI_f2 * (diagSPD_f2 .* beta_f2))*ysd;
    f = f1 + f2 + intercept*ysd + ymean;
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
";

# ╔═╡ 04f75603-ac5d-5f13-b8a4-00dae2bfba48
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 2cf4fd63-6142-51e6-8958-76a2318ffa39
if compare_stan
	using CmdStan
end

# ╔═╡ 4ab6739b-5188-5528-ab48-9186b73dfa01
if compare_stan
	# as in the CmdStan notebook: Pathfinder (the book's settings), then the short run from its draws.
	# The Pathfinder run uses the executable that compare_with_stan builds (same name and program).
	function compare_short(name, code, data, post)
		pth = stan(StanModel(name * "s", code), Pathfinder(; num_paths = 10, num_draws = 40, num_psis_draws = 400,
			history_size = 50, max_lbfgs_iters = 100, psis_resample = false); data, seed = 1, init = 0.1)
		compare_with_stan(name, code, data, post; method = Sample(; num_warmup = 100, num_samples = 100), seed = 1, init = pth)
	end
	res_5 = compare_short("gpbf5", stan_gpbf5, data_5, select(post_5, Not(r"^z_f4")))
	res_6 = compare_short("gpbf6", stan_gpbf6, data_6, post_6)
	res_7 = compare_short("gpbf7", stan_gpbf7, data_7, post_7)
	res_8 = compare_short("gpbf8", stan_gpbf8, data_8, post_8)
	res_8t = compare_short("gpbf8tnu", stan_gpbf8tnu, data_8, post_8t)
	res_8r = compare_short("gpbf8rhs", stan_gpbf8rhs, data_8rhs, post_8r)
	stan_comparison = vcat(res_5.comparison, res_6.comparison, res_7.comparison, res_8.comparison,
		res_8t.comparison, res_8r.comparison; cols = :union)
	combine(groupby(stan_comparison, :model), :z => (z -> maximum(abs, z)) => :max_abs_z,
		[:parameters, :z] => ((p, z) -> p[argmax(abs.(z))]) => :at,
		:z => (z -> mean(abs.(z) .< 0.1)) => :share_below_0_1)
end

# ╔═╡ 3fb4ba23-5ca9-5854-a6ef-ef77978b64f9
if compare_stan
	filter(r -> any(p -> startswith(r.parameters, p), ("sigma", "lengthscale", "nu", "tau", "caux", "beta_f3", "beta_f5")), stan_comparison)
end

# ╔═╡ 94130ec5-0dd2-57c4-ac47-937e716fe838
md"
###### Elapsed times in seconds: `dhmc_s` for the DynamicHMC chains (run one after another; the first run of a model includes Julia's compilation), `stan_s` for the CmdStan run (chains in parallel), `stan_chains_s` Stan's own time of the chains, summed (the number to compare with `dhmc_s`), and `stan_compile_s` for compiling the Stan program. All are the short runs (100 warmup and 100 sampling iterations, DynamicHMC 115 warmup iterations; DynamicHMC 2 chains for models 5, 8 Student t and 8 RHS, Stan 4 chains); Pathfinder and the Laplace approximation are not included.
"

# ╔═╡ 3d77cb03-d249-5505-ad8d-7f5b9db5ba0d
if compare_stan
	stan_timing = DataFrame([res_5.timing, res_6.timing, res_7.timing, res_8.timing, res_8t.timing, res_8r.timing])
end

# ╔═╡ Cell order:
# ╠═16c2fb78-4372-538e-a0cb-6dbc4faae273
# ╠═5b5a694d-8c10-5b4f-a1b7-4de1b7a42681
# ╠═a5e0ff6b-58d5-5911-8526-cb76949f8831
# ╟─06ea1fd0-6635-50dc-8806-bf30f20104a0
# ╟─3a32d6bc-471a-5c7c-ae5f-4bdfad56cf1f
# ╠═bf72f227-fa74-59b4-9a3f-5f462367e3cd
# ╟─f4d954f0-a7b0-5b12-8fa2-fa4967d64c96
# ╠═628467a7-6e6f-57db-b44b-dff7d9b8a834
# ╠═ae527759-ae82-5b30-b455-a7f441eae4b9
# ╠═05c339af-7ba3-5daf-ac78-870d322ed76e
# ╟─641357d9-8414-5611-b2ce-86544cecb342
# ╠═60ce83d1-f380-5bba-a93f-b35ce916d545
# ╠═c77ccb30-5932-5a80-9a7f-25abdead7295
# ╟─9b030a29-64e8-5150-9960-11320d026ed5
# ╠═dab520bd-f919-5982-9f48-1c4774cc6aaa
# ╠═25e86281-363c-5696-866b-62413452244d
# ╟─861f84c4-6461-5d15-8358-5f8240a5ea5e
# ╠═1e8ca32f-f97f-5a67-9ee9-68ec6d4a297b
# ╠═94da63d3-d775-5f11-8540-55118a70dcc0
# ╟─bfcac851-29d2-52a9-af74-decdd2058480
# ╟─b301cb0d-ac45-5b16-b66d-5214f219e1d1
# ╠═93aacbbe-ead7-55f6-bf80-9221d121624d
# ╟─06800d45-9063-55cb-bc1e-2bb515857756
# ╠═b3bb7c19-8b6c-5b9b-8ee2-a174beac75d2
# ╠═39e15895-80f9-5852-8297-4605362c3d35
# ╠═896020ce-303b-518d-b358-f2063e8210ce
# ╠═3fa87fe3-99d4-5a39-a40e-c572c7225914
# ╟─d205c181-95a7-5909-8ace-30e858f7525f
# ╟─530990d5-2e9b-5445-b864-0fb08064af3c
# ╟─2867bc45-8179-56c5-a167-627837ac9e01
# ╠═ac8cb8e4-88ab-5880-8360-eec50dbdf5f9
# ╠═a7e60fe3-c134-51d9-a21e-b8db40a2616c
# ╠═07746e4b-cb78-5575-947d-b436287c767c
# ╟─532a30d1-2fa8-5c4a-b760-d73afb7adca9
# ╟─0b9db8dc-a145-5e6d-9a8b-43d97d4c07b7
# ╠═c95378ab-7b4b-5c82-863c-eac37c79109b
# ╠═0008392a-6424-54b8-8e55-6ad5e7572a8a
# ╠═d40542f1-4421-5755-9da5-64a49ba22ebf
# ╟─4961a2af-5870-584e-b9cb-b374a0da6617
# ╟─26580f9d-67d7-5e08-84b5-a87d0b9b8572
# ╠═0f5edcd4-eaf7-5543-aa16-0c5af15a334f
# ╠═bb1e3e0a-6954-5e35-82e4-60371c279dc1
# ╟─48a4441e-909d-57ec-95fd-344ba2cf2e37
# ╟─0ac8310b-e1c3-5a2a-a80e-ddd6bcac7ad6
# ╠═f224bd19-66bd-54b6-95ed-40365d47eac8
# ╠═d2b96d38-c120-54b2-878d-f79627c902ef
# ╠═a7b380ef-b47e-57a2-9804-274edfce10d3
# ╟─81b2b5b5-cd78-5e6c-a8e1-9d74a072c870
# ╟─2c90fd96-8b98-5715-8bbf-9e006f02b7c6
# ╠═688dbc60-bc4f-5297-8518-16464b2b82be
# ╠═0166ac12-e813-5562-b276-1a5f49506f2b
# ╠═461368e6-a8ff-5e31-9d57-515947978651
# ╟─67c14cee-c758-572d-a75a-fe51cbd0bcea
# ╠═adf376e4-ba8e-513b-9486-6130fac95b41
# ╟─26c2bbbf-8cb5-590a-94fe-91a86aa1645d
# ╟─67e9d4a0-a8e5-5aa3-aed1-e49f12d1bc09
# ╠═4b7b2ddf-d3bb-54df-833a-93d6bbccd606
# ╠═97a55f7e-f3a6-5f4f-b482-c5770edf8dac
# ╠═285edde5-e775-5c90-b863-abc0edf1a4bd
# ╠═6c718648-895a-5d7a-9263-840616488296
# ╠═159104f3-b751-5779-b8f2-61324bcef934
# ╠═5db15c4c-0af2-526d-9de9-1e027bc23932
# ╠═04f75603-ac5d-5f13-b8a4-00dae2bfba48
# ╠═2cf4fd63-6142-51e6-8958-76a2318ffa39
# ╠═4ab6739b-5188-5528-ab48-9186b73dfa01
# ╠═3fb4ba23-5ca9-5854-a6ef-ef77978b64f9
# ╟─94130ec5-0dd2-57c4-ac47-937e716fe838
# ╠═3d77cb03-d249-5505-ad8d-7f5b9db5ba0d
