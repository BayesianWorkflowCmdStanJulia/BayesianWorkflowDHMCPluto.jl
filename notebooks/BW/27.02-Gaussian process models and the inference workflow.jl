### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ e6bd37e6-b34c-58d0-bc74-e737d5a37514
using Pkg

# ╔═╡ 2dbc45a4-8322-5ac2-aea7-e46a39b50cb1
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 0f9a492f-e634-5939-8378-2ef523a3ae33
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 6409e280-099a-567e-9921-d4beb60619cd
md" ## Chapter 27.3-27.4 - Model building, time-series decomposition for birthdays: Gaussian processes and the inference workflow."

# ╔═╡ 0cfab07e-ba03-5c4b-9600-89414f0738ad
md" ##### Set page layout for notebook."

# ╔═╡ d11c8f6a-27df-5d36-8138-678b7f59a267
notebook_layout()

# ╔═╡ ffbf0103-bcd2-5f38-92ff-5965e7dd50ef
md"""
Gaussian processes with Hilbert space basis function approximations model the slow trend and the yearly pattern. In the CmdStan notebook model 1 is fitted with optimization, the Laplace approximation, short MCMC runs, and Pathfinder, and Pathfinder initializes the short MCMC runs of models 2-4. Here the Stan programs (the book's `gpbf*.stan`) are translated to DynamicHMC.jl models; optimization and the Laplace approximation are done with Optim.jl, and draws from the Laplace approximation take the place of Pathfinder (see the workflow helpers below). The Stan programs themselves run in the comparison section at the end.
"""

# ╔═╡ a3d2e85b-b75f-59d5-b1bb-447ce0e16bb4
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

# ╔═╡ 9853ce95-9909-55e8-9249-a43829dafadc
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

# ╔═╡ cef635b6-fd9b-518a-b515-f55d4db9981a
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

# ╔═╡ 2178d5cc-ab17-517e-9aa2-0c8feee89d1d
md"""
#### The DynamicHMC translation of the Gaussian process models.

All Stan programs of this chapter (`gpbf1.stan` to `gpbf8rhs.stan`) share one structure: on the standardized scale, ``y_n \sim \text{normal}(\mu_n, \sigma)`` with
``\mu = \Phi_{f_1} (s_{f_1} \circ \beta_{f_1}) + \Phi_{f_2} (s_{f_2} \circ \beta_{f_2}) + \text{intercept}``, the basis functions ``\Phi`` of the Hilbert space approximations (`PHI`, `PHI_periodic`), the square roots of the spectral densities ``s`` (`diagSPD_EQ`, `diagSPD_periodic`), and an `intercept` vector built from the day-of-week effects (times ``\exp(g_3(t))`` in models 4, 5 and 8), the day-of-year effects and the floating special days. One Julia struct, `GPBirths`, covers all of them; its keyword arguments select the components of each program, and `transformation(m)` gives the parameters of that program, with Stan's names. The cell below each Stan program is the `GPBirths(...)` call for that program.

* The functions of `gpbasisfun_functions.stan` are written out in Julia. Stan's `log_modified_bessel_first_kind(j, a)` (in `diagSPD_periodic`) is computed as `log(besselix(j, a)) + a`; for large ``a`` (very short periodic length scales, visited during warmup) `besselix` fails, and its asymptotic expansion is used.
* The callable struct is the log density of the Stan program, written plainly (`gp_components`, `gp_prior`): it is used for the generated quantities (`gp_gq`, `loglik_terms` for PSIS-LOO) and to check the gradient. As in Stan's `~` statements, constant terms are dropped.
* With 7305 days, up to 815 parameters and posteriors that need long NUTS trajectories, automatic differentiation is too slow (ForwardDiff needs one pass over the data per 12 parameters, ReverseDiff's tape of the vectorized model was not faster). The gradient is written out by hand (`gp_logpost_grad`, used by `dhmc_sample(...; ad = :manual)`). When the model has no ``g_3`` (models 1-3, 6 and 7) the mean is linear in all coefficients, ``\mu = L\beta``, and the likelihood only needs ``L^TL``, ``L^Ty`` and ``y^Ty``: a gradient takes microseconds instead of a pass over the data. With ``g_3`` (models 4, 5 and 8) every gradient takes one pass over the data (about 0.3 ms here).
* Model 5 uses Stan's `multiplier` for ``\beta_{f_4}``: it is sampled as ``z_{f_4} \sim \text{normal}(0, 1)``, with ``\beta_{f_4} = \text{scale} \cdot z_{f_4}`` added to the draws.
"""

# ╔═╡ 87cf0952-0535-5f45-bf15-c6b2046ce631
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

# ╔═╡ 1555089c-2f74-5a40-bab3-95688ceccde5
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

# ╔═╡ dad66e97-d848-5d4d-8229-56d20c363b8a
md"""
###### The hand-written gradient. `gp_logpost_grad(m, θ)` returns the log density and its gradient with respect to the parameters (on their own scale): the derivative of the likelihood with respect to the mean (or, without ``g_3``, to ``\beta`` through ``L^TL``), then the chain rule through the products ``s \circ \beta``, the spectral densities (``\partial \log s_j / \partial \log \rho = \tfrac12 - \tfrac12 \rho^2 (\pi j / 2L)^2`` for `diagSPD_EQ`; the derivative of ``\log I_j(a)`` for the periodic one), ``\exp(g_3)``, and the priors (Student-t and regularized horseshoe included). `manual_logdensity_and_gradient` adds the chain rule and the log Jacobian of the `exp` of the positive parameters. It is checked against ForwardDiff of the plain log density below.
"""

# ╔═╡ d4ac833a-6c2f-5b21-b12c-e666c79c18d2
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

# ╔═╡ df8da556-621d-57e4-a107-4343e36eed65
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

# ╔═╡ afa5b64e-4b4d-537c-b519-de3f46f244d9
md"""
###### The workflow helpers. Optimization, the Laplace approximation, Pathfinder and the short MCMC runs of the CmdStan notebook are CmdStan methods; their DynamicHMC-side versions:

* `gp_mode(m, t)`: L-BFGS (Optim.jl) on the unconstrained scale, with the log Jacobian (CmdStan's `Optimize(jacobian = true)`), from uniform(-0.1, 0.1) starting values (`init = 0.1`).
* `gp_laplace(m, t)`: the normal approximation at that mode on the unconstrained scale (covariance from the Hessian, by central differences of the gradient), its draws transformed back, and the Pareto ``\hat{k}`` of the ratios ``p/q`` (CmdStan's `Laplace`).
* Pathfinder has no counterpart in this project. Its role in the CmdStan notebook, starting points for the short MCMC runs, is played by draws from `gp_laplace` (`gp_inits`); when the Hessian at the mode is not negative definite, all chains start at the mode.
* `short_mcmc(m, t, inits)`: one chain per starting point (`nothing`: DynamicHMC's random uniform(-2, 2) start, as Stan's default), 100 draws after a warmup of 20 + 25 + 50 + 20 iterations (DynamicHMC's stages need at least 20 iterations; Stan's 100 warmup iterations use 15 + 25 + 50 + 10).
* `runs(r)` counts divergent transitions and trees that reached the maximum depth (10, as in Stan).
"""

# ╔═╡ 0c442f0d-9229-5709-bd23-3e8377cae69a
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

# ╔═╡ 8cabeb82-43b8-55c5-bb81-04aa31266f15
md"
### Model 1: slow trend.

``f(t) = \text{intercept} + f_1(t)``, with ``f_1`` a Gaussian process with exponentiated quadratic covariance, approximated with ``m_1 = 20`` basis functions. Time and log(births) are standardized inside the program.
"

# ╔═╡ a05924e8-ef01-5043-beda-f5d9a84a7a99
md"""###### The Stan program of the CmdStan notebook (`stan_gpbf1`):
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
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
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
}
parameters {
  real intercept;               // 
  vector[M_f1] beta_f1;         // the basis functions coefficients
  real<lower=0> lengthscale_f1; // lengthscale of f1
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  // priors
  intercept ~ normal(0, 1);
  beta_f1 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  sigma_f1 ~ normal(0, .5);
  sigma ~ normal(0, .5);
  // model
  yn ~ normal_id_glm(PHI_f1, intercept, diagSPD_f1 .* beta_f1, sigma); 
}
generated quantities {
  vector[N] f;
  vector[N] log_lik;
  {
    // spectral densities for f1
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    // function scaled back to original scale
    f = (intercept + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
```"""

# ╔═╡ 31505cb8-ff23-5f4c-ae16-89cff1d891af
begin
	m_1 = GPBirths(data_1; intercept = true, sigma_f1_sd = 0.5)
	t_1 = transformation(m_1)
end;

# ╔═╡ aec79fae-e4f4-51b2-8862-f2506322c354
md" ###### The hand-written gradient against ForwardDiff of the plain log density, at a random point on the unconstrained scale (largest differences of the log density and of the gradient, relative to the largest gradient element):"

# ╔═╡ 32e974a5-89a9-5c26-b7cb-6dafb45c64f7
function gradient_check(m; rng = Xoshiro(1))
	ℓ = TransformedLogDensity(transformation(m), m)
	x = 0.3 .* randn(rng, LDP.dimension(ℓ))
	lp, G = LDP.logdensity_and_gradient(BayesianWorkflowDHMCPlutoSupport.ADgradient(:manual, ℓ), x)
	lp_fd, G_fd = LDP.logdensity_and_gradient(BayesianWorkflowDHMCPlutoSupport.ADgradient(:ForwardDiff, ℓ), x)
	(parameters = length(x), diff_logdensity = abs(lp - lp_fd), max_rel_diff_gradient = maximum(abs, G .- G_fd) / maximum(abs, G_fd))
end

# ╔═╡ e2df0222-0dbf-547b-b0ce-76c110dea163
gradient_check(m_1)

# ╔═╡ 84bf599d-a7a9-597f-aac9-dfa46c276e47
begin
	pars_1 = ["intercept", "sigma_f1", "lengthscale_f1", "sigma"]
	la_1 = gp_laplace(m_1, t_1; ndraws = 400, rng = Xoshiro(1))
	mode_1 = la_1.mode
	NamedTuple(Symbol(p) => round(getfield(mode_1, Symbol(p)); digits = 3) for p in pars_1)
end

# ╔═╡ 494083c8-45e6-5052-bb46-76fa3e44e6f9
md"
Book: intercept -0.06, ``\sigma_{f_1}`` 1.1, length scale 0.18 and ``\sigma`` 0.8. ``\sigma^2_{f_1} + \sigma^2 > 1`` for standardized data: the mode is not a perfect summary. The length scale is about ``0.18 \cdot`` sd(day) days:
"

# ╔═╡ ef092cca-7106-5345-9284-73c515c9af84
(lengthscale_days = round(mode_1.lengthscale_f1 * xsd),)

# ╔═╡ 6f484ea3-cf2d-5349-bb0f-adf14b320d42
data_and_fit(gp_gq(m_1, mode_1).f; title = "Optimization, model 1")

# ╔═╡ 7cdf2ea5-6326-53c8-b1a5-f192bc9fdff8
md"
Figure 27.8. The Laplace approximation at this mode (400 draws), and the Pareto ``\hat{k}`` of the ratios ``p/q``:
"

# ╔═╡ 35e4dffe-24dd-5084-afd4-edc098044eb6
(summary = DataFrame(name = pars_1, mean = [mean(la_1.post[:, p]) for p in pars_1], sd = [std(la_1.post[:, p]) for p in pars_1],
	q5 = [quantile(la_1.post[:, p], 0.05) for p in pars_1], q95 = [quantile(la_1.post[:, p], 0.95) for p in pars_1]),
 pareto_k = la_1.pareto_k)

# ╔═╡ 557150ca-497b-56bf-bc36-f61b8c51990f
md"
Book: ``\hat{k}`` 1.0. Above 0.7, importance sampling cannot correct the normal approximation.

#### Short MCMC runs.

With the default initial values (uniform(-2, 2) on the unconstrained scale), some chains may get stuck in a mode with a large length scale and a large residual sd, \"depending on the random seed and luck\". Four seeds:
"

# ╔═╡ b6844d25-fbdd-584d-a024-f300a804874f
short_1 = [let fit = short_mcmc(m_1, t_1, fill(nothing, 4); seed)
		s = gsummary(fit, pars_1)
		(seed = seed, max_rhat = round(maximum(s.rhat); digits = 2), sigma_f1 = round(s.mean[s.parameters .== "sigma_f1"][1]; digits = 2),
			sigma = round(s.mean[s.parameters .== "sigma"][1]; digits = 3), fit = fit)
	end for seed in 1:4];

# ╔═╡ 28e203c0-d56b-5651-955d-9e087443189e
DataFrame([(; r.seed, r.max_rhat, r.sigma_f1, r.sigma) for r in short_1])

# ╔═╡ 71f5815f-ed1a-5568-b5a5-16ff2ef2f791
let
	r = short_1[argmax([r.max_rhat for r in short_1])]
	d = posterior_df(r.fit)
	n = size(first(r.fit.chains).posterior_matrix, 2)
	f = Figure(; size = (1000, 500))
	for (i, p) in enumerate(pars_1)
		ax = Axis(f[(i - 1) ÷ 2 + 1, (i - 1) % 2 + 1]; title = p, xlabel = i > 2 ? "Draw" : "")
		for c in 1:4
			lines!(ax, d[(c - 1) * n + 1:c * n, p]; label = "chain $c")
		end
		i == 2 && axislegend(ax; position = :rt)
	end
	Label(f[0, 1:2], "Seed $(r.seed)"; font = :bold)
	f
end

# ╔═╡ 3642db66-cbe5-51ce-95a5-2b22e1a3b915
md"
Figure 27.9: trace plots for the seed with the largest ``\hat{R}``. If all four seeds mix well, the plot shows well-mixed chains.

#### Instead of Pathfinder: draws from the Laplace approximation.

The CmdStan notebook runs Pathfinder (10 paths, 400 draws; Pareto ``\hat{k}`` 1.1, book 0.94; book means 0.05, 0.92, 0.22 and 0.81) and starts the short MCMC runs at its draws. Here the chains start at four draws of the Laplace approximation above (``\hat{k}`` as shown there), with these hyperparameters:
"

# ╔═╡ c055cae0-1f0b-56f7-8df1-48568dd65271
inits_1 = la_1.draws[1:4];

# ╔═╡ 91ad8b81-a0ab-5877-9d3a-617ddd3420b1
DataFrame([NamedTuple(Symbol(p) => getfield(θ, Symbol(p)) for p in pars_1) for θ in inits_1])

# ╔═╡ 0a5e2b51-d475-5b10-9c6a-21919883b396
md" ###### Short MCMC runs (100 draws in each of 4 chains) from these starting points:"

# ╔═╡ c028d3e1-0aa7-5392-8928-934c6e39fe79
begin
	fit_1 = short_mcmc(m_1, t_1, inits_1)
	post_1 = posterior_df(fit_1)
	gm_1 = gp_means(m_1, fit_1)
	(summary = gsummary(fit_1, pars_1), runs = runs(fit_1),
		lengthscale_days = round(mean(post_1.lengthscale_f1) * xsd), sigma2_sum = round(mean(post_1.sigma_f1)^2 + mean(post_1.sigma)^2; digits = 2))
end

# ╔═╡ 05ec26d2-ba0c-5861-81a4-08ce0da9a267
md"
Book: ``\sigma_{f_1}`` 0.58, length scale 0.23 (about 485 days), ``\sigma`` 0.81, and ``\sigma_{f_1}^2 + \sigma^2 \approx 1``.
"

# ╔═╡ 9cefb7f5-6386-5eef-8f2f-514c4b784804
data_and_fit(gm_1.f; title = "Short MCMC, model 1")

# ╔═╡ 45437a3e-3fba-53d4-a436-a031d9573692
md"Figure 27.10."

# ╔═╡ 82a4a404-d460-5209-bc3f-79f9e65bb4fd
let
	pars = names(post_1)
	f = Figure(; size = (900, 420))
	for (i, (stat, name)) in enumerate([(mean, "mean"), (std, "sd")])
		ax = Axis(f[1, i]; title = name, xlabel = "MCMC", ylabel = "Laplace approximation")
		x, y = [stat(post_1[:, p]) for p in pars], [stat(la_1.post[:, p]) for p in pars]
		ablines!(ax, 0, 1; color = :grey)
		scatter!(ax, x, y; color = :black)
	end
	f
end

# ╔═╡ b27ba018-5b2d-55bd-85f5-b5603164d2ae
md"
Figure 27.11, with the Laplace approximation in place of Pathfinder: its means and sds of all parameters against those of MCMC. In the book Pathfinder underestimates some sds, but it is good enough for initialization; the normal approximation at the mode does the same here.

The intercept is strongly correlated with the first basis function; the book drops it from the later models (`gpbf1b.stan`, the same model without the intercept):
"

# ╔═╡ a3e6de0e-fc8a-59fe-9bef-c8a20b140bfc
md"""###### The Stan program of the CmdStan notebook (`stan_gpbf1b`):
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
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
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
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients
  real<lower=0> lengthscale_f1; // lengthscale of f1
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  // priors
  beta_f1 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  sigma_f1 ~ normal(0, 1);
  sigma ~ normal(0, .5);
  // model
  yn ~ normal_id_glm(PHI_f1, 0.0, diagSPD_f1 .* beta_f1, sigma); 
}
generated quantities {
  vector[N] f;
  vector[N] log_lik;
  {
    // spectral densities for f1
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    // function scaled back to original scale
    f = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
```"""

# ╔═╡ 67551957-62ea-5e8e-a6b0-bf6c23762db3
begin
	m_1b = GPBirths(data_1)
	t_1b = transformation(m_1b)
end;

# ╔═╡ ff87f502-d161-5717-ab87-34981e77ea88
begin
	t_mcmc_1 = @elapsed short_mcmc(m_1, t_1, inits_1)
	inits_1b = gp_inits(m_1b, t_1b)
	t_mcmc_1b = @elapsed fit_1b = short_mcmc(m_1b, t_1b, inits_1b)
	post_1b = posterior_df(fit_1b)
	(seconds_with_intercept = round(t_mcmc_1; digits = 1), seconds_without = round(t_mcmc_1b; digits = 1), hyper = hyper(fit_1b))
end

# ╔═╡ ca1f402d-3202-5fb2-a0de-befe56af6658
md"
### Model 2: slow trend and yearly seasonal pattern.

``f_2`` is a periodic Gaussian process with period 365.25 days (20 basis-function pairs):
"

# ╔═╡ 7e9e7721-7681-5450-8a10-77c032821ec0
md"""###### The Stan program of the CmdStan notebook (`stan_gpbf2`):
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
  // Concatenated basis functions
  matrix[N,M_f1+2*J_f2] PHI_f = append_col(PHI_f1, PHI_f2);
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients for f1
  vector[2*J_f2] beta_f2;       // the basis functions coefficients for f2
  real<lower=0> lengthscale_f1; //
  real<lower=0> lengthscale_f2; //
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma_f2;       // scale of f2
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1 and f2
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  // priors
  beta_f1 ~ normal(0, 1);
  beta_f2 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  lengthscale_f2 ~ normal(0, .1);
  sigma_f1 ~ normal(0, 1);
  sigma_f2 ~ normal(0, 1);
  sigma ~ normal(0, .5);
  // model
  yn ~ normal_id_glm(PHI_f,
		     0.0,
		     append_row(diagSPD_f1 .* beta_f1, diagSPD_f2 .* beta_f2),
		     sigma); 
}
generated quantities {
  vector[N] f1;
  vector[N] f2;
  vector[N] f;
  vector[N] log_lik;
  {
    // spectral densities for f1
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
    // functions scaled back to original scale
    f1 = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd;
    f2 = (PHI_f2 * (diagSPD_f2 .* beta_f2))*ysd;
    f = f1 + f2 + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
```"""

# ╔═╡ b6ea0a59-dd8c-5ed1-9314-34d92e6247f8
begin
	m_2 = GPBirths(data_2; J_f2 = 20)
	t_2 = transformation(m_2)
end;

# ╔═╡ 51043a7b-c900-51d0-835a-e1e6e8b7ac85
begin
	inits_2 = gp_inits(m_2, t_2)
	fit_2 = short_mcmc(m_2, t_2, inits_2)
	post_2 = posterior_df(fit_2)
	gm_2 = gp_means(m_2, fit_2)
	(hyper = hyper(fit_2), runs = runs(fit_2), periodic_lengthscale_days = round(mean(post_2.lengthscale_f2) * 365.25),
		variance_f1 = round(mean(post_2.sigma_f1)^2; digits = 2), variance_f2 = round(mean(post_2.sigma_f2)^2; digits = 2))
end

# ╔═╡ 0005adc4-b98d-5093-8f02-7eca7020cc04
md"
Book: periodic length scale about 91 days; the slow trend and the yearly component explain about 36% and 8% of the variance.
"

# ╔═╡ ef1a26eb-5f68-5db9-a495-3a22ee374921
data_and_fit(gm_2.f; title = "Short MCMC, model 2")

# ╔═╡ c7fed7c8-da98-59cf-b2ba-9da1d1a21dbf
md"Figure 27.12."

# ╔═╡ 63737a2d-7d6c-54dd-aa25-14f0a601649d
md"
### Model 3: day-of-week effects.

``\beta_{\text{day of week}}``, with Monday as the reference:
"

# ╔═╡ c757a34f-bb7f-5a7c-8ac0-d71a9291823c
md"""###### The Stan program of the CmdStan notebook (`stan_gpbf3`):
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
  array [N] int day_of_week;  // 
        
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
  // Concatenated basis functions
  matrix[N,M_f1+2*J_f2] PHI_f = append_col(PHI_f1, PHI_f2);
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients for f1
  vector[2*J_f2] beta_f2;       // the basis functions coefficients for f2
  vector[6] beta_f3;            // day of week effect
  real<lower=0> lengthscale_f1; //
  real<lower=0> lengthscale_f2; //
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma_f2;       // scale of f2
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1 and f2
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  // day of week effect with Monday effect set to 0
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] intercept = 0.0 + f_day_of_week[day_of_week];
  // priors
  beta_f1 ~ normal(0, 1);
  beta_f2 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  lengthscale_f2 ~ normal(0, .1);
  sigma_f1 ~ normal(0, 1);
  sigma_f2 ~ normal(0, 1);
  beta_f3 ~ normal(0, 1);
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
    // day of week effect with Monday effect set to 0
    vector[7] f_day_of_week_n = append_row(0, beta_f3);
    vector[N] intercept = 0.0 + f_day_of_week_n[day_of_week];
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

# ╔═╡ 5237301a-feb3-5673-907d-ed08d58e965e
begin
	m_3 = GPBirths(data_3; J_f2 = 20, dow = true)
	t_3 = transformation(m_3)
end;

# ╔═╡ 7b15da91-8ec6-5a29-a495-fab19572f829
begin
	inits_3 = gp_inits(m_3, t_3)
	fit_3 = short_mcmc(m_3, t_3, inits_3)
	post_3 = posterior_df(fit_3)
	gm_3 = gp_means(m_3, fit_3)
	(summary = filter(r -> startswith(r.parameters, "sigma") || startswith(r.parameters, "lengthscale") || startswith(r.parameters, "beta_f3"),
		dhmc_summary(fit_3)), runs = runs(fit_3), explained = round(1 - mean(post_3.sigma)^2; digits = 2))
end

# ╔═╡ a8f1f90e-1bb5-5447-b361-3c0d894b5aa0
md"
Book: ``\beta_{f_3}`` 0.35, 0.13, 0.04, 0.17, -1.1, -1.5 (Tuesday to Sunday, on the standardized scale), ``\sigma`` 0.33, and 89% of the variance explained.
"

# ╔═╡ d023e773-1249-5a52-8539-fe783dc77582
let
	ymean = mean(y_births)
	f = Figure(; size = (1000, 650))
	ax = Axis(f[1, 1:2]; xlabel = "Date", ylabel = "Relative number of births", title = "Long-term trend")
	scatter!(ax, births.t, births.relative; color = (:black, 0.3), markersize = 2)
	lines!(ax, births.t, exp.(gm_3.f1 .+ ymean); color = :steelblue, linewidth = 2)
	ax2 = Axis(f[2, 1]; xticks = (1:7, weekdays), ylabel = "Relative number of births", title = "Day of week")
	a = combine(groupby(births, :day_of_week), :relative => mean => :m)
	scatter!(ax2, a.day_of_week, a.m; color = :black)
	dw = gm_3.f_day_of_week
	scatterlines!(ax2, 1:7, 100 .* exp.(dw .- mean(dw)); color = :steelblue)
	ax3 = doy_axis(f[2, 2]; ylabel = "Relative number of births", title = "Day of year")
	b = combine(groupby(births, :day_of_year2), :relative => mean => :m)
	scatter!(ax3, b.day_of_year2, b.m; color = :black, markersize = 4)
	f2d = [mean(gm_3.f2[births.day_of_year2 .== d]) for d in 1:366]
	lines!(ax3, 1:366, 100 .* exp.(f2d); color = :steelblue, linewidth = 2)
	f
end

# ╔═╡ e0ad812a-a248-5ec6-9063-adfaaa4e0267
md"
Figure 27.13: the long-term trend ``\exp(f_1(t))``, the day-of-week effects ``\exp(\beta - \bar\beta)``, and the day-of-year averages of ``\exp(f_2(t))``, with the corresponding data averages. The smooth ``f_2`` does not capture the special days.

### Model 4: day-of-week effects varying over time.

``\exp(g_3(t)) \beta_{\text{day of week}}``, with ``g_3`` a slowly varying Gaussian process (5 basis functions):
"

# ╔═╡ c7b53397-f90d-534c-8161-3540cd273862
md"""###### The Stan program of the CmdStan notebook (`stan_gpbf4`):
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
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1, f2, and g3
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
  // day of week effect with increasing magnitude (Monday set to 0)
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] g3 = PHI_g3 * (diagSPD_g3 .* beta_g3);
  vector[N] intercept = 0.0 + exp(g3).*f_day_of_week[day_of_week];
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
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] log_lik;
  {
    // spectral densities
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
    vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
    // day of week effect with increasing magnitude (Monday set to 0)
    vector[N] g3 = PHI_g3 * (diagSPD_g3 .* beta_g3);
    // functions scaled back to original scale
    f1 = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd;
    f2 = (PHI_f2 * (diagSPD_f2 .* beta_f2))*ysd;
    f3 = exp(g3).*f_day_of_week[day_of_week]*ysd;
    f_day_of_week = append_row(0, beta_f3)*ysd;
    f = f1 + f2 + f3 + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
```"""

# ╔═╡ b21e7fc3-6150-593e-962f-1b93a40c4073
begin
	m_4 = GPBirths(data_4; J_f2 = 20, dow = true, M_g3 = 5)
	t_4 = transformation(m_4)
end;

# ╔═╡ 7d7b1e1b-6ea8-594c-9817-4461fdf806c4
md" ###### The gradient check for this model, which uses the pass over the data instead of ``L^TL``:"

# ╔═╡ 08bef56d-efb9-5927-804f-53f81014524c
gradient_check(m_4)

# ╔═╡ 6db16054-e572-5384-9c6e-e603047046d9
begin
	inits_4 = gp_inits(m_4, t_4)
	fit_4 = short_mcmc(m_4, t_4, inits_4)
	post_4 = posterior_df(fit_4)
	gm_4 = gp_means(m_4, fit_4)
	(hyper = hyper(fit_4), runs = runs(fit_4), explained = round(1 - mean(post_4.sigma)^2; digits = 2))
end

# ╔═╡ 399daf19-4791-5ff0-a62f-a4462752c863
let
	f = Figure(; size = (1000, 350))
	ax = Axis(f[1, 1]; xlabel = "Date", ylabel = "exp(g₃(t) - g₃(0))", title = "Changing importance of the day-of-week effects")
	r = gm_4.f3 ./ gm_4.f_day_of_week[births.day_of_week]
	ok = births.day_of_week .!= 1     # Monday has effect 0
	lines!(ax, births.t[ok], r[ok] ./ r[findfirst(ok)]; color = :steelblue)
	f
end

# ╔═╡ 25fe38bc-40f2-57df-9da9-53d9057a980e
md"
The book does not show this plot; the effect grows over time, and the explained variance increases to 90%.
"

# ╔═╡ ce053ad5-1e6b-5396-9ca9-e460bc77aa48
md"
### PSIS-LOO for models 1-4 (short runs, 400 draws).
"

# ╔═╡ a968151d-e8b5-5893-9698-5bb557458358
loo_compare(["1" => elpd(m_1, fit_1)[2], "2" => elpd(m_2, fit_2)[2], "3" => elpd(m_3, fit_3)[2], "4" => elpd(m_4, fit_4)[2]])

# ╔═╡ df50e6e0-ae1d-5c53-9ef7-9f4fdc250920
md"
Each model improves the predictions by hundreds to thousands of points of elpd. Notebook 27.03 continues with models 5-8.
"

# ╔═╡ 90498774-fd91-5214-8e4b-66ca41fce060
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl as there (Pathfinder, then short runs of 100 warmup and 100 sampling iterations in each of 4 chains, initialized from the Pathfinder draws), and both posteriors side by side. Set `BWP_STAN=true` (and have a CmdStan installation) to run it. Both sides are short runs (400 draws, the hyperparameters with bulk ESS of tens to a few hundred), so differences of the means of 0.1 to 0.5 posterior sds are expected from Monte Carlo error alone."

# ╔═╡ c80eeb72-eac9-58a3-b06d-7c5ef36c7fc7
stan_gpbf1 = "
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
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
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
}
parameters {
  real intercept;               // 
  vector[M_f1] beta_f1;         // the basis functions coefficients
  real<lower=0> lengthscale_f1; // lengthscale of f1
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  // priors
  intercept ~ normal(0, 1);
  beta_f1 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  sigma_f1 ~ normal(0, .5);
  sigma ~ normal(0, .5);
  // model
  yn ~ normal_id_glm(PHI_f1, intercept, diagSPD_f1 .* beta_f1, sigma); 
}
generated quantities {
  vector[N] f;
  vector[N] log_lik;
  {
    // spectral densities for f1
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    // function scaled back to original scale
    f = (intercept + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
";

# ╔═╡ f5d81f38-4bf6-5a4b-af42-6a2d0a5adde3
stan_gpbf1b = "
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
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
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
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients
  real<lower=0> lengthscale_f1; // lengthscale of f1
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  // priors
  beta_f1 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  sigma_f1 ~ normal(0, 1);
  sigma ~ normal(0, .5);
  // model
  yn ~ normal_id_glm(PHI_f1, 0.0, diagSPD_f1 .* beta_f1, sigma); 
}
generated quantities {
  vector[N] f;
  vector[N] log_lik;
  {
    // spectral densities for f1
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    // function scaled back to original scale
    f = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
";

# ╔═╡ 88dff843-ee4b-5dcf-9a04-678f5a108b93
stan_gpbf2 = "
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
  // Concatenated basis functions
  matrix[N,M_f1+2*J_f2] PHI_f = append_col(PHI_f1, PHI_f2);
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients for f1
  vector[2*J_f2] beta_f2;       // the basis functions coefficients for f2
  real<lower=0> lengthscale_f1; //
  real<lower=0> lengthscale_f2; //
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma_f2;       // scale of f2
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1 and f2
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  // priors
  beta_f1 ~ normal(0, 1);
  beta_f2 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  lengthscale_f2 ~ normal(0, .1);
  sigma_f1 ~ normal(0, 1);
  sigma_f2 ~ normal(0, 1);
  sigma ~ normal(0, .5);
  // model
  yn ~ normal_id_glm(PHI_f,
		     0.0,
		     append_row(diagSPD_f1 .* beta_f1, diagSPD_f2 .* beta_f2),
		     sigma); 
}
generated quantities {
  vector[N] f1;
  vector[N] f2;
  vector[N] f;
  vector[N] log_lik;
  {
    // spectral densities for f1
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
    // functions scaled back to original scale
    f1 = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd;
    f2 = (PHI_f2 * (diagSPD_f2 .* beta_f2))*ysd;
    f = f1 + f2 + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
";

# ╔═╡ b8fd2acd-05bb-5648-bcc4-11dcd009d94f
stan_gpbf3 = "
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
  array [N] int day_of_week;  // 
        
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
  // Concatenated basis functions
  matrix[N,M_f1+2*J_f2] PHI_f = append_col(PHI_f1, PHI_f2);
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients for f1
  vector[2*J_f2] beta_f2;       // the basis functions coefficients for f2
  vector[6] beta_f3;            // day of week effect
  real<lower=0> lengthscale_f1; //
  real<lower=0> lengthscale_f2; //
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma_f2;       // scale of f2
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1 and f2
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  // day of week effect with Monday effect set to 0
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] intercept = 0.0 + f_day_of_week[day_of_week];
  // priors
  beta_f1 ~ normal(0, 1);
  beta_f2 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  lengthscale_f2 ~ normal(0, .1);
  sigma_f1 ~ normal(0, 1);
  sigma_f2 ~ normal(0, 1);
  beta_f3 ~ normal(0, 1);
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
    // day of week effect with Monday effect set to 0
    vector[7] f_day_of_week_n = append_row(0, beta_f3);
    vector[N] intercept = 0.0 + f_day_of_week_n[day_of_week];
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

# ╔═╡ 984a6ac6-e97b-59b5-945d-074fda80c37e
stan_gpbf4 = "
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
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1, f2, and g3
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
  // day of week effect with increasing magnitude (Monday set to 0)
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] g3 = PHI_g3 * (diagSPD_g3 .* beta_g3);
  vector[N] intercept = 0.0 + exp(g3).*f_day_of_week[day_of_week];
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
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] log_lik;
  {
    // spectral densities
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
    vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
    // day of week effect with increasing magnitude (Monday set to 0)
    vector[N] g3 = PHI_g3 * (diagSPD_g3 .* beta_g3);
    // functions scaled back to original scale
    f1 = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd;
    f2 = (PHI_f2 * (diagSPD_f2 .* beta_f2))*ysd;
    f3 = exp(g3).*f_day_of_week[day_of_week]*ysd;
    f_day_of_week = append_row(0, beta_f3)*ysd;
    f = f1 + f2 + f3 + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
";

# ╔═╡ e0cd551b-6adc-55c4-81d4-1f5e1b110be4
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ ef399439-5467-5037-ac22-f1df5d8c80ec
if compare_stan
	using CmdStan
end

# ╔═╡ f61e0efb-6e95-560d-a87a-ff19b4065aa1
if compare_stan
	# as in the CmdStan notebook: Pathfinder (the book's settings), then the short run from its draws.
	# The Pathfinder run uses the executable that compare_with_stan builds (same name and program).
	function compare_short(name, code, data, post)
		pth = stan(StanModel(name * "s", code), Pathfinder(; num_paths = 10, num_draws = 40, num_psis_draws = 400,
			history_size = 50, max_lbfgs_iters = 100, psis_resample = false); data, seed = 1, init = 0.1)
		compare_with_stan(name, code, data, post; method = Sample(; num_warmup = 100, num_samples = 100), seed = 1, init = pth)
	end
	res_1 = compare_short("gpbf1", stan_gpbf1, data_1, post_1)
	res_1b = compare_short("gpbf1b", stan_gpbf1b, data_1, post_1b)
	res_2 = compare_short("gpbf2", stan_gpbf2, data_2, post_2)
	res_3 = compare_short("gpbf3", stan_gpbf3, data_3, post_3)
	res_4 = compare_short("gpbf4", stan_gpbf4, data_4, post_4)
	stan_comparison = vcat(res_1.comparison, res_1b.comparison, res_2.comparison, res_3.comparison, res_4.comparison; cols = :union)
	combine(groupby(stan_comparison, :model), :z => (z -> maximum(abs, z)) => :max_abs_z,
		[:parameters, :z] => ((p, z) -> p[argmax(abs.(z))]) => :at)
end

# ╔═╡ 953f67f7-e78e-5311-b5d3-9a97af377e7b
if compare_stan
	filter(r -> any(p -> startswith(r.parameters, p), ("sigma", "lengthscale", "intercept", "beta_f3")), stan_comparison)
end

# ╔═╡ 870bf067-c497-5c91-826a-3f45d903f745
md"
###### Elapsed times in seconds: `dhmc_s` for the DynamicHMC chains (run one after another; the first run of a model includes Julia's compilation), `stan_s` for the CmdStan run (chains in parallel), `stan_chains_s` Stan's own time of the chains, summed (the number to compare with `dhmc_s`), and `stan_compile_s` for compiling the Stan program. All are the short runs (100 warmup and 100 sampling iterations, DynamicHMC 115 warmup iterations); Pathfinder and the Laplace approximation are not included.
"

# ╔═╡ 9dbde072-e43f-5a9f-8ef1-fa892f098dc2
if compare_stan
	stan_timing = DataFrame([res_1.timing, res_1b.timing, res_2.timing, res_3.timing, res_4.timing])
end

# ╔═╡ Cell order:
# ╠═e6bd37e6-b34c-58d0-bc74-e737d5a37514
# ╠═2dbc45a4-8322-5ac2-aea7-e46a39b50cb1
# ╠═0f9a492f-e634-5939-8378-2ef523a3ae33
# ╟─6409e280-099a-567e-9921-d4beb60619cd
# ╟─0cfab07e-ba03-5c4b-9600-89414f0738ad
# ╠═d11c8f6a-27df-5d36-8138-678b7f59a267
# ╟─ffbf0103-bcd2-5f38-92ff-5965e7dd50ef
# ╠═a3d2e85b-b75f-59d5-b1bb-447ce0e16bb4
# ╠═9853ce95-9909-55e8-9249-a43829dafadc
# ╠═cef635b6-fd9b-518a-b515-f55d4db9981a
# ╟─2178d5cc-ab17-517e-9aa2-0c8feee89d1d
# ╠═87cf0952-0535-5f45-bf15-c6b2046ce631
# ╠═1555089c-2f74-5a40-bab3-95688ceccde5
# ╟─dad66e97-d848-5d4d-8229-56d20c363b8a
# ╠═d4ac833a-6c2f-5b21-b12c-e666c79c18d2
# ╠═df8da556-621d-57e4-a107-4343e36eed65
# ╟─afa5b64e-4b4d-537c-b519-de3f46f244d9
# ╠═0c442f0d-9229-5709-bd23-3e8377cae69a
# ╟─8cabeb82-43b8-55c5-bb81-04aa31266f15
# ╟─a05924e8-ef01-5043-beda-f5d9a84a7a99
# ╠═31505cb8-ff23-5f4c-ae16-89cff1d891af
# ╟─aec79fae-e4f4-51b2-8862-f2506322c354
# ╠═32e974a5-89a9-5c26-b7cb-6dafb45c64f7
# ╠═e2df0222-0dbf-547b-b0ce-76c110dea163
# ╠═84bf599d-a7a9-597f-aac9-dfa46c276e47
# ╟─494083c8-45e6-5052-bb46-76fa3e44e6f9
# ╠═ef092cca-7106-5345-9284-73c515c9af84
# ╠═6f484ea3-cf2d-5349-bb0f-adf14b320d42
# ╟─7cdf2ea5-6326-53c8-b1a5-f192bc9fdff8
# ╠═35e4dffe-24dd-5084-afd4-edc098044eb6
# ╟─557150ca-497b-56bf-bc36-f61b8c51990f
# ╠═b6844d25-fbdd-584d-a024-f300a804874f
# ╠═28e203c0-d56b-5651-955d-9e087443189e
# ╠═71f5815f-ed1a-5568-b5a5-16ff2ef2f791
# ╟─3642db66-cbe5-51ce-95a5-2b22e1a3b915
# ╠═c055cae0-1f0b-56f7-8df1-48568dd65271
# ╠═91ad8b81-a0ab-5877-9d3a-617ddd3420b1
# ╟─0a5e2b51-d475-5b10-9c6a-21919883b396
# ╠═c028d3e1-0aa7-5392-8928-934c6e39fe79
# ╟─05ec26d2-ba0c-5861-81a4-08ce0da9a267
# ╠═9cefb7f5-6386-5eef-8f2f-514c4b784804
# ╟─45437a3e-3fba-53d4-a436-a031d9573692
# ╠═82a4a404-d460-5209-bc3f-79f9e65bb4fd
# ╟─b27ba018-5b2d-55bd-85f5-b5603164d2ae
# ╟─a3e6de0e-fc8a-59fe-9bef-c8a20b140bfc
# ╠═67551957-62ea-5e8e-a6b0-bf6c23762db3
# ╠═ff87f502-d161-5717-ab87-34981e77ea88
# ╟─ca1f402d-3202-5fb2-a0de-befe56af6658
# ╟─7e9e7721-7681-5450-8a10-77c032821ec0
# ╠═b6ea0a59-dd8c-5ed1-9314-34d92e6247f8
# ╠═51043a7b-c900-51d0-835a-e1e6e8b7ac85
# ╟─0005adc4-b98d-5093-8f02-7eca7020cc04
# ╠═ef1a26eb-5f68-5db9-a495-3a22ee374921
# ╟─c7fed7c8-da98-59cf-b2ba-9da1d1a21dbf
# ╟─63737a2d-7d6c-54dd-aa25-14f0a601649d
# ╟─c757a34f-bb7f-5a7c-8ac0-d71a9291823c
# ╠═5237301a-feb3-5673-907d-ed08d58e965e
# ╠═7b15da91-8ec6-5a29-a495-fab19572f829
# ╟─a8f1f90e-1bb5-5447-b361-3c0d894b5aa0
# ╠═d023e773-1249-5a52-8539-fe783dc77582
# ╟─e0ad812a-a248-5ec6-9063-adfaaa4e0267
# ╟─c7b53397-f90d-534c-8161-3540cd273862
# ╠═b21e7fc3-6150-593e-962f-1b93a40c4073
# ╟─7d7b1e1b-6ea8-594c-9817-4461fdf806c4
# ╠═08bef56d-efb9-5927-804f-53f81014524c
# ╠═6db16054-e572-5384-9c6e-e603047046d9
# ╠═399daf19-4791-5ff0-a62f-a4462752c863
# ╟─25fe38bc-40f2-57df-9da9-53d9057a980e
# ╟─ce053ad5-1e6b-5396-9ca9-e460bc77aa48
# ╠═a968151d-e8b5-5893-9698-5bb557458358
# ╟─df50e6e0-ae1d-5c53-9ef7-9f4fdc250920
# ╟─90498774-fd91-5214-8e4b-66ca41fce060
# ╠═c80eeb72-eac9-58a3-b06d-7c5ef36c7fc7
# ╠═f5d81f38-4bf6-5a4b-af42-6a2d0a5adde3
# ╠═88dff843-ee4b-5dcf-9a04-678f5a108b93
# ╠═b8fd2acd-05bb-5648-bcc4-11dcd009d94f
# ╠═984a6ac6-e97b-59b5-945d-074fda80c37e
# ╠═e0cd551b-6adc-55c4-81d4-1f5e1b110be4
# ╠═ef399439-5467-5037-ac22-f1df5d8c80ec
# ╠═f61e0efb-6e95-560d-a87a-ff19b4065aa1
# ╠═953f67f7-e78e-5311-b5d3-9a97af377e7b
# ╟─870bf067-c497-5c91-826a-3f45d903f745
# ╠═9dbde072-e43f-5a9f-8ef1-fa892f098dc2
