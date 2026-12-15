### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ d31e16d1-5a30-4c37-8d2c-beee38f8e440
using Pkg

# ╔═╡ bce8a43c-ac24-4dd8-afae-bc7a785f1325
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 62ed6cb1-8bbf-4864-b2ea-f52a4e7bd95f
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ a07a3b25-dfe9-4d94-9684-8388e0c4e1cc
md" ## Chapter 26.4 - Model building with latent variables: varying intercepts by track in the transition probabilities."

# ╔═╡ 8cb7f3cc-bdb7-4722-a687-b324aec10458
md" ##### Set page layout for notebook."

# ╔═╡ 6b7e9484-3be1-4ed9-b297-645e12d45660
notebook_layout()

# ╔═╡ 62d692a5-7b6d-4a6d-ab26-3cef682f059b
md"""
The covariate HMM for the white shark movements of notebook 26.03 gets varying intercepts by track in the transition probabilities, with a non-centered parameterization. The Stan programs are translated to DynamicHMC.jl models; the Stan programs themselves run in the comparison section at the end.
"""

# ╔═╡ 5088dcb4-d3fe-4b7f-acd9-49a417b4ed1b
begin
	# positions every 5 minutes; tracks are split at gaps of more than 30 minutes
	sharks = CSV.read(bw_datadir("sharks", "whiteshark_tracks.csv"), DataFrame;
		stripwhitespace = false, types = Dict(:dateTime => String))
	# great-circle distance (km) and initial bearing between two positions, as `moveHMM::prepData(type = "LL")`
	function gcdist(lon1, lat1, lon2, lat2)
		φ1, φ2, Δφ, Δλ = deg2rad(lat1), deg2rad(lat2), deg2rad(lat2 - lat1), deg2rad(lon2 - lon1)
		2 * 6371.0 * asin(sqrt(sin(Δφ / 2)^2 + cos(φ1) * cos(φ2) * sin(Δλ / 2)^2))
	end
	function bearing(lon1, lat1, lon2, lat2)
		φ1, φ2, Δλ = deg2rad(lat1), deg2rad(lat2), deg2rad(lon2 - lon1)
		atan(sin(Δλ) * cos(φ2), cos(φ1) * sin(φ2) - sin(φ1) * cos(φ2) * cos(Δλ))
	end
	wrap_angle(a) = mod(a + π, 2π) - π
	# step t goes from position t to t + 1, the turning angle at t uses positions t - 1, t and t + 1
	let d = sharks, n = nrow(d)
		same(t, u) = d.SharksexTrackNo[t] == d.SharksexTrackNo[u] && !ismissing(d.Lat[t]) && !ismissing(d.Lat[u])
		d.step = Vector{Union{Missing, Float64}}(missing, n)
		d.angle = Vector{Union{Missing, Float64}}(missing, n)
		for t in 1:(n - 1)
			same(t, t + 1) || continue
			d.step[t] = gcdist(d.Long[t], d.Lat[t], d.Long[t + 1], d.Lat[t + 1])
			if t > 1 && same(t - 1, t) && d.step[t] > 0 && gcdist(d.Long[t - 1], d.Lat[t - 1], d.Long[t], d.Lat[t]) > 0
				d.angle[t] = wrap_angle(bearing(d.Long[t], d.Lat[t], d.Long[t + 1], d.Lat[t + 1]) -
					bearing(d.Long[t - 1], d.Lat[t - 1], d.Long[t], d.Lat[t]))
			end
		end
	end
	# as in the book: drop two short tracks, code missing values and 4 steps over 1.5 km as -100
	ws = filter(r -> !(r.SharksexTrackNo in ("WSF9 T4", "WSF9 T3 B ")), sharks)
	steplength = [ismissing(x) || x > 1.5 ? -100.0 : x for x in ws.step]
	turnangle = [ismissing(x) ? -100.0 : x for x in ws.angle]
	track_names = sort(unique(ws.SharksexTrackNo))
	track_index = [findfirst(==(s), track_names) for s in ws.SharksexTrackNo]
	minute_of_day = [parse(Int, x[12:13]) * 60 + parse(Int, x[15:16]) for x in ws.dateTime]
	hmm_data = (Nstates = 2, Tlen = nrow(ws), track_index, steplength, angle = turnangle, Ntracks = length(track_names))
	(observations = nrow(ws), tracks = length(track_names), sharks = length(unique(ws.SharkName)),
		steps = count(>=(0), steplength), zero_steps = count(==(0), steplength), angles = count(>(-π), turnangle))
end

# ╔═╡ 91924efd-1a48-437c-881f-7ce9862a1236
md"
The forward algorithm and the state-dependent log densities, as in notebook 26.01 (see there for the details):
"

# ╔═╡ 644ce92b-ca1a-4008-8329-009616ad8ab4
begin
	using Distributions: loggamma, besselix
	# The data of the forward algorithm: the -100 codes of the Stan data become indicators
	struct SharkData
		first::Vector{Bool}      # first observation of a track: the forward algorithm restarts
		last::Vector{Bool}       # last observation of a track (t ≥ 2, as in the Stan program)
		pos::Vector{Bool}        # step length > 0
		zero::Vector{Bool}       # step length == 0
		ang::Vector{Bool}        # turning angle observed
		y::Vector{Float64}       # step length (0 where not positive)
		logy::Vector{Float64}
		cosa::Vector{Float64}    # cos and sin of the turning angle (0 where missing)
		sina::Vector{Float64}
		track::Vector{Int}
	end
	function SharkData(d)
		T, ti = d.Tlen, d.track_index
		first = [t == 1 || ti[t] != ti[t - 1] for t in 1:T]
		last = [t >= 2 && (t == T || ti[t + 1] != ti[t]) for t in 1:T]
		pos, zero, ang = d.steplength .> 0, d.steplength .== 0, d.angle .> -π
		y = ifelse.(pos, d.steplength, 1.0)
		SharkData(first, last, pos, zero, ang, ifelse.(pos, y, 0.0), ifelse.(pos, log.(y), 0.0),
			ifelse.(ang, cos.(d.angle), 0.0), ifelse.(ang, sin.(d.angle), 0.0), collect(ti))
	end
	# log(exp(a) + exp(b))
	@inline lse(a, b) = a > b ? a + log1p(exp(b - a)) : b + log1p(exp(a - b))
	# The terms of the state-dependent log densities that do not depend on t.
	# gamma_lpdf(y | shape, rate) = shape log(rate) - loggamma(shape) + (shape - 1) log(y) - rate y and
	# von_mises_lpdf(a | loc, kappa) = kappa cos(a - loc) - log(2π I₀(kappa)), with
	# kappa cos(a - loc) = xangle cos(a) + yangle sin(a)
	struct Emission{T}
		A::T; shape_m1::T; rate::T; B::T; xangle::T; yangle::T; C::T
	end
	function Emission(mu, sigma, mixp, xangle, yangle)
		shape, rate = mu^2 / sigma^2, mu / sigma^2
		kappa = sqrt(xangle^2 + yangle^2)
		Emission(log(mixp) + shape * log(rate) - loggamma(shape), shape - 1, rate, log1p(-mixp),
			xangle, yangle, log(besselix(0, kappa)) + kappa + log(2π))
	end
	# log P(y_t | state), the `if`s of the Stan program
	@inline function emission(d::SharkData, e::Emission, t)
		r = zero(e.A)
		d.pos[t] && (r += e.A + e.shape_m1 * d.logy[t] - e.rate * d.y[t])
		d.zero[t] && (r += e.B)
		d.ang[t] && (r += e.xangle * d.cosa[t] + e.yangle * d.sina[t] - e.C)
		r
	end
	# The forward algorithm of the Stan program, over the observations `ts`; `logtpm(t)` returns
	# the log transition probabilities (ω₁₁, ω₁₂, ω₂₁, ω₂₂) into time t
	function hmm_loglik(d::SharkData, e1, e2, logδ1, logδ2, logtpm, ts = eachindex(d.first))
		T = typeof(e1.A + logδ1)
		ll, la1, la2 = zero(T), zero(T), zero(T)
		for t in ts
			f1, f2 = emission(d, e1, t), emission(d, e2, t)
			if d.first[t]
				la1, la2 = logδ1 + f1, logδ2 + f2
			else
				l11, l12, l21, l22 = logtpm(t)
				la1, la2 = lse(l11 + la1, l21 + la2) + f1, lse(l12 + la1, l22 + la2) + f2
			end
			d.last[t] && (ll += lse(la1, la2))
		end
		ll
	end
	# the priors of sigma, mixp, xangle and yangle, the same in all shark models
	hmm_prior(sigma, mixp, xangle, yangle) =
		sum(x -> logpdf(TDist(3), x), sigma) + sum(x -> logpdf(Beta(10, 1), x), mixp) +
		sum(x -> logpdf(Normal(0, 1), x), xangle) + sum(x -> logpdf(Normal(0, 0.5), x), yangle)
end;

# ╔═╡ a0bb18c8-a343-4157-a84f-f6e6d343f8d7
begin
	# Helper, candidate for the support package.
	# Stan's default initial values: every parameter drawn uniformly on (-2, 2) on the
	# unconstrained scale; the values in `fixed` replace the drawn ones.
	stan_init(rng, t; fixed...) =
		merge(TransformVariables.transform(t, 4 .* rand(rng, TransformVariables.dimension(t)) .- 2), values(fixed))
	# Helper, candidate for the support package.
	# One chain from each initial value in `inits` (Stan's `init` with a vector of NamedTuples),
	# combined in one result.
	function dhmc_sample_inits(model, t, inits; rng = Random.default_rng(), kwargs...)
		rs = [dhmc_sample(model, t; nchains = 1, rng, init, kwargs...) for init in inits]
		BayesianWorkflowDHMCPlutoSupport.DHMCResult(t, rs[1].names, reduce(vcat, [r.chains for r in rs]),
			reduce(vcat, [r.elapsed for r in rs]))
	end
	# Helper, candidate for the support package.
	# The log density (with the log Jacobian, the analogue of Stan's lp__ up to a constant) of each draw,
	# chains stacked as in `posterior_df(r)`.
	function lp_draws(r, model)
		ℓ = TransformedLogDensity(r.transformation, model)
		[LogDensityProblems.logdensity(ℓ, q) for ch in r.chains for q in eachcol(ch.posterior_matrix)]
	end
end;

# ╔═╡ 8c82ad5d-7ef4-4e45-bc42-7aff2daa7d37
md"
The covariate models have the same label switching as the basic HMM: with the book's initial values, 4 chains of the covariate model had ``\hat{R}`` of 1.7 for ``\mu`` and ``\beta`` in the CmdStan notebook, and one chain of the varying-intercept model got stuck in warmup. Here all chains start with the same labeling: at the relabeled posterior means of the basic HMM (fitted without generated quantities), with the intercepts at the logits of its off-diagonal transition probabilities and the other coefficients at 0.
"

# ╔═╡ 503a1058-4402-4240-823d-b714d79c1e24
md"""
###### The basic HMM: the `model` block of the book's `step_turn_hmm.stan` (`stan_hmm_model`, the program of notebook 26.01 without its generated quantities):
```stan
//
// This Stan program fits an N-state hidden Markov model
// with state-dependent distributions for step length (>=0)
// and turning angle (-pi, pi)
// 
// Parameters to be estimated: 
//   location(mu)/scale(sigma)/zero point mass(mixp) for 
//     step length distributions
//   xangle/yangle for turning angle distributions
//   entries of transition probability matrix (gamma)
//   entries of initial state distribution (initial_dist)
//

data {
  int<lower=0> Nstates;
  int<lower=0> Tlen;
  array[Tlen] int track_index;
  
  vector[Tlen] steplength;
  vector[Tlen] angle;
  
  int<lower=0> Ntracks;
}

parameters {
  //positive_ordered[Nstates] mu;
  vector<lower=0>[Nstates] mu;
  vector<lower=0>[Nstates] sigma;
  vector<lower=0, upper=1>[Nstates] mixp;
  
  vector[Nstates] xangle;
  vector[Nstates] yangle;
  
  array[Nstates] simplex[Nstates] tpm;
  simplex[Nstates] initial_dist;
}

transformed parameters{
  vector[Nstates] shape = mu .* mu ./(sigma .* sigma);
  vector[Nstates] rate = mu ./ (sigma .* sigma);
  matrix[Nstates, Nstates] tpm_matrix;
  vector[Nstates] loc;
  vector[Nstates] kappa;
  for(n in 1:Nstates){
    loc[n] = atan2(yangle[n], xangle[n]);
    kappa[n] = sqrt(xangle[n]*xangle[n] + yangle[n]*yangle[n]); 
  }
  for(i in 1:Nstates)
    for(j in 1:Nstates)
      tpm_matrix[i,j] = tpm[i,j];
}

model {
  vector[Nstates] lalpha;
  vector[Nstates] lalpha_temp;
  array[Nstates] vector[Nstates] log_tpm_tr;
  
  // prior distributions
  mu ~ normal(0.15, 0.05);
  sigma ~ student_t(3, 0, 1);
  xangle ~ normal(0, 1);
  yangle ~ normal(0, 0.5);
  mixp ~ beta(10, 1);

  // log/transpose tpm
  for(i in 1:Nstates)
    for(j in 1:Nstates) 
      log_tpm_tr[j,i] = log(tpm[i,j]);

  // likelilhood computation
  for(n in 1:Nstates){
    lalpha[n] = log(initial_dist[n]);
    if(steplength[1] > 0)
      lalpha[n] = lalpha[n] + log(mixp[n]) +
        gamma_lpdf(steplength[1]| shape[n], rate[n]);
    if(steplength[1]==0)
      lalpha[n] = lalpha[n] + log(1-mixp[n]); 
    if(angle[1] > (-pi())) 
      lalpha[n] = lalpha[n] + von_mises_lpdf(angle[1] | loc[n], kappa[n]);
  }
  
  for(t in 2:Tlen){
    if(track_index[t]!=track_index[t-1]){
      for(n in 1:Nstates){
        lalpha_temp[n] = log(initial_dist[n]);
        if(steplength[t]>0)
          lalpha_temp[n] = lalpha_temp[n] + log(mixp[n]) +
            gamma_lpdf(steplength[t]| shape[n], rate[n]); 
        if(steplength[t]==0)
          lalpha_temp[n] = lalpha_temp[n] + log(1-mixp[n]); 
        if(angle[t] > (-pi()))  
          lalpha_temp[n] = lalpha_temp[n] + 
            von_mises_lpdf(angle[t]| loc[n], kappa[n]);
      }
    } else {
      for(n in 1:Nstates){
        lalpha_temp[n] = log_sum_exp(to_vector(log_tpm_tr[n]) + lalpha); 
        if(steplength[t]>0)
          lalpha_temp[n] = lalpha_temp[n] + log(mixp[n]) +
            gamma_lpdf(steplength[t]| shape[n], rate[n]); 
        if(steplength[t]==0)
          lalpha_temp[n] = lalpha_temp[n] + log(1-mixp[n]); 
        if(angle[t] > (-pi()))  
          lalpha_temp[n] = lalpha_temp[n] + 
            von_mises_lpdf(angle[t]| loc[n], kappa[n]);
      }
    }  
    lalpha = lalpha_temp;
    if(t == Tlen || track_index[t+1]!=track_index[t])
      target+=log_sum_exp(lalpha);
  }
}
```
###### The DynamicHMC model, as in notebook 26.01 (`tpm1` and `tpm2` are the rows of `tpm`):
"""

# ╔═╡ eb969d15-5676-4e5f-b739-f35e346e9032
begin
	struct SharkHMM
		d::SharkData
	end
	SharkHMM(data::NamedTuple) = SharkHMM(SharkData(data))
	function (m::SharkHMM)(θ)
		(; mu, sigma, mixp, xangle, yangle, tpm1, tpm2, initial_dist) = θ
		e1 = Emission(mu[1], sigma[1], mixp[1], xangle[1], yangle[1])
		e2 = Emission(mu[2], sigma[2], mixp[2], xangle[2], yangle[2])
		logtpm = (log(tpm1[1]), log(tpm1[2]), log(tpm2[1]), log(tpm2[2]))
		sum(x -> logpdf(Normal(0.15, 0.05), x), mu) + hmm_prior(sigma, mixp, xangle, yangle) +
			hmm_loglik(m.d, e1, e2, log(initial_dist[1]), log(initial_dist[2]), _ -> logtpm)
	end
	t_hmm = as((mu = as(Vector, asℝ₊, 2), sigma = as(Vector, asℝ₊, 2), mixp = as(Vector, as𝕀, 2),
		xangle = as(Vector, 2), yangle = as(Vector, 2), tpm1 = UnitSimplex(2), tpm2 = UnitSimplex(2),
		initial_dist = UnitSimplex(2)))
	m_hmm = SharkHMM(hmm_data)
end;

# ╔═╡ 0e5df3f2-24fd-45db-a40d-0816f969414a
begin
	# the draws with Stan's names, including the transformed parameters, the chain and the log density
	function hmm_draws(r, m)
		S = BayesianWorkflowDHMCPlutoSupport
		rows = [let θ = TransformVariables.transform(r.transformation, q), mu = θ.mu
				(; mu, θ.sigma, θ.mixp, θ.xangle, θ.yangle, tpm = permutedims(hcat(θ.tpm1, θ.tpm2)), θ.initial_dist,
					shape = mu .^ 2 ./ θ.sigma .^ 2, rate = mu ./ θ.sigma .^ 2,
					loc = atan.(θ.yangle, θ.xangle), kappa = hypot.(θ.xangle, θ.yangle))
			end for ch in r.chains for q in eachcol(ch.posterior_matrix)]
		d = DataFrame(permutedims(reduce(hcat, S.flat_values.(rows))), S.flat_names(rows[1]))
		insertcols!(d, 1, :chain => repeat(eachindex(r.chains), inner = size(r.chains[1].posterior_matrix, 2)))
		d.lp = lp_draws(r, m)
		metadata!(d, "dhmc_elapsed", dhmc_elapsed(r); style = :note)
		d
	end
	# the book's initial values: sorted uniform(0, 0.5) step-length means (the same values as in the
	# CmdStan notebook); the other parameters as Stan's default initial values
	function hmm_inits(t, n; seed = 1)
		rng, rng_rest = Xoshiro(seed), Xoshiro(seed + 1000)
		[stan_init(rng_rest, t; mu = sort(rand(rng, 2) .* 0.5)) for _ in 1:n]
	end
	# label switching: relabel each draw so that state 1 has the smaller step-length mean
	function relabel(d)
		swap = d[:, "mu.1"] .> d[:, "mu.2"]
		r = copy(d)
		pick(a, b) = ifelse.(swap, d[:, b], d[:, a])
		for p in ("mu", "sigma", "mixp", "xangle", "yangle", "shape", "rate", "loc", "kappa", "initial_dist")
			r[:, "$p.1"], r[:, "$p.2"] = pick("$p.1", "$p.2"), pick("$p.2", "$p.1")
		end
		r[:, "tpm.1.1"], r[:, "tpm.2.2"] = pick("tpm.1.1", "tpm.2.2"), pick("tpm.2.2", "tpm.1.1")
		r[:, "tpm.1.2"], r[:, "tpm.2.1"] = pick("tpm.1.2", "tpm.2.1"), pick("tpm.2.1", "tpm.1.2")
		for c in names(d)
			startswith(c, "state1_prob.") && (r[!, c] = ifelse.(swap, 1 .- d[:, c], d[:, c]))
			startswith(c, "state_sequence.") && (r[!, c] = ifelse.(swap, 3 .- d[:, c], d[:, c]))
		end
		r, swap
	end
end;

# ╔═╡ 68bd296d-8b14-4636-9919-1765552e6417
begin
	r_hmm = dhmc_sample_inits(m_hmm, t_hmm, hmm_inits(t_hmm, 4); rng = Xoshiro(3))
	draws_hmm = hmm_draws(r_hmm, m_hmm)
	init_states, beta0 = let p = relabel(draws_hmm)[1]
		both(v) = [mean(p[:, "$v.1"]), mean(p[:, "$v.2"])]
		ω12, ω21 = mean(p[:, "tpm.1.2"]), mean(p[:, "tpm.2.1"])
		(mu = both("mu"), sigma = both("sigma"), mixp = both("mixp"), xangle = both("xangle"), yangle = both("yangle")),
			log.([ω12, ω21] ./ (1 .- [ω12, ω21]))
	end
end

# ╔═╡ f129459e-51cc-46f4-9f5f-9f7bb683d6f4
md"
The linear predictor and the multinomial logit link of the covariate model of notebook 26.03 (its model itself is not fitted here):
"

# ╔═╡ 1d0bfcb9-f8b8-4a9f-9a69-f09d89ed93b2
begin
	struct SharkHMMCov
		d::SharkData
		X::Matrix{Float64}    # the covariates, transposed: column t is Stan's covs[t]
	end
	SharkHMMCov(data::NamedTuple) = SharkHMMCov(SharkData(data), permutedims(data.covs))
	# beta[r] * covs[t] (+ an offset, the varying intercept of notebook 26.04)
	@inline function linpred(X, beta, r, t, offset = zero(eltype(beta)))
		s = offset
		for j in axes(X, 1)
			s += beta[r, j] * X[j, t]
		end
		s
	end
	# log(ω₁₁, ω₁₂, ω₂₁, ω₂₂) of the multinomial logit link of a 2-state HMM: the rows of
	# tpm are (1, exp(η₁)) and (exp(η₂), 1), normalized
	@inline logtpm_logit(η1, η2) = (-log1pexp(η1), η1 - log1pexp(η1), η2 - log1pexp(η2), -log1pexp(η2))
	function (m::SharkHMMCov)(θ)
		(; mu, sigma, mixp, xangle, yangle, beta, initial_dist) = θ
		e1 = Emission(mu[1], sigma[1], mixp[1], xangle[1], yangle[1])
		e2 = Emission(mu[2], sigma[2], mixp[2], xangle[2], yangle[2])
		logtpm(t) = logtpm_logit(linpred(m.X, beta, 1, t), linpred(m.X, beta, 2, t))
		sum(x -> logpdf(Normal(0.15, 0.05), x), mu) + hmm_prior(sigma, mixp, xangle, yangle) +
			sum(x -> logpdf(Normal(0, 1), x), beta) +
			hmm_loglik(m.d, e1, e2, log(initial_dist[1]), log(initial_dist[2]), logtpm)
	end
	t_hmm_cov = as((mu = as(Vector, asℝ₊, 2), sigma = as(Vector, asℝ₊, 2), mixp = as(Vector, as𝕀, 2),
		xangle = as(Vector, 2), yangle = as(Vector, 2), beta = as(Array, 2, 5), initial_dist = UnitSimplex(2)))
end;

# ╔═╡ a5c878ef-fd7f-4e28-8dfb-108644d2ea29
begin
	chum = [!ismissing(c) && c == "x" ? 1.0 : 0.0 for c in ws.CDB]
	male = [s[3] == 'M' ? 1.0 : 0.0 for s in ws.SharksexTrackNo]
	# intercept, chum, male, time of day
	covs = hcat(ones(nrow(ws)), chum, male, cos.(2π .* minute_of_day ./ 1440), sin.(2π .* minute_of_day ./ 1440))
	(chum = Int(sum(chum)), male = Int(sum(male)))
end

# ╔═╡ 7e745659-196f-456d-82a6-8b451c01d407
md"
### Varying intercepts by track.

The book's `step_turn_hmm_covariates_cre_ncp.stan`: the intercepts of the transition probabilities vary by track, with a non-centered parameterization (the centered one gave divergences, according to the book). The book's code runs 1 chain; 4 are run here, started like the covariate model.

The DynamicHMC version has 175 parameters (23 shared by all tracks and 2 × 76 raw intercepts). With ForwardDiff on all of them a gradient would take about 15 passes over the data, and ReverseDiff is slow on the long scalar recursion of the forward algorithm. But the likelihood is a sum over tracks, and the likelihood of a track depends on the 23 shared parameters and the 2 raw intercepts of its track only. `TrackwiseGradient` (a LogDensityProblems object with its own gradient) differentiates each track's log likelihood with ForwardDiff with respect to these 25 numbers in one pass, and adds the gradient of the priors and the log Jacobian; `dhmc_sample_gradient` runs DynamicHMC's NUTS on it. The log density itself is `SharkHMMCRE` (used for `lp`). Stan's `array[2] vector[Nsharks] randeff_tpm_raw` becomes a ``2 \times 76`` matrix, so the draws have Stan's names `randeff_tpm_raw.1.5`, ….
"

# ╔═╡ 4e5df0d0-48aa-4e6a-b347-a188553ad659
md"""
###### The Stan program (`stan_hmm_cre`):
```stan
//
// This Stan program fits a time-inhomogeneous N-state hidden Markov model
// with state-dependent distributions for step length (>=0)
// and turning angle (-pi, pi)
// 
// Parameters to be estimated: 
//   location(mu)/scale(sigma)/zero point mass(mixp) for 
//     step length distributions
//   xangle/yangle for turning angle distributions
//   coefficients(beta) for covariates in transition probability matrix 
//   random effects(randeff_tpm_raw) in transition probability matrix
//   mean(mu_tpm)/standard deviation(sigma_tpm) for random effects distribution 
//   entries of initial state distribution (initial_dist)

data {
  int<lower=0> Nstates;
  int<lower=0> Tlen;
  array[Tlen] int track_index;
  
  vector[Tlen] steplength;
  vector[Tlen] angle;
  
  int nCovs;
  matrix[Tlen, nCovs] covs;
  int Nsharks;
  array[Tlen] int shark_index;
}

parameters {
  vector<lower=0>[Nstates] mu;
  vector<lower=0>[Nstates] sigma;
  vector<lower=0, upper=1>[Nstates] mixp;
  
  vector[Nstates] xangle;
  vector[Nstates] yangle;
  
  matrix[Nstates*(Nstates-1), nCovs] beta;
  simplex[Nstates] initial_dist;
  
  array[Nstates*(Nstates-1)] vector[Nsharks] randeff_tpm_raw;
  array[Nstates*(Nstates-1)] real mu_tpm;
  array[Nstates*(Nstates-1)] real<lower=0> sigma_tpm;
}

transformed parameters{
  vector[Nstates] shape = mu .* mu ./(sigma .* sigma);
  vector[Nstates] rate = mu ./ (sigma .* sigma);
  vector[Nstates] loc;
  vector[Nstates] kappa;
  for (n in 1:Nstates) {
    loc[n] = atan2(yangle[n], xangle[n]);
    kappa[n] = sqrt(xangle[n]*xangle[n] + yangle[n]*yangle[n]); 
  }
  array[Nstates*(Nstates-1)] vector[Nsharks] randeff_tpm;
  for (n in 1:(Nstates*(Nstates-1))) {
    randeff_tpm[n] = mu_tpm[n] + sigma_tpm[n]*randeff_tpm_raw[n];
  }
}

model {
  vector[Nstates] lalpha;
  vector[Nstates] lalpha_temp;
  array[Tlen] matrix[Nstates, Nstates] tpm;
  array[Tlen] matrix[Nstates, Nstates] log_tpm;
  array[Tlen] matrix[Nstates, Nstates] log_tpm_tr;
  
  // prior distributions
  mu ~ normal(0.15, 0.05);
  sigma ~ student_t(3, 0, 1);
  xangle ~ normal(0, 1);
  yangle ~ normal(0, 0.5);
  mixp ~ beta(10, 1);
  for (n in 1:(Nstates*(Nstates -1))) {
    beta[n] ~ normal(0, 1);
  }
  
  for (n in 1:(Nstates*(Nstates-1))) {
    randeff_tpm_raw[n] ~ std_normal();
    mu_tpm[n] ~ normal(-2, 1);
    sigma_tpm[n] ~ normal(0.2, 0.5);
  }

  // derive array of (log-)transition probabilities
  for (t in 1:Tlen) {
    int betarow = 1;
    for (i in 1:Nstates) {
      for (j in 1:Nstates) {
        if(i == j) {
          tpm[t,i,j] = 1;
        } else {
          tpm[t,i,j] = exp(randeff_tpm[betarow, shark_index[t]]+ 
                            beta[betarow]*to_vector(covs[t]));
          betarow = betarow + 1;
        }
      }
    }
    
    for (n in 1:Nstates) {
      log_tpm[t][n] = log(tpm[t][n]/sum(tpm[t][n]));
    }
  }
  
  // transpose
  for (t in 1:Tlen) {
    for (i in 1:Nstates) {
      for (j in 1:Nstates) {
        log_tpm_tr[t,j,i] = log_tpm[t,i,j];
      }
    }
  }

  // likelilhood computation
  for (n in 1:Nstates) {
    lalpha[n] = log(initial_dist[n]);
    if(steplength[1] > 0)
      lalpha[n] = lalpha[n] + log(mixp[n]) +
        gamma_lpdf(steplength[1]| shape[n], rate[n]);
    if(steplength[1]==0)
      lalpha[n] = lalpha[n] + log(1-mixp[n]); 
    if(angle[1] > (-pi())) 
      lalpha[n] = lalpha[n] + von_mises_lpdf(angle[1] | loc[n], kappa[n]);
  }
  
  for (t in 2:Tlen) {
    if(track_index[t]!=track_index[t-1]) {
      for (n in 1:Nstates) {
        lalpha_temp[n] = log(initial_dist[n]);
        if(steplength[t]>0)
          lalpha_temp[n] = lalpha_temp[n] + log(mixp[n]) +
            gamma_lpdf(steplength[t]| shape[n], rate[n]); 
        if(steplength[t]==0)
          lalpha_temp[n] = lalpha_temp[n] + log(1-mixp[n]); 
        if(angle[t] > (-pi()))  
          lalpha_temp[n] = lalpha_temp[n] + 
            von_mises_lpdf(angle[t]| loc[n], kappa[n]);
      }
    } else {
      for (n in 1:Nstates) {
        lalpha_temp[n] = log_sum_exp(to_vector(log_tpm_tr[t,n]) + lalpha); 
        if(steplength[t]>0)
          lalpha_temp[n] = lalpha_temp[n] + log(mixp[n]) +
            gamma_lpdf(steplength[t]| shape[n], rate[n]); 
        if(steplength[t]==0)
          lalpha_temp[n] = lalpha_temp[n] + log(1-mixp[n]); 
        if(angle[t] > (-pi()))  
          lalpha_temp[n] = lalpha_temp[n] + 
            von_mises_lpdf(angle[t]| loc[n], kappa[n]);
      }
    }  
    lalpha = lalpha_temp;
    if(t == Tlen || track_index[t+1]!=track_index[t])
      target+=log_sum_exp(lalpha);
  }
}
```
"""

# ╔═╡ 5c358f7b-ddb0-4a35-b617-f0d3210e8ce6
begin
	using BayesianWorkflowDHMCPlutoSupport: ForwardDiff
	struct SharkHMMCRE
		d::SharkData
		X::Matrix{Float64}               # the covariates, transposed: column t is Stan's covs[t]
		tracks::Vector{UnitRange{Int}}   # the observations of each track
		shark_index::Vector{Int}         # Stan's shark_index, one per track
	end
	function SharkHMMCRE(data::NamedTuple)
		d = SharkData(data)
		starts = findall(d.first)
		stops = [starts[2:end] .- 1; length(d.first)]
		all(k -> allequal(data.shark_index[starts[k]:stops[k]]), eachindex(starts)) ||
			error("shark_index must be constant within a track")
		SharkHMMCRE(d, permutedims(data.covs), [a:b for (a, b) in zip(starts, stops)], data.shark_index[starts])
	end
	# the priors of the parameters shared by all tracks, and of all parameters (std_normal() for the raw intercepts)
	cre_shared_prior(θ) = sum(x -> logpdf(Normal(0.15, 0.05), x), θ.mu) + hmm_prior(θ.sigma, θ.mixp, θ.xangle, θ.yangle) +
		sum(x -> logpdf(Normal(0, 1), x), θ.beta) +
		sum(x -> logpdf(Normal(-2, 1), x), θ.mu_tpm) + sum(x -> logpdf(Normal(0.2, 0.5), x), θ.sigma_tpm)
	cre_prior(θ) = cre_shared_prior(θ) + sum(x -> logpdf(Normal(0, 1), x), θ.randeff_tpm_raw)
	# the log likelihood of track k, given the parameters shared by all tracks (g) and the two raw
	# intercepts of the track's shark: randeff_tpm = mu_tpm + sigma_tpm * randeff_tpm_raw
	function track_loglik(m::SharkHMMCRE, k, g, raw1, raw2)
		e1 = Emission(g.mu[1], g.sigma[1], g.mixp[1], g.xangle[1], g.yangle[1])
		e2 = Emission(g.mu[2], g.sigma[2], g.mixp[2], g.xangle[2], g.yangle[2])
		re1, re2 = g.mu_tpm[1] + g.sigma_tpm[1] * raw1, g.mu_tpm[2] + g.sigma_tpm[2] * raw2
		logtpm(t) = logtpm_logit(linpred(m.X, g.beta, 1, t, re1), linpred(m.X, g.beta, 2, t, re2))
		hmm_loglik(m.d, e1, e2, log(g.initial_dist[1]), log(g.initial_dist[2]), logtpm, m.tracks[k])
	end
	(m::SharkHMMCRE)(θ) = cre_prior(θ) +
		sum(k -> track_loglik(m, k, θ, θ.randeff_tpm_raw[1, m.shark_index[k]], θ.randeff_tpm_raw[2, m.shark_index[k]]),
			eachindex(m.tracks))
	# the parameters shared by all tracks first, so they are the first coordinates of the unconstrained vector
	cre_shared = (mu = as(Vector, asℝ₊, 2), sigma = as(Vector, asℝ₊, 2), mixp = as(Vector, as𝕀, 2),
		xangle = as(Vector, 2), yangle = as(Vector, 2), beta = as(Array, 2, 4), initial_dist = UnitSimplex(2),
		mu_tpm = as(Vector, 2), sigma_tpm = as(Vector, asℝ₊, 2))
	t_cre_shared = as(cre_shared)
	t_cre(nsharks) = as((cre_shared..., randeff_tpm_raw = as(Array, 2, nsharks)))

	# The gradient, track by track: the log likelihood of a track depends on the 23 shared parameters
	# and the 2 raw intercepts of its shark only, so ForwardDiff differentiates it with respect to
	# these 25 numbers, in one pass. The priors of the shared parameters and the log Jacobian use
	# ForwardDiff on the 23 shared parameters; the raw intercepts are not transformed and have
	# std_normal() priors, with gradient -x.
	struct TrackwiseGradient{M, T, P}
		m::M
		t::T
		∇prior::P
		ng::Int     # number of unconstrained shared parameters
	end
	TrackwiseGradient(m, t) = TrackwiseGradient(m, t,
		BayesianWorkflowDHMCPlutoSupport.ADgradient(:ForwardDiff, TransformedLogDensity(t_cre_shared, cre_shared_prior)),
		TransformVariables.dimension(t_cre_shared))
	LogDensityProblems.dimension(p::TrackwiseGradient) = TransformVariables.dimension(p.t)
	LogDensityProblems.capabilities(::Type{<:TrackwiseGradient}) = LogDensityProblems.LogDensityOrder{1}()
	# z: the unconstrained shared parameters, then the two raw intercepts
	track_loglik_z(p::TrackwiseGradient, k, z) =
		track_loglik(p.m, k, TransformVariables.transform(t_cre_shared, view(z, 1:p.ng)), z[p.ng + 1], z[p.ng + 2])
	# position of randeff_tpm_raw[1, j] in the unconstrained vector (column-major)
	raw_index(p::TrackwiseGradient, k) = p.ng + 2 * p.m.shark_index[k] - 1
	function LogDensityProblems.logdensity(p::TrackwiseGradient, x)
		lp = LogDensityProblems.logdensity(p.∇prior, x[1:p.ng]) + sum(r -> logpdf(Normal(0, 1), r), view(x, (p.ng + 1):length(x)))
		z = x[1:(p.ng + 2)]
		for k in eachindex(p.m.tracks)
			i = raw_index(p, k)
			z[p.ng + 1], z[p.ng + 2] = x[i], x[i + 1]
			lp += track_loglik_z(p, k, z)
		end
		lp
	end
	function LogDensityProblems.logdensity_and_gradient(p::TrackwiseGradient, x)
		ng = p.ng
		lp, ∇shared = LogDensityProblems.logdensity_and_gradient(p.∇prior, x[1:ng])
		lp += sum(r -> logpdf(Normal(0, 1), r), view(x, (ng + 1):length(x)))
		∇ = [∇shared; -x[(ng + 1):end]]
		z = x[1:(ng + 2)]
		res = ForwardDiff.DiffResults.GradientResult(similar(z))
		chunk = ForwardDiff.Chunk{25}()    # ng + 2 = 25
		for k in eachindex(p.m.tracks)
			i = raw_index(p, k)
			z[ng + 1], z[ng + 2] = x[i], x[i + 1]
			g(zz) = track_loglik_z(p, k, zz)
			ForwardDiff.gradient!(res, g, z, ForwardDiff.GradientConfig(g, z, chunk))
			lp += ForwardDiff.DiffResults.value(res)
			gk = ForwardDiff.DiffResults.gradient(res)
			∇[1:ng] .+= view(gk, 1:ng)
			∇[i] += gk[ng + 1]
			∇[i + 1] += gk[ng + 2]
		end
		lp, ∇
	end
end;

# ╔═╡ 609bebad-f034-4b36-a7f2-94352a7326a2
begin
	# Helper, candidate for the support package.
	# `dhmc_sample` for a LogDensityProblems object `∇ℓ` that computes its own gradient,
	# with transformation `t` (for the starting point and the names of the draws).
	function dhmc_sample_gradient(∇ℓ, t; ndraws = 1000, nchains = 4, rng = Random.default_rng(),
			warmup_stages = default_warmup_stages(), init = nothing)
		initialization = isnothing(init) ? () : (q = collect(Float64, TransformVariables.inverse(t, init)),)
		elapsed = Float64[]
		chains = map(1:nchains) do _
			t0 = time_ns()
			ch = mcmc_with_warmup(rng, ∇ℓ, ndraws; reporter = NoProgressReport(), warmup_stages, initialization)
			push!(elapsed, (time_ns() - t0) / 1e9)
			ch
		end
		names = BayesianWorkflowDHMCPlutoSupport.flat_names(TransformVariables.transform(t, chains[1].posterior_matrix[:, 1]))
		BayesianWorkflowDHMCPlutoSupport.DHMCResult(t, names, chains, elapsed)
	end
end;

# ╔═╡ c2d52b41-12cb-457d-b06f-917b6175c20d
begin
	cre_data = (Nstates = 2, Tlen = nrow(ws), track_index, steplength, angle = turnangle, nCovs = 4, covs = covs[:, 2:end],
		Nsharks = length(track_names), shark_index = track_index)
	m_hmm_cre = SharkHMMCRE(cre_data)
	t_hmm_cre = t_cre(length(track_names))
	# Stan's initial values of `initial_dist` are random; here (0.5, 0.5)
	init_cre = merge(init_states, (beta = zeros(2, 4), initial_dist = [0.5, 0.5], mu_tpm = beta0, sigma_tpm = [0.2, 0.2],
		randeff_tpm_raw = zeros(2, length(track_names))))
	r_cre = dhmc_sample_gradient(TrackwiseGradient(m_hmm_cre, t_hmm_cre), t_hmm_cre; rng = Xoshiro(1), init = init_cre)
	post_cre = posterior_df(r_cre)
	filter(r -> startswith(r.parameters, "beta") || startswith(r.parameters, "mu") || startswith(r.parameters, "sigma_tpm"),
		dhmc_summary(r_cre))
end

# ╔═╡ 4092ecd3-3be9-46ca-9d18-f4d909808653
tree_summary(r_cre)

# ╔═╡ 86a90a72-27df-416b-b6f1-e1176ef0d66a
md"
In the CmdStan notebook: no divergences and ``\hat{R}`` about 1. The track intercepts vary considerably (``\sigma_\text{tpm}`` about 1 on the logit scale). The chum effects remain (about -1.0 and 2.3), while the sex effects become small. Here the columns of `beta` are chum, male, cos and sin, and `mu_tpm` holds the intercepts.
"

# ╔═╡ 45399714-48fd-461e-84ec-144ea7f81a5a
let
	d = post_cre
	tod = 480:1200
	f = Figure(; size = (1000, 550))
	draws = round.(Int, range(1, nrow(d); length = 300))
	labels = ["ω₁₁(t)", "ω₁₂(t)", "ω₂₁(t)", "ω₂₂(t)"]
	for (row, (who, m)) in enumerate([("Male white shark, no chum", 1.0), ("Female white shark, no chum", 0.0)])
		Label(f[row, 1:4, Top()], who; font = :bold, padding = (0, 0, 5, 0))
		axs = [Axis(f[row, j]; title = labels[j], limits = ((8, 20), (0, 1)), xlabel = row == 2 ? "Time (hours)" : "") for j in 1:4]
		for s in draws
			η = [d[s, "mu_tpm.$r"] .+ d[s, "beta.$r.1"] * 0 .+ d[s, "beta.$r.2"] * m .+
				d[s, "beta.$r.3"] .* cos.(2π .* tod ./ 1440) .+ d[s, "beta.$r.4"] .* sin.(2π .* tod ./ 1440) for r in 1:2]
			ω12, ω21 = logistic.(η[1]), logistic.(η[2])
			for (j, y) in enumerate((1 .- ω12, ω12, ω21, 1 .- ω21))
				lines!(axs[j], tod ./ 60, y; color = (:black, 0.05))
			end
		end
	end
	f
end

# ╔═╡ 8b1680f5-5726-4dea-bf5e-9d4765acde95
md"
Figure 26.10 (without the panel for track WSF1 T1): transition probabilities over the time of day for a male and a female shark without chumming, for 300 posterior draws, with the track intercepts at their population mean `mu_tpm`.
"

# ╔═╡ 21e80109-5816-4aaf-b9a7-b403617a3b74
md"
The two states can be read as area-restricted search (short steps, turning angles spread over ``(-\pi, \pi)``) and transit (longer steps, angles near 0). The book gives the mean step lengths as 8 and 22 m per 5 minutes; with steps in km as computed by `moveHMM`, the estimates are about 0.08 and 0.21 km.
"

# ╔═╡ 4d06677c-76e6-4481-9b3f-fbc221dd2beb
md" ### Comparison with Stan.

###### The Stan programs, run with CmdStan.jl. Set `BWP_STAN=true` (and have a CmdStan installation) to run it. The basic HMM gets the book's initial values for ``\mu`` and is compared after relabeling both posteriors; the varying-intercept model starts at `init_cre`, the initial values of the DynamicHMC chains (the CmdStan notebook computes them from its own fit of the basic HMM)."

# ╔═╡ 81895b1e-34de-4be9-873c-f5db50329bc0
stan_hmm_model = "
//
// This Stan program fits an N-state hidden Markov model
// with state-dependent distributions for step length (>=0)
// and turning angle (-pi, pi)
// 
// Parameters to be estimated: 
//   location(mu)/scale(sigma)/zero point mass(mixp) for 
//     step length distributions
//   xangle/yangle for turning angle distributions
//   entries of transition probability matrix (gamma)
//   entries of initial state distribution (initial_dist)
//

data {
  int<lower=0> Nstates;
  int<lower=0> Tlen;
  array[Tlen] int track_index;
  
  vector[Tlen] steplength;
  vector[Tlen] angle;
  
  int<lower=0> Ntracks;
}

parameters {
  //positive_ordered[Nstates] mu;
  vector<lower=0>[Nstates] mu;
  vector<lower=0>[Nstates] sigma;
  vector<lower=0, upper=1>[Nstates] mixp;
  
  vector[Nstates] xangle;
  vector[Nstates] yangle;
  
  array[Nstates] simplex[Nstates] tpm;
  simplex[Nstates] initial_dist;
}

transformed parameters{
  vector[Nstates] shape = mu .* mu ./(sigma .* sigma);
  vector[Nstates] rate = mu ./ (sigma .* sigma);
  matrix[Nstates, Nstates] tpm_matrix;
  vector[Nstates] loc;
  vector[Nstates] kappa;
  for(n in 1:Nstates){
    loc[n] = atan2(yangle[n], xangle[n]);
    kappa[n] = sqrt(xangle[n]*xangle[n] + yangle[n]*yangle[n]); 
  }
  for(i in 1:Nstates)
    for(j in 1:Nstates)
      tpm_matrix[i,j] = tpm[i,j];
}

model {
  vector[Nstates] lalpha;
  vector[Nstates] lalpha_temp;
  array[Nstates] vector[Nstates] log_tpm_tr;
  
  // prior distributions
  mu ~ normal(0.15, 0.05);
  sigma ~ student_t(3, 0, 1);
  xangle ~ normal(0, 1);
  yangle ~ normal(0, 0.5);
  mixp ~ beta(10, 1);

  // log/transpose tpm
  for(i in 1:Nstates)
    for(j in 1:Nstates) 
      log_tpm_tr[j,i] = log(tpm[i,j]);

  // likelilhood computation
  for(n in 1:Nstates){
    lalpha[n] = log(initial_dist[n]);
    if(steplength[1] > 0)
      lalpha[n] = lalpha[n] + log(mixp[n]) +
        gamma_lpdf(steplength[1]| shape[n], rate[n]);
    if(steplength[1]==0)
      lalpha[n] = lalpha[n] + log(1-mixp[n]); 
    if(angle[1] > (-pi())) 
      lalpha[n] = lalpha[n] + von_mises_lpdf(angle[1] | loc[n], kappa[n]);
  }
  
  for(t in 2:Tlen){
    if(track_index[t]!=track_index[t-1]){
      for(n in 1:Nstates){
        lalpha_temp[n] = log(initial_dist[n]);
        if(steplength[t]>0)
          lalpha_temp[n] = lalpha_temp[n] + log(mixp[n]) +
            gamma_lpdf(steplength[t]| shape[n], rate[n]); 
        if(steplength[t]==0)
          lalpha_temp[n] = lalpha_temp[n] + log(1-mixp[n]); 
        if(angle[t] > (-pi()))  
          lalpha_temp[n] = lalpha_temp[n] + 
            von_mises_lpdf(angle[t]| loc[n], kappa[n]);
      }
    } else {
      for(n in 1:Nstates){
        lalpha_temp[n] = log_sum_exp(to_vector(log_tpm_tr[n]) + lalpha); 
        if(steplength[t]>0)
          lalpha_temp[n] = lalpha_temp[n] + log(mixp[n]) +
            gamma_lpdf(steplength[t]| shape[n], rate[n]); 
        if(steplength[t]==0)
          lalpha_temp[n] = lalpha_temp[n] + log(1-mixp[n]); 
        if(angle[t] > (-pi()))  
          lalpha_temp[n] = lalpha_temp[n] + 
            von_mises_lpdf(angle[t]| loc[n], kappa[n]);
      }
    }  
    lalpha = lalpha_temp;
    if(t == Tlen || track_index[t+1]!=track_index[t])
      target+=log_sum_exp(lalpha);
  }
}
";

# ╔═╡ 2f81cd79-fbbf-4417-ad1a-d6b3246834ab
stan_hmm_cre = "
//
// This Stan program fits a time-inhomogeneous N-state hidden Markov model
// with state-dependent distributions for step length (>=0)
// and turning angle (-pi, pi)
// 
// Parameters to be estimated: 
//   location(mu)/scale(sigma)/zero point mass(mixp) for 
//     step length distributions
//   xangle/yangle for turning angle distributions
//   coefficients(beta) for covariates in transition probability matrix 
//   random effects(randeff_tpm_raw) in transition probability matrix
//   mean(mu_tpm)/standard deviation(sigma_tpm) for random effects distribution 
//   entries of initial state distribution (initial_dist)

data {
  int<lower=0> Nstates;
  int<lower=0> Tlen;
  array[Tlen] int track_index;
  
  vector[Tlen] steplength;
  vector[Tlen] angle;
  
  int nCovs;
  matrix[Tlen, nCovs] covs;
  int Nsharks;
  array[Tlen] int shark_index;
}

parameters {
  vector<lower=0>[Nstates] mu;
  vector<lower=0>[Nstates] sigma;
  vector<lower=0, upper=1>[Nstates] mixp;
  
  vector[Nstates] xangle;
  vector[Nstates] yangle;
  
  matrix[Nstates*(Nstates-1), nCovs] beta;
  simplex[Nstates] initial_dist;
  
  array[Nstates*(Nstates-1)] vector[Nsharks] randeff_tpm_raw;
  array[Nstates*(Nstates-1)] real mu_tpm;
  array[Nstates*(Nstates-1)] real<lower=0> sigma_tpm;
}

transformed parameters{
  vector[Nstates] shape = mu .* mu ./(sigma .* sigma);
  vector[Nstates] rate = mu ./ (sigma .* sigma);
  vector[Nstates] loc;
  vector[Nstates] kappa;
  for (n in 1:Nstates) {
    loc[n] = atan2(yangle[n], xangle[n]);
    kappa[n] = sqrt(xangle[n]*xangle[n] + yangle[n]*yangle[n]); 
  }
  array[Nstates*(Nstates-1)] vector[Nsharks] randeff_tpm;
  for (n in 1:(Nstates*(Nstates-1))) {
    randeff_tpm[n] = mu_tpm[n] + sigma_tpm[n]*randeff_tpm_raw[n];
  }
}

model {
  vector[Nstates] lalpha;
  vector[Nstates] lalpha_temp;
  array[Tlen] matrix[Nstates, Nstates] tpm;
  array[Tlen] matrix[Nstates, Nstates] log_tpm;
  array[Tlen] matrix[Nstates, Nstates] log_tpm_tr;
  
  // prior distributions
  mu ~ normal(0.15, 0.05);
  sigma ~ student_t(3, 0, 1);
  xangle ~ normal(0, 1);
  yangle ~ normal(0, 0.5);
  mixp ~ beta(10, 1);
  for (n in 1:(Nstates*(Nstates -1))) {
    beta[n] ~ normal(0, 1);
  }
  
  for (n in 1:(Nstates*(Nstates-1))) {
    randeff_tpm_raw[n] ~ std_normal();
    mu_tpm[n] ~ normal(-2, 1);
    sigma_tpm[n] ~ normal(0.2, 0.5);
  }

  // derive array of (log-)transition probabilities
  for (t in 1:Tlen) {
    int betarow = 1;
    for (i in 1:Nstates) {
      for (j in 1:Nstates) {
        if(i == j) {
          tpm[t,i,j] = 1;
        } else {
          tpm[t,i,j] = exp(randeff_tpm[betarow, shark_index[t]]+ 
                            beta[betarow]*to_vector(covs[t]));
          betarow = betarow + 1;
        }
      }
    }
    
    for (n in 1:Nstates) {
      log_tpm[t][n] = log(tpm[t][n]/sum(tpm[t][n]));
    }
  }
  
  // transpose
  for (t in 1:Tlen) {
    for (i in 1:Nstates) {
      for (j in 1:Nstates) {
        log_tpm_tr[t,j,i] = log_tpm[t,i,j];
      }
    }
  }

  // likelilhood computation
  for (n in 1:Nstates) {
    lalpha[n] = log(initial_dist[n]);
    if(steplength[1] > 0)
      lalpha[n] = lalpha[n] + log(mixp[n]) +
        gamma_lpdf(steplength[1]| shape[n], rate[n]);
    if(steplength[1]==0)
      lalpha[n] = lalpha[n] + log(1-mixp[n]); 
    if(angle[1] > (-pi())) 
      lalpha[n] = lalpha[n] + von_mises_lpdf(angle[1] | loc[n], kappa[n]);
  }
  
  for (t in 2:Tlen) {
    if(track_index[t]!=track_index[t-1]) {
      for (n in 1:Nstates) {
        lalpha_temp[n] = log(initial_dist[n]);
        if(steplength[t]>0)
          lalpha_temp[n] = lalpha_temp[n] + log(mixp[n]) +
            gamma_lpdf(steplength[t]| shape[n], rate[n]); 
        if(steplength[t]==0)
          lalpha_temp[n] = lalpha_temp[n] + log(1-mixp[n]); 
        if(angle[t] > (-pi()))  
          lalpha_temp[n] = lalpha_temp[n] + 
            von_mises_lpdf(angle[t]| loc[n], kappa[n]);
      }
    } else {
      for (n in 1:Nstates) {
        lalpha_temp[n] = log_sum_exp(to_vector(log_tpm_tr[t,n]) + lalpha); 
        if(steplength[t]>0)
          lalpha_temp[n] = lalpha_temp[n] + log(mixp[n]) +
            gamma_lpdf(steplength[t]| shape[n], rate[n]); 
        if(steplength[t]==0)
          lalpha_temp[n] = lalpha_temp[n] + log(1-mixp[n]); 
        if(angle[t] > (-pi()))  
          lalpha_temp[n] = lalpha_temp[n] + 
            von_mises_lpdf(angle[t]| loc[n], kappa[n]);
      }
    }  
    lalpha = lalpha_temp;
    if(t == Tlen || track_index[t+1]!=track_index[t])
      target+=log_sum_exp(lalpha);
  }
}
";

# ╔═╡ 873f6a12-416b-42da-8c6b-a8552178d718
begin
	# the book's initial values: sorted uniform(0, 0.5) step-length means
	mu_inits(n; seed = 1) = (rng = Xoshiro(seed); [(mu = sort(rand(rng, 2) .* 0.5),) for _ in 1:n])
	hmm_pars = ["mu", "sigma", "mixp", "xangle", "yangle", "tpm", "initial_dist"]
end;

# ╔═╡ 3c7bed97-88a7-4891-b855-edcac7ddca3b
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 89c53d0d-e071-48b2-a844-80a41c7041e4
if compare_stan
	using CmdStan
end

# ╔═╡ adf96c09-5a31-42de-a798-fb2639ebfa5c
if compare_stan
	res_hmm = compare_with_stan("shark_hmm_model", stan_hmm_model, hmm_data, draws_hmm;
		params = ["sigma"], seed = 1, init = mu_inits(4))
	cmp_hmm = insertcols!(compare_posteriors(relabel(draws_hmm)[1], relabel(DataFrame(res_hmm.fit))[1], hmm_pars),
		1, :model => "shark_hmm_model")
end

# ╔═╡ 5b9d50a5-acc5-4c66-ab20-729e423b8beb
if compare_stan
	res_cre = compare_with_stan("shark_hmm_cre", stan_hmm_cre, cre_data, post_cre; seed = 1,
		init = merge(init_cre, (randeff_tpm_raw = [zeros(length(track_names)) for _ in 1:2],)))
	sort(res_cre.comparison, order(:z; by = abs, rev = true))[1:20, :]
end

# ╔═╡ 01853696-59c1-4765-a2fc-f62c4084dc5f
if compare_stan
	stan_comparison = vcat(cmp_hmm, res_cre.comparison; cols = :union)
end

# ╔═╡ 12047bb9-74bb-457f-ae7a-d290b774564c
md"
###### Elapsed times in seconds: `dhmc_s` for the 4 DynamicHMC chains (run one after another; the first run of a model includes Julia's compilation), `stan_s` for the CmdStan run (chains in parallel), `stan_chains_s` Stan's own time of the chains, summed (the number to compare with `dhmc_s`), and `stan_compile_s` for compiling the Stan program.
"

# ╔═╡ 6ce0289b-dc1e-4e2b-977a-11bec9d8e53c
if compare_stan
	stan_timing = DataFrame([res_hmm.timing, res_cre.timing])
end

# ╔═╡ Cell order:
# ╠═d31e16d1-5a30-4c37-8d2c-beee38f8e440
# ╠═bce8a43c-ac24-4dd8-afae-bc7a785f1325
# ╠═62ed6cb1-8bbf-4864-b2ea-f52a4e7bd95f
# ╟─a07a3b25-dfe9-4d94-9684-8388e0c4e1cc
# ╟─8cb7f3cc-bdb7-4722-a687-b324aec10458
# ╠═6b7e9484-3be1-4ed9-b297-645e12d45660
# ╟─62d692a5-7b6d-4a6d-ab26-3cef682f059b
# ╠═5088dcb4-d3fe-4b7f-acd9-49a417b4ed1b
# ╟─91924efd-1a48-437c-881f-7ce9862a1236
# ╠═644ce92b-ca1a-4008-8329-009616ad8ab4
# ╠═a0bb18c8-a343-4157-a84f-f6e6d343f8d7
# ╟─8c82ad5d-7ef4-4e45-bc42-7aff2daa7d37
# ╟─503a1058-4402-4240-823d-b714d79c1e24
# ╠═eb969d15-5676-4e5f-b739-f35e346e9032
# ╠═0e5df3f2-24fd-45db-a40d-0816f969414a
# ╠═68bd296d-8b14-4636-9919-1765552e6417
# ╟─f129459e-51cc-46f4-9f5f-9f7bb683d6f4
# ╠═1d0bfcb9-f8b8-4a9f-9a69-f09d89ed93b2
# ╠═a5c878ef-fd7f-4e28-8dfb-108644d2ea29
# ╟─7e745659-196f-456d-82a6-8b451c01d407
# ╟─4e5df0d0-48aa-4e6a-b347-a188553ad659
# ╠═5c358f7b-ddb0-4a35-b617-f0d3210e8ce6
# ╠═609bebad-f034-4b36-a7f2-94352a7326a2
# ╠═c2d52b41-12cb-457d-b06f-917b6175c20d
# ╠═4092ecd3-3be9-46ca-9d18-f4d909808653
# ╟─86a90a72-27df-416b-b6f1-e1176ef0d66a
# ╠═45399714-48fd-461e-84ec-144ea7f81a5a
# ╟─8b1680f5-5726-4dea-bf5e-9d4765acde95
# ╟─21e80109-5816-4aaf-b9a7-b403617a3b74
# ╟─4d06677c-76e6-4481-9b3f-fbc221dd2beb
# ╠═81895b1e-34de-4be9-873c-f5db50329bc0
# ╠═2f81cd79-fbbf-4417-ad1a-d6b3246834ab
# ╠═873f6a12-416b-42da-8c6b-a8552178d718
# ╠═3c7bed97-88a7-4891-b855-edcac7ddca3b
# ╠═89c53d0d-e071-48b2-a844-80a41c7041e4
# ╠═adf96c09-5a31-42de-a798-fb2639ebfa5c
# ╠═5b9d50a5-acc5-4c66-ab20-729e423b8beb
# ╠═01853696-59c1-4765-a2fc-f62c4084dc5f
# ╟─12047bb9-74bb-457f-ae7a-d290b774564c
# ╠═6ce0289b-dc1e-4e2b-977a-11bec9d8e53c
