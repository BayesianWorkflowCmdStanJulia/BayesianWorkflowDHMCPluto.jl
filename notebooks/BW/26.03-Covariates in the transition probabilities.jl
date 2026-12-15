### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 246d9a46-2de8-4233-b387-3610b8ebfe31
using Pkg

# ╔═╡ 03807b13-936e-4c12-80d8-0f5137274670
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 190773ee-4960-43ad-9428-b3e6ee003f6f
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 8973ffc0-9cc7-4148-8498-6272f8fc2433
md" ## Chapter 26.4 - Model building with latent variables: covariates in the transition probabilities."

# ╔═╡ b7ae189a-7881-4897-a716-5e9bd0395a5e
md" ##### Set page layout for notebook."

# ╔═╡ 4070cd54-da36-4746-9563-0b7458a120ec
notebook_layout()

# ╔═╡ b15099f9-8d82-42ad-98b3-057d4ac9402a
md"""
The two-state HMM for the white shark movements is extended: the transition probabilities depend on chumming, sex and time of day. The Stan programs are translated to DynamicHMC.jl models; the Stan programs themselves run in the comparison section at the end.
"""

# ╔═╡ 69f5a8d3-ba1f-44e0-a01a-5585aaace308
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

# ╔═╡ e8e5bc75-d036-4968-82c3-759f74745695
md"
The forward algorithm and the state-dependent log densities, as in notebook 26.01 (see there for the details); `hmm_loglik` takes the log transition probabilities as a function of ``t``, so the same code serves the time-inhomogeneous models:
"

# ╔═╡ b21efff6-fc91-41ee-9ed0-9a11cde9da49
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

# ╔═╡ 166eeb36-2ee4-49ef-9244-2cc3f405049c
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

# ╔═╡ d4113aa6-0e8b-4bc4-a018-a31a88419160
md"
The covariate models have the same label switching as the basic HMM: with the book's initial values, 4 chains of the covariate model had ``\hat{R}`` of 1.7 for ``\mu`` and ``\beta`` in the CmdStan notebook, and one chain of the varying-intercept model got stuck in warmup. Here all chains start with the same labeling: at the relabeled posterior means of the basic HMM (fitted without generated quantities), with the intercepts at the logits of its off-diagonal transition probabilities and the other coefficients at 0.
"

# ╔═╡ 660f1098-c7ad-4efc-8e16-20b7252614d8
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

# ╔═╡ 74b39097-ae53-4590-b6f7-edc15e7d8f42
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

# ╔═╡ 576ed2c0-b79f-45b2-8f4b-08e0dbeb308e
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

# ╔═╡ 4b1c3fbe-69c4-4417-943a-aa6042cae841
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

# ╔═╡ 0b09728b-8b86-4e29-8128-6c646d1d6531
md"
### Covariates in the transition probabilities.

The off-diagonal transition probabilities get a multinomial logit link with an intercept, chum, male, ``\cos(2\pi t/1440)`` and ``\sin(2\pi t/1440)``, with ``t`` the minute of the day (local time). The book's code uses only `CDB == \"x\"` for chumming. The Stan program is the book's `step_turn_hmm_covariates.stan` (without generated quantities). In the DynamicHMC version the arrays `tpm`, `log_tpm` and `log_tpm_tr` of the Stan program are not stored: the log transition probabilities into time ``t`` are computed in the forward algorithm, as ``\log \omega_{12} = \eta_1 - \log(1 + e^{\eta_1})``, ``\log \omega_{11} = -\log(1 + e^{\eta_1})`` (and the same for row 2), with ``\eta_r`` = `beta[r] * covs[t]`. `beta` is a ``2 \times 5`` matrix (`as(Array, 2, 5)`), so its draws have Stan's names `beta.1.1`, …; 23 parameters, gradient with ForwardDiff.
"

# ╔═╡ aa57b49b-62c8-4faa-8651-b8d942a20377
md"""
###### The Stan program (`stan_hmm_cov`):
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
//   entries of initial state distribution (initial_dist)
//

data {
  int<lower=0> Nstates;
  int<lower=0> Tlen;
  array[Tlen] int track_index;
  
  vector[Tlen] steplength;
  vector[Tlen] angle;
  
  int nCovs;
  matrix[Tlen, nCovs+1] covs;

}

parameters {
  vector<lower=0>[Nstates] mu;
  vector<lower=0>[Nstates] sigma;
  vector<lower=0, upper=1>[Nstates] mixp;
  
  vector[Nstates] xangle;
  vector[Nstates] yangle;
  
  matrix[Nstates*(Nstates-1), nCovs+1] beta;
  simplex[Nstates] initial_dist;

}

transformed parameters{
  vector[Nstates] shape = mu .* mu ./(sigma .* sigma);
  vector[Nstates] rate = mu ./ (sigma .* sigma);
  vector[Nstates] loc;
  vector[Nstates] kappa;
  for(n in 1:Nstates){
    loc[n] = atan2(yangle[n], xangle[n]);
    kappa[n] = sqrt(xangle[n]*xangle[n] + yangle[n]*yangle[n]); 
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
  for(n in 1:(Nstates*(Nstates -1))){
    beta[n] ~ normal(0, 1);
  }


  // derive array of (log-)transition probabilities
  for(t in 1:Tlen){
    int betarow = 1;
    for(i in 1:Nstates){
      for(j in 1:Nstates){
        if(i == j){
          tpm[t,i,j] = 1;
        } else {
          tpm[t,i,j] = exp(beta[betarow]*to_vector(covs[t]));
          betarow = betarow + 1;
        }
      }
    }
    
    for(n in 1:Nstates){
      log_tpm[t][n] = log(tpm[t][n]/sum(tpm[t][n]));
    }
  }
  
  // transpose
  for(t in 1:Tlen){
    for(i in 1:Nstates){
      for(j in 1:Nstates){
        log_tpm_tr[t,j,i] = log_tpm[t,i,j];
      }
    }
  }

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

# ╔═╡ 0ddf6e62-13f3-4b4a-9b16-93770cc70b9f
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

# ╔═╡ 24bad5ca-bab5-4cae-80b6-1595a1b137e6
begin
	chum = [!ismissing(c) && c == "x" ? 1.0 : 0.0 for c in ws.CDB]
	male = [s[3] == 'M' ? 1.0 : 0.0 for s in ws.SharksexTrackNo]
	# intercept, chum, male, time of day
	covs = hcat(ones(nrow(ws)), chum, male, cos.(2π .* minute_of_day ./ 1440), sin.(2π .* minute_of_day ./ 1440))
	(chum = Int(sum(chum)), male = Int(sum(male)))
end

# ╔═╡ f06e0875-0c57-446d-958d-c06e2427be06
begin
	cov_data = (Nstates = 2, Tlen = nrow(ws), track_index, steplength, angle = turnangle, nCovs = 4, covs)
	m_hmm_cov = SharkHMMCov(cov_data)
	# Stan's initial values of `initial_dist` are random; here (0.5, 0.5)
	init_cov = merge(init_states, (beta = hcat(beta0, zeros(2, 4)), initial_dist = [0.5, 0.5]))
	r_cov = dhmc_sample(m_hmm_cov, t_hmm_cov; rng = Xoshiro(1), init = init_cov)
	post_cov = posterior_df(r_cov)
	filter(r -> startswith(r.parameters, "beta") || startswith(r.parameters, "mu."), dhmc_summary(r_cov))
end

# ╔═╡ 70d35c54-3d9d-42a7-b9db-427d1e7f66ef
tree_summary(r_cov)

# ╔═╡ 90e3fdf6-fb34-4abb-bf36-092b380b0792
md"
With chains started at the same labeling there is no label switching, and all ``\hat{R}`` are about 1. Row 1 of `beta` is the transition from state 1 (short steps) to state 2, row 2 the transition from state 2 to state 1; the columns are intercept, chum, male, cos and sin. Chumming makes a switch from state 2 to state 1 much more likely (``\beta_{2,2}`` about 2.3 in the CmdStan notebook) and a switch away from state 1 less likely (``\beta_{1,2}`` about -0.6). The book does not report these coefficients.
"

# ╔═╡ 9414fd12-655d-4c34-84d4-7a18856b27fb
md" ### Comparison with Stan.

###### The Stan programs, run with CmdStan.jl. Set `BWP_STAN=true` (and have a CmdStan installation) to run it. The basic HMM gets the book's initial values for ``\mu`` and is compared after relabeling both posteriors; the covariate model starts at `init_cov`, the initial values of the DynamicHMC chains (the CmdStan notebook computes them from its own fit of the basic HMM)."

# ╔═╡ ede910b5-2ff7-4383-b9ae-d2ef858445a7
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

# ╔═╡ 350005bb-344c-4842-8de5-36682ca5006f
stan_hmm_cov = "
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
//   entries of initial state distribution (initial_dist)
//

data {
  int<lower=0> Nstates;
  int<lower=0> Tlen;
  array[Tlen] int track_index;
  
  vector[Tlen] steplength;
  vector[Tlen] angle;
  
  int nCovs;
  matrix[Tlen, nCovs+1] covs;

}

parameters {
  vector<lower=0>[Nstates] mu;
  vector<lower=0>[Nstates] sigma;
  vector<lower=0, upper=1>[Nstates] mixp;
  
  vector[Nstates] xangle;
  vector[Nstates] yangle;
  
  matrix[Nstates*(Nstates-1), nCovs+1] beta;
  simplex[Nstates] initial_dist;

}

transformed parameters{
  vector[Nstates] shape = mu .* mu ./(sigma .* sigma);
  vector[Nstates] rate = mu ./ (sigma .* sigma);
  vector[Nstates] loc;
  vector[Nstates] kappa;
  for(n in 1:Nstates){
    loc[n] = atan2(yangle[n], xangle[n]);
    kappa[n] = sqrt(xangle[n]*xangle[n] + yangle[n]*yangle[n]); 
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
  for(n in 1:(Nstates*(Nstates -1))){
    beta[n] ~ normal(0, 1);
  }


  // derive array of (log-)transition probabilities
  for(t in 1:Tlen){
    int betarow = 1;
    for(i in 1:Nstates){
      for(j in 1:Nstates){
        if(i == j){
          tpm[t,i,j] = 1;
        } else {
          tpm[t,i,j] = exp(beta[betarow]*to_vector(covs[t]));
          betarow = betarow + 1;
        }
      }
    }
    
    for(n in 1:Nstates){
      log_tpm[t][n] = log(tpm[t][n]/sum(tpm[t][n]));
    }
  }
  
  // transpose
  for(t in 1:Tlen){
    for(i in 1:Nstates){
      for(j in 1:Nstates){
        log_tpm_tr[t,j,i] = log_tpm[t,i,j];
      }
    }
  }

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

# ╔═╡ 835d7431-e743-4782-a97f-321eca2bad67
begin
	# the book's initial values: sorted uniform(0, 0.5) step-length means
	mu_inits(n; seed = 1) = (rng = Xoshiro(seed); [(mu = sort(rand(rng, 2) .* 0.5),) for _ in 1:n])
	hmm_pars = ["mu", "sigma", "mixp", "xangle", "yangle", "tpm", "initial_dist"]
end;

# ╔═╡ 9f609bd7-0617-41e2-96c7-df32be3b3eab
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ c4bf1bb1-fd57-462f-9ff7-1954f8ad3fd7
if compare_stan
	using CmdStan
end

# ╔═╡ 9bb9225e-0691-437d-8044-bc1c2c9cdfca
if compare_stan
	res_hmm = compare_with_stan("shark_hmm_model", stan_hmm_model, hmm_data, draws_hmm;
		params = ["sigma"], seed = 1, init = mu_inits(4))
	cmp_hmm = insertcols!(compare_posteriors(relabel(draws_hmm)[1], relabel(DataFrame(res_hmm.fit))[1], hmm_pars),
		1, :model => "shark_hmm_model")
end

# ╔═╡ a876333c-be14-4ff6-9cc2-3d142e1172a4
if compare_stan
	res_cov = compare_with_stan("shark_hmm_cov", stan_hmm_cov, cov_data, post_cov; seed = 1, init = init_cov)
	res_cov.comparison
end

# ╔═╡ fae72b58-6897-4f46-b85a-28292277b989
if compare_stan
	stan_comparison = vcat(cmp_hmm, res_cov.comparison; cols = :union)
end

# ╔═╡ 8db047bc-8765-4a39-8699-6b6aaacb185f
md"
###### Elapsed times in seconds: `dhmc_s` for the 4 DynamicHMC chains (run one after another; the first run of a model includes Julia's compilation), `stan_s` for the CmdStan run (chains in parallel), `stan_chains_s` Stan's own time of the chains, summed (the number to compare with `dhmc_s`), and `stan_compile_s` for compiling the Stan program.
"

# ╔═╡ 1b0febbc-7d6b-483d-8774-a8fde8b0d0ae
if compare_stan
	stan_timing = DataFrame([res_hmm.timing, res_cov.timing])
end

# ╔═╡ Cell order:
# ╠═246d9a46-2de8-4233-b387-3610b8ebfe31
# ╠═03807b13-936e-4c12-80d8-0f5137274670
# ╠═190773ee-4960-43ad-9428-b3e6ee003f6f
# ╟─8973ffc0-9cc7-4148-8498-6272f8fc2433
# ╟─b7ae189a-7881-4897-a716-5e9bd0395a5e
# ╠═4070cd54-da36-4746-9563-0b7458a120ec
# ╟─b15099f9-8d82-42ad-98b3-057d4ac9402a
# ╠═69f5a8d3-ba1f-44e0-a01a-5585aaace308
# ╟─e8e5bc75-d036-4968-82c3-759f74745695
# ╠═b21efff6-fc91-41ee-9ed0-9a11cde9da49
# ╠═166eeb36-2ee4-49ef-9244-2cc3f405049c
# ╟─d4113aa6-0e8b-4bc4-a018-a31a88419160
# ╟─660f1098-c7ad-4efc-8e16-20b7252614d8
# ╠═74b39097-ae53-4590-b6f7-edc15e7d8f42
# ╠═576ed2c0-b79f-45b2-8f4b-08e0dbeb308e
# ╠═4b1c3fbe-69c4-4417-943a-aa6042cae841
# ╟─0b09728b-8b86-4e29-8128-6c646d1d6531
# ╟─aa57b49b-62c8-4faa-8651-b8d942a20377
# ╠═0ddf6e62-13f3-4b4a-9b16-93770cc70b9f
# ╠═24bad5ca-bab5-4cae-80b6-1595a1b137e6
# ╠═f06e0875-0c57-446d-958d-c06e2427be06
# ╠═70d35c54-3d9d-42a7-b9db-427d1e7f66ef
# ╟─90e3fdf6-fb34-4abb-bf36-092b380b0792
# ╟─9414fd12-655d-4c34-84d4-7a18856b27fb
# ╠═ede910b5-2ff7-4383-b9ae-d2ef858445a7
# ╠═350005bb-344c-4842-8de5-36682ca5006f
# ╠═835d7431-e743-4782-a97f-321eca2bad67
# ╠═9f609bd7-0617-41e2-96c7-df32be3b3eab
# ╠═c4bf1bb1-fd57-462f-9ff7-1954f8ad3fd7
# ╠═9bb9225e-0691-437d-8044-bc1c2c9cdfca
# ╠═a876333c-be14-4ff6-9cc2-3d142e1172a4
# ╠═fae72b58-6897-4f46-b85a-28292277b989
# ╟─8db047bc-8765-4a39-8699-6b6aaacb185f
# ╠═1b0febbc-7d6b-483d-8774-a8fde8b0d0ae
