### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 4444201d-8219-4546-971e-1434fc902e0f
using Pkg

# ╔═╡ de9a207c-dc95-4cd4-86dd-1dda77c4bd16
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ cc549a00-1a0b-44f3-9fd4-16e1093cbdbf
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ ae744fa5-1930-4c1d-a6ed-5760d2681345
md" ## Chapter 26.3-26.4 - Model building with latent variables: state decoding and model checking."

# ╔═╡ de44c696-afe5-4036-8f14-53184be4c77e
md" ##### Set page layout for notebook."

# ╔═╡ 6d9a818f-fe99-4b5f-a1a3-4eda34caf8a5
notebook_layout()

# ╔═╡ b92b9361-830d-4343-a18f-3ad4605436c4
md"""
The two-state HMM of notebook 26.01 is refitted and relabeled. The generated quantities give local state probabilities (forward-backward algorithm), state sequences (forward-filtering backward-sampling) and forecast pseudo-residuals. The extensions of Section 26.4 are in notebooks 26.03 and 26.04. The Stan program is translated to a DynamicHMC.jl model, and its generated quantities to Julia code run on the draws; the Stan program itself runs in the comparison section at the end.
"""

# ╔═╡ 2d1b4029-6aa3-4633-ae25-eb0c51fe3900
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

# ╔═╡ cd65a7d8-c7e9-478a-950c-0f1f7cf7f174
md"
The forward algorithm and the state-dependent log densities, as in notebook 26.01 (see there for the details):
"

# ╔═╡ 7fb4dcdc-b6c7-4d6d-9fb8-a4ff632a0fb8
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

# ╔═╡ a41efab7-529b-4f63-8d3a-c357c44de778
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

# ╔═╡ dcd31923-f5e1-467f-b8d5-1b73260c4413
md"""
###### The Stan program (`stan_hmm`, the book's `step_turn_hmm.stan`; only `state1_prob`, `state_sequence`, `pseudo_residuals` and `llike` are saved, the forward and backward variables are local):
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


generated quantities {
  // only these are saved; the forward and backward variables stay local
  vector[Tlen] state1_prob;
  array[Tlen] int state_sequence;
  vector[Tlen] pseudo_residuals;
  array[Ntracks] real llike;
  {
    array[Tlen] vector[Nstates] state_probs;
  
    array[Tlen] vector[Nstates] lalpha_mat;
    array[Tlen] vector[Nstates] lbeta_mat;
    array[Nstates] vector[Nstates] log_tpm_tr;
    array[Nstates] vector[Nstates] log_tpm;
    vector[Nstates] ps_temp;
    
    vector[Nstates] lbeta_temp;
    vector[Nstates] ffbs_prob_unnorm;
    vector[Nstates] ffbs_prob_norm;
    
    // log/transpose tpm
    for(i in 1:Nstates){
      for(j in 1:Nstates){ 
        log_tpm_tr[j,i] = log(tpm[i,j]);
        log_tpm[i,j] = log(tpm[i,j]);
      }
    }
    
    // forward-backward algorithm for local state decoding
    for(n in 1:Nstates){
      lalpha_mat[1,n] = log(initial_dist[n]);
      if(steplength[1] > 0)
        lalpha_mat[1,n] = lalpha_mat[1,n] + log(mixp[n]) +
          gamma_lpdf(steplength[1]| shape[n], rate[n]);
      if(steplength[1]==0)
        lalpha_mat[1,n] = lalpha_mat[1,n] + log(1-mixp[n]); 
      if(angle[1] > (-pi())) 
        lalpha_mat[1,n] = lalpha_mat[1,n] + von_mises_lpdf(angle[1] | loc[n], kappa[n]);
    }
    
    for(t in 2:Tlen){
      if(track_index[t]!=track_index[t-1]){
        for(n in 1:Nstates){
          lalpha_mat[t,n] = log(initial_dist[n]);
          if(steplength[t]>0)
            lalpha_mat[t,n] = lalpha_mat[t,n] + log(mixp[n]) +
              gamma_lpdf(steplength[t]| shape[n], rate[n]); 
          if(steplength[t]==0)
            lalpha_mat[t,n] = lalpha_mat[t,n] + log(1-mixp[n]); 
          if(angle[t] > (-pi()))  
            lalpha_mat[t,n] = lalpha_mat[t,n] + 
              von_mises_lpdf(angle[t]| loc[n], kappa[n]);
        }
      } else {      
        for(n in 1:Nstates){
          lalpha_mat[t,n] = log_sum_exp(to_vector(log_tpm_tr[n]) + lalpha_mat[t-1]); 
          if(steplength[t]>0)
            lalpha_mat[t,n] = lalpha_mat[t,n] + log(mixp[n]) +
              gamma_lpdf(steplength[t]| shape[n], rate[n]); 
          if(steplength[t]==0)
            lalpha_mat[t,n] = lalpha_mat[t,n] + log(1-mixp[n]); 
          if(angle[t] > (-pi()))  
            lalpha_mat[t,n] = lalpha_mat[t,n] + 
              von_mises_lpdf(angle[t]| loc[n], kappa[n]);
        }
      }
      if(t == Tlen || track_index[t+1]!=track_index[t])
        llike[track_index[t]]=log_sum_exp(lalpha_mat[t]);
    }
  
    lbeta_mat[Tlen] = rep_vector(0, Nstates);
  
    for(tt in 1:(Tlen-1)) {
      if(track_index[Tlen - tt+1]!=track_index[Tlen - tt]){
        lbeta_mat[Tlen-tt] = rep_vector(0, Nstates);
      } else{
        for(n in 1:Nstates){
          for(m in 1:Nstates){
            lbeta_temp[m] = log_tpm[n,m]; 
            if(steplength[Tlen-tt+1]>0)
              lbeta_temp[m] = lbeta_temp[m] + log(mixp[m]) +
                gamma_lpdf(steplength[Tlen-tt+1]| shape[m], rate[m]); 
            if(steplength[Tlen-tt+1]==0)
              lbeta_temp[m] = lbeta_temp[m] + log(1-mixp[m]); 
            if(angle[Tlen-tt+1] > (-pi()))  
              lbeta_temp[m] = lbeta_temp[m] + 
                von_mises_lpdf(angle[Tlen-tt+1]| loc[m], kappa[m]);
          }
          lbeta_mat[Tlen-tt,n] = log_sum_exp(lbeta_temp + lbeta_mat[Tlen-tt+1]); 
        }
      }
    }
    
    for(t in 1:Tlen){
      for(n in 1:Nstates){
        state_probs[t,n] = exp(lalpha_mat[t,n] + lbeta_mat[t,n] - llike[track_index[t]]);
      }
    }
    
    // forward-filtering backward-sampling for state sequence samples
    int t_star; 
    state_sequence[Tlen] = categorical_rng(state_probs[Tlen]);
    for(t in 1:(Tlen-1)) {
      t_star = Tlen - t;
      if(track_index[t_star]!=track_index[t_star +1]) {
        state_sequence[t_star] = categorical_rng(state_probs[t_star]);
      } else {
        ffbs_prob_unnorm = exp(log_tpm_tr[state_sequence[t_star+1]] + 
          lalpha_mat[t_star]);
        ffbs_prob_norm = ffbs_prob_unnorm/sum(ffbs_prob_unnorm);
        state_sequence[t_star] = categorical_rng(ffbs_prob_norm);
      }
    }
    
    // forecast pseudo-residuals
    for(tt in 1:Tlen) {
      if(tt == 1 || track_index[tt] != track_index[tt-1] || steplength[tt] < 0){
        pseudo_residuals[tt] =  0;      
      } else {
        for(n in 1:Nstates){
            ps_temp[n] = log_sum_exp(to_vector(log_tpm_tr[n]) + lalpha_mat[tt-1]);
          if(steplength[tt]>0)
            ps_temp[n] = ps_temp[n] + bernoulli_lcdf(1 | mixp[n]) + 
              gamma_lcdf(steplength[tt]| shape[n], rate[n]); 
          if(steplength[tt]==0)
            ps_temp[n] = ps_temp[n] + bernoulli_lcdf(0 | mixp[n]);  
          if(angle[tt] > (-pi()))  
            ps_temp[n] = ps_temp[n] + 
                von_mises_lcdf(angle[tt]| loc[n], kappa[n]);
   
        }
          pseudo_residuals[tt] = inv_Phi(exp(log_sum_exp(ps_temp) - 
                                         log_sum_exp(lalpha_mat[tt-1])));
      }
    }
    
  
    state1_prob = to_vector(state_probs[:, 1]);
  }
}
```
###### The DynamicHMC model of the `model` block, as in notebook 26.01 (`tpm1` and `tpm2` are the rows of `tpm`); the `generated quantities` are computed from the draws below (`hmm_generated`):
"""

# ╔═╡ 05805965-8d83-481b-845b-789749ddf141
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

# ╔═╡ 3f140499-1eee-4bc8-8953-68876f45eefb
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

# ╔═╡ 2ca34260-9993-4cd6-bf89-4b7ade1a9af4
begin
	r_hmm = dhmc_sample_inits(m_hmm, t_hmm, hmm_inits(t_hmm, 4); rng = Xoshiro(3))
	draws_hmm = hmm_draws(r_hmm, m_hmm)
	post_hmm, swapped = relabel(draws_hmm)
	by_chain(d, v) = reduce(hcat, [d[d.chain .== c, v] for c in sort(unique(d.chain))])
	interval(x) = round.((mean(x), quantile(x, 0.025), quantile(x, 0.975)); digits = 3)
	(swapped_draws_per_chain = [sum(swapped[draws_hmm.chain .== c]) for c in 1:4],
		rhat_mu = [rhat(by_chain(post_hmm, "mu.$k")) for k in 1:2])
end

# ╔═╡ 42a0cc48-f63e-44ee-966c-d6b1737a73e8
md"
#### The generated quantities.

Stan's `generated quantities` block, in Julia: the forward and backward variables, the local state probabilities, a state sequence by forward-filtering backward-sampling, and the forecast pseudo-residuals, for one draw. As in the CmdStan notebook, every 4th draw is used (1000 draws). They are computed from the relabeled draws, so state 1 is the state with the shorter steps in every draw (the CmdStan notebook relabels `state1_prob` and `state_sequence` afterwards). The pseudo-residuals follow the Stan program, including its use of `gamma_lcdf` without the factor `mixp` for positive steps. Stan's `von_mises_cdf` is the integral of the density from ``-\pi``; `von_mises_cdf` below computes it from the cdf of Distributions.jl's `VonMises`, whose support is centered at its location.
"

# ╔═╡ d782b242-3a87-4399-9c24-975650c97b75
begin
	# Stan's von_mises_cdf(x | loc, kappa) on (-π, π): the integral of the density from -π
	function von_mises_cdf(x, loc, kappa)
		d = VonMises(0.0, kappa)
		H(u) = floor((u + π) / 2π) + cdf(d, mod(u + π, 2π) - π)
		H(x - loc) - H(-π - loc)
	end
	# The generated quantities of `stan_hmm` for one draw `p` (a row of the relabeled draws)
	function hmm_generated(d::SharkData, steplength, angle, p, rng)
		T = length(d.first)
		mu, sigma, mixp = [p["mu.1"], p["mu.2"]], [p["sigma.1"], p["sigma.2"]], [p["mixp.1"], p["mixp.2"]]
		xangle, yangle = [p["xangle.1"], p["xangle.2"]], [p["yangle.1"], p["yangle.2"]]
		ltpm = log.([p["tpm.1.1"] p["tpm.1.2"]; p["tpm.2.1"] p["tpm.2.2"]])
		lδ = log.([p["initial_dist.1"], p["initial_dist.2"]])
		e = [Emission(mu[k], sigma[k], mixp[k], xangle[k], yangle[k]) for k in 1:2]
		E = [emission(d, e[k], t) for t in 1:T, k in 1:2]
		# forward variables and the log likelihood of each track
		la = similar(E)
		llike = fill(NaN, maximum(d.track))
		for t in 1:T
			for n in 1:2
				la[t, n] = d.first[t] ? lδ[n] + E[t, n] : lse(ltpm[1, n] + la[t - 1, 1], ltpm[2, n] + la[t - 1, 2]) + E[t, n]
			end
			d.last[t] && (llike[d.track[t]] = lse(la[t, 1], la[t, 2]))
		end
		# backward variables
		lb = zeros(T, 2)
		for t in (T - 1):-1:1
			d.first[t + 1] && continue
			for n in 1:2
				lb[t, n] = lse(ltpm[n, 1] + E[t + 1, 1] + lb[t + 1, 1], ltpm[n, 2] + E[t + 1, 2] + lb[t + 1, 2])
			end
		end
		sp(t, n) = exp(la[t, n] + lb[t, n] - llike[d.track[t]])
		state1_prob = [sp(t, 1) for t in 1:T]
		# forward-filtering backward-sampling
		draw(p1, p2) = rand(rng) * (p1 + p2) < p1 ? 1 : 2
		state_sequence = zeros(Int, T)
		state_sequence[T] = draw(sp(T, 1), sp(T, 2))
		for t in (T - 1):-1:1
			if d.first[t + 1]
				state_sequence[t] = draw(sp(t, 1), sp(t, 2))
			else
				l1, l2 = ltpm[1, state_sequence[t + 1]] + la[t, 1], ltpm[2, state_sequence[t + 1]] + la[t, 2]
				state_sequence[t] = draw(1.0, exp(l2 - l1))
			end
		end
		# forecast pseudo-residuals
		shape, rate = mu .^ 2 ./ sigma .^ 2, mu ./ sigma .^ 2
		loc, kappa = atan.(yangle, xangle), hypot.(xangle, yangle)
		pseudo_residuals = zeros(T)
		for t in 1:T
			(d.first[t] || steplength[t] < 0) && continue
			ps = map(1:2) do n
				v = lse(ltpm[1, n] + la[t - 1, 1], ltpm[2, n] + la[t - 1, 2])
				d.pos[t] && (v += logcdf(Gamma(shape[n], 1 / rate[n]), steplength[t]))
				d.zero[t] && (v += log1p(-mixp[n]))
				d.ang[t] && (v += log(von_mises_cdf(angle[t], loc[n], kappa[n])))
				v
			end
			pseudo_residuals[t] = quantile(Normal(), min(1.0, exp(lse(ps[1], ps[2]) - lse(la[t - 1, 1], la[t - 1, 2]))))
		end
		(; state1_prob, state_sequence, pseudo_residuals, llike)
	end
end;

# ╔═╡ 00c644a5-a0e1-4bc9-9b72-77d572f21ca7
begin
	# every 4th draw, as the CmdStan notebook (thin = 4)
	post_thin = post_hmm[1:4:end, :]
	gq = let rng = Xoshiro(26), d = SharkData(hmm_data)
		[hmm_generated(d, steplength, turnangle, p, rng) for p in eachrow(post_thin)]
	end
	state1_prob = permutedims(reduce(hcat, [g.state1_prob for g in gq]))
	state_sequence = permutedims(reduce(hcat, [g.state_sequence for g in gq]))
	pseudo_residuals = permutedims(reduce(hcat, [g.pseudo_residuals for g in gq]))
	size(state1_prob)
end

# ╔═╡ 8aec96c6-417d-40db-a4ea-d1a664fd82a6
md" ### 26.3 State decoding."

# ╔═╡ 155dfb84-3449-4b2d-af76-235b0bbe148d
let
	f = Figure(; size = (1000, 750))
	for (i, tr) in enumerate(["WSF1 T1", "WSF1 T10"])
		idx = findall(==(tr), ws.SharksexTrackNo)
		P = state1_prob[:, idx]
		pm = vec(mean(P; dims = 1))
		ok = findall(t -> !ismissing(ws.Lat[t]), idx)
		ax = Axis(f[1, i]; title = tr, xlabel = "Longitude", ylabel = "Latitude", limits = ((19.415, 19.445), (-34.665, -34.615)))
		lines!(ax, ws.Long[idx[ok]], ws.Lat[idx[ok]]; color = :lightgrey)
		sc = scatter!(ax, ws.Long[idx[ok]], ws.Lat[idx[ok]]; color = pm[ok], colormap = :viridis, colorrange = (0, 1), markersize = 8)
		i == 2 && Colorbar(f[1, 3], sc; label = "State 1 probability")
		h = minute_of_day[idx] ./ 60
		ax2 = Axis(f[2, i]; xlabel = "Time (hours)", ylabel = "State 1 probability", limits = (nothing, (-0.02, 1.02)))
		band!(ax2, h, vec(mapslices(x -> quantile(x, 0.025), P; dims = 1)), vec(mapslices(x -> quantile(x, 0.975), P; dims = 1));
			color = (:steelblue, 0.4))
		lines!(ax2, h, pm; color = :black)
	end
	f
end

# ╔═╡ ff48a180-ca3f-42d8-8b83-47e3de2dfd49
md"
Figure 26.6: positions colored by the posterior mean of ``\Pr(z_t = 1 \mid y)``, and those probabilities over time with 95% intervals.
"

# ╔═╡ 4fd335ad-7111-4717-9420-62694103d77f
md" ### 26.4 Model checking, expansion, and conclusions."

# ╔═╡ f1caa175-ef84-4d18-a29e-98822f7b8219
let
	S = state_sequence
	w1 = mean(S .== 1)          # fraction of observations in state 1
	w = [w1, 1 - w1]
	pm(v) = mean(post_thin[:, v])
	f = Figure(; size = (1000, 400))
	ax1 = Axis(f[1, 1]; title = "Step length state-dependent distributions", xlabel = "Step length (km)", ylabel = "density")
	hist!(ax1, filter(>(0), steplength); bins = 80, normalization = :pdf, color = (:grey, 0.5))
	x = range(0.001, 1; length = 300)
	g = [w[k] .* pm("mixp.$k") .* pdf.(Gamma(pm("shape.$k"), 1 / pm("rate.$k")), x) for k in 1:2]
	lines!(ax1, x, g[1]; color = :orange, label = "state 1")
	lines!(ax1, x, g[2]; color = :steelblue, label = "state 2")
	lines!(ax1, x, g[1] .+ g[2]; color = :black, linestyle = :dash, label = "marginal")
	axislegend(ax1)
	ax2 = Axis(f[1, 2]; title = "Turning angle state-dependent distributions", xlabel = "Turning angle (radians)", ylabel = "density")
	hist!(ax2, filter(>(-π), turnangle); bins = 50, normalization = :pdf, color = (:grey, 0.5))
	a = range(-π, π; length = 300)
	v = [w[k] .* pdf.(VonMises(pm("loc.$k"), pm("kappa.$k")), a) for k in 1:2]
	lines!(ax2, a, v[1]; color = :orange)
	lines!(ax2, a, v[2]; color = :steelblue)
	lines!(ax2, a, v[1] .+ v[2]; color = :black, linestyle = :dash)
	(f, state_weights = round.(w; digits = 3))
end

# ╔═╡ 7112b1cc-2ce8-4e8c-a275-9d98ec387cf6
md"
Figure 26.7: the state-dependent distributions at the posterior means, weighted by the fraction of observations in each state in the sampled state sequences. The zero step lengths (point mass ``1 - p_k``) are not shown.
"

# ╔═╡ 6d4e7a20-f603-4270-a7f8-e21e1db4821f
let
	r = vec(mean(pseudo_residuals; dims = 1))
	r = r[(r .!= 0) .& isfinite.(r)]
	n = length(r)
	f = Figure(; size = (500, 450))
	ax = Axis(f[1, 1]; title = "Quantile-quantile plot", xlabel = "Theoretical quantiles", ylabel = "Sample quantiles")
	scatter!(ax, quantile.(Normal(), ((1:n) .- 0.5) ./ n), sort(r); color = :black, markersize = 4)
	ablines!(ax, 0, 1; color = :red)
	(f, n = n, sd = std(r))
end

# ╔═╡ 76f37022-63e4-414d-bb25-7eb9584712e5
md"
Figure 26.8: forecast pseudo-residuals at the posterior means (as in the book's code, the posterior means of the residuals of each draw; the first observation of each track and missing step lengths are left out).
"

# ╔═╡ 1af9a85d-52df-4c71-a4ee-709622892f54
let
	idx = findall(==("WSF1 T1"), ws.SharksexTrackNo)
	S = state_sequence[:, idx]
	decoded = vec(mean(S .== 1; dims = 2))
	# posterior predictive state sequences from the initial distribution and transition matrix
	rng = Xoshiro(26)
	simulated = map(1:nrow(post_thin)) do s
		d = post_thin[s, :]
		δ = [d["initial_dist.1"], d["initial_dist.2"]]
		ω = [d["tpm.1.1"] d["tpm.1.2"]; d["tpm.2.1"] d["tpm.2.2"]]
		z = rand(rng) < δ[1] ? 1 : 2
		n1 = z == 1
		for t in 2:length(idx)
			z = rand(rng) < ω[z, 1] ? 1 : 2
			n1 += z == 1
		end
		n1 / length(idx)
	end
	chum = [!ismissing(c) && c == "x" for c in ws.CDB[idx]]
	f = Figure(; size = (700, 400))
	ax = Axis(f[1, 1]; xlabel = "Proportion of state 1 observations", ylabel = "Count", title = "WSF1 T1 ($(length(idx)) observations)")
	hist!(ax, decoded; bins = 0:0.02:1, color = (:black, 0.6), label = "State decodings")
	hist!(ax, simulated; bins = 0:0.02:1, color = (:blue, 0.4), label = "Posterior predictive simulations")
	vlines!(ax, 1 - mean(chum); color = :red, label = "No chum")
	axislegend(ax; position = :lt)
	(f, chum = sum(chum), state1_when_chum = round(mean(S[:, chum] .== 1); digits = 3),
		state1_without_chum = round(mean(S[:, .!chum] .== 1); digits = 3))
end

# ╔═╡ 3927b987-3f31-4947-a099-09384af26f7e
md"
Figure 26.9 for the first track: the proportion of state-1 observations in the sampled state sequences, in sequences simulated from the fitted Markov chain, and the proportion of observations without chumming. The simulations are much more variable than the decodings. In this track almost all observations with chumming nearby are decoded as state 1 (area-restricted movement), against about 57% of the others in the CmdStan notebook; notebook 26.03 models this with covariates in the transition probabilities.
"

# ╔═╡ a5b2aaea-9f0e-44b0-88b7-0bb316240fa1
md" ### Comparison with Stan.

###### The Stan program, run with CmdStan.jl with the same data and initial values for ``\mu`` (every 4th draw kept). Set `BWP_STAN=true` (and have a CmdStan installation) to run it. Both posteriors are relabeled before the comparison. The generated quantities are compared below the parameters."

# ╔═╡ a54d31d7-ec9f-4c98-a4bc-7c45628641c5
stan_hmm = "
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


generated quantities {
  // only these are saved; the forward and backward variables stay local
  vector[Tlen] state1_prob;
  array[Tlen] int state_sequence;
  vector[Tlen] pseudo_residuals;
  array[Ntracks] real llike;
  {
    array[Tlen] vector[Nstates] state_probs;
  
    array[Tlen] vector[Nstates] lalpha_mat;
    array[Tlen] vector[Nstates] lbeta_mat;
    array[Nstates] vector[Nstates] log_tpm_tr;
    array[Nstates] vector[Nstates] log_tpm;
    vector[Nstates] ps_temp;
    
    vector[Nstates] lbeta_temp;
    vector[Nstates] ffbs_prob_unnorm;
    vector[Nstates] ffbs_prob_norm;
    
    // log/transpose tpm
    for(i in 1:Nstates){
      for(j in 1:Nstates){ 
        log_tpm_tr[j,i] = log(tpm[i,j]);
        log_tpm[i,j] = log(tpm[i,j]);
      }
    }
    
    // forward-backward algorithm for local state decoding
    for(n in 1:Nstates){
      lalpha_mat[1,n] = log(initial_dist[n]);
      if(steplength[1] > 0)
        lalpha_mat[1,n] = lalpha_mat[1,n] + log(mixp[n]) +
          gamma_lpdf(steplength[1]| shape[n], rate[n]);
      if(steplength[1]==0)
        lalpha_mat[1,n] = lalpha_mat[1,n] + log(1-mixp[n]); 
      if(angle[1] > (-pi())) 
        lalpha_mat[1,n] = lalpha_mat[1,n] + von_mises_lpdf(angle[1] | loc[n], kappa[n]);
    }
    
    for(t in 2:Tlen){
      if(track_index[t]!=track_index[t-1]){
        for(n in 1:Nstates){
          lalpha_mat[t,n] = log(initial_dist[n]);
          if(steplength[t]>0)
            lalpha_mat[t,n] = lalpha_mat[t,n] + log(mixp[n]) +
              gamma_lpdf(steplength[t]| shape[n], rate[n]); 
          if(steplength[t]==0)
            lalpha_mat[t,n] = lalpha_mat[t,n] + log(1-mixp[n]); 
          if(angle[t] > (-pi()))  
            lalpha_mat[t,n] = lalpha_mat[t,n] + 
              von_mises_lpdf(angle[t]| loc[n], kappa[n]);
        }
      } else {      
        for(n in 1:Nstates){
          lalpha_mat[t,n] = log_sum_exp(to_vector(log_tpm_tr[n]) + lalpha_mat[t-1]); 
          if(steplength[t]>0)
            lalpha_mat[t,n] = lalpha_mat[t,n] + log(mixp[n]) +
              gamma_lpdf(steplength[t]| shape[n], rate[n]); 
          if(steplength[t]==0)
            lalpha_mat[t,n] = lalpha_mat[t,n] + log(1-mixp[n]); 
          if(angle[t] > (-pi()))  
            lalpha_mat[t,n] = lalpha_mat[t,n] + 
              von_mises_lpdf(angle[t]| loc[n], kappa[n]);
        }
      }
      if(t == Tlen || track_index[t+1]!=track_index[t])
        llike[track_index[t]]=log_sum_exp(lalpha_mat[t]);
    }
  
    lbeta_mat[Tlen] = rep_vector(0, Nstates);
  
    for(tt in 1:(Tlen-1)) {
      if(track_index[Tlen - tt+1]!=track_index[Tlen - tt]){
        lbeta_mat[Tlen-tt] = rep_vector(0, Nstates);
      } else{
        for(n in 1:Nstates){
          for(m in 1:Nstates){
            lbeta_temp[m] = log_tpm[n,m]; 
            if(steplength[Tlen-tt+1]>0)
              lbeta_temp[m] = lbeta_temp[m] + log(mixp[m]) +
                gamma_lpdf(steplength[Tlen-tt+1]| shape[m], rate[m]); 
            if(steplength[Tlen-tt+1]==0)
              lbeta_temp[m] = lbeta_temp[m] + log(1-mixp[m]); 
            if(angle[Tlen-tt+1] > (-pi()))  
              lbeta_temp[m] = lbeta_temp[m] + 
                von_mises_lpdf(angle[Tlen-tt+1]| loc[m], kappa[m]);
          }
          lbeta_mat[Tlen-tt,n] = log_sum_exp(lbeta_temp + lbeta_mat[Tlen-tt+1]); 
        }
      }
    }
    
    for(t in 1:Tlen){
      for(n in 1:Nstates){
        state_probs[t,n] = exp(lalpha_mat[t,n] + lbeta_mat[t,n] - llike[track_index[t]]);
      }
    }
    
    // forward-filtering backward-sampling for state sequence samples
    int t_star; 
    state_sequence[Tlen] = categorical_rng(state_probs[Tlen]);
    for(t in 1:(Tlen-1)) {
      t_star = Tlen - t;
      if(track_index[t_star]!=track_index[t_star +1]) {
        state_sequence[t_star] = categorical_rng(state_probs[t_star]);
      } else {
        ffbs_prob_unnorm = exp(log_tpm_tr[state_sequence[t_star+1]] + 
          lalpha_mat[t_star]);
        ffbs_prob_norm = ffbs_prob_unnorm/sum(ffbs_prob_unnorm);
        state_sequence[t_star] = categorical_rng(ffbs_prob_norm);
      }
    }
    
    // forecast pseudo-residuals
    for(tt in 1:Tlen) {
      if(tt == 1 || track_index[tt] != track_index[tt-1] || steplength[tt] < 0){
        pseudo_residuals[tt] =  0;      
      } else {
        for(n in 1:Nstates){
            ps_temp[n] = log_sum_exp(to_vector(log_tpm_tr[n]) + lalpha_mat[tt-1]);
          if(steplength[tt]>0)
            ps_temp[n] = ps_temp[n] + bernoulli_lcdf(1 | mixp[n]) + 
              gamma_lcdf(steplength[tt]| shape[n], rate[n]); 
          if(steplength[tt]==0)
            ps_temp[n] = ps_temp[n] + bernoulli_lcdf(0 | mixp[n]);  
          if(angle[tt] > (-pi()))  
            ps_temp[n] = ps_temp[n] + 
                von_mises_lcdf(angle[tt]| loc[n], kappa[n]);
   
        }
          pseudo_residuals[tt] = inv_Phi(exp(log_sum_exp(ps_temp) - 
                                         log_sum_exp(lalpha_mat[tt-1])));
      }
    }
    
  
    state1_prob = to_vector(state_probs[:, 1]);
  }
}
";

# ╔═╡ 854d7802-4c5b-4029-a6ee-7fd4db01b235
begin
	# the book's initial values: sorted uniform(0, 0.5) step-length means
	mu_inits(n; seed = 1) = (rng = Xoshiro(seed); [(mu = sort(rand(rng, 2) .* 0.5),) for _ in 1:n])
	hmm_pars = ["mu", "sigma", "mixp", "xangle", "yangle", "tpm", "initial_dist"]
end;

# ╔═╡ 40238800-fc97-43e3-a9e9-d4ff0d9d9d6f
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 5bb32b8f-ed39-47ed-9b72-2efee12dedb0
if compare_stan
	using CmdStan
end

# ╔═╡ 8177d77f-d3b4-4629-97b2-a8f578cc797e
if compare_stan
	res_hmm = compare_with_stan("shark_hmm", stan_hmm, hmm_data, draws_hmm;
		params = ["sigma"], method = Sample(; num_samples = 1000, thin = 4), seed = 1, init = mu_inits(4))
	stan_post = relabel(DataFrame(res_hmm.fit))[1]
	cmp_hmm = insertcols!(compare_posteriors(post_hmm, stan_post, hmm_pars), 1, :model => "shark_hmm")
end

# ╔═╡ 32c484c5-2f58-4749-ba65-94ebb738906d
if compare_stan
	gq_comparison = let T = size(state1_prob, 2)
		P = Matrix(stan_post[:, ["state1_prob.$t" for t in 1:T]])
		S = Matrix(stan_post[:, ["state_sequence.$t" for t in 1:T]])
		R = vec(mean(Matrix(stan_post[:, ["pseudo_residuals.$t" for t in 1:T]]); dims = 1))
		r = vec(mean(pseudo_residuals; dims = 1))
		ok = (R .!= 0) .& isfinite.(R) .& (r .!= 0) .& isfinite.(r)
		(max_abs_diff_state1_prob_means = maximum(abs.(vec(mean(P; dims = 1)) .- vec(mean(state1_prob; dims = 1)))),
			state1_fraction = (dhmc = mean(state_sequence .== 1), stan = mean(S .== 1)),
			pseudo_residual_means = (max_abs_diff = maximum(abs.(R[ok] .- r[ok])), sd_dhmc = std(r[ok]), sd_stan = std(R[ok])),
			llike_sum = (dhmc = mean(sum(g.llike) for g in gq), stan = mean(sum(Matrix(stan_post[:, r"^llike\."]); dims = 2))))
	end
end

# ╔═╡ 4e8a1c28-c944-420e-9fea-10c70b49cffd
if compare_stan
	stan_comparison = vcat(cmp_hmm; cols = :union)
end

# ╔═╡ ab311521-071f-4d25-b9a1-1d9387c005af
md"
###### Elapsed times in seconds: `dhmc_s` for the 4 DynamicHMC chains (run one after another; the first run of a model includes Julia's compilation), `stan_s` for the CmdStan run (chains in parallel, with the generated quantities), `stan_chains_s` Stan's own time of the chains, summed (the number to compare with `dhmc_s`), and `stan_compile_s` for compiling the Stan program.
"

# ╔═╡ 239d739a-e4e0-4ea3-829b-a76a6d10213a
if compare_stan
	stan_timing = DataFrame([res_hmm.timing])
end

# ╔═╡ Cell order:
# ╠═4444201d-8219-4546-971e-1434fc902e0f
# ╠═de9a207c-dc95-4cd4-86dd-1dda77c4bd16
# ╠═cc549a00-1a0b-44f3-9fd4-16e1093cbdbf
# ╟─ae744fa5-1930-4c1d-a6ed-5760d2681345
# ╟─de44c696-afe5-4036-8f14-53184be4c77e
# ╠═6d9a818f-fe99-4b5f-a1a3-4eda34caf8a5
# ╟─b92b9361-830d-4343-a18f-3ad4605436c4
# ╠═2d1b4029-6aa3-4633-ae25-eb0c51fe3900
# ╟─cd65a7d8-c7e9-478a-950c-0f1f7cf7f174
# ╠═7fb4dcdc-b6c7-4d6d-9fb8-a4ff632a0fb8
# ╠═a41efab7-529b-4f63-8d3a-c357c44de778
# ╟─dcd31923-f5e1-467f-b8d5-1b73260c4413
# ╠═05805965-8d83-481b-845b-789749ddf141
# ╠═3f140499-1eee-4bc8-8953-68876f45eefb
# ╠═2ca34260-9993-4cd6-bf89-4b7ade1a9af4
# ╟─42a0cc48-f63e-44ee-966c-d6b1737a73e8
# ╠═d782b242-3a87-4399-9c24-975650c97b75
# ╠═00c644a5-a0e1-4bc9-9b72-77d572f21ca7
# ╟─8aec96c6-417d-40db-a4ea-d1a664fd82a6
# ╠═155dfb84-3449-4b2d-af76-235b0bbe148d
# ╟─ff48a180-ca3f-42d8-8b83-47e3de2dfd49
# ╟─4fd335ad-7111-4717-9420-62694103d77f
# ╠═f1caa175-ef84-4d18-a29e-98822f7b8219
# ╟─7112b1cc-2ce8-4e8c-a275-9d98ec387cf6
# ╠═6d4e7a20-f603-4270-a7f8-e21e1db4821f
# ╟─76f37022-63e4-414d-bb25-7eb9584712e5
# ╠═1af9a85d-52df-4c71-a4ee-709622892f54
# ╟─3927b987-3f31-4947-a099-09384af26f7e
# ╟─a5b2aaea-9f0e-44b0-88b7-0bb316240fa1
# ╠═a54d31d7-ec9f-4c98-a4bc-7c45628641c5
# ╠═854d7802-4c5b-4029-a6ee-7fd4db01b235
# ╠═40238800-fc97-43e3-a9e9-d4ff0d9d9d6f
# ╠═5bb32b8f-ed39-47ed-9b72-2efee12dedb0
# ╠═8177d77f-d3b4-4629-97b2-a8f578cc797e
# ╠═32c484c5-2f58-4749-ba65-94ebb738906d
# ╠═4e8a1c28-c944-420e-9fea-10c70b49cffd
# ╟─ab311521-071f-4d25-b9a1-1d9387c005af
# ╠═239d739a-e4e0-4ea3-829b-a76a6d10213a
