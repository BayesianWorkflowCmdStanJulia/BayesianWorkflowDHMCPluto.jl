### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ b670479a-062d-49ae-baf0-4b33ab4a2d98
using Pkg

# ╔═╡ dcf33b08-bc96-462c-8c5f-3ec423c73646
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 7c7d72d9-07ac-44ff-94a4-365283b95361
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ e30e7f45-7947-4a35-ba41-bc4bfb9e7b8a
md" ## Chapter 26.1-26.2 - Model building with latent variables: a hidden Markov model for white shark movements."

# ╔═╡ 31ebda46-bcd1-4c67-8028-30bd685300c7
md" ##### Set page layout for notebook."

# ╔═╡ baf62222-71d3-412e-b3d3-56443fe87658
notebook_layout()

# ╔═╡ 90ec30fc-5edd-45cf-8516-6fc5e09a6e70
md"""
White sharks near Gansbaai, South Africa, were followed by boat and their positions recorded every 5 minutes (Towner et al. 2016). A two-state hidden Markov model (HMM) for step lengths and turning angles is fitted with the forward algorithm. Ordering the step-length means and non-exchangeable priors both fail to resolve label switching; with exchangeable priors, the draws are relabeled after sampling. The Stan programs of the CmdStan notebook are translated to DynamicHMC.jl models; the Stan programs themselves run in the comparison section at the end.
"""

# ╔═╡ 5c1ecef1-9d3b-4bba-b6da-fcb157973106
md" ### 26.1 Time series of white shark movements."

# ╔═╡ 46a04dbb-da56-4cec-aa80-7c2ddfcc3370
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

# ╔═╡ 336eafbd-d5dd-4950-b465-f6d1ea3546e3
md"
Step lengths (km per 5 minutes) and turning angles are computed from the positions as `moveHMM::prepData` does in the book's code. Missing values are coded as -100, which the Stan program skips. The book drops the tracks `WSF9 T4` and `WSF9 T3 B` and step lengths above 1.5 km, leaving 4584 time points in 76 tracks of 14 sharks.
"

# ╔═╡ 4df9b754-44f4-4ef7-aad9-5f3f34ba9494
let
	f = Figure(; size = (900, 450))
	for (i, tr) in enumerate(["WSF1 T1", "WSF1 T10"])
		d = dropmissing(filter(r -> r.SharksexTrackNo == tr, sharks), [:Lat, :Long])
		ax = Axis(f[1, i]; title = tr, xlabel = "Longitude", ylabel = "Latitude", limits = ((19.415, 19.445), (-34.665, -34.615)))
		lines!(ax, d.Long, d.Lat; color = :grey)
		scatter!(ax, d.Long, d.Lat; color = :black, markersize = 6)
	end
	f
end

# ╔═╡ 956f6208-3ceb-42db-8c1f-6d646d9d8ec3
md"
Figure 26.1: two tracks of female shark 1 (WSF1). The book's code selects these tracks with `SharksexTrackNo == c(...)`, which in R compares alternating rows, so its figure shows about half of the points. All points are shown here.
"

# ╔═╡ b2edda3b-29fc-4d80-95ac-96e87f209586
md" ### 26.2 Developing a hidden Markov model."

# ╔═╡ 41f4ca6a-62e8-4718-9094-ba55b6a75d3f
md"
The forward algorithm of the Stan programs, shared by all shark models of this chapter. The data are turned into indicators once (`SharkData`): the Stan program's `if(steplength[t] > 0)`, `if(steplength[t] == 0)` and `if(angle[t] > -pi())` depend on the data only. The state-dependent log densities are written out: the gamma log density with `loggamma`, and the von Mises log density as ``\kappa \cos(a - \tau) - \log(2\pi I_0(\kappa))`` with ``\kappa \cos(a - \tau) = x \cos a + y \sin a`` (`xangle`, `yangle`), so `atan2` is not needed in the model. ``\log I_0(\kappa)`` is `log(besselix(0, kappa)) + kappa`. The forward variables of the two states are scalars (no vectors are allocated), and the log-sum-exp of two terms is `lse`. The gradient is computed with ForwardDiff (13 parameters).
"

# ╔═╡ 53f9e28f-ee76-4674-af0b-6f57b0a95ec9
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

# ╔═╡ 51c77a16-2cad-47a8-9158-5746898abd01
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

# ╔═╡ 213e10da-7f74-4614-a18e-29f242075e39
md"""
The Stan program is the book's `step_turn_hmm.stan`. The forward algorithm restarts at the beginning of each track, with the initial distribution ``\delta``. The generated quantities (state decoding and pseudo-residuals, used in notebook 26.02) are those of the book, but only `state1_prob`, `state_sequence`, `pseudo_residuals` and `llike` are saved; the forward and backward variables are kept local. In the DynamicHMC version below the generated quantities are not needed (notebook 26.02 computes them from the draws). Stan's `array[Nstates] simplex[Nstates] tpm` becomes two rows `tpm1` and `tpm2`, each a `UnitSimplex(2)`; `hmm_draws` below turns the draws into a table with Stan's names (`tpm.1.2`, `shape.1`, `kappa.2`, …) and adds the log density `lp` of each draw.

###### The Stan program (`stan_hmm`):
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
"""

# ╔═╡ d54210d0-92b5-417f-bb2a-2df6893e232c
begin
	# variant: :exchangeable (the book's program), :ordered or :nonexchangeable (below)
	struct SharkHMM{V}
		d::SharkData
	end
	SharkHMM(data; variant = :exchangeable) = SharkHMM{variant}(SharkData(data))
	mu_of(::SharkHMM{:ordered}, θ) = [θ.mu1, θ.mu1 + θ.dmu]
	mu_of(::SharkHMM, θ) = θ.mu
	mu_prior(::SharkHMM{:nonexchangeable}, mu) = logpdf(Normal(0.1, 0.05), mu[1]) + logpdf(Normal(0.2, 0.05), mu[2])
	mu_prior(::SharkHMM, mu) = sum(x -> logpdf(Normal(0.15, 0.05), x), mu)
	function (m::SharkHMM)(θ)
		(; sigma, mixp, xangle, yangle, tpm1, tpm2, initial_dist) = θ
		mu = mu_of(m, θ)
		e1 = Emission(mu[1], sigma[1], mixp[1], xangle[1], yangle[1])
		e2 = Emission(mu[2], sigma[2], mixp[2], xangle[2], yangle[2])
		logtpm = (log(tpm1[1]), log(tpm1[2]), log(tpm2[1]), log(tpm2[2]))
		mu_prior(m, mu) + hmm_prior(sigma, mixp, xangle, yangle) +
			hmm_loglik(m.d, e1, e2, log(initial_dist[1]), log(initial_dist[2]), _ -> logtpm)
	end
	t_rest = (sigma = as(Vector, asℝ₊, 2), mixp = as(Vector, as𝕀, 2), xangle = as(Vector, 2), yangle = as(Vector, 2),
		tpm1 = UnitSimplex(2), tpm2 = UnitSimplex(2), initial_dist = UnitSimplex(2))
	t_hmm = as((mu = as(Vector, asℝ₊, 2), t_rest...))
	m_hmm = SharkHMM(hmm_data)
end;

# ╔═╡ fad8e795-a468-4489-8b74-9118f6bfd987
begin
	# the draws with Stan's names, including the transformed parameters, the chain and the log density
	function hmm_draws(r, m)
		S = BayesianWorkflowDHMCPlutoSupport
		rows = [let θ = TransformVariables.transform(r.transformation, q), mu = mu_of(m, θ)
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
	function hmm_inits(t, n; seed = 1, ordered = false)
		rng, rng_rest = Xoshiro(seed), Xoshiro(seed + 1000)
		map(1:n) do _
			mu = sort(rand(rng, 2) .* 0.5)
			ordered ? stan_init(rng_rest, t; mu1 = mu[1], dmu = mu[2] - mu[1]) : stan_init(rng_rest, t; mu)
		end
	end
end;

# ╔═╡ 41c53221-8c82-40b2-a55c-7ed73f7016d4
function chain_densities(d; title = "")
	f = Figure(; size = (1000, 300))
	cols = cgrad(:tab10, 10; categorical = true)
	for (i, v) in enumerate(["mu.1", "mu.2", "lp"])
		ax = Axis(f[1, i]; title = i == 2 ? title * "\n" * v : v, yticklabelsvisible = false)
		for c in sort(unique(d.chain))
			x = d[d.chain .== c, v]
			if std(x) > 0
				k = kde(x)
				lines!(ax, k.x, k.density; color = cols[c])
			end
		end
	end
	f
end

# ╔═╡ 64197033-fee4-4c11-8725-78a0df780148
md"
#### Ordering the step-length means.

Ten chains of the model with `positive_ordered[Nstates] mu` (only the model block is used for these fits). `lp` is the log density of the DynamicHMC model on the unconstrained scale; it includes the constant terms that Stan's `~` drops, so it is shifted relative to Stan's `lp__`.
"

# ╔═╡ 56890483-f4f2-47fe-a326-29cfbe3bc0b1
md"""
###### The Stan program `stan_hmm_ordered` is the model block of `stan_hmm` with
```stan
parameters {
  positive_ordered[Nstates] mu;
  ...
```
###### The DynamicHMC version: Stan's `positive_ordered` is ``\mu_1 = e^{x_1}``, ``\mu_2 = \mu_1 + e^{x_2}``, here the two positive parameters `mu1` and `dmu` (`asℝ₊` gives the same log Jacobian ``x_1 + x_2``) with ``\mu = (\mu_1, \mu_1 + d\mu)``:
"""

# ╔═╡ 35dbaa15-03af-4fe6-9ad5-a4a15c6382e4
begin
	m_hmm_ordered = SharkHMM(hmm_data; variant = :ordered)
	t_hmm_ordered = as((mu1 = asℝ₊, dmu = asℝ₊, t_rest...))
end;

# ╔═╡ ef4d0916-500c-499a-9395-c8183fa60b75
begin
	r_ordered = dhmc_sample_inits(m_hmm_ordered, t_hmm_ordered, hmm_inits(t_hmm_ordered, 10; ordered = true); rng = Xoshiro(1))
	draws_ordered = hmm_draws(r_ordered, m_hmm_ordered)
	chain_densities(draws_ordered; title = "Ordered means, by chain")
end

# ╔═╡ 9142d543-2553-44ee-8f74-8a6d5ea96a25
chain_table(d) = DataFrame(chain = sort(unique(d.chain)),
	mu_1 = [mean(d[d.chain .== c, "mu.1"]) for c in sort(unique(d.chain))],
	mu_2 = [mean(d[d.chain .== c, "mu.2"]) for c in sort(unique(d.chain))],
	lp = [mean(d[d.chain .== c, "lp"]) for c in sort(unique(d.chain))])

# ╔═╡ 72d15691-f34d-4260-80b0-42647239d3f6
chain_table(draws_ordered)

# ╔═╡ b8d42a88-3434-4ee2-87e8-5c277885687f
md"
Figure 26.2 (densities by chain instead of histograms). As in the book and the CmdStan notebook (2 of 10 chains), some chains (3 of 10 in this run) get stuck where ``\mu_1 \approx \mu_2``, with a much lower lp (about -2677 against -2233) than the others.
"

# ╔═╡ e0c974d7-cad1-42b6-b656-77976ef7f40e
md"
#### Non-exchangeable priors for the step-length means.

``\mu_1 \sim \text{normal}^+(0.1, 0.05)`` and ``\mu_2 \sim \text{normal}^+(0.2, 0.05)``, no ordering:
"

# ╔═╡ 0602ffa2-6bd5-4a83-9c61-67b309f91ef3
md"""
###### The Stan program `stan_hmm_nonexch` is the model block of `stan_hmm` with
```stan
  mu[1] ~ normal(0.1, 0.05);
  mu[2] ~ normal(0.2, 0.05);
```
###### The DynamicHMC version: the method `mu_prior(::SharkHMM{:nonexchangeable}, mu)` above, with the transformation of the book's program:
"""

# ╔═╡ b834dea6-b937-42a3-bf38-4137a4a48665
m_hmm_nonexch = SharkHMM(hmm_data; variant = :nonexchangeable);

# ╔═╡ 1322f953-6c7f-4ac5-a3b4-5cd2c952e3bc
begin
	r_nonexch = dhmc_sample_inits(m_hmm_nonexch, t_hmm, hmm_inits(t_hmm, 10); rng = Xoshiro(2))
	draws_nonexch = hmm_draws(r_nonexch, m_hmm_nonexch)
	chain_densities(draws_nonexch; title = "Non-exchangeable priors, by chain")
end

# ╔═╡ 2300318b-3770-418e-9eaf-e32850d175bd
chain_table(draws_nonexch)

# ╔═╡ 1987cdd4-eef3-4f9c-b5b5-a0b687fd7abc
md"
Figure 26.3: in the book and the CmdStan notebook (3 of 10 chains) the means are concentrated at two locations, but some chains have ``\mu_1 > \mu_2``. Because the priors are not exchangeable, those chains have a different lp. In this run 3 of 10 chains have ``\mu_1 > \mu_2``, with an lp about 5 lower (as the 3 chains of the CmdStan notebook).
"

# ╔═╡ 5790533b-ba1a-419d-9dc1-5817fd6a4f1f
md"
#### Exchangeable priors.

The book's program, ``\mu_k \sim \text{normal}^+(0.15, 0.05)`` for both states (`m_hmm`, `t_hmm` above), with 4 chains as in the book's code (the text uses 10). The CmdStan notebook keeps every 4th draw because of the long generated quantities; here all 1000 draws per chain are kept (there are no generated quantities).
"

# ╔═╡ 1a974105-44a6-459a-a1f6-b542174b244d
begin
	r_hmm = dhmc_sample_inits(m_hmm, t_hmm, hmm_inits(t_hmm, 4); rng = Xoshiro(3))
	draws_hmm = hmm_draws(r_hmm, m_hmm)
	size(draws_hmm)
end

# ╔═╡ e53caaec-83df-4772-879e-a3ffc2e41b1b
let
	s = dhmc_summary(draws_hmm[:, Not(:chain)]; nchains = 4)
	filter(r -> r.parameters in ("mu.1", "mu.2", "tpm.1.1", "tpm.1.2", "tpm.2.1", "tpm.2.2", "lp"), s)
end

# ╔═╡ 54db96a3-d215-4e72-8f9d-80648d1a59e3
chain_densities(draws_hmm; title = "Exchangeable priors, by chain")

# ╔═╡ a4e36edf-0cb1-4d99-a0cb-ee4b244aab3f
md"
Figure 26.4. In the book and the CmdStan notebook the chains find the same mode with different state labels, so ``\hat{R}`` of ``\mu`` and the transition probabilities is large, while ``\hat{R}`` of lp is about 1. In this DynamicHMC run, started from the same values of ``\mu``, all 4 chains keep the labeling of their initial values (state 1 has the shorter steps), so there is no label switching between chains and the relabeling below changes nothing; it is kept for other seeds.
"

# ╔═╡ 059fc6d6-883b-4578-a4d5-b5281085de46
begin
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
	post_hmm, swapped = relabel(draws_hmm)
	by_chain(d, v) = reduce(hcat, [d[d.chain .== c, v] for c in sort(unique(d.chain))])
	interval(x) = round.((mean(x), quantile(x, 0.025), quantile(x, 0.975)); digits = 3)
end;

# ╔═╡ 2c35d805-0135-440f-b9e6-21a93179593a
(swapped_draws_per_chain = [sum(swapped[draws_hmm.chain .== c]) for c in 1:4],
	rhat_mu = [rhat(by_chain(post_hmm, "mu.$k")) for k in 1:2],
	rhat_tpm_11 = rhat(by_chain(post_hmm, "tpm.1.1")))

# ╔═╡ ca0f90bc-8569-44d4-b2c0-a4d14d6aabed
let
	f = Figure(; size = (1000, 350))
	for k in 1:2
		ax = Axis(f[1, k]; title = "mu[$k] (relabeled)", xlabel = "Draw")
		x = by_chain(post_hmm, "mu.$k")
		for c in 1:size(x, 2)
			lines!(ax, x[:, c]; label = "chain $c")
		end
		k == 2 && axislegend(ax; position = :rt)
	end
	f
end

# ╔═╡ d571c7e1-b0c9-4a62-a4d6-537cd0a92f0a
md"
Figure 26.5: trace plots of the relabeled draws. Posterior means and 95% intervals of the transition probability matrix ``\omega`` and the initial distribution ``\delta``:
"

# ╔═╡ f69ac6f5-a7fe-4d70-beb4-a8669dc09d54
(omega = [interval(post_hmm[:, "tpm.$i.$j"]) for i in 1:2, j in 1:2],
	delta = [interval(post_hmm[:, "initial_dist.$k"]) for k in 1:2],
	mu = [interval(post_hmm[:, "mu.$k"]) for k in 1:2],
	kappa = [interval(post_hmm[:, "kappa.$k"]) for k in 1:2])

# ╔═╡ 63a9a159-a4ca-436d-a49c-948bf99e440f
md"
Book: ``\omega_{11} = \omega_{22} = 0.96\ (0.95, 0.97)`` and ``\delta = (0.48, 0.52)``, with intervals (0.41, 0.55) and (0.45, 0.59). State 1 has short steps (mean ``\mu_1`` about 0.08 km per 5 minutes) and a weak concentration of the turning angles; state 2 has longer steps (about 0.21 km) and angles concentrated around 0. The book's text gives the mean step lengths as 8 and 22 m per 5 minutes.
"

# ╔═╡ 08418028-4f1a-4735-80ac-481b3fca7c9c
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl with the same data and initial values for ``\mu`` (the other parameters get Stan's default initial values). Set `BWP_STAN=true` (and have a CmdStan installation) to run it. Label switching makes a direct comparison of the means meaningless: for the ordered and non-exchangeable models only the chains in the main mode (chain means ``\mu_2 - \mu_1 > 0.05``) of both samplers are compared, for the exchangeable model all draws after relabeling."

# ╔═╡ f201c625-a31e-4d02-8ce3-4fb68478798d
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

# ╔═╡ ec54e658-b292-4ecd-a5a5-2e4cdefb32fe
begin
	stan_hmm_model = first(split(stan_hmm, "generated quantities"))
	stan_hmm_ordered = replace(stan_hmm_model, "  vector<lower=0>[Nstates] mu;" => "  positive_ordered[Nstates] mu;")
	stan_hmm_nonexch = replace(stan_hmm_model,
		"mu ~ normal(0.15, 0.05);" => "mu[1] ~ normal(0.1, 0.05);\n  mu[2] ~ normal(0.2, 0.05);")
	# the book's initial values: sorted uniform(0, 0.5) step-length means
	mu_inits(n; seed = 1) = (rng = Xoshiro(seed); [(mu = sort(rand(rng, 2) .* 0.5),) for _ in 1:n])
	hmm_pars = ["mu", "sigma", "mixp", "xangle", "yangle", "tpm", "initial_dist"]
	# the chains in the main mode: not stuck at mu[1] ≈ mu[2], and mu[1] < mu[2]
	function main_mode(d)
		keep = [c for c in unique(d.chain) if mean(d[d.chain .== c, "mu.2"]) - mean(d[d.chain .== c, "mu.1"]) > 0.05]
		d[in.(d.chain, Ref(keep)), :], length(keep)
	end
	function hmm_comparison(name, res, draws; relabel_draws = false)
		s = DataFrame(res.fit)
		(a, na), (b, nb) = relabel_draws ? ((relabel(draws)[1], 0), (relabel(s)[1], 0)) : (main_mode(draws), main_mode(s))
		c = insertcols!(compare_posteriors(a, b, hmm_pars), 1, :model => name)
		relabel_draws || println("$name: chains in the main mode: DynamicHMC $na, Stan $nb")
		c
	end
end;

# ╔═╡ 8a5689b3-0567-49c7-a52c-c358ad8a8d87
# Set to true to fit the Stan model and compare it with the DynamicHMC result
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ 1d764848-eb4e-4379-a14f-6dd72fe50afb
if compare_stan
	using CmdStan
end

# ╔═╡ 59d7f708-0ff2-4c0c-a949-f07d7b303db5
if compare_stan
	res_ordered = compare_with_stan("shark_hmm_ordered", stan_hmm_ordered, hmm_data, draws_ordered;
		params = ["sigma"], seed = 1, num_chains = 10, init = mu_inits(10))
	cmp_ordered = hmm_comparison("shark_hmm_ordered", res_ordered, draws_ordered)
end

# ╔═╡ 45751f14-3699-470c-94c2-c37e1acc05a1
if compare_stan
	chain_table(rename(DataFrame(res_ordered.fit), "lp__" => "lp"))
end

# ╔═╡ 1033b4c9-6808-40cc-8c97-4a6dafcd3226
if compare_stan
	res_nonexch = compare_with_stan("shark_hmm_nonexch", stan_hmm_nonexch, hmm_data, draws_nonexch;
		params = ["sigma"], seed = 1, num_chains = 10, init = mu_inits(10))
	cmp_nonexch = hmm_comparison("shark_hmm_nonexch", res_nonexch, draws_nonexch)
end

# ╔═╡ dfd46331-f590-44b9-a2fe-d41486d2a7a1
if compare_stan
	chain_table(rename(DataFrame(res_nonexch.fit), "lp__" => "lp"))
end

# ╔═╡ c1fc5f26-6465-48b8-8abd-a70037c8739c
if compare_stan
	# the generated quantities are long (4 vectors of length 4584); keep every 4th draw
	res_hmm = compare_with_stan("shark_hmm", stan_hmm, hmm_data, draws_hmm;
		params = ["sigma"], method = Sample(; num_samples = 1000, thin = 4), seed = 1, init = mu_inits(4))
	cmp_hmm = hmm_comparison("shark_hmm", res_hmm, draws_hmm; relabel_draws = true)
end

# ╔═╡ 850055b4-904d-4c6e-9eed-7c1a4d1ac86f
if compare_stan
	stan_comparison = vcat(cmp_ordered, cmp_nonexch, cmp_hmm; cols = :union)
end

# ╔═╡ 9857f6ee-0707-400d-a68b-d3599dd7f75d
md"
###### Elapsed times in seconds: `dhmc_s` for the DynamicHMC chains (run one after another; the first run of a model includes Julia's compilation), `stan_s` for the CmdStan run (chains in parallel), `stan_chains_s` Stan's own time of the chains, summed (the number to compare with `dhmc_s`), and `stan_compile_s` for compiling the Stan program. The ordered and non-exchangeable models run 10 chains, the exchangeable model 4 (Stan with its generated quantities).
"

# ╔═╡ e3de6979-f8f0-4339-b348-63d1591aff13
if compare_stan
	stan_timing = DataFrame([res_ordered.timing, res_nonexch.timing, res_hmm.timing])
end

# ╔═╡ Cell order:
# ╠═b670479a-062d-49ae-baf0-4b33ab4a2d98
# ╠═dcf33b08-bc96-462c-8c5f-3ec423c73646
# ╠═7c7d72d9-07ac-44ff-94a4-365283b95361
# ╟─e30e7f45-7947-4a35-ba41-bc4bfb9e7b8a
# ╟─31ebda46-bcd1-4c67-8028-30bd685300c7
# ╠═baf62222-71d3-412e-b3d3-56443fe87658
# ╟─90ec30fc-5edd-45cf-8516-6fc5e09a6e70
# ╟─5c1ecef1-9d3b-4bba-b6da-fcb157973106
# ╠═46a04dbb-da56-4cec-aa80-7c2ddfcc3370
# ╟─336eafbd-d5dd-4950-b465-f6d1ea3546e3
# ╠═4df9b754-44f4-4ef7-aad9-5f3f34ba9494
# ╟─956f6208-3ceb-42db-8c1f-6d646d9d8ec3
# ╟─b2edda3b-29fc-4d80-95ac-96e87f209586
# ╟─41f4ca6a-62e8-4718-9094-ba55b6a75d3f
# ╠═53f9e28f-ee76-4674-af0b-6f57b0a95ec9
# ╠═51c77a16-2cad-47a8-9158-5746898abd01
# ╟─213e10da-7f74-4614-a18e-29f242075e39
# ╠═d54210d0-92b5-417f-bb2a-2df6893e232c
# ╠═fad8e795-a468-4489-8b74-9118f6bfd987
# ╠═41c53221-8c82-40b2-a55c-7ed73f7016d4
# ╟─64197033-fee4-4c11-8725-78a0df780148
# ╟─56890483-f4f2-47fe-a326-29cfbe3bc0b1
# ╠═35dbaa15-03af-4fe6-9ad5-a4a15c6382e4
# ╠═ef4d0916-500c-499a-9395-c8183fa60b75
# ╠═9142d543-2553-44ee-8f74-8a6d5ea96a25
# ╠═72d15691-f34d-4260-80b0-42647239d3f6
# ╟─b8d42a88-3434-4ee2-87e8-5c277885687f
# ╟─e0c974d7-cad1-42b6-b656-77976ef7f40e
# ╟─0602ffa2-6bd5-4a83-9c61-67b309f91ef3
# ╠═b834dea6-b937-42a3-bf38-4137a4a48665
# ╠═1322f953-6c7f-4ac5-a3b4-5cd2c952e3bc
# ╠═2300318b-3770-418e-9eaf-e32850d175bd
# ╟─1987cdd4-eef3-4f9c-b5b5-a0b687fd7abc
# ╟─5790533b-ba1a-419d-9dc1-5817fd6a4f1f
# ╠═1a974105-44a6-459a-a1f6-b542174b244d
# ╠═e53caaec-83df-4772-879e-a3ffc2e41b1b
# ╠═54db96a3-d215-4e72-8f9d-80648d1a59e3
# ╟─a4e36edf-0cb1-4d99-a0cb-ee4b244aab3f
# ╠═059fc6d6-883b-4578-a4d5-b5281085de46
# ╠═2c35d805-0135-440f-b9e6-21a93179593a
# ╠═ca0f90bc-8569-44d4-b2c0-a4d14d6aabed
# ╟─d571c7e1-b0c9-4a62-a4d6-537cd0a92f0a
# ╠═f69ac6f5-a7fe-4d70-beb4-a8669dc09d54
# ╟─63a9a159-a4ca-436d-a49c-948bf99e440f
# ╟─08418028-4f1a-4735-80ac-481b3fca7c9c
# ╠═f201c625-a31e-4d02-8ce3-4fb68478798d
# ╠═ec54e658-b292-4ecd-a5a5-2e4cdefb32fe
# ╠═8a5689b3-0567-49c7-a52c-c358ad8a8d87
# ╠═1d764848-eb4e-4379-a14f-6dd72fe50afb
# ╠═59d7f708-0ff2-4c0c-a949-f07d7b303db5
# ╠═45751f14-3699-470c-94c2-c37e1acc05a1
# ╠═1033b4c9-6808-40cc-8c97-4a6dafcd3226
# ╠═dfd46331-f590-44b9-a2fe-d41486d2a7a1
# ╠═c1fc5f26-6465-48b8-8abd-a70037c8739c
# ╠═850055b4-904d-4c6e-9eed-7c1a4d1ac86f
# ╟─9857f6ee-0707-400d-a68b-d3599dd7f75d
# ╠═e3de6979-f8f0-4339-b348-63d1591aff13
