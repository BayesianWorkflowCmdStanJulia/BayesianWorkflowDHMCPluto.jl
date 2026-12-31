### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ f715257a-79ac-55cd-9fcf-e70745cef18c
using Pkg

# ╔═╡ 79dbc385-1289-59fa-92a9-c49cfaa32bb0
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 85c17194-7a4e-5d2b-ae85-03fdfd72eda5
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflow, DynamicHMC, TransformVariables
end

# ╔═╡ 6e75a2d9-7837-563a-aed1-f755c2228ae5
md" ## Chapter 22.1-22.3 - Incremental development and testing, black cat adoptions: synthetic data and censoring."

# ╔═╡ 3ccd781b-c717-5872-bcd1-c98651d3d935
md" ##### Set page layout for notebook."

# ╔═╡ 0ceeec30-feb6-529b-a5cb-136e70f3591b
notebook_layout()

# ╔═╡ 5241ae3e-ae17-58c5-a021-cb654f64c578
md"""
Sections 22.1-22.3 of the book (`cat_adoptions/cat_adoptions.R`): are black cats adopted more slowly than cats of other colors? 22,356 cat records from the Austin Animal Center, about half of them censored (transferred, died, still in the shelter, ...). The model is built in steps, each tested on simulated data first: a geometric waiting time model for the observed adoptions only, then with censoring.

The Stan programs of the CmdStan notebook are translated to DynamicHMC.jl models; the Stan programs themselves run in the comparison section at the end of the notebook.
"""

# ╔═╡ adfc41a9-c1fc-5e6c-b503-9618af399259
begin
	cats = CSV.read(bw_datadir("cat_adoptions", "austin_cats.csv"), DataFrame; delim = ';')
	cats_data = (N = nrow(cats), days = cats.days_to_event, adopted = Int.(cats.out_event .== "Adoption"),
		color = ifelse.(cats.color .== "Black", 1, 2))
	(cats = nrow(cats), adopted = sum(cats_data.adopted), censored = sum(1 .- cats_data.adopted), black = sum(cats_data.color .== 1))
end

# ╔═╡ 694ba076-23dd-5f7f-956c-87fcae547e20
begin
	# simulate n cats with a constant daily adoption probability p[color]; cats still waiting at day cens are censored
	function sim_cats(n, p; cens = Inf, rng = Random.default_rng())
		color = rand(rng, 1:2, n)
		days = [rand(rng, Geometric(p[c])) + 1 for c in color]
		adopted = Int.(days .< cens)
		(N = n, days = Int.(min.(days, cens)), color = color, adopted = adopted)
	end
	# Kaplan-Meier estimate of the proportion not yet adopted
	function km(days, adopted)
		ts = sort(unique(days))
		S = Float64[1.0]
		for t in ts
			at_risk = count(>=(t), days)
			events = count(i -> days[i] == t && adopted[i] == 1, eachindex(days))
			push!(S, S[end] * (1 - events / at_risk))
		end
		[0; ts], S
	end
	# survival curves of both colors (black and orange) of one dataset
	function km_curves!(ax, d; alpha = 0.5, linewidth = 2)
		for (c, color) in ((1, :black), (2, :orange))
			ts, S = km(d.days[d.color .== c], d.adopted[d.color .== c])
			stairs!(ax, ts, S; step = :post, color = (color, alpha), linewidth)
		end
		ax
	end
	survival_axis(f, title; xmax = 50) = Axis(f; title, xlabel = "days", ylabel = "proportion un-adopted", limits = ((0, xmax), (0, 1)))
	# posterior summary of the adoption probabilities of a DynamicHMC result
	p_summary(r, vars = ["p.1", "p.2"]) = filter(row -> row.parameters in vars, dhmc_summary(r))
end;

# ╔═╡ 1c43c07b-f60c-511b-a406-1018005d144d
md" #### 100 random cats: days observed, adopted (dot) or censored; black cats in black, other colors in orange."

# ╔═╡ 9f5f5317-6058-5cc1-aaa3-2ef11a260550
let rng = Xoshiro(1)
	idx = sample(rng, 1:cats_data.N, 100; replace = false)
	f = Figure(; size = (800, 600))
	ax = Axis(f[1, 1]; xlabel = "Days observed", ylabel = "Cat")
	for (i, j) in enumerate(idx)
		color = cats_data.color[j] == 1 ? :black : :orange
		lines!(ax, [0, cats_data.days[j]], [i, i]; color, linewidth = 3)
		cats_data.adopted[j] == 1 && scatter!(ax, [cats_data.days[j]], [i]; color, markersize = 9)
	end
	f
end

# ╔═╡ de3acb87-b704-54d3-a5f7-f39f294333ba
md"
### Synthetic cat adoptions

With a constant daily probability ``p_k`` of adoption for color ``k``, the waiting time ``d`` is geometric:

```math
p(d \mid p_k) = p_k (1 - p_k)^{d - 1}.
```

`sim_cats` above simulates this (the book's `cat_adopt` and `sim_cats1`); without a censoring time all cats are eventually adopted.
"

# ╔═╡ c85c8aec-7f9c-556e-951f-0cadd5f1146c
sim_cats(10, [0.1, 0.2]; rng = Xoshiro(2))

# ╔═╡ a76ca077-67bd-558d-ad99-c8dfa4a1f418
md"""
### Model 1: observed adoptions only

The censored cats are ignored for now (the `else` branch is empty).

###### The Stan model of the CmdStan notebook (`stan_observed`):
```stan
// observed adoptions only
data{
  int N;
  array[N] int adopted; // 1/0 indicator
  array[N] int days;       // days until event
  array[N] int color;   // 1=black, 2=other
}
parameters{
  vector<lower=0,upper=1>[2] p;
}
model{
  p ~ beta(1,10);
  for (i in 1:N) {
    real P = p[color[i]];
    if (adopted[i]==1) {
      target += log((1-P)^(days[i]-1) * P);
    } else {
      // something here
    }
  }
}
```
###### The DynamicHMC translation: `vector<lower=0,upper=1>[2] p` becomes `as(Vector, as𝕀, 2)`. The log probability of an adopted cat, ``\log((1-p)^{d-1} p)``, is written as ``(d - 1) \log(1 - p) + \log p`` (`log1p(-P)`), the same value without computing the power.
"""

# ╔═╡ c2dcf34b-b923-5c72-af2b-855dac6aadc4
begin
	struct AdoptionsObserved
		adopted::Vector{Int}
		days::Vector{Int}
		color::Vector{Int}
	end
	AdoptionsObserved(d::NamedTuple) = AdoptionsObserved(d.adopted, d.days, d.color)
	function (m::AdoptionsObserved)(θ)
		(; p) = θ
		lp = logpdf(Beta(1, 10), p[1]) + logpdf(Beta(1, 10), p[2])
		for i in eachindex(m.days)
			P = p[m.color[i]]
			if m.adopted[i] == 1
				lp += (m.days[i] - 1) * log1p(-P) + log(P)
			end
		end
		lp
	end
	t_adoptions = as((p = as(Vector, as𝕀, 2),))
end;

# ╔═╡ 90069465-8175-546f-be32-978d29bef82d
md" #### Figure 22.1: prior predictive distribution, survival curves of 1000 simulated cats for 12 draws of ``p \sim \text{beta}(1, 10)``."

# ╔═╡ 41233a79-8130-5589-bccd-4972ee2201ae
let rng = Xoshiro(3)
	f = Figure(; size = (600, 450))
	ax = survival_axis(f[1, 1], "Prior predictive distribution")
	for _ in 1:12
		km_curves!(ax, sim_cats(1000, rand(rng, Beta(1, 10), 2); rng))
	end
	f
end

# ╔═╡ b22da7f0-0a8e-5654-9baa-4d509f7b85e7
md"
These priors are not informative: they allow very slow and very fast adoption, and very small or very large differences between the colors.

#### Test on 1000 simulated cats with ``p = (0.10, 0.15)``
"

# ╔═╡ 79fe7fad-a2e0-5d70-8034-c7e0d724aaa4
begin
	sim1 = sim_cats(1000, [0.10, 0.15]; rng = Xoshiro(4))
	r_obs_sim1 = dhmc_sample(AdoptionsObserved(sim1), t_adoptions; rng = Xoshiro(123))
	post_obs_sim1 = posterior_df(r_obs_sim1)
	p_summary(r_obs_sim1)
end

# ╔═╡ 8eaa4aac-9405-54e2-aedf-2e4c0d870bd8
tree_summary(r_obs_sim1)

# ╔═╡ 6ff7a755-91b7-5478-a308-4beeec028918
md" The posterior recovers the simulated probabilities (book: 0.10 and 0.16). Now the real cats:"

# ╔═╡ 9eb97cbe-0248-5381-8a8d-11c01e04c439
begin
	r_obs = dhmc_sample(AdoptionsObserved(cats_data), t_adoptions; rng = Xoshiro(123))
	post1 = posterior_df(r_obs)
	p_summary(r_obs)
end

# ╔═╡ ac0a30fb-da30-560a-acbd-1e65e66a15fe
md" #### Figure 22.2: posterior predictive survival curves of model 1 for 12 posterior draws, for 1000 and for 100 cats."

# ╔═╡ c191a8f2-424a-52f4-8bf2-0c20a5706ef2
let rng = Xoshiro(5)
	f = Figure(; size = (1000, 430))
	for (c, n) in enumerate((1000, 100))
		ax = survival_axis(f[1, c], "Posterior predictive distribution ($n cats)")
		for s in 1:12
			km_curves!(ax, sim_cats(n, [post1[s, "p.1"], post1[s, "p.2"]]; rng))
		end
	end
	f
end

# ╔═╡ e2870ac3-ec08-5c55-8f09-499e70b9d375
md"""
Black cats (``p_1 \approx 0.02``, book 0.02) seem to have a lower daily probability of adoption than other cats (``p_2 \approx 0.03``). With 1000 cats the difference is clear; with 100 cats the process variation dominates. But the model ignores the censored cats.

### Model 2: with censoring

A cat of color ``k`` is still not adopted after ``d`` days with probability ``(1 - p_k)^d``, and this is the contribution of a censored cat. The simulation censors all cats not adopted before day 50.

###### The Stan model of the CmdStan notebook (`stan_censored`):
```stan
// all events, including censored
data{
  int N;
  array[N] int adopted; // 1/0 indicator
  array[N] int days;    // days until event
  array[N] int color;   // 1=black, 2=other
}
parameters{
  vector<lower=0,upper=1>[2] p;
}
model{
  p ~ beta(1,10);
  for (i in 1:N) {
    real P = p[color[i]];
    if (adopted[i]==1) {
      target += log((1-P)^(days[i]-1) * P);
    } else {
      target += log((1-P)^days[i]);
    }
  }
}
```
###### The DynamicHMC translation: model 1 with the `else` branch filled in, ``d \log(1 - p)``; the same transformation `t_adoptions`.
"""

# ╔═╡ b138dd5a-1618-5eaa-a943-f9640fefd7ea
begin
	struct AdoptionsCensored
		adopted::Vector{Int}
		days::Vector{Int}
		color::Vector{Int}
	end
	AdoptionsCensored(d::NamedTuple) = AdoptionsCensored(d.adopted, d.days, d.color)
	function (m::AdoptionsCensored)(θ)
		(; p) = θ
		lp = logpdf(Beta(1, 10), p[1]) + logpdf(Beta(1, 10), p[2])
		for i in eachindex(m.days)
			P = p[m.color[i]]
			if m.adopted[i] == 1
				lp += (m.days[i] - 1) * log1p(-P) + log(P)
			else
				lp += m.days[i] * log1p(-P)
			end
		end
		lp
	end
end;

# ╔═╡ d186072d-d1c5-53f3-80cf-49af1b4739ce
begin
	sim2 = sim_cats(1000, [0.01, 0.02]; cens = 50, rng = Xoshiro(6))
	r_cens_sim2 = dhmc_sample(AdoptionsCensored(sim2), t_adoptions; rng = Xoshiro(123))
	r_obs_sim2 = dhmc_sample(AdoptionsObserved(sim2), t_adoptions; rng = Xoshiro(123))
	post_cens_sim2, post_obs_sim2 = posterior_df(r_cens_sim2), posterior_df(r_obs_sim2)
	(censored = sum(1 .- sim2.adopted),
	 model_2 = p_summary(r_cens_sim2), model_1 = p_summary(r_obs_sim2),
	 expected_wait_model_2 = round.(mean(1 ./ Matrix(post_cens_sim2[:, ["p.1", "p.2"]]); dims = 1); digits = 1),
	 expected_wait_model_1 = round.(mean(1 ./ Matrix(post_obs_sim2[:, ["p.1", "p.2"]]); dims = 1); digits = 1))
end

# ╔═╡ c60f0735-890a-5471-b1f8-6768640ac04a
md"
The censoring model recovers ``p = (0.01, 0.02)``, expected waiting times of 100 and 50 days. Ignoring censoring exaggerates the adoption rates (book: 0.04 and 0.05, about 25 and 20 days).

Now the real cats:
"

# ╔═╡ 167ac0d1-ff20-52fb-b91e-b386b15ff7f0
begin
	r_cens = dhmc_sample(AdoptionsCensored(cats_data), t_adoptions; rng = Xoshiro(123))
	post2 = posterior_df(r_cens)
	(model_2 = p_summary(r_cens),
	 expected_wait = (black = mean(1 ./ post2[:, "p.1"]), other = mean(1 ./ post2[:, "p.2"])),
	 P_black_slower = mean(post2[:, "p.1"] .< post2[:, "p.2"]))
end

# ╔═╡ 506ad70c-54f4-5f5b-9470-3530372540d5
tree_summary(r_cens)

# ╔═╡ c515442a-1681-5c8f-9f38-87392a0a4b29
md" #### Figure 22.3: posterior predictive survival curves of the censoring model (thin, 12 draws, 1000 cats), and one simulation of 10,000 cats from model 1 (thick)."

# ╔═╡ 232eb966-7109-520c-9a89-19f4400df446
let rng = Xoshiro(7)
	f = Figure(; size = (600, 450))
	ax = survival_axis(f[1, 1], "Posterior predictive distribution (1000 cats)")
	for s in 1:12
		km_curves!(ax, sim_cats(1000, [post2[s, "p.1"], post2[s, "p.2"]]; rng))
	end
	km_curves!(ax, sim_cats(10_000, [post1[1, "p.1"], post1[1, "p.2"]]; rng); linewidth = 4)
	f
end

# ╔═╡ e87c092e-6d89-56ad-b2b1-d3dc15c21a38
md"
The curves of the censoring model decay more slowly: model 1 overestimates the adoption rates.

#### Addition: the Kaplan-Meier curves of the real data (thick) with the posterior predictive curves of model 2

The real data have censoring at many different times, so the replicated data are compared with the data through the estimated survival curves, which account for censoring (the comparison the end of `cat_adoptions.R` sketches).
"

# ╔═╡ 77e4c7af-8f1f-59dc-806d-cfd0bbd7fb5b
let rng = Xoshiro(8)
	f = Figure(; size = (700, 450))
	ax = survival_axis(f[1, 1], "Real cats (Kaplan-Meier) and model 2"; xmax = 150)
	for s in 1:12
		km_curves!(ax, sim_cats(1000, [post2[s, "p.1"], post2[s, "p.2"]]; rng); alpha = 0.3, linewidth = 1)
	end
	km_curves!(ax, cats_data; alpha = 1, linewidth = 3)
	f
end

# ╔═╡ 89975674-83b3-5f7f-bca1-83a908c69536
md"
The constant daily adoption probability does not describe the real waiting times well: many cats are adopted in the first weeks, and the cats that wait long have a much smaller daily probability. As the book says in Section 22.5, a realistic analysis would let the probability change over time and depend on variables such as age.
"

# ╔═╡ 92f02172-9f3f-5973-9a0a-154283134ebd
md" ### Comparison with Stan.

###### The Stan programs of the CmdStan notebook, run with CmdStan.jl on the same data sets (seed 123, as in the CmdStan notebook), and both posteriors side by side: model 1 on the simulated data without censoring, on the real cats and on the censored simulated data; model 2 on the censored simulated data and on the real cats. Set `BWP_STAN=true` (and have a CmdStan installation) to run it."

# ╔═╡ 61b61216-5902-55d1-b920-d27e71836da1
stan_observed = "
// observed adoptions only
data{
  int N;
  array[N] int adopted; // 1/0 indicator
  array[N] int days;       // days until event
  array[N] int color;   // 1=black, 2=other
}
parameters{
  vector<lower=0,upper=1>[2] p;
}
model{
  p ~ beta(1,10);
  for (i in 1:N) {
    real P = p[color[i]];
    if (adopted[i]==1) {
      target += log((1-P)^(days[i]-1) * P);
    } else {
      // something here
    }
  }
}
";

# ╔═╡ 60e7a653-281a-5c87-b5b8-ba2ef1193202
stan_censored = "
// all events, including censored
data{
  int N;
  array[N] int adopted; // 1/0 indicator
  array[N] int days;    // days until event
  array[N] int color;   // 1=black, 2=other
}
parameters{
  vector<lower=0,upper=1>[2] p;
}
model{
  p ~ beta(1,10);
  for (i in 1:N) {
    real P = p[color[i]];
    if (adopted[i]==1) {
      target += log((1-P)^(days[i]-1) * P);
    } else {
      target += log((1-P)^days[i]);
    }
  }
}
";

# ╔═╡ b7965a37-dbd6-5166-b1c8-07e115ca590e
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ a8d8dbfa-cb9d-5e32-b4d8-0d39034dd1a8
if compare_stan
	using CmdStan
end

# ╔═╡ 37f200dd-5ae8-5d99-82f7-a6a91fcd6dc5
if compare_stan
	begin
		res_obs_sim1 = compare_with_stan("observed_sim1", stan_observed, sim1, post_obs_sim1; seed = 123)
		res_obs = compare_with_stan("observed_real", stan_observed, cats_data, post1; seed = 123)
		res_obs_sim2 = compare_with_stan("observed_sim2", stan_observed, sim2, post_obs_sim2; seed = 123)
		res_cens_sim2 = compare_with_stan("censored_sim2", stan_censored, sim2, post_cens_sim2; seed = 123)
		res_cens = compare_with_stan("censored_real", stan_censored, cats_data, post2; seed = 123)
		stan_comparison = vcat(res_obs_sim1.comparison, res_obs.comparison, res_obs_sim2.comparison,
			res_cens_sim2.comparison, res_cens.comparison; cols = :union)
	end
end

# ╔═╡ 3237f287-593e-58be-9810-1561733b41a8
md"
The elapsed times of both runs, in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another; the first run of a model includes Julia's compilation of its code), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`) and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"

# ╔═╡ 60047afa-81d5-53b5-893b-3bd1e97a52df
if compare_stan
	stan_timing = DataFrame([res_obs_sim1.timing, res_obs.timing, res_obs_sim2.timing,
		res_cens_sim2.timing, res_cens.timing])
end

# ╔═╡ Cell order:
# ╠═f715257a-79ac-55cd-9fcf-e70745cef18c
# ╠═79dbc385-1289-59fa-92a9-c49cfaa32bb0
# ╠═85c17194-7a4e-5d2b-ae85-03fdfd72eda5
# ╟─6e75a2d9-7837-563a-aed1-f755c2228ae5
# ╟─3ccd781b-c717-5872-bcd1-c98651d3d935
# ╠═0ceeec30-feb6-529b-a5cb-136e70f3591b
# ╟─5241ae3e-ae17-58c5-a021-cb654f64c578
# ╠═adfc41a9-c1fc-5e6c-b503-9618af399259
# ╠═694ba076-23dd-5f7f-956c-87fcae547e20
# ╟─1c43c07b-f60c-511b-a406-1018005d144d
# ╠═9f5f5317-6058-5cc1-aaa3-2ef11a260550
# ╟─de3acb87-b704-54d3-a5f7-f39f294333ba
# ╠═c85c8aec-7f9c-556e-951f-0cadd5f1146c
# ╟─a76ca077-67bd-558d-ad99-c8dfa4a1f418
# ╠═c2dcf34b-b923-5c72-af2b-855dac6aadc4
# ╟─90069465-8175-546f-be32-978d29bef82d
# ╠═41233a79-8130-5589-bccd-4972ee2201ae
# ╟─b22da7f0-0a8e-5654-9baa-4d509f7b85e7
# ╠═79fe7fad-a2e0-5d70-8034-c7e0d724aaa4
# ╠═8eaa4aac-9405-54e2-aedf-2e4c0d870bd8
# ╟─6ff7a755-91b7-5478-a308-4beeec028918
# ╠═9eb97cbe-0248-5381-8a8d-11c01e04c439
# ╟─ac0a30fb-da30-560a-acbd-1e65e66a15fe
# ╠═c191a8f2-424a-52f4-8bf2-0c20a5706ef2
# ╟─e2870ac3-ec08-5c55-8f09-499e70b9d375
# ╠═b138dd5a-1618-5eaa-a943-f9640fefd7ea
# ╠═d186072d-d1c5-53f3-80cf-49af1b4739ce
# ╟─c60f0735-890a-5471-b1f8-6768640ac04a
# ╠═167ac0d1-ff20-52fb-b91e-b386b15ff7f0
# ╠═506ad70c-54f4-5f5b-9470-3530372540d5
# ╟─c515442a-1681-5c8f-9f38-87392a0a4b29
# ╠═232eb966-7109-520c-9a89-19f4400df446
# ╟─e87c092e-6d89-56ad-b2b1-d3dc15c21a38
# ╠═77e4c7af-8f1f-59dc-806d-cfd0bbd7fb5b
# ╟─89975674-83b3-5f7f-bca1-83a908c69536
# ╟─92f02172-9f3f-5973-9a0a-154283134ebd
# ╠═61b61216-5902-55d1-b920-d27e71836da1
# ╠═60e7a653-281a-5c87-b5b8-ba2ef1193202
# ╠═b7965a37-dbd6-5166-b1c8-07e115ca590e
# ╠═a8d8dbfa-cb9d-5e32-b4d8-0d39034dd1a8
# ╠═37f200dd-5ae8-5d99-82f7-a6a91fcd6dc5
# ╟─3237f287-593e-58be-9810-1561733b41a8
# ╠═60047afa-81d5-53b5-893b-3bd1e97a52df
