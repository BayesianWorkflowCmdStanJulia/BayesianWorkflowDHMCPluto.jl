### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 7e06fbe4-431a-4405-9839-80871e5e04e1
using Pkg

# ╔═╡ 0ea5e861-f88b-4693-b9b9-b4f6339c1383
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 7297438c-335d-400c-817d-2df1c5a0cb69
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ 3062f5ba-1b8f-4a09-b017-00941b21cfa9
md" ## Chapter 15.4 - Statistical modeling as software development: making it essentially reproducible."

# ╔═╡ 639c3542-d259-4052-b55c-7adb54c5a4dc
md" ##### Set page layout for notebook."

# ╔═╡ 416d2454-bd5f-4615-9450-78759ba1da65
notebook_layout()

# ╔═╡ 6b06ee3e-451d-4887-b41d-5bd58e034afb
md"""
Chapter 15 of the book has no code. Section 15.4 asks that an analysis be *essentially* reproducible: someone else, or you later, can rerun it and get the same results to the precision that matters, which is not the same as bit-for-bit identical output (and not the same as replication, which asks whether a finding holds up in new data). The recommendations: run scripts rather than commands typed at a prompt, make each script self-contained so it runs in a clean session or on another computer, and treat the scripts as documentation of what was run, even when running the project is a single line. For complex projects a series of scripts can be more practical than one large notebook, and for workflows that are repeated with small changes in data, priors or models, tools such as targets (R) and Snakemake recompute only the steps that changed. Bit-level reproduction requires every piece of hardware and software to be specified with its version, and becomes almost impossible as time passes, even with a Docker container; practical equivalence is the goal. If such a reproduction changes the conclusions (beyond non-significant digits), the original results were not robust.

This notebook looks at seeds, at why bit-level identity is the wrong target, at hidden state, and at recording the computing environment, here for a DynamicHMC.jl model.
"""

# ╔═╡ 0dbfdf2d-31a4-49bb-84a6-c05303bd4d88
md" ### The same seed gives the same draws."

# ╔═╡ 181da8be-b7fd-4ba9-91d9-338f10dce869
md"""
```stan
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0, 10);
  sigma ~ exponential(1);
  y ~ normal(mu, sigma);
}
```
"""

# ╔═╡ 6458a7dc-243e-495f-baec-488c8d1814d6
begin
	struct Repro
		y::Vector{Float64}
	end
	(m::Repro)(θ) = logpdf(Normal(0, 10), θ.mu) + logpdf(Exponential(1), θ.sigma) +
		loglikelihood(Normal(θ.mu, θ.sigma), m.y)
	t_repro = as((mu = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 081b7574-e9eb-4b28-9787-fb626ca1b5d8
begin
	data_repro = (N = 50, y = 3 .+ 2 .* randn(Xoshiro(1541), 50))
	m_repro = Repro(data_repro.y)
	r_a = dhmc_sample(m_repro, t_repro; rng = Xoshiro(1541))
	r_b = dhmc_sample(m_repro, t_repro; rng = Xoshiro(1541))
	post_a, post_b = posterior_df(r_a), posterior_df(r_b)
	post_a == post_b
end

# ╔═╡ 5452a2f6-77b9-4f0a-bc3d-3363198dc685
md"
On the same computer with the same software, DynamicHMC with a random number generator seeded the same way repeats its draws exactly (the four chains run one after another from that generator). That is useful for debugging, but it is a property of the setup, not of the analysis. With other seeds the draws differ, and the results should agree within Monte Carlo error:
"

# ╔═╡ 8f396770-da7c-4934-9bd6-8b1038fecc2c
seed_runs = DataFrame(map([1541, 1, 2, 3, 4]) do seed
	r = dhmc_sample(m_repro, t_repro; rng = Xoshiro(seed))
	mu = draws_matrix(r, "mu")
	(seed = seed, mean_mu = mean(mu), mcse_mean_mu = mcse_mean(mu), q95_mu = quantile(vec(mu), 0.95))
end)

# ╔═╡ 9e5bdcda-7724-409d-bf11-b3defc2b3a4a
(spread_of_means = maximum(seed_runs.mean_mu) - minimum(seed_runs.mean_mu),
 typical_mcse = mean(seed_runs.mcse_mean_mu),
 posterior_sd = std(post_a.mu))

# ╔═╡ e7a74b52-3472-450e-8cc0-5803aa60bf9a
md"
The means differ by a few times the MCSE, which is a small fraction of the posterior sd. Reported to the number of digits the MCSE supports (Section 11.6), they are the same result. A conclusion that depended on the seed would be a sign that more draws, or a different model, are needed. The same holds across samplers: the comparison with Stan at the end of this notebook gives practically the same posterior from a different implementation of HMC.
"

# ╔═╡ e59d0a2b-f701-48a9-9b33-c4db4aca8f59
md" ### Practically equivalent, not bit-identical."

# ╔═╡ 4c55cca4-de54-44e9-8b32-98879a266453
md"
Floating-point addition is not associative, so the same numbers added in a different order give slightly different sums. Parallel chains, multithreading, a different compiler, math library or processor all change the order of operations:
"

# ╔═╡ a6671fe5-3551-44b1-8b4f-b72edd36a6d7
let x = randn(Xoshiro(1542), 10^6)
	s1, s2, s3 = sum(x), foldl(+, x), sum(reverse(x))
	(pairwise = s1, left_to_right = s2, reversed = s3,
	 identical = s1 == s2 == s3, approximately_equal = s1 ≈ s2 ≈ s3, largest_difference = maximum(abs.([s1 - s2, s1 - s3, s2 - s3])))
end

# ╔═╡ 4e60734f-f7ca-492e-84b3-94afc5233ace
md"
Random number streams are not fixed either. Julia does not promise that a seeded generator gives the same numbers in a later Julia version, and R's generators differ from Julia's. That is why the simulated data in these notebooks differ from the book's, and why `docs/Todo.md` lists a deviation only when it changes what the text says. Practical equivalence of the results is the realistic target.
"

# ╔═╡ 81ededfa-0220-42ab-b80c-e067b16756f2
md" ### No hidden state: self-contained scripts."

# ╔═╡ 0708659e-9126-4881-9e0d-70d872648fa0
md"
Commands typed at the REPL leave no record and can depend on variables set long before. A script that runs from a clean start documents exactly what was done. As a test, two small scripts are written to a temporary folder and each is run twice in a fresh Julia process that does not load a startup file. The first is self-contained:
"

# ╔═╡ 81864849-5b41-49fc-bf57-bde684ceed1c
script_ok = """
using Random, Statistics
rng = Xoshiro(2026)
y = 10 .+ 2 .* randn(rng, 100)
println("mean ", round(mean(y); digits = 4), ", sd ", round(std(y); digits = 4))
""";

# ╔═╡ b83c157e-00af-49d2-a238-a3c236faacb6
md"
The second uses a variable, `threshold`, that was set in an earlier interactive session and never written into the script:
"

# ╔═╡ a9ff0f3e-9e57-4659-8082-c3c7c9fb70a1
script_hidden = """
using Random, Statistics
rng = Xoshiro(2026)
y = 10 .+ 2 .* randn(rng, 100)
println("share above threshold ", mean(y .> threshold))
""";

# ╔═╡ c7d9342d-5b12-4207-8581-bc3cdab22330
"""
    run_fresh(source)

Write `source` to a file in a temporary folder and run it in a new Julia process
(no startup file, an empty project), returning whether it succeeded and its output.
"""
function run_fresh(source)
	dir = mktempdir()
	file = joinpath(dir, "script.jl")
	write(file, source)
	out, err = IOBuffer(), IOBuffer()
	cmd = `$(Base.julia_cmd()) --startup-file=no --project=$dir $file`
	ok = success(pipeline(ignorestatus(cmd); stdout = out, stderr = err))
	msg = ok ? String(take!(out)) : String(take!(err))
	(ok = ok, output = strip(first(split(msg, "\nStacktrace"))))
end;

# ╔═╡ f7446676-6159-4b81-9067-9d4e41d0d836
DataFrame(map([("self-contained", script_ok), ("hidden state", script_hidden)]) do (name, src)
	r1, r2 = run_fresh(src), run_fresh(src)
	(script = name, runs = r1.ok, same_output_twice = r1.output == r2.output, output = r1.output)
end)

# ╔═╡ 8f054ccf-e44b-4e9f-9915-15422ae433ee
md"
The self-contained script gives the same output in every clean session; the other one fails as soon as it is run outside the session it was written in, which is the best outcome: it would be worse if it silently picked up some other value of `threshold`.

Pluto notebooks get much of this for free. A cell can only use variables defined in the notebook, deleting a cell removes its variables, and the notebook is rerun top to bottom when it is opened, so there is no hidden state between sessions. Pluto also reruns only the cells that depend on a change, a small-scale version of what targets and Snakemake do for a whole pipeline. The first cells of each notebook activate the project environment explicitly. In line with the book's preference for a series of scripts over one long document, each section of the book gets its own notebook here, and shared code is in the support package (the book's own R scripts are in its repository, `avehtari/Bayesian-Workflow`).
"

# ╔═╡ acf18af7-7329-4ec7-b146-193d78c8f4d2
md" ### Recording the computing environment."

# ╔═╡ 8e2c9681-d52d-453c-a649-e4f98614376a
md"
Each notebook activates the `BayesianWorkflowDHMCPluto` project, whose `Manifest.toml` (in the repository) pins the version of every package; `Pkg.instantiate()` on another computer installs exactly those versions. The manifest also records the Julia version it was made with:
"

# ╔═╡ d4d87f16-020a-4777-80e9-b79c18a2151f
let manifest = expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto/Manifest.toml")
	isfile(manifest) ? strip(only(filter(startswith("julia_version"), readlines(manifest)))) : "no Manifest.toml"
end

# ╔═╡ c6113dd3-8d32-4499-bfe0-a961c3f95b5b
md"
The packages the notebooks load directly, with their versions:
"

# ╔═╡ 8e830821-f0c3-4e5c-ab7c-02299d75e0e0
sort(DataFrame([(package = p.name, version = isnothing(p.version) ? "stdlib" : string(p.version))
	for p in values(Pkg.dependencies()) if p.is_direct_dep]), :package)

# ╔═╡ 560370fe-f62d-4952-9fe4-f2f6fcd9141c
md"
The sampler itself comes in through the support package, so its version is not in the list above. The packages that define a DynamicHMC fit (the sampler, the transformations, the log density interface and the automatic differentiation), with their versions from the manifest:
"

# ╔═╡ 30fe4dcc-1424-4294-9818-a92955a7a5f1
sampler_packages = let deps = Dict(p.name => p for p in values(Pkg.dependencies()))
	DataFrame(map(["BayesianWorkflowDHMCPlutoSupport", "DynamicHMC", "TransformVariables",
			"TransformedLogDensities", "LogDensityProblems", "LogDensityProblemsAD", "ForwardDiff"]) do name
		p = get(deps, name, nothing)
		(package = name, version = isnothing(p) || isnothing(p.version) ? missing : string(p.version))
	end)
end

# ╔═╡ f5b90692-dea4-4ff6-bb15-deaa9a79a064
md"
A short record of the rest of the environment, the kind of stamp to save next to results that go into a report:
"

# ╔═╡ 1aa35e20-bc58-41b5-8d06-f07598594245
environment_record = (
	date = Libc.strftime("%Y-%m-%d %H:%M", time()),
	julia = string(VERSION),
	dynamichmc = string(pkgversion(DynamicHMC)),
	os = string(Sys.KERNEL, " ", Sys.MACHINE),
	cpu = strip(Sys.cpu_info()[1].model),
	threads = Threads.nthreads(),
)

# ╔═╡ 32f81175-eea5-4c45-92ff-41fbcf26c603
md"
Together with the commit of the notebook repository (see the provenance record in notebook 15.02), the seed, and the package manifest, this identifies how a result was computed. Whether a rerun on different hardware or with newer software gives *practically* the same result is then a question that can be checked, as above with the seeds. The DynamicHMC models need no CmdStan installation; CmdStan's version matters only for the comparison with Stan below, where it is recorded with the Stan results.
"

# ╔═╡ 4f9408ea-f40a-4881-bfdb-b2b21d614075
md" ### Comparison with Stan.

###### The Stan programs of this notebook, run with CmdStan.jl with the same data and seeds, and both posteriors side by side (`z` is the difference of the means in units of Stan's posterior sd). Set `BWP_STAN=true` (and have a CmdStan installation) to run them."

# ╔═╡ 1fdc07c6-6dba-49a6-950d-9aeb36be8e21
stan_repro = "
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0, 10);
  sigma ~ exponential(1);
  y ~ normal(mu, sigma);
}
";

# ╔═╡ 63675e26-4d1b-4d23-a816-f65e607288e3
# Set to true to fit the Stan programs and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ ce128f01-77a6-4b97-a763-b88b8fed218a
if compare_stan
	using CmdStan
end

# ╔═╡ 6ab4092a-9b46-4312-9aa1-dc220fade88c
if compare_stan
	res_repro = compare_with_stan("reproducible", stan_repro, data_repro, post_a; seed = 1541)
	res_repro.comparison
end

# ╔═╡ aa426cce-1e1b-409a-b8cd-490e40652975
md"
CmdStan is not a Julia package, so its version is not in the manifest; it is read from the CmdStan installation that ran the comparison:
"

# ╔═╡ 72aa82c2-9290-4e89-8742-1210070fec7e
if compare_stan
	stan_environment_record = (
		cmdstan = let mk = joinpath(cmdstan_home(), "makefile")
			lines = isfile(mk) ? filter(startswith("CMDSTAN_VERSION"), readlines(mk)) : String[]
			isempty(lines) ? basename(rstrip(cmdstan_home(), '/')) : strip(split(first(lines), "=")[end])
		end,
		cmdstan_jl = string(pkgversion(CmdStan)),
	)
end

# ╔═╡ 4efb51b3-b7e9-4d57-924a-2e8a824d4689
if compare_stan
	stan_comparison = vcat(res_repro.comparison; cols = :union)
end

# ╔═╡ 300aab6d-65a6-4faa-9023-ba14bc4b1c7e
md"
###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another; the first run of a model includes Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`), and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable).
"

# ╔═╡ 03cda271-3c42-42e7-903b-e95579f1416f
if compare_stan
	stan_timing = DataFrame([res_repro.timing])
end

# ╔═╡ Cell order:
# ╠═7e06fbe4-431a-4405-9839-80871e5e04e1
# ╠═0ea5e861-f88b-4693-b9b9-b4f6339c1383
# ╠═7297438c-335d-400c-817d-2df1c5a0cb69
# ╟─3062f5ba-1b8f-4a09-b017-00941b21cfa9
# ╟─639c3542-d259-4052-b55c-7adb54c5a4dc
# ╠═416d2454-bd5f-4615-9450-78759ba1da65
# ╟─6b06ee3e-451d-4887-b41d-5bd58e034afb
# ╟─0dbfdf2d-31a4-49bb-84a6-c05303bd4d88
# ╟─181da8be-b7fd-4ba9-91d9-338f10dce869
# ╠═6458a7dc-243e-495f-baec-488c8d1814d6
# ╠═081b7574-e9eb-4b28-9787-fb626ca1b5d8
# ╟─5452a2f6-77b9-4f0a-bc3d-3363198dc685
# ╠═8f396770-da7c-4934-9bd6-8b1038fecc2c
# ╠═9e5bdcda-7724-409d-bf11-b3defc2b3a4a
# ╟─e7a74b52-3472-450e-8cc0-5803aa60bf9a
# ╟─e59d0a2b-f701-48a9-9b33-c4db4aca8f59
# ╟─4c55cca4-de54-44e9-8b32-98879a266453
# ╠═a6671fe5-3551-44b1-8b4f-b72edd36a6d7
# ╟─4e60734f-f7ca-492e-84b3-94afc5233ace
# ╟─81ededfa-0220-42ab-b80c-e067b16756f2
# ╟─0708659e-9126-4881-9e0d-70d872648fa0
# ╠═81864849-5b41-49fc-bf57-bde684ceed1c
# ╟─b83c157e-00af-49d2-a238-a3c236faacb6
# ╠═a9ff0f3e-9e57-4659-8082-c3c7c9fb70a1
# ╠═c7d9342d-5b12-4207-8581-bc3cdab22330
# ╠═f7446676-6159-4b81-9067-9d4e41d0d836
# ╟─8f054ccf-e44b-4e9f-9915-15422ae433ee
# ╟─acf18af7-7329-4ec7-b146-193d78c8f4d2
# ╟─8e2c9681-d52d-453c-a649-e4f98614376a
# ╠═d4d87f16-020a-4777-80e9-b79c18a2151f
# ╟─c6113dd3-8d32-4499-bfe0-a961c3f95b5b
# ╠═8e830821-f0c3-4e5c-ab7c-02299d75e0e0
# ╟─560370fe-f62d-4952-9fe4-f2f6fcd9141c
# ╠═30fe4dcc-1424-4294-9818-a92955a7a5f1
# ╟─f5b90692-dea4-4ff6-bb15-deaa9a79a064
# ╠═1aa35e20-bc58-41b5-8d06-f07598594245
# ╟─32f81175-eea5-4c45-92ff-41fbcf26c603
# ╟─4f9408ea-f40a-4881-bfdb-b2b21d614075
# ╠═1fdc07c6-6dba-49a6-950d-9aeb36be8e21
# ╠═63675e26-4d1b-4d23-a816-f65e607288e3
# ╠═ce128f01-77a6-4b97-a763-b88b8fed218a
# ╠═6ab4092a-9b46-4312-9aa1-dc220fade88c
# ╟─aa426cce-1e1b-409a-b8cd-490e40652975
# ╠═72aa82c2-9290-4e89-8742-1210070fec7e
# ╠═4efb51b3-b7e9-4d57-924a-2e8a824d4689
# ╟─300aab6d-65a6-4faa-9023-ba14bc4b1c7e
# ╠═03cda271-3c42-42e7-903b-e95579f1416f
