### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 64c04d95-05b6-4cca-8d8f-4c44f0fb1990
using Pkg

# ╔═╡ 06b24bba-df80-45ca-979d-e15294612385
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 2cebb50d-687a-40d6-a5fd-9d4d27f8685b
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ fecce861-b439-402a-a9cd-371a29f43961
md" ## Chapter 15.2 - Statistical modeling as software development: version control."

# ╔═╡ 14a901cd-7ebe-4374-915a-d8d6437ee8c2
md" ##### Set page layout for notebook."

# ╔═╡ fcf2237e-e30f-4edb-9015-fd82cb5fedeb
notebook_layout()

# ╔═╡ 3b58a693-2460-4509-9cca-2eb4cfc2c723
md"""
Chapter 15 of the book has no code. Section 15.2 recommends version control (Git) as the first piece of infrastructure in a project: it lets you go back to a version that worked, see exactly what changed between versions, and merge work done separately. Small changes to one model are tracked by version control, but clearly different models go in different files so they are easy to compare, and commit messages keep notes of the findings and decisions of the iterative model building. Version control is not just for code but also for reports, graphs and data, and "release candidate" versions that go with a milestone report or publication get a label (a tag) instead of names like `_final_final_161020.pdf`.

This notebook runs `git` in a temporary folder to show these steps for a model, and how to record which version of the code produced a result. The CmdStan notebook versions a Stan program; here the versioned file is the Julia source of the DynamicHMC model (its log density and transformation), which is read back from the repository and evaluated. It needs `git` on the path (on macOS it comes with the Xcode command line tools).
"""

# ╔═╡ 8aa55777-9d8e-44a3-9392-17d2ec106114
git_version = try
	strip(read(`git --version`, String))
catch
	"git not found: install it (xcode-select --install on macOS) to run this notebook"
end

# ╔═╡ 482af910-8851-46cf-91ef-acd5f6968d8e
"""
    git(dir, args...)

Run `git args...` in `dir` and return its output without the final newline.
Commits are made with a fixed author, so the notebook does not depend on
the user's git configuration.
"""
git(dir, args...) = strip(read(`git -C $dir -c user.name=Notebook -c user.email=notebook@example.com $args`, String));

# ╔═╡ b96bfd7a-3879-4b90-9daa-3e03af14f223
"""
    load_model(source)

Evaluate the Julia source of a model file: a NamedTuple with the log density
`logdensity(y, θ)` and the TransformVariables `transformation`.
"""
load_model(source) = include_string(@__MODULE__, source);

# ╔═╡ d4d0e0ed-85a1-46a1-9866-038204cc1eed
md" ### A repository with two versions of a model."

# ╔═╡ c2d132d3-47d5-4660-af4b-d727af99845f
md"
Pluto runs cells in the order of their dependencies, not their position, so each step below returns a value (a commit id or a tag) that the next step uses. That keeps the git commands in the right order.
"

# ╔═╡ b01e24f7-7c4e-4ba6-93c8-90a588e09de5
md"""
The first version of the measurement model:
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
  mu ~ normal(0, 20);
  sigma ~ exponential(0.5);
  y ~ normal(mu, sigma);
}
```
###### The DynamicHMC model is kept as Julia source, the content of the file `measurements.jl` in the repository, and evaluated with `load_model`. Stan's `exponential(0.5)` is a rate, Julia's `Exponential(2)` a scale.
"""

# ╔═╡ adaa3a90-244c-4ffa-a745-b9a4ca83101d
begin
	src_normal = """
	# Measurement model: y ~ normal(mu, sigma)
	(
		logdensity = (y, θ) -> logpdf(Normal(0, 20), θ.mu) + logpdf(Exponential(2), θ.sigma) +
			sum(yi -> logpdf(Normal(θ.mu, θ.sigma), yi), y),
		transformation = as((mu = asℝ, sigma = asℝ₊)),
	)
	"""
	model_normal = load_model(src_normal)
end;

# ╔═╡ f7bbd0c2-5919-41d6-a5ee-4c4b46285da0
md"""
The second version, with a Student-``t`` measurement model:
```stan
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
  real<lower=1> nu;
}
model {
  mu ~ normal(0, 20);
  sigma ~ exponential(0.5);
  nu ~ gamma(2, 0.1);
  y ~ student_t(nu, mu, sigma);
}
```
###### Stan's `gamma(2, 0.1)` has rate 0.1, Julia's `Gamma(2, 10)` scale 10; `real<lower=1>` is `as(Real, 1, ∞)`, and the location-scale Student-``t`` density is that of `TDist(nu)` at ``(y - \mu)/\sigma``, minus ``\log \sigma``.
"""

# ╔═╡ 23c57aee-740e-4cdc-ba26-e53157718d2b
begin
	src_student = """
	# Measurement model: y ~ student_t(nu, mu, sigma)
	(
		logdensity = (y, θ) -> logpdf(Normal(0, 20), θ.mu) + logpdf(Exponential(2), θ.sigma) +
			logpdf(Gamma(2, 10), θ.nu) +
			sum(yi -> logpdf(TDist(θ.nu), (yi - θ.mu) / θ.sigma) - log(θ.sigma), y),
		transformation = as((mu = asℝ, sigma = asℝ₊, nu = as(Real, 1, ∞))),
	)
	"""
	model_student = load_model(src_student)
end;

# ╔═╡ 69367f9d-5c7a-496a-aff5-ee0d33a2b792
repo = let dir = mktempdir()
	git(dir, "init", "-q", "-b", "main")
	dir
end

# ╔═╡ 83158b6b-04cf-45e4-81b3-7c9d4e9ea973
commit_1 = begin
	write(joinpath(repo, "measurements.jl"), src_normal)
	git(repo, "add", "measurements.jl")
	git(repo, "commit", "-q", "-m", "Normal model for the measurements")
	git(repo, "rev-parse", "--short", "HEAD")
end

# ╔═╡ bf314d50-5d05-4fdb-8ab3-648f940e33c3
md"
The first report is written from this version, so it gets a tag:
"

# ╔═╡ 41aa4176-386d-4619-b006-e6890d60e3e0
tag_1 = begin
	commit_1
	git(repo, "tag", "-a", "report-1", "-m", "Version used for the first report")
	"report-1"
end

# ╔═╡ f809eeee-3e84-4271-a6d4-c8a3a59cdd9e
md"
A posterior predictive check then shows a few measurements far from the rest, and the model is changed to a Student-``t``. The commit message says why:
"

# ╔═╡ 45e5962f-b658-4d66-bc12-5f379304261d
commit_2 = begin
	tag_1
	write(joinpath(repo, "measurements.jl"), src_student)
	git(repo, "commit", "-q", "-a", "-m",
		"Student-t measurement model: predictive checks showed 3 outliers the normal model cannot produce")
	git(repo, "rev-parse", "--short", "HEAD")
end

# ╔═╡ e67872c1-1db4-43e2-9e81-c5d49987b218
Base.Text(git(repo, "log", "--oneline", "--decorate", commit_2))

# ╔═╡ e3e17b3c-7868-4589-95b4-961390af87a4
md"
What changed since the report, line by line:
"

# ╔═╡ a1548e3e-d258-41ff-82ac-74651e7c7819
Base.Text(git(repo, "diff", tag_1, commit_2, "--", "measurements.jl"))

# ╔═╡ f14c9d73-200b-4c85-8eac-e8ebb97b9201
md" ### Going back to an earlier version."

# ╔═╡ 8133520f-92e7-4c6a-bc47-7f7c48d8ff1e
md"
The model behind the first report can be recovered from the tag at any time, without keeping a copy around:
"

# ╔═╡ 0eac50ec-1139-43ee-b3f6-78f01da23113
src_report_1 = (commit_2; git(repo, "show", "$(tag_1):measurements.jl"))

# ╔═╡ c233a7b1-929f-4c26-9a35-b7b2ef8b2c2e
strip(src_report_1) == strip(src_normal)

# ╔═╡ 31b458ca-be59-462f-a457-a8164b90157b
md"
Both versions, as read back from the repository, are evaluated, and each carries the commit it came from:
"

# ╔═╡ 70162070-bb87-40d5-9011-5cbd1604eadd
versions = [
	("report-1", git(repo, "rev-parse", "--short", "$(tag_1)^{commit}"), load_model(src_report_1)),
	("main", commit_2, load_model(git(repo, "show", "$(commit_2):measurements.jl")))];

# ╔═╡ 40bd2682-cba8-4fbf-a142-dd6a98aef7cb
md"
Both are fitted to the same data. Three of the 40 measurements are outliers:
"

# ╔═╡ 73d00daf-1570-4000-9826-cb78d2977c47
begin
	y_meas = 10 .+ randn(Xoshiro(1521), 40)
	y_meas[1:3] .= [25.0, -8.0, 30.0]
	version_posts = map(versions) do (label, commit, m)
		posterior_df(dhmc_sample(θ -> m.logdensity(y_meas, θ), m.transformation; rng = Xoshiro(1)))
	end
	DataFrame(map(zip(versions, version_posts)) do ((label, commit, _), post)
		(version = label, commit = commit, mean_mu = mean(post.mu), sd_mu = std(post.mu), mean_sigma = mean(post.sigma))
	end)
end

# ╔═╡ 5101393b-a3d5-4141-8dd6-10949a1da884
md"
The normal model is pulled toward the outliers and has a larger ``\sigma``; the Student-``t`` model gives a location near 10, where the data were simulated. With the commit id next to each result, there is no question which version of the model produced which number.
"

# ╔═╡ c35c3085-c14e-4e9e-ad89-78ad34e7d609
md" ### This project under version control."

# ╔═╡ 6adafcb3-d59b-4328-8aeb-98109f655977
md"
The notebooks and the support package are each a Git repository. A result is only traceable to a commit if the files had no uncommitted changes when it was made, so a provenance record contains both the commit and whether the working tree was clean:
"

# ╔═╡ d3bb433f-ea56-421a-ba8f-d0c2d0e11805
"""
    provenance(dir)

The current commit of the git repository at `dir` and whether it has
uncommitted changes (`dirty`), or `nothing` if `dir` is not a repository.
"""
function provenance(dir)
	isdir(joinpath(dir, ".git")) || return nothing
	(commit = git(dir, "rev-parse", "--short", "HEAD"),
	 dirty = !isempty(git(dir, "status", "--porcelain")))
end;

# ╔═╡ e1d09588-2a81-43e7-8186-6706074d1e91
DataFrame(map(["BayesianWorkflowDHMCPluto", "BayesianWorkflowDHMCPlutoSupport"]) do name
	p = provenance(expanduser("~/.julia/dev/$name"))
	(repository = name, commit = isnothing(p) ? missing : p.commit, uncommitted_changes = isnothing(p) ? missing : p.dirty)
end)

# ╔═╡ 6a6fd55c-26d3-4636-83e7-d024cf27571c
let dir = expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto")
	Base.Text(isnothing(provenance(dir)) ? "not a git repository" : git(dir, "log", "--oneline", "-5"))
end

# ╔═╡ 5f51ea77-dce6-4575-ac14-d8328097eda2
md"
In this project the models live as Julia code inside the notebooks (and the Stan programs they translate as strings in the comparison sections), so a notebook file is the unit that is versioned: each chapter is committed separately, and the data a notebook uses are versioned with the support package (`data/`). The repositories are public on GitHub, so anyone can see which code and data produced a figure. For models that guide policy decisions the book points to a public repository as a way to make clear which model, data, inference settings and scripts were used for a report, with the Imperial College COVID-19 models and scripts (Flaxman et al. 2020) as an example.
"

# ╔═╡ bc6fb7aa-6042-4cb2-91bf-c8d9cf9c07c2
md" ### Comparison with Stan.

###### The Stan programs of this notebook, run with CmdStan.jl with the same data and seeds, and both posteriors side by side (`z` is the difference of the means in units of Stan's posterior sd). Set `BWP_STAN=true` (and have a CmdStan installation) to run them."

# ╔═╡ 1154a833-e0d0-4a81-aa55-48326e6830f6
stan_normal = "
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0, 20);
  sigma ~ exponential(0.5);
  y ~ normal(mu, sigma);
}
";

# ╔═╡ 5e4d8636-7b7d-4ceb-afcc-c64195c4d611
stan_student = "
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
  real<lower=1> nu;
}
model {
  mu ~ normal(0, 20);
  sigma ~ exponential(0.5);
  nu ~ gamma(2, 0.1);
  y ~ student_t(nu, mu, sigma);
}
";

# ╔═╡ 4b78466c-d817-4113-95a6-445de9d985ea
# Set to true to fit the Stan programs and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation). The notebook tests set it with
# the environment variable BWP_STAN=true.
compare_stan = get(ENV, "BWP_STAN", "false") == "true"

# ╔═╡ d6b5909d-26f5-4255-a906-2ecae8327a7a
if compare_stan
	using CmdStan
end

# ╔═╡ 43bb7f7d-b366-4567-a241-99a110ce1f81
if compare_stan
	res_normal = compare_with_stan("normal", stan_normal, (N = 40, y = y_meas), version_posts[1]; seed = 1)
	res_normal.comparison
end

# ╔═╡ 0f9fa5a3-b879-4d30-bbee-72866131d913
if compare_stan
	res_student = compare_with_stan("student_t", stan_student, (N = 40, y = y_meas), version_posts[2]; seed = 1)
	res_student.comparison
end

# ╔═╡ bb5eb4b0-3b27-43c8-b69a-9a04647bbe61
if compare_stan
	stan_comparison = vcat(res_normal.comparison, res_student.comparison; cols = :union)
end

# ╔═╡ a446a590-8863-4b09-b493-2c67546cfdb4
md"
###### Elapsed times in seconds: `dhmc_s` is the DynamicHMC run (4 chains one after another; the first run of a model includes Julia's compilation), `stan_s` the CmdStan run (4 chains in parallel), `stan_chains_s` Stan's own time of the 4 chains summed (the number to compare with `dhmc_s`), and `stan_compile_s` the compilation of the Stan program (close to 0 when CmdStan.jl reuses an executable).
"

# ╔═╡ bd67a893-5135-4bc0-9294-48e0b51d0c0a
if compare_stan
	stan_timing = DataFrame([res_normal.timing, res_student.timing])
end

# ╔═╡ Cell order:
# ╠═64c04d95-05b6-4cca-8d8f-4c44f0fb1990
# ╠═06b24bba-df80-45ca-979d-e15294612385
# ╠═2cebb50d-687a-40d6-a5fd-9d4d27f8685b
# ╟─fecce861-b439-402a-a9cd-371a29f43961
# ╟─14a901cd-7ebe-4374-915a-d8d6437ee8c2
# ╠═fcf2237e-e30f-4edb-9015-fd82cb5fedeb
# ╟─3b58a693-2460-4509-9cca-2eb4cfc2c723
# ╠═8aa55777-9d8e-44a3-9392-17d2ec106114
# ╠═482af910-8851-46cf-91ef-acd5f6968d8e
# ╠═b96bfd7a-3879-4b90-9daa-3e03af14f223
# ╟─d4d0e0ed-85a1-46a1-9866-038204cc1eed
# ╟─c2d132d3-47d5-4660-af4b-d727af99845f
# ╟─b01e24f7-7c4e-4ba6-93c8-90a588e09de5
# ╠═adaa3a90-244c-4ffa-a745-b9a4ca83101d
# ╟─f7bbd0c2-5919-41d6-a5ee-4c4b46285da0
# ╠═23c57aee-740e-4cdc-ba26-e53157718d2b
# ╠═69367f9d-5c7a-496a-aff5-ee0d33a2b792
# ╠═83158b6b-04cf-45e4-81b3-7c9d4e9ea973
# ╟─bf314d50-5d05-4fdb-8ab3-648f940e33c3
# ╠═41aa4176-386d-4619-b006-e6890d60e3e0
# ╟─f809eeee-3e84-4271-a6d4-c8a3a59cdd9e
# ╠═45e5962f-b658-4d66-bc12-5f379304261d
# ╠═e67872c1-1db4-43e2-9e81-c5d49987b218
# ╟─e3e17b3c-7868-4589-95b4-961390af87a4
# ╠═a1548e3e-d258-41ff-82ac-74651e7c7819
# ╟─f14c9d73-200b-4c85-8eac-e8ebb97b9201
# ╟─8133520f-92e7-4c6a-bc47-7f7c48d8ff1e
# ╠═0eac50ec-1139-43ee-b3f6-78f01da23113
# ╠═c233a7b1-929f-4c26-9a35-b7b2ef8b2c2e
# ╟─31b458ca-be59-462f-a457-a8164b90157b
# ╠═70162070-bb87-40d5-9011-5cbd1604eadd
# ╟─40bd2682-cba8-4fbf-a142-dd6a98aef7cb
# ╠═73d00daf-1570-4000-9826-cb78d2977c47
# ╟─5101393b-a3d5-4141-8dd6-10949a1da884
# ╟─c35c3085-c14e-4e9e-ad89-78ad34e7d609
# ╟─6adafcb3-d59b-4328-8aeb-98109f655977
# ╠═d3bb433f-ea56-421a-ba8f-d0c2d0e11805
# ╠═e1d09588-2a81-43e7-8186-6706074d1e91
# ╠═6a6fd55c-26d3-4636-83e7-d024cf27571c
# ╟─5f51ea77-dce6-4575-ac14-d8328097eda2
# ╟─bc6fb7aa-6042-4cb2-91bf-c8d9cf9c07c2
# ╠═1154a833-e0d0-4a81-aa55-48326e6830f6
# ╠═5e4d8636-7b7d-4ceb-afcc-c64195c4d611
# ╠═4b78466c-d817-4113-95a6-445de9d985ea
# ╠═d6b5909d-26f5-4255-a906-2ecae8327a7a
# ╠═43bb7f7d-b366-4567-a241-99a110ce1f81
# ╠═0f9fa5a3-b879-4d30-bbee-72866131d913
# ╠═bb5eb4b0-3b27-43c8-b69a-9a04647bbe61
# ╟─a446a590-8863-4b09-b493-2c67546cfdb4
# ╠═bd67a893-5135-4bc0-9294-48e0b51d0c0a
