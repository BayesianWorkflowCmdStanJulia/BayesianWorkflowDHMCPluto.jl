# Translating a Stan model to DynamicHMC

> The examples below come from the Statistical Rethinking translation ([StatisticalRethinkingDHMCPluto](https://github.com/StatisticalRethinkingJulia/StatisticalRethinkingDHMCPluto.jl)); the same rules apply to the Bayesian Workflow models. `notebooks/BW/00-Getting started.jl` shows one Bayesian Workflow model translated.

A Stan program becomes three pieces of Julia:

| Stan | DynamicHMC |
|------|------------|
| `data { ... }` | fields of a struct, e.g. `struct M4_1{T}; height::T; end` |
| `model { ... }` | the struct's call method: `(m::M4_1)(θ)` returns the log density |
| `parameters { ... }` constraints | a TransformVariables.jl transformation `t` |
| `transformed parameters` / `generated quantities` | plain Julia on the draws in `posterior_df(r)` |
| `generated quantities { vector[N] log_lik; ... }` | a `loglik_terms(m, θ)` method, evaluated per draw by `pointwise_loglik` |

`TransformedLogDensity(t, model)` adds the log Jacobian of `t`, so the model is
written on the constrained scale, exactly as in Stan.

## Layout of a notebook

Each Stan model of the CmdStan notebook is shown as Stan code in a markdown
cell, directly followed by the cell with its DynamicHMC model. The Stan
programs themselves are run at the end of the notebook with
`compare_with_stan`, to compare the posteriors. These cells only run when
`compare_stan` is `true` (the environment variable `BWP_STAN=true`, or set it
in its cell); only then is CmdStan.jl loaded (`using CmdStan`, which also
loads the CmdStan extension of the support package). CmdStan.jl is not a
dependency of this project: add it to your default environment to run them.
The notebook ends with
`stan_timing`, the elapsed times of both runs:

* `dhmc_s`: the DynamicHMC run, 4 chains one after another. The first run of
  a model includes Julia's compilation of its code.
* `stan_s`: the CmdStan run, 4 chains in parallel (threads).
* `stan_chains_s`: Stan's own time of the 4 chains, summed; the number to
  compare with `dhmc_s`.
* `stan_compile_s`: compiling the Stan program; close to 0 when CmdStan.jl
  reuses an executable it built before.

## Statements

| Stan | Julia |
|------|-------|
| `x ~ normal(m, s);` (scalar) | `logpdf(Normal(m, s), x)` |
| `y ~ normal(mu, sigma);` (vector y, scalar parameters) | `loglikelihood(Normal(mu, sigma), y)` |
| `y ~ normal(mu, sigma);` (vector mu) | `sum(logpdf.(Normal.(mu, sigma), y))` |
| `target += f;` | add `f` to the returned value |
| `y ~ bernoulli_logit(eta);` | `sum(logpdf.(BernoulliLogit.(eta), y))` |
| `y ~ binomial_logit(n, eta);` | `sum(binomial_logit_lpmf.(y, n, eta))` |
| `y ~ poisson_log(eta);` | `sum(poisson_log_lpmf.(y, eta))` |
| `y ~ categorical_logit(s);` | `sum(k -> categorical_logit_lpmf(k, s), y)` |

`binomial_logit_lpmf`, `poisson_log_lpmf` and `categorical_logit_lpmf` come with
BayesianWorkflowDHMCPlutoSupport. They work on the scale of the linear predictor, as Stan's functions do. Do not
use `logpdf(Binomial(n, logistic(eta)), k)` instead: during warmup `logistic(eta)` can
round to exactly 1 and `Binomial` then throws an error.

When a probability parameter is passed to a distribution directly, as in
`logpdf(Binomial(n, p), k)` with `p` from `as𝕀`, warmup can round `p` to exactly 0 or 1;
the automatic differentiation then makes `Binomial`'s argument check fail. Use
`Binomial(n, p; check_args = false)`: the log density is `-Inf` there and the step is
rejected, as in Stan.

Index parameter vectors per observation, as in `a[actor[i]] + b[treatment[i]]`, in a
loop. When every observation has the same linear predictor (m11.13), sum over the counts
of each outcome instead of over the observations. When the predictor differs per
observation (m11.14), a tuple for the scores avoids allocating a vector each time.

Stan's `Sample(delta = 0.99)` is
`dhmc_sample(...; warmup_stages = default_warmup_stages(; stepsize_adaptation = DualAveraging(δ = 0.99)))`.

Stan's normal is parameterised by sd, like Distributions.jl's. Stan's
`exponential(rate)` is `Exponential(1 / rate)`, and `cauchy`/`student_t` map to
`Cauchy` and `LocationScale(m, s, TDist(nu))`.

Drop constant terms only consistently: `~` in Stan drops them, `logpdf` keeps them;
both give the same posterior.

## Constraints

| Stan | TransformVariables |
|------|--------------------|
| `real x;` | `asℝ` |
| `real<lower=0> x;` | `asℝ₊` |
| `real<lower=a, upper=b> x;` | `as(Real, a, b)` |
| `vector[K] b;` | `as(Vector, K)` |
| `vector<lower=0>[K] s;` | `as(Vector, asℝ₊, K)` |
| `simplex[K] p;` | `UnitSimplex(K)` |
| `cholesky_factor_corr[K] L;` | `CorrCholeskyFactor(K)` |
| `corr_matrix[K] R;` | `corr_cholesky_factor(K)` and form `L'L` |

A parameter that gets a bounded prior (e.g. `sigma ~ uniform(0, 50)`) should get
the same bounds in its transformation: Stan rejects values outside the support,
and the sampler must not propose them.

## Names

`transform` is exported by both DataFrames and TransformVariables; in a notebook
write `TransformVariables.transform(t, x)`.

## Index variables

Stan's `vector[k] a;` with `mu[i] = a[clade_id[i]]` becomes `a = as(Vector, k)`
in the transformation and `a[m.clade_id[i]]` in the model. A vectorized prior
`a ~ normal(0, 0.5)` becomes `sum(ai -> logpdf(Normal(0, 0.5), ai), a)`. The
draws are named `a.1`, `a.2`, …, as in Stan's `posterior_df`. See the 05.3
notebook.

## Families of models

When several Stan models of a notebook differ only in their predictors, one
struct can serve them all; see `Regression` in the support package, used from
the 05.1 notebook on. Its predictors are a NamedTuple keyed by the name of
their slope, and `transformation(m)` builds the matching transformation:

```julia
transformation(m::Regression) =
    as(NamedTuple{(:a, keys(m.x)..., :sigma)}((asℝ, map(_ -> asℝ, values(m.x))..., asℝ₊)))
```

## Quadratic approximation

CmdStan.jl's `quap(model; data, init)` becomes `dhmc_quap(model, t; init)`: the
same model and transformation as for `dhmc_sample`. The mode is that of the
posterior of the parameters themselves (no Jacobian), as in rethinking's
`quap()`; the covariance is the inverse negative Hessian there. CmdStan.jl's
`quap` estimates the covariance from Laplace draws, so its sds differ a little.

## Model comparison (PSIS, WAIC)

A Stan program for `compare_models` computes `log_lik` in `generated quantities`. In Julia,
give the model a method that returns the log likelihood of each observation, and write the
log density as prior plus its sum, so the likelihood is written once:

```julia
loglik_terms(m::M11_10, θ) =
    [poisson_log_lpmf(m.tools[i], θ.a[m.cid[i]] + θ.b[m.cid[i]] * m.P[i]) for i in eachindex(m.tools)]
(m::M11_10)(θ) = sum(x -> logpdf(Normal(3, 0.5), x), θ.a) +
    sum(x -> logpdf(Normal(0, 0.2), x), θ.b) + sum(loglik_terms(m, θ))
```

After sampling, `pointwise_loglik(θ -> loglik_terms(m, θ), r)` gives the draws × observations
matrix that `compare_models`, `psisloo` and `waic` take in place of a Stan fit:

```julia
compare_models("m11.9" => ll11_9, "m11.10" => ll11_10; criterion = :PSIS)
```

For a quadratic approximation (rethinking's `WAIC` and `PSIS` of a `quap` fit),
`pointwise_loglik(θ -> loglik_terms(m, θ), q; rng)` evaluates the same function
for 4000 draws of `dhmc_quap` result `q` (chapter 8).

## Generated quantities

Stan's `generated quantities` are computed from the draws after sampling. A
`log_lik` vector is `pointwise_loglik(θ -> loglik_terms(m, θ), r)` (see above); a
`y_rep` from `normal_rng` is a draws × observations matrix of `rand` calls on the
rows of `posterior_df(r)`, as in `notebooks/BW/00-Getting started.jl`. Use a seeded
`rng` so the notebook gives the same result each time.

## Diagnostics and simulation-based calibration

The convergence diagnostics of the book (`rhat`, `ess_bulk`, `ess_tail`,
`mcse_mean`, `draws_summary`, …) take an iterations × chains matrix:
`draws_matrix(r, "b")` for a DynamicHMC result, `draws_matrix(fit, "b")` for a
CmdStan.jl fit. `tree_summary(r)` replaces CmdStan's divergence and tree depth
diagnostics.

`sbc_run` of BayesianWorkflowCmdStanPlutoSupport runs CmdStan; it is not in the
DynamicHMC support package. An SBC loop there draws `(truth, data)`, fits with
`dhmc_sample`, thins the draws and computes `sbc_rank(truth, draws)` per parameter;
`sbc_gamma`, `sbc_ecdf_band` and `sbc_plot` work on the resulting ranks unchanged.
