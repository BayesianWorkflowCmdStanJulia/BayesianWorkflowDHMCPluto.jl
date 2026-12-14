# Todo: translation status

The models of the BayesianWorkflowCmdStanPluto notebooks (`notebooks/BW`) will be translated to DynamicHMC.jl one notebook at a time. Every translated notebook will end with the Stan version of its models and a `compare_with_stan` table; a translation counts as done when the posterior means agree with Stan's within about 0.1 posterior sd (|z| < 0.1).

So far 4 of the 110 CmdStan notebooks are translated (the status table below); `00-A first pass through the workflow` is translated as `00-Getting started`.

Open points:

* `sbc_run` (SBC with CmdStan.jl, BayesianWorkflowCmdStanPlutoSupport) is not in BayesianWorkflowDHMCPlutoSupport. The SBC notebooks (chapter 14 and others using `sbc_run`) need a DynamicHMC equivalent, e.g. a `dhmc_sbc_run(model, t, generate, S; vars, M)` built on `dhmc_sample` and `sbc_rank`, once they are translated.

| CmdStan notebook | Status |
|:--|:--|
| 00-A first pass through the workflow | [x] `stan_linreg`, in `00-Getting started`, compared with Stan (largest \|z\| 0.025) |
| 01-Bayesian theory and Bayesian practice | [x] 2 models, compared with Stan (largest \|z\| 0.10: sigma of the flat-prior model, whose posterior has infinite variance); least-squares line 49.4 + 1.5x as the book; b 0.03 (sd 0.20), book 0.02 (0.20) |
| 02-Statistical modeling and workflow | [x] 4 models (5 fits), compared with Stan (largest \|z\| 0.07); simulated data only (the chapter has no code or numbers); scenario 4 sigma 0.69 ≈ √0.5, as described |
| 03-Computational tools | [x] 4 models, compared with Stan (largest \|z\| 0.04); bioassay a 0.61 (0.79), b 6.38 (2.52), book 0.64 (0.76), 6.50 (2.52); LD50 -0.086 (-0.290, 0.140), book -0.0826 (-0.277, 0.146) |
| 04-Introduction to workflow | [ ] not yet translated |
| 05.01-Initial models and assumptions | [ ] not yet translated |
| 05.06-Prior distribution | [ ] not yet translated |
| 05.09-Prior predictive checking | [ ] not yet translated |
| 05.10-Tail behavior | [ ] not yet translated |
| 05.11-Exercises | [ ] not yet translated |
| 06.01-Simulation to express inference | [ ] not yet translated |
| 06.02-Point estimates and uncertainties | [ ] not yet translated |
| 06.03-Measurement error experiment | [ ] not yet translated |
| 06.04-Simulating a process and inference | [ ] not yet translated |
| 06.05-Exercises | [ ] not yet translated |
| 07.01-Poststratification | [ ] not yet translated |
| 07.02-Causal inference as generalization | [ ] not yet translated |
| 07.03-From inference to decision | [ ] not yet translated |
| 07.05-Exercises | [ ] not yet translated |
| 08.01-Displaying high-dimensional inference | [ ] not yet translated |
| 08.02-Posterior predictive checking | [ ] not yet translated |
| 08.03-Cross validation checking | [ ] not yet translated |
| 08.04-Influence of individual data points | [ ] not yet translated |
| 08.05-Influence of likelihood and prior information | [ ] not yet translated |
| 08.06-Exercises | [ ] not yet translated |
| 09.03-Visualizing models in relation to each other | [ ] not yet translated |
| 09.04-Model selection using predictive performance | [ ] not yet translated |
| 09.06-Stacking and predictive model averaging | [ ] not yet translated |
| 09.07-Model expansion | [ ] not yet translated |
| 09.08-Exercises | [ ] not yet translated |
| 10.01-Degenerate analyses | [ ] not yet translated |
| 10.05-Simulated-data experimentation | [ ] not yet translated |
| 10.06-Exercises | [ ] not yet translated |
| 11.01-The typical set | [ ] not yet translated |
| 11.04-How many chains and iterations | [ ] not yet translated |
| 11.06-How many digits to report | [ ] not yet translated |
| 11.08-Exercises | [ ] not yet translated |
| 11.09-Exercises, Gaussian process and HMC | [ ] not yet translated |
| 12.02-Discovering computational challenges | [ ] not yet translated |
| 12.03-Failure modes and steps forward | [ ] not yet translated |
| 12.04-Using modeling ideas to address computing problems | [ ] not yet translated |
| 12.06-Exercises | [ ] not yet translated |
| 12.07-Exercises, declining exponentials and treatment error models | [ ] not yet translated |
| 13.01-Approximations based on posterior modes | [ ] not yet translated |
| 13.02-Variational inference and Pathfinder | [ ] not yet translated |
| 13.03-Simulation-based inference | [ ] not yet translated |
| 13.04-Divide-and-conquer algorithms | [ ] not yet translated |
| 13.05-Fitting simpler models | [ ] not yet translated |
| 13.08-Exercises | [ ] not yet translated |
| 13.09-Exercises, MRP and variational inference | [ ] not yet translated |
| 14.01-The process of simulation-based calibration checking | [ ] not yet translated |
| 14.02-Visual and numerical calibration diagnostics | [ ] not yet translated |
| 14.03-Incorporating calibration checking into workflow | [ ] not yet translated |
| 14.05-Exercises | [ ] not yet translated |
| 14.06-Exercises, SBC for the bioassay model | [ ] not yet translated |
| 14.07-Exercises, SBC for the exam model | [ ] not yet translated |
| 15.01-Writing code for single or multiple uses | [ ] not yet translated |
| 15.02-Version control | [ ] not yet translated |
| 15.03-Testing as you go | [ ] not yet translated |
| 15.04-Making it essentially reproducible | [ ] not yet translated |
| 15.05-Making it readable and maintainable | [ ] not yet translated |
| 15.06-Exercises | [ ] not yet translated |
| 16.01-Model for two movies | [ ] not yet translated |
| 16.02-Extending the model to J movies | [ ] not yet translated |
| 16.03-Item-response model for raters and movies | [ ] not yet translated |
| 17.01-Priors for linear models | [ ] not yet translated |
| 17.02-Priors for linear multilevel models | [ ] not yet translated |
| 17.03-Priors for generalized linear multilevel models | [ ] not yet translated |
| 17.04-Model checking | [ ] not yet translated |
| 18.01-Initial models | [ ] not yet translated |
| 18.02-Model extension and sensitivity analysis | [ ] not yet translated |
| 18.03-Model refinement and treatment effect | [ ] not yet translated |
| 18.04-Sensitivity to the data model and predictive performance | [ ] not yet translated |
| 19.01-A test with uncertain sensitivity and specificity | [ ] not yet translated |
| 19.02-Hierarchical model for varying testing conditions | [ ] not yet translated |
| 19.03-Prior sensitivity analysis | [ ] not yet translated |
| 19.04-Extensions of the model | [ ] not yet translated |
| 20.01-Mixture model for a time series competition | [ ] not yet translated |
| 21.01-A series of models | [ ] not yet translated |
| 21.02-Further model checking | [ ] not yet translated |
| 21.03-Summarizing inferences and simulated-data experimentation | [ ] not yet translated |
| 22.01-Synthetic data and censoring | [ ] not yet translated |
| 22.02-Censoring as missing data and discrete outcomes | [ ] not yet translated |
| 23.01-Finding the bug | [ ] not yet translated |
| 23.02-Prior rankings and a discrete-data model | [ ] not yet translated |
| 23.03-Evaluating models based on predictive accuracy | [ ] not yet translated |
| 24.01-Poisson and negative binomial models | [ ] not yet translated |
| 24.02-Poisson model with varying intercepts | [ ] not yet translated |
| 24.03-Zero-inflated negative binomial model | [ ] not yet translated |
| 25.01-Logistic regression and a model from first principles | [ ] not yet translated |
| 25.02-Model expansion for the new data | [ ] not yet translated |
| 26.01-A hidden Markov model for white shark movements | [ ] not yet translated |
| 26.02-State decoding and model checking | [ ] not yet translated |
| 26.03-Covariates in the transition probabilities | [ ] not yet translated |
| 26.04-Varying intercepts by track | [ ] not yet translated |
| 27.01-The data and additive decompositions | [ ] not yet translated |
| 27.02-Gaussian process models and the inference workflow | [ ] not yet translated |
| 27.03-Special days and priors for the day-of-year effects | [ ] not yet translated |
| 27.04-The final model | [ ] not yet translated |
| 28.01-Priors for regression coefficients | [ ] not yet translated |
| 28.02-Marginal posteriors and model checking | [ ] not yet translated |
| 28.03-Projection predictive variable selection | [ ] not yet translated |
| 29.01-Fitting and understanding the model | [ ] not yet translated |
| 29.02-Non-centered parameterizations | [ ] not yet translated |
| 29.03-Centered parameterization and comparison to lme4 | [ ] not yet translated |
| 30.01-The simplified model | [ ] not yet translated |
| 30.02-The full model | [ ] not yet translated |
| 31.01-Developing the mixture submodel | [ ] not yet translated |
| 31.02-Developing the logistic regression submodel | [ ] not yet translated |
| 31.03-Putting it together | [ ] not yet translated |

## Notes by chapter

Comparison with the book and deviations of the translated notebooks. The comparison with Stan of every model is in BayesianWorkflow.jl's `results/dhmc`.

### Chapter 1: Bayesian theory and Bayesian practice

* Book (Section 1.3): least-squares line y = 49.4 + 1.5x, as the book. With the informative prior, b has mean 0.033 (sd 0.199), book 0.02 (0.20); a 48.82 (sd 0.50). The prior uses mu_a = 48.8 (the book's text and figure), not the 45.8 of `sexratio.R`.
* Exercise 1.3(b): the posterior mean of b goes from 0.001 (sigma_b = 0.05) to 1.52 (sigma_b = 10), back towards the least-squares 1.5.
* The least-squares fit uses `dhmc_quap` (Optim) instead of CmdStan's `Optimize()`.
* The flat-prior model's sigma has |z| 0.10: with flat priors and N = 5 the posteriors of b and sigma have infinite variance (sample sds 12.6 with DynamicHMC, 8.7 with Stan), so z is Monte Carlo noise.

### Chapter 2: Statistical modeling and workflow

* The chapter has no code, data or numbers; the data are simulated as in the CmdStan notebook, and the results agree with what that notebook describes: in scenarios 1 and 2 all 90% intervals cover the true values; in scenario 3 the linear model misfits (elpd_loo -145.8 against -69.3 for the quadratic model); in scenario 4 the 90% interval of sigma is (0.650, 0.731), median 0.688 ≈ √0.5. Dishes: theta 0.76 (sd 0.51).
* The generated quantities (`log_lik`, `y_rep`) are computed in Julia with `pointwise_loglik` and a seeded rng. The buggy model keeps sigma (not sigma²) in its generated quantities, as the CmdStan notebook's `replace`d Stan program does.

### Chapter 3: Computational tools

* Book (Section 3.5, pp. 31-33): bioassay a 0.61 (sd 0.79), b 6.38 (2.52), book 0.64 (0.76) and 6.50 (2.52); Stan with the same seed gives a 0.59 and b 6.36, so the gap is the book's own Monte Carlo run. LD50 (log scale) -0.086 (90% -0.290, 0.140), book -0.0826 (-0.277, 0.146); Pr(category 4) 0.999, as the book concludes. Centered model a 0.59 (0.76), b 6.35 (2.50), book (brms) 0.61 (0.79) and 6.37 (2.58).
* Exercise 3.4: coverage 0.89 for a and 0.95 for b (same simulated data as the CmdStan notebook, DynamicHMC fits). Honesty game: p 0.706 (sd 0.073).
* Stan's pedantic warnings (`stanc_warnings`) need CmdStan, so they are shown in the comparison section (`BWP_STAN=true`). `sampler_diagnostics` and `fit_summary` become `tree_summary`, `draws_summary` and `dhmc_summary`; there is no `lp__`.
