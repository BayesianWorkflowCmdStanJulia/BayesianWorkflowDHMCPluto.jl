# Todo: translation status

The models of the BayesianWorkflowCmdStanPluto notebooks (`notebooks/BW`) will be translated to DynamicHMC.jl one notebook at a time. Every translated notebook will end with the Stan version of its models and a `compare_with_stan` table; a translation counts as done when the posterior means agree with Stan's within about 0.1 posterior sd (|z| < 0.1).

So far 110 of the 110 CmdStan notebooks are translated (the status table below); `00-A first pass through the workflow` is translated as `00-Getting started`.

Open points:

* `sbc_run` (SBC with CmdStan.jl, BayesianWorkflowCmdStanPlutoSupport) is not in BayesianWorkflowDHMCPlutoSupport. The SBC notebooks (chapter 14 and others using `sbc_run`) need a DynamicHMC equivalent, e.g. a `dhmc_sbc_run(model, t, generate, S; vars, M)` built on `dhmc_sample` and `sbc_rank`, once they are translated.

| CmdStan notebook | Status |
|:--|:--|
| 00-A first pass through the workflow | [x] `stan_linreg`, in `00-Getting started`, compared with Stan (largest \|z\| 0.025) |
| 01-Bayesian theory and Bayesian practice | [x] 2 models, compared with Stan (largest \|z\| 0.10: sigma of the flat-prior model, whose posterior has infinite variance); least-squares line 49.4 + 1.5x as the book; b 0.03 (sd 0.20), book 0.02 (0.20) |
| 02-Statistical modeling and workflow | [x] 4 models (5 fits), compared with Stan (largest \|z\| 0.07); simulated data only (the chapter has no code or numbers); scenario 4 sigma 0.69 ≈ √0.5, as described |
| 03-Computational tools | [x] 4 models, compared with Stan (largest \|z\| 0.04); bioassay a 0.61 (0.79), b 6.38 (2.52), book 0.64 (0.76), 6.50 (2.52); LD50 -0.086 (-0.290, 0.140), book -0.0826 (-0.277, 0.146) |
| 04-Introduction to workflow | [x] 8 models (14 fits compared), compared with Stan (largest \|z\| 0.56 on simulated exams, where the IRT posterior has a second mode that one Stan chain finds; 0.19 on the real data, below 0.11 for the other models); multilevel means 0.84/1.67/1.09/0.26, book 0.84/1.66/1.09/0.25; IRT medians -0.82/0.85/1.61, sigma_gamma 0.24, book -0.82/0.82/1.56, about 0.3 |
| 05.01-Initial models and assumptions | [x] 6 models (7 fits), compared with Stan (largest \|z\| 0.05); 8 schools mu 95% (-1.4, 18.5), book about (0, 16), from the uniform prior on tau, as with CmdStan |
| 05.06-Prior distribution | [x] 4 models (7 fits), compared with Stan (largest \|z\| 0.05); y = 3: theta 0.031 (sd 0.017), 90% (0.009, 0.064), book 0.03 (0.017), (0.008, 0.061); y = 0: phi 90% (-207, -10), book (-193, -72) |
| 05.09-Prior predictive checking | [x] no models, ported (prior simulation only) |
| 05.10-Tail behavior | [x] 3 models (6 fits), compared with Stan (largest \|z\| 0.05); Cauchy prior theta 1.26 and 9.78, book 1.3 and 9.8; bias model (ybar = 10) theta 0.24, bias 9.51, book 0.2 and 9.6 |
| 05.11-Exercises | [x] 4 models (7 fits), compared with Stan (largest \|z\| 0.07); beta blockers odds ratio 0.555 (0.34, 0.89); rounding model sigma 0.056, against 0.070 treated as exact (true 0.04) |
| 06.01-Simulation to express inference | [x] 3 models, compared with Stan (largest \|z\| 0.09); 80% intervals a (45.9, 51.6), b (1.73, 2.74), a/b (16.8, 29.6), book (47.6, 52.3), (1.5, 2.3), (20.6, 34.8) (the simulated data differ) |
| 06.02-Point estimates and uncertainties | [x] 4 models, compared with Stan (largest \|z\| 0.05); bioassay slope central 90% (2.84, 11.08), shortest (2.24, 10.17); the shortest interval of tau reaches 0 (the book gives no numbers) |
| 06.03-Measurement error experiment | [x] no Stan models (least squares), ported; the slope is attenuated from 0.3 to about 0.1, as in Figure 6.3 |
| 06.04-Simulating a process and inference | [x] 4 fits of one model (4 scenarios), compared with Stan (largest \|z\| 0.05); regression estimates 10.9 ± 0.6, 11.3 ± 0.8, 11.0 ± 0.8, 9.7 ± 1.1, book 9.7 ± 0.6, 9.7 ± 0.8, 10.5 ± 0.8, 7.3 ± 0.9 (the simulated data differ) |
| 06.05-Exercises | [x] 4 models, compared with Stan (largest \|z\| 0.07); exercise 6.4 coverage of 50% intervals 0.46, 0.56, 0.48; Latin square elpd_loo -128.6, log scale -128.4 |
| 07.01-Poststratification | [x] 1 model, compared with Stan (largest \|z\| 0.05); Figure 7.1 as with CmdStan (book 0.03/0.24, 0.11/0.03); MRP example simulated (no data) |
| 07.02-Causal inference as generalization | [x] 5 models (8 fits), compared with Stan (largest \|z\| 0.06); SATE/PATE linear -1.09/-0.71 (book -0.96/-0.60), quadratic -1.18/-0.77 (book -1.01/-0.61), logit -0.43/-0.30 (book -0.42/-0.29) (the simulated data differ) |
| 07.03-From inference to decision | [x] 1 model, compared with Stan (largest \|z\| 0.02); ORBITA with the Cochrane prior Pr(negative, small, large) 0.06/0.80/0.13, book 0.07/0.80/0.13 |
| 07.05-Exercises | [x] 2 models, compared with Stan (largest \|z\| 0.08); no numbers in the book; average predictive comparison of the incentive 0.058, Stan 0.058 |
| 08.01-Displaying high-dimensional inference | [x] no models, ported (forecast simulations only); Alaska 0.20 → 0.42, Pennsylvania 0.87 → 0.61, Mississippi 0.90/0.31, as the book |
| 08.02-Posterior predictive checking | [x] 4 models (5 fits), compared with Stan (largest \|z\| 0.09); Kilpisjärvi 50%/90% coverage 0.47/0.90 (the book gives only the POT p-value 0.43, not implemented); Figure 8.5 on simulated data |
| 08.03-Cross validation checking | [x] 1 model (2 fits), compared with Stan (largest \|z\| 0.23: mu of the binomial model, Monte Carlo error with bulk ESS about 100 in both samplers; beta-binomial 0.07); simulated data, LOO-PIT removes the S-shape of the posterior PIT as in Figure 8.9 |
| 08.04-Influence of individual data points | [x] 2 models (3 fits), compared with Stan (largest \|z\| 0.04); elpd difference 16.29 ± 4.44, book 16.4 ± 4.4 |
| 08.05-Influence of likelihood and prior information | [x] 2 models (3 fits), compared with Stan (largest \|z\| 0.06); sleep study slope 11.35 (weak prior) against 2.31 (narrow prior), the prior-data conflict of Figure 8.11 |
| 08.06-Exercises | [x] 7 models (8 fits), compared with Stan (largest \|z\| 0.05); a prior worth 56 NBA games (33, 88); three fits use 4000 draws per chain |
| 09.03-Visualizing models in relation to each other | [x] 4 models (12 fits), compared with Stan (largest \|z\| 0.08); PATE -0.02, -0.29, -0.29, -0.30 for models 1-4, as in Figure 9.1 |
| 09.04-Model selection using predictive performance | [x] 14 models (plus 19 exact LOO refits), compared with Stan (largest \|z\| 0.10); milk M4 vs M1 4.0 ± 2.5 (book 4.2 ± 2.4), sleep M3 vs M3t -39.8 ± 13.1 (book -41.7 ± 13.4), roaches M2 vs M3 -22.5 ± 6.7 (book -23.0 ± 6.9) |
| 09.06-Stacking and predictive model averaging | [x] 4 models, compared with Stan (largest \|z\| 0.04); milk elpd_loo of M4 -21.3, stacking weight of M4 1.00 |
| 09.07-Model expansion | [x] 4 models, compared with Stan (largest \|z\| 0.07); M3t nu median 2.5 (90% 1.6, 4.0) |
| 09.08-Exercises | [x] 6 models, compared with Stan (largest \|z\| 0.07); pk two vs one compartment +1.8 ± 1.7; the ODEs solved in closed form |
| 10.01-Degenerate analyses | [x] no Stan models, ported (the simulations are not in the book) |
| 10.05-Simulated-data experimentation | [x] 2 models, compared with Stan (largest \|z\| 0.10: sigma of the flat-prior model, infinite variance); hot hand 46/54, 57/43, 49/51 % as the book; least squares y = 49.4 + 1.5x; b 0.03 (sd 0.20), book 0.02 (0.20) |
| 10.06-Exercises | [x] no Stan models, ported (no answers in the book) |
| 11.01-The typical set | [x] no models, ported; entropy 141.9 and typical set (-162.0, -125.6), as the book |
| 11.04-How many chains and iterations | [x] 2 models, compared with Stan (largest \|z\| 0.08); centered 8 schools 145 divergent transitions (Stan 105), tau R-hat 1.013 and bulk ESS about 200; non-centered without problems |
| 11.06-How many digits to report | [x] 1 model, compared with Stan (largest \|z\| 0.03); slope 1.94 (0.68, 3.17) per century, book 1.97 (0.673, 3.24); MCSE 0.0127/0.0256/0.0334, book 0.0127/0.0363/0.0325; P(slope > 0) 0.9945, book 0.993 |
| 11.08-Exercises | [x] 5 models, compared with Stan (largest \|z\| 0.06); exponential decay c 10.4 ± 6.6 (b = 0.2) and 21.2 ± 4.7 (c = 20), text 10 ± 6 and 21 ± 5; the Cauchy tails are underexplored when sampled directly (q99 14.6, exact 31.8), the tan version gives 27.8 |
| 11.09-Exercises, Gaussian process and HMC | [x] 2 models, compared with Stan (largest \|z\| 0.05); hand-written gradient of the GP log density; a Laplace approximation replaces Pathfinder and fails (rho 0.12, MCMC 2.3) |
| 12.02-Discovering computational challenges | [x] 2 models, compared with Stan (largest \|z\| 0.06); optimizer grid as in the book; Stan's optimizer within about 0.0002 of the mode (book about 0.003) |
| 12.03-Failure modes and steps forward | [x] 18 models, compared with Stan (largest \|z\| 0.10, not counting the improper, bimodal, stuck-chain and funnel fits); constant column cor -0.9995 (book -0.999); funnel R-hat 1.17/1.06/1.00 (book 1.17/1.13/1.00) |
| 12.04-Using modeling ideas to address computing problems | [x] 6 models, compared with Stan (largest \|z\| 0.05 on converged fits); (b1, b2) = (0.1, 2.0) fits and (0.1, 0.2) fails, as in the book; Lotka-Volterra uses a hand-written RK4 solver (no ODE package in the project) |
| 12.06-Exercises | [x] 18 models, compared with Stan (largest \|z\| 0.06, plus 0.10 for the marginalized model at sigma_x* = 5); the latent measurement-error fits at sigma_x* >= 5 converge in neither sampler |
| 12.07-Exercises, declining exponentials and treatment error models | [x] 30 models, compared with Stan (largest \|z\| 0.06 on converged fits); free_b2 = 0.2 with sigma 0.05 fails in DynamicHMC (R-hat 1.61) where Stan is fine; notebook takes 747 s with Stan |
| 13.01-Approximations based on posterior modes | [x] 2 models (the centered 8 schools model only optimized), compared with Stan (largest \|z\| 0.06); Laplace (`dhmc_quap`) Pareto k 0.58 (CmdStan about 0.7); PSIS corrects the beta mean from 6.51 to 8.82 (NUTS 8.85) |
| 13.02-Variational inference and Pathfinder | [x] 3 models, compared with Stan (largest \|z\| 0.03); ADVI and Pathfinder written in the notebook: sd of beta mean-field 2.6, full-rank 2.9, NUTS 3.9; Pathfinder mean 6.4 (CmdStan 6.43) |
| 13.03-Simulation-based inference | [x] 1 model, compared with Stan (largest \|z\| 0.01); ABC table as with CmdStan |
| 13.04-Divide-and-conquer algorithms | [x] 1 model (10 fits), compared with Stan (largest \|z\| 0.03); PSIS k up to 0.48; consensus equals the full fit within 0.007 |
| 13.05-Fitting simpler models | [x] 1 model in 4 variants, compared with Stan (largest \|z\| 0.53: sigma0 of the centered full model, a funnel that neither sampler samples reliably; a non-centered reference is added) |
| 13.08-Exercises | [x] 5 models, compared with Stan (largest \|z\| 0.25: tau of the centered one-group model, a funnel; the others below 0.07); CD4 slope -2.92 (0.51) per year; Laplace + PSIS k 0.68 |
| 13.09-Exercises, MRP and variational inference | [x] 2 models (3 comparisons), compared with Stan (largest \|z\| 0.06); MRP RMSE 0.038 against 0.066 for raw means; ADVI variance over conditional variance 0.97-1.09 (CmdStan 1.03-1.22) |
| 14.01-The process of simulation-based calibration checking | [x] 1 model, compared with Stan (largest \|z\| 0.03); 500 SBC fits with `dhmc_sbc_run` pass (gamma mu 0.005, sigma 0.027, threshold 0.0027); N = 2 coverage 0.49/0.79 (fixed truth) and 0.50/0.79 (drawn from the prior), as with CmdStan |
| 14.02-Visual and numerical calibration diagnostics | [x] no models, ported (simulated rank scenarios only) |
| 14.03-Incorporating calibration checking into workflow | [x] 3 models, compared with Stan (largest \|z\| 0.06); wide priors: divergences in 80% and 76% of fits (CmdStan 81% and 77%), both pass; the sigma-as-variance bug fails on sigma; posterior SBC: NUTS passes, mean-field ADVI fails for a only (CmdStan's stochastic ADVI fails for a and b) |
| 14.05-Exercises | [x] 2 models, compared with Stan (largest \|z\| 0.03); recip regression divergent in 10/54/88% of fits for N = 100/10/1 (CmdStan 9/54/89%), sigma fails at N = 1; bioassay passes, 13% divergent |
| 14.06-Exercises, SBC for the bioassay model | [x] 1 model, compared with Stan (largest \|z\| 0.06); sigma0 = 100: b fails just; sigma0 = 5: a passes (failed with CmdStan); all 9 designs pass (J = 10, n = 1 failed with CmdStan) |
| 14.07-Exercises, SBC for the exam model | [x] 1 model (84 parameters compared), compared with Stan (largest \|z\| 0.09, 4000 draws per chain); all 14 SBC checks pass (CmdStan: mu_beta failed with the tighter hyperpriors); divergences 42% and 33% (CmdStan 49% and 36%); hand-written gradient, 2 chains of 500 draws per SBC fit |
| 15.01-Writing code for single or multiple uses | [x] 3 models, compared with Stan (largest \|z\| 0.05); the book has no code or numbers; exam mu 59.7 (sd 2.5), the single-use and general fits identical draw for draw |
| 15.02-Version control | [x] 2 models, compared with Stan (largest \|z\| 0.07); the git demo versions the Julia model source in a temporary repository |
| 15.03-Testing as you go | [x] no models; ported with the DynamicHMC support package |
| 15.04-Making it essentially reproducible | [x] 1 model, compared with Stan (largest \|z\| 0.03); the same seed gives identical draws; spread of the mean over 5 seeds 0.013 (posterior sd 0.33); records Julia and DynamicHMC package versions |
| 15.05-Making it readable and maintainable | [x] 4 models, compared with Stan (largest \|z\| 0.05); shared Julia functions replace the Stan functions block |
| 15.06-Exercises | [x] 5 models, compared with Stan (largest \|z\| 0.03); the bimodal flagged and rewritten models compared on sigma and \|mu\|; pedantic-mode warnings only in the comparison section |
| 16.01-Model for two movies | [x] 2 models, compared with Stan (largest \|z\| 0.07); theta[1] 3.63 (sd 0.56), theta[2] 3.99 (0.10), sigma_y 1.02; book 3.63 (0.55), 3.99 (0.10), 1.02 |
| 16.02-Extending the model to J movies | [x] 1 model, compared with Stan (largest \|z\| 0.03); sigma_y 2.00 (true 2); coverage of the 50% and 95% intervals 0.60 and 0.95, as the book describes (Figures 16.1, 16.2) |
| 16.03-Item-response model for raters and movies | [x] 2 models, compared with Stan (largest \|z\| 0.07); balanced mu 2.92, sigma_a 0.57, sigma_b 0.48, sigma_y 2.02 (book 3.19, 0.54, 0.52, 2.03); unbalanced sigma_a 0.71, sigma_b 0.34 (book 0.55, 0.61); Stan agrees on the same simulated data |
| 17.01-Priors for linear models | [x] 4 models, compared with Stan (largest \|z\| 0.05); b0 268.2 (253.1, 283.1), slope 11.33 (7.79, 14.88), sigma 51.1; book 268.17, 11.34 (7.62, 15.10), 51.21; narrow-prior slopes 2.28 and 8.07 against the book's 3.8 and 9.2 (the book used the unfiltered data; Stan agrees with DynamicHMC) |
| 17.02-Priors for linear multilevel models | [x] 2 models, compared with Stan (largest \|z\| 0.07); fit4 sd 31.8 / 7.14, cor 0.21, slope 11.26, sigma 25.93; book 31.72 / 7.25, 0.21, 11.26, 25.93 |
| 17.03-Priors for generalized linear multilevel models | [x] 4 models, compared with Stan (largest \|z\| 0.06); fit5 sd 0.128 / 0.023, cor 0.03, b0 5.586, sigma 0.079; book 0.13 / 0.02, 0.04, 5.59, 0.08; fit_ln2 b0 5.59 against the book's 5.53 (unfiltered data) |
| 17.04-Model checking | [x] 6 models (plus 7 LOO refits), compared with Stan (largest \|z\| 0.07); elpd_diff fit4 vs fit5 -11.7 (4.7), fit4 vs fit4t -39.8 (13.3), fit4t vs fit4lt -3.4 (2.3); book -10.6 (4.1), -38.7 (12.5), -3.7 (2.2) |
| 18.01-Initial models | [x] 3 models, compared with Stan (largest \|z\| 0.14: the binomial model's z, low ESS in both samplers); fit_binomial against normal -301.0 (118.1), book -304.8 (118.5) |
| 18.02-Model extension and sensitivity analysis | [x] 4 models, compared with Stan (largest \|z\| 0.14, the binomial model again); fit_normal against beta-binomial -538.6 (33.5), book -538.5 (33.5) |
| 18.03-Model refinement and treatment effect | [x] 2 models, compared with Stan (largest \|z\| 0.09); fit_betabinomial2 -31.9 (9.9), book -34.3 (9.9); P(difference <= 0 at week 12) 0.91, book 0.90; P(smaller expected use) 0.99, book 0.99 |
| 18.04-Sensitivity to the data model and predictive performance | [x] 5 models, compared with Stan (largest \|z\| 0.13: betabinomial3b Intercept, ESS about 450 in both samplers); fit_normal2b -273.0 (23.7), book -269.4 (23.6); 2b against 3b -1.0 (3.0), book -0.9 (2.3) |
| 19.01-A test with uncertain sensitivity and specificity | [x] 2 models, compared with Stan (largest \|z\| 0.01); shortest 95% interval of pi (0.001, 0.018), book (0, 1.8%); classical estimate 0.013 (se 0.003), as the book |
| 19.02-Hierarchical model for varying testing conditions | [x] 2 models, compared with Stan (largest \|z\| 0.03); pi 0.016 (0.000, 0.097) and 0.013 (0.001, 0.021), book 0.016 (0.000, 0.160) and 0.013 (0.001, 0.021); the other Figure 19.3 entries match |
| 19.03-Prior sensitivity analysis | [x] 55 fits, compared with Stan at tau = (0.5, 0.5) and (1, 1) (largest \|z\| 0.12: pi at (1, 1), an undetermined right tail; the median agrees); median of pi insensitive to tau, interval sensitive, as in the book |
| 19.04-Extensions of the model | [x] 1 model (MRP, 94 parameters), compared with Stan (largest \|z\| 0.05); p_avg 0.013 (0.000, 0.022) on simulated data |
| 20.01-Mixture model for a time series competition | [x] 1 model, compared with Stan (largest \|z\| 0.04); theta 0.54/0.24/0.22, sigma 0.40, expected correct 854.2 (sd 10.3); book 0.54/0.24/0.22, 0.40, 854.0 (10.3); odds 1 in 222,000 (normal approximation), book 1 in 240,000 |
| 21.01-A series of models | [x] 6 models, compared with Stan (largest \|z\| 0.05); alpha 2.18 ± 0.23, beta -0.28, (a, b) = (0.92, 0.79); LOO against bfit_0h -11.9/-3.8/-3.0; book 2.18, -0.28, (0.92, 0.79), -12.2/-4.4/-3.5 |
| 21.02-Further model checking | [x] 2 models, compared with Stan (largest \|z\| 0.04); leave-future-out bfit_0h against bfit_4 -1.8 (3.6), book -2.2 (3.4); prior sensitivity small for all parameters |
| 21.03-Summarizing inferences and simulated-data experimentation | [x] 2 models on 6 datasets, compared with Stan (largest \|z\| 0.10, Monte Carlo error); 300 dogs mu (2.35, 1.21), sigma (0.33, 0.42), rho 0.17 (-0.35, 0.79); book (2.40, 1.28), (0.30, 0.40), -0.02 (-0.39, 0.45) (a different simulation) |
| 22.01-Synthetic data and censoring | [x] 2 models (5 fits), compared with Stan (largest \|z\| 0.05); simulation p (0.101, 0.152), book (0.10, 0.16); real cats observed only (0.023, 0.027), book (0.02, 0.03); sim2 censored (0.011, 0.019) and censoring ignored (0.044, 0.045), book (0.01, 0.02) and (0.04, 0.05) |
| 22.02-Censoring as missing data and discrete outcomes | [x] 4 models (7 fits), compared with Stan (largest \|z\| 0.07, imputed times included); real cats censored (0.0174, 0.0206), imputation (0.0175, 0.0209), Poisson (0.0174, 0.0206), as Stan; the book gives no numbers |
| 23.01-Finding the bug | [x] 4 models, compared with Stan (largest \|z\| 0.05); first try a1/a2/a32 0.28/0.37/-0.39, b 0.45, sigma_a 0.17, sigma_y 0.42 (book 0.29/0.37/-0.39, 0.45, 0.17, 0.42); 95% coverage 0.67 with the bug, 0.95 without the sqrt |
| 23.02-Prior rankings and a discrete-data model | [x] 5 models, compared with Stan (largest \|z\| 0.08); discrete b 1.07, sigma_a 0.51, sigma_z 1.49, continuous sigma_y 1.51 (book 1.1, 0.49, 1.5, 1.5); LOO with against without the prior rankings -4.5 (3.3) |
| 23.03-Evaluating models based on predictive accuracy | [x] 11 models, compared with Stan (largest \|z\| 0.09); LOO -32.5 (5.2) (book -31.9 (4.7)) and -0.7/-7.8/-8.1 (book -0.5/-7.6/-8.4); mean probabilities 0.125/0.136/0.140/0.142 (book 0.125/0.135/0.14/0.143) |
| 24.01-Poisson and negative binomial models | [x] 5 models, compared with Stan (largest \|z\| 0.07); Poisson elpd_loo -5489 (703) with 13 exact refits (book -5477 (700) with moment matching); NB -881.9 (38.4), book -882.1 (38.3); NB against Poisson -4607 (683), book -4595 (680) |
| 24.02-Poisson model with varying intercepts | [x] 2 models, compared with Stan (largest \|z\| 0.09, one z_id); conditional LOO -632.6 (book -625.3); K-fold NB -4.6 (7.7) and -1.6 (7.1) (book -0.7 and -0.6, CmdStan -4.8 and -1.7); integrated LOO -878.5, NB -3.2 (7.6) (book -878.4, -3.7 (7.6)) |
| 24.03-Zero-inflated negative binomial model | [x] 4 models, compared with Stan (largest \|z\| 0.03); ZINB -859.1 (37.8), NB -22.8 (6.9) (book -859.1 (37.8), -23.0 (7.0)); without treatment -8.2 (4.7) (book -8.4 (4.6)) |
| 25.01-Logistic regression and a model from first principles | [x] 2 models, compared with Stan (largest \|z\| 0.01); a 2.23, b -0.26, sigma 1.53 degrees (sd 0.02), as the book |
| 25.02-Model expansion for the new data | [x] 9 models, compared with Stan (largest \|z\| 0.09); model 4 1.02 degrees, 0.080, 0.003; LOO -0.5 (0.2) and -12.9 (4.5), book -0.6 and -13.0; final model 0.873, 0.133, 4.36, 1.06, 0.0006, as the book |
| 26.01-A hidden Markov model for white shark movements | [x] 3 models, compared with Stan (largest \|z\| 0.08, chains in the main mode); omega_11 0.958 (0.946, 0.969), book 0.96 (0.95, 0.97); 3 of 10 ordered chains stuck at mu1 ≈ mu2 and 3 of 10 non-exchangeable chains with mu1 > mu2, as the book describes |
| 26.02-State decoding and model checking | [x] 1 model, compared with Stan (largest \|z\| 0.08); generated quantities computed in Julia, state-1 probability means within 0.008 of Stan's; chum decoded as state 1 in 99% of draws (CmdStan 99%) |
| 26.03-Covariates in the transition probabilities | [x] 2 models, compared with Stan (largest \|z\| 0.05); chum coefficients -0.61 and 2.34 (Stan -0.62 and 2.33; the book reports none) |
| 26.04-Varying intercepts by track | [x] 2 models, compared with Stan (largest \|z\| 0.06); 175 parameters with a trackwise ForwardDiff gradient; sigma_tpm 1.00 and 0.94 (the book reports none) |
| 27.01-The data and additive decompositions | [x] 3 models, compared with Stan (largest \|z\| 0.05) |
| 27.02-Gaussian process models and the inference workflow | [x] 5 models, compared with Stan (largest \|z\| 0.37: short runs with hyperparameter ESS 20-300 in both samplers); mode -0.05/1.13/0.18/0.81 (book -0.06/1.1/0.18/0.81); Laplace k 1.18 (book 1.0); length scale 487 days (book about 485); explained variance 89% and 90%, as the book |
| 27.03-Special days and priors for the day-of-year effects | [x] 6 models, compared with Stan (\|z\| large for horseshoe lambdas, prior-dominated periodic coefficients and the unconverged short runs of both samplers; sigma and the floating-day effects agree); LOO 8 RHS ahead of 8t by 8.0 (4.8) (CmdStan 8t ahead by 12.5); nu 0.73 |
| 27.04-The final model | [x] 1 model, compared with Stan (largest \|z\| 0.88: sigma_f4, ESS < 10 in both samplers); 2 chains of 300 draws (CmdStan 4 of 1000); nu 0.76 (book about 0.6); Pr(negative) April 1st 0.96 and Halloween 0.85 (book 0.92 and 0.83) |
| 28.01-Priors for regression coefficients | [x] 3 models (5 fits), compared with Stan (largest \|z\| 0.11: a horseshoe local scale lambda with a Cauchy-like posterior tail; 0.06 otherwise); flat prior R2 0.28, LOO-R2 0.14 (book 0.32, 0.19, as with CmdStan); R2D2 better than the wide normal prior with probability 0.90 (book 0.94) |
| 28.02-Marginal posteriors and model checking | [x] 1 model, compared with Stan (largest \|z\| 0.05); Bayesian R2 0.21; Medu/Fedu posterior correlation -0.59 with little mass near (0, 0), as in Figure 28.5 |
| 28.03-Projection predictive variable selection | [x] 1 model (2 fits), compared with Stan (largest \|z\| 0.07); Portuguese R2 0.34, LOO-R2 0.31 (book 0.31, 0.27; CmdStan as here); suggested sizes math 6, Portuguese 8 (book 4 and 7, CmdStan 6 and 7) |
| 29.01-Fitting and understanding the model | [x] no Stan models: the lme4 glmer fits with MixedModels.jl, as in the CmdStan notebook; intercept -2.42 (0.45), sds 1.92 and 2.31, as in the book |
| 29.02-Non-centered parameterizations | [x] 2 models, compared with Stan (largest \|z\| 0.26: short 200+200 runs of a non-identified and a poorly mixing model, as the book diagnoses); model 1 a -2.50 (0.48), R-hat 1.46 (book -2.8 (0.43), 1.09); model 2 sigma_item 2.40, R-hat 1.05, ESS 63 (book 2.5, 1.14, 28) |
| 29.03-Centered parameterization and comparison to lme4 | [x] 2 models, compared with Stan (largest \|z\| 0.04 for the final run, 0.15 for the short run); sigma_item 2.42 (0.34), ESS 2322 (book 2.4 (0.33), ESS 1905); Figure 29.5 with MixedModels.jl: average 90% interval widths, respondents 2.64 (lme4 2.52), items 0.32 (lme4 0.34; book: Bayes slightly wider) |
| 30.01-The simplified model | [x] 1 model, compared with Stan (largest \|z\| 0.04); default inits: chains stuck at k 1, 2.16, 3.67 and 21.8, R-hat 2.2 (book > 2), no slow chains (closed-form solution); L-BFGS reaches the main mode in 19 of 40 runs (book Pathfinder: 10 of 40 fail); MCMC 1 s (book 1 s) |
| 30.02-The full model | [x] 1 model, compared with Stan (largest \|z\| 0.04); L-BFGS 2.7 s, 15 of 40 runs fail (book 3 s, 29 of 40); Laplace Pareto k 0.34 (book good); MCMC 8 chains 15 s with a dense metric (book 25 s), R-hat <= 1.003 |
| 31.01-Developing the mixture submodel | [x] 3 models, compared with Stan (largest \|z\| 0.22: the book's buggy, bimodal first program; the others <= 0.09); log_mix fix: 6 of 10 datasets R-hat > 1.5; ordered SBC: 23 of 100 fits divergent (book about 1 in 4), the rest passes |
| 31.02-Developing the logistic regression submodel | [x] 3 models, compared with Stan (largest \|z\| 0.04); first version fails for beta and log_lik with 10 simulations (book); merged intercept fails with 100 (not with 10, as with CmdStan); fixed prior passes 200 |
| 31.03-Putting it together | [x] 1 model, compared with Stan (largest \|z\| 0.04); 29 of 200 fits divergent, all with Fano factor < 1.8; with rejection 1 of 500 divergent; 95% coverage of beta[1] 0.932 (0.91-0.95; book 93-97%); beta[2] excludes 0 in 48% (book about 50%); beta[1] gamma 0.0020 (threshold 0.0025; CmdStan 0.0026 on the same datasets) |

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

### Chapter 5: Building and checking models

* Book: 05.06 y = 3 with a flat prior on logit(theta): theta 0.031 (sd 0.017), 90% (0.009, 0.064), book 0.03 (0.017), (0.008, 0.061). 05.10 Cauchy prior: theta 1.26 (sd 0.95) and 9.78 (1.02) for ybar = 2 and 10, book 1.3 (0.9) and 9.8 (1.0); bias model 0.92 and 0.15 (ybar = 2), 0.24 and 9.51 (ybar = 10), book 0.9, 0.2 and 0.2, 9.6. The book gives no numbers for the Kilpisjärvi model (slope 1.95 °C per century, 90% (0.68, 3.17)) or the exercises.
* Deviations shared with the CmdStan notebooks (the model or data, not the sampler): the 8 schools mu interval (-1.4, 18.5), book about (0, 16); y = 0 phi interval (-207, -10), median -76, book (-193, -72); the Cochrane mixture (p 0.33), book 0.42, from the selection of one outcome per study.
* 05.06: with y = 0 and a flat prior on logit(theta) the posterior is improper; DynamicHMC stops in warmup ("Position vector has non-finite elements"), and the notebook shows the error. `positive_ordered[2]` is written as s1 > 0 plus a positive increment (Jacobian 1); `corr_matrix` with `lkj_corr` becomes `CorrCholeskyFactor(K)` with the LKJ density of the Cholesky factor.
* 05.10: the 20 bias-model fits of Figure 5.13 are not compared one by one; the program is compared at ybar = 2 and 10.
* 05.11: the rounding model computes log Pr(y ± 0.05) through the upper tail for values above mu; with two `logcdf` calls a starting point far from the data gave -Inf.
* Helpers: `post_summary` is in the support package; the positive-ordered transformation and the LKJ density of a Cholesky factor (one notebook each) stay in the notebooks.

### Chapter 6: Using simulation

* Book: in 6.1 and 6.4 the data are simulated with Julia's random numbers, so the numbers differ from the book's while Stan and DynamicHMC agree on the same data (6.1: 80% interval of b (1.73, 2.74), book (1.5, 2.3); 6.4: nonlinear unbalanced 9.7 ± 1.1, book 7.3 ± 0.9, as found with CmdStan; over 1000 replications the estimate averages about 8). 6.2 and the exercises have no numbers in the book; the checks are qualitative (the shortest interval of the bioassay slope lies below the central one, that of tau reaches 0).
* 06.01: the generated quantities (y_tilde; theta, y_rep, y_new, y_prior of the 8 schools) are computed in Julia from one fit, so the Stan program with predictions has no separate DynamicHMC model: the cell under it computes its generated quantities from the fit of the linear model. The CmdStan notebook's refits with seeds 2 and 3 become seeds of the y_tilde simulation.
* 06.02: Stan's `optimize` is replaced by `dhmc_quap` (the mode without Jacobian, the maximum likelihood estimate); the comparison section shows Stan's `optimize` next to it.
* 06.05: the mixed observation model needs an explicit starting point (at DynamicHMC's random start the probability of a rounding interval underflows to 0). It and the log-scale Latin square model are compared with 4 × 5000 draws on both sides; with the notebook's short runs Monte Carlo error gave |z| up to 0.17. The 101 fits of exercise 6.4 are kept.
* The deviations of the CmdStan notebooks for this chapter (06.04: sd 5 against the text's 10, the missing minus sign) apply unchanged.
* Helpers: `summary_90` (06.02 only, `post_summary` without the median) stays in the notebook.

### Chapter 4: Introduction to workflow

* Book: item A with a flat prior a = -11.41, b = 0.82 (book invlogit(-11.3 + 0.8x)), with a weak prior 1.77 and 1.87 (book 1.7 + 1.8x). Multilevel means mu_a 0.84, sigma_a 1.67, mu_b 1.09, sigma_b 0.26 (book 0.84, 1.66, 1.09, 0.25), derived probabilities 0.77/0.49/0.94/0.58/0.90 (book 0.77/0.48/0.94/0.57/0.90). IRT with discrimination, medians mu_beta -0.82, sigma_alpha 0.85, sigma_beta 1.61, sigma_gamma 0.24 (book -0.82, 0.82, 1.56, about 0.3), with 4 divergent transitions as with CmdStan.
* The simulated exams and the broken model differ from the book because the simulated data differ (as with CmdStan): 32 students mu_beta -1.54, sigma_alpha 1.75, sigma_beta 2.76 (book -0.55, 0.81, 1.60); over 20 simulations the 90% intervals cover 1.00, 0.90, 0.95 and 0.90.
* Deviation: on the simulated exams with 100 students and with sigma_gamma = 1 the IRT posterior has a second mode (one item's discrimination negative, its difficulty flipped). With `init = 0.1`, one of the four Stan chains lands in it; the DynamicHMC chains start at 0 and stay in the main mode, hence |z| up to 0.56. A DynamicHMC run with random starting values per chain finds both modes too. The notebook shows the means per chain. The CmdStan notebook does not mention this mode.
* `init = 0.1` becomes one common start at 0 (`dhmc_sample` takes one `init`); `offset`/`multiplier` become explicit standard-normal raw parameters, with the constrained values added to the draws under Stan's names. The hierarchical likelihoods are vectorized and use ReverseDiff (the multilevel fit takes about 5 s instead of 93 s).
* The flat-prior fits of items G and T (all students correct) fail in DynamicHMC too ("Position vector has non-finite elements"); the notebook shows the error.
* Helpers: `guessing_lpmf`, `add_affine!` and `divergences` are in the support package.
* Fixed here, still in the CmdStan notebook: the `variable` column of the `sim_truth` interval table (`string.(keys(nt))` gives a tuple).

### Chapter 7: Prediction, generalization, and causal inference

* Book: 07.03 ORBITA with the Cochrane prior Pr(negative, small, large) 0.064/0.802/0.135, book 0.07/0.80/0.13. In 07.02 SATE and PATE differ from the book because the simulated data differ (Stan gives the same on these data, as found with CmdStan): linear -1.09 ± 0.11 and -0.71 ± 0.11 (book -0.96 ± 0.10, -0.60 ± 0.11), quadratic -1.18 and -0.77 (book -1.01, -0.61), logit -0.43 and -0.30 (book -0.42, -0.29); logit b3 -12.9 ± 3.5 (book -20.4 ± 7.1). The MRP example (07.01) is simulated because the vouchers data are missing.
* 07.02: the quadratic model reuses the linear model's log density with another `Ey` and `K`, so the cell under its Stan program defines only those. The four logistic GLM fits use 4000 draws per chain (Stan 1000) to keep Monte Carlo noise out of the comparison; with 1000 draws design 1 gave |z| 0.10.
* 07.05: the incentives logit model (about 160 parameters) takes about 200 s with ForwardDiff. A `binomial_logit_lpmf` without value-dependent branches would allow ReverseDiff with a compiled tape.

### Chapter 10: Statistical inference and scientific inference

* Book (10.05): hot hand rates after three hits and three misses 46.0/53.9, 56.9/43.0, 49.2/50.9 and 50.1/50.0 %, book 46/54, 57/43, 49/51 and essentially equal; least squares y = 49.4 + 1.5x, as the book; with the informative prior b 0.03 (sd 0.20), book 0.02 (0.20).
* 10.05: `Optimize()` is replaced by `dhmc_quap`, which agrees with Stan's optimizer (49.4, 1.50, 3.37). The flat-prior model is also sampled, for the comparison with Stan only; its sigma has |z| 0.10 because its posterior has infinite variance.
* Deviation (10.05): the line in the book's Figures 10.5b and 1.1b lies at about 46%, which matches `mu_a = 45.8` of `sexratio.R`; the notebook uses 48.8, the value in the text.
* 10.01 and 10.06 have no Stan models; they are ported unchanged.

### Chapter 8: Visualizing and checking fitted models

* Book: 08.01 conditional forecasts as the book (no sampler involved); 08.04 elpd difference 16.29 ± 4.44, book 16.4 ± 4.4. The book's other numbers are POT p-values (not implemented) or come from data that are simulated here (Figures 8.5 and 8.9).
* 08.03: the binomial model does not reach |z| < 0.1: its mu is weakly identified apart from the mean of the person effects, with bulk ESS about 70-130 with DynamicHMC (R-hat up to 1.09) and 160-180 with Stan, so mu (and the person effects, which shift the other way) differ by Monte Carlo error; over three seeds the means overlap (DynamicHMC 0.44-0.49, Stan 0.46-0.48). The notebook shows the ESS and R-hat. The beta-binomial model uses `BetaBinomial(...; check_args = false)` (ForwardDiff warmup otherwise threw an argument error).
* 08.06: three fits (gamma, normal_mu and y1 = 1000) use 4000 draws per chain in both samplers (1000 in the CmdStan notebook); with 1000 draws Monte Carlo error gave |z| 0.10-0.13.
* The replications (`y_rep`, `T_rep`, the 8 schools) are drawn in Julia with seeded random numbers, so they are not Stan's draws.
* Helpers: `post_summary` and `pit_ecdf!` are in the support package; `randomized_pit` (08.03 only) stays in the notebook.

### Chapter 13: Approximate algorithms and approximate models

* The chapter has no data, numbers or figures; the notebooks illustrate the text, and their numbers are compared with the CmdStan notebooks (13.01 Pareto k 0.58, CmdStan about 0.7; 13.02 Pathfinder mean 6.4, CmdStan 6.43; 13.03 the same ABC table).
* No ADVI or Pathfinder package is used: `advi` (mean-field or full-rank; the ELBO estimated with fixed draws and maximized with L-BFGS, so without stochastic-optimization noise) and `pathfinder` (an L-BFGS path with the exact inverse Hessian at each point) are written in the notebooks. Their approximations are a little narrower than CmdStan's stochastic ADVI, so their Pareto k is higher (0.73 and 0.88, CmdStan 0.42 and 0.62). The comparison sections run CmdStan's ADVI, Pathfinder and Laplace next to them.
* 13.02: DynamicHMC cannot start the Poisson GLM from its default initial values (non-finite density); started from Pathfinder draws, one chain per draw, it mixes (R-hat 1.00).
* 13.05 and 13.08: the centered funnel models are not sampled reliably by either sampler (13.05 sigma0 R-hat 1.07, ESS 56; Stan 403 divergences in the every-third-year fit), hence |z| 0.53 and 0.25; 13.05 adds a non-centered reference fit. With DynamicHMC the ESS of mu1 does not double when sigma0 is fixed (1150 against 1320), and the text says so.
* 13.09 runs about 9 minutes with the Stan comparison (the MRP fits use ReverseDiff). DynamicHMC's warmup needs at least 20 middle steps, so its shortest warmup has 100 steps.
* Exercise 13.2: 1072 observations of 250 children (book 1075 and 254), as with CmdStan.
* Helpers: `advi`, `pathfinder`, `unconstrained_logdensity` and `draws_df` are in the support package, and `dhmc_sample_inits` starts one chain from each initial value. The scalar `normal_lpdf` one-liners stay in the notebooks (13.08/13.09 keep the constant, 23.03 does not).

### Chapter 11: Fitting statistical models

* Book (11.06): slope 1.94 (90% 0.68, 3.17) per century, book 1.97 (0.673, 3.24); P(1 to 3) 0.81 and P(0 to 4) 0.99, as the book; MCSE of the mean, q5 and q95 0.0127, 0.0256, 0.0334, book 0.0127, 0.0363, 0.0325; ESS 3568, 2868, 2961, book 3816, 2525, 3153; P(slope > 0) 0.9945, book 0.993. Ten repeated runs vary over the same ranges as the book's (means 1.92-1.95, book 1.92-1.96), so the differences are Monte Carlo error; the book's first run (1.97) is at the top of its own repetitions. 11.01 reproduces the book's numbers (no sampler involved).
* 11.04: the centered 8 schools model has 145 divergent transitions with DynamicHMC (Stan 105); agreement with Stan does not mean either sampler explores the funnel. The 80% separate-chain coverage is about 0.79-0.80 for both models in this run, so it does not separate them.
* 11.08: the Cauchy has no mean, so the direct model is compared on u = F(theta) and the tan version on phi. Sampled directly, DynamicHMC underexplores the Cauchy tails (q05/q95 about ∓5 and q99 14.6, exact ∓6.31 and 31.8); the tan parameterization gives -5.7, 6.8 and 27.8.
* 11.09: NUTS needs tree depth 8 for almost every draw of the 164-parameter Gaussian process; ForwardDiff and ReverseDiff are 40-90 times slower than a hand-written gradient (checked against ForwardDiff to about 5e-9), which the notebook uses via `ad = :manual`. `BLAS.set_num_threads(1)` is set. Pathfinder is replaced by a Laplace approximation on the unconstrained scale, which converges to a joint mode with a very short length scale (rho 0.12 against 2.3 from MCMC). The notebook takes about 6.5 minutes with the Stan comparison.
* Helpers: `compare_transformed` and `dhmc_laplace` are in the support package; `diagnostics(r, vars)` there also counts the maximum tree depth hits (`treedepth_hits` of 11.08 stays).

### Chapter 12: Computational problems

* Book: the optimizer grid of 12.02 as in the book; 12.03 constant-column correlation -0.9995 (book -0.999), funnel R-hat 1.17/1.06/1.00 and bulk ESS 18/72/1312 (book 1.17/1.13/1.00 and 19/28/1382); the gamma model has 871 trajectories at maximum tree depth (Stan 1090); 12.04 (b1, b2) = (0.1, 2.0) fits and (0.1, 0.2) fails, the fitted curve about 1.8 exp(-0.135 x), as in the book.
* Many fits in this chapter are failures on purpose (improper posteriors, bimodal t4, stuck chains, funnels, near-flat priors); there |z| is not meaningful, and each comparison section says which. DynamicHMC and Stan fail in the same places, with similar numbers of divergences, with one exception: 12.07 free_b2 = 0.2, sigma 0.05 fails in DynamicHMC (R-hat 1.61, 1001 divergences) where Stan is fine. In 12.03 all 4 DynamicHMC chains of the bimodal t4 model are in the +4.5 mode; Stan has 2 of 4 in the -4.2 mode.
* 12.04: the project has no ODE package; the Lotka-Volterra model uses a fixed-step RK4 solver written in the notebook (20 steps per year), and agrees with Stan's rk45 for N = 8 and N = 20. An ODE package (OrdinaryDiffEq) could replace it.
* `normal_lpdf_sum` uses `dot(r, r)` in place of `sum(abs2, r)`: about 10 times faster under ReverseDiff.
* 12.07 runs 747 s with the Stan comparison (the failing sum-of-exponentials fits and the wide-prior runs dominate); each Stan program is compiled once and relabeled.
* Helpers: `diagnostics`, `divergent_draws`, `dhmc_sample_stan_inits` and `normal_lpdf_sum` are in the support package; `relabel` (12.07 only) stays in the notebook.

### Chapter 15: Statistical modeling as software development

* The book's chapter has no code and no numbers; the notebooks illustrate it, and their results match the CmdStan notebooks.
* 15.05: the opaque oxygen model needs an explicit `s > 0 || return -Inf`, because Julia's `log` throws where Stan rejects the proposal.
* 15.06: exercise 15.4 (pedantic mode) is Stan-only; its warnings run in the comparison section, and the text gives the DynamicHMC counterpart of each pattern. The flagged and rewritten models are bimodal in mu, with each chain staying in its starting mode (3 of 4 chains positive in DynamicHMC, 1 of 4 in Stan), so they are compared on sigma and \|mu\|.

### Chapter 16: Rating movies

* Book (16.01, fixed data): theta[1] 3.63 (sd 0.56, 90% 2.68 to 4.52), theta[2] 3.99 (0.10), sigma_y 1.02; book 3.63 (0.55, 2.70 to 4.53), 3.99 (0.10), 1.02.
* 16.02 and 16.03 simulate their data with Julia's random number generator, so the numbers differ from the book's in the way different simulations do; Stan gives the same values on the same data. In 16.03 mu is 2.92 against the book's 3.19 (true 3), and on the unbalanced data sigma_a is 0.71 and sigma_b 0.34 (book 0.55 and 0.61). The model reduces the genre bias of the raw averages by about 40% (RMSE 0.42 to 0.31) but does not remove it, as with CmdStan.
* `ratings_1.stan` in the book's repository has no prior on sigma_y; the notebooks use the normal(0, 2.5) prior printed in the book.
* 16.02 uses ForwardDiff (ReverseDiff was slower for these 41 parameters); DynamicHMC takes 14 s against Stan's 2.3 s of chain time. 16.03 (144 parameters) uses ReverseDiff with a vectorized log density.
* `normal_lpdf_sum` (from 12.03) is now used in many notebooks: a good candidate for the support package.

### Chapter 9: Model comparison and model selection

* Book (09.04): milk M2, M3, M4 against M1 -0.70 ± 0.56, 0.09 ± 1.22, 4.04 ± 2.47 (book -0.6 ± 0.6, 0.3 ± 1.2, 4.2 ± 2.4); sleep M2 and M1 against M3 -14.4 ± 9.8 and -79.4 ± 20.5 (book -12.7 ± 9.8 and -77.8 ± 20.9); t models M3, M2t, M1t against M3t -39.8 ± 13.1, -45.4 ± 8.7, -119.2 ± 15.9 (book -41.7 ± 13.4, -45.4 ± 8.5, -119.1 ± 15.9); roaches M2 and M1 against M3 -22.5 ± 6.7 and -4639 ± 688 (book -23.0 ± 6.9 and -4633 ± 685).
* Deviation (09.04): roaches M4 against M3 is 6.7 ± 3.1, book 2.4 ± 3.0; a B-spline replaces brms' thin-plate spline, so it is a different model, and the CmdStan notebook gets the same 6.9 ± 3.1.
* 09.04 does exact LOO refits for all observations with Pareto k > 0.7: 3 for sleep M3, 15 for roaches M1 (16 with CmdStan), 1 each for roaches M2-M4. The roaches refits start at the full-data posterior means, because a zero-inflated refit chain could hang in warmup at maximum tree depth.
* 09.03, the sleep M2/M2t models of 09.04 and all 09.07 models use 2000 draws per chain (CmdStan 1000): the intercept and the mean of the varying intercepts are strongly correlated (bulk ESS about 500), and with 1000 draws |z| reached 0.13-0.22.
* 09.08: the project has no ODE package; the pharmacokinetic ODEs are solved in closed form (`pk_amounts`, agrees with a fine RK4 solution to about 12 digits). DynamicHMC takes 0.2 s against 17-29 s of Stan chain time.
* 09.04 failed three times under `runtests.jl` on the heavily loaded machine without a Julia error (probably killed from outside), then passed (464 s); it runs alone without problems. `runtests.jl` keeps no log for such failures.
* Helpers: `post_means` is in the support package; `fit_loo` and `reloo` use the notebook's models and stay there.

### Chapter 17: Sleep study

* Book: 17.01 b0 268.22 (90% 253.14, 283.14), slope 11.33 (7.79, 14.88), sigma 51.15 (book 268.17, 11.34, 51.21); 17.02 fit4 sd 31.77 / 7.14, cor 0.21, slope 11.26, sigma 25.93 (book 31.72 / 7.25, 0.21, 11.26, 25.93); 17.03 fit5 matches to the book's two digits; 17.04 elpd differences fit4 vs fit5 -11.7 (4.7), fit4 vs fit4t -39.8 (13.3), fit3 vs fit4 -14.6 (9.7), fit3t vs fit4t -45.2 (8.6), fit4t vs fit4lt -3.4 (2.3) (book -10.6 (4.1), -38.7 (12.5), -15.3 (9.0), -44.8 (8.6), -3.7 (2.2)); fit4t sigma 12.21 and nu 2.61 (book 12.23 and 2.63).
* Deviations, as in the CmdStan notebooks: the narrow-prior slopes of 17.01 (2.28 and 8.07, book 3.8 and 9.2) and the lognormal intercept of 17.03 (5.59, book 5.53) differ because the book apparently used the unfiltered data; Stan gives the same values as DynamicHMC.
* One `SleepModel` struct covers all models of the chapter, as one Stan program does. The multilevel models use ReverseDiff with a compiled tape, about 3 times faster than ForwardDiff here. `cholesky_factor_corr[2]` becomes `CorrCholeskyFactor(2)` (U, with L = U'). No divergences in any fit.
* 17.04: the PSIS-LOO refits are DynamicHMC only and are not compared with Stan.

### Chapter 20: Time series competition

* Book: theta 0.54, 0.24, 0.22 and sigma 0.40, as the book; the first ten rows of `prob` are identical; choices zero/negative/positive 559/232/209 (book 560/231/209, one series on the boundary); expected correct 854.2 (sd 10.3), book 854.0 (10.3). The odds of winning are 1 in 222,000 with the normal approximation and 1 in 178,000 with the continuity correction (book 1 in 240,000 and 1 in 190,000); this far in the tail a shift of 0.2 in the expected number correct changes them noticeably, so the difference is Monte Carlo variation. The exact Poisson-binomial odds are 1 in 412,000 (CmdStan notebook 1 in 380,000).
* Stan's generated quantity `p` is computed in Julia from the draws and agrees with Stan's to within 0.0016.

### Chapter 19: Covid testing

* Book: 19.01 shortest 95% interval of pi (0.0009, 0.0185), book (0, 1.8%); 19.02 Figure 19.3 with weak and strong priors matches the book to two digits (pi 0.016 and 0.013, delta_1 0.798 and 0.822, mu_gamma 5.54 and 5.23, sigma_gamma 1.61 and 0.73), except the upper end of pi with weak priors: 9.7%, book 16%, CmdStan 9.5% (a poorly determined tail).
* 19.02: the strong-prior fit starts every chain from fixed sensible initial values in place of Stan's Pathfinder inits.
* 19.03: 55 fits with 10,000 draws per chain (book 50,000), about 5 minutes; Stan runs for 2 of the 55 settings. At tau = (1, 1) the means of pi differ (\|z\| 0.12) and so do the 95% quantiles (0.095 against 0.216), with many divergences in both; the median and quartiles agree. Divergences grow for tau_delta >= 0.75. No chain is stuck at tau_delta = 0.01 (CmdStan has one).
* 19.03: the log density is written as scalar loops; the broadcast version allocated about 100 times more and crashed Julia 1.13 twice inside garbage collection.
* 19.04: the simulated data differ from the book's (R) data; the book reports no numbers for this fit.
* Helpers: `spin`, `powerscale_dens`, `add_affine!` and `divergences` are in the support package; `halfnormal` (19.04 only) stays in the notebook.

### Chapter 18: Cannabis use

* Book: 18.01 fit_binomial against normal -301.0 (118.1), book -304.8 (118.5); 18.02 fit_normal against beta-binomial -538.6 (33.5), book -538.5 (33.5); 18.03 fit_betabinomial2 -31.9 (9.9), book -34.3 (9.9), P(difference <= 0 at week 12) 0.906 (book 90%), P(smaller expected use) 0.9915 (book 99%); 18.04 fit_normal2b -273.0 (23.7) and fit_normal2c -153.1 (17.0), book -269.4 (23.6) and -152.9 (17.1); betabinomial2b against 3b -1.0 (3.0), book -0.9 (2.3), CmdStan -3.0 (2.8); P(smaller absolute LOO error with group) 0.94, book 95%.
* The binomial model of 18.01 and 18.02 reaches \|z\| 0.14 on the z's and sd_id, and 18.04 0.13 (betabinomial3b Intercept): in both samplers the bulk ESS is only 80-500 (Intercept and z are strongly correlated), so the Monte Carlo error of z is about 0.1. The notebooks say so.
* 18.02 power scaling: every parameter is flagged as a possible prior-data conflict; with CmdStan the last interaction is flagged as prior sensitivity only (its prior shift is 0.27 here). With wider priors only phi stays flagged, as with CmdStan (the book flags nothing).
* One `CannabisUse` model serves all fits, as one Stan program does; ReverseDiff with a compiled tape and vectorized likelihoods; the beta-binomial is written with `loggamma` (7 times faster gradients than `logpdf(BetaBinomial)`).
* LOO refits (Pareto k > 0.7) run 2 chains of 500 draws after a shorter warmup, started at the full-data posterior means (CmdStan 4 of 1000).
* Helpers: `draws_nt`, `post_means`, `pit_ecdf!`, `reliability_diagram!` and `pav` are in the support package; `beta_binomial_kernel` stays with the model in the notebooks.

### Chapter 14: Simulation-based calibration checking

* The book's chapter has no numerical results (Figures 14.1-14.4 and the exercises); the SBC results are compared with the CmdStan notebooks on the same simulated datasets. Divergence fractions agree closely (for example 80% and 76% against 81% and 77% in 14.03, 10/54/88% against 9/54/89% in 14.05).
* `dhmc_sbc_run` (in the notebooks) takes the same arguments and returns the same columns as `sbc_run` of the CmdStan support package, with the same seeds; `derived` adds derived draws, `fit` replaces NUTS (for example by ADVI).
* Different outcomes than with CmdStan, each explained in the notebook: 14.03 mean-field ADVI fails only for a (the `advi` of 13.02 is an L-BFGS optimum of the ELBO, without the noise of Stan's stochastic ADVI); 14.06 sigma0 = 5 a passes and the design J = 10, n = 1 passes; 14.07 mu_beta passes with the tighter hyperpriors.
* The SBC fits run one after another. Running them on Julia threads crashed Julia 1.13.4 now and then (heap corruption found in the GC sweep, with both ReverseDiff and ForwardDiff models, mostly 14.07); `--gcthreads=1` avoided it. Worth reporting upstream.
* 14.07: a hand-written gradient of the IRT log density (about 8 against 40 microseconds for ReverseDiff, checked against ReverseDiff in the notebook); each SBC fit uses 2 chains of 500 draws after 500 warmup iterations, so the share of fits with R-hat above 1.01 is 72% (CmdStan 90%). The Stan comparison uses 4000 draws per chain on both sides; with 1000 draws \|z\| reached 0.15 in this funnel-shaped posterior.
* Helpers: `dhmc_sbc_run`, `guessing_lpmf` and `add_affine!` are in the support package, and `ManualGradient` is the general hook for hand-written gradients (`ad = :manual`); the gradient of the 14.07 model stays in the notebook.

### Chapter 21: Dogs

* Book: 21.01 m0 alpha 2.18 ± 0.23 and beta -0.28 ± 0.022, m2 (a, b) = (0.92, 0.79), as the book; LOO against bfit_0h -11.9 (5.5), -3.8 (4.1), -3.0 (3.0), book -12.2 (5.7), -4.4 (4.3), -3.5 (3.1), CmdStan -12.0, -3.9, -3.0. 21.02 leave-future-out bfit_0h against bfit_4 -1.8 (3.6), book -2.2 (3.4), CmdStan -0.6 (3.5).
* 21.03: the simulated datasets are those of the CmdStan notebook, so the 300-dog results differ from the book's table as with CmdStan (mu (2.35, 1.21), book (2.40, 1.28); rho 0.17, book -0.02); Stan agrees with DynamicHMC within \|z\| 0.07 on the same data. In the 30-dog simulation 30% and 33% of the 50% intervals contain the true values (book about half), as with CmdStan. The \|z\| of 0.101 (sigma_logit_ab.2) is Monte Carlo error (bulk ESS about 1000).
* 21.02: the 42 leave-future-out fits use 4 chains of 250 draws (CmdStan 1000) and are not repeated with Stan.
* The hierarchical models (up to 605 parameters) use ReverseDiff with a compiled tape, 6-7 times faster than ForwardDiff. No divergences in any fit.
* Helpers: `bernoulli_logit_sum` and `bernoulli_log_sum` are in the support package (`log1m_exp` is `log1mexp`), as is `reliability_diagram!`; `student_t3_lpdf` and the dogs data and generated quantities stay in the notebooks.

### Chapter 23: World Cup

* Book: 23.01 first try a1/a2/a32 0.28/0.37/-0.39, b 0.45, sigma_a 0.17, sigma_y 0.42 (book 0.29/0.37/-0.39, 0.45, 0.17, 0.42); 23.02 discrete model 0.50/-1.01/1.07/0.51/1.49 and continuous 0.49/-1.01/1.08/0.52/1.51 (book 0.50/-1.0/1.1/0.49/1.5 and 0.50/-1.0/1.1/0.50/1.5); 23.03 LOO without the Jacobian -32.5 (5.2), book -31.9 (4.7); with the proper log_lik -0.7 (0.4), -7.8 (5.3), -8.1 (5.3), book -0.5 (0.5), -7.6 (5.2), -8.4 (5.2); mean probabilities 0.125/0.136/0.140/0.142, book 0.125/0.135/0.14/0.143. The small differences are Monte Carlo variation.
* 23.03: Stan's `integrate_1d` in the sqrt models is replaced by the closed form Phi((s(u) - mu)/sigma) - Phi((s(l) - mu)/sigma), s the signed square root; it agrees with Stan's log_lik to 2e-13, and takes 6.6 s of sampling against Stan's 286 s of chain time.
* 23.03: the Poisson difference (Skellam) log probability is written out with `besseli`; Distributions' `Skellam` failed its argument check when `exp` underflowed during warmup. The bivariate Poisson model is the slowest DynamicHMC fit (77 s, Stan 43 s).
* 23.02: the latent z with per-game bounds is z = dif - 0.5 + u, u in (0, 1), as Stan's transform.
* Helpers: `normal_interval_lpdf` and `student_t_lpdf` are in the support package; `poisson_difference_lpmf` (23.03 only) stays in the notebook.

### Chapter 24: Roaches

* Book: 24.01 NB elpd_loo -881.9 (38.4), p_loo 8.4 (book -882.1 (38.3), 8.6); NB against Poisson -4606.8 (682.9) with refits and -4570.9 (673.5) without (book -4595.1 and -4574.4). 24.02 integrated LOO -878.5 (38.2), p_loo 4.8 (book -878.4, 4.7); conditional LOO -632.6 (24.3), book -625.3 (23.9). 24.03 ZINB -859.1 (37.8), p_loo 10.2, NB -22.8 (6.9) (book -859.1, 10.2, -23.0 (7.0)); without treatment -8.2 (4.7), book -8.4 (4.6).
* 24.01: the Poisson subset comparison puts the full model first, ahead of "without senior" (-3.9 ± 94.0); the book has the reverse order (-9.8 ± 180.7). The exact-refit elpd of the high-k observations is noisy at this scale, so this is Monte Carlo variation.
* 24.02 K-fold: NB -4.6 (7.7) and -1.6 (7.1), book -0.7 (7.3) and -0.6 (7.1), CmdStan -4.8 and -1.7 (as with CmdStan).
* The project has no quadrature package: Stan's `integrate_1d` is replaced by adaptive Gauss-Hermite quadrature (30 nodes, centred at the mode), which agrees with brute-force integration to about 1e-7 and never fails, so no draws are dropped in K-fold (Stan dropped a few).
* 24.02: the varying-intercept model (266 parameters) uses ReverseDiff with a compiled tape and a dense metric; with the diagonal metric the ESS was only 200-400. 4 chains of 1000 draws (Stan 4 of 4000 thinned by 4). The notebook takes about 7 minutes, about 11 under load, mostly K-fold.
* Helpers: `gauss_hermite`, `post_means`, `pit_discrete`, `pit_ecdf!`, `rootogram!`, `reliability_diagram!` and `pav` are in the support package. The PIT ECDF plots now use the package's difference plot (grey band, blue/red ECDF) instead of the notebook's steel-blue band. `log_lik_integrated` (the integrand), `kfold` and `reloo` use the roach models and stay in the notebooks.

### Chapter 22: Cats

* Book: 22.01 simulation p (0.101, 0.152), book (0.10, 0.16); real cats observed only (0.0228, 0.0266), book (0.02, 0.03); sim2 censored (0.0109, 0.0193) and censoring ignored (0.0445, 0.0454), book (0.01, 0.02) and (0.04, 0.05); the waiting times of 25 and 20 days are reproduced. The book gives no numbers for 22.02; all versions give the same inference, as the book says (censored (0.01738, 0.02064), imputation (0.01755, 0.02086), Poisson (0.01738, 0.02065); the imputation is slightly higher because its imputed time is continuous, Stan gives the same).
* Stan's `vector<lower=days>` (a lower bound per element) has no TransformVariables counterpart: the imputation models use z = log(days_imputed - days) with the log Jacobian sum(z) added, and compute `days_imputed` from the draws. Their log densities are written as sums with dot products (about 10 s under ReverseDiff, against 260 s for a scalar loop).
* 22.02 runs 7-12 minutes with the Stan comparison; most of it is the imputation model on the real cats (11,007 parameters), 3-6 minutes for DynamicHMC and about 4.5 for Stan.

### Chapter 25: Golf

* Book: 25.01 a 2.234, b -0.256, sigma 1.527 degrees (sd 0.023), book 2.23, -0.26, 1.53 (0.02). 25.02 model 4 1.020 degrees, sigma_distance 0.0801, sigma_y 0.00305 (book 1.02, 0.08, 0.003); the residual sd halves from model 6 to model 7 (0.0054 to 0.0025), as the book says; integrated PSIS-LOO -0.5 (0.2) and -12.9 (4.5), book -0.6 (0.3) and -13.0 (4.5); final model 0.873 degrees, sigma_distance 0.133, distance_tolerance 4.36, overshot 1.06, epsilon 0.0006, book 0.8730, 0.1326, 4.354, 1.0545, 0.0006. With random inits model 3 does not mix (R-hat about 1.5), as the book warns.
* Pathfinder is replaced by multi-start L-BFGS (`optim_init`, the best of 10 runs) for the inits of models 3, 5, 10 and 11; the Stan runs start from the same inits. Model 8 starts at model 7's means.
* Stan's `integrate_1d` becomes Gauss-Legendre quadrature with 64 nodes over the window where the log integrand is within 40 of its maximum; it agrees with Stan's log_lik.
* Model 8 uses 2000 draws per chain in both samplers (with 1000, sigma_epsilon reached \|z\| 0.17, ESS about 600). Residuals that are constant over the draws are left out of the comparison.
* Run directly with `include`, 25.02 crashed Julia 1.13 in a parallel GC thread 3 times out of 4, also with allocation-free log densities; under the test runner and collect.jl it ran every time. The same GC crash showed up in 12.06, 14.07 and 19.03.
* Helpers: `optim_init`, `gauss_legendre` and `post_means` are in the support package; `log_lik_epsilon` (the integrand) and `add_draws!` (25.02 only) stay in the notebook.

### Chapter 28: Student grades

* Book: 28.01 flat prior Bayesian R2 0.28 and LOO-R2 0.14 (book 0.32 and 0.19, as with CmdStan; the difference comes from the data file); Pr(R2D2 better than the wide normal prior) 0.90, book 0.94; 28.02 Medu/Fedu posterior correlation -0.59 with little mass near (0, 0), as in Figure 28.5; 28.03 Portuguese Bayesian R2 0.34 and LOO-R2 0.31 (book 0.31 and 0.27, CmdStan as here).
* 28.01: the LOO comparison of the priors puts the scaled normal prior 0.5 (1.2) ahead of R2D2; the book has R2D2 first; the difference is within its standard error. The horseshoe's local scales lambda of irrelevant predictors have a Cauchy-like posterior tail, so their means vary from run to run (\|z\| up to 0.11); b, tau and R2 agree.
* 28.03: the validated search suggests 8 predictors for Portuguese (book and CmdStan 7); at size 7 the elpd difference is -6.0 (SE 5.1), so the choice is borderline. Math: size 6, as with CmdStan (book 4). `loo_varsel` runs its folds one after another, not on threads.
* All models use ReverseDiff (3-10 times faster than ForwardDiff for the horseshoe and R2D2); no divergences.
* Julia 1.13 failed twice in extra runs of 28.03 (once a type-inference error and a hang, once a segfault in a ReverseDiff fit); the test and collect runs passed. 28.03 may occasionally fail in CI.

### Chapter 30: Planetary motion

* The book gives no posterior numbers; its qualitative results are reproduced: with default inits the chains get stuck in different modes (k 1, 2.16, 3.67, 21.8; R-hat 2.2, book > 2); from the optimum MCMC takes about 1 s (30.01, book 1 s) and 15 s (30.02, book 25 s), with R-hat <= 1.003; in 30.02 the posterior is close to the true values.
* No ODE package: the closed-form solution of the Kepler problem (universal variables, `kepler_positions`) replaces `ode_bdf_tol` and `ode_rk45_tol`; it agrees with a fine leapfrog run to about 1e-10. Its cost does not depend on k, so the book's slow chains in high-k modes (2 to 2000 s) do not occur, while the chains stuck in minor modes do.
* Pathfinder is replaced by 40 L-BFGS runs from uniform(-2, 2) starts (`optim_runs`), with all chains (DynamicHMC and Stan) starting at the best optimum; 19 of 40 runs reach the main mode in 30.01, 22 in 30.02 (book: Pathfinder fails in 10 and 29 of 40). Pathfinder's Pareto k is replaced by PSIS with a Laplace proposal (0.34, CmdStan Pathfinder 0.70).
* 30.01 reads the observations from the saved q_obs.csv (Stan's random numbers cannot be reproduced in Julia); the default-init run is computed in the notebook, keeping the warmup draws for Figure 30.1.
* 30.02 uses a dense metric (tree depth 4-5 against about 7 with the diagonal metric).
* Helpers: `optim_runs`, `laplace_pareto_k` and `diagnostics` are in the support package. Open: a `dhmc_sample` option that keeps the warmup draws.

### Chapter 29: No vehicles in the park

* 29.01 and the lme4 comparison of 29.03 (Figure 29.5) use MixedModels.jl (added to the project) for lme4's `glmer`, as the CmdStan notebooks. 29.01 has no Stan models and is the CmdStan notebook with this project's packages; its numbers are those of the CmdStan Todo (the fit with `n_skipped_full` reproduces the book: -2.42 (0.45), 0.07, 0.08, 0.03; sds 1.92 and 2.31).
* 29.03, Figure 29.5: the respondent intervals are wider than lme4's normal-approximation intervals (average width 2.64 against 2.52), as the book says, but the item intervals are slightly narrower (0.32 against 0.34). Possibly because the posterior item intercepts sum to zero while the conditional modes sum to about 4 (not checked). The final DynamicHMC run takes 173 s, 10 times the MixedModels fit (17 s; book 20 times).
* Book: 29.02 model 1 a -2.50 (0.48), R-hat 1.46, ESS 8 (book -2.8 (0.43), 1.09, 49); model 2 sigma_item 2.40 (0.35), R-hat 1.05, ESS 63 (book 2.5 (0.37), 1.14, 28), z_item[1] 3.51 (0.52) (book 3.47 (0.52)); 29.03 centered sigma_item 2.42 (0.34), ESS 2322 (book 2.4 (0.33), 1905). The intercept a is -2.43 against the book's -2.6: the book's printed summaries have a fourth predictor b[4], its code three.
* 29.02: the short 200+200 runs cannot reach \|z\| < 0.1 (largest 0.26): in model 1 a and the item intercepts are not identified separately, in model 2 sigma_item and z_item mix poorly (ESS about 60, Stan 28). That is the book's diagnosis, not a translation error.
* `sum_to_zero_vector` is a Helmert basis with O(K) map and adjoint. The log density and gradient are hand-written (`ad = :manual`, about 0.85 ms per gradient for 51,953 observations and about 2,440 parameters, checked against ForwardDiff). Warmup starts from a diagonal metric from the Hessian at a conditional mode: with DynamicHMC's unit-metric start the first stage ran at tree depth 10.
* Both notebooks run 11-17 minutes with the Stan comparison on the loaded machine, about half of it in Stan; without Stan 29.02 takes about 5 minutes. The final 29.03 run costs 3.4 times the short run (book +50%), since DynamicHMC's default warmup has 900 iterations.
* Helpers: `sum_to_zero`, `sum_to_zero_adjoint` and `ManualGradient` (the `ad = :manual` hook) are in the support package; `summary_park` (chapter 29 only) stays in the notebooks. Open: an initial-metric option for `dhmc_sample`.

### Chapter 31: Mixture of a Poisson and a logistic regression

* Book: Figure 31.1 R-hat 1.27/1.25/1.10 with theta near its prior; the ordered model's SBC has divergent fits in 23 of 100 (book about 1 in 4, CmdStan 24); 31.02 the first version fails for beta[1] and log_lik with 10 simulations, as in the book; 31.03 95% coverage of beta[1] 0.932 (0.906-0.951), consistent with the book's 93-97% (CmdStan 0.936), and beta[2]'s 90% interval excludes 0 in 48% of fits (book about 50%).
* `dhmc_sbc_run` (14.01) replaces `sbc_run`, with the same generators and seeds, so the simulated datasets are those of the CmdStan notebooks. Each Stan program is compared with Stan once, on one representative dataset.
* 31.01: the first mixture program (the book's buggy one) and the fixed `log_mix` program are bimodal, so the comparison of means depends on how the chains split between the modes (\|z\| up to 0.22).
* 31.02: as with CmdStan and unlike the book, the merged-intercept model passes with 10 simulations and fails only with 100.
* 31.03: beta[1] narrowly fails SBC with 500 simulations (gamma 0.0020, threshold 0.0025), where the book says it passes neatly; CmdStan's `sbc_run` on the same 500 datasets gives 0.0026 and the same mean rank (53.0), so the cause is the datasets, not the sampler. The 200-simulation run uses 4 chains of 250 draws (only divergences and the Fano factor matter there); 29 fits are divergent (CmdStan 45). The first combined test run failed once on 31.03 without a log; it passed alone afterwards (300 s).
* Helpers: `dhmc_sbc_run` and `bernoulli_logit_sum` are in the support package. Open: a `derived(post, data)` form for `dhmc_sbc_run` (worked around with `with_data`); `add_log_lik!` (31.02 only) stays in the notebook.

### Chapter 26: Sharks

* Book: omega_11 0.958 (0.946, 0.969), omega_22 0.963 (0.951, 0.973), omega_12 0.042, omega_21 0.037, book 0.96 (0.95, 0.97) and 0.04 (0.03, 0.05); mean steps 79 and 215 m (book "8" and "22" m, apparently in units of 10 m); delta_1 0.505 (0.365, 0.648), book 0.48 (0.41, 0.55): the wider interval comes from the data (step lengths computed in the notebook rather than with moveHMM), Stan gives the same.
* Label switching: the ordered and non-exchangeable models are compared on the chains in the main mode only (7 of 10 DynamicHMC chains for each; Stan 8 and 6), the exchangeable model after relabeling. 3 of 10 ordered chains stick at mu1 ≈ mu2 (lp -2677 against -2233), as the book describes; the 4 exchangeable DynamicHMC chains did not switch labels (the book's 10 chains had R-hat 10.5).
* 26.02: the generated quantities of `step_turn_hmm.stan` (forward-backward, FFBS, pseudo-residuals) are Julia code run on the relabeled draws; they agree with Stan's (state-1 fraction 0.4937 against 0.4934, total llike -2207.7 against -2207.8). Chum observations in WSF1 T1 are decoded as state 1 in 99.3% of draws, against 56.7% without chum.
* 26.04: the varying-intercept model (175 parameters) uses a trackwise ForwardDiff gradient (about 1 ms against 8 ms for ForwardDiff over all parameters, equal to 1e-12).
* The covariate and varying-intercept models start at the relabeled means of the basic DynamicHMC fit; Stan gets the same inits.
* Run times with the Stan comparison are 13-20 minutes for 26.01, 26.03 and 26.04 (the DynamicHMC parts 5, 5 and 8 minutes; the rest is Stan, 10-chain fits in 26.01).
* Helpers: `stan_init`, `dhmc_sample_inits`, `lp_draws` and `dhmc_sample_gradient` are in the support package; the trackwise gradient is model-specific and stays in 26.04.

### Chapter 27: Births

* Book: 27.02 mode -0.054, 1.13, 0.18, 0.81 (book -0.06, 1.1, 0.18, 0.81); Laplace Pareto k 1.18 (book 1.0); sigma_f1 0.58, length scale 0.23 = 487 days, sigma 0.813 (book 0.58, 0.23, about 485 days, 0.81); periodic length scale 89 days and variance shares 32% and 8% (book about 91 days, 36% and 8%); beta_f3 0.357, 0.125, 0.041, 0.173, -1.107, -1.524 (book 0.35, 0.13, 0.041, 0.17, -1.1, -1.5); explained variance 89% and 90%, as the book. 27.04 nu 0.76 (book about 0.6, CmdStan 0.71); Pr(negative effect) April 1st 0.96 and Halloween 0.85 (book 0.92 and 0.83); Memorial Day -14% (book 15%).
* All models use hand-written gradients (`ad = :manual`, checked against ForwardDiff to about 1e-14); models that are linear in beta use a precomputed Gram matrix, so a gradient takes microseconds instead of a pass over the 7305 days.
* Pathfinder is replaced by draws from a Laplace approximation (L-BFGS and a finite-difference Hessian) as initial values; Pathfinder runs only in the Stan comparison. The short runs have 115 warmup iterations (Stan 100) and 100 draws per chain.
* The short runs of 27.02-27.04 are far from converged in both samplers (hyperparameter ESS 20-300 in 27.02, below 10 for sigma_f4 in 27.04; DynamicHMC 8rhs R-hat up to 1.64, CmdStan up to 2.5), so many \|z\| are above 0.1 (in 27.03 up to 80 for the horseshoe lambdas, whose posteriors have very heavy tails); the notebooks explain this. sigma, the floating-day effects and sigma_f4 agree in 27.03.
* 27.03: models 5, 8t and 8rhs use 2 chains; 8t and 8rhs start from the last draws of model 8, because 8t chains got stuck in a corner. The LOO comparison puts 8 RHS ahead of 8t by 8.0 (4.8), CmdStan the other way round by 12.5 (3.9): with these runs the difference is not reliable.
* 27.04 runs 2 chains of 300 warmup and 300 draws with delta 0.95, started at the model-8 mode (CmdStan 4 chains of 500 and 1000).
* Run times: 27.03 about 14 minutes with the Stan comparison and 13.5 without, 27.04 10-15 minutes.
* Helpers: `PHI`, `PHI_periodic`, `diagSPD_EQ` and `ManualGradient` (the `ad = :manual` adapter) are in the support package, and `short_mcmc` is now a wrapper of `dhmc_sample_inits`. `diagSPD_periodic` stays in the notebooks: it uses their log Bessel function with derivatives, which the hand-written gradient needs.
