# BayesianWorkflowDHMCPluto.jl

[![Notebooks](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowDHMCPluto.jl/actions/workflows/Notebooks.yml/badge.svg)](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowDHMCPluto.jl/actions/workflows/Notebooks.yml)

> **Status:** all 110 CmdStan notebooks are translated (chapters 1–31). [docs/Todo.md](docs/Todo.md) lists the translation status of each notebook and how the results compare with the book.

## Purpose

This project works through the examples of *Bayesian Workflow* (Andrew Gelman, Aki Vehtari and coauthors) in Pluto notebooks, with the models written as plain Julia log densities and sampled with [DynamicHMC.jl](https://github.com/tpapp/DynamicHMC.jl).

The models are translations of the Stan models in [BayesianWorkflowCmdStanPluto](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowCmdStanPluto.jl), the reference project. Each translated notebook shows the Stan model, its DynamicHMC version and, at the end, both posteriors side by side, with the Stan model run through [CmdStan.jl](https://github.com/StanJulia/CmdStan.jl) v7. How Stan constructs map to Julia is described in [docs/Translation.md](docs/Translation.md).

Support functions, the DynamicHMC helpers (`dhmc_sample`, `posterior_df`, `dhmc_quap`, `pointwise_loglik`, …), the diagnostics, LOO and SBC functions of the book (`rhat`, `ess_bulk`, `loo_compare`, `sbc_rank`, …) and the Bayesian Workflow datasets (`bw_datadir`) come from [BayesianWorkflow.jl](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflow.jl); the functions for this sampler are an extension of it, which Julia loads when a notebook has `using BayesianWorkflow, DynamicHMC, TransformVariables`. Plots use (Cairo)Makie.jl.

The project follows [RegressionAndOtherStoriesDHMCPluto](https://github.com/RegressionAndOtherStoriesJulia/RegressionAndOtherStoriesDHMCPluto.jl) and [StatisticalRethinkingDHMCPluto](https://github.com/StatisticalRethinkingJulia/StatisticalRethinkingDHMCPluto.jl), which do the same for two other books.

The overview of all Bayesian Workflow projects is in [BayesianWorkflow.jl](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflow.jl).

## Usage

The notebooks need:

* Julia 1.11 or later.
* Only for the Stan comparison cells: CmdStan.jl and a CmdStan installation (≥ 2.40). CmdStan.jl is not part of this project; add it to your default environment (`julia -e 'using Pkg; Pkg.add("CmdStan")'`), from where the notebooks load it. Point CmdStan.jl to the CmdStan installation with `ENV["CMDSTAN"]` (or `ENV["JULIA_CMDSTAN_HOME"]`), e.g. in `~/.julia/config/startup.jl`; see the CmdStan.jl README. The comparison runs only when the environment variable `BWP_STAN` is `true`; without it the notebooks need neither CmdStan.jl nor CmdStan.

1. Clone this project into `~/.julia/dev`, with this folder name (the notebooks activate the environment at that path), and install the dependencies. BayesianWorkflow.jl comes from the registry:

```
$ cd ~/.julia/dev
$ git clone https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowDHMCPluto.jl.git BayesianWorkflowDHMCPluto
$ cd BayesianWorkflowDHMCPluto
$ julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

To change BayesianWorkflow.jl as well, clone it and run `Pkg.develop(path = "../BayesianWorkflow")` in this project's environment.

2. Start a Pluto notebook server from an environment that includes `Pluto`:

```
$ cd notebooks
$ julia

julia> using Pluto
julia> Pluto.run()
```

3. A Pluto page opens in your browser. Select a notebook in the `open a file` entry box, e.g. type `./BW/`.

## Using Pluto's package management (or not!)

The notebooks start with `Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))`, so they run inside this project's environment instead of Pluto's built-in package manager. This requires the project to be cloned in `~/.julia/dev` as shown above. Switching between notebooks is also much faster this way.

## Notebooks

* `notebooks/BW/00-Getting started.jl`: the linear regression of `00-A first pass through the workflow` (simulated data, prior and posterior predictive checks, convergence diagnostics, PSIS-LOO), translated to DynamicHMC.jl and compared with Stan. It shows the pattern of the chapter notebooks.

All chapters are translated, with the same file names as the BayesianWorkflowCmdStanPluto notebooks; see [docs/Todo.md](docs/Todo.md).

## Testing

`test/runtests.jl` runs the notebooks and checks that every cell runs. How to use it, with examples of the `BWP_...` variables that select notebooks and control the run, is described in [Testing the notebooks](https://bayesianworkflowcmdstanjulia.github.io/BayesianWorkflow.jl/dev/testing/) in the BayesianWorkflow.jl documentation.

## License

The code in this project is released under the [MIT License](LICENSE.md). The datasets come with BayesianWorkflow.jl and remain under the terms of their original sources.

## Acknowledgements

Of course, without the *Bayesian Workflow* book and its examples and data in the [Bayesian Workflow book repository](https://github.com/avehtari/Bayesian-Workflow), this project would not have been possible.
