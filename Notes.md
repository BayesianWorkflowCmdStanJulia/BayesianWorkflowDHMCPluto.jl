### Tag version notes

1. git commit -m "Tag vX.Y.Z: changes"
2. git tag vX.Y.Z
3. git push origin main --tags

### Cloning the repository

```
$ cd ~/.julia/dev
$ git clone https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowDHMCPluto.jl.git BayesianWorkflowDHMCPluto
$ cd BayesianWorkflowDHMCPluto/notebooks
$ julia
```
and in the Julia REPL:

```
julia> using Pluto
julia> Pluto.run()
```

Pluto opens a notebook in your default browser.
