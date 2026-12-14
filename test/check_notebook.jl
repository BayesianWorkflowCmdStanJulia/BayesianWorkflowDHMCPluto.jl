# Run one notebook and print its comparison with Stan.
#
#   julia --project=. test/check_notebook.jl "notebooks/BW/00-Getting started.jl"
#
# Prints `stan_comparison` (or the `comparison` of every `res…` variable) with
# the largest |z| per model, and `stan_timing`. A translation counts as done when
# the posterior means agree with Stan's within about 0.1 posterior sd.

ENV["GKSwstype"] = "nul"
using REPL

path = abspath(ARGS[1])
mod = Module(:Notebook)
Base.include(REPL.softscope, mod, path)

using DataFrames

function show_table(name, df)
    println("\n== ", name)
    show(stdout, MIME"text/plain"(), df; allrows = true, allcols = true, truncate = 0)
    println()
end

tables = Pair{String,DataFrame}[]
if isdefined(mod, :stan_comparison)
    push!(tables, "stan_comparison" => getfield(mod, :stan_comparison))
else
    for n in names(mod; all = true)
        v = getfield(mod, n)
        has_comparison(x) = x isa NamedTuple && haskey(x, :comparison) && x.comparison isa DataFrame
        if has_comparison(v)
            push!(tables, string(n) => v.comparison)
        elseif v isa AbstractVector && !isempty(v) && all(has_comparison, v)
            for (i, x) in enumerate(v)
                push!(tables, "$(n)[$i]" => x.comparison)
            end
        end
    end
end

for (n, df) in tables
    show_table(n, df)
end

all_z = reduce(vcat, [df for (_, df) in tables]; init = DataFrame())
if nrow(all_z) > 0 && "z" in names(all_z)
    z = filter(isfinite, abs.(all_z.z))
    println("\nlargest |z|: ", isempty(z) ? "none" : round(maximum(z); digits = 3))
    if "model" in names(all_z)
        show_table("largest |z| per model",
            combine(groupby(all_z, :model), :z => (x -> maximum(abs, filter(isfinite, x); init = 0.0)) => :max_abs_z))
    end
end
isdefined(mod, :stan_timing) && show_table("stan_timing", getfield(mod, :stan_timing))
