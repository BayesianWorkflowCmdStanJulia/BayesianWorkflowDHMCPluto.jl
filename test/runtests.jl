using Test

# Smoke test: every Pluto notebook in `notebooks/` must run top to bottom
# without an error.
#
# Each notebook runs in its own Julia process, with this project active,
# and is loaded with `REPL.softscope`, the scoping Pluto uses for cells.
# The test checks that the cells execute; it does not check plots or
# interactive (`@bind`) behaviour.
#
# Environment variables:
#   BWP_NOTEBOOKS  only run notebooks whose path contains this text
#                  (the slow notebooks are then included when they match)
#   BWP_SLOW       true: also run the slow notebooks listed in test/slow_notebooks.txt
#                  (skipped by default; CI runs them weekly and when started by hand)
#   BWP_CHAPTERS   only run the notebooks of these chapters, e.g. "12" or "0,1,2"
#                  (the number before the first `.` or `-` of the file name)
#   BWP_NTASKS     number of notebooks run at once (default 4)
#   BWP_TIMEOUT    seconds allowed per notebook (default 2400)
#   BWP_STAN       true: also run the Stan comparisons (needs CmdStan.jl in the default
#                  environment and a CmdStan installation);
#                  passed on to the notebooks, whose `compare_stan` cell reads it

const PROJECT_DIR = dirname(@__DIR__)
const NOTEBOOK_DIR = joinpath(PROJECT_DIR, "notebooks")
const LOG_DIR = mktempdir()

const FILTER = get(ENV, "BWP_NOTEBOOKS", "")
const CHAPTERS = [parse(Int, strip(c)) for c in split(get(ENV, "BWP_CHAPTERS", ""), ",") if !isempty(strip(c))]
const NTASKS = parse(Int, get(ENV, "BWP_NTASKS", "4"))
const TIMEOUT = parse(Int, get(ENV, "BWP_TIMEOUT", "2400"))
const RUN_SLOW = get(ENV, "BWP_SLOW", "false") == "true" || !isempty(FILTER)

# One notebook path (relative to notebooks/) per line; `#` starts a comment.
const SLOW = let file = joinpath(@__DIR__, "slow_notebooks.txt")
    isfile(file) ? filter(!isempty, [strip(replace(l, r"#.*" => "")) for l in readlines(file)]) : String[]
end
is_slow(path) = relpath(path, NOTEBOOK_DIR) in SLOW

function find_notebooks(dir)
    files = String[]
    for (root, _, names) in walkdir(dir), name in names
        endswith(name, ".jl") || continue
        path = joinpath(root, name)
        occursin("### A Pluto.jl notebook ###", read(path, String)) || continue
        occursin(FILTER, relpath(path, dir)) || continue
        m = match(r"^(\d+)[.-]", name)
        isempty(CHAPTERS) || (m !== nothing && parse(Int, m[1]) in CHAPTERS) || continue
        push!(files, path)
    end
    return sort(files)
end

function run_notebook(path)
    logfile = joinpath(LOG_DIR, replace(relpath(path, NOTEBOOK_DIR), r"[/ :]" => "_") * ".log")
    script = "ENV[\"GKSwstype\"] = \"nul\"; using REPL; include(REPL.softscope, ARGS[1])"
    cmd = `$(Base.julia_cmd()) --project=$PROJECT_DIR -e $script $path`
    start = time()
    proc = open(pipeline(ignorestatus(cmd); stdout = logfile, stderr = logfile, append = false))
    timed_out = false
    while process_running(proc)
        if time() - start > TIMEOUT
            kill(proc)
            timed_out = true
            break
        end
        sleep(1)
    end
    wait(proc)
    ok = !timed_out && success(proc)
    return (; path, ok, timed_out, seconds = round(Int, time() - start), logfile)
end

notebooks = find_notebooks(NOTEBOOK_DIR)
skipped = RUN_SLOW ? String[] : filter(is_slow, notebooks)
filter!(p -> !(p in skipped), notebooks)
println("Running $(length(notebooks)) notebooks, $NTASKS at a time (logs in $LOG_DIR).")
for p in skipped
    println("Skipping slow notebook $(relpath(p, NOTEBOOK_DIR)) (set BWP_SLOW=true to run it).")
end

results = asyncmap(run_notebook, notebooks; ntasks = NTASKS)

@testset "Notebooks" begin
    for r in results
        name = relpath(r.path, NOTEBOOK_DIR)
        status = r.ok ? "ok" : r.timed_out ? "TIMED OUT" : "FAILED"
        println(rpad(status, 10), lpad("$(r.seconds)s", 6), "  ", name)
        if !r.ok
            println("  log: ", r.logfile)
            lines = readlines(r.logfile)
            i = findfirst(l -> occursin("ERROR", l), lines)
            i === nothing || foreach(l -> println("    ", l), lines[i:min(end, i + 8)])
        end
        @testset "$name" begin
            @test r.ok
        end
    end
    for p in skipped
        @testset "$(relpath(p, NOTEBOOK_DIR)) (slow, skipped)" begin
            @test_skip false
        end
    end
end
