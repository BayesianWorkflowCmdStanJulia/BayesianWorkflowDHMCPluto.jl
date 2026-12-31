# drive.jl <project> <notebook> <outfile>: run the cells in file order, write what each shows
ENV["GKSwstype"] = "nul"
using REPL, Random
proj, nb, out = ARGS
src = read(nb, String)
src = first(split(src, "# ╔═╡ Cell order:"))
src = replace(src, r"Pkg\.activate\([^\n]*\)\)" => "Pkg.activate($(repr(proj)); io = devnull)")
cells = split(src, "# ╔═╡ ")
mod = Main
Random.seed!(0)
include_string(REPL.softscope, mod, cells[1])
open(out * ".tmp", "w") do io
    for c in cells[2:end]
        id, code = split(c, "\n"; limit = 2)
        v = try
            include_string(REPL.softscope, mod, code, id)
        catch e
            println(io, "=== ", id, " ERROR"); showerror(io, e); println(io); flush(io)
            showerror(stderr, e, catch_backtrace()); exit(1)
        end
        println(io, "=== ", id)
        v === nothing || endswith(rstrip(code), ";") && continue
        T = string(typeof(v))
        occursin(r"^(Makie|Markdown|HTML|CairoMakie)", T) && (println(io, "<", first(T, 30), ">"); continue)
        s = try
            Base.invokelatest(sprint, show, MIME("text/plain"), v; context = (:limit => true, :displaysize => (60, 200)))
        catch; "<no show>"; end
        println(io, first(s, 6000)); flush(io)
    end
end
mv(out * ".tmp", out * ".txt"; force = true)
