# drive.jl <project> <notebook> <outfile>: run the xx_cells in file order, write what each shows
ENV["GKSwstype"] = "nul"
using REPL, Random
xx_proj, xx_nb, xx_out = ARGS
xx_src = read(xx_nb, String)
xx_src = first(split(xx_src, "# ╔═╡ Cell order:"))
xx_src = replace(xx_src, r"Pkg\.activate\([^\n]*\)\)" => "Pkg.activate($(repr(xx_proj)); io = devnull)")
xx_cells = split(xx_src, "# ╔═╡ ")
Random.seed!(0)
include_string(REPL.softscope, Main, xx_cells[1])
open(xx_out * ".tmp", "w") do io
    for c in xx_cells[2:end]
        id, code = split(c, "\n"; limit = 2)
        v = try
            include_string(REPL.softscope, Main, code, id)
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
mv(xx_out * ".tmp", xx_out * ".txt"; force = true)
