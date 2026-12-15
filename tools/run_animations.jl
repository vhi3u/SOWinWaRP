# run_animations.jl -- a run's standard movies in one command (what ./run_animate_simulation makes), into animations/.
#
#     julia --project=. tools/run_animations.jl <RUN>
#
# Queued on its own by a run script whose RUN_DIAGNOSTICS is true (src/submit_diagnostics.jl: a CPU job after the GPU
# job ends, beside the diagnostics); by hand it runs anywhere, the login node included (memory permitting: the movies
# hold the whole run).
#
#   <RUN>_surface.mp4, <RUN>_midlon.mp4, <RUN>_midlon_focus.mp4   tools/animate_simulation.jl
#   <RUN>_sea_ice.mp4                                              tools/animate_sea_ice.jl (when <RUN>_sea_ice.nc exists)
#
# Captions take the start date from the files' start_date attribute (every run script stamps it); START_DATE is not set
# here, unlike ./run_animate_simulation, whose 2014-06-01 is wrong for a March start. Each movie runs in its own process
# with --compiled-modules=existing (memory: cpu-precompile-breaks-cuda); its output goes to animations/<RUN>_<movie>.log.

@isdefined(run_file) || include(joinpath(@__DIR__, "..", "src", "run_registry.jl"))   # run_file: output/<run>/
length(ARGS) == 1 || error("usage: julia --project=. tools/run_animations.jl <RUN>")
const RUN  = ARGS[1]
const ROOT = normpath(joinpath(@__DIR__, ".."))
const OUT  = joinpath(ROOT, "animations")
mkpath(OUT)

const MOVIES = [
    ("simulation", "animate_simulation", run_file(RUN, "surface"; dir = ROOT)),
    ("sea_ice",    "animate_sea_ice",    run_file(RUN, "sea_ice"; dir = ROOT)),
]

nfail = 0
for (name, fn, needs) in MOVIES
    if !isfile(needs)
        println("  ", rpad(name, 12), "skipped (no $(relpath(needs, ROOT)))")
        continue
    end
    logfile = joinpath(OUT, "$(RUN)_$(name).log")
    code = "include(joinpath(\"tools\", \"$fn.jl\")); $fn(ARGS[1])"
    cmd = Cmd(`$(Base.julia_cmd()) --compiled-modules=existing --project=$ROOT -e $code $RUN`; dir = ROOT, ignorestatus = true)
    t₀ = time()
    p = open(io -> run(pipeline(cmd; stdout = io, stderr = io)), logfile, "w")
    ok = success(p)
    ok || (global nfail += 1)
    println("  ", rpad(name, 12), ok ? "ok    " : "FAILED", "  ", lpad(string(round((time() - t₀) / 60, digits = 1)), 5), " min")
    ok || for l in readlines(logfile)[max(1, end - 7):end]; println("      | ", l); end
end
println(nfail == 0 ? "movies in animations/$(RUN)_*.mp4" : "$nfail FAILED; logs in animations/$(RUN)_*.log")
