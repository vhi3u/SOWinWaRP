# run_diagnostics.jl -- the crucial diagnostics of a run against its control, in one command (roadmap gates 0-4,
# vault: Model Validation Roadmap.md).
#
#     julia --project=. tools/run_diagnostics.jl <RUN> <CONTROL>          # e.g. cpl_melt cpl_turn17_ne6e6
#
# Started on its own by a run script whose RUN_DIAGNOSTICS is true (src/submit_diagnostics.jl: a CPU job after the
# GPU job ends); by hand it runs anywhere, the login node included.
#
# Each tool runs in its own Julia process (one failure does not stop the rest), with --compiled-modules=existing: it
# uses the package caches already built and never compiles new ones, so a CPU node cannot rebuild CUDA's (memory:
# cpu-precompile-breaks-cuda). A tool that would need a rebuild fails instead; rerun it on the login node.
#
# PRINTS one line per tool (ok / FAILED, minutes) and, for a failure, its last lines. Each tool's full output is in
# out/diag_<RUN>/<tool>.log; figures land where the tool puts them (plots/).

length(ARGS) == 2 || error("usage: julia --project=. tools/run_diagnostics.jl <RUN> <CONTROL>")
const RUN, CONTROL = ARGS
const ROOT = normpath(joinpath(@__DIR__, ".."))

#  tool                        arguments       environment                 roadmap rows
const STEPS = [
    ("transport_timeseries",     [CONTROL, RUN], Pair{String,String}[]),           # 0.2 volume, 1.4 eastward excess, 3.3 slope current
    ("front_position",           [RUN],          Pair{String,String}[]),           # 1.1 fronts, 1.2 Δη
    ("compare_eke",              [CONTROL, RUN], Pair{String,String}[]),           # 1.5 eddy energy
    ("compare_bsose",            [RUN],          Pair{String,String}[]),           # 1.6 systematic surface error, 1.7 drift, 3.2/3.5 coast
    ("zonal_bias",               [RUN],          Pair{String,String}[]),           # 0.3 boundary bands, 1.7 interior
    ("compare_nsidc",            [RUN],          ["REF" => CONTROL]),   # 2.1 extent, 2.2 IIEE
    ("ice_meridional_transport", [CONTROL, RUN], Pair{String,String}[]),           # 2.4 export across 65S and 60S
    ("ice_growth_budget",        [RUN],          Pair{String,String}[]),           # 2.8 what grows and melts the ice
    ("compare_meop",             [CONTROL, RUN], Pair{String,String}[]),           # 3.1 shelf against the seals
    ("compare_spira_mld",        [RUN],          Pair{String,String}[]),           # 4.1 mixed layer against observed profiles
]

for (t, _, _) in STEPS
    isfile(joinpath(ROOT, "tools", "$t.jl")) || error("tools/$t.jl not found")
end
for r in (RUN, CONTROL)
    isfile(joinpath(ROOT, "$(r)_surface.nc")) || error("no $(r)_surface.nc in $ROOT: is $r finished, and its name right?")
end

const LOGDIR = joinpath(ROOT, "out", "diag_$RUN")
mkpath(LOGDIR)
println("diagnostics: $RUN against $CONTROL; full output in out/diag_$RUN/")

results = Tuple{String, Bool, Float64}[]
for (tool, args, env) in STEPS
    logfile = joinpath(LOGDIR, "$tool.log")
    jl  = `$(Base.julia_cmd()) --compiled-modules=existing --project=$ROOT $(joinpath(ROOT, "tools", "$tool.jl")) $args`
    cmd = Cmd(addenv(jl, env...); dir = ROOT, ignorestatus = true)
    t₀  = time()
    p   = open(io -> run(pipeline(cmd; stdout = io, stderr = io)), logfile, "w")   # stdout and stderr, one file
    ok, mins = success(p), (time() - t₀) / 60
    push!(results, (tool, ok, mins))
    println("  ", rpad(tool, 26), ok ? "ok    " : "FAILED", "  ", lpad(string(round(mins, digits = 1)), 5), " min")
    if !ok
        lines = readlines(logfile)
        for l in lines[max(1, end - 7):end]; println("      | ", l); end
    end
end

nfail = count(r -> !r[2], results)
println(nfail == 0 ? "all $(length(results)) tools ok" :
        "$nfail of $(length(results)) FAILED (a \"not precompiled\" failure: rerun that tool on the login node)")
open(joinpath(LOGDIR, "summary.txt"), "w") do io
    for (tool, ok, mins) in results
        println(io, rpad(tool, 26), ok ? "ok    " : "FAILED", "  ", round(mins, digits = 1), " min")
    end
end
