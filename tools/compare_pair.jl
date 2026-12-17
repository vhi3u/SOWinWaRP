# compare_pair.jl -- the standard comparison of a new run against its control, in one command (login node):
#
#     julia --project=. tools/compare_pair.jl <CONTROL> <RUN>          # e.g. cpl_turn17 cpl_turn17_ne6e6
#
# Runs, one after another, each in its own Julia process (one failure does not stop the rest):
#     barotropic_circulation, transport_timeseries, compare_eke, ice_meridional_transport   both runs
#     compare_nsidc                                                                         RUN, with REF=CONTROL
#     compare_bsose, zonal_bias, front_position                                             RUN only (the control's
#                                                                                           were read already)
#     eddy_noise                                                                            both: the run-run spread is
#                                                                                           its noise floor
# Everything they print goes to the terminal and to out/compare_<CONTROL>_vs_<RUN>.log; paste the log. Figures land
# where each tool puts them. Ends with a line per tool: ok, or FAILED with its exit code.

length(ARGS) == 2 || error("usage: julia --project=. tools/compare_pair.jl <CONTROL> <RUN>")
const CONTROL, RUN = ARGS
const ROOT = normpath(joinpath(@__DIR__, ".."))

const STEPS = [
    ("barotropic_circulation",   [CONTROL, RUN], Pair{String,String}[]),
    ("transport_timeseries",     [CONTROL, RUN], Pair{String,String}[]),
    ("compare_eke",              [CONTROL, RUN], Pair{String,String}[]),
    ("ice_meridional_transport", [CONTROL, RUN], Pair{String,String}[]),
    ("compare_nsidc",            [RUN],          ["REF" => CONTROL]),
    ("compare_bsose",            [RUN],          Pair{String,String}[]),
    ("eddy_noise",               [CONTROL, RUN], Pair{String,String}[]),
    ("zonal_bias",               [RUN],          Pair{String,String}[]),
    ("front_position",           [RUN],          Pair{String,String}[]),
]

for t in first.(STEPS)
    isfile(joinpath(ROOT, "tools", "$t.jl")) || error("tools/$t.jl not found")
end

mkpath(joinpath(ROOT, "out"))
const LOG = joinpath(ROOT, "out", "compare_$(CONTROL)_vs_$(RUN).log")
results = Tuple{String,Int,Float64}[]

open(LOG, "w") do log
    say(s) = (println(s); println(log, s); flush(log))
    say("compare_pair: $CONTROL (control) vs $RUN, started $(round(Int, time()))")
    for (tool, args, env) in STEPS
        envtxt = isempty(env) ? "" : join(("$k=$v" for (k, v) in env), " ") * " "
        say("\n" * "="^100 * "\n== $(envtxt)tools/$tool.jl $(join(args, ' '))\n" * "="^100)
        jl  = `$(Base.julia_cmd()) --project=$ROOT $(joinpath(ROOT, "tools", "$tool.jl")) $args`
        cmd = addenv(`bash -c 'exec "$@" 2>&1' _ $jl`, env...)   # stderr (@info, @warn) into the same stream
        t₀ = time()
        # merged stdout+stderr, streamed line by line to both the terminal and the log
        p = open(ignorestatus(Cmd(cmd; dir = ROOT)), "r")
        for line in eachline(p)
            say(line)
        end
        wait(p)
        code = p.exitcode
        push!(results, (tool, code, (time() - t₀) / 60))
    end
    say("\n" * "="^100 * "\ncompare_pair summary ($CONTROL vs $RUN):")
    for (tool, code, mins) in results
        say("  " * rpad(tool, 26) * (code == 0 ? "ok" : "FAILED (exit $code)") * "   $(round(mins, digits = 1)) min")
    end
    say("log: $LOG")
end
