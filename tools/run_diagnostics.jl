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
# PRINTS one line per tool (ok / FAILED, minutes) and, for a failure, its last lines; then the SCORECARD: every
# "SCORE <run> <row> <key> <value>" line the tools printed (tools/score.jl), the run's value against the control's and
# the roadmap target, PASS / FAIL (or "info" for a reference number). The control's values come from the same tool
# outputs where the tool ran both, else from out/<CONTROL>_diagnostics/scores.tsv (written when the control's own
# diagnostics ran). Each tool's full output is in out/<RUN>_diagnostics/<tool>.log (the queued job's own log is
# out/diag_<RUN>); every tool's figures go to plots/<RUN>/ (OUTDIR set per tool), not loose in plots/.
# TARGETS below are the roadmap's (vault: Model Validation Roadmap.md); change them there and here together.

@isdefined(run_file) || include(joinpath(@__DIR__, "..", "src", "run_registry.jl"))   # run_file: output/<run>/
using Printf

length(ARGS) == 2 || error("usage: julia --project=. tools/run_diagnostics.jl <RUN> <CONTROL>")
const RUN, CONTROL = ARGS
const ROOT = normpath(joinpath(@__DIR__, ".."))

#  tool                        arguments       environment                 roadmap rows
const STEPS = [
    ("transport_timeseries",     [CONTROL, RUN], Pair{String,String}[]),           # 0.2 volume, 1.4 eastward excess, 3.3 slope current
    ("front_position",           [RUN],          Pair{String,String}[]),           # 1.1 fronts, 1.2 Δη
    ("compare_eke",              [CONTROL, RUN], Pair{String,String}[]),           # 1.5 eddy energy
    ("compare_bsose",            [RUN],          Pair{String,String}[]),           # 1.6 systematic surface error, 1.7 drift, 3.2/3.5 coast
    ("eddy_noise",               [CONTROL, RUN], Pair{String,String}[]),           # 1.6 misfit against the run-run eddy noise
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
    isfile(run_file(r, "surface"; dir = ROOT)) || error("no $(run_file(r, "surface"; dir = ROOT)): is $r finished, and its name right?")
end

const LOGDIR = joinpath(ROOT, "out", "$(RUN)_diagnostics")   # not out/diag_RUN: that is the diagnostics job's own log
mkpath(LOGDIR)
const FIGDIR = joinpath(ROOT, "plots", RUN)                  # every tool's figures, through its OUTDIR
mkpath(FIGDIR)
println("diagnostics: $RUN against $CONTROL; full output in out/$(RUN)_diagnostics/, figures in plots/$(RUN)/")

results = Tuple{String, Bool, Float64}[]
for (tool, args, env) in STEPS
    logfile = joinpath(LOGDIR, "$tool.log")
    jl  = `$(Base.julia_cmd()) --compiled-modules=existing --project=$ROOT $(joinpath(ROOT, "tools", "$tool.jl")) $args`
    cmd = Cmd(addenv(jl, env..., "OUTDIR" => FIGDIR); dir = ROOT, ignorestatus = true)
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

# ── scorecard ─────────────────────────────────────────────────────────────────────────────────────
# (key pattern, target text, test). `b` is the same metric's B-SOSE reference when the tool printed one (key_BSOSE).
within(x, a)     = abs(x) <= a
between(x, a, b) = a <= x <= b
const TARGETS = [
    (r"_vs_(BSOSE|CTOH)$",         "|x| ≤ 0.25°",            (x, b) -> within(x, 0.25)),
    (r"_yr2_minus_yr1$",           "|x| ≤ 0.2°",             (x, b) -> within(x, 0.2)),
    (r"^deta_ratio$",              "0.95-1.05",              (x, b) -> between(x, 0.95, 1.05)),
    (r"^net_inflow",               "|x| ≤ 2 Sv",             (x, b) -> within(x, 2)),
    (r"^totalE_minus",             "|x| ≤ 3 Sv",             (x, b) -> within(x, 3)),
    (r"^slope120E",                "|x| ≤ 1 Sv",             (x, b) -> within(x, 1)),
    (r"^EKE_ratio",                "0.7-1.4",                (x, b) -> between(x, 0.7, 1.4)),
    (r"^dT_\d+-\d+S$",             "|x| ≤ 0.3 °C",           (x, b) -> within(x, 0.3)),
    (r"^dS_\d+-\d+S$",             "|x| ≤ 0.05",             (x, b) -> within(x, 0.05)),
    (r"^noise_ratio_",             "≤ 1.5 (1 = eddy noise)", (x, b) -> x <= 1.5),
    (r"^spira_dT_surf",            "|x| ≤ |B-SOSE's| + 0.1", (x, b) -> isfinite(b) && abs(x) <= abs(b) + 0.1),
    (r"^spira_dS_surf",            "|x| ≤ |B-SOSE's| + 0.02", (x, b) -> isfinite(b) && abs(x) <= abs(b) + 0.02),
    (r"^section_dT_per_yr",        "|x| ≤ 0.05 °C/yr",       (x, b) -> within(x, 0.05)),
    (r"^dT_0-100m_band$",          "|x| ≤ 0.05 °C",          (x, b) -> within(x, 0.05)),
    (r"^dS_0-100m_band$",          "|x| ≤ 0.01",             (x, b) -> within(x, 0.01)),
    (r"^dT_100-500m_3-5deg_in$",   "|x| ≤ 0.1 °C",           (x, b) -> within(x, 0.1)),
    (r"^dS_100-500m_3-5deg_in$",   "|x| ≤ 0.02",             (x, b) -> within(x, 0.02)),
    (r"^extent_bias_pct",          "|x| ≤ 15 %",             (x, b) -> within(x, 15)),
    (r"^IIEE_mean$",               "≤ B-SOSE's",             (x, b) -> isfinite(b) && x <= b),
    (r"_ratio_to_BSOSE$",          "0.7-1.3",                (x, b) -> between(x, 0.7, 1.3)),
    (r"^shelf_d[TS]_",             "|x| ≤ |B-SOSE's|",       (x, b) -> isfinite(b) && abs(x) <= abs(b)),
    (r"^coast_dS$",                "|x| ≤ 0.1 (or explained)", (x, b) -> within(x, 0.1)),
    (r"^coast_dS_max_cell$",       "≤ 0.3",                  (x, b) -> x <= 0.3),
    (r"^MLD_ratio_(DJF|SON)$",     "0.8-1.2 of obs",         (x, b) -> between(x, 0.8, 1.2)),
]
"""Every SCORE line in `logs`: Dict run => Vector of (row, key, value) in the order printed (last value wins)."""
function read_scores(logs)
    out = Dict{String, Vector{Tuple{String, String, Float64}}}()
    for f in logs, l in eachline(f)
        m = match(r"^SCORE (\S+) (\S+) (\S+) (\S+)$", l); m === nothing && continue
        v = something(tryparse(Float64, m[4]), NaN)
        rows = get!(out, m[1], Tuple{String, String, Float64}[])
        i = findfirst(r -> r[2] == m[3], rows)
        i === nothing ? push!(rows, (m[2], m[3], v)) : (rows[i] = (m[2], m[3], v))
    end
    return out
end
scores = read_scores([joinpath(LOGDIR, "$(t).log") for (t, _, _) in STEPS if isfile(joinpath(LOGDIR, "$(t).log"))])
mine = get(scores, RUN, Tuple{String, String, Float64}[])
open(joinpath(LOGDIR, "scores.tsv"), "w") do io
    for (row, key, v) in mine; println(io, row, '\t', key, '\t', v); end
end
ctrl = Dict(k => v for (_, k, v) in get(scores, CONTROL, Tuple{String, String, Float64}[]))
let f = joinpath(ROOT, "out", "$(CONTROL)_diagnostics", "scores.tsv")
    isfile(f) && for l in eachline(f)
        p = split(l, '\t'); length(p) == 3 && !haskey(ctrl, p[2]) && (ctrl[p[2]] = something(tryparse(Float64, p[3]), NaN))
    end
end
mineD = Dict(k => v for (_, k, v) in mine)
fmt(v) = isfinite(v) ? (abs(v) >= 100 ? @sprintf("%.0f", v) : @sprintf("%.3g", v)) : "--"
println("\nSCORECARD  $RUN (control $CONTROL)")
println("  ", rpad("row", 4), rpad("metric", 34), lpad("run", 9), lpad("control", 9), "   ", rpad("target", 26), "status")
npass = nfailed = 0
for (row, key, v) in sort(mine; by = r -> (parse.(Int, split(r[1], '.')), r[2]))
    endswith(key, "_BSOSE") && continue                              # B-SOSE references show in the target test
    t = findfirst(T -> occursin(T[1], key), TARGETS)
    b = get(mineD, key * "_BSOSE", NaN)
    status, ttxt = if t === nothing
        "info", ""
    elseif !isfinite(v)
        "--", TARGETS[t][2]
    else
        TARGETS[t][3](v, b) ? "PASS" : "FAIL", TARGETS[t][2] * (isfinite(b) ? " (B-SOSE " * fmt(b) * ")" : "")
    end
    status == "PASS" && (global npass += 1); status == "FAIL" && (global nfailed += 1)
    println("  ", rpad(row, 4), rpad(key, 34), lpad(fmt(v), 9), lpad(fmt(get(ctrl, key, NaN)), 9), "   ", rpad(ttxt, 26), status)
end
println("  $npass PASS, $nfailed FAIL", isempty(ctrl) ? "; no control values yet (run its diagnostics once)" : "")
