# run_diagnostics.jl -- the crucial diagnostics of a run against its control, in one command (roadmap gates 0-4,
# vault: Model Validation Roadmap.md).
#
#     julia --project=. tools/run_diagnostics.jl <RUN>                    # against B-SOSE and observations only
#     julia --project=. tools/run_diagnostics.jl <RUN> <CONTROL>          # and against another run
#
# THE MINIMAL SET (2026-12-28), one tool per question; a fix counts when it moves (1) at the coast and (2) or (3) the
# same way, without breaking (5) or (6):
#   1 surface right?         compare_bsose             surface T, S, u, v maps, run - B-SOSE, monthly
#   2 sea ice right?         compare_nsidc             extent and IIEE against NSIDC
#   3 coastal overgrowth?    ice_meridional_transport  ice export across 65S and 60S
#   4 column right?          compare_spira_mld         mixed-layer depth against Spira's profiles (B-SOSE alongside)
#   5 interior drifting?     zonal_bias                T, S at depth by band, run - B-SOSE
#   6 circulation right?     transport_timeseries, front_position   transports, slope current, ACC fronts
#   7 coast against obs      compare_meop              the shelf against the seals (B-SOSE's shelf is too fresh)
# Deep dives (ice_growth_budget, salt_budget, under_ice_heat, compare_eke, eddy_noise) are run by hand.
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

length(ARGS) in (1, 2) || error("usage: julia --project=. tools/run_diagnostics.jl <RUN> [<CONTROL>]")
const RUN     = ARGS[1]
const CONTROL = length(ARGS) == 2 ? ARGS[2] : ""
const RUNS    = isempty(CONTROL) ? [RUN] : [CONTROL, RUN]    # for the tools that take several runs
const ROOT = normpath(joinpath(@__DIR__, ".."))

#  tool                        arguments       environment                 roadmap rows
const STEPS = [
    ("compare_bsose",            [RUN],  Pair{String,String}[]),                                      # 1
    ("compare_nsidc",            [RUN],  isempty(CONTROL) ? Pair{String,String}[] : ["REF" => CONTROL]), # 2
    ("ice_meridional_transport", RUNS,   Pair{String,String}[]),                                      # 3
    ("compare_spira_mld",        [RUN],  Pair{String,String}[]),                                      # 4
    ("zonal_bias",               [RUN],  Pair{String,String}[]),                                      # 5
    ("transport_timeseries",     RUNS,   Pair{String,String}[]),                                      # 6
    ("front_position",           [RUN],  Pair{String,String}[]),                                      # 6
    ("compare_meop",             RUNS,   Pair{String,String}[]),                                      # 7
]

for (t, _, _) in STEPS
    isfile(joinpath(ROOT, "tools", "$t.jl")) || error("tools/$t.jl not found")
end
for r in RUNS
    isfile(run_file(r, "surface"; dir = ROOT)) || error("no $(run_file(r, "surface"; dir = ROOT)): is $r finished, and its name right?")
end

const LOGDIR = joinpath(ROOT, "out", "$(RUN)_diagnostics")   # not out/diag_RUN: that is the diagnostics job's own log
mkpath(LOGDIR)
const FIGDIR = joinpath(ROOT, "plots", RUN)                  # every tool's figures, through its OUTDIR
mkpath(FIGDIR)
println("diagnostics: $RUN against ", isempty(CONTROL) ? "B-SOSE and observations" : CONTROL, "; full output in out/$(RUN)_diagnostics/, figures in plots/$(RUN)/")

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
println("\nSCORECARD  $RUN", isempty(CONTROL) ? "" : " (control $CONTROL)")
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
println("  $npass PASS, $nfailed FAIL", isempty(CONTROL) || !isempty(ctrl) ? "" : "; no control values yet (run its diagnostics once)")
