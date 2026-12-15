# ==============================================================================================
# compare_qfb_arms.jl -- the _qfb control and its B-SOSE-namelist arms, through the usual tools, into ONE report.
#
#     julia --project=. tools/compare_qfb_arms.jl
#
# Run it on the login node from the directory holding the runs' NetCDF files (as the other tools). Arms (2026-11-29):
#   _qfb        control: CATKE + Laplacian 10 m²/s horizontal + νz, κz = 1e-3, 1e-5
#   _qfb_nuz5   νz 1e-5 (B-SOSE viscAz)                         -> Ekman depth, surface speed, MLD
#   _qfb_bih    biharmonic 1e8 m⁴/s horizontal (B-SOSE viscA4)  -> ACC fronts, zonal bias, EKE
#   _qfb_npin   north-face (45S) net transport pinned to B-SOSE's (2026-11-30) -> north in, total E, front drift
#
# For each run: compare_bsose (surface and 120E section), front_position, zonal_bias, ekman_profile (63S, 60S, by
# sector), compare_spira_mld; then compare_eke and transport_timeseries on all of them together. Each tool's stdout and
# stderr go to plots/qfb_arms/<tool>_<run>.log, its figures to plots/qfb_arms/; a tool that fails is reported and the
# rest still run. Everything is gathered into plots/qfb_arms/qfb_arms_report.txt, the one file to send back.
# Settings are here, not in ENV.
# ==============================================================================================

@isdefined(run_file) || include(joinpath(@__DIR__, "..", "src", "run_registry.jl"))   # run_file: output/<run>/
using Dates, Printf

const BSOSE_DIR = "/storage/scratch1/1/vnguyen480/SOWinWaRP/data"
const RUNS = ["bsose_ggl_hj_pr207_bsoseflux_iceload_qfb",
              "bsose_ggl_hj_pr207_bsoseflux_iceload_qfb_nuz5",
              "bsose_ggl_hj_pr207_bsoseflux_iceload_qfb_bih",
              "bsose_ggl_hj_pr207_bsoseflux_iceload_qfb_npin"]
const OUTDIR = joinpath("plots", "qfb_arms")
const REPORT = joinpath(OUTDIR, "qfb_arms_report.txt")
const TOOLS  = @__DIR__

mkpath(OUTDIR)
for r in RUNS, kind in ("surface", "midlon", "free_surface", "eke")
    isfile(run_file(r, kind)) || error("no $(run_file(r, kind)) ($(pwd())); run this from the repo root")
end

const BASE_ENV = Dict("BSOSE_DIR" => BSOSE_DIR, "OUTDIR" => OUTDIR, "HDF5_USE_FILE_LOCKING" => "FALSE")

# (label, tool, arguments, extra ENV)
jobs = Tuple{String, String, Vector{String}, Dict{String, String}}[]
for r in RUNS
    push!(jobs, ("compare_bsose_$r",     "compare_bsose.jl",     [r], Dict{String, String}()))
    push!(jobs, ("front_position_$r",    "front_position.jl",    [r], Dict{String, String}()))
    push!(jobs, ("zonal_bias_$r",        "zonal_bias.jl",        [r], Dict{String, String}()))
    push!(jobs, ("ekman_profile_$r",     "ekman_profile.jl",     [r], Dict("EKMAN_SECTORS" => "90,105,120,135,150")))
    push!(jobs, ("compare_spira_mld_$r", "compare_spira_mld.jl", [r], Dict{String, String}()))
end
push!(jobs, ("compare_eke",          "compare_eke.jl",          RUNS, Dict{String, String}()))
push!(jobs, ("transport_timeseries", "transport_timeseries.jl", RUNS, Dict{String, String}()))

julia = Base.julia_cmd()
project = dirname(TOOLS)
status = Tuple{String, Bool, Float64}[]
for (label, tool, args, extra) in jobs
    log = joinpath(OUTDIR, "$label.log")
    @info "$(now()): $label -> $log"
    t₀ = time()
    cmd = addenv(`$julia --project=$project $(joinpath(TOOLS, tool)) $args`, merge(BASE_ENV, extra))
    ok = try
        open(log, "w") do io
            run(pipeline(ignorestatus(cmd); stdout = io, stderr = io)).exitcode == 0
        end
    catch err
        open(io -> println(io, "\nRUNNER: ", sprint(showerror, err)), log, "a"); false
    end
    push!(status, (label, ok, (time() - t₀) / 60))
    @info @sprintf("%s %s (%.1f min)", label, ok ? "done" : "FAILED", status[end][3])
end

open(REPORT, "w") do io
    println(io, "compare_qfb_arms.jl, $(now())\nruns: ", join(RUNS, ", "), "\n")
    for (label, ok, minutes) in status
        @printf(io, "  %-70s %s  %5.1f min\n", label, ok ? "ok    " : "FAILED", minutes)
    end
    for (label, ok, _) in status
        println(io, "\n", "="^110, "\n", label, ok ? "" : "   (FAILED)", "\n", "="^110)
        lines = readlines(joinpath(OUTDIR, "$label.log"))
        # drop progress chatter, keep everything else
        filter!(l -> !occursin(r"^\[ Info: (Loading|Reading|Regridding|month \d|window \d)"i, l), lines)
        ok || (lines = lines[max(1, end - 60):end])       # a failure: its tail is what matters
        foreach(l -> println(io, l), lines)
    end
end
@info "REPORT: $REPORT ($(count(s -> s[2], status)) of $(length(status)) tools ok)"
