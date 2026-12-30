# ==============================================================================================================
# compare_adv.jl -- the MITgcm sea-ice port's advection (src/MITgcmSeaIce/advection.jl) against MITgcm checkpoint68u
# itself, on run_reference.jl's `adv` case (stage 2).
#
#     julia tools/mitgcm_reference/compare_adv.jl
#
# Login node, seconds, the repo's environment (KernelAbstractions, Adapt). Needs output/mitgcm_reference/adv/ from run_reference.jl.
#
# WHAT IT DOES. Reads the inputs MITgcm read (bathymetry, initial ice, the fixed ice velocity uIceFile/vIceFile) and
# steps the same 80 x 42 channel in Julia with MITgcm's order inside one step when thermodynamics and dynamics are
# both off: the velocity masked with SIMaskU/V once (seaice_init_varia.F), then every step
#   advect_ice! (HEFF, AREA, HSNOW: scheme 30, X pass then Y pass)  ->  reg_ridge per cell
# and compares every 6 hours, over ocean cells, the snapshots SIheff SIarea SIhsnow, and SIuice SIvice (the masked
# velocity: a check of the face masks).
#
# OUTPUT. A daily table of the worst relative difference (max |port - MITgcm| / max |MITgcm| over ocean cells), the
# worst over the run per field with where it is, and
#   SCORE mitgcm_adv adv worst_rel=<x> field=<name> day=<d> PASS|CHECK|FAIL
# PASS < 1e-9 (round-off), CHECK < 1e-4, FAIL otherwise. On anything but PASS it also prints the 5 x 5 cells around
# the first output's worst point, port beside MITgcm.
#
# ENV  OUT (default output/mitgcm_reference)
# ==============================================================================================================

const HERE = @__DIR__
const REPO = normpath(joinpath(HERE, "..", ".."))
# the module needs KernelAbstractions and Adapt from the repo's environment (stage 4c)
import Pkg
Base.active_project() == joinpath(REPO, "Project.toml") || Pkg.activate(REPO; io = devnull)
include(joinpath(REPO, "src", "MITgcmSeaIce", "MITgcmSeaIce.jl"))
using .MITgcmSeaIce
include(joinpath(HERE, "mds.jl"))

using Printf

const OUT = abspath(get(ENV, "OUT", joinpath(REPO, "output", "mitgcm_reference")))
const CASE = "adv"

# the reference "data" namelist (run_reference.jl): these must match it
const DT, DZ, RHO0, RHO_FRESH, CP = 1200.0, 10.0, 1035.0, 1000.0, 3994.0
const DX = DY = 5.0e3
const T_ICE0 = 273.0                                    # seaice_init_varia.F
const DIAG_EVERY = round(Int, 21600 / DT)
const FIELDS = ["SIheff", "SIarea", "SIhsnow", "SIuice", "SIvice"]

function neighbourhood(f, port, ref, I)
    nx, ny = size(ref)
    println("\n  $f around $(Tuple(I)) at the first output (port | MITgcm), rows north to south:")
    for j in min(ny, I[2] + 2):-1:max(1, I[2] - 2)
        @printf("  j=%2d", j)
        foreach(i -> @printf(" %11.6g|%-11.6g", port[i, j], ref[i, j]), max(1, I[1] - 2):min(nx, I[1] + 2))
        println()
    end
end

function run_case()
    dir = joinpath(OUT, CASE)
    isdir(dir) || return println("$CASE: no $dir (run run_reference.jl first)")
    nsteps = round(Int, namelist_value(joinpath(dir, "data"), "nTimeSteps"))
    println("\n══ $CASE: $nsteps steps of $(DT) s, advection and reg_ridge only ══")
    p = i156_parameters(; Δt = DT, Δz_surface = DZ, ρ₀ = RHO0, ρ_fresh = RHO_FRESH, c_ocean = CP)

    inp(n) = read_input(dir, n)
    mask = Float64.(inp("bathy.bin") .< 0)
    g = AdvectionGrid(mask, DX, DY)
    u, v = inp("uice0.bin") .* g.maskW, inp("vice0.bin") .* g.maskS
    AREA, HEFF, HSNOW = inp("area0.bin"), inp("heff0.bin"), inp("hsnow0.bin")
    N = length(p.pdf)
    TICES = fill(ntuple(_ -> T_ICE0, N), size(AREA))
    ocean = findall(>(0), mask)
    @printf("  velocity: max |u| %.4f, max |v| %.4f m/s, largest CFL %.4f\n", maximum(abs, u), maximum(abs, v),
            max(maximum(abs, u) * DT / DX, maximum(abs, v) * DT / DY))

    worst = Dict{String, Tuple{Float64, Float64, CartesianIndex{2}}}()   # field => (rel, day, where)
    daily = Dict{Int, Dict{String, Float64}}()
    nclip = 0                                           # cells reg_ridge set back from negative thickness
    first_out = nothing
    for n in 1:nsteps
        advect_ice!(HEFF, AREA, HSNOW, u, v, g, DT)
        for I in eachindex(HEFF)
            HEFF[I] < 0 && (nclip += 1)
            r = reg_ridge(HEFF[I], AREA[I], HSNOW[I], TICES[I], p)
            HEFF[I], AREA[I], HSNOW[I], TICES[I] = r.HEFF, r.AREA, r.HSNOW, r.TICES
        end
        n % DIAG_EVERY == 0 || continue
        isfile(joinpath(dir, string("state.", lpad(n, 10, '0'), ".data"))) || continue
        day = n * DT / 86400
        refs = read_mds(dir, "state", n)
        port = Dict("SIheff" => HEFF, "SIarea" => AREA, "SIhsnow" => HSNOW, "SIuice" => u, "SIvice" => v)
        row = Dict{String, Float64}()
        for f in FIELDS
            haskey(refs, f) || continue
            R = refs[f]
            scale = maximum(abs, R[ocean])
            errs = [abs(port[f][I] - R[I]) for I in ocean]
            k = argmax(errs)
            rel = scale > 0 ? errs[k] / scale : errs[k]
            row[f] = rel
            (!haskey(worst, f) || rel > worst[f][1]) && (worst[f] = (rel, day, ocean[k]))
        end
        first_out === nothing && (first_out = (Dict(f => copy(port[f]) for f in FIELDS), refs, row))
        daily[round(Int, day * 4)] = row
    end
    isempty(daily) && return println("  no MITgcm state.* snapshots found in $dir")

    println("  port: reg_ridge reset $nclip negative thicknesses over the run (scheme 30 has no limiter)")
    println("\n  worst relative difference, once a day (|port - MITgcm|max / |MITgcm|max over ocean cells):")
    @printf("  %5s", "day"); foreach(f -> @printf(" %9s", f), FIELDS); println()
    for q in sort(collect(keys(daily)))
        q % 4 == 0 || continue
        @printf("  %5d", q ÷ 4)
        foreach(f -> haskey(daily[q], f) ? @printf(" %9.1e", daily[q][f]) : @printf(" %9s", "-"), FIELDS)
        println()
    end
    println("\n  worst over the run, by field:")
    for f in FIELDS
        haskey(worst, f) || (println("    ", rpad(f, 9), " not in MITgcm's output"); continue)
        rel, d, I = worst[f]
        @printf("    %-9s %9.2e  (day %.2f, cell %s)\n", f, rel, d, Tuple(I))
    end
    wf = argmax(f -> worst[f][1], collect(keys(worst)))
    w, wd, _ = worst[wf]
    verdict = w < 1e-9 ? "PASS" : w < 1e-4 ? "CHECK" : "FAIL"
    if verdict != "PASS"
        port1, refs1, row1 = first_out
        f1 = argmax(f -> row1[f], collect(keys(row1)))
        errs = [abs(port1[f1][I] - refs1[f1][I]) for I in ocean]
        neighbourhood(f1, port1[f1], refs1[f1], ocean[argmax(errs)])
    end
    @printf("SCORE mitgcm_adv %s worst_rel=%.2e field=%s day=%.2f %s\n", CASE, w, wf, wd, verdict)
end

run_case()
