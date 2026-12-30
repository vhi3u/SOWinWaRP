# ==============================================================================================================
# compare_thermo.jl -- the MITgcm sea-ice port's thermodynamics (src/MITgcmSeaIce/) against MITgcm checkpoint68u
# itself, on run_reference.jl's two thermodynamics-only cases.
#
#     julia tools/mitgcm_reference/compare_thermo.jl
#
# Login node, seconds, the repo's environment (KernelAbstractions, Adapt). Needs output/mitgcm_reference/thermo_winter/ and thermo_summer/ from
# run_reference.jl (built with tools/mitgcm_reference/code/ as of the LY04 + SHORTWAVE_HEATING change).
#
# WHAT IT DOES. For each case it reads the inputs MITgcm read, then steps the same 80 x 42 channel in Julia with
# MITgcm's order inside one step:
#   EXF open-water fluxes from theta^n (exf_open_water)  ->  reg_ridge + growth per cell (thermodynamic_step)
#   ->  ocean top cell: theta^{n+1} = theta^n + dt [ -Qnet/(rho0 Cp dz) - (1 - AREA^{n+1})(theta^n - SST)/30 days ]
# (SHORTWAVE_HEATING with one level: all of Qsw stays in the cell, so Qnet carries everything; forcing_In_AB is
# FALSE; no advection, no salt stepping, S = 34.) Every 6 hours it compares, over ocean cells, the snapshots
# (SIarea SIheff SIhsnow SItices THETA) and the 6-hour means (oceQnet oceQsw oceFWflx oceSflux SIatmQnt SIatmFW
# and the budget terms) with MITgcm's diagnostics.
#
# OUTPUT. The parameters MITgcm logged next to the port's; then per case a daily table of the worst relative
# difference (max |port - MITgcm| / max |MITgcm|) of the main fields, the worst over the whole run of every field,
# and a SCORE line:
#   SCORE mitgcm_thermo <case> worst_rel=<x> field=<name> day=<d> PASS|CHECK|FAIL
# PASS < 1e-9 (round-off), CHECK < 1e-4 (a branch flipped on round-off somewhere, or a small constant differs),
# FAIL otherwise (a missing or wrong term).
#
# ENV  OUT (default output/mitgcm_reference), CASES (default thermo_winter,thermo_summer)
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
const CASES = filter(startswith("thermo"), String.(split(get(ENV, "CASES", "thermo_winter,thermo_summer"), ",")))

# the reference "data" namelist (run_reference.jl): these must match it
const DT, DZ, RHO0, RHO_FRESH, CP, S0 = 1200.0, 10.0, 1035.0, 1000.0, 3994.0, 34.0
const TAU_RELAX = 2592000.0
const T_ICE0 = 273.0                                    # seaice_init_varia.F
const DIAG_EVERY = round(Int, 21600 / DT)

const SNAP_FIELDS = ["SIarea", "SIheff", "SIhsnow", "SItices", "THETA"]
const MEAN_FIELDS = ["oceQnet", "oceQsw", "oceFWflx", "oceSflux", "SIatmQnt", "SIatmFW", "SIsnPrcp",
                     "SIdHbOCN", "SIdHbATC", "SIdHbATO", "SIdHbFLO", "SIdAbATO", "SIdAbATC", "SIdAbOCN",
                     "SIdSbATC", "SIdSbOCN", "SIaQbOCN", "SIaQbATC", "SIaQbATO"]
const DAILY_FIELDS = ["SIheff", "SIarea", "SIhsnow", "SItices", "THETA", "oceQnet", "SIdHbATO", "SIdHbATC"]

function check_parameters(dir, p)
    log = joinpath(dir, "output.txt")
    isfile(log) || return println("  (no output.txt: parameters not checked)")
    println("  parameter              MITgcm log            port")
    for (name, val) in (("SEAICE_mcPheePiston", p.mcPhee_piston), ("SEAICE_frazilFrac", p.frazil_frac),
                        ("SEAICE_dTempFrz_dS", p.dTf_dS), ("SEAICE_tempFrz0", p.Tf0), ("SEAICE_salt0", p.salt0),
                        ("SEAICE_rhoAir", p.ρ_air), ("SEAICE_cpAir", p.c_air), ("SEAICE_lhEvap", p.L_evap),
                        ("SEAICE_lhFusion", p.L_fusion), ("SEAICE_ice_emiss", p.ice_emissivity),
                        ("SEAICE_snow_emiss", p.snow_emissivity), ("SEAICE_dalton", p.dalton),
                        ("SEAICE_iceConduct", p.k_ice), ("SEAICE_snowConduct", p.k_snow), ("HO", p.HO),
                        ("HO_south", p.HO), ("SEAICE_wetAlbTemp", p.wet_albedo_temp),
                        ("SEAICE_dryIceAlb_south", p.dry_ice_albedo), ("SEAICE_wetIceAlb_south", p.wet_ice_albedo),
                        ("SEAICE_drySnowAlb_south", p.dry_snow_albedo),
                        ("SEAICE_wetSnowAlb_south", p.wet_snow_albedo), ("SEAICE_area_reg", p.area_reg),
                        ("SEAICE_hice_reg", p.hice_reg), ("SEAICE_area_floor", p.area_floor),
                        ("SEAICE_EPS", p.eps), ("MIN_LWDOWN", p.min_lwdown), ("MIN_ATEMP", p.min_atemp))
        ref = logged_parameter(log, name)
        flag = ref === nothing ? "  (not in log)" : isapprox(ref, val; rtol = 1e-12) ? "" : "  <-- DIFFERS"
        @printf("  %-22s %-21s %-14.8g%s\n", name, ref === nothing ? "-" : @sprintf("%.10g", ref), val, flag)
    end
end

# PROBE (first output only): every field at three cells, MITgcm beside the port, the reference's initial state, and
# MITgcm's own EXF monitor (%MON exf_*, first block) beside the port's EXF fluxes at step 1 over ocean cells.
function probe(dir, port, refs, exf1, sz)
    nx, ny = sz
    cells = [("ice (40,20)", CartesianIndex(nx ÷ 2, 20)), ("ice edge (40,36)", CartesianIndex(nx ÷ 2, ny - 6)),
             ("north row (40,40)", CartesianIndex(nx ÷ 2, ny - 2))]
    println("\n  PROBE after the first 6 hours (port | MITgcm):")
    @printf("  %-9s", "field"); foreach(c -> @printf(" %31s", c[1]), cells); println()
    for f in vcat(SNAP_FIELDS, MEAN_FIELDS)
        haskey(refs, f) || continue
        @printf("  %-9s", f)
        foreach(c -> @printf(" %15.7g|%-15.7g", port[f][c[2]], refs[f][c[2]]), cells)
        println()
    end
    if 0 in mds_iterations(dir, "state")
        d0 = read_mds(dir, "state", 0)
        print("  MITgcm initial state:")
        foreach(f -> haskey(d0, f) && @printf(" %s %.6g/%.6g/%.6g", f, (d0[f][c[2]] for c in cells)...),
                ["SIarea", "SIheff", "SIhsnow", "SItices", "THETA"])
        println()
    end
    log = joinpath(dir, "output.txt")
    mons = Dict{String, Float64}()
    if isfile(log)
        for l in eachline(log)
            m = match(r"%MON (exf_\w+)\s*=\s*([-+0-9.E]+)", l)
            m === nothing && continue
            haskey(mons, m.captures[1]) && break                    # first block only
            mons[m.captures[1]] = parse(Float64, m.captures[2])
        end
    end
    println("  EXF at the start: MITgcm %MON (max/min/mean) | port step 1 over ocean cells (max/min/mean)")
    for k in ("hflux", "swflux", "lwflux", "hs", "hl", "evap")
        v = get(exf1, k, Float64[])
        r = [get(mons, "exf_$(k)_$s", NaN) for s in ("max", "min", "mean")]
        pv = isempty(v) ? fill(NaN, 3) : [maximum(v), minimum(v), sum(v) / length(v)]
        @printf("    %-7s %11.5g %11.5g %11.5g | %11.5g %11.5g %11.5g\n", k, r..., pv...)
    end
    isempty(mons) && println("    (no %MON exf_ lines in output.txt)")
end

function run_case(name)
    dir = joinpath(OUT, name)
    isdir(dir) || return println("$name: no $dir (run run_reference.jl first)")
    nsteps = round(Int, namelist_value(joinpath(dir, "data"), "nTimeSteps"))
    p = i156_parameters(; Δt = DT, Δz_surface = DZ, ρ₀ = RHO0, ρ_fresh = RHO_FRESH, c_ocean = CP)
    exf = ExfParameters(; ρ_fresh = RHO_FRESH)
    println("\n══ $name: $nsteps steps of $(DT) s ══")
    check_parameters(dir, p)

    inp(n) = read_input(dir, n)
    mask = Float64.(inp("bathy.bin") .< 0)
    Ta, qa = inp("tair.bin"), inp("qa.bin")
    sw, lw = inp("swdown.bin"), inp("lwdown.bin")
    uw, vw, pr = inp("uwind.bin"), inp("vwind.bin"), inp("precip.bin")
    sst = inp("sst.bin")
    AREA, HEFF, HSNOW = inp("area0.bin"), inp("heff0.bin"), inp("hsnow0.bin")
    N = length(p.pdf)
    TICES = fill(ntuple(_ -> T_ICE0, N), size(AREA))
    θ = copy(sst)                                       # tRef = the SST (run_reference.jl)
    ocean = findall(>(0), mask)

    means = Dict(f => zeros(size(AREA)) for f in MEAN_FIELDS)
    worst = Dict{String, Tuple{Float64, Float64}}()     # field => (rel, day)
    daily = Dict{Int, Dict{String, Float64}}()
    nfound = 0
    exf1 = Dict{String, Vector{Float64}}()              # the port's EXF fluxes at step 1, for the probe

    for n in 1:nsteps
        θnew = copy(θ)
        for I in ocean
            ow = exf_open_water(θ[I], Ta[I], qa[I], uw[I], vw[I], sw[I], lw[I], exf)
            if n == 1
                for (k, v) in (("hflux", ow.Qnet), ("swflux", ow.Qsw), ("lwflux", ow.lwflux), ("hs", ow.hs),
                               ("hl", ow.hl), ("evap", ow.evap))
                    push!(get!(exf1, k, Float64[]), v)
                end
            end
            atm = (Ta = Ta[I], qa = qa[I], u = uw[I], v = vw[I], swdown = sw[I], lwdown = lw[I], precip = pr[I],
                   runoff = 0.0)
            r = thermodynamic_step(HEFF[I], AREA[I], HSNOW[I], TICES[I], θ[I], S0, 0.0, 0.0, atm, ow, 1.0, p)
            HEFF[I], AREA[I], HSNOW[I], TICES[I] = r.HEFF, r.AREA, r.HSNOW, r.TICES
            relax = -(1 - r.AREA) * (θ[I] - sst[I]) / TAU_RELAX
            θnew[I] = θ[I] + DT * (-r.Qnet / (RHO0 * CP * DZ) + relax)
            means["oceQnet"][I] += -r.Qnet;  means["oceQsw"][I] += -r.Qsw
            means["oceFWflx"][I] += -r.EmPmR; means["oceSflux"][I] += -r.saltFlux
            for f in MEAN_FIELDS[5:end]
                means[f][I] += getfield(r, Symbol(f))
            end
        end
        θ = θnew
        n % DIAG_EVERY == 0 || continue

        day = n * DT / 86400
        port = Dict{String, Matrix{Float64}}(
            "SIarea" => AREA, "SIheff" => HEFF, "SIhsnow" => HSNOW, "THETA" => θ,
            "SItices" => [sum(t) / N for t in TICES])
        for f in MEAN_FIELDS
            port[f] = means[f] ./ DIAG_EVERY
        end
        refs = Dict{String, Matrix{Float64}}()
        for (prefix, fl) in (("state", SNAP_FIELDS), ("fluxes", MEAN_FIELDS), ("budget", MEAN_FIELDS))
            isfile(joinpath(dir, string(prefix, ".", lpad(n, 10, '0'), ".data"))) || continue
            d = read_mds(dir, prefix, n)
            for f in fl
                haskey(d, f) && (refs[f] = d[f])
            end
        end
        isempty(refs) || (nfound += 1)
        row = Dict{String, Float64}()
        for (f, R) in refs
            cells = f == "SItices" ? [I for I in ocean if R[I] > 0 && AREA[I] > 0] : ocean
            isempty(cells) && continue
            scale = maximum(abs, R[cells])
            err = maximum(abs(port[f][I] - R[I]) for I in cells)
            rel = scale > 0 ? err / scale : err
            row[f] = rel
            (!haskey(worst, f) || rel > worst[f][1]) && (worst[f] = (rel, day))
        end
        daily[round(Int, day * 4)] = row
        n == DIAG_EVERY && probe(dir, port, refs, exf1, size(AREA))
        foreach(f -> fill!(means[f], 0), MEAN_FIELDS)
    end

    nfound == 0 && return println("  no MITgcm diagnostics found in $dir")
    println("\n  worst relative difference, once a day (|port - MITgcm|max / |MITgcm|max over ocean cells):")
    @printf("  %5s", "day"); foreach(f -> @printf(" %9s", f), DAILY_FIELDS); println()
    for q in sort(collect(keys(daily)))
        q % 4 == 0 || continue
        @printf("  %5d", q ÷ 4)
        foreach(f -> haskey(daily[q], f) ? @printf(" %9.1e", daily[q][f]) : @printf(" %9s", "-"), DAILY_FIELDS)
        println()
    end
    println("\n  worst over the run, by field:")
    for f in vcat(SNAP_FIELDS, MEAN_FIELDS)
        haskey(worst, f) || (println("    ", rpad(f, 9), " not in MITgcm's output"); continue)
        @printf("    %-9s %9.2e  (day %.2f)\n", f, worst[f]...)
    end
    wf = argmax(f -> worst[f][1], collect(keys(worst)))
    w, wd = worst[wf]
    verdict = w < 1e-9 ? "PASS" : w < 1e-4 ? "CHECK" : "FAIL"
    @printf("SCORE mitgcm_thermo %s worst_rel=%.2e field=%s day=%.2f %s\n", name, w, wf, wd, verdict)
end

foreach(run_case, CASES)
