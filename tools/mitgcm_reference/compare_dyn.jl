# ==============================================================================================================
# compare_dyn.jl -- the MITgcm sea-ice port's dynamics (src/MITgcmSeaIce/dynamics.jl) against MITgcm checkpoint68u
# itself, on run_reference.jl's `dyn` (dynamics only) and `full` (dynamics and thermodynamics) cases (stage 3), and
# `sph` (`full` on a spherical polar grid, stage 4a) and `obc` (`sph` with open boundaries west, east and north,
# stage 4b).
#
#     julia tools/mitgcm_reference/compare_dyn.jl
#
# Login node, a minute or two, no packages. Needs output/mitgcm_reference/dyn/ and full/ with the every-step ocn.*
# snapshots (run_reference.jl as of 2026-12-29, stage 3), and sph/ (2026-12-30).
#
# WHAT IT DOES. Reads the inputs MITgcm read and steps the same channel in Julia in seaice_model.F's order:
#   dynamics_step! (wind, tilt from MITgcm's own ETAN, drag on MITgcm's own UVEL/VVEL; LSR on MITgcm's tile layout:
#     tiles of 40 x 21 cells -- offline_exf_seaice's SIZE.h, 2 x 2 tiles -- with SEAICE_OLx = OLx - 2 = 1)
#   -> advect_ice! -> reg_ridge (dyn) or reg_ridge + growth and the ocean top cell (full, as compare_thermo.jl)
# On `sph` the port takes MITgcm's own grid arrays from the run folder (DXC.data, RAZ.data, ...: WRITE_GRID),
# f = 2 Omega sin(YC) (rotationPeriod 86164 s) and the metric terms from tan(latitude) / rSphere (6370 km), the
# latitudes rebuilt from YG as ini_spherical_polar_grid.F does. On `obc` the port also takes the open boundaries
# (OpenBoundaries: west column 1, east column 80, north row 42) and the boundary values MITgcm read (the OB*.bin
# files): the boundary ice velocity before each solve, the boundary ice after the thermodynamics, and the boundary
# THETA (OB*t.bin) after the ocean update, as pkg/obcs does.
# and compares, every 6 hours over ocean cells, the snapshots SIuice SIvice SIheff SIarea SIhsnow (+ THETA, SItices
# in full) after step n with snapshot n, and SIpress SIzeta SIeta SIdelta from step n + 1 with snapshot n (see
# run_reference.jl, SNAPSHOT TIMING); and the LSR solves themselves -- iteration count and last change of each of
# the 4 solves (2 Picard passes x u, v) -- on every step MITgcm logged (every SEAICE_monFreq; deltaT since
# 2026-12-29).
#
# OUTPUT per case: the first step's 4 solves side by side, how many steps' solves differ (and the first one), a
# daily table of the worst relative difference, the worst per field, and
#   SCORE mitgcm_dyn <case> worst_rel=<x> field=<name> day=<d> solves_differ=<n> PASS|CHECK|FAIL
# PASS: fields < 1e-9 and every solve took MITgcm's number of iterations; CHECK < 1e-4 (a solve stopped a sweep
# earlier or later somewhere, or round-off grew); FAIL otherwise. On anything but PASS it prints the 5 x 5 cells
# around the first output's worst point.
#
# ENV  OUT (default output/mitgcm_reference), CASES (default dyn,full,sph,obc)
# ==============================================================================================================

const HERE = @__DIR__
const REPO = normpath(joinpath(HERE, "..", ".."))
include(joinpath(REPO, "src", "MITgcmSeaIce", "MITgcmSeaIce.jl"))
using .MITgcmSeaIce
include(joinpath(HERE, "mds.jl"))

using Printf

const OUT = abspath(get(ENV, "OUT", joinpath(REPO, "output", "mitgcm_reference")))
const CASES = filter(in(("dyn", "full", "sph", "obc")), String.(split(get(ENV, "CASES", "dyn,full,sph,obc"), ",")))

# the reference set-up (run_reference.jl and offline_exf_seaice's SIZE.h): these must match it
const DT, DZ, RHO0, RHO_FRESH, CP, S0 = 1200.0, 10.0, 1035.0, 1000.0, 3994.0, 34.0
const DX = DY = 5.0e3
const F0 = -1.3e-4
const ROTATION_PERIOD, R_SPHERE = 86164.0, 6370.0e3          # the sph case (run_reference.jl, MITgcm defaults)
const OBC = OpenBoundaries(west = 1, east = REF_NX, north = REF_NY)  # the obc case (run_reference.jl OBC_SIDES)

"""The obc case's boundary values as MITgcm read them: BoundaryIce, and the boundary THETA per side."""
function read_boundaries(dir)
    line(n, len) = (raw = Vector{Float64}(undef, len); read!(joinpath(dir, n), raw); ntoh.(raw))
    side(S, len) = (h = line("OB$(S)h.bin", len), a = line("OB$(S)a.bin", len), sn = line("OB$(S)sn.bin", len),
                    u = line("OB$(S)uice.bin", len), v = line("OB$(S)vice.bin", len))
    bice = BoundaryIce(west = side("W", REF_NY), east = side("E", REF_NY), north = side("N", REF_NX))
    θb = (west = line("OBWt.bin", REF_NY), east = line("OBEt.bin", REF_NY), north = line("OBNt.bin", REF_NX))
    return bice, θb
end

# obcs_apply_ts.F on the top level, in its order (north, south, east, west), wet cells only
function apply_boundary_theta!(θ, θb, mask)
    for i in axes(θ, 1); mask[i, OBC.north] > 0 && (θ[i, OBC.north] = θb.north[i]); end
    for j in axes(θ, 2); mask[OBC.east, j] > 0 && (θ[OBC.east, j] = θb.east[j]); end
    for j in axes(θ, 2); mask[OBC.west, j] > 0 && (θ[OBC.west, j] = θb.west[j]); end
    return θ
end
const TILE, HALO = (40, 21), (1, 1)
const TAU_RELAX = 2592000.0
const T_ICE0 = 273.0
const DIAG_EVERY = round(Int, 21600 / DT)
# the state at the end of step n is in snapshot n; what the dynamics computes inside step n + 1 is ALSO in
# snapshot n (MITgcm switches a snapshot on at the start of the step that begins at its time)
const STATE_FIELDS = ["SIuice", "SIvice", "SIheff", "SIarea", "SIhsnow"]
const DYN_FIELDS = ["SIpress", "SIzeta", "SIeta", "SIdelta"]
const DAILY_FIELDS = ["SIuice", "SIvice", "SIheff", "SIarea", "SIpress", "SIzeta", "SIdelta"]

"""MITgcm's LSR log lines, in order: (ipass, :u/:v, iters, change)."""
function logged_solves(log)
    out = Tuple{Int, Symbol, Int, Float64}[]
    isfile(log) || return out
    for l in eachline(log)
        m = match(r"SEAICE_LSR \(ipass=\s*(\d+)\) iters,d([UV]),Resid=\s*(\d+)\s+(\S+)", l)
        m === nothing && continue
        push!(out, (parse(Int, m.captures[1]), m.captures[2] == "U" ? :u : :v, parse(Int, m.captures[3]),
                    parse(Float64, replace(m.captures[4], r"(?<=\d)([-+]\d)" => s"E\1"))))
    end
    return out
end

function neighbourhood(f, port, ref, I)
    nx, ny = size(ref)
    println("\n  $f around $(Tuple(I)) at the first output (port | MITgcm), rows north to south:")
    for j in min(ny, I[2] + 2):-1:max(1, I[2] - 2)
        @printf("  j=%2d", j)
        foreach(i -> @printf(" %11.5g|%-11.5g", port[i, j], ref[i, j]), max(1, I[1] - 2):min(nx, I[1] + 2))
        println()
    end
end

# the case's grid: the Cartesian f-plane, or (sph) MITgcm's own spherical polar arrays from the run folder
function case_grids(dir, name, mask)
    if !(name in ("sph", "obc"))
        adv = AdvectionGrid(mask, DX, DY)
        return adv, DynamicsGrid(adv, F0; tile = TILE, halo = HALO)
    end
    G(n) = read_grid(dir, n)
    adv = AdvectionGrid(mask, (dxC = G("DXC"), dyC = G("DYC"), dxG = G("DXG"), dyG = G("DYG"), rA = G("RAC"));
                        ob = name == "obc" ? OBC : OpenBoundaries())
    deg2rad = 2 * π / 360
    omega = 2 * π / ROTATION_PERIOD
    YC, YG = G("YC"), G("YG")
    nx, ny = size(YG)
    # ini_spherical_polar_grid.F: tanPhiAtU at the latitude halfway between a row's south and north edges,
    # tanPhiAtV at the south edge (the top row's north edge is not in YG: take its centre)
    latU = [j < ny ? 0.5 * (YG[i, j] + YG[i, j+1]) : YC[i, j] for i in 1:nx, j in 1:ny]
    latV = [0.5 * (YG[i, j] + YG[mod1(i + 1, nx), j]) for i in 1:nx, j in 1:ny]
    metrics = (dxF = G("DXF"), dyF = G("DYF"), dxV = G("DXV"), dyU = G("DYU"), rAz = G("RAZ"), rAw = G("RAW"),
               rAs = G("RAS"))
    g = DynamicsGrid(adv, metrics, 2 * omega .* sin.(YC .* deg2rad); tanPhiAtU = tan.(latU .* deg2rad),
                     tanPhiAtV = tan.(latV .* deg2rad), rSphere = R_SPHERE, tile = TILE, halo = HALO)
    @printf("  spherical grid from MITgcm's files: lat %.2f to %.2f, dx %.1f-%.1f km, dy %.1f-%.1f km, f %.3e to %.3e\n",
            minimum(YG), maximum(YC), extrema(G("DXF")) ./ 1e3..., extrema(G("DYF")) ./ 1e3..., extrema(g.fCori)...)
    return adv, g
end

function run_case(name)
    dir = joinpath(OUT, name)
    isdir(dir) || return println("\n$name: no $dir (run run_reference.jl first)")
    isempty(mds_iterations(dir, "ocn")) && return println("\n$name: no ocn.* snapshots (rerun run_reference.jl)")
    nsteps = round(Int, namelist_value(joinpath(dir, "data"), "nTimeSteps"))
    thermo = name in ("full", "sph", "obc")
    bice, θb = name == "obc" ? read_boundaries(dir) : (nothing, nothing)
    println("\n══ $name: $nsteps steps of $(DT) s, LSR tiles $(TILE) halo $(HALO)$(thermo ? ", with thermodynamics" : "") ══")

    p = i156_parameters(; Δt = DT, Δz_surface = DZ, ρ₀ = RHO0, ρ_fresh = RHO_FRESH, c_ocean = CP)
    pd = i156_dynamics(; Δt = DT, ρ₀ = RHO0)
    exf = ExfParameters(; ρ_fresh = RHO_FRESH)
    inp(n) = read_input(dir, n)
    mask = Float64.(inp("bathy.bin") .< 0)
    adv, g = case_grids(dir, name, mask)
    w = DynamicsWorkspace(size(mask)...)
    Ta, qa = inp("tair.bin"), inp("qa.bin")
    sw, lw = inp("swdown.bin"), inp("lwdown.bin")
    uw, vw, pr = inp("uwind.bin"), inp("vwind.bin"), inp("precip.bin")
    sst = inp("sst.bin")
    AREA, HEFF, HSNOW = inp("area0.bin"), inp("heff0.bin"), inp("hsnow0.bin")
    N = length(p.pdf)
    TICES = fill(ntuple(_ -> T_ICE0, N), size(AREA))
    uIce, vIce = zeros(size(AREA)), zeros(size(AREA))
    θ = copy(sst)
    ocean = findall(>(0), mask)
    nx = size(mask, 1)

    ref_solves = logged_solves(joinpath(dir, "output.txt"))
    nref = length(ref_solves)
    monf = something(namelist_value(joinpath(dir, "data.seaice"), "SEAICE_monFreq"),
                     namelist_value(joinpath(dir, "data"), "monitorFreq"))
    logged(n) = isapprox(rem((n - 1) * DT, monf), 0; atol = 1e-6)      # printResidual: start time a multiple
    nlogged = count(logged, 1:nsteps)
    println("  MITgcm logged the LSR every $(monf) s: $(nlogged) steps, $(nref) solves")
    nref == 4 * nlogged || println("  note: expected $(4nlogged) solve lines")
    nsolve_diff = 0; first_diff = nothing; worst_dS = 0.0; k = 0; ncompared = 0
    step_rows = Tuple{Int, Vector{NTuple{4, Float64}}, Vector{Tuple{Int, Symbol, Int, Float64}}}[]

    worst = Dict{String, Tuple{Float64, Float64}}()
    daily = Dict{Int, Dict{String, Float64}}()
    first_out = nothing; dyn_first = nothing
    for n in 1:nsteps
        o = read_mds(dir, "ocn", n - 1)
        passes = dynamics_step!(uIce, vIce, w, HEFF, AREA, HSNOW, uw, vw, o["ETAN"], o["UVEL"], o["VVEL"], g, pd;
                                boundary = bice)
        # the 4 solves against the log, on the steps MITgcm logged
        if logged(n) && k + 4 <= nref
            mine = ref_solves[k+1:k+4]
            length(step_rows) < 6 && push!(step_rows, (n, passes, mine))
            for (ip, (iu, dU, iv, dV)) in enumerate(passes), (comp, it, d) in ((:u, iu, dU), (:v, iv, dV))
                k += 1; ncompared += 1
                rp, rc, rit, rd = ref_solves[k]
                (rp == ip && rc == comp) || error("log out of step at solve $k (step $n): $(ref_solves[k])")
                worst_dS = max(worst_dS, abs(d - rd) / max(abs(rd), 1e-30))
                if rit != Int(it)
                    nsolve_diff += 1
                    first_diff === nothing && (first_diff = (n, ip, comp, Int(it), rit))
                end
            end
        end
        # what the dynamics computed inside this step is in snapshot n - 1
        if (n - 1) % DIAG_EVERY == 0 && isfile(joinpath(dir, string("dyn.", lpad(n - 1, 10, '0'), ".data")))
            refs = merge(read_mds(dir, "state", n - 1), read_mds(dir, "dyn", n - 1))
            portd = Dict("SIpress" => w.press, "SIzeta" => w.zeta, "SIeta" => w.eta, "SIdelta" => w.deltaC)
            day = (n - 1) * DT / 86400
            row = get!(daily, round(Int, day * 4), Dict{String, Float64}())
            for f in DYN_FIELDS
                haskey(refs, f) || continue
                R = refs[f]
                scale = maximum(abs, R[ocean])
                err = maximum(abs(portd[f][I] - R[I]) for I in ocean)
                rel = scale > 0 ? err / scale : err
                row[f] = rel
                (!haskey(worst, f) || rel > worst[f][1]) && (worst[f] = (rel, day))
            end
            if dyn_first === nothing
                dyn_first = (Dict(f => copy(portd[f]) for f in DYN_FIELDS), refs, row)
            end
        end
        advect_ice!(HEFF, AREA, HSNOW, uIce, vIce, adv, DT)
        if thermo
            θnew = copy(θ)
            for I in ocean
                i, j = Tuple(I)
                ui = 0.5 * (uIce[i, j] + uIce[mod1(i + 1, nx), j])
                vi = 0.5 * (vIce[i, j] + vIce[i, mod1(j + 1, size(mask, 2))])
                ow = exf_open_water(θ[I], Ta[I], qa[I], uw[I], vw[I], sw[I], lw[I], exf)
                atm = (Ta = Ta[I], qa = qa[I], u = uw[I], v = vw[I], swdown = sw[I], lwdown = lw[I], precip = pr[I],
                       runoff = 0.0)
                r = thermodynamic_step(HEFF[I], AREA[I], HSNOW[I], TICES[I], θ[I], S0, ui, vi, atm, ow, 1.0, p)
                HEFF[I], AREA[I], HSNOW[I], TICES[I] = r.HEFF, r.AREA, r.HSNOW, r.TICES
                θnew[I] = θ[I] + DT * (-r.Qnet / (RHO0 * CP * DZ) - (1 - r.AREA) * (θ[I] - sst[I]) / TAU_RELAX)
            end
            θ = θnew
            bice === nothing || (apply_boundary_ice!(HEFF, AREA, HSNOW, adv, bice); apply_boundary_theta!(θ, θb, mask))
        else
            for I in eachindex(HEFF)
                r = reg_ridge(HEFF[I], AREA[I], HSNOW[I], TICES[I], p)
                HEFF[I], AREA[I], HSNOW[I], TICES[I] = r.HEFF, r.AREA, r.HSNOW, r.TICES
            end
        end
        n % DIAG_EVERY == 0 || continue
        isfile(joinpath(dir, string("state.", lpad(n, 10, '0'), ".data"))) || continue

        day = n * DT / 86400
        port = Dict{String, Matrix{Float64}}("SIuice" => uIce, "SIvice" => vIce, "SIheff" => HEFF, "SIarea" => AREA,
                                             "SIhsnow" => HSNOW, "THETA" => θ,
                                             "SItices" => [sum(t) / N for t in TICES])
        refs = read_mds(dir, "state", n)
        fields = vcat(STATE_FIELDS, thermo ? ["THETA", "SItices"] : String[])
        row = get!(daily, round(Int, day * 4), Dict{String, Float64}())
        for f in fields
            haskey(refs, f) || continue
            R = refs[f]
            cells = f == "SItices" ? [I for I in ocean if R[I] > 0 && AREA[I] > 0] : ocean
            isempty(cells) && continue
            scale = maximum(abs, R[cells])
            err = maximum(abs(port[f][I] - R[I]) for I in cells)
            rel = scale > 0 ? err / scale : err
            row[f] = rel
            (!haskey(worst, f) || rel > worst[f][1]) && (worst[f] = (rel, day))
        end
        first_out === nothing && (first_out = (Dict(f => copy(port[f]) for f in fields if haskey(row, f)), refs,
                                               Dict(f => row[f] for f in fields if haskey(row, f))))
    end
    isempty(daily) && return println("  no MITgcm snapshots found in $dir")

    println("  LSR solves on the first logged steps (iterations, last change), port | MITgcm:")
    for (n, passes, r) in step_rows, (ip, (iu, dU, iv, dV)) in enumerate(passes)
        @printf("    step %4d pass %d  u %4d %.6e | %4d %.6e   v %4d %.6e | %4d %.6e\n", n, ip, iu, dU,
                r[2ip-1][3], r[2ip-1][4], iv, dV, r[2ip][3], r[2ip][4])
    end
    @printf("  LSR solves: %d of %d differ in iteration count%s; worst relative difference of the last change %.1e\n",
            nsolve_diff, ncompared, first_diff === nothing ? "" :
            @sprintf(" (first: step %d pass %d %s: port %d, MITgcm %d)", first_diff...), worst_dS)
    println("\n  worst relative difference, once a day (|port - MITgcm|max / |MITgcm|max over ocean cells):")
    @printf("  %5s", "day"); foreach(f -> @printf(" %9s", f), DAILY_FIELDS); println()
    for q in sort(collect(keys(daily)))
        q % 4 == 0 || continue
        @printf("  %5d", q ÷ 4)
        foreach(f -> haskey(daily[q], f) ? @printf(" %9.1e", daily[q][f]) : @printf(" %9s", "-"), DAILY_FIELDS)
        println()
    end
    println("\n  worst over the run, by field:")
    for f in vcat(STATE_FIELDS, DYN_FIELDS, thermo ? ["THETA", "SItices"] : String[])
        haskey(worst, f) || (println("    ", rpad(f, 9), " not in MITgcm's output"); continue)
        @printf("    %-9s %9.2e  (day %.2f)\n", f, worst[f]...)
    end
    wf = argmax(f -> worst[f][1], collect(keys(worst)))
    wv, wd = worst[wf]
    verdict = (wv < 1e-9 && nsolve_diff == 0) ? "PASS" : wv < 1e-4 ? "CHECK" : "FAIL"
    if verdict != "PASS"
        port1, refs1, row1 = (dyn_first !== nothing && maximum(values(dyn_first[3])) > maximum(values(first_out[3]))) ?
                             dyn_first : first_out
        f1 = argmax(f -> row1[f], collect(keys(row1)))
        errs = [abs(port1[f1][I] - refs1[f1][I]) for I in ocean]
        neighbourhood(f1, port1[f1], refs1[f1], ocean[argmax(errs)])
    end
    @printf("SCORE mitgcm_dyn %s worst_rel=%.2e field=%s day=%.2f solves_differ=%d %s\n", name, wv, wf, wd,
            nsolve_diff, verdict)
end

foreach(run_case, CASES)
