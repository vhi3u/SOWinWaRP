# ==============================================================================================================
# compare_dyn.jl -- the MITgcm sea-ice port's dynamics (src/MITgcmSeaIce/dynamics.jl) against MITgcm checkpoint68u
# itself, on run_reference.jl's `dyn` (dynamics only) and `full` (dynamics and thermodynamics) cases (stage 3), and
# `sph` (`full` on a spherical polar grid, stage 4a) and `obc` (`sph` with open boundaries west, east and north,
# stage 4b).
#
#     julia tools/mitgcm_reference/compare_dyn.jl
#
# Login node, a minute or two, the repo's environment (KernelAbstractions, Adapt). Needs output/mitgcm_reference/dyn/ and full/ with the every-step ocn.*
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
# STAGE 4d (2026-12-30) adds three checks, from the same reference output (no new MITgcm runs):
#   the step is src/MITgcmSeaIce/coupling.jl's seaice_step!, the one the nested run takes, so on full, sph and obc
#   it also checks what MITgcm hands its ocean, as 6-hour means against fluxes.*: oceQnet oceQsw oceFWflx oceSflux
#   (thermodynamics); oceTAUX oceTAUY (EXF's open-ocean stress mixed with the ice-ocean drag) on full_mom only, the
#   one case whose ocean moves (MITgcm writes them as zero when momStepping is FALSE: foFacMom = 0)
#     SCORE mitgcm_fluxes <case> worst_rel=<x> field=<name> day=<d> PASS|CHECK|FAIL
#   on sph, spherical_polar_metrics (MITgcm's grid formulas, from the face latitudes) against DXC.data ... RAZ.data
#     SCORE mitgcm_grid sph worst_rel=<x> field=<name> PASS|CHECK|FAIL
#   on obc, the same case inside a domain padded with land by a whole tile (the nest pads its rows so B-SOSE's tiles
#   divide it). Rows (pad 0x21) must change nothing, exactly: beyond the north boundary the unpadded domain wraps to
#   the south coast, land either way. Columns (pad 40x0) are information only: the boundary cell's shear (e12 at its
#   outer corners) reads the ice one cell beyond the boundary, which the unpadded domain wraps to the opposite
#   boundary and the padded one makes land, so MITgcm's own answer changes (first run, 2026-12-30: 257 solves).
#     SCORE mitgcm_pad obc pad=0x21 worst_abs=<x> field=<name> solves_differ=<n> PASS|FAIL
#     SCORE mitgcm_pad obc pad=40x0 ... INFO(identical)|INFO(differs)
#   and the nest's fix: pad 40x0 with the columns just beyond the boundaries wet and filled (INFO against the
#   unpadded run), then the same with moving ice one column further out: must equal the filled run exactly (the
#   last SCORE mitgcm_pad obc pad=40x0 line, PASS|FAIL): the filled columns are the only way in
#   The stress is printed taken apart (open-water faces alone, the worst face, EXF's part there) per 6-hour mean.
#
# ENV  OUT (default output/mitgcm_reference), CASES (default dyn,full,sph,obc)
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
const CASES = filter(in(("dyn", "full", "sph", "obc", "full_mom")), String.(split(get(ENV, "CASES", "dyn,full,sph,obc,full_mom"), ",")))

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
function apply_boundary_theta!(θ, θb, mask, ob = OBC)
    for i in axes(θ, 1); mask[i, ob.north] > 0 && (θ[i, ob.north] = θb.north[i]); end
    for j in axes(θ, 2); mask[ob.east, j] > 0 && (θ[ob.east, j] = θb.east[j]); end
    for j in axes(θ, 2); mask[ob.west, j] > 0 && (θ[ob.west, j] = θb.west[j]); end
    return θ
end

# A, padded by (px, py) cells on each side: zeros, or the edge values (`edge = true`, for grid arrays and forcing)
function padarr(A::AbstractMatrix, px, py; edge = false)
    nx, ny = size(A)
    edge && return [A[clamp(i - px, 1, nx), clamp(j - py, 1, ny)] for i in 1:nx+2px, j in 1:ny+2py]
    B = zeros(eltype(A), nx + 2px, ny + 2py)
    B[px+1:px+nx, py+1:py+ny] .= A
    return B
end
padvec(v, p) = vcat(zeros(p), v, zeros(p))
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
# `pad = (px, py)` (obc only): the same case inside a domain padded with land by px, py cells on each side, the open
# boundaries moved with it (the padding check below)
function case_grids(dir, name, mask; pad = (0, 0))
    if !(name in ("sph", "obc"))
        adv = AdvectionGrid(mask, DX, DY)
        return adv, DynamicsGrid(adv, F0; tile = TILE, halo = HALO)
    end
    px, py = pad
    raw(n) = read_grid(dir, n)
    P(A) = padarr(A, px, py; edge = true)       # the arrays are built on the case's own domain, then padded
    G(n) = P(raw(n))
    ob = name == "obc" ? OpenBoundaries(west = OBC.west + px, east = OBC.east + px, north = OBC.north + py) :
                         OpenBoundaries()
    adv = AdvectionGrid(mask, (dxC = G("DXC"), dyC = G("DYC"), dxG = G("DXG"), dyG = G("DYG"), rA = G("RAC")); ob)
    deg2rad = 2 * π / 360
    omega = 2 * π / ROTATION_PERIOD
    YC, YG = raw("YC"), raw("YG")
    nx, ny = size(YG)
    # ini_spherical_polar_grid.F: tanPhiAtU at the latitude halfway between a row's south and north edges,
    # tanPhiAtV at the south edge (the top row's north edge is not in YG: take its centre)
    latU = [j < ny ? 0.5 * (YG[i, j] + YG[i, j+1]) : YC[i, j] for i in 1:nx, j in 1:ny]
    latV = [0.5 * (YG[i, j] + YG[mod1(i + 1, nx), j]) for i in 1:nx, j in 1:ny]
    metrics = (dxF = G("DXF"), dyF = G("DYF"), dxV = G("DXV"), dyU = G("DYU"), rAz = G("RAZ"), rAw = G("RAW"),
               rAs = G("RAS"))
    g = DynamicsGrid(adv, metrics, P(2 * omega .* sin.(YC .* deg2rad)); tanPhiAtU = P(tan.(latU .* deg2rad)),
                     tanPhiAtV = P(tan.(latV .* deg2rad)), rSphere = R_SPHERE, tile = TILE, halo = HALO)
    pad == (0, 0) &&
        @printf("  spherical grid from MITgcm's files: lat %.2f to %.2f, dx %.1f-%.1f km, dy %.1f-%.1f km, f %.3e to %.3e\n",
                minimum(YG), maximum(YC), extrema(G("DXF")) ./ 1e3..., extrema(G("DYF")) ./ 1e3..., extrema(g.fCori)...)
    return adv, g
end

function run_case(name)
    dir = joinpath(OUT, name)
    isdir(dir) || return println("\n$name: no $dir (run run_reference.jl first)")
    isempty(mds_iterations(dir, "ocn")) && return println("\n$name: no ocn.* snapshots (rerun run_reference.jl)")
    nsteps = round(Int, namelist_value(joinpath(dir, "data"), "nTimeSteps"))
    thermo = name in ("full", "sph", "obc", "full_mom")
    mom = name == "full_mom"            # the only case whose ocean moves, so the only one MITgcm writes oceTAUX/Y for
    bice, θb = name == "obc" ? read_boundaries(dir) : (nothing, nothing)
    println("\n══ $name: $nsteps steps of $(DT) s, LSR tiles $(TILE) halo $(HALO)$(thermo ? ", with thermodynamics" : "") ══")

    p = i156_parameters(; Δt = DT, Δz_surface = DZ, ρ₀ = RHO0, ρ_fresh = RHO_FRESH, c_ocean = CP)
    pd = i156_dynamics(; Δt = DT, ρ₀ = RHO0)
    exf = ExfParameters(; ρ_fresh = RHO_FRESH)
    inp(n) = read_input(dir, n)
    mask = Float64.(inp("bathy.bin") .< 0)
    adv, g = case_grids(dir, name, mask)
    bufs = seaice_buffers(g)
    w = bufs.w
    Ta, qa = inp("tair.bin"), inp("qa.bin")
    sw, lw = inp("swdown.bin"), inp("lwdown.bin")
    uw, vw, pr = inp("uwind.bin"), inp("vwind.bin"), inp("precip.bin")
    sst = inp("sst.bin")
    AREA, HEFF, HSNOW = inp("area0.bin"), inp("heff0.bin"), inp("hsnow0.bin")
    N = length(p.pdf)
    TICES = fill(ntuple(_ -> T_ICE0, N), size(AREA))
    uIce, vIce = zeros(size(AREA)), zeros(size(AREA))
    ice = (; HEFF, AREA, HSNOW, TICES, uIce, vIce)
    θ = copy(sst)
    out = (Qnet = zeros(size(AREA)), Qsw = zeros(size(AREA)), EmPmR = zeros(size(AREA)), saltFlux = zeros(size(AREA)),
           fu = zeros(size(AREA)), fv = zeros(size(AREA)))
    # what MITgcm hands its ocean (diags_oceanic_surf_flux.F): 6-hour means, MITgcm's signs
    # oceTAUX/Y only where the ocean moves: with momStepping FALSE MITgcm's foFacMom is 0 and it writes them as zero
    flux_port = (oceQnet = () -> .-out.Qnet, oceQsw = () -> .-out.Qsw, oceFWflx = () -> .-out.EmPmR,
                 oceSflux = () -> .-out.saltFlux)
    mom && (flux_port = merge(flux_port, (oceTAUX = () -> out.fu, oceTAUY = () -> out.fv)))
    means = Dict(String(f) => zeros(size(AREA)) for f in keys(flux_port))
    # the stress, taken apart: EXF's open-ocean part alone (6-hour means), and per record the worst face
    exf_u, exf_v, exf_w = zeros(size(AREA)), zeros(size(AREA)), (zeros(size(AREA)), zeros(size(AREA)))
    exf_mean = Dict("oceTAUX" => zeros(size(AREA)), "oceTAUY" => zeros(size(AREA)))
    tau_rows = Tuple{Float64, String, Float64, Float64, Tuple{Int, Int}, NTuple{5, Float64}}[]
    fworst = Dict{String, Tuple{Float64, Float64}}()
    ocean = findall(>(0), mask)
    nx = size(mask, 1)
    all_passes = Vector{Vector{NTuple{4, Float64}}}()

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
    first_out = nothing; dyn_first = nothing; first_uv = nothing
    for n in 1:nsteps
        o = read_mds(dir, "ocn", n - 1)
        # one step in seaice_model.F's order (src/MITgcmSeaIce/coupling.jl): EXF stress, dynamics + ocean stress,
        # advection, reg_ridge (+ growth), the boundary ice
        forcing = (θ = θ, S = S0, uVel = o["UVEL"], vVel = o["VVEL"], eta = o["ETAN"], Ta = Ta, qa = qa, uwind = uw,
                   vwind = vw, swdown = sw, lwdown = lw, precip = pr, runoff = 0.0)
        passes = seaice_step!(ice, forcing, out, g, p, pd, exf; bufs, boundary = bice, thermodynamics = thermo)
        push!(all_passes, passes)
        if thermo
            exf_ocean_stress!(exf_u, exf_v, forcing.θ, Ta, qa, bufs.urel, bufs.vrel, sw, lw, g.adv, exf; work = exf_w)
            exf_mean["oceTAUX"] .+= exf_u; exf_mean["oceTAUY"] .+= exf_v
        end
        n == 1 && (first_uv = (copy(uIce), copy(vIce)))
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
        # what the dynamics computed inside this step is in snapshot n - 1 (the workspace keeps it through the
        # advection and thermodynamics, which do not touch it)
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
        if thermo
            # the toy ocean's top cell, then the boundary THETA
            θ = ifelse.(mask .> 0, θ .+ DT .* ((.-out.Qnet) ./ (RHO0 * CP * DZ) .- (1 .- AREA) .* (θ .- sst) ./ TAU_RELAX), θ)
            bice === nothing || apply_boundary_theta!(θ, θb, mask)
            for (f, val) in pairs(flux_port)
                means[String(f)] .+= val()
            end
        end
        n % DIAG_EVERY == 0 || continue
        day = n * DT / 86400
        # the ocean's fluxes, 6-hour means
        if thermo && isfile(joinpath(dir, string("fluxes.", lpad(n, 10, '0'), ".data")))
            refs = read_mds(dir, "fluxes", n)
            for f in keys(means)
                haskey(refs, f) || continue
                R = refs[f]; Pm = means[f] ./ DIAG_EVERY
                scale = maximum(abs, R[ocean])
                err = maximum(abs(Pm[I] - R[I]) for I in ocean)
                rel = scale > 0 ? err / scale : err
                (!haskey(fworst, f) || rel > fworst[f][1]) && (fworst[f] = (rel, day))
                if haskey(exf_mean, f)
                    # faces with no ice on either side now (EXF alone) vs all; the worst face and what is around it
                    E = exf_mean[f] ./ DIAG_EVERY
                    nb(I) = f == "oceTAUX" ? CartesianIndex(mod1(I[1] - 1, nx), I[2]) : CartesianIndex(I[1], mod1(I[2] - 1, size(mask, 2)))
                    openf = [I for I in ocean if AREA[I] == 0 && AREA[nb(I)] == 0]
                    rel_open = isempty(openf) ? NaN : maximum(abs(Pm[I] - R[I]) for I in openf) / scale
                    Iw = ocean[argmax([abs(Pm[I] - R[I]) for I in ocean])]
                    push!(tau_rows, (day, f, rel, rel_open, Tuple(Iw), (Pm[Iw], R[Iw], E[Iw], AREA[Iw], AREA[nb(Iw)])))
                end
            end
        end
        foreach(A -> fill!(A, 0), values(means)); foreach(A -> fill!(A, 0), values(exf_mean))
        isfile(joinpath(dir, string("state.", lpad(n, 10, '0'), ".data"))) || continue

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
    if thermo
        if isempty(fworst)
            println("  no fluxes.* means in $dir: the ocean's fluxes are not checked")
        else
            println("\n  what MITgcm hands its ocean, 6-hour means (diags_oceanic_surf_flux.F), worst over the run:")
            foreach(f -> @printf("    %-9s %9.2e  (day %.2f)\n", f, fworst[f]...), sort(collect(keys(fworst))))
            ff = argmax(f -> fworst[f][1], collect(keys(fworst)))
            fv, fd = fworst[ff]
            if !isempty(tau_rows)
                println("\n  the stress taken apart, per 6-hour mean (first 4, then every 5 days, then the worst):")
                println("    day      field     rel(all)  rel(open)  worst face   port       MITgcm     EXF-only   AREA(i)  AREA(i-1|j-1)")
                pick = unique(vcat(1:min(8, length(tau_rows)),
                                   [k for k in eachindex(tau_rows) if isapprox(rem(tau_rows[k][1], 5), 0; atol = 1e-9)],
                                   [argmax(k -> tau_rows[k][3], eachindex(tau_rows))]))
                for k in pick
                    d, f, r, ro, (i, j), (pv, rv, ev, a1, a2) = tau_rows[k]
                    @printf("    %6.2f  %-8s  %8.2e  %8.2e  (%3d,%3d)  %10.3e %10.3e %10.3e  %7.4f  %7.4f\n",
                            d, f, r, ro, i, j, pv, rv, ev, a1, a2)
                end
            end
            @printf("SCORE mitgcm_fluxes %s worst_rel=%.2e field=%s day=%.2f %s\n", name, fv, ff, fd,
                    fv < 1e-9 ? "PASS" : fv < 1e-4 ? "CHECK" : "FAIL")
        end
    end
    return (; passes = all_passes, HEFF, AREA, HSNOW, uIce, vIce, θ, nsteps, first_uv)
end

# ── stage 4d: MITgcm's grid arrays from face latitudes (spherical_polar_metrics) against the sph case's files ──────
function grid_check(name = "sph")
    dir = joinpath(OUT, name)
    isfile(joinpath(dir, "YG.data")) || return println("\n$name: no grid files in $dir: the grid arrays are not checked")
    YG = read_grid(dir, "YG")
    nx, ny = size(YG)
    yg = YG[1, :]
    # one face below and the top row's north face, extrapolated: only rows 2..ny-1 are compared, which need neither
    yfaces = vcat(2yg[1] - yg[2], yg, 2yg[end] - yg[end-1])
    delX = read_grid(dir, "XG")[2, 1] - read_grid(dir, "XG")[1, 1]
    m = spherical_polar_metrics(yfaces, delX, nx; rSphere = R_SPHERE)
    println("\n══ $name: MITgcm's grid arrays from its face latitudes (spherical_polar_metrics), rows 2-$(ny - 1) ══")
    worst = (0.0, "")
    for (f, key) in (("DXC", :dxC), ("DYC", :dyC), ("DXG", :dxG), ("DYG", :dyG), ("RAC", :rA), ("DXF", :dxF),
                     ("DYF", :dyF), ("DXV", :dxV), ("DYU", :dyU), ("RAW", :rAw), ("RAS", :rAs), ("RAZ", :rAz),
                     ("YC", :yC))
        isfile(joinpath(dir, "$f.data")) || (println("    $f: no file"); continue)
        R = read_grid(dir, f)[:, 2:ny-1]; P = getfield(m, key)[:, 2:ny-1]
        rel = maximum(abs, P .- R) / maximum(abs, R)
        @printf("    %-4s %9.2e\n", f, rel)
        rel > worst[1] && (worst = (rel, f))
    end
    @printf("SCORE mitgcm_grid %s worst_rel=%.2e field=%s %s\n", name, worst..., worst[1] < 1e-12 ? "PASS" :
            worst[1] < 1e-6 ? "CHECK" : "FAIL")
end

# ── stage 4d: the obc case inside a land-padded domain must give the same answer, bit for bit ─────────────────────
# The nest pads its rows with land so that B-SOSE's 45 x 45 tiles divide the port's arrays. Here the obc case is
# padded by a whole tile (40 x 21 cells) on every side, so its own tiles are unchanged and only cells beyond the
# open boundaries (or the south wall) are added: every solve's sweep count and the final state must be identical.
function padding_check(ref; name = "obc", pad = TILE, required = true, fill_beyond = false, second = :land,
                       against = "the unpadded port")
    dir = joinpath(OUT, name)
    px, py = pad
    println("\n══ $name inside a domain padded with land by $px x $py cells on each side ($(REF_NX + 2px) x $(REF_NY + 2py), tiles $(TILE))",
            fill_beyond ? ", the columns beyond the west/east boundaries wet and filled" : "",
            second == :ice ? ", the next columns out wet with moving ice" : "", " ══")
    p = i156_parameters(; Δt = DT, Δz_surface = DZ, ρ₀ = RHO0, ρ_fresh = RHO_FRESH, c_ocean = CP)
    pd = i156_dynamics(; Δt = DT, ρ₀ = RHO0)
    exf = ExfParameters(; ρ_fresh = RHO_FRESH)
    inp(n) = read_input(dir, n)
    E(A) = padarr(A, px, py; edge = true); Z(A) = padarr(A, px, py)
    mask0 = Float64.(inp("bathy.bin") .< 0)
    mask = Z(mask0)
    wW, wE = px, px + REF_NX + 1                       # the columns just beyond the west and east boundaries
    if fill_beyond
        # what the unpadded domain wraps to: beyond the west boundary its east boundary column, and the reverse
        mask[wW, py+1:py+REF_NY] .= mask0[REF_NX, :]; mask[wE, py+1:py+REF_NY] .= mask0[1, :]
    end
    if second == :ice
        # one column further out, wet too: what must NOT reach the interior once the beyond columns are filled
        mask[wW-1, :] .= mask[wW, :]; mask[wE+1, :] .= mask[wE, :]
    end
    adv, g = case_grids(dir, name, mask; pad)
    bufs = seaice_buffers(g)
    bice0, θb0 = read_boundaries(dir)
    pv(b, q) = map(v -> padvec(v, q), b)
    bice = BoundaryIce(west = pv(bice0.west, py), east = pv(bice0.east, py), north = pv(bice0.north, px))
    θb = (west = padvec(θb0.west, py), east = padvec(θb0.east, py), north = padvec(θb0.north, px))
    Ta, qa, sw, lw = E(inp("tair.bin")), E(inp("qa.bin")), E(inp("swdown.bin")), E(inp("lwdown.bin"))
    uw, vw, pr, sst = E(inp("uwind.bin")), E(inp("vwind.bin")), E(inp("precip.bin")), E(inp("sst.bin"))
    AREA, HEFF, HSNOW = Z(inp("area0.bin")), Z(inp("heff0.bin")), Z(inp("hsnow0.bin"))
    TICES = fill(ntuple(_ -> T_ICE0, length(p.pdf)), size(AREA))
    ice = (; HEFF, AREA, HSNOW, TICES, uIce = zeros(size(AREA)), vIce = zeros(size(AREA)))
    θ = copy(sst)
    out = (Qnet = zeros(size(AREA)), Qsw = zeros(size(AREA)), EmPmR = zeros(size(AREA)), saltFlux = zeros(size(AREA)),
           fu = zeros(size(AREA)), fv = zeros(size(AREA)))
    ob = adv.ob
    ndiff = 0; first_diff = nothing; all_passes = Vector{Vector{NTuple{4, Float64}}}(); first_uv = nothing
    win = (px+1:px+REF_NX, py+1:py+REF_NY)
    for n in 1:ref.nsteps
        o = read_mds(dir, "ocn", n - 1)
        forcing = (θ = θ, S = S0, uVel = Z(o["UVEL"]), vVel = Z(o["VVEL"]), eta = Z(o["ETAN"]), Ta = Ta, qa = qa, uwind = uw,
                   vwind = vw, swdown = sw, lwdown = lw, precip = pr, runoff = 0.0)
        if fill_beyond
            # the state the wrap shows (the opposite boundary cells now), and the velocities it shows while the
            # solver runs (the opposite side's boundary values: obcs puts them there before the LSR)
            J = py+1:py+REF_NY
            for A in (ice.HEFF, ice.AREA, ice.HSNOW, ice.TICES)
                A[wW, J] .= A[px+REF_NX, J]; A[wE, J] .= A[px+1, J]
            end
            ice.vIce[wW, J] .= bice.east.v[J] .* g.adv.maskS[wW, J]; ice.vIce[wE, J] .= bice.west.v[J] .* g.adv.maskS[wE, J]
            ice.uIce[wW, J] .= bice.east.u[J] .* g.adv.maskW[wW, J]; ice.uIce[wE+1, J] .= bice.west.u[J] .* g.adv.maskW[wE+1, J]
        end
        if second == :ice
            J = py+1:py+REF_NY
            for (c, uf, sg) in ((wW - 1, wW - 1, 1.0), (wE + 1, wE + 2, -1.0))
                m = mask[c, J]
                ice.HEFF[c, J] .= 1.0 .* m; ice.AREA[c, J] .= 0.9 .* m; ice.HSNOW[c, J] .= 0.1 .* m
                ice.vIce[c, J] .= -0.2sg .* g.adv.maskS[c, J]; ice.uIce[uf, J] .= 0.2sg .* g.adv.maskW[uf, J]
            end
        end
        passes = seaice_step!(ice, forcing, out, g, p, pd, exf; bufs, boundary = bice)
        push!(all_passes, passes)
        n == 1 && (first_uv = (ice.uIce[win...], ice.vIce[win...]))
        for (a, b) in zip(passes, ref.passes[n])
            (a[1] == b[1] && a[3] == b[3]) && continue
            ndiff += 1; first_diff === nothing && (first_diff = n)
        end
        θ = ifelse.(mask .> 0, θ .+ DT .* ((.-out.Qnet) ./ (RHO0 * CP * DZ) .- (1 .- AREA) .* (θ .- sst) ./ TAU_RELAX), θ)
        apply_boundary_theta!(θ, θb, mask, ob)
        if n == 1
            # where the velocities differ after the first step: columns and rows of the window, largest first
            for (c, P, R) in (("uIce", ice.uIce, ref.first_uv[1]), ("vIce", ice.vIce, ref.first_uv[2]))
                D = abs.(P[px+1:px+REF_NX, py+1:py+REF_NY] .- R)
                maximum(D) == 0 && (@printf("    step 1 %s: identical\n", c); continue)
                col = vec(maximum(D; dims = 2)); row = vec(maximum(D; dims = 1))
                cols = sortperm(col; rev = true)[1:4]; rows = sortperm(row; rev = true)[1:4]
                @printf("    step 1 %s differs, max %.2e; largest in columns %s (OBs at %d and %d), rows %s (OB at %d)\n",
                        c, maximum(D), string(cols), OBC.west, OBC.east, string(rows), OBC.north)
            end
        end
    end
    worst = (0.0, "")
    for (f, P, R) in (("SIheff", ice.HEFF, ref.HEFF), ("SIarea", ice.AREA, ref.AREA), ("SIhsnow", ice.HSNOW, ref.HSNOW),
                      ("SIuice", ice.uIce, ref.uIce), ("SIvice", ice.vIce, ref.vIce), ("THETA", θ, ref.θ))
        d = maximum(abs, P[win...] .- R)
        @printf("    %-8s largest difference from %s after %d steps: %.3e\n", f, against, ref.nsteps, d)
        d > worst[1] && (worst = (d, f))
    end
    outside = maximum(abs, ice.HEFF) == maximum(abs, ice.HEFF[win...]) ? "none" : "SOME"
    @printf("    solve sweep counts that differ: %d%s; ice beyond the window: %s\n", ndiff,
            first_diff === nothing ? "" : " (first at step $first_diff)", outside)
    exact = worst[1] == 0 && ndiff == 0
    @printf("SCORE mitgcm_pad %s pad=%dx%d worst_abs=%.2e field=%s solves_differ=%d %s\n", name, px, py, worst...,
            ndiff, required ? (exact ? "PASS" : "FAIL") : (exact ? "INFO(identical)" : "INFO(differs)"))
    return (; passes = all_passes, HEFF = ice.HEFF[win...], AREA = ice.AREA[win...], HSNOW = ice.HSNOW[win...],
            uIce = ice.uIce[win...], vIce = ice.vIce[win...], θ = θ[win...], ref.nsteps, first_uv)
end

function run_all()
    "sph" in CASES && grid_check("sph")
    for name in CASES
        r = run_case(name)
        if name == "obc" && r !== nothing
            # rows: beyond the north boundary the unpadded domain wraps to the south coast (land), so land padding
            # must change nothing. columns: beyond the west/east boundaries it wraps to the opposite boundary's ice,
            # which the boundary cell's shear (e12 at its outer corners) reads; land there is a different answer.
            padding_check(r; pad = (0, TILE[2]))
            padding_check(r; pad = (TILE[1], 0), required = false)
            # the nest's fix (src/mitgcm_sea_ice_component.jl): fill the cells just beyond the boundaries explicitly.
            # Then they must be the only way what lies beyond reaches the interior: moving ice one column further out
            # must change nothing. (Filled-padded cannot equal the unpadded run exactly: there the west and east
            # boundaries' outer faces are the same array element, face 1 = face 81, and the west's value wins.)
            f = padding_check(r; pad = (TILE[1], 0), fill_beyond = true, required = false)
            padding_check(f; pad = (TILE[1], 0), fill_beyond = true, second = :ice,
                          against = "the filled run with land further out")
        end
    end
end

# compare_gpu.jl includes this file for its readers and grids, and sets COMPARE_DYN_LIBRARY so nothing runs
@isdefined(COMPARE_DYN_LIBRARY) || run_all()
