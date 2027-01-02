# mitgcm_sea_ice_component.jl -- B-SOSE's own sea ice, MITgcm checkpoint68u as i156 runs it (src/MITgcmSeaIce), as
# the sea-ice component of a NumericalEarth OceanSeaIceModel on the B-SOSE nest (stage 4d, plan approved 2026-12-30).
#
#     include(joinpath(@__DIR__, "..", "src", "mitgcm_sea_ice_component.jl"))
#     sea_ice = mitgcm_sea_ice(child, g, start_date, end_date; bdir = BDIR)      # g = bsose_nest_grid(...)
#     coupled_model = OceanSeaIceModel(ocean, sea_ice; atmosphere, radiation)
#     check_mitgcm_sea_ice(coupled_model)
#
# WHAT IT REPLACES. ClimaSeaIce and every NumericalEarth flux between the atmosphere, the ice and the ocean: the
# component computes ALL of the ocean's surface fluxes the way MITgcm does inside B-SOSE (approved 2026-12-30):
#   EXF (Large & Yeager 2004) over open water, with the wind relative to the ocean's top level (useRelativeWind)
#   the 7-category growth and surface solve over ice, snow, flooding, open-water growth, lead closing
#   LSR dynamics on B-SOSE's 45 x 45 tiles, air drag relative to the ice, the tilt from g·η only (our ocean feels no
#     ice load), the ±0.40 m/s clip; DST3 advection (scheme 30); MITgcm's open-boundary rules (pkg/obcs)
# and hands the ocean what MITgcm hands its own: Qnet and Qsw (into NumericalEarth's penetrating shortwave), EmPmR
# (fresh water; the salinity takes S·Jʷ as before), the ice's saltFlux, and the stress (1 - A) τ_EXF + A τ_ice-ocean.
# Its interfaces with the atmosphere and the ocean are empty, so NumericalEarth computes no ice fluxes, and its
# open-water solve is switched off (compute_atmosphere_ocean_fluxes! is a no-op for this model): nothing of
# NumericalEarth's bulk formulae reaches the ocean. The atmosphere still drives the ocean's pressure (interpolate_state!).
#
# TIMING. NumericalEarth steps the ocean, ticks, then calls update_state!, where the atmosphere is interpolated to the
# new time. The ice steps there (update_net_fluxes!(coupled_model, ::MITgcmIce)), with the atmosphere and the ocean at
# that time, as MITgcm's seaice_model does at the start of a step, and its fluxes drive the next ocean step. Its Δt is
# the step the coupler just took (MITgcm's would be the coming one; equal at a steady Δt, within the wizard's 10 %
# otherwise). At t = 0 there is no step yet: the first ocean step gets no surface fluxes.
#
# THE ARRAYS. The port's arrays are the nest padded with land rows (south of the nest's all-land first row, north of
# the north boundary) so that B-SOSE's 45 x 45 tiles, counted from its own row and column 1, divide them: the LSR then
# solves exactly B-SOSE's tile blocks. Columns need no padding (90E is B-SOSE column 541 = 12 x 45 + 1, 360 = 8 x 45).
# tools/mitgcm_reference/compare_dyn.jl checks that land padding beyond the open boundaries changes nothing (SCORE
# mitgcm_pad, rows). The ice's open boundaries sit ONE CELL INSIDE the nest (west column 2, east column Nx - 1, north
# row Ny - 1): MITgcm's boundary cell reads the ice one cell beyond it (the shear e12 at its outer corners, and DST3's
# upwind stencil at its inner face), and in a window of B-SOSE that cell is B-SOSE's. So the outermost column/row
# holds B-SOSE's ice too (h, a, snow and the velocities on its faces), reset before every step; without it the port
# wraps periodically and the 90E boundary would read 150E's ice (compare_dyn.jl, mitgcm_pad pad=40x0, 2026-12-30).
# The boundary cells get B-SOSE's 5-day ice, linear in time, by MITgcm's pkg/obcs rules (after every step).
# The ice tilt is g·η only (sIceLoadFac 0): MITgcm adds the ice load because its η is pushed down by the ice's weight
# and the two cancel; our ocean feels no ice weight, so the load term would be a spurious gradient.
# The grid arrays are MITgcm's own formulas on B-SOSE's face latitudes (spherical_polar_metrics, rSphere 6370 km,
# rotationPeriod 86164 s).
#
# B-SOSE'S ICE (start and boundaries): 5-day SIheff (MITgcm's HEFF), SIarea, SIuice and SIvice on their own faces;
# snow (HSNOW) = B-SOSE's monthly SIhsnow/SIheff ratio x SIheff (the 5-day SIhsnow files are not on PACE; as
# cpl_snowin). Nest cells that are land in B-SOSE take its nearest wet cell's ice within 6 cells.
#
# Needs NumericalEarth, Oceananigans, NCDatasets, Dates and Printf loaded, and src/setup_bsose.jl
# (resolve_bsose_filename, load_coord) and src/bsose_nest_grid.jl (the grid; _bsose_axis, _bsose_monthly_file).

isdefined(@__MODULE__, :MITgcmSeaIce) || include(joinpath(@__DIR__, "MITgcmSeaIce", "MITgcmSeaIce.jl"))
using .MITgcmSeaIce

using KernelAbstractions: @kernel, @index
using Oceananigans.Architectures: architecture, array_type
using Oceananigans.Grids: inactive_node
using Oceananigans.Units: Time
using Oceananigans.Utils: launch!
import NumericalEarth.EarthSystemModels as ESMs
import NumericalEarth.EarthSystemModels.InterfaceComputations as ICs
using NumericalEarth.EarthSystemModels: EarthSystemModel, NoSeaIceInterface
using NumericalEarth.NestedModels: NestedModelSimulation
using NumericalEarth.Oceans: shortwave_radiative_forcing, get_radiative_forcing, compute_absorption_coefficient!
using NumericalEarth.Oceans: set_implicit_coefficient!            # no-op when the stress has no implicit part

const MITICE_TILE = (45, 45)          # B-SOSE's SIZE.h: sNx = sNy = 45 (2022 FWD_BGC setup)
const MITICE_HALO = (1, 1)            # SEAICE_OLx = OLx - 2, OLx = 3
const MITICE_RSPHERE = 6370e3         # MITgcm's default rSphere (B-SOSE sets none)
const MITICE_ROTATION = 86164.0       # B-SOSE's rotationPeriod
const MITICE_RHO_FRESH = 1000.0       # rhoConstFresh (EXF's precip, evap in m/s)
const MITICE_SNOW_RATIO_MAX = 1.0     # cap on B-SOSE's snow-to-ice volume ratio (as cpl_snowin)
const MITICE_STEP_CALLS = Ref(0)      # ice steps taken, for check_mitgcm_sea_ice
const MITICE_FLUX_CALLS = Ref(0)      # flux writes into the ocean

mutable struct MITgcmIce{G, B, I, F, O, D, P, BI}
    grid :: G               # DynamicsGrid on the device (its .adv the AdvectionGrid)
    bufs :: B               # seaice_buffers
    ice :: I                # (; HEFF, AREA, HSNOW, TICES, uIce, vIce), padded arrays
    forcing :: F            # padded arrays the step reads (ocean top level, EXF fields)
    out :: O                # (; Qnet, Qsw, EmPmR, saltFlux, fu, fv): what the ocean gets, MITgcm's signs
    fields :: D             # Oceananigans fields on the nest grid, for output and NumericalEarth
    parent :: P             # B-SOSE's boundary ice, all records, on the host
    boundary :: BI          # BoundaryIce on the device, refilled every step
    j0 :: Int               # port row j0 + j is nest row j
    Nx :: Int
    Ny :: Int
    Δz :: Float64           # the ocean's top cell
    ρ₀ :: Float64           # the ocean's reference density (rhoConst)
    c :: Float64            # the ocean's heat capacity
    exf :: ExfParameters{Float64}
    time :: Float64         # the ice's own time (s since start_date)
    last_passes :: Vector{NTuple{4, Float64}}
    heff_max :: Float64     # HEFF cap (m), Inf = none (i156_parameters)
    cap_heat :: Bool        # the cut takes its latent heat from the ocean (checkpoint64) or none (i156_parameters)
    cap_fresh :: Bool       # with cap_heat false: the cut goes to the ocean as fresh water and salt, or is deleted
end

Base.summary(::MITgcmIce) = "MITgcmIce (B-SOSE i156's sea ice, MITgcm checkpoint68u)"
Base.show(io::IO, si::MITgcmIce) = print(io, summary(si), " on ", size(si.ice.HEFF, 1), " x ", size(si.ice.HEFF, 2),
                                         " cells (nest + $(si.j0) land rows below), tiles ", si.grid.tile)

# ── B-SOSE's ice on the nest's cells and faces ────────────────────────────────────────────────────────────────────
function _mitice_file(bdir, name)
    hits = filter(f -> lowercase(f) == lowercase(name), readdir(bdir))
    return isempty(hits) ? nothing : joinpath(bdir, first(hits))
end

function bsose_mitgcm_ice(bdir, λc, φc, wet, start_date, end_date)
    Nx, Ny = size(wet)
    sfile = joinpath(bdir, resolve_bsose_filename(bdir, :surface_heat_flux, 156))
    xs, ys, depth = NCDataset(sfile) do ds
        load_coord(ds, "XC", 1), load_coord(ds, "YC", 2), Float64.(coalesce.(ds["Depth"][:, :], 0.0))
    end
    iB = [argmin(abs.(xs .- x)) for x in λc]; jB = [argmin(abs.(ys .- y)) for y in φc]
    maximum(abs.(xs[iB] .- λc)) < 0.01 && maximum(abs.(ys[jB] .- φc)) < 0.01 ||
        error("B-SOSE's cells are not the nest's (the MITgcm ice needs the nest on B-SOSE's grid)")
    (iB == iB[1]:iB[1]+Nx-1 && jB == jB[1]:jB[1]+Ny-1) || error("the nest's B-SOSE columns/rows are not contiguous")
    ir, jr = iB[1]:iB[end], jB[1]:jB[end]
    wetB = depth[ir, jr] .> 0
    # each nest cell's B-SOSE cell, or B-SOSE's nearest wet cell within 6 cells (0: none)
    lin = LinearIndices(wetB)
    function source(I)
        wetB[I] && return lin[I]
        best, d² = 0, Inf
        for di in -6:6, dj in -6:6
            J = I + CartesianIndex(di, dj)
            (checkbounds(Bool, wetB, J) && wetB[J] && di^2 + dj^2 < d²) || continue
            best, d² = lin[J], di^2 + dj^2
        end
        return best
    end
    src = [wet[I] ? source(I) : 0 for I in CartesianIndices(wet)]
    cells(A) = [s > 0 ? A[s] : 0.0 for s in src]

    ice_file(token, y) = joinpath(bdir, "$(token)_bsoseI156_$(y)_5day.nc")
    years = [y for y in year(start_date)-1:year(end_date)+1
             if year(start_date) <= y <= year(end_date) || isfile(ice_file("SIArea", y))]
    dates = DateTime[]
    recs = Dict(k => Matrix{Float64}[] for k in (:A, :H, :U, :V))
    for y in years, (token, names, key) in (("SIArea", ("SIarea", "SIArea", "SIAREA"), :A),
                                             ("SIHeff", ("SIheff", "SIHeff", "SIHEFF"), :H),
                                             ("SIuice", ("SIuice", "SIUICE"), :U),
                                             ("SIvice", ("SIvice", "SIVICE"), :V))
        NCDataset(ice_file(token, y)) do ds
            name = first(filter(n -> haskey(ds, n), names))
            raw = Float64.(coalesce.(ds[name][ir, jr, :], 0.0))
            raw[.!isfinite.(raw)] .= 0
            key == :A && append!(dates, DateTime.(ds["time"][:]) .- Hour(60))     # the 5-day window's centre
            # velocities on their own faces (SIuice[i] west face of cell i, SIvice[j] south face of row j): no fill
            append!(recs[key], [key in (:U, :V) ? raw[:, :, n] .* wet : cells(raw[:, :, n]) for n in axes(raw, 3)])
        end
    end
    all(k -> length(recs[k]) == length(dates), keys(recs)) || error("B-SOSE ice: the 5-day variables hold different records")
    (first(dates) <= start_date && last(dates) >= end_date) ||
        error("B-SOSE's 5-day ice covers $(first(dates)) to $(last(dates)), not $start_date to $end_date")
    for n in eachindex(dates)
        recs[:A][n] .= clamp.(recs[:A][n], 0, 1)
        recs[:H][n] .= max.(recs[:H][n], 0)
    end

    # snow: B-SOSE's monthly SIhsnow / SIheff, at each month's centre, linear in time, times the 5-day SIheff
    fi = _mitice_file(bdir, "SIheff_bsoseI156_2013to2024_monthly.nc")
    fs = _mitice_file(bdir, "SIhsnow_bsoseI156_2013to2024_monthly.nc")
    (fi === nothing || fs === nothing) && error("the MITgcm ice needs B-SOSE's monthly SIheff and SIhsnow files in $bdir")
    rtimes, ratios = DateTime[], Matrix{Float64}[]
    NCDataset(fi) do di
        NCDataset(fs) do dsn
            ti = DateTime.(di["time"][:])
            DateTime.(dsn["time"][:]) == ti || error("the monthly SIheff and SIhsnow files hold different records")
            hname = first(filter(n -> haskey(di, n), ("SIheff", "SIHeff", "SIHEFF")))
            sname = first(filter(n -> haskey(dsn, n), ("SIhsnow", "SIHSNOW", "SIhSnow")))
            for (n, t) in enumerate(ti)
                m = t - Day(14)                                   # monthly stamps sit at the month's end
                centre = DateTime(year(m), month(m)) + Millisecond(daysinmonth(m) * 43_200_000)
                first(dates) - Day(45) <= centre <= last(dates) + Day(45) || continue
                Hm = cells(Float64.(coalesce.(di[hname][ir, jr, n], 0.0)))
                Sm = cells(Float64.(coalesce.(dsn[sname][ir, jr, n], 0.0)))
                push!(rtimes, centre)
                push!(ratios, map((h, s) -> (h > 0.01 && isfinite(s)) ? clamp(s / h, 0, MITICE_SNOW_RATIO_MAX) : 0.0, Hm, Sm))
            end
        end
    end
    issorted(rtimes) && length(rtimes) >= 2 || error("B-SOSE's monthly snow records are missing or out of order")
    ratio_at(d) = (a = clamp(searchsortedlast(rtimes, d), 1, length(rtimes) - 1);
                   w = clamp(Dates.value(d - rtimes[a]) / Dates.value(rtimes[a+1] - rtimes[a]), 0, 1);
                   (1 - w) .* ratios[a] .+ w .* ratios[a+1])
    recs[:S] = [ratio_at(d) .* recs[:H][n] for (n, d) in enumerate(dates)]
    @info @sprintf("MITgcm ice from B-SOSE: %d 5-day records %s to %s (HEFF, AREA, faces' SIuice/SIvice), snow from %d monthly SIhsnow/SIheff ratios",
                   length(dates), Date(first(dates)), Date(last(dates)), length(rtimes))
    return (; dates, recs)
end

# the records bracketing `d` and the weight of the later one
function _bracket(dates, d)
    a = clamp(searchsortedlast(dates, d), 1, length(dates) - 1)
    w = clamp(Dates.value(d - dates[a]) / Dates.value(dates[a+1] - dates[a]), 0, 1)
    return a, w
end
_at_date(recs, key, dates, d) = ((a, w) = _bracket(dates, d); (1 - w) .* recs[key][a] .+ w .* recs[key][a+1])

# ── building it ───────────────────────────────────────────────────────────────────────────────────────────────────
"""
    mitgcm_sea_ice(child, g, start_date, end_date; bdir, tile = (45, 45), halo = (1, 1), heff_max = Inf,
                   cap_heat = true, cap_fresh = true)

The component on the nest `g` (bsose_nest_grid) of the ocean model `child`, started from B-SOSE's ice at
`start_date`, with B-SOSE's ice on the open sides (west, east, north) to `end_date`. `heff_max` caps the ice
thickness HEFF (m) as checkpoint64's SEAICE_CAP_HEFF did (i156_parameters); the default is no cap. `cap_heat =
false` books the cut as fresh water and salt only, no latent heat; with `cap_fresh = false` too it is deleted (no
fresh water, salt or heat), as B-SOSE i156's budget shows. `si.out.cut` accumulates the ice cut (m, padded
arrays); the caller reads and zeroes it.
"""
function mitgcm_sea_ice(child, g, start_date, end_date; bdir, tile = MITICE_TILE, halo = MITICE_HALO,
                        reference_density = 1035.0, heat_capacity, heff_max = Inf, cap_heat = true,
                        cap_fresh = true)
    grid = child.grid
    arch = architecture(grid)
    AT = array_type(arch)
    Nx, Ny, Nz = g.Nx, g.Ny, g.Nz
    wet = g.zb .< 0
    any(wet[:, 1]) && error("the nest's first row has ocean: the MITgcm ice treats the south side as a closed coast")

    # B-SOSE's tiles count from its own row and column 1; pad the rows so they divide the arrays
    jB1 = first(g.rows)
    xs = NCDataset(ds -> load_coord(ds, "XC", 1), joinpath(bdir, resolve_bsose_filename(bdir, :surface_heat_flux, 156)))
    iB1 = argmin(abs.(xs .- g.λc[1]))
    tx, ty = tile
    ((iB1 - 1) % tx == 0 && Nx % tx == 0) ||
        error("the nest's columns ($iB1 to $(iB1 + Nx - 1) in B-SOSE) are not whole B-SOSE tiles of $tx: pad them first")
    J0 = ((jB1 - 1) ÷ ty) * ty + 1
    J1 = cld(jB1 + Ny - 1, ty) * ty
    j0, Npy = jB1 - J0, J1 - J0 + 1

    # MITgcm's grid arrays from B-SOSE's face latitudes (Vvel's YG), for rows J0 - 1 .. J1 and the top face
    yg_all = NCDataset(ds -> _bsose_axis(ds, "YG", 2), _bsose_monthly_file(bdir, "Vvel"))
    yface(J) = J < 1 ? yg_all[1] - (1 - J) * (yg_all[2] - yg_all[1]) :
               J > length(yg_all) ? yg_all[end] + (J - length(yg_all)) * (yg_all[end] - yg_all[end-1]) : yg_all[J]
    yfaces = [yface(J) for J in J0-1:J1+1]
    maximum(abs.(yfaces[j0+2:j0+Ny+2] .- g.φf)) < 1e-6 || error("B-SOSE's YG rows are not the nest's faces")
    m = spherical_polar_metrics(yfaces, 1 / 6, Nx; rSphere = MITICE_RSPHERE)

    mask = zeros(Nx, Npy)
    mask[:, j0+1:j0+Ny] .= wet
    ob = OpenBoundaries(west = 2, east = Nx - 1, north = j0 + Ny - 1)    # one cell in: the outer cells hold B-SOSE's ice
    adv = AdvectionGrid(mask, (dxC = m.dxC, dyC = m.dyC, dxG = m.dxG, dyG = m.dyG, rA = m.rA); ob)
    fCori = 2 * (2π / MITICE_ROTATION) .* sin.(m.yC .* (π / 180))
    dg = DynamicsGrid(adv, (dxF = m.dxF, dyF = m.dyF, dxV = m.dxV, dyU = m.dyU, rAz = m.rAz, rAw = m.rAw, rAs = m.rAs),
                      fCori; tanPhiAtU = m.tanPhiAtU, tanPhiAtV = m.tanPhiAtV, rSphere = MITICE_RSPHERE, tile, halo)

    # B-SOSE's ice at the start
    parent = bsose_mitgcm_ice(bdir, g.λc, g.φc, wet, start_date, end_date)
    pad(A) = (P = zeros(Nx, Npy); P[:, j0+1:j0+Ny] .= A; P)
    st(key) = pad(_at_date(parent.recs, key, parent.dates, start_date))
    HEFF, AREA, HSNOW = st(:H) .* mask, st(:A) .* mask, st(:S) .* mask
    uIce, vIce = st(:U) .* adv.maskW, st(:V) .* adv.maskS
    TICES = fill(ntuple(_ -> 273.0, 7), Nx, Npy)

    dev(x) = on_device(x, AT)
    dgd = dev(dg)
    z() = dev(zeros(Nx, Npy))
    ice = (HEFF = dev(HEFF), AREA = dev(AREA), HSNOW = dev(HSNOW), TICES = dev(TICES), uIce = dev(uIce), vIce = dev(vIce))
    forcing = (θ = z(), S = z(), uVel = z(), vVel = z(), eta = z(), Ta = z(), qa = z(), uwind = z(), vwind = z(),
               swdown = z(), lwdown = z(), precip = z(), runoff = 0.0)
    out = (Qnet = z(), Qsw = z(), EmPmR = z(), saltFlux = z(), fu = z(), fv = z(), cut = z())
    side(n) = (h = dev(zeros(n)), a = dev(zeros(n)), sn = dev(zeros(n)), u = dev(zeros(n)), v = dev(zeros(n)))
    boundary = BoundaryIce(west = side(Npy), east = side(Npy), north = side(Nx))

    CCN() = Field{Center, Center, Nothing}(grid)
    FCN() = Field{Face, Center, Nothing}(grid)
    CFN() = Field{Center, Face, Nothing}(grid)
    fields = (h = CCN(), ℵ = CCN(), hs = CCN(), u = FCN(), v = CFN(),
              Qnet = CCN(), Qsw = CCN(), EmPmR = CCN(), saltFlux = CCN(), taux = FCN(), tauy = CFN())

    Δz = Float64(Oceananigans.Operators.Δzᶜᶜᶜ(1, 1, Nz, Oceananigans.Architectures.on_architecture(Oceananigans.Architectures.CPU(), grid)))
    si = MITgcmIce(dgd, seaice_buffers(dgd), ice, forcing, out, fields, parent, boundary, j0, Nx, Ny, Δz,
                   Float64(reference_density), Float64(heat_capacity), ExfParameters(; ρ_fresh = MITICE_RHO_FRESH),
                   0.0, NTuple{4, Float64}[], Float64(heff_max), Bool(cap_heat), Bool(cap_fresh))
    si.time = 0.0
    set_mitgcm_boundary!(si, start_date)
    write_mitgcm_ice_fields!(si)
    A = repeat(permutedims(g.areas), Nx)
    @info @sprintf("MITgcm sea ice: %d x %d arrays (nest %d x %d + %d land rows below, %d above), tiles %d x %d (%d), halo %d; top cell %.2f m; start ice area %.2f 10⁶ km², volume %.0f km³, snow %.0f km³",
                   Nx, Npy, Nx, Ny, j0, Npy - j0 - Ny, tx, ty, (Nx ÷ tx) * (Npy ÷ ty), halo[1], Δz,
                   sum(AREA[:, j0+1:j0+Ny] .* A) / 1e12, sum(HEFF[:, j0+1:j0+Ny] .* A) / 1e9,
                   sum(HSNOW[:, j0+1:j0+Ny] .* A) / 1e9)
    return si
end

# the start date the clock counts from, kept with the parent records
const MITICE_START = Ref(DateTime(0))

"""
B-SOSE's ice at date `d` (linear between the 5-day records): on the boundary cells (west column 2, east column
Nx - 1, north row Ny - 1), into the device BoundaryIce, and on the cells beyond them (columns 1 and Nx, row Ny),
straight into the ice state.
"""
function set_mitgcm_boundary!(si::MITgcmIce, d::DateTime)
    MITICE_START[] == DateTime(0) && (MITICE_START[] = d)
    a, w = _bracket(si.parent.dates, d)
    r = si.parent.recs
    rec(k) = (1 - w) .* r[k][a] .+ w .* r[k][a+1]
    H, A, S, U, V = rec(:H), rec(:A), rec(:S), rec(:U), rec(:V)
    j0, Nx, Ny = si.j0, si.Nx, si.Ny
    padv(v) = (P = zeros(length(si.boundary.west.h)); P[j0+1:j0+Ny] .= v; P)
    # the boundary cells; the normal velocity on the face between the boundary cell and the interior (MITgcm puts
    # the same value on both faces of the boundary cell), the along-side velocity on the boundary cell
    for (dst, h, aa, s, u, v) in ((si.boundary.west, padv(H[2, :]), padv(A[2, :]), padv(S[2, :]), padv(U[3, :]), padv(V[2, :])),
                                  (si.boundary.east, padv(H[Nx-1, :]), padv(A[Nx-1, :]), padv(S[Nx-1, :]), padv(U[Nx-1, :]), padv(V[Nx-1, :])),
                                  (si.boundary.north, H[:, Ny-1], A[:, Ny-1], S[:, Ny-1], U[:, Ny-1], V[:, Ny-1]))
        copyto!(dst.h, h); copyto!(dst.a, aa); copyto!(dst.sn, s); copyto!(dst.u, u); copyto!(dst.v, v)
    end
    # beyond them: what the boundary cells' shear and DST3 stencils read. The faces the boundary rules already set
    # (the beyond cell's face shared with the boundary cell) are left to them.
    ice = si.ice
    J = j0+1:j0+Ny
    setv!(A, I, Jr, v) = (dv = similar(A, length(v)); copyto!(dv, v); view(A, I, Jr) .= dv; nothing)   # host -> device slice
    for (i, k) in ((1, 1), (Nx, Nx))                         # west and east beyond columns
        setv!(ice.HEFF, i, J, H[k, :]); setv!(ice.AREA, i, J, A[k, :]); setv!(ice.HSNOW, i, J, S[k, :])
        setv!(ice.vIce, i, J, V[k, :])
    end
    setv!(ice.uIce, 1, J, U[1, :])                            # the west beyond cell's outer face
    Jn = j0 + Ny                                             # the north beyond row
    setv!(ice.HEFF, 1:Nx, Jn, H[:, Ny]); setv!(ice.AREA, 1:Nx, Jn, A[:, Ny]); setv!(ice.HSNOW, 1:Nx, Jn, S[:, Ny])
    setv!(ice.uIce, 1:Nx, Jn, U[:, Ny])
    return nothing
end

# ── the ocean and the atmosphere into the port's arrays ───────────────────────────────────────────────────────────
@kernel function _gather_ocean!(θ, S, uV, vV, eta, T, Sₒ, u, v, η, Nz, j0)
    i, j = @index(Global, NTuple)
    @inbounds begin
        J = j + j0
        θ[i, J] = T[i, j, Nz]; S[i, J] = Sₒ[i, j, Nz]
        uV[i, J] = u[i, j, Nz]; vV[i, J] = v[i, j, Nz]
        eta[i, J] = η[i, j, Nz + 1]
    end
end

@kernel function _gather_atmosphere!(Ta, qa, uw, vw, sw, lw, pr, Tₐ, qₐ, uₐ, vₐ, Jr, Js, SW, LW, ρw, j0)
    i, j = @index(Global, NTuple)
    @inbounds begin
        J = j + j0
        Ta[i, J] = Tₐ[i, j, 1]; qa[i, J] = qₐ[i, j, 1]
        uw[i, J] = uₐ[i, j, 1]; vw[i, J] = vₐ[i, j, 1]
        # NumericalEarth's exchanged radiation state is positive UP (PrescribedRadiation: "the exchanged radiation
        # state uses positive-upward fluxes"), so downwelling is negative there; EXF's swdown, lwdown are positive down
        sw[i, J] = -SW[i, j, 1]; lw[i, J] = -LW[i, j, 1]
        pr[i, J] = (Jr[i, j, 1] + Js[i, j, 1]) / ρw              # kg/m²/s of rain and snow -> m/s (EXF's precip)
    end
end

function gather_mitgcm_forcing!(si::MITgcmIce, cm)
    child = cm.ocean.model.child
    grid = child.grid
    Nz = size(grid, 3)
    f = si.forcing
    T, S = child.tracers.T, child.tracers.S
    u, v = child.velocities.u, child.velocities.v
    η = child.free_surface.displacement
    launch!(architecture(grid), grid, :xy, _gather_ocean!, f.θ, f.S, f.uVel, f.vVel, f.eta,
            T.data, S.data, u.data, v.data, η.data, Nz, si.j0)
    a = cm.interfaces.exchanger.atmosphere.state
    r = cm.interfaces.exchanger.radiation.state
    launch!(architecture(grid), grid, :xy, _gather_atmosphere!, f.Ta, f.qa, f.uwind, f.vwind, f.swdown, f.lwdown,
            f.precip, a.T.data, a.q.data, a.u.data, a.v.data, a.Jʳⁿ.data, a.Jˢⁿ.data, r.ℐꜜˢʷ.data, r.ℐꜜˡʷ.data,
            MITICE_RHO_FRESH, si.j0)
    return nothing
end

# ── the port's state and fluxes into Oceananigans fields ──────────────────────────────────────────────────────────
@kernel function _write_ice_fields!(h, ℵ, hs, uf, vf, Qn, Qs, E, sf, tx, ty, HEFF, AREA, HSNOW, uI, vI,
                                    Qnet, Qsw, EmPmR, sflux, fu, fv, j0)
    i, j = @index(Global, NTuple)
    @inbounds begin
        J = j + j0
        a = AREA[i, J]
        h[i, j, 1] = a > 0 ? HEFF[i, J] / a : zero(a)             # per ice area, as ClimaSeaIce's h (tools read h·ℵ)
        ℵ[i, j, 1] = a
        hs[i, j, 1] = a > 0 ? HSNOW[i, J] / a : zero(a)
        uf[i, j, 1] = uI[i, J]; vf[i, j, 1] = vI[i, J]
        Qn[i, j, 1] = Qnet[i, J]; Qs[i, j, 1] = Qsw[i, J]; E[i, j, 1] = EmPmR[i, J]; sf[i, j, 1] = sflux[i, J]
        tx[i, j, 1] = fu[i, J]; ty[i, j, 1] = fv[i, J]
    end
end

function write_mitgcm_ice_fields!(si::MITgcmIce)
    F = si.fields; s = si.ice; o = si.out
    grid = F.h.grid
    launch!(architecture(grid), grid, :xy, _write_ice_fields!, F.h.data, F.ℵ.data, F.hs.data, F.u.data, F.v.data,
            F.Qnet.data, F.Qsw.data, F.EmPmR.data, F.saltFlux.data, F.taux.data, F.tauy.data,
            s.HEFF, s.AREA, s.HSNOW, s.uIce, s.vIce, o.Qnet, o.Qsw, o.EmPmR, o.saltFlux, o.fu, o.fv, si.j0)
    return nothing
end

# MITgcm's fluxes into NumericalEarth's ocean flux fields. Signs: Qnet, Qsw upward positive (W/m², Qnet includes
# Qsw); EmPmR kg/m²/s out of the ocean; saltFlux g/m²/s out of the ocean; fu, fv N/m² pushing the ocean east/north.
# NumericalEarth: Jᵀ (°C m/s) and Jˢ (g/kg m/s) positive out of the ocean, Jʷ (m/s) positive INTO it, Jᴴ = SST·Jʷ,
# τ kinematic and positive out (an eastward stress on the ocean is a negative flux). The shortwave goes to the
# penetrating radiation when there is one (shortwave_radiative_forcing returns 0 and sets its surface flux).
# The ice-ocean stress is explicit, as in MITgcm (seaice_ocean_stress.F uses the ice velocity and the ocean's
# previous one): NumericalEarth's implicit drag coefficients λ are zero.
@kernel function _mitice_ocean_fluxes!(Jᵀ, Jˢ, Jʷ, Jᴴ, τx, τy, λx, λy, Qnet, Qsw, EmPmR, sflux, fu, fv, θ, j0, grid, pen, props)
    i, j = @index(Global, NTuple)
    kᴺ = size(grid, 3)
    @inbounds begin
        J = j + j0
        ρ₀ = props.reference_density
        c = props.heat_capacity
        inactive = inactive_node(i, j, kᴺ, grid, Center(), Center(), Center())
        Qs = Qsw[i, J]
        Qss = shortwave_radiative_forcing(i, j, grid, pen, Qs, props)
        jw = -EmPmR[i, J] / ρ₀
        Jᵀ[i, j, 1] = ifelse(inactive, zero(Qs), (Qnet[i, J] - Qs + Qss) / (ρ₀ * c))
        Jˢ[i, j, 1] = ifelse(inactive, zero(Qs), sflux[i, J] / ρ₀)
        Jʷ[i, j, 1] = ifelse(inactive, zero(Qs), jw)
        Jᴴ[i, j, 1] = ifelse(inactive, zero(Qs), θ[i, J] * jw)
        τx[i, j, 1] = ifelse(i == 1, zero(Qs), -fu[i, J] / ρ₀)       # face 1 is the open boundary's (and wraps in the port)
        τy[i, j, 1] = ifelse(j == 1, zero(Qs), -fv[i, J] / ρ₀)
        set_implicit_coefficient!(λx, i, j, zero(Qs))
        set_implicit_coefficient!(λy, i, j, zero(Qs))
    end
end

# ── one ice step ──────────────────────────────────────────────────────────────────────────────────────────────────
const MITICE_FIRST = Ref(true)

function mitgcm_ice_step!(si::MITgcmIce, cm, Δt)
    gather_mitgcm_forcing!(si, cm)
    t = cm.clock.time
    set_mitgcm_boundary!(si, MITICE_START[] + Millisecond(round(Int, 1000t)))
    p = i156_parameters(; Δt, Δz_surface = si.Δz, ρ₀ = si.ρ₀, ρ_fresh = MITICE_RHO_FRESH, c_ocean = si.c,
                        heff_max = si.heff_max, cap_heat = si.cap_heat, cap_fresh = si.cap_fresh)
    pd = i156_dynamics(; Δt, ρ₀ = si.ρ₀, sIceLoadFac = 0.0)      # tilt from g·η only (header)
    first_step = MITICE_FIRST[]
    # the first step keeps the ice before the step, after the dynamics and before the thermodynamics (host copies)
    snap() = (HEFF = Array(si.ice.HEFF), AREA = Array(si.ice.AREA), HSNOW = Array(si.ice.HSNOW),
              TICES = Array(si.ice.TICES), uIce = Array(si.ice.uIce), vIce = Array(si.ice.vIce))
    stages = Dict{Symbol, Any}()
    first_step && (stages[:pre] = snap())
    passes = seaice_step!(si.ice, si.forcing, si.out, si.grid, p, pd, si.exf; bufs = si.bufs, boundary = si.boundary,
                          after_dynamics = first_step ? (_ -> (stages[:dyn] = snap())) : nothing,
                          before_thermodynamics = first_step ? (() -> (stages[:mid] = snap())) : nothing)
    si.last_passes = passes
    write_mitgcm_ice_fields!(si)
    MITICE_STEP_CALLS[] += 1
    first_step && (MITICE_FIRST[] = false; report_first_mitgcm_step(si, cm, Δt; p, stages))
    return nothing
end

function report_first_mitgcm_step(si, cm, Δt; p = nothing, stages = Dict{Symbol, Any}())
    j = si.j0+1:si.j0+si.Ny
    H(A) = Array(A)[:, j]
    wet = H(si.grid.adv.maskC) .> 0
    Ta, qa, sw, lw, pr = H(si.forcing.Ta), H(si.forcing.qa), H(si.forcing.swdown), H(si.forcing.lwdown), H(si.forcing.precip)
    θ, Qnet, fu, uw, A = H(si.forcing.θ), H(si.out.Qnet), H(si.out.fu), H(si.forcing.uwind), H(si.ice.AREA)
    @info @sprintf("MITgcm ice, first step (Δt %.0f s): air %.1f to %.1f K, q %.2e to %.2e, SW %.0f to %.0f, LW %.0f to %.0f W/m², precip ≤ %.1e m/s; SST %.2f to %.2f °C",
                   Δt, extrema(Ta[wet])..., extrema(qa[wet])..., extrema(sw[wet])..., extrema(lw[wet])..., maximum(pr[wet]),
                   extrema(θ[wet])...)
    @info @sprintf("MITgcm ice, first step: Qnet %.0f to %.0f W/m² (mean %.0f, + up), LSR sweeps %s",
                   extrema(Qnet[wet])..., sum(Qnet[wet]) / count(wet), string(Int.(first.(si.last_passes))))
    (all(isfinite, Qnet[wet]) && all(isfinite, fu)) || error("the MITgcm ice's first fluxes are not finite")
    (180 < minimum(Ta[wet]) && maximum(Ta[wet]) < 330) || error("the air temperature the MITgcm ice reads is not in K")
    (0 <= minimum(qa[wet]) && maximum(qa[wet]) < 0.05) || error("the specific humidity the MITgcm ice reads is not kg/kg")
    minimum(sw[wet]) >= 0 || error("the downwelling shortwave the MITgcm ice reads is negative: a sign error")
    (50 < minimum(lw[wet]) && maximum(lw[wet]) < 600) || error("the downwelling longwave the MITgcm ice reads is not positive W/m²: a sign error")
    # where the heat goes: open water (EXF alone) and ice-covered cells
    ow, iced = wet .& (A .< 0.01), wet .& (A .>= 0.01)
    m(x, k) = count(k) > 0 ? sum(x[k]) / count(k) : NaN
    @info @sprintf("MITgcm ice, first step: mean Qnet over open water %.0f W/m² (%d cells), under ice %.0f W/m² (%d cells); mean SW %.0f, LW %.0f",
                   m(Qnet, ow), count(ow), m(Qnet, iced), count(iced), m(sw, wet), m(lw, wet))
    # the open-water terms, EXF's bulk formula again on the host from the same inputs: which one is off
    vw, uV, vV = H(si.forcing.vwind), H(si.forcing.uVel), H(si.forcing.vVel)
    ur, vr, qs = H(si.bufs.urel), H(si.bufs.vrel), H(si.out.Qsw)
    r = [exf_open_water(θ[k], Ta[k], qa[k], ur[k], vr[k], sw[k], lw[k], si.exf) for k in findall(ow)]
    g(f) = sum(f, r) / max(length(r), 1)
    ws, wr = hypot.(uw, vw), hypot.(ur, vr)
    @info @sprintf("MITgcm ice, first step, open water: |wind| mean %.1f max %.1f m/s, |wind - ocean| mean %.1f max %.1f, |u_ocean| max %.2f, |v_ocean| max %.2f",
                   m(ws, ow), maximum(ws[ow]), m(wr, ow), maximum(wr[ow]), maximum(abs.(uV[wet])), maximum(abs.(vV[wet])))
    @info @sprintf("MITgcm ice, first step, open water (EXF again, + down for hs, hl): hs %.0f, hl %.0f, lwflux %.0f, swflux %.0f, Qnet %.0f W/m² (the port's: %.0f), τ %.3f N/m²",
                   g(x -> x.hs), g(x -> x.hl), g(x -> x.lwflux), g(x -> x.Qsw), g(x -> x.Qnet), m(Qnet, ow), g(x -> hypot(x.τx, x.τy)))
    kx = findall(ow)[argmax(Qnet[ow])]
    @info @sprintf("MITgcm ice, first step, the largest open-water Qnet %.0f W/m² at (%d, %d): SST %.2f °C, S %.2f, air %.1f K, q %.2e, wind (%.1f, %.1f), ocean (%.2f, %.2f), SW %.0f, LW %.0f, Qsw %.0f",
                   Qnet[kx], Tuple(kx)..., θ[kx], H(si.forcing.S)[kx], Ta[kx], qa[kx], uw[kx], vw[kx], uV[kx], vV[kx], sw[kx], lw[kx], qs[kx])
    if haskey(stages, :mid) && p !== nothing
        pre, dyn, mid = stages[:pre], stages[:dyn], stages[:mid]
        Jr(X) = X[:, j]
        wetf = Array(si.grid.adv.maskC) .> 0
        ice_free_pre = wet .& (Jr(pre.AREA) .< 0.01)
        hp = Jr(pre.HEFF)
        @info @sprintf("MITgcm ice, first step, before it: %d wet cells with AREA < 0.01 hold HEFF > 0 (max %.2e m), %d hold snow; HEFF > 1 mm in %d cells with SST > 2 °C",
                       count(ice_free_pre .& (hp .> 0)), maximum(hp[ice_free_pre]; init = 0.0),
                       count(ice_free_pre .& (Jr(pre.HSNOW) .> 0)), count(wet .& (hp .> 1e-3) .& (θ .> 2)))
        @info @sprintf("MITgcm ice, first step, after the dynamics: max |uIce| %.3f, |vIce| %.3f m/s (before: %.3f, %.3f)",
                       maximum(abs.(dyn.uIce[wetf])), maximum(abs.(dyn.vIce[wetf])),
                       maximum(abs.(pre.uIce[wetf])), maximum(abs.(pre.vIce[wetf])))
        dH = Jr(mid.HEFF) .- hp
        @info @sprintf("MITgcm ice, first step, the advection: HEFF change %.2e to %.2e m, %d cells change by more than 1 mm; HEFF < 0 in %d cells (min %.2e)",
                       extrema(dH[wet])..., count(wet .& (abs.(dH) .> 1e-3)), count(wet .& (Jr(mid.HEFF) .< 0)),
                       minimum(Jr(mid.HEFF)[wet]))
        # the worst open-water cell's thermodynamics again, on the host, from the state the kernel saw
        K = CartesianIndex(kx[1], kx[2] + si.j0)
        Nx = size(mid.uIce, 1)
        ui = 0.5 * (mid.uIce[K] + mid.uIce[mod1(K[1] + 1, Nx), K[2]])
        vi = 0.5 * (mid.vIce[K] + mid.vIce[K[1], K[2] + 1])
        ow1 = exf_open_water(θ[kx], Ta[kx], qa[kx], ur[kx], vr[kx], sw[kx], lw[kx], si.exf)
        atm = (Ta = Ta[kx], qa = qa[kx], u = uw[kx], v = vw[kx], swdown = sw[kx], lwdown = lw[kx], precip = pr[kx],
               runoff = si.forcing.runoff)
        rr = reg_ridge(mid.HEFF[K], mid.AREA[K], mid.HSNOW[K], mid.TICES[K], p)
        t = thermodynamic_step(mid.HEFF[K], mid.AREA[K], mid.HSNOW[K], mid.TICES[K], θ[kx], H(si.forcing.S)[kx],
                               ui, vi, atm, ow1, 1.0, p)
        QI = p.ρ_ice * p.L_fusion
        @info @sprintf("MITgcm ice, first step, that cell: HEFF %.3e -> %.3e -> %.3e m (before, after advection, after), AREA %.3e -> %.3e -> %.3e, snow %.3e -> %.3e; EXF Qnet %.0f",
                       pre.HEFF[K], mid.HEFF[K], t.HEFF, pre.AREA[K], mid.AREA[K], t.AREA, pre.HSNOW[K], mid.HSNOW[K], ow1.Qnet)
        @info @sprintf("MITgcm ice, first step, that cell on the host: Qnet %.0f W/m² (the kernel's %.0f); reg_ridge removes %.3e m ice, %.3e m snow; per step (W/m²): ocean %.0f, air on cover %.0f, air on open %.0f, the ocean's heat %.0f",
                       t.Qnet, Qnet[kx], -rr.dH_neg, -rr.dS_neg, t.SIdHbOCN * QI, t.SIdHbATC * QI, t.SIdHbATO * QI, t.SIaQbOCN * QI)
    end
    # B-SOSE's 5-day ice holds a mm film over nearly all open water (tools/inspect_bsose_ice_start.jl), which the
    # ocean melts in the first step: thousands of W/m² for a 66 s step, yet hundredths of a degree. So the checks are
    # EXF's open-water flux (the forcing's signs) and the top cell's temperature change, not the port's Qnet.
    abs(g(x -> x.Qnet)) < 1500 || error("EXF's open-water Qnet is not plausible: mean $(g(x -> x.Qnet)) W/m²")
    dT = Qnet[wet] .* Δt ./ (si.ρ₀ * si.c * si.Δz)
    @info @sprintf("MITgcm ice, first step: the top cell's temperature change from Qnet %.3f to %.3f K (mean %.4f)",
                   -maximum(dT), -minimum(dT), -sum(dT) / length(dT))
    maximum(abs, dT) < 0.5 || error("the first step changes the top cell's temperature by up to $(maximum(abs, dT)) K")
    # open water: the stress must push the ocean with the wind
    open = wet .& (A .< 0.01) .& (abs.(uw) .> 3)
    if count(open) > 10
        agree = count(sign.(fu[open]) .== sign.(uw[open])) / count(open)
        @info @sprintf("MITgcm ice, first step: open-water stress along the wind in %.0f %% of %d cells", 100agree, count(open))
        agree > 0.9 || error("the open-water stress does not follow the wind: a sign error")
    end
end

# ── NumericalEarth's hooks ────────────────────────────────────────────────────────────────────────────────────────
# the interfaces in the type, as FreezingLimitedOceanTemperature's: NumericalEarth's no-op flux methods for a model
# without sea-ice interfaces (NoSeaIceInterfaceModel) would otherwise be as specific as these, an ambiguity
const MITgcmIceModel = EarthSystemModel{<:Any, <:Any, <:Any, <:MITgcmIce, <:Any, <:NoSeaIceInterface}

ESMs.materialize_sea_ice!(si::MITgcmIce, ocean) = si
ESMs.sea_ice_concentration(si::MITgcmIce) = si.fields.ℵ
ESMs.sea_ice_thickness(si::MITgcmIce) = si.fields.h
ESMs.intercepted_snowfall(::MITgcmIce) = Oceananigans.Fields.ZeroField()
ESMs.reference_density(::MITgcmIce) = 0           # as FreezingLimitedOceanTemperature: no sea-ice properties are built
ESMs.heat_capacity(::MITgcmIce) = 0
ESMs.above_freezing_ocean_temperature!(ocean, grid, ::MITgcmIce) = nothing     # MITgcm does not clamp the ocean
ESMs.interpolate_state!(exchanger, grid, ::MITgcmIce, coupled_model) = nothing
Oceananigans.TimeSteppers.time_step!(::MITgcmIce, Δt) = nothing                    # it steps in update_state!
Oceananigans.prognostic_state(::MITgcmIce) = nothing
Oceananigans.restore_prognostic_state!(si::MITgcmIce, state) = si
Oceananigans.restore_prognostic_state!(si::MITgcmIce, ::Nothing) = si

ICs.ComponentExchanger(::MITgcmIce, grid) = nothing
ICs.default_ai_temperature(::MITgcmIce) = nothing
ICs.ThreeEquationHeatFlux(::MITgcmIce) = nothing
ICs.atmosphere_sea_ice_interface(grid, atmos, ::MITgcmIce, args...) = nothing
ICs.atmosphere_sea_ice_interface(grid, ::Nothing, ::MITgcmIce, args...) = nothing
ICs.sea_ice_ocean_interface(grid, ::MITgcmIce, ocean, flux_formulation; kwargs...) = nothing
ICs.sea_ice_ocean_interface(grid, ::MITgcmIce, ::Nothing, flux_formulation; kwargs...) = nothing
ICs.sea_ice_ocean_interface(grid, ::MITgcmIce, ocean, ::ICs.ThreeEquationHeatFlux; kwargs...) = nothing
ICs.sea_ice_ocean_interface(grid, ::MITgcmIce, ::Nothing, ::ICs.ThreeEquationHeatFlux; kwargs...) = nothing
ICs.net_fluxes(::MITgcmIce) = nothing

# no NumericalEarth fluxes: not over open water, not over ice, no radiation added on top
ICs.compute_atmosphere_ocean_fluxes!(::MITgcmIceModel) = nothing
ICs.compute_atmosphere_sea_ice_fluxes!(::MITgcmIceModel) = nothing
ICs.compute_sea_ice_ocean_fluxes!(::MITgcmIceModel) = nothing
ESMs.apply_air_sea_radiative_fluxes!(::MITgcmIceModel) = nothing
ESMs.apply_air_sea_ice_radiative_fluxes!(::MITgcmIceModel) = nothing

# the ice steps when the coupler's clock has moved past it (update_state!, after the atmosphere is interpolated)
function ESMs.update_net_fluxes!(cm, si::MITgcmIce)
    Δt = cm.clock.time - si.time
    if Δt > 0
        mitgcm_ice_step!(si, cm, Δt)
        si.time = cm.clock.time
    end
    return nothing
end

# and the ocean gets the ice's fluxes (instead of NumericalEarth's assembly)
function ESMs.update_net_fluxes!(cm::MITgcmIceModel, ocean::NestedModelSimulation)
    si = cm.sea_ice
    child = ocean.model.child
    grid = child.grid
    J = cm.interfaces.net_fluxes.ocean
    props = cm.interfaces.ocean_properties
    pen = get_radiative_forcing(child)
    compute_absorption_coefficient!(pen, Time(cm.clock.time))
    o = si.out
    launch!(architecture(grid), grid, :xy, _mitice_ocean_fluxes!, J.T, J.S, J.η, J.freshwater_heat_content, J.u, J.v,
            J.u_coefficient, J.v_coefficient,
            o.Qnet, o.Qsw, o.EmPmR, o.saltFlux, o.fu, o.fv, si.forcing.θ, si.j0, grid, pen, props)
    MITICE_FLUX_CALLS[] += 1
    return nothing
end

"""
    check_mitgcm_sea_ice(coupled_model)

Before the run: every hook this file adds is the method NumericalEarth will call, the ocean's reference density and
heat capacity are the ones the ice was built with, and the coupler has no sea-ice interfaces.
"""
function check_mitgcm_sea_ice(cm)
    si = cm.sea_ice
    si isa MITgcmIce || error("the coupled model's sea ice is not the MITgcm ice")
    cm isa MITgcmIceModel || error("the coupled model has sea-ice interfaces or is not the MITgcm-ice model type")
    props = cm.interfaces.ocean_properties
    (props.reference_density == si.ρ₀ && props.heat_capacity == si.c) ||
        error("the ocean's ρ₀, c ($(props.reference_density), $(props.heat_capacity)) are not the ice's ($(si.ρ₀), $(si.c))")
    isnothing(cm.interfaces.sea_ice_ocean_interface) && isnothing(cm.interfaces.atmosphere_sea_ice_interface) ||
        error("the coupler built sea-ice interfaces for the MITgcm ice")
    here(f, T) = which(f, T).module == @__MODULE__
    for (f, T, name) in ((ICs.compute_atmosphere_ocean_fluxes!, Tuple{typeof(cm)}, "compute_atmosphere_ocean_fluxes!"),
                         (ESMs.apply_air_sea_radiative_fluxes!, Tuple{typeof(cm)}, "apply_air_sea_radiative_fluxes!"),
                         (ESMs.update_net_fluxes!, Tuple{typeof(cm), typeof(cm.ocean)}, "update_net_fluxes! (ocean)"),
                         (ESMs.update_net_fluxes!, Tuple{typeof(cm), typeof(si)}, "update_net_fluxes! (sea ice)"))
        here(f, T) || error("NumericalEarth calls its own $name for this model, not the MITgcm ice's")
    end
    pen = get_radiative_forcing(cm.ocean.model.child)
    @info "MITgcm ice hooks in place; the shortwave $(isnothing(pen) ? "is absorbed in the top cell (no penetrating radiation)" : "penetrates ($(nameof(typeof(pen))))")"
    return nothing
end
