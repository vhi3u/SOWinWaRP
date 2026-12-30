# ==============================================================================================================
# run_reference.jl -- MITgcm checkpoint68u's sea ice, built as B-SOSE built it and run with i156's data.seaice,
# on seven small cases. These are the reference answers the NumericalEarth port (src/MITgcmSeaIce/) is checked
# against, field by field.
#
#     julia tools/mitgcm_reference/run_reference.jl      # then inspect.jl and compare_thermo/_adv/_dyn.jl
#
# Login node: the build is a few minutes of gfortran, and each case is 80 x 42 cells and 1 level and runs in seconds
# to a minute. No GPU, no Slurm job, no account. Run it again and it rebuilds only what is missing; delete
# output/mitgcm_reference/ to start over.
#
# WHAT IS BUILT. MITgcm's own ice-only test, verification/offline_exf_seaice (a zonally periodic channel, 5 km cells,
# one 10 m ocean level whose temperature responds to the fluxes and relaxes to a prescribed SST, no ocean
# dynamics), with two files replaced (tools/mitgcm_reference/code/):
#   SEAICE_OPTIONS.h    B-SOSE's own from sose.ucsd.edu/SO6/SETUP/FWD_BGC/code_bling/ (2022, the same caveat as its
#                       namelists: not certified as i156), with ONE change: SEAICE_ALLOW_CLIPVELS defined. The file
#                       leaves it out, but checkpoint68u refuses to run SEAICE_clipVelocities = .TRUE. without it
#                       (first run, 2026-12-29), so i156's own build had it, and B-SOSE's ice u, v are clipped to
#                       +-0.40 m/s. It also shows the 2022 file is not exactly i156's. Otherwise it keeps LSR with
#                       SEAICE_ZETA_SMOOTHREG and SEAICE_ALLOW_FREEDRIFT, and leaves out EVP, JFNK, Krylov, LSR
#                       zebra/flex and grounding (SEAICE_ALLOW_BOTTOMDRAG).
#   EXF_OPTIONS.h       checkpoint68u's own with ALLOW_BULK_LARGEYEAGER04 defined, as B-SOSE's FWD_BGC file does:
#                       the open-water fluxes the ice sees are Large & Yeager's. B-SOSE also defines
#                       ALLOW_ZENITHANGLE and USE_EXF_INTERPOLATION; the channel has no latitude, no calendar and no
#                       grid to interpolate from, so they stay off.
#   CPP_OPTIONS.h       checkpoint68u's own with SHORTWAVE_HEATING defined, as B-SOSE's: the open-water growth then
#                       leaves out the shortwave that passes the top ocean cell (SEAICE_SWFrac).
#   SEAICE_SIZE.h       checkpoint68u's package default, nITD = 7, which is what B-SOSE builds with (its code_bling
#                       has no SEAICE_SIZE.h). offline_exf_seaice's own sets nITD = 1, and i156's SEAICE_multDim = 7
#                       then writes 7 categories into 1-category arrays: checkpoint68u does not check, the run ends
#                       "normally" with corrupt memory (the 2026-12-29 references: zero air-ice heat flux, SItices 78
#                       or 156 K, SIatmFW -273.15). Added 2026-12-29; inspect.jl now flags impossible SItices.
#   DIAGNOSTICS_SIZE.h  room for 60 fields instead of 20.
# (added 2026-12-29, after the first good run: delete nothing, the script sees code/ is newer and rebuilds.)
# The test's own code/ supplies SIZE.h and packages.conf (exf, seaice, diagnostics; thsice is built but
# not used). Compiler: gfortran with MITgcm's linux_amd64_gfortran options (big-endian I/O). If gfortran is not on
# the PATH the script tries `module load gcc`.
#
# THE SEA ICE: i156's data.seaice, all of it (pasted by the user 2026-12-02), and checkpoint68u defaults for the rest:
#   SEAICE_no_slip F, SEAICE_clipVelocities T (in effect, see above), SEAICEadvScheme 30, SEAICE_drag 0.002,
#   IMAX_TICE 6, SEAICE_salt0 4, LSR_ERROR 1e-5, SEAICEnonLinIterMax 2, SEAICE_waterTurnAngle 17,
#   SEAICE_multDim 7, SEAICEpressReplFac 0, SEAICE_strength 15e3, SEAICE_cStar 15.
#   NOTE i156 does NOT set SEAICE_tempFrz0 / dTempFrz_dS, so its freezing point is the default 0.0901 - 0.0575 S
#   (-1.865 °C at 34), not the FWD_BGC file's constant -1.96.
# THE REST, B-SOSE where it is known (FWD_BGC `data`): deltaT 1200 s, rhoNil 1035, useRealFreshWaterFlux, EXF with
# useRelativeWind; Cp, the bulk constants and emissivities are checkpoint68u defaults. f-plane f0 = -1.3e-4 (65S).
#
# THE CASES (each in output/mitgcm_reference/<case>/):
#   thermo_winter  thermodynamics only, 30 days: air -15 °C (±3 °C across the channel), RH 80 %, SW 30, LW 200 W/m²,
#                  wind (8, -4) m/s, snowfall 1.7 mm/day water; start 0.5 m ice at 90 %, 5 cm snow, an open-water
#                  strip on the north side; SST relaxed (30 days) to -1.80 °C at S 34. Growth, snow, flooding, the 7
#                  thickness classes, open-water growth and lead closing (HO 0.5).
#   thermo_summer  thermodynamics only, 30 days: air +1 °C, RH 90 %, SW 250, LW 300 W/m², wind 6 m/s; start 1 m ice
#                  at 95 %, 20 cm snow; SST relaxed to -1.60 °C. Melt, albedo, the area-loss rule, McPhee heat.
#   dyn            dynamics only, 10 days: winter wind onto the triangular south coast (bathy_3c), 0.5 m ice at 95 %.
#                  LSR, P*, C*, the 17° turning, air drag, advection scheme 30.
#   full           thermodynamics and dynamics, 30 days, winter forcing, triangular coast.
#   adv            advection only, 10 days (added 2026-12-29, stage 2): no thermodynamics, no dynamics, a fixed ice
#                  velocity from uIceFile/vIceFile -- a uniform drift (0.10, -0.05) m/s onto the triangular coast and
#                  the south wall plus an eddy (peak 0.15 m/s) -- moving a patchy pack: 90 % with a 11 x 7 open lead,
#                  thickness varying along the channel, open water in the north rows. Scheme 30 at the edges of
#                  the pack, the lead and the coast, and reg_ridge capping the area where the drift piles ice up.
#   sph            `full` on a SPHERICAL POLAR grid like B-SOSE's (added 2026-12-30, stage 4a): 0.5° in longitude,
#                  Mercator-like rows (delY = 0.5° cos(lat), from 72°S to about 64.5°S), f = 2 Omega sin(lat) with
#                  B-SOSE's rotationPeriod 86164 s, default rSphere 6370 km. The metric terms (tan(lat)/rSphere) and
#                  every grid array (dxC, dxF, dxG, dxV, dyU, rAw, rAs, rAz, ...) differ here, where on the Cartesian
#                  cases they are all one number and the metric terms are zero. The cells are 0.5° (17-19 km)
#                  rather than B-SOSE's 1/6° so the metric terms are 3x larger than B-SOSE's. MITgcm writes its
#                  grid arrays (DXC.data, RAZ.data, ...) into the run folder; compare_dyn.jl reads them.
#   obc            `sph` with OPEN BOUNDARIES on the west (i = 1), east (i = 80) and north (j = 42) sides, the south
#                  a wall, as our nest has them (added 2026-12-30, stage 4b). Built separately (build_obcs/: pkg/obcs
#                  added, code_obcs/OBCS_OPTIONS.h = checkpoint68u's own minus Orlanski and the barotropic balance,
#                  which B-SOSE's file also leaves out; B-SOSE's sea-ice OBCS options: no ice sponge, no
#                  OBCS_UVICE_OLD, no smoothing). Constant boundary ice read through EXF (period 0): ice coming in
#                  from the west (0.9 cover, 0.4-0.8 m, u 0.04-0.12 m/s) and the north (0.4-0.8 cover, 0.4 m, v
#                  -0.08 m/s) and leaving through the east (u 0.10 m/s), varying along each side; boundary THETA
#                  -1.80 °C, SALT 34. B-SOSE never ran this (its only open side is the north at ~30°S, without
#                  ice files): it is how a regional MITgcm nested in B-SOSE treats ice at its sides.
#   full_mom       `full` with the OCEAN MOVING (momStepping TRUE, added 2026-12-30, stage 4d; viscAh 100 m²/s).
#                  MITgcm sets momForcing = momStepping .AND. momForcing (set_parms.F), so in every other case
#                  foFacMom = 0 and oceTAUX/oceTAUY are written as zero: this is the only case that records the stress
#                  the ocean gets ((1 - A) EXF + A ice-ocean drag). The moving ocean also exercises, for the first
#                  time, the wind relative to the ocean (useRelativeWind), the ocean velocity in the ice-ocean drag
#                  and the sea-surface tilt (ETAN != 0). compare_dyn.jl reads ETAN, UVEL, VVEL every step as before.
# OUTPUT per case (MDS .data/.meta, every 6 hours; MITgcm's own names):
#   state.*        snapshots: SIarea SIheff SIhsnow SIuice SIvice SItices THETA SIpress
#   fluxes.*       6-hour means: oceQnet oceQsw oceFWflx oceSflux oceTAUX oceTAUY SIatmQnt SIatmFW SIqnet SIempmr SIsnPrcp
#   budget.*       6-hour means: SIdHbOCN SIdHbATC SIdHbATO SIdHbFLO SIdAbATO SIdAbATC SIdAbOCN SIdSbATC SIdSbOCN
#                  SIaQbOCN SIaQbATC SIaQbATO (growth and area terms by cause)
#   dyn.*          snapshots: SIzeta SIeta SIdelta SIshear SIlsrRe SItaux SItauy SIatmTx SIatmTy
#   ocn.*          dyn and full only, a snapshot EVERY STEP: ETAN UVEL VVEL. The ice dynamics reads the sea surface
#                  height (tilt) and the ocean's top velocity (drag) every step, so compare_dyn.jl feeds the port
#                  the same ones (added 2026-12-29, stage 3; ~60 MB for full).
# The log (output.txt) has the LSR solves (" SEAICE_LSR (ipass= 1) iters,dU,Resid= ...", debugLevel 2) on
# SEAICE_monFreq steps only, so dyn and full set SEAICE_monFreq = deltaT: every solve is logged (only printing;
# SEAICE_RESIDUAL does not touch the solution).
# SNAPSHOT TIMING (pkg/diagnostics, forward_step.F): a snapshot is switched on at the START of the step that
# begins at its time, so the file labelled iteration n holds the state at the end of step n (SIuice, SIheff, ETAN,
# ...) but what the sea ice computes inside step n + 1 (SIzeta, SIeta, SIdelta, SIpress, the stresses).
# plus each case's output.txt (MITgcm's log: a build without MPI writes it to standard output, not STDOUT.0000) and
# its inputs. A case whose log does not end with "Execution ended Normally" stops the script.
#
# ENV
#     MITGCM_DIR   MITgcm checkout to use or create (default ~/MITgcm_c68u, cloned at tag checkpoint68u)
#     OUT          (default output/mitgcm_reference)
#     CASES        comma-separated subset (default all eight)
# ==============================================================================================================

const HERE   = @__DIR__
const REPO   = normpath(joinpath(HERE, "..", ".."))
const ROOT   = expanduser(get(ENV, "MITGCM_DIR", "~/MITgcm_c68u"))
const OUT    = abspath(get(ENV, "OUT", joinpath(REPO, "output", "mitgcm_reference")))
const TAG    = "checkpoint68u"
const ALL_CASES = ["thermo_winter", "thermo_summer", "dyn", "full", "adv", "sph", "obc", "full_mom"]
const CASES  = haskey(ENV, "CASES") ? String.(split(ENV["CASES"], ",")) : ALL_CASES
all(in(ALL_CASES), CASES) || error("CASES must be among $(join(ALL_CASES, ", "))")

# ── grid and forcing constants ────────────────────────────────────────────────────────────────────────────────
const NX, NY = 80, 42
const DT     = 1200.0
const F0     = -1.3e-4
# the sph case's spherical polar grid: 0.5° in longitude, rows of 0.5° cos(lat) from 72°S (Mercator-like, as B-SOSE)
const SPH_DLON, SPH_LAT0, SPH_ROTATION = 0.5, -72.0, 86164.0
function sph_delY()
    lat, d = SPH_LAT0, Float64[]
    for _ in 1:NY
        push!(d, round(SPH_DLON * cosd(lat), digits = 6))
        lat += d[end]
    end
    return d
end
const S_REF  = 34.0
const ATMRHO = 1.2                      # EXF default, used only to turn RH into specific humidity as EXF's own
const CVAP_FAC, CVAP_EXP = 640380.0, 5107.4

# ── 1. MITgcm source ───────────────────────────────────────────────────────────────────────────────────────────
function checkout()
    if isdir(joinpath(ROOT, "pkg", "seaice"))
        tag = strip(read(Cmd(`git describe --tags`; dir = ROOT), String))
        tag == TAG || @warn "$ROOT is at $tag, not $TAG"
        @info "MITgcm: $ROOT ($tag)"
    else
        @info "cloning MITgcm $TAG into $ROOT"
        run(`git clone --depth 1 --branch $TAG https://github.com/MITgcm/MITgcm.git $ROOT`)
    end
end

# gfortran on the PATH, or from `module load gcc` (modules are a shell function, so ask a login shell for its PATH)
function compiler_env()
    env = copy(ENV)
    if Sys.which("gfortran") === nothing
        @info "no gfortran on the PATH; trying `module load gcc`"
        out = read(`bash -lc 'module load gcc >/dev/null 2>&1; echo "$PATH"; echo "${LD_LIBRARY_PATH:-}"'`, String)
        path, ld = (split(out, '\n') .* "")[1:2]
        env["PATH"] = path
        isempty(ld) || (env["LD_LIBRARY_PATH"] = ld)
    end
    fc = Sys.which("gfortran") === nothing ?
         strip(read(setenv(`bash -c 'command -v gfortran || true'`, env), String)) : Sys.which("gfortran")
    isempty(fc) && error("no gfortran, even after `module load gcc`: load a GCC module by hand and run again")
    @info "compiler: $fc"
    return env
end

# ── 2. build ───────────────────────────────────────────────────────────────────────────────────────────────────
function build(env; name = "build", extra = String[])
    bdir = mkpath(joinpath(OUT, name))
    exe = joinpath(bdir, "mitgcmuv")
    code_dirs = vcat(extra, [joinpath(HERE, "code")])
    newest = maximum(mtime(joinpath(d, f)) for d in code_dirs for f in readdir(d))
    if isfile(exe) && mtime(exe) > newest
        @info "built already: $exe"
        return exe
    end
    isfile(exe) && @info "tools/mitgcm_reference/code changed since the last build: rebuilding"
    for f in readdir(bdir)                                     # genmake2 must start from a clean folder
        f == "build.log" || rm(joinpath(bdir, f); recursive = true, force = true)
    end
    mods = join(vcat(code_dirs, [joinpath(ROOT, "verification", "offline_exf_seaice", "code")]), " ")   # first wins
    optfile = joinpath(ROOT, "tools", "build_options", "linux_amd64_gfortran")
    logf = joinpath(bdir, "build.log")
    @info "building in $bdir (log: $logf)"
    open(logf, "w") do io
        for c in (`$(joinpath(ROOT, "tools", "genmake2")) -rootdir $ROOT -mods $mods -of $optfile`,
                  `make depend`, `make -j 4`)
            ok = success(pipeline(setenv(Cmd(c; dir = bdir), env); stdout = io, stderr = io))
            ok || error("build step failed: $c (see $logf)")
        end
    end
    isfile(exe) || error("no executable after make (see $logf)")
    return exe
end

# ── 3. inputs: big-endian Float64 fields, (x, y) in Fortran order ────────────────────────────────────────────
function write_field(dir, name, A)
    size(A) == (NX, NY) || error("$name is $(size(A))")
    open(joinpath(dir, name), "w") do io
        foreach(x -> write(io, hton(Float64(x))), A)
    end
    return name
end

const xc = collect(1:NX) .- (NX + 1) / 2          # gendata.m's x
const yc = collect(1:NY) .- 0.5
field(f) = [f(i, j) for i in 1:NX, j in 1:NY]
# offline_exf_seaice's bathymetry: 100 m everywhere, a wall in the first row; bathy_3c adds the triangular coast
flat_depth()     = field((i, j) -> j == 1 ? 0.0 : -100.0)
triangle_depth() = field((i, j) -> (j == 1 || (abs(xc[i]) + yc[j] < 24 && yc[j] <= NY / 2)) ? 0.0 : -100.0)
humidity(Ta, rh) = rh / 100 * CVAP_FAC * exp(-CVAP_EXP / Ta) / ATMRHO

const FORCING = Dict(
    :winter => (Tair = 273.15 - 15, dT = 3.0, rh = 80, sw = 30.0, lw = 200.0, u = 8.0, v = -4.0,
                precip = 2e-8, sst = -1.80, h0 = 0.5, a0 = 0.90, hs0 = 0.05, open_rows = 6),
    :summer => (Tair = 273.15 + 1, dT = 0.0, rh = 90, sw = 250.0, lw = 300.0, u = 6.0, v = 0.0,
                precip = 0.0, sst = -1.60, h0 = 1.0, a0 = 0.95, hs0 = 0.20, open_rows = 0),
)

# the adv case's ice velocity on the C grid (u on west faces, v on south faces; MITgcm masks it with SIMaskU/V on
# reading): a uniform drift onto the coast plus an eddy of radius R cells centred at (X0, Y0)
const DRIFT, EDDY = (u = 0.10, v = -0.05), (x0 = -20.0, y0 = 28.0, R = 8.0, peak = 0.15)
function eddy(x, y)
    dx, dy = x - EDDY.x0, y - EDDY.y0
    w = EDDY.peak / (EDDY.R / sqrt(2) * exp(-0.5)) * exp(-(dx^2 + dy^2) / EDDY.R^2)   # peak speed at r = R/√2
    return (-w * dy, w * dx)
end
ice_u() = field((i, j) -> DRIFT.u + eddy(xc[i] - 0.5, yc[j])[1])
ice_v() = field((i, j) -> DRIFT.v + eddy(xc[i], yc[j] - 0.5)[2])

# the obc case's boundary values, along each open side (west/east: j = 1..NY; north: i = 1..NX), zero on land
const OBC_SIDES = (west = 1, east = NX, north = NY)
function obc_values(depth)
    wetW, wetE, wetN = depth[1, :] .< 0, depth[NX, :] .< 0, depth[:, NY] .< 0
    jj, ii = collect(1:NY), collect(1:NX)
    aW = 0.9 .* wetW
    aE = 0.85 .* wetE
    aN = (0.6 .+ 0.2 .* sin.(2π .* ii ./ NX)) .* wetN
    return (west = (h = aW .* (0.6 .+ 0.2 .* sin.(2π .* jj ./ NY)), a = aW, sn = 0.06 .* aW,
                    u = (0.08 .+ 0.04 .* cos.(2π .* jj ./ NY)) .* wetW, v = -0.03 .* wetW),
            east = (h = 0.5 .* aE, a = aE, sn = 0.05 .* aE, u = 0.10 .* wetE,
                    v = (-0.02 .+ 0.02 .* sin.(2π .* jj ./ NY)) .* wetE),
            north = (h = 0.4 .* aN, a = aN, sn = 0.04 .* aN, u = 0.06 .* wetN, v = -0.08 .* wetN))
end
const OBC_THETA, OBC_SALT = -1.80, S_REF

function write_line(dir, name, v)
    open(io -> foreach(x -> write(io, hton(Float64(x))), v), joinpath(dir, name), "w")
    return name
end

# data.obcs and its files (OB<side><field>File, read by EXF once: obcs*period = 0)
function obcs_nml(dir, depth)
    V = obc_values(depth)
    io = IOBuffer()
    println(io, " &OBCS_PARM01")
    println(io, " OB_Iwest = $(NY)*$(OBC_SIDES.west),\n OB_Ieast = $(NY)*$(OBC_SIDES.east),\n OB_Jnorth = $(NX)*$(OBC_SIDES.north),")
    println(io, " useOBCSprescribe = .TRUE.,")
    for (side, S, n) in ((:west, "W", NY), (:east, "E", NY), (:north, "N", NX))
        b = V[side]
        for (fld, key) in (("h", :h), ("a", :a), ("sn", :sn), ("uice", :u), ("vice", :v))
            f = write_line(dir, "OB$(S)$(fld).bin", b[key])
            println(io, " OB$(S)$(fld)File = '$f',")
        end
        println(io, " OB$(S)tFile = '$(write_line(dir, "OB$(S)t.bin", fill(OBC_THETA, n)))',")
        println(io, " OB$(S)sFile = '$(write_line(dir, "OB$(S)s.bin", fill(OBC_SALT, n)))',")
    end
    println(io, " &")
    return String(take!(io))
end

function write_inputs(dir, season, depth; drift = false)
    F = FORCING[season]
    Ta = field((i, j) -> F.Tair + F.dT * sin(π * (1 + 2 * xc[i] / NX)))
    area = field((i, j) -> j == 1 ? 0.0 : j > NY - F.open_rows ? 0.0 : F.a0)
    heff, hsnow = F.h0 .* area, F.hs0 .* area
    if drift                                            # a patchy pack: a lead, thickness varying along x
        area = field((i, j) -> (50 <= i <= 60 && 10 <= j <= 16) ? 0.0 : area[i, j])
        heff = field((i, j) -> area[i, j] * (F.h0 + 0.3 * sin(2π * xc[i] / NX)))
        hsnow = field((i, j) -> area[i, j] * F.hs0 * (1 + 0.5 * cos(2π * yc[j] / NY)))
    end
    return (bathy = write_field(dir, "bathy.bin", depth),
            tair = write_field(dir, "tair.bin", Ta),
            qa = write_field(dir, "qa.bin", humidity.(Ta, F.rh)),
            swdown = write_field(dir, "swdown.bin", fill(F.sw, NX, NY)),
            lwdown = write_field(dir, "lwdown.bin", fill(F.lw, NX, NY)),
            uwind = write_field(dir, "uwind.bin", fill(F.u, NX, NY)),
            vwind = write_field(dir, "vwind.bin", fill(F.v, NX, NY)),
            precip = write_field(dir, "precip.bin", fill(F.precip, NX, NY)),
            sst = write_field(dir, "sst.bin", fill(F.sst, NX, NY)),
            area = write_field(dir, "area0.bin", area),
            heff = write_field(dir, "heff0.bin", heff),
            hsnow = write_field(dir, "hsnow0.bin", hsnow),
            uice = drift ? write_field(dir, "uice0.bin", ice_u()) : nothing,
            vice = drift ? write_field(dir, "vice0.bin", ice_v()) : nothing,
            T0 = F.sst)
end

# ── 4. namelists ──────────────────────────────────────────────────────────────────────────────────────────────
coriolis_nml(grid) = grid == :spherical ? " rotationPeriod = $SPH_ROTATION," : " f0 = $F0,\n beta = 0.,"
grid_nml(grid) = grid == :spherical ? """
 usingSphericalPolarGrid = .TRUE.,
 delX = $(NX)*$(SPH_DLON),
 delY = $(join([join(string.(r), ", ") for r in Iterators.partition(sph_delY(), 8)], ",\n       ")),
 xgOrigin = 0.,
 ygOrigin = $(SPH_LAT0),""" : """
 usingCartesianGrid = .TRUE.,
 delX = $(NX)*5.E3,
 delY = $(NY)*5.E3,
 ygOrigin = -110.E3,"""

data_nml(inp, nsteps, grid; mom = false) = """
 &PARM01
 tRef = $(inp.T0),
 sRef = $S_REF,
 no_slip_sides = .FALSE.,
 no_slip_bottom = .TRUE.,
 bottomDragQuadratic = 2.E-3,
 viscAr = 1.E-5,
 viscAh = $(mom ? "100." : "0."),
 rhoNil = 1035.,
 rhoConstFresh = 1000.,
 eosType = 'LINEAR',
 tAlpha = 2.E-4,
 sBeta = 0.,
 staggerTimeStep = .TRUE.,
 tempStepping = .TRUE.,
 tempAdvection = .FALSE.,
 saltStepping = .FALSE.,
 momStepping = $(mom ? ".TRUE." : ".FALSE."),
$(coriolis_nml(grid))
 useJamartWetPoints = .TRUE.,
 rigidLid = .FALSE.,
 implicitFreeSurface = .TRUE.,
 useRealFreshWaterFlux = .TRUE.,
 convertFW2Salt = -1,
 readBinaryPrec = 64,
 writeBinaryPrec = 64,
 useSingleCpuIO = .TRUE.,
 &
 &PARM02
 cg2dMaxIters = 500,
 cg2dTargetResidual = 1.E-12,
 &
 &PARM03
 startTime = 0.,
 deltaT = $DT,
 abEps = 0.1,
 forcing_In_AB = .FALSE.,
 nTimeSteps = $nsteps,
 monitorFreq = 86400.,
 monitorSelect = 2,
 &
 &PARM04
$(grid_nml(grid))
 delR = 10.,
 &
 &PARM05
 bathyFile = '$(inp.bathy)',
 &
"""

exf_nml(inp) = """
 &EXF_NML_01
 useExfCheckRange = .TRUE.,
 useRelativeWind = .TRUE.,
 exf_iprec = 64,
 &
 &EXF_NML_02
 atempperiod = 0.0,
 aqhperiod = 0.0,
 uwindperiod = 0.0,
 vwindperiod = 0.0,
 precipperiod = 0.0,
 swdownperiod = 0.0,
 lwdownperiod = 0.0,
 climsstperiod = 0.0,
 climsstTauRelax = 2592000.,
 atempfile = '$(inp.tair)',
 aqhfile = '$(inp.qa)',
 uwindfile = '$(inp.uwind)',
 vwindfile = '$(inp.vwind)',
 precipfile = '$(inp.precip)',
 swdownfile = '$(inp.swdown)',
 lwdownfile = '$(inp.lwdown)',
 climsstfile = '$(inp.sst)',
 &
 &EXF_NML_03
 &
 &EXF_NML_OBCS
 &
"""

# i156's data.seaice, verbatim apart from its initial-state files, plus the switches each case turns off
seaice_nml(inp; thermo, dynamics) = """
 &SEAICE_PARM01
 SEAICE_no_slip = .FALSE.,
 SEAICE_clipVelocities = .TRUE.,
 SEAICEadvScheme = 30,
 SEAICE_drag = 0.002,
 IMAX_TICE = 6,
 SEAICE_salt0 = 4.0,
 LSR_ERROR = 1.e-5,
 SEAICEnonLinIterMax = 2,
 SEAICE_waterTurnAngle = 17.0,
 SEAICE_multDim = 7,
 SEAICEpressReplFac = 0.,
 SEAICE_strength = 15.0e3,
 SEAICE_cStar = 15.,
 usePW79thermodynamics = $(thermo ? ".TRUE." : ".FALSE."),
$(dynamics ? " SEAICE_monFreq = $DT,\n" : "")
 SEAICEuseDYNAMICS = $(dynamics ? ".TRUE." : ".FALSE."),
 AreaFile = '$(inp.area)',
 HeffFile = '$(inp.heff)',
 HsnowFile = '$(inp.hsnow)',
$(inp.uice === nothing ? "" : " uIceFile = '$(inp.uice)',\n vIceFile = '$(inp.vice)',\n") &
 &SEAICE_PARM02
 &
 &SEAICE_PARM03
 &
"""

const DIAG_LISTS = [
    ("state",  -21600.0, ["SIarea", "SIheff", "SIhsnow", "SIuice", "SIvice", "SItices", "THETA", "SIpress"]),
    ("fluxes",  21600.0, ["oceQnet", "oceQsw", "oceFWflx", "oceSflux", "oceTAUX", "oceTAUY", "SIatmQnt", "SIatmFW",
                          "SIqnet", "SIempmr", "SIsnPrcp"]),
    ("budget",  21600.0, ["SIdHbOCN", "SIdHbATC", "SIdHbATO", "SIdHbFLO", "SIdAbATO", "SIdAbATC", "SIdAbOCN",
                          "SIdSbATC", "SIdSbOCN", "SIaQbOCN", "SIaQbATC", "SIaQbATO"]),
    ("dyn",    -21600.0, ["SIzeta", "SIeta", "SIdelta", "SIshear", "SIlsrRe", "SItaux", "SItauy", "SIatmTx", "SIatmTy"]),
    ("ocn",     -DT,     ["ETAN", "UVEL", "VVEL"]),
]
function diagnostics_nml(dynamics)
    lists = dynamics ? DIAG_LISTS : DIAG_LISTS[1:3]          # dyn and ocn only when the dynamics runs
    io = IOBuffer()
    println(io, " &DIAGNOSTICS_LIST")
    for (n, (name, freq, fields)) in enumerate(lists)
        quoted = join(["'" * rpad(f, 8) * "'" for f in fields], ",")
        println(io, " fields(1:$(length(fields)),$n) = $quoted,")
        println(io, " fileName($n) = '$name',")
        println(io, " frequency($n) = $freq,")
        freq < 0 && println(io, " timePhase($n) = 0.,")
    end
    println(io, " &\n &DIAG_STATIS_PARMS\n &")
    return String(take!(io))
end

pkg_nml(obcs) = " &PACKAGES\n useEXF = .TRUE.,\n useSEAICE = .TRUE.,\n useDiagnostics = .TRUE.,\n" *
                (obcs ? " useOBCS = .TRUE.,\n" : "") * " &\n"
const EEDATA_NML = " &EEPARMS\n nTx = 1,\n nTy = 1,\n &\n"

const CASE_SPEC = Dict(
    "thermo_winter" => (season = :winter, thermo = true,  dynamics = false, days = 30, coast = false, drift = false, grid = :cartesian, obcs = false, mom = false),
    "thermo_summer" => (season = :summer, thermo = true,  dynamics = false, days = 30, coast = false, drift = false, grid = :cartesian, obcs = false, mom = false),
    "dyn"           => (season = :winter, thermo = false, dynamics = true,  days = 10, coast = true,  drift = false, grid = :cartesian, obcs = false, mom = false),
    "full"          => (season = :winter, thermo = true,  dynamics = true,  days = 30, coast = true,  drift = false, grid = :cartesian, obcs = false, mom = false),
    "adv"           => (season = :winter, thermo = false, dynamics = false, days = 10, coast = true,  drift = true,  grid = :cartesian, obcs = false, mom = false),
    "sph"           => (season = :winter, thermo = true,  dynamics = true,  days = 30, coast = true,  drift = false, grid = :spherical, obcs = false, mom = false),
    "obc"           => (season = :winter, thermo = true,  dynamics = true,  days = 30, coast = true,  drift = false, grid = :spherical, obcs = true, mom = false),
    "full_mom"      => (season = :winter, thermo = true,  dynamics = true,  days = 30, coast = true,  drift = false, grid = :cartesian, obcs = false, mom = true),
)

# ── 5. run ─────────────────────────────────────────────────────────────────────────────────────────────────────
function run_case(name, exes, env)
    c = CASE_SPEC[name]
    dir = joinpath(OUT, name)
    isdir(dir) && rm(dir; recursive = true)
    mkpath(dir)
    inp = write_inputs(dir, c.season, c.coast ? triangle_depth() : flat_depth(); c.drift)
    nsteps = round(Int, c.days * 86400 / DT)
    write(joinpath(dir, "data"), data_nml(inp, nsteps, c.grid; c.mom))
    write(joinpath(dir, "data.exf"), exf_nml(inp))
    write(joinpath(dir, "data.seaice"), seaice_nml(inp; c.thermo, c.dynamics))
    write(joinpath(dir, "data.diagnostics"), diagnostics_nml(c.dynamics))
    write(joinpath(dir, "data.pkg"), pkg_nml(c.obcs))
    c.obcs && write(joinpath(dir, "data.obcs"), obcs_nml(dir, c.coast ? triangle_depth() : flat_depth()))
    exe = c.obcs ? exes.obcs : exes.plain
    write(joinpath(dir, "eedata"), EEDATA_NML)
    @info "$name: $(c.days) days, $nsteps steps"
    t = @elapsed ok = success(pipeline(setenv(Cmd(`$exe`; dir), env);
                                       stdout = joinpath(dir, "output.txt"), stderr = joinpath(dir, "error.txt")))
    log = joinpath(dir, "output.txt")
    ended = isfile(log) && occursin("Execution ended Normally", read(log, String))
    (ok && ended) || error("$name did not end normally: see $dir/STDERR.0000 (MITgcm's own error messages), output.txt and error.txt")
    @info "$name: ended normally in $(round(t; digits = 1)) s -> $dir"
end

checkout()
env = compiler_env()
exes = (plain = build(env),
        obcs = any(c -> CASE_SPEC[c].obcs, CASES) ? build(env; name = "build_obcs", extra = [joinpath(HERE, "code_obcs")]) : "")
foreach(c -> run_case(c, exes, env), CASES)
@info "reference cases done: $(join(CASES, ", ")) in $OUT"

# what the cases did (inspect.jl), then the port against them (compare_thermo.jl: thermodynamics; compare_adv.jl:
# advection; compare_dyn.jl: dynamics), each in its own process with the same OUT
for script in ("inspect.jl", "compare_thermo.jl", "compare_adv.jl", "compare_dyn.jl")
    run(addenv(`$(Base.julia_cmd()) --startup-file=no $(joinpath(HERE, script))`, "OUT" => OUT))
end
