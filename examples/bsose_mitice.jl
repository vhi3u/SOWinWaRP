# bsose_mitice.jl -- bsose_num with B-SOSE's own sea ice: the MITgcm checkpoint68u port (src/MITgcmSeaIce, stage 4e
# of the port plan approved 2026-12-29/30) in place of ClimaSeaIce, and MITgcm's EXF bulk formulae in place of every
# NumericalEarth surface flux. Run name mitice_del (cap_fresh false); bsose_mitice was this with the 3 m cap's cut
# given to the ocean as fresh water (cap_fresh true). Judged against bsose_num (same ocean, same i156 ice strength
# P* 15000, C* 15) and B-SOSE.
#
# WHAT CHANGES FROM bsose_num (src/mitgcm_sea_ice_component.jl holds the details):
#   sea ice        ClimaSeaIce + six hooks          -> MITgcm's seaice package as i156 runs it: 7-category growth,
#                  (PR #207 transport, Hibler melt,    surface solve, snow and flooding, LSR dynamics on B-SOSE's 45 x 45
#                  lead closing, 17° turning,          tiles, DST3 advection, ±0.40 m/s clip; every piece checked against
#                  MITgcm ice-ocean heat, SW            MITgcm itself (tools/mitgcm_reference, worst 2e-11)
#                  through ice)
#   ocean fluxes   NumericalEarth's Large-Yeager    -> EXF (Large & Yeager 2004, MITgcm's code) with the wind relative to
#                  over open water; ice fluxes from     the ocean's top level, and the ice's Qnet, EmPmR, saltFlux and
#                  ClimaSeaIce                          stress: what MITgcm hands its ocean inside B-SOSE
#   ice start, open sides   ClimaSeaIce's nesting   -> B-SOSE's 5-day SIheff, SIarea, SIuice, SIvice (snow from the
#                                                       monthly SIhsnow/SIheff ratio), MITgcm's pkg/obcs ice rules
#   albedos        SeaIceAlbedo in the radiation    -> MITgcm's own, inside the ice's surface solve
#   ice thickness  no cap                           -> HEFF cut to 3 m each step (heff_max), as i156's output never
#                                                      exceeds 3.00 m. The cut is deleted (cap_heat, cap_fresh false):
#                                                      i156's budget loses ~3600 km³/yr of ice without fresh water at
#                                                      its 3 m cells. bsose_mitice gave it to the ocean as fresh water
#                                                      and salt. Without a cap the 2026-12-31 run piled 21 m at
#                                                      96-97E and 103E, 65S, where i156 sits at 3.00 m
# KNOWN DIFFERENCES FROM B-SOSE THAT STAY: the ocean (Oceananigans, CATKE, TEOS-10, split RK3); the shortwave's
# penetration profile in the ocean (NumericalEarth's two-colour, not Jerlov's swfrac); the ice tilt from g·η only (our
# ocean feels no ice load); the ice steps with the coupler's previous Δt; the first ocean step has no surface fluxes.
#
# Everything else is bsose_num's (its header in examples/bsose_num.jl): B-SOSE's grid and bathymetry, the monthly
# parent with Flather and a 4-cell relaxation band, parent η without inverse barometer or ice load, Hammond & Jones
# meltwater, centred momentum, biharmonic + Leith, WENO3/upwind3 tracers, biharmonic diffusion, ν_z 1e-5, ivdc,
# ρ₀ 1035, drag 0.002, Δt ≤ 1200 s.
#
# OUTPUT in output/bsose_mitice/: _surface, _free_surface, _surface_fluxes, _sea_ice (daily) and _eke as bsose_num;
# _mitice_fluxes (daily means of MITgcm's Qnet, Qsw, EmPmR, saltFlux, fu, fv, its own signs) in place of
# _sea_ice_fluxes. The diagnostics queue after the run, against B-SOSE and observations.

ENV["HDF5_USE_FILE_LOCKING"] = "FALSE"   # a tool reading the output must not kill the run

using CUDA
using CopernicusClimateDataStore         # an ERA5 backend: the ERA5 constructors need it even when the files exist
using NumericalEarth
using NumericalEarth.DataWrangling: metadata_path, bracketing_dates
using Oceananigans
using Oceananigans.Units
using Oceananigans.Architectures: architecture, on_architecture
using Oceananigans.Diagnostics: NaNChecker
using Oceananigans.TurbulenceClosures: HorizontalScalarDiffusivity, VerticalScalarDiffusivity
using Oceananigans.TurbulenceClosures.TKEBasedVerticalDiffusivities: CATKEVerticalDiffusivity, CATKEMixingLength, CATKEEquation
using Oceananigans.TimeSteppers: VerticallyImplicitTimeDiscretization
using NCDatasets
using Dates, Printf

include(joinpath(@__DIR__, "..", "src", "setup_bsose.jl"))          # BSOSEMonthly, resolve_bsose_filename, load_coord
include(joinpath(@__DIR__, "..", "src", "run_registry.jl"))         # run_dir
include(joinpath(@__DIR__, "..", "src", "run_name_guard.jl"))       # guard_run_name

# ## Settings

const RUN_NAME     = "mitice_del"
const BDIR         = "/storage/scratch1/1/vnguyen480/SOWinWaRP/data"   # B-SOSE monthly, 5-day ice, grid.nc
const ARCH         = GPU()
const start_date   = DateTime(2014, 3, 2, 6)   # a native B-SOSE monthly stamp: the initial state is looked up by date
const end_date     = DateTime(2015, 3, 2, 6)
const Δt_max       = 20minutes                 # B-SOSE deltaT 1200 s, the ice's too
const CFL          = 0.8                       # horizontal Courant number, the ocean's
const output_interval = 1days
const heff_max     = 3.0                       # m: B-SOSE i156's SIheff never exceeds 3.00 m (2013-2024 monthly, 2014 5-day);
                                               # cut as checkpoint64's SEAICE_CAP_HEFF (MAX_HEFF), the excess to the ocean
                                               # as melt water. How i156 caps is asked of the B-SOSE team (2026-12-31).
const cap_heat     = false                     # the cut takes no latent heat from the ocean: checkpoint64's booking
                                               # (true) cooled the 4.2 m top cell 17 K per metre cut, and the
                                               # supercooled water regrew ice that was cut again (-66 °C by day 55)
const cap_fresh    = false                     # the cut is DELETED: no fresh water, salt or heat (mitice_del). B-SOSE i156's
                                               # own budget: ~3600 km³/yr of ice vanishes without fresh water, 88 % in the
                                               # cells that reach 3 m (tools/bsose_ice_closure.jl). true = bsose_mitice,
                                               # whose cut freshened 96-104E and 116E by up to 8 g/kg

let want = (NumericalEarth = v"0.9.5", Oceananigans = v"0.118.3"),
    have = (NumericalEarth = pkgversion(NumericalEarth), Oceananigans = pkgversion(Oceananigans))
    have == want || error("this run needs $want, the checkout loads $have")
end
CUDA.functional() || error("CUDA is not functional on this node")
guard_run_name(RUN_NAME)
const RUN_OUTPUT = mkpath(run_dir(RUN_NAME))
@info "$RUN_NAME: $start_date to $end_date"

# ## Grid and bathymetry: B-SOSE's

include(joinpath(@__DIR__, "..", "src", "bsose_nest_grid.jl"))
g = bsose_nest_grid(BDIR, ARCH; longitude = (90.0, 150.0), south = -70.0, north = -45.0)
const Nx, Ny, Nz = g.Nx, g.Ny, g.Nz
wet = g.zb .< 0

# ## Ocean, nested in B-SOSE monthly: bsose_num's

include(joinpath(@__DIR__, "..", "src", "parent_eta.jl"))
set_parent_eta_correction!(start_date, end_date; bdir = BDIR, era5_dir = so_data_path("era5"),
                           λc = g.λc, φc_halo = g.halo_φc(ETA_HALO), wet, rows = g.rows)

include(joinpath(@__DIR__, "..", "src", "coastal_freshwater.jl"))
coastal_freshwater = coastal_freshwater_forcing("coastal_freshwater_hj_bsgrid.nc", g.bottom;
                                                λ₁ = 90.0, φ₁ = g.φf[1], scaling = 6, arch = ARCH, φ_faces = g.φf)

include(joinpath(@__DIR__, "..", "src", "mitgcm_biharmonic_leith.jl"))
closure = (CATKEVerticalDiffusivity(VerticallyImplicitTimeDiscretization(), Float64;
                                    mixing_length = CATKEMixingLength(Cᵇ = 0.01),
                                    turbulent_kinetic_energy_equation = CATKEEquation(Cᵂϵ = 1.0)),
           mitgcm_biharmonic_closure(; viscA4 = 1e8, viscC4Leith = 2, viscC4LeithD = 2, viscA4GridMax = 1.0,
                                       diffK4 = 1e8, Δt = Float64(Δt_max)),
           VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(); ν = 1e-5, κ = 1e-5),
           ConvectiveAdjustmentVerticalDiffusivity(VerticallyImplicitTimeDiscretization(); convective_κz = 10.0))

momentum_advection = VectorInvariant()
tracer_advection   = FluxFormAdvection(WENO(order = 3), WENO(order = 3),
                                       UpwindBiased(order = 3, time_discretization = AdaptiveVerticallyImplicitDiscretization(cfl = 0.5)))

dataset = BSOSEMonthly(dir = BDIR, iteration = 156)
ocean = nested_ocean_simulation(g.grid, dataset;
                                dates = (start_date, end_date), dir = BDIR,
                                parent_time_indices_in_memory = length(bracketing_dates(dataset, :temperature, (start_date, end_date))),
                                parent_includes_inverse_barometer = false,      # src/parent_eta.jl added it back
                                relaxation_width = 4, bathymetry_blend_width = 2,
                                forcing = coastal_freshwater, closure, Δt = 1minutes,
                                momentum_advection, tracer_advection,
                                reference_density = 1035, gravitational_acceleration = 9.81,   # rhonil, gravity
                                bottom_drag_coefficient = 0.002,                                 # bottomDragQuadratic
                                free_surface = SplitExplicitFreeSurface(g.grid; cfl = 0.7, fixed_Δt = Δt_max))
child = ocean.model.child

# The coupler finds the penetrating shortwave through get_radiative_forcing; forward it to the child if the package doesn't
if Base.unwrap_unionall(which(NumericalEarth.Oceans.get_radiative_forcing, (NumericalEarth.NestedModel,)).sig).parameters[2] === Any
    NumericalEarth.Oceans.get_radiative_forcing(nm::NumericalEarth.NestedModel) = NumericalEarth.Oceans.get_radiative_forcing(nm.child)
end

# ## Sea ice: MITgcm's, from B-SOSE's 5-day ice

include(joinpath(@__DIR__, "..", "src", "mitgcm_sea_ice_component.jl"))
sea_ice = mitgcm_sea_ice(child, g, start_date, end_date; bdir = BDIR,
                         reference_density = NumericalEarth.EarthSystemModels.reference_density(ocean),
                         heat_capacity = NumericalEarth.EarthSystemModels.heat_capacity(ocean), heff_max, cap_heat,
                         cap_fresh)

# ## Atmosphere and the coupled model
#
# ERA5 as bsose_num. The radiation hands the ice its downwelling shortwave and longwave only: the ice's surface solve
# and EXF apply MITgcm's albedos (ocean 0.1) and emissivities, so the radiation's surface properties are never used.

era5 = (; dataset = ERA5YearlySingleLevel(), start_date = start_date - Hour(1), end_date = end_date + Hour(1),
          region = BoundingBox(longitude = (89.0, 151.0), latitude = (-71.0, -44.0)),   # the downloaded files' box (in their names)
          dir = so_data_path("era5"))
missing_era5 = [p for name in (:eastward_velocity, :northward_velocity, :temperature, :dewpoint_temperature,
                               :mean_sea_level_pressure, :total_precipitation, :snowfall,
                               :downwelling_shortwave_radiation, :downwelling_longwave_radiation)
                for p in unique(metadata_path(Metadata(name; era5...))) if !isfile(p)]
isempty(missing_era5) || error("missing ERA5 files (tools/download_era5_ncar.jl):\n  " * join(missing_era5, "\n  "))
atmosphere = ERA5PrescribedAtmosphere(ARCH; era5..., pressure = :mean_sea_level_pressure)
radiation  = ERA5PrescribedRadiation(ARCH; era5..., ocean_surface = SurfaceRadiationProperties(0.1, 0.97))

coupled_model = OceanSeaIceModel(ocean, sea_ice; atmosphere, radiation)
check_mitgcm_sea_ice(coupled_model)

NumericalEarth.Oceans.get_radiative_forcing(coupled_model.ocean) isa NumericalEarth.Oceans.TwoColorRadiation ||
    error("the coupler does not see the child's penetrating shortwave")
isnothing(NumericalEarth.Oceans.forcing_barotropic_potential(ocean.model)) && error("the child feels no atmospheric pressure")

# ## Simulation
#
# The wizard holds the ocean's Courant number at CFL, never above 1200 s. The ice needs no limit of its own: its
# momentum solve is implicit and its velocity clipped at 0.40 m/s, a Courant number of 0.08 at 1200 s on 6 km cells.
# A NaN stops the run, and so does an ice thickness HEFF above 50 m.

simulation = Simulation(coupled_model; Δt = 1minutes, stop_time = Dates.value(end_date - start_date) / 1000)

ocean_timescale() = Oceananigans.Advection.cell_advection_timescale(child.grid,
                        (child.velocities.u, child.velocities.v, child.velocities.w))
wizard = TimeStepWizard(; cfl = CFL, max_change = 1.1, max_Δt = Δt_max, min_Δt = 1,
                        cell_advection_timescale = _ -> ocean_timescale())
simulation.callbacks[:wizard] = Callback(wizard, IterationInterval(10))
simulation.callbacks[:nan_checker] =
    Callback(NaNChecker(fields = merge(child.velocities, child.tracers,
                                       (; h = sea_ice.fields.h, ℵ = sea_ice.fields.ℵ, Qnet = sea_ice.fields.Qnet)),
                        erroring = true), IterationInterval(1))

ice_volume() = maximum(sea_ice.ice.HEFF)
function check_ice_volume(sim)
    v = ice_volume()
    v > 50 && error(@sprintf("ice thickness HEFF %.1f m on day %.1f: the ice is blowing up", v, time(sim) / 86400))
end
simulation.callbacks[:ice_volume] = Callback(check_ice_volume, IterationInterval(10))

# Once, after the first steps: the ice stepped, and its fluxes reached the ocean, every step
const HOOKS_CHECKED = Ref(false)
function check_hooks(sim)
    (HOOKS_CHECKED[] || iteration(sim) < 10) && return nothing
    n = iteration(sim)
    MITICE_STEP_CALLS[] >= n || error("the MITgcm ice stepped $(MITICE_STEP_CALLS[]) times in $n coupler steps")
    MITICE_FLUX_CALLS[] >= n || error("the MITgcm ice's fluxes reached the ocean $(MITICE_FLUX_CALLS[]) times in $n steps")
    HOOKS_CHECKED[] = true
    @info "hooks ran: $(MITICE_STEP_CALLS[]) ice steps, $(MITICE_FLUX_CALLS[]) flux writes in $n coupler steps"
end
simulation.callbacks[:hooks] = Callback(check_hooks, IterationInterval(10))

top_level(f) = Array(view(interior(f), :, :, size(interior(f), 3)))
const AREAS = repeat(permutedims(g.areas), Nx)
wall_time = Ref(time_ns())
function progress(sim)
    T, S = top_level(child.tracers.T), top_level(child.tracers.S)
    ℵ, h = Array(interior(sea_ice.fields.ℵ, :, :, 1)), Array(interior(sea_ice.fields.h, :, :, 1))
    sweeps = isempty(sea_ice.last_passes) ? 0 : Int(maximum(first.(sea_ice.last_passes)))
    # the ice the cap cut since the last line (nest rows only), and where the coldest surface water is
    cut = Array(sea_ice.out.cut)[:, sea_ice.j0+1:sea_ice.j0+sea_ice.Ny]
    fill!(sea_ice.out.cut, 0)
    Tmin, Imin = findmin(ifelse.(wet, T, Inf))
    @info @sprintf("day %.1f, iter %d, Δt %.1f min | surface T (%.2f, %.2f), S (%.2f, %.2f) | coldest at %.2fE %.2fS | max |u| %.2f m/s | ice %.2f 10⁶ km², %.0f km³, max HEFF %.2f m, cap cut %.2f km³ in %d cells | LSR sweeps ≤ %d | wall %s",
                   time(sim) / 86400, iteration(sim), sim.Δt / 60, extrema(T[wet])..., extrema(S[wet])...,
                   g.λc[Imin[1]], -g.φc[Imin[2]],
                   maximum(abs, child.velocities.u), sum(ℵ .* AREAS) / 1e12, sum(h .* ℵ .* AREAS) / 1e9, ice_volume(),
                   sum(cut .* AREAS) / 1e9, count(>(0), cut), sweeps, prettytime(1e-9 * (time_ns() - wall_time[])))
    wall_time[] = time_ns()
end
simulation.callbacks[:progress] = Callback(progress, TimeInterval(output_interval))

# ## Output
#   _surface         u, v, T, S at the top level, daily
#   _free_surface    η, daily
#   _surface_fluxes  the fluxes into the ocean, daily means: heat (°C m/s) and ice salt (g/kg m/s), + out of the ocean;
#                    freshwater (m/s, + into the ocean); shortwave (W/m², MITgcm's Qsw: negative down). Not Hammond & Jones.
#   _eke             30-day means of u, v, T, S, uu, vv at cell centres, full depth
#   _sea_ice         h (per ice area), ℵ, hs (per ice area), ice u and v, daily
#   _mitice_fluxes   MITgcm's own fluxes, daily means, its signs: Qnet, Qsw W/m² + up (Qnet includes Qsw); EmPmR
#                    kg/m²/s + out of the ocean; saltFlux g/m²/s + out; taux, tauy N/m² on the ocean, + east/north

u, v, w = child.velocities
T, S = child.tracers.T, child.tracers.S
run_metadata = Dict("run_name" => RUN_NAME, "start_date" => string(start_date), "end_date" => string(end_date),
                "dataset" => "BSOSE", "setup" => "examples/bsose_mitice.jl", "grid" => "B-SOSE i156 cells (Mercator latitudes)",
                "sea_ice" => "MITgcm checkpoint68u seaice + exf port (src/MITgcmSeaIce)",
                "boundaries" => "one-way nest in B-SOSE (NumericalEarth nested_ocean_simulation), parent eta with its inverse barometer and sea-ice load added back (src/parent_eta.jl); the child forced by ERA5 sea-level pressure")
writer(model, outputs, kind; schedule = TimeInterval(output_interval), extra = Dict(), kw...) =
    NetCDFWriter(model, outputs; filename = joinpath(RUN_OUTPUT, "$(RUN_NAME)_$(kind).nc"), schedule,
                 global_attributes = merge(run_metadata, extra), overwrite_files = true, kw...)
daily_mean = AveragedTimeInterval(output_interval, window = output_interval)

ocean.output_writers[:surface] = writer(child, (; u, v, T, S), "surface"; indices = (:, :, Nz))

# η sits at (Center, Center, Face) on k = Nz + 1, which NetCDFWriter cannot write: read the top face directly
@inline surface_displacement(i, j, k, grid, η) = @inbounds η[i, j, grid.Nz + 1]
η = Field(KernelFunctionOperation{Center, Center, Nothing}(surface_displacement, child.grid, child.free_surface.displacement.data))
ocean.output_writers[:free_surface] = writer(child, (; η), "free_surface")

fluxes = coupled_model.interfaces.net_fluxes.ocean
F = sea_ice.fields
ocean.output_writers[:surface_fluxes] =
    writer(child, (; heat_flux = fluxes.T, ice_salt_flux = fluxes.S, freshwater_flux = fluxes.η, shortwave = F.Qsw),
           "surface_fluxes"; schedule = daily_mean, extra = Dict("averaging_window_seconds" => Float64(output_interval),
                                                                   "shortwave_in_heat_flux" => "no"))   # penetrating SW (asserted above)

u_cc, v_cc = (@at (Center, Center, Center) u), (@at (Center, Center, Center) v)
ocean.output_writers[:eke] =
    writer(child, (; u = u_cc, v = v_cc, T, S, uu = u_cc^2, vv = v_cc^2), "eke";
           schedule = AveragedTimeInterval(30days, window = 30days, stride = 1),
           extra = Dict("averaging_window_seconds" => Float64(30days), "moment_location" => "Center, Center, Center",
                        "eke_recipe" => "EKE = 0.5*((uu - u^2) + (vv - v^2))"))

ocean.output_writers[:sea_ice] = writer(child, (; h = F.h, ℵ = F.ℵ, hs = F.hs, u = F.u, v = F.v), "sea_ice")

ocean.output_writers[:mitice_fluxes] =
    writer(child, (; Qnet = F.Qnet, Qsw = F.Qsw, EmPmR = F.EmPmR, saltFlux = F.saltFlux, taux = F.taux, tauy = F.tauy),
           "mitice_fluxes"; schedule = daily_mean,
           extra = Dict("flux_convention" => "MITgcm: Qnet, Qsw W/m2 positive UP (Qnet includes Qsw); EmPmR kg/m2/s and saltFlux g/m2/s positive OUT of the ocean; taux, tauy N/m2 on the ocean, positive east/north (oceTAUX/Y)",
                        "averaging_window_seconds" => Float64(output_interval)))

# ## Run

run!(simulation)

include(joinpath(@__DIR__, "..", "src", "submit_diagnostics.jl"))
submit_diagnostics(RUN_NAME)          # against B-SOSE and observations (tools/run_diagnostics.jl)
