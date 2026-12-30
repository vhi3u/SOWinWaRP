# bsose_num_p27.jl -- bsose_num with bsose_mwe's ice strength (P* 27500, C* 20, replacement pressure). Run name
# bsose_num_p27. Judged against bsose_num: the only difference.
#
# WHY. bsose_num's 70-65S ice is 1.9x B-SOSE's in September (bsose_mwe 1.5x), and its 97E pile reached 27 m. The
# gap to bsose_mwe opens Jun-Nov and holds through summer, and the ice there drifts north more slowly: ice that
# stays and piles, as in cpl_rheo2. In cpl_rheo2 the same strength change left the ocean surface unchanged. This arm
# measures what the strength alone does in bsose_num, ice AND coastal T/S, before deciding which strength the
# MITgcm sea-ice port is compared against. Everything else, numerics included, is bsose_num's.
#
# bsose_num's header follows, unchanged except for the run name:
#
# SOWinWaRP (90-150E, 70-45S) on B-SOSE i156's own cells, one-way nested in B-SOSE monthly: Oceananigans ocean,
# ClimaSeaIce sea ice, ERA5 atmosphere. One year, 2014-03-02 to 2015-03-02. Judged against B-SOSE and bsose_mwe.
#
# WHAT CHANGES FROM bsose_mwe, all at once (sources: the B-SOSE team's FWD_BGC `data`, sose.ucsd.edu/SO6/SETUP/FWD_BGC,
# 2022, not certified as i156; i156's own data.seaice and data.ggl90; MITgcm checkpoint68u defaults):
#   momentum advection   WENO vector invariant           -> centred vector invariant (selectVortScheme 3, highOrderVorticity F)
#   horizontal viscosity Laplacian 10 m²/s               -> biharmonic 1e8 + biharmonic Leith 2/2, capped (src/mitgcm_biharmonic_leith.jl)
#   tracer advection     WENO order 7                    -> WENO 3 horizontally (for DST3 flux-limited, scheme 33), 3rd-order
#                                                           upwind vertically, implicit where the vertical CFL > 0.5
#   horizontal diffusion Laplacian 10 m²/s               -> biharmonic 1e8 m⁴/s (diffK4T/S)
#   vertical viscosity   1e-3 m²/s                       -> 1e-5 (viscAz); diffusivity 1e-5 unchanged
#   convection           CATKE only                      -> plus implicit convective diffusivity 10 m²/s (ivdc_kappa)
#   reference density    1020, g 9.80665                 -> 1035 (rhonil), 9.81
#   bottom drag          quadratic 0.003                 -> 0.002 (bottomDragQuadratic)
#   time step            ≤ 30 min                        -> ≤ 20 min (deltaT 1200 s)
#   ice freezing point   -0.0542 S                       -> -0.0573 S: -1.95 to -1.97 °C at 34.0-34.4 (SEAICE_tempFrz0 -1.96,
#                                                           dTempFrz_dS 0). Linear, not constant: ClimaSeaIce reads the same
#                                                           liquidus at the ice's 4 g/kg for the top surface, NumericalEarth
#                                                           caps the skin at its freshwater value, both stay ~0 °C as in MITgcm
#   ice strength         P* 27500, C* 20, replacement    -> P* 15000, C* 15, no replacement pressure (i156)
#   ice and snow         ρ 900, k 2                      -> ρ 910, k 2.1656 (MITgcm defaults)
#   albedo, emissivity   ice and snow 0.7, ε 1; ocean    -> dry/wet ice 0.75/0.66, dry/wet snow 0.84/0.70 over 0.15 m of snow,
#                        0.05                               ε 0.95; ocean 0.1 (exf_albedo default)
# NOT MATCHED: GGL90 (CATKE stays), JMD95Z (TEOS-10 stays), MITgcm's LSR ice solver and 7-category growth, DST3's exact
# limiter and its multidimensional splitting, AB3 time stepping (split RK3 stays), the boundaries (monthly B-SOSE).
#
# Everything below that is not listed above is bsose_mwe's:
#
# The physics of cpl_mitlead (examples/cpl_mitlead.jl holds the full history) on B-SOSE's grid, except: free-slip ice
# coasts (NumericalEarth's default) and no B-SOSE snow (the ice starts snowless). Each piece below was either a wrong input reaching the nest or
# a MITgcm code path that ClimaSeaIce / NumericalEarth lack, and each moved a headline number:
#   B-SOSE's grid and bathymetry, cell for cell        src/bsose_nest_grid.jl
#   parent η without inverse barometer and ice load     src/parent_eta.jl
#   B-SOSE ice at the start and at the open sides       src/nest_sea_ice.jl
#   PR #207 ice transport                               src/clima_sea_ice_pr207.jl
#   Hibler melt rule, MITgcm lead closing               src/clima_sea_ice_hibler_melt.jl, src/clima_sea_ice_lead_closing.jl
#   17° ice-ocean turning                               src/ice_ocean_turning.jl
#   B-SOSE's ice-ocean heat flux                        src/mitgcm_ice_ocean_heat.jl
#   shortwave through bare ice                          src/ice_shortwave_transmission.jl
# and B-SOSE's own forcing choices: Large & Yeager bulk formulae over open water, CATKE (for GGL90) with B-SOSE's
# background mixing, Hammond & Jones meltwater (which B-SOSE prescribes). Before the first run, on the login node:
#     julia --project=. tools/hammond_jones_freshwater.jl bsose
#
# OUTPUT in output/bsose_num_p27/: _surface, _free_surface, _surface_fluxes, _sea_ice, _sea_ice_fluxes (daily) and _eke
# (30-day full-depth means of u, v, T, S). The diagnostics queue after the run, against B-SOSE and observations.

ENV["HDF5_USE_FILE_LOCKING"] = "FALSE"   # a tool reading the output must not kill the run

using CUDA
using CopernicusClimateDataStore         # an ERA5 backend: the ERA5 constructors need it even when the files exist
using NumericalEarth
using NumericalEarth.DataWrangling: metadata_path, bracketing_dates
using NumericalEarth.EarthSystemModels.InterfaceComputations: LargeYeagerTransferCoefficients
using NumericalEarth.SeaIces.ClimaSeaIce: IncrementalRemapping, SeaIceThermodynamics
using NumericalEarth.SeaIces.ClimaSeaIce.Rheologies: ElastoViscoPlasticRheology, IceStrength   # IceStrength is not exported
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

const RUN_NAME     = "bsose_num_p27"
const BDIR         = "/storage/scratch1/1/vnguyen480/SOWinWaRP/data"   # B-SOSE monthly, 5-day ice, grid.nc
const ARCH         = GPU()
const start_date   = DateTime(2014, 3, 2, 6)   # a native B-SOSE monthly stamp: the initial state is looked up by date
const end_date     = DateTime(2015, 3, 2, 6)
const Δt_max       = 20minutes                 # B-SOSE deltaT 1200 s; sets the barotropic substeps and the viscosity cap
const CFL          = 0.8                       # horizontal Courant number, ocean and ice
const output_interval = 1days

let want = (NumericalEarth = v"0.9.5", Oceananigans = v"0.118.3", ClimaSeaIce = v"0.7.4"),
    have = (NumericalEarth = pkgversion(NumericalEarth), Oceananigans = pkgversion(Oceananigans),
            ClimaSeaIce = pkgversion(NumericalEarth.SeaIces.ClimaSeaIce))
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

# ## Ocean, nested in B-SOSE monthly
#
# Open sides W, E, N: Flather on the depth-mean normal flow, and a 4-cell band relaxing T, S and the baroclinic u, v to
# B-SOSE at a 1/6-hour rate. The band widths are given in cells: NumericalEarth's defaults count cells of the finest
# spacing (0.057° at 70S here) and would be 12 and 6. CATKE with B-SOSE's backgrounds (viscAz 1e-5, diffKz 1e-5), its
# convective diffusivity (ivdc_kappa 10) and its biharmonic horizontal closure; B-SOSE's advection schemes.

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

# MITgcm: vectorInvariantMomentum, selectVortScheme 3, highOrderVorticity F (centred); tempAdvScheme 33 (DST3 flux
# limited) horizontally, tempVertAdvScheme 3 (3rd-order upwind) with tempImplVertAdv vertically.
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

# ## Sea ice, nested in B-SOSE's 5-day ice

include(joinpath(@__DIR__, "..", "src", "nest_sea_ice.jl"))
include(joinpath(@__DIR__, "..", "src", "clima_sea_ice_pr207.jl"))
include(joinpath(@__DIR__, "..", "src", "clima_sea_ice_hibler_melt.jl"))
const LEAD_CLOSING = :open_water
include(joinpath(@__DIR__, "..", "src", "clima_sea_ice_lead_closing.jl"))
include(joinpath(@__DIR__, "..", "src", "ice_ocean_turning.jl"))

parent_ice = bsose_parent_ice(child.grid, start_date, end_date; bdir = BDIR, λc = g.λc, φc = g.φc, wet)
# THE ONE CHANGE FROM bsose_num: bsose_mwe's ice strength, ClimaSeaIce's default (P* 27500, C* 20, replacement
# pressure), as sea_ice_dynamics builds it when no rheology is given. bsose_num has i156's 15e3 / 15 / no replacement.
# SEAICE_tempFrz0 -1.96 with dTempFrz_dS 0 (see the header for the slope); SEAICE_rhoIce 910 and SEAICE_iceConduct
# 2.1656 are MITgcm defaults, kept from bsose_num.
const ICE_DENSITY = 910.0
ice_rheology = ElastoViscoPlasticRheology()
ice_liquidus = SeaIceThermodynamics.LinearLiquidus(Float64; freshwater_melting_temperature = 0, salinity_slope = 1.96 / 34.2,
                                                  depth_slope = 0)
sea_ice = nested_sea_ice_simulation(ocean, parent_ice; advection = IncrementalRemapping(),
                                    dynamics = turned_ice_dynamics(child.grid, ocean; angle = 17.0, rheology = ice_rheology),
                                    sea_ice_density = ICE_DENSITY, conductivity = 2.1656,
                                    phase_transitions = SeaIceThermodynamics.PhaseTransitions(Float64; heat_capacity = 2100,
                                                                                             density = ICE_DENSITY,
                                                                                             liquidus = ice_liquidus))
let pt = sea_ice.model.phase_transitions
    Tf(S) = SeaIceThermodynamics.melting_temperature(pt.liquidus, S)
    @info @sprintf("sea ice: P* %.0f, C* %.0f, %s; ρ %.0f; freezing %.3f / %.3f °C at S 34.0 / 34.4, %.3f °C at the ice's 4 g/kg",
                   ice_rheology.ice_compressive_strength, ice_rheology.ice_compaction_hardening,
                   nameof(typeof(ice_rheology.pressure_formulation)), pt.density, Tf(34.0), Tf(34.4), Tf(4.0))
end

let h = Array(interior(sea_ice.model.ice_thickness)), ℵ = Array(interior(sea_ice.model.ice_concentration))
    ℵ .= clamp.(ℵ, 0, 1); h .= max.(h, 0)
    no_ice = (h .== 0) .| (ℵ .== 0)
    h[no_ice] .= 0; ℵ[no_ice] .= 0
    set!(sea_ice.model, h = h, ℵ = ℵ)
    A = repeat(permutedims(g.areas), Nx)
    @info @sprintf("sea ice from B-SOSE: area %.2f 10⁶ km², volume %.0f km³", sum(ℵ[:, :, 1] .* A) / 1e12,
                   sum(h[:, :, 1] .* ℵ[:, :, 1] .* A) / 1e9)
end

# ## Atmosphere and the coupled model

era5 = (; dataset = ERA5YearlySingleLevel(), start_date = start_date - Hour(1), end_date = end_date + Hour(1),
          region = BoundingBox(longitude = (89.0, 151.0), latitude = (-71.0, -44.0)),   # the downloaded files' box (in their names)
          dir = so_data_path("era5"))
missing_era5 = [p for name in (:eastward_velocity, :northward_velocity, :temperature, :dewpoint_temperature,
                               :mean_sea_level_pressure, :total_precipitation, :snowfall,
                               :downwelling_shortwave_radiation, :downwelling_longwave_radiation)
                for p in unique(metadata_path(Metadata(name; era5...))) if !isfile(p)]
isempty(missing_era5) || error("missing ERA5 files (tools/download_era5_ncar.jl):\n  " * join(missing_era5, "\n  "))
atmosphere = ERA5PrescribedAtmosphere(ARCH; era5..., pressure = :mean_sea_level_pressure)
# MITgcm seaice_solve4temp.F: dry albedos below -0.001 °C (SEAICE_wetAlbTemp), wet at melting; snow albedo above
# SEAICE_snowThick 0.15 m, linear in snow depth below it; no thin-ice ramp. Emissivity 0.95 on ice and snow, the
# ocean 0.97 with exf_albedo 0.1 (EXF defaults; data.exf sets neither).
ice_albedo = SeaIceAlbedo(sea_ice.model.ice_thickness, sea_ice.model.snow_thickness,
                          sea_ice.model.snow_thermodynamics.top_surface_temperature;
                          ice_albedo = 0.75, ice_melt_reduction = 0.75 - 0.66,
                          snow_albedo = 0.84, snow_melt_reduction = 0.84 - 0.70,
                          melting_temperature = 0.0, temperature_range = 1e-3,
                          ocean_albedo = 0.1, minimum_ice_thickness = 1e-3, minimum_snow_depth = 0.15)
radiation  = ERA5PrescribedRadiation(ARCH; era5...,
                                     ocean_surface   = SurfaceRadiationProperties(0.1, 0.97),
                                     sea_ice_surface = SurfaceRadiationProperties(ice_albedo, 0.95))

include(joinpath(@__DIR__, "..", "src", "mitgcm_ice_ocean_heat.jl"))
coupled_model = OceanSeaIceModel(ocean, sea_ice; atmosphere, radiation,
                                 atmosphere_ocean_fluxes = CoefficientBasedFluxes(transfer_coefficients = LargeYeagerTransferCoefficients(),
                                                                                  solver_stop_criteria = FixedIterations(5)),
                                 sea_ice_ocean_heat_flux = mitgcm_ice_ocean_heat_flux(sea_ice))
check_mitgcm_ice_ocean_heat(coupled_model)
connect_lead_closing!(coupled_model)
turn_ocean_stress!(coupled_model)
include(joinpath(@__DIR__, "..", "src", "ice_shortwave_transmission.jl"))

NumericalEarth.Oceans.get_radiative_forcing(coupled_model.ocean) isa NumericalEarth.Oceans.TwoColorRadiation ||
    error("the coupler does not see the child's penetrating shortwave")
isnothing(NumericalEarth.Oceans.forcing_barotropic_potential(ocean.model)) && error("the child feels no atmospheric pressure")

# ## Simulation
#
# The wizard holds the Courant number at CFL for the faster of ocean and ice, never above B-SOSE's 1200 s. Unlike
# bsose_mwe it counts the ocean's VERTICAL velocity too: the centred vector-invariant momentum advects vertically
# explicitly (as MITgcm does), where WENOVectorInvariant was implicit above a vertical CFL of 0.5. Tracers stay implicit
# there. A NaN stops the run, and so does ice volume h·ℵ above 50 m.

simulation = Simulation(coupled_model; Δt = 1minutes, stop_time = Dates.value(end_date - start_date) / 1000)

Δx_min, Δy_min = minimum_xspacing(child.grid.underlying_grid), minimum_yspacing(child.grid.underlying_grid)
ocean_timescale() = Oceananigans.Advection.cell_advection_timescale(child.grid,
                        (child.velocities.u, child.velocities.v, child.velocities.w))
ice_timescale() = (rate = maximum(abs, sea_ice.model.velocities.u) / Δx_min + maximum(abs, sea_ice.model.velocities.v) / Δy_min;
                   rate > 0 ? 1 / rate : Inf)
wizard = TimeStepWizard(; cfl = CFL, max_change = 1.1, max_Δt = Δt_max, min_Δt = 1,
                        cell_advection_timescale = _ -> min(ocean_timescale(), ice_timescale()))
simulation.callbacks[:wizard] = Callback(wizard, IterationInterval(10))
simulation.callbacks[:ice_obc] = Callback(sea_ice_open_boundary_stepper(sea_ice), IterationInterval(1))
simulation.callbacks[:nan_checker] =
    Callback(NaNChecker(fields = merge(child.velocities, child.tracers,
                                       (; h = sea_ice.model.ice_thickness, ℵ = sea_ice.model.ice_concentration)),
                        erroring = true), IterationInterval(1))

function check_ice_volume(sim)
    v = maximum(interior(sea_ice.model.ice_thickness) .* interior(sea_ice.model.ice_concentration))
    v > 50 && error(@sprintf("ice volume h·ℵ %.1f m on day %.1f: the ice is blowing up", v, time(sim) / 86400))
end
simulation.callbacks[:ice_volume] = Callback(check_ice_volume, IterationInterval(10))

# Once, after the first steps: every hook that replaces a package method actually ran
const HOOKS_CHECKED = Ref(false)
function check_hooks(sim)
    (HOOKS_CHECKED[] || iteration(sim) < 10) && return nothing
    TURN_CALLS[] > 0        || error("the turned ice-ocean stress never reached the ocean")
    SW_CALLS[] > 0          || error("the shortwave-through-ice hook never ran")
    LEAD_KERNEL_CALLS[] > 0 || error("the lead-closing kernel never ran")
    HOOKS_CHECKED[] = true
    @info "hooks ran: ice-ocean turning, shortwave through ice, lead closing"
end
simulation.callbacks[:hooks] = Callback(check_hooks, IterationInterval(10))

top_level(f) = Array(view(interior(f), :, :, size(interior(f), 3)))
wall_time = Ref(time_ns())
function progress(sim)
    T, S = top_level(child.tracers.T), top_level(child.tracers.S)
    hℵ = top_level(sea_ice.model.ice_thickness) .* top_level(sea_ice.model.ice_concentration)
    @info @sprintf("day %.1f, iter %d, Δt %.1f min | surface T (%.2f, %.2f), S (%.2f, %.2f) | max |u| %.2f m/s | max h·ℵ %.2f m | wall %s",
                   time(sim) / 86400, iteration(sim), sim.Δt / 60, extrema(T[wet])..., extrema(S[wet])...,
                   maximum(abs, child.velocities.u), maximum(hℵ), prettytime(1e-9 * (time_ns() - wall_time[])))
    wall_time[] = time_ns()
end
simulation.callbacks[:progress] = Callback(progress, TimeInterval(output_interval))

# ## Output
#   _surface         u, v, T, S at the top level, daily
#   _free_surface    η, daily
#   _surface_fluxes  the coupler's fluxes into the ocean, daily means: heat (°C m/s) and ice salt (g/kg m/s), + out of
#                    the ocean; freshwater (m/s, + into the ocean); shortwave (W/m², negative down). Not Hammond & Jones.
#   _eke             30-day means of u, v, T, S, uu, vv at cell centres, full depth
#   _sea_ice         h, ℵ, snow, ice u and v, daily
#   _sea_ice_fluxes  the ice heat and mass budget, daily means, heat W/m² positive UPWARD (tools/ice_growth_budget.jl)

u, v, w = child.velocities
T, S = child.tracers.T, child.tracers.S
run_metadata = Dict("run_name" => RUN_NAME, "start_date" => string(start_date), "end_date" => string(end_date),
                "dataset" => "BSOSE", "setup" => "examples/bsose_num_p27.jl", "grid" => "B-SOSE i156 cells (Mercator latitudes)")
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
ocean.output_writers[:surface_fluxes] =
    writer(child, (; heat_flux = fluxes.T, ice_salt_flux = fluxes.S, freshwater_flux = fluxes.η,
                     shortwave = coupled_model.radiation.interface_fluxes.ocean.downwelling_shortwave),
           "surface_fluxes"; schedule = daily_mean, extra = Dict("averaging_window_seconds" => Float64(output_interval),
                                                                   "shortwave_in_heat_flux" => "no"))   # penetrating SW (asserted above)

u_cc, v_cc = (@at (Center, Center, Center) u), (@at (Center, Center, Center) v)
ocean.output_writers[:eke] =
    writer(child, (; u = u_cc, v = v_cc, T, S, uu = u_cc^2, vv = v_cc^2), "eke";
           schedule = AveragedTimeInterval(30days, window = 30days, stride = 1),
           extra = Dict("averaging_window_seconds" => Float64(30days), "moment_location" => "Center, Center, Center",
                        "eke_recipe" => "EKE = 0.5*((uu - u^2) + (vv - v^2))"))

ice = sea_ice.model
sea_ice.output_writers[:sea_ice] =
    writer(ice, merge((; h = ice.ice_thickness, ℵ = ice.ice_concentration, hs = ice.snow_thickness), ice.velocities), "sea_ice")

ice_ocean, air_ice = coupled_model.interfaces.sea_ice_ocean_interface.fluxes, coupled_model.interfaces.atmosphere_sea_ice_interface.fluxes
ice_top, ice_radiation = coupled_model.interfaces.net_fluxes.sea_ice.top, coupled_model.radiation.interface_fluxes.sea_ice
ocean.output_writers[:sea_ice_fluxes] =
    writer(child, (; top_heat = ice_top.heat, sensible_heat = air_ice.sensible_heat, latent_heat = air_ice.latent_heat,
                     upwelling_longwave = ice_radiation.upwelling_longwave, absorbed_longwave = ice_radiation.downwelling_longwave,
                     absorbed_shortwave = ice_radiation.downwelling_shortwave,
                     interface_heat = ice_ocean.interface_heat, frazil_heat = ice_ocean.frazil_heat,
                     ice_mass_tendency = ice.mass_fluxes.thermodynamics.ice, snow_mass_tendency = ice.mass_fluxes.thermodynamics.snow,
                     snowfall = ice_top.snowfall),
           "sea_ice_fluxes"; schedule = daily_mean,
           extra = Dict("flux_convention" => "heat W/m2 positive UPWARD; top_heat, interface_heat x concentration, frazil_heat and mass tendencies per cell area; turbulent and radiative parts per ice area",
                        "ice_density" => ICE_DENSITY, "latent_heat_of_fusion" => 334e3,
                        "averaging_window_seconds" => Float64(output_interval)))

# ## Run

run!(simulation)

include(joinpath(@__DIR__, "..", "src", "submit_diagnostics.jl"))
submit_diagnostics(RUN_NAME)          # against B-SOSE and observations (tools/run_diagnostics.jl)
