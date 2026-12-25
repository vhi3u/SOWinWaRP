# SOWinWaRP version of NumericalEarth's bouvet_nested_ocean_simulation.jl, WITH SEA ICE: examples/sowinwarp_bouvet.jl
# (sowinwarp_bouvet_1y, ocean-only) plus NumericalEarth's default sea ice, added as upstream's
# examples/arctic_nested_ocean_sea_ice.jl (768ed1d) adds it: nested_sea_ice_simulation(ocean, parent_dataset; dates, dir)
# and OceanSeaIceModel(ocean, sea_ice; atmosphere, radiation). Everything else is sowinwarp_bouvet.jl's.
# WHY (2026-11-30): sowinwarp_bouvet_1y against GLORYS (tools/compare_bouvet_glorys.jl) is +1.5-2.7 °C and up to
# +1.9 g/kg at the coast in both melt seasons and ~0 in winter, and its winter mixed layer is 50-100 m too deep at
# 58-66S: no melt water, no ice cover. This run asks how much of that the ice removes.
# THE SEA ICE: ClimaSeaIce through NumericalEarth's sea_ice_simulation defaults (its dynamics and rheology, landfast
# basal stress on, as NumericalEarth sets it), started from GLORYS siconc/sithick on 2014-01-02; at the open sides
# GLORYS's daily h, ℵ (TracerReservoir) and ice velocity decide what flows in (sea_ice_open_boundaries.jl).
# Two fixes from our B-SOSE runs (examples/sowinwarp_nested_bsose_ggl_icein_mitbulk_mar_iceobc2_ibobc.jl), without
# which no ice ever enters through the sides (the halo stays 0): ClimaSeaIce 0.7.2 never steps the ice's open-boundary
# exterior (a callback does), and Oceananigans' land test for a surface field looks at the bottom level (two methods
# look at the top). Neither changes the physics; see "Sea-ice open boundaries" below.
# GLORYS (ocean and ice) is cut and inpainted ahead of the run by tools/prefetch_glorys_bouvet.jl.
# Run from the project root: julia --project=. examples/sowinwarp_bouvet_ice.jl
# Everything is set here, the run name and dates included; it reads no ENV. Edit this file for another run.
# The year starts on 2 January: ERA5 is read an hour either side, and the local yearly ERA5 files start in 2014.
# Output: daily means of the surface and the midlon section (as sowinwarp_bouvet.jl, so tools/compare_bouvet_glorys.jl
# reads it), plus <run_name>_sea_ice.nc: h, ℵ, snow, ice u and v, daily snapshots.

using Dates
using CUDA
using CopernicusClimateDataStore    # Registers the ERA5 backend, including cache hits.
using CopernicusMarine
using NCDatasets
using NumericalEarth
using NumericalEarth.DataWrangling: dataset_variable_name, download_with_retries, metadata_path, write_atomically
using NumericalEarth.DataWrangling.GLORYS: GLORYSMetadatum
using NumericalEarth.DataWrangling.IBCSO: IBCSOv2
using Oceananigans
using Oceananigans.Operators: Axᶠᶜᶜ, Ayᶜᶠᶜ, Azᶜᶜᶠ, Vᶜᶜᶜ, Δzᶜᶜᶜ
using Oceananigans.Units
using Oceananigans.Units: day    # Dates exports a `day` function too; without this, `1day` is ambiguous
using Oceananigans.BoundaryConditions: cache_boundary_conditions!, step_boundary_conditions!
using Printf
import SeawaterPolynomials.TEOS10

include(joinpath(@__DIR__, "..", "src", "glorys_ncar.jl"))

# Match src/model.jl's TEOS-10 guard for evaluations in immersed cells and halos.
@eval TEOS10 begin
    @inline s(Sᴬ::FT) where FT = sqrt(max((Sᴬ + FT(ΔS)) / FT(Sₐᵤ), zero(FT)))
end

run_name = "sowinwarp_bouvet_ice_1y"
include(joinpath(@__DIR__, "..", "src", "data_paths.jl"))   # so_data_path: ERA5, MEOP, SPIRA in project storage
data_dir = "/storage/scratch1/1/vnguyen480/SOWinWaRP/data"
era5_dir = so_data_path("era5")
glorys_dir = joinpath(data_dir, "glorys")
arch = GPU()

# GLORYS is cut and inpainted ahead of the run by tools/prefetch_glorys_bouvet.jl (checked below, before the
# grid is built); a file the run asks for that is not on disk is an error, never a download or a cut.
function NumericalEarth.DataWrangling.Downloads.download(meta::Metadatum{GLORYSDaily}; kwargs...)
    path = metadata_path(meta)
    isfile(path) || error("$path is not prefetched: run tools/prefetch_glorys_bouvet.jl")
    return path
end

start_date = DateTime(2014, 1, 2)
end_date = DateTime(2015, 1, 2)
dates = (start_date, end_date)
Δt = 5minutes
salinity_check_every = 12      # iterations between salinity checks, ~4-12 h at the run's 20-60 min steps

# MUST MATCH tools/prefetch_glorys_bouvet.jl
longitude, latitude = (90, 150), (-70, -50)
Nx = 6 * (longitude[2] - longitude[1])
Ny = 6 * (latitude[2] - latitude[1])

glorys_files = bouvet_glorys_files(glorys_dir, start_date, end_date; λ₁ = Float64(longitude[1]), λ₂ = Float64(longitude[2]),
                                   φ₁ = Float64(latitude[1]), φ₂ = Float64(latitude[2]), Nx, Ny)
glorys_not_ready = bouvet_glorys_not_ready(glorys_files)
isempty(glorys_not_ready) ||
    error("$(length(glorys_not_ready)) of $(length(glorys_files)) GLORYS files are not cut or not inpainted " *
          "(e.g. $(metadata_path(first(glorys_not_ready)))): run tools/prefetch_glorys_bouvet.jl first")
glorys_ice_files = bouvet_glorys_ice_files(glorys_dir, start_date, end_date; λ₁ = Float64(longitude[1]), λ₂ = Float64(longitude[2]),
                                           φ₁ = Float64(latitude[1]), φ₂ = Float64(latitude[2]), Nx, Ny)
ice_not_ready = bouvet_glorys_not_ready(glorys_ice_files)
isempty(ice_not_ready) ||
    error("$(length(ice_not_ready)) of $(length(glorys_ice_files)) GLORYS sea-ice files are not cut " *
          "(e.g. $(metadata_path(first(ice_not_ready)))): run tools/prefetch_glorys_bouvet.jl first")
@info "GLORYS: all $(length(glorys_files)) ocean and $(length(glorys_ice_files)) sea-ice files cut and inpainted"

# The ERA5 filenames use the original SOWinWaRP bounds with one degree of padding.
# Keep that box to reuse the yearly files prepared by tools/download_era5_ncar.jl.
era5_region = BoundingBox(longitude = (89.0, 151.0), latitude = (-71.0, -44.0))
era5 = (; dataset = ERA5YearlySingleLevel(), dir = era5_dir, region = era5_region,
          start_date = start_date - Hour(1), end_date = end_date + Hour(1))
pressure = :mean_sea_level_pressure
era5_names = (:eastward_velocity, :northward_velocity, :temperature, :dewpoint_temperature,
              pressure, :total_precipitation, :snowfall,
              :downwelling_shortwave_radiation, :downwelling_longwave_radiation)
missing_era5 = [path for name in era5_names for path in unique(metadata_path(Metadata(name; era5...)))
                if !isfile(path)]
isempty(missing_era5) || error("Missing local ERA5 files:\n  " * join(missing_era5, "\n  "))

# IBCSOv2 ends at 50°S. Use the production model's B-SOSE i156 layer thicknesses (m),
# from 4.2 m at the surface to 400 m at depth, on a static z grid.
Δz = [4.2, 5.0, 5.9, 6.9, 8.5, 9.5, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
      13, 17, 20, 20, 20, 20, 20, 20, 22, 30, 38, 45, 50, 50, 53, 72, 100, 100, 100, 100,
      100, 150, 200, 200, 200, 220, 300, 380, 400, 400, 400, 400, 400, 400, 400, 400]
z = reverse(-vcat(0.0, cumsum(Δz))) .+ 0.0
Nz = length(Δz)

underlying_grid = LatitudeLongitudeGrid(arch; size = (Nx, Ny, Nz), halo = (7, 7, 7),
                                        longitude, latitude, z)

# IBCSOv2() defaults to bedrock. Use the ice-surface grid so below-sea-level bedrock
# beneath the Antarctic ice sheet cannot be mistaken for ocean in this surface-ocean model.
ice_surface_filename = "IBCSO_v2_ice-surface_WGS84.nc"
ibcso = Metadatum(:bottom_height; dataset = IBCSOv2(), filename = ice_surface_filename)
ibcso_path = metadata_path(ibcso)
if !isfile(ibcso_path)
    @info "Downloading IBCSOv2 ice-surface bathymetry" path = ibcso_path
    write_atomically(ibcso_path) do staging_path
        url = "https://download.pangaea.de/dataset/937574/files/$ice_surface_filename"
        download_with_retries(url, staging_path)
    end
end
bottom_height = regrid_bathymetry(underlying_grid, ibcso; minimum_depth = 5,
                                  interpolation_passes = 5, major_basins = 3)
grid = ImmersedBoundaryGrid(underlying_grid, PartialCellBottom(bottom_height; minimum_fractional_cell_height = 0.2);
                            active_cells_map = true)

# The prefetch covers the strips of the sides glorys_run_files opens; another open side would be inpainted here
open_sides = NumericalEarth.NestedModels.open_boundary_sides(grid)
all(side -> side in GLORYS_OPEN_SIDES, open_sides) ||
    error("open sides $(open_sides), but the GLORYS prefetch covers only $(GLORYS_OPEN_SIDES)")

ocean = nested_ocean_simulation(grid, GLORYSDaily(); dates, dir = glorys_dir, Δt)
child = ocean.model.child

# Padding brackets the run even for accumulations timestamped at the end of the hour.
# Keep time zero at the ocean start when reading the padded ERA5 series.
atmosphere = ERA5PrescribedAtmosphere(arch; era5..., start_time = start_date, pressure)
radiation = ERA5PrescribedRadiation(arch; era5..., start_time = start_date)
# Sea ice nested in GLORYS through the ocean's open sides, as upstream's arctic_nested_ocean_sea_ice.jl
sea_ice = nested_sea_ice_simulation(ocean, GLORYSDaily(); dates, dir = glorys_dir)
coupled_model = OceanSeaIceModel(ocean, sea_ice; atmosphere, radiation)
simulation = Simulation(coupled_model; Δt, stop_time = Dates.value(end_date - start_date) / 1000)

# Use all six face transports and the actual wet volume of the partial cell.
@inline function advective_rate(i, j, k, grid, u, v, w)
    @inbounds begin
        west   = -Axᶠᶜᶜ(i,   j,   k,   grid) * u[i,   j,   k]
        east   =  Axᶠᶜᶜ(i+1, j,   k,   grid) * u[i+1, j,   k]
        south  = -Ayᶜᶠᶜ(i,   j,   k,   grid) * v[i,   j,   k]
        north  =  Ayᶜᶠᶜ(i,   j+1, k,   grid) * v[i,   j+1, k]
        bottom = -Azᶜᶜᶠ(i,   j,   k,   grid) * w[i,   j,   k]
        top    =  Azᶜᶜᶠ(i,   j,   k+1, grid) * w[i,   j,   k+1]
    end
    faces = (west, east, south, north, bottom, top)
    outflow = sum(q -> max(q, zero(q)), faces)
    inflow = -sum(q -> min(q, zero(q)), faces)
    return max(outflow, inflow) / Vᶜᶜᶜ(i, j, k, grid)
end

flow_rate = Field(KernelFunctionOperation{Center, Center, Center}(advective_rate, child.grid, child.velocities...); compute = false)

# The ice moves on the same grid: its own Courant number bounds Δt too (as the B-SOSE coupled runs)
Δx_min = minimum_xspacing(child.grid.underlying_grid)
Δy_min = minimum_yspacing(child.grid.underlying_grid)
function ice_timescale()
    uᵢ, vᵢ = sea_ice.model.velocities
    inverse = maximum(abs, uᵢ) / Δx_min + maximum(abs, vᵢ) / Δy_min
    return inverse > 0 ? 1 / inverse : Inf
end

function advection_timescale(flow_rate)
    compute!(flow_rate)
    return min(inv(maximum(flow_rate)), ice_timescale())
end

# Keep the state at the last check so the first bad cell can be compared to its own history.
salinity_or_invalid(s) = isfinite(s) ? s : oftype(s, -Inf)

function check_salinity(sim, S, initial, previous, flow_rate)
    lowest_salinity = minimum(salinity_or_invalid, S)
    if iteration(sim) == 0
        initial[] = Array(interior(S))
        @info "Initial wet-cell salinity" minimum = lowest_salinity maximum = maximum(S)
    end
    if lowest_salinity < 0
        _, cell = findmin(salinity_or_invalid, S)
        i, j, k = Tuple(cell)
        λ, φ, z = map(Array, nodes(S))
        salinity, thickness = CUDA.@allowscalar S[i, j, k], Δzᶜᶜᶜ(i, j, k, S.grid)
        @error "Invalid wet-cell salinity" cell = Tuple(cell) longitude = λ[i] latitude = φ[j] depth_m = -z[k] thickness_m = thickness salinity initial_salinity = initial[][cell]
        if iteration(sim) > 0
            previous_salinity, previous_rate = CUDA.@allowscalar previous[i, j, k], flow_rate[i, j, k]
            step_seconds = sim.model.clock.last_Δt
            @error "At the previous check ($salinity_check_every iterations earlier)" previous_salinity step_seconds local_cfl_now = previous_rate * step_seconds
        end
        error("Negative or nonfinite salinity in a wet cell")
    end
    copyto!(parent(previous), parent(S))
    return nothing
end

initial_salinity = Ref{Array{eltype(child.grid), 3}}()
previous_salinity = CenterField(child.grid)
wizard = TimeStepWizard(cfl = 0.6, max_Δt = 1hours, max_change = 1.1, min_change = 0.0,
                        cell_advection_timescale = _ -> advection_timescale(flow_rate))
simulation.callbacks[:salinity_check] = Callback(sim -> check_salinity(sim, child.tracers.S, initial_salinity,
                                                                      previous_salinity, flow_rate), IterationInterval(salinity_check_every))
simulation.callbacks[:wizard] = Callback(wizard, IterationInterval(1))

# ## Sea-ice open boundaries (the two fixes from the B-SOSE coupled runs; see the header)
#
# Stepped: h, ℵ and snow are ValueBoundaryCondition with the TracerReservoir scheme, whose exterior (the halo) only the
# time stepper moves (cache_boundary_conditions! then step_boundary_conditions!). ClimaSeaIce 0.7.2's time_step! calls
# neither, so this callback does, after every step, with the ice's own velocities as the advecting flow.
# The land test: TracerReservoir zeroes the halo where the first interior cell is land, testing level k of the field.
# For a surface field (z location Nothing, as h, ℵ and snow are) k is 1, the ocean grid's BOTTOM level, land almost
# everywhere. These two methods test the top level; 3-D fields keep Oceananigans' own method. The assertion checks
# they are the ones dispatched to.
import Oceananigans.BoundaryConditions: immersed_boundary_point
using Oceananigans.BoundaryConditions: normal_index, West, East, South, North
using Oceananigans.ImmersedBoundaries: immersed_peripheral_node
@inline immersed_boundary_point(side::Union{West, East}, loc::Tuple{Any, Any, Nothing}, grid, j, k) =
    immersed_peripheral_node(normal_index(side, Center(), grid.Nx, 1), j, grid.Nz, grid, Center(), loc[2], Center())
@inline immersed_boundary_point(side::Union{South, North}, loc::Tuple{Any, Any, Nothing}, grid, i, k) =
    immersed_peripheral_node(i, normal_index(side, Center(), grid.Ny, 1), grid.Nz, grid, loc[1], Center(), Center())
@assert which(immersed_boundary_point, Tuple{East, Tuple{Center, Center, Nothing}, typeof(sea_ice.model.grid), Int, Int}).module == @__MODULE__

const ICE_OBC_FIELDS = (; h = sea_ice.model.ice_thickness, ℵ = sea_ice.model.ice_concentration,
                          hs = sea_ice.model.snow_thickness)
function step_sea_ice_open_boundaries!(sim)
    model = sea_ice.model
    model_fields = Oceananigans.fields(model)          # holds the ice velocities u, v the reservoir advects with
    cache_boundary_conditions!(ICE_OBC_FIELDS, model.clock, model_fields)
    step_boundary_conditions!(ICE_OBC_FIELDS, model.clock, model_fields, sim.Δt)
    return nothing
end
simulation.callbacks[:sea_ice_open_boundaries] = Callback(step_sea_ice_open_boundaries!, IterationInterval(1))

# Once a day: the mean ℵ and h·ℵ just outside the west and east sides, and the domain's ice. The halo should follow
# GLORYS's seasons (little at 90E in summer, more in winter); exactly 0 all the time would mean no ice ever enters.
function log_sea_ice(sim)
    ℵ = Array(parent(sea_ice.model.ice_concentration.data)); h = Array(parent(sea_ice.model.ice_thickness.data))
    Hx, Hy = Oceananigans.Grids.halo_size(sea_ice.model.grid)[1:2]
    I, J = Hx+1:Hx+Nx, Hy+1:Hy+Ny
    w, e = Hx, Hx + Nx + 1                              # i = 0 and i = Nx + 1 in the parent array
    @info @sprintf("sea ice day %.1f: domain max h %.2f m, ice cells (ℵ > 0.15) %d | west halo ℵ %.3f, h·ℵ %.3f m | east halo ℵ %.3f, h·ℵ %.3f m",
                   time(sim) / 86400, maximum(h[I, J, 1]), count(>(0.15), ℵ[I, J, 1]),
                   sum(ℵ[w, J, 1]) / Ny, sum(h[w, J, 1] .* ℵ[w, J, 1]) / Ny, sum(ℵ[e, J, 1]) / Ny, sum(h[e, J, 1] .* ℵ[e, J, 1]) / Ny)
    return nothing
end
simulation.callbacks[:sea_ice_log] = Callback(log_sea_ice, TimeInterval(1day))

function check_ice_volume(sim)
    v = maximum(interior(sea_ice.model.ice_thickness) .* interior(sea_ice.model.ice_concentration))
    v > 50 && error(@sprintf("sea ice volume %.1f m (h·ℵ) on day %.1f: the ice is blowing up", v, time(sim) / 86400))
    return nothing
end
simulation.callbacks[:ice_volume] = Callback(check_ice_volume, IterationInterval(10))

# Read η at the top face as a horizontal field for both output slices.
# Pass the storage so the writer can slice the result without intersecting vertical indices.
@inline surface_height(i, j, grid, η) = η[i, j, grid.Nz + 1]
η_data = child.free_surface.displacement.data
η = KernelFunctionOperation{Center, Center, Nothing}(surface_height, child.grid, η_data)
outputs = (; child.tracers.T, child.tracers.S, child.velocities.u, child.velocities.v, η)
attributes = Dict("start_date" => string(start_date), "end_date" => string(end_date),
                  "ocean_parent" => "GLORYS daily", "atmosphere" => "ERA5 hourly", "output" => "daily means",
                  "sea_ice" => "ClimaSeaIce, NumericalEarth sea_ice_simulation defaults, nested in GLORYS daily (nested_sea_ice_simulation), open-boundary exterior stepped every step",
                  "bathymetry" => "IBCSOv2 ice-surface grid blended to GLORYS at open boundaries")
for (name, indices) in ((:surface, (:, :, Nz)), (:midlon, (Nx ÷ 2 + 1, :, :)))
    ocean.output_writers[name] = NetCDFWriter(child, outputs; filename = "$(run_name)_$(name).nc",
                                              indices, schedule = AveragedTimeInterval(1day, window = 1day),
                                              global_attributes = attributes, overwrite_files = true)
end

sea_ice.output_writers[:sea_ice] = NetCDFWriter(sea_ice.model,
                                                merge((; h = sea_ice.model.ice_thickness,
                                                         ℵ = sea_ice.model.ice_concentration,
                                                         hs = sea_ice.model.snow_thickness),
                                                      sea_ice.model.velocities);
                                                filename = "$(run_name)_sea_ice.nc", schedule = TimeInterval(1day),
                                                global_attributes = attributes, overwrite_files = true)

function progress(sim)
    @info "Time: $(prettytime(sim)), step $(iteration(sim)), next Δt: $(prettytime(sim.Δt))"
end

add_callback!(simulation, progress, TimeInterval(1day))
try
    run!(simulation)
catch
    @error "Bouvet run stopped" time = prettytime(simulation) step = iteration(simulation) proposed_Δt = prettytime(simulation.Δt)
    rethrow()
end
