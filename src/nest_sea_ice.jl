# nest_sea_ice.jl -- the sea ice nested in B-SOSE's: its 5-day ice at the start and at the open sides.
#
#     state = bsose_parent_ice(child_grid, start_date, end_date; bdir, λc, φc, wet)    # FieldTimeSeries h, ℵ, u, v
#     sea_ice = nested_sea_ice_simulation(ocean, state; ...)
#     simulation.callbacks[:ice_obc] = Callback(sea_ice_open_boundary_stepper(sea_ice), IterationInterval(1))
#
# PARENT ICE. B-SOSE's 5-day SIarea (ℵ), SIheff (h·ℵ) and SIuice/SIvice (C-grid faces averaged to centres), each window
# at its centre (stamp - 2.5 days). On B-SOSE's own grid the nest's cells are B-SOSE's, so the "regrid" only fills
# B-SOSE land with its nearest ocean value within 6 cells (where our coast is wet and B-SOSE's is not). ℵ < 0.01 is
# open water; h = SIheff/SIarea.
#
# THREE FIXES TO NUMERICALEARTH (768ed1d / 6e6d5389), each of which moved the ice by a lot:
#   inflow speed   boundary_ice_velocity answered B-SOSE inflow with the nest's own interior velocity, so ice B-SOSE
#                  drifts in was mostly shut out (west inflow 120 vs B-SOSE 580 km³ over two years). Replaced: where
#                  B-SOSE's ice moves inward, the face takes the larger inward speed of B-SOSE's and the nest's.
#   stepping       ClimaSeaIce never steps its open boundaries, so the exterior state stayed at start_date's. The
#                  callback caches and steps h, ℵ and snow after every step, as Oceananigans does for the ocean.
#   land test      the boundary scheme zeroes the halo where the first interior cell is land, testing level k = 1 for
#                  a surface field: the ocean's BOTTOM level, land almost everywhere, so the ice halo was zero in
#                  every nested run up to _iceobc2. Surface fields now test the top level.
#
# Needs NumericalEarth, Oceananigans, NCDatasets, Dates and Printf loaded.

using Oceananigans.BoundaryConditions: cache_boundary_conditions!, step_boundary_conditions!, normal_index,
                                       West, East, South, North
using Oceananigans.ImmersedBoundaries: immersed_peripheral_node
using Oceananigans.OutputReaders: Clamp
import Oceananigans.BoundaryConditions: immersed_boundary_point

# uᵢ: B-SOSE's normal ice velocity (or the nest's ocean where it is zero/NaN); uᴵ: the nest's ice on the first interior
# face; inward: +1 on the west/south sides, -1 on the east/north.
@inline function NumericalEarth.NestedModels.boundary_ice_velocity(uᵢ, ℵ, uₒ, uᴵ, inward)
    uᵉˣᵗ = ifelse(isnan(uᵢ) | iszero(uᵢ), uₒ, uᵢ)
    uᵒᵘᵗ = ifelse(inward * uᴵ > 0, zero(uᴵ), uᴵ)
    uⁱⁿ  = inward * max(inward * uᵉˣᵗ, inward * uᴵ)
    uᵇ   = ifelse(inward * uᵉˣᵗ > 0, uⁱⁿ, uᵒᵘᵗ)
    return ifelse(isnan(ℵ) | iszero(ℵ), uᴵ, uᵇ)
end
let f = NumericalEarth.NestedModels.boundary_ice_velocity
    (f(0.2, 0.9, 0.0, 0.05, 1) == 0.2 && f(0.2, 0.9, 0.0, -0.05, 1) == 0.2 && f(-0.2, 0.9, 0.0, 0.05, 1) == 0.0) ||
        error("the boundary_ice_velocity replacement did not take")
end

@inline immersed_boundary_point(side::Union{West, East}, loc::Tuple{Any, Any, Nothing}, grid, j, k) =
    immersed_peripheral_node(normal_index(side, Center(), grid.Nx, 1), j, grid.Nz, grid, Center(), loc[2], Center())
@inline immersed_boundary_point(side::Union{South, North}, loc::Tuple{Any, Any, Nothing}, grid, i, k) =
    immersed_peripheral_node(i, normal_index(side, Center(), grid.Ny, 1), grid.Nz, grid, loc[1], Center(), Center())
@assert which(immersed_boundary_point, Tuple{East, Tuple{Center, Center, Nothing}, Any, Int, Int}).module == @__MODULE__

function sea_ice_open_boundary_stepper(sea_ice)
    model = sea_ice.model
    fields = (; h = model.ice_thickness, ℵ = model.ice_concentration, hs = model.snow_thickness)
    return function (sim)
        model_fields = Oceananigans.fields(model)          # holds the ice velocities the reservoir advects with
        cache_boundary_conditions!(fields, model.clock, model_fields)
        step_boundary_conditions!(fields, model.clock, model_fields, sim.Δt)
        return nothing
    end
end

function bsose_parent_ice(child_grid, start_date, end_date; bdir, λc, φc, wet)
    xc, yc, wetB, iB, jB = NCDataset(joinpath(bdir, resolve_bsose_filename(bdir, :surface_heat_flux, 156))) do ds
        x, y = load_coord(ds, "XC", 1), load_coord(ds, "YC", 2)
        iB = let r = findall(v -> λc[1] - 1 <= v <= λc[end] + 1, x); minimum(r):maximum(r) end
        jB = let r = findall(v -> φc[1] - 1 <= v <= φc[end] + 1, y); minimum(r):maximum(r) end
        x[iB], y[jB], Float64.(coalesce.(ds["Depth"][iB, jB], 0.0)) .> 0, iB, jB
    end

    # each nest cell: its B-SOSE cell, or B-SOSE's nearest wet cell within 6 cells (0: none)
    lin = LinearIndices(wetB)
    nearest_wet(I) = begin
        best, d² = 0, Inf
        for di in -6:6, dj in -6:6
            J = I + CartesianIndex(di, dj)
            (checkbounds(Bool, wetB, J) && wetB[J] && di^2 + dj^2 < d²) || continue
            best, d² = lin[J], di^2 + dj^2
        end
        best
    end
    cell = [CartesianIndex(argmin(abs.(xc .- x)), argmin(abs.(yc .- y))) for x in λc, y in φc]
    source = [wet[I] ? nearest_wet(cell[I]) : 0 for I in CartesianIndices(cell)]
    onto_nest(A) = [s > 0 ? A[s] : 0.0 for s in source]

    ice_file(token, y) = joinpath(bdir, "$(token)_bsoseI156_$(y)_5day.nc")
    years = [y for y in year(start_date)-1:year(end_date)+1
             if year(start_date) <= y <= year(end_date) || isfile(ice_file("SIArea", y))]
    dates, out = DateTime[], Dict(k => Matrix{Float64}[] for k in (:ℵ, :V, :u, :v))
    for y in years, (token, names, key) in (("SIArea", ("SIarea", "SIArea", "SIAREA"), :ℵ),
                                             ("SIHeff", ("SIheff", "SIHeff", "SIHEFF"), :V),
                                             ("SIuice", ("SIuice", "SIUICE"), :u),
                                             ("SIvice", ("SIvice", "SIVICE"), :v))
        NCDataset(ice_file(token, y)) do ds
            name = first(filter(n -> haskey(ds, n), names))
            # C grid: SIuice[i] on the west face of cell i, SIvice[j] on the south face of row j
            A = token == "SIuice" ? (U = Float64.(coalesce.(ds[name][first(iB):last(iB)+1, jB, :], 0.0));
                                     0.5 .* (U[1:end-1, :, :] .+ U[2:end, :, :])) :
                token == "SIvice" ? (V = Float64.(coalesce.(ds[name][iB, first(jB):last(jB)+1, :], 0.0));
                                     0.5 .* (V[:, 1:end-1, :] .+ V[:, 2:end, :])) :
                                    Float64.(coalesce.(ds[name][iB, jB, :], 0.0))
            token == "SIArea" && append!(dates, DateTime.(ds["time"][:]) .- Hour(60))
            append!(out[key], [onto_nest(A[:, :, n]) for n in axes(A, 3)])
        end
    end
    all(k -> length(out[k]) == length(dates), keys(out)) || error("B-SOSE ice: the four 5-day variables hold different records")
    (first(dates) <= start_date && last(dates) >= end_date) ||
        error("B-SOSE ice covers $(first(dates)) to $(last(dates)), not $start_date to $end_date")

    times = [Dates.value(d - start_date) / 1000 for d in dates]
    series() = FieldTimeSeries{Center, Center, Nothing}(child_grid, times; time_indexing = Clamp())
    h, ℵ, u, v = series(), series(), series(), series()
    Nx, Ny = size(wet)
    for n in eachindex(times)
        open_water = .!(out[:ℵ][n] .>= 0.01)                 # NaN counts as open water
        a = ifelse.(open_water, 0.0, clamp.(out[:ℵ][n], 0, 1))
        V = ifelse.(open_water, 0.0, max.(out[:V][n], 0))
        set!(ℵ[n], reshape(a, Nx, Ny, 1))
        set!(h[n], reshape(ifelse.(a .>= 0.01, V ./ max.(a, 0.01), 0.0), Nx, Ny, 1))
        set!(u[n], reshape(out[:u][n], Nx, Ny, 1))
        set!(v[n], reshape(out[:v][n], Nx, Ny, 1))
    end
    @info @sprintf("parent ice: B-SOSE 5-day, %d records, %s to %s", length(times), Date(first(dates)), Date(last(dates)))
    return (; h, ℵ, u, v)
end
