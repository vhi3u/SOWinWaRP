# bsose_nest_grid.jl -- the nest on B-SOSE i156's own cells: 1/6° in longitude, i156's Mercator latitudes, its 52
# levels, and its bathymetry cell for cell.
#
#     g = bsose_nest_grid(BDIR, GPU(); longitude = (90.0, 150.0), south = -70.0, north = -45.0)
#     g.grid                 ImmersedBoundaryGrid (PartialCellBottom)
#     g.Nx, g.Ny, g.Nz       360 x ~293 x 52
#     g.λc, g.φc, g.φf       cell-centre longitudes, centre latitudes (B-SOSE's YC), face latitudes
#     g.zb                   bottom height (Nx x Ny, negative; 0 on land)
#     g.bottom               the same as a Field (the grid itself keeps only its array)
#     g.rows                 B-SOSE's row indices of the nest's rows
#     g.halo_φc(h)           B-SOSE's YC on rows 1-h:Ny+h
#     g.areas                cell area (m²) by row
#
# Bathymetry: i156 Depth (grid.nc, partial cells included), at least 10 m deep where wet; only the ocean connected to
# the open sides (W, E, N) is kept, and dead-end pockets (land on 3 or 4 sides) are filled, repeatedly.
# Needs Oceananigans and NCDatasets loaded.

include(joinpath(@__DIR__, "bsose_native_grid.jl"))   # bsose_native_latitudes

const BSOSE_DRF = [4.2, 5.0, 5.9, 6.9, 8.5, 9.5, 10.0, 10.0, 10.0, 10.0,
                   10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 13.0, 17.0, 20.0, 20.0,
                   20.0, 20.0, 20.0, 20.0, 22.0, 30.0, 38.0, 45.0, 50.0, 50.0,
                   53.0, 72.0, 100.0, 100.0, 100.0, 100.0, 100.0, 150.0, 200.0, 200.0,
                   200.0, 220.0, 300.0, 380.0, 400.0, 400.0, 400.0, 400.0, 400.0, 400.0,
                   400.0, 400.0]

function bsose_bathymetry(path, λc, lat)
    X, Y, D = NCDataset(path) do ds
        Float64.(ds["XC"][:, 1]), Float64.(ds["YC"][1, :]), Float64.(coalesce.(ds["Depth"][:, :], 0.0))
    end
    columns = [argmin(abs.(X .- x)) for x in λc]
    dx, dy = maximum(abs.(X[columns] .- λc)), maximum(abs.(Y[lat.rows] .- lat.centres))
    dx < 0.01 || error(@sprintf("%s's columns are not the nest's: up to %.4f° off (XC %.4f..%.4f, nest %.4f..%.4f, step %.4f)",
                                path, dx, X[columns[1]], X[columns[end]], λc[1], λc[end], X[2] - X[1]))
    dy < 0.01 || error(@sprintf("%s's rows are not the nest's: up to %.4f° off (YC %.4f..%.4f, nest %.4f..%.4f)",
                                path, dy, Y[first(lat.rows)], Y[last(lat.rows)], lat.centres[1], lat.centres[end]))
    allunique(columns) || error("$path: two nest columns map to one B-SOSE column")
    @info @sprintf("bathymetry: grid.nc columns and rows within %.1e° and %.1e° of the nest's cells", dx, dy)
    Dn = D[columns, lat.rows]
    zb = [d > 0 ? -max(d, 10.0) : 0.0 for d in Dn]
    Nx, Ny = size(zb)

    # one basin: the ocean reachable from the open sides
    reached = falses(Nx, Ny)
    queue = [(i, j) for i in 1:Nx, j in 1:Ny if (i == 1 || i == Nx || j == Ny) && zb[i, j] < 0]
    foreach(c -> reached[c...] = true, queue)
    while !isempty(queue)
        i, j = pop!(queue)
        for (a, b) in ((i-1, j), (i+1, j), (i, j-1), (i, j+1))
            (1 <= a <= Nx && 1 <= b <= Ny && !reached[a, b] && zb[a, b] < 0) || continue
            reached[a, b] = true
            push!(queue, (a, b))
        end
    end
    zb[.!reached] .= 0.0

    # dead-end pockets: one-cell inlets close from their dead end outward (off the grid counts as ocean)
    land(i, j) = 1 <= i <= Nx && 1 <= j <= Ny && zb[i, j] >= 0
    filled = 0
    while true
        pockets = [(i, j) for i in 1:Nx, j in 1:Ny
                   if zb[i, j] < 0 && count((land(i-1, j), land(i+1, j), land(i, j-1), land(i, j+1))) >= 3]
        isempty(pockets) && break
        foreach(c -> zb[c...] = 0, pockets)
        filled += length(pockets)
    end
    @info "bathymetry: B-SOSE i156 Depth, $(count(zb .< 0)) wet columns, $filled dead-end pocket cells filled"
    return zb
end

function bsose_nest_grid(bdir, arch; longitude = (90.0, 150.0), south = -70.0, north = -45.0)
    lat = bsose_native_latitudes(bdir; south, north)
    Nx, Ny, Nz = round(Int, 6 * (longitude[2] - longitude[1])), length(lat.centres), length(BSOSE_DRF)
    z = reverse(-vcat(0.0, cumsum(BSOSE_DRF))) .+ 0.0              # faces bottom to top; .+ 0.0 turns -0.0 into 0.0

    underlying = LatitudeLongitudeGrid(arch; size = (Nx, Ny, Nz), halo = (7, 7, 7), z, longitude, latitude = lat.faces)
    φg = Array(Oceananigans.Grids.φnodes(Oceananigans.Architectures.on_architecture(CPU(), underlying), Center()))[1:Ny]
    maximum(abs.(φg .- lat.centres)) < 1e-4 || error("the grid's centres are off B-SOSE's YC")

    λc = collect(longitude[1] .+ ((1:Nx) .- 0.5) ./ 6)
    zb = bsose_bathymetry(joinpath(bdir, "grid.nc"), λc, lat)
    bottom = Field{Center, Center, Nothing}(underlying)
    set!(bottom, reshape(zb, Nx, Ny, 1))
    Oceananigans.BoundaryConditions.fill_halo_regions!(bottom)
    grid = ImmersedBoundaryGrid(underlying, PartialCellBottom(bottom; minimum_fractional_cell_height = 0.2);
                                active_cells_map = true)

    @info @sprintf("grid: B-SOSE i156 cells, %d x %d x %d, %.1f-%.1fE, faces %.4f to %.4f (rows %d-%d)",
                   Nx, Ny, Nz, longitude..., lat.faces[1], lat.faces[end], first(lat.rows), last(lat.rows))
    return (; grid, bottom, Nx, Ny, Nz, λc, φc = lat.centres, φf = lat.faces, rows = lat.rows, zb, halo_φc = lat.halo_centres,
              areas = lat.areas(1 / 6))
end
