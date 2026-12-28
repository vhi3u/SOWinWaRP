# bsose_native_grid.jl -- B-SOSE iteration 156's own latitudes, for a nest on B-SOSE's exact grid (cpl_bsgrid).
#
# i156 is 1/6° in longitude and Mercator-like in latitude: Δφ = Δλ cos φ, 0.057° at 70S to 0.117° at 45S, so its
# cells are square (6.3 km at 70S, 13.1 km at 45S). Our earlier nests used a uniform 1/6° in latitude, gathering 1-3
# B-SOSE rows per cell. On B-SOSE's own grid the parent and the child share every cell centre and face: the
# bathymetry, the initial state, the boundary bands and the ice come over cell for cell, with no regridding.
#
# FACES come from YG of the monthly Vvel file (grid.nc's XG/YG are zero-padded, unusable). B-SOSE's YG row j is the
# south face of YC row j. They are checked against YC: each centre must lie between its faces, at their midpoint (MITgcm's
# spherical grid puts yC at yG + ΔyG/2), and Δφ must follow cos φ / 6 (Mercator).
# The box edges snap to the faces nearest the asked-for latitudes.
#
#     g = bsose_native_latitudes(dir; south = -70.0, north = -45.0)
#     g.faces            Ny + 1 face latitudes, south to north (the grid's `latitude`)
#     g.centres          Ny centre latitudes (B-SOSE's YC on those rows)
#     g.rows             B-SOSE row indices of the nest's rows (j = 1 is B-SOSE row first(g.rows))
#     g.halo_centres(h)  YC for rows 1-h:Ny+h (beyond the nest, B-SOSE's own rows)
#     g.areas(Δλ)        cell areas (m²) of a Δλ-degree column, by row, from the faces
#
# Needs only NCDatasets. Safe to include twice.

if !@isdefined(bsose_native_latitudes)

function _bsose_monthly_file(dir, token)
    want = lowercase("$(token)_bsoseI156_2013to2024_monthly.nc")
    hits = filter(f -> lowercase(f) == want, readdir(dir))
    isempty(hits) && error("no $(token)_bsoseI156_2013to2024_monthly.nc in $dir: B-SOSE's latitudes are read from it")
    return joinpath(dir, first(hits))
end

# a 1-D axis whether the file stores it as a vector or as a 2-D coordinate array
function _bsose_axis(ds, name, dim)
    v = ds[name]
    ndims(v) == 1 && return Float64.(coalesce.(v[:], NaN))
    A = Float64.(coalesce.(v[:, :], NaN))
    return dim == 1 ? A[:, 1] : A[1, :]
end

function bsose_native_latitudes(dir; south = -70.0, north = -45.0)
    yc = NCDataset(ds -> _bsose_axis(ds, "YC", 2), _bsose_monthly_file(dir, "Theta"))
    yg = NCDataset(ds -> _bsose_axis(ds, "YG", 2), _bsose_monthly_file(dir, "Vvel"))
    n = min(length(yc), length(yg))
    jS = argmin(abs.(yg[1:n] .- south))
    jN = argmin(abs.(yg[1:n] .- north))
    (jN > jS + 1 && jN <= n) || error("B-SOSE's YG has no rows between $south and $north")
    rows = jS:jN-1
    faces, centres = yg[jS:jN], yc[rows]

    issorted(faces; lt = <=) || error("B-SOSE's YG is not strictly increasing over $(faces[1]) to $(faces[end])")
    all(faces[1:end-1] .< centres .< faces[2:end]) || error("B-SOSE's YC does not lie between its YG faces")
    mid = maximum(abs.(centres .- (faces[1:end-1] .+ faces[2:end]) ./ 2))
    mid < 1e-4 || error("B-SOSE's YC is up to $(mid)° off its faces' midpoints: Oceananigans would put the centres elsewhere")
    mercator = maximum(abs.(diff(faces) ./ (cosd.(centres) ./ 6) .- 1))
    mercator < 0.02 || @warn "B-SOSE's Δφ departs from cos φ / 6 by up to $(round(100mercator; digits = 1)) %"

    halo_centres(h) = (first(rows) - h >= 1 && last(rows) + h <= length(yc)) ? yc[first(rows)-h:last(rows)+h] :
                      error("B-SOSE has fewer than $h rows beyond the nest")
    areas(Δλ) = [6.371e6^2 * deg2rad(Δλ) * (sind(faces[j+1]) - sind(faces[j])) for j in eachindex(centres)]
    return (; faces, centres, rows, halo_centres, areas)
end

end # !@isdefined
