# grid.jl -- MITgcm checkpoint68u's spherical polar grid arrays (model/src/ini_spherical_polar_grid.F, without
# USE_BACKWARD_COMPATIBLE_GRID), for a grid uniform in longitude: what B-SOSE i156 computes for its own cells, so the
# port can run on the nest without MITgcm's grid files (stage 4d). Checked against MITgcm's DXC.data ... RAZ.data on
# the `sph` reference case (tools/mitgcm_reference/compare_dyn.jl, SCORE mitgcm_grid).

"""
    spherical_polar_metrics(yfaces, delX, Nx; rSphere = 6370e3)

MITgcm's grid arrays (Nx × Ny, uniform in longitude, `delX` degrees) for the rows whose face latitudes are `yfaces`
(degrees, south to north): `yfaces[1]` is the south face of the row BELOW the first (MITgcm's halo row, which
dyC, dyU, rAs and rAz of the first row read), `yfaces[2:Ny+1]` the south faces of rows 1..Ny and `yfaces[Ny+2]` the
north face of row Ny. Returns `(; dxC, dyC, dxG, dyG, rA, dxF, dyF, dxV, dyU, rAw, rAs, rAz, yC, yG, tanPhiAtU,
tanPhiAtV)`: the arrays `AdvectionGrid` and `DynamicsGrid` take, the centre and south-face latitudes, and the
metric-term tangents (`tanPhiAtU` at the latitude halfway between a row's faces, `tanPhiAtV` at its south face).
Written in MITgcm's order of operations.
"""
function spherical_polar_metrics(yfaces::AbstractVector, delX::Real, Nx::Integer; rSphere = 6370e3)
    FT = Float64
    Ny = length(yfaces) - 2
    Ny >= 1 || error("spherical_polar_metrics needs at least 3 face latitudes (one row and its halo row)")
    issorted(yfaces; lt = <=) || error("spherical_polar_metrics: the face latitudes must increase")
    deg2rad = FT(π) / 180
    R = FT(rSphere)
    dlon = FT(delX)
    # row r = 0..Ny: south face yG[r], spacing delY[r]; index r + 1 in these vectors
    yG = FT.(yfaces[1:Ny+1])
    delY = FT.(diff(yfaces))[1:Ny+1]
    yC = [0.25 * (((yG[k] + yG[k]) + yfaces[k+1]) + yfaces[k+1]) for k in 1:Ny+1]   # the 4 corners, MITgcm's sum
    dxF_r = [R * cos(yC[k] * deg2rad) * dlon * deg2rad for k in 1:Ny+1]
    dyF_r = [R * delY[k] * deg2rad for k in 1:Ny+1]
    dxG_r = [(d = R * cos(deg2rad * (0.5 * (yG[k] + yG[k]))) * dlon * deg2rad; d < 1 ? zero(FT) : d) for k in 1:Ny+1]
    rA_r = [R * R * dlon * deg2rad * abs(sin((yG[k] + delY[k]) * deg2rad) - sin(yG[k] * deg2rad))
            for k in 1:Ny+1]
    row(f) = [f(j + 1) for j in 1:Ny]                       # row j of the grid is index j + 1
    col(v) = repeat(permutedims(v), Nx)                      # Nx × Ny, the same in every column
    dxF = row(k -> dxF_r[k]); dyF = row(k -> dyF_r[k])
    dxG = row(k -> dxG_r[k]); dyG = row(k -> dyF_r[k])
    dxC = row(k -> 0.5 * (dxF_r[k] + dxF_r[k]))
    dyC = row(k -> 0.5 * (dyF_r[k] + dyF_r[k-1]))
    dxV = row(k -> 0.5 * (dxG_r[k] + dxG_r[k]))
    dyU = row(k -> 0.5 * (dyF_r[k] + dyF_r[k-1]))
    rA = row(k -> rA_r[k])
    rAw = row(k -> 0.5 * (rA_r[k] + rA_r[k]))
    rAs = row(k -> (lat = yC[k]; dlat = 0.5 * (delY[k] + delY[k-1]);
                    (abs(lat) > 90 || abs(lat - dlat) > 90) ? zero(FT) :
                    R * R * dlon * deg2rad * abs(sin(lat * deg2rad) - sin((lat - dlat) * deg2rad))))
    rAz = row(k -> (lat = 0.5 * (yG[k] + yfaces[k+1]); dl = 0.5 * (dlon + dlon); dlat = 0.5 * (delY[k] + delY[k-1]);
                    (abs(lat) > 90 || abs(lat - dlat) > 90) ? zero(FT) :
                    R * R * dl * deg2rad * abs(sin(lat * deg2rad) - sin((lat - dlat) * deg2rad))))
    tanU = row(k -> tan(0.5 * (yG[k] + yfaces[k+1]) * deg2rad))
    tanV = row(k -> tan(0.5 * (yG[k] + yG[k]) * deg2rad))
    return (; dxC = col(dxC), dyC = col(dyC), dxG = col(dxG), dyG = col(dyG), rA = col(rA), dxF = col(dxF),
              dyF = col(dyF), dxV = col(dxV), dyU = col(dyU), rAw = col(rAw), rAs = col(rAs), rAz = col(rAz),
              yC = col(row(k -> yC[k])), yG = col(row(k -> yG[k])), tanPhiAtU = col(tanU), tanPhiAtV = col(tanV))
end
