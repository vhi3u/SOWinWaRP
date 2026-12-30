# boundaries.jl -- MITgcm checkpoint68u's sea ice at open boundaries (pkg/obcs), as a regional MITgcm nested in
# B-SOSE would run it (stage 4b). B-SOSE itself never used it: its only open side is the north at ~30°S, with no ice
# files. Ported from obcs_init_fixed.F (the interior masks), obcs_apply_uvice.F, obcs_apply_seaice.F and the
# OBCS branches of the sea-ice routines, with checkpoint68u's default OBCS options (no OBCS_UVICE_OLD, no ice sponge,
# no smoothing or convergence limiting) and OBCS_uvApplyFac = 1.
#
# WHAT MITgcm DOES. An open boundary is a row or column of cells INSIDE the grid (OB_Jn, OB_Js, OB_Ie, OB_Iw) whose
# state is prescribed. Its cells and everything beyond are outside the "interior" (maskInC = 0). The face between
# the boundary cell and the interior stays interior (the normal velocity there is the boundary's own); faces along
# and beyond the boundary do not (maskInW, maskInS):
#   north (row jn):  maskInW(:, jn) = 0                        south (row js):  maskInW(:, js) = 0, maskInS(:, js) = 0
#   east (col ie):   maskInS(ie, :) = 0                        west (col iw):   maskInW(iw, :) = 0, maskInS(iw, :) = 0
# Each step:
#   seaice_dynsolver.F, after the forcing and before the LSR: OBCS_APPLY_UVICE sets the ice velocity on the boundary:
#     first the velocity ALONG each boundary (north, south: u on the boundary row; east, west: v on the boundary
#     column), then the NORMAL one (north: v at jn and jn+1; south: v at js+1 and js; east: u at ie and ie+1;
#     west: u at iw+1 and iw), each side in the order north, south, east, west, each value times the face's
#     SIMaskU/V. At a corner the later side wins.
#   seaice_lsr.F: every u face with maskInC(i)*maskInC(i-1) = 0 (and v face with maskInC(j)*maskInC(j-1) = 0) is a
#     fixed row of the line solve: A = C = 0, B = 1, no coupling to the neighbouring lines, right-hand side = uIce.
#   seaice_calc_strainrates.F: e11, e22 times maskInC (no gradient beyond the boundary).
#   seaice_oceandrag_coeffs.F: the ice-ocean velocity difference times maskInW/maskInS.
#   seaice_advection.F: the DST3 face masks are SIMaskU*maskInW, and only interior cells are updated (maskInC).
#   seaice_model.F, after the thermodynamics: OBCS_APPLY_SEAICE sets HEFF, AREA, HSNOW on the boundary cells
#     (north, south, east, west in that order).
# Without open boundaries maskInC = HEFFM, maskInW = SIMaskU, maskInS = SIMaskV, and all of this reduces to what
# stages 1-3 do.
#
# The port's domain is the array itself: a boundary must lie on it, and nothing wraps across an open side (the
# periodic wrap the rest of the port uses only ever reaches cells that these masks switch off).

"""
    OpenBoundaries(; west = nothing, east = nothing, south = nothing, north = nothing)

Where the open boundaries are: the column (west, east) or row (south, north) of boundary cells, or `nothing` for a
closed side. A straight side spans the whole domain, as MITgcm's OB_Iw/OB_Ie/OB_Js/OB_Jn do in a regional set-up.
"""
Base.@kwdef struct OpenBoundaries
    west::Union{Nothing, Int} = nothing
    east::Union{Nothing, Int} = nothing
    south::Union{Nothing, Int} = nothing
    north::Union{Nothing, Int} = nothing
end

has_open_boundaries(ob::OpenBoundaries) = any(!isnothing, (ob.west, ob.east, ob.south, ob.north))

"""
    BoundaryIce(; west = nothing, east = nothing, south = nothing, north = nothing)

The prescribed sea ice on each open side: a NamedTuple `(h, a, sn, u, v)` of vectors along the side (length Ny
for west/east, Nx for south/north) -- HEFF (m), AREA, HSNOW (m), and the ice velocity components u, v (m/s) as
MITgcm's OB*uice, OB*vice -- or `nothing`.
"""
Base.@kwdef struct BoundaryIce{W, E, S, N}
    west::W = nothing
    east::E = nothing
    south::S = nothing
    north::N = nothing
end

"""
    interior_masks(maskC, maskW, maskS, ob::OpenBoundaries) -> (maskInC, maskInW, maskInS)

obcs_init_fixed.F for straight open sides at `ob`: zero on and beyond the boundary cells, the normal face of each
boundary kept in the interior.
"""
function interior_masks(maskC, maskW, maskS, ob::OpenBoundaries)
    Nx, Ny = size(maskC)
    inside = ones(eltype(maskC), Nx, Ny)
    ob.west === nothing || (inside[1:ob.west, :] .= 0)
    ob.east === nothing || (inside[ob.east:Nx, :] .= 0)
    ob.south === nothing || (inside[:, 1:ob.south] .= 0)
    ob.north === nothing || (inside[:, ob.north:Ny] .= 0)
    # faces: interior where either neighbour is interior (the boundary's normal face stays in)
    maskInW = [maskW[i, j] * max(inside[mod1(i - 1, Nx), j], inside[i, j]) for i in 1:Nx, j in 1:Ny]
    maskInS = [maskS[i, j] * max(inside[i, mod1(j - 1, Ny)], inside[i, j]) for i in 1:Nx, j in 1:Ny]
    # then zero along and beyond each boundary (obcs_init_fixed.F, OB_ApplX/Y cells out, in the domain only)
    inrange(r, N) = filter(k -> 1 <= k <= N, r)
    if ob.east !== nothing
        maskInW[inrange(ob.east+1:ob.east+2, Nx), :] .= 0
        maskInS[inrange(ob.east:ob.east+2, Nx), :] .= 0
    end
    if ob.west !== nothing
        maskInW[inrange(ob.west-1:ob.west, Nx), :] .= 0
        maskInS[inrange(ob.west-2:ob.west, Nx), :] .= 0
    end
    if ob.north !== nothing
        maskInS[:, inrange(ob.north+1:ob.north+2, Ny)] .= 0
        maskInW[:, inrange(ob.north:ob.north+2, Ny)] .= 0
    end
    if ob.south !== nothing
        maskInS[:, inrange(ob.south-1:ob.south, Ny)] .= 0
        maskInW[:, inrange(ob.south-2:ob.south, Ny)] .= 0
    end
    return maskC .* inside, maskInW, maskInS
end

"""
    apply_boundary_velocity!(uIce, vIce, g, bice::BoundaryIce; fac = 1)

obcs_apply_uvice.F: the prescribed ice velocity on the open sides, along-boundary components first, then normal
ones (`fac` is OBCS_uvApplyFac: the normal velocity is also put on the face beyond the boundary cell when >= 0).
`g` is the AdvectionGrid (its `ob`, `maskW`, `maskS`).
"""
function apply_boundary_velocity!(uIce, vIce, g, bice::BoundaryIce; fac = 1.0)
    ob = g.ob; mU = g.maskW; mV = g.maskS
    Nx, Ny = size(uIce)
    # along each side
    if ob.north !== nothing && bice.north !== nothing
        jb = ob.north
        for i in 1:Nx; uIce[i, jb] = bice.north.u[i] * mU[i, jb]; end
    end
    if ob.south !== nothing && bice.south !== nothing
        jb = ob.south
        for i in 1:Nx; uIce[i, jb] = bice.south.u[i] * mU[i, jb]; end
    end
    if ob.east !== nothing && bice.east !== nothing
        ib = ob.east
        for j in 1:Ny; vIce[ib, j] = bice.east.v[j] * mV[ib, j]; end
    end
    if ob.west !== nothing && bice.west !== nothing
        ib = ob.west
        for j in 1:Ny; vIce[ib, j] = bice.west.v[j] * mV[ib, j]; end
    end
    # normal to each side
    if ob.north !== nothing && bice.north !== nothing
        jb = ob.north
        for i in 1:Nx
            vIce[i, jb] = bice.north.v[i] * mV[i, jb]
            (fac >= 0 && jb + 1 <= Ny) && (vIce[i, jb+1] = bice.north.v[i] * mV[i, jb] * fac)
        end
    end
    if ob.south !== nothing && bice.south !== nothing
        jb = ob.south
        for i in 1:Nx
            jb + 1 <= Ny && (vIce[i, jb+1] = bice.south.v[i] * mV[i, jb+1])
            (fac >= 0 && jb + 1 <= Ny) && (vIce[i, jb] = bice.south.v[i] * mV[i, jb+1] * fac)
        end
    end
    if ob.east !== nothing && bice.east !== nothing
        ib = ob.east
        for j in 1:Ny
            uIce[ib, j] = bice.east.u[j] * mU[ib, j]
            (fac >= 0 && ib + 1 <= Nx) && (uIce[ib+1, j] = bice.east.u[j] * mU[ib, j] * fac)
        end
    end
    if ob.west !== nothing && bice.west !== nothing
        ib = ob.west
        for j in 1:Ny
            ib + 1 <= Nx && (uIce[ib+1, j] = bice.west.u[j] * mU[ib+1, j])
            (fac >= 0 && ib + 1 <= Nx) && (uIce[ib, j] = bice.west.u[j] * mU[ib+1, j] * fac)
        end
    end
    return uIce, vIce
end

"""
    apply_boundary_ice!(HEFF, AREA, HSNOW, g, bice::BoundaryIce)

obcs_apply_seaice.F: the prescribed HEFF, AREA, HSNOW on the boundary cells, north, south, east, west (a corner
takes the last side's value). Call it after the thermodynamics (or reg_ridge), as seaice_model.F does.
"""
function apply_boundary_ice!(HEFF, AREA, HSNOW, g, bice::BoundaryIce)
    ob = g.ob
    Nx, Ny = size(HEFF)
    put!(i, j, b, k) = (HEFF[i, j] = b.h[k]; AREA[i, j] = b.a[k]; HSNOW[i, j] = b.sn[k])
    (ob.north === nothing || bice.north === nothing) || foreach(i -> put!(i, ob.north, bice.north, i), 1:Nx)
    (ob.south === nothing || bice.south === nothing) || foreach(i -> put!(i, ob.south, bice.south, i), 1:Nx)
    (ob.east === nothing || bice.east === nothing) || foreach(j -> put!(ob.east, j, bice.east, j), 1:Ny)
    (ob.west === nothing || bice.west === nothing) || foreach(j -> put!(ob.west, j, bice.west, j), 1:Ny)
    return HEFF, AREA, HSNOW
end
