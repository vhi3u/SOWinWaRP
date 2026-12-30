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
closed side (stored as 0, so the struct is plain bits and goes into GPU kernels). A straight side spans the whole
domain, as MITgcm's OB_Iw/OB_Ie/OB_Js/OB_Jn do in a regional set-up.
"""
struct OpenBoundaries
    west::Int
    east::Int
    south::Int
    north::Int
end

OpenBoundaries(; west = nothing, east = nothing, south = nothing, north = nothing) =
    OpenBoundaries(something(west, 0), something(east, 0), something(south, 0), something(north, 0))

is_open_side(side::Int) = side != 0
has_open_boundaries(ob::OpenBoundaries) = any(is_open_side, (ob.west, ob.east, ob.south, ob.north))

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

Adapt.adapt_structure(to, b::BoundaryIce) =
    BoundaryIce(Adapt.adapt(to, b.west), Adapt.adapt(to, b.east), Adapt.adapt(to, b.south), Adapt.adapt(to, b.north))

"""
    interior_masks(maskC, maskW, maskS, ob::OpenBoundaries) -> (maskInC, maskInW, maskInS)

obcs_init_fixed.F for straight open sides at `ob`: zero on and beyond the boundary cells, the normal face of each
boundary kept in the interior. On the CPU (build the grid there, then `on_device`).
"""
function interior_masks(maskC, maskW, maskS, ob::OpenBoundaries)
    Nx, Ny = size(maskC)
    inside = ones(eltype(maskC), Nx, Ny)
    is_open_side(ob.west) && (inside[1:ob.west, :] .= 0)
    is_open_side(ob.east) && (inside[ob.east:Nx, :] .= 0)
    is_open_side(ob.south) && (inside[:, 1:ob.south] .= 0)
    is_open_side(ob.north) && (inside[:, ob.north:Ny] .= 0)
    # faces: interior where either neighbour is interior (the boundary's normal face stays in)
    maskInW = [maskW[i, j] * max(inside[mod1(i - 1, Nx), j], inside[i, j]) for i in 1:Nx, j in 1:Ny]
    maskInS = [maskS[i, j] * max(inside[i, mod1(j - 1, Ny)], inside[i, j]) for i in 1:Nx, j in 1:Ny]
    # then zero along and beyond each boundary (obcs_init_fixed.F, OB_ApplX/Y cells out, in the domain only)
    inrange(r, N) = filter(k -> 1 <= k <= N, r)
    if is_open_side(ob.east)
        maskInW[inrange(ob.east+1:ob.east+2, Nx), :] .= 0
        maskInS[inrange(ob.east:ob.east+2, Nx), :] .= 0
    end
    if is_open_side(ob.west)
        maskInW[inrange(ob.west-1:ob.west, Nx), :] .= 0
        maskInS[inrange(ob.west-2:ob.west, Nx), :] .= 0
    end
    if is_open_side(ob.north)
        maskInS[:, inrange(ob.north+1:ob.north+2, Ny)] .= 0
        maskInW[:, inrange(ob.north:ob.north+2, Ny)] .= 0
    end
    if is_open_side(ob.south)
        maskInS[:, inrange(ob.south-1:ob.south, Ny)] .= 0
        maskInW[:, inrange(ob.south-2:ob.south, Ny)] .= 0
    end
    return maskC .* inside, maskInW, maskInS
end

# one boundary line: dest[i, jdst] = vals[i] * mask[i, jmask] * fac along a row, or dest[idst, j] along a column
@kernel function _set_row!(dest, vals, mask, jdst, jmask, fac)
    i = @index(Global)
    @inbounds dest[i, jdst] = vals[i] * mask[i, jmask] * fac
end

@kernel function _set_col!(dest, vals, mask, idst, imask, fac)
    j = @index(Global)
    @inbounds dest[idst, j] = vals[j] * mask[imask, j] * fac
end

@kernel function _set_ice_row!(HEFF, AREA, HSNOW, h, a, sn, jb)
    i = @index(Global)
    @inbounds begin
        HEFF[i, jb] = h[i]; AREA[i, jb] = a[i]; HSNOW[i, jb] = sn[i]
    end
end

@kernel function _set_ice_col!(HEFF, AREA, HSNOW, h, a, sn, ib)
    j = @index(Global)
    @inbounds begin
        HEFF[ib, j] = h[j]; AREA[ib, j] = a[j]; HSNOW[ib, j] = sn[j]
    end
end

"""
    apply_boundary_velocity!(uIce, vIce, g, bice::BoundaryIce; fac = 1)

obcs_apply_uvice.F: the prescribed ice velocity on the open sides, along-boundary components first, then normal
ones (`fac` is OBCS_uvApplyFac: the normal velocity is also put on the face beyond the boundary cell when >= 0).
`g` is the AdvectionGrid (its `ob`, `maskW`, `maskS`). One kernel per side and component, in MITgcm's order, so a
corner takes the later side's value. (A value times 1.0 is itself, so the unscaled writes carry `fac = 1`.)
"""
function apply_boundary_velocity!(uIce, vIce, g, bice::BoundaryIce; fac = 1.0)
    ob = g.ob; mU = g.maskW; mV = g.maskS
    Nx, Ny = size(uIce)
    one_ = one(eltype(uIce))
    row!(A, vals, M, jd, jm, f) = launch!(_set_row!, A, (Nx,), A, vals, M, jd, jm, f)
    col!(A, vals, M, id, im, f) = launch!(_set_col!, A, (Ny,), A, vals, M, id, im, f)
    N = is_open_side(ob.north) && bice.north !== nothing
    S = is_open_side(ob.south) && bice.south !== nothing
    E = is_open_side(ob.east) && bice.east !== nothing
    W = is_open_side(ob.west) && bice.west !== nothing
    # along each side
    N && row!(uIce, bice.north.u, mU, ob.north, ob.north, one_)
    S && row!(uIce, bice.south.u, mU, ob.south, ob.south, one_)
    E && col!(vIce, bice.east.v, mV, ob.east, ob.east, one_)
    W && col!(vIce, bice.west.v, mV, ob.west, ob.west, one_)
    # normal to each side
    if N
        jb = ob.north
        row!(vIce, bice.north.v, mV, jb, jb, one_)
        (fac >= 0 && jb + 1 <= Ny) && row!(vIce, bice.north.v, mV, jb + 1, jb, fac)
    end
    if S
        jb = ob.south
        jb + 1 <= Ny && row!(vIce, bice.south.v, mV, jb + 1, jb + 1, one_)
        (fac >= 0 && jb + 1 <= Ny) && row!(vIce, bice.south.v, mV, jb, jb + 1, fac)
    end
    if E
        ib = ob.east
        col!(uIce, bice.east.u, mU, ib, ib, one_)
        (fac >= 0 && ib + 1 <= Nx) && col!(uIce, bice.east.u, mU, ib + 1, ib, fac)
    end
    if W
        ib = ob.west
        ib + 1 <= Nx && col!(uIce, bice.west.u, mU, ib + 1, ib + 1, one_)
        (fac >= 0 && ib + 1 <= Nx) && col!(uIce, bice.west.u, mU, ib, ib + 1, fac)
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
    row!(b, jb) = launch!(_set_ice_row!, HEFF, (Nx,), HEFF, AREA, HSNOW, b.h, b.a, b.sn, jb)
    col!(b, ib) = launch!(_set_ice_col!, HEFF, (Ny,), HEFF, AREA, HSNOW, b.h, b.a, b.sn, ib)
    (is_open_side(ob.north) && bice.north !== nothing) && row!(bice.north, ob.north)
    (is_open_side(ob.south) && bice.south !== nothing) && row!(bice.south, ob.south)
    (is_open_side(ob.east) && bice.east !== nothing) && col!(bice.east, ob.east)
    (is_open_side(ob.west) && bice.west !== nothing) && col!(bice.west, ob.west)
    return HEFF, AREA, HSNOW
end
