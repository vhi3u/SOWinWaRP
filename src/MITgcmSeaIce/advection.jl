# advection.jl -- MITgcm checkpoint68u's sea-ice advection as B-SOSE i156 runs it (stage 2).
#
# Ported from pkg/seaice/seaice_advdiff.F, pkg/seaice/seaice_advection.F and pkg/generic_advdiff/gad_dst3_adv_x.F,
# gad_dst3_adv_y.F, for what i156 sets and builds:
#   SEAICEadvScheme = 30 (ENUM_DST3: third-order direct space-time, NO flux limiter; 33 would be the limited one),
#   used for HEFF, AREA and HSNOW (SEAICEadvSch* unset, so all take SEAICEadvScheme), SEAICEmultiDimAdvection TRUE
#   (the default for scheme 30 with generic_advdiff), SEAICE_ITD and SEAICE_VARIABLE_SALINITY off, no diffusion
#   (SEAICEdiffKh* unset = 0), C grid, no OBCS, not a cubed sphere, OLD_DST3_FORMULATION off.
#
# WHAT MITgcm DOES, per field, per step (seaice_model.F: dynsolver -> ADVDIFF -> reg_ridge -> growth):
#   uTrans = UICE * dyG * SIMaskU,  vTrans = VICE * dxG * SIMaskV            (SIMaskU: both neighbours wet)
#   X pass: af = DST3 x-flux of the field;   T1 = T0 - dt * maskC / rA * (af(i+1) - af(i))
#   Y pass: af = DST3 y-flux of T1;          T2 = T1 - dt * maskC / rA * (af(j+1) - af(j))
#   gFld = (T2 - T0) / dt;   field = HEFFM * (field + dt * gFld)
# always X first, then Y (nipass = 2, calc_fluxes_X = MOD(ipass,2) == 1: the order does not alternate). The fields
# are "extensive" (extensiveFld is a PARAMETER .TRUE. in seaice_advection.F): no divergence correction.
# The DST3 flux through the west face of cell i, with Rj = (T(i) - T(i-1)) * maskW(i) etc. and
# c = |u dt / dxC|, d0 = (2 - c)(1 - c)/6, d1 = (1 - c^2)/6:
#   F = ½(U + |U|) (T(i-1) + d0 Rj + d1 Rjm) + ½(U - |U|) (T(i) - d0 Rj - d1 Rjp)
# MITgcm runs this per tile with a 3-cell halo (the X pass also updates the halo rows the Y pass needs); for a
# periodic domain that is exactly the periodic-index version below.
#
# The domain is periodic in both directions (as MITgcm's is without exch2: walls come from land cells). The grid is
# MITgcm's own arrays (dxC, dyC, dxG, dyG, rA), so the port runs on any orthogonal grid: the uniform Cartesian
# reference channel (`AdvectionGrid(maskC, dx, dy)`), the spherical one (stage 4a, MITgcm's grid files) or
# NumericalEarth's. The per-face flux function `dst3_flux` is grid-agnostic and GPU-ready.

"""
    AdvectionGrid(maskC, dx, dy; ob = OpenBoundaries())
    AdvectionGrid(maskC, metrics; ob = OpenBoundaries())

A doubly periodic C grid for the sea-ice advection. `maskC` is HEFFM (1 ocean / 0 land, size Nx × Ny);
`maskW[i,j]` (SIMaskU) is 1 where cells (i-1,j) and (i,j) are both wet, `maskS[i,j]` (SIMaskV) where (i,j-1) and
(i,j) are; face (i,j) is the west/south face of cell (i,j), as in MITgcm. With numbers `dx`, `dy` (m) the grid is
uniform Cartesian; otherwise `metrics` holds MITgcm's arrays by name, each Nx × Ny: `dxC`, `dyC` (between
centres, on the west/south faces), `dxG`, `dyG` (the south/west cell edges) and `rA` (cell area).
`ob` places the open boundaries (boundaries.jl): the interior masks maskInC, maskInW, maskInS follow from it, and
the DST3 face masks are SIMaskU*maskInW, SIMaskV*maskInS (seaice_advection.F with ALLOW_OBCS).
"""
struct AdvectionGrid{M}
    maskC::M
    maskW::M
    maskS::M
    maskInC::M
    maskInW::M
    maskInS::M
    maskLocW::M
    maskLocS::M
    ob::OpenBoundaries
    dxG::M
    dyG::M
    recip_dxC::M
    recip_dyC::M
    recip_rA::M
end

Adapt.adapt_structure(to, g::AdvectionGrid) =
    AdvectionGrid(Adapt.adapt(to, g.maskC), Adapt.adapt(to, g.maskW), Adapt.adapt(to, g.maskS),
                  Adapt.adapt(to, g.maskInC), Adapt.adapt(to, g.maskInW), Adapt.adapt(to, g.maskInS),
                  Adapt.adapt(to, g.maskLocW), Adapt.adapt(to, g.maskLocS), g.ob, Adapt.adapt(to, g.dxG),
                  Adapt.adapt(to, g.dyG), Adapt.adapt(to, g.recip_dxC), Adapt.adapt(to, g.recip_dyC),
                  Adapt.adapt(to, g.recip_rA))

function face_masks(maskC)
    Nx, Ny = size(maskC)
    maskW = [maskC[i, j] * maskC[mod1(i - 1, Nx), j] for i in 1:Nx, j in 1:Ny]
    maskS = [maskC[i, j] * maskC[i, mod1(j - 1, Ny)] for i in 1:Nx, j in 1:Ny]
    return maskW, maskS
end

# MITgcm's recip_* arrays: 1/x where x is not zero (ini_masks_etc.F)
recip(A) = map(x -> iszero(x) ? zero(x) : 1 / x, A)

function AdvectionGrid(maskC::AbstractMatrix{FT}, dxG, dyG, recip_dxC, recip_dyC, recip_rA,
                       ob::OpenBoundaries) where FT
    maskW, maskS = face_masks(maskC)
    maskInC, maskInW, maskInS = interior_masks(maskC, maskW, maskS, ob)
    return AdvectionGrid(maskC, maskW, maskS, maskInC, maskInW, maskInS, maskW .* maskInW, maskS .* maskInS, ob,
                         dxG, dyG, recip_dxC, recip_dyC, recip_rA)
end

function AdvectionGrid(maskC::AbstractMatrix{FT}, metrics::NamedTuple; ob = OpenBoundaries()) where FT
    m = map(A -> FT.(A), metrics)
    return AdvectionGrid(maskC, m.dxG, m.dyG, recip(m.dxC), recip(m.dyC), recip(m.rA), ob)
end

function AdvectionGrid(maskC::AbstractMatrix{FT}, dx::Real, dy::Real; ob = OpenBoundaries()) where FT
    c(x) = fill(FT(x), size(maskC))
    return AdvectionGrid(maskC, c(dx), c(dy), c(1 / FT(dx)), c(1 / FT(dy)), c(1 / (FT(dx) * FT(dy))), ob)
end

"""
    dst3_flux(trans, vel, dt, recip_dc, Tm2, Tm1, T0, Tp1, mm1, m0, mp1)

gad_dst3_adv_x.F (and _y) for one face: the flux of a tracer through the face between the cells holding `Tm1`
(upstream for positive `trans`) and `T0`, with `Tm2` and `Tp1` the next cells out; `mm1`, `m0`, `mp1` the face
masks (maskW/maskS) of the faces at i-1, i, i+1; `trans` the volume transport through the face (u dyG SIMaskU),
`vel` the velocity there, `recip_dc` 1/dxC (1/dyC) at the face. MITgcm's operation order, so it agrees to the last bit.
"""
@inline function dst3_flux(trans, vel, dt, recip_dc, Tm2, Tm1, T0, Tp1, mm1, m0, mp1)
    Rjp = (Tp1 - T0) * mp1
    Rj  = (T0 - Tm1) * m0
    Rjm = (Tm1 - Tm2) * mm1
    c = abs(vel * dt * recip_dc)
    oneSixth = 1 / 6
    d0 = (2 - c) * (1 - c) * oneSixth
    d1 = (1 - c * c) * oneSixth
    return (trans + abs(trans)) / 2 * (Tm1 + (d0 * Rj + d1 * Rjm)) +
           (trans - abs(trans)) / 2 * (T0 - (d0 * Rj + d1 * Rjp))
end

"""
    ice_transports(u, v, g::AdvectionGrid) -> (uTrans, vTrans)

seaice_advdiff.F: uTrans = UICE * (dyG * SIMaskU), vTrans = VICE * (dxG * SIMaskV).
"""
ice_transports(u, v, g::AdvectionGrid) = (u .* (g.dyG .* g.maskW), v .* (g.dxG .* g.maskS))

# the X pass: the DST3 flux through every west face, from the field as it is
@kernel function _dst3_flux_x!(af, fld, u, uTrans, g, dt)
    i, j = @index(Global, NTuple)
    Nx = size(fld, 1)
    @inbounds begin
        im1, im2, ip1 = mod1(i - 1, Nx), mod1(i - 2, Nx), mod1(i + 1, Nx)
        af[i, j] = dst3_flux(uTrans[i, j], u[i, j], dt, g.recip_dxC[i, j], fld[im2, j], fld[im1, j], fld[i, j],
                             fld[ip1, j], g.maskLocW[im1, j], g.maskLocW[i, j], g.maskLocW[ip1, j])
    end
end

@kernel function _flux_div_x!(T1, fld, af, g, dt)
    i, j = @index(Global, NTuple)
    Nx = size(fld, 1)
    @inbounds T1[i, j] = fld[i, j] - dt * g.maskInC[i, j] * g.recip_rA[i, j] * (af[mod1(i + 1, Nx), j] - af[i, j])
end

# the Y pass: the flux through every south face, from the X-updated field
@kernel function _dst3_flux_y!(af, T1, v, vTrans, g, dt)
    i, j = @index(Global, NTuple)
    Ny = size(T1, 2)
    @inbounds begin
        jm1, jm2, jp1 = mod1(j - 1, Ny), mod1(j - 2, Ny), mod1(j + 1, Ny)
        af[i, j] = dst3_flux(vTrans[i, j], v[i, j], dt, g.recip_dyC[i, j], T1[i, jm2], T1[i, jm1], T1[i, j],
                             T1[i, jp1], g.maskLocS[i, jm1], g.maskLocS[i, j], g.maskLocS[i, jp1])
    end
end

@kernel function _flux_div_y!(T2, T1, af, g, dt)
    i, j = @index(Global, NTuple)
    Ny = size(T1, 2)
    @inbounds T2[i, j] = T1[i, j] - dt * g.maskInC[i, j] * g.recip_rA[i, j] * (af[i, mod1(j + 1, Ny)] - af[i, j])
end

# seaice_advdiff.F: gFld = (localTij - iceFld)/dt, then fld = HEFFM * (fld + dt * gFld)
@kernel function _advdiff_update!(fld, T2, maskC, dt)
    i, j = @index(Global, NTuple)
    @inbounds begin
        gFld = (T2[i, j] - fld[i, j]) / dt
        fld[i, j] = maskC[i, j] * (fld[i, j] + dt * gFld)
    end
end

"""
    advect!(fld, u, v, uTrans, vTrans, g::AdvectionGrid, dt; work = (similar(fld), similar(fld), similar(fld)))

One SEAICE_ADVECTION call plus seaice_advdiff.F's update, in place: X pass, then Y pass on the X-updated field, then
`fld = maskC * (fld + dt * (T2 - fld) / dt)`. `u`, `v` are UICE, VICE on the faces (already masked with SIMaskU/V,
as seaice_init_varia.F does to uIceFile/vIceFile).
"""
function advect!(fld, u, v, uTrans, vTrans, g::AdvectionGrid, dt; work = (similar(fld), similar(fld), similar(fld)))
    af, T1, T2 = work
    nd = size(fld)
    launch!(_dst3_flux_x!, fld, nd, af, fld, u, uTrans, g, dt)
    launch!(_flux_div_x!, fld, nd, T1, fld, af, g, dt)
    launch!(_dst3_flux_y!, fld, nd, af, T1, v, vTrans, g, dt)
    launch!(_flux_div_y!, fld, nd, T2, T1, af, g, dt)
    launch!(_advdiff_update!, fld, nd, fld, T2, g.maskC, dt)
    return fld
end

"""
    advect_ice!(HEFF, AREA, HSNOW, u, v, g::AdvectionGrid, dt)

seaice_advdiff.F without ITD: HEFF, then AREA, then HSNOW, each with the same transports (the fields do not
interact during advection). Follow with `reg_ridge` per cell, as seaice_model.F does.
"""
function advect_ice!(HEFF, AREA, HSNOW, u, v, g::AdvectionGrid, dt;
                     work = (similar(HEFF), similar(HEFF), similar(HEFF)))
    uTrans, vTrans = ice_transports(u, v, g)
    for fld in (HEFF, AREA, HSNOW)
        advect!(fld, u, v, uTrans, vTrans, g, dt; work)
    end
    return HEFF, AREA, HSNOW
end
