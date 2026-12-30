# dynamics.jl -- MITgcm checkpoint68u's sea-ice dynamics as B-SOSE i156 runs it (stage 3).
#
# Ported from pkg/seaice/seaice_dynsolver.F, seaice_get_dynforcing.F, seaice_calc_ice_strength.F, seaice_lsr.F
# (SEAICE_LSR, _CALC_COEFFS, _RHSU/V, _TRIDIAGU/V), seaice_calc_strainrates.F, seaice_calc_viscosities.F,
# seaice_oceandrag_coeffs.F and seaice_ocean_stress.F, preprocessed with B-SOSE's SEAICE_OPTIONS.h (+ CLIPVELS):
# C grid, LSR (Picard + line successive over-relaxation), SEAICE_ZETA_SMOOTHREG, no EVP/JFNK/Krylov, no grounding,
# no momentum advection, no BDF2, no strength-implicit coupling, no truncated ellipse. i156's data.seaice:
# SEAICE_no_slip F, drag 0.002, waterTurnAngle 17, nonLinIterMax 2, LSR_ERROR 1e-5, pressReplFac 0, strength 15e3,
# cStar 15, clipVelocities T; the rest defaults (waterDrag 0.0055 * rhoConst, dWatMin 0.25, eccentricity 2,
# zetaMaxFac 2.5e8, zetaMin 0, deltaMin = SEAICE_EPS 1e-10, LSRrelax 0.95, linear iterations <= 1500 checked every
# 2, etaZmethod 3, tilt on, snow mass on, surface stress scaled by the area, ocean stress updated).
#
# ONE STEP (seaice_dynsolver.F, every step since deltaTdyn = deltaTtherm):
#   air stress on the ice from the wind relative to the ice (TAUX/TAUY, scaled by the face area)
#   + the tilt: - m_ice g d(eta + (rhoIce HEFF + rhoSnow HSNOW)/rhoConst)/dx   (ATMOSPHERIC_LOADING, real FW flux)
#   ice strength P = P* HEFF exp(-C*(1 - AREA)), zetaMax = 2.5e8 P
#   2 Picard passes (the 2nd restarts from the mean of the old and the 1st-pass velocity), each:
#     strain rates -> viscosities -> ocean drag -> forcing + Coriolis -> RHS -> tridiagonal coefficients ->
#     up to 1500 LSR sweeps (x-lines for u, y-lines for v, over-relaxation 0.95; every 2nd sweep the largest
#     change is checked against 1e-5 m/s, and if it grew the relaxation factor drops to 0 for the rest of the pass)
#   ocean stress (computed, not yet passed on), then clip u, v to +-0.40 m/s.
#
# THE TILES. MITgcm's LSR is a block method: each tile solves its lines over its interior plus SEAICE_OLx
# (= OLx - 2) halo cells, rows in order (each row uses the row below as already updated in this sweep), with
# the cells beyond from the halo, i.e. the neighbouring tile's values at the start of the sweep. The answer
# therefore depends on the tile layout; `DynamicsGrid` takes it (`tile`, `halo`) so the port reproduces any
# layout. Everything else in the step does not depend on the tiles.
#
# THE GRID. MITgcm's own arrays (DynamicsGrid): dxF, dyF, dxV, dyU, rAz, rAw, rAs, fCori at centres and the
# metric-term coefficients k1AtC, k2AtC, k1AtZ, k2AtZ (seaice_init_fixed.F). On the uniform Cartesian reference
# they are constants and the k's are zero; on a spherical polar grid (B-SOSE's, stage 4a) k1 = 0,
# k2AtC = -tan(phi at C)/rSphere and k2AtZ = -tan(phi at V)/rSphere (SEAICEuseMetricTerms, default TRUE).
# Arithmetic is written in MITgcm's order of operations so the two agree to round-off.

"""
    DynamicsParameters(; Δt, kwargs...)

MITgcm's dynamics constants as B-SOSE i156 sets them (`i156_dynamics` fills them in). `ρ₀` is rhoConst,
`air_drag`/`water_drag` are SEAICE_drag/SEAICE_waterDrag (the water drag is multiplied by ρ₀ as MITgcm does).
"""
Base.@kwdef struct DynamicsParameters{FT}
    Δt::FT
    ρ_ice::FT = 910.0
    ρ_snow::FT = 330.0
    ρ_air::FT = 1.2                 # EXF's atmrho when EXF is on
    ρ₀::FT = 1035.0                 # rhoConst (= rhoNil)
    gravity::FT = 9.81
    sIceLoadFac::FT = 1.0
    air_drag::FT = 0.002            # i156 (default 0.001)
    water_drag::FT = 0.0055
    air_turn::FT = 0.0              # degrees
    water_turn::FT = 17.0           # i156 (default 0)
    dWatMin::FT = 0.25
    strength::FT = 15.0e3           # i156 (default 2.75e4)
    cStar::FT = 15.0                # i156 (default 20)
    area_max::FT = 1.0
    zetaMaxFac::FT = 2.5e8
    zetaMin::FT = 0.0
    eccen::FT = 2.0
    eccfr::FT = 2.0                 # = eccen when unset
    tensilFac::FT = 0.0
    pressReplFac::FT = 0.0          # i156 (default 1)
    deltaMin::FT = 1.0e-10          # = SEAICE_EPS when unset
    eps::FT = 1.0e-10
    eps_sq::FT = 1.0e-20
    relaxU::FT = 0.95
    relaxV::FT = 0.95
    lsr_error::FT = 1.0e-5          # i156 (default 1e-5 too)
    nonlin_iters::Int = 2           # i156
    linear_iters::Int = 1500
    ncheck::Int = 2
    clip::FT = 0.40                 # SEAICE_clipVelocities (i156), SEAICE_ALLOW_CLIPVELS
end

"""
    i156_dynamics(FT = Float64; Δt, ρ₀ = 1035, kwargs...)

The dynamics constants of B-SOSE iteration 156 (see `DynamicsParameters` for which come from its data.seaice).
"""
i156_dynamics(FT = Float64; Δt, ρ₀ = 1035.0, kwargs...) =
    DynamicsParameters{FT}(; Δt = FT(Δt), ρ₀ = FT(ρ₀), kwargs...)

"""
    DynamicsGrid(adv::AdvectionGrid, f::Real; tile = size(adv.maskC), halo = (1, 1))
    DynamicsGrid(adv::AdvectionGrid, metrics, fCori; tanPhiAtU = nothing, tanPhiAtV = nothing,
                 rSphere = 6370e3, tile, halo)

The advection grid plus what the dynamics needs, and MITgcm's tile layout for the LSR solver: `tile = (sNx, sNy)`
cells per tile (they must divide the domain), `halo = (SEAICE_OLx, SEAICE_OLy)` (MITgcm's default OLx - 2, OLy - 2).

With a number `f` the grid is the uniform Cartesian f-plane (spacings from `adv`, no metric terms). Otherwise
`metrics` holds MITgcm's arrays by name, each Nx × Ny: `dxF`, `dyF` (cell widths through the centre), `dxV` (at the
corner, along x), `dyU` (at the corner, along y), `rAz` (corner area), `rAw`, `rAs` (west/south face areas);
`fCori` is the Coriolis parameter at the centres (an array). For a spherical polar grid pass `tanPhiAtU`
(tan of the latitude of the centre row) and `tanPhiAtV` (of the south face row), each Nx × Ny, and `rSphere`.
"""
struct DynamicsGrid{G, M}
    adv::G
    dxF::M; dyF::M; dxV::M; dyU::M
    recip_dxF::M; recip_dyF::M; recip_dxV::M; recip_dyU::M
    rAz::M; recip_rAw::M; recip_rAs::M
    fCori::M
    k1AtC::M; k2AtC::M; k1AtZ::M; k2AtZ::M
    tile::Tuple{Int, Int}
    halo::Tuple{Int, Int}
end

function DynamicsGrid(adv::AdvectionGrid, metrics::NamedTuple, fCori::AbstractMatrix;
                      tanPhiAtU = nothing, tanPhiAtV = nothing, rSphere = 6370e3,
                      tile = size(adv.maskC), halo = (1, 1))
    FT = eltype(adv.maskC)
    Nx, Ny = size(adv.maskC)
    (Nx % tile[1] == 0 && Ny % tile[2] == 0) || error("tile $tile does not divide the domain ($Nx, $Ny)")
    m = map(A -> FT.(A), metrics)
    z = zeros(FT, Nx, Ny)
    if tanPhiAtU === nothing
        k2AtC, k2AtZ = z, copy(z)
    else
        recip_rSphere = 1 / FT(rSphere)
        k2AtC = -FT.(tanPhiAtU) .* recip_rSphere
        k2AtZ = -FT.(tanPhiAtV) .* recip_rSphere
    end
    return DynamicsGrid(adv, m.dxF, m.dyF, m.dxV, m.dyU, recip(m.dxF), recip(m.dyF), recip(m.dxV), recip(m.dyU),
                        m.rAz, recip(m.rAw), recip(m.rAs), FT.(fCori), copy(z), k2AtC, copy(z), k2AtZ, tile, halo)
end

function DynamicsGrid(adv::AdvectionGrid, f::Real; tile = size(adv.maskC), halo = (1, 1))
    FT = eltype(adv.maskC)
    dx, dy = adv.dxG[1, 1], adv.dyG[1, 1]
    c(x) = fill(FT(x), size(adv.maskC))
    metrics = (dxF = c(dx), dyF = c(dy), dxV = c(dx), dyU = c(dy), rAz = c(dx * dy), rAw = c(dx * dy), rAs = c(dx * dy))
    return DynamicsGrid(adv, metrics, c(f); tile, halo)
end

"""
    DynamicsWorkspace(Nx, Ny, FT = Float64)

Every array the step needs, allocated once. After `dynamics_step!` it holds the last pass's fields, as MITgcm's
diagnostics see them: `zeta`, `eta`, `press`, `deltaC`, `e11`, `e22`, `e12`, `DWATN`, `taux`, `tauy`.
"""
struct DynamicsWorkspace{A}
    taux::A; tauy::A; massC::A; massU::A; massV::A; phi::A; fx0::A; fy0::A
    press0::A; zMax::A; uNm1::A; vNm1::A; fxTmp::A; fyTmp::A; uC::A; vC::A
    e11::A; e22::A; e12::A; zeta::A; eta::A; etaZ::A; zetaZ::A; press::A; deltaC::A
    DWATN::A; epz::A; zme::A; areaW::A; areaS::A; FX::A; FY::A; rhsU::A; rhsV::A
    AU::A; BU::A; CU::A; uRt1::A; uRt2::A; AV::A; BV::A; CV::A; vRt1::A; vRt2::A
    uTmp::A; vTmp::A; s1::A; s2::A
end
DynamicsWorkspace(Nx, Ny, FT = Float64) = DynamicsWorkspace((zeros(FT, Nx, Ny) for _ in 1:48)...)

# periodic neighbours
@inline wrap(i, N) = mod1(i, N)

"""
    air_stress!(taux, tauy, uIce, vIce, uwind, vwind, g, p)

seaice_get_dynforcing.F with EXF winds (cell centres) and useRelativeWind: the drag on the ice faces.
"""
function air_stress!(taux, tauy, uIce, vIce, uwind, vwind, g::DynamicsGrid, p::DynamicsParameters)
    Nx, Ny = size(uIce)
    a = g.adv
    deg2rad = 2 * π / 360
    SINWIN = sin(p.air_turn * deg2rad); COSWIN = cos(p.air_turn * deg2rad)
    sg(i, j) = copysign(abs(SINWIN), g.fCori[i, j])          # SIGN(SINWIN, fCori)
    ut(i, j) = uwind[i, j] - 0.5 * (uIce[i, j] + uIce[wrap(i + 1, Nx), j])
    vt(i, j) = vwind[i, j] - 0.5 * (vIce[i, j] + vIce[i, wrap(j + 1, Ny)])
    function cdair(i, j)
        AAA = ut(i, j)^2 + vt(i, j)^2
        AAA = AAA <= p.eps_sq ? p.eps : sqrt(AAA)
        return p.ρ_air * p.air_drag * AAA
    end
    @inbounds for j in 1:Ny, i in 1:Nx
        im, jm = wrap(i - 1, Nx), wrap(j - 1, Ny)
        taux[i, j] = 0.5 * (cdair(i, j) * (COSWIN * ut(i, j) - sg(i, j) * vt(i, j)) +
                            cdair(im, j) * (COSWIN * ut(im, j) - sg(im, j) * vt(im, j))) * a.maskW[i, j]
        tauy[i, j] = 0.5 * (cdair(i, j) * (sg(i, j) * ut(i, j) + COSWIN * vt(i, j)) +
                            cdair(i, jm) * (sg(i, jm) * ut(i, jm) + COSWIN * vt(i, jm))) * a.maskS[i, j]
    end
    return taux, tauy
end

"""
    ice_strength!(press0, zMax, HEFF, AREA, g, p)

seaice_calc_ice_strength.F (Hibler 1979, SEAICEpresPow 1): P = P* HEFF exp(-C (Amax - AREA)); zMax = 2.5e8 P
(before the land mask), P masked.
"""
function ice_strength!(press0, zMax, HEFF, AREA, g::DynamicsGrid, p::DynamicsParameters)
    m = g.adv.maskC
    @inbounds for I in eachindex(HEFF)
        P = p.strength * HEFF[I] * exp(-p.cStar * (p.area_max - AREA[I]))
        zMax[I] = p.zetaMaxFac * P
        press0[I] = P * m[I]
    end
    return press0, zMax
end

"""
    strain_rates!(e11, e22, e12, u, v, g)

seaice_calc_strainrates.F, free slip: e11, e22 at centres, e12 at corners (zero unless all 4 cells are ocean),
with the metric terms.
"""
function strain_rates!(e11, e22, e12, u, v, g::DynamicsGrid)
    M = g.adv.maskC
    Nx, Ny = size(u)
    @inbounds for j in 1:Ny, i in 1:Nx
        ip, jp, im, jm = wrap(i + 1, Nx), wrap(j + 1, Ny), wrap(i - 1, Nx), wrap(j - 1, Ny)
        dudx = g.recip_dxF[i, j] * (u[ip, j] - u[i, j])
        uave = 0.5 * (u[i, j] + u[ip, j])
        dvdy = g.recip_dyF[i, j] * (v[i, jp] - v[i, j])
        vave = 0.5 * (v[i, j] + v[i, jp])
        e11[i, j] = (dudx + vave * g.k2AtC[i, j]) * g.adv.maskInC[i, j]      # OBCS: no gradient beyond the boundary
        e22[i, j] = (dvdy + uave * g.k1AtC[i, j]) * g.adv.maskInC[i, j]
        dudy = (u[i, j] - u[i, jm]) * g.recip_dyU[i, j]
        uaveZ = 0.5 * (u[i, j] + u[i, jm])
        dvdx = (v[i, j] - v[im, j]) * g.recip_dxV[i, j]
        vaveZ = 0.5 * (v[i, j] + v[im, j])
        e12[i, j] = 0.5 * (dudy + dvdx - g.k1AtZ[i, j] * vaveZ - g.k2AtZ[i, j] * uaveZ) *
                    M[i, j] * M[im, j] * M[i, jm] * M[im, jm]
    end
    return e11, e22, e12
end

"""
    viscosities!(w, g, p)

seaice_calc_viscosities.F with SEAICE_ZETA_SMOOTHREG and etaZmethod 3: deltaC, zeta (tanh-capped at zMax),
eta = zeta / e², press (= P with pressReplFac 0), and eta, zeta at the corners (zero at coasts: free slip).
Reads w.e11, w.e22, w.e12, w.zMax, w.press0.
"""
function viscosities!(w::DynamicsWorkspace, g::DynamicsGrid, p::DynamicsParameters)
    a = g.adv; M = a.maskC
    Nx, Ny = size(M)
    recip_efr2 = 1 / p.eccfr^2
    recip_efr4 = p.eccen^2 / p.eccfr^4
    tns = p.tensilFac
    @inbounds for j in 1:Ny, i in 1:Nx
        ip, jp = wrap(i + 1, Nx), wrap(j + 1, Ny)
        rAz = g.rAz
        e12Csq = 0.25 * a.recip_rA[i, j] * (rAz[i, j] * w.e12[i, j]^2 + rAz[ip, j] * w.e12[ip, j]^2 +
                                            rAz[i, jp] * w.e12[i, jp]^2 + rAz[ip, jp] * w.e12[ip, jp]^2)
        ep = w.e11[i, j] + w.e22[i, j]
        em = w.e11[i, j] - w.e22[i, j]
        shearDefSq = em * em + 4.0 * e12Csq
        deltaCsq = ep * ep + recip_efr4 * shearDefSq
        w.deltaC[i, j] = sqrt(deltaCsq)
        deltaCreg = max(w.deltaC[i, j], p.deltaMin)
        argTmp = exp(-1.0 / (deltaCreg * p.zetaMaxFac))
        z = w.zMax[i, j] * (1.0 - argTmp) / (1.0 + argTmp) * (1.0 + tns)
        z = max(p.zetaMin, z)
        z = z * M[i, j]
        w.zeta[i, j] = z
        w.press[i, j] = (w.press0[i, j] * (1.0 - p.pressReplFac) +
                         2.0 * z * w.deltaC[i, j] * p.pressReplFac / (1.0 + tns)) * (1.0 - tns)
        w.eta[i, j] = z * recip_efr2
    end
    @inbounds for j in 1:Ny, i in 1:Nx
        im, jm = wrap(i - 1, Nx), wrap(j - 1, Ny)
        sumNorm = M[i, j] + M[im, j] + M[i, jm] + M[im, jm]
        sumNorm > 0 && (sumNorm = 1.0 / sumNorm)
        etaZ = sumNorm * (w.eta[i, j] + w.eta[im, j] + w.eta[i, jm] + w.eta[im, jm])
        zetaZ = sumNorm * (w.zeta[i, j] + w.zeta[im, j] + w.zeta[i, jm] + w.zeta[im, jm])
        maskZ = M[i, j] * M[im, j] * M[i, jm] * M[im, jm]
        w.etaZ[i, j] = etaZ * maskZ
        w.zetaZ[i, j] = zetaZ * maskZ
    end
    return w
end

"""
    ocean_drag!(DWATN, u, v, uVel, vVel, g, p)

seaice_oceandrag_coeffs.F: quadratic drag rhoConst * 0.0055 * |u_ice - u_ocean| at centres, at least dWatMin.
"""
function ocean_drag!(DWATN, u, v, uVel, vVel, g::DynamicsGrid, p::DynamicsParameters)
    a = g.adv
    Nx, Ny = size(u)
    tempMin = p.dWatMin * p.dWatMin
    dragCoeff = p.water_drag * p.ρ₀
    @inbounds for j in 1:Ny, i in 1:Nx
        ip, jp = wrap(i + 1, Nx), wrap(j + 1, Ny)
        tempVar = 0.25 * (((u[i, j] - uVel[i, j]) * a.maskInW[i, j] + (u[ip, j] - uVel[ip, j]) * a.maskInW[ip, j])^2 +
                          ((v[i, j] - vVel[i, j]) * a.maskInS[i, j] + (v[i, jp] - vVel[i, jp]) * a.maskInS[i, jp])^2)
        c = p.dWatMin
        dragCoeff * dragCoeff * tempVar > tempMin && (c = dragCoeff * sqrt(tempVar))
        DWATN[i, j] = c * a.maskC[i, j]
    end
    return DWATN
end

# seaice_lsr.F: the forcing (fxTmp + ocean drag, Coriolis), then SEAICE_LSR_RHSU/V and SEAICE_LSR_CALC_COEFFS
function lsr_system!(w::DynamicsWorkspace, uIce, vIce, uVel, vVel, g::DynamicsGrid, p::DynamicsParameters)
    a = g.adv; M = a.maskC; mU = a.maskW; mV = a.maskS
    Nx, Ny = size(M)
    deg2rad = 2 * π / 360
    SINWAT = sin(p.water_turn * deg2rad); COSWAT = cos(p.water_turn * deg2rad)
    f = g.fCori
    uC, vC, DW = w.uC, w.vC, w.DWATN
    @inbounds for I in eachindex(M)
        w.epz[I] = w.eta[I] + w.zeta[I]
        w.zme[I] = w.zeta[I] - w.eta[I]
    end
    dxF, dyF, dxV, dyU = g.dxF, g.dyF, g.dxV, g.dyU
    rdxF, rdyF, rdxV, rdyU = g.recip_dxF, g.recip_dyF, g.recip_dxV, g.recip_dyU
    k1C, k2C, k1Z, k2Z = g.k1AtC, g.k2AtC, g.k1AtZ, g.k2AtZ
    bdf = 1.0 / p.Δt
    @inbounds for j in 1:Ny, i in 1:Nx
        ip, jp, im, jm = wrap(i + 1, Nx), wrap(j + 1, Ny), wrap(i - 1, Nx), wrap(j - 1, Ny)
        sgn = copysign(abs(SINWAT), f[i, j])
        # forcing: fxTmp + ocean drag (the part with the ocean velocity and the turning), times the face area
        FX = w.fxTmp[i, j] +
             (0.5 * (DW[i, j] + DW[im, j]) * COSWAT * uVel[i, j] -
              sgn * 0.5 * (DW[i, j] * 0.5 * (vVel[i, j] - vC[i, j] + vVel[i, jp] - vC[i, jp]) +
                           DW[im, j] * 0.5 * (vVel[im, j] - vC[im, j] + vVel[im, jp] - vC[im, jp]))) * w.areaW[i, j]
        FY = w.fyTmp[i, j] +
             (0.5 * (DW[i, j] + DW[i, jm]) * COSWAT * vVel[i, j] +
              sgn * 0.5 * (DW[i, j] * 0.5 * (uVel[i, j] - uC[i, j] + uVel[ip, j] - uC[ip, j]) +
                           DW[i, jm] * 0.5 * (uVel[i, jm] - uC[i, jm] + uVel[ip, jm] - uC[ip, jm]))) * w.areaS[i, j]
        # Coriolis
        FX = FX + 0.5 * (w.massC[i, j] * f[i, j] * 0.5 * (vC[i, j] + vC[i, jp]) +
                         w.massC[im, j] * f[im, j] * 0.5 * (vC[im, j] + vC[im, jp]))
        FY = FY - 0.5 * (w.massC[i, j] * f[i, j] * 0.5 * (uC[i, j] + uC[ip, j]) +
                         w.massC[i, jm] * f[i, jm] * 0.5 * (uC[i, jm] + uC[ip, jm]))
        w.FX[i, j] = FX * mU[i, j]
        w.FY[i, j] = FY * mV[i, j]
    end
    # SEAICE_LSR_RHSU: sig11 at centres, sig12 at corners (explicit parts of the stress divergence)
    s11, s12 = w.s1, w.s2
    @inbounds for j in 1:Ny, i in 1:Nx
        im, jm, jp = wrap(i - 1, Nx), wrap(j - 1, Ny), wrap(j + 1, Ny)
        s11[i, j] = w.zme[i, j] * (vC[i, jp] - vC[i, j]) * rdyF[i, j] +
                    w.epz[i, j] * k2C[i, j] * 0.5 * (vC[i, jp] + vC[i, j]) -
                    0.5 * w.press[i, j]
        hFacM = mV[i, j] - mV[im, j]
        s12[i, j] = w.etaZ[i, j] * ((vC[i, j] - vC[im, j]) * rdxV[i, j] - k1Z[i, j] * 0.5 * (vC[i, j] + vC[im, j])) *
                    M[i, j] * M[im, j] * M[i, jm] * M[im, jm] +
                    w.etaZ[i, j] * rdxV[i, j] * (vC[i, j] + vC[im, j]) * hFacM * 2.0
    end
    @inbounds for j in 1:Ny, i in 1:Nx
        im, jp = wrap(i - 1, Nx), wrap(j + 1, Ny)
        w.rhsU[i, j] = w.FX[i, j] + g.recip_rAw[i, j] * mU[i, j] *
                       (dyF[i, j] * s11[i, j] - dyF[im, j] * s11[im, j] + dxV[i, jp] * s12[i, jp] - dxV[i, j] * s12[i, j])
    end
    # SEAICE_LSR_RHSV: sig22 at centres, sig12 at corners
    s22 = w.s1
    @inbounds for j in 1:Ny, i in 1:Nx
        ip, im, jm = wrap(i + 1, Nx), wrap(i - 1, Nx), wrap(j - 1, Ny)
        s22[i, j] = w.zme[i, j] * (uC[ip, j] - uC[i, j]) * rdxF[i, j] +
                    w.epz[i, j] * k1C[i, j] * 0.5 * (uC[ip, j] + uC[i, j]) -
                    0.5 * w.press[i, j]
        hFacM = mU[i, j] - mU[i, jm]
        s12[i, j] = w.etaZ[i, j] * ((uC[i, j] - uC[i, jm]) * rdyU[i, j] - k2Z[i, j] * 0.5 * (uC[i, j] + uC[i, jm])) *
                    M[i, j] * M[im, j] * M[i, jm] * M[im, jm] +
                    w.etaZ[i, j] * rdyU[i, j] * (uC[i, j] + uC[i, jm]) * hFacM * 2.0
    end
    @inbounds for j in 1:Ny, i in 1:Nx
        ip, jm = wrap(i + 1, Nx), wrap(j - 1, Ny)
        w.rhsV[i, j] = w.FY[i, j] + g.recip_rAs[i, j] * mV[i, j] *
                       (dyU[ip, j] * s12[ip, j] - dyU[i, j] * s12[i, j] + dxF[i, j] * s22[i, j] - dxF[i, jm] * s22[i, jm])
    end
    # SEAICE_LSR_CALC_COEFFS: UXX, UXM, VYY, VYM at centres, UYY, UYM, VXX, VXM at corners (strImpCplFac 0)
    UXX(i, j) = dyF[i, j] * w.epz[i, j] * rdxF[i, j]
    UXM(i, j) = dyF[i, j] * w.zme[i, j] * k1C[i, j] * 0.5
    UYY(i, j) = dxV[i, j] * (w.etaZ[i, j] + 0.0 * w.zetaZ[i, j]) * rdyU[i, j]
    UYM(i, j) = dxV[i, j] * w.etaZ[i, j] * k2Z[i, j] * 0.5
    VXX(i, j) = dyU[i, j] * (w.etaZ[i, j] + 0.0 * w.zetaZ[i, j]) * rdxV[i, j]
    VXM(i, j) = dyU[i, j] * w.etaZ[i, j] * k1Z[i, j] * 0.5
    VYY(i, j) = dxF[i, j] * w.epz[i, j] * rdyF[i, j]
    VYM(i, j) = dxF[i, j] * w.zme[i, j] * k2C[i, j] * 0.5
    @inbounds for j in 1:Ny, i in 1:Nx
        ip, jp, im, jm = wrap(i + 1, Nx), wrap(j + 1, Ny), wrap(i - 1, Nx), wrap(j - 1, Ny)
        # u
        mu = mU[i, j]
        rAw = g.recip_rAw[i, j]
        AU = (-UXX(im, j) + UXM(im, j)) * mu
        CU = (-UXX(i, j) - UXM(i, j)) * mu
        BU = (1.0 - mu) + (UXX(im, j) + UXX(i, j) + UYY(i, jp) + UYY(i, j) +
                           UXM(im, j) - UXM(i, j) + UYM(i, jp) - UYM(i, j)) * mu
        r1 = UYY(i, j) + UYM(i, j); r2 = UYY(i, jp) - UYM(i, jp)
        hM, hP = mU[i, jm], mU[i, jp]
        BU = BU + mu * ((1.0 - hM) * (UYY(i, j) + UYM(i, j)) + (1.0 - hP) * (UYY(i, jp) - UYM(i, jp)))
        r1 *= hM; r2 *= hP
        AU *= rAw; CU *= rAw
        BU = BU * rAw + mu * (bdf * w.massU[i, j] + 0.5 * (w.DWATN[i, j] * COSWAT + w.DWATN[im, j] * COSWAT) * w.areaW[i, j])
        BU == 0 && (BU = 1.0)
        w.AU[i, j] = AU; w.BU[i, j] = BU; w.CU[i, j] = CU; w.uRt1[i, j] = r1 * rAw; w.uRt2[i, j] = r2 * rAw
        # v
        mv = mV[i, j]
        rAs = g.recip_rAs[i, j]
        AV = (-VYY(i, jm) + VYM(i, jm)) * mv
        CV = (-VYY(i, j) - VYM(i, j)) * mv
        BV = (1.0 - mv) + (VXX(i, j) + VXX(ip, j) + VYY(i, j) + VYY(i, jm) -
                           VXM(i, j) + VXM(ip, j) - VYM(i, j) + VYM(i, jm)) * mv
        q1 = VXX(i, j) + VXM(i, j); q2 = VXX(ip, j) - VXM(ip, j)
        hM, hP = mV[im, j], mV[ip, j]
        BV = BV + mv * ((1.0 - hM) * (VXX(i, j) + VXM(i, j)) + (1.0 - hP) * (VXX(ip, j) - VXM(ip, j)))
        q1 *= hM; q2 *= hP
        AV *= rAs; CV *= rAs
        BV = BV * rAs + mv * (bdf * w.massV[i, j] + 0.5 * (w.DWATN[i, j] * COSWAT + w.DWATN[i, jm] * COSWAT) * w.areaS[i, j])
        BV == 0 && (BV = 1.0)
        w.AV[i, j] = AV; w.BV[i, j] = BV; w.CV[i, j] = CV; w.vRt1[i, j] = q1 * rAs; w.vRt2[i, j] = q2 * rAs
    end
    # OBCS (seaice_lsr.F): a face with a non-interior neighbour is a fixed row, its value the boundary's
    if has_open_boundaries(a.ob)
        mIn = a.maskInC
        @inbounds for j in 1:Ny, i in 1:Nx
            im, jm = wrap(i - 1, Nx), wrap(j - 1, Ny)
            if mIn[i, j] * mIn[im, j] == 0
                w.AU[i, j] = 0.0; w.BU[i, j] = 1.0; w.CU[i, j] = 0.0; w.uRt1[i, j] = 0.0; w.uRt2[i, j] = 0.0
                w.rhsU[i, j] = uIce[i, j]
            end
            if mIn[i, j] * mIn[i, jm] == 0
                w.AV[i, j] = 0.0; w.BV[i, j] = 1.0; w.CV[i, j] = 0.0; w.vRt1[i, j] = 0.0; w.vRt2[i, j] = 0.0
                w.rhsV[i, j] = vIce[i, j]
            end
        end
    end
    return w
end

# SEAICE_LSR_TRIDIAGU on every tile: x-lines, rows in order. Each tile starts from `old` (its halo copy at the start
# of the sweep) and writes its interior into `new`.
function tridiag_u!(new, old, w::DynamicsWorkspace, wfa, g::DynamicsGrid, buf)
    Nx, Ny = size(new)
    tx, ty = g.tile; ox, oy = g.halo
    L, URT, CUU = buf.L, buf.R, buf.C          # L: (tx + 2ox + 2) x (ty + 2oy + 2), offset ox + 1, oy + 1
    lo(i) = i + ox + 1; lj(j) = j + oy + 1
    iMin, iMax, jMin, jMax = 1 - ox, tx + ox, 1 - oy, ty + oy
    mU = g.adv.maskW
    @inbounds for J0 in 0:ty:Ny-1, I0 in 0:tx:Nx-1
        for j in jMin-1:jMax+1, i in iMin-1:iMax+1
            L[lo(i), lj(j)] = old[wrap(I0 + i, Nx), wrap(J0 + j, Ny)]
        end
        for j in jMin:jMax
            gj = wrap(J0 + j, Ny)
            for i in iMin:iMax
                gi = wrap(I0 + i, Nx)
                AA3 = 0.0
                i == iMin && (AA3 = AA3 - w.AU[gi, gj] * L[lo(i - 1), lj(j)])
                i == iMax && (AA3 = AA3 - w.CU[gi, gj] * L[lo(i + 1), lj(j)])
                r = w.rhsU[gi, gj] + AA3 + w.uRt1[gi, gj] * L[lo(i), lj(j - 1)] + w.uRt2[gi, gj] * L[lo(i), lj(j + 1)]
                URT[lo(i)] = r * mU[gi, gj]
                CUU[lo(i)] = w.CU[gi, gj]
            end
            g0 = wrap(I0 + iMin, Nx)
            CUU[lo(iMin)] = CUU[lo(iMin)] / w.BU[g0, gj]
            URT[lo(iMin)] = URT[lo(iMin)] / w.BU[g0, gj]
            for i in iMin+1:iMax
                gi = wrap(I0 + i, Nx)
                bet = w.BU[gi, gj] - w.AU[gi, gj] * CUU[lo(i - 1)]
                CUU[lo(i)] = CUU[lo(i)] / bet
                URT[lo(i)] = (URT[lo(i)] - w.AU[gi, gj] * URT[lo(i - 1)]) / bet
            end
            for i in iMax-1:-1:iMin
                URT[lo(i)] = URT[lo(i)] - CUU[lo(i)] * URT[lo(i + 1)]
            end
            for i in iMin:iMax
                o = old[wrap(I0 + i, Nx), gj]
                L[lo(i), lj(j)] = o + wfa * (URT[lo(i)] - o)
            end
        end
        for j in 1:ty, i in 1:tx
            new[I0 + i, J0 + j] = L[lo(i), lj(j)]
        end
    end
    return new
end

# SEAICE_LSR_TRIDIAGV on every tile: y-lines, columns in order
function tridiag_v!(new, old, w::DynamicsWorkspace, wfa, g::DynamicsGrid, buf)
    Nx, Ny = size(new)
    tx, ty = g.tile; ox, oy = g.halo
    L, VRT, CVV = buf.L, buf.R, buf.C
    lo(i) = i + ox + 1; lj(j) = j + oy + 1
    iMin, iMax, jMin, jMax = 1 - ox, tx + ox, 1 - oy, ty + oy
    mV = g.adv.maskS
    @inbounds for J0 in 0:ty:Ny-1, I0 in 0:tx:Nx-1
        for j in jMin-1:jMax+1, i in iMin-1:iMax+1
            L[lo(i), lj(j)] = old[wrap(I0 + i, Nx), wrap(J0 + j, Ny)]
        end
        for i in iMin:iMax
            gi = wrap(I0 + i, Nx)
            for j in jMin:jMax
                gj = wrap(J0 + j, Ny)
                AA3 = 0.0
                j == jMin && (AA3 = AA3 - w.AV[gi, gj] * L[lo(i), lj(j - 1)])
                j == jMax && (AA3 = AA3 - w.CV[gi, gj] * L[lo(i), lj(j + 1)])
                r = w.rhsV[gi, gj] + AA3 + w.vRt1[gi, gj] * L[lo(i - 1), lj(j)] + w.vRt2[gi, gj] * L[lo(i + 1), lj(j)]
                VRT[lj(j)] = r * mV[gi, gj]
                CVV[lj(j)] = w.CV[gi, gj]
            end
            g0 = wrap(J0 + jMin, Ny)
            CVV[lj(jMin)] = CVV[lj(jMin)] / w.BV[gi, g0]
            VRT[lj(jMin)] = VRT[lj(jMin)] / w.BV[gi, g0]
            for j in jMin+1:jMax
                gj = wrap(J0 + j, Ny)
                bet = w.BV[gi, gj] - w.AV[gi, gj] * CVV[lj(j - 1)]
                CVV[lj(j)] = CVV[lj(j)] / bet
                VRT[lj(j)] = (VRT[lj(j)] - w.AV[gi, gj] * VRT[lj(j - 1)]) / bet
            end
            for j in jMax-1:-1:jMin
                VRT[lj(j)] = VRT[lj(j)] - CVV[lj(j)] * VRT[lj(j + 1)]
            end
            for j in jMin:jMax
                o = old[gi, wrap(J0 + j, Ny)]
                L[lo(i), lj(j)] = o + wfa * (VRT[lj(j)] - o)
            end
        end
        for j in 1:ty, i in 1:tx
            new[I0 + i, J0 + j] = L[lo(i), lj(j)]
        end
    end
    return new
end

function lsr_buffers(g::DynamicsGrid)
    tx, ty = g.tile; ox, oy = g.halo
    n = max(tx + 2ox + 2, ty + 2oy + 2)
    return (L = zeros(tx + 2ox + 2, ty + 2oy + 2), R = zeros(n), C = zeros(n))
end

"""
    dynamics_step!(uIce, vIce, w, HEFF, AREA, HSNOW, uwind, vwind, etaN, uVel, vVel, g, p) -> passes

One call of seaice_dynsolver.F (C grid, LSR), in place on `uIce`, `vIce` (faces), with the ice state at the
start of the step, the EXF wind at cell centres, the sea surface height `etaN` and the ocean's top-level velocity
(`uVel`, `vVel`, faces) as the ocean has them at the start of the step. Returns, per Picard pass, MITgcm's log
line numbers: `(iters_u, dU, iters_v, dV)` (SEAICE_LSR's ICOUNT1, S1, ICOUNT2, S2). Velocities are clipped to
±p.clip at the end; the last pass's viscosities, pressure and drag stay in `w`.
"""
function dynamics_step!(uIce, vIce, w::DynamicsWorkspace, HEFF, AREA, HSNOW, uwind, vwind, etaN, uVel, vVel,
                        g::DynamicsGrid, p::DynamicsParameters; buf = lsr_buffers(g), boundary = nothing)
    a = g.adv; M = a.maskC; mU = a.maskW; mV = a.maskS
    Nx, Ny = size(M)
    # forcing: air stress, ice mass, tilt (seaice_dynsolver.F)
    air_stress!(w.taux, w.tauy, uIce, vIce, uwind, vwind, g, p)
    recip_rhoConst = 1.0 / p.ρ₀
    @inbounds for j in 1:Ny, i in 1:Nx
        im, jm = wrap(i - 1, Nx), wrap(j - 1, Ny)
        w.massC[i, j] = p.ρ_ice * HEFF[i, j] + p.ρ_snow * HSNOW[i, j]
        w.massU[i, j] = p.ρ_ice * 0.5 * (HEFF[i, j] + HEFF[im, j]) + p.ρ_snow * 0.5 * (HSNOW[i, j] + HSNOW[im, j])
        w.massV[i, j] = p.ρ_ice * 0.5 * (HEFF[i, j] + HEFF[i, jm]) + p.ρ_snow * 0.5 * (HSNOW[i, j] + HSNOW[i, jm])
        sIceLoad = HEFF[i, j] * p.ρ_ice + HSNOW[i, j] * p.ρ_snow
        w.phi[i, j] = p.gravity * etaN[i, j] + (sIceLoad * p.gravity * p.sIceLoadFac) * recip_rhoConst
    end
    @inbounds for j in 1:Ny, i in 1:Nx
        im, jm = wrap(i - 1, Nx), wrap(j - 1, Ny)
        fx = w.taux[i, j] * 0.5 * (AREA[i, j] + AREA[im, j])
        fy = w.tauy[i, j] * 0.5 * (AREA[i, j] + AREA[i, jm])
        w.fx0[i, j] = fx - w.massU[i, j] * a.recip_dxC[i, j] * (w.phi[i, j] - w.phi[im, j])
        w.fy0[i, j] = fy - w.massV[i, j] * a.recip_dyC[i, j] * (w.phi[i, j] - w.phi[i, jm])
    end
    ice_strength!(w.press0, w.zMax, HEFF, AREA, g, p)
    # OBCS_APPLY_UVICE (seaice_dynsolver.F: after the forcing, before the solver)
    boundary === nothing || apply_boundary_velocity!(uIce, vIce, a, boundary)

    # SEAICE_LSR
    recip_deltaT = 1.0 / p.Δt
    @inbounds for j in 1:Ny, i in 1:Nx
        im, jm = wrap(i - 1, Nx), wrap(j - 1, Ny)
        w.areaW[i, j] = 0.5 * (AREA[i, j] + AREA[im, j])
        w.areaS[i, j] = 0.5 * (AREA[i, j] + AREA[i, jm])
        w.uNm1[i, j] = uIce[i, j]; w.vNm1[i, j] = vIce[i, j]
        w.fxTmp[i, j] = w.fx0[i, j] + w.massU[i, j] * recip_deltaT * w.uNm1[i, j]
        w.fyTmp[i, j] = w.fy0[i, j] + w.massV[i, j] * recip_deltaT * w.vNm1[i, j]
    end
    passes = NTuple{4, Float64}[]
    for ipass in 1:p.nonlin_iters
        WFAU, WFAV = p.relaxU, p.relaxV
        S1 = S2 = 0.0; S1A = S2A = 0.80
        if ipass == 1
            copyto!(w.uC, uIce); copyto!(w.vC, vIce)
        elseif ipass == 2 && p.nonlin_iters <= 2
            @inbounds for I in eachindex(uIce)
                uIce[I] = 0.5 * (uIce[I] + w.uNm1[I]); vIce[I] = 0.5 * (vIce[I] + w.vNm1[I])
            end
            copyto!(w.uC, uIce); copyto!(w.vC, vIce)
        else
            @inbounds for I in eachindex(uIce)
                w.uC[I] = 0.5 * (uIce[I] + w.uC[I]); w.vC[I] = 0.5 * (vIce[I] + w.vC[I])
            end
        end
        strain_rates!(w.e11, w.e22, w.e12, w.uC, w.vC, g)
        viscosities!(w, g, p)
        ocean_drag!(w.DWATN, w.uC, w.vC, uVel, vVel, g, p)
        lsr_system!(w, uIce, vIce, uVel, vVel, g, p)

        doU = doV = true
        ICOUNT1 = ICOUNT2 = p.linear_iters
        for m in 1:p.linear_iters
            (doU || doV) || break
            copyto!(w.uTmp, uIce); copyto!(w.vTmp, vIce)
            doU && tridiag_u!(uIce, w.uTmp, w, WFAU, g, buf)
            doV && tridiag_v!(vIce, w.vTmp, w, WFAV, g, buf)
            if doU && m % p.ncheck == 0
                S1 = 0.0
                @inbounds for I in eachindex(uIce)
                    S1 = max(abs((uIce[I] - w.uTmp[I]) * mU[I]), S1)
                end
                (m > 1 && S1 > S1A) && (WFAU = 0.0)
                S1A = S1
                S1 < p.lsr_error && (ICOUNT1 = m; doU = false)
            end
            if doV && m % p.ncheck == 0
                S2 = 0.0
                @inbounds for I in eachindex(vIce)
                    S2 = max(abs((vIce[I] - w.vTmp[I]) * mV[I]), S2)
                end
                (m > 1 && S2 > S2A) && (WFAV = 0.0)
                S2A = S2
                S2 < p.lsr_error && (ICOUNT2 = m; doV = false)
            end
        end
        @inbounds for I in eachindex(uIce)
            uIce[I] = uIce[I] * mU[I]; vIce[I] = vIce[I] * mV[I]
        end
        push!(passes, (Float64(ICOUNT1), S1, Float64(ICOUNT2), S2))
    end
    # SEAICE_ALLOW_CLIPVELS (after seaice_ocean_stress, which only reads uIce)
    @inbounds for I in eachindex(uIce)
        uIce[I] = max(min(uIce[I], p.clip), -p.clip)
        vIce[I] = max(min(vIce[I], p.clip), -p.clip)
    end
    return passes
end

"""
    ocean_stress!(fu, fv, uIce, vIce, uVel, vVel, AREA, w, g, p)

seaice_ocean_stress.F (not HB87): the stress the ocean feels, (1 - A) * fu + A * (ice-ocean drag), on the faces.
`fu`, `fv` come in holding the open-ocean (EXF) stress. Call it with the velocities before the clip (MITgcm's
order); stage 4 wires it into NumericalEarth.
"""
function ocean_stress!(fu, fv, uIce, vIce, uVel, vVel, AREA, w::DynamicsWorkspace, g::DynamicsGrid,
                       p::DynamicsParameters)
    Nx, Ny = size(fu)
    deg2rad = 2 * π / 360
    SINWAT = sin(p.water_turn * deg2rad); COSWAT = cos(p.water_turn * deg2rad)
    DW = w.DWATN
    @inbounds for j in 1:Ny, i in 1:Nx
        ip, jp, im, jm = wrap(i + 1, Nx), wrap(j + 1, Ny), wrap(i - 1, Nx), wrap(j - 1, Ny)
        sgn = copysign(abs(SINWAT), g.fCori[i, j])
        fuIce = 0.5 * (DW[i, j] + DW[im, j]) * COSWAT * (uIce[i, j] - uVel[i, j]) -
                sgn * 0.5 * (DW[i, j] * 0.5 * (vIce[i, j] - vVel[i, j] + vIce[i, jp] - vVel[i, jp]) +
                             DW[im, j] * 0.5 * (vIce[im, j] - vVel[im, j] + vIce[im, jp] - vVel[im, jp]))
        fvIce = 0.5 * (DW[i, j] + DW[i, jm]) * COSWAT * (vIce[i, j] - vVel[i, j]) +
                sgn * 0.5 * (DW[i, j] * 0.5 * (uIce[i, j] - uVel[i, j] + uIce[ip, j] - uVel[ip, j]) +
                             DW[i, jm] * 0.5 * (uIce[i, jm] - uVel[i, jm] + uIce[ip, jm] - uVel[ip, jm]))
        aW = 0.5 * (AREA[i, j] + AREA[im, j])
        aS = 0.5 * (AREA[i, j] + AREA[i, jm])
        fu[i, j] = (1 - aW) * fu[i, j] + aW * fuIce
        fv[i, j] = (1 - aS) * fv[i, j] + aS * fvIce
    end
    return fu, fv
end
