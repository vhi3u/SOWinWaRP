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

Adapt.adapt_structure(to, g::DynamicsGrid) =
    DynamicsGrid(Adapt.adapt(to, g.adv), ntuple(k -> Adapt.adapt(to, getfield(g, k + 1)), Val(16))..., g.tile, g.halo)

"""
    DynamicsWorkspace(Nx, Ny, FT = Float64)
    DynamicsWorkspace(template::AbstractMatrix)

Every array the step needs, allocated once (like `template`: pass a CuArray for the GPU). After `dynamics_step!`
it holds the last pass's fields, as MITgcm's diagnostics see them: `zeta`, `eta`, `press`, `deltaC`, `e11`, `e22`,
`e12`, `DWATN`, `taux`, `tauy`. `chk` is the LSR's convergence scratch.
"""
struct DynamicsWorkspace{A}
    taux::A; tauy::A; massC::A; massU::A; massV::A; phi::A; fx0::A; fy0::A
    press0::A; zMax::A; uNm1::A; vNm1::A; fxTmp::A; fyTmp::A; uC::A; vC::A
    e11::A; e22::A; e12::A; zeta::A; eta::A; etaZ::A; zetaZ::A; press::A; deltaC::A
    DWATN::A; epz::A; zme::A; areaW::A; areaS::A; FX::A; FY::A; rhsU::A; rhsV::A
    AU::A; BU::A; CU::A; uRt1::A; uRt2::A; AV::A; BV::A; CV::A; vRt1::A; vRt2::A
    uTmp::A; vTmp::A; s1::A; s2::A; chk::A
end
const N_WORKSPACE = 49
DynamicsWorkspace(Nx::Integer, Ny::Integer, FT = Float64) = DynamicsWorkspace((zeros(FT, Nx, Ny) for _ in 1:N_WORKSPACE)...)
DynamicsWorkspace(template::AbstractMatrix) =
    DynamicsWorkspace((fill!(similar(template), 0) for _ in 1:N_WORKSPACE)...)

Adapt.adapt_structure(to, w::DynamicsWorkspace) =
    DynamicsWorkspace(ntuple(k -> Adapt.adapt(to, getfield(w, k)), Val(N_WORKSPACE))...)

# periodic neighbours
@inline wrap(i, N) = mod1(i, N)

# ── air stress ────────────────────────────────────────────────────────────────────────────────────────────────────
@inline _ut(uwind, uIce, i, j, Nx) = uwind[i, j] - 0.5 * (uIce[i, j] + uIce[wrap(i + 1, Nx), j])
@inline _vt(vwind, vIce, i, j, Ny) = vwind[i, j] - 0.5 * (vIce[i, j] + vIce[i, wrap(j + 1, Ny)])
@inline function _cdair(ut, vt, p)
    AAA = ut^2 + vt^2
    AAA = AAA <= p.eps_sq ? p.eps : sqrt(AAA)
    return p.ρ_air * p.air_drag * AAA
end

@kernel function _air_stress!(taux, tauy, uIce, vIce, uwind, vwind, g, p, COSWIN, SINWIN)
    i, j = @index(Global, NTuple)
    Nx, Ny = size(uIce)
    @inbounds begin
        im, jm = wrap(i - 1, Nx), wrap(j - 1, Ny)
        ut0, vt0 = _ut(uwind, uIce, i, j, Nx), _vt(vwind, vIce, i, j, Ny)
        utW, vtW = _ut(uwind, uIce, im, j, Nx), _vt(vwind, vIce, im, j, Ny)
        utS, vtS = _ut(uwind, uIce, i, jm, Nx), _vt(vwind, vIce, i, jm, Ny)
        c0, cW, cS = _cdair(ut0, vt0, p), _cdair(utW, vtW, p), _cdair(utS, vtS, p)
        sg0 = copysign(abs(SINWIN), g.fCori[i, j])          # SIGN(SINWIN, fCori)
        sgW = copysign(abs(SINWIN), g.fCori[im, j])
        sgS = copysign(abs(SINWIN), g.fCori[i, jm])
        taux[i, j] = 0.5 * (c0 * (COSWIN * ut0 - sg0 * vt0) + cW * (COSWIN * utW - sgW * vtW)) * g.adv.maskW[i, j]
        tauy[i, j] = 0.5 * (c0 * (sg0 * ut0 + COSWIN * vt0) + cS * (sgS * utS + COSWIN * vtS)) * g.adv.maskS[i, j]
    end
end

"""
    air_stress!(taux, tauy, uIce, vIce, uwind, vwind, g, p)

seaice_get_dynforcing.F with EXF winds (cell centres) and useRelativeWind: the drag on the ice faces.
"""
function air_stress!(taux, tauy, uIce, vIce, uwind, vwind, g::DynamicsGrid, p::DynamicsParameters)
    deg2rad = 2 * π / 360
    SINWIN = sin(p.air_turn * deg2rad); COSWIN = cos(p.air_turn * deg2rad)
    launch!(_air_stress!, taux, size(taux), taux, tauy, uIce, vIce, uwind, vwind, g, p, COSWIN, SINWIN)
    return taux, tauy
end

# ── ice strength ──────────────────────────────────────────────────────────────────────────────────────────────────
@kernel function _ice_strength!(press0, zMax, HEFF, AREA, m, p)
    i, j = @index(Global, NTuple)
    @inbounds begin
        P = p.strength * HEFF[i, j] * exp(-p.cStar * (p.area_max - AREA[i, j]))
        zMax[i, j] = p.zetaMaxFac * P
        press0[i, j] = P * m[i, j]
    end
end

"""
    ice_strength!(press0, zMax, HEFF, AREA, g, p)

seaice_calc_ice_strength.F (Hibler 1979, SEAICEpresPow 1): P = P* HEFF exp(-C (Amax - AREA)); zMax = 2.5e8 P
(before the land mask), P masked.
"""
function ice_strength!(press0, zMax, HEFF, AREA, g::DynamicsGrid, p::DynamicsParameters)
    launch!(_ice_strength!, press0, size(press0), press0, zMax, HEFF, AREA, g.adv.maskC, p)
    return press0, zMax
end

# ── strain rates ──────────────────────────────────────────────────────────────────────────────────────────────────
@kernel function _strain_rates!(e11, e22, e12, u, v, g)
    i, j = @index(Global, NTuple)
    Nx, Ny = size(u)
    M = g.adv.maskC
    @inbounds begin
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
end

"""
    strain_rates!(e11, e22, e12, u, v, g)

seaice_calc_strainrates.F, free slip: e11, e22 at centres, e12 at corners (zero unless all 4 cells are ocean),
with the metric terms.
"""
function strain_rates!(e11, e22, e12, u, v, g::DynamicsGrid)
    launch!(_strain_rates!, e11, size(e11), e11, e22, e12, u, v, g)
    return e11, e22, e12
end

# ── viscosities ───────────────────────────────────────────────────────────────────────────────────────────────────
@kernel function _viscosities_c!(w, g, p, recip_efr2, recip_efr4, tns)
    i, j = @index(Global, NTuple)
    a = g.adv; M = a.maskC
    Nx, Ny = size(M)
    rAz = g.rAz
    @inbounds begin
        ip, jp = wrap(i + 1, Nx), wrap(j + 1, Ny)
        e12Csq = 0.25 * a.recip_rA[i, j] * (rAz[i, j] * w.e12[i, j]^2 + rAz[ip, j] * w.e12[ip, j]^2 +
                                            rAz[i, jp] * w.e12[i, jp]^2 + rAz[ip, jp] * w.e12[ip, jp]^2)
        ep = w.e11[i, j] + w.e22[i, j]
        em = w.e11[i, j] - w.e22[i, j]
        shearDefSq = em * em + 4.0 * e12Csq
        deltaCsq = ep * ep + recip_efr4 * shearDefSq
        dC = sqrt(deltaCsq)
        w.deltaC[i, j] = dC
        deltaCreg = max(dC, p.deltaMin)
        argTmp = exp(-1.0 / (deltaCreg * p.zetaMaxFac))
        z = w.zMax[i, j] * (1.0 - argTmp) / (1.0 + argTmp) * (1.0 + tns)
        z = max(p.zetaMin, z)
        z = z * M[i, j]
        w.zeta[i, j] = z
        w.press[i, j] = (w.press0[i, j] * (1.0 - p.pressReplFac) +
                         2.0 * z * dC * p.pressReplFac / (1.0 + tns)) * (1.0 - tns)
        w.eta[i, j] = z * recip_efr2
    end
end

@kernel function _viscosities_z!(w, g)
    i, j = @index(Global, NTuple)
    M = g.adv.maskC
    Nx, Ny = size(M)
    @inbounds begin
        im, jm = wrap(i - 1, Nx), wrap(j - 1, Ny)
        sumNorm = M[i, j] + M[im, j] + M[i, jm] + M[im, jm]
        sumNorm > 0 && (sumNorm = 1.0 / sumNorm)
        etaZ = sumNorm * (w.eta[i, j] + w.eta[im, j] + w.eta[i, jm] + w.eta[im, jm])
        zetaZ = sumNorm * (w.zeta[i, j] + w.zeta[im, j] + w.zeta[i, jm] + w.zeta[im, jm])
        maskZ = M[i, j] * M[im, j] * M[i, jm] * M[im, jm]
        w.etaZ[i, j] = etaZ * maskZ
        w.zetaZ[i, j] = zetaZ * maskZ
    end
end

"""
    viscosities!(w, g, p)

seaice_calc_viscosities.F with SEAICE_ZETA_SMOOTHREG and etaZmethod 3: deltaC, zeta (tanh-capped at zMax),
eta = zeta / e², press (= P with pressReplFac 0), and eta, zeta at the corners (zero at coasts: free slip).
Reads w.e11, w.e22, w.e12, w.zMax, w.press0.
"""
function viscosities!(w::DynamicsWorkspace, g::DynamicsGrid, p::DynamicsParameters)
    recip_efr2 = 1 / p.eccfr^2
    recip_efr4 = p.eccen^2 / p.eccfr^4
    nd = size(w.zeta)
    launch!(_viscosities_c!, w.zeta, nd, w, g, p, recip_efr2, recip_efr4, p.tensilFac)
    launch!(_viscosities_z!, w.zeta, nd, w, g)
    return w
end

# ── ocean drag ────────────────────────────────────────────────────────────────────────────────────────────────────
@kernel function _ocean_drag!(DWATN, u, v, uVel, vVel, g, p, tempMin, dragCoeff)
    i, j = @index(Global, NTuple)
    a = g.adv
    Nx, Ny = size(u)
    @inbounds begin
        ip, jp = wrap(i + 1, Nx), wrap(j + 1, Ny)
        tempVar = 0.25 * (((u[i, j] - uVel[i, j]) * a.maskInW[i, j] + (u[ip, j] - uVel[ip, j]) * a.maskInW[ip, j])^2 +
                          ((v[i, j] - vVel[i, j]) * a.maskInS[i, j] + (v[i, jp] - vVel[i, jp]) * a.maskInS[i, jp])^2)
        c = p.dWatMin
        dragCoeff * dragCoeff * tempVar > tempMin && (c = dragCoeff * sqrt(tempVar))
        DWATN[i, j] = c * a.maskC[i, j]
    end
end

"""
    ocean_drag!(DWATN, u, v, uVel, vVel, g, p)

seaice_oceandrag_coeffs.F: quadratic drag rhoConst * 0.0055 * |u_ice - u_ocean| at centres, at least dWatMin.
"""
function ocean_drag!(DWATN, u, v, uVel, vVel, g::DynamicsGrid, p::DynamicsParameters)
    tempMin = p.dWatMin * p.dWatMin
    dragCoeff = p.water_drag * p.ρ₀
    launch!(_ocean_drag!, DWATN, size(DWATN), DWATN, u, v, uVel, vVel, g, p, tempMin, dragCoeff)
    return DWATN
end

# ── the LSR system (seaice_lsr.F) ─────────────────────────────────────────────────────────────────────────────────
@kernel function _epz_zme!(w)
    i, j = @index(Global, NTuple)
    @inbounds begin
        w.epz[i, j] = w.eta[i, j] + w.zeta[i, j]
        w.zme[i, j] = w.zeta[i, j] - w.eta[i, j]
    end
end

# the forcing: fxTmp + ocean drag (the part with the ocean velocity and the turning), times the face area; Coriolis
@kernel function _lsr_forcing!(w, uVel, vVel, g, COSWAT, SINWAT)
    i, j = @index(Global, NTuple)
    a = g.adv; mU = a.maskW; mV = a.maskS
    Nx, Ny = size(mU)
    f = g.fCori
    uC, vC, DW = w.uC, w.vC, w.DWATN
    @inbounds begin
        ip, jp, im, jm = wrap(i + 1, Nx), wrap(j + 1, Ny), wrap(i - 1, Nx), wrap(j - 1, Ny)
        sgn = copysign(abs(SINWAT), f[i, j])
        FX = w.fxTmp[i, j] +
             (0.5 * (DW[i, j] + DW[im, j]) * COSWAT * uVel[i, j] -
              sgn * 0.5 * (DW[i, j] * 0.5 * (vVel[i, j] - vC[i, j] + vVel[i, jp] - vC[i, jp]) +
                           DW[im, j] * 0.5 * (vVel[im, j] - vC[im, j] + vVel[im, jp] - vC[im, jp]))) * w.areaW[i, j]
        FY = w.fyTmp[i, j] +
             (0.5 * (DW[i, j] + DW[i, jm]) * COSWAT * vVel[i, j] +
              sgn * 0.5 * (DW[i, j] * 0.5 * (uVel[i, j] - uC[i, j] + uVel[ip, j] - uC[ip, j]) +
                           DW[i, jm] * 0.5 * (uVel[i, jm] - uC[i, jm] + uVel[ip, jm] - uC[ip, jm]))) * w.areaS[i, j]
        FX = FX + 0.5 * (w.massC[i, j] * f[i, j] * 0.5 * (vC[i, j] + vC[i, jp]) +
                         w.massC[im, j] * f[im, j] * 0.5 * (vC[im, j] + vC[im, jp]))
        FY = FY - 0.5 * (w.massC[i, j] * f[i, j] * 0.5 * (uC[i, j] + uC[ip, j]) +
                         w.massC[i, jm] * f[i, jm] * 0.5 * (uC[i, jm] + uC[ip, jm]))
        w.FX[i, j] = FX * mU[i, j]
        w.FY[i, j] = FY * mV[i, j]
    end
end

# SEAICE_LSR_RHSU: sig11 at centres (w.s1), sig12 at corners (w.s2)
@kernel function _stress_u!(w, g)
    i, j = @index(Global, NTuple)
    a = g.adv; M = a.maskC; mV = a.maskS
    Nx, Ny = size(M)
    vC = w.vC
    @inbounds begin
        im, jm, jp = wrap(i - 1, Nx), wrap(j - 1, Ny), wrap(j + 1, Ny)
        w.s1[i, j] = w.zme[i, j] * (vC[i, jp] - vC[i, j]) * g.recip_dyF[i, j] +
                     w.epz[i, j] * g.k2AtC[i, j] * 0.5 * (vC[i, jp] + vC[i, j]) -
                     0.5 * w.press[i, j]
        hFacM = mV[i, j] - mV[im, j]
        w.s2[i, j] = w.etaZ[i, j] * ((vC[i, j] - vC[im, j]) * g.recip_dxV[i, j] - g.k1AtZ[i, j] * 0.5 * (vC[i, j] + vC[im, j])) *
                     M[i, j] * M[im, j] * M[i, jm] * M[im, jm] +
                     w.etaZ[i, j] * g.recip_dxV[i, j] * (vC[i, j] + vC[im, j]) * hFacM * 2.0
    end
end

@kernel function _rhs_u!(w, g)
    i, j = @index(Global, NTuple)
    mU = g.adv.maskW
    Nx, Ny = size(mU)
    s11, s12, dyF, dxV = w.s1, w.s2, g.dyF, g.dxV
    @inbounds begin
        im, jp = wrap(i - 1, Nx), wrap(j + 1, Ny)
        w.rhsU[i, j] = w.FX[i, j] + g.recip_rAw[i, j] * mU[i, j] *
                       (dyF[i, j] * s11[i, j] - dyF[im, j] * s11[im, j] + dxV[i, jp] * s12[i, jp] - dxV[i, j] * s12[i, j])
    end
end

# SEAICE_LSR_RHSV: sig22 at centres (w.s1), sig12 at corners (w.s2)
@kernel function _stress_v!(w, g)
    i, j = @index(Global, NTuple)
    a = g.adv; M = a.maskC; mU = a.maskW
    Nx, Ny = size(M)
    uC = w.uC
    @inbounds begin
        ip, im, jm = wrap(i + 1, Nx), wrap(i - 1, Nx), wrap(j - 1, Ny)
        w.s1[i, j] = w.zme[i, j] * (uC[ip, j] - uC[i, j]) * g.recip_dxF[i, j] +
                     w.epz[i, j] * g.k1AtC[i, j] * 0.5 * (uC[ip, j] + uC[i, j]) -
                     0.5 * w.press[i, j]
        hFacM = mU[i, j] - mU[i, jm]
        w.s2[i, j] = w.etaZ[i, j] * ((uC[i, j] - uC[i, jm]) * g.recip_dyU[i, j] - g.k2AtZ[i, j] * 0.5 * (uC[i, j] + uC[i, jm])) *
                     M[i, j] * M[im, j] * M[i, jm] * M[im, jm] +
                     w.etaZ[i, j] * g.recip_dyU[i, j] * (uC[i, j] + uC[i, jm]) * hFacM * 2.0
    end
end

@kernel function _rhs_v!(w, g)
    i, j = @index(Global, NTuple)
    mV = g.adv.maskS
    Nx, Ny = size(mV)
    s22, s12, dyU, dxF = w.s1, w.s2, g.dyU, g.dxF
    @inbounds begin
        ip, jm = wrap(i + 1, Nx), wrap(j - 1, Ny)
        w.rhsV[i, j] = w.FY[i, j] + g.recip_rAs[i, j] * mV[i, j] *
                       (dyU[ip, j] * s12[ip, j] - dyU[i, j] * s12[i, j] + dxF[i, j] * s22[i, j] - dxF[i, jm] * s22[i, jm])
    end
end

# SEAICE_LSR_CALC_COEFFS: UXX, UXM, VYY, VYM at centres, UYY, UYM, VXX, VXM at corners (strImpCplFac 0)
@inline _UXX(w, g, i, j) = g.dyF[i, j] * w.epz[i, j] * g.recip_dxF[i, j]
@inline _UXM(w, g, i, j) = g.dyF[i, j] * w.zme[i, j] * g.k1AtC[i, j] * 0.5
@inline _UYY(w, g, i, j) = g.dxV[i, j] * (w.etaZ[i, j] + 0.0 * w.zetaZ[i, j]) * g.recip_dyU[i, j]
@inline _UYM(w, g, i, j) = g.dxV[i, j] * w.etaZ[i, j] * g.k2AtZ[i, j] * 0.5
@inline _VXX(w, g, i, j) = g.dyU[i, j] * (w.etaZ[i, j] + 0.0 * w.zetaZ[i, j]) * g.recip_dxV[i, j]
@inline _VXM(w, g, i, j) = g.dyU[i, j] * w.etaZ[i, j] * g.k1AtZ[i, j] * 0.5
@inline _VYY(w, g, i, j) = g.dxF[i, j] * w.epz[i, j] * g.recip_dyF[i, j]
@inline _VYM(w, g, i, j) = g.dxF[i, j] * w.zme[i, j] * g.k2AtC[i, j] * 0.5

@kernel function _lsr_coeffs!(w, g, COSWAT, bdf)
    i, j = @index(Global, NTuple)
    a = g.adv; mU = a.maskW; mV = a.maskS
    Nx, Ny = size(mU)
    @inbounds begin
        ip, jp, im, jm = wrap(i + 1, Nx), wrap(j + 1, Ny), wrap(i - 1, Nx), wrap(j - 1, Ny)
        # u
        mu = mU[i, j]
        rAw = g.recip_rAw[i, j]
        AU = (-_UXX(w, g, im, j) + _UXM(w, g, im, j)) * mu
        CU = (-_UXX(w, g, i, j) - _UXM(w, g, i, j)) * mu
        BU = (1.0 - mu) + (_UXX(w, g, im, j) + _UXX(w, g, i, j) + _UYY(w, g, i, jp) + _UYY(w, g, i, j) +
                           _UXM(w, g, im, j) - _UXM(w, g, i, j) + _UYM(w, g, i, jp) - _UYM(w, g, i, j)) * mu
        r1 = _UYY(w, g, i, j) + _UYM(w, g, i, j); r2 = _UYY(w, g, i, jp) - _UYM(w, g, i, jp)
        hM, hP = mU[i, jm], mU[i, jp]
        BU = BU + mu * ((1.0 - hM) * (_UYY(w, g, i, j) + _UYM(w, g, i, j)) + (1.0 - hP) * (_UYY(w, g, i, jp) - _UYM(w, g, i, jp)))
        r1 *= hM; r2 *= hP
        AU *= rAw; CU *= rAw
        BU = BU * rAw + mu * (bdf * w.massU[i, j] + 0.5 * (w.DWATN[i, j] * COSWAT + w.DWATN[im, j] * COSWAT) * w.areaW[i, j])
        BU == 0 && (BU = 1.0)
        w.AU[i, j] = AU; w.BU[i, j] = BU; w.CU[i, j] = CU; w.uRt1[i, j] = r1 * rAw; w.uRt2[i, j] = r2 * rAw
        # v
        mv = mV[i, j]
        rAs = g.recip_rAs[i, j]
        AV = (-_VYY(w, g, i, jm) + _VYM(w, g, i, jm)) * mv
        CV = (-_VYY(w, g, i, j) - _VYM(w, g, i, j)) * mv
        BV = (1.0 - mv) + (_VXX(w, g, i, j) + _VXX(w, g, ip, j) + _VYY(w, g, i, j) + _VYY(w, g, i, jm) -
                           _VXM(w, g, i, j) + _VXM(w, g, ip, j) - _VYM(w, g, i, j) + _VYM(w, g, i, jm)) * mv
        q1 = _VXX(w, g, i, j) + _VXM(w, g, i, j); q2 = _VXX(w, g, ip, j) - _VXM(w, g, ip, j)
        hM2, hP2 = mV[im, j], mV[ip, j]
        BV = BV + mv * ((1.0 - hM2) * (_VXX(w, g, i, j) + _VXM(w, g, i, j)) + (1.0 - hP2) * (_VXX(w, g, ip, j) - _VXM(w, g, ip, j)))
        q1 *= hM2; q2 *= hP2
        AV *= rAs; CV *= rAs
        BV = BV * rAs + mv * (bdf * w.massV[i, j] + 0.5 * (w.DWATN[i, j] * COSWAT + w.DWATN[i, jm] * COSWAT) * w.areaS[i, j])
        BV == 0 && (BV = 1.0)
        w.AV[i, j] = AV; w.BV[i, j] = BV; w.CV[i, j] = CV; w.vRt1[i, j] = q1 * rAs; w.vRt2[i, j] = q2 * rAs
    end
end

# OBCS (seaice_lsr.F): a face with a non-interior neighbour is a fixed row, its value the boundary's
@kernel function _lsr_obcs!(w, uIce, vIce, mIn)
    i, j = @index(Global, NTuple)
    Nx, Ny = size(mIn)
    @inbounds begin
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

# seaice_lsr.F: the forcing (fxTmp + ocean drag, Coriolis), then SEAICE_LSR_RHSU/V and SEAICE_LSR_CALC_COEFFS
function lsr_system!(w::DynamicsWorkspace, uIce, vIce, uVel, vVel, g::DynamicsGrid, p::DynamicsParameters)
    deg2rad = 2 * π / 360
    SINWAT = sin(p.water_turn * deg2rad); COSWAT = cos(p.water_turn * deg2rad)
    bdf = 1.0 / p.Δt
    A = w.rhsU; nd = size(A)
    launch!(_epz_zme!, A, nd, w)
    launch!(_lsr_forcing!, A, nd, w, uVel, vVel, g, COSWAT, SINWAT)
    launch!(_stress_u!, A, nd, w, g)
    launch!(_rhs_u!, A, nd, w, g)
    launch!(_stress_v!, A, nd, w, g)
    launch!(_rhs_v!, A, nd, w, g)
    launch!(_lsr_coeffs!, A, nd, w, g, COSWAT, bdf)
    has_open_boundaries(g.adv.ob) && launch!(_lsr_obcs!, A, nd, w, uIce, vIce, g.adv.maskInC)
    return w
end

# ── the line relaxation, one work item per tile ───────────────────────────────────────────────────────────────────
# SEAICE_LSR_TRIDIAGU on every tile: x-lines, rows in order. Each tile starts from `old` (its halo copy at the start
# of the sweep) and writes its interior into `new`. L[t, i, j] is tile t's working copy with its halo (offset
# ox + 1, oy + 1), R and C the tridiagonal sweep's right-hand side and coefficients; tile index first, so that
# neighbouring work items touch neighbouring memory.
@kernel function _tridiag_u!(new, old, L, URT, CUU, AU, BU, CU, rhsU, uRt1, uRt2, mU, wfa, tx, ty, ox, oy)
    ti, tj = @index(Global, NTuple)
    Nx, Ny = size(new)
    t = ti + (tj - 1) * (Nx ÷ tx)
    I0, J0 = (ti - 1) * tx, (tj - 1) * ty
    iMin, iMax, jMin, jMax = 1 - ox, tx + ox, 1 - oy, ty + oy
    di, dj = ox + 1, oy + 1
    @inbounds begin
        for j in jMin-1:jMax+1, i in iMin-1:iMax+1
            L[t, i + di, j + dj] = old[wrap(I0 + i, Nx), wrap(J0 + j, Ny)]
        end
        for j in jMin:jMax
            gj = wrap(J0 + j, Ny)
            for i in iMin:iMax
                gi = wrap(I0 + i, Nx)
                AA3 = 0.0
                i == iMin && (AA3 = AA3 - AU[gi, gj] * L[t, i - 1 + di, j + dj])
                i == iMax && (AA3 = AA3 - CU[gi, gj] * L[t, i + 1 + di, j + dj])
                r = rhsU[gi, gj] + AA3 + uRt1[gi, gj] * L[t, i + di, j - 1 + dj] + uRt2[gi, gj] * L[t, i + di, j + 1 + dj]
                URT[t, i + di] = r * mU[gi, gj]
                CUU[t, i + di] = CU[gi, gj]
            end
            g0 = wrap(I0 + iMin, Nx)
            CUU[t, iMin + di] = CUU[t, iMin + di] / BU[g0, gj]
            URT[t, iMin + di] = URT[t, iMin + di] / BU[g0, gj]
            for i in iMin+1:iMax
                gi = wrap(I0 + i, Nx)
                bet = BU[gi, gj] - AU[gi, gj] * CUU[t, i - 1 + di]
                CUU[t, i + di] = CUU[t, i + di] / bet
                URT[t, i + di] = (URT[t, i + di] - AU[gi, gj] * URT[t, i - 1 + di]) / bet
            end
            for i in iMax-1:-1:iMin
                URT[t, i + di] = URT[t, i + di] - CUU[t, i + di] * URT[t, i + 1 + di]
            end
            for i in iMin:iMax
                o = old[wrap(I0 + i, Nx), gj]
                L[t, i + di, j + dj] = o + wfa * (URT[t, i + di] - o)
            end
        end
        for j in 1:ty, i in 1:tx
            new[I0 + i, J0 + j] = L[t, i + di, j + dj]
        end
    end
end

# SEAICE_LSR_TRIDIAGV on every tile: y-lines, columns in order
@kernel function _tridiag_v!(new, old, L, VRT, CVV, AV, BV, CV, rhsV, vRt1, vRt2, mV, wfa, tx, ty, ox, oy)
    ti, tj = @index(Global, NTuple)
    Nx, Ny = size(new)
    t = ti + (tj - 1) * (Nx ÷ tx)
    I0, J0 = (ti - 1) * tx, (tj - 1) * ty
    iMin, iMax, jMin, jMax = 1 - ox, tx + ox, 1 - oy, ty + oy
    di, dj = ox + 1, oy + 1
    @inbounds begin
        for j in jMin-1:jMax+1, i in iMin-1:iMax+1
            L[t, i + di, j + dj] = old[wrap(I0 + i, Nx), wrap(J0 + j, Ny)]
        end
        for i in iMin:iMax
            gi = wrap(I0 + i, Nx)
            for j in jMin:jMax
                gj = wrap(J0 + j, Ny)
                AA3 = 0.0
                j == jMin && (AA3 = AA3 - AV[gi, gj] * L[t, i + di, j - 1 + dj])
                j == jMax && (AA3 = AA3 - CV[gi, gj] * L[t, i + di, j + 1 + dj])
                r = rhsV[gi, gj] + AA3 + vRt1[gi, gj] * L[t, i - 1 + di, j + dj] + vRt2[gi, gj] * L[t, i + 1 + di, j + dj]
                VRT[t, j + dj] = r * mV[gi, gj]
                CVV[t, j + dj] = CV[gi, gj]
            end
            g0 = wrap(J0 + jMin, Ny)
            CVV[t, jMin + dj] = CVV[t, jMin + dj] / BV[gi, g0]
            VRT[t, jMin + dj] = VRT[t, jMin + dj] / BV[gi, g0]
            for j in jMin+1:jMax
                gj = wrap(J0 + j, Ny)
                bet = BV[gi, gj] - AV[gi, gj] * CVV[t, j - 1 + dj]
                CVV[t, j + dj] = CVV[t, j + dj] / bet
                VRT[t, j + dj] = (VRT[t, j + dj] - AV[gi, gj] * VRT[t, j - 1 + dj]) / bet
            end
            for j in jMax-1:-1:jMin
                VRT[t, j + dj] = VRT[t, j + dj] - CVV[t, j + dj] * VRT[t, j + 1 + dj]
            end
            for j in jMin:jMax
                o = old[gi, wrap(J0 + j, Ny)]
                L[t, i + di, j + dj] = o + wfa * (VRT[t, j + dj] - o)
            end
        end
        for j in 1:ty, i in 1:tx
            new[I0 + i, J0 + j] = L[t, i + di, j + dj]
        end
    end
end

ntiles(g::DynamicsGrid) = (size(g.adv.maskC, 1) ÷ g.tile[1], size(g.adv.maskC, 2) ÷ g.tile[2])

function tridiag_u!(new, old, w::DynamicsWorkspace, wfa, g::DynamicsGrid, buf)
    (tx, ty), (ox, oy) = g.tile, g.halo
    launch!(_tridiag_u!, new, ntiles(g), new, old, buf.L, buf.R, buf.C, w.AU, w.BU, w.CU, w.rhsU, w.uRt1, w.uRt2,
            g.adv.maskW, wfa, tx, ty, ox, oy)
    return new
end

function tridiag_v!(new, old, w::DynamicsWorkspace, wfa, g::DynamicsGrid, buf)
    (tx, ty), (ox, oy) = g.tile, g.halo
    launch!(_tridiag_v!, new, ntiles(g), new, old, buf.L, buf.R, buf.C, w.AV, w.BV, w.CV, w.rhsV, w.vRt1, w.vRt2,
            g.adv.maskS, wfa, tx, ty, ox, oy)
    return new
end

# ── the line relaxation, one work GROUP per tile (the default) ────────────────────────────────────────────────────
# The same arithmetic as tridiag_u!/v! above, organised for a GPU. Per tile and component, a group of LSR_GROUP
# work items keeps the tile (with its halo) in on-chip memory; for each line in order, the right-hand side of every
# point is computed in parallel, then one work item runs the tridiagonal recurrences in on-chip memory, then the
# relaxed line is written back in parallel. The elimination factors (bet, and C/bet) depend only on the
# coefficients, which do not change during a Picard pass's sweeps: `lsr_factors!` computes them once per pass, in
# MITgcm's order, so they are the very numbers tridiag_u!/v! recompute every sweep. u and v run in one launch.
#
# Indexing for both components: a POSITION p runs along a line (u: i, v: j), a LINE q across (u: j, v: i); np, op
# are the tile's points and halo along a line, nq, oq across. Local arrays are indexed p + op + 1, q + oq + 1.
const LSR_GROUP = 64

@inline _lsr_dims(comp, tx, ty, ox, oy) = comp == 1 ? (tx, ox, ty, oy) : (ty, oy, tx, ox)
@inline _lsr_cell(comp, p, q, I0, J0, Nx, Ny) =
    comp == 1 ? (wrap(I0 + p, Nx), wrap(J0 + q, Ny)) : (wrap(I0 + q, Nx), wrap(J0 + p, Ny))
@inline function _lsr_tile(t, ntx, tx, ty)
    ti, tj = (t - 1) % ntx + 1, (t - 1) ÷ ntx + 1
    return (ti - 1) * tx, (tj - 1) * ty
end

# per tile, line and component: bet and C/bet along the line (SEAICE_LSR_TRIDIAGU/V's forward elimination)
@kernel function _lsr_factors!(FbetU, FcuuU, FbetV, FcuuV, w, Nx, Ny, tx, ty, ox, oy, ntx)
    t, k, comp = @index(Global, NTuple)
    np, op, nq, oq = _lsr_dims(comp, tx, ty, ox, oy)
    @inbounds if k <= nq + 2oq
        I0, J0 = _lsr_tile(t, ntx, tx, ty)
        A, B, C = comp == 1 ? (w.AU, w.BU, w.CU) : (w.AV, w.BV, w.CV)
        Fbet, Fcuu = comp == 1 ? (FbetU, FcuuU) : (FbetV, FcuuV)
        q = k - oq; lq = k + 1
        gi, gj = _lsr_cell(comp, 1 - op, q, I0, J0, Nx, Ny)
        Fbet[t, 2, lq] = B[gi, gj]
        Fcuu[t, 2, lq] = C[gi, gj] / B[gi, gj]
        for p in 2-op:np+op
            lp = p + op + 1
            gi, gj = _lsr_cell(comp, p, q, I0, J0, Nx, Ny)
            bet = B[gi, gj] - A[gi, gj] * Fcuu[t, lp - 1, lq]
            Fbet[t, lp, lq] = bet
            Fcuu[t, lp, lq] = C[gi, gj] / bet
        end
    end
end

@kernel function _lsr_sweep!(uNew, vNew, w, buf, mU, mV, wfaU, wfaV, Nx, Ny, tx, ty, ox, oy, ntx, nt, c0, kmax,
                             ::Val{NL}) where {NL}
    g = @index(Group, Linear)
    li = @index(Local, Linear)
    L = @localmem Float64 (NL, NL)
    R = @localmem Float64 (NL,)
    Aa = @localmem Float64 (NL,)
    Bt = @localmem Float64 (NL,)
    Cc = @localmem Float64 (NL,)
    @inbounds begin
        # the tile and its halo, from the start-of-sweep field
        comp = (g - 1) ÷ nt + c0; t = (g - 1) % nt + 1
        np, op, nq, oq = _lsr_dims(comp, tx, ty, ox, oy)
        I0, J0 = _lsr_tile(t, ntx, tx, ty)
        old = comp == 1 ? w.uTmp : w.vTmp
        Pn2 = np + 2op + 2
        for m in li:LSR_GROUP:Pn2 * (nq + 2oq + 2)
            lp = (m - 1) % Pn2 + 1; lq = (m - 1) ÷ Pn2 + 1
            gi, gj = _lsr_cell(comp, lp - op - 1, lq - oq - 1, I0, J0, Nx, Ny)
            L[lp, lq] = old[gi, gj]
        end
        @synchronize
        for k in 1:kmax
            # every point's right-hand side, and its factors, in parallel
            comp = (g - 1) ÷ nt + c0; t = (g - 1) % nt + 1
            np, op, nq, oq = _lsr_dims(comp, tx, ty, ox, oy)
            if k <= nq + 2oq
                I0, J0 = _lsr_tile(t, ntx, tx, ty)
                A, C, rhs, R1, R2, M = comp == 1 ? (w.AU, w.CU, w.rhsU, w.uRt1, w.uRt2, mU) :
                                                   (w.AV, w.CV, w.rhsV, w.vRt1, w.vRt2, mV)
                Fbet, Fcuu = comp == 1 ? (buf.FbetU, buf.FcuuU) : (buf.FbetV, buf.FcuuV)
                q = k - oq; lq = k + 1
                for m in li:LSR_GROUP:np + 2op
                    p = m - op; lp = m + 1
                    gi, gj = _lsr_cell(comp, p, q, I0, J0, Nx, Ny)
                    AA3 = 0.0
                    p == 1 - op && (AA3 = AA3 - A[gi, gj] * L[lp - 1, lq])
                    p == np + op && (AA3 = AA3 - C[gi, gj] * L[lp + 1, lq])
                    r = rhs[gi, gj] + AA3 + R1[gi, gj] * L[lp, lq - 1] + R2[gi, gj] * L[lp, lq + 1]
                    R[lp] = r * M[gi, gj]
                    Aa[lp] = A[gi, gj]; Bt[lp] = Fbet[t, lp, lq]; Cc[lp] = Fcuu[t, lp, lq]
                end
            end
            @synchronize
            # the recurrences, one work item
            comp = (g - 1) ÷ nt + c0
            np, op, nq, oq = _lsr_dims(comp, tx, ty, ox, oy)
            if li == 1 && k <= nq + 2oq
                Pn = np + 2op
                R[2] = R[2] / Bt[2]
                for lp in 3:Pn+1
                    R[lp] = (R[lp] - Aa[lp] * R[lp - 1]) / Bt[lp]
                end
                for lp in Pn:-1:2
                    R[lp] = R[lp] - Cc[lp] * R[lp + 1]
                end
            end
            @synchronize
            # the relaxed line back into the tile, in parallel
            comp = (g - 1) ÷ nt + c0; t = (g - 1) % nt + 1
            np, op, nq, oq = _lsr_dims(comp, tx, ty, ox, oy)
            if k <= nq + 2oq
                I0, J0 = _lsr_tile(t, ntx, tx, ty)
                old = comp == 1 ? w.uTmp : w.vTmp
                wfa = comp == 1 ? wfaU : wfaV
                q = k - oq; lq = k + 1
                for m in li:LSR_GROUP:np + 2op
                    lp = m + 1
                    gi, gj = _lsr_cell(comp, m - op, q, I0, J0, Nx, Ny)
                    o = old[gi, gj]
                    L[lp, lq] = o + wfa * (R[lp] - o)
                end
            end
            @synchronize
        end
        # the tile's interior into the new field
        comp = (g - 1) ÷ nt + c0; t = (g - 1) % nt + 1
        np, op, nq, oq = _lsr_dims(comp, tx, ty, ox, oy)
        I0, J0 = _lsr_tile(t, ntx, tx, ty)
        new = comp == 1 ? uNew : vNew
        for m in li:LSR_GROUP:np * nq
            p = (m - 1) % np + 1; q = (m - 1) ÷ np + 1
            gi, gj = _lsr_cell(comp, p, q, I0, J0, Nx, Ny)
            new[gi, gj] = L[p + op + 1, q + oq + 1]
        end
    end
end

lsr_local_size(g::DynamicsGrid) = max(g.tile[1] + 2g.halo[1] + 2, g.tile[2] + 2g.halo[2] + 2)

function lsr_factors!(buf, w::DynamicsWorkspace, g::DynamicsGrid)
    (tx, ty), (ox, oy) = g.tile, g.halo
    Nx, Ny = size(g.adv.maskC)
    ntx, nty = ntiles(g)
    kmax = max(tx + 2ox, ty + 2oy)
    launch!(_lsr_factors!, w.AU, (ntx * nty, kmax, 2), buf.FbetU, buf.FcuuU, buf.FbetV, buf.FcuuV, w, Nx, Ny,
            tx, ty, ox, oy, ntx)
    return buf
end

# one sweep of the u lines (doU) and the v lines (doV) on every tile: uIce, vIce from w.uTmp, w.vTmp
function lsr_sweep!(uIce, vIce, w::DynamicsWorkspace, wfaU, wfaV, doU, doV, g::DynamicsGrid, buf)
    (tx, ty), (ox, oy) = g.tile, g.halo
    Nx, Ny = size(uIce)
    ntx, nty = ntiles(g)
    nt = ntx * nty
    ncomp = doU + doV
    ncomp == 0 && return nothing
    c0 = doU ? 1 : 2
    kmax = max(doU ? ty + 2oy : 0, doV ? tx + 2ox : 0)
    kernel! = _lsr_sweep!(get_backend(uIce), (LSR_GROUP, 1))
    kernel!(uIce, vIce, w, buf, g.adv.maskW, g.adv.maskS, wfaU, wfaV, Nx, Ny, tx, ty, ox, oy, ntx, nt, c0, kmax,
            Val(lsr_local_size(g)); ndrange = (LSR_GROUP, nt * ncomp))
    return nothing
end

"""
    lsr_buffers(g::DynamicsGrid)

The LSR's per-tile scratch, on the grid's device: the one-work-item kernels' working copy (L, R, C) and the
elimination factors of the work-group kernel (FbetU, FcuuU, FbetV, FcuuV). Make it once and pass it to
`dynamics_step!` as `buf`.
"""
function lsr_buffers(g::DynamicsGrid)
    tx, ty = g.tile; ox, oy = g.halo
    nt = prod(ntiles(g))
    n = lsr_local_size(g)
    z(dims...) = fill!(similar(g.adv.maskC, dims...), 0)
    return (L = z(nt, tx + 2ox + 2, ty + 2oy + 2), R = z(nt, n), C = z(nt, n),
            FbetU = z(nt, n, n), FcuuU = z(nt, n, n), FbetV = z(nt, n, n), FcuuV = z(nt, n, n))
end

# ── one step (seaice_dynsolver.F) ─────────────────────────────────────────────────────────────────────────────────
# forcing: ice mass, tilt
@kernel function _mass_tilt!(w, HEFF, HSNOW, etaN, p, recip_rhoConst)
    i, j = @index(Global, NTuple)
    Nx, Ny = size(HEFF)
    @inbounds begin
        im, jm = wrap(i - 1, Nx), wrap(j - 1, Ny)
        w.massC[i, j] = p.ρ_ice * HEFF[i, j] + p.ρ_snow * HSNOW[i, j]
        w.massU[i, j] = p.ρ_ice * 0.5 * (HEFF[i, j] + HEFF[im, j]) + p.ρ_snow * 0.5 * (HSNOW[i, j] + HSNOW[im, j])
        w.massV[i, j] = p.ρ_ice * 0.5 * (HEFF[i, j] + HEFF[i, jm]) + p.ρ_snow * 0.5 * (HSNOW[i, j] + HSNOW[i, jm])
        sIceLoad = HEFF[i, j] * p.ρ_ice + HSNOW[i, j] * p.ρ_snow
        w.phi[i, j] = p.gravity * etaN[i, j] + (sIceLoad * p.gravity * p.sIceLoadFac) * recip_rhoConst
    end
end

@kernel function _forcing0!(w, AREA, g)
    i, j = @index(Global, NTuple)
    a = g.adv
    Nx, Ny = size(AREA)
    @inbounds begin
        im, jm = wrap(i - 1, Nx), wrap(j - 1, Ny)
        fx = w.taux[i, j] * 0.5 * (AREA[i, j] + AREA[im, j])
        fy = w.tauy[i, j] * 0.5 * (AREA[i, j] + AREA[i, jm])
        w.fx0[i, j] = fx - w.massU[i, j] * a.recip_dxC[i, j] * (w.phi[i, j] - w.phi[im, j])
        w.fy0[i, j] = fy - w.massV[i, j] * a.recip_dyC[i, j] * (w.phi[i, j] - w.phi[i, jm])
    end
end

@kernel function _lsr_start!(w, uIce, vIce, AREA, recip_deltaT)
    i, j = @index(Global, NTuple)
    Nx, Ny = size(AREA)
    @inbounds begin
        im, jm = wrap(i - 1, Nx), wrap(j - 1, Ny)
        w.areaW[i, j] = 0.5 * (AREA[i, j] + AREA[im, j])
        w.areaS[i, j] = 0.5 * (AREA[i, j] + AREA[i, jm])
        w.uNm1[i, j] = uIce[i, j]; w.vNm1[i, j] = vIce[i, j]
        w.fxTmp[i, j] = w.fx0[i, j] + w.massU[i, j] * recip_deltaT * w.uNm1[i, j]
        w.fyTmp[i, j] = w.fy0[i, j] + w.massV[i, j] * recip_deltaT * w.vNm1[i, j]
    end
end

"""
    dynamics_step!(uIce, vIce, w, HEFF, AREA, HSNOW, uwind, vwind, etaN, uVel, vVel, g, p; buf, boundary) -> passes

One call of seaice_dynsolver.F (C grid, LSR), in place on `uIce`, `vIce` (faces), with the ice state at the
start of the step, the EXF wind at cell centres, the sea surface height `etaN` and the ocean's top-level velocity
(`uVel`, `vVel`, faces) as the ocean has them at the start of the step. Returns, per Picard pass, MITgcm's log
line numbers: `(iters_u, dU, iters_v, dV)` (SEAICE_LSR's ICOUNT1, S1, ICOUNT2, S2). Velocities are clipped to
±p.clip at the end; the last pass's viscosities, pressure and drag stay in `w`. Every array (and `g`, `w`, `buf`,
`boundary`) on one device; pass `buf = lsr_buffers(g)` made once, or it is allocated per call. `lsr = :group`
(default) runs the line relaxation with a work group per tile (the GPU kernel), `:serial` with one work item per
tile (tridiag_u!/v!); the two do the same arithmetic. With `ocean_stress = (fu, fv)` (holding the open-ocean
stress on the faces, `exf_ocean_stress!`) the step also computes the stress the ocean feels (seaice_ocean_stress.F,
called by seaice_dynsolver.F after the solver and before the clip).
"""
function dynamics_step!(uIce, vIce, w::DynamicsWorkspace, HEFF, AREA, HSNOW, uwind, vwind, etaN, uVel, vVel,
                        g::DynamicsGrid, p::DynamicsParameters; buf = lsr_buffers(g), boundary = nothing,
                        lsr = :group, ocean_stress = nothing)
    a = g.adv; mU = a.maskW; mV = a.maskS
    nd = size(uIce)
    # forcing: air stress, ice mass, tilt (seaice_dynsolver.F)
    air_stress!(w.taux, w.tauy, uIce, vIce, uwind, vwind, g, p)
    launch!(_mass_tilt!, uIce, nd, w, HEFF, HSNOW, etaN, p, 1.0 / p.ρ₀)
    launch!(_forcing0!, uIce, nd, w, AREA, g)
    ice_strength!(w.press0, w.zMax, HEFF, AREA, g, p)
    # OBCS_APPLY_UVICE (seaice_dynsolver.F: after the forcing, before the solver)
    boundary === nothing || apply_boundary_velocity!(uIce, vIce, a, boundary)

    # SEAICE_LSR
    launch!(_lsr_start!, uIce, nd, w, uIce, vIce, AREA, 1.0 / p.Δt)
    passes = NTuple{4, Float64}[]
    for ipass in 1:p.nonlin_iters
        WFAU, WFAV = p.relaxU, p.relaxV
        S1 = S2 = 0.0; S1A = S2A = 0.80
        if ipass == 1
            copyto!(w.uC, uIce); copyto!(w.vC, vIce)
        elseif ipass == 2 && p.nonlin_iters <= 2
            uIce .= 0.5 .* (uIce .+ w.uNm1); vIce .= 0.5 .* (vIce .+ w.vNm1)
            copyto!(w.uC, uIce); copyto!(w.vC, vIce)
        else
            w.uC .= 0.5 .* (uIce .+ w.uC); w.vC .= 0.5 .* (vIce .+ w.vC)
        end
        strain_rates!(w.e11, w.e22, w.e12, w.uC, w.vC, g)
        viscosities!(w, g, p)
        ocean_drag!(w.DWATN, w.uC, w.vC, uVel, vVel, g, p)
        lsr_system!(w, uIce, vIce, uVel, vVel, g, p)
        lsr === :group && lsr_factors!(buf, w, g)

        doU = doV = true
        ICOUNT1 = ICOUNT2 = p.linear_iters
        for m in 1:p.linear_iters
            (doU || doV) || break
            copyto!(w.uTmp, uIce); copyto!(w.vTmp, vIce)
            if lsr === :group
                lsr_sweep!(uIce, vIce, w, WFAU, WFAV, doU, doV, g, buf)
            else
                doU && tridiag_u!(uIce, w.uTmp, w, WFAU, g, buf)
                doV && tridiag_v!(vIce, w.vTmp, w, WFAV, g, buf)
            end
            if doU && m % p.ncheck == 0
                S1 = Float64(max_masked_change(w.chk, uIce, w.uTmp, mU))
                (m > 1 && S1 > S1A) && (WFAU = 0.0)
                S1A = S1
                S1 < p.lsr_error && (ICOUNT1 = m; doU = false)
            end
            if doV && m % p.ncheck == 0
                S2 = Float64(max_masked_change(w.chk, vIce, w.vTmp, mV))
                (m > 1 && S2 > S2A) && (WFAV = 0.0)
                S2A = S2
                S2 < p.lsr_error && (ICOUNT2 = m; doV = false)
            end
        end
        uIce .= uIce .* mU; vIce .= vIce .* mV
        push!(passes, (Float64(ICOUNT1), S1, Float64(ICOUNT2), S2))
    end
    # seaice_ocean_stress.F, then SEAICE_ALLOW_CLIPVELS (seaice_dynsolver.F's order)
    ocean_stress === nothing || ocean_stress!(ocean_stress..., uIce, vIce, uVel, vVel, AREA, w, g, p)
    clip = p.clip
    uIce .= max.(min.(uIce, clip), -clip)
    vIce .= max.(min.(vIce, clip), -clip)
    return passes
end

@kernel function _ocean_stress!(fu, fv, uIce, vIce, uVel, vVel, AREA, DW, g, COSWAT, SINWAT)
    i, j = @index(Global, NTuple)
    Nx, Ny = size(fu)
    @inbounds begin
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
end

"""
    ocean_stress!(fu, fv, uIce, vIce, uVel, vVel, AREA, w, g, p)

seaice_ocean_stress.F (not HB87): the stress the ocean feels, (1 - A) * fu + A * (ice-ocean drag), on the faces.
`fu`, `fv` come in holding the open-ocean (EXF) stress. Call it with the velocities before the clip (MITgcm's
order: `dynamics_step!(...; ocean_stress = (fu, fv))` does).
"""
function ocean_stress!(fu, fv, uIce, vIce, uVel, vVel, AREA, w::DynamicsWorkspace, g::DynamicsGrid,
                       p::DynamicsParameters)
    deg2rad = 2 * π / 360
    SINWAT = sin(p.water_turn * deg2rad); COSWAT = cos(p.water_turn * deg2rad)
    launch!(_ocean_stress!, fu, size(fu), fu, fv, uIce, vIce, uVel, vVel, AREA, w.DWATN, g, COSWAT, SINWAT)
    return fu, fv
end
