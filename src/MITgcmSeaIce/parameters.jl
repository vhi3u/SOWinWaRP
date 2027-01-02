# parameters.jl -- MITgcm checkpoint68u sea-ice and EXF constants, as B-SOSE iteration 156 sets them.
#
# Every value is either an i156 data.seaice entry (marked i156) or a checkpoint68u default (seaice_readparms.F,
# exf_readparms.F, set_defaults.F), with the default's source line where it is not obvious. With pkg/exf on, the
# sea ice takes rhoAir, cpAir, lhEvap, lhFusion, the emissivities and Stefan-Boltzmann from EXF (seaice_readparms.F
# 435-446), so the ice emissivity is EXF's 0.95, not the sea-ice package's own 0.97.
#
# Run-time choices that are fixed here because i156 uses them (the code paths of the other choices are not ported):
#   usePW79thermodynamics, SEAICE_EXTERNAL_FLUXES, useRelativeWind, SEAICE_useMultDimSnow, SEAICEuseFlooding,
#   areaGainFormula 1, areaLossFormula 1, useMaykutSatVapPoly FALSE, postSolvTempIter 2, mcPheeStepFunc FALSE,
#   growMeltByConv FALSE, no snowPrecipFile, linear free surface (no heatConsFix term), no ITD, no SItracers.
# The southern-hemisphere albedos and HO_south default to the northern ones, so one set serves both.

struct SeaIceParameters{FT, N}
    Δt           :: FT     # SEAICE_deltaTtherm = deltaT (s)
    Δz_surface   :: FT     # drF(1), the ocean's top cell (m)
    # ── ocean and fresh water (model "data")
    ρ₀           :: FT     # rhoConst
    ρ_fresh      :: FT     # rhoConstFresh
    c_ocean      :: FT     # HeatCapacity_Cp
    # ── ice and snow
    ρ_ice        :: FT     # SEAICE_rhoIce 910
    ρ_snow       :: FT     # SEAICE_rhoSnow 330
    L_fusion     :: FT     # = EXF flami 3.34e5
    L_evap       :: FT     # = EXF flamb 2.5e6
    k_ice        :: FT     # SEAICE_iceConduct 2.1656
    k_snow       :: FT     # SEAICE_snowConduct 0.31
    snow_thick   :: FT     # SEAICE_snowThick 0.15 (HCUT: snow depth that fully hides the ice albedo)
    shortwave    :: FT     # SEAICE_shortwave 0.30 (XIO: penetrating fraction under bare ice)
    dry_ice_albedo  :: FT  # 0.75
    wet_ice_albedo  :: FT  # 0.66
    dry_snow_albedo :: FT  # 0.84
    wet_snow_albedo :: FT  # 0.70
    wet_albedo_temp :: FT  # SEAICE_wetAlbTemp -1e-3 (°C below 0 at which the surface counts as wet)
    # ── air (EXF)
    ρ_air        :: FT     # atmrho 1.2
    c_air        :: FT     # atmcp 1005
    dalton       :: FT     # SEAICE_dalton 1.75e-3
    ice_emissivity  :: FT  # EXF ice_emissivity 0.95
    snow_emissivity :: FT  # EXF snow_emissivity 0.95
    stefan_boltzmann :: FT # 5.67e-8
    # ── freezing point, salt
    Tf0          :: FT     # SEAICE_tempFrz0 0.0901 (i156 leaves the default)
    dTf_dS       :: FT     # SEAICE_dTempFrz_dS -0.0575
    salt0        :: FT     # SEAICE_salt0 4 (i156)
    # ── growth, area, regularisation
    HO           :: FT     # 0.5
    area_reg     :: FT     # siEps 1e-5
    hice_reg     :: FT     # 0.05
    area_floor   :: FT     # siEps
    area_max     :: FT     # 1
    siEps        :: FT     # 1e-5: ice thinner than this is removed (seaice_reg_ridge)
    mcPhee_taper :: FT     # 0
    mcPhee_piston :: FT    # min(12.5 × 0.0056 × 0.0125, Δz/Δt) = 8.75e-4 m/s (seaice_init_fixed.F)
    frazil_frac  :: FT     # 1
    open_grow    :: FT     # facOpenGrow 1 (SEAICE_doOpenWaterGrowth TRUE)
    open_melt    :: FT     # facOpenMelt 0 (SEAICE_doOpenWaterMelt FALSE)
    sw_frac      :: FT     # SEAICE_SWFrac: shortwave that passes the top cell (SHORTWAVE_HEATING, Jerlov type 2)
    pdf          :: NTuple{N, FT}  # SEAICE_PDF, 1/multDim each
    # ── surface solver
    imax_tice    :: Int    # IMAX_TICE 6 (i156)
    min_lwdown   :: FT     # 60
    min_atemp    :: FT     # -50 (°C)
    eps          :: FT     # SEAICE_EPS 1e-10
    eps_sq       :: FT     # SEAICE_EPS²
    celsius2K    :: FT     # 273.15
    # ── B-SOSE i156 only (not checkpoint68u)
    heff_max     :: FT     # HEFF cap (m), Inf = none. i156's SIheff never exceeds 3.00 m (2013-2024); booked as
                           # checkpoint64's SEAICE_CAP_HEFF did: the excess joins d_HEFFbyNEG (seaice_reg_ridge here)
    cap_heat     :: Bool   # true: the cut ice takes its latent heat from the ocean (checkpoint64); false: fresh water
                           # and salt only, cut after growth (thermodynamic_step), no heat
    cap_fresh    :: Bool   # with cap_heat false -- true: the cut goes to the ocean as fresh water and salt; false: it is
                           # deleted, no fresh water, salt or heat (what i156's budget shows, tools/bsose_ice_closure.jl)
end

"""
    jerlov_swfrac(z)

MITgcm's swfrac.F for Jerlov water type 2 (the hard-wired default): the fraction of surface shortwave reaching depth
`z` (m, negative down).
"""
function jerlov_swfrac(z)
    z < -200 && return zero(z)        # facz < -200 -> 0 (fact = 1)
    return 0.62 * exp(z / 0.6) + (1 - 0.62) * exp(z / 20.0)
end

"""
    i156_parameters(FT = Float64; Δt, Δz_surface, ρ₀ = 1035, ρ_fresh = ρ₀, c_ocean = 3994, multDim = 7,
                    shortwave_heating = true, heff_max = Inf, cap_heat = true, cap_fresh = true)

The parameter set of B-SOSE i156's sea ice for an ocean of top-cell thickness `Δz_surface` stepped every `Δt`.
`shortwave_heating = true` is B-SOSE's build (CPP_OPTIONS.h defines SHORTWAVE_HEATING): the open-water growth then
leaves out the shortwave that passes the top cell. `heff_max` caps HEFF (m) in `reg_ridge`, the way checkpoint64's
SEAICE_CAP_HEFF did (MAX_HEFF; retired by checkpoint65): the excess counts as d_HEFFbyNEG, so the ocean receives it
as fresh water and salt and supplies its latent heat. `cap_heat = false` cuts after `growth` instead and books
only the fresh water and salt: no latent heat, so heat is not conserved by the cut. With checkpoint64's booking a
4.2 m top cell cools ~17 K per metre cut, and at a converging coast the supercooled water regrows ice that is cut
again (bsose_mitice, 2026-12-31: -66 °C). `cap_fresh = false` (with `cap_heat = false`) deletes the cut: no fresh
water, salt or heat. Not conservative, but B-SOSE i156's own budget says so: south of 50S its fresh water grows
~3600 km³ of ice a year more than its ice volume keeps, 88 % of it in the cells that reach 3 m
(tools/bsose_ice_closure.jl, 2014-2015). The default, no cap, is checkpoint68u.
"""
function i156_parameters(FT = Float64; Δt, Δz_surface, ρ₀ = 1035.0, ρ_fresh = ρ₀, c_ocean = 3994.0, multDim = 7,
                         shortwave_heating = true, heff_max = Inf, cap_heat = true, cap_fresh = true)
    piston = min(12.5 * 0.0056 * 0.0125, Δz_surface / Δt)
    swf = shortwave_heating ? jerlov_swfrac(-Δz_surface) : 0.0
    pdf = ntuple(_ -> FT(1 / multDim), multDim)
    return SeaIceParameters{FT, multDim}(
        Δt, Δz_surface, ρ₀, ρ_fresh, c_ocean,
        910.0, 330.0, 3.34e5, 2.5e6, 2.1656, 0.31, 0.15, 0.30,
        0.75, 0.66, 0.84, 0.70, -1e-3,
        1.2, 1005.0, 1.75e-3, 0.95, 0.95, 5.670e-8,
        0.0901, -0.0575, 4.0,
        0.5, 1e-5, 0.05, 1e-5, 1.0, 1e-5,
        0.0, piston, 1.0, 1.0, 0.0, swf, pdf,
        6, 60.0, -50.0, 1e-10, 1e-20, 273.15, heff_max, cap_heat, cap_fresh)
end

# ── EXF (Large & Yeager 2004 bulk, exf_readparms.F 329-372) ───────────────────────────────────────────────────
Base.@kwdef struct ExfParameters{FT}
    cen2kel      :: FT = 273.15
    gravity_mks  :: FT = 9.81
    ρ_air        :: FT = 1.2
    c_air        :: FT = 1005.0
    L_evap       :: FT = 2.5e6       # flamb
    cvapor_fac   :: FT = 640380.0
    cvapor_exp   :: FT = 5107.4
    humid_fac    :: FT = 0.606
    gamma_blk    :: FT = 0.010
    saltsat      :: FT = 0.980
    cdrag_1      :: FT = 0.0027
    cdrag_2      :: FT = 0.000142
    cdrag_3      :: FT = 0.0000764
    cstanton_1   :: FT = 0.0327
    cstanton_2   :: FT = 0.0180
    cdalton      :: FT = 0.0346
    zolmin       :: FT = -100.0
    psim_fac     :: FT = 5.0
    zref         :: FT = 10.0
    hu           :: FT = 10.0
    ht           :: FT = 2.0
    umin         :: FT = 0.5
    karman       :: FT = 0.4
    albedo       :: FT = 0.1         # exf_albedo (ALLOW_ZENITHANGLE off)
    ocean_emissivity :: FT = 5.50e-8 / 5.670e-8
    stefan_boltzmann :: FT = 5.670e-8
    ρ_fresh      :: FT = 1000.0      # rhoConstFresh, for evap in m/s
    bulk_cdn_scale :: FT = 1.0       # exf_scal_BulkCdn
    niter        :: Int = 2          # niter_bulk
end
