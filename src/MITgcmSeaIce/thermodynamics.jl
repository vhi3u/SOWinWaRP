# thermodynamics.jl -- MITgcm checkpoint68u sea-ice thermodynamics for one cell and one step, as B-SOSE i156 runs it:
# seaice_reg_ridge.F (clean-up), seaice_growth.F and seaice_solve4temp.F, preprocessed with B-SOSE's
# SEAICE_OPTIONS.h and EXF_OPTIONS.h (2026-12-29) so that only the live code path is ported. Variable names follow
# the Fortran (d_HEFFbyOCNonICE -> dH_ocn, r_QbyATM_cover -> rQ_atm_cover, ...), and each block names its source.
#
# Units as in MITgcm: HEFF and HSNOW are effective thicknesses (m, volume per cell area), heat budgets are kept in
# metres of ice ("HI": Q × Δt / (ρ_ice L_fusion)), positive = growth.
#
# Everything is scalar and allocation-free so the same functions run inside a GPU kernel.

"""
    solve4temp(UG, hice, hsnow, T_in, Ta, qa, swdown, lwdown, S, p)

seaice_solve4temp.F for one thickness category: Newton iterations (IMAX_TICE) on the ice/snow surface temperature
`T_in` (K) of ice `hice` thick under snow `hsnow` (actual thicknesses, m), with wind speed `UG` relative to the ice.
Returns `(T, F_ia, penetrating_sw, FW_sublim)`: the new surface temperature, the ice-to-air heat flux (W/m², +
upward, the ice's heat loss: + grows ice), the shortwave passing through the ice (W/m², negative = into the ocean)
and the sublimation (kg/m²/s).
"""
@inline function solve4temp(UG, hice, hsnow, T_in, Ta, qa, swdown, lwdown, S, p::SeaIceParameters)
    FT = typeof(T_in)
    hice > 0 || return (T = T_in, F_ia = zero(FT), penetrating_sw = zero(FT), FW_sublim = zero(FT))

    # constants (Maykut's saturation vapour pressure over ice, the else-branch of useMaykutSatVapPoly)
    lnTEN = log(FT(10))
    aa1 = FT(2663.5); aa2 = FT(12.537); bb1 = FT(0.622); bb2 = 1 - bb1
    Ppascals = FT(100000)
    cc0 = exp(aa2 * lnTEN)
    cc1 = cc0 * aa1 * bb1 * Ppascals * lnTEN
    cc2 = cc0 * bb2
    D1 = p.dalton * p.c_air * p.ρ_air
    lhSublim = p.L_evap + p.L_fusion
    D1I = p.dalton * lhSublim * p.ρ_air
    TMELT = p.celsius2K
    HCUT = p.snow_thick
    recip_HCUT = HCUT > 0 ? 1 / HCUT : zero(FT)
    SurfMeltTemp = TMELT + p.wet_albedo_temp

    lwdownLoc = max(p.min_lwdown, lwdown)
    atempLoc = max(p.celsius2K + p.min_atemp, Ta)
    tempFrz = p.dTf_dS * S + p.Tf0 + p.celsius2K
    if hsnow > 0
        D3 = p.snow_emissivity * p.stefan_boltzmann
        lwdownLoc = p.snow_emissivity * lwdownLoc
    else
        D3 = p.ice_emissivity * p.stefan_boltzmann
        lwdownLoc = p.ice_emissivity * lwdownLoc
    end

    # albedo from the INCOMING surface temperature
    if T_in >= SurfMeltTemp
        alb_ice = p.wet_ice_albedo;  alb_snow = p.wet_snow_albedo
    else
        alb_ice = p.dry_ice_albedo;  alb_snow = p.dry_snow_albedo
    end
    if hsnow > HCUT
        alb = alb_snow
    elseif HCUT <= 0
        alb = alb_ice
    else
        alb = min(alb_ice + hsnow * recip_HCUT * (alb_snow - alb_ice), alb_snow)
    end
    penetSWFrac = hsnow > 0 ? zero(FT) : p.shortwave * exp(FT(-1.5) * hice)
    penetrating_sw = -(1 - alb) * penetSWFrac * swdown
    absorbedSW = (1 - alb) * (1 - penetSWFrac) * swdown
    effConduct = p.k_ice * p.k_snow / (p.k_snow * hice + p.k_ice * hsnow)

    T = T_in
    for _ in 1:p.imax_tice
        t1 = T; t2 = t1 * t1; t3 = t2 * t1; t4 = t2 * t2
        mm_pi = exp((-aa1 / t1 + aa2) * lnTEN)
        qhice = bb1 * mm_pi / (Ppascals - (1 - bb1) * mm_pi)
        cc3t = exp(aa1 / t1 * lnTEN)
        dd = cc2 - cc3t * Ppascals
        dqh_dTs = cc1 * cc3t / ((dd * dd) * t2)
        F_c = effConduct * (tempFrz - t1)
        F_lh = D1I * UG * (qhice - qa)
        F_lwu = t4 * D3
        F_sens = D1 * UG * (t1 - atempLoc)
        F_ia = -lwdownLoc - absorbedSW + F_lwu + F_sens + F_lh
        dFia_dTs = 4 * D3 * t3 + D1 * UG + D1I * UG * dqh_dTs
        T = T + (F_c - F_ia) / (effConduct + dFia_dTs)
        T = min(T, TMELT)                     # (the MIN_TICE floor applies only with useMaykutSatVapPoly)
    end

    # postSolvTempIter = 2: the fluxes at the final temperature
    t1 = T; t2 = t1 * t1; t4 = t2 * t2
    mm_pi = exp((-aa1 / t1 + aa2) * lnTEN)
    qhice = bb1 * mm_pi / (Ppascals - (1 - bb1) * mm_pi)
    F_lh = D1I * UG * (qhice - qa)
    F_lwu = t4 * D3
    F_sens = D1 * UG * (t1 - atempLoc)
    F_ia = -lwdownLoc - absorbedSW + F_lwu + F_sens + F_lh
    return (; T, F_ia, penetrating_sw, FW_sublim = F_lh / lhSublim)
end

"""
    reg_ridge(HEFF, AREA, HSNOW, TICES, p)

seaice_reg_ridge.F: remove negative ice and snow, remove ice thinner than siEps (and its snow; the categories'
surface temperatures go back to 0 °C), and keep AREA in [area_floor, area_max] where there is ice or snow, 0 where
there is none; with `p.heff_max` finite and `p.cap_heat`, cut HEFF to it (checkpoint64's SEAICE_CAP_HEFF, the cut
booked in dH_neg). Returns `(HEFF, AREA, HSNOW, TICES, dH_neg, dS_neg, dH_cap)`: the thickness added (m), and of
dH_neg the cap's part.
"""
@inline function reg_ridge(HEFF, AREA, HSNOW, TICES::NTuple{N}, p::SeaIceParameters) where N
    FT = typeof(HEFF)
    dH_neg = max(-HEFF, zero(FT)); HEFF += dH_neg
    dS_neg = max(-HSNOW, zero(FT)); HSNOW += dS_neg
    AREA = max(AREA, zero(FT))
    t1 = zero(FT); t2 = zero(FT)
    if HEFF <= p.siEps
        t1 = -HEFF
        t2 = -HSNOW
        TICES = ntuple(_ -> p.celsius2K, Val(N))
    end
    HEFF += t1; HSNOW += t2
    dH_neg += t1; dS_neg += t2
    dH_cap = zero(FT)
    if p.cap_heat && HEFF > p.heff_max         # checkpoint64 SEAICE_CAP_HEFF (B-SOSE i156's 3 m ceiling); off by default
        dH_cap = p.heff_max - HEFF
        HEFF += dH_cap; dH_neg += dH_cap
    end
    (HEFF == 0 && HSNOW == 0) && (AREA = zero(FT))
    (HEFF > 0 || HSNOW > 0) && (AREA = max(AREA, p.area_floor))
    AREA = min(AREA, p.area_max)
    return (; HEFF, AREA, HSNOW, TICES, dH_neg, dS_neg, dH_cap)
end

"""
    growth(HEFF, AREA, HSNOW, TICES, dH_neg, dS_neg, θ, S, ui, vi, Ta, qa, u_wind, v_wind, swdown, lwdown, precip,
           Qnet_open, Qsw_open, evap, runoff, mask, p)

seaice_growth.F for one cell, after `reg_ridge` (whose `dH_neg`, `dS_neg` it books). `θ`, `S`: the ocean's top
cell (°C, g/kg); `ui`, `vi`: the ice velocity at the cell centre (the average of the two faces); the atmosphere as
EXF reads it (Ta in K, qa kg/kg, wind m/s, radiation W/m², precip m/s); `Qnet_open`, `Qsw_open`, `evap`: EXF's
open-water fluxes (MITgcm signs, see `exf_open_water`); `mask`: HEFFM (1 ocean, 0 land).

Returns the new state and what the ocean receives: `Qnet`, `Qsw` (W/m², + upward), `EmPmR` (kg/m²/s, + out of the
ocean) and `saltFlux` (g/m²/s, + into the ice, i.e. out of the ocean), plus MITgcm's budget diagnostics per second
(`SIdHbOCN`, `SIdHbATC`, ...) and `SIatmQnt`, `SIatmFW`.
"""
@inline function growth(HEFF, AREA, HSNOW, TICES::NTuple{N}, dH_neg, dS_neg, θ, S, ui, vi,
                        Ta, qa, u_wind, v_wind, swdown, lwdown, precip, Qnet_open, Qsw_open, evap, runoff, mask,
                        p::SeaIceParameters{FT, N}) where {FT, N}
    Δt = p.Δt
    recip_Δt = 1 / Δt
    ICE2SNOW = p.ρ_ice / p.ρ_snow
    SNOW2ICE = 1 / ICE2SNOW
    QI = p.ρ_ice * p.L_fusion
    convertQ2HI = Δt / QI
    convertHI2Q = 1 / convertQ2HI
    convertPRECIP2HI = Δt * p.ρ_fresh / p.ρ_ice
    convertHI2PRECIP = 1 / convertPRECIP2HI
    denominator = zero(FT)
    for IT in 1:N
        denominator += IT * p.pdf[IT]
    end
    denominator = 2 * denominator - 1
    recip_denominator = 1 / denominator
    areaPDFfac = denominator / N

    HEFFpreTH = HEFF; HSNWpreTH = HSNOW; AREApreTH = AREA

    # actual (per ice-covered area) thicknesses, regularised
    if HEFFpreTH > 0
        t1 = sqrt(AREApreTH * AREApreTH + p.area_reg * p.area_reg)
        t2 = HEFFpreTH / t1
        heffActual = sqrt(t2 * t2 + p.hice_reg * p.hice_reg)
        hsnowActual = HSNWpreTH / t1
        recip_heffActual = AREApreTH / sqrt(HEFFpreTH * HEFFpreTH + p.hice_reg * p.hice_reg)
    else
        heffActual = zero(FT); hsnowActual = zero(FT); recip_heffActual = zero(FT)
    end

    # open water: SEAICE_EXTERNAL_FLUXES -> EXF's Qnet and Qsw (seaice_budget_ocean.F)
    a_Q_open = Qnet_open
    a_QSW_open = Qsw_open

    # wind relative to the ice (useRelativeWind)
    du = u_wind - ui; dv = v_wind - vi
    sp² = du * du + dv * dv
    UG = sp² <= p.eps_sq ? p.eps : sqrt(sp²)

    # the 7 thickness categories (SEAICE_useMultDimSnow: snow spread the same way)
    # (the let: heffActual and hsnowActual are assigned on two branches above, and a closure capturing such a
    # variable may box it, which a GPU kernel cannot compile)
    cats = let heffActual = heffActual, hsnowActual = hsnowActual
        ntuple(Val(N)) do IT
            pFac = (2 * IT - 1) * recip_denominator
            solve4temp(UG, heffActual * pFac, hsnowActual * pFac, TICES[IT], Ta, qa, swdown, lwdown, S, p)
        end
    end
    TICES_new = ntuple(IT -> cats[IT].T, Val(N))
    a_Q_cover = zero(FT); a_QSW_cover = zero(FT); a_FW_sublim = zero(FT)
    for IT in 1:N
        a_Q_cover += cats[IT].F_ia * p.pdf[IT]
        a_QSW_cover += cats[IT].penetrating_sw * p.pdf[IT]
        a_FW_sublim += cats[IT].FW_sublim * p.pdf[IT]
    end

    # to metres of ice per step, per cell
    a_Q_cover = a_Q_cover * convertQ2HI * AREApreTH
    a_QSW_cover = a_QSW_cover * convertQ2HI * AREApreTH
    a_Q_open = a_Q_open * convertQ2HI * (1 - AREApreTH)
    a_QSW_open = a_QSW_open * convertQ2HI * (1 - AREApreTH)
    r_Q_cover = a_Q_cover
    r_Q_open = a_Q_open
    a_FW_sublim = Δt / p.ρ_ice * a_FW_sublim * AREApreTH
    r_FW_sublim = a_FW_sublim

    # the ocean's heat for the ice (McPhee piston above freezing, all of it, frazilFrac, below)
    tempFrz = p.Tf0 + p.dTf_dS * S
    t1 = θ >= tempFrz ? p.mcPhee_piston : p.frazil_frac * p.Δz_surface / Δt
    MixedLayerTurbulenceFactor = AREApreTH > 0 ? 1 - p.mcPhee_taper * AREApreTH : one(FT)
    t2 = -(p.c_ocean * p.ρ₀ / QI) * (θ - tempFrz) * Δt * mask
    a_Q_ocn = t1 * t2 * MixedLayerTurbulenceFactor
    r_Q_ocn = a_Q_ocn

    # sublimation: snow first, then ice; the rest is taken from the cover's heat
    t2 = max(min(r_FW_sublim, HSNOW * SNOW2ICE), zero(FT))
    dS_sublim = -t2 * ICE2SNOW
    HSNOW -= t2 * ICE2SNOW
    r_FW_sublim -= t2
    t2 = max(min(r_FW_sublim, HEFF), zero(FT))
    dH_sublim = -t2
    HEFF -= t2
    r_FW_sublim -= t2
    a_Q_cover -= r_FW_sublim
    r_Q_cover -= r_FW_sublim

    # ocean melts / grows the ice (growMeltByConv FALSE)
    dH_ocn = max(r_Q_ocn, -HEFF)
    r_Q_ocn -= dH_ocn
    HEFF += dH_ocn

    # air melts snow
    t1 = max(r_Q_cover, -HSNOW * SNOW2ICE)
    t2 = min(t1, zero(FT))
    dS_atm = t2 * ICE2SNOW
    HSNOW += t2 * ICE2SNOW
    r_Q_cover -= t2

    # air (and the ocean's remainder under the cover) grows / melts ice
    t2 = max(-HEFF, r_Q_cover + AREApreTH * r_Q_ocn)
    dH_atm_cover = t2
    dH_atm = t2
    r_Q_cover -= t2
    HEFF += t2

    # precipitation over the ice: snow if the cover loses heat, else rain (no snowPrecipFile)
    if a_Q_cover >= 0
        dHFRW_rain = zero(FT)
        dS_rain = convertPRECIP2HI * ICE2SNOW * precip * AREApreTH
    else
        dHFRW_rain = -convertPRECIP2HI * precip * AREApreTH
        dS_rain = zero(FT)
    end
    HSNOW += dS_rain

    # ocean melts snow
    t1 = max(r_Q_ocn * ICE2SNOW, -HSNOW)
    t2 = min(t1, zero(FT))
    dS_ocn = t2
    r_Q_ocn -= dS_ocn * SNOW2ICE
    HSNOW += dS_ocn

    # open-water growth (no open-water melt: facOpenMelt 0)
    t4 = HEFF
    t1 = r_Q_open + r_Q_ocn * (1 - AREApreTH)
    t2 = p.sw_frac * a_QSW_open
    t3 = p.open_grow * max(t1 - t2, -t4 * p.open_melt) * mask
    dH_atm_open = t3
    dH_atm += t3
    r_Q_open -= t3
    HEFF += t3

    # flooding: snow pushed below the waterline becomes ice
    t0 = (HSNOW * p.ρ_snow + HEFF * p.ρ_ice) / p.ρ₀
    t1 = max(zero(FT), t0 - HEFF)
    dH_flood = t1
    HEFF += dH_flood
    HSNOW -= dH_flood * ICE2SNOW

    # area: gain from open-water growth (HO), loss from melt (areaLossFormula 1)
    recip_HO = 1 / p.HO
    recip_HH = recip_heffActual
    t4 = max(zero(FT), dH_atm_open)
    t3 = min(zero(FT), dH_atm_cover) + min(zero(FT), dH_atm_open) + min(zero(FT), dH_ocn)
    if HEFF > 0 || HSNOW > 0
        AREA = max(zero(FT), min(p.area_max, AREA + recip_HO * t4 + FT(0.5) * recip_HH * t3 * areaPDFfac))
    else
        AREA = zero(FT)
    end
    dA_atm = recip_HO * max(zero(FT), dH_atm_open) + FT(0.5) * recip_HH * min(zero(FT), dH_atm_open) * areaPDFfac
    dA_ice = FT(0.5) * recip_HH * min(zero(FT), dH_atm_cover) * areaPDFfac
    dA_ocn = FT(0.5) * recip_HH * min(zero(FT), dH_ocn) * areaPDFfac

    # salt, heat and fresh water to the ocean
    t1 = dH_neg + dH_ocn + dH_atm + dH_flood + dH_sublim
    t3 = max(zero(FT), min(p.salt0, S))
    saltFlux = t1 * t3 * mask * recip_Δt * p.ρ_ice

    snowPrecip = zero(FT)
    Qnet = r_Q_cover + r_Q_open + a_QSW_cover -
           (dH_ocn + dS_ocn * SNOW2ICE + dH_neg + dS_neg * SNOW2ICE -
            convertPRECIP2HI * snowPrecip * (1 - AREApreTH)) * mask
    Qsw = a_QSW_cover + a_QSW_open
    Qnet *= convertHI2Q
    Qsw *= convertHI2Q
    # (heatConsFix applies only with a non-linear free surface)

    SIatmQnt = mask * convertHI2Q * (a_QSW_cover + a_Q_cover + a_Q_open)
    t1 = dS_atm * SNOW2ICE + dHFRW_rain + dS_ocn * SNOW2ICE + dH_ocn + dH_atm + dH_neg + dS_neg * SNOW2ICE +
         r_FW_sublim
    EmPmR = mask * ((evap - precip) * (1 - AREApreTH) - runoff + t1 * convertHI2PRECIP) * p.ρ_fresh
    SIatmFW = mask * (evap * (1 - AREApreTH) - precip - runoff) * p.ρ_fresh + a_FW_sublim * p.ρ_ice * recip_Δt

    return (; HEFF, AREA, HSNOW, TICES = TICES_new, Qnet, Qsw, EmPmR, saltFlux,
            SIatmQnt, SIatmFW = -SIatmFW,                    # the diagnostic is filled × -1 (+ into the ocean)
            SIdHbOCN = dH_ocn * recip_Δt, SIdHbATC = dH_atm_cover * recip_Δt, SIdHbATO = dH_atm_open * recip_Δt,
            SIdHbFLO = dH_flood * recip_Δt, SIdSbATC = dS_atm * recip_Δt, SIdSbOCN = dS_ocn * recip_Δt,
            SIdAbATO = dA_atm * recip_Δt, SIdAbATC = dA_ice * recip_Δt, SIdAbOCN = dA_ocn * recip_Δt,
            SIaQbOCN = a_Q_ocn * recip_Δt, SIaQbATC = a_Q_cover * recip_Δt, SIaQbATO = a_Q_open * recip_Δt,
            SIsnPrcp = mask * dS_rain * p.ρ_snow * recip_Δt)
end

"""
    thermodynamic_step(HEFF, AREA, HSNOW, TICES, θ, S, ui, vi, atmosphere, open_water, mask, p)

One sea-ice thermodynamic step for one cell, MITgcm's order: `reg_ridge` then `growth`. `atmosphere` has fields
`Ta, qa, u, v, swdown, lwdown, precip, runoff`; `open_water` is `exf_open_water`'s result (or NumericalEarth's
open-water fluxes in MITgcm's signs). The result has `growth`'s fields and `dH_cap` (m, ≤ 0), the ice the HEFF cap
removed: in `reg_ridge` (`p.cap_heat`, checkpoint64's booking) or, with `p.cap_heat = false`, after `growth`, the cut
going to the ocean as fresh water and salt, as `growth` books melt, but with no latent heat; with `p.cap_fresh =
false` as well, deleted (HEFF only: EmPmR and saltFlux untouched).
"""
@inline function thermodynamic_step(HEFF, AREA, HSNOW, TICES, θ, S, ui, vi, atm, ow, mask, p::SeaIceParameters)
    r = reg_ridge(HEFF, AREA, HSNOW, TICES, p)
    g = growth(r.HEFF, r.AREA, r.HSNOW, r.TICES, r.dH_neg, r.dS_neg, θ, S, ui, vi,
               atm.Ta, atm.qa, atm.u, atm.v, atm.swdown, atm.lwdown, atm.precip,
               ow.Qnet, ow.Qsw, ow.evap, atm.runoff, mask, p)
    FT = typeof(g.HEFF)
    p.cap_heat && return merge(g, (; dH_cap = r.dH_cap))
    cut = max(g.HEFF - p.heff_max, zero(FT))                  # 0 with no cap (heff_max = Inf)
    p.cap_fresh || return merge(g, (; HEFF = g.HEFF - cut, dH_cap = -cut))   # deleted: B-SOSE i156's budget
    w = mask * cut * p.ρ_ice / p.Δt                           # kg/m²/s of ice to the ocean
    return merge(g, (; HEFF = g.HEFF - cut,
                       EmPmR = g.EmPmR - w,                      # as growth's t1 * convertHI2PRECIP * rhoConstFresh
                       saltFlux = g.saltFlux - w * max(zero(FT), min(p.salt0, S)),
                       dH_cap = -cut))
end

# ── whole fields (stage 4c): one kernel over the cells, on the arrays' device ─────────────────────────────────────
# a field or a constant
@inline _at(x::Number, i, j) = x
@inline _at(x::AbstractArray, i, j) = @inbounds x[i, j]

@kernel function _ice_thermodynamics!(HEFF, AREA, HSNOW, TICES, Qnet, Qsw, EmPmR, saltFlux, θ, S, uIce, vIce,
                                      Ta, qa, uwind, vwind, urel, vrel, swdown, lwdown, precip, runoff, mask, p, exf,
                                      cut)
    i, j = @index(Global, NTuple)
    Nx, Ny = size(HEFF)
    @inbounds if mask[i, j] > 0
        ui = 0.5 * (uIce[i, j] + uIce[mod1(i + 1, Nx), j])
        vi = 0.5 * (vIce[i, j] + vIce[i, mod1(j + 1, Ny)])
        θij = θ[i, j]
        Taij, qaij, uw, vw = _at(Ta, i, j), _at(qa, i, j), _at(uwind, i, j), _at(vwind, i, j)
        sw, lw = _at(swdown, i, j), _at(lwdown, i, j)
        # open water: EXF's wind relative to the ocean (exf_wind.F); over the ice (atm.u, atm.v): the wind itself,
        # from which thermodynamic_step takes the ice velocity (seaice_growth.F, useRelativeWind)
        ow = exf_open_water(θij, Taij, qaij, _at(urel, i, j), _at(vrel, i, j), sw, lw, exf)
        atm = (Ta = Taij, qa = qaij, u = uw, v = vw, swdown = sw, lwdown = lw, precip = _at(precip, i, j),
               runoff = _at(runoff, i, j))
        r = thermodynamic_step(HEFF[i, j], AREA[i, j], HSNOW[i, j], TICES[i, j], θij, _at(S, i, j), ui, vi, atm, ow,
                               mask[i, j], p)
        HEFF[i, j] = r.HEFF; AREA[i, j] = r.AREA; HSNOW[i, j] = r.HSNOW; TICES[i, j] = r.TICES
        Qnet[i, j] = r.Qnet; Qsw[i, j] = r.Qsw; EmPmR[i, j] = r.EmPmR; saltFlux[i, j] = r.saltFlux
        cut === nothing || (cut[i, j] -= r.dH_cap)
    end
end

"""
    ice_thermodynamics!(HEFF, AREA, HSNOW, TICES, Qnet, Qsw, EmPmR, saltFlux, θ, S, uIce, vIce,
                        Ta, qa, uwind, vwind, swdown, lwdown, precip, runoff, mask, p, exf; urel = uwind, vrel = vwind,
                        cut = nothing)

`thermodynamic_step` on every ocean cell (`mask > 0`; land cells are left alone), with EXF's open-water fluxes
from `θ` (`exf_open_water`, with the wind relative to the ocean `urel`, `vrel`; over the ice the wind `uwind`,
`vwind` relative to the ice, as seaice_growth.F: never the ocean-relative wind there), the ice velocity on the faces (`uIce`, `vIce`) averaged to the
centre for the ice-ocean heat flux. Updates the ice in place and writes the fluxes into the ocean (`Qnet`, `Qsw`,
`EmPmR`, `saltFlux`, MITgcm's signs). The forcing (`S`, `Ta`, ... `runoff`) may be fields or constants. `TICES`
holds an NTuple of the category surface temperatures per cell. `cut`, if given, accumulates the ice the HEFF cap
removes (m; the caller zeroes it).
"""
function ice_thermodynamics!(HEFF, AREA, HSNOW, TICES, Qnet, Qsw, EmPmR, saltFlux, θ, S, uIce, vIce,
                             Ta, qa, uwind, vwind, swdown, lwdown, precip, runoff, mask, p::SeaIceParameters,
                             exf::ExfParameters; urel = uwind, vrel = vwind, cut = nothing)
    launch!(_ice_thermodynamics!, HEFF, size(HEFF), HEFF, AREA, HSNOW, TICES, Qnet, Qsw, EmPmR, saltFlux, θ, S,
            uIce, vIce, Ta, qa, uwind, vwind, urel, vrel, swdown, lwdown, precip, runoff, mask, p, exf, cut)
    return HEFF, AREA, HSNOW
end

@kernel function _ice_reg_ridge!(HEFF, AREA, HSNOW, TICES, p)
    i, j = @index(Global, NTuple)
    @inbounds begin
        r = reg_ridge(HEFF[i, j], AREA[i, j], HSNOW[i, j], TICES[i, j], p)
        HEFF[i, j] = r.HEFF; AREA[i, j] = r.AREA; HSNOW[i, j] = r.HSNOW; TICES[i, j] = r.TICES
    end
end

"""
    ice_reg_ridge!(HEFF, AREA, HSNOW, TICES, p)

`reg_ridge` on every cell (the dynamics-only step: seaice_model.F's reg_ridge without growth).
"""
function ice_reg_ridge!(HEFF, AREA, HSNOW, TICES, p::SeaIceParameters)
    launch!(_ice_reg_ridge!, HEFF, size(HEFF), HEFF, AREA, HSNOW, TICES, p)
    return HEFF, AREA, HSNOW
end
