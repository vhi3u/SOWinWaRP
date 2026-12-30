# exf_bulk.jl -- MITgcm checkpoint68u pkg/exf open-water fluxes as B-SOSE builds them (ALLOW_BULK_LARGEYEAGER04,
# EXF_LWDOWN_WITH_EMISSIVITY, no zenith angle, SHORTWAVE_HEATING): exf_wind.F, exf_radiation.F, exf_bulkformulae.F
# and the Qnet sum of exf_getforcing.F, for one cell. With SEAICE_EXTERNAL_FLUXES these are the open-water fluxes the
# sea ice uses (seaice_budget_ocean.F returns them unchanged).
#
# In a coupled run NumericalEarth computes its own open-water fluxes; this is here so the offline channel is checked
# against MITgcm end to end, and so the two bulk formulae can be compared.

"""
    exf_open_water(θ, Ta, qa, u_rel, v_rel, swdown, lwdown, p::ExfParameters)

Open-water fluxes over sea surface temperature `θ` (°C), for air temperature `Ta` (K), specific humidity `qa`
(kg/kg), wind relative to the ocean surface (`u_rel`, `v_rel`, m/s) and downward shortwave and longwave (W/m²).
Returns `(Qnet, Qsw, evap, hs, hl, lwflux, τx, τy)` in MITgcm's signs: Qnet and Qsw upward
positive (W/m², Qnet includes Qsw), evap m/s positive out of the ocean, hs and hl positive downward, τ the wind
stress (N/m²).
"""
@inline function exf_open_water(θ, Ta, qa, u_rel, v_rel, swdown, lwdown, p::ExfParameters)
    FT = typeof(θ)
    # exf_wind.F (useAtmWind, no wspeedfile)
    ws² = u_rel * u_rel + v_rel * v_rel
    wspeed = ws² != 0 ? sqrt(ws²) : zero(FT)
    sh = max(wspeed, p.umin)

    # exf_radiation.F (sstExtrapol 0)
    Ts = θ + p.cen2kel
    Ts² = Ts * Ts
    lwflux = p.ocean_emissivity * p.stefan_boltzmann * (Ts² * Ts²) - lwdown * p.ocean_emissivity
    swflux = -swdown * (1 - p.albedo)

    # exf_bulkformulae.F, Large & Yeager (2004)
    ztln = log(p.ht / p.zref)
    czol = p.hu * p.karman * p.gravity_mks
    hs = zero(FT); hl = zero(FT); evap = zero(FT); τ = zero(FT); rd = zero(FT)
    if Ta != 0
        Tsf = Ts
        ssq = p.saltsat * p.cvapor_fac * exp(-p.cvapor_exp / Tsf) / p.ρ_air
        deltap = Ta + p.gamma_blk * p.ht - Tsf
        delq = qa - ssq
        stable = deltap >= 0 ? one(FT) : zero(FT)          # exf_half + SIGN(exf_half, deltap)
        wsm = sh
        rdn = sqrt(p.bulk_cdn_scale * (p.cdrag_1 / wsm + p.cdrag_2 + p.cdrag_3 * wsm))
        ustar = rdn * wsm
        rhn = (1 - stable) * p.cstanton_1 + stable * p.cstanton_2
        ren = p.cdalton
        tstar = rhn * deltap
        qstar = ren * delq
        for _ in 1:p.niter
            t0 = Ta * (1 + p.humid_fac * qa)
            huol = (tstar / t0 + qstar / (1 / p.humid_fac + qa)) * czol / (ustar * ustar)
            huol = max(huol, p.zolmin)
            htol = huol * p.ht / p.hu
            stable = huol >= 0 ? one(FT) : zero(FT)
            xsq = max(sqrt(abs(1 - 16 * huol)), one(FT))
            x = sqrt(xsq)
            psimh = -p.psim_fac * huol * stable +
                    (1 - stable) * (log((1 + 2 * x + xsq) * (1 + xsq) * FT(0.125)) - 2 * atan(x) + FT(0.5) * FT(π))
            xsq = max(sqrt(abs(1 - 16 * htol)), one(FT))
            psixh = -p.psim_fac * htol * stable + (1 - stable) * (2 * log(FT(0.5) * (1 + xsq)))
            usn = sh / (1 - rdn / p.karman * psimh)
            usm = max(usn, p.umin)
            rdn = sqrt(p.bulk_cdn_scale * (p.cdrag_1 / usm + p.cdrag_2 + p.cdrag_3 * usm))
            rd = rdn / (1 - rdn / p.karman * psimh)
            ustar = rd * sh
            τ = p.ρ_air * rd * wspeed
            rhn = (1 - stable) * p.cstanton_1 + stable * p.cstanton_2
            ren = p.cdalton
            rh = rhn / (1 + rhn * (ztln - psixh) / p.karman)
            re = ren / (1 + ren * (ztln - psixh) / p.karman)
            qstar = re * delq
            tstar = rh * deltap
        end
        hs = p.c_air * τ * tstar
        hl = p.L_evap * τ * qstar
        evap = -τ * qstar / p.ρ_fresh
    end
    τx = τ * rd * u_rel
    τy = τ * rd * v_rel

    # exf_getforcing.F: hflux = -hs - hl + lwflux, then (SHORTWAVE_HEATING) + swflux; Qnet = hflux, Qsw = swflux.
    # temp_EvPrRn is unset, so precipitation carries no heat.
    Qnet = -hs - hl + lwflux + swflux
    return (; Qnet, Qsw = swflux, evap, hs, hl, lwflux, τx, τy)
end
