# ice_shortwave_transmission.jl -- MITgcm's shortwave through bare sea ice, for NumericalEarth 6e6d5389.
#
#     include(joinpath(@__DIR__, "..", "src", "ice_shortwave_transmission.jl"))   # after coupled_model exists
#
# WHAT IT CHANGES (vault: Sea Ice Model Comparison.md, §3.6). NumericalEarth gives the ocean only the open water's
# shortwave, (1 - ℵ) (1 - α) ℐ; the ice absorbs its own share, ℵ (1 - αᵢ) ℐ, all at its top. MITgcm (SEAICE_shortwave
# = 0.30) passes a fraction 0.30 exp(-1.5 h) of the ice's absorbed shortwave through BARE ice to the ocean; none passes
# through snow. Here, after NumericalEarth's own two radiative kernels each step, that fraction is moved from the ice
# top heat flux to the ocean's penetrating shortwave (TwoColorRadiation's surface_flux, which CATKE and the two-colour
# absorption profile both read), so the energy is the same, only where it goes changes. Bare: snow under 1 mm.
#
# A method of apply_air_sea_ice_radiative_fluxes! on THIS coupled model's concrete type, so nothing else dispatches
# to it; its first line is exactly what the stock method does. SW_CALLS proves it runs (daily log).

using NumericalEarth.EarthSystemModels: EarthSystemModels

const ICE_SW_FRACTION   = 0.30     # SEAICE_shortwave
const ICE_SW_EXTINCTION = 1.5      # 1/m
const ICE_SW_BARE_SNOW  = 1e-3     # m: snow thinner than this counts as bare ice

@kernel function _transmit_shortwave_through_ice!(top_heat, J₀, ℐᵢ, h, hs, ℵ, ρc)
    i, j = @index(Global, NTuple)
    @inbounds begin
        hᵢ = h[i, j, 1]
        ℵᵢ = ℵ[i, j, 1]
        sᵢ = hs[i, j, 1]
        Iᵢ = ℐᵢ[i, j, 1]          # the ice's absorbed shortwave (1 - αᵢ) ℐ, W/m², negative (downward)
    end
    bare = (hᵢ > zero(hᵢ)) & (ℵᵢ > zero(ℵᵢ)) & (sᵢ < ICE_SW_BARE_SNOW)
    F = ifelse(bare, ICE_SW_FRACTION * exp(-ICE_SW_EXTINCTION * hᵢ) * Iᵢ * ℵᵢ, zero(Iᵢ))   # per cell area, ≤ 0
    @inbounds begin
        top_heat[i, j, 1] -= F            # the ice top absorbs that much less
        J₀[i, j, 1]       -= F / ρc       # the ocean's penetrating shortwave (a temperature flux, positive down) more
    end
end

const SW_CALLS = Ref(0)
const SWCoupledModel = typeof(coupled_model)

let cm = coupled_model
    rad = cm.radiation
    (rad !== nothing && rad.interface_fluxes !== nothing && haskey(rad.interface_fluxes, :sea_ice)) ||
        error("no sea-ice radiative interface fluxes: the transmitted shortwave has nothing to read")
    NumericalEarth.Oceans.get_radiative_forcing(cm.ocean) isa NumericalEarth.Oceans.TwoColorRadiation ||
        error("the ocean's penetrating shortwave is not TwoColorRadiation: nowhere to put the transmitted part")
    cm.sea_ice.model.snow_thickness === nothing && error("the sea ice has no snow: recheck the bare-ice test")
    hasmethod(NumericalEarth.Radiations._apply_air_sea_ice_radiative_fluxes_dispatch!, Tuple{typeof(cm), typeof(cm.sea_ice)}) ||
        error("NumericalEarth.Radiations._apply_air_sea_ice_radiative_fluxes_dispatch! is gone: recheck against the installed NumericalEarth")
end

function EarthSystemModels.apply_air_sea_ice_radiative_fluxes!(cm::SWCoupledModel)
    NumericalEarth.Radiations._apply_air_sea_ice_radiative_fluxes_dispatch!(cm, cm.sea_ice)   # the stock method
    ice  = cm.sea_ice.model
    grid = ice.grid
    op   = cm.interfaces.ocean_properties
    launch!(architecture(grid), grid, :xy, _transmit_shortwave_through_ice!,
            cm.interfaces.net_fluxes.sea_ice.top.heat,
            NumericalEarth.Oceans.get_radiative_forcing(cm.ocean).surface_flux,
            cm.radiation.interface_fluxes.sea_ice.downwelling_shortwave,
            ice.ice_thickness, ice.snow_thickness, ice.ice_concentration,
            op.reference_density * op.heat_capacity)
    SW_CALLS[] += 1
    return nothing
end

@info @sprintf("sea ice: %.2f exp(-%.1f h) of the absorbed shortwave passes through bare ice (snow < %g m) to the ocean (MITgcm SEAICE_shortwave)",
               ICE_SW_FRACTION, ICE_SW_EXTINCTION, ICE_SW_BARE_SNOW)
