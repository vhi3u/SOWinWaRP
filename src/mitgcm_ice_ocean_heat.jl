# mitgcm_ice_ocean_heat.jl -- B-SOSE's ocean-to-ice heat flux in NumericalEarth 6e6d5389's ThreeEquationHeatFlux.
#
#     include(joinpath(@__DIR__, "..", "src", "mitgcm_ice_ocean_heat.jl"))      # before OceanSeaIceModel
#     coupled_model = OceanSeaIceModel(ocean, sea_ice; ..., sea_ice_ocean_heat_flux = mitgcm_ice_ocean_heat_flux(sea_ice))
#     check_mitgcm_ice_ocean_heat(coupled_model)                                   # after it
#
# WHAT IT CHANGES (vault: Sea Ice Model Comparison.md, §3.4). NumericalEarth gives the ice base
#     Q = ρ₀ c αₕ u★ (T - T★) ℵ,      αₕ u★ = 0.0095 × 0.002 = 1.9e-5 m/s, times the concentration;
# B-SOSE (MITgcm seaice_growth.F, McPhee 1992) gives
#     Q = ρ₀ c γ_M (T - T_f),         γ_M = SEAICE_mcPheePiston = 3.86e-5 m/s (2022 namelist), the WHOLE cell, no ℵ
#     (SEAICE_mcPheeTaper = 0); the melt is limited only by the ice there.
# Here: αₕ = 3.86e-5 / 0.002 = 0.0193 (salt coefficient αₕ/35, NumericalEarth's ratio), and the ℵ factor replaced by
# "is there ice" (ℵ > 0 and h > 0). The limit by the ice available: Q at most the heat that melts the cell's ice in
# MELT_LIMIT_TIME (1 h, longer than the 30 min step), so no step asks the ice for more heat than it has (that heat
# would leave the ocean and melt nothing). Twice the transfer at ℵ = 1, four times at ℵ = 0.5, for the same driving.
# The interface temperature, salinity and melt rate q come from the stock three-equation solve, unchanged.

using NumericalEarth.EarthSystemModels.InterfaceComputations: InterfaceComputations, ThreeEquationHeatFlux

const MITGCM_PISTON   = 3.86e-5     # m/s, B-SOSE SEAICE_mcPheePiston
const ICE_FRICTION_U★ = 0.002       # m/s, NumericalEarth's constant u★ (kept; αₕ carries the change)
const MELT_LIMIT_TIME = 3600.0      # s
const MELT_LIMIT_ρᵢ   = 900.0       # kg/m³, ClimaSeaIce's ice density

mitgcm_ice_ocean_heat_flux(sea_ice) =
    InterfaceComputations.ThreeEquationHeatFlux(sea_ice; heat_transfer_coefficient = MITGCM_PISTON / ICE_FRICTION_U★,
                                                friction_velocity = ICE_FRICTION_U★)

@eval InterfaceComputations begin
@inline function compute_interface_heat_flux(flux::ThreeEquationHeatFlux,
                                             ocean_state, ice_state,
                                             liquidus, ocean_properties, ℰ, u★)
    Tᵒᶜ = ocean_state.T
    Sᵒᶜ = ocean_state.S
    ℵˢⁱ = ice_state.ℵ
    hˢⁱ = ice_state.h

    ρᵒᶜ = ocean_properties.reference_density
    cᵒᶜ = ocean_properties.heat_capacity
    αₕ = flux.heat_transfer_coefficient
    αₛ = flux.salt_transfer_coefficient

    T★, S★, q = solve_interface_conditions(flux, Tᵒᶜ, Sᵒᶜ, ice_state, αₕ, αₛ, u★, ℰ, ρᵒᶜ, cᵒᶜ, liquidus)

    # MITgcm: the whole cell wherever there is ice, at most what melts the cell's ice in $MELT_LIMIT_TIME s
    iced = (ℵˢⁱ > zero(ℵˢⁱ)) & (hˢⁱ > zero(hˢⁱ))
    Q    = ρᵒᶜ * cᵒᶜ * αₕ * u★ * (Tᵒᶜ - T★)
    Qmax = ℰ * $MELT_LIMIT_ρᵢ * hˢⁱ * ℵˢⁱ / $MELT_LIMIT_TIME
    Qᵢₒ  = ifelse(iced, min(Q, Qmax), zero(Q))

    return Qᵢₒ, T★, S★, q
end
end

"Stop before the first step if the coupler is not using this flux."
function check_mitgcm_ice_ocean_heat(cm)
    f = cm.interfaces.sea_ice_ocean_interface.flux_formulation
    f isa ThreeEquationHeatFlux || error("the ice-ocean heat flux is a $(typeof(f)), not ThreeEquationHeatFlux")
    f.friction_velocity isa Number || error("u★ is not a constant: αₕ u★ would not be B-SOSE's piston velocity")
    isapprox(f.heat_transfer_coefficient * f.friction_velocity, MITGCM_PISTON; rtol = 1e-6) ||
        error("αₕ u★ = $(f.heat_transfer_coefficient * f.friction_velocity), not $MITGCM_PISTON")
    m = which(InterfaceComputations.compute_interface_heat_flux, (typeof(f), Any, Any, Any, Any, Any, Any))
    occursin("mitgcm_ice_ocean_heat", string(m.file)) ||
        error("compute_interface_heat_flux is still $(m.file):$(m.line), not this file's")
    @info @sprintf("ice-ocean heat: B-SOSE's McPhee flux, αₕ u★ = %.2e m/s over the whole cell where there is ice (was 1.9e-5 × ℵ), at most the cell's ice in %.0f min",
                   f.heat_transfer_coefficient * f.friction_velocity, MELT_LIMIT_TIME / 60)
    return nothing
end
