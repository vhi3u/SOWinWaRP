# mitgcm_open_water_growth.jl -- MITgcm's ice growth over open water, for NumericalEarth 6e6d5389.
#
#     include(joinpath(@__DIR__, "..", "src", "mitgcm_ice_ocean_heat.jl"))      # first: MITGCM_PISTON
#     coupled_model = OceanSeaIceModel(...)
#     include(joinpath(@__DIR__, "..", "src", "mitgcm_open_water_growth.jl"))   # after the coupled model
#     simulation.callbacks[:open_growth_log] = Callback(log_open_water_growth, TimeInterval(1days))
#
# WHAT IT CHANGES. NumericalEarth puts all of the air's cooling of open water into the ocean: ice can form only once
# the water is below freezing (frazil). MITgcm (seaice_growth.F, checked on master 2026-12-18) does not:
#   ~1035  a_QbyOCN   = piston (T - Tf), the heat the ocean can give (whole cell; mcPheeTaper 0);
#   ~1332  the ocean first melts ice with it: d_HEFFbyOCNonICE = max(r_QbyOCN, -HEFF), r_QbyOCN -= that;
#   ~1597  open-water growth = r_QbyATM_open + r_QbyOCN (1 - A), i.e. the air's open-water cooling less what ocean
#          heat is left; positive -> ice AT ONCE (doOpenWaterGrowth TRUE), however warm the water;
#   ~1671  r_QbyATM_open -= that growth;  ~2209 QNET = r_QbyATM_open + ... - d_HEFFbyOCNonICE.
# So while the air cools the leads faster than the ocean's heat can offset, the ocean loses only the piston heat;
# the rest of the cooling becomes ice. In autumn B-SOSE forms ice over water 0.5-1 °C above freezing and keeps that
# heat under the ice (tools/under_ice_heat.jl, cpl_mitlead, 70-65S: top cell 0.2-0.4 °C above freezing all winter
# against our 0.02-0.05; 0-290 m 110 -> 270 MJ/m² short, ~400 km³ of the ~550 km³ overgrowth).
#
# HERE, each cell, after NumericalEarth's whole update_state! (so the radiation is in):
#   Q_open = (𝒬ᵀ + 𝒬ᵛ + ℐꜛˡʷ)(1 - ℵ) + ℐₐˡʷ + ℐₜˢʷ      the open water's heat loss as NumericalEarth computed it
#                                                       (the stock sum, + up; the absorbed LW and SW are stored
#                                                       already × (1 - ℵ)); ALL its shortwave counts as heat the
#                                                       water keeps (MITgcm leaves out only what passes the top
#                                                       layer: a small difference, and none in winter)
#   P      = ρ₀ c γ max(T - Tf(S), 0)                   the piston heat, top cell, γ = MITGCM_PISTON, whole cell
#   R      = max(P - max(𝒬ⁱⁿ, 0), 0)                    what is left after melting ice (𝒬ⁱⁿ: our ocean-to-ice flux,
#                                                       mitgcm_ice_ocean_heat.jl, already P where there is ice)
#   E      = max(Q_open - R, 0)                          open-water growth, W/m² per cell
# and E is moved: the ocean loses E less (Jᵀ -= E/(ρ₀c)), the ice's bottom flux takes E more out (grows), and the
# coupler's frazil field gets -E, so the lead-closing rule (clima_sea_ice_lead_closing.jl, :open_water) counts it
# as open-water growth and the diagnostics file it as frazil. Energy: the air still loses Q_open; the ocean
# Q_open - E; the ice grows E/(ρᵢℒ). Salt: NumericalEarth takes the ice-ocean salt and fresh water from the ice's
# own mass change (mass_fluxes.thermodynamics), so the new ice rejects its brine without anything here.
# Below freezing P = 0: the water's supercooling is still NumericalEarth's frazil, unchanged.
#
# HOW. A method of update_state! on THIS coupled model's concrete type: the stock method (invoke), then the kernel.
# update_state! rebuilds every flux from scratch, so the move is applied once per update. Checks at include: the
# fields exist and are the ones the ice and ocean read. OPEN_GROWTH_CALLS proves it runs (daily log).

using NumericalEarth.EarthSystemModels: EarthSystemModel, ocean_temperature, ocean_salinity
using NumericalEarth.EarthSystemModels.InterfaceComputations: computed_fluxes
using NumericalEarth.SeaIces.ClimaSeaIce.SeaIceThermodynamics: melting_temperature
using Oceananigans.Grids: inactive_node

@isdefined(MITGCM_PISTON) || error("include src/mitgcm_ice_ocean_heat.jl before src/mitgcm_open_water_growth.jl")

@kernel function _mitgcm_open_water_growth!(Jᵀ, Qb, Qᶠʳᶻ, Ediag, grid, ℵ, 𝒬ᵀ, 𝒬ᵛ, ℐꜛ, ℐₐ, ℐₜ, 𝒬ⁱⁿ, T, S,
                                            liquidus, ρc, γ)
    i, j = @index(Global, NTuple)
    k = size(grid, 3)
    @inbounds begin
        a  = ℵ[i, j, 1]
        Q  = (𝒬ᵀ[i, j, 1] + 𝒬ᵛ[i, j, 1] + ℐꜛ[i, j, 1]) * (1 - a) + ℐₐ[i, j, 1] + ℐₜ[i, j, 1]
        Tf = melting_temperature(liquidus, S[i, j, k])
        P  = ρc * γ * max(T[i, j, k] - Tf, zero(ρc))
        R  = max(P - max(𝒬ⁱⁿ[i, j, 1], zero(ρc)), zero(ρc))
    end
    E = max(Q - R, zero(ρc))
    E = ifelse(inactive_node(i, j, k, grid, Center(), Center(), Center()), zero(E), E)
    @inbounds begin
        Jᵀ[i, j, 1]    -= E / ρc
        Qb[i, j, 1]    -= E
        Qᶠʳᶻ[i, j, 1]  -= E
        Ediag[i, j, 1]  = E
    end
end

const OPEN_GROWTH_CALLS = Ref(0)
const OpenGrowthCoupledModel = typeof(coupled_model)
const OPEN_GROWTH_E = Field{Center, Center, Nothing}(coupled_model.sea_ice.model.grid)   # E, W/m², for the log

let cm = coupled_model
    ice = cm.sea_ice.model
    rad = cm.radiation
    (rad !== nothing && rad.interface_fluxes !== nothing && haskey(rad.interface_fluxes, :ocean)) ||
        error("open-water growth: no ocean radiative interface fluxes to read")
    cm.interfaces.net_fluxes.sea_ice.bottom.heat === ice.external_heat_fluxes.bottom ||
        error("open-water growth: the coupler's sea-ice bottom flux is not the field the ice model reads")
    for (name, f) in (("frazil", cm.interfaces.sea_ice_ocean_interface.fluxes.frazil_heat),
                      ("ocean Jᵀ", cm.interfaces.net_fluxes.ocean.T),
                      ("sensible", computed_fluxes(cm.interfaces.atmosphere_ocean_interface).sensible_heat),
                      ("upwelling LW", rad.interface_fluxes.ocean.upwelling_longwave))
        size(f) == size(ice.ice_thickness) || error("open-water growth: the $name field $(size(f)) is not the ice grid's $(size(ice.ice_thickness))")
    end
    hasmethod(Oceananigans.TimeSteppers.update_state!, Tuple{EarthSystemModel, Any}) ||
        error("open-water growth: NumericalEarth's update_state!(::EarthSystemModel, callbacks) is gone")
end

function apply_open_water_growth!(cm)
    ice  = cm.sea_ice.model
    grid = ice.grid
    FT   = eltype(grid)
    op   = cm.interfaces.ocean_properties
    ao   = computed_fluxes(cm.interfaces.atmosphere_ocean_interface)
    rf   = cm.radiation.interface_fluxes.ocean
    launch!(architecture(grid), grid, :xy, _mitgcm_open_water_growth!,
            cm.interfaces.net_fluxes.ocean.T,
            cm.interfaces.net_fluxes.sea_ice.bottom.heat,
            cm.interfaces.sea_ice_ocean_interface.fluxes.frazil_heat,
            OPEN_GROWTH_E, grid, ice.ice_concentration,
            ao.sensible_heat, ao.latent_heat,
            rf.upwelling_longwave, rf.downwelling_longwave, rf.downwelling_shortwave,
            cm.interfaces.sea_ice_ocean_interface.fluxes.interface_heat,
            ocean_temperature(cm.ocean), ocean_salinity(cm.ocean),
            ice.phase_transitions.liquidus,
            convert(FT, op.reference_density * op.heat_capacity), convert(FT, MITGCM_PISTON))
    OPEN_GROWTH_CALLS[] += 1
    return nothing
end

function Oceananigans.TimeSteppers.update_state!(cm::OpenGrowthCoupledModel, callbacks = [])
    invoke(Oceananigans.TimeSteppers.update_state!, Tuple{EarthSystemModel, Any}, cm, callbacks)   # the stock method
    apply_open_water_growth!(cm)
    return nothing
end

"Daily: the hook ran, and how much open-water cooling it turned into ice."
function log_open_water_growth(sim)
    iteration(sim) == 0 && return nothing   # TimeInterval callbacks also fire at initialization
    OPEN_GROWTH_CALLS[] > 0 || error("open-water growth: the update_state! hook never ran: the ocean takes all open-water cooling")
    E = Array(interior(OPEN_GROWTH_E))[:, :, 1]
    on = E .> 0
    @info @sprintf("open-water growth day %.0f: hook ran %d times | now in %d cells, mean %.0f W/m², max %.0f (≈ %.2f cm/day of ice at the mean)",
                   time(sim) / 86400, OPEN_GROWTH_CALLS[], count(on), any(on) ? sum(E[on]) / count(on) : 0.0,
                   maximum(E; init = 0.0), any(on) ? 100 * 86400 * sum(E[on]) / count(on) / (900.0 * 334e3) : 0.0)
    OPEN_GROWTH_CALLS[] = 0
    return nothing
end

@info @sprintf("sea ice: MITgcm open-water growth: air cooling of open water beyond the piston heat (%.2e m/s × (T - Tf), less the ocean's melt of ice) becomes ice at once",
               MITGCM_PISTON)
