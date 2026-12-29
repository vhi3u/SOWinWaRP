# ice_ocean_turning.jl -- the ice-ocean drag turned by B-SOSE's 17° (i156 SEAICE_waterTurnAngle), on the ice and on the
# ocean, in MITgcm's form (seaice_lsr.F): the stock drag D (u_w - u_i) times cos θ, plus the cross term
# sign(f) sin θ D ẑ × (u_w - u_i). The cos part stays implicit, the cross term is explicit. It took the ice export
# across 65S from 1719 to 1091 km³.
#
#     dynamics = turned_ice_dynamics(child.grid, ocean)            # give to nested_sea_ice_simulation(; dynamics)
#     coupled_model = OceanSeaIceModel(...)
#     turn_ocean_stress!(coupled_model)                              # the ocean feels the same turned stress
#
# Southern Hemisphere only (sign(f) = -1 everywhere). TURN_CALLS counts the ocean-side launches.
# Needs NumericalEarth, Oceananigans loaded.

using Oceananigans.Utils.KernelAbstractions: @kernel, @index
using Oceananigans.Operators: ℑxyᶠᶜᵃ, ℑxyᶜᶠᵃ
using Oceananigans.Utils: launch!
using NumericalEarth.SeaIces.ClimaSeaIce.SeaIceDynamics: SemiImplicitStress, StressBalanceFreeDrift, SeaIceMomentumEquation
using NumericalEarth.EarthSystemModels.InterfaceComputations: InterfaceComputations, interface_kernel_parameters
import NumericalEarth.SeaIces.ClimaSeaIce.SeaIceDynamics: implicit_τx_coefficient, implicit_τy_coefficient,
                                                          explicit_τx, explicit_τy, materialize_stress,
                                                          update_external_stress!, free_drift_u, free_drift_v
const SeaIceDynamicsModule = NumericalEarth.SeaIces.ClimaSeaIce.SeaIceDynamics

struct TurnedIceOceanStress{S, FT}
    inner :: S        # the stock drag
    cosθ  :: FT
    ssinθ :: FT       # sign(f) sin θ
end

materialize_stress(τ::TurnedIceOceanStress, grid) = TurnedIceOceanStress(materialize_stress(τ.inner, grid), τ.cosθ, τ.ssinθ)
update_external_stress!(τ::TurnedIceOceanStress, grid) = update_external_stress!(τ.inner, grid)
SeaIceDynamicsModule.Adapt.adapt_structure(to, τ::TurnedIceOceanStress) =
    TurnedIceOceanStress(SeaIceDynamicsModule.Adapt.adapt(to, τ.inner), τ.cosθ, τ.ssinθ)

# The cross terms on the ice: -sign(f) sin θ D Δv at u points, +sign(f) sin θ D Δu at v points
@inline function turned_τx(i, j, k, grid, τ, clock, fields)
    D  = implicit_τx_coefficient(i, j, k, grid, τ.inner, clock, fields)
    Δv = ℑxyᶠᶜᵃ(i, j, k, grid, τ.inner.vₑ) - ℑxyᶠᶜᵃ(i, j, k, grid, fields.v)
    return - τ.ssinθ * D * Δv
end
@inline function turned_τy(i, j, k, grid, τ, clock, fields)
    D  = implicit_τy_coefficient(i, j, k, grid, τ.inner, clock, fields)
    Δu = ℑxyᶜᶠᵃ(i, j, k, grid, τ.inner.uₑ) - ℑxyᶜᶠᵃ(i, j, k, grid, fields.u)
    return τ.ssinθ * D * Δu
end

@inline implicit_τx_coefficient(i, j, k, grid, τ::TurnedIceOceanStress, clock, fields) =
    τ.cosθ * implicit_τx_coefficient(i, j, k, grid, τ.inner, clock, fields)
@inline implicit_τy_coefficient(i, j, k, grid, τ::TurnedIceOceanStress, clock, fields) =
    τ.cosθ * implicit_τy_coefficient(i, j, k, grid, τ.inner, clock, fields)
@inline explicit_τx(i, j, k, grid, τ::TurnedIceOceanStress, clock, fields) =
    τ.cosθ * explicit_τx(i, j, k, grid, τ.inner, clock, fields) + turned_τx(i, j, k, grid, τ, clock, fields)
@inline explicit_τy(i, j, k, grid, τ::TurnedIceOceanStress, clock, fields) =
    τ.cosθ * explicit_τy(i, j, k, grid, τ.inner, clock, fields) + turned_τy(i, j, k, grid, τ, clock, fields)

# Free drift (marginal ice) keeps the untwisted closed form
const TurnedFreeDrift = StressBalanceFreeDrift{<:Any, <:TurnedIceOceanStress}
@inline free_drift_u(i, j, k, grid, f::TurnedFreeDrift, clock, fields) =
    free_drift_u(i, j, k, grid, StressBalanceFreeDrift(f.top_momentum_stress, f.bottom_momentum_stress.inner), clock, fields)
@inline free_drift_v(i, j, k, grid, f::TurnedFreeDrift, clock, fields) =
    free_drift_v(i, j, k, grid, StressBalanceFreeDrift(f.top_momentum_stress, f.bottom_momentum_stress.inner), clock, fields)

"NumericalEarth's stock sea-ice dynamics (no grounding) with its ice-ocean stress turned by `angle` degrees."
function turned_ice_dynamics(grid, ocean; angle = 17.0, rheology = nothing)
    # rheology = nothing keeps NumericalEarth's default (as every run before bsose_num)
    d = isnothing(rheology) ? NumericalEarth.SeaIces.sea_ice_dynamics(grid, ocean; basal_stress = nothing) :
                              NumericalEarth.SeaIces.sea_ice_dynamics(grid, ocean; basal_stress = nothing, rheology)
    d.external_momentum_stresses.bottom isa SemiImplicitStress ||
        error("the stock ice-ocean stress is not a SemiImplicitStress: recheck the turning against NumericalEarth")
    FT = eltype(grid)
    turned = TurnedIceOceanStress(d.external_momentum_stresses.bottom, FT(cosd(angle)), FT(-sind(angle)))
    stresses = (top = d.external_momentum_stresses.top, bottom = turned)
    @info @sprintf("sea ice: ice-ocean drag turned by %.0f°, no grounding", angle)
    return SeaIceMomentumEquation(d.coriolis, d.rheology, d.auxiliaries, d.solver,
                                  StressBalanceFreeDrift(stresses.top, turned), stresses,
                                  d.basal_stress, d.free_surface, d.minimum_concentration, d.minimum_mass)
end

# The ocean side: the stock kernel writes the untwisted stress; the cross term is added after it.
@kernel function _add_turned_ice_ocean_stress!(fluxes, grid, uⁱ, vⁱ, τ)
    i, j = @index(Global, NTuple)
    k = size(grid, 3)
    fields = (; u = uⁱ, v = vⁱ)
    @inbounds begin
        fluxes.x_momentum[i, j, 1] += turned_τx(i, j, k, grid, τ, nothing, fields)
        fluxes.y_momentum[i, j, 1] += turned_τy(i, j, k, grid, τ, nothing, fields)
    end
end

const TURN_CALLS = Ref(0)

"Add the turned cross term to the ocean's stress, for this coupled model's type only."
function turn_ocean_stress!(coupled_model)
    coupled_model.sea_ice.model.dynamics.external_momentum_stresses.bottom isa TurnedIceOceanStress ||
        error("the sea ice has no turned ice-ocean stress: build it with turned_ice_dynamics")
    @eval function InterfaceComputations.compute_sea_ice_ocean_fluxes!(cm::$(typeof(coupled_model)))
        interface = cm.interfaces.sea_ice_ocean_interface
        InterfaceComputations.compute_sea_ice_ocean_fluxes!(interface, cm.ocean, cm.sea_ice, cm.interfaces.ocean_properties)
        ice = cm.sea_ice.model
        launch!(Oceananigans.Architectures.architecture(ice.grid), ice.grid, interface_kernel_parameters(ice.grid), _add_turned_ice_ocean_stress!,
                interface.fluxes, ice.grid, ice.velocities.u, ice.velocities.v, ice.dynamics.external_momentum_stresses.bottom)
        TURN_CALLS[] += 1
        return nothing
    end
    return nothing
end
