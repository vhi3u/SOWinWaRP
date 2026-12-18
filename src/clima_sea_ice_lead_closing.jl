# clima_sea_ice_lead_closing.jl -- how fast leads close when ice grows, over ClimaSeaIce 0.7.4's slab thermodynamics.
#
#     const LEAD_CLOSING = :total          # or :open_water; set BEFORE the include
#     include(joinpath(@__DIR__, "..", "src", "clima_sea_ice_hibler_melt.jl"))     # first: this file builds on it
#     include(joinpath(@__DIR__, "..", "src", "clima_sea_ice_lead_closing.jl"))
#     coupled_model = OceanSeaIceModel(...)
#     connect_lead_closing!(coupled_model)                                         # after the coupled model
#     simulation.callbacks[:lead_closing_log] = Callback(log_lead_closing, TimeInterval(1days))
#
# WHAT IT CHANGES. On freezing, ClimaSeaIce 0.7.4 (ProportionalEvolution) raises the concentration as
#     ∂ℵ = (1 - ℵ) / hᶜ ∂𝓋,       hᶜ = 0.05 m (ice_consolidation_thickness), ∂𝓋 the WHOLE cell's volume growth,
# so leads close as if all new ice were 5 cm thick, and growth under the pack closes them as well as growth in them.
# MITgcm (seaice_growth.F, PART 4; i156 sets neither HO nor SEAICE_areaGainFormula, so HO = HO_south = 0.5 m and
# formula 1) raises AREA by
#     ∂A = max(0, d_HEFFbyATMonOCN_open) / HO,
# the growth over OPEN WATER only, per cell (already times 1 - A: a_QbyATM_open is weighted by 1 - AREApreTH).
# Two rules (LEAD_CLOSING):
#   :total       (PanArctic's LeadClosingEvolution) ∂ℵ = (1 - ℵ) / h₀ ∂𝓋 with h₀ = 0.5 m: ClimaSeaIce's form, 10x slower.
#   :open_water  (MITgcm) ∂ℵ = G / h₀, G the frazil growth per cell. In NumericalEarth the air cools the open water
#                ((1 - ℵ) of the cell), the ocean falls below freezing and the frazil heat 𝒬ᶠʳᶻ (≤ 0, per cell) goes
#                to the ice summed into its bottom flux (assemble_net_sea_ice_fluxes.jl: ΣQb = 𝒬ᶠʳᶻ + 𝒬ⁱⁿ), so
#                G = max(0, -𝒬ᶠʳᶻ) / (ρᵢ ℒ) is MITgcm's open-water growth. New ice in open water starts 0.5 m thick.
#                Area loss keeps Hibler's 1/(2h) (clima_sea_ice_hibler_melt.jl), applied to the growth that is NOT
#                frazil when that is negative (MITgcm areaLossFormula 1 sums the negative parts of cover, open and
#                ocean growth): ∂ℵ = min(0, ∂𝓋 - G) / (2h).
# Unchanged in both: hᶜ itself (it also decides when thin ice is "consolidated", which is why cpl_hc05, hᶜ = 0.5,
# was not a test of this), the melt rule when there is no frazil, and the snow-melt fixed point in the layered kernel
# (`Cᶠ = (1 - ℵⁿ)/hᶜ`: it only weights snow melt energy while the cell freezes, as PanArctic leaves it).
#
# HOW.
#   :total       the concentration step (concentration_thermodynamic_step(::ProportionalEvolution, ...)) is redefined
#                with h₀ for hᶜ, Hibler's melt kept. Both kernels reach it through ice_volume_update.
#   :open_water  the frazil must reach the kernel, which sees only the SUM ΣQb. So (1) the layered (snow) kernel is
#                regenerated from the installed source with Hibler's edit plus two: an extra argument
#                `open_water_heat`, and ice_volume_update given an OpenWaterGrowth (h₀, G) in place of hᶜ, which
#                dispatches to the new concentration method below (a number hᶜ still gets Hibler's); (2) the host
#                function that launches it, thermodynamic_time_step!(model, ::SlabThermodynamics, ::SlabThermodynamics,
#                Δt), is redefined to pass the coupler's frazil field (OPEN_WATER_HEAT, set by connect_lead_closing!).
#                NumericalEarth computes the frazil in update_state! at the end of a step and the ice steps first in
#                the next, so the kernel sees the same frazil that is in ΣQb. Only the layered kernel is changed: the
#                run must carry slab snow (checked).
# Checked at load: the concentration rule on fixed numbers. At connect: the frazil field's size, the snow, the rule.
# Daily (log_lead_closing): :open_water errors if the regenerated kernel was never launched.

const CSILeadPackage = NumericalEarth.SeaIces.ClimaSeaIce
const CSILeadThermo  = CSILeadPackage.SeaIceThermodynamics
pkgversion(CSILeadPackage) == v"0.7.4" ||
    error("src/clima_sea_ice_lead_closing.jl patches ClimaSeaIce 0.7.4; this is $(pkgversion(CSILeadPackage)).")
@isdefined(LEAD_CLOSING) && LEAD_CLOSING in (:total, :open_water) ||
    error("set const LEAD_CLOSING = :total or :open_water before including src/clima_sea_ice_lead_closing.jl")
@isdefined(HIBLER_KERNEL_EDIT) ||
    error("include src/clima_sea_ice_hibler_melt.jl before src/clima_sea_ice_lead_closing.jl")

const LEAD_CLOSING_THICKNESS = 0.5            # m, MITgcm HO (default; i156 does not set it), PanArctic's h₀
const OPEN_WATER_HEAT        = Ref{Any}(nothing)
const LEAD_KERNEL_CALLS      = Ref(0)

if LEAD_CLOSING === :total

@eval CSILeadThermo begin
@inline function concentration_thermodynamic_step(::ProportionalEvolution, ∂t_𝓋, ℵⁿ, hⁿ, hᶜ, Δt)
    freezing = (∂t_𝓋 ≥ 0)
    melting  = (∂t_𝓋 < 0)
    h₀ = convert(typeof(hⁿ), $(LEAD_CLOSING_THICKNESS))

    ∂t_ℵᶠ = (1 - ℵⁿ) / h₀ * ∂t_𝓋 * freezing                                                     # h₀, not hᶜ
    ∂t_ℵᵐ = ifelse(hⁿ > zero(hⁿ), one(hⁿ) / (2 * hⁿ), zero(hⁿ)) * ∂t_𝓋 * melting               # Hibler, as before

    ℵ⁺ = ℵⁿ + Δt * (∂t_ℵᶠ + ∂t_ℵᵐ)
    return max(zero(ℵ⁺), ℵ⁺)
end
end

# ℵ 0.9, ∂𝓋 1e-6 m/s for 100 s: 0.9 + 100 × 0.1/0.5 × 1e-6 = 0.90002 (hᶜ = 0.05 gave 0.9002); melt still Hibler's
let step = CSILeadThermo.concentration_thermodynamic_step, P = CSILeadThermo.ProportionalEvolution()
    isapprox(step(P, 1e-6, 0.9, 1.0, 0.05, 100.0), 0.90002; rtol = 1e-12) ||
        error("lead closing (:total) did not land: ℵ = $(step(P, 1e-6, 0.9, 1.0, 0.05, 100.0)), expected 0.90002")
    isapprox(step(P, -1e-6, 0.5, 1.0, 0.05, 100.0), 0.49995; rtol = 1e-12) ||
        error("lead closing (:total) lost Hibler's melt rule")
end

else # :open_water

@eval CSILeadThermo begin
struct OpenWaterGrowth{FT}
    h₀ :: FT     # m, thickness of new ice in open water
    G  :: FT     # m/s, frazil (open-water) growth per cell area, ≥ 0
end

@inline open_water_growth(Q, i, j, ρiℒ) =
    @inbounds OpenWaterGrowth(convert(typeof(ρiℒ), $(LEAD_CLOSING_THICKNESS)), max(zero(ρiℒ), -Q[i, j, 1]) / ρiℒ)

@inline function concentration_thermodynamic_step(::ProportionalEvolution, ∂t_𝓋, ℵⁿ, hⁿ, s::OpenWaterGrowth, Δt)
    ∂t_ℵᶠ = s.G / s.h₀                                                              # MITgcm: open-water growth / HO
    other = ∂t_𝓋 - s.G                                                              # growth on and under the pack
    ∂t_ℵᵐ = ifelse(hⁿ > zero(hⁿ), one(hⁿ) / (2 * hⁿ), zero(hⁿ)) * min(zero(other), other)   # Hibler, melt part only

    ℵ⁺ = ℵⁿ + Δt * (∂t_ℵᶠ + ∂t_ℵᵐ)
    return max(zero(ℵ⁺), ℵ⁺)
end
end

# (1) the layered kernel: Hibler's edit, the frazil argument, and OpenWaterGrowth in place of hᶜ
let file = joinpath(pkgdir(CSILeadPackage), "src", "SeaIceThermodynamics", "thermodynamic_time_step.jl")
    src = read(file, String)
    a = findfirst("@kernel function _layered_thermodynamic_time_step!", src)
    a === nothing && error("$file: no _layered_thermodynamic_time_step! kernel")
    b = findnext("\n#####", src, last(a))
    b === nothing && error("$file: cannot find the end of _layered_thermodynamic_time_step!")
    kernel = src[first(a):first(b)]

    nmatch(old::AbstractString, s) = count(old, s)
    nmatch(old::Regex, s) = length(collect(eachmatch(old, s)))
    edits = [HIBLER_KERNEL_EDIT,
             r"mass_fluxes,(\s*)model_fields\)" => s"mass_fluxes,\1model_fields,\1open_water_heat)",
             "ice_volume_update(ice_thermodynamics, ∂t_𝓋, hiⁿ, ℵⁿ, hᶜ, Δt)" =>
                 "ice_volume_update(ice_thermodynamics, ∂t_𝓋, hiⁿ, ℵⁿ, open_water_growth(open_water_heat, i, j, ρiℒ), Δt)"]
    for (old, new) in edits
        n = nmatch(old, kernel)
        n == 1 || error("$file: `$old` occurs $n times in _layered_thermodynamic_time_step! (expected 1)")
        kernel = replace(kernel, old => new)
    end
    # ρiℒ must be defined before the ice_volume_update call that now uses it
    something(findfirst("ρiℒ = ", kernel), 0:0)[1] < findfirst("open_water_growth(", kernel)[1] ||
        error("$file: ρiℒ is not defined before ice_volume_update in the layered kernel")
    ex = Meta.parse(String(strip(kernel)))
    ex isa Expr && ex.head == :macrocall || error("$file: the regenerated kernel did not parse as one @kernel expression")
    Core.eval(CSILeadThermo, ex)
end

# (2) the host function, as 0.7.4's but for the last argument
@eval CSILeadThermo begin
function thermodynamic_time_step!(model,
                                  ice_thermodynamics::SlabThermodynamics,
                                  snow_thermodynamics::SlabThermodynamics,
                                  Δt)
    open_water_heat = $(OPEN_WATER_HEAT)[]
    open_water_heat === nothing &&
        error("lead closing (:open_water): connect_lead_closing!(coupled_model) was not called, the kernel has no frazil")
    grid = model.grid
    arch = architecture(grid)

    launch!(arch, grid, :xy,
            _layered_thermodynamic_time_step!,
            model.ice_thickness,
            model.ice_concentration,
            grid, Δt,
            model.clock,
            model.ice_consolidation_thickness,
            ice_thermodynamics,
            snow_thermodynamics,
            model.phase_transitions,
            model.sea_ice_density,
            model.snow_density,
            model.external_heat_fluxes.top,
            model.external_heat_fluxes.bottom,
            model.snow_thickness,
            model.snowfall,
            model.mass_fluxes,
            fields(model),
            open_water_heat)

    $(LEAD_KERNEL_CALLS)[] += 1
    return nothing
end
end

# ℵ 0.9, h 1 m, 100 s. All growth frazil (G = ∂𝓋 = 1e-6): 0.9 + 100 × 1e-6/0.5 = 0.9002. Frazil 1e-6 while the pack
# loses 0.5e-6 (∂𝓋 = 0.5e-6): + 2e-4 - 100 × 0.5e-6/2 = 0.900175. A number hᶜ still gets Hibler's rule.
let step = CSILeadThermo.concentration_thermodynamic_step, P = CSILeadThermo.ProportionalEvolution(),
    W = CSILeadThermo.OpenWaterGrowth
    isapprox(step(P, 1e-6, 0.9, 1.0, W(0.5, 1e-6), 100.0), 0.9002; rtol = 1e-12) ||
        error("lead closing (:open_water) did not land: ℵ = $(step(P, 1e-6, 0.9, 1.0, W(0.5, 1e-6), 100.0)), expected 0.9002")
    isapprox(step(P, 0.5e-6, 0.9, 1.0, W(0.5, 1e-6), 100.0), 0.900175; rtol = 1e-12) ||
        error("lead closing (:open_water): the pack's melt is not removed at 1/(2h)")
    isapprox(step(P, -1e-6, 0.5, 1.0, 0.05, 100.0), 0.49995; rtol = 1e-12) ||
        error("lead closing (:open_water): the hᶜ method lost Hibler's melt rule")
end

end # LEAD_CLOSING

"Hand the coupler's frazil heat to the regenerated kernel (:open_water), and check the sea ice this file assumes."
function connect_lead_closing!(coupled_model)
    ice = coupled_model.sea_ice.model
    ice.ice_thermodynamics.concentration_evolution isa CSILeadThermo.ProportionalEvolution ||
        error("lead closing: the sea ice's concentration rule is $(typeof(ice.ice_thermodynamics.concentration_evolution)), not ProportionalEvolution")
    if LEAD_CLOSING === :open_water
        ice.snow_thermodynamics isa CSILeadThermo.SlabThermodynamics ||
            error("lead closing (:open_water) changes only the layered (snow) kernel; this sea ice has $(typeof(ice.snow_thermodynamics))")
        Q = coupled_model.interfaces.sea_ice_ocean_interface.fluxes.frazil_heat
        size(Q) == size(ice.ice_thickness) ||
            error("lead closing (:open_water): frazil field $(size(Q)) is not the sea ice's $(size(ice.ice_thickness))")
        OPEN_WATER_HEAT[] = Q
        @info @sprintf("sea ice: MITgcm lead closing, ∂ℵ = G_open/%.2f m (frazil growth only), melt ∂ℵ = min(0, ∂𝓋 - G)/(2h); hᶜ unchanged (consolidation only)",
                       LEAD_CLOSING_THICKNESS)
    else
        @info @sprintf("sea ice: lead closing ∂ℵ = (1 - ℵ)/%.2f m ∂𝓋 on total growth (PanArctic h₀); hᶜ unchanged (consolidation only)",
                       LEAD_CLOSING_THICKNESS)
    end
    return nothing
end

"Daily: the rule in force, and for :open_water that the regenerated kernel ran and how much frazil it saw."
function log_lead_closing(sim)
    LEAD_CLOSING === :total && return nothing
    iteration(sim) == 0 && return nothing   # TimeInterval callbacks also fire at initialization, before any step
    LEAD_KERNEL_CALLS[] > 0 ||
        error("lead closing (:open_water): the regenerated thermodynamics kernel never ran: the stock rule is in force")
    Q = Array(interior(OPEN_WATER_HEAT[]))[:, :, 1]
    growing = Q .< 0
    ρiℒ = 900.0 * 334e3        # for the log only
    @info @sprintf("lead closing (:open_water) day %.0f: %d kernel launches; frazil in %d cells, mean %.2f, max %.2f cm/day",
                   time(sim) / 86400, LEAD_KERNEL_CALLS[], count(growing),
                   any(growing) ? 100 * 86400 * sum(-Q[growing]) / ρiℒ / count(growing) : 0.0,
                   100 * 86400 * maximum(-Q; init = 0.0) / ρiℒ)
    LEAD_KERNEL_CALLS[] = 0
    return nothing
end
