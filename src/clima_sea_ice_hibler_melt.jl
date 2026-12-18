# clima_sea_ice_hibler_melt.jl -- Hibler (1979)'s melt-area rule in ClimaSeaIce 0.7.4's slab thermodynamics.
#
#     include(joinpath(@__DIR__, "..", "src", "clima_sea_ice_hibler_melt.jl"))   # after `using NumericalEarth`, before the first step
#
# WHAT IT CHANGES. When ice melts, ProportionalEvolution splits the volume loss ∂𝓋 (𝓋 = h ℵ, volume per cell area)
# between area and thickness. Hibler (1979) eq. 16, and MITgcm pkg/seaice (seaice_growth.F: ½ · recip_heffActual · M,
# recip_heffActual = A/H = 1/h), remove area at
#     ∂ℵ = ℵ / (2 h̄) ∂𝓋 = 1 / (2 h) ∂𝓋,            h̄ = h ℵ the cell-mean thickness, h the ice's own;
# ClimaSeaIce 0.7.4 removes it at ℵ / (2 h) ∂𝓋: the cell-mean thickness replaced by the ice's own, a factor ℵ too
# small (half as fast at ℵ = 0.5; identical at ℵ = 1). The rule appears twice in the layered (snow) kernel our runs use:
#   1. concentration_thermodynamic_step(::ProportionalEvolution, ...), called by ice_volume_update: sets ℵⁿ⁺¹
#      (also the ice-only kernel's path);
#   2. inline in _layered_thermodynamic_time_step!: `Cᵐ = ℵⁿ / (2 hiⁿ)` in the closed-form ℵ solve that picks the melt
#      or freeze branch and splits snow-melt energy (Quiᵉᶠᶠ = Qui + Qs ℵ).
# Both get 1/(2h). Freezing ((1 - ℵ)/h_c) and everything else are untouched.
#
# HOW. (1) is redefined below. (2) is not pasted: the kernel's text is read from the INSTALLED ClimaSeaIce, the one line
# is replaced (it must occur exactly once), and the result is evaluated in ClimaSeaIce.SeaIceThermodynamics, so the
# kernel is the installed one but for that line. Guarded to 0.7.4; the load-time checks below stop the run if either
# change did not land.

const CSIPackage = NumericalEarth.SeaIces.ClimaSeaIce
const CSIThermo  = CSIPackage.SeaIceThermodynamics
pkgversion(CSIPackage) == v"0.7.4" ||
    error("src/clima_sea_ice_hibler_melt.jl patches ClimaSeaIce 0.7.4; this is $(pkgversion(CSIPackage)). Recheck the melt rule against it.")

# (1) the concentration step
@eval CSIThermo begin
@inline function concentration_thermodynamic_step(::ProportionalEvolution, ∂t_𝓋, ℵⁿ, hⁿ, hᶜ, Δt)
    freezing = (∂t_𝓋 ≥ 0) # Freezing
    melting  = (∂t_𝓋 < 0) # Melting

    ∂t_ℵᶠ = (1 - ℵⁿ) / hᶜ * ∂t_𝓋 * freezing
    ∂t_ℵᵐ = ifelse(hⁿ > zero(hⁿ), one(hⁿ) / (2 * hⁿ), zero(hⁿ)) * ∂t_𝓋 * melting   # Hibler: 1/(2h), not ℵ/(2h)

    ℵ⁺ = ℵⁿ + Δt * (∂t_ℵᶠ + ∂t_ℵᵐ)
    ℵ⁺ = max(zero(ℵ⁺), ℵ⁺)

    return ℵ⁺
end
end

# (2) the layered kernel, regenerated from the installed source with the one line changed. The edit is a constant so
# src/clima_sea_ice_lead_closing.jl, which regenerates the kernel again, can carry it over.
const HIBLER_KERNEL_EDIT = "Cᵐ = ifelse(hiⁿ > zero(hiⁿ), ℵⁿ / (2 * hiⁿ), zero(hiⁿ))" =>
                           "Cᵐ = ifelse(hiⁿ > zero(hiⁿ), one(hiⁿ) / (2 * hiⁿ), zero(hiⁿ))"
let file = joinpath(pkgdir(CSIPackage), "src", "SeaIceThermodynamics", "thermodynamic_time_step.jl")
    src = read(file, String)
    a = findfirst("@kernel function _layered_thermodynamic_time_step!", src)
    a === nothing && error("$file: no _layered_thermodynamic_time_step! kernel")
    b = findnext("\n#####", src, last(a))
    b === nothing && error("$file: cannot find the end of _layered_thermodynamic_time_step!")
    kernel = src[first(a):first(b)]
    old, new = HIBLER_KERNEL_EDIT
    n = count(old, kernel)
    n == 1 || error("$file: the melt line `$old` occurs $n times in _layered_thermodynamic_time_step! (expected 1)")
    ex = Meta.parse(String(strip(replace(kernel, old => new))))   # strip: a trailing "\n" is an "extra token" to Meta.parse
    ex isa Expr && ex.head == :macrocall || error("$file: the regenerated kernel did not parse as one @kernel expression")
    nm = length(methods(CSIThermo._layered_thermodynamic_time_step!))
    Core.eval(CSIThermo, ex)
    length(methods(CSIThermo._layered_thermodynamic_time_step!)) == nm ||
        error("the regenerated _layered_thermodynamic_time_step! ADDED a method instead of replacing it: signatures differ")
end

# Load-time check of (1): at ℵ = 0.5, h = 1 m, ∂𝓋 = -1e-6 m/s over 100 s, Hibler gives ℵ = 0.5 - 100e-6/2 = 0.49995
# (ClimaSeaIce 0.7.4 gave 0.499975).
let ℵ = CSIThermo.concentration_thermodynamic_step(CSIThermo.ProportionalEvolution(), -1e-6, 0.5, 1.0, 0.05, 100.0)
    isapprox(ℵ, 0.5 - 100e-6 / 2; rtol = 1e-12) || error("Hibler melt rule did not land: ℵ = $ℵ (expected 0.49995)")
end

@info "sea ice: Hibler (1979) melt-area rule ∂ℵ = ∂𝓋/(2h) loaded over ClimaSeaIce $(pkgversion(CSIPackage)) (was ℵ ∂𝓋/(2h))"
