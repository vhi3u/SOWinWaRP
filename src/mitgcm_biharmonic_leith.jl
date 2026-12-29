# mitgcm_biharmonic_leith.jl -- B-SOSE's horizontal viscosity and diffusivity: biharmonic, with MITgcm's biharmonic Leith.
#
#     include(joinpath(@__DIR__, "..", "src", "mitgcm_biharmonic_leith.jl"))
#     closure = (..., mitgcm_biharmonic_closure(; Δt = 1200), ...)
#
# WHAT B-SOSE RUNS (team's FWD_BGC `data`, MITgcm checkpoint68u): viscA4 = 1e8 m⁴/s, viscC4Leith = viscC4LeithD = 2,
# viscA4GridMax = 1, useAreaViscLength = TRUE, useFullLeith unset (FALSE), no Laplacian viscosity; diffK4T = diffK4S =
# 1e8 m⁴/s, no Laplacian diffusivity.
#
# MITgcm pkg/mom_common/mom_calc_visc.F (checkpoint68u), the branch useFullLeith = FALSE:
#     leith4fac = 0.125 (viscC4Leith/π)³,   leithD4fac = 0.125 (viscC4LeithD/π)³
#     L2 = rA (cell area; rAz at vorticity points), L5 = L2^2.5, L4rdt = L2² / (32 Δt)   (mom_init_fixed.F)
#     grdVrt = max |∇ζ| over the four faces around the point, grdDiv = max |∇δ| likewise
#     ν₄ = min( viscA4 + (leith4fac grdVrt + leithD4fac grdDiv) L5 ,  viscA4GridMax L4rdt )
# evaluated at divergence points (cell centres, viscA4_D) and vorticity points (corners, viscA4_Z).
#
# Oceananigans' HorizontalFormulation biharmonic is MITgcm's own scheme (its source cites the MITgcm algorithm page):
# the divergence part δ★ is weighted by ν at (Center, Center, Center) and the vorticity part ζ★ by ν at (Face, Face,
# Center). So the two methods below are viscA4_D and viscA4_Z, one for one.
#
# The cap uses the B-SOSE time step (1200 s). The run's own Δt never exceeds it (TimeStepWizard max_Δt), and a smaller
# step is only more stable.

using Printf
using Oceananigans.Grids: Center, Face, inactive_node, peripheral_node
using Oceananigans.Operators: ζ₃ᶠᶠᶜ, div_xyᶜᶜᶜ, Azᶜᶜᶜ, Azᶠᶠᶜ, Δxᶜᶠᶜ, Δyᶠᶜᶜ, Δxᶠᶜᶜ, Δyᶜᶠᶜ
using Oceananigans.TurbulenceClosures: HorizontalScalarBiharmonicDiffusivity

# Vertical vorticity and horizontal divergence, zero on land (MITgcm's hFac masks)
@inline _ζ(i, j, k, grid, u, v) = ifelse(inactive_node(i, j, k, grid, Face(), Face(), Center()), zero(grid), ζ₃ᶠᶠᶜ(i, j, k, grid, u, v))
@inline _δ(i, j, k, grid, u, v) = ifelse(inactive_node(i, j, k, grid, Center(), Center(), Center()), zero(grid), div_xyᶜᶜᶜ(i, j, k, grid, u, v))

# MITgcm's four gradients. vrtDx at v points, masked by maskS (wet only if both cells are); vrtDy at u points, by maskW.
@inline vrtDx(i, j, k, grid, u, v) = ifelse(peripheral_node(i, j, k, grid, Center(), Face(), Center()), zero(grid),
                                            (_ζ(i + 1, j, k, grid, u, v) - _ζ(i, j, k, grid, u, v)) / Δxᶜᶠᶜ(i, j, k, grid))
@inline vrtDy(i, j, k, grid, u, v) = ifelse(peripheral_node(i, j, k, grid, Face(), Center(), Center()), zero(grid),
                                            (_ζ(i, j + 1, k, grid, u, v) - _ζ(i, j, k, grid, u, v)) / Δyᶠᶜᶜ(i, j, k, grid))
@inline divDx(i, j, k, grid, u, v) = (_δ(i, j, k, grid, u, v) - _δ(i - 1, j, k, grid, u, v)) / Δxᶠᶜᶜ(i, j, k, grid)
@inline divDy(i, j, k, grid, u, v) = (_δ(i, j, k, grid, u, v) - _δ(i, j - 1, k, grid, u, v)) / Δyᶜᶠᶜ(i, j, k, grid)

@inline function _capped_ν₄(A, grdVrt, grdDiv, p)
    L5 = A^2 * sqrt(A)
    ν  = p.ν₀ + (p.cζ * grdVrt + p.cδ * grdDiv) * L5
    return min(ν, p.grid_max * A^2 / (32 * p.Δt))
end

# Divergence points (viscA4_D): mom_calc_visc.F lines ~456-466
@inline function mitgcm_leith_ν₄(i, j, k, grid, ::Center, ::Center, ::Center, clock, fields, p)
    u, v = fields.u, fields.v
    grdVrt = max(abs(vrtDx(i, j + 1, k, grid, u, v)), abs(vrtDx(i, j, k, grid, u, v)),
                 abs(vrtDy(i + 1, j, k, grid, u, v)), abs(vrtDy(i, j, k, grid, u, v)))
    grdDiv = max(abs(divDx(i + 1, j, k, grid, u, v)), abs(divDx(i, j, k, grid, u, v)),
                 abs(divDy(i, j + 1, k, grid, u, v)), abs(divDy(i, j, k, grid, u, v)))
    return _capped_ν₄(Azᶜᶜᶜ(i, j, k, grid), grdVrt, grdDiv, p)
end

# Vorticity points (viscA4_Z): mom_calc_visc.F lines ~606-614
@inline function mitgcm_leith_ν₄(i, j, k, grid, ::Face, ::Face, ::Center, clock, fields, p)
    u, v = fields.u, fields.v
    grdVrt = max(abs(vrtDx(i - 1, j, k, grid, u, v)), abs(vrtDx(i, j, k, grid, u, v)),
                 abs(vrtDy(i, j - 1, k, grid, u, v)), abs(vrtDy(i, j, k, grid, u, v)))
    grdDiv = max(abs(divDx(i, j, k, grid, u, v)), abs(divDx(i, j - 1, k, grid, u, v)),
                 abs(divDy(i, j, k, grid, u, v)), abs(divDy(i - 1, j, k, grid, u, v)))
    return _capped_ν₄(Azᶠᶠᶜ(i, j, k, grid), grdVrt, grdDiv, p)
end

# No other location is used by the hydrostatic horizontal formulation; the background alone if one ever is.
@inline mitgcm_leith_ν₄(i, j, k, grid, ℓx, ℓy, ℓz, clock, fields, p) = p.ν₀

"""
    mitgcm_biharmonic_closure(; viscA4 = 1e8, viscC4Leith = 2, viscC4LeithD = 2, viscA4GridMax = 1, diffK4 = 1e8, Δt = 1200,
                                tracers = (:T, :S, :e))

B-SOSE's horizontal closure: biharmonic viscosity `viscA4` plus MITgcm's biharmonic Leith, capped at
`viscA4GridMax` times the stability limit for `Δt`, and a constant biharmonic tracer diffusivity `diffK4` on T and S
(zero on any other tracer in `tracers`, e.g. CATKE's `e`, which B-SOSE's GGL90 does not diffuse sideways).
"""
function mitgcm_biharmonic_closure(; viscA4 = 1e8, viscC4Leith = 2, viscC4LeithD = 2, viscA4GridMax = 1.0,
                                     diffK4 = 1e8, Δt = 1200.0, tracers = (:T, :S, :e))
    p = (ν₀ = Float64(viscA4), cζ = 0.125 * (viscC4Leith / π)^3, cδ = 0.125 * (viscC4LeithD / π)^3,
         grid_max = Float64(viscA4GridMax), Δt = Float64(Δt))
    κ = NamedTuple{tracers}(Tuple(name in (:T, :S) ? Float64(diffK4) : 0.0 for name in tracers))
    @info @sprintf("horizontal closure: biharmonic ν₄ %.0e + Leith (C4 %.1f, C4D %.1f), capped at %.1f x L⁴/(32 x %.0f s); κ₄ %.0e on T, S",
                   viscA4, viscC4Leith, viscC4LeithD, viscA4GridMax, Δt, diffK4)
    return HorizontalScalarBiharmonicDiffusivity(; ν = mitgcm_leith_ν₄, κ, discrete_form = true, parameters = p,
                                                  required_halo_size = 4)
end
