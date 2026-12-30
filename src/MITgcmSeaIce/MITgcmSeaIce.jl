# MITgcmSeaIce.jl -- a port of MITgcm checkpoint68u's sea ice (pkg/seaice) as B-SOSE iteration 156 builds and runs
# it, for NumericalEarth. Approved 2026-12-29; checked field by field against MITgcm itself
# (tools/mitgcm_reference/run_reference.jl writes the answers, tools/mitgcm_reference/compare_thermo.jl compares).
#
#     include(joinpath(@__DIR__, "..", "src", "MITgcmSeaIce", "MITgcmSeaIce.jl"))
#     using .MITgcmSeaIce
#
# STAGES
#   1  thermodynamics (this file set): seaice_reg_ridge + seaice_growth + seaice_solve4temp, 7 categories, and EXF's
#      Large & Yeager open-water bulk for the offline check. Scalar per-cell functions, GPU-ready.
#   2  advection (advection.jl): SEAICEadvScheme 30 (DST3, no limiter), X then Y pass, for HEFF, AREA, HSNOW on a
#      doubly periodic C grid; checked by tools/mitgcm_reference/compare_adv.jl.
#   3  dynamics (dynamics.jl): LSR with i156's rheology, tilt, drags and the ±0.40 m/s clip, MITgcm's tile layout
#      as a parameter; checked by tools/mitgcm_reference/compare_dyn.jl.
#   4  NumericalEarth coupling and nesting (plan approved 2026-12-30):
#      4a any orthogonal grid -- MITgcm's grid arrays and the spherical metric terms (AdvectionGrid(maskC, metrics),
#         DynamicsGrid(adv, metrics, fCori; tanPhiAtU, tanPhiAtV)); checked on run_reference.jl's `sph` case.
#      4b open boundaries (boundaries.jl): pkg/obcs's sea-ice treatment, prescribed ice on the boundary cells and
#         prescribed ice velocity on the boundary faces (OpenBoundaries, BoundaryIce); checked on the `obc` case.
#      4c GPU (this file set): every loop is a KernelAbstractions kernel, so the same code runs on the CPU (the
#         reference checks) and the GPU. Build the grids, workspace and boundary values on the CPU, then move them
#         with `on_device(x, CuArray)`. The LSR runs one work item per MITgcm tile (its rows are sequential).
#         Checked by tools/mitgcm_reference/compare_gpu.jl (GPU against CPU, and the LSR's cost on a nest grid).
#      4d NumericalEarth (grid.jl, coupling.jl here; the component itself is src/mitgcm_sea_ice_component.jl, which
#         needs NumericalEarth): MITgcm's spherical grid arrays from face latitudes (spherical_polar_metrics), and
#         one whole step in seaice_model.F's order with what it hands the ocean (seaice_step!: EXF relative wind
#         and open-ocean stress, dynamics + the ocean stress, advection, thermodynamics, boundaries). Checked on
#         `sph` (grid arrays) and `full`, `sph`, `obc` (the ocean's fluxes, 6-hour means) by compare_dyn.jl.
#      4e a run.
#
# Dependencies: KernelAbstractions and Adapt only (both already in the Manifest through Oceananigans).

module MITgcmSeaIce

using KernelAbstractions: @kernel, @index, @localmem, @synchronize, get_backend
import KernelAbstractions as KA
import Adapt

export SeaIceParameters, ExfParameters, i156_parameters, jerlov_swfrac, on_device
export exf_open_water, solve4temp, reg_ridge, growth, thermodynamic_step, ice_thermodynamics!, ice_reg_ridge!
export OpenBoundaries, BoundaryIce, has_open_boundaries, interior_masks, apply_boundary_velocity!, apply_boundary_ice!
export AdvectionGrid, dst3_flux, ice_transports, advect!, advect_ice!
export DynamicsParameters, i156_dynamics, DynamicsGrid, DynamicsWorkspace, dynamics_step!, ocean_stress!, lsr_buffers
export spherical_polar_metrics, relative_wind!, exf_ocean_stress!, seaice_buffers, seaice_step!

include("device.jl")
include("parameters.jl")
include("exf_bulk.jl")
include("thermodynamics.jl")
include("boundaries.jl")
include("advection.jl")
include("dynamics.jl")
include("grid.jl")
include("coupling.jl")

end # module
