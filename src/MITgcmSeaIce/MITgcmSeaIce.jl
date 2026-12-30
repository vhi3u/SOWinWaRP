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
#      doubly periodic uniform C grid; checked by tools/mitgcm_reference/compare_adv.jl.
#   3  dynamics (dynamics.jl): LSR with i156's rheology, tilt, drags and the ±0.40 m/s clip, MITgcm's tile layout
#      as a parameter; checked by tools/mitgcm_reference/compare_dyn.jl.
#   4  NumericalEarth coupling and nesting. Not yet written.
#
# No dependencies: the module is plain Julia, so the offline check runs on the login node in seconds.

module MITgcmSeaIce

export SeaIceParameters, ExfParameters, i156_parameters, jerlov_swfrac
export exf_open_water, solve4temp, reg_ridge, growth, thermodynamic_step
export AdvectionGrid, dst3_flux, ice_transports, advect!, advect_ice!
export DynamicsParameters, i156_dynamics, DynamicsGrid, DynamicsWorkspace, dynamics_step!, ocean_stress!

include("parameters.jl")
include("exf_bulk.jl")
include("thermodynamics.jl")
include("advection.jl")
include("dynamics.jl")

end # module
