# device.jl -- running the port on the CPU or a GPU (stage 4c).
#
# Every loop of the port is a KernelAbstractions kernel launched on the backend of the arrays it is given: plain
# Arrays run on the CPU (the MITgcm reference checks), CuArrays on the GPU. The grids, the workspace, the LSR
# buffers and the boundary values are plain structs of arrays; build them on the CPU, then move them:
#
#     adv = AdvectionGrid(mask, metrics; ob)          # CPU, as in the reference checks
#     g   = DynamicsGrid(adv, metrics, fCori; tile, halo)
#     gd  = on_device(g, CuArray)                     # and the same for DynamicsWorkspace, lsr_buffers, BoundaryIce
#
# Inside a kernel the structs arrive as device structs (Adapt), so kernel bodies read g.adv.maskC etc. as the CPU
# code did. Kernels are written with MITgcm's order of operations, exactly as the loops they replace, so on the CPU
# the answer is bit for bit what stages 1-4b checked.

"""
    on_device(x, ArrayType)

`x` (an array, AdvectionGrid, DynamicsGrid, DynamicsWorkspace, lsr_buffers, BoundaryIce, or a NamedTuple of them)
with every array converted to `ArrayType`: `on_device(g, CuArray)` for the GPU, `on_device(g, Array)` back.
"""
on_device(x, A) = Adapt.adapt(A, x)

# launch `kernel!` over `ndrange` on the backend of the array `A`
@inline function launch!(kernel!, A, ndrange::Tuple, args...)
    prod(ndrange) == 0 && return nothing
    kernel!(get_backend(A))(args...; ndrange)
    return nothing
end

# the largest |(a - b) * m| over all cells (the LSR's convergence check): the difference on the device, then one
# reduction, so it works on any array type (max is exact in any order)
@kernel function _masked_diff!(d, a, b, m)
    i, j = @index(Global, NTuple)
    @inbounds d[i, j] = abs((a[i, j] - b[i, j]) * m[i, j])
end

function max_masked_change(d, a, b, m)
    launch!(_masked_diff!, d, size(d), d, a, b, m)
    return maximum(d)
end
