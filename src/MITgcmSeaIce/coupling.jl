# coupling.jl -- one sea-ice step as MITgcm checkpoint68u takes it inside B-SOSE i156 (stage 4d): EXF's relative wind
# and open-ocean stress, then seaice_model.F's order (dynamics with the ocean stress, advection, reg_ridge + growth,
# the open boundaries). What comes out is what MITgcm hands its ocean: Qnet, Qsw, EmPmR, saltFlux on the cells and
# fu, fv on the faces. The same call steps the reference cases (tools/mitgcm_reference/compare_dyn.jl, which checks
# the fluxes against MITgcm's oceQnet, oceQsw, oceFWflx, oceSflux, oceTAUX, oceTAUY) and the nested run
# (src/mitgcm_sea_ice_component.jl).

# exf_wind.F (useRelativeWind): the wind relative to the ocean's top-level velocity at the cell centre
@kernel function _relative_wind!(urel, vrel, uwind, vwind, uVel, vVel)
    i, j = @index(Global, NTuple)
    Nx, Ny = size(urel)
    @inbounds begin
        urel[i, j] = uwind[i, j] - 0.5 * (uVel[i, j] + uVel[mod1(i + 1, Nx), j])
        vrel[i, j] = vwind[i, j] - 0.5 * (vVel[i, j] + vVel[i, mod1(j + 1, Ny)])
    end
end

"""
    relative_wind!(urel, vrel, uwind, vwind, uVel, vVel)

exf_wind.F with useRelativeWind (i156): the 10 m wind minus the ocean's top-level velocity (faces) averaged to the
centre. EXF's bulk formulae, the open-ocean stress and the ice surface (its wind speed) all use it; the air-ice
stress uses the wind relative to the ice instead (dynamics.jl).
"""
function relative_wind!(urel, vrel, uwind, vwind, uVel, vVel)
    launch!(_relative_wind!, urel, size(urel), urel, vrel, uwind, vwind, uVel, vVel)
    return urel, vrel
end

# exf_bulkformulae.F's ustress, vstress at the centres (zero where ATEMP is 0, as there)
@kernel function _exf_stress_centre!(tx, ty, θ, Ta, qa, urel, vrel, sw, lw, exf)
    i, j = @index(Global, NTuple)
    @inbounds begin
        r = exf_open_water(θ[i, j], _at(Ta, i, j), _at(qa, i, j), urel[i, j], vrel[i, j], _at(sw, i, j),
                           _at(lw, i, j), exf)
        tx[i, j] = r.τx; ty[i, j] = r.τy
    end
end

# exf_mapfields.F (stressIsOnCgrid FALSE): fu(i) = (ustress(i) + ustress(i-1)) / 2 * maskW
@kernel function _exf_stress_faces!(fu, fv, tx, ty, maskW, maskS)
    i, j = @index(Global, NTuple)
    Nx, Ny = size(fu)
    @inbounds begin
        fu[i, j] = (tx[i, j] + tx[mod1(i - 1, Nx), j]) * 0.5 * maskW[i, j]
        fv[i, j] = (ty[i, j] + ty[i, mod1(j - 1, Ny)]) * 0.5 * maskS[i, j]
    end
end

"""
    exf_ocean_stress!(fu, fv, θ, Ta, qa, urel, vrel, swdown, lwdown, adv::AdvectionGrid, exf; work)

EXF's open-ocean wind stress (N/m², positive eastward/northward on the ocean) from the Large & Yeager bulk formulae
over the sea surface temperature `θ` with the relative wind, mapped to the faces (masked by SIMaskU/V, which on the
top level are MITgcm's maskW/maskS). `work = (tx, ty)`: two arrays like `fu`.
"""
function exf_ocean_stress!(fu, fv, θ, Ta, qa, urel, vrel, swdown, lwdown, adv::AdvectionGrid, exf::ExfParameters;
                           work = (similar(fu), similar(fu)))
    tx, ty = work
    launch!(_exf_stress_centre!, fu, size(fu), tx, ty, θ, Ta, qa, urel, vrel, swdown, lwdown, exf)
    launch!(_exf_stress_faces!, fu, size(fu), fu, fv, tx, ty, adv.maskW, adv.maskS)
    return fu, fv
end

"""
    seaice_buffers(g::DynamicsGrid)

Every scratch array `seaice_step!` needs, like the grid's arrays (so on the grid's device): the dynamics workspace,
the LSR buffers, the advection work arrays, the stress work arrays and the relative wind.
"""
function seaice_buffers(g::DynamicsGrid)
    z() = fill!(similar(g.adv.maskC), 0)
    return (w = DynamicsWorkspace(g.adv.maskC), buf = lsr_buffers(g), adv = (z(), z(), z()), stress = (z(), z()),
            urel = z(), vrel = z())
end

"""
    seaice_step!(ice, forcing, out, g::DynamicsGrid, p, pd, exf; bufs, boundary = nothing, thermodynamics = true,
                 after_dynamics = nothing, before_thermodynamics = nothing) -> passes

One sea-ice step in seaice_model.F's order, in place on `ice = (; HEFF, AREA, HSNOW, TICES, uIce, vIce)`:
  1. EXF: the wind relative to the ocean, and the open-ocean stress on the faces into `out.fu`, `out.fv`
  2. dynamics_step! (boundary ice velocity, LSR, then the stress the ocean feels into `out.fu`, `out.fv`, then the clip)
  3. advect_ice!
  4. reg_ridge + growth on every ocean cell, the fluxes into `out.Qnet`, `out.Qsw`, `out.EmPmR`, `out.saltFlux`
     (`thermodynamics = false`: reg_ridge only, and `out`'s cell fluxes are left alone); an `out.cut` accumulates
     the ice the HEFF cap removes (m)
  5. the boundary ice (OBCS_APPLY_SEAICE)
`forcing = (; θ, S, uVel, vVel, eta, Ta, qa, uwind, vwind, swdown, lwdown, precip, runoff)`: the ocean's top level
(θ, S at the centres, uVel, vVel on the faces, the sea surface height eta) as it is at the start of the step, and
EXF's fields at the centres (Ta K, qa kg/kg, the 10 m wind, downward shortwave and longwave W/m², precip and runoff
m/s); S, Ta, ... runoff may be numbers. `p = i156_parameters(; Δt, ...)`, `pd = i156_dynamics(; Δt, ...)` for this
step's Δt. `after_dynamics(passes)` is called between 2 and 3 (the reference check reads the viscosities there),
`before_thermodynamics()` between 3 and 4.
"""
function seaice_step!(ice, f, out, g::DynamicsGrid, p::SeaIceParameters, pd::DynamicsParameters, exf::ExfParameters;
                      bufs, boundary = nothing, thermodynamics = true, after_dynamics = nothing,
                      before_thermodynamics = nothing)
    adv = g.adv
    relative_wind!(bufs.urel, bufs.vrel, f.uwind, f.vwind, f.uVel, f.vVel)
    exf_ocean_stress!(out.fu, out.fv, f.θ, f.Ta, f.qa, bufs.urel, bufs.vrel, f.swdown, f.lwdown, adv, exf;
                      work = bufs.stress)
    passes = dynamics_step!(ice.uIce, ice.vIce, bufs.w, ice.HEFF, ice.AREA, ice.HSNOW, f.uwind, f.vwind, f.eta,
                            f.uVel, f.vVel, g, pd; buf = bufs.buf, boundary, ocean_stress = (out.fu, out.fv))
    after_dynamics === nothing || after_dynamics(passes)
    advect_ice!(ice.HEFF, ice.AREA, ice.HSNOW, ice.uIce, ice.vIce, adv, pd.Δt; work = bufs.adv)
    before_thermodynamics === nothing || before_thermodynamics()
    if thermodynamics
        ice_thermodynamics!(ice.HEFF, ice.AREA, ice.HSNOW, ice.TICES, out.Qnet, out.Qsw, out.EmPmR, out.saltFlux,
                            f.θ, f.S, ice.uIce, ice.vIce, f.Ta, f.qa, f.uwind, f.vwind, f.swdown, f.lwdown,
                            f.precip, f.runoff, adv.maskC, p, exf; urel = bufs.urel, vrel = bufs.vrel,
                            cut = get(out, :cut, nothing))
    else
        ice_reg_ridge!(ice.HEFF, ice.AREA, ice.HSNOW, ice.TICES, p)
    end
    boundary === nothing || apply_boundary_ice!(ice.HEFF, ice.AREA, ice.HSNOW, adv, boundary)
    return passes
end
