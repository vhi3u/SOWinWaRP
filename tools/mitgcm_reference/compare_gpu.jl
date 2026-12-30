# ==============================================================================================================
# compare_gpu.jl -- the MITgcm sea-ice port on a GPU (stage 4c): the same code on the GPU against the CPU, and
# what it costs on a grid the size of our nest.
#
#     ./create_job.sh mitgcm_gpu gpu 1 V100 32G tools/mitgcm_reference/compare_gpu.jl && sbatch slurm_mitgcm_gpu.sh
#
# One V100, a few minutes; the log is out/mitgcm_gpu. Needs output/mitgcm_reference/obc/ (run_reference.jl,
# 2026-12-30), whose CPU port matches MITgcm (SCORE mitgcm_dyn obc PASS).
#
# PART A, GPU against CPU. The `obc` reference case (30 days, spherical grid, open west/east/north sides, sea-ice
# thermodynamics, MITgcm's own ocean velocity and sea level each step), stepped twice from the same inputs: once
# with Arrays (the CPU, exactly what compare_dyn.jl checks against MITgcm) and once with CuArrays. Once a day it
# compares uice, vice, heff, area, hsnow, theta, zeta and press over the ocean cells, and every step it compares
# the 4 LSR solves' iteration counts. The GPU's exp/log are not the CPU's to the last bit, so round-off differences
# are expected; a solve can then stop a sweep pair earlier or later, which moves velocities by up to ~1e-5 m/s.
#   SCORE mitgcm_gpu obc worst_rel=<x> field=<f> day=<d> solves_differ=<n> PASS|CHECK|FAIL
#   PASS worst_rel < 1e-4 (round-off and the odd solve that stopped a check earlier), CHECK < 1e-2, FAIL otherwise:
#   a real kernel bug shows on the first day at O(1).
#
# PART B, the cost. A grid the size of our 90-150E, 70-45S nest on B-SOSE's grid (360 x 315 here so that B-SOSE's
# 45 x 45 tiles divide it: 8 x 7 = 56 tiles, halo 1), a wavy coast in the south, open west/east/north sides,
# ice thinning northward, a 6 m/s easterly with eddies, a 0.05 m/s current. 3 days of 1200 s steps on the GPU,
# timed over the last day (the first spins the ice up from rest, with hundreds of sweeps a step), for the LSR with
# one work item per tile (lsr = :serial, 45 x 45: the first 4c kernel, 12.7 ms a sweep on 2026-12-30), a work
# group per tile (lsr = :group, the default, 45 x 45) and the same on 15 x 15 tiles (504 tiles: a fallback that
# leaves B-SOSE's layout). The two kernels do the same arithmetic, so on 45 x 45 they must agree exactly.
#   SCORE mitgcm_gpu_cost nest lsr=<k> tile=<t> ms_per_step=<t> sweeps_per_step=<n> us_per_sweep=<t>
# Read it against the ocean: about 180 ms of ocean steps per 1200 s of model time (2 years in 2.8 h).
#
# ENV  OUT (default output/mitgcm_reference), PARTS (default A,B)
# ==============================================================================================================

const COMPARE_DYN_LIBRARY = true                    # compare_dyn.jl: define, do not run
include(joinpath(@__DIR__, "compare_dyn.jl"))       # the module, mds readers, case_grids, read_boundaries, constants
using CUDA
using Printf

const PARTS = String.(split(get(ENV, "PARTS", "A,B"), ","))
devsync(x) = MITgcmSeaIce.KA.synchronize(MITgcmSeaIce.get_backend(x))

println("GPU: ", CUDA.functional() ? CUDA.name(CUDA.device()) : "none", "   CPU threads: ", Threads.nthreads())
CUDA.functional() || error("no working GPU: run this on a GPU node")

# obcs_apply_ts.F on the top level (north, east, west), wet cells only, on any device
function boundary_theta!(θ, θb, mask)
    for (θl, b, m) in ((view(θ, :, OBC.north), θb.north, view(mask, :, OBC.north)),
                       (view(θ, OBC.east, :), θb.east, view(mask, OBC.east, :)),
                       (view(θ, OBC.west, :), θb.west, view(mask, OBC.west, :)))
        θl .= ifelse.(m .> 0, b, θl)
    end
    return θ
end

# ── PART A ────────────────────────────────────────────────────────────────────────────────────────────────────
function setup_obc(A)
    name = "obc"
    dir = joinpath(OUT, name)
    inp(n) = read_input(dir, n)
    mask = Float64.(inp("bathy.bin") .< 0)
    _, g = case_grids(dir, name, mask)
    bice, θb = read_boundaries(dir)
    p = i156_parameters(; Δt = DT, Δz_surface = DZ, ρ₀ = RHO0, ρ_fresh = RHO_FRESH, c_ocean = CP)
    N = length(p.pdf)
    z() = zeros(size(mask))
    host = (; mask, Ta = inp("tair.bin"), qa = inp("qa.bin"), sw = inp("swdown.bin"), lw = inp("lwdown.bin"),
            uw = inp("uwind.bin"), vw = inp("vwind.bin"), pr = inp("precip.bin"), sst = inp("sst.bin"),
            AREA = inp("area0.bin"), HEFF = inp("heff0.bin"), HSNOW = inp("hsnow0.bin"),
            TICES = fill(ntuple(_ -> T_ICE0, N), size(mask)), uIce = z(), vIce = z(), θ = copy(inp("sst.bin")),
            Qnet = z(), Qsw = z(), EmPmR = z(), sflux = z(), work = (z(), z(), z()))
    d = on_device(host, A)
    gd = on_device(g, A)
    return (; d..., A, dir, g = gd, adv = gd.adv, w = DynamicsWorkspace(d.mask), buf = lsr_buffers(gd),
            bice = on_device(bice, A), θb = on_device(θb, A), p, pd = i156_dynamics(; Δt = DT, ρ₀ = RHO0),
            exf = ExfParameters(; ρ_fresh = RHO_FRESH))
end

# one step in seaice_model.F's order, as compare_dyn.jl does it, on whichever device `s` lives
function step_obc!(s, o)
    A = s.A
    passes = dynamics_step!(s.uIce, s.vIce, s.w, s.HEFF, s.AREA, s.HSNOW, s.uw, s.vw, A(o["ETAN"]), A(o["UVEL"]),
                            A(o["VVEL"]), s.g, s.pd; buf = s.buf, boundary = s.bice)
    advect_ice!(s.HEFF, s.AREA, s.HSNOW, s.uIce, s.vIce, s.adv, DT; work = s.work)
    ice_thermodynamics!(s.HEFF, s.AREA, s.HSNOW, s.TICES, s.Qnet, s.Qsw, s.EmPmR, s.sflux, s.θ, S0, s.uIce, s.vIce,
                        s.Ta, s.qa, s.uw, s.vw, s.sw, s.lw, s.pr, 0.0, s.mask, s.p, s.exf)
    s.θ .= ifelse.(s.mask .> 0, s.θ .+ DT .* ((.-s.Qnet) ./ (RHO0 * CP * DZ) .- (1 .- s.AREA) .* (s.θ .- s.sst) ./ TAU_RELAX), s.θ)
    apply_boundary_ice!(s.HEFF, s.AREA, s.HSNOW, s.adv, s.bice)
    boundary_theta!(s.θ, s.θb, s.mask)
    return passes
end

const GPU_FIELDS = ("uice", "vice", "heff", "area", "hsnow", "theta", "zeta", "press")
ice_fields(s) = (uice = s.uIce, vice = s.vIce, heff = s.HEFF, area = s.AREA, hsnow = s.HSNOW, theta = s.θ,
             zeta = s.w.zeta, press = s.w.press)

function part_a()
    dir = joinpath(OUT, "obc")
    isdir(dir) || return println("\nPART A: no $dir (run run_reference.jl first)")
    nsteps = round(Int, namelist_value(joinpath(dir, "data"), "nTimeSteps"))
    println("\n══ PART A: obc, $nsteps steps of $(DT) s, GPU against CPU ══")
    cpu, gpu = setup_obc(Array), setup_obc(CuArray)
    ocean = findall(>(0), cpu.mask)
    worst = Dict{String, Tuple{Float64, Float64}}()
    nsolve = 0; ndiff = 0; first_diff = nothing
    tc = tg = 0.0
    @printf("  %5s", "day"); foreach(f -> @printf(" %9s", f), GPU_FIELDS); println()
    for n in 1:nsteps
        o = read_mds(dir, "ocn", n - 1)
        t0 = time_ns(); pc = step_obc!(cpu, o); tc += (time_ns() - t0) / 1e6
        t0 = time_ns(); pg = step_obc!(gpu, o); devsync(gpu.HEFF); tg += (time_ns() - t0) / 1e6
        for (ip, (a, b)) in enumerate(zip(pc, pg)), (k, comp) in ((1, :u), (3, :v))
            nsolve += 1
            if a[k] != b[k]
                ndiff += 1
                first_diff === nothing && (first_diff = (n, ip, comp, Int(a[k]), Int(b[k])))
            end
        end
        n % round(Int, 86400 / DT) == 0 || continue
        day = n * DT / 86400
        fc, fg = ice_fields(cpu), ice_fields(gpu)
        @printf("  %5d", round(Int, day))
        for f in GPU_FIELDS
            C = getfield(fc, Symbol(f)); G = Array(getfield(fg, Symbol(f)))
            scale = maximum(abs, C[ocean])
            err = maximum(abs(G[I] - C[I]) for I in ocean)
            rel = scale > 0 ? err / scale : err
            (!haskey(worst, f) || rel > worst[f][1]) && (worst[f] = (rel, day))
            @printf(" %9.1e", rel)
        end
        println()
    end
    @printf("  LSR solves: %d of %d differ in iteration count%s\n", ndiff, nsolve, first_diff === nothing ? "" :
            @sprintf(" (first: step %d pass %d %s: CPU %d, GPU %d)", first_diff...))
    @printf("  time per step: CPU %.1f ms, GPU %.1f ms (this grid is 80 x 42 with 4 tiles: launch-bound, not a cost estimate)\n",
            tc / nsteps, tg / nsteps)
    wf = argmax(f -> worst[f][1], collect(keys(worst)))
    wv, wd = worst[wf]
    verdict = wv < 1e-4 ? "PASS" : wv < 1e-2 ? "CHECK" : "FAIL"
    @printf("SCORE mitgcm_gpu obc worst_rel=%.2e field=%s day=%.2f solves_differ=%d %s\n", wv, wf, wd, ndiff, verdict)
end

# ── PART B ────────────────────────────────────────────────────────────────────────────────────────────────────
const NEST_SIZE, NEST_DX = (360, 315), 9.3e3
const NEST_DAYS = 3

function setup_nest(A, tile)
    Nx, Ny = NEST_SIZE
    coast(i) = 12 + 8 * sin(2π * 3 * i / Nx) + 4 * sin(2π * 7 * i / Nx)
    mask = [j > coast(i) ? 1.0 : 0.0 for i in 1:Nx, j in 1:Ny]
    ob = OpenBoundaries(west = 1, east = Nx, north = Ny)
    adv = AdvectionGrid(mask, NEST_DX, NEST_DX; ob)
    g = DynamicsGrid(adv, -1.3e-4; tile, halo = (1, 1))
    p = i156_parameters(; Δt = DT, Δz_surface = DZ, ρ₀ = RHO0, ρ_fresh = RHO_FRESH, c_ocean = CP)
    N = length(p.pdf)
    heff = [mask[i, j] * max(0.0, 1.6 * (1 - j / 250)) for i in 1:Nx, j in 1:Ny]
    area = min.(heff ./ 0.6, 0.98) .* mask
    side(n, h) = (h = fill(h, n), a = fill(min(h / 0.6, 0.98), n), sn = fill(0.1h, n), u = fill(-0.05, n),
                  v = fill(0.02, n))
    bice = BoundaryIce(west = side(Ny, 0.5), east = side(Ny, 0.5), north = side(Nx, 0.0))
    z() = zeros(Nx, Ny)
    host = (; mask, HEFF = heff, AREA = area, HSNOW = 0.15 .* heff, TICES = fill(ntuple(_ -> T_ICE0, N), (Nx, Ny)),
            uIce = z(), vIce = z(), θ = fill(-1.85, Nx, Ny),
            uw = [-6.0 + 4 * sin(2π * 4 * j / Ny) * cos(2π * 3 * i / Nx) for i in 1:Nx, j in 1:Ny],
            vw = [3.0 * cos(2π * 5 * i / Nx) * sin(2π * 2 * j / Ny) for i in 1:Nx, j in 1:Ny],
            uVel = fill(0.05, Nx, Ny) .* mask, vVel = z(), eta = z(),
            Qnet = z(), Qsw = z(), EmPmR = z(), sflux = z(), work = (z(), z(), z()))
    d = on_device(host, A)
    gd = on_device(g, A)
    return (; d..., g = gd, adv = gd.adv, w = DynamicsWorkspace(d.mask), buf = lsr_buffers(gd),
            bice = on_device(bice, A), p, pd = i156_dynamics(; Δt = DT, ρ₀ = RHO0),
            exf = ExfParameters(; ρ_fresh = RHO_FRESH))
end

# NEST_DAYS of steps on the GPU; the times and sweeps of the LAST day (the first day spins the ice up from rest)
function time_nest(lsr, tile)
    s = setup_nest(CuArray, tile)
    nsteps = round(Int, NEST_DAYS * 86400 / DT)
    lastday = nsteps - round(Int, 86400 / DT)
    tdyn = tadv = tthm = 0.0; sweeps = 0; nlast = 0; twall = 0.0
    for n in 0:nsteps                                    # step 0 compiles, and is not counted
        t0 = time_ns()
        passes = dynamics_step!(s.uIce, s.vIce, s.w, s.HEFF, s.AREA, s.HSNOW, s.uw, s.vw, s.eta, s.uVel, s.vVel,
                                s.g, s.pd; buf = s.buf, boundary = s.bice, lsr)
        devsync(s.HEFF); t1 = time_ns()
        advect_ice!(s.HEFF, s.AREA, s.HSNOW, s.uIce, s.vIce, s.adv, DT; work = s.work)
        devsync(s.HEFF); t2 = time_ns()
        ice_thermodynamics!(s.HEFF, s.AREA, s.HSNOW, s.TICES, s.Qnet, s.Qsw, s.EmPmR, s.sflux, s.θ, S0, s.uIce,
                            s.vIce, 250.0, 5.0e-4, s.uw, s.vw, 0.0, 250.0, 1.0e-8, 0.0, s.mask, s.p, s.exf)
        apply_boundary_ice!(s.HEFF, s.AREA, s.HSNOW, s.adv, s.bice)
        devsync(s.HEFF); t3 = time_ns()
        n == 0 && continue
        twall += (t3 - t0) / 1e9
        n > lastday || continue
        nlast += 1
        tdyn += (t1 - t0) / 1e6; tadv += (t2 - t1) / 1e6; tthm += (t3 - t2) / 1e6
        sweeps += sum(round(Int, max(q[1], q[3])) for q in passes)   # u and v sweep together until both stop
    end
    return (; dyn = tdyn / nlast, adv = tadv / nlast, thm = tthm / nlast, sweeps = sweeps / nlast, twall,
            u = Array(s.uIce), h = Array(s.HEFF))
end

function part_b()
    Nx, Ny = NEST_SIZE
    println("\n══ PART B: the cost on a $(Nx) x $(Ny) nest grid, $(NEST_DAYS) days of $(DT) s steps on the GPU ══")
    println("  times and sweeps over the last day (the first spins the ice up from rest)")
    runs = [("one work item per tile", :serial, (45, 45)), ("work group per tile", :group, (45, 45)),
            ("work group per tile", :group, (15, 15))]
    res = Dict{Tuple{Symbol, Tuple{Int, Int}}, Any}()
    for (lbl, lsr, tile) in runs
        nt = (Nx ÷ tile[1]) * (Ny ÷ tile[2])
        r = time_nest(lsr, tile)
        res[(lsr, tile)] = r
        @printf("  %-24s %2d x %2d (%3d tiles): dynamics %8.1f ms  advection %5.1f  thermodynamics %5.1f  per step; %5.1f sweeps/step, %8.1f us/sweep; %d days in %.0f s\n",
                lbl, tile..., nt, r.dyn, r.adv, r.thm, r.sweeps, 1e3 * r.dyn / max(r.sweeps, 1), NEST_DAYS, r.twall)
        flush(stdout)
    end
    a, b = res[(:serial, (45, 45))], res[(:group, (45, 45))]
    du = maximum(abs, a.u .- b.u) / maximum(abs, a.u); dh = maximum(abs, a.h .- b.h) / maximum(abs, a.h)
    @printf("  the two kernels on 45 x 45 after %d days: relative difference uice %.1e, heff %.1e (same arithmetic: expect 0)\n",
            NEST_DAYS, du, dh)
    for ((lsr, tile), r) in sort(collect(res); by = x -> (x[1][1], -x[1][2][1]))
        @printf("SCORE mitgcm_gpu_cost nest lsr=%s tile=%dx%d ms_per_step=%.1f sweeps_per_step=%.1f us_per_sweep=%.1f\n",
                lsr, tile..., r.dyn + r.adv + r.thm, r.sweeps, 1e3 * r.dyn / max(r.sweeps, 1))
    end
end

"A" in PARTS && part_a()
"B" in PARTS && part_b()
