# ==============================================================================================
# compare_bathymetry.jl -- the depth a run actually used against B-SOSE i156's raw `Depth`.
#
#     julia --project=. tools/compare_bathymetry.jl [RUN]          (default cpl_snowin)
#
# WHY. The run scripts build their seafloor from B-SOSE's grid.nc, but NOT one cell to one cell:
#   - longitudes match (B-SOSE's XC are the nest's 1/6° centres), latitudes do not: B-SOSE's rows are Mercator-like,
#     0.057° at 70S to 0.117° at 45S, so each 1/6° nest row gathers 1-3 B-SOSE rows;
#   - a nest cell is ocean when at least half its area is wet in B-SOSE, at the mean depth of the wet part, >= 10 m;
#   - only ocean connected to the open sides is kept, and dead-end pockets are filled (fill_dead_end_pockets!);
#   - Oceananigans' PartialCellBottom (minimum fraction 0.2) deepens a bottom cell thinner than 0.2 Δz to 0.2 Δz,
#     and the written bottom_height is that adjusted height (partial_cell_bottom.jl, 0.118.3);
#   - NumericalEarth's nest blends the seafloor toward the parent's near the open sides.
# This tool shows the run's bottom_height against the raw field and splits the difference into those steps.
#
# READS: the run's bottom_height (and λ_caa, φ_aca) from <RUN>_surface.nc (the child grid the run stepped);
#        BSOSE_DIR/grid.nc: XC, YC, Depth (XG/YG are corrupt in i156 and are not read).
# WRITES: OUTDIR/<RUN>/<RUN>_bathymetry_vs_bsose.png
#   row 1: run depth | B-SOSE raw Depth on its own rows | run - B-SOSE (wet-area mean depth over the nest cell)
#   row 2: land/sea agreement (run against B-SOSE's wet fraction) | run - rebuild (the run script's rule + partial
#          cells: what is left is NumericalEarth's open-side blend) | scatter run vs B-SOSE mean depth, 1:1 line
# ENV: DIR (run files, .), OUTDIR (plots), BSOSE_DIR (PACE data dir), DMAX (6000 m), DDIFF (200 m), DBLEND (50 m)
# ==============================================================================================

using NCDatasets, CairoMakie, Printf, Statistics

@isdefined(run_file) || include(joinpath(@__DIR__, "..", "src", "run_registry.jl"))

const RUN       = isempty(ARGS) ? "cpl_snowin" : ARGS[1]
const DIR       = get(ENV, "DIR", ".")
const OUTDIR    = get(ENV, "OUTDIR", "plots")
const BSOSE_DIR = get(ENV, "BSOSE_DIR", "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
const DMAX      = parse(Float64, get(ENV, "DMAX", "6000"))
const DDIFF     = parse(Float64, get(ENV, "DDIFF", "200"))
const DBLEND    = parse(Float64, get(ENV, "DBLEND", "50"))

# The run scripts' grid (examples/cpl_snowin.jl): 1/6° over 90-150E, 70-45S, B-SOSE's 52 levels
const λ₁, λ₂, φ₁, φ₂, SCALING = 90.0, 150.0, -70.0, -45.0, 6
const BSOSE_DRF = [4.2, 5.0, 5.9, 6.9, 8.5, 9.5, 10.0, 10.0, 10.0, 10.0,
                   10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 13.0, 17.0, 20.0, 20.0,
                   20.0, 20.0, 20.0, 20.0, 22.0, 30.0, 38.0, 45.0, 50.0, 50.0,
                   53.0, 72.0, 100.0, 100.0, 100.0, 100.0, 100.0, 150.0, 200.0, 200.0,
                   200.0, 220.0, 300.0, 380.0, 400.0, 400.0, 400.0, 400.0, 400.0, 400.0,
                   400.0, 400.0]
const EPS = 0.2                                     # PartialCellBottom minimum_fractional_cell_height

g(x) = Float64.(coalesce.(x, NaN))

# ── the run ───────────────────────────────────────────────────────────────────────────────────
path = run_file(RUN, "surface"; dir = DIR)
isfile(path) || error("$path not found; set DIR to the run directory")
ds = NCDataset(path)
λ, φ = g(ds["λ_caa"][:]), g(ds["φ_aca"][:])
zb_run = g(ds["bottom_height"][:, :])
close(ds)
Nx, Ny = length(λ), length(φ)
(Nx, Ny) == (Int(SCALING * (λ₂ - λ₁)), Int(SCALING * (φ₂ - φ₁))) ||
    error("$RUN is $(Nx)x$(Ny), not the 1/6° 90-150E 70-45S grid this tool rebuilds")
zb_run[.!isfinite.(zb_run)] .= 0.0
D_run = max.(-zb_run, 0.0)
wet_run = zb_run .< 0

# ── B-SOSE raw ────────────────────────────────────────────────────────────────────────────────
gpath = joinpath(BSOSE_DIR, "grid.nc")
isfile(gpath) || error("$gpath not found; set BSOSE_DIR")
gd = NCDataset(gpath)
X = Float64.(gd["XC"][:, 1]); Y = Float64.(gd["YC"][1, :])
D = Float64.(coalesce.(gd["Depth"][:, :], 0.0))
close(gd)
ib = findall(x -> λ₁ < x < λ₂, X)
jb = findall(y -> φ₁ < y < φ₂, Y)
length(ib) == Nx || error("grid.nc has $(length(ib)) longitudes in 90-150E, the run $Nx")
@printf("longitudes: max |XC - run λ| = %.2e°  (one B-SOSE column per run column)\n", maximum(abs.(X[ib] .- λ)))
dy = diff(Y[jb])
@printf("B-SOSE rows in 70-45S: %d (run %d); row spacing %.3f° at 70S to %.3f° at 45S (run %.3f°)\n",
        length(jb), Ny, first(dy), last(dy), 1 / SCALING)

# ── aggregation onto the run's cells, as bsose_bottom_height in the run script ────────────────
edges = vcat(1.5Y[1] - 0.5Y[2], (Y[1:end-1] .+ Y[2:end]) ./ 2, 1.5Y[end] - 0.5Y[end-1])
Arow = diff(edges) .* cosd.(Y)
area, wetA, vol = zeros(Nx, Ny), zeros(Nx, Ny), zeros(Nx, Ny)
nrows = zeros(Int, Ny)
for j0 in eachindex(Y), i0 in ib
    i = floor(Int, (X[i0] - λ₁) * SCALING) + 1
    j = floor(Int, (Y[j0] - φ₁) * SCALING) + 1
    1 <= j <= Ny || continue
    i == 1 && (nrows[j] += 1)
    area[i, j] += Arow[j0]
    D[i0, j0] > 0 && (wetA[i, j] += Arow[j0]; vol[i, j] += Arow[j0] * D[i0, j0])
end
wetfrac = wetA ./ area
D_mean = [wetA[i, j] > 0 ? vol[i, j] / wetA[i, j] : 0.0 for i in 1:Nx, j in 1:Ny]   # wet-area mean depth
@printf("B-SOSE rows per run row: %d-%d (mean %.2f)\n", extrema(nrows)..., mean(nrows))

# the run script's rule, step by step
half = wetfrac .>= 0.5
zb1 = [half[i, j] ? -max(D_mean[i, j], 10.0) : 0.0 for i in 1:Nx, j in 1:Ny]
n_shallow = count(half .& (D_mean .< 10))
reached = falses(Nx, Ny)
queue = [(i, j) for i in 1:Nx, j in 1:Ny if (i == 1 || i == Nx || j == Ny) && zb1[i, j] < 0]
foreach(c -> reached[c...] = true, queue)
while !isempty(queue)
    i, j = pop!(queue)
    for (a, b) in ((i-1, j), (i+1, j), (i, j-1), (i, j+1))
        (1 <= a <= Nx && 1 <= b <= Ny && !reached[a, b] && zb1[a, b] < 0) || continue
        reached[a, b] = true
        push!(queue, (a, b))
    end
end
n_disconnected = count((zb1 .< 0) .& .!reached)
zb2 = copy(zb1); zb2[.!reached] .= 0.0
n_pockets = 0
while true
    land(i, j) = 1 <= i <= Nx && 1 <= j <= Ny && zb2[i, j] >= 0
    pockets = [(i, j) for i in 1:Nx, j in 1:Ny
               if zb2[i, j] < 0 && count((land(i-1, j), land(i+1, j), land(i, j-1), land(i, j+1))) >= 3]
    isempty(pockets) && break
    foreach(c -> zb2[c...] = 0, pockets)
    global n_pockets += length(pockets)
end
# PartialCellBottom: a bottom cell thinner than EPS Δz is deepened to EPS Δz (Oceananigans 0.118.3)
zf = reverse(-vcat(0.0, cumsum(BSOSE_DRF)))          # faces, bottom to top
function partial_cell(h)
    h >= 0 && return h
    h = max(h, zf[1])
    for k in 1:length(zf)-1
        z⁻, z⁺ = zf[k], zf[k+1]
        z⁻ <= h < z⁺ && return min(z⁺ - EPS * (z⁺ - z⁻), h)
    end
    return h
end
zb3 = partial_cell.(zb2)
n_partial = count(abs.(zb3 .- zb2) .> 1e-6)

# ── attribution ───────────────────────────────────────────────────────────────────────────────
resid = zb_run .- zb3                                # what the rebuild does not explain
dist_side = [min(i - 1, Nx - i, Ny - j) for i in 1:Nx, j in 1:Ny]   # cells from the nearest open side (W, E, N)
bad = abs.(resid) .> 0.5
println()
@printf("wet columns: run %d, rebuild %d; B-SOSE wet area as nest cells %.0f\n", count(wet_run), count(zb3 .< 0), sum(wetfrac))
@printf("steps from B-SOSE to the run (cells changed):\n")
@printf("  coast cells B-SOSE splits (0 < wet fraction < 1):         %6d   (%d of them made land by the half rule)\n",
        count(0 .< wetfrac .< 1), count(0 .< wetfrac .< 0.5))
@printf("  deepened to the 10 m minimum:                             %6d\n", n_shallow)
@printf("  ocean not connected to an open side, made land:          %6d\n", n_disconnected)
@printf("  dead-end pockets filled:                                  %6d\n", n_pockets)
@printf("  partial cells deepened to 0.2 Δz:                         %6d   (max %.1f m)\n", n_partial, maximum(abs.(zb3 .- zb2)))
@printf("run - rebuild (NumericalEarth's open-side blend, or anything else): %d cells over 0.5 m\n", count(bad))
if any(bad)
    @printf("  of those, within 3 / 10 / 20 cells of an open side: %d / %d / %d; farthest %d cells in\n",
            count(bad .& (dist_side .< 3)), count(bad .& (dist_side .< 10)), count(bad .& (dist_side .< 20)),
            maximum(dist_side[bad]))
    @printf("  |run - rebuild| mean %.1f m, max %.1f m; land/sea flips %d\n",
            mean(abs.(resid[bad])), maximum(abs.(resid)), count(wet_run .!= (zb3 .< 0)))
end
both = wet_run .& (wetA .> 0)
Δ = D_run[both] .- D_mean[both]
@printf("run - B-SOSE wet-area mean depth over shared wet cells: mean %+.1f m, median |Δ| %.1f m, |Δ|>10 m %d, >10%% %d of %d\n",
        mean(Δ), median(abs.(Δ)), count(abs.(Δ) .> 10), count(abs.(Δ) .> 0.1 .* D_mean[both]), length(Δ))

# ── figure ────────────────────────────────────────────────────────────────────────────────────
nanland(A, wet) = ifelse.(wet, A, NaN)
landsea = fill(NaN, Nx, Ny)                              # 1 both wet, 2 run wet/B-SOSE part land, 3 run land/B-SOSE part wet
landsea[wet_run .& (wetfrac .>= 0.999)] .= 1
landsea[wet_run .& (wetfrac .< 0.999)] .= 2
landsea[.!wet_run .& (wetfrac .> 0)] .= 3

fig = Figure(size = (1800, 1000))
lims = (λ₁, λ₂, φ₁, φ₂)
ax1 = Axis(fig[1, 1], title = "$RUN bottom_height (m)", limits = lims)
hm1 = heatmap!(ax1, λ, φ, nanland(D_run, wet_run), colormap = :deep, colorrange = (0, DMAX))
Colorbar(fig[1, 2], hm1)
ax2 = Axis(fig[1, 3], title = "B-SOSE i156 Depth, raw ($(length(jb)) rows)", limits = lims)
Dr = D[ib, jb]
heatmap!(ax2, X[ib], Y[jb], ifelse.(Dr .> 0, Dr, NaN), colormap = :deep, colorrange = (0, DMAX))
ax3 = Axis(fig[1, 4], title = "run − B-SOSE wet-area mean depth (m)", limits = lims)
hm3 = heatmap!(ax3, λ, φ, ifelse.(both, D_run .- D_mean, NaN), colormap = :balance, colorrange = (-DDIFF, DDIFF))
Colorbar(fig[1, 5], hm3)
ax4 = Axis(fig[2, 1], title = "land/sea: dark both wet, orange run wet/B-SOSE part land, red run land/B-SOSE wet",
           limits = lims, titlesize = 11)
heatmap!(ax4, λ, φ, landsea, colormap = cgrad([:gray30, :orange, :red], 3, categorical = true), colorrange = (0.5, 3.5))
ax5 = Axis(fig[2, 3], title = "run − rebuild (rule + partial cells): open-side blend (m)", limits = lims)
hm5 = heatmap!(ax5, λ, φ, ifelse.(wet_run .| (zb3 .< 0), resid, NaN), colormap = :balance, colorrange = (-DBLEND, DBLEND))
Colorbar(fig[2, 5], hm5)
ax6 = Axis(fig[2, 4], title = "run vs B-SOSE mean depth, shared wet cells", xlabel = "B-SOSE (m)", ylabel = "run (m)",
           aspect = 1)
scatter!(ax6, D_mean[both], D_run[both], markersize = 2, color = (:black, 0.3))
lines!(ax6, [0, DMAX], [0, DMAX], color = :red)
out = joinpath(OUTDIR, RUN); mkpath(out)
file = joinpath(out, "$(RUN)_bathymetry_vs_bsose.png")
save(file, fig)
@info "wrote $file"
