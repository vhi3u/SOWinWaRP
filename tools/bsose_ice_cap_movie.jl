# ==============================================================================================
# bsose_ice_cap_movie.jl -- is B-SOSE i156's ice thickness capped at 3 m, where, and for how long?
#
#     julia --project=. tools/bsose_ice_cap_movie.jl 2014
#     REGION=circumpolar julia --project=. tools/bsose_ice_cap_movie.jl 2014
#
# WHY. i156's SIheff never exceeds 3.000000 m (every 5-day record of 2014, every month of 2013-2024), with ~3x more
# cells per 10 cm just below 3 m than at 2.5-2.9 m: a ceiling, not a tail (tools/ice_pile.jl). Our MITgcm port piles
# ice in coastal corners (96-97E, 103E) where B-SOSE sits at 2.8-3.0 m. Does the ceiling bind all year, in the same
# cells, and outside our box too?
#
# HOW. B-SOSE's 5-day SIheff for one year (SIheff_bsoseI156_<YEAR>_5day.nc), one frame per record. "At the cap" means
# SIheff >= CAP - TOL. Land from grid.nc's Depth (SIheff is 0 there, not NaN).
#
# FRAMES (mp4, one per 5-day record)
#   map        SIheff 0-CAP m; cells at the cap in magenta; land grey, open water white
#   histogram  SIheff above 0.5 m in 5 cm bins (pseudo-log counts), a line at CAP: a wall there is a cap
#   time       the year's max SIheff, and the number of cells at the cap and in [2.9 m, CAP - TOL), a marker at the frame
# WRITES (OUTDIR, default plots/bsose/)
#   bsose_ice_cap_<REGION>_<YEAR>.mp4
#   bsose_ice_cap_<REGION>_<YEAR>_fraction.png   the fraction of the year each cell spent at the cap
# PRINTS the year's cap statistics, the monthly mean count at the cap, and the TOP cells by time at the cap
# ENV: REGION (box | circumpolar; box = our nest, 90-150E, 70-45S), SOUTH_OF (circumpolar: rows south of this, -50),
#      CAP (3.0), TOL (0.01), FPS (6), TOP (15), OUTDIR, BSOSE_DIR
# ==============================================================================================

using NCDatasets, CairoMakie, Dates, Printf, Statistics

ENV["HDF5_USE_FILE_LOCKING"] = "FALSE"

YEAR      = parse(Int, isempty(ARGS) ? get(ENV, "YEAR", "2014") : ARGS[1])
REGION    = get(ENV, "REGION", "box")
SOUTH_OF  = parse(Float64, get(ENV, "SOUTH_OF", "-50"))
CAP       = parse(Float64, get(ENV, "CAP", "3.0"))
TOL       = parse(Float64, get(ENV, "TOL", "0.01"))
FPS       = parse(Int, get(ENV, "FPS", "6"))
TOP       = parse(Int, get(ENV, "TOP", "15"))
OUTDIR    = get(ENV, "OUTDIR", joinpath("plots", "bsose"))
BSOSE_DIR = get(ENV, "BSOSE_DIR", "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
REGION in ("box", "circumpolar") || error("REGION is box or circumpolar, not $REGION")

g(A) = Float64.(coalesce.(A, NaN))
z(A) = replace(A, NaN => 0.0)

# ── B-SOSE's year, the region's cells ────────────────────────────────────────────────────────
function bfile(token, y)
    want = lowercase("$(token)_bsoseI156_$(y)_5day.nc")
    hits = filter(f -> lowercase(f) == want, readdir(BSOSE_DIR))
    isempty(hits) ? error("no $want in $BSOSE_DIR") : joinpath(BSOSE_DIR, first(hits))
end
path = bfile("SIheff", YEAR)
ds = NCDataset(path)
xc = g(ds["XC"][:]); yc = g(ds["YC"][:])
xc = ndims(xc) == 1 ? xc : xc[:, 1]; yc = ndims(yc) == 1 ? yc : yc[1, :]
Ir, Jr = REGION == "box" ? (findall(x -> 90 <= x <= 150, xc), findall(y -> -70 <= y <= -45, yc)) :
                           (collect(eachindex(xc)), findall(<=(SOUTH_OF), yc))
λ, φ = xc[Ir], yc[Jr]
Nx, Ny = length(Ir), length(Jr)
v = ds[first(k for k in ("SIheff", "SIHeff", "SIHEFF") if haskey(ds, k))]
stamps = DateTime.(ds["time"][:]); Nt = length(stamps)
H = Array{Float32}(undef, Nx, Ny, Nt)                 # box 31 MB, circumpolar ~110 MB: fine on the login node
for n in 1:Nt
    H[:, :, n] = Float32.(z(g(v[Ir, Jr, n])))
end
close(ds)
land = NCDataset(joinpath(BSOSE_DIR, "grid.nc")) do d
    D = g(d["Depth"][:, :])
    size(D) == (length(xc), length(yc)) || error("grid.nc Depth $(size(D)) against SIheff's XC×YC ($(length(xc)), $(length(yc)))")
    maximum(abs.(g(d["YC"][1, Jr]) .- φ)) < 1e-3 || error("grid.nc's rows are not SIheff's")
    z(D[Ir, Jr]) .<= 0
end
coastal = [!land[i, j] && any(land[clamp(i + a, 1, Nx), clamp(j + b, 1, Ny)] for a in -1:1, b in -1:1) for i in 1:Nx, j in 1:Ny]
@info @sprintf("B-SOSE %d: %d 5-day records %s to %s, %s, %d x %d cells (%d land), max SIheff %.6f m",
               YEAR, Nt, Date(stamps[1]), Date(stamps[end]), REGION, Nx, Ny, count(land), maximum(H))

# ── statistics per record ────────────────────────────────────────────────────────────────────
atcap = H .>= CAP - TOL
ncap  = [count(@view atcap[:, :, n]) for n in 1:Nt]
nnear = [count(x -> 2.9 <= x < CAP - TOL, @view H[:, :, n]) for n in 1:Nt]
hmax  = [maximum(@view H[:, :, n]) for n in 1:Nt]
nice  = [count(x -> x > 0.5, @view H[:, :, n]) for n in 1:Nt]
edges = 0.5:0.05:(CAP + 0.25)
mids  = collect(edges[1:end-1] .+ step(edges) / 2)
histo(n) = [count(x -> edges[k] <= x < edges[k+1], @view H[:, :, n]) for k in 1:length(edges)-1]
frac  = dropdims(sum(atcap; dims = 3); dims = 3) ./ Nt
doy   = [Dates.value(Date(t) - Date(YEAR, 1, 1)) + 1 for t in stamps]

rule = "="^110
println("\n", rule, "\nB-SOSE i156 SIheff $YEAR, $REGION: the cap at $(CAP) m (at the cap: >= $(CAP - TOL) m)\n", rule)
all_ice = filter(>(0), vec(H))
@printf("  max over the year %.6f m; above CAP: %d cell-records; at the cap: %d cell-records in %d of %d records\n",
        maximum(H), count(>(CAP + 1e-4), all_ice), sum(ncap), count(>(0), ncap), Nt)
@printf("  cell-records per 10 cm: 2.0-2.5 m %.0f, 2.5-2.9 m %.0f, 2.9-%.2f m %.0f  (a cap shows as a jump in the last)\n",
        count(x -> 2 <= x < 2.5, all_ice) / 5, count(x -> 2.5 <= x < 2.9, all_ice) / 4,
        CAP, count(x -> 2.9 <= x <= CAP + 1e-4, all_ice) / ((CAP - 2.9) * 10))
@printf("  cells ever at the cap %d (%d coastal); at the cap in more than half the records %d (%d coastal)\n",
        count(>(0), frac), count((frac .> 0) .& coastal), count(>(0.5), frac), count((frac .> 0.5) .& coastal))
println("\n  month | mean cells at the cap | mean cells 2.9 m to cap | mean max SIheff")
for m in 1:12
    k = findall(t -> month(t) == m, stamps)
    isempty(k) && continue
    @printf("  %5s | %21.1f | %23.1f | %15.3f\n", monthabbr(m), mean(ncap[k]), mean(nnear[k]), mean(hmax[k]))
end
println("\n  TOP $TOP cells by the fraction of the year at the cap (one per 3x3 neighbourhood)")
@printf("  %8s %7s %-7s %5s %5s | %9s %-10s %-10s\n", "lon", "lat", "", "i", "j", "fraction", "first", "last")
taken = falses(Nx, Ny); shown = 0
for k in sortperm(vec(frac); rev = true)
    shown >= TOP && break
    i, j = Tuple(CartesianIndices(frac)[k])
    frac[i, j] == 0 && break
    taken[i, j] && continue
    taken[max(1, i - 1):min(Nx, i + 1), max(1, j - 1):min(Ny, j + 1)] .= true
    r = findall(@view atcap[i, j, :])
    @printf("  %7.2fE %6.2fS %-7s %5d %5d | %9.2f %-10s %-10s\n", λ[i], -φ[j], coastal[i, j] ? "coast" : "open",
            Ir[i], Jr[j], frac[i, j], Date(stamps[first(r)]), Date(stamps[last(r)]))
    global shown += 1
end
println()

# ── the fraction map ─────────────────────────────────────────────────────────────────────────
mkpath(OUTDIR)
wide = REGION == "circumpolar"
mapsize = wide ? (1800, 420) : (1000, 560)
F = copy(frac); F[land] .= NaN; F[(frac .== 0) .& .!land] .= -1
fig = Figure(size = mapsize, fontsize = 13)
ax = Axis(fig[1, 1]; title = @sprintf("B-SOSE i156 %d: fraction of the 5-day records with SIheff >= %.2f m", YEAR, CAP - TOL),
          xlabel = "longitude (°E)", ylabel = "latitude")
hm = heatmap!(ax, λ, φ, F; colormap = :plasma, colorrange = (1 / Nt, 1), lowclip = :white, nan_color = :grey70)
Colorbar(fig[1, 2], hm; label = "fraction of the year")
out = joinpath(OUTDIR, "bsose_ice_cap_$(REGION)_$(YEAR)_fraction.png"); save(out, fig); @info "wrote $out"

# ── the movie ────────────────────────────────────────────────────────────────────────────────
n_obs = Observable(1)
Hmap  = @lift (M = Float64.(H[:, :, $n_obs]); M[land] .= NaN; M)
Cmap  = @lift (M = fill(NaN, Nx, Ny); M[atcap[:, :, $n_obs]] .= 1.0; M)
Hist  = @lift histo($n_obs)
Tnow  = @lift [doy[$n_obs]]
ttl = @lift @sprintf("B-SOSE i156 SIheff, 5-day record ending %s: max %.3f m, %d cells at the cap (magenta)",
                       Date(stamps[$n_obs]), hmax[$n_obs], ncap[$n_obs])

fig = Figure(size = wide ? (1800, 900) : (1500, 800), fontsize = 13)
Label(fig[0, 1:2], ttl; font = :bold, fontsize = 15)
axm = Axis(fig[1, 1:2]; xlabel = "longitude (°E)", ylabel = "latitude")
hm = heatmap!(axm, λ, φ, Hmap; colormap = :viridis, colorrange = (0.01, CAP), lowclip = :white, nan_color = :grey70)
heatmap!(axm, λ, φ, Cmap; colormap = [:magenta, :magenta], colorrange = (0, 1), nan_color = :transparent)
Colorbar(fig[1, 3], hm; label = "SIheff (m)")
axh = Axis(fig[2, 1]; xlabel = "SIheff (m)", ylabel = "cells per 5 cm bin", yscale = Makie.pseudolog10,
           title = "thickness above 0.5 m: a wall at the line is a cap")
barplot!(axh, mids, Hist; width = step(edges), color = [m >= CAP - TOL ? :magenta : :steelblue for m in mids], gap = 0)
vlines!(axh, [CAP]; color = :black, linestyle = :dash)
xlims!(axh, first(edges), last(edges))
ylims!(axh, 0, 1.2 * maximum(maximum(histo(n)) for n in 1:Nt))
gt = fig[2, 2] = GridLayout()
axt1 = Axis(gt[1, 1]; ylabel = "max SIheff (m)", xticklabelsvisible = false)
lines!(axt1, doy, hmax; color = :black)
hlines!(axt1, [CAP]; color = :magenta, linestyle = :dash)
vlines!(axt1, Tnow; color = :red)
axt2 = Axis(gt[2, 1]; ylabel = "cells", xlabel = "day of $YEAR")
lines!(axt2, doy, ncap; color = :magenta, label = "at the cap")
lines!(axt2, doy, nnear; color = :steelblue, label = @sprintf("2.9 to %.2f m", CAP - TOL))
vlines!(axt2, Tnow; color = :red)
axislegend(axt2; position = :lt)
linkxaxes!(axt1, axt2)
rowsize!(fig.layout, 1, Relative(wide ? 0.45 : 0.6))

out = joinpath(OUTDIR, "bsose_ice_cap_$(REGION)_$(YEAR).mp4")
record(fig, out, 1:Nt; framerate = FPS) do n
    n_obs[] = n
end
@info "wrote $out ($Nt frames)"
