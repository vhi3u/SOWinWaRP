# nsidc_climatology.jl -- NSIDC on its own: how unusual were our years in our sector? (login node)
#
#     julia --project=. tools/nsidc_climatology.jl                 # sector 90-150E, south of 45S
#     YEARS=2014,2015,2016,2022,2023 julia --project=. tools/nsidc_climatology.jl
#
# DATA. The monthly NOAA/NSIDC CDR v6 files (G02202, 25 km), 1979 to 2024, in NSIDC_DIR (default $BSOSE_DIR/nsidc):
#     YEARS=1979-2024 julia tools/download_nsidc.jl        # ~280 MB, public, no login; files already there are skipped
# Months that are missing (the Dec 1987 - Jan 1988 gap, or not downloaded) are left out of the climatology and said so.
#
# WHAT. Sea-ice extent (cells with ℵ ≥ 0.15) in the sector, 10³ km², every month. The
# climatology is the mean and standard deviation over CLIM years for each calendar month.
#
# PRINTS, for every month of the highlighted YEARS: extent, the climatology, the anomaly, the anomaly in σ, and its rank
# among all years of the record for that calendar month (1 = most ice).
# WRITES OUTDIR/nsidc_climatology.png: (top) the seasonal cycle, climatology ± 1σ and ± 2σ, each highlighted year on
# top; (bottom) the monthly extent anomaly 1979-2024, the highlighted years shaded.
#
# ENV  NSIDC_DIR, OUTDIR (plots), LON_W (90), LON_E (150), LAT_N (-45), YEARS (2014,2015,2016),
#      CLIM (default 1981-2010 if downloaded, else every year there)

using NCDatasets, CairoMakie, Printf, Statistics, Dates

const BSOSE_DIR = get(ENV, "BSOSE_DIR", "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
const NSIDC_DIR = get(ENV, "NSIDC_DIR", joinpath(BSOSE_DIR, "nsidc"))
const OUTDIR    = get(ENV, "OUTDIR", "plots")
const LON_W, LON_E = parse(Float64, get(ENV, "LON_W", "90")), parse(Float64, get(ENV, "LON_E", "150"))
const LAT_N     = parse(Float64, get(ENV, "LAT_N", "-45"))
const YEARS     = parse.(Int, split(get(ENV, "YEARS", "2014,2015,2016"), ','))
const EDGE      = 0.15
mkpath(OUTDIR)
f64(A) = Float64.(coalesce.(A, NaN))

# NSIDC's grid, EPSG:3412 (as tools/compare_nsidc.jl): the map scale k for the cell areas
const A_E, INV_F = 6378273.0, 298.279411123064
const ECC = sqrt(2 / INV_F - 1 / INV_F^2)
tsnyder(φ) = tan(π / 4 - φ / 2) / ((1 - ECC * sin(φ)) / (1 + ECC * sin(φ)))^(ECC / 2)
msnyder(φ) = cos(φ) / sqrt(1 - ECC^2 * sin(φ)^2)
mapscale(lat) = (φ = deg2rad(-lat); A_E * msnyder(deg2rad(70.0)) * tsnyder(φ) / tsnyder(deg2rad(70.0)) / (A_E * msnyder(φ)))

anc_path = joinpath(NSIDC_DIR, "G02202-ancillary-pss25-v06r00.nc")
isfile(anc_path) || error("no $anc_path: run tools/download_nsidc.jl first")
glat, glon, surface, DX = NCDataset(anc_path) do a
    f64(a["latitude"][:, :]), mod.(f64(a["longitude"][:, :]), 360), Int.(coalesce.(a["surface_type"][:, :], 0)), Float64(a["x"][2] - a["x"][1])
end
sector = (surface .== 50) .& (LON_W .<= glon .<= LON_E) .& (glat .<= LAT_N)
cell_area = [sector[c] ? DX^2 / mapscale(glat[c])^2 / 1e9 : 0.0 for c in CartesianIndices(glat)]   # 10³ km²

files = Dict{Tuple{Int,Int},String}()
for f in readdir(NSIDC_DIR)
    m = match(r"^sic_pss25_(\d{4})(\d{2})_.*\.nc$", f)
    m === nothing || (files[(parse(Int, m[1]), parse(Int, m[2]))] = joinpath(NSIDC_DIR, f))
end
isempty(files) && error("no monthly NSIDC files (sic_pss25_YYYYMM_*.nc) in $NSIDC_DIR")
extent = Dict{Tuple{Int,Int},Float64}()
for (k, p) in files
    c = NCDataset(d -> f64(d["cdr_seaice_conc_monthly"][:, :, 1]), p)
    ok = sector .& (c .>= 0) .& (c .<= 1)
    extent[k] = sum(cell_area[ok .& (c .>= EDGE)])
end
yrs = sort(unique(first.(keys(files))))
# The climatology: CLIM if given; else 1981-2010 if those years are there; else every year downloaded (with a warning).
const CLIM = if haskey(ENV, "CLIM")
    let c = split(ENV["CLIM"], '-'); parse(Int, c[1]):parse(Int, c[2]) end
elseif all(y -> y in yrs, 1981:2010)
    1981:2010
else
    @warn "1981-2010 not all downloaded: the climatology is every year there, $(first(yrs))-$(last(yrs)), the highlighted years included"
    first(yrs):last(yrs)
end
missing_clim = [(y, m) for y in CLIM, m in 1:12 if !haskey(extent, (y, m))]
isempty(missing_clim) || @warn "$(length(missing_clim)) climatology months missing (e.g. $(first(missing_clim))): left out. " *
                               "YEARS=$(first(CLIM))-$(last(CLIM)) julia tools/download_nsidc.jl fetches them"
μ = [mean([extent[(y, m)] for y in CLIM if haskey(extent, (y, m))]) for m in 1:12]
σ = [std([extent[(y, m)] for y in CLIM if haskey(extent, (y, m))]) for m in 1:12]
rank(y, m) = (v = [extent[(yy, m)] for yy in yrs if haskey(extent, (yy, m))]; (count(>(extent[(y, m)]), v) + 1, length(v)))

println("\nNSIDC CDR v6, sea-ice extent (ℵ ≥ 0.15), $(LON_W)-$(LON_E)E south of $(-LAT_N)S, 10³ km²; climatology $(first(CLIM))-$(last(CLIM))")
@printf("  %-8s %8s %8s %8s %6s %8s\n", "month", "extent", "clim", "anom", "σ", "rank")
for y in YEARS, m in 1:12
    haskey(extent, (y, m)) || continue
    r, n = rank(y, m)
    @printf("  %d-%02d  %8.0f %8.0f %+8.0f %+6.1f %5d/%d\n", y, m, extent[(y, m)], μ[m], extent[(y, m)] - μ[m],
            (extent[(y, m)] - μ[m]) / σ[m], r, n)
end

fig = Figure(size = (1100, 820))
Label(fig[0, 1], "NSIDC sea-ice extent, $(Int(LON_W))-$(Int(LON_E))E south of $(Int(-LAT_N))S", fontsize = 18, font = :bold)
ax = Axis(fig[1, 1]; ylabel = "extent (10³ km²)", xticks = (1:12, ["J","F","M","A","M","J","J","A","S","O","N","D"]),
          title = "seasonal cycle: climatology $(first(CLIM))-$(last(CLIM)) (±1σ, ±2σ) and the highlighted years")
band!(ax, 1:12, μ .- 2σ, μ .+ 2σ; color = (:gray, 0.2)); band!(ax, 1:12, μ .- σ, μ .+ σ; color = (:gray, 0.35))
lines!(ax, 1:12, μ; color = :black, linewidth = 2, label = "climatology")
pal = Makie.wong_colors()
for (n, y) in enumerate(YEARS)
    lines!(ax, 1:12, [get(extent, (y, m), NaN) for m in 1:12]; color = pal[mod1(n, length(pal))], linewidth = 2, label = string(y))
end
axislegend(ax; position = :lt, framevisible = false)
ks = sort(collect(keys(extent)))
t = [y + (m - 0.5) / 12 for (y, m) in ks]
ax2 = Axis(fig[2, 1]; ylabel = "anomaly (10³ km²)", xlabel = "year", title = "monthly extent anomaly against the climatology")
for y in YEARS; vspan!(ax2, y, y + 1; color = (:orange, 0.25)); end
hlines!(ax2, [0]; color = :gray60)
lines!(ax2, t, [extent[k] - μ[k[2]] for k in ks]; color = :black, linewidth = 1)
f = joinpath(OUTDIR, "nsidc_climatology.png"); save(f, fig); @info "wrote $f"
