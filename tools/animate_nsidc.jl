# animate_nsidc.jl -- NSIDC's observed sea ice, one frame per month (login node).
#
#     julia --project=. tools/animate_nsidc.jl                       # 2014-01 to 2016-12
#     START=2010-01 STOP=2020-12 julia --project=. tools/animate_nsidc.jl
#
# DATA. The monthly NOAA/NSIDC CDR v6 files (G02202, 25 km) in NSIDC_DIR (default $BSOSE_DIR/nsidc), from
# tools/download_nsidc.jl. A month with no file is skipped and said so.
#
# EACH FRAME. (left) the whole Southern Ocean on NSIDC's own polar-stereographic grid, our sector outlined;
# (right) the sector 90-150E south of MAP_NORTH, cells drawn at their longitude and latitude like compare_nsidc's maps;
# both with the 15 % edge in red. (bottom) the sector's extent (ℵ ≥ 0.15) month by month, the frame's month marked, and
# the mean over every downloaded year for each calendar month in grey.
#
# WRITES OUTDIR/nsidc_<START>_<STOP>.mp4.
# ENV  NSIDC_DIR, OUTDIR (plots), START (2014-01), STOP (2016-12), FRAMERATE (3), LON_W (90), LON_E (150),
#      LAT_N (-45, the sector), MAP_NORTH (-55, the right panel's northern edge)

using NCDatasets, CairoMakie, Printf, Statistics, Dates

const BSOSE_DIR = get(ENV, "BSOSE_DIR", "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
const NSIDC_DIR = get(ENV, "NSIDC_DIR", joinpath(BSOSE_DIR, "nsidc"))
const OUTDIR    = get(ENV, "OUTDIR", "plots")
ym(s) = (p = split(s, '-'); Date(parse(Int, p[1]), parse(Int, p[2])))
const START, STOP = ym(get(ENV, "START", "2014-01")), ym(get(ENV, "STOP", "2016-12"))
const FRAMERATE = parse(Int, get(ENV, "FRAMERATE", "3"))
const LON_W, LON_E = parse(Float64, get(ENV, "LON_W", "90")), parse(Float64, get(ENV, "LON_E", "150"))
const LAT_N     = parse(Float64, get(ENV, "LAT_N", "-45"))
const MAP_NORTH = parse(Float64, get(ENV, "MAP_NORTH", "-55"))
const EDGE      = 0.15
mkpath(OUTDIR)
f64(A) = Float64.(coalesce.(A, NaN))

# NSIDC's grid, EPSG:3412 (as tools/nsidc_climatology.jl): the map scale k for the cell areas
const A_E, INV_F = 6378273.0, 298.279411123064
const ECC = sqrt(2 / INV_F - 1 / INV_F^2)
tsnyder(φ) = tan(π / 4 - φ / 2) / ((1 - ECC * sin(φ)) / (1 + ECC * sin(φ)))^(ECC / 2)
msnyder(φ) = cos(φ) / sqrt(1 - ECC^2 * sin(φ)^2)
mapscale(lat) = (φ = deg2rad(-lat); A_E * msnyder(deg2rad(70.0)) * tsnyder(φ) / tsnyder(deg2rad(70.0)) / (A_E * msnyder(φ)))

anc_path = joinpath(NSIDC_DIR, "G02202-ancillary-pss25-v06r00.nc")
isfile(anc_path) || error("no $anc_path: run tools/download_nsidc.jl first")
gx, gy, glat, glon, surface_type = NCDataset(anc_path) do a
    f64(a["x"][:]) ./ 1e3, f64(a["y"][:]) ./ 1e3, f64(a["latitude"][:, :]), mod.(f64(a["longitude"][:, :]), 360),
    Int.(coalesce.(a["surface_type"][:, :], 0))
end
ocean  = surface_type .== 50
sector = ocean .& (LON_W .<= glon .<= LON_E) .& (glat .<= LAT_N)
cell_area = [sector[c] ? (gx[2] - gx[1])^2 / mapscale(glat[c])^2 / 1e3 : 0.0 for c in CartesianIndices(glat)]   # 10³ km²

files = Dict{Date,String}()
for f in readdir(NSIDC_DIR)
    m = match(r"^sic_pss25_(\d{4})(\d{2})_.*\.nc$", f)
    m === nothing || (files[Date(parse(Int, m[1]), parse(Int, m[2]))] = joinpath(NSIDC_DIR, f))
end
months = [d for d in START:Month(1):STOP if haskey(files, d)]
gone   = [d for d in START:Month(1):STOP if !haskey(files, d)]
isempty(months) && error("no monthly NSIDC files for $START to $STOP in $NSIDC_DIR")
isempty(gone) || @warn "$(length(gone)) months have no file and are skipped, e.g. $(first(gone))"

read_conc(p) = (c = NCDataset(d -> f64(d["cdr_seaice_conc_monthly"][:, :, 1]), p); ifelse.(ocean .& (0 .<= c .<= 1), c, NaN))
extent_of(c) = sum(cell_area[sector .& (c .>= EDGE)])
conc   = Dict(d => read_conc(files[d]) for d in months)
extent = Dict(d => extent_of(c) for (d, c) in conc)
# the mean extent of each calendar month over every downloaded year (all files, not only the animated ones)
allext = Dict(d => (haskey(extent, d) ? extent[d] : extent_of(read_conc(p))) for (d, p) in files)
clim   = [mean([v for (d, v) in allext if month(d) == m]) for m in 1:12]
nyrs   = length(unique(year.(keys(allext))))

# the stereographic panel: y ascending for heatmap
yo = issorted(gy) ? (1:length(gy)) : reverse(1:length(gy))
Y  = gy[yo]
flipy(A) = A[:, yo]
land = flipy(ifelse.(ocean, NaN, 1.0))

# the sector panel, cropped to the sector south of MAP_NORTH
shown = sector .& (glat .<= MAP_NORTH)
rows = findall(i -> any(shown[i, :]), axes(shown, 1)); cols = findall(j -> any(shown[:, j]), axes(shown, 2))
IR, JR = max(first(rows) - 1, 1):min(last(rows) + 1, size(shown, 1)), max(first(cols) - 1, 1):min(last(cols) + 1, size(shown, 2))
LON, LAT = glon[IR, JR], glat[IR, JR]
crop(A) = A[IR, JR]
landc = crop(ifelse.(ocean, NaN, 1.0))

n   = Observable(1)
C   = @lift conc[months[$n]]
Cs  = @lift flipy($C)
Cc  = @lift crop($C)
E0s = @lift flipy(ifelse.(isnan.($C), 0.0, $C))       # for the edge contour: land and missing read as open water
E0c = @lift crop(ifelse.(isnan.($C), 0.0, $C))

fig = Figure(size = (1300, 900))
Label(fig[0, 1:2], @lift(@sprintf("NSIDC CDR v6 sea-ice concentration, %s   (sector extent %.0f 10³ km², %+.0f from the %d-year mean)",
                                  Dates.format(months[$n], "U yyyy"), extent[months[$n]],
                                  extent[months[$n]] - clim[month(months[$n])], nyrs)), fontsize = 18, font = :bold)
ax1 = Axis(fig[1, 1]; aspect = DataAspect(), title = "Southern Ocean (polar stereographic, km)",
           xticksvisible = false, yticksvisible = false, xticklabelsvisible = false, yticklabelsvisible = false)
heatmap!(ax1, gx, Y, land; colormap = [:gray70, :gray70], colorrange = (0, 1))
hm = heatmap!(ax1, gx, Y, Cs; colormap = :ice, colorrange = (0, 1))
contour!(ax1, gx, Y, E0s; levels = [EDGE], color = :red, linewidth = 1)
contour!(ax1, gx, Y, flipy(Float64.(sector)); levels = [0.5], color = :yellow, linewidth = 1.5)

ax2 = Axis(fig[1, 2]; title = "$(Int(LON_W))-$(Int(LON_E))E", xlabel = "longitude (°E)", ylabel = "latitude")
surface!(ax2, LON, LAT, zeros(size(LON)); color = landc, colormap = [:gray70, :gray70], colorrange = (0, 1), shading = NoShading, nan_color = :transparent)
surface!(ax2, LON, LAT, zeros(size(LON)); color = Cc, colormap = :ice, colorrange = (0, 1), shading = NoShading, nan_color = :transparent)
contour!(ax2, LON, LAT, E0c; levels = [EDGE], color = :red, linewidth = 1)
xlims!(ax2, LON_W, LON_E); ylims!(ax2, minimum(LAT), MAP_NORTH)
Colorbar(fig[1, 3], hm; label = "concentration ℵ (red: 15 % edge)")

ax3 = Axis(fig[2, 1:2]; ylabel = "extent (10³ km²)", title = "sector extent, ℵ ≥ 0.15 (grey: mean of the $nyrs downloaded years)")
tm = [year(d) + (month(d) - 0.5) / 12 for d in months]
lines!(ax3, tm, [clim[month(d)] for d in months]; color = :gray60, linestyle = :dash)
lines!(ax3, tm, [extent[d] for d in months]; color = :black, linewidth = 2)
scatter!(ax3, @lift(Point2f[(tm[$n], extent[months[$n]])]); color = :red, markersize = 14)
rowsize!(fig.layout, 2, Relative(0.22))

out = joinpath(OUTDIR, "nsidc_$(Dates.format(START, "yyyy-mm"))_$(Dates.format(STOP, "yyyy-mm")).mp4")
record(fig, out, 1:length(months); framerate = FRAMERATE) do i
    n[] = i
end
@info "wrote $out ($(length(months)) frames)"
