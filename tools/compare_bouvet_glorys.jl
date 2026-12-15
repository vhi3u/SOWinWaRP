# ==============================================================================
# compare_bouvet_glorys.jl -- examples/sowinwarp_bouvet.jl against its parent, GLORYS, DAY BY DAY: the surface
# (coast and offshore), the midlon section (~120E), and the mixed layer depth along that section.
#
#     julia --project=. tools/compare_bouvet_glorys.jl                    # sowinwarp_bouvet
#     julia --project=. tools/compare_bouvet_glorys.jl sowinwarp_bouvet_1y
#
# THE QUESTION. The run is ocean-only (no sea ice). If it departs from GLORYS mostly at the coast, and mostly
# in winter and summer, the missing ice is the likely cause and the setup needs it.
#
# WHAT IS COMPARED. GLORYS12V1 daily means, read straight from NSF NCAR's copy (GLORYS_SOURCE, through
# src/glorys_ncar.jl: nothing is downloaded), against the run's records of the same UTC day:
#     daily-mean output   (the file has time_averaging_window) each record is the day ending at its time stamp
#     snapshot output     the mean of the day's snapshots, if there are MIN_SNAPSHOTS of them
# plus the t = 0 record alone against the first day: the run starts from GLORYS, so that row checks the
# comparison itself.
#     surface   the run's top cell (0-4.2 m) against GLORYS's levels averaged over that layer, thickness-weighted
#     midlon    the run's latitude-depth section against GLORYS's points inside that column of cells, each run
#               level taking the thickness-weighted mean of the GLORYS levels it overlaps
#     MLD       de Boyer Montegut (tools/mld.jl: σ exceeds its 10 m value by MLD_DT), on the run's levels and
#               the same equation of state for both, down to Z_MAX or the shallower of the two floors. A column
#               with no crossing is "mixed to the floor": counted, and given that depth.
# Horizontally GLORYS's points are averaged inside each 1/6-degree cell (a point on a cell edge counts half in
# each neighbour). Statistics leave out TRIM degrees at the open sides (the nest's relaxation band) and are
# cos(latitude)-weighted. REGIONS of the surface: coast (wet within COAST_CELLS of land, south of COAST_SOUTH_OF),
# offshore south of COAST_SOUTH_OF, and north of it.
#
# WRITES (OUTDIR, default plots/):
#     <RUN>_vs_glorys_surface.png   ΔT and ΔS maps, the mean over each season (DJF, MAM, JJA, SON) present
#     <RUN>_vs_glorys_midlon.png    the section's ΔT and ΔS, the same seasons
#     <RUN>_vs_glorys_mld.png       MLD along the section against time: GLORYS, run, run - GLORYS
#     <RUN>_vs_glorys_series.png    surface ΔT and ΔS by region, day by day
# and on stdout, month by month: the surface by region, the section by layer, the MLD medians by latitude band.
#
# LOGIN-NODE SAFE: reads subsets of the NCAR files a day at a time and keeps only seasonal sums of the maps.
#
# ENV
#     DIR, OUTDIR                  run output folder (.), plots folder (plots)
#     BSOSE_DIR, GLORYS_SOURCE     data folder, NCAR GLORYS copy (<data>/ncar-glorys)
#     MIN_SNAPSHOTS                snapshots that make a whole day, snapshot output only (4)
#     Z_MAX                        deepest MLD sought, m (500); MIDLON_ZMAX: section plot depth (1000)
#     MLD_DT                       density threshold, kg/m3 (0.03, in tools/mld.jl)
#     TRIM                         degrees left out at the open sides (0.67)
#     COAST_CELLS, COAST_SOUTH_OF  2, -60
#     S_LIM, T_LIM                 colour limits of the differences (0.3 g/kg, 1.0 degC); MLD_LIM (100 m)
# ==============================================================================

@isdefined(run_file) || include(joinpath(@__DIR__, "..", "src", "run_registry.jl"))   # run_file: output/<run>/
using NCDatasets, CairoMakie, Printf, Statistics, Dates

include(joinpath(@__DIR__, "..", "src", "glorys_ncar.jl"))   # ncar_glorys_file, NCAR_MARGIN
include(joinpath(@__DIR__, "model_grid.jl"))                 # file_levels, file_kbot, section_column
include(joinpath(@__DIR__, "mld.jl"))                        # mld, MLD_DT

const RUN            = length(ARGS) > 0 ? ARGS[1] : "sowinwarp_bouvet"
const DIR            = get(ENV, "DIR", ".")
const OUTDIR         = get(ENV, "OUTDIR", "plots")
const DATA_DIR       = get(ENV, "BSOSE_DIR", "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
const GLORYS_SOURCE  = get(ENV, "GLORYS_SOURCE", joinpath(DATA_DIR, "ncar-glorys"))
const MIN_SNAPSHOTS  = parse(Int, get(ENV, "MIN_SNAPSHOTS", "4"))
const Z_MAX          = parse(Float64, get(ENV, "Z_MAX", "500"))
const ZPLOT          = parse(Float64, get(ENV, "MIDLON_ZMAX", "1000"))
const TRIM           = parse(Float64, get(ENV, "TRIM", "0.67"))
const COAST_CELLS    = parse(Int, get(ENV, "COAST_CELLS", "2"))
const COAST_SOUTH_OF = parse(Float64, get(ENV, "COAST_SOUTH_OF", "-60"))
const S_LIM, T_LIM   = parse(Float64, get(ENV, "S_LIM", "0.3")), parse(Float64, get(ENV, "T_LIM", "1.0"))
const MLD_LIM        = parse(Float64, get(ENV, "MLD_LIM", "100"))
const BANDS   = [(-70.0, -65.0), (-65.0, -60.0), (-60.0, -55.0), (-55.0, -50.0)]
const SEASONS = [("DJF", (12, 1, 2)), ("MAM", (3, 4, 5)), ("JJA", (6, 7, 8)), ("SON", (9, 10, 11))]
mkpath(OUTDIR)

f64(A) = Float64.(coalesce.(A, NaN))

# ── the run's grid, floor and days ────────────────────────────────────────────────────────────
const SURF = run_file(RUN, "surface"; dir = DIR)
const SECT = run_file(RUN, "midlon"; dir = DIR)
for f in (SURF, SECT)
    isfile(f) || error("no $f")
end

"The file's record times as DateTimes: decoded, or seconds after the run's start_date attribute."
function record_times(ds, start)
    t = ds["time"][:]
    eltype(t) <: Dates.AbstractDateTime && return DateTime.(t)
    return [start + Millisecond(round(Int, 1000 * Float64(s))) for s in t]
end

"The averaging window of a daily-mean file, s, or nothing for snapshots."
averaging_window(ds) = haskey(ds.attrib, "time_averaging_window") ? Float64(ds.attrib["time_averaging_window"]) : nothing

ds = Dataset(SURF)
λc, φc = f64(ds["λ_caa"][:]), f64(ds["φ_aca"][:])
Nx, Ny = length(λc), length(φc)
Δλ, Δφ = λc[2] - λc[1], φc[2] - φc[1]
λW, φS = λc[1] - Δλ / 2, φc[1] - Δφ / 2
λE, φN = λW + Nx * Δλ, φS + Ny * Δφ
start = DateTime(string(ds.attrib["start_date"]))
surf_times, surf_window = record_times(ds, start), averaging_window(ds)
haskey(ds, "inactive_nodes_ccc") || error("$SURF has no inactive_nodes_ccc: no surface mask")
surface_wet = let m = ds["inactive_nodes_ccc"]; (ndims(m) == 3 ? m[:, :, end] : m[:, :]) .== 0 end
close(ds)

g = Dataset(SECT)
zc, zf, _ = file_levels(g)
Nz = length(zc)
kb = file_kbot(g, zc, zf)[1]
MID = section_column(SECT, Nx)
kbot = size(kb, 1) == 1 ? vec(kb) : kb[MID, :]
sect_times, sect_window = record_times(g, start), averaging_window(g)
close(g)
surf_window == sect_window || error("the surface and section files are not written the same way")
const WINDOW = surf_window
const TOP = zf[end] - zf[end - 1]

"Each record's day: the day its window covers (daily means), or its own day (snapshots); t = 0 left out."
function records_by_day(times)
    d = Dict{Date,Vector{Int}}()
    for (n, t) in enumerate(times)
        t == start && WINDOW !== nothing && continue
        day = WINDOW === nothing ? Date(t) : Date(t - Millisecond(round(Int, 500 * WINDOW)))
        push!(get!(d, day, Int[]), n)
    end
    return d
end
surf_days, sect_days = records_by_day(surf_times), records_by_day(sect_times)
needed = WINDOW === nothing ? MIN_SNAPSHOTS : 1
days = sort([d for d in keys(surf_days) if length(surf_days[d]) >= needed && length(get(sect_days, d, Int[])) >= needed])
isempty(days) && error("no day has $needed record(s) in both files")
init_surf, init_sect = findfirst(==(start), surf_times), findfirst(==(start), sect_times)

rows = [(label = string(d), date = d, surf = surf_days[d], sect = sect_days[d]) for d in days]
init_surf !== nothing && init_sect !== nothing &&
    pushfirst!(rows, (label = "t=0", date = Date(start), surf = [init_surf], sect = [init_sect]))

@info @sprintf("%s against GLORYS: %dx%d over %.2f-%.2fE, %.2f-%.2fN; section at %.2fE (column %d); top cell %.1f m; %s; %d days %s..%s",
               RUN, Nx, Ny, λW, λE, φS, φN, λc[MID], MID, TOP, WINDOW === nothing ? "snapshots" : "daily means",
               length(days), first(days), last(days))

# ── regions ───────────────────────────────────────────────────────────────────────────────────
inside_λ(i) = λW + TRIM <= λc[i] <= λE - TRIM
inside_φ(j) = φS + TRIM <= φc[j] <= φN - TRIM
near_land = [surface_wet[i, j] && any(!surface_wet[ii, jj] for ii in max(1, i - COAST_CELLS):min(Nx, i + COAST_CELLS),
                                                             jj in max(1, j - COAST_CELLS):min(Ny, j + COAST_CELLS))
             for i in 1:Nx, j in 1:Ny]
interior = [inside_λ(i) && inside_φ(j) && surface_wet[i, j] for i in 1:Nx, j in 1:Ny]
south = [φc[j] < COAST_SOUTH_OF for i in 1:Nx, j in 1:Ny]
const REGIONS = [("all", interior),
                 ("coast", interior .& south .& near_land),
                 ("off S", interior .& south .& .!near_land),
                 ("north", interior .& .!south)]
@info "surface cells: " * join(["$name $(count(m))" for (name, m) in REGIONS], ", ")

# ── GLORYS from NCAR's daily files ────────────────────────────────────────────────────────────
"""Variable `name` of NCAR's GLORYS file for `date` over longitudes `lon`, latitudes `lat` (each plus two native
cells) and depths down to `zmax`: (values (lon, lat, depth), longitudes, latitudes, depths)."""
function read_ncar(d, name, lon, lat, zmax)
    λ, φ, z = f64(d["longitude"][:]), f64(d["latitude"][:]), f64(d["depth"][:])
    pick(x, (lo, hi)) = (k = findall(c -> lo - NCAR_MARGIN <= c <= hi + NCAR_MARGIN, x); minimum(k):maximum(k))
    i, j = pick(λ, lon), pick(φ, lat)
    k = 1:min(length(z), something(findfirst(>(zmax), z), length(z)))
    v = d[name]
    x = f64(ndims(v) == 4 ? v[i, j, k, 1] : v[i, j, k])
    return x, λ[i], φ[j], z[k]
end

"""Cells a point at fractional index `p` falls in, with weights: half each on an edge, else all in one."""
shares(p) = (n = round(Int, p); abs(p - n) < 1e-6 ? ((n, 0.5), (n + 1, 0.5)) : ((floor(Int, p) + 1, 1.0),))

"""GLORYS level interfaces (m, positive down) from its level centres: half-way between centres, the first at 0."""
glorys_edges(d) = vcat(0.0, (d[1:end-1] .+ d[2:end]) ./ 2, d[end] + (length(d) > 1 ? (d[end] - d[end-1]) / 2 : d[end]))

"""Thickness-weighted mean over `top`..`bottom` (m, positive down) of `x` on GLORYS levels with interfaces `edges`."""
function layer_mean(x, edges, top, bottom)
    num, den = zeros(size(x, 1), size(x, 2)), zeros(size(x, 1), size(x, 2))
    for n in axes(x, 3)
        w = max(0.0, min(edges[n + 1], bottom) - max(edges[n], top))
        w == 0 && continue
        ok = isfinite.(x[:, :, n])
        num .+= w .* ifelse.(ok, x[:, :, n], 0.0); den .+= w .* ok
    end
    return ifelse.(den .> 0, num ./ max.(den, eps()), NaN)
end

"""Mean of the finite `values[a, b]` inside each of the run's (Nx, Ny) cells; NaN where none."""
function cell_means(values, lons, lats)
    total, weight = zeros(Nx, Ny), zeros(Nx, Ny)
    for b in axes(values, 2), a in axes(values, 1)
        v = values[a, b]
        isfinite(v) || continue
        for (i, wi) in shares((lons[a] - λW) / Δλ), (j, wj) in shares((lats[b] - φS) / Δφ)
            (1 <= i <= Nx && 1 <= j <= Ny) || continue
            total[i, j] += wi * wj * v; weight[i, j] += wi * wj
        end
    end
    return [weight[i, j] > 0 ? total[i, j] / weight[i, j] : NaN for i in 1:Nx, j in 1:Ny]
end

"""Mean of the finite `layer[a, b]` inside column MID's cells, per latitude cell."""
function column_means(layer, lon, lat)
    total, weight = zeros(Ny), zeros(Ny)
    west = λc[MID] - Δλ / 2
    for b in axes(layer, 2), a in axes(layer, 1)
        v = layer[a, b]; isfinite(v) || continue
        wa = sum((w for (i, w) in shares((lon[a] - west) / Δλ) if i == 1); init = 0.0)
        wa == 0 && continue
        for (j, wj) in shares((lat[b] - φS) / Δφ)
            1 <= j <= Ny || continue
            total[j] += wa * wj * v; weight[j] += wa * wj
        end
    end
    return [weight[j] > 0 ? total[j] / weight[j] : NaN for j in 1:Ny]
end

"""GLORYS on `date`: T and S over the run's top cell (Nx, Ny), and on its section (Ny, Nz)."""
function glorys_day(date)
    NCDataset(ncar_glorys_file(GLORYS_SOURCE, date)) do d
        surface(name) = (x = read_ncar(d, name, (λW, λE), (φS, φN), TOP + 5);
                         cell_means(layer_mean(x[1], glorys_edges(x[4]), 0.0, TOP), x[2], x[3]))
        function section(name)
            x, lon, lat, depth = read_ncar(d, name, (λc[MID] - Δλ / 2, λc[MID] + Δλ / 2), (φS, φN), Inf)
            edges = glorys_edges(depth)
            S = fill(NaN, Ny, Nz)
            for k in 1:Nz                            # run level k spans depths -zf[k+1] .. -zf[k]
                S[:, k] = column_means(layer_mean(x, edges, -zf[k + 1], -zf[k]), lon, lat)
            end
            S
        end
        (Ts = surface("thetao"), Ss = surface("so"), Tc = section("thetao"), Sc = section("so"))
    end
end

# ── statistics ────────────────────────────────────────────────────────────────────────────────
"cos-weighted mean and RMS of the finite surface A inside `mask`."
function surface_stats(A, mask)
    num = sq = den = 0.0
    for j in 1:Ny, i in 1:Nx
        (mask[i, j] && isfinite(A[i, j])) || continue
        w = cosd(φc[j]); num += w * A[i, j]; sq += w * A[i, j]^2; den += w
    end
    return den == 0 ? (NaN, NaN) : (num / den, sqrt(sq / den))
end

"cos-weighted mean of the finite section A over levels `ks`, inside the trimmed latitudes."
function section_mean_bias(A, ks)
    num = den = 0.0
    for j in 1:Ny, k in ks
        (inside_φ(j) && isfinite(A[j, k])) || continue
        w = cosd(φc[j]); num += w * A[j, k]; den += w
    end
    return den == 0 ? NaN : num / den
end
levels_between(top, bottom) = [k for k in 1:Nz if top <= -zc[k] < bottom]
const UPPER, LOWER = levels_between(0, 200), levels_between(200, 1000)
const KMAX = something(findfirst(k -> zc[k] >= -Z_MAX, 1:Nz), 1)   # deepest run level inside Z_MAX

"""MLD per latitude of run and GLORYS sections, on the shallower floor of the two (capped at Z_MAX), and
whether each was mixed to that floor; NaN where either side is dry or outside the trimmed latitudes."""
function section_mld(T, S, GT, GS)
    h, hg = fill(NaN, Ny), fill(NaN, Ny)
    floor_run, floor_glorys = falses(Ny), falses(Ny)
    for j in 1:Ny
        (inside_φ(j) && kbot[j] !== nothing) || continue
        kg = findfirst(k -> all(isfinite, GT[j, k:Nz]) && all(isfinite, GS[j, k:Nz]), 1:Nz)
        kg === nothing && continue
        kb = max(kbot[j], kg, KMAX)
        kb >= Nz - 1 && continue
        floor_depth = -zc[kb]
        a, b = mld(T[j, :], S[j, :], zc, kb), mld(GT[j, :], GS[j, :], zc, kb)
        h[j], floor_run[j] = isnan(a) ? (floor_depth, true) : (a, false)
        hg[j], floor_glorys[j] = isnan(b) ? (floor_depth, true) : (b, false)
    end
    return h, hg, floor_run, floor_glorys
end

# ── run against GLORYS, day by day ────────────────────────────────────────────────────────────
record_mean(v, idx, slice) = sum(f64(slice(v, n)) for n in idx) ./ length(idx)
surface_slice(v, n) = ndims(v) == 4 ? v[:, :, 1, n] : v[:, :, n]
section_slice(v, n) = v[1, :, :, n]
wet_section = [kbot[j] !== nothing && k >= kbot[j] for j in 1:Ny, k in 1:Nz]

season_of(d) = first(name for (name, months) in SEASONS if month(d) in months)
sum_count() = (zeros(Nx, Ny), zeros(Nx, Ny), zeros(Ny, Nz), zeros(Ny, Nz), zeros(Nx, Ny), zeros(Ny, Nz))
seasonal = Dict(name => sum_count() for (name, _) in SEASONS)   # ΣΔTs, ΣΔSs, ΣΔTc, ΣΔSc, Ns, Nc
function accumulate!(acc, ΔTs, ΔSs, ΔTc, ΔSc)
    okS, okC = isfinite.(ΔTs) .& isfinite.(ΔSs), isfinite.(ΔTc) .& isfinite.(ΔSc)
    acc[1] .+= ifelse.(okS, ΔTs, 0.0); acc[2] .+= ifelse.(okS, ΔSs, 0.0); acc[5] .+= okS
    acc[3] .+= ifelse.(okC, ΔTc, 0.0); acc[4] .+= ifelse.(okC, ΔSc, 0.0); acc[6] .+= okC
end

results = []
dsurf, dsect = Dataset(SURF), Dataset(SECT)
for (n, r) in enumerate(rows)
    (n == 1 || n % 30 == 0 || n == length(rows)) && @info "day $n of $(length(rows)): $(r.label)"
    G = glorys_day(r.date)
    Ts = ifelse.(surface_wet, record_mean(dsurf["T"], r.surf, surface_slice), NaN)
    Ss = ifelse.(surface_wet, record_mean(dsurf["S"], r.surf, surface_slice), NaN)
    Tc = ifelse.(wet_section, record_mean(dsect["T"], r.sect, section_slice), NaN)
    Sc = ifelse.(wet_section, record_mean(dsect["S"], r.sect, section_slice), NaN)
    ΔTs, ΔSs, ΔTc, ΔSc = Ts .- G.Ts, Ss .- G.Ss, Tc .- G.Tc, Sc .- G.Sc
    r.label == "t=0" || accumulate!(seasonal[season_of(r.date)], ΔTs, ΔSs, ΔTc, ΔSc)
    push!(results, (; r.label, r.date,
                      sT = [surface_stats(ΔTs, m) for (_, m) in REGIONS], sS = [surface_stats(ΔSs, m) for (_, m) in REGIONS],
                      cT = (section_mean_bias(ΔTc, UPPER), section_mean_bias(ΔTc, LOWER)),
                      cS = (section_mean_bias(ΔSc, UPPER), section_mean_bias(ΔSc, LOWER)),
                      mld = section_mld(Tc, Sc, G.Tc, G.Sc)))
end
close(dsurf); close(dsect)

# ── tables, month by month ────────────────────────────────────────────────────────────────────
daily = [r for r in results if r.label != "t=0"]
months = unique((year(r.date), month(r.date)) for r in daily)
in_month(m) = [r for r in daily if (year(r.date), month(r.date)) == m]
nanmean(x) = (y = filter(isfinite, x); isempty(y) ? NaN : mean(y))
mlabel(m) = @sprintf("%d-%02d", m...)

println("\n", RUN, " minus GLORYS, surface 0-", @sprintf("%.1f", TOP), " m: mean (RMS), trimmed ", TRIM, " deg at the open sides")
@printf("%-8s", ""); foreach(((name, _),) -> @printf(" %22s", "ΔT " * name), REGIONS); foreach(((name, _),) -> @printf(" %22s", "ΔS " * name), REGIONS); println()
for (label, set) in vcat([("t=0", [r for r in results if r.label == "t=0"])], [(mlabel(m), in_month(m)) for m in months])
    isempty(set) && continue
    @printf("%-8s", label)
    for field in (:sT, :sS), k in eachindex(REGIONS)
        s = [getfield(r, field)[k] for r in set]
        @printf(" %22s", @sprintf("%+7.3f (%6.3f)", nanmean(first.(s)), nanmean(last.(s))))
    end
    println()
end

println("\nsection at ", @sprintf("%.2fE", λc[MID]), ", run minus GLORYS")
@printf("%-8s %16s %16s %16s %16s\n", "", "ΔT 0-200 m", "ΔT 200-1000 m", "ΔS 0-200 m", "ΔS 200-1000 m")
for m in months
    set = in_month(m)
    @printf("%-8s %+16.3f %+16.3f %+16.3f %+16.3f\n", mlabel(m), nanmean([r.cT[1] for r in set]), nanmean([r.cT[2] for r in set]),
            nanmean([r.cS[1] for r in set]), nanmean([r.cS[2] for r in set]))
end

println("\nMLD along ", @sprintf("%.2fE", λc[MID]), ": median m, run / GLORYS [% of columns mixed to the floor or ", Z_MAX, " m, run / GLORYS]")
@printf("%-8s", ""); foreach(b -> @printf(" %24s", @sprintf("%.0f-%.0fS", -b[2], -b[1])), BANDS); println()
for (label, set) in vcat([("t=0", [r for r in results if r.label == "t=0"])], [(mlabel(m), in_month(m)) for m in months])
    isempty(set) && continue
    @printf("%-8s", label)
    for (lo, hi) in BANDS
        js = [j for j in 1:Ny if lo <= φc[j] < hi]
        h  = [r.mld[1][j] for r in set for j in js]; hg = [r.mld[2][j] for r in set for j in js]
        fr = [r.mld[3][j] for r in set for j in js]; fg = [r.mld[4][j] for r in set for j in js]
        ok = isfinite.(h) .& isfinite.(hg)
        if !any(ok)
            @printf(" %24s", "-")
        else
            @printf(" %24s", @sprintf("%4.0f / %4.0f [%2.0f/%2.0f%%]", median(h[ok]), median(hg[ok]),
                                      100 * mean(fr[ok]), 100 * mean(fg[ok])))
        end
    end
    println()
end

# ── figures ───────────────────────────────────────────────────────────────────────────────────
present = [(name, seasonal[name]) for (name, _) in SEASONS if sum(seasonal[name][5]) > 0]
smean(total, count) = ifelse.(count .> 0, total ./ max.(count, 1), NaN)
ndays(name) = count(r -> season_of(r.date) == name, daily)

fig = Figure(size = (430 * length(present) + 100, 650))
for (col, (name, acc)) in enumerate(present), (row, (var, A, L, unit)) in enumerate((("ΔT", smean(acc[1], acc[5]), T_LIM, "degC"),
                                                                                      ("ΔS", smean(acc[2], acc[5]), S_LIM, "g/kg")))
    ax = Axis(fig[row, col]; title = "$var, $name ($(ndays(name)) days)", aspect = DataAspect())
    hm = heatmap!(ax, λc, φc, A; colormap = :balance, colorrange = (-L, L), nan_color = :grey80)
    vlines!(ax, [λc[MID]]; color = :black, linestyle = :dash, linewidth = 1)
    col == length(present) && Colorbar(fig[row, col + 1], hm; label = unit)
end
Label(fig[0, :], @sprintf("%s minus GLORYS, top cell (0-%.1f m), seasonal means", RUN, TOP); fontsize = 18)
save(joinpath(OUTDIR, "$(RUN)_vs_glorys_surface.png"), fig)

fig = Figure(size = (430 * length(present) + 100, 750))
for (col, (name, acc)) in enumerate(present), (row, (var, A, L, unit)) in enumerate((("ΔT", smean(acc[3], acc[6]), T_LIM, "degC"),
                                                                                      ("ΔS", smean(acc[4], acc[6]), S_LIM, "g/kg")))
    ax = Axis(fig[row, col]; title = "$var at $(@sprintf("%.2fE", λc[MID])), $name", xlabel = "latitude",
              ylabel = "depth (m)", yreversed = true)
    hm = heatmap!(ax, φc, -zc, A; colormap = :balance, colorrange = (-L, L), nan_color = :grey80)
    ylims!(ax, ZPLOT, 0)
    col == length(present) && Colorbar(fig[row, col + 1], hm; label = unit)
end
save(joinpath(OUTDIR, "$(RUN)_vs_glorys_midlon.png"), fig)

t = [Dates.value(r.date - first(days)) / 1 for r in daily]   # days since the first whole day
H, HG = reduce(hcat, [r.mld[1] for r in daily])', reduce(hcat, [r.mld[2] for r in daily])'
fig = Figure(size = (1300, 900))
hmax = quantile(filter(isfinite, vcat(vec(H), vec(HG))), 0.98)
for (row, (title, A, cm, cl)) in enumerate((("GLORYS MLD (m)", HG, :deep, (0, hmax)),
                                            ("run MLD (m)", H, :deep, (0, hmax)),
                                            ("run - GLORYS (m, + = run deeper)", H .- HG, :balance, (-MLD_LIM, MLD_LIM))))
    ax = Axis(fig[row, 1]; title = "$title along $(@sprintf("%.2fE", λc[MID]))", ylabel = "latitude",
              xlabel = row == 3 ? "days since $(first(days))" : "")
    hm = heatmap!(ax, t, φc, A; colormap = cm, colorrange = cl, nan_color = :grey80)
    Colorbar(fig[row, 2], hm)
end
save(joinpath(OUTDIR, "$(RUN)_vs_glorys_mld.png"), fig)

fig = Figure(size = (1300, 700))
for (row, (field, var, unit)) in enumerate(((:sT, "ΔT", "degC"), (:sS, "ΔS", "g/kg")))
    ax = Axis(fig[row, 1]; title = "surface $var, run - GLORYS (mean by region)", ylabel = unit,
              xlabel = row == 2 ? "days since $(first(days))" : "")
    for (k, (name, _)) in enumerate(REGIONS)
        lines!(ax, t, [first(getfield(r, field)[k]) for r in daily]; label = name)
    end
    hlines!(ax, [0.0]; color = :grey, linewidth = 0.5)
    row == 1 && axislegend(ax; position = :lt, framevisible = false)
end
save(joinpath(OUTDIR, "$(RUN)_vs_glorys_series.png"), fig)
@info "wrote $(OUTDIR)/$(RUN)_vs_glorys_{surface,midlon,mld,series}.png"
