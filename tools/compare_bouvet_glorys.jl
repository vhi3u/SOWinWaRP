# ==============================================================================
# compare_bouvet_glorys.jl -- examples/sowinwarp_bouvet.jl against its parent, GLORYS, DAY BY DAY: the surface,
# the midlon section (~120E), and the mixed layer depth along that section.
#
#     julia --project=. tools/compare_bouvet_glorys.jl                    # sowinwarp_bouvet
#     julia --project=. tools/compare_bouvet_glorys.jl <RUN_NAME>
#
# WHY NOT compare_glorys.jl / compare_glorys_mld.jl: those compare MONTHLY means and read the 30-day _eke.nc
# means; this run writes 6-hourly snapshots of a few days.
#
# WHAT IS COMPARED. GLORYS12V1 daily means, read straight from NSF NCAR's copy (GLORYS_SOURCE, through
# src/glorys_ncar.jl: nothing is downloaded), against the mean of the run's snapshots inside the same UTC day
# (a day counts once it has MIN_SNAPSHOTS of them: 4 at the run's 6-hour output). Also the t = 0 snapshot
# alone against the first day's GLORYS: the run starts from GLORYS, so that row checks the comparison.
#     surface   the run's top cell (0-4.2 m) against GLORYS's levels averaged over 0-4.2 m, thickness-weighted
#     midlon    the run's latitude-depth section against GLORYS's points inside that column of cells, each run
#               level taking the thickness-weighted mean of the GLORYS levels it overlaps
#     MLD       de Boyer Montegut (tools/mld.jl: σ exceeds its 10 m value by MLD_DT), on the run's levels and
#               the same equation of state for both, down to Z_MAX or the shallower of the two floors. A column
#               with no crossing is "mixed to the floor": counted, and given that depth in the medians.
# Horizontally GLORYS's points are averaged inside each 1/6-degree cell (a point on a cell edge counts half in
# each neighbour). Statistics leave out TRIM degrees at the open sides (the nest's relaxation band) and are
# cos(latitude)-weighted.
#
# WRITES (OUTDIR, default plots/):
#     <RUN>_vs_glorys_surface.png   GLORYS, run and run - GLORYS for T and S, on the last whole day
#     <RUN>_vs_glorys_midlon.png    the section's ΔT and ΔS on the first and last whole days
#     <RUN>_vs_glorys_mld.png       MLD against latitude, run and GLORYS, each whole day; and run - GLORYS
#     <RUN>_vs_glorys_series.png    surface and section bias and RMS, day by day
# and on stdout the same day by day, and the MLD medians by latitude band.
#
# LOGIN-NODE SAFE: reads subsets of the NCAR files, one day at a time.
#
# ENV
#     DIR, OUTDIR                  run output folder (.), plots folder (plots)
#     BSOSE_DIR, GLORYS_SOURCE     data folder, NCAR GLORYS copy (<data>/ncar-glorys)
#     MIN_SNAPSHOTS                snapshots that make a whole day (4)
#     Z_MAX                        deepest MLD sought, m (500); MIDLON_ZMAX: section plot depth (1000)
#     MLD_DT                       density threshold, kg/m3 (0.03, in tools/mld.jl)
#     TRIM                         degrees left out at the open sides (0.67)
#     S_LIM, T_LIM                 colour limits of the differences (0.3 g/kg, 1.0 degC)
# ==============================================================================

using NCDatasets, CairoMakie, Printf, Statistics, Dates

include(joinpath(@__DIR__, "..", "src", "glorys_ncar.jl"))   # ncar_glorys_file
include(joinpath(@__DIR__, "model_grid.jl"))                 # file_levels, file_kbot, section_column
include(joinpath(@__DIR__, "mld.jl"))                        # mld, MLD_DT

const RUN           = length(ARGS) > 0 ? ARGS[1] : "sowinwarp_bouvet"
const DIR           = get(ENV, "DIR", ".")
const OUTDIR        = get(ENV, "OUTDIR", "plots")
const DATA_DIR      = get(ENV, "BSOSE_DIR", "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
const GLORYS_SOURCE = get(ENV, "GLORYS_SOURCE", joinpath(DATA_DIR, "ncar-glorys"))
const MIN_SNAPSHOTS = parse(Int, get(ENV, "MIN_SNAPSHOTS", "4"))
const Z_MAX         = parse(Float64, get(ENV, "Z_MAX", "500"))
const ZPLOT         = parse(Float64, get(ENV, "MIDLON_ZMAX", "1000"))
const TRIM          = parse(Float64, get(ENV, "TRIM", "0.67"))
const S_LIM, T_LIM  = parse(Float64, get(ENV, "S_LIM", "0.3")), parse(Float64, get(ENV, "T_LIM", "1.0"))
const BANDS = [(-70.0, -65.0), (-65.0, -60.0), (-60.0, -55.0), (-55.0, -50.0)]
mkpath(OUTDIR)

f64(A) = Float64.(coalesce.(A, NaN))

# ── the run's grid, floor and days ────────────────────────────────────────────────────────────
const SURF = joinpath(DIR, "$(RUN)_surface.nc")
const SECT = joinpath(DIR, "$(RUN)_midlon.nc")
for f in (SURF, SECT)
    isfile(f) || error("no $f")
end

"The file's snapshot times as DateTimes: decoded, or seconds after the run's start_date attribute."
function snapshot_times(ds, start)
    t = ds["time"][:]
    eltype(t) <: Dates.AbstractDateTime && return DateTime.(t)
    return [start + Millisecond(round(Int, 1000 * Float64(s))) for s in t]
end

ds = Dataset(SURF)
λc, φc = f64(ds["λ_caa"][:]), f64(ds["φ_aca"][:])
Nx, Ny = length(λc), length(φc)
Δλ, Δφ = λc[2] - λc[1], φc[2] - φc[1]
λW, φS = λc[1] - Δλ / 2, φc[1] - Δφ / 2
λE, φN = λW + Nx * Δλ, φS + Ny * Δφ
start = DateTime(string(ds.attrib["start_date"]))
surf_times = snapshot_times(ds, start)
close(ds)

g = Dataset(SECT)
zc, zf, _ = file_levels(g)
Nz = length(zc)
kb = file_kbot(g, zc, zf)[1]
MID = section_column(SECT, Nx)
kbot = size(kb, 1) == 1 ? vec(kb) : kb[MID, :]
sect_times = snapshot_times(g, start)
close(g)

# The surface file's own floor if it has one, else every column wet at the top of the section file's grid
surface_wet = let s = Dataset(SURF)
    k = haskey(s, "inactive_nodes_ccc") ? (m = s["inactive_nodes_ccc"]; (ndims(m) == 3 ? m[:, :, end] : m[:, :]) .== 0) :
                                          nothing
    close(s)
    k === nothing ? error("$SURF has no inactive_nodes_ccc: no surface mask") : k
end

const TOP = zf[end] - zf[end - 1]
days_of(times) = (d = Dict{Date,Vector{Int}}(); for (n, t) in enumerate(times); push!(get!(d, Date(t), Int[]), n); end; d)
surf_days, sect_days = days_of(surf_times), days_of(sect_times)
days = sort([d for d in keys(surf_days) if length(surf_days[d]) >= MIN_SNAPSHOTS &&
                                           length(get(sect_days, d, Int[])) >= MIN_SNAPSHOTS])
isempty(days) && error("no day has $MIN_SNAPSHOTS snapshots in both files")
init_surf, init_sect = findfirst(==(start), surf_times), findfirst(==(start), sect_times)

# Rows of the comparison: the t = 0 snapshot, then each whole day
rows = [(label = "t=0", date = Date(start), surf = [init_surf], sect = [init_sect])]
(init_surf === nothing || init_sect === nothing) && (rows = empty(rows))
append!(rows, [(label = string(d), date = d, surf = surf_days[d], sect = sect_days[d]) for d in days])

@info @sprintf("%s against GLORYS: %dx%d over %.2f-%.2fE, %.2f-%.2fN; section at %.2fE (column %d); top cell %.1f m; %d whole days %s..%s",
               RUN, Nx, Ny, λW, λE, φS, φN, λc[MID], MID, TOP, length(days), first(days), last(days))

# ── GLORYS from NCAR's daily files ────────────────────────────────────────────────────────────
"""Variable `name` of NCAR's GLORYS file for `date` over longitudes `lon`, latitudes `lat` (each plus two native
cells) and depths down to `zmax`: (values (lon, lat, depth), longitudes, latitudes, depths)."""
function read_ncar(date, name, lon, lat, zmax)
    NCDataset(ncar_glorys_file(GLORYS_SOURCE, date)) do d
        λ, φ, z = f64(d["longitude"][:]), f64(d["latitude"][:]), f64(d["depth"][:])
        pick(x, (lo, hi)) = (k = findall(c -> lo - NCAR_MARGIN <= c <= hi + NCAR_MARGIN, x); minimum(k):maximum(k))
        i, j = pick(λ, lon), pick(φ, lat)
        k = 1:min(length(z), something(findfirst(>(zmax), z), length(z)))
        v = d[name]
        x = f64(ndims(v) == 4 ? v[i, j, k, 1] : v[i, j, k])
        (x, λ[i], φ[j], z[k])
    end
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

"""GLORYS over the run's top cell, on its (Nx, Ny) cells."""
function glorys_surface(name, date)
    x, lon, lat, depth = read_ncar(date, name, (λW, λE), (φS, φN), TOP + 5)
    return cell_means(layer_mean(x, glorys_edges(depth), 0.0, TOP), lon, lat)
end

"""GLORYS on the run's section, (Ny, Nz)."""
function glorys_section(name, date)
    x, lon, lat, depth = read_ncar(date, name, (λc[MID] - Δλ / 2, λc[MID] + Δλ / 2), (φS, φN), Inf)
    edges = glorys_edges(depth)
    S = fill(NaN, Ny, Nz)
    for k in 1:Nz                                    # run level k spans depths -zf[k+1] .. -zf[k]
        S[:, k] = column_means(layer_mean(x, edges, -zf[k + 1], -zf[k]), lon, lat)
    end
    return S
end

# ── run and GLORYS, row by row ────────────────────────────────────────────────────────────────
surface_mean(d, var, idx) = (v = d[var]; sum(f64(ndims(v) == 4 ? v[:, :, 1, n] : v[:, :, n]) for n in idx) ./ length(idx))
section_mean(d, var, idx) = sum(f64(d[var][1, :, :, n]) for n in idx) ./ length(idx)
wet_section = [kbot[j] !== nothing && k >= kbot[j] for j in 1:Ny, k in 1:Nz]

glorys = Dict{Date,NamedTuple}()
for date in unique(r.date for r in rows)
    @info "GLORYS $date"
    glorys[date] = (Ts = glorys_surface("thetao", date), Ss = glorys_surface("so", date),
                    Tc = glorys_section("thetao", date), Sc = glorys_section("so", date))
end

dsurf, dsect = Dataset(SURF), Dataset(SECT)
results = map(rows) do r
    G = glorys[r.date]
    Ts = ifelse.(surface_wet, surface_mean(dsurf, "T", r.surf), NaN)
    Ss = ifelse.(surface_wet, surface_mean(dsurf, "S", r.surf), NaN)
    Tc = ifelse.(wet_section, section_mean(dsect, "T", r.sect), NaN)
    Sc = ifelse.(wet_section, section_mean(dsect, "S", r.sect), NaN)
    (; r.label, r.date, Ts, Ss, Tc, Sc, G)
end
close(dsurf); close(dsect)

# ── statistics ────────────────────────────────────────────────────────────────────────────────
inside_λ(i) = λW + TRIM <= λc[i] <= λE - TRIM
inside_φ(j) = φS + TRIM <= φc[j] <= φN - TRIM

"cos-weighted mean and RMS of the finite A over the trimmed interior: surface (Nx, Ny), or section (Ny, Nz) rows ks."
function stats(A; ks = nothing, lo = -90.0, hi = 90.0)
    num = sq = den = 0.0
    for I in CartesianIndices(A)
        if ks === nothing
            i, j = Tuple(I); inside_λ(i) || continue
        else
            j, k = Tuple(I); k in ks || continue
        end
        (inside_φ(j) && lo <= φc[j] < hi && isfinite(A[I])) || continue
        w = cosd(φc[j]); num += w * A[I]; sq += w * A[I]^2; den += w
    end
    return den == 0 ? (NaN, NaN) : (num / den, sqrt(sq / den))
end
levels_between(top, bottom) = [k for k in 1:Nz if top <= -zc[k] < bottom]
const UPPER, LOWER = levels_between(0, 200), levels_between(200, 1000)

println("\n", RUN, " minus GLORYS (trimmed ", TRIM, " deg at the open sides)")
@printf("%-11s %22s %22s %24s %24s\n", "", "surface ΔT mean/RMS", "surface ΔS mean/RMS", "120E 0-200 m ΔT / ΔS", "120E 200-1000 m ΔT / ΔS")
for r in results
    st, ss = stats(r.Ts .- r.G.Ts), stats(r.Ss .- r.G.Ss)
    ut, us = first(stats(r.Tc .- r.G.Tc; ks = UPPER)), first(stats(r.Sc .- r.G.Sc; ks = UPPER))
    lt, ls = first(stats(r.Tc .- r.G.Tc; ks = LOWER)), first(stats(r.Sc .- r.G.Sc; ks = LOWER))
    @printf("%-11s %+9.3f / %6.3f degC %+9.3f / %6.3f g/kg %+8.3f / %+7.3f %+11.3f / %+7.3f\n",
            r.label, st..., ss..., ut, us, lt, ls)
end

# ── MLD along the section ─────────────────────────────────────────────────────────────────────
const KMAX = something(findfirst(k -> zc[k] >= -Z_MAX, 1:Nz), 1)   # deepest run level inside Z_MAX

"""MLD per latitude of run and GLORYS sections, on the shallower floor of the two (capped at Z_MAX), and
whether each was mixed to that floor; NaN where either side is dry."""
function section_mld(T, S, GT, GS)
    h, hg = fill(NaN, Ny), fill(NaN, Ny)
    floor_run, floor_glorys = falses(Ny), falses(Ny)
    for j in 1:Ny
        kbot[j] === nothing && continue
        kg = findfirst(k -> all(isfinite, GT[j, k:Nz]) && all(isfinite, GS[j, k:Nz]), 1:Nz)
        kg === nothing && continue
        kb = max(kbot[j], kg, KMAX)
        kb >= Nz - 1 && continue
        floor_depth = -zc[kb]
        a = mld(T[j, :], S[j, :], zc, kb)
        b = mld(GT[j, :], GS[j, :], zc, kb)
        h[j], floor_run[j] = isnan(a) ? (floor_depth, true) : (a, false)
        hg[j], floor_glorys[j] = isnan(b) ? (floor_depth, true) : (b, false)
    end
    return h, hg, floor_run, floor_glorys
end

mlds = [section_mld(r.Tc, r.Sc, r.G.Tc, r.G.Sc) for r in results]

println("\nMLD along ", @sprintf("%.2fE", λc[MID]), " (median m, run / GLORYS; [n mixed to the floor or ", Z_MAX, " m])")
@printf("%-11s", "")
foreach(b -> @printf(" %26s", @sprintf("%.0f-%.0fS", -b[2], -b[1])), BANDS)
println()
for (r, (h, hg, fr, fg)) in zip(results, mlds)
    @printf("%-11s", r.label)
    for (lo, hi) in BANDS
        js = [j for j in 1:Ny if lo <= φc[j] < hi && inside_φ(j) && isfinite(h[j]) && isfinite(hg[j])]
        if isempty(js)
            @printf(" %26s", "-")
        else
            @printf(" %26s", @sprintf("%5.0f / %5.0f [%d/%d of %d]", median(h[js]), median(hg[js]),
                                      count(fr[js]), count(fg[js]), length(js)))
        end
    end
    println()
end

# ── figures ───────────────────────────────────────────────────────────────────────────────────
last_day = results[end]
lim(A) = (q = filter(isfinite, A); isempty(q) ? (0.0, 1.0) : (quantile(q, 0.01), quantile(q, 0.99)))

fig = Figure(size = (1500, 800))
for (row, (name, run, par, L, unit)) in enumerate((("T", last_day.Ts, last_day.G.Ts, T_LIM, "degC"),
                                                    ("S", last_day.Ss, last_day.G.Ss, S_LIM, "g/kg")))
    cr = lim(par)
    for (col, (title, A, cm, cl)) in enumerate((("GLORYS $name, $(last_day.label)", par, :thermal, cr),
                                                ("run $name", run, :thermal, cr),
                                                ("run - GLORYS $name", run .- par, :balance, (-L, L))))
        ax = Axis(fig[row, 2col - 1]; title, xlabel = "longitude", ylabel = "latitude", aspect = DataAspect())
        hm = heatmap!(ax, λc, φc, A; colormap = cm, colorrange = cl, nan_color = :grey80)
        vlines!(ax, [λc[MID]]; color = :black, linestyle = :dash, linewidth = 1)
        Colorbar(fig[row, 2col], hm; label = unit)
    end
end
Label(fig[0, :], @sprintf("%s: top cell (0-%.1f m) against GLORYS over the same layer", RUN, TOP); fontsize = 18)
save(joinpath(OUTDIR, "$(RUN)_vs_glorys_surface.png"), fig)

fig = Figure(size = (1400, 800))
depths = -zc
picks = unique([results[findfirst(r -> r.label != "t=0", results)], last_day])
for (col, r) in enumerate(picks), (row, (name, A, L, unit)) in enumerate((("ΔT", r.Tc .- r.G.Tc, T_LIM, "degC"),
                                                                          ("ΔS", r.Sc .- r.G.Sc, S_LIM, "g/kg")))
    ax = Axis(fig[row, 2col - 1]; title = "$name at $(@sprintf("%.2fE", λc[MID])), $(r.label)",
              xlabel = "latitude", ylabel = "depth (m)", yreversed = true)
    hm = heatmap!(ax, φc, depths, A; colormap = :balance, colorrange = (-L, L), nan_color = :grey80)
    ylims!(ax, ZPLOT, 0)
    Colorbar(fig[row, 2col], hm; label = unit)
end
save(joinpath(OUTDIR, "$(RUN)_vs_glorys_midlon.png"), fig)

fig = Figure(size = (1200, 800))
ax1 = Axis(fig[1, 1]; title = @sprintf("MLD along %.2fE (Δσ = %.2f kg/m3 from 10 m)", λc[MID], MLD_DT),
           ylabel = "MLD (m)", yreversed = true)
ax2 = Axis(fig[2, 1]; title = "run - GLORYS", xlabel = "latitude", ylabel = "Δ MLD (m, + = run deeper)")
colors = cgrad(:viridis, max(length(results), 2); categorical = true)
for (n, (r, (h, hg, _, _))) in enumerate(zip(results, mlds))
    keep = [inside_φ(j) ? 1.0 : NaN for j in 1:Ny]
    lines!(ax1, φc, h .* keep; color = colors[n], label = "run $(r.label)")
    lines!(ax1, φc, hg .* keep; color = colors[n], linestyle = :dash, label = "GLORYS $(r.label)")
    lines!(ax2, φc, (h .- hg) .* keep; color = colors[n], label = r.label)
end
hlines!(ax2, [0.0]; color = :black, linewidth = 0.5)
Legend(fig[1, 2], ax1; framevisible = false)
save(joinpath(OUTDIR, "$(RUN)_vs_glorys_mld.png"), fig)

fig = Figure(size = (1100, 700))
x = 1:length(results)
labels = [r.label for r in results]
for (col, (name, surf, sect, unit)) in enumerate((("T", r -> r.Ts .- r.G.Ts, r -> r.Tc .- r.G.Tc, "degC"),
                                                  ("S", r -> r.Ss .- r.G.Ss, r -> r.Sc .- r.G.Sc, "g/kg")))
    ax = Axis(fig[1, col]; title = "Δ$name, run - GLORYS", ylabel = unit, xticks = (x, labels), xticklabelrotation = π / 4)
    for (what, f, style) in (("surface", r -> stats(surf(r)), :solid), ("120E 0-200 m", r -> stats(sect(r); ks = UPPER), :dash))
        s = f.(results)
        lines!(ax, x, first.(s); linestyle = style, color = :black, label = "$what mean")
        lines!(ax, x, last.(s); linestyle = style, color = :red, label = "$what RMS")
    end
    hlines!(ax, [0.0]; color = :grey, linewidth = 0.5)
    col == 2 && axislegend(ax; position = :lt, framevisible = false)
end
save(joinpath(OUTDIR, "$(RUN)_vs_glorys_series.png"), fig)
@info "wrote $(OUTDIR)/$(RUN)_vs_glorys_{surface,midlon,mld,series}.png"
