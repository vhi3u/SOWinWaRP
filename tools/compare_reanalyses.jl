# ==============================================================================================
# compare_reanalyses.jl -- a run's surface against the SPREAD of the reanalyses: is it outside both B-SOSE and GLORYS?
#
#     source .copernicus_env                 # only while GLORYS months are missing (downloaded, a few MB each)
#     julia --project=. tools/compare_reanalyses.jl cpl_rheo2
#     julia --project=. tools/compare_reanalyses.jl cpl_noslip cpl_rheo2       # several runs, one after another
#
# WHY. B-SOSE and GLORYS disagree at the summer Antarctic coast by ~1.2-1.4 g/kg and ~1.3 °C, and by 0.3-1 °C at
# 55-45S (compare_glorys_bsose.jl): more than most of our biases against B-SOSE. A run inside the range the two span
# is not shown wrong by either; where it lies OUTSIDE both, it is wrong whichever is right. That is the error to chase.
#
# WHAT IS COMPARED. Monthly means of the top cell (0-4.2 m): the run's daily _surface.nc averaged over each calendar
# month (>= MIN_DAYS days, t = 0 left out); B-SOSE i156's monthly top cell (0-4.2 m); GLORYS monthly
# (cmems_mod_glo_phy_my_0.083deg_P1M-m) over 0-4.2 m, thickness-weighted (the files compare_glorys_bsose.jl and
# compare_glorys.jl share). Both reanalyses are put on the run's 1/6° cells the same way, by averaging their wet points
# inside each cell (B-SOSE 1-3 points, GLORYS ~2x2), as compare_glorys_bsose.jl does. Cells count where the run, B-SOSE
# and GLORYS all have water. θ and practical salinity throughout.
#
# PER CELL AND MONTH, with lo = min(B, G), hi = max(B, G):
#     run - B, run - G, G - B (the spread, signed)
#     outside   the run is above hi + TOL or below lo - TOL
#     excess    run - hi above, run - lo below (signed), 0 inside: how far outside the envelope
# REGIONS: the COAST (wet cells within COAST_CELLS of the run's land, south of 60S), OFFSHORE 70-60S, and the bands
# 60-55S, 55-50S, 50-45S. By season (DJF MAM JJA SON) and all months: cos(lat)-weighted means of run - B, run - G,
# G - B, |G - B|, the % of cell-months outside, and the mean excess; then the same test on the MEAN FIELDS of the
# season (or of all months): run, B and G each averaged first, so eddies mostly cancel. READ THE MEAN-FIELD COLUMNS:
# month by month the run's own eddies put it outside two other fields ~2/3 of the time by chance (three independent
# draws), so the monthly out % is noise wherever eddies dominate (55-45S). The first month or two are still close to
# B-SOSE's initial state, so the run sits near B there by construction.
# SCORE (row 1.6, per run, the all-months mean fields): env_out_{T,S}_<region> (% of area outside) and
# env_excess_{T,S}_<region>.
# WRITES OUTDIR/reanalyses_<RUN>.png: rows T and S over all months and over Dec-Feb; columns run - B-SOSE,
# GLORYS - B-SOSE, and the excess of the mean fields (where the run's mean is outside both reanalyses' means).
# ENV: DIR (.), OUTDIR (plots), BSOSE_DIR (PACE data dir), GLORYS_DIR (BSOSE_DIR/glorys_monthly), MIN_DAYS (20),
#      TOL_T (0.1 °C), TOL_S (0.02 g/kg), COAST_CELLS (2), T_LIM (1), S_LIM (0.3)
# ECCO (V4r4 0.5° monthly, or another) can join as a third member once its files are on PACE.
# ==============================================================================================

@isdefined(run_file) || include(joinpath(@__DIR__, "..", "src", "run_registry.jl"))   # run_file: output/<run>/
using NumericalEarth
using NumericalEarth.DataWrangling: BoundingBox, Metadatum, metadata_path, dataset_variable_name
using NumericalEarth.DataWrangling.GLORYS: GLORYSMonthly
using CopernicusMarine          # NumericalEarth downloads GLORYS through it
import Downloads
using NCDatasets, CairoMakie, Printf, Statistics, Dates

ENV["HDF5_USE_FILE_LOCKING"] = "FALSE"
include(joinpath(@__DIR__, "bsose_windows.jl")) # bsose_path, bsose_data_var
include(joinpath(@__DIR__, "model_grid.jl"))    # file_levels
include(joinpath(@__DIR__, "score.jl"))         # score

isempty(ARGS) && error("usage: julia --project=. tools/compare_reanalyses.jl RUN [RUN ...]")
const BSOSE_DIR   = get(ENV, "BSOSE_DIR", "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
const GLORYS_DIR  = get(ENV, "GLORYS_DIR", joinpath(BSOSE_DIR, "glorys_monthly"))
const DIR         = get(ENV, "DIR", ".")
const OUTDIR      = get(ENV, "OUTDIR", "plots")
const MIN_DAYS    = parse(Int, get(ENV, "MIN_DAYS", "20"))
const TOL         = Dict("T" => parse(Float64, get(ENV, "TOL_T", "0.1")), "S" => parse(Float64, get(ENV, "TOL_S", "0.02")))
const LIM         = Dict("T" => parse(Float64, get(ENV, "T_LIM", "1")), "S" => parse(Float64, get(ENV, "S_LIM", "0.3")))
const COAST_CELLS = parse(Int, get(ENV, "COAST_CELLS", "2"))
const SEASONS     = ("DJF", "MAM", "JJA", "SON")
season(m) = m in (12, 1, 2) ? 1 : m in (3, 4, 5) ? 2 : m in (6, 7, 8) ? 3 : 4
f64(A) = Float64.(coalesce.(A, NaN))
label(k) = @sprintf("%d-%02d", k...)
mkpath(OUTDIR); mkpath(GLORYS_DIR)

# ── shared helpers: points into the run's cells, GLORYS layers ──────────────────────────────────
"Cells a point at fractional index `p` falls in, with weights: half each on an edge, else all in one."
shares(p) = (n = round(Int, p); abs(p - n) < 1e-6 ? ((n, 0.5), (n + 1, 0.5)) : ((floor(Int, p) + 1, 1.0),))

"Mean of the finite `values[a, b]` at (`lons[a]`, `lats[b]`) inside each cell of grid `G`; NaN where none."
function cell_means(G, values, lons, lats)
    total, weight = zeros(G.Nx, G.Ny), zeros(G.Nx, G.Ny)
    for b in axes(values, 2), a in axes(values, 1)
        v = values[a, b]
        isfinite(v) || continue
        for (i, wi) in shares((lons[a] - G.λW) / G.Δλ), (j, wj) in shares((lats[b] - G.φS) / G.Δφ)
            (1 <= i <= G.Nx && 1 <= j <= G.Ny) || continue
            total[i, j] += wi * wj * v; weight[i, j] += wi * wj
        end
    end
    return [weight[i, j] > 0 ? total[i, j] / weight[i, j] : NaN for i in 1:G.Nx, j in 1:G.Ny]
end

"GLORYS level interfaces (m, positive down) from its centres: half-way between, the first at 0."
glorys_edges(d) = vcat(0.0, (d[1:end-1] .+ d[2:end]) ./ 2, d[end] + (length(d) > 1 ? (d[end] - d[end-1]) / 2 : d[end]))

"Thickness-weighted mean over top..bottom (m, positive down) of x[:, :, n] on levels with interfaces `edges`."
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

# ── B-SOSE monthly: the top cell, the record of each calendar month ──────────────────────────────
const BT, BS = bsose_path(BSOSE_DIR, "Theta"), bsose_path(BSOSE_DIR, "Salt")
(isempty(BT) || isempty(BS)) && error("no Theta/Salt_bsoseI156_2013to2024_monthly.nc in $BSOSE_DIR")
const BXC, BYC = NCDataset(BT) do ds
    xc = f64(ds["XC"][:]); yc = f64(ds["YC"][:])
    (ndims(xc) == 1 ? xc : xc[:, 1]), (ndims(yc) == 1 ? yc : yc[1, :])
end
const BKEY = NCDataset(ds -> [(year(s - Day(14)), month(s - Day(14))) for s in DateTime.(ds["time"][:])], BT)

"B-SOSE's monthly top cell for month k on grid G (land, S == 0, is NaN)."
function bsose_surface(G, path, k)
    n = findfirst(==(k), BKEY)
    n === nothing && return fill(NaN, G.Nx, G.Ny)
    ir = findall(x -> G.λW - 0.5 <= x <= G.λW + G.Nx * G.Δλ + 0.5, BXC)
    jr = findfirst(>=(G.φS - 0.5), BYC):findlast(<=(G.φS + G.Ny * G.Δφ + 0.5), BYC)
    x = NCDataset(ds -> f64(ds[bsose_data_var(ds, path == BT ? ("THETA", "Theta") : ("SALT", "Salt"), path)][:, jr, 1, n]), path)[ir, :]
    s = NCDataset(ds -> f64(ds[bsose_data_var(ds, ("SALT", "Salt"), BS)][:, jr, 1, n]), BS)[ir, :]
    x[.!(isfinite.(s) .& (s .!= 0))] .= NaN
    return cell_means(G, x, BXC[ir], BYC[jr])
end

# ── GLORYS monthly over the top cell ──────────────────────────────────────────────────────────────
r2(x) = round(x, digits = 6)
glorys_meta(G, name, k) = Metadatum(name; dataset = GLORYSMonthly(), date = DateTime(k[1], k[2], 1),
                                    region = BoundingBox(longitude = (r2(G.λW), r2(G.λW + G.Nx * G.Δλ)),
                                                         latitude = (r2(G.φS), r2(G.φS + G.Ny * G.Δφ)),
                                                         z = (G.TOP <= 4.25 ? -5.0 : -ceil(G.TOP + 3), 0.0)),
                                    dir = GLORYS_DIR)
function glorys_surface(G, name, k)
    md = glorys_meta(G, name, k)
    x, lon, lat, depth = NCDataset(metadata_path(md)) do d
        v = d[dataset_variable_name(md)]
        (f64(ndims(v) == 4 ? v[:, :, :, 1] : v[:, :, :]), f64(d["longitude"][:]), f64(d["latitude"][:]), f64(d["depth"][:]))
    end
    return cell_means(G, layer_mean(x, glorys_edges(depth), 0.0, G.TOP), lon, lat)
end

# ── one run ──────────────────────────────────────────────────────────────────────────────────────
function compare(run)
    surf = run_file(run, "surface"; dir = DIR)
    isfile(surf) || error("no $surf")
    eke = run_file(run, "eke"; dir = DIR)
    G, times, start, wet = NCDataset(surf) do ds
        λc, φc = f64(ds["λ_caa"][:]), f64(ds["φ_aca"][:])
        Δλ, Δφ = λc[2] - λc[1], φc[2] - φc[1]
        TOP = isfile(eke) ? (lv = NCDataset(file_levels, eke); lv === nothing ? 4.2 : lv[2][end] - lv[2][end-1]) : 4.2
        m = ds["inactive_nodes_ccc"]
        ((; λc, φc, Nx = length(λc), Ny = length(φc), Δλ, Δφ, λW = λc[1] - Δλ / 2, φS = φc[1] - Δφ / 2, TOP),
         f64(ds["time"][:]), DateTime(string(ds.attrib["start_date"])), (ndims(m) == 3 ? m[:, :, end] : m[:, :]) .== 0)
    end
    groups = Dict{Tuple{Int,Int},Vector{Int}}()
    for (n, t) in enumerate(times)
        t == 0 && continue
        d = start + Millisecond(round(Int, 1000t))
        push!(get!(groups, (year(d), month(d)), Int[]), n)
    end
    months = sort([k for (k, v) in groups if length(v) >= MIN_DAYS && k in BKEY])
    isempty(months) && error("$run: no month with $MIN_DAYS+ days of output and a B-SOSE record")
    @info "$run: $(length(months)) months $(label(first(months)))..$(label(last(months))), top cell 0-$(round(G.TOP, digits = 1)) m"

    missing_files = [(n, k) for n in (:temperature, :salinity) for k in months if !isfile(metadata_path(glorys_meta(G, n, k)))]
    if !isempty(missing_files)
        haskey(ENV, "COPERNICUSMARINE_SERVICE_USERNAME") && haskey(ENV, "COPERNICUSMARINE_SERVICE_PASSWORD") ||
            error("$(length(missing_files)) GLORYS monthly files to download, but no Copernicus credentials: `source .copernicus_env` first")
        @info "downloading $(length(missing_files)) GLORYS monthly files into $GLORYS_DIR"
        foreach(((n, k),) -> Downloads.download(glorys_meta(G, n, k)), missing_files)
    end

    # monthly fields: run, B-SOSE, GLORYS
    F = Dict{Tuple{String,String,Tuple{Int,Int}},Matrix{Float64}}()       # (source, var, month)
    NCDataset(surf) do ds
        rd(v, n) = (a = ds[v]; f64(ndims(a) == 4 ? a[:, :, 1, n] : a[:, :, n]))
        for k in months, v in ("T", "S")
            F[("run", v, k)] = ifelse.(wet, sum(rd(v, n) for n in groups[k]) ./ length(groups[k]), NaN)
        end
    end
    for k in months
        F[("B", "T", k)] = bsose_surface(G, BT, k); F[("B", "S", k)] = bsose_surface(G, BS, k)
        F[("G", "T", k)] = glorys_surface(G, :temperature, k); F[("G", "S", k)] = glorys_surface(G, :salinity, k)
    end
    @info "$run: B-SOSE and GLORYS on the run's cells"

    # cells wet in all three in every month; regions
    ok = reduce(.&, (isfinite.(F[(s, "S", k)]) for s in ("run", "B", "G") for k in months))
    coast = falses(G.Nx, G.Ny)
    for i in 1:G.Nx, j in 1:G.Ny
        (ok[i, j] && G.φc[j] < -60) || continue
        coast[i, j] = any(.!ok[max(1, i - COAST_CELLS):min(G.Nx, i + COAST_CELLS), max(1, j - COAST_CELLS):min(G.Ny, j + COAST_CELLS)])
    end
    lat = [G.φc[j] for _ in 1:G.Nx, j in 1:G.Ny]
    regions = [("coast", coast), ("offshore 70-60S", ok .& .!coast .& (lat .< -60)),
               ("60-55S", ok .& (-60 .<= lat .< -55)), ("55-50S", ok .& (-55 .<= lat .< -50)), ("50-45S", ok .& (-50 .<= lat .<= -45))]
    w = [cosd(G.φc[j]) for _ in 1:G.Nx, j in 1:G.Ny]
    wm(A, mask) = (m = mask .& isfinite.(A); s = sum(w[m]); s == 0 ? NaN : sum(A[m] .* w[m]) / s)

    excess(r, b, g, tol) = (hi = max(b, g); lo = min(b, g); r > hi + tol ? r - hi : r < lo - tol ? r - lo : 0.0)
    D = Dict{Tuple{String,String,Tuple{Int,Int}},Matrix{Float64}}()       # (quantity, var, month)
    for k in months, v in ("T", "S")
        r, b, g = F[("run", v, k)], F[("B", v, k)], F[("G", v, k)]
        D[("rB", v, k)] = r .- b; D[("rG", v, k)] = r .- g; D[("GB", v, k)] = g .- b
        D[("ex", v, k)] = excess.(r, b, g, TOL[v])
        D[("out", v, k)] = Float64.(D[("ex", v, k)] .!= 0)
    end

    "Excess of the MEAN fields over months ks: run, B and G averaged first; NaN off the common cells."
    mean_excess(v, ks) = (avg(src) = sum(F[(src, v, k)] for k in ks) ./ length(ks);
                          ifelse.(ok, excess.(avg("run"), avg("B"), avg("G"), TOL[v]), NaN))

    println("\n", "="^118)
    println("$run against the reanalysis ENVELOPE: B-SOSE monthly (B) and GLORYS monthly (G), top cell 0-$(round(G.TOP, digits = 1)) m")
    println("  run-B, run-G, G-B signed means; |G-B| the spread's size; out % = cell-months where the run is beyond both by more")
    println("  than TOL ($(TOL["T"]) °C, $(TOL["S"]) g/kg); excess = how far beyond (signed, 0 inside), averaged over all cells.")
    println("  MEAN FIELDS: the same on the season's (all months') mean of each field, eddies averaged out first: % of AREA")
    println("  outside, and its excess. Monthly out % is ~2/3 by chance where eddies dominate; read the mean-field columns.")
    println("="^118)
    for (v, f) in (("T", "%+7.2f"), ("S", "%+7.3f"))
        println("\n  $v ($(v == "T" ? "°C" : "g/kg"))")
        @printf("  %-16s %-4s | %7s %7s %7s %7s | %6s %8s | %10s %8s\n", "region", "", "run-B", "run-G", "G-B", "|G-B|",
                "out %", "excess", "mean out %", "excess")
        for (name, mask) in regions, s in 0:4
            ks = s == 0 ? months : [k for k in months if season(k[2]) == s]
            isempty(ks) && continue
            mq(q) = mean(wm(D[(q, v, k)], mask) for k in ks)
            spread = mean(wm(abs.(D[("GB", v, k)]), mask) for k in ks)
            exm = mean_excess(v, ks)
            mout, mex = 100 * wm(Float64.(exm .!= 0), mask), wm(exm, mask)
            @printf("  %-16s %-4s | %s %s %s %s | %6.1f %s | %10.1f %s\n", name, s == 0 ? "all" : SEASONS[s],
                    Printf.format(Printf.Format(f), mq("rB")), Printf.format(Printf.Format(f), mq("rG")),
                    Printf.format(Printf.Format(f), mq("GB")), Printf.format(Printf.Format(replace(f, "+" => "")), spread),
                    100 * mq("out"), Printf.format(Printf.Format(f * " "), mq("ex")), mout, Printf.format(Printf.Format(f * " "), mex))
            if s == 0
                key = replace(name, " " => "_")
                score(run, "1.6", "env_out_$(v)_$key", mout); score(run, "1.6", "env_excess_$(v)_$key", mex)
            end
        end
    end
    println("  (the first month or two sit near B by construction: the run starts from B-SOSE)")

    # figure: time-mean maps, all months and Dec-Feb
    djf = [k for k in months if season(k[2]) == 1]
    tm(q, v, ks) = isempty(ks) ? fill(NaN, G.Nx, G.Ny) : ifelse.(ok, sum(D[(q, v, k)] for k in ks) ./ length(ks), NaN)
    rows = [("T, all months", "T", months), ("S, all months", "S", months), ("T, Dec-Feb", "T", djf), ("S, Dec-Feb", "S", djf)]
    rows = [r for r in rows if !isempty(r[3])]
    fig = Figure(size = (1500, 300 * length(rows) + 80), fontsize = 12)
    Label(fig[0, 1:4], "$run against B-SOSE and GLORYS, surface 0-$(round(G.TOP, digits = 1)) m, $(label(first(months)))..$(label(last(months)))"; font = :bold)
    for (r, (title, v, ks)) in enumerate(rows), (c, (q, what)) in enumerate((("rB", "run − B-SOSE"), ("GB", "GLORYS − B-SOSE"),
                                                                            ("ex", "mean outside both (excess)")))
        ax = Axis(fig[r, c]; title = "$title: $what", aspect = DataAspect(), xticklabelsvisible = r == length(rows))
        hm = heatmap!(ax, G.λc, G.φc, q == "ex" ? mean_excess(v, ks) : tm(q, v, ks); colormap = :balance,
                      colorrange = (-LIM[v], LIM[v]), nan_color = :gray80)
        c == 3 && Colorbar(fig[r, 4], hm; label = v == "T" ? "°C" : "g/kg", height = Relative(0.8))
    end
    Label(fig[length(rows) + 1, 1:4], "excess (of the period's mean fields): the run minus the nearer edge of [min(B, G), max(B, G)] where beyond it by more than " *
          "TOL, else 0 (white). Red there: warmer/saltier than BOTH reanalyses; blue: colder/fresher than both.", fontsize = 11)
    out = joinpath(OUTDIR, "reanalyses_$(run).png")
    save(out, fig); @info "wrote $out"
end

foreach(compare, ARGS)
