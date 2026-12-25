# ==============================================================================================
# bsose_wind_adjustment.jl -- what B-SOSE's adjoint did to the ERA5 10 m wind near the coast. Is its northward wind at
# 66-64S weaker than the raw ERA5 our runs use? (Our ice drifts north ~1 cm/s too fast there even with B-SOSE's ice
# thickness and a near-B-SOSE current: memory ice-drift-slower-than-bsose.)
#
#     julia --project=. tools/bsose_wind_adjustment.jl
#
# By hand, on the login node (it needs the network). SOURCE: the B-SOSE team's effective atmospheric controls,
# https://sose.ucsd.edu/SO6/ITER154/CTRLS/xx_{uwind,vwind}.effective.0000000154.data ("the 156 ctrls were the same as
# 154"): forcing = ERA5 + xx. Each is float32 big-endian (MITgcm), 2160 x 630 per record, 885 records, 4.5 GB. Only the
# rows of the band LAT_S..LAT_N of the records in START..STOP are read, one HTTP range request per record (curl, capped
# at the expected size, so a server ignoring the range cannot stream the whole file), and cached in
# BSOSE_DIR/xx_wind/ (a NetCDF per variable and period); a second run reads the cache.
#
# ASSUMED, NOT STATED BY THE TEAM: record r covers [XX_START + (r-1) XX_PERIOD, XX_START + r XX_PERIOD), XX_START
# 2012-12-01 (the 2022 setup's data.ctrl startdate) and XX_PERIOD 5 days: 885 x 5 days = 12.1 years, B-SOSE's
# 2013-2024 run; the 2022 setup's 14 days would be 34 years. Rows 1:588 are B-SOSE's cell rows (YC), as in the 2160 x
# 630 SIvice files (memory: bsose-dataset-quirks). Printed at the start; change XX_START/XX_PERIOD if the team says else.
#
# PRINTS per line (LINES, default 66S, 64S, 60S: the B-SOSE row nearest) and month: ERA5 u10, v10 (our forcing files,
# BSOSE_DIR/era5, mean over the line's longitudes) and xx_u, xx_v (mean over the line's ocean cells), m/s, and the
# winter (WINTER) means. WRITES OUTDIR/bsose_wind/ (default plots/): bsose_wind_adjustment_map.png (winter-mean
# adjustment: xx_v colour, xx arrows, the lines) and bsose_wind_adjustment_lines.png (monthly ERA5 and ERA5 + xx per
# line, u and v).
# ENV: BSOSE_DIR (PACE data dir), OUTDIR (plots), START (2014-03-01), STOP (2015-03-01), LINES (-66,-64,-60),
#      LON (90,150), LAT_S (-70.5), LAT_N (-55), WINTER (6,7,8,9,10), XX_START (2012-12-01), XX_PERIOD (5) days,
#      XX_URL (the CTRLS directory)
# ==============================================================================================

using NCDatasets, CairoMakie, Dates, Printf, Statistics

include(joinpath(@__DIR__, "..", "src", "data_paths.jl"))   # so_data_path: ERA5, MEOP, SPIRA in project storage
const BSOSE_DIR = get(ENV, "BSOSE_DIR", "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
const OUTDIR    = joinpath(get(ENV, "OUTDIR", "plots"), "bsose_wind")
const START     = DateTime(get(ENV, "START", "2014-03-01"))
const STOP      = DateTime(get(ENV, "STOP", "2015-03-01"))
const LINES     = parse.(Float64, split(get(ENV, "LINES", "-66,-64,-60"), ','))
const LON       = parse.(Float64, split(get(ENV, "LON", "90,150"), ','))
const LAT_S     = parse(Float64, get(ENV, "LAT_S", "-70.5"))
const LAT_N     = parse(Float64, get(ENV, "LAT_N", "-55"))
const WINTER    = parse.(Int, split(get(ENV, "WINTER", "6,7,8,9,10"), ','))
const XX_START  = DateTime(get(ENV, "XX_START", "2012-12-01"))
const XX_PERIOD = Day(parse(Int, get(ENV, "XX_PERIOD", "5")))
const XX_URL    = get(ENV, "XX_URL", "https://sose.ucsd.edu/SO6/ITER154/CTRLS")
const XX_NX, XX_NY, XX_NREC = 2160, 630, 885

f64(A) = Float64.(coalesce.(A, NaN))
nanmean(v) = (w = filter(isfinite, v); isempty(w) ? NaN : mean(w))
ym(d) = (year(d), month(d))
label(k) = @sprintf("%04d-%02d", k...)
lname(L) = @sprintf("%.0fS", -L)

# ── B-SOSE grid (588 cell rows) ────────────────────────────────────────────────────────────────
geom = joinpath(BSOSE_DIR, "surfTflx_bsoseI156_2013to2024_monthly.nc")
isfile(geom) || error("$geom not found (B-SOSE XC, YC, Depth); set BSOSE_DIR")
xc, yc, depth = NCDataset(geom) do d
    x = f64(d["XC"][:]); y = f64(d["YC"][:])
    (ndims(x) == 1 ? x : x[:, 1]), (ndims(y) == 1 ? y : y[1, :]), f64(d["Depth"][:, :])
end
length(xc) == XX_NX || error("B-SOSE has $(length(xc)) columns, the controls $XX_NX")
I  = findall(x -> LON[1] <= x <= LON[2], xc)
j1 = findfirst(y -> y >= LAT_S, yc); j2 = findlast(y -> y <= LAT_N, yc)
J  = j1:j2
jl = [argmin(abs.(yc .- L)) for L in LINES]
all(j -> j in J, jl) || error("a line in $LINES is outside LAT_S..LAT_N")
ocean = depth[I, J] .> 0

# records whose period overlaps START..STOP
rec_t0(r) = XX_START + (r - 1) * XX_PERIOD
recs = [r for r in 1:XX_NREC if rec_t0(r) + XX_PERIOD > START && rec_t0(r) < STOP]
isempty(recs) && error("no control record overlaps $START..$STOP with XX_START $XX_START, XX_PERIOD $XX_PERIOD")
@info @sprintf("ASSUMED record timing: record r covers %s + (r-1)·%s; the last (885) ends %s. Records %d-%d cover %s to %s.",
               Date(XX_START), XX_PERIOD, Date(rec_t0(XX_NREC) + XX_PERIOD), first(recs), last(recs), Date(START), Date(STOP))
@info @sprintf("rows %d-%d (%.2f to %.2f), %d columns %.2f-%.2fE; %.1f MB per record and variable",
               j1, j2, yc[j1], yc[j2], length(I), xc[first(I)], xc[last(I)], length(J) * XX_NX * 4 / 1e6)

"The band of one variable over `recs`: (columns I, rows J, records), cached in BSOSE_DIR/xx_wind/."
function xx_band(var)
    dir = joinpath(BSOSE_DIR, "xx_wind"); mkpath(dir)
    cache = joinpath(dir, @sprintf("xx_%s_rows%d-%d_rec%d-%d.nc", var, j1, j2, first(recs), last(recs)))
    if isfile(cache)
        A = NCDataset(d -> f64(d["xx"][:, :, :]), cache)
        size(A) == (length(I), length(J), length(recs)) && (@info "xx_$var from $cache"; return A)
        @warn "$cache has the wrong shape; reading again"
    end
    url = "$XX_URL/xx_$var.effective.0000000154.data"
    A = zeros(length(I), length(J), length(recs))
    nbytes = length(J) * XX_NX * 4
    tmp = tempname()
    for (q, r) in enumerate(recs)
        a = ((r - 1) * XX_NY * XX_NX + (j1 - 1) * XX_NX) * 4
        run(`curl -sS -f --retry 3 -m 300 --max-filesize $(nbytes + 1024) -r $(a)-$(a + nbytes - 1) -o $tmp $url`)
        filesize(tmp) == nbytes || error("xx_$var record $r: got $(filesize(tmp)) bytes, expected $nbytes (range not honoured?)")
        raw = ntoh.(reinterpret(Float32, read(tmp)))                # MITgcm writes big-endian
        R = reshape(Float64.(raw), XX_NX, length(J))
        A[:, :, q] = R[I, :]
        q == 1 && @info @sprintf("xx_%s record %d: %.2f to %.2f m/s over the box (mean |x| %.2f)", var, r,
                                 minimum(A[:, :, 1]), maximum(A[:, :, 1]), mean(abs, A[:, :, 1]))
        maximum(abs, A[:, :, q]) < 50 || error("xx_$var record $r reaches $(maximum(abs, A[:, :, q])) m/s: wrong byte order or offset")
        q % 10 == 0 && @info "xx_$var: $q of $(length(recs)) records"
    end
    rm(tmp; force = true)
    NCDataset(cache, "c") do d
        defDim(d, "lon", length(I)); defDim(d, "lat", length(J)); defDim(d, "record", length(recs))
        defVar(d, "lon", xc[I], ("lon",)); defVar(d, "lat", yc[J], ("lat",))
        defVar(d, "record", Float64.(recs), ("record",))
        v = defVar(d, "xx", Float32, ("lon", "lat", "record")); v[:, :, :] = Float32.(A)
        d.attrib["source"] = url; d.attrib["assumed_timing"] = "record r covers $(XX_START) + (r-1) x $(XX_PERIOD)"
    end
    @info "cached $cache"
    return A
end
XU, XV = xx_band("uwind"), xx_band("vwind")

# monthly means of the controls, weighted by days of each record inside the month
months = unique([ym(d) for d in START:Day(1):STOP - Day(1)])
function monthly(A)
    out = Dict{Tuple{Int,Int}, Matrix{Float64}}()
    for k in months
        m0 = DateTime(k[1], k[2], 1); m1 = m0 + Month(1)
        w = [max(0, Dates.value(min(rec_t0(r) + XX_PERIOD, m1) - max(rec_t0(r), m0))) for r in recs]
        sum(w) > 0 || continue
        out[k] = sum(w[q] .* A[:, :, q] for q in eachindex(recs) if w[q] > 0) ./ sum(w)
    end
    out
end
MU, MV = monthly(XU), monthly(XV)

# ── ERA5 10 m wind on the lines, monthly (the run's own forcing files) ────────────────────────
era5dir = so_data_path("era5")
function era5_files(short)
    cand = Dict{Int, Vector{Tuple{Int, String}}}()
    for f in readdir(era5dir; join = true)
        endswith(f, ".nc") || continue
        NCDataset(f) do d
            haskey(d, short) || return
            lo, la = f64(d["longitude"][:]), f64(d["latitude"][:])
            (minimum(lo) <= LON[1] && maximum(lo) >= LON[2] && minimum(la) <= minimum(LINES) && maximum(la) >= maximum(LINES)) || return
            push!(get!(cand, year(first(d["valid_time"][:])), Tuple{Int, String}[]), (length(d["valid_time"][:]), f))
        end
    end
    Dict(y => last(first(sort(c; rev = true))) for (y, c) in cand)
end
fu, fv = era5_files("u10"), era5_files("v10")
eu = Dict{Tuple{Int,Int}, Vector{Float64}}(); ev = Dict{Tuple{Int,Int}, Vector{Float64}}()   # per month, per line
for y in sort(unique(first.(months)))
    (haskey(fu, y) && haskey(fv, y)) || (@warn "no ERA5 u10/v10 file for $y in $era5dir"; continue)
    du, dv = NCDataset(fu[y]), NCDataset(fv[y])
    lo, la = f64(du["longitude"][:]), f64(du["latitude"][:])
    ei = findall(x -> LON[1] <= x <= LON[2], lo); ej = [argmin(abs.(la .- L)) for L in LINES]
    tt = DateTime.(du["valid_time"][:])
    for k in months
        k[1] == y || continue
        hs = findall(t -> ym(t) == k, tt); isempty(hs) && continue
        eu[k] = [mean(f64(du["u10"][ei, j, hs])) for j in ej]
        ev[k] = [mean(f64(dv["v10"][ei, j, hs])) for j in ej]
    end
    close(du); close(dv)
end

# ── table ──────────────────────────────────────────────────────────────────────────────────────
jj = jl .- j1 .+ 1
linemean(M, l) = nanmean(ifelse.(ocean[:, jj[l]], M[:, jj[l]], NaN))
println("\n", "="^100)
println("B-SOSE's 10 m wind adjustment (xx, added to ERA5) against ERA5, m/s; ASSUMED record timing (header)")
println("="^100)
for (l, L) in enumerate(LINES)
    @printf("\n  %s (B-SOSE row %.3f)\n  month    |  ERA5 u10  ERA5 v10 |   xx u    xx v  | ERA5+xx u  ERA5+xx v\n", lname(L), yc[jl[l]])
    acc = [Float64[] for _ in 1:4]
    for k in months
        haskey(MU, k) || continue
        a, b = get(eu, k, fill(NaN, length(LINES)))[l], get(ev, k, fill(NaN, length(LINES)))[l]
        xu, xv = linemean(MU[k], l), linemean(MV[k], l)
        @printf("  %s  |  %7.2f  %7.2f  | %6.2f  %6.2f  |  %7.2f    %7.2f\n", label(k), a, b, xu, xv, a + xu, b + xv)
        k[2] in WINTER && foreach(((v, x),) -> push!(v, x), zip(acc, (a, b, xu, xv)))
    end
    m = nanmean.(acc)
    @printf("  winter   |  %7.2f  %7.2f  | %6.2f  %6.2f  |  %7.2f    %7.2f   (v: %+.0f %% of ERA5's)\n",
            m[1], m[2], m[3], m[4], m[1] + m[3], m[2] + m[4], 100m[4] / m[2])
end

# ── figures ────────────────────────────────────────────────────────────────────────────────────
mkpath(OUTDIR)
wk = [k for k in months if k[2] in WINTER && haskey(MU, k)]
if !isempty(wk)
    WU = mean(MU[k] for k in wk); WV = mean(MV[k] for k in wk)
    WU[.!ocean] .= NaN; WV[.!ocean] .= NaN
    lim = max(0.5, maximum(abs, filter(isfinite, WV)))
    fig = Figure(size = (1300, 600))
    ax = Axis(fig[1, 1], title = "B-SOSE wind adjustment, winter mean ($(join(monthabbr.(WINTER), ","))): xx_v colour, xx arrows",
              xlabel = "longitude", ylabel = "latitude")
    hm = heatmap!(ax, xc[I], yc[J], WV, colormap = :balance, colorrange = (-lim, lim), nan_color = :gray80)
    st = 8
    xs = [xc[I][i] for i in 1:st:length(I), j in 1:st:length(J) if isfinite(WU[i, j])]
    ys = [yc[J][j] for i in 1:st:length(I), j in 1:st:length(J) if isfinite(WU[i, j])]
    us = [WU[i, j] for i in 1:st:length(I), j in 1:st:length(J) if isfinite(WU[i, j])]
    vs = [WV[i, j] for i in 1:st:length(I), j in 1:st:length(J) if isfinite(WU[i, j])]
    arrows2d!(ax, xs, ys, us, vs; lengthscale = 1.0, color = :black, shaftwidth = 1, tipwidth = 5, tiplength = 5, minshaftlength = 0)
    hlines!(ax, LINES, color = :green, linestyle = :dash)
    Colorbar(fig[1, 2], hm, label = "xx_v (m/s); red: B-SOSE's wind more northward than ERA5")
    Label(fig[2, 1], "Arrows: 1° = 1 m/s. Timing ASSUMED (record r from $(Date(XX_START)) every $(XX_PERIOD)).", fontsize = 12)
    p = joinpath(OUTDIR, "bsose_wind_adjustment_map.png"); save(p, fig); @info "wrote $p"
end

fig = Figure(size = (1200, 300length(LINES) + 100))
md(k) = DateTime(k[1], k[2], 15)
mk = [k for k in months if haskey(MU, k)]
tick = (datetime2unix.(md.(mk[1:2:end])), label.(mk[1:2:end]))
for (l, L) in enumerate(LINES), (c, (name, E, M)) in enumerate((("u10", eu, MU), ("v10", ev, MV)))
    local ax = Axis(fig[l, c], title = "$(lname(L)) $name", ylabel = "m/s", xticks = tick, xticklabelrotation = π / 4)
    hlines!(ax, 0, color = :gray70)
    e = [get(E, k, fill(NaN, length(LINES)))[l] for k in mk]
    x = [linemean(M[k], l) for k in mk]
    scatterlines!(ax, datetime2unix.(md.(mk)), e, color = :gray40, label = "ERA5 (our runs)")
    scatterlines!(ax, datetime2unix.(md.(mk)), e .+ x, color = :black, label = "ERA5 + xx (B-SOSE)")
    l == 1 && c == 1 && axislegend(ax, position = :lb, framevisible = false, labelsize = 10)
end
p = joinpath(OUTDIR, "bsose_wind_adjustment_lines.png"); save(p, fig); @info "wrote $p"
