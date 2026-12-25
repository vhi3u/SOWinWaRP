# ==============================================================================================
# bsose_forcing_adjustment.jl -- what B-SOSE's adjoint added to ERA5's air temperature, humidity, precipitation and
# downward shortwave and longwave over our box, and how large that is against ERA5 itself. Where these corrections are
# large, B-SOSE's state leans on them, and a forward model on raw ERA5 (ours) cannot be expected to match it there.
# Question that started it: our shelf is saltier than B-SOSE's and closer to the seals (MEOP); is B-SOSE's shelf fresh
# because the adjoint added precipitation there?
#
#     julia --project=. tools/bsose_forcing_adjustment.jl
#
# Login node (it needs the network). The winds are in tools/bsose_wind_adjustment.jl (negligible along 66/64/60S).
#
# SOURCE: the B-SOSE team's effective controls, https://sose.ucsd.edu/SO6/ITER154/CTRLS/xx_<var>.effective.0000000154.data
# ("the 156 ctrls were the same as 154"): forcing = ERA5 + xx. MITgcm EXF units: atemp K, aqh kg/kg, precip m/s,
# swdown and lwdown W/m². Float32 big-endian, 2160 x 630 per record, 885 records. Only the rows LAT_S..LAT_N of the
# records in START..STOP are read (one HTTP range request per record, capped at the expected size) and cached in
# BSOSE_DIR/xx_forcing/; a second run reads the cache.
#
# ASSUMED, NOT STATED BY THE TEAM (as in bsose_wind_adjustment.jl): record r covers XX_START + (r-1) XX_PERIOD,
# XX_START 2012-12-01, XX_PERIOD 5 days (885 x 5 d = 12.1 yr = B-SOSE's 2013-2024). Printed at the start.
#
# REGIONS (B-SOSE cells, ocean only, cos-latitude weighted): shelf (Depth < SHELF_DEPTH south of 63S), the lines 66S,
# 64S, 60S (the nearest B-SOSE row), pack (62-57S) and north (53-45S). ERA5 is averaged over the ERA5 points whose
# nearest B-SOSE cell is in the region.
# PRINTS per field: ERA5 and xx per region for the year, summer (SUMMER) and winter (WINTER), xx as % of ERA5; a monthly
# xx table; then two rough summaries: the precipitation correction as fresh water (m/yr, and g/kg per year over a 100 m
# column), and an open-water heat-flux equivalent of the five corrections (W/m², see the footnote it prints).
# WRITES OUTDIR/bsose_forcing/ (default plots/): bsose_forcing_adjustment_map_{year,winter,summer}.png (xx means, one
# panel per field, region outlines) and bsose_forcing_adjustment_lines.png (monthly ERA5 and ERA5 + xx, field x region).
# ENV: BSOSE_DIR (PACE data dir), OUTDIR (plots), START (2014-03-01), STOP (2015-03-01), LON (90,150), LAT_S (-70.5),
#      LAT_N (-45), WINTER (6,7,8,9,10), SUMMER (12,1,2), SHELF_DEPTH (1000) m, XX_START (2012-12-01),
#      XX_PERIOD (5) days, XX_URL (the CTRLS directory)
# ==============================================================================================

using NCDatasets, CairoMakie, Dates, Printf, Statistics

include(joinpath(@__DIR__, "..", "src", "data_paths.jl"))   # so_data_path: ERA5, MEOP, SPIRA in project storage
const BSOSE_DIR   = get(ENV, "BSOSE_DIR", "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
const OUTDIR      = joinpath(get(ENV, "OUTDIR", "plots"), "bsose_forcing")
const START       = DateTime(get(ENV, "START", "2014-03-01"))
const STOP        = DateTime(get(ENV, "STOP", "2015-03-01"))
const LON         = parse.(Float64, split(get(ENV, "LON", "90,150"), ','))
const LAT_S       = parse(Float64, get(ENV, "LAT_S", "-70.5"))
const LAT_N       = parse(Float64, get(ENV, "LAT_N", "-45"))
const WINTER      = parse.(Int, split(get(ENV, "WINTER", "6,7,8,9,10"), ','))
const SUMMER      = parse.(Int, split(get(ENV, "SUMMER", "12,1,2"), ','))
const SHELF_DEPTH = parse(Float64, get(ENV, "SHELF_DEPTH", "1000"))
const XX_START    = DateTime(get(ENV, "XX_START", "2012-12-01"))
const XX_PERIOD   = Day(parse(Int, get(ENV, "XX_PERIOD", "5")))
const XX_URL      = get(ENV, "XX_URL", "https://sose.ucsd.edu/SO6/ITER154/CTRLS")
const XX_NX, XX_NY, XX_NREC = 2160, 630, 885

# name, control variable, display unit, factor from EXF units to display, |xx| above which the read is wrong (EXF units)
const FIELDS = [(name = "atemp",  var = "atemp",  unit = "K",      scale = 1.0,          bad = 40.0),
                (name = "aqh",    var = "aqh",    unit = "g/kg",   scale = 1e3,          bad = 0.02),
                (name = "precip", var = "precip", unit = "mm/day", scale = 86400 * 1e3,  bad = 1e-5),
                (name = "swdown", var = "swdown", unit = "W/m²",   scale = 1.0,          bad = 1000.0),
                (name = "lwdown", var = "lwdown", unit = "W/m²",   scale = 1.0,          bad = 1000.0)]

f64(A) = Float64.(coalesce.(A, NaN))
ym(d) = (year(d), month(d))
label(k) = @sprintf("%04d-%02d", k...)
wmean(v, w) = (ok = isfinite.(v) .& (w .> 0); any(ok) ? sum(v[ok] .* w[ok]) / sum(w[ok]) : NaN)

# ── B-SOSE grid and regions ────────────────────────────────────────────────────────────────────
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
X, Y, D = xc[I], yc[J], depth[I, J]
ocean = D .> 0
area  = [cosd(y) for x in X, y in Y]
row(L) = argmin(abs.(Y .- L))
line_mask(L) = (m = falses(size(ocean)); m[:, row(L)] .= ocean[:, row(L)]; m)
const REGIONS = [("shelf",   ocean .& (D .< SHELF_DEPTH) .& [y < -63 for x in X, y in Y]),
                 ("66S",     line_mask(-66.0)),
                 ("64S",     line_mask(-64.0)),
                 ("60S",     line_mask(-60.0)),
                 ("pack",    ocean .& [-62 <= y <= -57 for x in X, y in Y]),
                 ("north",   ocean .& [-53 <= y <= -45 for x in X, y in Y])]
for (r, m) in REGIONS
    any(m) || error("region $r has no ocean cells in LAT_S..LAT_N, LON")
end

rec_t0(r) = XX_START + (r - 1) * XX_PERIOD
recs = [r for r in 1:XX_NREC if rec_t0(r) + XX_PERIOD > START && rec_t0(r) < STOP]
isempty(recs) && error("no control record overlaps $START..$STOP with XX_START $XX_START, XX_PERIOD $XX_PERIOD")
@info @sprintf("ASSUMED record timing: record r covers %s + (r-1)·%s; the last (885) ends %s. Records %d-%d cover %s to %s.",
               Date(XX_START), XX_PERIOD, Date(rec_t0(XX_NREC) + XX_PERIOD), first(recs), last(recs), Date(START), Date(STOP))
@info @sprintf("rows %d-%d (%.2f to %.2f), %d columns %.2f-%.2fE; %.1f MB per record and field, %d records",
               j1, j2, yc[j1], yc[j2], length(I), first(X), last(X), length(J) * XX_NX * 4 / 1e6, length(recs))

"One control over the band and `recs`: (columns I, rows J, records) in EXF units, cached in BSOSE_DIR/xx_forcing/."
function xx_band(f)
    dir = joinpath(BSOSE_DIR, "xx_forcing"); mkpath(dir)
    cache = joinpath(dir, @sprintf("xx_%s_rows%d-%d_rec%d-%d.nc", f.var, j1, j2, first(recs), last(recs)))
    if isfile(cache)
        A = NCDataset(d -> f64(d["xx"][:, :, :]), cache)
        size(A) == (length(I), length(J), length(recs)) && (@info "xx_$(f.var) from $cache"; return A)
        @warn "$cache has the wrong shape; reading again"
    end
    url = "$XX_URL/xx_$(f.var).effective.0000000154.data"
    A = zeros(length(I), length(J), length(recs))
    nbytes = length(J) * XX_NX * 4
    tmp = tempname()
    for (q, r) in enumerate(recs)
        a = ((r - 1) * XX_NY * XX_NX + (j1 - 1) * XX_NX) * 4
        run(`curl -sS -f --retry 3 -m 300 --max-filesize $(nbytes + 1024) -r $(a)-$(a + nbytes - 1) -o $tmp $url`)
        filesize(tmp) == nbytes || error("xx_$(f.var) record $r: got $(filesize(tmp)) bytes, expected $nbytes (range not honoured?)")
        raw = ntoh.(reinterpret(Float32, read(tmp)))                # MITgcm writes big-endian
        A[:, :, q] = reshape(Float64.(raw), XX_NX, length(J))[I, :]
        q == 1 && @info @sprintf("xx_%s record %d: %.3g to %.3g %s over the box (mean |x| %.3g)", f.var, r,
                                 f.scale * minimum(A[:, :, 1]), f.scale * maximum(A[:, :, 1]), f.unit,
                                 f.scale * mean(abs, A[:, :, 1]))
        maximum(abs, A[:, :, q]) < f.bad ||
            error("xx_$(f.var) record $r reaches $(maximum(abs, A[:, :, q])) (EXF units): wrong byte order, offset or units")
        q % 20 == 0 && @info "xx_$(f.var): $q of $(length(recs)) records"
    end
    rm(tmp; force = true)
    NCDataset(cache, "c") do d
        defDim(d, "lon", length(I)); defDim(d, "lat", length(J)); defDim(d, "record", length(recs))
        defVar(d, "lon", X, ("lon",)); defVar(d, "lat", Y, ("lat",))
        defVar(d, "record", Float64.(recs), ("record",))
        v = defVar(d, "xx", Float32, ("lon", "lat", "record")); v[:, :, :] = Float32.(A)
        d.attrib["source"] = url; d.attrib["assumed_timing"] = "record r covers $(XX_START) + (r-1) x $(XX_PERIOD)"
    end
    @info "cached $cache"
    return A
end

# monthly means, weighted by the days of each record inside the month; display units
months = unique([ym(d) for d in START:Day(1):STOP - Day(1)])
function monthly(A, scale)
    out = Dict{Tuple{Int,Int}, Matrix{Float64}}()
    for k in months
        m0 = DateTime(k[1], k[2], 1); m1 = m0 + Month(1)
        w = [max(0, Dates.value(min(rec_t0(r) + XX_PERIOD, m1) - max(rec_t0(r), m0))) for r in recs]
        sum(w) > 0 || continue
        M = scale .* sum(w[q] .* A[:, :, q] for q in eachindex(recs) if w[q] > 0) ./ sum(w)
        M[.!ocean] .= NaN
        out[k] = M
    end
    out
end
XX = Dict(f.name => monthly(xx_band(f), f.scale) for f in FIELDS)

# ── ERA5, monthly region means in display units (our runs' forcing files) ─────────────────────
era5dir = so_data_path("era5")
"year => the ERA5 file with variable `short` covering the box (the longest, if several)."
function era5_files(short)
    cand = Dict{Int, Vector{Tuple{Int, String}}}()
    for f in readdir(era5dir; join = true)
        endswith(f, ".nc") || continue
        NCDataset(f) do d
            haskey(d, short) || return
            lo, la = f64(d["longitude"][:]), f64(d["latitude"][:])
            (minimum(lo) <= LON[1] && maximum(lo) >= LON[2] && minimum(la) <= -66 && maximum(la) >= -53) || return
            push!(get!(cand, year(first(d["valid_time"][:])), Tuple{Int, String}[]), (length(d["valid_time"][:]), f))
        end
    end
    Dict(y => last(first(sort(c; rev = true))) for (y, c) in cand)
end
files = Dict(s => era5_files(s) for s in ("t2m", "d2m", "sp", "tp", "ssrd", "strd"))

# saturation vapour pressure (Pa) over water at dew point Td (K), and specific humidity (kg/kg) at pressure p (Pa)
e_sat(Td) = 611.21 * exp(17.502 * (Td - 273.16) / (Td - 32.19))
q_spec(Td, p) = (e = e_sat(Td); 0.622 * e / (p - 0.378 * e))

ERA = Dict(f.name => Dict{Tuple{Int,Int}, Vector{Float64}}() for f in FIELDS)   # field => month => per region
for y in sort(unique(first.(months)))
    have(s) = haskey(files[s], y)
    for (fname, shorts) in (("atemp", ["t2m"]), ("aqh", ["d2m", "sp"]), ("precip", ["tp"]), ("swdown", ["ssrd"]), ("lwdown", ["strd"]))
        all(have, shorts[1:1]) || (@warn "no ERA5 $(shorts[1]) for $y in $era5dir: $fname has no ERA5 reference"; continue)
        ds = [have(s) ? NCDataset(files[s][y]) : nothing for s in shorts]
        d1 = ds[1]
        lo, la = f64(d1["longitude"][:]), f64(d1["latitude"][:])
        ei = findall(x -> LON[1] <= x <= LON[2], lo); ej = findall(y -> LAT_S <= y <= LAT_N, la)
        # each ERA5 point takes the regions of its nearest B-SOSE cell
        bi = [argmin(abs.(X .- lo[i])) for i in ei]; bj = [argmin(abs.(Y .- la[j])) for j in ej]
        rmask = [[m[bi[a], bj[b]] for a in eachindex(ei), b in eachindex(ej)] for (_, m) in REGIONS]
        w = [cosd(la[j]) for i in ei, j in ej]
        tt = DateTime.(d1["valid_time"][:])
        for k in months
            k[1] == y || continue
            hs = findall(t -> ym(t) == k, tt); isempty(hs) && continue
            M = if fname == "atemp"
                dropdims(mean(f64(d1["t2m"][ei, ej, hs]); dims = 3); dims = 3) .- 273.15     # °C, for display
            elseif fname == "aqh"
                Td = f64(d1["d2m"][ei, ej, hs])
                p = ds[2] === nothing ? fill(101325.0, size(Td)) : f64(ds[2]["sp"][ei, ej, hs])
                ds[2] === nothing && k == months[1] && @warn "no ERA5 sp: humidity at 1013.25 hPa"
                1e3 .* dropdims(mean(q_spec.(Td, p); dims = 3); dims = 3)
            elseif fname == "precip"
                86400 * 1e3 / 3600 .* dropdims(mean(f64(d1["tp"][ei, ej, hs]); dims = 3); dims = 3)   # m per hour -> mm/day
            else
                dropdims(mean(f64(d1[fname == "swdown" ? "ssrd" : "strd"][ei, ej, hs]); dims = 3); dims = 3) ./ 3600  # J/m² per hour -> W/m²
            end
            ERA[fname][k] = [wmean(vec(M), vec(w .* m)) for m in rmask]
        end
        foreach(d -> d === nothing || close(d), ds)
    end
end

# ── tables ─────────────────────────────────────────────────────────────────────────────────────
rnames = first.(REGIONS)
xxreg(name, k) = [wmean(vec(XX[name][k]), vec(area .* m)) for (_, m) in REGIONS]
mk = [k for k in months if haskey(XX["atemp"], k)]
season(ks, set) = [k for k in ks if k[2] in set]
meanor(v) = isempty(v) ? NaN : mean(v)
avg(name, ks, src) = [meanor(filter(isfinite, [src(name, k)[r] for k in ks])) for r in eachindex(REGIONS)]
eraf(name, k) = get(ERA[name], k, fill(NaN, length(REGIONS)))

println("\n", "="^118)
println("B-SOSE's forcing corrections (xx, added to ERA5) against ERA5 itself, $(Date(START)) to $(Date(STOP)); ASSUMED record timing")
println("="^118)
for f in FIELDS
    println("\n  ", f.name, " (", f.unit, f.name == "atemp" ? "; ERA5 column in °C, xx in K" : "", ")")
    @printf("  %-8s", ""); foreach(r -> @printf(" | %-22s", r), rnames); println()
    @printf("  %-8s", ""); foreach(_ -> @printf(" | %7s %7s %6s", "ERA5", "xx", "xx%"), rnames); println()
    for (sname, ks) in (("year", mk), ("summer", season(mk, SUMMER)), ("winter", season(mk, WINTER)))
        e, x = avg(f.name, ks, eraf), avg(f.name, ks, xxreg)
        @printf("  %-8s", sname)
        for r in eachindex(REGIONS)
            pct = f.name == "atemp" ? NaN : 100x[r] / e[r]
            @printf(" | %7.3g %7.3g %6s", e[r], x[r], isfinite(pct) ? @sprintf("%+.0f", pct) : "")
        end
        println()
    end
end

println("\n  monthly xx per region")
for f in FIELDS
    @printf("\n  %-7s %-7s", f.name, f.unit); foreach(r -> @printf(" %8s", r), rnames); println()
    for k in mk
        @printf("  %-15s", label(k)); foreach(v -> @printf(" %8.3g", v), xxreg(f.name, k)); println()
    end
end

# rough summaries
println("\n  precipitation correction as fresh water")
xp = avg("precip", mk, xxreg); ep = avg("precip", mk, eraf)
@printf("  %-26s", ""); foreach(r -> @printf(" %8s", r), rnames); println()
@printf("  %-26s", "ERA5 m/yr");                foreach(v -> @printf(" %8.3f", v * 365.25e-3), ep); println()
@printf("  %-26s", "xx m/yr");                  foreach(v -> @printf(" %8.3f", v * 365.25e-3), xp); println()
@printf("  %-26s", "xx g/kg per yr over 100 m"); foreach(v -> @printf(" %8.3f", -34.5 * v * 365.25e-3 / 100), xp); println()

println("\n  open-water heat-flux equivalent of the corrections, W/m² (+ = more heat into the ocean)")
heat(ks) = (0.93 .* avg("swdown", ks, xxreg) .+ 0.95 .* avg("lwdown", ks, xxreg) .+
            12.5 .* avg("atemp", ks, xxreg) .+ 31.0 .* avg("aqh", ks, xxreg))
@printf("  %-26s", ""); foreach(r -> @printf(" %8s", r), rnames); println()
for (sname, ks) in (("year", mk), ("summer", season(mk, SUMMER)), ("winter", season(mk, WINTER)))
    @printf("  %-26s", sname); foreach(v -> @printf(" %8.1f", v), heat(ks)); println()
end
println("  ROUGH: 0.93 xx_sw (albedo 0.07) + 0.95 xx_lw (emissivity) + 12.5 W/m²/K xx_atemp + 31 W/m² per g/kg xx_aqh")
println("  (ρa 1.3, Ch = Ce = 1.2e-3, U = 8 m/s). Over ice the sensible and latent parts act on the ice, not the ocean.")

# ── figures ────────────────────────────────────────────────────────────────────────────────────
mkpath(OUTDIR)
pctl(v, p) = (s = sort(filter(isfinite, v)); isempty(s) ? 1.0 : s[clamp(round(Int, p * length(s)), 1, length(s))])
for (sname, ks) in (("year", mk), ("winter", season(mk, WINTER)), ("summer", season(mk, SUMMER)))
    isempty(ks) && continue
    fig = Figure(size = (1500, 1250))
    for (n, f) in enumerate(FIELDS)
        M = mean(XX[f.name][k] for k in ks)
        lim = max(pctl(abs.(vec(M)), 0.98), 1e-6)
        ax = Axis(fig[(n - 1) ÷ 2 + 1, 2((n - 1) % 2) + 1], title = "xx_$(f.name), $sname mean ($(f.unit))",
                  xlabel = "longitude", ylabel = "latitude")
        hm = heatmap!(ax, X, Y, M, colormap = :balance, colorrange = (-lim, lim), nan_color = :gray80)
        contour!(ax, X, Y, D, levels = [SHELF_DEPTH], color = :black, linewidth = 0.7)
        hlines!(ax, [-66, -64, -60], color = :green, linestyle = :dash, linewidth = 0.8)
        hlines!(ax, [-62, -57, -53], color = :purple, linestyle = :dot, linewidth = 0.8)
        Colorbar(fig[(n - 1) ÷ 2 + 1, 2((n - 1) % 2) + 2], hm)
    end
    Label(fig[4, 1:4], "Black: $(round(Int, SHELF_DEPTH)) m isobath (shelf south of 63S). Green: 66, 64, 60S. Purple: pack 62-57S, north of 53S.\n" *
          "Red = B-SOSE adds (warmer, moister, wetter, more radiation). Timing ASSUMED: record r from $(Date(XX_START)) every $(XX_PERIOD).",
          fontsize = 12, tellwidth = false)   # its own row: a Label sharing row 3 set that row's height (lwdown squashed)
    p = joinpath(OUTDIR, "bsose_forcing_adjustment_map_$(sname).png"); save(p, fig); @info "wrote $p"
end

md(k) = datetime2unix(DateTime(k[1], k[2], 15))
tick = (md.(mk[1:3:end]), label.(mk[1:3:end]))
fig = Figure(size = (2200, 1500))
for (n, f) in enumerate(FIELDS), (r, rn) in enumerate(rnames)
    ax = Axis(fig[n, r], title = "$(f.name) $rn", ylabel = n == 1 && f.name == "atemp" ? "°C" : f.unit,
              xticks = tick, xticklabelrotation = π / 4, titlesize = 12)
    e = [eraf(f.name, k)[r] for k in mk]; x = [xxreg(f.name, k)[r] for k in mk]
    scatterlines!(ax, md.(mk), e, color = :gray50, markersize = 5, label = "ERA5 (our runs)")
    scatterlines!(ax, md.(mk), e .+ x, color = :black, markersize = 5, label = "ERA5 + xx (B-SOSE)")
    n == 1 && r == 1 && axislegend(ax, position = :lb, framevisible = false, labelsize = 10)
end
p = joinpath(OUTDIR, "bsose_forcing_adjustment_lines.png"); save(p, fig); @info "wrote $p"
