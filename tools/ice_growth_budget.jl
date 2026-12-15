# ==============================================================================================
# ice_growth_budget.jl -- what grows and melts a run's sea ice, the air above or the ocean below,
# by latitude band and calendar month, against B-SOSE's change in ice volume.
#
#     julia --project=. tools/ice_growth_budget.jl 2Y_nested_bsose_ggl_hj_pr207
#     julia --project=. tools/ice_growth_budget.jl 2Y_nested_bsose_ggl_hj_pr207
#
# NEEDS <RUN>_sea_ice.nc (daily h, ℵ snapshots) and <RUN>_sea_ice_fluxes.nc (daily means), the
# second written by examples/sowinwarp_nested_bsose_{ggl,catke}.jl from 2026-11-17 on.
#
# THE BUDGET. Ice volume V = Σ h·ℵ·A over a band, in km³ per month, positive = more ice:
#     total    ΔV between the snapshots that bound the month's daily windows
#     thermo   ∫ ice_mass_tendency / ρᵢ: freezing and melting, all of it (ClimaSeaIce's own diagnostic)
#     ocean    -∫ interface_heat / (ρᵢ L): ice melted from below by ocean heat (always ≤ 0)
#     frazil   -∫ frazil_heat / (ρᵢ L): ice formed from water cooled below freezing (≥ 0)
#     air      thermo - ocean - frazil: what the air does through the top of the ice
#     drift    total - thermo: ice carried in or out of the band. Over the whole domain it is the
#              ice crossing the open sides (and any remapping error).
# ClimaSeaIce's slab grows at (top - bottom)/(ρᵢ L), every flux positive upward, and the bottom
# flux is interface + frazil, so the split is exact up to the mass tendency's bookkeeping of
# new ice in open water. As a check, `air≈` is top_heat/(ρᵢ L) integrated the same way; it and
# `air` should agree to within the growth that conduction lags.
#
# THE AIR, IN W/m² (winter months only, per ICE area, weighted by ℵ·A each day): sensible, latent,
# upwelling longwave, absorbed longwave and shortwave (both < 0, downward), and their sum. Positive
# = the ice loses heat to the air = it grows. Compare a band's sum with what its ice needs: 1 cm/day
# of growth is 35 W/m² (ρᵢ L = 3.0e8 J/m³).
#
# B-SOSE (BSOSE_DIR, optional): ΔV per band and month from its 5-day SIheff, the window centres
# interpolated to the same month boundaries. Its growth/drift split (2026-12-09): drift EXACTLY from its
# 5-day SIuheff/SIvheff across every band edge and the open sides (BSOSE_DIR), freezing = ΔV - drift.
# (Freezing from its monthly AtmQnet + oceQnet came out ~2x what its transports allow, and was dropped.)
# B-SOSE wrote no SIdHb* diagnostics, so it has no air/ocean split.
#
# DRIFT AS SALT (after Gülk et al. 2024 eq. 6): ice carried out of a band leaves its brine behind and
# takes its fresh water elsewhere. Per band and ice year (March to February, whole years only) and per
# freezing season (SEASON, default 3-10), the drift as the salinity it is worth over the band's top H
# metres:  ΔS = -DSI · ρᵢ · drift / (A_band · H · ρ₀),  + = saltier (net export). Beside it, the same for
# thermo: over a whole year with no net change in volume the two cancel; in a band that exports ice,
# thermo is the brine made and drift the share whose melt water does not come back. B-SOSE's band drift
# is not known (only its total), so compare across runs and with the run's salinity bias.
#
# WRITES (OUTDIR, default plots/): <RUN>_ice_growth_budget.png, one panel per band, km³/month.
# ENV: DIR (run files, default .), OUTDIR, BSOSE_DIR, BANDS (default -70,-65,-60,-55,-50,-45),
#      WINTER (months for the pooled W/m² table, default 5,6,7,8,9; a second table splits every month), SEASON (3,4,5,6,7,8,9,10),
#      SALT_H (m, default 50), DSI (ocean minus ice salinity, g/kg, default 30).
# ==============================================================================================

@isdefined(run_file) || include(joinpath(@__DIR__, "..", "src", "run_registry.jl"))   # run_file: output/<run>/
using NCDatasets, CairoMakie, Dates, Printf, Statistics

ENV["HDF5_USE_FILE_LOCKING"] = "FALSE"   # safe on a run that is still writing

RUN = isempty(ARGS) ? get(ENV, "RUN", "") : ARGS[1]
isempty(RUN) && error("give the run name: julia --project=. tools/ice_growth_budget.jl <RUN>")
DIR       = get(ENV, "DIR", ".")
OUTDIR    = get(ENV, "OUTDIR", "plots")
BSOSE_DIR = get(ENV, "BSOSE_DIR", "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
EDGES     = parse.(Float64, split(get(ENV, "BANDS", "-70,-65,-60,-55,-50,-45"), ','))
WINTER    = parse.(Int, split(get(ENV, "WINTER", "5,6,7,8,9"), ','))
SEASON    = parse.(Int, split(get(ENV, "SEASON", "3,4,5,6,7,8,9,10"), ','))
SALT_H    = parse(Float64, get(ENV, "SALT_H", "50"))
DSI       = parse(Float64, get(ENV, "DSI", "30"))

ice_path  = run_file(RUN, "sea_ice"; dir = DIR)
flux_path = run_file(RUN, "sea_ice_fluxes"; dir = DIR)
isfile(ice_path)  || error("$ice_path not found; set DIR to the run directory")
isfile(flux_path) || error("$flux_path not found: this run predates the sea ice flux output (re-run it with the current script)")

g(A) = Float64.(coalesce.(A, NaN))
z(A) = replace(A, NaN => 0.0)

# ── the run's ice ────────────────────────────────────────────────────────────────────────────
ds = NCDataset(ice_path)
λ  = g(ds["λ_caa"][:]); φ = g(ds["φ_aca"][:])
A  = g(ds["Δx_cca"][:, :]) .* g(ds["Δy_cca"][:, :])
wet = g(ds["bottom_height"][:, :]) .< 0
start = DateTime(ds.attrib["start_date"])
ts = g(ds["time"][:])                                   # seconds since start
V  = z(g(ds["h"][:, :, :]) .* g(ds["ℵ"][:, :, :]))     # h·ℵ, m
ℵs = z(g(ds["ℵ"][:, :, :]))
close(ds)
Nx, Ny = size(A)
for n in axes(V, 3); @views V[:, :, n][.!wet] .= 0; @views ℵs[:, :, n][.!wet] .= 0; end

fs = NCDataset(flux_path)
ρᵢ = Float64(get(fs.attrib, "ice_density", 900.0))
L  = Float64(get(fs.attrib, "latent_heat_of_fusion", 334e3))
tf = g(fs["time"][:])
readday(name, n) = (v = fs[name]; z(g(ndims(v) == 4 ? v[:, :, 1, n] : v[:, :, n])))
keep = findall(>(0), tf)                                # a t = 0 record holds no average

# ── bands and months ─────────────────────────────────────────────────────────────────────────
nb = length(EDGES) - 1
band_name(b) = @sprintf("%.0f-%.0fS", -EDGES[b], -EDGES[b+1])
band_of = [findfirst(b -> EDGES[b] <= φ[j] < EDGES[b+1], 1:nb) for j in 1:Ny]
bandmask = [[wet[i, j] && band_of[j] == b for i in 1:Nx, j in 1:Ny] for b in 1:nb]
bandsum(F, b) = sum(F[bandmask[b]] .* A[bandmask[b]])

datetime(t) = start + Millisecond(round(Int, 1000t))
window_month(t) = (d = datetime(t - 43200); (year(d), month(d)))   # the daily window's centre
months = unique(window_month.(tf[keep]))
# whole months only: a month the run covers in part is not comparable with B-SOSE's whole-month change
filter!(ym -> count(n -> window_month(tf[n]) == ym, keep) >= daysinmonth(Date(ym...)) - 1, months)

const KM3 = 1e9
terms = (:total, :thermo, :air, :ocean, :frazil, :drift, :air_check)
budget = Dict(k => fill(NaN, nb, length(months)) for k in terms)
air_parts = (:sensible_heat, :latent_heat, :upwelling_longwave, :absorbed_longwave, :absorbed_shortwave)
winter_W  = Dict(k => zeros(nb) for k in (air_parts..., :weight))
month_W   = [Dict(k => zeros(nb) for k in (air_parts..., :weight)) for _ in 1:12]   # the same, by calendar month
icesnap(t) = findfirst(s -> abs(s - t) < 60, ts)        # the snapshot at a window's edge

for (m, ym) in enumerate(months)
    recs = [n for n in keep if window_month(tf[n]) == ym]
    acc = Dict(k => zeros(nb) for k in (:thermo, :ocean, :frazil, :air_check))
    for n in recs
        Δt = n > 1 ? tf[n] - tf[n-1] : 86400.0
        M  = readday("ice_mass_tendency", n)
        Qi = readday("interface_heat", n); Qf = readday("frazil_heat", n); Qt = readday("top_heat", n)
        for b in 1:nb
            acc[:thermo][b]    += bandsum(M, b) / ρᵢ * Δt
            acc[:ocean][b]     -= bandsum(Qi, b) / (ρᵢ * L) * Δt
            acc[:frazil][b]    -= bandsum(Qf, b) / (ρᵢ * L) * Δt
            acc[:air_check][b] += bandsum(Qt, b) / (ρᵢ * L) * Δt
        end
        k = something(icesnap(tf[n]), icesnap(tf[n] - Δt), 0)
        k == 0 && continue
        w = ℵs[:, :, k] .* A
        parts = Dict(p => readday(String(p), n) for p in air_parts)
        for W in (ym[2] in WINTER ? (winter_W, month_W[ym[2]]) : (month_W[ym[2]],))
            for b in 1:nb
                W[:weight][b] += sum(w[bandmask[b]])
                for p in air_parts
                    W[p][b] += sum(parts[p][bandmask[b]] .* w[bandmask[b]])
                end
            end
        end
    end
    a, e = icesnap(tf[first(recs)] - (first(recs) > 1 ? tf[first(recs)] - tf[first(recs)-1] : 86400.0)), icesnap(tf[last(recs)])
    for b in 1:nb
        for k in keys(acc); budget[k][b, m] = acc[k][b] / KM3; end
        budget[:air][b, m] = budget[:thermo][b, m] - budget[:ocean][b, m] - budget[:frazil][b, m]
        if a !== nothing && e !== nothing
            budget[:total][b, m] = (bandsum(V[:, :, e], b) - bandsum(V[:, :, a], b)) / KM3
            budget[:drift][b, m] = budget[:total][b, m] - budget[:thermo][b, m]
        end
    end
end
close(fs)

# ── B-SOSE's ΔV (optional) ───────────────────────────────────────────────────────────────────
bsose = fill(NaN, nb, length(months))
if !isempty(BSOSE_DIR)
    file(token, y) = joinpath(BSOSE_DIR, "$(token)_bsoseI156_$(y)_5day.nc")
    geom = joinpath(BSOSE_DIR, "surfTflx_bsoseI156_2013to2024_monthly.nc")
    years = (first(months)[1] - 1):(last(months)[1] + 1)
    have = [y for y in years if isfile(file("SIHeff", y))]
    if !isfile(geom) || isempty(have)
        @warn "B-SOSE not drawn: need $(basename(geom)) and SIHeff_bsoseI156_<year>_5day.nc in $BSOSE_DIR"
    else
        gds = NCDataset(geom)
        xc, yc = g(gds["XC"][:]), g(gds["YC"][:])
        IR = let r = findall(x -> λ[1] - 1/12 <= x <= λ[end] + 1/12, xc); minimum(r):maximum(r) end
        JR = let r = findall(y -> EDGES[1] <= y < EDGES[end], yc); minimum(r):maximum(r) end
        bwet = g(gds["Depth"][IR, JR]) .> 0
        rA = haskey(gds, "rA") ? g(gds["rA"][IR, JR]) : [(6.371e6 * deg2rad(xc[2] - xc[1]))^2 * cosd(y) for _ in IR, y in yc[JR]]
        close(gds)
        bb = [findfirst(b -> EDGES[b] <= y < EDGES[b+1], 1:nb) for y in yc[JR]]
        centres, vols = DateTime[], Vector{Float64}[]
        for y in have
            d = NCDataset(file("SIHeff", y))
            name = first(k for k in ("SIheff", "SIHeff", "SIHEFF") if haskey(d, k))
            H = z(g(d[name][IR, JR, :]))
            for (n, s) in enumerate(d["time"][:])
                push!(centres, DateTime(s) - Hour(60))
                push!(vols, [sum(H[i, j, n] * rA[i, j] for i in axes(H, 1), j in axes(H, 2) if bwet[i, j] && bb[j] == b; init = 0.0) / KM3 for b in 1:nb])
            end
            close(d)
        end
        o = sortperm(centres); centres, vols = centres[o], vols[o]
        function vol_at(t)
            k = searchsortedlast(centres, t)
            (k < 1 || k >= length(centres)) && return fill(NaN, nb)
            w = Dates.value(t - centres[k]) / Dates.value(centres[k+1] - centres[k])
            return (1 - w) .* vols[k] .+ w .* vols[k+1]
        end
        for (m, (y, mo)) in enumerate(months)
            bsose[:, m] = vol_at(DateTime(y, mo, 1) + Month(1)) .- vol_at(DateTime(y, mo, 1))
        end
    end
end

# ── B-SOSE's own split, exact: drift from its ice transports, freezing as the remainder ─────────────────────
# B-SOSE wrote no ice-growth diagnostics. Its 5-day SIuheff/SIvheff (m²/s, accumulated every time step, MITgcm C grid:
# SIuheff[i] on the WEST face of cell i, SIvheff[j] on the SOUTH face of cell j) give the ice crossing every band edge and
# the open sides exactly, so per band and month
#   drift  = in across the band's south edge - out across its north edge + in through the west face - out through the east
#   thermo = total - drift          (total = its SIheff ΔV above)
# (2026-12-09: the first version took freezing from AtmQnet + oceQnet and got ~2x the growth the transports allow: dropped.)
bsplit = Dict(k => fill(NaN, nb, length(months)) for k in (:thermo, :drift, :south, :north, :west, :east))
bsplit_note = ""
bsose_5day(token, y) = joinpath(BSOSE_DIR, "$(token)_bsoseI156_$(y)_5day.nc")
let geomb = joinpath(BSOSE_DIR, "surfTflx_bsoseI156_2013to2024_monthly.nc"), years = first(months)[1]:last(months)[1]
    file5 = bsose_5day
    need = [geomb; [file5(t, y) for y in years for t in ("SIuheff", "SIvheff")]]
    miss = filter(!isfile, need)
    if isempty(BSOSE_DIR) || !isempty(miss)
        global bsplit_note = "not computed: missing $(join(basename.(miss), ", "))"
    else
        R = 6.371e6
        gd = NCDataset(geomb); xc, yc = g(gd["XC"][:]), g(gd["YC"][:]); bw = g(gd["Depth"][:, :]) .> 0; close(gd)
        dλB = xc[2] - xc[1]; Δλ = λ[2] - λ[1]
        λW, λE = λ[1] - Δλ/2, λ[end] + Δλ/2
        iW = argmin(abs.(xc .- dλB/2 .- λW)); iE = argmin(abs.(xc .- dλB/2 .- λE))
        Ir = iW:iE-1
        yface = [(yc[j-1] + yc[j]) / 2 for j in 2:length(yc)]          # yface[k] is the south face of row k + 1
        jE = [1 + argmin(abs.(yface .- e)) for e in EDGES]               # the face row at each band edge
        dyB = [R * deg2rad((yc[min(j+1, end)] - yc[max(j-1, 1)]) / (min(j+1, length(yc)) - max(j-1, 1))) for j in eachindex(yc)]
        dxB(j) = R * cosd((yc[j-1] + yc[j]) / 2) * deg2rad(dλB)
        @info @sprintf("B-SOSE exact split: faces at %.3fE and %.3fE; band edges at %s", xc[iW] - dλB/2, xc[iE] - dλB/2,
                       join([@sprintf("%.2f", (yc[j-1] + yc[j]) / 2) for j in jE], ", "))
        pick(d, names) = d[first(k for k in names if haskey(d, k))]
        centres = DateTime[]
        rec = Dict(k => Vector{Vector{Float64}}() for k in (:south, :north, :west, :east))   # per record, per band, m³/s
        for y in years
            du, dv = NCDataset(file5("SIuheff", y)), NCDataset(file5("SIvheff", y))
            QU, QV = pick(du, ("SIuheff", "SIUHEFF")), pick(dv, ("SIvheff", "SIVHEFF"))
            size(QU)[1:2] == size(bw) || error("SIuheff is $(size(QU)), XC×YC is $(size(bw))")
            size(QV, 1) == size(bw, 1) && size(QV, 2) >= size(bw, 2) || error("SIvheff is $(size(QV)), XC×YC is $(size(bw))")
            stamps = DateTime.(du["time"][:])
            stamps == DateTime.(dv["time"][:]) || error("SIuheff and SIvheff $y records differ")
            for n in eachindex(stamps)
                push!(centres, stamps[n] - Hour(60))
                uW = z(g(QU[iW, :, n])); uE = z(g(QU[iE, :, n]))
                v  = [z(g(QV[Ir, j, n])) for j in jE]                       # each edge's face row
                rows(b) = jE[b]:jE[b+1]-1
                push!(rec[:south], [sum(bw[i, jE[b]] ? v[b][k] * dxB(jE[b]) : 0.0 for (k, i) in enumerate(Ir)) for b in 1:nb])
                push!(rec[:north], [-sum(bw[i, jE[b+1]-1] ? v[b+1][k] * dxB(jE[b+1]) : 0.0 for (k, i) in enumerate(Ir)) for b in 1:nb])
                push!(rec[:west],  [sum(bw[iW, j] ? uW[j] * dyB[j] : 0.0 for j in rows(b); init = 0.0) for b in 1:nb])
                push!(rec[:east],  [-sum(bw[iE-1, j] ? uE[j] * dyB[j] : 0.0 for j in rows(b); init = 0.0) for b in 1:nb])
            end
            close(du); close(dv)
        end
        for (m, ym) in enumerate(months)
            rs = [n for n in eachindex(centres) if (year(centres[n]), month(centres[n])) == ym]
            isempty(rs) && continue
            secs = daysinmonth(Date(ym...)) * 86400.0
            for k in (:south, :north, :west, :east), b in 1:nb
                bsplit[k][b, m] = mean(rec[k][n][b] for n in rs) * secs / KM3
            end
            for b in 1:nb
                bsplit[:drift][b, m]  = bsplit[:south][b, m] + bsplit[:north][b, m] + bsplit[:west][b, m] + bsplit[:east][b, m]
                bsplit[:thermo][b, m] = bsose[b, m] - bsplit[:drift][b, m]
            end
        end
    end
end

# ── tables ───────────────────────────────────────────────────────────────────────────────────
label(ym) = @sprintf("%04d-%02d", ym...)
println("\n", "="^104)
println("SEA ICE VOLUME BUDGET, $RUN -- km³ per month, positive = more ice")
println("  thermo = air + ocean + frazil;  total = thermo + drift;  air≈ = top_heat/(ρᵢL), a check on air")
println("="^104)
for b in 1:nb
    all(x -> abs(x) < 0.05 || isnan(x), budget[:thermo][b, :]) && continue
    println("\n  ", band_name(b))
    println("  month    |    total    drift   thermo |      air     ocean   frazil |    air≈ |  B-SOSE total")
    for m in eachindex(months)
        f(k) = budget[k][b, m]
        println(@sprintf("  %s  | %8.1f %8.1f %8.1f | %8.1f %8.1f %8.1f | %7.1f | %9.1f",
                         label(months[m]), f(:total), f(:drift), f(:thermo), f(:air), f(:ocean), f(:frazil), f(:air_check), bsose[b, m]))
    end
end

println("\n  WHOLE DOMAIN (drift here = ice crossing the open sides)")
println("  month    |    total    drift   thermo |      air     ocean   frazil |  B-SOSE total")
for m in eachindex(months)
    s(k) = sum(budget[k][:, m]); sb = sum(bsose[:, m])
    println(@sprintf("  %s  | %8.1f %8.1f %8.1f | %8.1f %8.1f %8.1f | %9.1f",
                     label(months[m]), s(:total), s(:drift), s(:thermo), s(:air), s(:ocean), s(:frazil), sb))
end

# ── drift as salt ────────────────────────────────────────────────────────────────────────────
band_area = [sum(A[bandmask[b]]) for b in 1:nb]
to_salt(km3, b) = -DSI * ρᵢ * km3 * KM3 / (band_area[b] * SALT_H * 1026.0)
iceyear(ym) = ym[2] >= 3 ? ym[1] : ym[1] - 1
periods = Tuple{String, Vector{Int}}[]
for y in unique(iceyear.(months))
    yr = [m for m in eachindex(months) if iceyear(months[m]) == y]
    length(yr) == 12 && push!(periods, (@sprintf("%d-03 to %d-02", y, y + 1), yr))
    se = [m for m in eachindex(months) if months[m][1] == y && months[m][2] in SEASON]
    length(se) == length(SEASON) && push!(periods, (@sprintf("%d months %d-%d", y, first(SEASON), last(SEASON)), se))
end
println("\n", "="^104)
println("DRIFT AS SALT (Gülk et al. 2024 eq. 6) -- ΔS = -DSI ρᵢ V / (A H ρ₀), DSI = $(DSI) g/kg, H = $(SALT_H) m, + = saltier")
println("  drift: ice carried out (-) or in (+); thermo: net freezing. Over a whole year with no net volume change they cancel.")
println("="^104)
if isempty(periods)
    println("  no whole ice year or season in the record")
else
    println("  band     | area 1e6 km² | period              |   drift km³   ΔS g/kg |  thermo km³   ΔS g/kg")
    for b in 1:nb
        all(x -> abs(x) < 0.05 || isnan(x), budget[:thermo][b, :]) && continue
        for (name, ms) in periods
            d = sum(budget[:drift][b, ms]); t = sum(budget[:thermo][b, ms])
            println(@sprintf("  %-8s | %12.2f | %-19s | %11.1f  %+8.3f | %11.1f  %+8.3f",
                             band_name(b), band_area[b] / 1e12, name, d, to_salt(d, b), t, -to_salt(t, b)))
        end
    end
end

# ── B-SOSE's own split, beside the run's ─────────────────────────────────────────────────────────
println("\n", "="^104)
println("B-SOSE'S OWN SPLIT (exact transports), against $RUN -- km³ per month, + = more ice / INTO the band")
println("  B-SOSE drift = in across the south edge + across the north edge + through the west face + through the east face")
println("  (each + into the band; SIuheff/SIvheff 5-day); B-SOSE thermo = its total - drift: net freezing")
println("="^104)
if !isempty(bsplit_note)
    println("  ", bsplit_note)
else
    for b in 1:nb
        all(x -> abs(x) < 0.05 || isnan(x), budget[:thermo][b, :]) && all(x -> abs(x) < 0.05 || isnan(x), bsplit[:thermo][b, :]) && continue
        println("\n  ", band_name(b))
        println("  month    |   run: total   thermo    drift | B-SOSE: total   thermo    drift |  B-SOSE drift: south   north    west    east")
        for m in eachindex(months)
            println(@sprintf("  %s  | %13.1f %8.1f %8.1f | %14.1f %8.1f %8.1f | %20.1f %7.1f %7.1f %7.1f",
                             label(months[m]), budget[:total][b, m], budget[:thermo][b, m], budget[:drift][b, m],
                             bsose[b, m], bsplit[:thermo][b, m], bsplit[:drift][b, m],
                             bsplit[:south][b, m], bsplit[:north][b, m], bsplit[:west][b, m], bsplit[:east][b, m]))
        end
    end
    if !isempty(periods)
        println("\n  BY PERIOD: freezing and drift, run against B-SOSE, km³, and the drift as salt over the top $(SALT_H) m (g/kg)")
        println("  band     | period              |  run thermo    drift   ΔS drift | B-SOSE thermo    drift   ΔS drift |  B-SOSE drift: north   west   east")
        for b in 1:nb
            all(x -> abs(x) < 0.05 || isnan(x), budget[:thermo][b, :]) && continue
            for (name, ms) in periods
                rt, rd = sum(budget[:thermo][b, ms]), sum(budget[:drift][b, ms])
                bt, bd = sum(bsplit[:thermo][b, ms]), sum(bsplit[:drift][b, ms])
                println(@sprintf("  %-8s | %-19s | %11.1f %8.1f %+10.3f | %13.1f %8.1f %+10.3f | %19.1f %6.1f %6.1f",
                                 band_name(b), name, rt, rd, to_salt(rd, b), bt, bd, to_salt(bd, b),
                                 sum(bsplit[:north][b, ms]), sum(bsplit[:west][b, ms]), sum(bsplit[:east][b, ms])))
            end
        end
    end
end

println("\n", "="^104)
println("THE AIR OVER THE ICE, months $(join(WINTER, ',')) -- W/m² per ice area, ℵ·A-weighted, + = ice loses heat upward")
println("  35 W/m² sustains 1 cm/day of growth")
println("="^104)
println("  band     | sensible   latent  LW up  LW absorbed  SW absorbed |    net")
for b in 1:nb
    w = winter_W[:weight][b]
    w > 0 || continue
    p = [winter_W[k][b] / w for k in air_parts]
    println(@sprintf("  %-8s | %8.1f %8.1f %6.1f %12.1f %12.1f | %6.1f", band_name(b), p..., sum(p)))
end
println()

# The same, by calendar month (both years pooled): where the ice keeps losing heat upward into the spring, and which
# term holds it there. Bands with ice in fewer than 3 months are left out.
println("="^104)
println("THE AIR OVER THE ICE BY CALENDAR MONTH -- W/m² per ice area, ℵ·A-weighted, + = ice loses heat upward (grows)")
println("  net > 0 in spring: the ice still freezes from the top; SW absorbed is what melts it (< 0 = into the ice)")
println("="^104)
for b in 1:nb
    count(m -> month_W[m][:weight][b] > 0, 1:12) >= 3 || continue
    println("  ", band_name(b))
    println("  month | sensible   latent  LW up  LW absorbed  SW absorbed |    net")
    for m in 1:12
        w = month_W[m][:weight][b]
        w > 0 || continue
        p = [month_W[m][k][b] / w for k in air_parts]
        println(@sprintf("  %5s | %8.1f %8.1f %6.1f %12.1f %12.1f | %6.1f", monthabbr(m), p..., sum(p)))
    end
end
println()

# ── figure ───────────────────────────────────────────────────────────────────────────────────
mkpath(OUTDIR)
shown = [b for b in 1:nb if any(x -> abs(x) >= 0.05, filter(!isnan, budget[:thermo][b, :]))]
x = 1:length(months)
fig = Figure(size = (1100, 260 * length(shown) + 80), fontsize = 13)
Label(fig[0, 1], "$RUN: sea ice volume budget by band (km³/month, + = more ice)"; font = :bold, fontsize = 15)
style = ((:total, :black, :solid, 2.5), (:air, :steelblue, :solid, 2), (:ocean, :firebrick, :solid, 2),
         (:frazil, :seagreen, :solid, 2), (:drift, :darkorange, :solid, 2))
for (r, b) in enumerate(shown)
    ax = Axis(fig[r, 1]; title = band_name(b), ylabel = "km³/month",
              xticks = (x[1:3:end], label.(months)[1:3:end]), xticklabelrotation = π/6)
    hlines!(ax, [0]; color = :grey70)
    for (k, c, ls, lw) in style
        lines!(ax, x, budget[k][b, :]; color = c, linestyle = ls, linewidth = lw, label = String(k))
    end
    all(isnan, bsose[b, :]) || lines!(ax, x, bsose[b, :]; color = :black, linestyle = :dash, linewidth = 2, label = "B-SOSE total")
    r == 1 && Legend(fig[1, 2], ax; framevisible = false)
end
out = joinpath(OUTDIR, "$(RUN)_ice_growth_budget.png")
save(out, fig)
@info "wrote $out"
