# ==============================================================================================
# plot_oceSPflx.jl -- B-SOSE i156's salt-plume flux, oceSPflx, over its whole domain and record, beside what
# SPsalFRAC = 0.5 would have put there.
#
#     julia --project=. tools/plot_oceSPflx.jl                    # the monthly archive
#     CADENCE=5day julia --project=. tools/plot_oceSPflx.jl       # the 5-day files, YEARS (default 2014,2015)
#
# i156's data.pkg has useSALT_PlUME = .TRUE. with SPsalFRAC = 0.5 (from the B-SOSE team, 2026-11-29), yet
# tools/check_salt_plume.jl found the monthly oceSPflx zero in 90-150E. This looks at all of it.
#
# WRITES plots/bsose_oceSPflx_<CADENCE>.png:
#   (a) max |oceSPflx| over every monthly record, circumpolar
#   (b) oceSPflx in the winter month MONTH (5day: the window nearest its middle)
#   (c) SFLUX in the same month (the salt carried in the ice; it shows what a populated salt field looks like there)
#   (d) the plume SPsalFRAC = 0.5 would give in that month: 0.5 x 34 g/kg x the freezing part of oceFWflx
#       (max(0, -oceFWflx): water leaving the ocean as ice; the brine stays behind), if the monthly oceFWflx is on disk
#   (e) per record: the largest |oceSPflx| and the number of nonzero cells, against the domain-max of (d)
# STDOUT: file size, records, nonzero cells anywhere, largest |value|.
# Units as in the files (oceSPflx, SFLUX: g/m²/s; oceFWflx: kg/m²/s).
# ==============================================================================================

using NCDatasets, Dates, Printf, CairoMakie

const DIR     = "/storage/scratch1/1/vnguyen480/SOWinWaRP/data"
const CADENCE = get(ENV, "CADENCE", "monthly")      # monthly | 5day
const YEARS   = parse.(Int, split(get(ENV, "YEARS", "2014,2015"), ','))   # 5day: the yearly files to read
const MONTH   = (2014, 8)       # the winter month for the maps
const FRAC    = 0.5             # SPsalFRAC
const S_REF   = 34.0            # g/kg, for the brine estimate
const OUTDIR  = "plots"
CADENCE in ("monthly", "5day") || error("CADENCE is monthly or 5day, not $CADENCE")
const FIVE = CADENCE == "5day"

bfiles(token) = FIVE ? [joinpath(DIR, "$(token)_bsoseI156_$(y)_5day.nc") for y in YEARS] :
                       [joinpath(DIR, "$(token)_bsoseI156_2013to2024_monthly.nc")]
pick(ds, names) = ds[first(n for n in names if haskey(ds, n))]
f64(a) = Float64.(coalesce.(a, NaN))
# A record is stamped at the END of the window it averages. Monthly: the month before the rounded stamp. 5-day: the
# window's centre, 2.5 days before the stamp.
centre(stamp) = FIVE ? DateTime(stamp) - Hour(60) : (m = round(DateTime(stamp), Month) - Month(1); m + Day(14))
month_of(stamp) = (c = centre(stamp); (year(c), month(c)))
key(stamp) = FIVE ? round(DateTime(stamp), Hour) : month_of(stamp)

"""Every record of `token` over the files: (dataset, variable, index, stamp). The datasets stay open."""
function records(token, names)
    out = Tuple{Any, Any, Int, DateTime}[]
    for f in bfiles(token)
        isfile(f) || (@warn "no $f"; continue)
        ds = NCDataset(f); v = pick(ds, names)
        for (k, t) in enumerate(ds["time"][:]); push!(out, (ds, v, k, DateTime(t))); end
    end
    return out
end
read2d(r) = f64(r[2][:, :, r[3]])
# the map record: monthly, MONTH itself; 5-day, the window centred nearest the middle of MONTH
map_index(recs) = (mid = DateTime(MONTH..., 15, 12);
                   argmin([abs(Dates.value(centre(r[4]) - mid)) for r in recs]))

SPR = records("oceSPflx", ("oceSPflx", "OCESPFLX"))
isempty(SPR) && error("no oceSPflx files: $(join(bfiles("oceSPflx"), ", "))")
sp = SPR[1][1]
xc, yc = f64(sp["XC"][:]), f64(sp["YC"][:])
stamps = [r[4] for r in SPR]
nrec = length(stamps)
kmap = map_index(SPR)
depth = haskey(sp, "Depth") ? f64(sp["Depth"][:, :]) : nothing
land(a) = depth === nothing ? a : ifelse.(depth .> 0, a, NaN)
const MAPLABEL = FIVE ? "5 days to $(Dates.format(stamps[kmap], "yyyy-mm-dd"))" : @sprintf("%d-%02d", MONTH...)

@info "oceSPflx, $CADENCE: $(nrec) records"
maxabs = fill(0.0, length(xc), length(yc))
rec_max = zeros(nrec); rec_nz = zeros(Int, nrec)
for (k, r) in enumerate(SPR)
    a = read2d(r)
    ok = isfinite.(a)
    rec_max[k] = any(ok) ? maximum(abs, a[ok]) : NaN
    rec_nz[k] = count(x -> isfinite(x) && x != 0, a)
    @. maxabs = max(maxabs, ifelse(isfinite(a), abs(a), 0.0))
end
SPm = land(read2d(SPR[kmap]))

SFR = records("surfSflx", ("SFLUX", "surfSflx"))
SF = isempty(SFR) ? fill(NaN, size(SPm)) : land(read2d(SFR[map_index(SFR)]))

FWR = records("oceFWflx", ("oceFWflx", "OCEFWFLX"))
have_fw = !isempty(FWR)
plume_est, est_max, est_recs = nothing, Float64[], Int[]
if have_fw
    kfw = map_index(FWR)
    spk = Dict(key(s) => k for (k, s) in enumerate(stamps))
    for (n, r) in enumerate(FWR)
        e = FRAC * S_REF .* max.(0.0, .-read2d(r))
        push!(est_max, maximum(x -> isfinite(x) ? x : 0.0, e))
        push!(est_recs, get(spk, key(r[4]), 0))
        n == kfw && (global plume_est = land(e))
    end
else
    @warn "no oceFWflx files: panel (d) and the estimate in (e) are left out"
end
foreach(r -> isopen(r[1]) && close(r[1]), vcat(SPR, SFR, FWR))

println("\n", "="^90)
@printf("oceSPflx, %s  %s\n  size %d bytes (%.2f GiB), %d records %s to %s\n", CADENCE, join(filter(isfile, bfiles("oceSPflx")), ", "),
        sum(filesize, filter(isfile, bfiles("oceSPflx"))), sum(filesize, filter(isfile, bfiles("oceSPflx"))) / 2^30, nrec,
        Dates.format(stamps[1], "yyyy-mm-dd"), Dates.format(stamps[end], "yyyy-mm-dd"))
@printf("  nonzero cells, whole record: %d   largest |oceSPflx|: %.3g g/m²/s\n", sum(rec_nz), maximum(maxabs))
if have_fw && !isempty(est_max)
    @printf("  SPsalFRAC %.1f x %.0f g/kg x freezing oceFWflx would give up to %.3g g/m²/s (largest cell of any record)\n",
            FRAC, S_REF, maximum(est_max))
end
println("="^90)

# ── figure ─────────────────────────────────────────────────────────────────────────────────────
mlabel = MAPLABEL
fig = Figure(size = (1500, 1250))
Label(fig[0, 1:2], "B-SOSE i156 oceSPflx (useSALT_PlUME = TRUE, SPsalFRAC = 0.5)"; font = :bold, fontsize = 18)

function mappanel!(pos, A, title; symmetric = true)
    ax = Axis(pos[1, 1]; title, xlabel = "longitude", ylabel = "latitude", aspect = DataAspect())
    v = filter(isfinite, vec(A))
    lim = isempty(v) ? 1.0 : (q = sort(abs.(v))[max(1, ceil(Int, 0.995length(v)))]; q > 0 ? q : 1e-12)
    cr, cm = symmetric ? ((-lim, lim), :balance) : ((0.0, lim), :viridis)
    hm = heatmap!(ax, xc, yc, A; colorrange = cr, colormap = cm, nan_color = :gray80)
    Colorbar(pos[1, 2], hm; label = "g/m²/s")
    return ax
end

mappanel!(fig[1, 1], land(maxabs), "(a) max |oceSPflx| over all $(nrec) $(FIVE ? "5-day" : "monthly") records (max $(@sprintf("%.2g", maximum(maxabs))))"; symmetric = false)
mappanel!(fig[1, 2], SPm, "(b) oceSPflx, $mlabel")
mappanel!(fig[2, 1], SF, "(c) SFLUX (salt in the ice), $mlabel")
if plume_est !== nothing
    mappanel!(fig[2, 2], plume_est, "(d) $(FRAC) x $(Int(S_REF)) g/kg x max(0, -oceFWflx), $mlabel"; symmetric = false)
else
    Label(fig[2, 2], "(d) no $CADENCE oceFWflx on disk"; tellwidth = false)
end

ax = Axis(fig[3, 1:2]; title = "(e) per monthly record", ylabel = "g/m²/s", xlabel = "record",
          xticks = (1:12:nrec, [Dates.format(stamps[k], "yyyy-mm") for k in 1:12:nrec]))
lines!(ax, 1:nrec, rec_max; color = :black, linewidth = 2, label = "max |oceSPflx|")
if !isempty(est_max)
    ok = est_recs .> 0
    lines!(ax, est_recs[ok], est_max[ok]; color = :firebrick, label = "max of (d), what SPsalFRAC 0.5 would give")
end
ax2 = Axis(fig[3, 1:2]; yaxisposition = :right, ylabel = "nonzero oceSPflx cells", ylabelcolor = :steelblue)
hidespines!(ax2); hidexdecorations!(ax2)
lines!(ax2, 1:nrec, rec_nz; color = :steelblue, linestyle = :dash)
axislegend(ax; position = :lt)

mkpath(OUTDIR)
out = joinpath(OUTDIR, "bsose_oceSPflx_$(CADENCE).png")
save(out, fig)
@info "wrote $out"
