# ==============================================================================================
# plot_oceSPflx.jl -- B-SOSE i156's salt-plume flux, oceSPflx, over its whole domain and record, beside what
# SPsalFRAC = 0.5 would have put there.
#
#     julia --project=. tools/plot_oceSPflx.jl
#
# i156's data.pkg has useSALT_PlUME = .TRUE. with SPsalFRAC = 0.5 (from the B-SOSE team, 2026-11-29), yet
# tools/check_salt_plume.jl found the monthly oceSPflx zero in 90-150E. This looks at all of it.
#
# WRITES plots/bsose_oceSPflx.png:
#   (a) max |oceSPflx| over every monthly record, circumpolar
#   (b) oceSPflx in the winter month MONTH
#   (c) SFLUX in the same month (the salt carried in the ice; it shows what a populated salt field looks like there)
#   (d) the plume SPsalFRAC = 0.5 would give in that month: 0.5 x 34 g/kg x the freezing part of oceFWflx
#       (max(0, -oceFWflx): water leaving the ocean as ice; the brine stays behind), if the monthly oceFWflx is on disk
#   (e) per record: the largest |oceSPflx| and the number of nonzero cells, against the domain-max of (d)
# STDOUT: file size, records, nonzero cells anywhere, largest |value|.
# Units as in the files (oceSPflx, SFLUX: g/m²/s; oceFWflx: kg/m²/s).
# ==============================================================================================

using NCDatasets, Dates, Printf, CairoMakie

const DIR    = "/storage/scratch1/1/vnguyen480/SOWinWaRP/data"
const MONTH  = (2014, 8)        # the winter month for the maps (stamped at the END of the month it averages)
const FRAC   = 0.5              # SPsalFRAC
const S_REF  = 34.0             # g/kg, for the brine estimate
const OUTDIR = "plots"

bfile(token) = joinpath(DIR, "$(token)_bsoseI156_2013to2024_monthly.nc")
pick(ds, names) = ds[first(n for n in names if haskey(ds, n))]
f64(a) = Float64.(coalesce.(a, NaN))
# a monthly mean is stamped at the end of its month: the month it averages is the one before the rounded stamp
month_of(stamp) = (m = round(DateTime(stamp), Month) - Month(1); (year(m), month(m)))

sp = NCDataset(bfile("oceSPflx"))
SP = pick(sp, ("oceSPflx", "OCESPFLX"))
xc, yc = f64(sp["XC"][:]), f64(sp["YC"][:])
stamps = DateTime.(sp["time"][:])
nrec = length(stamps)
kmap = findfirst(s -> month_of(s) == MONTH, stamps)
kmap === nothing && error("no oceSPflx record for $MONTH")
depth = haskey(sp, "Depth") ? f64(sp["Depth"][:, :]) : nothing
land(a) = depth === nothing ? a : ifelse.(depth .> 0, a, NaN)

@info "oceSPflx: $(bfile("oceSPflx")), $(nrec) records"
maxabs = fill(0.0, length(xc), length(yc))
rec_max = zeros(nrec); rec_nz = zeros(Int, nrec)
for k in 1:nrec
    a = f64(SP[:, :, k])
    ok = isfinite.(a)
    rec_max[k] = any(ok) ? maximum(abs, a[ok]) : NaN
    rec_nz[k] = count(x -> isfinite(x) && x != 0, a)
    @. maxabs = max(maxabs, ifelse(isfinite(a), abs(a), 0.0))
end
SPm = land(f64(SP[:, :, kmap]))
close(sp)

SF = NCDataset(bfile("surfSflx")) do ds
    k = findfirst(s -> month_of(s) == MONTH, DateTime.(ds["time"][:]))
    land(f64(pick(ds, ("SFLUX", "surfSflx"))[:, :, k]))
end

fw_file = bfile("oceFWflx")
have_fw = isfile(fw_file)
plume_est, est_max, est_months = nothing, Float64[], Int[]
if have_fw
    NCDataset(fw_file) do ds
        FW = pick(ds, ("oceFWflx", "OCEFWFLX"))
        fst = DateTime.(ds["time"][:])
        for (k, s) in enumerate(fst)
            e = FRAC * S_REF .* max.(0.0, .-f64(FW[:, :, k]))
            push!(est_max, maximum(x -> isfinite(x) ? x : 0.0, e))
            j = findfirst(t -> month_of(t) == month_of(s), stamps); push!(est_months, something(j, 0))
            month_of(s) == MONTH && (global plume_est = land(e))
        end
    end
else
    @warn "no $fw_file: panel (d) and the estimate in (e) are left out"
end

println("\n", "="^90)
@printf("oceSPflx  %s\n  size %d bytes (%.2f GiB), %d records %s to %s\n", bfile("oceSPflx"),
        filesize(bfile("oceSPflx")), filesize(bfile("oceSPflx")) / 2^30, nrec,
        Dates.format(stamps[1], "yyyy-mm-dd"), Dates.format(stamps[end], "yyyy-mm-dd"))
@printf("  nonzero cells, whole record: %d   largest |oceSPflx|: %.3g g/m²/s\n", sum(rec_nz), maximum(maxabs))
if have_fw && !isempty(est_max)
    @printf("  SPsalFRAC %.1f x %.0f g/kg x freezing oceFWflx would give up to %.3g g/m²/s (largest monthly cell)\n",
            FRAC, S_REF, maximum(est_max))
end
println("="^90)

# ── figure ─────────────────────────────────────────────────────────────────────────────────────
mlabel = @sprintf("%d-%02d", MONTH...)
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

mappanel!(fig[1, 1], land(maxabs), "(a) max |oceSPflx| over all $(nrec) months (max $(@sprintf("%.2g", maximum(maxabs))))"; symmetric = false)
mappanel!(fig[1, 2], SPm, "(b) oceSPflx, $mlabel")
mappanel!(fig[2, 1], SF, "(c) SFLUX (salt in the ice), $mlabel")
if plume_est !== nothing
    mappanel!(fig[2, 2], plume_est, "(d) $(FRAC) x $(Int(S_REF)) g/kg x max(0, -oceFWflx), $mlabel"; symmetric = false)
else
    Label(fig[2, 2], "(d) no monthly oceFWflx on disk"; tellwidth = false)
end

ax = Axis(fig[3, 1:2]; title = "(e) per monthly record", ylabel = "g/m²/s", xlabel = "record",
          xticks = (1:12:nrec, [Dates.format(stamps[k], "yyyy-mm") for k in 1:12:nrec]))
lines!(ax, 1:nrec, rec_max; color = :black, linewidth = 2, label = "max |oceSPflx|")
if !isempty(est_max)
    ok = est_months .> 0
    lines!(ax, est_months[ok], est_max[ok]; color = :firebrick, label = "max of (d), what SPsalFRAC 0.5 would give")
end
ax2 = Axis(fig[3, 1:2]; yaxisposition = :right, ylabel = "nonzero oceSPflx cells", ylabelcolor = :steelblue)
hidespines!(ax2); hidexdecorations!(ax2)
lines!(ax2, 1:nrec, rec_nz; color = :steelblue, linestyle = :dash)
axislegend(ax; position = :lt)

mkpath(OUTDIR)
out = joinpath(OUTDIR, "bsose_oceSPflx.png")
save(out, fig)
@info "wrote $out"
