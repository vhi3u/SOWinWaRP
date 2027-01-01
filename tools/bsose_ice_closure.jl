# ==============================================================================================
# bsose_ice_closure.jl -- does B-SOSE i156's fresh water account for its ice? A circumpolar budget with no
# side edges, so it needs no transports (the centred SIuheff/SIvheff are in doubt).
#
#     julia --project=. tools/bsose_ice_closure.jl 2014 2015
#
# WHY. corner_ice_budget.jl (31ea6a3) found two opposite B-SOSE corner budgets: its fresh water says the corners
# GROW ice and export it (96E: +75 km³ grown, 75 out), its centred transports say they IMPORT ice (219 in, 218
# removed in place). Either the centred transports mislead, or B-SOSE removes ice somewhere without fresh water
# (a cap that deletes ice, say). South of 50S all round the globe nothing crosses a side edge and almost no ice
# crosses the northern line, so there the fresh water alone must give the volume change.
#
# THE BUDGET, south of SOUTH_OF (rows of B-SOSE's grid), km³ of ice equivalent, + = more ice and snow:
#     dV ice    Σ SIheff·area, between 5-day record centres
#     dV snow   Σ SIhsnow·area·ρₛ/ρᵢ (ρₛ = 330; left out, with a warning, if there is no SIhsnow file)
#     conv      ice carried south across the northern line, from the centred SIvheff (should be ~0)
#     thermo    -(oceFWflx - SIatmFW)/ρᵢ: the ice + snow mass the ocean gave up (SIatmFW holds the atmosphere's and
#               land's fresh water, runoff included, seaice_growth.F), from the two records' means
#     resid     dV ice + dV snow - conv - thermo: 0 if the fresh water accounts for the ice. < 0 in winter: ice
#               leaves without fresh water (or the fresh water overstates growth).
# PRINTS the budget by month, by season (Mar-Sep growth, Oct-Feb melt) and in all, and the residual as a share of
#        thermo.
# WRITES plots/bsose/bsose_ice_closure_<years>.png: cumulative dV, conv + thermo, and the residual; monthly bars.
# ENV: SOUTH_OF (-50), OUTDIR (plots/bsose), BSOSE_DIR.
# ==============================================================================================

using NCDatasets, CairoMakie, Dates, Printf, Statistics

ENV["HDF5_USE_FILE_LOCKING"] = "FALSE"

YEARS = isempty(ARGS) ? [2014] : parse.(Int, ARGS)
SOUTH_OF  = parse(Float64, get(ENV, "SOUTH_OF", "-50"))
OUTDIR    = get(ENV, "OUTDIR", joinpath("plots", "bsose"))
BSOSE_DIR = get(ENV, "BSOSE_DIR", "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
const RHO_ICE, RHO_SNOW = 910.0, 330.0
const R = 6.371e6
const KM3 = 1e9

g(A) = Float64.(coalesce.(A, NaN))
z(A) = replace(A, NaN => 0.0)
pick(d, names) = d[first(k for k in names if haskey(d, k))]
bfind(token, y) = (want = lowercase("$(token)_bsoseI156_$(y)_5day.nc");
                   hits = filter(f -> lowercase(f) == want, readdir(BSOSE_DIR));
                   isempty(hits) ? "" : joinpath(BSOSE_DIR, first(hits)))
bfile(token, y) = (p = bfind(token, y); isempty(p) ? error("no $(token)_bsoseI156_$(y)_5day.nc in $BSOSE_DIR") : p)

xc, yc = NCDataset(d -> (g(d["XC"][:]), g(d["YC"][:])), bfile("SIheff", first(YEARS)))
xc = ndims(xc) == 1 ? xc : xc[:, 1]; yc = ndims(yc) == 1 ? yc : yc[1, :]
Js = findall(<=(SOUTH_OF), yc)
(!isempty(Js) && Js == 1:Js[end]) || error("rows south of $SOUTH_OF are not the grid's first rows")
Jn = Js[end]; Js = 1:Jn                                          # a range: contiguous NetCDF reads
wet = NCDataset(joinpath(BSOSE_DIR, "grid.nc")) do d
    D = g(d["Depth"][:, :]); size(D) == (length(xc), length(yc)) || error("grid.nc Depth $(size(D))")
    (z(D) .> 0)[:, Js]
end

# spherical metrics from the centres (grid.nc's XG/YG are unreliable)
dλ = deg2rad(xc[2] - xc[1])
yf(J) = J <= 1 ? yc[1] - (yc[2] - yc[1]) / 2 : J > length(yc) ? yc[end] + (yc[end] - yc[end-1]) / 2 : (yc[J-1] + yc[J]) / 2
rA = [R^2 * dλ * (sind(yf(J + 1)) - sind(yf(J))) for J in Js]
dxN = R * cosd(yf(Jn + 1)) * dλ                                   # the northern line: the south face of row Jn+1
area_sum(A) = sum(A[i, j] * rA[j] for j in axes(A, 2), i in axes(A, 1) if wet[i, j])
@info @sprintf("B-SOSE south of %.2fS: %d rows (to %.2fS), %.3g million km² wet; northern line at %.2fS",
               -SOUTH_OF, length(Js), -yc[Jn], sum(rA[j] for i in axes(wet, 1), j in axes(wet, 2) if wet[i, j]) / 1e12, -yf(Jn + 1))

# ── per 5-day record: volumes, the flux across the line, the fresh water (kg/s, + into the ocean) ─────
st = DateTime[]; Vi = Float64[]; Vs = Float64[]; Q = Float64[]; Fw = Float64[]
snow_ok = true
for y in YEARS
    dh, dv, dfo, dfa = NCDataset(bfile("SIheff", y)), NCDataset(bfile("SIvheff", y)), NCDataset(bfile("oceFWflx", y)),
                       NCDataset(bfile("SIatmFW", y))
    ps = bfind("SIhsnow", y)
    ds = isempty(ps) ? nothing : NCDataset(ps)
    ds === nothing && (@warn "no 5-day SIhsnow for $y: the snow is left out of dV"; global snow_ok = false)
    H = pick(dh, ("SIheff", "SIHeff", "SIHEFF")); V = pick(dv, ("SIvheff", "SIVHEFF"))
    Fo = pick(dfo, ("oceFWflx", "OCEFWFLX")); Fa = pick(dfa, ("SIatmFW", "SIATMFW"))
    S = ds === nothing ? nothing : pick(ds, ("SIhsnow", "SIHSNOW"))
    t = DateTime.(dh["time"][:])
    for d in (dv, dfo, dfa, ds)
        d === nothing || DateTime.(d["time"][:]) == t || error("B-SOSE $y: 5-day files hold different records")
    end
    for n in eachindex(t)
        push!(st, t[n] - Hour(60))                                  # the 5-day mean's centre
        push!(Vi, area_sum(z(g(H[:, Js, n]))))
        push!(Vs, S === nothing ? 0.0 : area_sum(z(g(S[:, Js, n]))) * RHO_SNOW / RHO_ICE)
        push!(Q, -sum(z(g(V[:, Jn + 1, n]))) * dxN)                 # m³/s carried south, into the region
        push!(Fw, area_sum(z(g(Fo[:, Js, n])) .- z(g(Fa[:, Js, n]))))
        GC.gc(false)
    end
    close(dh); close(dv); close(dfo); close(dfa); ds === nothing || close(ds)
    @info "$y: $(length(t)) records"
end

# ── between record centres ───────────────────────────────────────────────────────────────────
mid = DateTime[]; dVi = Float64[]; dVs = Float64[]; cv = Float64[]; th = Float64[]
for n in 2:length(st)
    Δs = Dates.value(st[n] - st[n-1]) / 1000
    Δs > 6 * 86400 && (@warn "gap of $(Δs / 86400) days before $(st[n]): interval skipped"; continue)
    push!(mid, st[n-1] + (st[n] - st[n-1]) ÷ 2)
    push!(dVi, (Vi[n] - Vi[n-1]) / KM3); push!(dVs, (Vs[n] - Vs[n-1]) / KM3)
    push!(cv, (Q[n] + Q[n-1]) / 2 * Δs / KM3)
    push!(th, -(Fw[n] + Fw[n-1]) / 2 * Δs / RHO_ICE / KM3)
end
res = dVi .+ dVs .- cv .- th

# ── tables ───────────────────────────────────────────────────────────────────────────────────
rule = "="^108
println("\n", rule, "\nB-SOSE i156 ICE BUDGET SOUTH OF $(-SOUTH_OF)S, circumpolar -- km³ of ice equivalent, + = more ice/snow\n",
        "  thermo = -(oceFWflx - SIatmFW)/ρᵢ; resid = dV ice + dV snow - conv - thermo (0 if the fresh water accounts for the ice)",
        snow_ok ? "" : "\n  [snow left out: no SIhsnow file for some year]", "\n", rule)
println("  month    |   dV ice  dV snow |  conv 50S    thermo |    resid  resid/|thermo|")
months = unique([(year(d), month(d)) for d in mid])
for ym in months
    k = findall(d -> (year(d), month(d)) == ym, mid)
    s = (sum(dVi[k]), sum(dVs[k]), sum(cv[k]), sum(th[k]), sum(res[k]))
    @printf("  %4d-%02d  | %8.0f %8.0f | %9.0f %9.0f | %8.0f %9.0f%%\n", ym..., s..., 100 * s[5] / max(abs(s[4]), 1e-9))
end
for (name, sel) in (("growth Mar-Sep", d -> 3 <= month(d) <= 9), ("melt Oct-Feb", d -> !(3 <= month(d) <= 9)), ("all", d -> true))
    k = findall(sel, mid)
    s = (sum(dVi[k]), sum(dVs[k]), sum(cv[k]), sum(th[k]), sum(res[k]))
    @printf("  %-15s| %7.0f %8.0f | %9.0f %9.0f | %8.0f %9.0f%%\n", name, s..., 100 * s[5] / max(abs(s[4]), 1e-9))
end
println("  growth season: the fresh water says $(round(Int, sum(th[findall(d -> 3 <= month(d) <= 9, mid)]))) km³ grown; " *
        "dV - conv says $(round(Int, sum((dVi .+ dVs .- cv)[findall(d -> 3 <= month(d) <= 9, mid)]))) km³")
println()

# ── figure ───────────────────────────────────────────────────────────────────────────────────
mkpath(OUTDIR)
days = [Dates.value(Date(d) - Date(mid[1])) for d in mid]
fig = Figure(size = (1300, 850), fontsize = 13)
Label(fig[0, 1], @sprintf("B-SOSE i156 ice budget south of %.0fS, %s: does the fresh water account for the ice?",
                          -SOUTH_OF, join(YEARS, "-")); font = :bold, fontsize = 15)
ax1 = Axis(fig[1, 1]; ylabel = "km³ of ice, cumulative", title = "dV against conv + thermo (they should lie on top)")
lines!(ax1, days, cumsum(dVi .+ dVs); color = :black, linewidth = 2, label = "dV (ice + snow)")
lines!(ax1, days, cumsum(cv .+ th); color = :firebrick, linewidth = 2, linestyle = :dash, label = "conv + thermo (fresh water)")
lines!(ax1, days, cumsum(th); color = :firebrick, linewidth = 1, label = "thermo only")
lines!(ax1, days, cumsum(res); color = :steelblue, linewidth = 2, label = "residual")
hlines!(ax1, [0]; color = :grey60); axislegend(ax1; position = :lt)
ax2 = Axis(fig[2, 1]; ylabel = "km³ per interval", xlabel = "days since $(Date(mid[1]))",
           title = "per 5-day interval: thermo (red), dV (black), residual (blue)")
lines!(ax2, days, th; color = :firebrick); lines!(ax2, days, dVi .+ dVs; color = :black); lines!(ax2, days, res; color = :steelblue)
hlines!(ax2, [0]; color = :grey60)
out = joinpath(OUTDIR, "bsose_ice_closure_$(join(YEARS, "-")).png"); save(out, fig); @info "wrote $out"
