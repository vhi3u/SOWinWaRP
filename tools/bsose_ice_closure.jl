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
# THE OFFSET TEST. In a cell whose 5-day mean SIheff is exactly 0 there was no ice to exchange water with, so
# oceFWflx - SIatmFW must be 0 there; what is left is a correction to the fresh water (a global EmPmR balance, say),
# not ice. Per record: its mean over the ice-free cells (the offset), and the thermo again with the ice-covered cells'
# share corrected by that offset, as if it were uniform:
#     thermo(free)   the ice-free cells' part of thermo (should be 0)
#     thermo(corr)   the ice-covered cells' part, minus offset × their area
#     resid(corr)    dV - conv - thermo(corr): what the ice itself loses without fresh water (snow aside)
# Whether the offset IS uniform: its mean by latitude band, and a map of oceFWflx - SIatmFW averaged over each
# cell's ice-free records.
# WHERE THE SINK IS. (1) The cap: per record the area of cells at SIheff >= CAP - TOL (B-SOSE's 3 m ceiling), and a
# regression of the residual rate (km³/day) on that area: its correlation, and the cut in m/day per capped cell it
# implies, against the same with the ice-covered area (a residual that scales with the pack, not the cap, follows that).
# (2) A coastal strip (wet cells within COAST_CELLS of land, zonally periodic) against the open pack, each closed with the
# centred SIuheff/SIvheff across the strip's edge (an overestimate of what enters thick ice, so the strip's residual
# is a LOWER bound on its sink if ice drifts onshore): resid(coast) + resid(pack) = resid.
# (3) The ever-capped cells (SIheff >= CAP - TOL in any record, a fixed set), the rest of the strip, and the rest, each
# closed the same way: if the sink is the cap, it sits in the first and the rest of the strip closes.
# PRINTS the budget by month, by season (Mar-Sep growth, Oct-Feb melt) and in all, and the residual as a share of
#        thermo.
# WRITES plots/bsose/bsose_ice_closure_<years>.png: cumulative dV, conv + thermo, and the residual; monthly bars.
#        plots/bsose/bsose_ice_closure_offset_<years>.png: the ice-free cells' oceFWflx - SIatmFW, m of water a year.
#        plots/bsose/bsose_ice_closure_where_<years>.png: residual rate against capped area; coast and pack, cumulative.
# ENV: SOUTH_OF (-50), CAP (3.0), TOL (0.01), COAST_CELLS (3), OUTDIR (plots/bsose), BSOSE_DIR.
# ==============================================================================================

using NCDatasets, CairoMakie, Dates, Printf, Statistics

ENV["HDF5_USE_FILE_LOCKING"] = "FALSE"

YEARS = isempty(ARGS) ? [2014] : parse.(Int, ARGS)
SOUTH_OF  = parse(Float64, get(ENV, "SOUTH_OF", "-50"))
OUTDIR    = get(ENV, "OUTDIR", joinpath("plots", "bsose"))
BSOSE_DIR = get(ENV, "BSOSE_DIR", "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
CAP         = parse(Float64, get(ENV, "CAP", "3.0"))
TOL         = parse(Float64, get(ENV, "TOL", "0.01"))
COAST_CELLS = parse(Int, get(ENV, "COAST_CELLS", "3"))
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
dyG(J) = R * deg2rad(yf(J + 1) - yf(J))
dxG(J) = R * cosd(yf(J)) * dλ                                     # the south face of row J

# the coastal strip: wet cells within COAST_CELLS of land (east-west periodic, rows clipped)
NI, NJ = size(wet)
function coastal_strip(wet::BitMatrix, nc::Int)
    NI, NJ = size(wet); c = falses(NI, NJ)
    for j in 1:NJ, i in 1:NI
        wet[i, j] || continue
        c[i, j] = any(!wet[mod1(i + di, NI), jj] for di in -nc:nc, jj in max(1, j - nc):min(NJ, j + nc))
    end
    c
end
coast = coastal_strip(BitMatrix(wet), COAST_CELLS)
pack = wet .& .!coast
# the faces between a region m and the wet cells outside it: (i, j, sign, length), sign + when the flux (east / north +)
# enters m
faces_u(m) = [(i, j, m[i, j] ? 1.0 : -1.0, dyG(j)) for j in 1:NJ, i in 1:NI
              if wet[i, j] && wet[mod1(i - 1, NI), j] && m[i, j] != m[mod1(i - 1, NI), j]]
faces_v(m) = [(i, j, m[i, j] ? 1.0 : -1.0, dxG(j)) for j in 2:NJ, i in 1:NI
              if wet[i, j] && wet[i, j - 1] && m[i, j] != m[i, j - 1]]
inflow(Un, Vn, fu, fv) = sum(sg * Un[i, j] * l for (i, j, sg, l) in fu; init = 0.0) +
                         sum(sg * Vn[i, j] * l for (i, j, sg, l) in fv; init = 0.0)
fu, fv = faces_u(coast), faces_v(coast)

# the ever-capped cells: SIheff >= CAP - TOL in at least one 5-day record of the years (a first pass over SIheff)
hmax = zeros(NI, NJ)
for y in YEARS
    NCDataset(bfile("SIheff", y)) do d
        H = pick(d, ("SIheff", "SIHeff", "SIHEFF"))
        for n in 1:size(H, 3)
            hmax .= max.(hmax, z(g(H[:, Js, n])))
        end
    end
end
kcap = wet .& (hmax .>= CAP - TOL)                 # region K
srest = coast .& .!kcap                            # the rest of the strip
fuK, fvK = faces_u(kcap), faces_v(kcap); fuS, fvS = faces_u(srest), faces_v(srest)
csum(A, m) = sum(A[i, j] * rA[j] for j in axes(A, 2), i in axes(A, 1) if m[i, j])
@info @sprintf("coastal strip (%d cells of land): %.3g million km², pack %.3g million km²; %d + %d faces between them",
               COAST_CELLS, csum(ones(NI, NJ), coast) / 1e12, csum(ones(NI, NJ), pack) / 1e12, length(fu), length(fv))
@info @sprintf("ever capped (SIheff >= %.2f m in some record): %d cells, %.0f km², %d of them in the strip",
               CAP - TOL, count(kcap), csum(ones(NI, NJ), kcap) / 1e6, count(kcap .& coast))
@info @sprintf("B-SOSE south of %.2fS: %d rows (to %.2fS), %.3g million km² wet; northern line at %.2fS",
               -SOUTH_OF, length(Js), -yc[Jn], sum(rA[j] for i in axes(wet, 1), j in axes(wet, 2) if wet[i, j]) / 1e12, -yf(Jn + 1))

# ── per 5-day record: volumes, the flux across the line, the fresh water (kg/s, + into the ocean) ─────
st = DateTime[]; Vi = Float64[]; Vs = Float64[]; Q = Float64[]; Fw = Float64[]
Ffree = Float64[]; Afree = Float64[]; Fice = Float64[]; Aice = Float64[]   # kg/s and m², ice-free and ice-covered cells
osum = zeros(size(wet)); ocnt = zeros(Int, size(wet))                      # per cell, over its ice-free records
VC = Float64[]; FC = Float64[]; QC = Float64[]                              # strip: ice + snow m³, fresh water kg/s, m³/s in
VK = Float64[]; FK = Float64[]; QK = Float64[]; VS = Float64[]; FS = Float64[]; QS = Float64[]   # ever capped; rest of strip
Acap = Float64[]; AcapC = Float64[]                                         # capped area, all and in the strip, m²
snow_ok = true
for y in YEARS
    dh, dv, dfo, dfa = NCDataset(bfile("SIheff", y)), NCDataset(bfile("SIvheff", y)), NCDataset(bfile("oceFWflx", y)),
                       NCDataset(bfile("SIatmFW", y))
    ps = bfind("SIhsnow", y)
    ds = isempty(ps) ? nothing : NCDataset(ps)
    ds === nothing && (@warn "no 5-day SIhsnow for $y: the snow is left out of dV"; global snow_ok = false)
    du = NCDataset(bfile("SIuheff", y)); U = pick(du, ("SIuheff", "SIUHEFF"))
    H = pick(dh, ("SIheff", "SIHeff", "SIHEFF")); V = pick(dv, ("SIvheff", "SIVHEFF"))
    Fo = pick(dfo, ("oceFWflx", "OCEFWFLX")); Fa = pick(dfa, ("SIatmFW", "SIATMFW"))
    S = ds === nothing ? nothing : pick(ds, ("SIhsnow", "SIHSNOW"))
    t = DateTime.(dh["time"][:])
    for d in (du, dv, dfo, dfa, ds)
        d === nothing || DateTime.(d["time"][:]) == t || error("B-SOSE $y: 5-day files hold different records")
    end
    for n in eachindex(t)
        push!(st, t[n] - Hour(60))                                  # the 5-day mean's centre
        Hn = z(g(H[:, Js, n]))
        push!(Vi, area_sum(Hn))
        Sn = S === nothing ? zeros(NI, NJ) : z(g(S[:, Js, n])) .* (RHO_SNOW / RHO_ICE)
        push!(Vs, area_sum(Sn))
        push!(VC, csum(Hn .+ Sn, coast))
        capped = wet .& (Hn .>= CAP - TOL)
        push!(Acap, csum(ones(NI, NJ), capped)); push!(AcapC, csum(ones(NI, NJ), capped .& coast))
        Un = z(g(U[:, Js, n])); Vn = z(g(V[:, Js, n]))
        push!(QC, inflow(Un, Vn, fu, fv)); push!(QK, inflow(Un, Vn, fuK, fvK)); push!(QS, inflow(Un, Vn, fuS, fvS))
        push!(VK, csum(Hn .+ Sn, kcap)); push!(VS, csum(Hn .+ Sn, srest))
        push!(Q, -sum(z(g(V[:, Jn + 1, n]))) * dxN)                 # m³/s carried south, into the region
        D = z(g(Fo[:, Js, n])) .- z(g(Fa[:, Js, n]))
        push!(Fw, area_sum(D)); push!(FC, csum(D, coast)); push!(FK, csum(D, kcap)); push!(FS, csum(D, srest))
        free = wet .& (Hn .== 0)
        ff = af = fi = ai = 0.0
        for j in axes(D, 2), i in axes(D, 1)
            wet[i, j] || continue
            if free[i, j]
                ff += D[i, j] * rA[j]; af += rA[j]
            else
                fi += D[i, j] * rA[j]; ai += rA[j]
            end
        end
        push!(Ffree, ff); push!(Afree, af); push!(Fice, fi); push!(Aice, ai)
        osum .+= ifelse.(free, D, 0.0); ocnt .+= free
        GC.gc(false)
    end
    close(du); close(dh); close(dv); close(dfo); close(dfa); ds === nothing || close(ds)
    @info "$y: $(length(t)) records"
end

# ── between record centres ───────────────────────────────────────────────────────────────────
mid = DateTime[]; dVi = Float64[]; dVs = Float64[]; cv = Float64[]; th = Float64[]
thf = Float64[]; thc = Float64[]; offr = Float64[]                          # thermo(free), thermo(corr), offset kg/m²/s
dVK = Float64[]; thK = Float64[]; qK = Float64[]; dVS = Float64[]; thS = Float64[]; qS = Float64[]
dVC = Float64[]; thC = Float64[]; qC = Float64[]; capm = Float64[]; capCm = Float64[]; icem = Float64[]; Δd = Float64[]
orate(n) = Afree[n] > 0 ? Ffree[n] / Afree[n] : 0.0
for n in 2:length(st)
    Δs = Dates.value(st[n] - st[n-1]) / 1000
    Δs > 6 * 86400 && (@warn "gap of $(Δs / 86400) days before $(st[n]): interval skipped"; continue)
    push!(mid, st[n-1] + (st[n] - st[n-1]) ÷ 2)
    push!(dVi, (Vi[n] - Vi[n-1]) / KM3); push!(dVs, (Vs[n] - Vs[n-1]) / KM3)
    push!(cv, (Q[n] + Q[n-1]) / 2 * Δs / KM3)
    push!(th, -(Fw[n] + Fw[n-1]) / 2 * Δs / RHO_ICE / KM3)
    push!(thf, -(Ffree[n] + Ffree[n-1]) / 2 * Δs / RHO_ICE / KM3)
    push!(thc, -((Fice[n] - orate(n) * Aice[n]) + (Fice[n-1] - orate(n-1) * Aice[n-1])) / 2 * Δs / RHO_ICE / KM3)
    push!(offr, (orate(n) + orate(n-1)) / 2)
    push!(dVC, (VC[n] - VC[n-1]) / KM3); push!(thC, -(FC[n] + FC[n-1]) / 2 * Δs / RHO_ICE / KM3)
    push!(qC, (QC[n] + QC[n-1]) / 2 * Δs / KM3)
    push!(dVK, (VK[n] - VK[n-1]) / KM3); push!(thK, -(FK[n] + FK[n-1]) / 2 * Δs / RHO_ICE / KM3); push!(qK, (QK[n] + QK[n-1]) / 2 * Δs / KM3)
    push!(dVS, (VS[n] - VS[n-1]) / KM3); push!(thS, -(FS[n] + FS[n-1]) / 2 * Δs / RHO_ICE / KM3); push!(qS, (QS[n] + QS[n-1]) / 2 * Δs / KM3)
    push!(capm, (Acap[n] + Acap[n-1]) / 2 / 1e6); push!(capCm, (AcapC[n] + AcapC[n-1]) / 2 / 1e6)   # km²
    push!(icem, (Aice[n] + Aice[n-1]) / 2 / 1e6); push!(Δd, Δs / 86400)
end
res = dVi .+ dVs .- cv .- th
resc = dVi .+ dVs .- cv .- thc
resC = dVC .- qC .- thC                                            # the strip
resP = res .- resC                                                 # the pack: dV - conv(50S) + qC - thermo, the rest
resK = dVK .- qK .- thK                                            # the ever-capped cells
resS = dVS .- qS .- thS                                            # the rest of the strip
resO = res .- resK .- resS                                         # everything else (the pack without its capped cells)
const MYR = 365.25 * 86400 / 1000                                  # kg/m²/s -> m of fresh water a year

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

println("\n", rule, "\nTHE OFFSET: oceFWflx - SIatmFW in the ice-free cells (no ice: it should be 0)\n",
        "  offset: its mean there, m of water a year (+ into the ocean); thermo(free): their part of thermo;\n",
        "  thermo(corr): the ice-covered cells' part minus offset × their area; resid(corr) = dV ice + dV snow - conv - thermo(corr)\n", rule)
println("  month    |  offset m/yr  thermo(free) | thermo(corr) |  resid(corr)  /|thermo(corr)|")
for ym in months
    k = findall(d -> (year(d), month(d)) == ym, mid)
    @printf("  %4d-%02d  | %12.4f %13.0f | %12.0f | %12.0f %9.0f%%\n", ym..., mean(offr[k]) * MYR, sum(thf[k]), sum(thc[k]),
            sum(resc[k]), 100 * sum(resc[k]) / max(abs(sum(thc[k])), 1e-9))
end
for (name, sel) in (("growth Mar-Sep", d -> 3 <= month(d) <= 9), ("melt Oct-Feb", d -> !(3 <= month(d) <= 9)), ("all", d -> true))
    k = findall(sel, mid)
    @printf("  %-15s| %11.4f %13.0f | %12.0f | %12.0f %9.0f%%\n", name, mean(offr[k]) * MYR, sum(thf[k]), sum(thc[k]),
            sum(resc[k]), 100 * sum(resc[k]) / max(abs(sum(thc[k])), 1e-9))
end
omap = ifelse.(ocnt .> 0, osum ./ max.(ocnt, 1) .* MYR, NaN)       # m of water a year, over each cell's ice-free records
println("\n  the offset by latitude band (ice-free records only, area-weighted), m of water a year:")
for (lo, hi) in ((-90, -70), (-70, -65), (-65, -60), (-60, -55), (-55, SOUTH_OF))
    jj = findall(j -> lo <= yc[j] < hi, Js)
    w = [(omap[i, j], rA[j]) for j in jj, i in axes(omap, 1) if isfinite(omap[i, j])]
    isempty(w) ? @printf("    %3.0f-%3.0fS: no ice-free cell\n", -hi, -lo) :
                 @printf("    %3.0f-%3.0fS: %8.4f  (%d cells)\n", -hi, -lo, sum(first.(w) .* last.(w)) / sum(last.(w)), length(w))
end
let o = mean(offr) * MYR
    @printf("  a uniform %.4f m/yr over corner_ice_budget's 96E box (16437 km²) is %.1f km³ of ice a year\n",
            o, o * 16437e6 * 1000 / RHO_ICE / KM3)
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

fig2 = Figure(size = (1500, 700), fontsize = 13)
Label(fig2[0, 1:2], "B-SOSE i156: oceFWflx - SIatmFW over each cell's ice-free 5-day records, $(join(YEARS, "-")) " *
      "(no ice: it should be 0), m of fresh water a year"; font = :bold, fontsize = 15)
L2 = let v = abs.(filter(isfinite, vec(omap))); isempty(v) ? 1.0 : max(quantile(v, 0.98), 1e-4) end
ax3 = Axis(fig2[1, 1]; xlabel = "longitude", ylabel = "latitude", aspect = DataAspect())
hm = heatmap!(ax3, xc, yc[Js], omap; colormap = :balance, colorrange = (-L2, L2), nan_color = :grey80)
Colorbar(fig2[1, 2], hm; label = "m/yr (+ into the ocean)")
out2 = joinpath(OUTDIR, "bsose_ice_closure_offset_$(join(YEARS, "-")).png"); save(out2, fig2); @info "wrote $out2"

# ── where the sink is ────────────────────────────────────────────────────────────────────────
println("\n", rule, "\nWHERE THE SINK IS: the cap (cells at SIheff >= $(CAP - TOL) m) and the coastal strip ($COAST_CELLS cells of land)\n",
        "  km³ of ice equivalent; in(coast): ice carried into the strip (centred SIuheff/SIvheff); resid(coast) = dV - in - thermo\n", rule)
println("  month    | capped km²  in strip |  dV coast  in(coast)  thermo coast  resid coast | resid pack | resid all")
for ym in months
    k = findall(d -> (year(d), month(d)) == ym, mid)
    @printf("  %4d-%02d  | %10.0f %9.0f | %9.0f %10.0f %13.0f %12.0f | %10.0f | %9.0f\n", ym..., mean(capm[k]), mean(capCm[k]),
            sum(dVC[k]), sum(qC[k]), sum(thC[k]), sum(resC[k]), sum(resP[k]), sum(res[k]))
end
for (name, sel) in (("growth Mar-Sep", d -> 3 <= month(d) <= 9), ("melt Oct-Feb", d -> !(3 <= month(d) <= 9)), ("all", d -> true))
    k = findall(sel, mid)
    @printf("  %-15s| %9.0f %9.0f | %9.0f %10.0f %13.0f %12.0f | %10.0f | %9.0f\n", name, mean(capm[k]), mean(capCm[k]),
            sum(dVC[k]), sum(qC[k]), sum(thC[k]), sum(resC[k]), sum(resP[k]), sum(res[k]))
end
let aC = csum(ones(NI, NJ), coast) / 1e6, aP = csum(ones(NI, NJ), pack) / 1e6, yrs = sum(Δd) / 365.25
    @printf("  per unit area, m of ice a year: coast %.3f, pack %.3f (the strip is %.1f %% of the area)\n",
            sum(resC) * 1e3 / aC / yrs, sum(resP) * 1e3 / aP / yrs, 100aC / (aC + aP))
end

# regressions of the residual rate (km³/day) on the capped area and on the ice-covered area (km²)
rate = res ./ Δd
fit(X, y) = X \ y
cor_(a, b) = (std(a) > 0 && std(b) > 0) ? cor(a, b) : NaN
bc = fit(hcat(capm, ones(length(capm))), rate); bi = fit(hcat(icem, ones(length(icem))), rate)
b2 = fit(hcat(capm, icem, ones(length(capm))), rate)
println("\n  the residual rate (km³/day) regressed on area (km²); slope × 1000 = m of ice a day per km² of that area:")
@printf("    capped area:       r = %6.3f, slope %9.3e (%7.3f m/day per capped cell), intercept %7.2f km³/day\n",
        cor_(capm, rate), bc[1], bc[1] * 1e3, bc[2])
@printf("    ice-covered area:  r = %6.3f, slope %9.3e (%7.4f m/day), intercept %7.2f km³/day\n",
        cor_(icem, rate), bi[1], bi[1] * 1e3, bi[2])
@printf("    both:              capped %9.3e (%7.3f m/day), ice-covered %9.3e (%7.4f m/day), intercept %7.2f\n",
        b2[1], b2[1] * 1e3, b2[2], b2[2] * 1e3, b2[3])
@printf("  all of the residual in the capped cells would be a cut of %.3f m of ice a day in each (mean capped area %.0f km²)\n",
        sum(res) * 1e3 / max(sum(capm .* Δd), 1e-9), mean(capm))
println()

fig3 = Figure(size = (1400, 600), fontsize = 13)
Label(fig3[0, 1:2], "B-SOSE i156 south of $(-SOUTH_OF)S: where the ice goes without fresh water"; font = :bold, fontsize = 15)
ax4 = Axis(fig3[1, 1]; xlabel = "capped area (SIheff ≥ $(CAP - TOL) m), km²", ylabel = "residual, km³ of ice a day",
           title = @sprintf("5-day intervals: r = %.2f", cor_(capm, rate)))
scatter!(ax4, capm, rate; color = month.(mid), colormap = :phase, markersize = 7)
ax5 = Axis(fig3[1, 2]; xlabel = "days since $(Date(mid[1]))", ylabel = "km³ of ice, cumulative",
           title = "residual: coastal strip ($COAST_CELLS cells) and pack")
lines!(ax5, days, cumsum(resC); color = :firebrick, label = "coast"); lines!(ax5, days, cumsum(resP); color = :steelblue, label = "pack")
lines!(ax5, days, cumsum(res); color = :black, label = "all"); hlines!(ax5, [0]; color = :grey60); axislegend(ax5; position = :lb)
out3 = joinpath(OUTDIR, "bsose_ice_closure_where_$(join(YEARS, "-")).png"); save(out3, fig3); @info "wrote $out3"

# ── the ever-capped cells against the rest of the strip ──────────────────────────────────────
println("\n", rule, "\nTHE EVER-CAPPED CELLS (SIheff >= $(CAP - TOL) m in some record), THE REST OF THE STRIP, THE REST\n",
        "  km³ of ice equivalent; in: carried in across the region's edge (centred SIuheff/SIvheff: into thick cells an\n",
        "  overestimate, which would move sink from the rest of the strip into the capped cells); resid = dV - in - thermo\n", rule)
println("  month    | capped: dV      in  thermo   resid | rest of strip: dV      in  thermo   resid | others resid")
for ym in months
    k = findall(d -> (year(d), month(d)) == ym, mid)
    @printf("  %4d-%02d  | %10.0f %7.0f %7.0f %7.0f | %17.0f %7.0f %7.0f %7.0f | %12.0f\n", ym...,
            sum(dVK[k]), sum(qK[k]), sum(thK[k]), sum(resK[k]), sum(dVS[k]), sum(qS[k]), sum(thS[k]), sum(resS[k]), sum(resO[k]))
end
for (name, sel) in (("growth Mar-Sep", d -> 3 <= month(d) <= 9), ("melt Oct-Feb", d -> !(3 <= month(d) <= 9)), ("all", d -> true))
    k = findall(sel, mid)
    @printf("  %-15s| %9.0f %7.0f %7.0f %7.0f | %17.0f %7.0f %7.0f %7.0f | %12.0f\n", name,
            sum(dVK[k]), sum(qK[k]), sum(thK[k]), sum(resK[k]), sum(dVS[k]), sum(qS[k]), sum(thS[k]), sum(resS[k]), sum(resO[k]))
end
let aK = csum(ones(NI, NJ), kcap) / 1e6, aS = csum(ones(NI, NJ), srest) / 1e6, yrs = sum(Δd) / 365.25
    @printf("  per unit area, m of ice a year: ever capped %.2f (%.0f km², %d cells), rest of strip %.3f (%.0f km²)\n",
            sum(resK) * 1e3 / aK / yrs, aK, count(kcap), sum(resS) * 1e3 / aS / yrs, aS)
    @printf("  share of the sink: ever capped %.0f %%, rest of strip %.0f %%, others %.0f %%\n",
            100sum(resK) / sum(res), 100sum(resS) / sum(res), 100sum(resO) / sum(res))
end
println()
