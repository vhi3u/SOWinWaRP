# ==============================================================================================
# corner_ice_budget.jl -- how much ice the wind drives into each coastal corner, and how it leaves:
# a run against B-SOSE i156, box by box, month by month.
#
#     julia --project=. tools/corner_ice_budget.jl bsose_mitice
#
# WHY. With a 3 m cap (bsose_mitice since b39899e) the run cut hundreds of metres of ice a year out of a few coastal
# cells (96-98E, 101-104E, 116E, 122E) and dumped it into the ocean as fresh water: surface S there is -8 g/kg
# against B-SOSE. B-SOSE sends ice into the same corners (its 65S flux at 96E is -0.25 m²/s) yet sits at its own
# 3 m cap only 3-12 % of the time there. So either less ice arrives in B-SOSE's corners, or B-SOSE disposes of it
# some other way (melting it with ocean heat). This tool separates the two.
#
# THE BUDGET, per box of wet cells, km³ of ice, + = more ice in the box:
#     dV      the change in volume, Σ HEFF·area
#     conv    ice carried in across the box's edges (drift)
#     thermo  everything else: growth - melt, and for the run also the cap's cut (dV = conv + thermo)
# B-SOSE: dV from its 5-day SIheff (means, so between record centres), conv EXACTLY from its 5-day SIuheff/SIvheff
#         (MITgcm's own accumulated transports, m²/s, on the west/south faces), thermo = dV - conv. It wrote no
#         growth diagnostics, so its thermo cannot be split into growth, melt and cap (ice_growth_budget.jl).
# run:    dV from the daily h·ℵ snapshots, thermo from the daily mean EmPmR of <RUN>_mitice_fluxes.nc (MITgcm's
#         fresh water out of the ocean, kg/m²/s: ice + snow growth as ice, ρᵢ = 910), conv = dV - thermo.
#         EmPmR also carries the open water's E - P (~1e-5 kg/m²/s, ~0.1 cm of ice a day): small against the
#         corners' 1e-3 and more, but it makes the run's thermo slightly less exact in summer.
# Both on B-SOSE's grid cell for cell (checked), the same boxes, the run's dates.
#
# B-SOSE'S THERMO FROM ITS FRESH WATER (when its 5-day oceFWflx is there). SIuheff/SIvheff are CENTRED transports
# (seaice_diagnostics_state.F: UICE·(HEFF(i)+HEFF(i-1))/2), not the DST3 flux the model applied, so they overstate
# the ice carried into a thick corner from thinner neighbours. The fresh water needs no transport:
#     thermo(ice) = -(oceFWflx - SIatmFW)/ρᵢ   the ice + snow mass exchanged with the ocean, exactly (SIatmFW is the
#                                             atmosphere's and land's fresh water, runoff included, seaice_growth.F)
#     thermo(FW)  = -(oceFWflx - HJ)/ρᵢ        like the run's EmPmR: also the open water's E - P. HJ = Hammond & Jones
#                                             runoff on B-SOSE's grid (HJ_FIELD, coastal_freshwater_hj_bsgrid.nc)
#     conv = dV - thermo(ice)                  B-SOSE's ice carried in, without the centred transports
#
# FRESH-WATER MAPS. Over the run's window, per cell, the fresh water the ocean got, as metres of ice (+ = fresher):
# run -EmPmR/ρᵢ against B-SOSE (oceFWflx - HJ)/ρᵢ, 90-135E south of 63S (MAP="lon0:lon1:lat"), and per box the
# share of its fresh water in its TOP cells -- is the run's coast fresh because its ice melt is concentrated?
#
# BOXES (default): wet cells south of a latitude between two longitudes, around the run's largest cuts and
# B-SOSE's most persistent cap (128E):
#     96E 95.0-99.0E south of 64.70S | 101-104E 100.0-105.0E, 64.80S | 116E 113.0-119.0E, 66.00S
#     122E 120.5-124.0E, 66.30S | 128E bay 126.5-130.0E, 66.30S
# ENV BOXES="name:lon0:lon1:lat;..." replaces them. Also DIR, OUTDIR (plots/<RUN>/), BSOSE_DIR.
# PRINTS per box: month | run dV conv thermo | B-SOSE dV conv thermo (centred) | B-SOSE conv thermo (ice) thermo (FW),
#        the totals, and the fresh water's concentration per box.
# WRITES <RUN>_corner_ice_budget.png: per box, cumulative conv and thermo, run and B-SOSE (both of B-SOSE's).
#        <RUN>_corner_freshwater_map.png: the window's fresh water per cell, run, B-SOSE, run - B-SOSE.
# ==============================================================================================

@isdefined(run_file) || include(joinpath(@__DIR__, "..", "src", "run_registry.jl"))   # run_file: output/<run>/
using NCDatasets, CairoMakie, Dates, Printf, Statistics

ENV["HDF5_USE_FILE_LOCKING"] = "FALSE"

RUN = isempty(ARGS) ? get(ENV, "RUN", "") : ARGS[1]
isempty(RUN) && error("give the run name: julia --project=. tools/corner_ice_budget.jl <RUN>")
DIR       = get(ENV, "DIR", ".")
OUTDIR    = get(ENV, "OUTDIR", joinpath("plots", RUN))
BSOSE_DIR = get(ENV, "BSOSE_DIR", "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
HJ_FIELD  = get(ENV, "HJ_FIELD", "coastal_freshwater_hj_bsgrid.nc")
MAPBOX    = let p = split(get(ENV, "MAP", "90:135:-63"), ':'); (parse(Float64, p[1]), parse(Float64, p[2]), parse(Float64, p[3])) end
const TOPN = 3
const RHO_ICE = 910.0
const R = 6.371e6
const KM3 = 1e9

g(A) = Float64.(coalesce.(A, NaN))
z(A) = replace(A, NaN => 0.0)
pick(d, names) = d[first(k for k in names if haskey(d, k))]

boxes = let s = get(ENV, "BOXES", "96E:95.0:99.0:-64.70;101-104E:100.0:105.0:-64.80;116E:113.0:119.0:-66.00;122E:120.5:124.0:-66.30;128E bay:126.5:130.0:-66.30")
    [(name = String(p[1]), lon0 = parse(Float64, p[2]), lon1 = parse(Float64, p[3]), lat = parse(Float64, p[4]))
     for p in (split(b, ':') for b in split(s, ';') if !isempty(strip(b)))]
end

# ── the run's cells on B-SOSE's grid ─────────────────────────────────────────────────────────
ipath = run_file(RUN, "sea_ice"; dir = DIR); fpath = run_file(RUN, "mitice_fluxes"; dir = DIR)
for p in (ipath, fpath)
    isfile(p) || error("$p not found; set DIR to the run directory")
end
di = NCDataset(ipath)
λ = g(di["λ_caa"][:]); φ = g(di["φ_aca"][:]); Nx, Ny = length(λ), length(φ)
istart = DateTime(di.attrib["start_date"])
idays = [istart + Millisecond(round(Int, 1000t)) for t in g(di["time"][:])]
df = NCDataset(fpath)
fstart = DateTime(df.attrib["start_date"])
fdays = [fstart + Millisecond(round(Int, 1000t)) for t in g(df["time"][:])]

bfind(token, y) = (want = lowercase("$(token)_bsoseI156_$(y)_5day.nc");
                   hits = filter(f -> lowercase(f) == want, readdir(BSOSE_DIR));
                   isempty(hits) ? "" : joinpath(BSOSE_DIR, first(hits)))
bfile(token, y) = (p = bfind(token, y); isempty(p) ? error("no $(token)_bsoseI156_$(y)_5day.nc in $BSOSE_DIR") : p)
years = year(idays[1]):year(idays[end])
xc, yc = NCDataset(d -> (g(d["XC"][:]), g(d["YC"][:])), bfile("SIheff", first(years)))
xc = ndims(xc) == 1 ? xc : xc[:, 1]; yc = ndims(yc) == 1 ? yc : yc[1, :]
Ir = [argmin(abs.(xc .- x)) for x in λ]; Jr = [argmin(abs.(yc .- y)) for y in φ]
(maximum(abs.(xc[Ir] .- λ)) < 1e-3 && maximum(abs.(yc[Jr] .- φ)) < 1e-3 && Ir == Ir[1]:Ir[end] && Jr == Jr[1]:Jr[end]) ||
    error("the run is not on B-SOSE's grid")
i0, j0 = Ir[1] - 1, Jr[1] - 1                                  # B-SOSE index = run index + (i0, j0)
wet = NCDataset(joinpath(BSOSE_DIR, "grid.nc")) do d
    D = g(d["Depth"][:, :]); size(D) == (length(xc), length(yc)) || error("grid.nc Depth $(size(D))")
    z(D) .> 0
end

# B-SOSE's grid metrics (spherical, from the centres; grid.nc's XG/YG are unreliable): faces halfway between centres
dλ = deg2rad(xc[2] - xc[1])
yf(J) = J <= 1 ? yc[1] - (yc[2] - yc[1]) / 2 : J > length(yc) ? yc[end] + (yc[end] - yc[end-1]) / 2 : (yc[J-1] + yc[J]) / 2
dxG(J) = R * cosd(yf(J)) * dλ                                   # the south face of row J
dyG(J) = R * deg2rad(yf(J + 1) - yf(J))
rA(J)  = R^2 * dλ * (sind(yf(J + 1)) - sind(yf(J)))

# ── the boxes, as B-SOSE cells ───────────────────────────────────────────────────────────────
function box_cells(b)
    c = [(I, J) for I in Ir, J in Jr if b.lon0 <= xc[I] <= b.lon1 && yc[J] <= b.lat && wet[I, J]]
    isempty(c) && error("box $(b.name) holds no wet cell")
    Set(c)
end
cells = [box_cells(b) for b in boxes]
for (b, c) in zip(boxes, cells)
    @info @sprintf("box %-9s %5.1f-%5.1fE south of %6.2fS: %d wet cells, %.0f km²", b.name, b.lon0, b.lon1, -b.lat,
                   length(c), sum(rA(J) for (I, J) in c) / 1e6)
end
I1, I2 = minimum(first.(reduce(vcat, collect.(cells)))), maximum(first.(reduce(vcat, collect.(cells))))
J1, J2 = minimum(last.(reduce(vcat, collect.(cells)))), maximum(last.(reduce(vcat, collect.(cells))))
vol(H, c; Ioff = I1 - 1, Joff = J1 - 1) = sum(H[I - Ioff, J - Joff] * rA(J) for (I, J) in c)    # H on I1:I2 × J1:J2
# ice carried into the box, m³/s, from transports U (west faces, I1:I2+1) and V (south faces, J1:J2+1)
function inflow(U, V, c)
    q = 0.0
    for (I, J) in c
        u(i) = U[i - I1 + 1, J - J1 + 1]; v(j) = V[I - I1 + 1, j - J1 + 1]
        ((I - 1, J) in c) || (q += u(I) * dyG(J))
        ((I + 1, J) in c) || (q -= u(I + 1) * dyG(J))
        ((I, J - 1) in c) || (q += v(J) * dxG(J))
        ((I, J + 1) in c) || (q -= v(J + 1) * dxG(J + 1))
    end
    q
end
nb = length(boxes)

# the map's region, run indices and B-SOSE indices
mI = findall(x -> MAPBOX[1] <= x <= MAPBOX[2], λ); mJ = findall(y -> y <= MAPBOX[3], φ)
(isempty(mI) || isempty(mJ)) && error("MAP $MAPBOX holds no run cell")
mIb, mJb = (mI[1]:mI[end]) .+ i0, (mJ[1]:mJ[end]) .+ j0
mwet = wet[mIb, mJb]
marea = [rA(J) for _ in mIb, J in mJb]

# Hammond & Jones on the run's grid (kg/m²/s, + into the ocean): B-SOSE's runoff, to take out of its oceFWflx
HJ = if isfile(HJ_FIELD)
    NCDataset(HJ_FIELD) do d
        lo, la = g(d["lon"][:]), g(d["lat"][:]); F = z(g(d["freshwater_flux"][:, :]))
        (size(F) == (Nx, Ny) && maximum(abs.(lo .- λ)) < 1e-3 && maximum(abs.(la .- φ)) < 1e-3) ||
            error("$HJ_FIELD is not on the run's grid")
        F
    end
else
    @warn "$HJ_FIELD not found (set HJ_FIELD): B-SOSE's thermo(FW) and map keep its runoff"
    zeros(Nx, Ny)
end
# on B-SOSE's indices, for the boxes' block and the map
HJbox = HJ[(I1:I2) .- i0, (J1:J2) .- j0]; HJmap = HJ[mIb .- i0, mJb .- j0]

# ── B-SOSE: per 5-day record ─────────────────────────────────────────────────────────────────
# bF: box sums of oceFWflx - HJ, bI: of oceFWflx - SIatmFW (kg/s, + into the ocean); NaN where the file is missing.
# bmap: the window's (oceFWflx - HJ)·5 days per map cell, kg/m².
bc = DateTime[]; bV = Vector{Vector{Float64}}(); bQ = Vector{Vector{Float64}}()
bF = Vector{Vector{Float64}}(); bI = Vector{Vector{Float64}}()
bmap = zeros(length(mIb), length(mJb)); bmap_n = 0
win0, win1 = fdays[1] - Day(1), fdays[end]                      # the run's flux window
for y in years
    dh, du, dv = NCDataset(bfile("SIheff", y)), NCDataset(bfile("SIuheff", y)), NCDataset(bfile("SIvheff", y))
    H = pick(dh, ("SIheff", "SIHeff", "SIHEFF")); U = pick(du, ("SIuheff", "SIUHEFF")); V = pick(dv, ("SIvheff", "SIVHEFF"))
    st = DateTime.(dh["time"][:])
    (st == DateTime.(du["time"][:]) == DateTime.(dv["time"][:])) || error("B-SOSE $y: SIheff, SIuheff, SIvheff records differ")
    pf, pa = bfind("oceFWflx", y), bfind("SIatmFW", y)
    dfw = isempty(pf) ? nothing : NCDataset(pf); daf = isempty(pa) ? nothing : NCDataset(pa)
    dfw === nothing && @warn "no 5-day oceFWflx for $y in $BSOSE_DIR: B-SOSE's fresh-water budget and map skip it"
    daf === nothing && @warn "no 5-day SIatmFW for $y in $BSOSE_DIR: B-SOSE's thermo(ice) skips it"
    Fo = dfw === nothing ? nothing : pick(dfw, ("oceFWflx", "OCEFWFLX"))
    Fa = daf === nothing ? nothing : pick(daf, ("SIatmFW", "SIATMFW"))
    Fo === nothing || DateTime.(dfw["time"][:]) == st || error("B-SOSE $y: oceFWflx and SIheff records differ")
    Fa === nothing || DateTime.(daf["time"][:]) == st || error("B-SOSE $y: SIatmFW and SIheff records differ")
    for n in eachindex(st)
        Hn = z(g(H[I1:I2, J1:J2, n])); Un = z(g(U[I1:I2+1, J1:J2, n])); Vn = z(g(V[I1:I2, J1:J2+1, n]))
        push!(bc, st[n] - Hour(60)); push!(bV, [vol(Hn, c) for c in cells]); push!(bQ, [inflow(Un, Vn, c) for c in cells])
        if Fo === nothing
            push!(bF, fill(NaN, length(cells))); push!(bI, fill(NaN, length(cells)))
            continue
        end
        On = z(g(Fo[I1:I2, J1:J2, n]))
        push!(bF, [vol(On .- HJbox, c) for c in cells])
        push!(bI, Fa === nothing ? fill(NaN, length(cells)) : [vol(On .- z(g(Fa[I1:I2, J1:J2, n])), c) for c in cells])
        if win0 <= st[n] - Hour(60) <= win1
            bmap .+= (z(g(Fo[mIb, mJb, n])) .- HJmap) .* (5 * 86400); global bmap_n += 1
        end
    end
    close(dh); close(du); close(dv)
    dfw === nothing || close(dfw); daf === nothing || close(daf)
end
# between consecutive record centres: dV, conv from the two records' mean transports, thermo the rest
# thermo(FW), thermo(ice): -(fresh water into the ocean)/ρᵢ over the interval, from the two records' means
bmid = DateTime[]; bdV = Vector{Vector{Float64}}(); bconv = Vector{Vector{Float64}}()
bthF = Vector{Vector{Float64}}(); bthI = Vector{Vector{Float64}}()
for n in 2:length(bc)
    Δs = Dates.value(bc[n] - bc[n-1]) / 1000
    push!(bmid, bc[n-1] + (bc[n] - bc[n-1]) ÷ 2)
    push!(bdV, (bV[n] .- bV[n-1]) ./ KM3); push!(bconv, (bQ[n] .+ bQ[n-1]) ./ 2 .* Δs ./ KM3)
    push!(bthF, .-(bF[n] .+ bF[n-1]) ./ 2 .* Δs ./ RHO_ICE ./ KM3)
    push!(bthI, .-(bI[n] .+ bI[n-1]) ./ 2 .* Δs ./ RHO_ICE ./ KM3)
end
bconvI = [bdV[k] .- bthI[k] for k in eachindex(bdV)]

# ── the run: per day ─────────────────────────────────────────────────────────────────────────
rd2(v, n) = (ndims(v) == 4 ? v[:, :, 1, n] : v[:, :, n])
hv, av, ev = di["h"], di["ℵ"], df["EmPmR"]
sub(A) = z(g(A))[(I1:I2) .- i0, (J1:J2) .- j0]
rmid = DateTime[]; rdV = Vector{Vector{Float64}}(); rth = Vector{Vector{Float64}}()
rmap = zeros(length(mIb), length(mJb)); rmap_n = 0              # the window's -EmPmR·1 day per map cell, kg/m²
snap = Dict(d => n for (n, d) in enumerate(idays))
for (m, te) in enumerate(fdays)
    Ef = z(g(rd2(ev, m)))
    global rmap_n += 1; rmap .-= Ef[mI[1]:mI[end], mJ[1]:mJ[end]] .* 86400
    a = get(snap, te - Day(1), 0); b = get(snap, te, 0)
    (a == 0 || b == 0) && continue
    Ha = sub(rd2(hv, a)) .* sub(rd2(av, a)); Hb = sub(rd2(hv, b)) .* sub(rd2(av, b))
    E = Ef[(I1:I2) .- i0, (J1:J2) .- j0]
    push!(rmid, te - Hour(12))
    push!(rdV, [(vol(Hb, c) - vol(Ha, c)) / KM3 for c in cells])
    push!(rth, [vol(E, c) * 86400 / RHO_ICE / KM3 for c in cells])
end
close(di); close(df)
isempty(rmid) && error("no daily flux window matched two sea-ice snapshots a day apart")
rconv = [rdV[k] .- rth[k] for k in eachindex(rdV)]

# ── tables ───────────────────────────────────────────────────────────────────────────────────
months = unique([(year(d), month(d)) for d in rmid])
msum(ts, xs, ym, b) = (k = findall(t -> (year(t), month(t)) == ym, ts); isempty(k) ? NaN : sum(xs[i][b] for i in k))
inrun(t) = rmid[1] - Day(1) <= t <= rmid[end] + Day(1)
bar = "="^140
hasI = any(x -> any(isfinite, x), bthI); hasF = any(x -> any(isfinite, x), bthF)
println("\n", bar, "\nCORNER ICE BUDGETS, $RUN against B-SOSE i156 -- km³ of ice per month, + = more ice in the box\n",
        "  dV = conv + thermo. run: thermo from EmPmR (growth - melt - the cap's cut, + open-water E - P), conv = dV - thermo.\n",
        "  B-SOSE (centred): conv from SIuheff/SIvheff (CENTRED, an overestimate into thick corners), thermo = dV - conv.\n",
        "  B-SOSE (fresh water): thermo(ice) = -(oceFWflx - SIatmFW)/ρᵢ, conv = dV - thermo(ice); thermo(FW) = -(oceFWflx - HJ)/ρᵢ,\n",
        "  the run's thermo's counterpart.", hasF ? "" : "  [no oceFWflx: those columns are NaN]",
        hasI ? "" : "  [no SIatmFW: conv/thermo(ice) are NaN]", "\n", bar)
for (b, box) in enumerate(boxes)
    println(@sprintf("\n  %s  (%.1f-%.1fE, south of %.2fS, %d cells)", box.name, box.lon0, box.lon1, -box.lat, length(cells[b])))
    println("  month    |     run dV    conv  thermo |  B-SOSE dV  centred: conv  thermo | fresh water: conv  thermo(ice) thermo(FW)")
    for ym in months
        @printf("  %4d-%02d  | %10.2f %7.2f %7.2f | %10.2f %13.2f %7.2f | %18.2f %12.2f %10.2f\n", ym...,
                msum(rmid, rdV, ym, b), msum(rmid, rconv, ym, b), msum(rmid, rth, ym, b),
                msum(bmid, bdV, ym, b), msum(bmid, bconv, ym, b), msum(bmid, bdV, ym, b) - msum(bmid, bconv, ym, b),
                msum(bmid, bconvI, ym, b), msum(bmid, bthI, ym, b), msum(bmid, bthF, ym, b))
    end
    kk = findall(inrun, bmid)
    rs = (sum(x[b] for x in rdV), sum(x[b] for x in rconv), sum(x[b] for x in rth))
    bs = (sum(bdV[k][b] for k in kk), sum(bconv[k][b] for k in kk), sum(bdV[k][b] - bconv[k][b] for k in kk))
    bw = (sum(bconvI[k][b] for k in kk), sum(bthI[k][b] for k in kk), sum(bthF[k][b] for k in kk))
    @printf("  total    | %10.2f %7.2f %7.2f | %10.2f %13.2f %7.2f | %18.2f %12.2f %10.2f\n", rs..., bs..., bw...)
    @printf("  -> ice carried in: run %.1f km³, B-SOSE %.1f (centred) / %.1f (fresh water) km³; removed in place: run %.1f, B-SOSE %.1f / %.1f km³\n",
            rs[2], bs[2], bw[1], -rs[3], -bs[3], -bw[2])
end
println()

# ── figure: cumulative conv and thermo ───────────────────────────────────────────────────────
mkpath(OUTDIR)
fig = Figure(size = (1500, 300 * cld(nb, 2) + 80), fontsize = 13)
Label(fig[0, 1:2], "$RUN: coastal corner ice budgets, cumulative km³ (solid run, dashed B-SOSE)"; font = :bold, fontsize = 15)
dsince(t) = Dates.value(Date(t) - Date(rmid[1]))
kb = findall(inrun, bmid)
for (b, box) in enumerate(boxes)
    ax = Axis(fig[cld(b, 2), mod1(b, 2)]; title = box.name, ylabel = "km³", xlabel = "days since $(Date(rmid[1]))")
    lines!(ax, dsince.(rmid), cumsum([x[b] for x in rconv]); color = :steelblue, label = "conv (carried in)")
    lines!(ax, dsince.(rmid), cumsum([x[b] for x in rth]); color = :firebrick, label = "thermo (grow - melt - cut)")
    lines!(ax, dsince.(bmid[kb]), cumsum([bconv[k][b] for k in kb]); color = :steelblue, linestyle = :dash)
    lines!(ax, dsince.(bmid[kb]), cumsum([bdV[k][b] - bconv[k][b] for k in kb]); color = :firebrick, linestyle = :dash)
    if hasI
        lines!(ax, dsince.(bmid[kb]), cumsum([bconvI[k][b] for k in kb]); color = :steelblue, linestyle = :dot,
               label = "B-SOSE from fresh water (dotted)")
        lines!(ax, dsince.(bmid[kb]), cumsum([bthI[k][b] for k in kb]); color = :firebrick, linestyle = :dot)
    end
    hlines!(ax, [0]; color = :grey60)
    b == 1 && axislegend(ax; position = :lb)
end
out = joinpath(OUTDIR, "$(RUN)_corner_ice_budget.png"); save(out, fig); @info "wrote $out"

# ── fresh water per cell: is the run's concentrated? ─────────────────────────────────────────
# metres of ice over the window, + = fresh water into the ocean (melt, the cut), - = brine (growth)
rm_ = ifelse.(mwet, rmap ./ RHO_ICE, NaN)
bm_ = bmap_n == 0 ? fill(NaN, size(rmap)) : ifelse.(mwet, bmap ./ RHO_ICE, NaN)
@info @sprintf("fresh-water map: %d run days, %d B-SOSE 5-day records", rmap_n, bmap_n)
function concentration(M, c)
    v = [M[I - mIb[1] + 1, J - mJb[1] + 1] * rA(J) for (I, J) in c if I in mIb && J in mJb]
    v = filter(isfinite, v); pos = sort(filter(>(0), v); rev = true)
    tot = sum(pos; init = 0.0)
    (net = sum(v; init = 0.0) / KM3, fresh = tot / KM3, top = tot == 0 ? NaN : sum(pos[1:min(TOPN, end)]) / tot,
     mx = maximum(filter(isfinite, [M[I - mIb[1] + 1, J - mJb[1] + 1] for (I, J) in c if I in mIb && J in mJb]); init = -Inf))
end
println(bar, "\nFRESH WATER INTO THE OCEAN OVER THE WINDOW, per box, as km³ of ice (run -EmPmR/ρᵢ; B-SOSE (oceFWflx - HJ)/ρᵢ)\n",
        "  net: melt - growth; fresh: the cells with net melt only; top$TOPN: their share in the box's $TOPN freshest cells; max: m of ice\n", bar)
println("  box        |   run net   fresh  top$TOPN    max m | B-SOSE net   fresh  top$TOPN    max m")
for (b, box) in enumerate(boxes)
    r = concentration(rm_, cells[b]); q = concentration(bm_, cells[b])
    @printf("  %-10s | %9.1f %7.1f %5.0f%% %8.1f | %10.1f %7.1f %5.0f%% %8.1f\n", box.name,
            r.net, r.fresh, 100r.top, r.mx, q.net, q.fresh, 100q.top, q.mx)
end
println()

lonm, latm = λ[mI[1]:mI[end]], φ[mJ[1]:mJ[end]]
L = let v = abs.(filter(isfinite, vcat(vec(rm_), vec(bm_)))); isempty(v) ? 1.0 : max(quantile(v, 0.99), 1e-3) end
fig2 = Figure(size = (1500, 1150), fontsize = 13)
Label(fig2[0, 1:2], @sprintf("%s: fresh water into the ocean, %s to %s, m of ice (+ fresher: melt, cut; - brine: growth)",
                             RUN, Date(win0), Date(win1)); font = :bold, fontsize = 15)
for (k, (M, ttl, lim)) in enumerate(((rm_, "run: -EmPmR/ρᵢ", L), (bm_, "B-SOSE: (oceFWflx - HJ)/ρᵢ", L),
                                      (rm_ .- bm_, "run - B-SOSE", L)))
    ax = Axis(fig2[k, 1]; title = ttl, ylabel = "latitude", xlabel = k == 3 ? "longitude" : "")
    hm = heatmap!(ax, lonm, latm, M; colormap = :balance, colorrange = (-lim, lim),
                  lowclip = :black, highclip = :magenta, nan_color = :grey80)
    for box in boxes
        lines!(ax, [box.lon0, box.lon1, box.lon1, box.lon0, box.lon0],
               [latm[1], latm[1], box.lat, box.lat, latm[1]]; color = :black, linewidth = 1)
    end
    Colorbar(fig2[k, 2], hm; label = "m of ice")
end
out2 = joinpath(OUTDIR, "$(RUN)_corner_freshwater_map.png"); save(out2, fig2); @info "wrote $out2"
