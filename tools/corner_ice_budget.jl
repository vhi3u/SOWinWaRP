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
# BOXES (default): wet cells south of a latitude between two longitudes, around the run's largest cuts and
# B-SOSE's most persistent cap (128E):
#     96E 95.0-99.0E south of 64.70S | 101-104E 100.0-105.0E, 64.80S | 116E 113.0-119.0E, 66.00S
#     122E 120.5-124.0E, 66.30S | 128E bay 126.5-130.0E, 66.30S
# ENV BOXES="name:lon0:lon1:lat;..." replaces them. Also DIR, OUTDIR (plots/<RUN>/), BSOSE_DIR.
# PRINTS per box: month | run dV conv thermo | B-SOSE dV conv thermo, and the totals.
# WRITES <RUN>_corner_ice_budget.png: per box, cumulative conv and thermo, run and B-SOSE.
# ==============================================================================================

@isdefined(run_file) || include(joinpath(@__DIR__, "..", "src", "run_registry.jl"))   # run_file: output/<run>/
using NCDatasets, CairoMakie, Dates, Printf, Statistics

ENV["HDF5_USE_FILE_LOCKING"] = "FALSE"

RUN = isempty(ARGS) ? get(ENV, "RUN", "") : ARGS[1]
isempty(RUN) && error("give the run name: julia --project=. tools/corner_ice_budget.jl <RUN>")
DIR       = get(ENV, "DIR", ".")
OUTDIR    = get(ENV, "OUTDIR", joinpath("plots", RUN))
BSOSE_DIR = get(ENV, "BSOSE_DIR", "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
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

bfile(token, y) = (want = lowercase("$(token)_bsoseI156_$(y)_5day.nc");
                   hits = filter(f -> lowercase(f) == want, readdir(BSOSE_DIR));
                   isempty(hits) ? error("no $want in $BSOSE_DIR") : joinpath(BSOSE_DIR, first(hits)))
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

# ── B-SOSE: per 5-day record ─────────────────────────────────────────────────────────────────
bc = DateTime[]; bV = Vector{Vector{Float64}}(); bQ = Vector{Vector{Float64}}()
for y in years
    dh, du, dv = NCDataset(bfile("SIheff", y)), NCDataset(bfile("SIuheff", y)), NCDataset(bfile("SIvheff", y))
    H = pick(dh, ("SIheff", "SIHeff", "SIHEFF")); U = pick(du, ("SIuheff", "SIUHEFF")); V = pick(dv, ("SIvheff", "SIVHEFF"))
    st = DateTime.(dh["time"][:])
    (st == DateTime.(du["time"][:]) == DateTime.(dv["time"][:])) || error("B-SOSE $y: SIheff, SIuheff, SIvheff records differ")
    for n in eachindex(st)
        Hn = z(g(H[I1:I2, J1:J2, n])); Un = z(g(U[I1:I2+1, J1:J2, n])); Vn = z(g(V[I1:I2, J1:J2+1, n]))
        push!(bc, st[n] - Hour(60)); push!(bV, [vol(Hn, c) for c in cells]); push!(bQ, [inflow(Un, Vn, c) for c in cells])
    end
    close(dh); close(du); close(dv)
end
# between consecutive record centres: dV, conv from the two records' mean transports, thermo the rest
bmid = DateTime[]; bdV = Vector{Vector{Float64}}(); bconv = Vector{Vector{Float64}}()
for n in 2:length(bc)
    Δs = Dates.value(bc[n] - bc[n-1]) / 1000
    push!(bmid, bc[n-1] + (bc[n] - bc[n-1]) ÷ 2)
    push!(bdV, (bV[n] .- bV[n-1]) ./ KM3); push!(bconv, (bQ[n] .+ bQ[n-1]) ./ 2 .* Δs ./ KM3)
end

# ── the run: per day ─────────────────────────────────────────────────────────────────────────
rd2(v, n) = (ndims(v) == 4 ? v[:, :, 1, n] : v[:, :, n])
hv, av, ev = di["h"], di["ℵ"], df["EmPmR"]
sub(A) = z(g(A))[(I1:I2) .- i0, (J1:J2) .- j0]
rmid = DateTime[]; rdV = Vector{Vector{Float64}}(); rth = Vector{Vector{Float64}}()
snap = Dict(d => n for (n, d) in enumerate(idays))
for (m, te) in enumerate(fdays)
    a = get(snap, te - Day(1), 0); b = get(snap, te, 0)
    (a == 0 || b == 0) && continue
    Ha = sub(rd2(hv, a)) .* sub(rd2(av, a)); Hb = sub(rd2(hv, b)) .* sub(rd2(av, b))
    E = sub(rd2(ev, m))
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
bar = "="^112
println("\n", bar, "\nCORNER ICE BUDGETS, $RUN against B-SOSE i156 -- km³ of ice per month, + = more ice in the box\n",
        "  dV = conv + thermo. conv: ice carried in (B-SOSE exact, from SIuheff/SIvheff; the run: dV - thermo).\n",
        "  thermo: growth - melt (the run's also minus the cap's cut; from EmPmR). B-SOSE: dV - conv.\n", bar)
for (b, box) in enumerate(boxes)
    println(@sprintf("\n  %s  (%.1f-%.1fE, south of %.2fS, %d cells)", box.name, box.lon0, box.lon1, -box.lat, length(cells[b])))
    println("  month    |     run dV    conv  thermo |  B-SOSE dV    conv  thermo")
    for ym in months
        @printf("  %4d-%02d  | %10.2f %7.2f %7.2f | %10.2f %7.2f %7.2f\n", ym...,
                msum(rmid, rdV, ym, b), msum(rmid, rconv, ym, b), msum(rmid, rth, ym, b),
                msum(bmid, bdV, ym, b), msum(bmid, bconv, ym, b), msum(bmid, bdV, ym, b) - msum(bmid, bconv, ym, b))
    end
    kk = findall(inrun, bmid)
    rs = (sum(x[b] for x in rdV), sum(x[b] for x in rconv), sum(x[b] for x in rth))
    bs = (sum(bdV[k][b] for k in kk), sum(bconv[k][b] for k in kk), sum(bdV[k][b] - bconv[k][b] for k in kk))
    @printf("  total    | %10.2f %7.2f %7.2f | %10.2f %7.2f %7.2f\n", rs..., bs...)
    @printf("  -> ice carried in: run %.1f km³, B-SOSE %.1f km³ (%.1fx); removed in place (thermo < 0): run %.1f, B-SOSE %.1f km³\n",
            rs[2], bs[2], bs[2] == 0 ? NaN : rs[2] / bs[2], -rs[3], -bs[3])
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
    hlines!(ax, [0]; color = :grey60)
    b == 1 && axislegend(ax; position = :lb)
end
out = joinpath(OUTDIR, "$(RUN)_corner_ice_budget.png"); save(out, fig); @info "wrote $out"
