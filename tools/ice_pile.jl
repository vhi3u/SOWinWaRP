# ==============================================================================================
# ice_pile.jl -- where does a run's ice pile up, and does B-SOSE pile there too?
#
#     julia --project=. tools/ice_pile.jl bsose_mitice
#
# WHY. bsose_mitice's progress line (the maximum of the MITgcm port's HEFF) climbed from 3-5 m in April to 21 m on
# day 202; ClimaSeaIce runs piled ice in coastal corners (97E, 103E, 113-117E). One maximum says nothing about where.
#
# HOW. HEFF = h·ℵ (the file's h is per ice area) from <RUN>_sea_ice.nc daily snapshots, against B-SOSE's 5-day
# SIheff in the same cell. Runs on B-SOSE's grid (bsose_num, bsose_mitice) match B-SOSE cell for cell; the B-SOSE
# columns and rows are found from the coordinates and checked, so another grid stops with an error. A cell is coastal
# when one of its 8 neighbours is land (B-SOSE's SIheff is NaN there). B-SOSE's record for a day is the one whose
# 5-day window (stamp - 5 days, stamp] holds it.
#
# PRINTS
#   every 10 days: the run's max HEFF, its cell (lon, lat, coastal?), ℵ, ice speed there, B-SOSE's HEFF in that cell;
#                  cells above THICK m in the run and in B-SOSE; B-SOSE's own max HEFF in the box
#   the TOP cells by the run's time-max HEFF (one per 3x3 neighbourhood), each with B-SOSE's time-max in that cell
#   with a HEFF cap (bsose_mitice): the cap's cut from <RUN>_mitice_fluxes.nc's EmPmR, total, by month, the largest
#                  days, the TOP cells, and how much of it falls in B-SOSE's cells at its 3 m cap
# WRITES (OUTDIR, default plots/<RUN>/): <RUN>_ice_pile.png, time-max HEFF maps, run and B-SOSE;
#                  <RUN>_cap_cut.png, the run's total cut over B-SOSE's fraction of records at its cap
# ENV: DIR, OUTDIR, BSOSE_DIR, THICK (5, m), TOP (15), EMPMR_CUT (2e-3 kg/m²/s)
# ==============================================================================================

@isdefined(run_file) || include(joinpath(@__DIR__, "..", "src", "run_registry.jl"))   # run_file: output/<run>/
using NCDatasets, CairoMakie, Dates, Printf, Statistics

ENV["HDF5_USE_FILE_LOCKING"] = "FALSE"

RUN = isempty(ARGS) ? get(ENV, "RUN", "") : ARGS[1]
isempty(RUN) && error("give the run name: julia --project=. tools/ice_pile.jl <RUN>")
DIR       = get(ENV, "DIR", ".")
OUTDIR    = get(ENV, "OUTDIR", joinpath("plots", RUN))
BSOSE_DIR = get(ENV, "BSOSE_DIR", "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
THICK     = parse(Float64, get(ENV, "THICK", "5"))
TOP       = parse(Int, get(ENV, "TOP", "15"))

g(A) = Float64.(coalesce.(A, NaN))
z(A) = replace(A, NaN => 0.0)

# ── run ──────────────────────────────────────────────────────────────────────────────────────
path = run_file(RUN, "sea_ice"; dir = DIR)
isfile(path) || error("$path not found; set DIR to the run directory")
ds = NCDataset(path)
λ = g(ds["λ_caa"][:]); φ = g(ds["φ_aca"][:])
Nx, Ny = length(λ), length(φ)
start = DateTime(ds.attrib["start_date"])
ts = g(ds["time"][:]); Nt = length(ts)
days = [start + Millisecond(round(Int, 1000t)) for t in ts]
rd(name) = (v = ds[name]; z(g(ndims(v) == 4 ? v[:, :, 1, :] : v[:, :, :])))
H = rd("h") .* rd("ℵ"); A = rd("ℵ")
U, V = rd("u"), rd("v")
close(ds)
size(U, 1) == Nx + 1 && (U = (U[1:Nx, :, :] .+ U[2:Nx+1, :, :]) ./ 2)      # faces to centres, for a speed
size(V, 2) == Ny + 1 && (V = (V[:, 1:Ny, :] .+ V[:, 2:Ny+1, :]) ./ 2)
speed = sqrt.(U[1:Nx, 1:Ny, :] .^ 2 .+ V[1:Nx, 1:Ny, :] .^ 2)
@info @sprintf("%s: %d daily snapshots %s to %s, %d x %d cells, max HEFF %.2f m", RUN, Nt, Date(days[1]), Date(days[end]), Nx, Ny, maximum(H))

# ── B-SOSE, the same cells ───────────────────────────────────────────────────────────────────
function bfile(token, y)
    want = lowercase("$(token)_bsoseI156_$(y)_5day.nc")
    hits = filter(f -> lowercase(f) == want, readdir(BSOSE_DIR))
    isempty(hits) ? error("no $want in $BSOSE_DIR") : joinpath(BSOSE_DIR, first(hits))
end
years = year(days[1]):year(days[end])
xc, yc = NCDataset(d -> (g(d["XC"][:]), g(d["YC"][:])), bfile("SIheff", first(years)))
xc = ndims(xc) == 1 ? xc : xc[:, 1]; yc = ndims(yc) == 1 ? yc : yc[1, :]
Ir = [argmin(abs.(xc .- x)) for x in λ]; Jr = [argmin(abs.(yc .- y)) for y in φ]
dI, dJ = maximum(abs.(xc[Ir] .- λ)), maximum(abs.(yc[Jr] .- φ))
(dI < 1e-3 && dJ < 1e-3 && Ir == Ir[1]:Ir[end] && Jr == Jr[1]:Jr[end]) ||
    error(@sprintf("the run is not on B-SOSE's grid: centres differ by up to %.4f° in longitude, %.4f° in latitude", dI, dJ))
bstamp = DateTime[]; BH = Array{Float64}[]
for y in years
    NCDataset(bfile("SIheff", y)) do d
        v = d[first(k for k in ("SIheff", "SIHeff", "SIHEFF") if haskey(d, k))]
        for (n, t) in enumerate(DateTime.(d["time"][:]))
            push!(bstamp, t); push!(BH, g(v[Ir, Jr, n]))
        end
    end
end
# land from grid.nc's Depth (SIheff is 0 on land, not NaN), on the same columns and rows
land = NCDataset(joinpath(BSOSE_DIR, "grid.nc")) do d
    D = g(d["Depth"][:, :])
    size(D) == (length(xc), length(yc)) || error("grid.nc Depth $(size(D)) against SIheff's XC×YC ($(length(xc)), $(length(yc)))")
    maximum(abs.(g(d["YC"][1, Jr]) .- φ)) < 1e-3 || error("grid.nc's rows are not SIheff's")
    z(D[Ir, Jr]) .<= 0
end
@info @sprintf("B-SOSE: %d 5-day records, columns %d-%d, rows %d-%d; %d land cells in the box", length(bstamp), Ir[1], Ir[end], Jr[1], Jr[end], count(land))
brec(d) = (n = findfirst(t -> t - Day(5) < d <= t, bstamp); n === nothing ? 0 : n)
nb = brec.(days)
bH(n) = n == 0 ? fill(NaN, Nx, Ny) : z(BH[n])
coastal = [!land[i, j] && any(land[clamp(i + a, 1, Nx), clamp(j + b, 1, Ny)] for a in -1:1, b in -1:1) for i in 1:Nx, j in 1:Ny]
H[land, :] .= 0                                                            # the run's own land cells hold no ice anyway
cell(i, j) = @sprintf("%7.2fE %6.2fS %-7s", λ[i], -φ[j], coastal[i, j] ? "coast" : "open")

# ── every 10 days ────────────────────────────────────────────────────────────────────────────
bar = "="^140
println("\n", bar, "\nICE PILE, $RUN against B-SOSE (5-day SIheff, same cell): HEFF = h·ℵ in m, every 10 days\n", bar)
@printf("  %-10s | %-24s %7s %5s %7s %9s | %8s %8s | %9s\n", "date", "run's thickest cell", "HEFF", "ℵ", "|u| m/s",
        "B-SOSE", "n>$(THICK)m", "B-SOSE", "B-SOSE max")
for n in 1:10:Nt
    h = H[:, :, n]; k = argmax(h); i, j = Tuple(k)
    b = bH(nb[n])
    @printf("  %-10s | %s %7.2f %5.2f %7.3f %9.2f | %8d %8d | %9.2f\n", Date(days[n]), cell(i, j), h[k], A[i, j, n],
            speed[i, j, n], b[i, j], count(>(THICK), h), count(>(THICK), b), maximum(b))
end

# ── is B-SOSE's thickness capped? ────────────────────────────────────────────────────────────
# Every record's maximum in the box is 3.00 m: count the cells at it. A cap shows as many cells within a centimetre of
# one value and none above it; a natural maximum as a thin tail.
allb = reduce(vcat, (vec(z(BH[n])[.!land]) for n in eachindex(BH)))
top = maximum(allb)
@printf("\n  B-SOSE SIheff, all %d records in the box: max %.6f m; cells within 1 mm of it %d, within 1 cm %d, 2.9-%.2f m %d, 2.5-2.9 m %d, 2-2.5 m %d\n",
        length(BH), top, count(>(top - 1e-3), allb), count(>(top - 1e-2), allb), top, count(x -> 2.9 <= x, allb),
        count(x -> 2.5 <= x < 2.9, allb), count(x -> 2 <= x < 2.5, allb))
let p = filter(isfile, [joinpath(BSOSE_DIR, f) for f in readdir(BSOSE_DIR) if occursin(r"^siheff_bsosei156_.*monthly\.nc$"i, f)])
    for f in p
        NCDataset(f) do d
            v = d[first(k for k in ("SIheff", "SIHeff", "SIHEFF") if haskey(d, k))]
            m = maximum(n -> maximum(z(g(v[Ir, Jr, n]))[.!land]), 1:size(v, 3))
            @printf("  %s: max over all %d monthly records %.6f m\n", basename(f), size(v, 3), m)
        end
    end
end

# ── the thickest places over the run ─────────────────────────────────────────────────────────
Hmax = dropdims(maximum(H; dims = 3); dims = 3); tmax = [argmax(H[i, j, :]) for i in 1:Nx, j in 1:Ny]
used = unique(filter(!=(0), nb))
Bmax = maximum(cat((z(BH[n]) for n in used)...; dims = 3); dims = 3)[:, :, 1]
Bmax[land] .= NaN
println("\n  TOP $TOP cells by the run's time-max HEFF (one per 3x3 neighbourhood), against B-SOSE's time-max over the same records")
@printf("  %-24s %4s %4s | %8s %-10s %7s | %8s\n", "cell", "i", "j", "run max", "on", "mean", "B-SOSE")
taken = falses(Nx, Ny); shown = 0
for k in sortperm(vec(Hmax); rev = true)
    shown >= TOP && break
    i, j = Tuple(CartesianIndices(Hmax)[k])
    taken[i, j] && continue
    taken[max(1, i - 1):min(Nx, i + 1), max(1, j - 1):min(Ny, j + 1)] .= true
    @printf("  %s %4d %4d | %8.2f %-10s %7.2f | %8.2f\n", cell(i, j), i, j, Hmax[i, j], Date(days[tmax[i, j]]),
            mean(H[i, j, :]), Bmax[i, j])
    global shown += 1
end
thick = Hmax .> THICK
@printf("\n  cells ever above %.0f m: run %d (%d coastal), B-SOSE %d (%d coastal)\n", THICK, count(thick), count(thick .& coastal),
        count(z(Bmax) .> THICK), count((z(Bmax) .> THICK) .& coastal))
println()

# ── maps ─────────────────────────────────────────────────────────────────────────────────────
mkpath(OUTDIR)
Hm = copy(Hmax); Hm[land] .= NaN
cr = (0, max(5.0, quantile(filter(isfinite, vec(Hm)), 0.999)))
fig = Figure(size = (1400, 560), fontsize = 13)
Label(fig[0, 1:3], @sprintf("%s: time-max HEFF, %s to %s (m)", RUN, Date(days[1]), Date(days[end])); font = :bold, fontsize = 15)
for (c, (X, t)) in enumerate(((Hm, "run (daily)"), (Bmax, "B-SOSE (5-day)")))
    ax = Axis(fig[1, c]; title = t, xlabel = "longitude (°E)", ylabel = "latitude")
    global hm = heatmap!(ax, λ, φ, X; colormap = :thermal, colorrange = cr, nan_color = :grey80, highclip = :red)
end
Colorbar(fig[1, 3], hm; label = "m")
out = joinpath(OUTDIR, "$(RUN)_ice_pile.png"); save(out, fig); @info "wrote $out"

# ── the HEFF cap's cut (runs with heff_max, cap_heat = false: bsose_mitice since b39899e) ──────────────────────────
# The cut goes to the ocean as fresh water in MITgcm's EmPmR (kg/m²/s, + out of the ocean), in <RUN>_mitice_fluxes.nc
# as daily means; the run writes no cut field. A cut of ~3 m of ice a day is EmPmR ≈ -0.03; melt, precipitation and
# runoff stay above ~-1e-3. Cells below -EMPMR_CUT (default 2e-3, ~19 cm of ice a day) count as cut, the whole of
# -EmPmR as the cut (ice m = -EmPmR · 86400 / 910): an estimate, a slight overcount. Against B-SOSE's cells at its
# 3 m cap (SIheff >= 2.99 m) over the same 5-day records.
let fpath = run_file(RUN, "mitice_fluxes"; dir = DIR)
    if !isfile(fpath)
        @info "no $fpath: no cap cut to map"
    else
        EMPMR_CUT = parse(Float64, get(ENV, "EMPMR_CUT", "2e-3"))
        # one day at a time: the login node's 4 GiB cap (the whole year of EmPmR and its copies on top of the run's
        # ice fields was killed); the run's A, U, V are not needed past here
        global A = nothing; global U = nothing; global V = nothing; GC.gc()
        # cell areas on B-SOSE's grid: 1/6° columns, rows from the centres' spacing
        R = 6370e3; dλ = deg2rad(λ[2] - λ[1])
        dφ = [deg2rad(j == 1 ? φ[2] - φ[1] : j == Ny ? φ[Ny] - φ[Ny-1] : (φ[j+1] - φ[j-1]) / 2) for j in 1:Ny]
        area = [R^2 * dλ * cosd(φ[j]) * dφ[j] for i in 1:Nx, j in 1:Ny]
        fd = NCDataset(fpath)
        v = fd["EmPmR"]
        ft = g(fd["time"][:]); fstart = DateTime(fd.attrib["start_date"])
        fdays = [fstart + Millisecond(round(Int, 1000t)) for t in ft]; Nf = length(fdays)
        vol = zeros(Nf); ncut = zeros(Int, Nf); umean = fill(NaN, Nf); umax = fill(NaN, Nf)
        Ctot = zeros(Nx, Ny); ndays = zeros(Int, Nx, Ny)
        for n in 1:Nf
            E = z(g(ndims(v) == 4 ? v[:, :, 1, n] : v[:, :, n]))
            size(E) == (Nx, Ny) || error("EmPmR $(size(E)) is not on the sea-ice file's $Nx x $Ny cells")
            E[land] .= 0
            Cn = ifelse.(E .< -EMPMR_CUT, -E .* 86400 ./ 910, 0.0)        # m of ice cut in this daily window
            m = Cn .> 0
            vol[n] = sum(Cn .* area) / 1e9; ncut[n] = count(m)              # km³, cells
            Ctot .+= Cn; ndays .+= m
            if ncut[n] > 0                                                  # the sea-ice snapshot nearest the window's end
                sp = speed[:, :, argmin(abs.(days .- fdays[n]))][m]
                umean[n] = mean(sp); umax[n] = maximum(sp)
            end
        end
        close(fd)
        bcap = [mean(z(BH[n])[i, j] >= 2.99 for n in used) for i in 1:Nx, j in 1:Ny]
        near = [any(bcap[clamp(i + a, 1, Nx), clamp(j + b, 1, Ny)] > 0 for a in -1:1, b in -1:1) for i in 1:Nx, j in 1:Ny]
        Vcut = sum(vol)
        Vcut == 0 && (@info "no cell below EmPmR -$(EMPMR_CUT) kg/m²/s: no cap cut"; return)
        println("\n", bar, "\nTHE HEFF CAP'S CUT, $RUN: cells with daily EmPmR < -$(EMPMR_CUT) kg/m²/s, ice m = -EmPmR·86400/910\n", bar)
        @printf("  total %.1f km³ of ice (%.0f Gt of fresh water) over %d days, %s to %s; in %d cells (%d coastal), cut on %d days\n",
                Vcut, Vcut * 0.91, Nf, Date(fdays[1]), Date(fdays[end]), count(>(0), Ctot), count((Ctot .> 0) .& coastal), count(>(0), ncut))
        @printf("  of it: %.0f %% in cells B-SOSE holds at its cap, %.0f %% within one cell of them; B-SOSE cells ever at the cap: %d\n",
                100 * sum((Ctot .* area)[bcap .> 0]) / 1e9 / Vcut, 100 * sum((Ctot .* area)[near]) / 1e9 / Vcut, count(>(0), bcap))
        println("\n  month   | cut km³ | days cut | max cells in a day")
        for ym in unique(yearmonth.(fdays))
            k = findall(d -> yearmonth(d) == ym, fdays)
            @printf("  %4d-%02d | %7.1f | %8d | %18d\n", ym..., sum(vol[k]), count(>(0), ncut[k]), maximum(ncut[k]))
        end
        println("\n  the 10 largest days: cells cut, and the ice speed in them (the sea-ice snapshot nearest the window's end)")
        for n in first(sortperm(vol; rev = true), 10)
            ncut[n] == 0 && break
            @printf("  %-10s %6.2f km³ in %4d cells | |u| mean %.2f, max %.2f m/s\n", Date(fdays[n]), vol[n], ncut[n],
                    umean[n], umax[n])
        end
        println("\n  TOP $TOP cells by total cut (one per 3x3 neighbourhood)")
        @printf("  %-24s %4s %4s | %8s %6s | %12s\n", "cell", "i", "j", "cut (m)", "days", "B-SOSE at cap")
        taken = falses(Nx, Ny); shown = 0
        for k in sortperm(vec(Ctot); rev = true)
            shown >= TOP && break
            i, j = Tuple(CartesianIndices(Ctot)[k])
            Ctot[i, j] == 0 && break
            taken[i, j] && continue
            taken[max(1, i - 1):min(Nx, i + 1), max(1, j - 1):min(Ny, j + 1)] .= true
            @printf("  %s %4d %4d | %8.1f %6d | %11.0f%%\n", cell(i, j), i, j, Ctot[i, j], ndays[i, j], 100 * bcap[i, j])
            shown += 1
        end
        println()
        Cm = log10.(max.(Ctot, 1e-3)); Cm[land] .= NaN                      # no cut: 1e-3 m, below the range (white)
        Bm = copy(bcap); Bm[land] .= NaN; Bm[(bcap .== 0) .& .!land] .= -1
        fig = Figure(size = (1400, 1000), fontsize = 13)
        Label(fig[0, 1:2], @sprintf("%s: the HEFF cap's cut against B-SOSE's cells at its 3 m cap, %s to %s", RUN, Date(fdays[1]), Date(fdays[end]));
              font = :bold, fontsize = 15)
        ax1 = Axis(fig[1, 1]; title = @sprintf("run: total ice cut (m, log10), %.0f km³", Vcut), ylabel = "latitude")
        h1 = heatmap!(ax1, λ, φ, Cm; colormap = :inferno, colorrange = (-1, max(0.5, maximum(filter(isfinite, Cm)))),
                      lowclip = :white, nan_color = :grey70)
        Colorbar(fig[1, 2], h1; label = "log10 m of ice")
        ax2 = Axis(fig[2, 1]; title = "B-SOSE: fraction of the 5-day records at SIheff >= 2.99 m", xlabel = "longitude (°E)", ylabel = "latitude")
        h2 = heatmap!(ax2, λ, φ, Bm; colormap = :plasma, colorrange = (1 / length(used), 1), lowclip = :white, nan_color = :grey70)
        Colorbar(fig[2, 2], h2; label = "fraction")
        linkaxes!(ax1, ax2)
        out = joinpath(OUTDIR, "$(RUN)_cap_cut.png"); save(out, fig); @info "wrote $out"
    end
end
