# ==============================================================================
# eddy_noise.jl -- how much of a run's misfit to B-SOSE is eddy noise? The spread between runs is the yardstick.
#
#     julia --project=. tools/eddy_noise.jl cpl_noslip cpl_umix            # two or more runs, same grid
#     julia --project=. tools/eddy_noise.jl cpl_noslip cpl_umix cpl_rheo2
#
# WHY. North of ~55S the run - B-SOSE maps are dominated by eddy-sized blobs that move from year to year
# (memory: surface-bias-three-bands). B-SOSE's eddies are held to altimetry by the state estimate; ours run free in
# the interior, so no run can match them cell by cell. A misfit that big is not a bias. Runs that differ only in sea
# ice or near-surface mixing differ at 45-55S almost only by their eddies, so their difference measures the noise.
#
# THE ARITHMETIC. Write a run as M = c + n (c: what it would be with no eddies, n: its eddies) and B-SOSE as
# B = t + n_B. With the run's eddies and B-SOSE's independent and of the same size σ:
#     rms(M_r - B)²   = (c - t)² + 2σ²        the misfit
#     rms(M_r - M_s)² =             2σ²        the FLOOR: what the misfit would be with no bias at all
# so misfit / floor ≈ 1 means eddy noise, and sqrt(misfit² - floor²) is the part that is not. The same holds for the
# TIME-MEAN maps (the noise shrinks with the number of months, but equally on both sides). That is the test that
# matters: |time mean (M_r - B)| against |time mean (M_r - M_s)|, by band.
#
# CAVEATS (printed too).
#   1. The runs start from the same state and share the boundaries, so their eddies take a few months to
#      decorrelate: the floor RISES and then flattens. The first SKIP months are left out of the summaries; look at
#      the monthly table to see whether that is enough.
#   2. Where the runs really differ (sea ice, the mixed layer: 70-55S), the floor holds that difference too and is
#      too high; there the ratio is a lower bound. The test is meant for 55-45S.
#   3. It assumes B-SOSE's eddies are as strong as ours (compare_eke: run/B-SOSE EKE 1.2-1.3 at 45-50S, ~1.6-1.9 at
#      55-60S). Stronger run eddies make the floor too high, weaker ones too low.
#
# LEVELS. The top cell (_surface.nc), and the 105 m and 200 m cells (_z105.nc, _z200.nc, daily snapshots) when
# every run has them; their level index is the file's level_index attribute. B-SOSE is regridded onto the run's own
# grid (levels and floor off its _eke.nc), as in compare_bsose; cells count where every run and B-SOSE are wet.
#
# PRINTS per level and variable: the monthly misfit and floor by band; over the months after SKIP, the rms misfit,
# floor, ratio and excess; the same for the time-mean maps, per run. SCORE lines (row 1.6), per run:
#     noise_ratio_<T|S>_<level>_55-45S    |time-mean misfit| / |time-mean floor| over 55-45S; ≈ 1 is noise
# WRITES OUTDIR/eddy_noise_<RUN1>_<RUNn>_<T|S>.png: per level, the time-mean misfit of the last run, the time-mean
# difference between the last and first run (the noise map), and the 55-45S monthly misfit and floor.
#
# ENV
#     DIR        where the runs' files are                  (default .)
#     OUTDIR     figures                                    (default plots)
#     MIN_DAYS   fewest days of output for a month          (default 20)
#     SKIP       months left out at the start, decorrelation (default 3)
#     CHUNK      B-SOSE months regridded at once            (default 6)
#     T_LIM, S_LIM  colour limits of the maps               (default 1 °C, 0.1 g/kg)
# ==============================================================================

@isdefined(run_file) || include(joinpath(@__DIR__, "..", "src", "run_registry.jl"))   # run_file: output/<run>/
using Oceananigans, Oceananigans.Units, Oceananigans.Grids
using NumericalEarth
using NCDatasets, CairoMakie, Printf, Statistics, Dates

include(joinpath(@__DIR__, "..", "src", "setup_bsose.jl"))
include(joinpath(@__DIR__, "bsose_masks.jl"))   # bsose_depth
include(joinpath(@__DIR__, "model_grid.jl"))    # file_levels, file_kbot
include(joinpath(@__DIR__, "score.jl"))         # score: scorecard lines

length(ARGS) >= 2 || error("usage: julia --project=. tools/eddy_noise.jl RUN1 RUN2 [RUN3 ...]")
const RUNS     = collect(ARGS)
const NR       = length(RUNS)
const PAIRS    = [(r, s) for r in 1:NR for s in (r + 1):NR]
const DIR      = get(ENV, "DIR", ".")
const OUTDIR   = get(ENV, "OUTDIR", "plots")
const MIN_DAYS = parse(Int, get(ENV, "MIN_DAYS", "20"))
const SKIP     = parse(Int, get(ENV, "SKIP", "3"))
const CHUNK    = parse(Int, get(ENV, "CHUNK", "6"))
const LIMS     = Dict("T" => parse(Float64, get(ENV, "T_LIM", "1")), "S" => parse(Float64, get(ENV, "S_LIM", "0.1")))
const VARS     = ("T", "S")
mkpath(OUTDIR)

f64(A) = Float64.(coalesce.(A, NaN))

# ── the grid, off the first run's output; every run must share it ──────────────────────────────
for r in RUNS, kind in ("surface", "eke")
    isfile(run_file(r, kind; dir = DIR)) || error("no $(run_file(r, kind; dir = DIR))")
end
ds = Dataset(run_file(RUNS[1], "surface"; dir = DIR))
λc, φc = f64(ds["λ_caa"][:]), f64(ds["φ_aca"][:])
close(ds)
Nx, Ny = length(λc), length(φc)

levels = let g = Dataset(run_file(RUNS[1], "eke"; dir = DIR)); lv = file_levels(g); close(g); lv end
levels === nothing && error("$(run_file(RUNS[1], "eke"; dir = DIR)) carries no vertical levels")
zc, zf, _ = levels
Nz = length(zc)

"Deepest wet index per column of run `r`, from its _eke.nc (nothing for land)."
function run_kbot(r)
    g = Dataset(run_file(r, "eke"; dir = DIR))
    lx, ly = f64(g["λ_caa"][:]), f64(g["φ_aca"][:])
    (length(lx) == Nx && length(ly) == Ny && maximum(abs.(lx .- λc)) < 1e-6 && maximum(abs.(ly .- φc)) < 1e-6) ||
        error("$r is not on $(RUNS[1])'s grid")
    kb = file_kbot(g, zc, zf)
    close(g)
    kb === nothing && error("$(run_file(r, "eke"; dir = DIR)) carries no sea floor")
    size(kb[1]) == (Nx, Ny) || error("$(run_file(r, "eke"; dir = DIR)): sea floor is $(size(kb[1])), not ($Nx, $Ny)")
    return kb[1]
end
kbots = [run_kbot(r) for r in RUNS]

start_of(path) = let d = Dataset(path)
    s = haskey(d.attrib, "start_date") ? DateTime(string(d.attrib["start_date"])) :
        error("$path has no start_date attribute")
    close(d); s
end

# ── the levels compared ────────────────────────────────────────────────────────────────────────
LEVELS = [(name = "surface", kind = "surface", k = Nz)]
for (kind, depth) in (("z105", 105.0), ("z200", 200.0))
    if !all(r -> isfile(run_file(r, kind; dir = DIR)), RUNS)
        @warn "not every run has _$(kind).nc: $kind left out"
        continue
    end
    k = let d = Dataset(run_file(RUNS[1], kind; dir = DIR))
        kk = haskey(d.attrib, "level_index") ? Int(d.attrib["level_index"]) : error("_$(kind).nc has no level_index")
        close(d); kk
    end
    abs(-zc[k] - depth) < 1 || error("_$(kind).nc level_index $k is centred at $(-zc[k]) m, not $depth m")
    push!(LEVELS, (name = kind, kind = kind, k = k))
end

dataset = BSOSEMonthly(iteration = 156)
Δλ, Δφ = λc[2] - λc[1], φc[2] - φc[1]
grid = LatitudeLongitudeGrid(CPU(); size = (Nx, Ny, Nz),
                             longitude = (λc[1] - Δλ / 2, λc[end] + Δλ / 2),
                             latitude = (φc[1] - Δφ / 2, φc[end] + Δφ / 2),
                             z = zf, halo = (7, 7, 7))
region = bsose_region(grid)
parent_depth = bsose_depth(dataset, λc, φc)

"Wet at level k in every run and in B-SOSE (cell centre above B-SOSE's floor)."
wet_at(k) = BitMatrix([all(kb -> kb[i, j] !== nothing && k >= kb[i, j], kbots) && -zc[k] <= parent_depth[i, j]
                       for i in 1:Nx, j in 1:Ny])
WET = Dict(l.name => wet_at(l.k) for l in LEVELS)

# ── calendar months common to every run, level and B-SOSE ─────────────────────────────────────
record_of = Dict((year(bsose_window_center(d)), month(bsose_window_center(d))) => d
                 for d in all_dates(dataset, :temperature))
function by_month(path)
    d = Dataset(path); times = f64(d["time"][:]); close(d)
    t0 = start_of(path)
    g = Dict{Tuple{Int,Int},Vector{Int}}()
    for (n, t) in enumerate(times)
        t == 0 && continue                                       # the initial condition
        dt = t0 + Millisecond(round(Int, 1000t))
        push!(get!(g, (year(dt), month(dt)), Int[]), n)
    end
    return g
end
GROUPS = Dict((r, l.name) => by_month(run_file(RUNS[r], l.kind; dir = DIR)) for r in 1:NR, l in LEVELS)
MONTHS = sort([k for k in keys(record_of)
               if all(haskey(g, k) && length(g[k]) >= MIN_DAYS for g in values(GROUPS))])
isempty(MONTHS) && error("no month has $MIN_DAYS+ days of output in every run and a B-SOSE record")
label(k) = @sprintf("%d-%02d", k...)
length(MONTHS) > SKIP || error("only $(length(MONTHS)) common months, SKIP is $SKIP")
const USED = MONTHS[(SKIP + 1):end]
@info "$(join(RUNS, ", ")): $(length(MONTHS)) common months, $(label(first(MONTHS)))..$(label(last(MONTHS))); " *
      "summaries over $(label(first(USED)))..$(label(last(USED))); levels $(join([l.name for l in LEVELS], ", "))"

# ── monthly means: every run, and B-SOSE ──────────────────────────────────────────────────────
"Mean over records `idx` of a (Nx, Ny) level field; the file's (x, y, 1, t) or (x, y, t) layout."
function level_mean(d, var, idx)
    v = d[var]
    return sum(f64(ndims(v) == 4 ? v[:, :, 1, n] : v[:, :, n]) for n in idx) ./ length(idx)
end

M = Dict{Tuple{String,String,Int,Tuple{Int,Int}},Matrix{Float64}}()   # (level, var, run, month)
for r in 1:NR, l in LEVELS
    d = Dataset(run_file(RUNS[r], l.kind; dir = DIR))
    for k in MONTHS, v in VARS
        M[(l.name, v, r, k)] = ifelse.(WET[l.name], level_mean(d, v, GROUPS[(r, l.name)][k]), NaN)
    end
    close(d)
    @info "  read $(RUNS[r]) $(l.name)"
end

B = Dict{Tuple{String,String,Tuple{Int,Int}},Matrix{Float64}}()       # (level, var, month)
for chunk in Iterators.partition(MONTHS, CHUNK)
    c = collect(chunk)
    load(var) = FieldTimeSeries(Metadata(var; dataset, dates = [record_of[k] for k in c], region), grid;
                                time_indices_in_memory = length(c))
    Tb, Sb = load(:temperature), load(:salinity)
    for (i, k) in enumerate(c)
        Tp, Sp = Array(interior(Tb[i])), Array(interior(Sb[i]))
        for l in LEVELS
            B[(l.name, "T", k)] = ifelse.(WET[l.name], Tp[:, :, l.k], NaN)
            B[(l.name, "S", k)] = ifelse.(WET[l.name], Sp[:, :, l.k], NaN)
        end
    end
    Tb = Sb = nothing
    GC.gc()
    @info "  regridded B-SOSE for $(label(first(c)))..$(label(last(c)))"
end

# ── statistics ────────────────────────────────────────────────────────────────────────────────
const BANDS = [(-70.0, -65.0), (-65.0, -60.0), (-60.0, -55.0), (-55.0, -50.0), (-50.0, -45.0)]
const NORTH = (-55.0, -45.0)
bandname(b) = "$(Int(-b[1]))-$(Int(-b[2]))S"

"cos(lat)-weighted mean of f.(A) over finite cells with latitude in [lo, hi)."
function wmean(A, lo, hi; f = identity)
    num = den = 0.0
    for i in axes(A, 1), j in axes(A, 2)
        (lo <= φc[j] < hi && isfinite(A[i, j])) || continue
        w = cosd(φc[j]); num += w * f(A[i, j]); den += w
    end
    return den == 0 ? NaN : num / den
end
bandms(A, b) = wmean(A, b...; f = abs2)                                   # band mean square

misfit(l, v, r, k) = M[(l, v, r, k)] .- B[(l, v, k)]
spread(l, v, p, k) = M[(l, v, p[1], k)] .- M[(l, v, p[2], k)]
"Band mean-square misfit (averaged over runs) and floor (averaged over pairs) in month k."
err2(l, v, b, k) = mean(bandms(misfit(l, v, r, k), b) for r in 1:NR)
flo2(l, v, b, k) = mean(bandms(spread(l, v, p, k), b) for p in PAIRS)
tmean(f, ks) = sum(f(k) for k in ks) ./ length(ks)
cell(x, fmt) = isfinite(x) ? Printf.format(Printf.Format(fmt), x) : lpad("--", length(Printf.format(Printf.Format(fmt), 0.0)))

println()
println("="^100)
println("EDDY NOISE: misfit to B-SOSE against the spread between runs  ($(join(RUNS, ", ")))")
println("  misfit = rms(run - B-SOSE), averaged over runs; floor = rms(run - run), averaged over pairs. With no bias and")
println("  eddies as strong as B-SOSE's, misfit ≈ floor. ratio = misfit / floor; excess = sqrt(misfit² - floor²).")
println("  Caveats: the floor needs a few months to rise (eddies decorrelate), so the first $SKIP months are left out of the")
println("  summaries; south of 55S the runs really differ (ice, mixed layer), the floor is too high there and the ratio a")
println("  lower bound; it assumes B-SOSE's eddies are as strong as the runs' (see compare_eke).")
println("="^100)

TM = Dict{Tuple{String,String},Any}()
for l in LEVELS, v in VARS
    fmt = v == "T" ? "%5.2f" : "%6.3f"
    unit = v == "T" ? "°C" : "g/kg"
    @printf("\n  %s at %s (%s), monthly: misfit floor per band\n  %-8s |", v, l.name, unit, "month")
    for b in BANDS; print(" ", lpad(bandname(b), v == "T" ? 11 : 13)); end
    println()
    for k in MONTHS
        @printf("  %-8s |", label(k) * (k in USED ? "" : "*"))
        for b in BANDS
            print(" ", cell(sqrt(err2(l.name, v, b, k)), fmt), " ", cell(sqrt(flo2(l.name, v, b, k)), fmt))
        end
        println()
    end
    println("  (* left out of the summaries)")

    # time-mean maps over USED: per run, and per pair
    me = [tmean(k -> misfit(l.name, v, r, k), USED) for r in 1:NR]
    md = [tmean(k -> spread(l.name, v, p, k), USED) for p in PAIRS]
    TM[(l.name, v)] = (; me, md)

    @printf("\n  %s at %s, summary over %d months (%s..%s)\n", v, l.name, length(USED), label(first(USED)), label(last(USED)))
    @printf("  %-8s | %8s %8s %6s %8s | %9s %9s %6s\n", "band", "misfit", "floor", "ratio", "excess",
            "|mean| mf", "|mean| fl", "ratio")
    for b in vcat(BANDS, [NORTH])
        E = sqrt(mean(err2(l.name, v, b, k) for k in USED)); F = sqrt(mean(flo2(l.name, v, b, k) for k in USED))
        tE = sqrt(mean(bandms(x, b) for x in me)); tF = sqrt(mean(bandms(x, b) for x in md))
        @printf("  %-8s | %s %s %6.2f %s | %s %s %6.2f\n", bandname(b) * (b == NORTH ? "*" : ""),
                cell(E, "%8.4f"), cell(F, "%8.4f"), E / F, cell(sqrt(max(E^2 - F^2, 0.0)), "%8.4f"),
                cell(tE, "%9.4f"), cell(tF, "%9.4f"), tE / tF)
    end
    println("  (* the northern strip, 55-45S, together.) |mean| mf: band rms of the time-mean misfit map; |mean| fl: of the")
    println("  time-mean run-run difference. Their ratio near 1: the time-mean misfit is no bigger than eddy noise.")
    print("  per run, |mean| misfit 55-45S:")
    tF = sqrt(mean(bandms(x, NORTH) for x in md))
    for r in 1:NR
        tE = sqrt(bandms(me[r], NORTH))
        @printf("  %s %s (%.2f)", RUNS[r], cell(tE, "%.4f"), tE / tF)
        score(RUNS[r], "1.6", "noise_ratio_$(v)_$(l.name)_55-45S", tE / tF)
    end
    println()
end

# ── figures: per variable, a row per level ────────────────────────────────────────────────────
last_r = NR
for v in VARS
    fig = Figure(size = (1500, 380 * length(LEVELS)))
    Label(fig[0, 1:4], "$v: time-mean $(RUNS[end]) − B-SOSE, time-mean $(RUNS[end]) − $(RUNS[1]) (eddy noise), " *
          "and the 55-45S misfit and floor by month ($(label(first(USED)))..$(label(last(USED))))", fontsize = 15)
    lim = LIMS[v]
    for (row, l) in enumerate(LEVELS)
        tm = TM[(l.name, v)]
        a1 = Axis(fig[row, 1], title = "$(l.name): $(RUNS[end]) − B-SOSE", ylabel = "latitude")
        h = heatmap!(a1, λc, φc, tm.me[last_r], colormap = :balance, colorrange = (-lim, lim), nan_color = :gray80)
        a2 = Axis(fig[row, 2], title = "$(l.name): $(RUNS[end]) − $(RUNS[1])")
        heatmap!(a2, λc, φc, tm.md[findfirst(==((1, NR)), PAIRS)], colormap = :balance, colorrange = (-lim, lim),
                 nan_color = :gray80)
        Colorbar(fig[row, 3], h, label = v == "T" ? "°C" : "g/kg")
        for a in (a1, a2); hlines!(a, [-55.0, -45.0], color = :black, linestyle = :dash, linewidth = 0.8); end
        a3 = Axis(fig[row, 4], title = "$(l.name), 55-45S: misfit (solid) and floor (dashed)",
                  xticks = (1:length(MONTHS), [label(k)[3:end] for k in MONTHS]), xticklabelrotation = π / 3)
        for (b, col) in (((-55.0, -50.0), :steelblue), ((-50.0, -45.0), :darkorange), (NORTH, :black))
            lines!(a3, 1:length(MONTHS), [sqrt(err2(l.name, v, b, k)) for k in MONTHS], color = col, label = bandname(b))
            lines!(a3, 1:length(MONTHS), [sqrt(flo2(l.name, v, b, k)) for k in MONTHS], color = col, linestyle = :dash)
        end
        vlines!(a3, [SKIP + 0.5], color = :gray50, linestyle = :dot)
        row == 1 && axislegend(a3, position = :rb, labelsize = 10)
    end
    out = joinpath(OUTDIR, "eddy_noise_$(RUNS[1])_$(RUNS[end])_$(v).png")
    save(out, fig)
    @info "wrote $out"
end
