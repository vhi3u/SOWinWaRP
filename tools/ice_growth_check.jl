# ==============================================================================================
# ice_growth_check.jl -- why does the coast grow too much ice? The run's ice, snow and concentration against
# B-SOSE's, and where its frazil and air growth happen.
#
#     julia --project=. tools/ice_growth_check.jl cpl_rheo2
#     julia --project=. tools/ice_growth_check.jl cpl_noslip cpl_rheo2
#
# Not part of run_diagnostics: run it by hand, on the login node.
#
# WHY (2026-12-17). In cpl_noslip and cpl_rheo2, the 70-65S band grows about 200 km³ of ice a month in winter (air
# ~110-130, frazil ~65-90, tools/ice_growth_budget.jl). Its net gain is about +100 against B-SOSE's +60 falling to 0.
# Drift ships the surplus north across 65S, the wrong way. Three things could make a slab grow too fast, and this
# tool checks each:
#   1. too little SNOW: snow conducts ~6x worse than ice, so thin snow lets more heat out;
#   2. too little ICE: a thin slab conducts more heat, and conduction goes as 1/thickness;
#   3. too much OPEN WATER in the pack: leads lose ~10x more heat than ice does, and make frazil.
# INSULATING THICKNESS is h + (kᵢ/kₛ) hs per ice area. The slab's conductive heat loss goes as 1/that, so a run
# value below B-SOSE's means faster growth for the same air. B-SOSE uses 7 thickness categories, so its effective
# growth is not exactly 1/mean; read it as a guide.
#
# FIELDS (monthly means; cells wet in both bathymetries):
#   run:    daily snapshots in <RUN>_sea_ice.nc: h·ℵ, hs·ℵ, ℵ. hs is taken per ice area, like h.
#           daily means in <RUN>_sea_ice_fluxes.nc, as growth rates per cell area (m/day of ice), split as in
#           ice_growth_budget.jl:
#             frazil = -frazil_heat/(ρᵢL)
#             air    = ice_mass_tendency/ρᵢ + interface_heat/(ρᵢL) + frazil_heat/(ρᵢL)
#           Each day's frazil is filed by the concentration ℵ at the end of its window:
#             open (ℵ < EDGE), loose pack (EDGE..PACK), compact (≥ PACK).
#   B-SOSE: 5-day SIheff, SIarea, SIhsnow (BSOSE_DIR, the nearest B-SOSE cell). A month takes the records whose
#           centre (stamp - 2.5 days) falls in it. Without a 5-day SIhsnow it uses the monthly
#           SIhsnow_bsoseI156_2013to2024_monthly.nc (key: stamp - 14 days). SIheff and SIhsnow are per cell area,
#           as h·ℵ and hs·ℵ are.
#
# REGIONS: coast (wet cells within COAST_CELLS of the run's land, south of 60S) and the BANDS.
#   "ℵ in the pack" is the area-weighted mean over cells where the run or B-SOSE has a monthly ℵ ≥ EDGE.
#
# PRINTS one table per region and month:
#   h·ℵ, snow and ℵ in the pack, run and B-SOSE;
#   insulating thickness, run and B-SOSE;
#   frazil and air growth (km³/month) and frazil's share of the two;
#   frazil by class (% open / loose / compact).
# SCORE lines (row 2.4, info), per run: heff_ratio_{coast,70-65S}_JJA, snow_ratio_70-65S_JJA,
#   insul_ratio_70-65S_JJA, aice_pack_d_65-60S_{JJA,SON}, frazil_share_70-65S_JJA.
#
# WRITES:
#   OUTDIR/ice_growth_check/ice_growth_check_<runs>.png   monthly region means, runs in colour, B-SOSE black
#   OUTDIR/<RUN>/<RUN>_ice_growth_check_maps.png          per season the run covers:
#       Δ(h·ℵ), Δ(snow), Δℵ (run - B-SOSE), and the run's frazil and air growth (cm/day)
#
# ENV: DIR (run files, .), OUTDIR (plots), BSOSE_DIR (PACE data dir), BANDS (-70,-65,-60,-55), COAST_CELLS (2),
#      EDGE (0.15), PACK (0.85), MIN_DAYS (20), KI (2.0, NumericalEarth's ice conductivity), KS (0.31, its snow's),
#      H_LIM (0.5 m), SNOW_LIM (0.2 m), A_LIM (0.3), FZ_MAX (1.0 cm/day), AIR_LIM (2.0 cm/day)
# ==============================================================================================

using NCDatasets, CairoMakie, Dates, Printf, Statistics

ENV["HDF5_USE_FILE_LOCKING"] = "FALSE"   # safe on a run that is still writing

const RUNS = isempty(ARGS) ? split(get(ENV, "RUN", "")) : ARGS
isempty(RUNS) && error("give one or more run names: julia --project=. tools/ice_growth_check.jl <RUN> [RUN...]")
@isdefined(run_file) || include(joinpath(@__DIR__, "..", "src", "run_registry.jl"))   # run_file: output/<run>/
include(joinpath(@__DIR__, "score.jl"))                                             # score: scorecard lines

const DIR         = get(ENV, "DIR", ".")
const OUTDIR      = get(ENV, "OUTDIR", "plots")
const BSOSE_DIR   = get(ENV, "BSOSE_DIR", "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
const EDGES       = parse.(Float64, split(get(ENV, "BANDS", "-70,-65,-60,-55"), ','))
const COAST_CELLS = parse(Int, get(ENV, "COAST_CELLS", "2"))
const EDGE        = parse(Float64, get(ENV, "EDGE", "0.15"))
const PACK        = parse(Float64, get(ENV, "PACK", "0.85"))
const MIN_DAYS    = parse(Int, get(ENV, "MIN_DAYS", "20"))
const KI          = parse(Float64, get(ENV, "KI", "2.0"))
const KS          = parse(Float64, get(ENV, "KS", "0.31"))
const RK          = KI / KS
const H_LIM       = parse(Float64, get(ENV, "H_LIM", "0.5"))
const SNOW_LIM    = parse(Float64, get(ENV, "SNOW_LIM", "0.2"))
const A_LIM       = parse(Float64, get(ENV, "A_LIM", "0.3"))
const FZ_MAX      = parse(Float64, get(ENV, "FZ_MAX", "1.0"))
const AIR_LIM     = parse(Float64, get(ENV, "AIR_LIM", "2.0"))
const DAY         = 86400.0
const CLASS_NAMES = ("open", "loose", "compact")

g(A) = Float64.(coalesce.(A, NaN))
z(A) = replace(A, NaN => 0.0)
label(ym) = @sprintf("%04d-%02d", ym...)
ym_of(d) = (year(d), month(d))
tkey(t) = round(Int, t / 60)                              # a record's time, to the minute
const SEASONS = [("MAM", (3, 4, 5)), ("JJA", (6, 7, 8)), ("SON", (9, 10, 11)), ("DJF", (12, 1, 2))]
"ℵ class per cell: 1 open water, 2 loose pack, 3 compact pack"
classes(ℵ) = UInt8.(ifelse.(ℵ .< EDGE, 1, ifelse.(ℵ .< PACK, 2, 3)))

# ── the runs ─────────────────────────────────────────────────────────────────────────────────
"Monthly sums. Snapshots: V = h·ℵ, S = hs·ℵ, A = ℵ (n of them). Daily means: frazil and air growth, m/day per cell
area (nf of them), and frazil by ℵ class."
mutable struct Acc
    V::Matrix{Float64}; S::Matrix{Float64}; A::Matrix{Float64}; n::Int
    fz::Matrix{Float64}; air::Matrix{Float64}; nf::Int
    fzc::Vector{Matrix{Float64}}
end
Acc(Nx, Ny) = Acc(zeros(Nx, Ny), zeros(Nx, Ny), zeros(Nx, Ny), 0, zeros(Nx, Ny), zeros(Nx, Ny), 0,
                  [zeros(Nx, Ny) for _ in 1:3])

struct RunIce
    name::String; λ::Vector{Float64}; φ::Vector{Float64}; wet::BitMatrix; area::Matrix{Float64}
    snow::Bool; fluxes::Bool; acc::Dict{Tuple{Int,Int}, Acc}; months::Vector{Tuple{Int,Int}}
end

function read_run(name)
    path = run_file(name, "sea_ice"; dir = DIR)
    isfile(path) || error("$path not found; set DIR to the run directory")
    ds = NCDataset(path)
    λ = g(ds["λ_caa"][:]); φ = g(ds["φ_aca"][:]); Nx, Ny = length(λ), length(φ)
    wet = BitMatrix(g(ds["bottom_height"][:, :]) .< 0)
    area = g(ds["Δx_cca"][:, :]) .* g(ds["Δy_cca"][:, :])
    start = DateTime(string(ds.attrib["start_date"]))
    ts = g(ds["time"][:])
    snow = haskey(ds, "hs")
    snow || @warn "$name: no hs (snow) in $(basename(path)); its snow is left out"
    rd(var, n) = (X = ds[var]; v = z(g(ndims(X) == 4 ? X[:, :, 1, n] : X[:, :, n])); v[.!wet] .= 0; v)
    acc = Dict{Tuple{Int,Int}, Acc}()
    cls = Dict{Int, Matrix{UInt8}}()                      # ℵ class at each snapshot, for filing the frazil
    for (n, t) in enumerate(ts)
        ℵn = rd("ℵ", n)
        cls[tkey(t)] = classes(ℵn)
        t == 0 && continue                                # the initial condition
        a = get!(() -> Acc(Nx, Ny), acc, ym_of(start + Millisecond(round(Int, 1000t))))
        a.V .+= rd("h", n) .* ℵn; a.A .+= ℵn
        snow && (a.S .+= rd("hs", n) .* ℵn)
        a.n += 1
    end
    close(ds)

    fpath = run_file(name, "sea_ice_fluxes"; dir = DIR)
    fluxes = isfile(fpath)
    if !fluxes
        @warn "$name: $fpath not found; no frazil or air growth"
    else
        fs = NCDataset(fpath)
        ρᵢ = Float64(get(fs.attrib, "ice_density", 900.0)); L = Float64(get(fs.attrib, "latent_heat_of_fusion", 334e3))
        tf = g(fs["time"][:])
        rdf(var, n) = (X = fs[var]; v = z(g(ndims(X) == 4 ? X[:, :, 1, n] : X[:, :, n])); v[.!wet] .= 0; v)
        unfiled = 0
        for n in eachindex(tf)
            tf[n] > 0 || continue                         # a t = 0 record holds no average
            Δt = n > 1 ? tf[n] - tf[n-1] : DAY
            a = get!(() -> Acc(Nx, Ny), acc, ym_of(start + Millisecond(round(Int, 1000 * (tf[n] - Δt / 2)))))
            Qf = rdf("frazil_heat", n)
            fz  = -Qf ./ (ρᵢ * L) .* DAY
            air = (rdf("ice_mass_tendency", n) ./ ρᵢ .+ (rdf("interface_heat", n) .+ Qf) ./ (ρᵢ * L)) .* DAY
            a.fz .+= fz; a.air .+= air; a.nf += 1
            c = get(cls, tkey(tf[n]), get(cls, tkey(tf[n] - Δt), nothing))   # ℵ at the window's end, else its start
            c === nothing && (unfiled += 1; continue)
            for q in 1:3
                a.fzc[q] .+= ifelse.(c .== q, fz, 0.0)
            end
        end
        close(fs)
        unfiled > 0 && @warn "$name: $unfiled daily flux records had no ice snapshot at either end; their frazil is in the total, not in a class"
    end
    months = sort([k for (k, a) in acc if a.n >= MIN_DAYS])
    isempty(months) && error("$name: no month with $MIN_DAYS+ daily snapshots")
    @info @sprintf("%s: %dx%d, %d months %s..%s%s%s", name, Nx, Ny, length(months), label(first(months)),
                   label(last(months)), snow ? "" : ", no snow", fluxes ? "" : ", no fluxes")
    return RunIce(name, λ, φ, wet, area, snow, fluxes, acc, months)
end

runs = [read_run(r) for r in RUNS]
λ, φ = runs[1].λ, runs[1].φ
Nx, Ny = length(λ), length(φ)
all(r -> r.λ == λ && r.φ == φ, runs) || error("the runs are on different grids")
const AREA = runs[1].area

# ── B-SOSE: 5-day SIheff, SIarea, SIhsnow at the nearest B-SOSE cell ─────────────────────────
function bfile(token, tag)
    want = lowercase("$(token)_bsoseI156_$(tag).nc")
    hits = filter(f -> lowercase(f) == want, readdir(BSOSE_DIR))
    isempty(hits) ? "" : joinpath(BSOSE_DIR, first(hits))
end
opens(p) = !isempty(p) && (try NCDataset(_ -> true, p) catch; false end)
pick(d, names) = d[first(k for k in names if haskey(d, k))]

geom = joinpath(BSOSE_DIR, "surfTflx_bsoseI156_2013to2024_monthly.nc")
isfile(geom) || error("$geom not found (B-SOSE grid: XC, YC, Depth); set BSOSE_DIR")
xc, yc, depth = NCDataset(geom) do d
    x = g(d["XC"][:]); y = g(d["YC"][:])
    (ndims(x) == 1 ? x : x[:, 1]), (ndims(y) == 1 ? y : y[1, :]), g(d["Depth"][:, :])
end
ib = [argmin(abs.(xc .- x)) for x in λ]; jb = [argmin(abs.(yc .- y)) for y in φ]
maximum(abs.(xc[ib] .- λ)) < 0.1 && maximum(abs.(yc[jb] .- φ)) < 0.1 ||
    @warn @sprintf("nearest B-SOSE cell up to %.3f° lon, %.3f° lat away", maximum(abs.(xc[ib] .- λ)), maximum(abs.(yc[jb] .- φ)))
const I = minimum(ib):maximum(ib); const J = minimum(jb):maximum(jb)
const II = ib .- first(I) .+ 1; const JJ = jb .- first(J) .+ 1
const MASK = runs[1].wet .& (depth[ib, jb] .> 0)
foreach(r -> r.wet == runs[1].wet || @warn("$(r.name)'s land differs from $(runs[1].name)'s: the first run's mask is used"), runs)
bread(X, n) = z(g(X[I, J, n]))[II, JJ]

mutable struct BAcc
    V::Matrix{Float64}; S::Matrix{Float64}; A::Matrix{Float64}; n::Int; nS::Int
end
BAcc() = BAcc(zeros(Nx, Ny), zeros(Nx, Ny), zeros(Nx, Ny), 0, 0)

all_months = sort(unique(vcat([r.months for r in runs]...)))
bacc = Dict{Tuple{Int,Int}, BAcc}()
for y in sort(unique(first.(all_months)))
    tag = "$(y)_5day"
    fh, fa = bfile("SIheff", tag), bfile("SIarea", tag)
    opens(fh) && opens(fa) || (@warn "B-SOSE $y skipped: 5-day SIheff or SIarea missing or unreadable"; continue)
    DH, DA = NCDataset(fh), NCDataset(fa)
    H = pick(DH, ("SIheff", "SIHeff", "SIHEFF")); AA = pick(DA, ("SIarea", "SIArea", "SIAREA"))
    stamps = DateTime.(DH["time"][:])
    DateTime.(DA["time"][:]) == stamps || error("B-SOSE SIarea $y holds different records from SIheff")
    fsn = bfile("SIhsnow", tag)
    DS = opens(fsn) ? NCDataset(fsn) : nothing
    if DS !== nothing && DateTime.(DS["time"][:]) != stamps
        @warn "B-SOSE SIhsnow $y holds different records from SIheff; not used"; close(DS); DS = nothing
    end
    SN = DS === nothing ? nothing : pick(DS, ("SIhsnow", "SIHSNOW", "SIhSnow"))
    for (n, s) in enumerate(stamps)
        k = ym_of(s - Hour(60)); k in all_months || continue
        b = get!(BAcc, bacc, k)
        b.V .+= bread(H, n); b.A .+= bread(AA, n); b.n += 1
        SN === nothing || (b.S .+= bread(SN, n); b.nS += 1)
    end
    close(DH); close(DA); DS === nothing || close(DS)
end
isempty(bacc) && error("no B-SOSE 5-day ice records for the runs' months in $BSOSE_DIR")

# snow from the monthly file where the 5-day one was missing
nosnow = sort([k for (k, b) in bacc if b.nS == 0])
if !isempty(nosnow)
    fm = bfile("SIhsnow", "2013to2024_monthly")
    if opens(fm)
        NCDataset(fm) do d
            SN = pick(d, ("SIhsnow", "SIHSNOW", "SIhSnow"))
            for (n, s) in enumerate(DateTime.(d["time"][:]))
                k = ym_of(s - Day(14)); k in nosnow || continue
                b = bacc[k]; b.S .= bread(SN, n); b.nS = 1
            end
        end
        @info "B-SOSE snow from the monthly $(basename(fm)) for $(join(label.(nosnow), ", "))"
    else
        @warn "no B-SOSE SIhsnow (5-day or monthly) for $(join(label.(nosnow), ", ")): B-SOSE snow left out there"
    end
end

# ── monthly means ────────────────────────────────────────────────────────────────────────────
nanif(ok, X) = ok ? X : fill(NaN, Nx, Ny)
function run_means(r::RunIce, k)
    a = r.acc[k]; nf = max(a.nf, 1)
    (V = a.V ./ a.n, S = nanif(r.snow, a.S ./ a.n), A = a.A ./ a.n,
     fz = nanif(a.nf > 0, a.fz ./ nf), air = nanif(a.nf > 0, a.air ./ nf), fzc = [q ./ nf for q in a.fzc])
end
bsose_means(b::BAcc) = (V = b.V ./ b.n, S = nanif(b.nS > 0, b.S ./ max(b.nS, 1)), A = b.A ./ b.n)

R = [Dict(k => run_means(r, k) for k in r.months if haskey(bacc, k)) for r in runs]
B = Dict(k => bsose_means(b) for (k, b) in bacc)
for (r, Rr) in zip(runs, R)
    miss = setdiff(r.months, keys(Rr))
    isempty(miss) || @warn "$(r.name): no B-SOSE for $(join(label.(miss), ", ")); left out"
end

# ── regions ──────────────────────────────────────────────────────────────────────────────────
land = .!runs[1].wet
near_land = [MASK[i, j] && any(land[max(1, i - COAST_CELLS):min(Nx, i + COAST_CELLS), max(1, j - COAST_CELLS):min(Ny, j + COAST_CELLS)])
             for i in 1:Nx, j in 1:Ny]
LAT = repeat(φ', Nx)
nb = length(EDGES) - 1
band_name(b) = @sprintf("%.0f-%.0fS", -EDGES[b], -EDGES[b+1])
const REGIONS = vcat([("coast", near_land .& (LAT .< -60))],
                     [(band_name(b), MASK .& (EDGES[b] .<= LAT .< EDGES[b+1])) for b in 1:nb])

"Region statistics of run month F against B-SOSE month Bk (NaN where a quantity is missing)."
function stats(F, Bk, m, ndays)
    w = AREA .* m; W = sum(w)
    avg(X) = W > 0 ? sum(z(X) .* w) / W : NaN
    has(X) = !any(isnan, X[m])
    pack = m .& ((F.A .>= EDGE) .| (Bk.A .>= EDGE)); wp = AREA .* pack
    packmean(X) = sum(wp) > 0 ? sum(z(X) .* wp) / sum(wp) : NaN
    insul(V, S, A) = (iA = sum(A .* w); iA > 0 ? (sum(V .* w) + RK * sum(S .* w)) / iA : NaN)
    km3(X) = has(X) ? sum(X .* w) * ndays / 1e9 : NaN
    fz, air = km3(F.fz), km3(F.air)
    cl = [has(F.fz) && fz > 0 ? 100 * sum(q .* w) * ndays / 1e9 / fz : NaN for q in F.fzc]
    (V = avg(F.V), Vb = avg(Bk.V),
     S = has(F.S) ? avg(F.S) : NaN, Sb = has(Bk.S) ? avg(Bk.S) : NaN,
     A = packmean(F.A), Ab = packmean(Bk.A),
     H = has(F.S) ? insul(F.V, F.S, F.A) : NaN, Hb = has(Bk.S) ? insul(Bk.V, Bk.S, Bk.A) : NaN,
     fz = fz, air = air, share = fz + air > 0 && air >= 0 ? fz / (fz + air) : NaN, cl = cl)
end

ST = [Dict((k, name) => stats(Rr[k], B[k], m, daysinmonth(Date(k...))) for k in keys(Rr) for (name, m) in REGIONS)
      for Rr in R]

# ── tables ───────────────────────────────────────────────────────────────────────────────────
f2(x) = isfinite(x) ? @sprintf("%6.2f", x) : "    --"
f3(x) = isfinite(x) ? @sprintf("%6.3f", x) : "    --"
f0(x) = isfinite(x) ? @sprintf("%5.0f", x) : "   --"
println(@sprintf("\nInsulating thickness = h + %.2f hs per ice area (kᵢ %.2f, kₛ %.2f). Pack: monthly ℵ ≥ %.2f in run or B-SOSE. ", RK, KI, KS, EDGE),
        @sprintf("Frazil classes by ℵ at the time: open < %.2f ≤ loose < %.2f ≤ compact.", EDGE, PACK))
for (r, Rr, Sr) in zip(runs, R, ST)
    println("\n══ ", r.name, " ══")
    for (name, _) in REGIONS
        println("\n  $name        h·ℵ (m)        snow hs·ℵ (m)    ℵ in pack       insulating (m)   growth (km³/month)     frazil %")
        println("  month      run  B-SOSE     run  B-SOSE     run  B-SOSE     run  B-SOSE   frazil    air share   open loose compact")
        for k in sort(collect(keys(Rr)))
            s = Sr[(k, name)]
            println("  ", label(k), " ", f2(s.V), " ", f2(s.Vb), "  ", f3(s.S), " ", f3(s.Sb), "  ", f2(s.A), " ", f2(s.Ab),
                    "  ", f2(s.H), " ", f2(s.Hb), "  ", f0(s.fz), "  ", f0(s.air), "  ", f2(s.share), "  ",
                    join(f0.(s.cl), " "))
        end
    end
end

# ── SCORE lines ──────────────────────────────────────────────────────────────────────────────
"mean of f(stats) over the run's months of `season` in `region`"
function season_mean(Sr, Rr, region, season, f)
    ms = Dict(SEASONS)[season]
    xs = [f(Sr[(k, region)]) for k in keys(Rr) if k[2] in ms]
    xs = filter(isfinite, xs)
    isempty(xs) ? NaN : mean(xs)
end
const B1 = band_name(1)
const B2 = nb >= 2 ? band_name(2) : B1
for (r, Rr, Sr) in zip(runs, R, ST)
    score(r.name, "2.4", "heff_ratio_coast_JJA", season_mean(Sr, Rr, "coast", "JJA", s -> s.V / s.Vb))
    score(r.name, "2.4", "heff_ratio_$(B1)_JJA", season_mean(Sr, Rr, B1, "JJA", s -> s.V / s.Vb))
    score(r.name, "2.4", "snow_ratio_$(B1)_JJA", season_mean(Sr, Rr, B1, "JJA", s -> s.S / s.Sb))
    score(r.name, "2.4", "insul_ratio_$(B1)_JJA", season_mean(Sr, Rr, B1, "JJA", s -> s.H / s.Hb))
    score(r.name, "2.4", "aice_pack_d_$(B2)_JJA", season_mean(Sr, Rr, B2, "JJA", s -> s.A - s.Ab))
    score(r.name, "2.4", "aice_pack_d_$(B2)_SON", season_mean(Sr, Rr, B2, "SON", s -> s.A - s.Ab))
    score(r.name, "2.4", "frazil_share_$(B1)_JJA", season_mean(Sr, Rr, B1, "JJA", s -> s.share))
end

# ── figure: region means, all runs ───────────────────────────────────────────────────────────
const COLOURS = Makie.wong_colors()
mkpath(joinpath(OUTDIR, "ice_growth_check"))
tag = join(RUNS, "_")
qty = (("h·ℵ (m)", s -> s.V, s -> s.Vb), ("snow hs·ℵ (m)", s -> s.S, s -> s.Sb), ("ℵ in the pack", s -> s.A, s -> s.Ab),
       ("insulating thickness (m)", s -> s.H, s -> s.Hb), ("frazil share of growth", s -> s.share, nothing))
mdate(k) = datetime2unix(DateTime(k[1], k[2], 15))
allk = sort(unique(vcat([collect(keys(Rr)) for Rr in R]...)))
fig = Figure(size = (380length(REGIONS) + 100, 230length(qty) + 120))
Label(fig[0, 1:length(REGIONS)], "Sea ice growth check: runs (colour) and B-SOSE (black), monthly region means",
      fontsize = 18, font = :bold)
for (c, (name, _)) in enumerate(REGIONS), (row, (ql, fr, fb)) in enumerate(qty)
    ax = Axis(fig[row, c], title = row == 1 ? name : "", ylabel = c == 1 ? ql : "", xticklabelrotation = π / 4,
              xticklabelsvisible = row == length(qty))
    for (n, (r, Rr, Sr)) in enumerate(zip(runs, R, ST))
        ks = sort(collect(keys(Rr)))
        scatterlines!(ax, mdate.(ks), [fr(Sr[(k, name)]) for k in ks], color = COLOURS[mod1(n, 7)], markersize = 5,
                      label = r.name)
    end
    if fb !== nothing
        Sr, Rr = ST[1], R[1]; ks = sort(collect(keys(Rr)))
        scatterlines!(ax, mdate.(ks), [fb(Sr[(k, name)]) for k in ks], color = :black, linewidth = 2, markersize = 5,
                      label = "B-SOSE")
    end
    tk = allk[1:max(1, cld(length(allk), 6)):end]
    ax.xticks = (mdate.(tk), label.(tk))
    row == 1 && c == 1 && axislegend(ax, position = :lt, framevisible = false, labelsize = 10)
end
Label(fig[length(qty) + 1, 1:length(REGIONS)],
      @sprintf("Insulating thickness: h + %.1f hs per ice area (conduction goes as 1/it). Pack: monthly ℵ ≥ %.2f in run or B-SOSE. B-SOSE at the first run's months. Frazil share: frazil / (frazil + air growth), winter months.", RK, EDGE),
      fontsize = 12)
p = joinpath(OUTDIR, "ice_growth_check", "ice_growth_check_$(tag).png"); save(p, fig); @info "wrote $p"

# ── figure: seasonal maps, per run ───────────────────────────────────────────────────────────
mapavg(Fs, f) = sum(f(F) for F in Fs) ./ length(Fs)
masked(X) = ifelse.(MASK, X, NaN)
for (r, Rr) in zip(runs, R)
    seas = [(s, [k for k in keys(Rr) if k[2] in ms]) for (s, ms) in SEASONS]
    filter!(x -> !isempty(x[2]), seas)
    isempty(seas) && continue
    cols = (("Δ h·ℵ (m)", :balance, (-H_LIM, H_LIM)), ("Δ snow hs·ℵ (m)", :balance, (-SNOW_LIM, SNOW_LIM)),
            ("Δ ℵ", :balance, (-A_LIM, A_LIM)), ("frazil (cm/day)", :thermal, (0, FZ_MAX)),
            ("air growth (cm/day)", :balance, (-AIR_LIM, AIR_LIM)))
    local fig = Figure(size = (420length(cols) + 100, 260length(seas) + 160))
    Label(fig[0, 1:length(cols)], "$(r.name) — ice, snow and concentration minus B-SOSE's; the run's frazil and air growth",
          fontsize = 18, font = :bold)
    hms = Vector{Any}(undef, length(cols))
    for (row, (s, ks)) in enumerate(seas)
        Fr = [Rr[k] for k in ks]; Fb = [B[k] for k in ks]
        fields = (masked(mapavg(Fr, F -> F.V) .- mapavg(Fb, F -> F.V)),
                  masked(mapavg(Fr, F -> F.S) .- mapavg(Fb, F -> F.S)),
                  masked(mapavg(Fr, F -> F.A) .- mapavg(Fb, F -> F.A)),
                  masked(100 .* mapavg(Fr, F -> F.fz)),
                  masked(100 .* mapavg(Fr, F -> F.air)))
        for (c, ((t, cm, cr), X)) in enumerate(zip(cols, fields))
            ax = Axis(fig[row, c], title = row == 1 ? t : "", ylabel = c == 1 ? s : "",
                      limits = (λ[1], λ[end], φ[1], -55), xticklabelsvisible = row == length(seas),
                      yticklabelsvisible = c == 1)
            hms[c] = heatmap!(ax, λ, φ, X, colormap = cm, colorrange = cr, nan_color = :gray80)
        end
    end
    for c in eachindex(cols)
        Colorbar(fig[length(seas) + 1, c], hms[c], vertical = false, flipaxis = false)
    end
    Label(fig[length(seas) + 2, 1:length(cols)],
          "Red in the Δ columns: the run has more. Growth rates are per cell area, season means; air growth < 0 is melt from above. Grey: land in either bathymetry.",
          fontsize = 12)
    dir = joinpath(OUTDIR, r.name); mkpath(dir)
    local p = joinpath(dir, "$(r.name)_ice_growth_check_maps.png"); save(p, fig); @info "wrote $p"
end
