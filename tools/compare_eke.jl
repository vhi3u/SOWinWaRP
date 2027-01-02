# ==============================================================================================
# compare_eke.jl -- surface eddy kinetic energy of one or more runs against B-SOSE, from sea surface height.
#
#     julia --project=. tools/compare_eke.jl RUN [RUN2 ...]
#
# WHY SSH. The runs write daily η; B-SOSE has 5-day SSH. Its velocities are monthly (5-day 3-D velocities are ~18 GB
# per variable and year and not on disk), and a monthly mean has already averaged most eddies away. So every source is
# treated the same way: 5-day means of η, anomalies from that source's own mean over the record, and the geostrophic
#     u' = -(g/f) ∂η'/∂y,   v' = (g/f) ∂η'/∂x,   EKE = ½ ⟨u'² + v'²⟩
# on the run's 1/6° cells (centred differences; a cell needs all four neighbours). Altimetry's EKE is built the same
# way, so these numbers are comparable in kind to AVISO/DUACS maps (not loaded here).
#
# WINDOWS. B-SOSE's 5-day records, [stamp - 5 days, stamp), that the first run covers; a run's window is the mean of
# its daily records inside it (at least 4). Each window's mean over the compared cells is removed first (a run's
# domain-mean η drifts; B-SOSE's mean moves with its own volume), so only the spatial pattern of η counts.
# INVERSE BAROMETER (IB=1, default, as front_position.jl): B-SOSE's ETAN carries -(p - p̄)/(ρ₀ g) and the runs' η does
# not (tools/ib_check.jl); + (p - p̄)/(ρ₀ g) from ERA5 msl over the same 5 days is added back to B-SOSE. IB=0 skips it.
# From cpl_turn17_ne6e6 on, a run forced with ERA5 pressure carries it as well: such a run (its file's "boundaries"
# attribute names the ERA5 sea-level pressure; RUN_IB=1 or 0 forces it) gets the same correction over the same 5 days.
# In a window with no ERA5 correction (across New Year) neither B-SOSE nor such a run is corrected.
# THE RUN'S η FILE. Runs before _iceobc wrote η Δz / H; as in front_position.jl, if record 1 has no gradient, η is
# rebuilt as file × H / Δz, Δz fitted against B-SOSE's initial monthly ETAN (correlation must exceed 0.95).
# SEA-ICE LOAD (ICE_LOAD=1, default): MITgcm's sea ice presses on the ocean, so B-SOSE's ETAN sits lower under ice by
# its mass, (ρᵢ HEFF + ρₛ HSNOW)/ρ₀ (sIceLoad/rhoConst; ECCO's dynamic SSH adds it back). The runs' η has no such term
# (NumericalEarth's barotropic potential is the atmosphere's pressure only). 5-day swings of coastal ice thickness then
# read as 0.1-1 m of η: in a first pass, 65-70S EKE of 1773 cm²/s² in B-SOSE against 9 in the runs. So B-SOSE gets
# + (910 SIheff + 330 SIhsnow)/1027 back (5-day files; snow left out if there is no SIhsnow file, with a warning), and
# the tool prints how B-SOSE's ETAN follows -load across the windows where there is ice (slope 1 = full loading).
# B-SOSE's rows are interpolated linearly in latitude onto the run's (its spacing is 0.06-0.12°, the run's 1/6°;
# nearest rows gave uneven separations and striped EKE).
# COMPARED CELLS: wet in B-SOSE and in every run, SIDE_DEG (1°) away from the west, east and north faces (the
# relaxation band and the boundary forcing).
#
# MONTHLY MOVIE (MOVIE=1, default): per calendar month, the mean EKE of that month's 5-day windows (a window's month
# is its centre's; anomalies still from the whole record's mean, as above; a cell needs 3 windows in the month), each
# run (left) against B-SOSE (right) on one log colour scale: OUTDIR/<RUN>_eke_monthly.gif, one per run, and
# <RUN>_eke_monthly_frames.png, every month on one sheet.
# WRITES OUTDIR/<RUN>_eke_maps.png (B-SOSE, each run, and log10 run/B-SOSE), OUTDIR/<RUN>_eke_profiles.png (zonal-mean
# EKE by latitude; band EKE window by window), OUTDIR/<RUN>_eke_by_longitude.png (BY LONGITUDE: per LON_BANDS band, EKE
# and run/B-SOSE against longitude over the whole record, in LON_BIN-degree bins; an inflow face that feeds in eddy-free
# water shows as a ratio climbing from the west edge and levelling off), OUTDIR/<RUN>_eke_fast_slow.png (FAST AND SLOW:
# per cell, a centred running mean of the 5-day η anomaly over SPLIT_DAYS (30: ±3 windows, 35 days) is the SLOW part,
# the rest the FAST part; each gets its own geostrophic EKE, by band, season and longitude (LON_BANDS, LON_BIN: a fast
# deficit even in longitude is basin-scale, one that recovers eastward is carried in through the west face). The slow part is the mesoscale; the
# fast part is mostly wind-driven, largely barotropic SSH variability (weeks), which open faces and relaxation can
# damp. The two EKEs need not add to the total (their cross term); the running mean is one-sided in the first and
# last 15 days, so those windows' split is rougher). STDOUT: band means (cm²/s²), run/B-SOSE, year 1 and year 2.
# ENV  DIR (.), OUTDIR (plots), BSOSE_DIR (required), ERA5_DIR ($BSOSE_DIR/era5), IB (1), SIDE_DEG (1.0),
#      RUN_IB (auto, 1, 0), LON_BANDS (-65,-55,-45), LON_BIN (2.0), SPLIT_DAYS (30), BANDS (-70,-65,-60,-55,-50,-45), SECTORS (90,105,120,135,150: the longitude split), SSH_TOKEN (SSH), MIN_DAYS (4), ICE_LOAD (1), ICE_TOKEN (SIheff), SNOW_TOKEN (SIhsnow).
# ==============================================================================================

@isdefined(run_file) || include(joinpath(@__DIR__, "..", "src", "run_registry.jl"))   # run_file: output/<run>/
using NCDatasets, CairoMakie, Dates, Printf, Statistics
include(joinpath(@__DIR__, "score.jl"))   # score: scorecard lines

include(joinpath(@__DIR__, "model_grid.jl"))     # file_levels, file_kbot

ENV["HDF5_USE_FILE_LOCKING"] = "FALSE"

include(joinpath(@__DIR__, "..", "src", "data_paths.jl"))   # so_data_path: ERA5, MEOP, SPIRA in project storage
const RUNS      = isempty(ARGS) ? split(get(ENV, "RUN", ""), ',') : ARGS
(isempty(RUNS) || isempty(first(RUNS))) && error("usage: julia --project=. tools/compare_eke.jl RUN [RUN2 ...]")
const BSOSE_DIR = get(ENV, "BSOSE_DIR", "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
isempty(BSOSE_DIR) && error("set BSOSE_DIR")
const ERA5_DIR  = get(ENV, "ERA5_DIR", so_data_path("era5"))
const DIR       = get(ENV, "DIR", ".")
const OUTDIR    = get(ENV, "OUTDIR", "plots")
const IB        = get(ENV, "IB", "1") != "0"
const RUN_IB    = get(ENV, "RUN_IB", "auto")
RUN_IB in ("auto", "1", "0") || error("RUN_IB must be auto, 1 or 0")
"""
Does the run's η carry the inverse barometer? Its writer names the ERA5 pressure forcing in the boundaries attribute;
runs whose writer has none (bsose_num, bsose_mwe, bsose_mitice, mitice_del) are judged by their setup script (the
file's "setup" attribute): forced with pressure if it passes `pressure = :mean_sea_level_pressure` to ERA5.
"""
function run_has_ib(ds)
    RUN_IB == "auto" || return RUN_IB == "1"
    occursin("ERA5 sea-level pressure", string(get(ds.attrib, "boundaries", ""))) && return true
    setup = string(get(ds.attrib, "setup", ""))
    path = joinpath(@__DIR__, "..", setup)
    (isempty(setup) || !isfile(path)) && return false
    return occursin("pressure = :mean_sea_level_pressure", read(path, String))
end
const SIDE_DEG  = parse(Float64, get(ENV, "SIDE_DEG", "1.0"))
const EDGES     = parse.(Float64, split(get(ENV, "BANDS", "-70,-65,-60,-55,-50,-45"), ','))
const TOKEN     = get(ENV, "SSH_TOKEN", "SSH")
const MIN_DAYS  = parse(Int, get(ENV, "MIN_DAYS", "4"))
const SECTORS   = parse.(Float64, split(get(ENV, "SECTORS", "90,105,120,135,150"), ','))
const ICE_LOAD  = get(ENV, "ICE_LOAD", "1") != "0"
const ICE_TOKEN = get(ENV, "ICE_TOKEN", "SIheff")
const SNOW_TOKEN = get(ENV, "SNOW_TOKEN", "SIhsnow")
const MOVIE     = get(ENV, "MOVIE", "1") != "0"
const LON_EDGES = parse.(Float64, split(get(ENV, "LON_BANDS", "-65,-55,-45"), ','))
const LON_BIN   = parse(Float64, get(ENV, "LON_BIN", "2.0"))
const SPLIT_DAYS = parse(Float64, get(ENV, "SPLIT_DAYS", "30"))
const FPS       = parse(Int, get(ENV, "FPS", "2"))
const ρᵢ, ρₛ, ρ₀ = 910.0, 330.0, 1027.0
const g, Ω, R   = 9.81, 7.2921e-5, 6.371e6
const ρ₀g       = 1027.0 * 9.81

f64(A) = Float64.(coalesce.(A, NaN))
nanmean(v) = (w = filter(isfinite, v); isempty(w) ? NaN : mean(w))

# ── the run's daily η, read one record at a time, rebuilt if the file holds η Δz / H ──────────────────
struct RunEta
    name::String
    ds::NCDataset
    days::Vector{DateTime}
    scale::Matrix{Float64}
    note::String
    ib::Bool          # η carries the inverse barometer (forced with ERA5 pressure): removed window by window
end

function bsose_monthly_etan(λ, φ, date)
    bs = NCDataset(joinpath(BSOSE_DIR, "SSH_bsoseI156_2013to2024_monthly.nc"))
    XC, YC = mod.(f64(bs["XC"][:]), 360), f64(bs["YC"][:])
    stamps = DateTime.(bs["time"][:])
    n = argmin(abs.(Dates.value.(stamps .- date)))
    ib = [argmin(abs.(XC .- mod(x, 360))) for x in λ]; jb = [argmin(abs.(YC .- y)) for y in φ]
    A = f64(bs["ETAN"][:, :, n])[ib, jb]
    A[f64(bs["Depth"][:, :])[ib, jb] .<= 0] .= NaN
    close(bs)
    return A
end

function open_run(name)
    path = run_file(name, "free_surface"; dir = DIR)
    isfile(path) || error("no $path")
    ds = NCDataset(path)
    start = DateTime(string(ds.attrib["start_date"]))
    days = [start + Millisecond(round(Int, 1000s)) for s in f64(ds["time"][:])]
    λ, φ = f64(ds["λ_caa"][:]), f64(ds["φ_aca"][:])
    η1 = read_eta(ds, 1)
    B0 = bsose_monthly_etan(λ, φ, start)
    jn, js = argmin(abs.(φ .+ 47)), argmin(abs.(φ .+ 55))
    drop(H) = nanmean(H[:, jn]) - nanmean(H[:, js])
    scale = ones(length(λ), length(φ)); note = "η used as written"
    if abs(drop(η1)) < 0.05 * abs(drop(B0))
        gfile = ""
        for k in ("eke", "surface"); f = run_file(name, k; dir = DIR); isfile(f) && (gfile = f; break); end
        isempty(gfile) && error("η in $path is flat (η Δz / H?) and no _eke.nc or _surface.nc to read H from")
        Hc = NCDataset(gfile) do gd
            zc, zf, _ = file_levels(gd)
            if haskey(gd, "bottom_height")
                b = f64(gd["bottom_height"][:, :]); [b[i, j] < 0 ? min(-b[i, j], zf[end] - zf[1]) : NaN for i in axes(b, 1), j in axes(b, 2)]
            else
                kb = file_kbot(gd, zc, zf)[1]; [kb[i, j] === nothing ? NaN : zf[end] - zf[kb[i, j]] for i in axes(kb, 1), j in axes(kb, 2)]
            end
        end
        G = η1 .* Hc
        ok = isfinite.(G) .& isfinite.(B0)
        x = G[ok] .- mean(G[ok]); y = B0[ok] .- mean(B0[ok])
        s = sum(x .* y) / sum(abs2, x); r = cor(x, y)
        r < 0.95 && error(@sprintf("η in %s is flat and file × H / Δz does not match B-SOSE's initial ETAN (r = %.3f)", path, r))
        scale = s .* Hc
        note = @sprintf("η REBUILT as file × H / Δz (fitted Δz %.2f m, r = %.4f)", 1 / s, r)
    end
    ib = IB && run_has_ib(ds)
    ib && (note *= "; its inverse barometer removed (forced with ERA5 pressure)")
    return RunEta(name, ds, days, scale, note, ib), λ, φ
end

read_eta(ds, n) = (A = ds["η"]; f64(ndims(A) == 4 ? A[:, :, 1, n] : A[:, :, n]))

"The run's mean η over [t0, t1), from its daily records (the t = 0 snapshot left out); nothing if fewer than MIN_DAYS."
function run_window(r::RunEta, t0, t1)
    ns = [n for n in 2:length(r.days) if t0 <= r.days[n] < t1]
    length(ns) < MIN_DAYS && return nothing
    acc = zeros(size(r.scale))
    for n in ns; acc .+= read_eta(r.ds, n); end
    H = (acc ./ length(ns)) .* r.scale
    H[.!isfinite.(H)] .= NaN
    return H
end

# ── B-SOSE 5-day ETAN on the run's cells, and ERA5 msl over the same window ──────────────────────────
function bsose_5day_records(years)
    recs = Tuple{String, String, Int, DateTime, DateTime}[]
    for y in years
        hits = filter(f -> lowercase(f) == lowercase("$(TOKEN)_bsoseI156_$(y)_5day.nc"), readdir(BSOSE_DIR))
        isempty(hits) && (@warn "no $(TOKEN)_bsoseI156_$(y)_5day.nc in $BSOSE_DIR: $y left out"; continue)
        p = joinpath(BSOSE_DIR, first(hits))
        NCDataset(p) do d
            v = first(k for k in ("ETAN", "SSH", "Eta") if haskey(d, k))
            for (n, s) in enumerate(d["time"][:])
                push!(recs, (p, v, n, DateTime(s) - Day(5), DateTime(s)))
            end
        end
    end
    isempty(recs) && error("no B-SOSE 5-day SSH ($(TOKEN)_bsoseI156_<year>_5day.nc) in $BSOSE_DIR for $(collect(years))")
    return recs
end

"Stamp => (path, variable, record) for a B-SOSE 5-day token, over `years`; empty if no file."
function bsose_5day_index(token, years)
    idx = Dict{DateTime, Tuple{String, String, Int}}()
    for y in years
        hits = filter(f -> lowercase(f) == lowercase("$(token)_bsoseI156_$(y)_5day.nc"), readdir(BSOSE_DIR))
        isempty(hits) && continue
        p = joinpath(BSOSE_DIR, first(hits))
        NCDataset(p) do d
            v = first(k for k in keys(d) if ndims(d[k]) >= 3)
            for (n, s) in enumerate(d["time"][:]); idx[DateTime(s)] = (p, v, n); end
        end
    end
    return idx
end

function msl_window(t0, t1, λ, φ)
    y = year(t0)
    fs = filter(f -> startswith(f, "mean_sea_level_pressure_$(y)_") && endswith(f, ".nc"), readdir(ERA5_DIR))
    isempty(fs) && return nothing
    NCDataset(joinpath(ERA5_DIR, first(fs))) do e
        lon, lat = mod.(f64(e["longitude"][:]), 360), f64(e["latitude"][:])
        t = e["valid_time"][:]
        sel = findall(d -> t0 <= d < t1, t)
        (isempty(sel) || t[last(sel)] - t[first(sel)] < Day(4)) && return nothing   # a window across New Year: skip IB
        P = dropdims(mean(f64(e["msl"].var[:, :, first(sel):last(sel)]); dims = 3); dims = 3)
        P[[argmin(abs.(lon .- mod(x, 360))) for x in λ], [argmin(abs.(lat .- yy)) for yy in φ]]
    end
end

# ── geostrophic EKE pieces on the run's grid ────────────────────────────────────────────────────────
"Geostrophic (u', v') at cell centres from an anomaly field η' (lon × lat, NaN on land); NaN where a neighbour is missing."
function geostrophic(ηp, λ, φ)
    nx, ny = size(ηp)
    u = fill(NaN, nx, ny); v = fill(NaN, nx, ny)
    Δλ = deg2rad(λ[2] - λ[1])                     # latitude: the rows' own spacing (B-SOSE's grid is not uniform)
    for j in 2:ny-1, i in 2:nx-1
        f = 2Ω * sind(φ[j])
        a, b, c, d = ηp[i+1, j], ηp[i-1, j], ηp[i, j+1], ηp[i, j-1]
        (isfinite(a) && isfinite(b) && isfinite(c) && isfinite(d)) || continue
        u[i, j] = -(g / f) * (c - d) / (R * deg2rad(φ[j+1] - φ[j-1]))
        v[i, j] =  (g / f) * (a - b) / (2R * cosd(φ[j]) * Δλ)
    end
    return u, v
end

function main()
    runs = RunEta[]; λ = φ = nothing
    for name in RUNS
        r, λr, φr = open_run(String(name))
        λ === nothing ? (λ = λr; φ = φr) : (size(λr) == size(λ) && size(φr) == size(φ) || error("$name is on a different grid"))
        push!(runs, r)
        @info "$(r.name): $(r.note); $(r.days[1]) to $(r.days[end])"
    end
    first_day, last_day = runs[1].days[2], runs[1].days[end]
    recs = filter(r -> r[4] >= first_day - Day(1) && r[5] <= last_day + Day(1), bsose_5day_records(year(first_day):year(last_day)))
    IB && !isdir(ERA5_DIR) && error("IB=1 needs ERA5 msl in $ERA5_DIR; IB=0 skips the inverse-barometer correction")

    # B-SOSE's columns: its longitudes are the run's cell centres; its rows interpolated linearly to the run's latitudes
    # (coordinates and seafloor from the monthly SSH file, the same 2160 x 588 grid as the 5-day files)
    XC, YC, Depth = NCDataset(joinpath(BSOSE_DIR, "SSH_bsoseI156_2013to2024_monthly.nc")) do d
        mod.(f64(d["XC"][:]), 360), f64(d["YC"][:]), f64(d["Depth"][:, :])
    end
    ib = [argmin(abs.(XC .- mod(x, 360))) for x in λ]
    j0 = [clamp(searchsortedlast(YC, y), 1, length(YC) - 1) for y in φ]
    wj = [clamp((φ[k] - YC[j0[k]]) / (YC[j0[k]+1] - YC[j0[k]]), 0.0, 1.0) for k in eachindex(φ)]
    jr = minimum(j0):maximum(j0) + 1
    onrun(S) = (a = S[ib, j0 .- first(jr) .+ 1]; b = S[ib, j0 .- first(jr) .+ 2]; a .* (1 .- wj') .+ b .* wj')   # S: rows jr
    wetB = (Depth[ib, j0] .> 0) .& (Depth[ib, j0 .+ 1] .> 0)
    years = year(first_day):year(last_day)
    ice_idx  = ICE_LOAD ? bsose_5day_index(ICE_TOKEN, years) : Dict{DateTime, Tuple{String, String, Int}}()
    snow_idx = ICE_LOAD ? bsose_5day_index(SNOW_TOKEN, years) : Dict{DateTime, Tuple{String, String, Int}}()
    ICE_LOAD && isempty(ice_idx) && error("ICE_LOAD=1 needs B-SOSE's 5-day $(ICE_TOKEN)_bsoseI156_<year>_5day.nc in $BSOSE_DIR (ICE_LOAD=0 skips it)")
    ICE_LOAD && isempty(snow_idx) && @warn "no $(SNOW_TOKEN)_bsoseI156_<year>_5day.nc: the sea-ice load added back to B-SOSE leaves out snow"
    read2d(path, var, n) = NCDataset(path) do d
        A = d[var]; onrun(f64(ndims(A) == 4 ? A[:, jr, 1, n] : A[:, jr, n]))
    end
    loads = Matrix{Float64}[]; etans = Matrix{Float64}[]; nload = 0

    keep = [x - λ[1] >= SIDE_DEG && λ[end] - x >= SIDE_DEG for x in λ] .* [y <= φ[end] - SIDE_DEG for y in φ]'
    nr = length(runs)
    srcs = vcat(["B-SOSE"], [r.name for r in runs])
    Hs = [Matrix{Float64}[] for _ in 1:nr+1]
    wins = Tuple{DateTime, DateTime}[]
    nib = 0
    for (p, var, n, t0, t1) in recs
        rw = [run_window(r, t0, t1) for r in runs]
        any(isnothing, rw) && continue
        B = read2d(p, var, n)
        B[.!wetB] .= NaN
        if IB
            P = msl_window(t0, t1, λ, φ)
            if P !== nothing
                X = P ./ ρ₀g; X[.!isfinite.(B)] .= NaN
                B .+= X .- nanmean(X); nib += 1
                for k in 1:nr
                    runs[k].ib || continue
                    Xr = P ./ ρ₀g; Xr[.!isfinite.(rw[k])] .= NaN
                    rw[k] .+= Xr .- nanmean(Xr)
                end
            end
        end
        if ICE_LOAD
            stamp = t1
            if haskey(ice_idx, stamp)
                L = ρᵢ .* coalesce.(read2d(ice_idx[stamp]...), 0.0)
                haskey(snow_idx, stamp) && (L .+= ρₛ .* coalesce.(read2d(snow_idx[stamp]...), 0.0))
                L = replace(L ./ ρ₀, NaN => 0.0)
                push!(etans, copy(B)); push!(loads, L)
                B .+= L; nload += 1
            end
        end
        push!(wins, (t0, t1)); push!(Hs[1], B)
        for k in 1:nr; push!(Hs[k+1], rw[k]); end
    end
    nw = length(wins)
    nw < 10 && error("only $nw 5-day windows in common between B-SOSE and the runs")
    @info "$nw 5-day windows, $(wins[1][1]) to $(wins[end][2]); inverse barometer removed from B-SOSE in $nib of them$(IB ? "" : " (IB=0)"), sea-ice load added back in $nload$(ICE_LOAD ? "" : " (ICE_LOAD=0)")"

    # compared cells: finite in every source and every window, away from the open faces
    mask = copy(keep)
    for H in Hs, A in H; mask .&= isfinite.(A); end
    @info "$(count(mask)) compared cells"

    # does B-SOSE's ETAN carry the ice load? Per cell with ice, ETAN' against -load' across the windows
    load_fit = nothing
    if length(loads) >= 10
        Lm = sum(loads) ./ length(loads)
        icy = mask .& (Lm .> 0.2 * ρᵢ / ρ₀)                            # mean ice thicker than 0.2 m
        dm(X) = (Y = copy(X); Y[.!mask] .= NaN; Y .- nanmean(Y))
        Ea = [dm(E) for E in etans]; La = [L .- nanmean(ifelse.(mask, L, NaN)) for L in loads]
        Em = sum(Ea) ./ length(Ea); Lam = sum(La) ./ length(La)
        slopes = Float64[]
        for c in findall(icy)
            x = [-(L[c] - Lam[c]) for L in La]; y = [E[c] - Em[c] for E in Ea]
            sum(abs2, x) > 0 && push!(slopes, sum(x .* y) / sum(abs2, x))
        end
        isempty(slopes) || (load_fit = (count(icy), quantile(slopes, 0.25), median(slopes), quantile(slopes, 0.75)))
    end

    # anomalies: each window's mean over the compared cells removed, then each source's time mean
    eke = Matrix{Float64}[]; series = Matrix{Float64}[]          # per source: EKE map; band × window EKE
    bands = [(EDGES[b], EDGES[b+1]) for b in 1:length(EDGES)-1]
    inband(b) = [bands[b][1] <= y < bands[b][2] for y in φ]
    wlat = cosd.(φ)
    wmonth = [(year(t0 + Hour(60)), month(t0 + Hour(60))) for (t0, _) in wins]
    months = unique(wmonth)
    msum = [[zeros(length(λ), length(φ)) for _ in months] for _ in Hs]; mcnt = [[zeros(length(λ), length(φ)) for _ in months] for _ in Hs]
    for (si, H) in enumerate(Hs)
        A = [(X = copy(Hk); X[.!mask] .= NaN; X .- nanmean(X)) for Hk in H]
        M = sum(A) ./ nw
        E = zeros(size(M)); cnt = zeros(size(M)); S = fill(NaN, length(bands), nw)
        for (w, Ak) in enumerate(A)
            u, v = geostrophic(Ak .- M, λ, φ)
            e = 0.5 .* (u .^ 2 .+ v .^ 2)
            ok = isfinite.(e) .& mask
            E[ok] .+= e[ok]; cnt[ok] .+= 1
            mi = findfirst(==(wmonth[w]), months)
            msum[si][mi][ok] .+= e[ok]; mcnt[si][mi][ok] .+= 1
            for b in eachindex(bands)
                sel = ok .& inband(b)'
                ww = (sel .* wlat')
                S[b, w] = sum(ww) > 0 ? sum(e[sel] .* ww[sel]) / sum(ww[sel]) : NaN
            end
        end
        E = ifelse.(cnt .> 0.9nw, E ./ max.(cnt, 1), NaN)
        push!(eke, E .* 1e4); push!(series, S .* 1e4)                 # cm²/s²
    end
    # fast and slow: per cell, the anomaly's centred running mean over SPLIT_DAYS is the slow part
    hw_ms = round(Int, SPLIT_DAYS / 10) * 5 * 86_400_000               # half-width: 30 days -> 3 windows either side
    wmid = [t0 + Hour(60) for (t0, _) in wins]
    near = [[v for v in 1:nw if abs(Dates.value(wmid[v] - wmid[w])) <= hw_ms] for w in 1:nw]
    fs_series = Vector{NTuple{2, Matrix{Float64}}}()                    # per source: (slow, fast) band × window, cm²/s²
    fs_maps = Vector{NTuple{2, Matrix{Float64}}}()                      # per source: (slow, fast) time-mean EKE map, cm²/s²
    for H in Hs
        A = [(X = copy(Hk); X[.!mask] .= NaN; X .- nanmean(X)) for Hk in H]
        M = sum(A) ./ nw
        A = [a .- M for a in A]
        Ss = fill(NaN, length(bands), nw); Sf = fill(NaN, length(bands), nw)
        Es, Ef, cs = zeros(size(M)), zeros(size(M)), zeros(size(M))
        for w in 1:nw
            slow = sum(A[near[w]]) ./ length(near[w])
            for (part, S, E) in ((slow, Ss, Es), (A[w] .- slow, Sf, Ef))
                u, v = geostrophic(part, λ, φ)
                e = 0.5 .* (u .^ 2 .+ v .^ 2)
                ok = isfinite.(e) .& mask
                E[ok] .+= e[ok]; S === Ss && (cs[ok] .+= 1)
                for b in eachindex(bands)
                    sel = ok .& inband(b)'
                    ww = sel .* wlat'
                    S[b, w] = sum(ww) > 0 ? 1e4 * sum(e[sel] .* ww[sel]) / sum(ww[sel]) : NaN
                end
            end
        end
        push!(fs_series, (Ss, Sf))
        tm(E) = ifelse.(cs .> 0.9nw, 1e4 .* E ./ max.(cs, 1), NaN)
        push!(fs_maps, (tm(Es), tm(Ef)))
    end
    close.(getfield.(runs, :ds))

    # ── stdout ───────────────────────────────────────────────────────────────────────────────────
    bandmean(E, b) = (sel = isfinite.(E) .& inband(b)'; w = (sel .* wlat')[sel]; isempty(w) ? NaN : sum(E[sel] .* w) / sum(w))
    y1 = [w for w in 1:nw if wins[w][1] < wins[1][1] + Day(365)]; y2 = setdiff(1:nw, y1)
    bar = "="^(30 + 26nr)
    println("\n", bar)
    println("SURFACE GEOSTROPHIC EKE from 5-day mean SSH, cm²/s², $(round(λ[1], digits=1))-$(round(λ[end], digits=1))E, $nw windows ",
            "($(Date(wins[1][1])) to $(Date(wins[end][2]))); $(count(mask)) cells, $(SIDE_DEG)° off the open faces")
    println("  B-SOSE: 5-day ETAN", IB ? " + (p - p̄)/(ρ₀ g) (inverse barometer removed)" : "",
            ICE_LOAD ? " + (ρᵢ SIheff + ρₛ SIhsnow)/ρ₀ (sea-ice load added back)" : "", IB || ICE_LOAD ? "" : " as is")
    load_fit === nothing || @printf("  ice load check: in %d cells with ice, B-SOSE's raw ETAN' against -load': median slope %.2f (quartiles %.2f to %.2f); 1 = ETAN carries the full load\n",
                                    load_fit[1], load_fit[3], load_fit[2], load_fit[4])
    println(bar)
    @printf("  %-9s | %9s", "band", "B-SOSE")
    for r in runs; @printf(" | %-22s", first(r.name, 22)); end
    println()
    @printf("  %-9s | %9s", "", "")
    for _ in runs; @printf(" | %9s %12s", "EKE", "run/B-SOSE"); end
    println()
    for b in eachindex(bands)
        eb = bandmean(eke[1], b)
        @printf("  %3.0f-%3.0fS | %9.1f", -bands[b][2], -bands[b][1], eb)
        for k in 1:nr; er = bandmean(eke[k+1], b); @printf(" | %9.1f %12.2f", er, er / eb)
            score(runs[k].name, "1.5", @sprintf("EKE_ratio_%.0f-%.0fS", -bands[b][2], -bands[b][1]), er / eb)   # scorecard
        end
        println()
    end
    if !isempty(y2)
        println("\n  run/B-SOSE by year (band EKE, mean over the year's windows)")
        @printf("  %-9s", "band")
        for r in runs; @printf(" | %-22s", first(r.name, 22)); end
        println()
        for b in eachindex(bands)
            @printf("  %3.0f-%3.0fS", -bands[b][2], -bands[b][1])
            for k in 1:nr
                r1 = nanmean(series[k+1][b, y1]) / nanmean(series[1][b, y1]); r2 = nanmean(series[k+1][b, y2]) / nanmean(series[1][b, y2])
                @printf(" | yr1 %5.2f  yr2 %5.2f   ", r1, r2)
            end
            println()
        end
    end
    # by longitude sector: is a difference made next to an open face (the first sector) or spread along the band?
    sectors = [(SECTORS[s], SECTORS[s+1]) for s in 1:length(SECTORS)-1]
    println("\n  run/B-SOSE by longitude sector (whole record; B-SOSE EKE in brackets, cm²/s²)")
    @printf("  %-9s", "band")
    for (a, b) in sectors; @printf(" | %16s", @sprintf("%.0f-%.0fE", a, b)); end
    println()
    for b in eachindex(bands), k in 1:nr
        @printf("  %3.0f-%3.0fS%s", -bands[b][2], -bands[b][1], nr > 1 ? " $k" : "")
        for (a, c) in sectors
            sec = [a <= x < c for x in λ]
            secmean(E) = (sel = isfinite.(E) .& (sec .* inband(b)'); w = (sel .* wlat')[sel]; isempty(w) ? NaN : sum(E[sel] .* w) / sum(w))
            eb = secmean(eke[1])
            @printf(" | %6.2f (%6.1f)", secmean(eke[k+1]) / eb, eb)
        end
        println()
    end
    nr > 1 && println("  (rows numbered by run, in the order given: ", join(["$k = $(srcs[k+1])" for k in 1:nr], ", "), ")")

    # by longitude, in LON_BIN-degree bins: does the ratio climb away from the west (inflow) face?
    lbands = [(LON_EDGES[b], LON_EDGES[b+1]) for b in 1:length(LON_EDGES)-1]
    lo_e = λ[1] + SIDE_DEG
    nbin = ceil(Int, (λ[end] - SIDE_DEG - lo_e) / LON_BIN)
    binc = [lo_e + (q - 0.5) * LON_BIN for q in 1:nbin]
    inbin(q) = [lo_e + (q - 1) * LON_BIN <= x < lo_e + q * LON_BIN for x in λ]
    binmean(E, q, b) = (sel = isfinite.(E) .& (inbin(q) .* [lbands[b][1] <= y < lbands[b][2] for y in φ]');
                        w = (sel .* wlat')[sel]; isempty(w) ? NaN : sum(E[sel] .* w) / sum(w))
    lonE = [[[binmean(eke[k], q, b) for q in 1:nbin] for b in eachindex(lbands)] for k in eachindex(eke)]   # source, band, bin
    println("\n  BY LONGITUDE: run/B-SOSE in $(LON_BIN)° bins, west (inflow) face first; B-SOSE EKE in brackets, cm²/s²")
    for b in eachindex(lbands), k in 1:nr
        @printf("  %3.0f-%3.0fS%s\n", -lbands[b][2], -lbands[b][1], nr > 1 ? " $(srcs[k+1])" : "")
        for q in 1:nbin
            eb = lonE[1][b][q]
            @printf("    %6.1fE  %5.2f  (%6.1f)\n", binc[q], lonE[k+1][b][q] / eb, eb)
        end
    end
    # fast and slow by longitude
    lonFS = [[[[binmean(fs_maps[k][c], q, b) for q in 1:nbin] for b in eachindex(lbands)] for c in 1:2] for k in eachindex(fs_maps)]   # source, part, band, bin
    println("\n  FAST AND SLOW BY LONGITUDE: run/B-SOSE in $(LON_BIN)° bins (B-SOSE slow | fast in brackets, cm²/s²)")
    for b in eachindex(lbands), k in 1:nr
        @printf("  %3.0f-%3.0fS%s\n", -lbands[b][2], -lbands[b][1], nr > 1 ? " $(srcs[k+1])" : "")
        for q in 1:nbin
            bs, bf = lonFS[1][1][b][q], lonFS[1][2][b][q]
            @printf("    %6.1fE  slow %5.2f  fast %5.2f  (%6.1f | %5.1f)\n", binc[q], lonFS[k+1][1][b][q] / bs, lonFS[k+1][2][b][q] / bf, bs, bf)
        end
    end

    # fast and slow, whole record and by season
    println(@sprintf("\n  FAST AND SLOW: slow = each cell's %.0f-day running mean of the 5-day η anomaly, fast = the rest (cm²/s²; ratios run/B-SOSE)",
                     2 * hw_ms / 86_400_000 + 5))
    @printf("  %-9s | %8s %8s %8s", "band", "B slow", "B fast", "B total")
    for r in runs; @printf(" | %-34s", first(r.name, 34)); end
    println()
    @printf("  %-9s | %8s %8s %8s", "", "", "", "")
    for _ in runs; @printf(" | %7s %7s %8s %8s", "slow", "fast", "slow/B", "fast/B"); end
    println()
    for b in eachindex(bands)
        bs, bf = nanmean(fs_series[1][1][b, :]), nanmean(fs_series[1][2][b, :])
        @printf("  %3.0f-%3.0fS | %8.1f %8.1f %8.1f", -bands[b][2], -bands[b][1], bs, bf, nanmean(series[1][b, :]))
        for k in 1:nr
            rs, rf = nanmean(fs_series[k+1][1][b, :]), nanmean(fs_series[k+1][2][b, :])
            @printf(" | %7.1f %7.1f %8.2f %8.2f", rs, rf, rs / bs, rf / bf)
        end
        println()
    end
    seasons = (("DJF", (12, 1, 2)), ("MAM", (3, 4, 5)), ("JJA", (6, 7, 8)), ("SON", (9, 10, 11)))
    println("\n  by season (window centre's month): slow | fast, B-SOSE then each run")
    @printf("  %-9s", "band")
    for (sn, _) in seasons; @printf(" | %-27s", sn); end
    println()
    for b in eachindex(bands), k in 0:nr
        @printf("  %3.0f-%3.0fS %-8s", -bands[b][2], -bands[b][1], k == 0 ? "B-SOSE" : first(srcs[k+1], 8))
        for (_, ms) in seasons
            ws = [w for w in 1:nw if month(wmid[w]) in ms]
            sl, fa = nanmean(fs_series[k+1][1][b, ws]), nanmean(fs_series[k+1][2][b, ws])
            @printf(" | slow %6.1f  fast %6.1f  ", sl, fa)
        end
        println()
    end
    println("\n  (band EKE by window is per-window: a window's EKE uses each source's own mean over all windows)\n")

    # ── figures ──────────────────────────────────────────────────────────────────────────────────
    mkpath(OUTDIR)
    tag = runs[end].name
    vals = filter(isfinite, reduce(vcat, vec.(eke)))
    hi = quantile(vals, 0.99); lo = max(quantile(vals, 0.02), hi / 1000)
    fig = Figure(size = (1000, 300 * (2nr + 1) + 60), fontsize = 13)
    Label(fig[0, 1:2], "Surface geostrophic EKE from 5-day SSH (cm²/s², log scale) and run/B-SOSE"; font = :bold)
    row = 1
    for (k, E) in enumerate(eke)
        ax = Axis(fig[row, 1]; title = srcs[k], ylabel = "latitude")
        hm = heatmap!(ax, λ, φ, log10.(clamp.(E, lo, hi)); colormap = :thermal, colorrange = (log10(lo), log10(hi)),
                      nan_color = :gray85)
        k == 1 && Colorbar(fig[row, 2], hm; label = "log10 EKE (cm²/s²)")
        row += 1
    end
    for k in 1:nr
        ax = Axis(fig[row, 1]; title = "log10 ($(srcs[k+1]) / B-SOSE): +1 = 10x B-SOSE", ylabel = "latitude")
        Rt = log10.(eke[k+1] ./ eke[1])
        hm = heatmap!(ax, λ, φ, clamp.(Rt, -1, 1); colormap = :balance, colorrange = (-1, 1), nan_color = :gray85)
        k == 1 && Colorbar(fig[row, 2], hm; label = "log10 ratio")
        row += 1
    end
    out1 = joinpath(OUTDIR, "$(tag)_eke_maps.png"); save(out1, fig); @info "wrote $out1"

    fig2 = Figure(size = (1300, 380 + 220 * length(bands)), fontsize = 13)
    ax = Axis(fig2[1, 1:2]; title = "zonal-mean EKE, compared cells", xlabel = "latitude", ylabel = "EKE (cm²/s²)", yscale = log10)
    cols = vcat([:black], Makie.wong_colors()[1:nr])
    for (k, E) in enumerate(eke)
        z = [(s = isfinite.(E[:, j]); any(s) ? mean(E[s, j]) : NaN) for j in eachindex(φ)]
        ok = isfinite.(z) .& (z .> 0)
        lines!(ax, φ[ok], z[ok]; color = cols[k], linewidth = 2, linestyle = k == 1 ? :dash : :solid, label = srcs[k])
    end
    axislegend(ax; position = :lt)
    tx = [Dates.value(t0 + Hour(60) - wins[1][1]) / 86_400_000 for (t0, _) in wins]
    for b in eachindex(bands)
        axb = Axis(fig2[b+1, 1:2]; title = @sprintf("%.0f-%.0fS: band EKE, each 5-day window", -bands[b][2], -bands[b][1]),
                   ylabel = "cm²/s²", xlabel = b == length(bands) ? "days since $(Date(wins[1][1]))" : "")
        for k in eachindex(series)
            lines!(axb, tx, series[k][b, :]; color = cols[k], linewidth = 1.5, linestyle = k == 1 ? :dash : :solid, label = srcs[k])
        end
        b == 1 && axislegend(axb; position = :lt)
    end
    out2 = joinpath(OUTDIR, "$(tag)_eke_profiles.png"); save(out2, fig2); @info "wrote $out2"

    fig3 = Figure(size = (1900, 330 * length(lbands) + 60), fontsize = 13)
    Label(fig3[0, 1:3], "surface geostrophic EKE against longitude ($(LON_BIN)° bins, whole record); the west face is the ACC's inflow"; font = :bold)
    for b in eachindex(lbands)
        bl = @sprintf("%.0f-%.0fS", -lbands[b][2], -lbands[b][1])
        axe = Axis(fig3[b, 1]; title = "$bl: EKE", ylabel = "cm²/s²", yscale = log10,
                   xlabel = b == length(lbands) ? "longitude (°E)" : "")
        axr = Axis(fig3[b, 2]; title = "$bl: run/B-SOSE", yscale = log10,
                   xlabel = b == length(lbands) ? "longitude (°E)" : "")
        hlines!(axr, [1.0]; color = :gray50, linestyle = :dot)
        for k in eachindex(eke)
            z = lonE[k][b]; ok = isfinite.(z) .& (z .> 0)
            lines!(axe, binc[ok], z[ok]; color = cols[k], linewidth = 2, linestyle = k == 1 ? :dash : :solid, label = srcs[k])
            k == 1 && continue
            rr = z ./ lonE[1][b]; okr = isfinite.(rr) .& (rr .> 0)
            lines!(axr, binc[okr], rr[okr]; color = cols[k], linewidth = 2, label = srcs[k])
        end
        b == 1 && axislegend(axe; position = :rt)
        axf = Axis(fig3[b, 3]; title = "$bl: slow (solid) and fast (dashed), run/B-SOSE", yscale = log10,
                   xlabel = b == length(lbands) ? "longitude (°E)" : "")
        hlines!(axf, [1.0]; color = :gray50, linestyle = :dot)
        for k in 2:length(fs_maps), (c, ls) in ((1, :solid), (2, :dash))
            rr = lonFS[k][c][b] ./ lonFS[1][c][b]; okr = isfinite.(rr) .& (rr .> 0)
            lines!(axf, binc[okr], rr[okr]; color = cols[k], linewidth = 2, linestyle = ls,
                   label = string(srcs[k], c == 1 ? " slow" : " fast"))
        end
        b == 1 && axislegend(axf; position = :lt)
    end
    out3 = joinpath(OUTDIR, "$(tag)_eke_by_longitude.png"); save(out3, fig3); @info "wrote $out3"

    fig4 = Figure(size = (1300, 260 * length(bands) + 60), fontsize = 13)
    Label(fig4[0, 1:2], @sprintf("band EKE split at %.0f days: slow (mesoscale) and fast (mostly wind-driven) parts, each 5-day window",
                                 2 * hw_ms / 86_400_000 + 5); font = :bold)
    for b in eachindex(bands), (c, part) in enumerate(("slow", "fast"))
        axp = Axis(fig4[b, c]; title = @sprintf("%.0f-%.0fS: %s", -bands[b][2], -bands[b][1], part), ylabel = "cm²/s²",
                   xlabel = b == length(bands) ? "days since $(Date(wins[1][1]))" : "")
        for k in eachindex(fs_series)
            lines!(axp, tx, fs_series[k][c][b, :]; color = cols[k], linewidth = 1.5, linestyle = k == 1 ? :dash : :solid, label = srcs[k])
        end
        b == 1 && c == 1 && axislegend(axp; position = :lt)
    end
    out4 = joinpath(OUTDIR, "$(tag)_eke_fast_slow.png"); save(out4, fig4); @info "wrote $out4"

    # ── the monthly movie: each run against B-SOSE ──────────────────────────────────────────────
    MOVIE || return
    mon(si, mi) = ifelse.(mcnt[si][mi] .>= 3, msum[si][mi] ./ max.(mcnt[si][mi], 1), NaN) .* 1e4     # cm²/s²
    use = [mi for mi in eachindex(months) if any(isfinite, mon(1, mi))]
    isempty(use) && (@warn "no month with 3 windows: no EKE movie"; return)
    aspect = (λ[end] - λ[1]) * cosd(mean(φ)) / (φ[end] - φ[1])
    for k in 1:nr
        frames = [(mon(k + 1, mi), mon(1, mi), months[mi], count(==(months[mi]), wmonth)) for mi in use]
        v = filter(x -> isfinite(x) && x > 0, reduce(vcat, [vcat(vec(a), vec(b)) for (a, b) in frames]))
        mhi = quantile(v, 0.99); mlo = max(quantile(v, 0.02), mhi / 1000)
        iframe = Observable(1)
        figm = Figure(size = (1600, 700), fontsize = 14)
        Label(figm[0, 1:3], lift(s -> @sprintf("surface geostrophic EKE from 5-day SSH, %d-%02d (%d windows), cm²/s², log scale",
                                               frames[s][3]..., frames[s][4]), iframe); font = :bold, fontsize = 15)
        hmm = Ref{Any}(nothing)
        for (c, (side, name)) in enumerate(((1, srcs[k+1]), (2, "B-SOSE i156 (ice load and inverse barometer removed)")))
            axm = Axis(figm[1, c]; title = name, xlabel = "longitude", ylabel = c == 1 ? "latitude" : "", aspect = AxisAspect(aspect))
            A = lift(s -> log10.(clamp.(frames[s][side], mlo, mhi)), iframe)
            hmm[] = heatmap!(axm, λ, φ, A; colormap = :thermal, colorrange = (log10(mlo), log10(mhi)), nan_color = :gray85)
        end
        Colorbar(figm[1, 3], hmm[]; label = "log10 EKE (cm²/s²)")
        outm = joinpath(OUTDIR, "$(srcs[k+1])_eke_monthly.gif")
        record(figm, outm, eachindex(frames); framerate = FPS) do s
            iframe[] = s
        end
        @info "wrote $outm"
        nrow = cld(length(frames), 2)
        sheet = Figure(size = (1800, 230 * nrow + 90), fontsize = 11)
        Label(sheet[0, 1:4], "surface geostrophic EKE from 5-day SSH, cm²/s², log scale: $(srcs[k+1]) (left of each pair) and B-SOSE (right)";
              font = :bold, fontsize = 14)
        hs = Ref{Any}(nothing)
        for (s, fr) in enumerate(frames), side in 1:2
            r, c = cld(s, 2), 2 * (isodd(s) ? 0 : 1) + side
            axs = Axis(sheet[r, c]; title = @sprintf("%s  %d-%02d", side == 1 ? srcs[k+1] : "B-SOSE", fr[3]...),
                       aspect = AxisAspect(aspect), xticklabelsvisible = r == nrow, yticklabelsvisible = c == 1)
            hs[] = heatmap!(axs, λ, φ, log10.(clamp.(fr[side], mlo, mhi)); colormap = :thermal,
                            colorrange = (log10(mlo), log10(mhi)), nan_color = :gray85)
        end
        Colorbar(sheet[1:nrow, 5], hs[]; label = "log10 EKE (cm²/s²)")
        outs = joinpath(OUTDIR, "$(srcs[k+1])_eke_monthly_frames.png"); save(outs, sheet); @info "wrote $outs"
    end
end

main()
