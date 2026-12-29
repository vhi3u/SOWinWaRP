# ==============================================================================================
# compare_spira_mld.jl -- is B-SOSE's mixed layer right? Observed profiles (Spira et al. 2024, zenodo 10258138:
# Argo, MEOP, SOCCOM, WOD18 ship and glider CTDs, QC'd, 2 dbar) against B-SOSE, and optionally a run, sampled at
# each profile's cell and time, by latitude band and season over 90-150E.
#
#     julia --project=. tools/compare_spira_mld.jl
#     julia --project=. tools/compare_spira_mld.jl bsose_ggl_hj_pr207_icein_mitbulk     # + the run
#
# WHY. Under hourly or 6-hourly ERA5 every closure we have mixes the summer open-water layer 1.4-1.6x deeper than
# B-SOSE (single column, 52S: 75-92 m against 55-57), while under B-SOSE's own 5-day stress CATKE matches it. B-SOSE
# fits Argo through its adjoint (winds, initial state), so before tuning anything to it: is its summer MLD what the
# floats see?
#
# MLD: tools/mld.jl on every side (potential density at 0 dbar, TEOS-10 polynomial fed the file's T and S as-is,
# 0.03 kg/m³ from the 10 m level, first level past it). Profiles: z = -pres (dbar ~ m), their own 2 dbar levels;
# the file's own `mld` is printed beside ours as a check. A profile with no crossing above its deepest valid level is
# dropped from the pairs (counted as "no-cross").
# SAMPLING: each profile's nearest B-SOSE cell, and
#   A  2013-2021 (B-SOSE monthly x Spira): the B-SOSE MONTHLY MEAN of the profile's calendar month
#   B  the run's span (with a run name): B-SOSE's 5-day record holding the profile's time, B-SOSE monthly as in A,
#      and the run's 30-day mean (_eke.nc) holding it, the run's nearest cell
# A profile is an instant; B-SOSE monthly and the run's 30-day means are MEAN STATES, whose MLD is shallower than the
# mean instantaneous MLD in a variable season (compare_mld's Jensen check: 6-9 m in winter). The 5-day records in B are
# the closest B-SOSE gets to an instant: read obs against B-SOSE 5-day, run against B-SOSE monthly.
#
# PRINTS per band and season (DJF, MAM, JJA, SON): profiles, no-cross %, medians of obs (ours, the file's) and of
# each model at the same profiles, and the median of model/obs per profile. Then DJF by month for part A, SON by month for B.
#
# SURFACE T AND S (added 2026-12-16), the same profiles: obs = the mean of the valid levels in 0-SURF_DP dbar, against B-SOSE's top cell (0-10 m): A its monthly mean, B its 5-day record; and in B the run's
# DAILY _surface.nc snapshot nearest the profile (within 12 h; top cell 0-4.2 m), its nearest wet cell. Per band and
# season: profiles, mean obs, mean (model - obs) and its rms, every column on the SAME profiles. A profile is an
# instant and B-SOSE holds Argo through the adjoint, so its rms is not a fair target for a free run (eddies, memory
# eddy noise); the MEAN by band is. If the file's salinity is absolute (asal) it is turned into practical salinity
# (SP = SA x 35/35.16504); conservative temperature (ctemp) is used as is (within ~0.05 °C of θ at the surface).
# SCORE (row 1.6): spira_d{T,S}_surf_{70-60S,60-45S}, the run's mean bias over the span, with B-SOSE 5-day's as _BSOSE.
# WRITES OUTDIR/spira_surface_<RUN>.png: monthly mean model - obs per band, T and S, run and B-SOSE 5-day.
# WRITES OUTDIR/spira_mld[_<RUN>].png: per band, monthly medians, obs against B-SOSE (and the run).
# LOGIN-NODE SAFE: profiles are read in runs of nearby indices, only those in the box; B-SOSE one record at a time.
# SPIRA is fixed: /storage/scratch1/1/vnguyen480/SOWinWaRP/data/spira-hydrographic/qc_profile_ds_2dbar.nc
# ENV: BSOSE_DIR (required), DIR (run files, .), OUTDIR
#      (plots), BANDS (-70,-65,-60,-55,-50,-45), YEARS (2013:2021), ZMAX (1000 m, B-SOSE levels searched), MLD_DT,
#      SURF_DP (10 dbar, the obs surface layer)
# ==============================================================================================

@isdefined(run_file) || include(joinpath(@__DIR__, "..", "src", "run_registry.jl"))   # run_file: output/<run>/
using NCDatasets, CairoMakie, Dates, Printf, Statistics
include(joinpath(@__DIR__, "score.jl"))   # score: scorecard lines

ENV["HDF5_USE_FILE_LOCKING"] = "FALSE"
include(joinpath(@__DIR__, "mld.jl"))           # mld, MLD_DT
include(joinpath(@__DIR__, "bsose_windows.jl")) # bsose_path, bsose_data_var
include(joinpath(@__DIR__, "model_grid.jl"))    # file_levels, file_kbot
include(joinpath(@__DIR__, "spira_profiles.jl")) # read_spira_profiles

include(joinpath(@__DIR__, "..", "src", "data_paths.jl"))   # so_data_path: ERA5, MEOP, SPIRA in project storage
const RUN       = isempty(ARGS) ? get(ENV, "RUN", "") : ARGS[1]
const BSOSE_DIR = get(ENV, "BSOSE_DIR", "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
isempty(BSOSE_DIR) && error("set BSOSE_DIR to the directory with B-SOSE's monthly and 5-day Theta and Salt")
const SPIRA  = joinpath(so_data_path("spira-hydrographic"), "qc_profile_ds_2dbar.nc")
const DIR    = get(ENV, "DIR", ".")
const OUTDIR = get(ENV, "OUTDIR", "plots")
const EDGES  = parse.(Float64, split(get(ENV, "BANDS", "-70,-65,-60,-55,-50,-45"), ','))
const YEARS  = eval(Meta.parse(get(ENV, "YEARS", "2013:2021")))
const ZMAX   = parse(Float64, get(ENV, "ZMAX", "1000"))
const BOX    = (90.0, 150.0, EDGES[1], EDGES[end])
const SURF_DP = parse(Float64, get(ENV, "SURF_DP", "10"))

f64(A) = Float64.(coalesce.(A, NaN))
band_name(b) = @sprintf("%.0f-%.0fS", -EDGES[b], -EDGES[b+1])
season(m) = m in (12, 1, 2) ? 1 : m in (3, 4, 5) ? 2 : m in (6, 7, 8) ? 3 : 4
const SEASONS = ("DJF", "MAM", "JJA", "SON")
firstkey(ds, names) = (k = findfirst(n -> haskey(ds, n), names); k === nothing ? error("none of $names in $(SPIRA)") : names[k])

# ── the profiles in the box ──────────────────────────────────────────────────────────────────────
"The profiles in BOX for YEARS, every level, temp/psal as the file has them (tools/spira_profiles.jl)."
read_profiles() = read_spira_profiles(SPIRA; box = BOX, years = YEARS)

"MLD of one top-down profile on pressure levels: tools/mld.jl, down to its deepest valid level."
function profile_mld(Tc, Sc, pres)
    kdeep = findlast(k -> isfinite(Tc[k]) && isfinite(Sc[k]), eachindex(pres))
    kdeep === nothing && return NaN
    n = kdeep
    return mld(reverse(Tc[1:n]), reverse(Sc[1:n]), -reverse(pres[1:n]), 1)
end

"""
Observed surface T and S per profile: the mean of its valid levels at or above SURF_DP dbar (any: Argo stops sampling
at ~4-7 dbar). Absolute salinity becomes practical (SP = SA x 35/35.16504; the anomaly δSA is ignored).
"""
function obs_surface(P)
    np = length(P.lat)
    ks = findall(<=(SURF_DP), P.pres)
    T, S = fill(NaN, np), fill(NaN, np)
    for p in 1:np
        ok = [k for k in ks if isfinite(P.T[k, p]) && isfinite(P.S[k, p])]
        isempty(ok) && continue
        T[p] = mean(P.T[ok, p]); S[p] = mean(P.S[ok, p])
    end
    lowercase(P.sv) == "asal" && (S .*= 35 / 35.16504)
    return T, S
end

# ── B-SOSE sampled at cells, one record at a time ────────────────────────────────────────────────
struct BGrid; XC; YC; RF; nk; jr; end
function bsose_grid()
    p = bsose_path(BSOSE_DIR, "Theta"); isempty(p) && error("no Theta_bsoseI156_2013to2024_monthly.nc in $BSOSE_DIR")
    NCDataset(p) do ds
        xc = f64(ds["XC"][:]); yc = f64(ds["YC"][:]); xc = ndims(xc) == 1 ? xc : xc[:, 1]; yc = ndims(yc) == 1 ? yc : yc[1, :]
        rf = haskey(ds, "RF") ? f64(ds["RF"][:]) : [0.0; -cumsum(f64(ds[haskey(ds, "drF") ? "drF" : "DRF"][:]))]
        nk = something(findlast(k -> -rf[k+1] <= ZMAX, 1:length(rf)-1), 1)
        jr = findfirst(>=(BOX[3] - 0.5), yc):findlast(<=(BOX[4] + 0.5), yc)
        BGrid(xc, yc, rf, nk, jr)
    end
end

"""
MLD from B-SOSE at (i, j) cells for each record: `groups` maps (path, n) => [(profile, i, j)]. Each record is read
once, its box rows at full width (contiguous on disk). Land (S == 0) gives NaN.
"""
function bsose_mlds!(out, groups, g, tvar, svar)
    zs = [(g.RF[k] + g.RF[k+1]) / 2 for k in g.nk:-1:1]           # bottom-up centres, negative (RF is)
    tlast = time()
    for (q, ((tpath, spath, n), items)) in enumerate(groups)
        if time() - tlast > 60
            @info "  B-SOSE: record $q of $(length(groups)) ($(basename(tpath)))"; tlast = time()
        end
        Tb = NCDataset(ds -> f64(ds[tvar(ds, tpath)][:, g.jr, 1:g.nk, n]), tpath)
        Sb = NCDataset(ds -> f64(ds[svar(ds, spath)][:, g.jr, 1:g.nk, n]), spath)
        for (p, i, j) in items
            jj = j - first(g.jr) + 1
            Sc = Sb[i, jj, :]; Tc = Tb[i, jj, :]
            (Sc[1] == 0 || !isfinite(Sc[1])) && continue
            kb = findlast(s -> s != 0 && isfinite(s), Sc)
            out[p] = mld(reverse(Tc[1:kb]), reverse(Sc[1:kb]), zs[end-kb+1:end], 1)
        end
    end
    return out
end

"B-SOSE's top cell (k = 1) at (i, j) for each record of `groups`, as bsose_mlds!; land (S == 0) stays NaN."
function bsose_surface!(outT, outS, groups, g, tvar, svar)
    for ((tpath, spath, n), items) in groups
        Tb = NCDataset(ds -> f64(ds[tvar(ds, tpath)][:, g.jr, 1, n]), tpath)
        Sb = NCDataset(ds -> f64(ds[svar(ds, spath)][:, g.jr, 1, n]), spath)
        for (p, i, j) in items
            jj = j - first(g.jr) + 1
            s = Sb[i, jj]
            (s == 0 || !isfinite(s)) && continue
            outT[p] = Tb[i, jj]; outS[p] = s
        end
    end
    return outT, outS
end

"""
The run's daily top cell nearest each profile in time (within 12 h), at its nearest cell if wet: (T, S), NaN elsewhere.
Each record is read once, for all the profiles it holds.
"""
function run_surface(P, run)
    np = length(P.lat)
    T, S = fill(NaN, np), fill(NaN, np)
    path = run_file(run, "surface"; dir = DIR)
    isfile(path) || (@warn "no $path: no run surface"; return T, S)
    NCDataset(path) do ds
        λ, φ = f64(ds["λ_caa"][:]), f64(ds["φ_aca"][:])
        start = DateTime(string(ds.attrib["start_date"]))
        m = ds["inactive_nodes_ccc"]
        wet = (ndims(m) == 3 ? m[:, :, end] : m[:, :]) .== 0
        tt = [start + Millisecond(round(Int, 1000t)) for t in f64(ds["time"][:])]
        byrec = Dict{Int, Vector{Int}}()
        for p in 1:np
            n = argmin(abs.(tt .- P.time[p]))
            abs(tt[n] - P.time[p]) <= Hour(12) || continue
            push!(get!(byrec, n, Int[]), p)
        end
        rd(v, n) = (a = ds[v]; f64(ndims(a) == 4 ? a[:, :, 1, n] : a[:, :, n]))
        for (n, ps) in byrec
            Tn, Sn = rd("T", n), rd("S", n)
            for p in ps
                i = argmin(abs.(λ .- P.lon[p])); j = argmin(abs.(φ .- P.lat[p]))
                wet[i, j] || continue
                T[p] = Tn[i, j]; S[p] = Sn[i, j]
            end
        end
    end
    return T, S
end

"""
Mean obs, then per model mean (model - obs) and its rms, over the profiles in `sel` where the obs and EVERY model are
finite. Returns (n, obs mean, [(bias, rms) per model]).
"""
function surface_row(sel, o, models)
    s = [p for p in sel if isfinite(o[p]) && all(m -> isfinite(m[p]), models)]
    isempty(s) && return 0, NaN, [(NaN, NaN) for _ in models]
    return length(s), mean(o[s]), [(mean(m[s] .- o[s]), sqrt(mean(abs2, m[s] .- o[s]))) for m in models]
end

function main()
    P = read_profiles()
    np = length(P.lat)
    np == 0 && error("no Spira profiles in the box for $YEARS")
    obs = [profile_mld(P.T[:, p], P.S[:, p], P.pres) for p in 1:np]
    @info "observed MLD at $(count(isfinite, obs)) of $np profiles"
    g = bsose_grid()
    ic = [argmin(abs.(g.XC .- x)) for x in P.lon]; jc = [argmin(abs.(g.YC .- y)) for y in P.lat]
    tvar(ds, path) = bsose_data_var(ds, ("THETA", "Theta"), path); svar(ds, path) = bsose_data_var(ds, ("SALT", "Salt"), path)

    # A: B-SOSE monthly, the profile's calendar month
    mT, mS = bsose_path(BSOSE_DIR, "Theta"), bsose_path(BSOSE_DIR, "Salt")
    mstamp = NCDataset(ds -> DateTime.(ds["time"][:]), mT)
    mkey = [(year(s - Day(14)), month(s - Day(14))) for s in mstamp]     # monthly stamps are month ends
    groups = Dict{Tuple{String, String, Int}, Vector{NTuple{3, Int}}}()
    for p in 1:np
        n = findfirst(==((year(P.time[p]), month(P.time[p]))), mkey); n === nothing && continue
        push!(get!(groups, (mT, mS, n), NTuple{3, Int}[]), (p, ic[p], jc[p]))
    end
    bmon = bsose_mlds!(fill(NaN, np), groups, g, tvar, svar)
    @info "B-SOSE monthly sampled at $(count(isfinite, bmon)) profiles"
    obsT, obsS = obs_surface(P)
    bmonT, bmonS = bsose_surface!(fill(NaN, np), fill(NaN, np), groups, g, tvar, svar)
    @info "surface: obs at $(count(isfinite, obsT)) profiles (0-$(SURF_DP) dbar), B-SOSE monthly at $(count(isfinite, bmonT))"
    have_run = !isempty(RUN)

    # ── report: header and part A now, before part B's slow reads ────────────────────────────
    nb = length(EDGES) - 1
    band = [findfirst(b -> EDGES[b] <= y < EDGES[b+1], 1:nb) for y in P.lat]
    md(v) = isempty(v) ? NaN : median(v)
    function row(sel, models)
        o = obs[sel]; ok = isfinite.(o)
        nc = isempty(sel) ? NaN : 100 * count(!, ok) / length(sel)
        s = sel[ok]
        cols = [(md(filter(isfinite, P.own[s]))), md(obs[s])]
        for m in models
            pair = [p for p in s if isfinite(m[p])]
            push!(cols, md(m[pair])); push!(cols, md(m[pair] ./ obs[pair]))
        end
        return length(sel), nc, cols
    end
    fmt(x) = isfinite(x) ? @sprintf("%6.0f", x) : "    --"
    fr(x) = isfinite(x) ? @sprintf("%5.2f", x) : "   --"
    bar = "="^112
    println("\n", bar)
    println("MIXED LAYER DEPTH: Spira et al. profiles against B-SOSE", have_run ? " and $RUN" : "", " (tools/mld.jl, $(MLD_DT) kg/m³ from 10 m)")
    println("  medians over the profiles; model/obs = median of the per-profile ratio; no-cross % = obs profiles with no crossing (dropped)")
    println("  obs file = the dataset's own `mld` variable; obs = ours. Variables read: $(P.tv), $(P.sv)")
    println(bar)
    println("\n  A. $(first(YEARS))-$(last(YEARS)), B-SOSE MONTHLY MEAN of the profile's month (a mean state: reads shallower than an instant)")
    println("  band     season |  profiles no-cross% | obs file    obs | B-SOSE mon  ratio")
    for b in 1:nb, s in 1:4
        sel = [p for p in 1:np if band[p] == b && season(month(P.time[p])) == s]
        isempty(sel) && continue
        n, nc, c = row(sel, (bmon,))
        @printf("  %-8s %-6s | %9d %8.0f  | %s %s |   %s  %s\n", band_name(b), SEASONS[s], n, nc, fmt(c[1]), fmt(c[2]), fmt(c[3]), fr(c[4]))
    end
    println("\n  A, DJF by month")
    for b in 1:nb, m in (12, 1, 2)
        sel = [p for p in 1:np if band[p] == b && month(P.time[p]) == m]
        isempty(sel) && continue
        n, nc, c = row(sel, (bmon,))
        @printf("  %-8s month %2d | %9d %8.0f  | %s %s |   %s  %s\n", band_name(b), m, n, nc, fmt(c[1]), fmt(c[2]), fmt(c[3]), fr(c[4]))
    end
    flush(stdout)

    println("\n", bar)
    println("SURFACE: Spira profiles' 0-$(Int(SURF_DP)) dbar mean against model top cells; Δ = model - obs, mean and rms over the same profiles")
    println(bar)
    println("\n  A. $(first(YEARS))-$(last(YEARS)), B-SOSE MONTHLY MEAN of the profile's month")
    println("  band     season |  profiles |  obs T    ΔT  rms T |  obs S     ΔS   rms S")
    for b in 1:nb, s in 1:4
        sel = [p for p in 1:np if band[p] == b && season(month(P.time[p])) == s]
        nT, oT, cT = surface_row(sel, obsT, (bmonT,)); nS, oS, cS = surface_row(sel, obsS, (bmonS,))
        nT == 0 && continue
        @printf("  %-8s %-6s | %9d | %6.2f %+6.2f %5.2f | %6.3f %+6.3f %6.3f\n", band_name(b), SEASONS[s], nT,
                oT, cT[1][1], cT[1][2], oS, cS[1][1], cS[1][2])
    end
    flush(stdout)


    # B: the run's span
    b5, runm = fill(NaN, np), fill(NaN, np)
    b5T, b5S, runT, runS = fill(NaN, np), fill(NaN, np), fill(NaN, np), fill(NaN, np)
    span = (DateTime(0), DateTime(0))
    if have_run
        eke = NCDataset(run_file(RUN, "eke"; dir = DIR))
        λ, φ = f64(eke["λ_caa"][:]), f64(eke["φ_aca"][:])
        zc, zf, _ = file_levels(eke); kbot = file_kbot(eke, zc, zf)[1]; Nz = length(zc)
        start = DateTime(string(eke.attrib["start_date"]))
        win = haskey(eke.attrib, "averaging_window_seconds") ? Float64(eke.attrib["averaging_window_seconds"]) : 30 * 86400.0
        tend = f64(eke["time"][:]); keepn = findall(t -> t >= 0.99win, tend)
        wins = [(start + Millisecond(round(Int, 1000 * (tend[n] - win))), start + Millisecond(round(Int, 1000 * tend[n])), n) for n in keepn]
        span = (wins[1][1], wins[end][2])
        lo = findfirst(k -> -zc[k] <= ZMAX, 1:Nz); zs = zc[lo:Nz]
        ir = [argmin(abs.(λ .- x)) for x in P.lon]; jrun = [argmin(abs.(φ .- y)) for y in P.lat]
        for (q, (w0, w1, n)) in enumerate(wins)
            @info "  $RUN: 30-day window $q of $(length(wins))"
            ps = [p for p in 1:np if w0 < P.time[p] <= w1]; isempty(ps) && continue
            Tr = f64(eke["T"][:, :, lo:Nz, n]); Sr = f64(eke["S"][:, :, lo:Nz, n])
            for p in ps
                kb = kbot[ir[p], jrun[p]]; kb === nothing && continue
                runm[p] = mld(view(Tr, ir[p], jrun[p], :), view(Sr, ir[p], jrun[p], :), zs, max(kb - lo + 1, 1))
            end
        end
        close(eke)
        # B-SOSE 5-day record holding the profile's time
        g5 = Dict{Tuple{String, String, Int}, Vector{NTuple{3, Int}}}()
        for y in year(span[1]):year(span[2])
            tp, sp = bsose_path(BSOSE_DIR, "Theta", y), bsose_path(BSOSE_DIR, "Salt", y)
            (isempty(tp) || isempty(sp)) && (@warn "no 5-day Theta/Salt for $y"; continue)
            st = NCDataset(ds -> DateTime.(ds["time"][:]), tp)
            for p in 1:np
                (span[1] < P.time[p] <= span[2] && year(P.time[p]) == y) || continue
                n = findfirst(s -> s - Day(5) < P.time[p] <= s, st); n === nothing && continue
                push!(get!(g5, (tp, sp, n), NTuple{3, Int}[]), (p, ic[p], jc[p]))
            end
        end
        bsose_mlds!(b5, g5, g, tvar, svar)
        bsose_surface!(b5T, b5S, g5, g, tvar, svar)
        runT, runS = run_surface(P, RUN)
        @info "surface: B-SOSE 5-day at $(count(isfinite, b5T)), $RUN daily at $(count(isfinite, runT)) profiles"
        @info "$RUN: run sampled at $(count(isfinite, runm)), B-SOSE 5-day at $(count(isfinite, b5)) profiles in $(Date(span[1])) to $(Date(span[2]))"
    end

    if have_run
        println("\n  B. $(Date(span[1])) to $(Date(span[2])): B-SOSE 5-day (nearest to an instant), B-SOSE monthly, $RUN 30-day mean")
        println("  band     season |  profiles no-cross% | obs file    obs | B-SOSE 5d  ratio | B-SOSE mon  ratio |    run  ratio")
        for b in 1:nb, s in 1:4
            sel = [p for p in 1:np if band[p] == b && season(month(P.time[p])) == s && span[1] < P.time[p] <= span[2]]
            isempty(sel) && continue
            n, nc, c = row(sel, (b5, bmon, runm))
            @printf("  %-8s %-6s | %9d %8.0f  | %s %s |  %s  %s |   %s  %s | %s  %s\n", band_name(b), SEASONS[s], n, nc,
                    fmt(c[1]), fmt(c[2]), fmt(c[3]), fr(c[4]), fmt(c[5]), fr(c[6]), fmt(c[7]), fr(c[8]))
        end
        # SON split: a November-only excess is spring restratification coming late (CATKE ran 1.2-1.3x B-SOSE in Nov in
        # the single column), an excess already in Sep-Oct is the winter deepening itself (3-D supply or stratification)
        println("\n  B, SON by month")
        for b in 1:nb, m in (9, 10, 11)
            sel = [p for p in 1:np if band[p] == b && month(P.time[p]) == m && span[1] < P.time[p] <= span[2]]
            isempty(sel) && continue
            n, nc, c = row(sel, (b5, bmon, runm))
            @printf("  %-8s month %2d | %9d %8.0f  | %s %s |  %s  %s |   %s  %s | %s  %s\n", band_name(b), m, n, nc,
                    fmt(c[1]), fmt(c[2]), fmt(c[3]), fr(c[4]), fmt(c[5]), fr(c[6]), fmt(c[7]), fr(c[8]))
        end
        for s in (1, 4)                                   # scorecard (tools/score.jl): DJF and SON, every band pooled
            sel = [p for p in 1:np if season(month(P.time[p])) == s && span[1] < P.time[p] <= span[2]]
            isempty(sel) && continue
            _, _, c = row(sel, (b5, bmon, runm))
            score(RUN, "4.1", "MLD_ratio_$(SEASONS[s])", c[8]); score(RUN, "4.1", "MLD_ratio_$(SEASONS[s])_BSOSE", c[6])
        end

        println("\n  SURFACE B. $(Date(span[1])) to $(Date(span[2])): B-SOSE 5-day, B-SOSE monthly, $RUN daily (nearest snapshot)")
        for (v, o, ms, f1, f2) in (("T", obsT, (b5T, bmonT, runT), "%6.2f", "%+6.2f %5.2f"),
                                   ("S", obsS, (b5S, bmonS, runS), "%6.3f", "%+6.3f %5.3f"))
            println("\n  $v       season |  profiles |   obs | B-SOSE 5d Δ  rms | B-SOSE mon Δ rms |    run Δ    rms")
            for b in 1:nb, s in 1:4
                sel = [p for p in 1:np if band[p] == b && season(month(P.time[p])) == s && span[1] < P.time[p] <= span[2]]
                n, om, c = surface_row(sel, o, ms)
                n == 0 && continue
                print(rpad("  " * band_name(b), 10), rpad(SEASONS[s], 7), "| ", lpad(n, 9), " | ",
                      Printf.format(Printf.Format(f1), om))
                for (bias, r) in c; print(" |  ", Printf.format(Printf.Format(f2), bias, r)); end
                println()
            end
        end
        println("  (every column on the same profiles; the run's top cell is 0-4.2 m, B-SOSE's 0-10 m)")
        # scorecard: the run's mean surface bias, pooled south and north of 60S, with B-SOSE 5-day's beside it
        for (lo, hi) in ((-70.0, -60.0), (-60.0, -45.0)), (v, o, m5, mr) in (("T", obsT, b5T, runT), ("S", obsS, b5S, runS))
            sel = [p for p in 1:np if lo <= P.lat[p] < hi && span[1] < P.time[p] <= span[2]]
            n, _, c = surface_row(sel, o, (m5, mr))
            n == 0 && continue
            key = @sprintf("spira_d%s_surf_%.0f-%.0fS", v, -lo, -hi)
            score(RUN, "1.6", key, c[2][1]); score(RUN, "1.6", key * "_BSOSE", c[1][1])
        end

        # figure: monthly mean model - obs per band, run and B-SOSE 5-day, same profiles
        mkpath(OUTDIR)
        months = [(year(d), month(d)) for d in span[1]:Month(1):span[2]]
        bandsB = [b for b in 1:nb if any(p -> band[p] == b && span[1] < P.time[p] <= span[2], 1:np)]
        figS = Figure(size = (1100, 230 * length(bandsB) + 60), fontsize = 12)
        Label(figS[0, 1:2], "Surface model − Spira profiles (0-$(Int(SURF_DP)) dbar), monthly mean over the same profiles: $RUN daily and B-SOSE 5-day"; font = :bold)
        for (r, b) in enumerate(bandsB), (c, (v, o, m5, mr)) in enumerate((("T", obsT, b5T, runT), ("S", obsS, b5S, runS)))
            ax = Axis(figS[r, c]; title = "$(band_name(b)) Δ$v", ylabel = v == "T" ? "°C" : "g/kg",
                      xticks = (1:length(months), [@sprintf("%02d/%02d", k[2], k[1] % 100) for k in months]), xticklabelrotation = π / 3)
            hlines!(ax, [0.0]; color = :gray60)
            for (m, lab, col) in ((mr, RUN, :black), (m5, "B-SOSE 5-day", :darkorange))
                y = [begin
                         sel = [p for p in 1:np if band[p] == b && (year(P.time[p]), month(P.time[p])) == k && span[1] < P.time[p] <= span[2]]
                         n, _, cc = surface_row(sel, o, (m5, mr))
                         n < 3 ? NaN : cc[m === mr ? 2 : 1][1]
                     end for k in months]
                scatterlines!(ax, 1:length(months), y; color = col, label = lab, markersize = 6)
            end
            r == 1 && c == 1 && axislegend(ax; position = :lb, labelsize = 10, backgroundcolor = (:white, 0.8))
        end
        outS = joinpath(OUTDIR, "spira_surface_$(RUN).png")
        save(outS, figS); @info "wrote $outS"
    end
    println()

    # ── figure: monthly medians per band, part A ─────────────────────────────────────────────
    mkpath(OUTDIR)
    bands = [b for b in 1:nb if any(==(b), band)]
    fig = Figure(size = (have_run ? 1900 : 1000, 240 * length(bands) + 60), fontsize = 13)
    Label(fig[0, 1], "Mixed layer depth: Spira profiles against B-SOSE monthly at the same profiles, $(first(YEARS))-$(last(YEARS))"; font = :bold)
    for (r, b) in enumerate(bands)
        ax = Axis(fig[r, 1]; title = band_name(b), ylabel = "m", xticks = (1:12, [monthabbr(m) for m in 1:12]), yreversed = true)
        for (v, lab, col, ls) in ((obs, "observed (Spira)", :black, :solid), (bmon, "B-SOSE monthly", :darkorange, :dash))
            y = [md([v[p] for p in 1:np if band[p] == b && month(P.time[p]) == m && isfinite(obs[p]) && isfinite(bmon[p])]) for m in 1:12]
            lines!(ax, 1:12, y; color = col, linestyle = ls, linewidth = 2, label = lab)
        end
        r == 1 && axislegend(ax; position = :lb, backgroundcolor = (:white, 0.8))
    end
    # second column: the run's span month by month, obs, B-SOSE 5-day and the run on the same profiles (part B's sets)
    if have_run
        Label(fig[0, 2], "$RUN's span, $(Date(span[1])) to $(Date(span[2])): obs, B-SOSE 5-day and the run's 30-day mean at the same profiles"; font = :bold)
        rmonths = [(year(d), month(d)) for d in span[1]:Month(1):span[2]]
        for (r, b) in enumerate(bands)
            ax = Axis(fig[r, 2]; title = "$(band_name(b)), $RUN's span", ylabel = "m", yreversed = true,
                      xticks = (1:length(rmonths), [@sprintf("%02d/%02d", k[2], k[1] % 100) for k in rmonths]), xticklabelrotation = π / 3)
            sets = [[p for p in 1:np if band[p] == b && (year(P.time[p]), month(P.time[p])) == k && span[1] < P.time[p] <= span[2] &&
                     isfinite(obs[p]) && isfinite(b5[p]) && isfinite(runm[p])] for k in rmonths]
            for (v, lab, col, ls) in ((obs, "observed (Spira)", :black, :solid), (b5, "B-SOSE 5-day", :darkorange, :dash),
                                      (runm, RUN, :royalblue, :solid))
                y = [length(s) < 3 ? NaN : md(v[s]) for s in sets]
                scatterlines!(ax, 1:length(rmonths), y; color = col, linestyle = ls, linewidth = 2, markersize = 6, label = lab)
            end
            r == 1 && axislegend(ax; position = :lb, backgroundcolor = (:white, 0.8))
        end
    end
    out = joinpath(OUTDIR, have_run ? "spira_mld_$(RUN).png" : "spira_mld.png")
    save(out, fig); @info "wrote $out"
end

main()
