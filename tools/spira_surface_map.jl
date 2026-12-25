# ==============================================================================================
# spira_surface_map.jl -- STANDALONE: a run's surface T and S minus the Spira et al. (2024) profiles, on a map.
#
#     julia --project=. tools/spira_surface_map.jl                                # cpl_umix
#     julia --project=. tools/spira_surface_map.jl cpl_noslip cpl_umix cpl_rheo2     # several: a map each, and a
#                                                                                   # side-by-side table on the
#                                                                                   # profiles every run pairs
#
# OBS: Spira et al. 2024 (zenodo 10258138, qc_profile_ds_2dbar.nc: Argo, MEOP seals, SOCCOM, WOD18 ship and glider
# CTDs, QC'd, 2 dbar), the profiles in 90-150E, 70-45S inside the run's span. Surface = the mean of the valid levels
# in 0-SURF_DP dbar (any: Argo floats stop sampling at ~4-7 dbar, so requiring the top 5 dbar dropped them). Absolute salinity (asal) becomes practical (x 35/35.16504);
# conservative temperature (ctemp) is used as is (~0.05 °C from θ at the surface).
# MODEL: the run's DAILY _surface.nc snapshot nearest each profile (within 12 h), top cell (0-4.2 m), its nearest cell,
# dropped if that cell is land.
# MAP: model - obs averaged in boxes of SURF_BIN (lon, lat degrees) holding >= SURF_MIN profiles (default 2 x 1, 1:
# a float drifts out of a small box in a few cycles, so >= 3 per 1 x 0.5 box kept almost only the seals); rows are seasons
# (DJF MAM JJA SON over the run's span), columns ΔT and ΔS; land grey from the run's own mask. Also all seasons
# together. A profile is an instant and the run's eddies are its own, so read the large-scale pattern, not one box.
# PRINTS per 5° band: profiles, mean obs, mean Δ and rms, T and S.
# With several runs, also: per band, mean ΔT and ΔS of every run on the SAME profiles (those every run pairs).
# WRITES OUTDIR/spira_surface_map_<RUN>.png, one per run
# ENV: DIR (run files, .), OUTDIR (plots), SURF_DP (10), SURF_BIN (2,1), SURF_MIN (1), T_LIM (1.5), S_LIM (0.3)
# Self-contained: reads nothing of compare_spira_mld.jl (whose SURFACE tables do the same comparison by band, beside
# B-SOSE).
# ==============================================================================================

@isdefined(run_file) || include(joinpath(@__DIR__, "..", "src", "run_registry.jl"))   # run_file: output/<run>/
using NCDatasets, CairoMakie, Dates, Printf, Statistics

ENV["HDF5_USE_FILE_LOCKING"] = "FALSE"

include(joinpath(@__DIR__, "..", "src", "data_paths.jl"))   # so_data_path: ERA5, MEOP, SPIRA in project storage
const RUNS     = isempty(ARGS) ? ["cpl_umix"] : copy(ARGS)
const SPIRA    = joinpath(so_data_path("spira-hydrographic"), "qc_profile_ds_2dbar.nc")
const DIR      = get(ENV, "DIR", ".")
const OUTDIR   = get(ENV, "OUTDIR", "plots")
const SURF_DP  = parse(Float64, get(ENV, "SURF_DP", "10"))
const BIN      = parse.(Float64, split(get(ENV, "SURF_BIN", "2,1"), ','))
const SURF_MIN = parse(Int, get(ENV, "SURF_MIN", "1"))
const LIM      = (parse(Float64, get(ENV, "T_LIM", "1.5")), parse(Float64, get(ENV, "S_LIM", "0.3")))
const BOX      = (90.0, 150.0, -70.0, -45.0)
const SEASONS  = ("DJF", "MAM", "JJA", "SON")
season(m) = m in (12, 1, 2) ? 1 : m in (3, 4, 5) ? 2 : m in (6, 7, 8) ? 3 : 4
f64(A) = Float64.(coalesce.(A, NaN))

# ── each run: grid, land, snapshot times ───────────────────────────────────────────────────────
function run_meta(run)
    path = run_file(run, "surface"; dir = DIR)
    isfile(path) || error("no $path")
    NCDataset(path) do ds
        λ, φ = f64(ds["λ_caa"][:]), f64(ds["φ_aca"][:])
        start = DateTime(string(ds.attrib["start_date"]))
        wet = let m = ds["inactive_nodes_ccc"]; (ndims(m) == 3 ? m[:, :, end] : m[:, :]) .== 0 end
        tt = [start + Millisecond(round(Int, 1000t)) for t in f64(ds["time"][:])]
        span = (tt[1] + Day(1), tt[end])               # skip the initial state (B-SOSE itself)
        @info "$run: $(length(tt)) daily snapshots, comparing $(Date(span[1])) to $(Date(span[2]))"
        (; run, path, λ, φ, wet, tt, span)
    end
end
METAS = [run_meta(r) for r in RUNS]
span = (minimum(m.span[1] for m in METAS), maximum(m.span[2] for m in METAS))

# ── Spira: the top levels of the profiles in the box and span ─────────────────────────────────
isfile(SPIRA) || error("$SPIRA not found")
firstkey(d, names) = (k = findfirst(n -> haskey(d, n), names); k === nothing ? error("none of $names in $SPIRA") : names[k])
obs = NCDataset(SPIRA) do d
    tv, sv = firstkey(d, ("temp", "ctemp", "TEMP")), firstkey(d, ("psal", "asal", "PSAL"))
    dn = dimnames(d[tv]); presfirst = occursin("pres", lowercase(dn[1]))
    lon = mod.(f64(d["lon"][:]), 360); lat = f64(d["lat"][:]); tim = d["time"][:]
    pres = f64(d["pres"][:])
    ks = findall(<=(SURF_DP), pres); kmax = maximum(ks)
    sel = findall(n -> BOX[1] <= lon[n] <= BOX[2] && BOX[3] <= lat[n] < BOX[4] && !ismissing(tim[n]) &&
                       span[1] <= DateTime(tim[n]) <= span[2], eachindex(lat))
    @info "Spira: $(length(sel)) profiles in the box and span; variables $tv, $sv; top $(kmax) levels ($(pres[1])-$(pres[kmax]) dbar)"
    T = fill(NaN, kmax, length(sel)); S = similar(T)
    storage, cs = chunking(d[tv])
    pdim = presfirst ? 2 : 1
    cn = storage == :chunked ? cs[pdim] : 4096
    nprof = size(d[tv], pdim)
    a = 1
    while a <= length(sel)                             # each storage chunk along the profile axis read once
        c0 = (sel[a] - 1) ÷ cn * cn + 1; r = c0:min(c0 + cn - 1, nprof)
        b = something(findlast(<=(last(r)), sel), a)
        keep = sel[a:b] .- c0 .+ 1
        rdv(v) = presfirst ? f64(d[v][1:kmax, r][:, keep]) : permutedims(f64(d[v][r, 1:kmax][keep, :]))
        T[:, a:b] = rdv(tv); S[:, a:b] = rdv(sv)
        a = b + 1
    end
    sT, sS = fill(NaN, length(sel)), fill(NaN, length(sel))
    for p in eachindex(sel)
        ok = [k for k in ks if isfinite(T[k, p]) && isfinite(S[k, p])]
        isempty(ok) && continue
        sT[p] = mean(T[ok, p]); sS[p] = mean(S[ok, p])
    end
    lowercase(sv) == "asal" && (sS .*= 35 / 35.16504)
    (; lon = lon[sel], lat = lat[sel], time = DateTime.(tim[sel]), T = sT, S = sS)
end
np = length(obs.lat)
np == 0 && error("no Spira profiles in the box within $(Date(span[1]))-$(Date(span[2]))")

# ── map ────────────────────────────────────────────────────────────────────────────────────────
"Bin centres and mean Δ of the profiles `ps`, boxes with >= SURF_MIN profiles."
function binned(ps, Δ)
    acc = Dict{Tuple{Int,Int}, Vector{Float64}}()
    for p in ps
        push!(get!(acc, (floor(Int, (obs.lon[p] - BOX[1]) / BIN[1]), floor(Int, (obs.lat[p] - BOX[3]) / BIN[2])), Float64[]), Δ[p])
    end
    ks = [k for (k, v) in acc if length(v) >= SURF_MIN]
    return [BOX[1] + (k[1] + 0.5) * BIN[1] for k in ks], [BOX[3] + (k[2] + 0.5) * BIN[2] for k in ks],
           [mean(acc[k]) for k in ks], [length(acc[k]) for k in ks]
end

# ── one run: pair each profile with the nearest snapshot and cell, table, map ─────────────────
function compare_run(M)
    λ, φ, wet, tt = M.λ, M.φ, M.wet, M.tt
    mT, mS = fill(NaN, np), fill(NaN, np)
    byrec = Dict{Int, Vector{Int}}()
    for p in 1:np
        isfinite(obs.T[p]) || continue
        n = argmin(abs.(tt .- obs.time[p]))
        (n > 1 && M.span[1] <= obs.time[p] <= M.span[2] && abs(tt[n] - obs.time[p]) <= Hour(12)) || continue
        push!(get!(byrec, n, Int[]), p)
    end
    NCDataset(M.path) do d
        rd(v, n) = (a = d[v]; f64(ndims(a) == 4 ? a[:, :, 1, n] : a[:, :, n]))
        for (n, ps) in byrec
            Tn, Sn = rd("T", n), rd("S", n)
            for p in ps
                i = argmin(abs.(λ .- obs.lon[p])); j = argmin(abs.(φ .- obs.lat[p]))
                wet[i, j] || continue
                mT[p] = Tn[i, j]; mS[p] = Sn[i, j]
            end
        end
    end
    use = [p for p in 1:np if isfinite(obs.T[p]) && isfinite(obs.S[p]) && isfinite(mT[p]) && isfinite(mS[p])]
    dT, dS = mT .- obs.T, mS .- obs.S
    @info "$(M.run): $(length(use)) of $np profiles paired (surface obs, a snapshot within 12 h, a wet cell)"

    # ── table by band ──────────────────────────────────────────────────────────────────────────────
    println("\n$(M.run) - Spira, surface (obs 0-$(Int(SURF_DP)) dbar, run top cell, nearest daily snapshot), $(Date(M.span[1])) to $(Date(M.span[2]))")
    println("  band     | profiles |  obs T     ΔT  rms T |  obs S      ΔS   rms S")
    for lo in -70.0:5.0:-50.0
        s = [p for p in use if lo <= obs.lat[p] < lo + 5]
        isempty(s) && continue
        @printf("  %2.0f-%2.0fS  | %8d | %6.2f %+6.2f %6.2f | %6.3f %+7.3f %7.3f\n", -lo, -lo - 5, length(s),
                mean(obs.T[s]), mean(dT[s]), sqrt(mean(abs2, dT[s])), mean(obs.S[s]), mean(dS[s]), sqrt(mean(abs2, dS[s])))
    end

    mkpath(OUTDIR)
    land = [wet[i, j] ? NaN : 1.0 for i in eachindex(λ), j in eachindex(φ)]
    rows = [(SEASONS[s], [p for p in use if season(month(obs.time[p])) == s]) for s in 1:4]
    push!(rows, ("all", use))
    fig = Figure(size = (1300, 300 * length(rows) + 60), fontsize = 12)
    Label(fig[0, 1:4], "$(M.run) − Spira profiles, surface: mean in $(BIN[1])°×$(BIN[2])° boxes (≥ $SURF_MIN profiles), " *
          "$(Date(M.span[1])) to $(Date(M.span[2]))"; font = :bold)
    for (r, (name, ps)) in enumerate(rows), (c, (v, Δ, lim, unit)) in enumerate((("T", dT, LIM[1], "°C"), ("S", dS, LIM[2], "g/kg")))
        ax = Axis(fig[r, 2c - 1]; title = "$name  Δ$v  ($(length(ps)) profiles)", aspect = DataAspect(),
                  limits = (BOX[1], BOX[2], BOX[3], BOX[4]))
        heatmap!(ax, λ, φ, land; colormap = [:gray70, :gray70], colorrange = (0, 2))
        x, y, z, _ = binned(ps, Δ)
        sc = scatter!(ax, x, y; color = z, colormap = :balance, colorrange = (-lim, lim), marker = :rect,
                      markersize = 9, strokewidth = 0.3, strokecolor = :gray30)
        Colorbar(fig[r, 2c], sc; label = unit, height = Relative(0.8))
    end
    out = joinpath(OUTDIR, "spira_surface_map_$(M.run).png")
    save(out, fig)
    @info "wrote $out"
    return use, dT, dS
end

RESULTS = [compare_run(M) for M in METAS]

# ── several runs: side by side on the profiles every run pairs ──────────────────────────────────
if length(METAS) > 1
    both = reduce(intersect, [r[1] for r in RESULTS])
    println("\nSIDE BY SIDE on the $(length(both)) profiles every run pairs: mean model - obs (rms)")
    @printf("  %-8s %8s |", "band", "profiles")
    for M in METAS; @printf(" %22s", "ΔT " * M.run); end
    print(" |")
    for M in METAS; @printf(" %24s", "ΔS " * M.run); end
    println()
    for lo in vcat(-70.0:5.0:-50.0, [NaN])
        s = isnan(lo) ? both : [p for p in both if lo <= obs.lat[p] < lo + 5]
        isempty(s) && continue
        @printf("  %-8s %8d |", isnan(lo) ? "all" : @sprintf("%2.0f-%2.0fS", -lo, -lo - 5), length(s))
        for r in RESULTS; @printf("        %+6.2f (%5.2f)", mean(r[2][s]), sqrt(mean(abs2, r[2][s]))); end
        print(" |")
        for r in RESULTS; @printf("        %+7.3f (%6.3f)", mean(r[3][s]), sqrt(mean(abs2, r[3][s]))); end
        println()
    end
end
