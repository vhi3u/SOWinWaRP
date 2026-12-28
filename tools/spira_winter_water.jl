# ==============================================================================================
# spira_winter_water.jl -- Winter Water core depth and thickness: the Spira et al. (2024) profiles against a run (and
# B-SOSE), every one put through Spira's OWN algorithm (tools/spira_ww.jl, ported from their code), over 90-150E 70-45S.
#
#     julia --project=. tools/spira_winter_water.jl cpl_mitopen
#     julia --project=. tools/spira_winter_water.jl                 # the observed climatology alone
#
# THE SAME CRITERIA ON EVERY SIDE. Each source is put on Spira's 10:2:400 dbar levels and then through the identical
# smoothing (Gaussian, 8 dbar), MLD (their calc_mlp), deep-mixing removal and WW_ML / WW_SS detection:
#   obs     the profile's own CT and SA (ctemp, asal in qc_profile_ds_2dbar.nc)
#   run     the run's 30-day mean (_eke.nc) holding the profile's time, at its nearest wet cell, linearly
#           interpolated to the 2 dbar levels; cut at the profile's deepest valid level, so a short profile and its
#           model column see the same depth range
#   B-SOSE  its 5-day record holding the profile's time (the nearest it gets to an instant), the same way; θ is
#           taken as CT and SP x 35.16504/35 as SA (both well inside the algorithm's tolerances)
# A profile is an instant; the run's 30-day mean and B-SOSE's 5-day record are averages, which smooth inversions and
# mixed-layer bases. Read obs vs B-SOSE 5-day for what an average costs, and run vs B-SOSE for the model.
#
# SEASONS are Spira's, from the sea-ice cycle: summer JFM, autumn AMJ, winter JAS, spring OND.
#
# PRINTS
#   A  the observed climatology, CLIM_YEARS (default 2004-2021, all the file holds), by season and latitude band:
#      profiles analysed, % WW_ML, % WW_SS, % removed as deep mixing, core depth and thickness (mean ± sd, median), with
#      Spira's circumpolar seasonal means beside them
#   B  the run's span, the SAME profiles for every source: the same numbers for obs, B-SOSE 5-day and the run, then
#      the paired difference (source - obs) of core depth and thickness over profiles where both have WW
# WRITES (OUTDIR, default plots/)
#   spira_ww_<RUN>_cycle.png   monthly mean core depth and thickness by band: obs climatology (IQR shaded), obs in the
#                              run's span, B-SOSE 5-day, the run
#   spira_ww_<RUN>_hist.png    their distributions by season, obs / B-SOSE / run over the run's span
#
# ENV  DIR (run files, .), OUTDIR (plots), BSOSE_DIR (PACE data), CLIM_YEARS (2004:2021), TRIM (0.67 deg: profiles this
#      close to the W, E or N open side are left out, the nest's relaxation band), BANDS (-70,-65,-60,-55,-50,-45),
#      SPIRA_MLD (code | paper, tools/spira_ww.jl)
# LOGIN-NODE SAFE: NCDatasets only; B-SOSE and the run one record at a time, their box only.
# ==============================================================================================

@isdefined(run_file) || include(joinpath(@__DIR__, "..", "src", "run_registry.jl"))
using NCDatasets, CairoMakie, Dates, Printf, Statistics
ENV["HDF5_USE_FILE_LOCKING"] = "FALSE"
include(joinpath(@__DIR__, "..", "src", "data_paths.jl"))   # so_data_path
include(joinpath(@__DIR__, "spira_profiles.jl"))            # read_spira_profiles
include(joinpath(@__DIR__, "spira_ww.jl"))                  # spira_ww, to_spira_levels, SPIRA_PRES
include(joinpath(@__DIR__, "bsose_windows.jl"))             # bsose_path, bsose_data_var
include(joinpath(@__DIR__, "model_grid.jl"))                # file_levels, file_kbot

const RUN        = isempty(ARGS) ? get(ENV, "RUN", "") : ARGS[1]
const DIR        = get(ENV, "DIR", ".")
const OUTDIR     = get(ENV, "OUTDIR", "plots")
const BSOSE_DIR  = get(ENV, "BSOSE_DIR", "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
const SPIRA      = joinpath(so_data_path("spira-hydrographic"), "qc_profile_ds_2dbar.nc")
const CLIM_YEARS = eval(Meta.parse(get(ENV, "CLIM_YEARS", "2004:2021")))
const TRIM       = parse(Float64, get(ENV, "TRIM", "0.67"))
const EDGES      = parse.(Float64, split(get(ENV, "BANDS", "-70,-65,-60,-55,-50,-45"), ','))
const BOX        = (90.0, 150.0, EDGES[1], EDGES[end])
const ZREAD      = 400.0                                     # m: model / B-SOSE read to the first level below this
const SEASONS    = ("summer JFM", "autumn AMJ", "winter JAS", "spring OND")
spira_season(m) = (m - 1) ÷ 3 + 1
# Spira et al. (2024) section 3.1.3, circumpolar seasonal means (m): core depth, thickness
const SPIRA_PAPER = Dict(1 => ((98, 44), (82, 23)), 2 => ((NaN, NaN), (72, 20)),
                         3 => ((70, 32), (105, 30)), 4 => ((88, 42), (93, 22)))

f64(A) = Float64.(coalesce.(A, NaN))
band_of(y) = findfirst(b -> EDGES[b] <= y < EDGES[b+1], 1:length(EDGES)-1)
band_name(b) = b === nothing ? "all" : @sprintf("%.0f-%.0fS", -EDGES[b], -EDGES[b+1])
const NONE = spira_result(:na)

# ── statistics ───────────────────────────────────────────────────────────────────────────────────────────────────────
iswW(w) = w.kind === :ML || w.kind === :SS
analysed(w) = w.kind in (:ML, :SS, :none, :deepmix)
msd(v) = isempty(v) ? (NaN, NaN, NaN) : (mean(v), length(v) > 1 ? std(v) : 0.0, median(v))
function summary(W, sel)
    a = [p for p in sel if analysed(W[p])]
    n = length(a)
    pct(k) = n == 0 ? NaN : 100 * count(p -> W[p].kind === k, a) / n
    ww = [p for p in a if iswW(W[p])]
    return (; n, ml = pct(:ML), ss = pct(:SS), deep = pct(:deepmix),
            core = msd([W[p].core for p in ww]), thick = msd([W[p].thickness for p in ww]))
end
function paired(W, O, sel)
    s = [p for p in sel if iswW(W[p]) && iswW(O[p])]
    isempty(s) && return (0, NaN, NaN)
    return (length(s), mean(W[p].core - O[p].core for p in s), mean(W[p].thickness - O[p].thickness for p in s))
end
fm(x) = isfinite(x) ? @sprintf("%5.0f", x) : "   --"
fms(t) = isfinite(t[1]) ? @sprintf("%4.0f±%-3.0f %4.0f", t...) : "   --         "

# ── the run: 30-day records, levels, floor ───────────────────────────────────────────────────────────────────────────
function run_columns!(R, P, keep)
    path = run_file(RUN, "eke"; dir = DIR)
    isfile(path) || error("$path not found: the run's 30-day full-depth T, S are what this compares")
    ds = NCDataset(path)
    λ, φ = f64(ds["λ_caa"][:]), f64(ds["φ_aca"][:])
    zc, zf, _ = file_levels(ds); kbot = file_kbot(ds, zc, zf)[1]; Nz = length(zc)
    start = DateTime(string(ds.attrib["start_date"]))
    win = haskey(ds.attrib, "averaging_window_seconds") ? Float64(ds.attrib["averaging_window_seconds"]) : 30 * 86400.0
    tend = f64(ds["time"][:]); keepn = findall(t -> t >= 0.99win, tend)
    wins = [(start + Millisecond(round(Int, 1000 * (tend[n] - win))), start + Millisecond(round(Int, 1000 * tend[n])), n) for n in keepn]
    lo = something(findlast(k -> -zc[k] > ZREAD, 1:Nz), 1)            # bottom-up: the first level below 400 m
    zs = reverse(-zc[lo:Nz])                                           # surface first, positive down
    for (q, (w0, w1, n)) in enumerate(wins)
        ps = [p for p in keep if w0 < P.time[p] <= w1]; isempty(ps) && continue
        T = f64(ds["T"][:, :, lo:Nz, n]); S = f64(ds["S"][:, :, lo:Nz, n])
        for p in ps
            i = argmin(abs.(λ .- P.lon[p])); j = argmin(abs.(φ .- P.lat[p]))
            kb0 = kbot[i, j]; kb0 === nothing && continue
            nk = Nz - max(kb0, lo) + 1                                  # wet levels from the surface, within the read
            t = reverse(T[i, j, :]); s = reverse(S[i, j, :])
            R[p] = spira_ww(to_spira_levels(t, zs, nk; pdeep = P.pdeep[p]), to_spira_levels(s, zs, nk; pdeep = P.pdeep[p]))
        end
        @info @sprintf("  %s: window %d of %d, %d profiles", RUN, q, length(wins), length(ps))
    end
    close(ds)
    return (wins[1][1], wins[end][2])
end

# ── B-SOSE 5-day ─────────────────────────────────────────────────────────────────────────────────────────────────────
function bsose_columns!(B, P, keep, span)
    tp0 = bsose_path(BSOSE_DIR, "Theta"); isempty(tp0) && error("no Theta_bsoseI156_2013to2024_monthly.nc in $BSOSE_DIR")
    xc, yc, zs = NCDataset(tp0) do ds
        x = f64(ds["XC"][:]); y = f64(ds["YC"][:])
        x = ndims(x) == 1 ? x : x[:, 1]; y = ndims(y) == 1 ? y : y[1, :]
        # level centres, positive down: RC if the file has it, else midway between the RF faces (as compare_spira_mld)
        rf = haskey(ds, "RF") ? f64(ds["RF"][:]) : [0.0; -cumsum(f64(ds[haskey(ds, "drF") ? "drF" : "DRF"][:]))]
        rc = haskey(ds, "RC") ? f64(ds["RC"][:]) : (rf[1:end-1] .+ rf[2:end]) ./ 2
        x, y, -rc
    end
    nk = something(findfirst(>(ZREAD), zs), length(zs))                # the first level below 400 m
    ir = findfirst(>=(BOX[1] - 0.5), xc):findlast(<=(BOX[2] + 0.5), xc)
    jr = findfirst(>=(BOX[3] - 0.5), yc):findlast(<=(BOX[4] + 0.5), yc)
    groups = Dict{Tuple{String, String, Int}, Vector{Int}}()
    for y in year(span[1]):year(span[2])
        tp, sp = bsose_path(BSOSE_DIR, "Theta", y), bsose_path(BSOSE_DIR, "Salt", y)
        (isempty(tp) || isempty(sp)) && (@warn "no B-SOSE 5-day Theta/Salt for $y: those profiles have no B-SOSE"; continue)
        st = NCDataset(ds -> DateTime.(ds["time"][:]), tp)
        for p in keep
            (span[1] < P.time[p] <= span[2] && year(P.time[p]) == y) || continue
            n = findfirst(s -> s - Day(5) < P.time[p] <= s, st); n === nothing && continue
            push!(get!(groups, (tp, sp, n), Int[]), p)
        end
    end
    tlast = time()
    for (q, ((tp, sp, n), ps)) in enumerate(groups)
        Tb = NCDataset(ds -> f64(ds[bsose_data_var(ds, ("THETA", "Theta"), tp)][ir, jr, 1:nk, n]), tp)
        Sb = NCDataset(ds -> f64(ds[bsose_data_var(ds, ("SALT", "Salt"), sp)][ir, jr, 1:nk, n]), sp)
        for p in ps
            i = argmin(abs.(xc[ir] .- P.lon[p])); j = argmin(abs.(yc[jr] .- P.lat[p]))
            s = Sb[i, j, :]
            kb = something(findlast(x -> x != 0 && isfinite(x), s), 0)
            kb >= 2 || continue
            B[p] = spira_ww(to_spira_levels(Tb[i, j, :], zs, kb; pdeep = P.pdeep[p]),
                            to_spira_levels(s .* (35.16504 / 35), zs, kb; pdeep = P.pdeep[p]))
        end
        time() - tlast > 60 && (@info "  B-SOSE: record $q of $(length(groups))"; tlast = time())
    end
end

function main()
    mkpath(OUTDIR)
    P0 = read_spira_profiles(SPIRA; box = BOX, years = CLIM_YEARS, pmin = 10, pmax = 400,
                             tnames = ("ctemp", "temp"), snames = ("asal", "psal"))
    P0.pres == SPIRA_PRES || error("the file's 10-400 dbar levels are not 10:2:400 (got $(length(P0.pres)) from $(P0.pres[1]))")
    P0.tv == "ctemp" || @warn "no ctemp in the file: $(P0.tv) taken as CT"
    sa = P0.sv == "psal" ? P0.S .* (35.16504 / 35) : P0.S
    np = length(P0.lat)
    lastvalid(p) = findlast(k -> isfinite(P0.T[k, p]) && isfinite(sa[k, p]), eachindex(SPIRA_PRES))
    pdeep = [(k = lastvalid(p); k === nothing ? -Inf : SPIRA_PRES[k]) for p in 1:np]
    P = merge(P0, (; pdeep))
    nearside(x, y) = x - BOX[1] < TRIM || BOX[2] - x < TRIM || BOX[4] - y < TRIM
    keep = [p for p in 1:np if !nearside(P.lon[p], P.lat[p])]
    @info "$(length(keep)) of $np profiles kept (not within $(TRIM)° of the W, E or N side)"

    O = [spira_ww(P.T[:, p], sa[:, p]) for p in 1:np]
    @info @sprintf("obs: %d WW_ML, %d WW_SS, %d none, %d deep mixing, %d dry",
                   (count(w -> w.kind === k, O[keep]) for k in (:ML, :SS, :none, :deepmix, :dry))...)
    band = [band_of(P.lat[p]) for p in 1:np]
    seas = [spira_season(month(P.time[p])) for p in 1:np]

    bar = "="^118
    println("\n", bar)
    println("WINTER WATER, Spira et al.'s algorithm (their code, tools/spira_ww.jl; MLD as $(SPIRA_MLD)), 90-150E $(-EDGES[end])-$(-EDGES[1])S, ",
            "$(TRIM)° from the open sides left out. Depths in dbar; core and thickness mean±sd median over WW profiles")
    println(bar)
    println("\n  A. OBSERVED CLIMATOLOGY $(first(CLIM_YEARS))-$(last(CLIM_YEARS))  (Spira circumpolar seasonal means: core | thickness)")
    @printf("  %-9s %-11s | %7s %5s %5s %5s | %-14s | %-14s\n", "band", "season", "profiles", "%ML", "%SS", "%deep", "core", "thickness")
    for s in 1:4, b in [collect(1:length(EDGES)-1); nothing]
        sel = [p for p in keep if seas[p] == s && (b === nothing || band[p] == b)]
        r = summary(O, sel); r.n == 0 && continue
        ref = b === nothing ? @sprintf("   paper: %s | %s", isnan(SPIRA_PAPER[s][1][1]) ? "--" : @sprintf("%.0f±%.0f", SPIRA_PAPER[s][1]...),
                                       @sprintf("%.0f±%.0f", SPIRA_PAPER[s][2]...)) : ""
        @printf("  %-9s %-11s | %7d %5s %5s %5s | %s | %s%s\n", band_name(b), SEASONS[s], r.n, fm(r.ml), fm(r.ss), fm(r.deep),
                fms(r.core), fms(r.thick), ref)
    end
    flush(stdout)

    isempty(RUN) && return cycle_figure(P, O, nothing, nothing, keep, band, nothing)

    R = fill(NONE, np); Bs = fill(NONE, np)
    span = run_columns!(R, P, keep)
    bsose_columns!(Bs, P, keep, span)
    inspan = [p for p in keep if span[1] < P.time[p] <= span[2]]
    @info "$(length(inspan)) profiles in the run's span $(Date(span[1])) to $(Date(span[2])); run sampled at $(count(p -> R[p].kind !== :na, inspan)), B-SOSE at $(count(p -> Bs[p].kind !== :na, inspan))"

    println("\n  B. $(Date(span[1])) to $(Date(span[2])): THE SAME PROFILES, obs / B-SOSE 5-day / $RUN 30-day mean")
    println("     (only profiles every source could sample and Spira's algorithm could analyse in the obs (not dry); Δ = source - obs, paired over profiles where both have WW)")
    @printf("  %-9s %-11s %-7s | %6s %5s %5s %5s | %-14s | %-14s | %5s %6s %6s\n", "band", "season", "source", "n", "%ML", "%SS",
            "%deep", "core", "thickness", "pairs", "Δcore", "Δthick")
    for s in 1:4, b in [collect(1:length(EDGES)-1); nothing]
        sel = [p for p in inspan if seas[p] == s && (b === nothing || band[p] == b) && R[p].kind !== :na && Bs[p].kind !== :na && analysed(O[p])]
        isempty(sel) && continue
        for (nm, W) in (("obs", O), ("B-SOSE", Bs), (RUN, R))
            r = summary(W, sel)
            pr = W === O ? (0, NaN, NaN) : paired(W, O, sel)
            @printf("  %-9s %-11s %-7s | %6d %5s %5s %5s | %s | %s | %5s %6s %6s\n", band_name(b), SEASONS[s], first(nm, 7), r.n,
                    fm(r.ml), fm(r.ss), fm(r.deep), fms(r.core), fms(r.thick), W === O ? "" : string(pr[1]),
                    W === O ? "" : fm(pr[2]), W === O ? "" : fm(pr[3]))
        end
        println()
    end
    flush(stdout)
    cycle_figure(P, O, Bs, R, keep, band, span)
    hist_figure(O, Bs, R, inspan, seas)
end

# ── figures ──────────────────────────────────────────────────────────────────────────────────────────────────────────
function cycle_figure(P, O, Bs, R, keep, band, span)
    bands = [b for b in 1:length(EDGES)-1 if any(p -> band[p] == b, keep)]
    fig = Figure(size = (1100, 230 * length(bands) + 80), fontsize = 12)
    Label(fig[0, 1:2], "Winter Water, Spira et al.'s algorithm: monthly mean over WW profiles" *
                       (span === nothing ? "" : ", $(Date(span[1])) to $(Date(span[2]))"); font = :bold)
    mo(p) = month(P.time[p])
    for (r, b) in enumerate(bands), (c, (f, lab)) in enumerate(((w -> w.core, "core depth (dbar)"), (w -> w.thickness, "thickness (dbar)")))
        ax = Axis(fig[r, c]; title = "$(band_name(b)) $lab", xticks = (1:12, [monthabbr(m) for m in 1:12]), yreversed = c == 1)
        q(v, a) = isempty(v) ? NaN : quantile(v, a)
        clim = [[f(O[p]) for p in keep if band[p] == b && mo(p) == m && iswW(O[p])] for m in 1:12]
        band!(ax, 1:12, [q(v, 0.25) for v in clim], [q(v, 0.75) for v in clim]; color = (:gray, 0.3))
        lines!(ax, 1:12, [isempty(v) ? NaN : mean(v) for v in clim]; color = :gray40, label = "obs $(first(CLIM_YEARS))-$(last(CLIM_YEARS))")
        if span !== nothing
            ins(p) = span[1] < P.time[p] <= span[2]
            for (W, lab2, col, mk) in ((O, "obs, run span", :black, :circle), (Bs, "B-SOSE 5-day", :darkorange, :rect), (R, RUN, :crimson, :diamond))
                y = [begin
                         v = [f(W[p]) for p in keep if band[p] == b && mo(p) == m && ins(p) && iswW(W[p]) && R[p].kind !== :na && Bs[p].kind !== :na && analysed(O[p])]
                         length(v) < 3 ? NaN : mean(v)
                     end for m in 1:12]
                scatterlines!(ax, 1:12, y; color = col, marker = mk, markersize = 7, label = lab2)
            end
        end
        r == 1 && c == 1 && axislegend(ax; position = :lb, labelsize = 9, backgroundcolor = (:white, 0.8))
    end
    out = joinpath(OUTDIR, isempty(RUN) ? "spira_ww_obs_cycle.png" : "spira_ww_$(RUN)_cycle.png")
    save(out, fig); @info "wrote $out"
end

function hist_figure(O, Bs, R, inspan, seas)
    fig = Figure(size = (1100, 900), fontsize = 12)
    Label(fig[0, 1:2], "Winter Water distributions over the run's span, the same profiles (Spira's algorithm)"; font = :bold)
    edges = 0:10:300
    for s in 1:4, (c, (f, lab)) in enumerate(((w -> w.core, "core depth (dbar)"), (w -> w.thickness, "thickness (dbar)")))
        ax = Axis(fig[s, c]; title = "$(SEASONS[s]): $lab", ylabel = "fraction of WW profiles")
        sel = [p for p in inspan if seas[p] == s && R[p].kind !== :na && Bs[p].kind !== :na && analysed(O[p])]
        for (W, nm, col) in ((O, "obs", :black), (Bs, "B-SOSE 5-day", :darkorange), (R, RUN, :crimson))
            v = [f(W[p]) for p in sel if iswW(W[p])]
            isempty(v) && continue
            h = [count(x -> e <= x < e + step(edges), v) / length(v) for e in edges[1:end-1]]
            stairs!(ax, collect(edges[1:end-1]), h; step = :post, color = col, label = "$nm ($(length(v)))")
        end
        axislegend(ax; position = :rt, labelsize = 9)
    end
    out = joinpath(OUTDIR, "spira_ww_$(RUN)_hist.png")
    save(out, fig); @info "wrote $out"
end

main()
