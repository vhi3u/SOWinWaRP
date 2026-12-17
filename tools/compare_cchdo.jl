# ==============================================================================================
# compare_cchdo.jl -- a CCHDO CTD cruise against B-SOSE and runs: each cast at its nearest wet cell, by region and
# layer, mixed layer, mean profiles and T-S. Default cruise: NBP1503 (N.B. Palmer, 24 Mar - May 2015, 41 casts at
# 63.6-65.7S, 117-133E, the Wilkes/Adelie Land shelf and slope).
#
#     julia --project=. tools/compare_cchdo.jl cpl_turn17_ne6e6                  # NBP1503 against B-SOSE and the run
#     CTD=/path/09AR20110104_ctd.nc julia --project=. tools/compare_cchdo.jl     # another cruise, B-SOSE only
#
# DATA. A CCHDO CF netCDF CTD file (*_ctd.nc): pressure, ctd_temperature (in situ, ITS-90), ctd_salinity (PSS-78),
# with WOCE flags 2 and 6 kept where the file has *_qc (NBP1503 has none), range checks always, casts with fewer than
# 20 good levels dropped, casts outside 90-150E, 70-45S dropped (NBP1503's Hobart transit cast). Pressure to depth:
# UNESCO (Fofonoff & Millard 1983). Each cast goes onto B-SOSE's level centres by linear interpolation between its own
# levels, never below its deepest; its shallowest value is carried to the surface if within TOPGAP m of it.
# T is IN SITU against the models' potential T: under 0.03 °C above 1000 m in this water (hence ZMAX 1000).
#
# MODELS, each at the cast's nearest WET cell (within SEARCH cells, else dropped for that model):
#   B-SOSE monthly   the calendar month holding the cast (Theta/Salt_bsoseI156_2013to2024_monthly.nc)
#   B-SOSE 5-day     the 5-day record holding the cast, if Theta/Salt_bsoseI156_<year>_5day.nc are in BSOSE_DIR
#   each RUN         its 30-day mean (_eke.nc) holding the cast, interpolated onto B-SOSE's levels
# A cast is an instant and the models are means. Every table column uses the SAME levels of the same casts.
# REGION by B-SOSE's depth at the cast's cell: shelf < ISOBATHS[1], slope < ISOBATHS[2], deep beyond.
#
# PRINTS: the casts (date, position, depths, region); per region and layer, mean obs and mean (model - obs) for T and
# S; per cast, 0-200 m ΔT and ΔS and the mixed layer (tools/mld.jl, 0.03 kg/m³ from 10 m) of obs and each model.
# WRITES OUTDIR/cchdo_<EXPOCODE>_profiles.png (mean T and S profiles per region), _ts.png (T-S per region, σ0 lines),
# _casts.png (0-200 m ΔT and ΔS per cast against longitude).
# ENV: CTD (default BSOSE_DIR/hydrographic/320620150324_ctd.nc), BSOSE_DIR (PACE data dir), DIR (run files, .),
#      OUTDIR (plots), ZMAX (1000), ISOBATHS (1000,3000), LAYERS (0,50,200,500,1000), TOPGAP (20), SEARCH (2)
# ==============================================================================================

@isdefined(run_file) || include(joinpath(@__DIR__, "..", "src", "run_registry.jl"))   # run_file: output/<run>/
using NCDatasets, CairoMakie, Dates, Printf, Statistics

ENV["HDF5_USE_FILE_LOCKING"] = "FALSE"
include(joinpath(@__DIR__, "mld.jl"))           # mld, rho_theta
include(joinpath(@__DIR__, "bsose_windows.jl")) # bsose_path, bsose_data_var
include(joinpath(@__DIR__, "model_grid.jl"))    # file_levels, file_kbot

const RUNS      = copy(ARGS)
const BSOSE_DIR = get(ENV, "BSOSE_DIR", "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
const CTD       = get(ENV, "CTD", joinpath(BSOSE_DIR, "hydrographic", "320620150324_ctd.nc"))
const DIR       = get(ENV, "DIR", ".")
const OUTDIR    = get(ENV, "OUTDIR", "plots")
const ZMAX      = parse(Float64, get(ENV, "ZMAX", "1000"))
const ISOBATHS  = parse.(Float64, split(get(ENV, "ISOBATHS", "1000,3000"), ','))
const LAYERS    = parse.(Float64, split(get(ENV, "LAYERS", "0,50,200,500,1000"), ','))
const TOPGAP    = parse(Float64, get(ENV, "TOPGAP", "20"))
const SEARCH    = parse(Int, get(ENV, "SEARCH", "2"))
const BOX       = (90.0, 150.0, -70.0, -45.0)
const GOOD_QC   = (2, 6)
const REGIONS   = ("shelf", "slope", "deep")

f64(A) = Float64.(coalesce.(A, NaN))

# ── the cruise ──────────────────────────────────────────────────────────────────────────────────
"Depth (m, positive down) from pressure (dbar), UNESCO (Fofonoff & Millard 1983)."
function depth_from_pressure(p, lat)
    x  = sind(lat)^2
    gr = 9.780318 * (1.0 + (5.2788e-3 + 2.36e-5 * x) * x) + 1.092e-6 * p
    return ((((-1.82e-15 * p + 2.279e-10) * p - 2.2512e-5) * p + 9.72659) * p) / gr
end

function read_ctd(path)
    isfile(path) || error("$path not found: copy the CCHDO file there (e.g. from the old SOWinWaRP data/hydrographic/) or set CTD")
    NCDataset(path) do ds
        lat, lon, tim = f64(ds["latitude"][:]), f64(ds["longitude"][:]), ds["time"][:]
        P, T, S = ds["pressure"][:, :], ds["ctd_temperature"][:, :], ds["ctd_salinity"][:, :]
        Tq = haskey(ds, "ctd_temperature_qc") ? ds["ctd_temperature_qc"][:, :] : nothing
        Sq = haskey(ds, "ctd_salinity_qc") ? ds["ctd_salinity_qc"][:, :] : nothing
        expo = strip(join(ds["expocode"][:, 1]))
        casts = []
        for j in eachindex(lat)
            (BOX[1] <= mod(lon[j], 360) <= BOX[2] && BOX[3] <= lat[j] <= BOX[4]) || continue
            z, t, s = Float64[], Float64[], Float64[]
            for k in axes(P, 1)
                (ismissing(P[k, j]) || ismissing(T[k, j]) || ismissing(S[k, j])) && continue
                if Tq !== nothing && Sq !== nothing
                    (ismissing(Tq[k, j]) || !(Int(Tq[k, j]) in GOOD_QC)) && continue
                    (ismissing(Sq[k, j]) || !(Int(Sq[k, j]) in GOOD_QC)) && continue
                end
                (-3 <= T[k, j] <= 40 && 2 <= S[k, j] <= 42) || continue
                push!(z, depth_from_pressure(Float64(P[k, j]), lat[j])); push!(t, T[k, j]); push!(s, S[k, j])
            end
            length(z) < 20 && continue
            o = sortperm(z)
            push!(casts, (; lon = mod(lon[j], 360), lat = lat[j], time = DateTime(tim[j]), z = z[o], T = t[o], S = s[o]))
        end
        @info "$(basename(path)): expocode $expo, $(length(casts)) casts in 90-150E 70-45S (of $(length(lat)))"
        return casts, expo
    end
end

"Linear interpolation of (z, y) at zq, no extrapolation except up to TOPGAP above the shallowest level."
function onto(z, y, zq)
    out = fill(NaN, length(zq))
    for (k, q) in enumerate(zq)
        if q < z[1]
            z[1] - q <= TOPGAP && (out[k] = y[1])
        elseif q <= z[end]
            i = searchsortedfirst(z, q)
            out[k] = z[i] == q ? y[i] : y[i-1] + (y[i] - y[i-1]) * (q - z[i-1]) / (z[i] - z[i-1])
        end
    end
    return out
end

"MLD of a top-down column on depths zd (positive), wet to its last finite value."
function col_mld(T, S, zd)
    kb = findlast(k -> isfinite(T[k]) && isfinite(S[k]), eachindex(zd))
    kb === nothing && return NaN
    return mld(reverse(T[1:kb]), reverse(S[1:kb]), -reverse(zd[1:kb]), 1)
end

"The wet cell nearest (x, y) within SEARCH cells of the nearest one; `iswet(i, j)`; nothing if none."
function nearest_wet(xs, ys, x, y, iswet)
    i0, j0 = argmin(abs.(xs .- x)), argmin(abs.(ys .- y))
    best, bd = nothing, Inf
    for i in max(1, i0 - SEARCH):min(length(xs), i0 + SEARCH), j in max(1, j0 - SEARCH):min(length(ys), j0 + SEARCH)
        iswet(i, j) || continue
        d = ((xs[i] - x) * cosd(y))^2 + (ys[j] - y)^2
        d < bd && (best = (i, j); bd = d)
    end
    return best
end

casts, EXPO = read_ctd(CTD)
nc = length(casts)
nc == 0 && error("no casts in the box")

# ── B-SOSE grid and levels ──────────────────────────────────────────────────────────────────────
mT, mS = bsose_path(BSOSE_DIR, "Theta"), bsose_path(BSOSE_DIR, "Salt")
(isempty(mT) || isempty(mS)) && error("no Theta/Salt_bsoseI156_2013to2024_monthly.nc in $BSOSE_DIR")
XC, YC, RF = NCDataset(mT) do ds
    xc = f64(ds["XC"][:]); yc = f64(ds["YC"][:])
    (ndims(xc) == 1 ? xc : xc[:, 1]), (ndims(yc) == 1 ? yc : yc[1, :]),
    (haskey(ds, "RF") ? f64(ds["RF"][:]) : [0.0; -cumsum(f64(ds[haskey(ds, "drF") ? "drF" : "DRF"][:]))])
end
const NK = something(findlast(k -> -RF[k] < ZMAX, 1:length(RF)-1), 1)       # levels whose top is above ZMAX
const ZB = [-(RF[k] + RF[k+1]) / 2 for k in 1:NK]                            # centres, positive down, top first
JR = findfirst(>=(minimum(c.lat for c in casts) - 1), YC):findlast(<=(maximum(c.lat for c in casts) + 1), YC)
obsZ = [onto(c.z, c.T, ZB) for c in casts], [onto(c.z, c.S, ZB) for c in casts]

# ── B-SOSE: monthly, and 5-day if present; full depth for the region ─────────────────────────────
tvar(ds, p) = bsose_data_var(ds, ("THETA", "Theta"), p); svar(ds, p) = bsose_data_var(ds, ("SALT", "Salt"), p)
"Per cast (T column, S column, B-SOSE depth) from the record of `rec(cast)` = (tpath, spath, n) or nothing."
function bsose_columns(rec)
    cols = Vector{Any}(nothing, nc)
    groups = Dict{Tuple{String,String,Int}, Vector{Int}}()
    for c in 1:nc
        r = rec(casts[c]); r === nothing || push!(get!(groups, r, Int[]), c)
    end
    for ((tp, sp, n), cs) in groups
        Tb = NCDataset(ds -> f64(ds[tvar(ds, tp)][:, JR, :, n]), tp)
        Sb = NCDataset(ds -> f64(ds[svar(ds, sp)][:, JR, :, n]), sp)
        for c in cs
            ij = nearest_wet(XC, YC[JR], casts[c].lon, casts[c].lat, (i, j) -> Sb[i, j, 1] != 0 && isfinite(Sb[i, j, 1]))
            ij === nothing && continue
            i, j = ij
            kb = findlast(s -> s != 0 && isfinite(s), Sb[i, j, :])
            Tc, Sc = fill(NaN, NK), fill(NaN, NK)
            for k in 1:min(kb, NK); Tc[k] = Tb[i, j, k]; Sc[k] = Sb[i, j, k]; end
            cols[c] = (Tc, Sc, -RF[kb+1])
        end
    end
    return cols
end
mstamp = NCDataset(ds -> DateTime.(ds["time"][:]), mT)
mkey = [(year(s - Day(14)), month(s - Day(14))) for s in mstamp]                # monthly stamps are month ends
bmon = bsose_columns(c -> (n = findfirst(==((year(c.time), month(c.time))), mkey); n === nothing ? nothing : (mT, mS, n)))
MODELS = Any[("B-SOSE monthly", bmon)]
let yrs = unique(year(c.time) for c in casts)
    paths = Dict(y => (bsose_path(BSOSE_DIR, "Theta", y), bsose_path(BSOSE_DIR, "Salt", y)) for y in yrs)
    if all(y -> !isempty(paths[y][1]) && !isempty(paths[y][2]), yrs)
        stamps = Dict(y => NCDataset(ds -> DateTime.(ds["time"][:]), paths[y][1]) for y in yrs)
        b5 = bsose_columns(c -> (st = stamps[year(c.time)]; n = findfirst(s -> s - Day(5) < c.time <= s, st);
                                 n === nothing ? nothing : (paths[year(c.time)]..., n)))
        push!(MODELS, ("B-SOSE 5-day", b5))
    else
        @warn "no 5-day Theta/Salt for $(join(yrs, ", ")) in $BSOSE_DIR: B-SOSE monthly only"
    end
end
# B-SOSE's depth at each cast decides its region
region = [bmon[c] === nothing ? 0 : (d = bmon[c][3]; d < ISOBATHS[1] ? 1 : d < ISOBATHS[2] ? 2 : 3) for c in 1:nc]

# ── runs: the 30-day window holding each cast ──────────────────────────────────────────────────
for run in RUNS
    path = run_file(run, "eke"; dir = DIR)
    isfile(path) || (@warn "no $path: $run skipped"; continue)
    rcols = Vector{Any}(nothing, nc)
    NCDataset(path) do eke
        λ, φ = f64(eke["λ_caa"][:]), f64(eke["φ_aca"][:])
        zc, zf, _ = file_levels(eke); kbot = file_kbot(eke, zc, zf)[1]; Nz = length(zc)
        start = DateTime(string(eke.attrib["start_date"]))
        win = haskey(eke.attrib, "averaging_window_seconds") ? Float64(eke.attrib["averaging_window_seconds"]) : 30 * 86400.0
        tend = f64(eke["time"][:])
        zd = -reverse(zc)                                                       # top-down, positive
        for (n, te) in enumerate(tend)
            te < 0.99win && continue
            w0, w1 = start + Millisecond(round(Int, 1000 * (te - win))), start + Millisecond(round(Int, 1000te))
            cs = [c for c in 1:nc if w0 < casts[c].time <= w1]
            isempty(cs) && continue
            Tr, Sr = f64(eke["T"][:, :, :, n]), f64(eke["S"][:, :, :, n])
            for c in cs
                ij = nearest_wet(λ, φ, casts[c].lon, casts[c].lat, (i, j) -> kbot[i, j] !== nothing)
                ij === nothing && continue
                i, j = ij; kb = kbot[i, j]
                Tt, St = reverse(Tr[i, j, kb:Nz]), reverse(Sr[i, j, kb:Nz])     # top-down, wet only
                zw = zd[1:length(Tt)]
                rcols[c] = (onto(zw, Tt, ZB), onto(zw, St, ZB), -zf[kb])
            end
        end
    end
    @info "$run: $(count(!isnothing, rcols)) of $nc casts inside its 30-day windows"
    count(!isnothing, rcols) == 0 && @warn "$run does not cover the cruise ($(Date(casts[1].time))..): left out"
    count(!isnothing, rcols) > 0 && push!(MODELS, (run, rcols))
end
nm = length(MODELS)

# ── tables ─────────────────────────────────────────────────────────────────────────────────────
obsT, obsS = obsZ
fmtv(x, f) = isfinite(x) ? Printf.format(Printf.Format(f), x) : lpad("--", length(Printf.format(Printf.Format(f), 0.0)))
println("\n", "="^110)
println("CCHDO $EXPO against ", join(first.(MODELS), ", "), "   (Δ = model - obs; obs T in situ, models θ)")
println("="^110)
println("\n  cast  date        lon     lat    obs max  B-SOSE depth  region")
for c in 1:nc
    @printf("  %4d  %s  %6.2f  %6.2f  %7.0f  %12s  %s\n", c, Date(casts[c].time), casts[c].lon, casts[c].lat,
            casts[c].z[end], bmon[c] === nothing ? "--" : @sprintf("%.0f", bmon[c][3]), region[c] == 0 ? "--" : REGIONS[region[c]])
end

"Levels in [a, b) where the obs and every model are finite, for cast c: indices into ZB."
common(c, a, b) = [k for k in 1:NK if a <= ZB[k] < b && isfinite(obsT[c][k]) && isfinite(obsS[c][k]) &&
                   all(m -> m[2][c] !== nothing && isfinite(m[2][c][1][k]) && isfinite(m[2][c][2][k]), MODELS)]

println("\n  BY REGION AND LAYER: mean obs, mean Δ per model (same casts and levels in every column)")
@printf("  %-6s %-10s %5s | %7s", "region", "layer (m)", "casts", "obs T")
for m in MODELS; @printf(" %14s", first(m)[1:min(end, 14)]); end
@printf(" | %7s", "obs S")
for m in MODELS; @printf(" %14s", first(m)[1:min(end, 14)]); end
println()
layers = [(LAYERS[i], LAYERS[i+1]) for i in 1:length(LAYERS)-1]
push!(layers, (LAYERS[end], ZMAX + 1))
for r in 1:3, (a, b) in layers
    pts = [(c, k) for c in 1:nc if region[c] == r for k in common(c, a, b)]
    isempty(pts) && continue
    ncs = length(unique(first.(pts)))
    @printf("  %-6s %-10s %5d | %7.3f", REGIONS[r], @sprintf("%.0f-%.0f", a, min(b, ZMAX)), ncs, mean(obsT[c][k] for (c, k) in pts))
    for m in MODELS; @printf(" %+14.3f", mean(m[2][c][1][k] - obsT[c][k] for (c, k) in pts)); end
    @printf(" | %7.3f", mean(obsS[c][k] for (c, k) in pts))
    for m in MODELS; @printf(" %+14.4f", mean(m[2][c][2][k] - obsS[c][k] for (c, k) in pts)); end
    println()
end

println("\n  PER CAST: 0-200 m mean ΔT, ΔS per model (same levels), and the mixed layer (m): obs, then each model")
@printf("  %4s %-6s %7s |", "cast", "region", "lon")
for m in MODELS; @printf(" %21s", first(m)[1:min(end, 21)]); end
@printf(" | %5s", "MLD o")
for m in MODELS; @printf(" %6s", first(m)[1:min(end, 6)]); end
println()
castΔ = [fill(NaN, nc, nm), fill(NaN, nc, nm)]
for c in 1:nc
    ks = common(c, 0, 200)
    @printf("  %4d %-6s %7.2f |", c, region[c] == 0 ? "--" : REGIONS[region[c]], casts[c].lon)
    for (q, m) in enumerate(MODELS)
        if isempty(ks)
            @printf(" %21s", "--")
        else
            castΔ[1][c, q] = mean(m[2][c][1][k] - obsT[c][k] for k in ks); castΔ[2][c, q] = mean(m[2][c][2][k] - obsS[c][k] for k in ks)
            @printf("   %+8.3f %+9.4f", castΔ[1][c, q], castΔ[2][c, q])
        end
    end
    @printf(" | %5s", fmtv(mld(reverse(casts[c].T), reverse(casts[c].S), -reverse(casts[c].z), 1), "%5.0f"))
    for m in MODELS
        @printf(" %6s", m[2][c] === nothing ? "--" : fmtv(col_mld(m[2][c][1], m[2][c][2], ZB), "%6.0f"))
    end
    println()
end
println("  (MLD: tools/mld.jl, $(MLD_DT) kg/m³ from 10 m; obs on its own levels, models on theirs; -- = no crossing or no model)")

# ── figures ────────────────────────────────────────────────────────────────────────────────────
mkpath(OUTDIR)
cols = [:darkorange, :goldenrod, :steelblue, :purple, :seagreen, :firebrick]
regs = [r for r in 1:3 if any(==(r), region)]

"Mean over casts of region r at each level, where the obs and every model are finite."
function mean_profile(r, get)
    out = fill(NaN, NK)
    for k in 1:NK
        cs = [c for c in 1:nc if region[c] == r && k in common(c, 0, ZMAX + 1)]
        isempty(cs) || (out[k] = mean(get(c, k) for c in cs))
    end
    return out
end
fig = Figure(size = (450 * 2, 420 * length(regs) + 60), fontsize = 12)
Label(fig[0, 1:2], "$EXPO: mean profiles by region (same casts and levels), obs black"; font = :bold)
for (row, r) in enumerate(regs), (col, (v, o, i)) in enumerate((("T (°C)", obsT, 1), ("S", obsS, 2)))
    ax = Axis(fig[row, col]; title = "$(REGIONS[r]) $v", ylabel = "depth (m)", yreversed = true)
    lines!(ax, mean_profile(r, (c, k) -> o[c][k]), ZB; color = :black, linewidth = 2.5, label = "obs")
    for (q, m) in enumerate(MODELS)
        lines!(ax, mean_profile(r, (c, k) -> m[2][c][i][k]), ZB; color = cols[q], linewidth = 1.8, label = first(m))
    end
    row == 1 && col == 2 && axislegend(ax; position = :lb, labelsize = 10)
end
save(joinpath(OUTDIR, "cchdo_$(EXPO)_profiles.png"), fig)

fig = Figure(size = (480 * length(regs), 480), fontsize = 12)
Label(fig[0, 1:length(regs)], "$EXPO: T-S, 0-$(Int(ZMAX)) m (grey: σ0, kg/m³ - 1000, TEOS-10 fed T and S as is)"; font = :bold)
for (col, r) in enumerate(regs)
    ax = Axis(fig[1, col]; title = REGIONS[r], xlabel = "S", ylabel = "T (°C)")
    pts(get) = [(get(c, k)...,) for c in 1:nc if region[c] == r for k in common(c, 0, ZMAX + 1)]
    o = pts((c, k) -> (obsS[c][k], obsT[c][k]))
    isempty(o) && continue
    sr = range(minimum(first.(o)) - 0.1, maximum(first.(o)) + 0.1; length = 60)
    tr = range(minimum(last.(o)) - 0.3, maximum(last.(o)) + 0.3; length = 60)
    contour!(ax, sr, tr, [rho_theta(t, s) + MLD_EOS.reference_density - 1000 for s in sr, t in tr]; color = :gray70, labels = true)
    scatter!(ax, first.(o), last.(o); color = :black, markersize = 3, label = "obs")
    for (q, m) in enumerate(MODELS)
        p = pts((c, k) -> (m[2][c][2][k], m[2][c][1][k]))
        scatter!(ax, first.(p), last.(p); color = (cols[q], 0.6), markersize = 3, label = first(m))
    end
    col == 1 && axislegend(ax; position = :lt, labelsize = 10)
end
save(joinpath(OUTDIR, "cchdo_$(EXPO)_ts.png"), fig)

fig = Figure(size = (1100, 620), fontsize = 12)
Label(fig[0, 1], "$EXPO: 0-200 m model − obs per cast (circle shelf, square slope, triangle deep)"; font = :bold)
marks = Dict(1 => :circle, 2 => :rect, 3 => :utriangle, 0 => :xcross)
for (row, (v, D)) in enumerate((("ΔT (°C)", castΔ[1]), ("ΔS", castΔ[2])))
    ax = Axis(fig[row, 1]; ylabel = v, xlabel = row == 2 ? "longitude" : "")
    hlines!(ax, [0.0]; color = :gray60)
    for (q, m) in enumerate(MODELS), c in 1:nc
        isfinite(D[c, q]) || continue
        scatter!(ax, [casts[c].lon], [D[c, q]]; color = cols[q], marker = marks[region[c]], markersize = 9,
                 label = c == findfirst(cc -> isfinite(D[cc, q]), 1:nc) ? first(m) : nothing)
    end
    row == 1 && axislegend(ax; position = :rt, labelsize = 10, unique = true)
end
save(joinpath(OUTDIR, "cchdo_$(EXPO)_casts.png"), fig)
@info "wrote $(OUTDIR)/cchdo_$(EXPO)_{profiles,ts,casts}.png"
