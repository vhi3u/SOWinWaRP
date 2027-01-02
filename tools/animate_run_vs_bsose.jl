# ==============================================================================================
# animate_run_vs_bsose.jl -- a run and B-SOSE i156 side by side, month by month: maps of T, S, u, v and kinetic
# energy at one depth, one movie per field.
#
#     julia --project=. tools/animate_run_vs_bsose.jl bsose_mitice
#
# LIKE FOR LIKE. The run's 30-day means (<RUN>_eke.nc: u, v at cell centres, T, S, full depth) against the B-SOSE
# monthly record whose window centre is within 20 days of each (as boundary_jet.jl matches them); a record written before
# one full window has passed (the t = 0 initial state, which is B-SOSE itself) is left out. B-SOSE's UVEL/VVEL
# sit on the west/south faces and are averaged to the cell centre. KE is 0.5 (ū² + v̄²) of the 30-day/monthly mean
# velocity on both sides (B-SOSE has no monthly u², so the run's eddy part, in uu and vv, is left out).
# Each run column takes the nearest B-SOSE column (the same 1/6° cells); each side its own level nearest DEPTH.
# Land: the run's inactive cells; B-SOSE's cells whose floor (grid.nc Depth) is above the level's top.
# One level per record is read: login-node safe.
#
# WRITES OUTDIR/<RUN>_vs_bsose_<field>_<depth>m.gif for field in FIELDS (T, S, u, v, KE), each frame the run (left)
# and B-SOSE (right) on one colour scale, fixed over the movie (the 1st-99th percentile of both over all frames;
# u, v symmetric; KE on a log10 scale), and <...>_frames.png: every frame on one sheet, run and B-SOSE side by side
# month by month, to read the evolution at a glance.
# ENV: DEPTH (m, 0 = the top level), FIELDS ("T,S,u,v,KE"), FPS (2), DIR (.), OUTDIR (plots/<RUN>), BSOSE_DIR.
# ==============================================================================================

@isdefined(run_file) || include(joinpath(@__DIR__, "..", "src", "run_registry.jl"))
using NCDatasets, Dates, Printf, Statistics, CairoMakie
include(joinpath(@__DIR__, "model_grid.jl"))     # file_levels, file_kbot

ENV["HDF5_USE_FILE_LOCKING"] = "FALSE"

RUN = isempty(ARGS) ? get(ENV, "RUN", "") : ARGS[1]
isempty(RUN) && error("usage: julia --project=. tools/animate_run_vs_bsose.jl RUN")
DIR    = get(ENV, "DIR", ".")
OUTDIR = get(ENV, "OUTDIR", joinpath("plots", RUN)); mkpath(OUTDIR)
BDIR   = get(ENV, "BSOSE_DIR", "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
DEPTH  = parse(Float64, get(ENV, "DEPTH", "0"))
FIELDS = String.(strip.(split(get(ENV, "FIELDS", "T,S,u,v,KE"), ',')))
FPS    = parse(Int, get(ENV, "FPS", "2"))
all(f -> f in ("T", "S", "u", "v", "KE"), FIELDS) || error("FIELDS: T, S, u, v, KE, not $FIELDS")

f64(a) = Float64.(coalesce.(a, NaN))
bfile(token) = joinpath(BDIR, "$(token)_bsoseI156_2013to2024_monthly.nc")
firstvar(ds, names) = (for n in names; haskey(ds, n) && return n; end; error("none of $names in $(path(ds))"))
window_center(stamp) = (stop = round(DateTime(stamp), Month); start = stop - Month(1);
                        start + Millisecond(Dates.value(Millisecond(stop - start)) ÷ 2))

# ── the run ──────────────────────────────────────────────────────────────────────────────────────────────────────
M = let
    p = run_file(RUN, "eke"; dir = DIR)
    isfile(p) || error("$p not found: the run's 30-day means are what this animates")
    ds = NCDataset(p)
    lv = file_levels(ds); lv === nothing && error("$p carries no z_aac/z_aaf")
    zc, zf, _ = lv
    fl = file_kbot(ds, zc, zf); fl === nothing && error("$p carries no inactive_nodes_ccc or bottom_height")
    lon, lat = f64(ds["λ_caa"][:]), f64(ds["φ_aca"][:])
    t = f64(ds["time"][:])
    win = haskey(ds.attrib, "averaging_window_seconds") ? Float64(ds.attrib["averaging_window_seconds"]) : 30 * 86400.0
    start = DateTime(string(ds.attrib["start_date"]))
    close(ds)
    k = argmin(abs.(zc .+ DEPTH))                                   # zc negative, bottom-up
    wet = [fl[1][i, j] !== nothing && fl[1][i, j] <= k for i in eachindex(lon), j in eachindex(lat)]
    (; p, lon, lat, k, z = zc[k], wet,
       centres = [start + Millisecond(round(Int, 1000 * (x - win / 2))) for x in t],
       full = t .>= 0.99win)                                       # a record before one full window (t = 0) is the initial state
end
Nx, Ny = length(M.lon), length(M.lat)

# ── B-SOSE ───────────────────────────────────────────────────────────────────────────────────────────────────────
B = let
    for f in (bfile("Theta"), bfile("Salt"), bfile("Uvel"), bfile("Vvel"), joinpath(BDIR, "grid.nc"))
        isfile(f) || error("$f not found (BSOSE_DIR)")
    end
    ds = NCDataset(bfile("Theta"))
    xc, yc = f64(ds["XC"][:]), f64(ds["YC"][:])
    xc = ndims(xc) == 1 ? xc : xc[:, 1]; yc = ndims(yc) == 1 ? yc : yc[1, :]
    Z = f64(ds[firstvar(ds, ("Z", "RC"))][:])
    stamps = DateTime.(ds["time"][:])
    close(ds)
    ib = [argmin(abs.(xc .- x)) for x in M.lon]; jb = [argmin(abs.(yc .- y)) for y in M.lat]
    IR = minimum(ib):maximum(ib) + 1; JR = minimum(jb):maximum(jb) + 1          # +1: the east / north face
    g = NCDataset(joinpath(BDIR, "grid.nc"))
    DRF = f64(g[firstvar(g, ("DRF",))][:]); depth = f64(g[firstvar(g, ("Depth",))][IR, JR])
    close(g)
    k = argmin(abs.(Z .+ DEPTH))
    ztop = k == 1 ? 0.0 : sum(DRF[1:k-1])
    wetf = coalesce.(depth, 0.0) .> ztop                                       # on IR × JR
    (; stamps, centres = window_center.(stamps), ib = ib .- first(IR) .+ 1, jb = jb .- first(JR) .+ 1,
       IR, JR, k, z = Z[k], wetf)
end
@info @sprintf("%s: %d 30-day means (%d records before a full window left out); run level %.1f m, B-SOSE level %.1f m", RUN, count(M.full), count(.!M.full), -M.z, -B.z)

matches = [(n, argmin(abs.(Dates.value.(B.centres .- c)))) for (n, c) in enumerate(M.centres)]
matches = [(n, m) for (n, m) in matches if M.full[n] && abs(Dates.value(B.centres[m] - M.centres[n])) <= Dates.value(Millisecond(Day(20)))]
isempty(matches) && error("no run window within 20 days of a B-SOSE month")
@info "$(length(matches)) frames: $(Date(M.centres[matches[1][1]])) to $(Date(M.centres[matches[end][1]]))"

# ── one frame's fields ───────────────────────────────────────────────────────────────────────────────────────────
function run_level(n)
    NCDataset(M.p) do ds
        rd(name) = (A = f64(ds[name][:, :, M.k, n]); A[.!M.wet] .= NaN; A)
        u, v = rd("u"), rd("v")
        Dict("T" => rd("T"), "S" => rd("S"), "u" => u, "v" => v, "KE" => 0.5 .* (u .^ 2 .+ v .^ 2))
    end
end
function bsose_level(m)
    rd(token, names) = NCDataset(ds -> f64(ds[firstvar(ds, names)][B.IR, B.JR, B.k, m]), bfile(token))
    land = [!B.wetf[i, j] for i in B.ib, j in B.jb]
    cen(A) = (X = [A[i, j] for i in B.ib, j in B.jb]; X[land] .= NaN; X)
    U, V = rd("Uvel", ("UVEL", "Uvel")), rd("Vvel", ("VVEL", "Vvel"))
    u = [(U[i, j] + U[i + 1, j]) / 2 for i in B.ib, j in B.jb]; u[land] .= NaN
    v = [(V[i, j] + V[i, j + 1]) / 2 for i in B.ib, j in B.jb]; v[land] .= NaN
    Dict("T" => cen(rd("Theta", ("THETA", "Theta"))), "S" => cen(rd("Salt", ("SALT", "Salt"))),
         "u" => u, "v" => v, "KE" => 0.5 .* (u .^ 2 .+ v .^ 2))
end

frames = [(run_level(n), bsose_level(m), n, m) for (n, m) in matches]       # 12-ish frames of 5 small maps each

# ── the movies ───────────────────────────────────────────────────────────────────────────────────────────────────
label = Dict("T" => "potential temperature, °C", "S" => "salinity, g/kg", "u" => "zonal velocity, m/s",
             "v" => "meridional velocity, m/s", "KE" => "log₁₀ kinetic energy of the mean flow, m²/s²")
cmap = Dict("T" => :thermal, "S" => :haline, "u" => :balance, "v" => :balance, "KE" => :inferno)
tr(f, A) = f == "KE" ? log10.(max.(A, 1e-8)) : A
aspect = (M.lon[end] - M.lon[1]) * cosd(mean(M.lat)) / (M.lat[end] - M.lat[1])
dlabel = DEPTH == 0 ? "top level" : @sprintf("%.0f m", DEPTH)
for f in FIELDS
    vals = filter(isfinite, reduce(vcat, [vcat(vec(tr(f, a[f])), vec(tr(f, b[f]))) for (a, b) in frames]))
    lims = f in ("u", "v") ? (L = quantile(abs.(vals), 0.99); (-L, L)) : (quantile(vals, 0.01), quantile(vals, 0.99))
    iframe = Observable(1)
    fig = Figure(size = (1600, 700), fontsize = 14)
    ttl = lift(s -> @sprintf("%s, %s: %s 30-day mean centred %s  |  B-SOSE i156 month centred %s", label[f], dlabel, RUN,
                             Date(M.centres[frames[s][3]]), Date(B.centres[frames[s][4]])), iframe)
    Label(fig[0, 1:3], ttl; font = :bold, fontsize = 15)
    hm = Ref{Any}(nothing)
    for (c, (side, name)) in enumerate(((1, RUN), (2, "B-SOSE i156 monthly")))
        ax = Axis(fig[1, c]; title = @sprintf("%s (level %.0f m)", name, side == 1 ? -M.z : -B.z),
                  xlabel = "longitude", ylabel = c == 1 ? "latitude" : "", aspect = AxisAspect(aspect))
        A = lift(s -> tr(f, frames[s][side][f]), iframe)
        hm[] = heatmap!(ax, M.lon, M.lat, A; colormap = cmap[f], colorrange = lims, nan_color = :grey75)
    end
    Colorbar(fig[1, 3], hm[]; label = label[f])
    out = joinpath(OUTDIR, "$(RUN)_vs_bsose_$(f)_$(round(Int, DEPTH))m.gif")
    record(fig, out, eachindex(frames); framerate = FPS) do s
        iframe[] = s
    end
    @info "wrote $out"

    # every frame on one sheet: two months to a row, run then B-SOSE
    nrow = cld(length(frames), 2)
    sheet = Figure(size = (1800, 230 * nrow + 90), fontsize = 11)
    Label(sheet[0, 1:4], "$(label[f]), $(dlabel): $(RUN) (left of each pair) and B-SOSE i156 monthly (right)"; font = :bold, fontsize = 14)
    hs = Ref{Any}(nothing)
    for (s, fr) in enumerate(frames), side in 1:2
        r, c = cld(s, 2), 2 * (isodd(s) ? 0 : 1) + side
        ax = Axis(sheet[r, c]; title = string(side == 1 ? RUN : "B-SOSE", "  ", Dates.format(side == 1 ? M.centres[fr[3]] : B.centres[fr[4]], "yyyy-mm-dd")),
                  aspect = AxisAspect(aspect), xticklabelsvisible = r == nrow, yticklabelsvisible = c == 1)
        hs[] = heatmap!(ax, M.lon, M.lat, tr(f, fr[side][f]); colormap = cmap[f], colorrange = lims, nan_color = :grey75)
    end
    Colorbar(sheet[1:nrow, 5], hs[]; label = label[f])
    outs = joinpath(OUTDIR, "$(RUN)_vs_bsose_$(f)_$(round(Int, DEPTH))m_frames.png"); save(outs, sheet); @info "wrote $outs"
end
