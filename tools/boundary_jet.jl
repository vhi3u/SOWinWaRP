# ==============================================================================================
# boundary_jet.jl -- is there a boundary-trapped jet along the open sides? The depth-mean flow ALONG each open
#                    side, run against B-SOSE, as a function of the distance in from the boundary.
#
#     julia --project=. tools/boundary_jet.jl RUN
#
# WHY (NumericalEarth PR #982). At an open side Flather holds the depth-mean flow ACROSS the side. The relaxation band
# (2/3 deg = 4 cells, 1/6 h at our pin 768ed1d, NestedModels/ocean_boundary_relaxation.jl:93) relaxes only the
# BAROCLINIC parts of u and v. Nothing holds the depth-mean flow ALONG the side, and in their 1/40 deg nest it settled
# into a jet a few cells wide in geostrophic balance with a sea-level ridge along the boundary; relaxing the full
# tangential velocity cut that error 3-4x. Our open sides are west and east (tangential = v) and north (tangential =
# u: the ACC at 45S). If the run has the jet, the error below peaks in the first ~10 cells and falls to the interior
# level further in; if the error is flat in distance, #982 has nothing to fix here.
# The ridge is the same jet seen in η (geostrophy), so η is not read: the run's η file needs rebuilding and the
# inverse barometer removed (tools/front_position.jl), and the velocity says it more directly.
#
# LIKE FOR LIKE. The run's 30-day means (<RUN>_eke.nc, u and v at cell centres, full depth) against the B-SOSE month
# whose centre is within 20 days of each (as tools/compare_winter_water.jl pairs them). B-SOSE's UVEL/VVEL sit on the
# west/south faces; each is averaged to the cell centre. Both depth means use full cells down to each dataset's own
# floor (B-SOSE: Depth and DRF; the run: inactive_nodes_ccc), so partial bottom cells are ignored on both sides.
# Both grids are 1/6 deg over the same box; each run column takes the nearest B-SOSE column. NCDatasets only:
# login-node safe.
#
# ALONG-SIDE MEAN. For each distance d (cells; d = 1 is the cell on the boundary), over the wet cells at that
# distance, leaving out the NCELLS nearest each corner so the perpendicular side's band does not enter:
#     mean along-side velocity, run and B-SOSE (cm/s; + is northward for west/east, eastward for north)
#     rms of run - B-SOSE over the side and over the months (cm/s)
# STDOUT: that table at chosen distances, the band/interior rms ratio per side (rms over d <= BAND_CELLS + 4 over
# rms at INTERIOR), and the band rms month by month (does it grow?).
#
# WRITES OUTDIR/<RUN>_boundary_jet.png: per side, the mean along-side velocity and the rms difference against d,
#        and OUTDIR/<RUN>_boundary_jet_map.png: the time-mean depth-mean u and v, run minus B-SOSE, with the band edge.
#
# ENV  DIR (.), OUTDIR (plots), BSOSE_DIR (PACE data), NCELLS (40), BAND_CELLS (4: the run's relaxation width),
#      INTERIOR ("20:40": the distances taken as the interior)
# ==============================================================================================

@isdefined(run_file) || include(joinpath(@__DIR__, "..", "src", "run_registry.jl"))
using NCDatasets, Dates, Printf, Statistics, CairoMakie
include(joinpath(@__DIR__, "model_grid.jl"))     # file_levels, file_kbot

const RUN        = isempty(ARGS) ? get(ENV, "RUN", "") : ARGS[1]
isempty(RUN) && error("usage: julia --project=. tools/boundary_jet.jl RUN")
const DIR        = get(ENV, "DIR", ".")
const OUTDIR     = get(ENV, "OUTDIR", "plots"); mkpath(OUTDIR)
const BDIR       = get(ENV, "BSOSE_DIR", "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
const NCELLS     = parse(Int, get(ENV, "NCELLS", "40"))
const BAND_CELLS = parse(Int, get(ENV, "BAND_CELLS", "4"))
const INTERIOR   = let r = parse.(Int, split(get(ENV, "INTERIOR", "20:40"), ':')); r[1]:r[2] end
last(INTERIOR) <= NCELLS || error("INTERIOR $INTERIOR reaches past NCELLS = $NCELLS")

f64(a) = Float64.(coalesce.(a, NaN))
bfile(token) = joinpath(BDIR, "$(token)_bsoseI156_2013to2024_monthly.nc")
function firstvar(ds, names)
    for n in names
        haskey(ds, n) && return n
    end
    error("none of $names in $(path(ds))")
end
window_center(stamp) = (stop = round(DateTime(stamp), Month); start = stop - Month(1);
                        start + Millisecond(Dates.value(Millisecond(stop - start)) ÷ 2))

# ── the run: grid, floor, 30-day records ─────────────────────────────────────────────────────────────────────────
const M = let
    path = run_file(RUN, "eke"; dir = DIR)
    isfile(path) || error("$path not found: the 30-day-mean full-depth u, v are what this compares")
    ds = NCDataset(path)
    lv = file_levels(ds); lv === nothing && error("$path carries no z_aac/z_aaf")
    zc, zf, _ = lv
    fl = file_kbot(ds, zc, zf); fl === nothing && error("$path carries no inactive_nodes_ccc or bottom_height")
    lon, lat = f64(ds["λ_caa"][:]), f64(ds["φ_aca"][:])
    t = f64(ds["time"][:])
    win = haskey(ds.attrib, "averaging_window_seconds") ? Float64(ds.attrib["averaging_window_seconds"]) : 30 * 86400.0
    start = DateTime(string(ds.attrib["start_date"]))
    close(ds)
    (; path, lon, lat, dz = diff(zf), kbot = fl[1], Nz = length(zc),
       centres = [start + Millisecond(round(Int, 1000 * (x - win / 2))) for x in t])
end
const Nx, Ny = length(M.lon), length(M.lat)

"Depth mean of a bottom-up (Nx, Ny, Nz) field over each column's wet cells; NaN on land."
function depth_mean(A, kbot, dz)
    out = fill(NaN, size(A, 1), size(A, 2))
    for j in axes(A, 2), i in axes(A, 1)
        kb = kbot[i, j]; kb === nothing && continue
        s = h = 0.0
        for k in kb:size(A, 3)
            isfinite(A[i, j, k]) || continue
            s += A[i, j, k] * dz[k]; h += dz[k]
        end
        h > 0 && (out[i, j] = s / h)
    end
    return out
end

function run_record(n)
    NCDataset(M.path) do ds
        u = f64(ds["u"][:, :, :, n]); v = f64(ds["v"][:, :, :, n])
        size(u, 1) == Nx && size(u, 2) == Ny || error("u is $(size(u)), not at cell centres ($Nx, $Ny)")
        depth_mean(u, M.kbot, M.dz), depth_mean(v, M.kbot, M.dz)
    end
end

# ── B-SOSE: the same box, faces averaged to centres ──────────────────────────────────────────────────────────────
const B = let
    for f in (bfile("Uvel"), bfile("Vvel"), bfile("Theta"), joinpath(BDIR, "grid.nc"))
        isfile(f) || error("$f not found (BSOSE_DIR)")
    end
    ds = NCDataset(bfile("Theta"))
    xc, yc = f64(ds[firstvar(ds, ("XC",))][:]), f64(ds[firstvar(ds, ("YC",))][:])
    stamps = DateTime.(ds["time"][:])
    close(ds)
    ib = [argmin(abs.(xc .- x)) for x in M.lon]; jb = [argmin(abs.(yc .- y)) for y in M.lat]
    maximum(abs.(xc[ib] .- M.lon)) < 0.05 && maximum(abs.(yc[jb] .- M.lat)) < 0.05 ||
        @warn "run and B-SOSE columns differ by up to $(round(max(maximum(abs.(xc[ib] .- M.lon)), maximum(abs.(yc[jb] .- M.lat))), digits = 3)) deg"
    IR = minimum(ib):maximum(ib) + 1; JR = minimum(jb):maximum(jb) + 1       # +1: the east / north face
    g = NCDataset(joinpath(BDIR, "grid.nc"))
    DRF = f64(g[firstvar(g, ("DRF",))][:])
    depth = f64(g[firstvar(g, ("Depth",))][IR, JR])
    close(g)
    zf = [0.0; cumsum(DRF)]
    kb = [d > 0 ? something(findlast(k -> zf[k] < d, 1:length(DRF)), 0) : 0 for d in depth]   # deepest wet level
    (; stamps, centres = window_center.(stamps), ib = ib .- first(IR) .+ 1, jb = jb .- first(JR) .+ 1,
       IR, JR, DRF, kb)
end

function bsose_record(k)
    rd(token, names) = NCDataset(ds -> f64(ds[firstvar(ds, names)][B.IR, B.JR, :, k]), bfile(token))
    U, V = rd("Uvel", ("UVEL", "Uvel")), rd("Vvel", ("VVEL", "Vvel"))
    dm(A) = [B.kb[i, j] == 0 ? NaN : sum(coalesce(A[i, j, l], 0.0) * B.DRF[l] for l in 1:B.kb[i, j]) / sum(B.DRF[1:B.kb[i, j]])
             for i in axes(A, 1), j in axes(A, 2)]
    Ū, V̄ = dm(U), dm(V)
    u = [(Ū[i, j] + Ū[i + 1, j]) / 2 for i in B.ib, j in B.jb]
    v = [(V̄[i, j] + V̄[i, j + 1]) / 2 for i in B.ib, j in B.jb]
    land = [B.kb[i, j] == 0 for i in B.ib, j in B.jb]
    u[land] .= NaN; v[land] .= NaN
    return u, v
end

# ── the sides: which component is tangential, and the cells at distance d ────────────────────────────────────────
# (name, tangential component, cells at distance d)
const SIDES = [
    ("west",  :v, d -> [(d, j) for j in 1:Ny - NCELLS]),
    ("east",  :v, d -> [(Nx - d + 1, j) for j in 1:Ny - NCELLS]),
    ("north", :u, d -> [(i, Ny - d + 1) for i in NCELLS + 1:Nx - NCELLS]),
]

function main()
    pairs = Tuple{Int, Int}[]
    for (n, c) in enumerate(M.centres)
        gap, k = findmin(abs(Dates.value(c - b)) for b in B.centres)
        gap <= 20 * 86400_000 && push!(pairs, (n, k))
    end
    isempty(pairs) && error("no run record within 20 days of a B-SOSE month")
    @info "$(length(pairs)) months, $(Dates.format(B.centres[pairs[1][2]], "yyyy-mm")) to $(Dates.format(B.centres[pairs[end][2]], "yyyy-mm")); run $(Nx)x$(Ny), relaxation band $(BAND_CELLS) cells"

    ns = length(SIDES)
    mr, mb = zeros(ns, NCELLS), zeros(ns, NCELLS)       # sums of the along-side mean, run and B-SOSE
    se, cnt = zeros(ns, NCELLS), zeros(ns, NCELLS)       # sum of squared differences, and their count
    band_month = fill(NaN, ns, length(pairs))
    du = zeros(Nx, Ny); dv = zeros(Nx, Ny); dn = zeros(Nx, Ny)

    for (m, (n, k)) in enumerate(pairs)
        ur, vr = run_record(n); ub, vb = bsose_record(k)
        for (s, (_, comp, cells)) in enumerate(SIDES)
            R, Bs = comp === :u ? (ur, ub) : (vr, vb)
            bs = bc = 0.0
            for d in 1:NCELLS
                ok = [(i, j) for (i, j) in cells(d) if isfinite(R[i, j]) && isfinite(Bs[i, j])]
                isempty(ok) && continue
                r = [R[i, j] for (i, j) in ok]; b = [Bs[i, j] for (i, j) in ok]
                mr[s, d] += mean(r); mb[s, d] += mean(b)
                se[s, d] += sum(abs2, r .- b); cnt[s, d] += length(ok)
                d <= BAND_CELLS + 4 && (bs += sum(abs2, r .- b); bc += length(ok))
            end
            band_month[s, m] = sqrt(bs / max(bc, 1)) * 100
        end
        ok = isfinite.(ur) .& isfinite.(ub) .& isfinite.(vr) .& isfinite.(vb)
        du[ok] .+= (ur .- ub)[ok]; dv[ok] .+= (vr .- vb)[ok]; dn[ok] .+= 1
        @info @sprintf("  %s: band rms W %.2f  E %.2f  N %.2f cm/s", Dates.format(B.centres[k], "yyyy-mm"),
                       band_month[1, m], band_month[2, m], band_month[3, m])
    end
    np = length(pairs)
    mr .*= 100 / np; mb .*= 100 / np
    rms = sqrt.(se ./ max.(cnt, 1)) .* 100

    # ── table ─────────────────────────────────────────────────────────────────────────────────────────────────────
    show_d = filter(<=(NCELLS), [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 30, 40])
    println("\n$(RUN): depth-mean along-side velocity, cm/s, mean over $(np) months (d = cells in from the boundary; band = 1-$(BAND_CELLS))")
    for (s, (name, comp, _)) in enumerate(SIDES)
        println(@sprintf("\n  %s side, %s (%s)", name, comp, comp === :u ? "+ east" : "+ north"))
        @printf("  %8s %9s %9s %9s\n", "d", "run", "B-SOSE", "rms diff")
        for d in show_d
            @printf("  %8d %9.2f %9.2f %9.2f\n", d, mr[s, d], mb[s, d], rms[s, d])
        end
    end
    println("\n  rms(run - B-SOSE) near the boundary over the interior (d 1-$(BAND_CELLS + 4) / d $(INTERIOR)): > ~1.5 is a boundary jet")
    for (s, (name, _, _)) in enumerate(SIDES)
        near = sqrt(sum(se[s, 1:BAND_CELLS + 4]) / sum(cnt[s, 1:BAND_CELLS + 4]))
        far = sqrt(sum(se[s, INTERIOR]) / sum(cnt[s, INTERIOR]))
        @printf("    %-6s %.2f  (%.2f vs %.2f cm/s)\n", name, near / far, near * 100, far * 100)
    end

    # ── figures ───────────────────────────────────────────────────────────────────────────────────────────────────
    fig = Figure(size = (1500, 800))
    for (s, (name, comp, _)) in enumerate(SIDES)
        a1 = Axis(fig[1, s]; title = "$name side: depth-mean $comp", xlabel = "cells from the boundary", ylabel = "cm/s")
        vspan!(a1, [0.5], [BAND_CELLS + 0.5]; color = (:gray, 0.2))
        lines!(a1, 1:NCELLS, mb[s, :]; color = :black, label = "B-SOSE")
        lines!(a1, 1:NCELLS, mr[s, :]; color = :crimson, label = RUN)
        s == 1 && axislegend(a1; position = :rt)
        a2 = Axis(fig[2, s]; title = "rms(run - B-SOSE)", xlabel = "cells from the boundary", ylabel = "cm/s")
        vspan!(a2, [0.5], [BAND_CELLS + 0.5]; color = (:gray, 0.2))
        lines!(a2, 1:NCELLS, rms[s, :]; color = :crimson)
        ylims!(a2, 0, nothing)
    end
    Label(fig[0, :], "$(RUN): along-side depth-mean flow, $(np) months; grey = relaxation band ($(BAND_CELLS) cells)")
    out = joinpath(OUTDIR, "$(RUN)_boundary_jet.png"); save(out, fig); @info "wrote $out"

    du ./= max.(dn, 1); dv ./= max.(dn, 1); du[dn .== 0] .= NaN; dv[dn .== 0] .= NaN
    lim = 100 * quantile(filter(isfinite, abs.([du; dv])), 0.98)
    fig2 = Figure(size = (1500, 650))
    for (c, (A, nm)) in enumerate(((du, "u"), (dv, "v")))
        ax = Axis(fig2[1, c]; title = "depth-mean $nm, run - B-SOSE, $(np)-month mean", xlabel = "°E", ylabel = "°N",
                  aspect = DataAspect())
        hm = heatmap!(ax, M.lon, M.lat, 100 .* A; colormap = :balance, colorrange = (-lim, lim))
        e = BAND_CELLS
        lines!(ax, [M.lon[e], M.lon[e], M.lon[end - e + 1], M.lon[end - e + 1]],
               [M.lat[1], M.lat[end - e + 1], M.lat[end - e + 1], M.lat[1]]; color = :black, linestyle = :dash)
        Colorbar(fig2[2, c], hm; vertical = false, label = "cm/s", flipaxis = false)
    end
    out2 = joinpath(OUTDIR, "$(RUN)_boundary_jet_map.png"); save(out2, fig2); @info "wrote $out2"
end

main()
