# ==============================================================================================
# coastal_current.jl -- the westward coastal current against B-SOSE, along lines of latitude, by longitude, with the
# salinity that drives it. Is the current weak at the east face it flows in through (boundary), only in the top layer
# (mixing), or wherever the coast is too salty (density)?
#
#     julia --project=. tools/coastal_current.jl cpl_mitmelt cpl_icenudge
#
# By hand, on the login node. Run files: <RUN>_eke.nc (30-day means of u, v, T, S on cell centres, all levels).
# B-SOSE: monthly Uvel and Salt (SOURCE=monthly, tools/bsose_windows.jl), each window the overlap-weighted blend of its
# months, at the nearest B-SOSE cell (Uvel sits on the cell's west face: half a cell, ~4 km, east of the run's centre).
# Only the run's windows whose centre falls in WINTER (default Jun-Oct) are used, then averaged. Cells wet in both.
#
# PER LINE (COAST_LINES, default 66S and 64S: the row nearest each), per column:
#   u top      the top cell (4.2 m), cm/s, negative = westward
#   u 0-ZLAYER thickness-weighted mean over the wet levels above ZLAYER (default 200 m)
#   S line     top-cell salinity on the line
#   S shelf    top-cell salinity averaged over the wet cells from the coast north to the line (the coastal water the
#              current's density front is made of)
# SMOOTH (default 6 cells = 1°) running mean along longitude for the lines; the table uses the raw cells.
#
# WRITES in OUTDIR/coastal_current/ (default plots/):
#   coastal_current_<runs>.png       per line: u top, u 0-ZLAYER, S line, S shelf against longitude; runs in colour,
#                                    B-SOSE black
#   coastal_current_sections_<runs>.png  per line: B-SOSE's u(longitude, depth) to ZSECT (default 500 m), then each
#                                    run's Δu = run − B-SOSE
# PRINTS by sector (SECTORS, default 90,110,130,150) the four numbers per run and B-SOSE, and per run the correlation
# along longitude of Δu (top, 0-ZLAYER) with ΔS shelf: strongly POSITIVE means the run is less westward
# (Δu > 0) where its coast is saltier (ΔS > 0), the density reading.
# ENV: DIR (.), OUTDIR (plots), BSOSE_DIR (PACE data dir), COAST_LINES (-66,-64), WINTER (6,7,8,9,10), ZLAYER (200),
#      ZSECT (500), SMOOTH (6), SECTORS (90,110,130,150), U_LIM (20), DU_LIM (10) cm/s
# ==============================================================================================

using NCDatasets, CairoMakie, Dates, Printf, Statistics

ENV["HDF5_USE_FILE_LOCKING"] = "FALSE"
haskey(ENV, "BSOSE_DIR") || (ENV["BSOSE_DIR"] = "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
include(joinpath(@__DIR__, "bsose_windows.jl"))   # bsose_records, bsose_window_mean, bsose_path, BSOSE_SOURCE
include(joinpath(@__DIR__, "model_grid.jl"))      # file_levels, file_kbot
@isdefined(run_file) || include(joinpath(@__DIR__, "..", "src", "run_registry.jl"))   # run_file: output/<run>/

const RUNS      = isempty(ARGS) ? error("give one or more run names: julia --project=. tools/coastal_current.jl <RUN> [RUN...]") : ARGS
const DIR       = get(ENV, "DIR", ".")
const OUTDIR    = joinpath(get(ENV, "OUTDIR", "plots"), "coastal_current")
const BSOSE_DIR = ENV["BSOSE_DIR"]
const LINES     = parse.(Float64, split(get(ENV, "COAST_LINES", "-66,-64"), ','))
const WINTER    = parse.(Int, split(get(ENV, "WINTER", "6,7,8,9,10"), ','))
const ZLAYER    = parse(Float64, get(ENV, "ZLAYER", "200"))
const ZSECT     = parse(Float64, get(ENV, "ZSECT", "500"))
const SMOOTH    = parse(Int, get(ENV, "SMOOTH", "6"))
const SECTORS   = parse.(Float64, split(get(ENV, "SECTORS", "90,110,130,150"), ','))
const U_LIM     = parse(Float64, get(ENV, "U_LIM", "20"))
const DU_LIM    = parse(Float64, get(ENV, "DU_LIM", "10"))
BSOSE_SOURCE == "monthly" || error("coastal_current reads B-SOSE's monthly Uvel and Salt: leave SOURCE unset")

f64(A) = Float64.(coalesce.(A, NaN))
nanmean(v) = (w = filter(isfinite, v); isempty(w) ? NaN : mean(w))
lname(L) = @sprintf("%.0fS", -L)

# ── B-SOSE: grid and records ──────────────────────────────────────────────────────────────────
recU = bsose_records(BSOSE_DIR, "Uvel", ("UVEL", "Uvel"), nothing)
recS = bsose_records(BSOSE_DIR, "Salt", ("SALT", "Salt"), nothing)
XC, YC, RC = NCDataset(bsose_path(BSOSE_DIR, "Salt")) do ds
    xc = f64(ds["XC"][:]); yc = f64(ds["YC"][:])
    rf = haskey(ds, "RF") ? f64(ds["RF"][:]) : [0.0; -cumsum(f64(ds[haskey(ds, "drF") ? "drF" : "DRF"][:]))]
    (ndims(xc) == 1 ? xc : xc[:, 1]), (ndims(yc) == 1 ? yc : yc[1, :]), [(rf[k] + rf[k+1]) / 2 for k in 1:length(rf)-1]
end

# ── one run: winter means along each line ──────────────────────────────────────────────────────
struct LineMeans
    utop::Vector{Float64}; ulay::Vector{Float64}; Sline::Vector{Float64}; Sshelf::Vector{Float64}
    usect::Matrix{Float64}            # (Nx, levels above ZSECT), top level last
end
struct RunCoast
    name::String; λ::Vector{Float64}; φ::Vector{Float64}; zc::Vector{Float64}; dz::Vector{Float64}
    ks::Vector{Int}                   # levels above ZSECT, bottom to top
    windows::Vector{Tuple{DateTime,DateTime}}
    run::Vector{LineMeans}; bsose::Vector{LineMeans}
end

const BCACHE = Dict{Tuple{DateTime,DateTime,Int}, Any}()   # B-SOSE window means, shared between runs on the same windows

function read_run(name)
    path = run_file(name, "eke"; dir = DIR)
    isfile(path) || error("no $path")
    ds = NCDataset(path)
    λ, φ = f64(ds["λ_caa"][:]), f64(ds["φ_aca"][:])
    zc, zf, _ = file_levels(ds); kbot = file_kbot(ds, zc, zf)[1]
    Nx, Nz = length(λ), length(zc)
    dz = abs.(diff(zf))
    wet(i, j, k) = kbot[i, j] !== nothing && k >= kbot[i, j]
    start = DateTime(string(ds.attrib["start_date"]))
    win = haskey(ds.attrib, "averaging_window_seconds") ? Float64(ds.attrib["averaging_window_seconds"]) : 30 * 86400.0
    tend = f64(ds["time"][:])
    wins = [(start + Millisecond(round(Int, 1000 * (t - win))), start + Millisecond(round(Int, 1000t)), n)
            for (n, t) in enumerate(tend) if t >= 0.99win]
    filter!(w -> month(w[1] + (w[2] - w[1]) ÷ 2) in WINTER, wins)
    isempty(wins) && error("$name: no 30-day window centred in months $WINTER")

    kb_of = [argmin(abs.(RC .- zc[k])) for k in 1:Nz]
    bad = [k for k in 1:Nz if abs(RC[kb_of[k]] - zc[k]) > 1]
    isempty(bad) || error("$name: model levels $(zc[bad]) have no B-SOSE level within 1 m (not on B-SOSE's levels?)")
    ks   = [k for k in 1:Nz if -zc[k] < ZSECT]                    # bottom to top
    klay = [k for k in 1:Nz if -zc[k] < ZLAYER]
    nlev = maximum(kb_of[k] for k in union(ks, klay))
    ib = [argmin(abs.(mod.(XC, 360) .- mod(x, 360))) for x in λ]
    jl = [argmin(abs.(φ .- L)) for L in LINES]
    jr0 = argmin(abs.(YC .- φ[1])); jr1 = argmin(abs.(YC .- φ[maximum(jl)]))
    jr = jr0:jr1; jb(j) = argmin(abs.(YC .- φ[j])) - jr0 + 1    # B-SOSE row (within jr) of run row j

    acc_r = [[zeros(Nx) for _ in 1:4] for _ in LINES]; acc_b = deepcopy(acc_r)
    cnt_r = [[zeros(Int, Nx) for _ in 1:4] for _ in LINES]; cnt_b = deepcopy(cnt_r)
    sec_r = [zeros(Nx, length(ks)) for _ in LINES]; sec_b = deepcopy(sec_r)
    scn_r = [zeros(Int, Nx, length(ks)) for _ in LINES]; scn_b = deepcopy(scn_r)
    add!(A, C, i, x) = isfinite(x) && (A[i] += x; C[i] += 1)

    for (w0, w1, n) in wins
        Bu, Bs = get!(BCACHE, (w0, w1, hash((ib, jr, nlev)) % Int)) do
            u = bsose_window_mean(recU, w0, w1, ib, jr, nlev); s = bsose_window_mean(recS, w0, w1, ib, jr, nlev)
            (u === nothing || s === nothing) && error("B-SOSE monthly files do not cover $(Date(w0))-$(Date(w1))")
            (u, s)
        end
        for (l, j) in enumerate(jl)
            U = f64(ds["u"][:, j, :, n]); S = f64(ds["S"][:, j, :, n])
            Ssurf = f64(ds["S"][:, 1:j, Nz, n])
            bwet(i, jj, k) = (s = Bs[i, jj, kb_of[k]]; isfinite(s) && s != 0)
            for i in 1:Nx
                jjl = jb(j)
                both(k) = wet(i, j, k) && bwet(i, jjl, k)
                if both(Nz)
                    add!(acc_r[l][1], cnt_r[l][1], i, 100U[i, Nz]); add!(acc_b[l][1], cnt_b[l][1], i, 100Bu[i, jjl, kb_of[Nz]])
                    add!(acc_r[l][3], cnt_r[l][3], i, S[i, Nz]);    add!(acc_b[l][3], cnt_b[l][3], i, Bs[i, jjl, kb_of[Nz]])
                end
                kk = [k for k in klay if both(k)]
                if !isempty(kk)
                    w = dz[kk] ./ sum(dz[kk])
                    add!(acc_r[l][2], cnt_r[l][2], i, 100sum(w .* U[i, kk]))
                    add!(acc_b[l][2], cnt_b[l][2], i, 100sum(w .* [Bu[i, jjl, kb_of[k]] for k in kk]))
                end
                rows = [jj for jj in 1:j if wet(i, jj, Nz) && bwet(i, jb(jj), Nz)]
                if !isempty(rows)
                    add!(acc_r[l][4], cnt_r[l][4], i, mean(Ssurf[i, rows]))
                    add!(acc_b[l][4], cnt_b[l][4], i, mean(Bs[i, jb(jj), kb_of[Nz]] for jj in rows))
                end
                for (q, k) in enumerate(ks)
                    both(k) || continue
                    sec_r[l][i, q] += 100U[i, k]; scn_r[l][i, q] += 1
                    sec_b[l][i, q] += 100Bu[i, jjl, kb_of[k]]; scn_b[l][i, q] += 1
                end
            end
        end
        @info @sprintf("%s: window %s to %s", name, Date(w0), Date(w1))
    end
    close(ds)
    fin(A, C) = ifelse.(C .> 0, A ./ max.(C, 1), NaN)
    mk(acc, cnt, sec, scn, l) = LineMeans(fin(acc[l][1], cnt[l][1]), fin(acc[l][2], cnt[l][2]), fin(acc[l][3], cnt[l][3]),
                                          fin(acc[l][4], cnt[l][4]), fin(sec[l], scn[l]))
    return RunCoast(name, λ, φ, zc, dz, ks, [(w[1], w[2]) for w in wins],
                    [mk(acc_r, cnt_r, sec_r, scn_r, l) for l in eachindex(LINES)],
                    [mk(acc_b, cnt_b, sec_b, scn_b, l) for l in eachindex(LINES)])
end

runs = [read_run(r) for r in RUNS]
λ = runs[1].λ
all(r -> r.λ == λ, runs) || error("the runs are on different grids")
for r in runs[2:end]
    r.windows == runs[1].windows || @warn "$(r.name)'s winter windows differ from $(runs[1].name)'s: B-SOSE (black) is $(runs[1].name)'s"
end
B = runs[1].bsose

# ── stdout ─────────────────────────────────────────────────────────────────────────────────────
smooth(x) = SMOOTH <= 1 ? x : [nanmean(x[max(1, i - SMOOTH ÷ 2):min(end, i + SMOOTH ÷ 2)]) for i in eachindex(x)]
fieldsof(m) = (m.utop, m.ulay, m.Sline, m.Sshelf)
names_ = ("u top", "u 0-$(round(Int, ZLAYER)) m", "S line", "S shelf")
sect = [(SECTORS[k], SECTORS[k+1]) for k in 1:length(SECTORS)-1]
w = runs[1].windows
println("\n", "="^120)
println("COASTAL CURRENT, winter ($(join(monthabbr.(WINTER), ","))) 30-day windows $(Date(w[1][1])) to $(Date(w[end][2])) ($(length(w)) windows)")
println("  u cm/s (negative westward), S g/kg; cells wet in both; B-SOSE monthly, nearest cell")
println("="^120)
for (l, L) in enumerate(LINES)
    println("\n  $(lname(L))", " "^8, join([rpad(n, 30) for n in names_]))
    print(rpad("  sector", 16)); for _ in names_; print(rpad(join([rpad(r.name[max(1, end-8):end], 9) for r in runs], " ") * " B-SOSE", 30)); end; println()
    for (a, b) in [sect; [(SECTORS[1], SECTORS[end])]]
        sel = findall(x -> a <= x < b, λ)
        print(rpad(@sprintf("  %.0f-%.0fE", a, b), 16))
        for f in 1:4
            vals = [nanmean(fieldsof(r.run[l])[f][sel]) for r in runs]
            push!(vals, nanmean(fieldsof(B[l])[f][sel]))
            print(rpad(join([@sprintf("%8.2f", v) for v in vals], " "), 30))
        end
        println()
    end
    for r in runs
        dS = smooth(r.run[l].Sshelf .- r.bsose[l].Sshelf)
        c(x) = (d = smooth(x); ok = isfinite.(d) .& isfinite.(dS); count(ok) > 10 ? cor(d[ok], dS[ok]) : NaN)
        @printf("  %s: corr along longitude of ΔS shelf with Δu top %.2f, with Δu 0-%d m %.2f (positive: less westward where saltier)\n",
                r.name, c(r.run[l].utop .- r.bsose[l].utop), round(Int, ZLAYER), c(r.run[l].ulay .- r.bsose[l].ulay))
    end
end

# ── figures ────────────────────────────────────────────────────────────────────────────────────
mkpath(OUTDIR)
tag = join(RUNS, "_")
COL = Makie.wong_colors()
units = ("cm/s", "cm/s", "g/kg", "g/kg")
fig = Figure(size = (1700, 380length(LINES) + 120))
Label(fig[0, 1:4], "Coastal current, winter mean: runs and B-SOSE (black). u < 0 is westward; the current enters at 150E",
      fontsize = 18, font = :bold)
for (l, L) in enumerate(LINES), f in 1:4
    ax = Axis(fig[l, f], title = "$(lname(L)) $(names_[f])", ylabel = units[f], xlabel = l == length(LINES) ? "longitude" : "")
    f <= 2 && hlines!(ax, 0, color = :gray70)
    for (n, r) in enumerate(runs)
        lines!(ax, λ, smooth(fieldsof(r.run[l])[f]), color = COL[mod1(n, 7)], label = r.name)
    end
    lines!(ax, λ, smooth(fieldsof(B[l])[f]), color = :black, linewidth = 2, label = "B-SOSE")
    l == 1 && f == 1 && axislegend(ax, position = :lb, framevisible = false, labelsize = 10)
end
Label(fig[length(LINES) + 1, 1:4], "S shelf: top-cell salinity from the coast north to the line. $(SMOOTH)-cell running mean in longitude.",
      fontsize = 12)
p = joinpath(OUTDIR, "coastal_current_$(tag).png"); save(p, fig); @info "wrote $p"

zs = runs[1].zc[runs[1].ks]
fig = Figure(size = (450(1 + length(runs)) + 150, 330length(LINES) + 120))
Label(fig[0, 1:1+length(runs)], "Coastal current sections, winter mean: B-SOSE u, then run − B-SOSE (cm/s)", fontsize = 18, font = :bold)
hb, hd = let hb = nothing, hd = nothing
for (l, L) in enumerate(LINES)
    ax = Axis(fig[l, 1], title = "$(lname(L)) B-SOSE u", ylabel = "depth (m)")
    hb = heatmap!(ax, λ, zs, B[l].usect, colormap = :balance, colorrange = (-U_LIM, U_LIM), nan_color = :gray80)
    for (n, r) in enumerate(runs)
        ax = Axis(fig[l, n + 1], title = "$(lname(L)) $(r.name) − B-SOSE")
        hd = heatmap!(ax, λ, zs, r.run[l].usect .- r.bsose[l].usect, colormap = :balance, colorrange = (-DU_LIM, DU_LIM),
                      nan_color = :gray80)
    end
end
hb, hd
end
Colorbar(fig[1:length(LINES), 2 + length(runs)], hd, label = "Δu (cm/s); red: run less westward / more eastward")
Colorbar(fig[1:length(LINES), 3 + length(runs)], hb, label = "B-SOSE u (cm/s); blue: westward")
p = joinpath(OUTDIR, "coastal_current_sections_$(tag).png"); save(p, fig); @info "wrote $p"
