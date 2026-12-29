# ==============================================================================================
# ice_drift_fit.jl -- how freely does the ice move under the wind, in the run, in B-SOSE and in the observed drift,
# and which air-ice drag, ice-ocean drag and turning angle reproduce it? No model run: all from output and forcing.
#
#     julia --project=. tools/ice_drift_fit.jl bsose_mwe
#
# WHY. The run sends ~400 km³ of ice north across 65S in a year (B-SOSE ~70), its pack at 65-61S has too little
# concentration and its coastal strip too much. tools/ice_drift_drivers.jl says which of wind, current or ice
# response differs at a line; this asks how the ice responds over whole regions, and what parameters would fix it.
#
# TWO PARTS, per region (coast = within COAST_CELLS run cells of land, ~100 km; pack = 65-61S beyond that;
# all = every iced cell south of ICE_NORTH) and month, over the run's span only, for three data sets:
#   run      daily snapshots of ice u, v, h, ℵ (<RUN>_sea_ice.nc), wind = ERA5 10 m at the snapshot's hour
#   B-SOSE   5-day SIuice, SIvice, SIheff, SIArea; wind = ERA5 mean over the same 5 days
#   NSIDC    NSIDC-0116 v4.1 Polar Pathfinder daily 25 km ice motion (OBSERVED); wind = ERA5 daily mean
# Iced = ℵ >= 0.15 and h >= 0.05 m (h per ice area: the run's h, B-SOSE's SIheff/SIArea).
#
#   A. WIND FACTOR AND TURNING ANGLE (Kimura 2004): complex least squares u_ice = F U_wind + c. |F| is the ice
#      speed as a share of the wind (%), θ = arg F the turning, + = to the LEFT of the wind (Southern Hemisphere
#      ice should sit 10-40° left), c the part the wind does not explain (mean current, internal stress), R² the
#      share of the ice-velocity variance the wind explains. A run |F| above NSIDC's = ice too free.
#   B. FREE DRIFT, swept: at each sample, the steady balance with no internal stress,
#         0 = ρa Ca |Ua| Ua + ρw Cw |Uw - ui| e^{i sign(f) θ} (Uw - ui) - i ρi h f ui
#      (MITgcm's turned water stress, seaice_lsr.F; complex u + i v), solved for ui by iteration, for every
#      Ca in CA, Cw in CW, θ in THETA. Forcing: ERA5 wind, ocean top-cell current and h of the run (run and NSIDC
#      samples; NSIDC's only where the run has ice) or of B-SOSE (B-SOSE samples; monthly top-level Uvel, Vvel).
#      Scored over WINTER months against each set's own ice velocity: mean northward v, and the rms vector error.
#      The Ca that best fits the run's own ice is the run's EFFECTIVE air-ice drag (it uses NumericalEarth's
#      similarity theory over ice, not a constant); the one that best fits NSIDC is what the observations ask
#      for. Where free drift fits badly (the coast), internal stress carries the balance: a rheology question.
#   Values used (2026-12-28): B-SOSE i156 Ca 2e-3 (SEAICE_drag x rhoAir 1.3), Cw 5.5e-3 (MITgcm default), θ 17°;
#   the run Cw 3.24e-3 (NumericalEarth sea_ice_dynamics default), θ 17°, Ca from similarity theory.
#
# DATA. NSIDC-0116 v4.1 yearly files icemotion_daily_sh_25km_<YYYY>0101_<YYYY>1231_v4.1.nc in MOTION_DIR (default
# so_data_path("nsidc_icemotion") if it exists, else BSOSE_DIR); Earthdata login, so fetched by hand. Without them parts A and B run on the run and
# B-SOSE only. u, v there are along the grid's x and y: the tool turns them to east and north from the file's own
# latitude, longitude and x, y coordinates, and checks the axes are perpendicular. CHECK: NSIDC's θ should come out
# 10-40° left of the wind; a warning is printed if it does not (the rotation would be wrong). Passive-microwave drift
# is least reliable within ~50 km of the coast and at the ice edge. Vectors whose icemotion_error_estimate is 1000 or more
# (no input vector within 1250 km: pure interpolation) are dropped.
#
# WRITES OUTDIR/<RUN>_ice_drift_fit.png: per region, |F| and θ by month (run, B-SOSE, NSIDC), and the winter
# free-drift northward velocity and rms error against NSIDC (or the run) as functions of Ca, one line per (Cw, θ).
# ENV: DIR, OUTDIR, BSOSE_DIR, ERA5_DIR, MOTION_DIR, WINTER (6,7,8,9,10), STRIDE (4: every 4th cell of the run and
# B-SOSE grids), ICE_NORTH (-55), COAST_CELLS (13), CA (1,1.25,1.5,2,2.5,3; x 1e-3), CW (3.24,5.5; x 1e-3), THETA (0,17,25)
# ==============================================================================================

@isdefined(run_file) || include(joinpath(@__DIR__, "..", "src", "run_registry.jl"))   # run_file: output/<run>/
using NCDatasets, CairoMakie, Dates, Printf, Statistics

ENV["HDF5_USE_FILE_LOCKING"] = "FALSE"

include(joinpath(@__DIR__, "..", "src", "data_paths.jl"))   # so_data_path
include(joinpath(@__DIR__, "score.jl"))                     # score: scorecard lines

RUN = isempty(ARGS) ? get(ENV, "RUN", "") : ARGS[1]
isempty(RUN) && error("give the run name: julia --project=. tools/ice_drift_fit.jl <RUN>")
DIR        = get(ENV, "DIR", ".")
OUTDIR     = get(ENV, "OUTDIR", "plots")
BSOSE_DIR  = get(ENV, "BSOSE_DIR", "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
ERA5_DIR   = get(ENV, "ERA5_DIR", so_data_path("era5"))
MOTION_DIR = get(ENV, "MOTION_DIR",
                 isdir(so_data_path("nsidc_icemotion")) ? so_data_path("nsidc_icemotion") : BSOSE_DIR)
WINTER     = parse.(Int, split(get(ENV, "WINTER", "6,7,8,9,10"), ','))
STRIDE     = parse(Int, get(ENV, "STRIDE", "4"))
ICE_NORTH  = parse(Float64, get(ENV, "ICE_NORTH", "-55"))
COAST_CELLS = parse(Int, get(ENV, "COAST_CELLS", "13"))
CA    = 1e-3 .* parse.(Float64, split(get(ENV, "CA", "1,1.25,1.5,2,2.5,3"), ','))
CW    = 1e-3 .* parse.(Float64, split(get(ENV, "CW", "3.24,5.5"), ','))
THETA = parse.(Float64, split(get(ENV, "THETA", "0,17,25"), ','))
const PACK = (-65.0, -61.0)
const ρa, ρw, ρi, Ω = 1.3, 1026.0, 900.0, 7.292e-5
const AMIN, HMIN = 0.15, 0.05
const MIN_SAMPLES = 50
const REGIONS = ("coast", "pack 65-61S", "all")

g(A) = Float64.(coalesce.(A, NaN))
nanmean(x) = (y = filter(isfinite, x); isempty(y) ? NaN : mean(y))
ym_of(d) = (year(d), month(d))
label(ym) = @sprintf("%04d-%02d", ym...)
inregion(r, f) = (f & (UInt8(1) << (r - 1))) != 0

# ── the run: grid, regions ───────────────────────────────────────────────────────────────────────
ice_path, eke_path = run_file(RUN, "sea_ice"; dir = DIR), run_file(RUN, "eke"; dir = DIR)
isfile(ice_path) || error("$ice_path not found; set DIR to the run directory")
isfile(eke_path) || error("$eke_path not found; set DIR to the run directory")
ds = NCDataset(ice_path)
λ = g(ds["λ_caa"][:]); φ = g(ds["φ_aca"][:]); Nx, Ny = length(λ), length(φ)
start = DateTime(string(ds.attrib["start_date"]))
ts = g(ds["time"][:]); Nt = length(ts)
wet = g(ds["bottom_height"][:, :])[1:Nx, 1:Ny] .< 0
datetime(t) = start + Millisecond(round(Int, 1000t))
span = (datetime(ts[1]), datetime(ts[end]))
issorted(λ) && issorted(φ) || error("the run's λ, φ are not ascending")

"Chebyshev distance in cells to the nearest land cell, up to nmax (typemax beyond)."
function land_distance(wet, nmax)
    d = fill(typemax(Int), size(wet)); d[.!wet] .= 0
    nx, ny = size(wet)
    for k in 1:nmax
        new = Tuple{Int, Int}[]
        for j in 1:ny, i in 1:nx
            d[i, j] == typemax(Int) || continue
            any(d[ii, jj] == k - 1 for ii in max(1, i-1):min(nx, i+1), jj in max(1, j-1):min(ny, j+1)) && push!(new, (i, j))
        end
        foreach(c -> (d[c...] = k), new)
    end
    return d
end
dist = land_distance(wet, COAST_CELLS)
flags = zeros(UInt8, Nx, Ny)                   # bit 1 coast, 2 pack, 3 all
for j in 1:Ny, i in 1:Nx
    (wet[i, j] && φ[j] <= ICE_NORTH) || continue
    f = UInt8(4)
    dist[i, j] <= COAST_CELLS && (f |= UInt8(1))
    dist[i, j] > COAST_CELLS && PACK[1] <= φ[j] <= PACK[2] && (f |= UInt8(2))
    flags[i, j] = f
end
nearest(v, x) = (k = searchsortedfirst(v, x); k == 1 ? 1 : k > length(v) ? length(v) :
                 (abs(v[k] - x) < abs(v[k-1] - x) ? k : k - 1))
runcell(lon, lat) = (nearest(λ, lon), nearest(φ, lat))
inside(lon, lat) = λ[1] <= lon <= λ[end] && φ[1] <= lat <= ICE_NORTH

# ── samples ────────────────────────────────────────────────────────────────────────────────────
struct Samples
    z  :: Vector{ComplexF64}        # ice velocity, m/s
    W  :: Vector{ComplexF64}        # 10 m wind, m/s
    Uw :: Vector{ComplexF64}        # ocean surface current, m/s (NaN: none)
    h  :: Vector{Float64}           # ice thickness per ice area, m (NaN: no free drift)
    f  :: Vector{Float64}
    ym :: Vector{Tuple{Int, Int}}
    reg :: Vector{UInt8}
end
Samples() = Samples(ComplexF64[], ComplexF64[], ComplexF64[], Float64[], Float64[], Tuple{Int, Int}[], UInt8[])
function push_sample!(S, z, W, Uw, h, lat, ym, reg)
    (isfinite(z) && isfinite(W)) || return
    push!(S.z, z); push!(S.W, W); push!(S.Uw, Uw); push!(S.h, h); push!(S.f, 2Ω * sind(lat)); push!(S.ym, ym); push!(S.reg, reg)
end

# ── ERA5: daily means and the hours of the run's snapshots, south of ICE_NORTH ───────────────────
function era5_files(short)
    cand = Dict{Int, Vector{Tuple{Int, String}}}()
    isdir(ERA5_DIR) || error("ERA5_DIR $ERA5_DIR not found")
    for f in readdir(ERA5_DIR; join = true)
        endswith(f, ".nc") || continue
        NCDataset(f) do d
            haskey(d, short) || return
            lo, la = g(d["longitude"][:]), g(d["latitude"][:])
            (minimum(lo) <= λ[1] && maximum(lo) >= λ[end] && minimum(la) <= φ[1] + 0.5 && maximum(la) >= ICE_NORTH) || return
            push!(get!(cand, year(first(d["valid_time"][:])), Tuple{Int, String}[]), (length(d["valid_time"]), f))
        end
    end
    return Dict(y => sort(c; rev = true)[1][2] for (y, c) in cand)      # per year the file with the most hours
end
fu, fv = era5_files("u10"), era5_files("v10")
years = year(span[1] - Day(6)):year(span[2])
all(y -> haskey(fu, y) && haskey(fv, y), years) || error("ERA5 u10/v10 missing for some of $(collect(years)) in $ERA5_DIR")
elon, elat = NCDataset(fu[first(years)]) do d; g(d["longitude"][:]), g(d["latitude"][:]) end
eiv = findall(x -> λ[1] - 0.5 <= x <= λ[end] + 0.5, elon); ei = first(eiv):last(eiv)
ejv = findall(y -> φ[1] - 0.5 <= y <= ICE_NORTH + 0.5, elat); ej = first(ejv):last(ejv)
eI(lon) = argmin(abs.(elon[ei] .- lon)); eJ(lat) = argmin(abs.(elat[ej] .- lat))
eIr, eJr = eI.(λ), eJ.(φ)                      # ERA5 cell of each run column, row
snaps = Set(round(datetime(t), Hour) for t in ts)
daily = Dict{Date, Matrix{ComplexF32}}()
hourly = Dict{DateTime, Matrix{ComplexF32}}()
for y in years
    du, dv = NCDataset(fu[y]), NCDataset(fv[y])
    tt = DateTime.(du["valid_time"][:])
    tt == DateTime.(dv["valid_time"][:]) || error("ERA5 u10 and v10 $y hold different hours")
    byday = Dict{Date, Vector{Int}}()
    for (h, t) in enumerate(tt)
        Date(span[1]) - Day(6) <= Date(t) <= Date(span[2]) && push!(get!(byday, Date(t), Int[]), h)
    end
    for (d, hs) in byday
        r = first(hs):last(hs)
        U = complex.(g(du["u10"][ei, ej, r]), g(dv["v10"][ei, ej, r]))
        length(hs) >= 20 && (daily[d] = ComplexF32.(dropdims(mean(U; dims = 3); dims = 3)))
        for (q, h) in enumerate(r)
            tt[h] in snaps && (hourly[tt[h]] = ComplexF32.(U[:, :, q]))
        end
    end
    close(du); close(dv)
end
@info "ERA5: $(length(daily)) daily means, $(length(hourly)) snapshot hours"

# ── the run's ocean current: 30-day mean top cell ────────────────────────────────────────────────
ewin, etop = NCDataset(eke_path) do de
    te = g(de["time"][:])
    win = haskey(de.attrib, "averaging_window_seconds") ? Float64(de.attrib["averaging_window_seconds"]) : 30 * 86400.0
    Nz = size(de["u"], 3)
    [(te[n] - win, te[n]) for n in eachindex(te)],
    [complex.(g(de["u"][1:Nx, 1:Ny, Nz, n]), g(de["v"][1:Nx, 1:Ny, Nz, n])) for n in eachindex(te)]
end
"the 30-day window holding run time t (s), else the one whose centre is nearest"
function window(t)
    w = findfirst(b -> b[1] < t <= b[2], ewin)
    w === nothing ? argmin([abs((b[1] + b[2]) / 2 - t) for b in ewin]) : w
end

# ── NSIDC grid first, so the run loop can keep the run's state at its cells ─────────────────────
mfiles = isdir(MOTION_DIR) ? sort(filter(f -> occursin(r"^icemotion_daily_sh_25km_\d{8}_\d{8}_v4\.1\.nc$", f), readdir(MOTION_DIR))) : String[]
have_obs = !isempty(mfiles)
have_obs || @warn "no NSIDC-0116 v4.1 files in $MOTION_DIR (icemotion_daily_sh_25km_<YYYY>0101_<YYYY>1231_v4.1.nc): run and B-SOSE only"
ncells = Tuple{Int, Int, Int, Int}[]            # (NSIDC x, y, run i, j)
axang = Tuple{Float64, Float64}[]               # angle from east of the cell's +x and +y axes, rad
nlat = Float64[]
if have_obs
    NCDataset(joinpath(MOTION_DIR, mfiles[1])) do d
        lat, lon = g(d["latitude"][:, :]), mod.(g(d["longitude"][:, :]), 360)
        haskey(d, "x") && haskey(d, "y") || error("$(mfiles[1]) has no x, y coordinates: cannot orient u, v")
        xs, ys = g(d["x"][:]), g(d["y"][:])
        (length(xs), length(ys)) == size(lat) || error("NSIDC x, y ($(length(xs)), $(length(ys))) do not match latitude $(size(lat))")
        sx, sy = xs[end] > xs[1] ? 1 : -1, ys[end] > ys[1] ? 1 : -1
        dlon(a, b) = mod(b - a + 180, 360) - 180
        nsin = Float64[]
        for j in 2:size(lat, 2)-1, i in 2:size(lat, 1)-1
            inside(lon[i, j], lat[i, j]) || continue
            ir, jr = runcell(lon[i, j], lat[i, j]); flags[ir, jr] == 0 && continue
            ax = atan(sx * (lat[i+1, j] - lat[i-1, j]), sx * dlon(lon[i-1, j], lon[i+1, j]) * cosd(lat[i, j]))
            ay = atan(sy * (lat[i, j+1] - lat[i, j-1]), sy * dlon(lon[i, j-1], lon[i, j+1]) * cosd(lat[i, j]))
            push!(nsin, sin(ay - ax))
            push!(ncells, (i, j, ir, jr)); push!(axang, (ax, ay)); push!(nlat, lat[i, j])
        end
        isempty(ncells) && error("no NSIDC cell falls in the run's iced region")
        minimum(abs, nsin) > 0.98 || error(@sprintf("NSIDC grid axes not perpendicular (min |sin| %.3f): check the rotation", minimum(abs, nsin)))
        @info @sprintf("NSIDC: %d cells in the domain, axes perpendicular (sin %+.3f to %+.3f)", length(ncells), extrema(nsin)...)
    end
end
nstate = Dict{Date, Tuple{Vector{Float32}, Vector{Float32}, Int}}()   # run h, ℵ at the NSIDC cells, window

# ── the run's samples ───────────────────────────────────────────────────────────────────────────
rd(name, n) = (v = ds[name]; g(ndims(v) == 4 ? v[:, :, 1, n] : v[:, :, n]))
centre_u(U) = size(U, 1) == Nx + 1 ? (U[1:Nx, 1:Ny] .+ U[2:Nx+1, 1:Ny]) ./ 2 : U[1:Nx, 1:Ny]
centre_v(V) = size(V, 2) == Ny + 1 ? (V[1:Nx, 1:Ny] .+ V[1:Nx, 2:Ny+1]) ./ 2 : V[1:Nx, 1:Ny]
rows = [j for j in 1:STRIDE:Ny if φ[j] <= ICE_NORTH]
R = Samples()
for n in 1:Nt
    dt = datetime(ts[n]); w = window(ts[n])
    H, A = rd("h", n)[1:Nx, 1:Ny], rd("ℵ", n)[1:Nx, 1:Ny]
    have_obs && (nstate[Date(dt)] = (Float32[H[c[3], c[4]] for c in ncells], Float32[A[c[3], c[4]] for c in ncells], w))
    Wh = get(hourly, round(dt, Hour), nothing); Wh === nothing && continue
    U, V = centre_u(rd("u", n)), centre_v(rd("v", n))
    for j in rows, i in 1:STRIDE:Nx
        (flags[i, j] != 0 && A[i, j] >= AMIN && H[i, j] >= HMIN) || continue
        push_sample!(R, complex(U[i, j], V[i, j]), ComplexF64(Wh[eIr[i], eJr[j]]), etop[w][i, j], H[i, j], φ[j], ym_of(dt), flags[i, j])
    end
end
close(ds)
@info "run: $(length(R.z)) iced samples"

# ── NSIDC samples ───────────────────────────────────────────────────────────────────────────────
O = Samples()
O2 = Samples()                                  # the same with v reversed (orientation check, below)
const NZERO = Ref(0)                            # NSIDC vectors dropped for being exactly zero
if have_obs
    eIo = [eI(λ[c[3]]) for c in ncells]; eJo = [eJ(φ[c[4]]) for c in ncells]
    for f in mfiles
        NCDataset(joinpath(MOTION_DIR, f)) do d
            # the file says calendar = "julian" (it means Julian days): decoded as the Julian CALENDAR that puts every
            # day 13 days off; read the raw day count instead
            tu = d["time"].attrib["units"]
            startswith(tu, "days since 1970-01-01") || error("NSIDC time units are \"$tu\", not days since 1970-01-01")
            tt = [DateTime(1970, 1, 1) + Day(round(Int, x)) for x in d["time"].var[:]]
            for (n, t) in enumerate(tt)
                (span[1] - Day(1) < t <= span[2]) || continue
                Wd = get(daily, Date(t), nothing); Wd === nothing && continue
                st = get(nstate, Date(t), nothing)
                u, v = g(d["u"][:, :, n]), g(d["v"][:, :, n])
                err = g(d["icemotion_error_estimate"][:, :, n])
                for (q, c) in enumerate(ncells)
                    uq, vq = u[c[1], c[2]], v[c[1], c[2]]
                    (isfinite(uq) && isfinite(vq) && abs(uq) < 200 && abs(vq) < 200 && err[c[1], c[2]] < 1000) || continue
                    # exact zeros: no motion retrieved (coast, marginal ice), not ice at rest; they dilute F and R²
                    uq == 0 && vq == 0 && (NZERO[] += 1; continue)
                    ax, ay = axang[q]
                    z = complex(uq * cos(ax) + vq * cos(ay), uq * sin(ax) + vq * sin(ay)) / 100
                    h, Uw = NaN, complex(NaN, NaN)
                    if st !== nothing && st[2][q] >= AMIN && st[1][q] >= HMIN
                        h, Uw = Float64(st[1][q]), etop[st[3]][c[3], c[4]]
                    end
                    push_sample!(O, z, ComplexF64(Wd[eIo[q], eJo[q]]), Uw, h, nlat[q], ym_of(t), flags[c[3], c[4]])
                    zr = complex(uq * cos(ax) - vq * cos(ay), uq * sin(ax) - vq * sin(ay)) / 100
                    push_sample!(O2, zr, ComplexF64(Wd[eIo[q], eJo[q]]), Uw, h, nlat[q], ym_of(t), flags[c[3], c[4]])
                end
            end
        end
    end
    @info "NSIDC: $(length(O.z)) samples, $(count(isfinite, O.h)) where the run has ice (free drift); $(NZERO[]) exactly-zero vectors dropped"
end

# ── B-SOSE samples ──────────────────────────────────────────────────────────────────────────────
function bfile(token, tag)
    want = lowercase("$(token)_bsoseI156_$(tag).nc")
    hits = filter(f -> lowercase(f) == want, readdir(BSOSE_DIR))
    isempty(hits) ? "" : joinpath(BSOSE_DIR, first(hits))
end
opens(p) = !isempty(p) && (try NCDataset(_ -> true, p) catch; false end)
pick(d, names) = d[first(k for k in names if haskey(d, k))]
B = Samples()
xc, yc = NCDataset(joinpath(BSOSE_DIR, "surfTflx_bsoseI156_2013to2024_monthly.nc")) do d
    x = g(d["XC"][:]); y = g(d["YC"][:])
    (ndims(x) == 1 ? x : x[:, 1]), (ndims(y) == 1 ? y : y[1, :])
end
Irv = findall(x -> λ[1] <= x <= λ[end], xc); Jrv = findall(y -> φ[1] <= y <= ICE_NORTH, yc)
Ib = first(Irv):min(last(Irv) + 1, length(xc)); Jb = first(Jrv):min(last(Jrv) + 1, length(yc))
nI, nJ = length(Ib) - 1, length(Jb) - 1          # cells with both faces in the slab
bcell = [runcell(xc[Ib[i]], yc[Jb[j]]) for i in 1:nI, j in 1:nJ]
eIb = [eI(xc[Ib[i]]) for i in 1:nI]; eJb = [eJ(yc[Jb[j]]) for j in 1:nJ]
cu(U) = (U[1:nI, 1:nJ] .+ U[2:nI+1, 1:nJ]) ./ 2
cv(V) = (V[1:nI, 1:nJ] .+ V[1:nI, 2:nJ+1]) ./ 2
bcur = Dict{Tuple{Int, Int}, Matrix{ComplexF64}}()   # monthly top-level current, by month of the record's centre
mU, mV = bfile("Uvel", "2013to2024_monthly"), bfile("Vvel", "2013to2024_monthly")
if opens(mU) && opens(mV)
    NCDataset(mU) do du; NCDataset(mV) do dv
        Uo = pick(du, ("UVEL", "Uvel")); Vo = pick(dv, ("VVEL", "Vvel"))
        for (n, s) in enumerate(DateTime.(dv["time"][:]))
            k = ym_of(s - Day(15))
            span[1] - Month(1) <= s <= span[2] + Month(1) || continue
            bcur[k] = complex.(cu(g(Uo[Ib, Jb, 1, n])), cv(g(Vo[Ib, Jb, 1, n])))
        end
    end end
else
    @warn "B-SOSE monthly Uvel/Vvel not readable: no free drift for B-SOSE"
end
for y in year(span[1]):year(span[2])
    toks = ("SIuice", "SIvice", "SIheff", "SIArea")
    bad = [t for t in toks if !opens(bfile(t, "$(y)_5day"))]
    isempty(bad) || (@warn "B-SOSE $y skipped: $(join(bad, ", ")) 5-day missing"; continue)
    F = Dict(t => NCDataset(bfile(t, "$(y)_5day")) for t in toks)
    Uv = pick(F["SIuice"], ("SIuice", "SIUICE")); Vv = pick(F["SIvice"], ("SIvice", "SIVICE"))
    Hv = pick(F["SIheff"], ("SIheff", "SIHeff", "SIHEFF")); Av = pick(F["SIArea"], ("SIarea", "SIArea", "SIAREA"))
    stamps = DateTime.(F["SIvice"]["time"][:])
    for (n, s) in enumerate(stamps)
        (span[1] <= s - Day(5) && s <= span[2]) || continue
        days = [Date(s) - Day(q) for q in 1:5]
        all(d -> haskey(daily, d), days) || continue
        W5 = sum(daily[d] for d in days) ./ 5
        U, V = cu(g(Uv[Ib, Jb, n])), cv(g(Vv[Ib, Jb, n]))
        H, A = g(Hv[Ib, Jb, n])[1:nI, 1:nJ], g(Av[Ib, Jb, n])[1:nI, 1:nJ]
        cur = get(bcur, ym_of(s - Hour(60)), nothing)
        for j in 1:STRIDE:nJ, i in 1:STRIDE:nI
            ir, jr = bcell[i, j]
            (flags[ir, jr] != 0 && A[i, j] >= AMIN && H[i, j] / A[i, j] >= HMIN) || continue
            Uw = cur === nothing ? complex(NaN, NaN) : cur[i, j]
            push_sample!(B, complex(U[i, j], V[i, j]), ComplexF64(W5[eIb[i], eJb[j]]), Uw, H[i, j] / A[i, j],
                         yc[Jb[j]], ym_of(s - Hour(60)), flags[ir, jr])
        end
    end
    foreach(close, values(F))
end
@info "B-SOSE: $(length(B.z)) iced samples"

SETS = [("run", R, :royalblue), ("B-SOSE", B, :black)]
months = sort(unique(vcat(R.ym, B.ym)))

# ── A. wind factor and turning ──────────────────────────────────────────────────────────────────
sel(S, r, mset) = [k for k in eachindex(S.z) if inregion(r, S.reg[k]) && S.ym[k] in mset]
function regress(S, idx)
    n = length(idx); nanc = complex(NaN, NaN)
    n < MIN_SAMPLES && return (; n, F = nanc, c = nanc, R2 = NaN)
    z, W = S.z[idx], S.W[idx]
    zm, Wm = mean(z), mean(W)
    F = sum((z .- zm) .* conj.(W .- Wm)) / sum(abs2, W .- Wm)
    c = zm - F * Wm
    return (; n, F, c, R2 = 1 - sum(abs2, z .- (F .* W .+ c)) / sum(abs2, z .- zm))
end
winter = [m for m in months if m[2] in WINTER]
# NSIDC orientation, decided by the data: as documented (u along +x, v along +y), or v reversed (toward -y, as a row
# flip in the netCDF without flipping v would leave it). A reflection cannot be fitted by the rotation F, so the wrong
# one fits the wind badly (2014 first pass: |F| 0.5 %, R² 0.16 where the run and B-SOSE give 2.4-3.6 % and 0.7-0.8).
if have_obs
    qi, qr = regress(O, sel(O, 3, winter)), regress(O2, sel(O2, 3, winter))
    println(@sprintf("\nNSIDC u, v orientation, winter, all ice: as documented |F| %.2f%% θ %.0f° R² %.2f | v reversed |F| %.2f%% θ %.0f° R² %.2f",
                     100abs(qi.F), rad2deg(angle(qi.F)), qi.R2, 100abs(qr.F), rad2deg(angle(qr.F)), qr.R2))
    # Checked on the 2014 file (July, 90-150E): as documented, 67-64S drifts west at 4.6 cm/s and 63-60S west at 5.7;
    # v reversed would send the coastal ice EAST at 2.1 cm/s, against the coastal current. So the documented
    # orientation is kept whatever the fit says; a reversed fit far better is only reported.
    qr.R2 > qi.R2 + 0.05 && @warn "NSIDC: v reversed fits the wind better; the documented orientation is kept (see the comment)"
    θc = rad2deg(angle(regress(O, sel(O, 3, winter)).F))
    if !(-90 < θc < 90)
        @warn @sprintf("NSIDC drift sits %.0f° from the wind: u and v both reversed, flipping them", θc)
        O.z .= .-O.z
    end
    push!(SETS, ("NSIDC", O, :darkorange))
end
REG = Dict((s, r, m) => regress(S, sel(S, r, [m])) for (s, S, _) in SETS for r in eachindex(REGIONS) for m in months)
REGW = Dict((s, r) => regress(S, sel(S, r, winter)) for (s, S, _) in SETS for r in eachindex(REGIONS))
pct(F) = 100abs(F); deg(F) = rad2deg(angle(F))

bar = "="^140
println("\n", bar)
println("ICE DRIFT AGAINST THE WIND: $RUN, B-SOSE", have_obs ? " and NSIDC-0116 (observed)" : "", ", $(Date(span[1])) to $(Date(span[2]))")
println("  A. u_ice = F U10 + c (complex least squares): |F| % of the wind, θ ° (+ = left of the wind), R² explained by the wind,")
println("     c cm/s (east, north): what the wind does not explain. Regions: coast <= $COAST_CELLS cells from land, pack $(PACK[1])-$(PACK[2]) beyond, all south of $ICE_NORTH")
println(bar)
for r in eachindex(REGIONS)
    println("\n  $(REGIONS[r])")
    print("  month    ")
    for (s, _, _) in SETS; print(@sprintf("| %-7s   n  |F|%%    θ°   R²   c_u   c_v ", s)); end
    println()
    for (lab, key) in [[(label(m), (s, r) -> REG[(s, r, m)]) for m in months]; [("winter", (s, r) -> REGW[(s, r)])]]
        print(rpad("  " * lab, 11))
        for (s, _, _) in SETS
            q = key(s, r)
            print(@sprintf("| %7d %5.2f %5.0f %4.2f %5.1f %5.1f ", q.n, pct(q.F), deg(q.F), q.R2, 100real(q.c), 100imag(q.c)))
        end
        println()
    end
end
if have_obs
    θo = deg(REGW[("NSIDC", 3)].F)
    (isfinite(θo) && 0 < θo < 90) || @warn @sprintf("NSIDC's winter turning is %.0f°, not left of the wind: the u, v rotation may be wrong", θo)
end
for r in (1, 2)
    key = r == 1 ? "coast" : "pack"
    score(RUN, "2.ice", "drift_windfactor_$(key)", pct(REGW[("run", r)].F))
    score(RUN, "2.ice", "drift_windfactor_$(key)_BSOSE", pct(REGW[("B-SOSE", r)].F))
    have_obs && score(RUN, "2.ice", "drift_windfactor_$(key)_NSIDC", pct(REGW[("NSIDC", r)].F))
end

# ── B. free drift, swept ────────────────────────────────────────────────────────────────────────
function free_drift(W, Uw, h, f, Ca, Cw, θ)
    τa = ρa * Ca * abs(W) * W
    e = cis(sign(f) * deg2rad(θ))
    mf = ρi * h * f
    ui = Uw + 0.02W
    for _ in 1:40
        D = ρw * Cw * max(abs(Uw - ui), 1e-3)
        ui = (ui + (τa + D * e * Uw) / (D * e + im * mf)) / 2
    end
    return ui
end
combos = [(a, w, t) for t in THETA for w in CW for a in CA]
# winter scores per (set, region, combo): mean v pred, mean v set, rms |pred - set|, n
FD = Dict{Tuple{String, Int, Int}, NTuple{4, Float64}}()
for (s, S, _) in SETS, r in eachindex(REGIONS)
    idx = [k for k in sel(S, r, winter) if isfinite(S.h[k]) && isfinite(S.Uw[k])]
    for (q, (a, w, t)) in enumerate(combos)
        length(idx) < MIN_SAMPLES && (FD[(s, r, q)] = (NaN, NaN, NaN, Float64(length(idx))); continue)
        p = [free_drift(S.W[k], S.Uw[k], S.h[k], S.f[k], a, w, t) for k in idx]
        FD[(s, r, q)] = (100mean(imag, p), 100mean(imag.(S.z[idx])), 100sqrt(mean(abs2, p .- S.z[idx])), Float64(length(idx)))
    end
end

println("\n", bar)
println("  B. FREE DRIFT, months $(join(WINTER, ',')): no internal stress; forcing ERA5 + the run's current and h (run, NSIDC) or B-SOSE's (B-SOSE).")
println("     per set: v = mean northward ice velocity cm/s, free drift against the set's own; rms = vector error cm/s")
println(bar)
for r in eachindex(REGIONS)
    println("\n  $(REGIONS[r])")
    print("    Ca      Cw     θ ")
    for (s, _, _) in SETS; print(@sprintf("| %-6s v_fd  v_set   rms ", s)); end
    println()
    for (q, (a, w, t)) in enumerate(combos)
        print(@sprintf("  %5.2fe-3 %5.2fe-3 %3.0f ", 1e3a, 1e3w, t))
        for (s, _, _) in SETS
            v = FD[(s, r, q)]; print(@sprintf("|        %5.2f %5.2f %5.2f ", v[1], v[2], v[3]))
        end
        println()
    end
    println("    best Ca by rms, for each (Cw, θ):")
    for t in THETA, w in CW
        print(@sprintf("      Cw %.2fe-3 θ %2.0f:", 1e3w, t))
        for (s, _, _) in SETS
            qs = [q for (q, c) in enumerate(combos) if c[2] == w && c[3] == t]
            rms = [FD[(s, r, q)][3] for q in qs]
            any(isfinite, rms) || (print(@sprintf("  %s --", s)); continue)
            qb = qs[argmin(replace(rms, NaN => Inf))]
            print(@sprintf("  %s %.2fe-3 (rms %.2f, v %.2f vs %.2f)", s, 1e3 * combos[qb][1], FD[(s, r, qb)][3], FD[(s, r, qb)][1], FD[(s, r, qb)][2]))
        end
        println()
    end
end
let r = 2, qs = [q for (q, c) in enumerate(combos) if c[2] == CW[1] && c[3] == 17.0]
    for (s, _, _) in SETS
        isempty(qs) && break
        rms = [FD[(s, r, q)][3] for q in qs]
        any(isfinite, rms) || continue
        score(RUN, "2.ice", "drift_bestCa_pack_$(replace(s, "-" => ""))", 1e3 * combos[qs[argmin(replace(rms, NaN => Inf))]][1])
    end
end
println()

# ── figure ─────────────────────────────────────────────────────────────────────────────────────
mkpath(OUTDIR)
x = 1:length(months)
ticks = (x[1:2:end], label.(months)[1:2:end])
ref = have_obs ? "NSIDC" : "run"
fig = Figure(size = (1900, 330 * length(REGIONS) + 150), fontsize = 13)
Label(fig[0, 1:4], "$RUN: ice drift against the ERA5 wind ($(Date(span[1])) to $(Date(span[2])))"; font = :bold, fontsize = 15)
pal = Makie.wong_colors()
for r in eachindex(REGIONS)
    a1 = Axis(fig[r, 1]; title = "$(REGIONS[r]): wind factor |F|", ylabel = "% of wind speed", xticks = ticks, xticklabelrotation = π/6)
    a2 = Axis(fig[r, 2]; title = "$(REGIONS[r]): turning θ (+ = left of wind)", ylabel = "°", xticks = ticks, xticklabelrotation = π/6)
    for (s, _, col) in SETS
        scatterlines!(a1, x, [pct(REG[(s, r, m)].F) for m in months]; color = col, label = s, markersize = 6)
        scatterlines!(a2, x, [deg(REG[(s, r, m)].F) for m in months]; color = col, label = s, markersize = 6)
    end
    hlines!(a2, [0]; color = :grey70)
    r == 1 && axislegend(a1; position = :lt, labelsize = 11)
    a3 = Axis(fig[r, 3]; title = "$(REGIONS[r]): winter mean northward drift, free drift on $ref's samples", xlabel = "Ca (10⁻³)", ylabel = "cm/s")
    a4 = Axis(fig[r, 4]; title = "$(REGIONS[r]): winter rms error against $ref", xlabel = "Ca (10⁻³)", ylabel = "cm/s")
    for (c, (w, t)) in enumerate([(w, t) for t in THETA for w in CW])
        qs = [q for (q, cb) in enumerate(combos) if cb[2] == w && cb[3] == t]
        lab = @sprintf("Cw %.2f, θ %.0f°", 1e3w, t)
        col = pal[mod1(c, length(pal))]
        lines!(a3, 1e3 .* CA, [FD[(ref, r, q)][1] for q in qs]; color = col, label = lab)
        lines!(a4, 1e3 .* CA, [FD[(ref, r, q)][3] for q in qs]; color = col, label = lab)
    end
    for (s, _, col) in SETS
        v = FD[(s, r, 1)][2]
        isfinite(v) && hlines!(a3, [v]; color = col, linestyle = :dash, linewidth = 2, label = "$s ice")
    end
    hlines!(a3, [0]; color = :grey70)
    r == 1 && axislegend(a3; position = :rt, labelsize = 9, nbanks = 2)
end
out = joinpath(OUTDIR, "$(RUN)_ice_drift_fit.png"); save(out, fig); @info "wrote $out"
