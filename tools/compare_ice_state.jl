# ==============================================================================================
# compare_ice_state.jl -- the runs' sea-ice thickness and drift against B-SOSE's, as maps and lines.
#
#     julia --project=. tools/compare_ice_state.jl cpl_mitmelt
#     julia --project=. tools/compare_ice_state.jl cpl_melt cpl_mitmelt cpl_icenudge
#
# Not part of run_diagnostics: run it by hand, on the login node.
#
# THICKNESS is h·ℵ, the ice volume per cell area, because that is what B-SOSE's SIheff is (MITgcm's effective
# thickness); a cell without ice counts as 0. DRIFT is the ice velocity on cell centres (run: the daily u, v of
# <RUN>_sea_ice.nc averaged off the faces; B-SOSE: 5-day SIuice, SIvice averaged off theirs), and a month's drift is
# the mean over the records in which the cell is iced (h·ℵ, SIheff > ICED, default 0.01 m); a cell iced in fewer than
# a third of the month's records gets no drift (B-SOSE's free drift in nearly bare cells is noise).
# B-SOSE (1/6°, like the run) is taken at the nearest B-SOSE cell; a month's B-SOSE mean is its 5-day records whose
# centre (stamp - 2.5 days) falls in that month. Cells wet in both bathymetries only.
#
# WRITES, per run, in OUTDIR/<RUN>/ (default plots/<RUN>/):
#   <RUN>_ice_thickness_maps.png  monthly Δ(h·ℵ), run − B-SOSE (red: run thicker), m          (H_LIM, default 1.0)
#   <RUN>_ice_speed_maps.png      monthly Δ|u|, m/s (red: run faster), run drift arrows black,
#                                 B-SOSE's green                                               (VEL_LIM, default 0.10)
#   <RUN>_ice_v_maps.png          monthly Δv, m/s (red: run more northward)                   (VEL_LIM)
#   <RUN>_ice_u_maps.png          monthly Δu, m/s (red: run more eastward)                    (VEL_LIM)
#   <RUN>_ice_extent_maps.png     monthly ice cover (monthly-mean concentration ≥ EDGE, 0.15): both, run only (red),
#                                 B-SOSE only (blue); extents and the integrated ice-edge error in each title
#   <RUN>_ice_seasons.png         the fields themselves, per season the run covers (JJA, SON, DJF, MAM): run h·ℵ,
#                                 B-SOSE h·ℵ, run speed + arrows, B-SOSE speed + arrows (0 to SPEED_MAX, 0.30 m/s)
# and, for all the runs given, in OUTDIR/ice_state/:
#   ice_state_zonal_<runs>.png    zonal means against latitude per season: h·ℵ, u, v; runs in colour, B-SOSE black
#                                 (B-SOSE over the first run's months of that season)
#   ice_state_bands_<runs>.png    monthly band means (BANDS, default 70-65S, 65-60S, 60-55S): h·ℵ, u, v
# and prints the band means as a table. Every velocity, in the figures and the table, is in m/s.
# Arrows are drawn every ARROW_STEP cells (default 10) in degrees, ARROW_DEG (default 1.5) per ARROW_REF m/s (0.2).
#
# ENV: DIR (run files, .), OUTDIR (plots), BSOSE_DIR (PACE data dir), ICED (0.01), MIN_DAYS (20),
#      BANDS (-70,-65,-60,-55), H_LIM, VEL_LIM, SPEED_MAX, ARROW_STEP, ARROW_DEG, ARROW_REF
# ==============================================================================================

using NCDatasets, CairoMakie, Dates, Printf, Statistics

ENV["HDF5_USE_FILE_LOCKING"] = "FALSE"

const RUNS = isempty(ARGS) ? split(get(ENV, "RUN", "")) : ARGS
isempty(RUNS) && error("give one or more run names: julia --project=. tools/compare_ice_state.jl <RUN> [RUN...]")
@isdefined(run_file) || include(joinpath(@__DIR__, "..", "src", "run_registry.jl"))   # run_file: output/<run>/, short names

const DIR        = get(ENV, "DIR", ".")
const OUTDIR     = get(ENV, "OUTDIR", "plots")
const BSOSE_DIR  = get(ENV, "BSOSE_DIR", "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
const ICED       = parse(Float64, get(ENV, "ICED", "0.01"))
const MIN_DAYS   = parse(Int, get(ENV, "MIN_DAYS", "20"))
const BANDS      = (b = parse.(Float64, split(get(ENV, "BANDS", "-70,-65,-60,-55"), ','));
                    [(b[k], b[k+1]) for k in 1:length(b)-1])
const H_LIM      = parse(Float64, get(ENV, "H_LIM", "1.0"))     # m; 0.25 to read the outer pack
const VEL_LIM    = parse(Float64, get(ENV, "VEL_LIM", "0.10"))    # m/s, the colour limit of every velocity difference
const SPEED_MAX  = parse(Float64, get(ENV, "SPEED_MAX", "0.30"))  # m/s, the top of the seasonal speed maps
const ARROW_STEP = parse(Int, get(ENV, "ARROW_STEP", "10"))
const ARROW_DEG  = parse(Float64, get(ENV, "ARROW_DEG", "1.5"))
const ARROW_REF  = parse(Float64, get(ENV, "ARROW_REF", "0.2"))
const MIN_ICED_FRACTION = 1 / 3
const EDGE       = parse(Float64, get(ENV, "EDGE", "0.15"))      # concentration that counts as ice for the extent

g(A) = Float64.(coalesce.(A, NaN))
z(A) = replace(A, NaN => 0.0)
label(ym) = @sprintf("%04d-%02d", ym...)
ym_of(d) = (year(d), month(d))
const SEASONS = [("JJA", (6, 7, 8)), ("SON", (9, 10, 11)), ("DJF", (12, 1, 2)), ("MAM", (3, 4, 5))]

"A face field (x, y) on the cell centres along `dim`: the mean of the two faces (the last cell keeps its own face when
the file holds only n faces)."
function centre(A, n, dim)
    m = size(A, dim)
    if m == n + 1
        return dim == 1 ? 0.5 .* (A[1:n, :] .+ A[2:n+1, :]) : 0.5 .* (A[:, 1:n] .+ A[:, 2:n+1])
    elseif m == n
        nx = [min(i + 1, n) for i in 1:n]
        return dim == 1 ? 0.5 .* (A .+ A[nx, :]) : 0.5 .* (A .+ A[:, nx])
    end
    error("a face field of length $m on $n cells")
end

"Monthly accumulators: volume per area summed over all records; u, v summed over the iced records."
mutable struct Month
    V::Matrix{Float64}; u::Matrix{Float64}; v::Matrix{Float64}; niced::Matrix{Int}; n::Int
    A::Matrix{Float64}; nA::Int                                    # concentration ℵ, summed over the records that have it
end
Month(Nx, Ny) = Month(zeros(Nx, Ny), zeros(Nx, Ny), zeros(Nx, Ny), zeros(Int, Nx, Ny), 0, zeros(Nx, Ny), 0)
function add!(m::Month, V, u, v, A = nothing)
    iced = (V .> ICED) .& isfinite.(u) .& isfinite.(v)
    A === nothing || (m.A .+= z(A); m.nA += 1)
    m.V .+= z(V)
    m.u .+= ifelse.(iced, u, 0.0); m.v .+= ifelse.(iced, v, 0.0)
    m.niced .+= iced; m.n += 1
end
"(h·ℵ, u, v, ℵ) monthly means on `mask`; drift NaN where iced in under a third of the records; ℵ NaN without records."
function means(m::Month, mask)
    V = ifelse.(mask, m.V ./ m.n, NaN)
    ok = mask .& (m.niced .>= max(1, ceil(Int, MIN_ICED_FRACTION * m.n)))
    u = ifelse.(ok, m.u ./ max.(m.niced, 1), NaN)
    v = ifelse.(ok, m.v ./ max.(m.niced, 1), NaN)
    A = m.nA > 0 ? ifelse.(mask, m.A ./ m.nA, NaN) : fill(NaN, size(V))
    return (V = V, u = u, v = v, A = A)
end

# ── the runs ──────────────────────────────────────────────────────────────────────────────────
struct RunIce
    name::String; λ::Vector{Float64}; φ::Vector{Float64}; wet::BitMatrix
    months::Vector{Tuple{Int,Int}}; mon::Dict{Tuple{Int,Int}, Month}
end

function read_run(name)
    path = run_file(name, "sea_ice"; dir = DIR)
    isfile(path) || error("$path not found; set DIR to the run directory")
    ds = NCDataset(path)
    λ = g(ds["λ_caa"][:]); φ = g(ds["φ_aca"][:]); Nx, Ny = length(λ), length(φ)
    wet = BitMatrix(g(ds["bottom_height"][:, :]) .< 0)
    start = DateTime(string(ds.attrib["start_date"]))
    ts = g(ds["time"][:])
    rd(var, n) = (A = ds[var]; g(ndims(A) == 4 ? A[:, :, 1, n] : A[:, :, n]))
    mon = Dict{Tuple{Int,Int}, Month}()
    for (n, t) in enumerate(ts)
        t == 0 && continue                                         # the initial condition
        k = ym_of(start + Millisecond(round(Int, 1000t)))
        ℵn = z(rd("ℵ", n)); V = z(rd("h", n)) .* ℵn
        u = centre(rd("u", n), Nx, 1); v = centre(rd("v", n), Ny, 2)
        add!(get!(() -> Month(Nx, Ny), mon, k), V, u, v, ℵn)
    end
    close(ds)
    months = sort([k for (k, m) in mon if m.n >= MIN_DAYS])
    isempty(months) && error("$name: no month with $MIN_DAYS+ daily records")
    @info @sprintf("%s: %dx%d, %d months %s..%s", name, Nx, Ny, length(months), label(first(months)), label(last(months)))
    return RunIce(name, λ, φ, wet, months, mon)
end

runs = [read_run(r) for r in RUNS]
λ, φ = runs[1].λ, runs[1].φ
Nx, Ny = length(λ), length(φ)
all(r -> r.λ == λ && r.φ == φ, runs) || error("the runs are on different grids")

# ── B-SOSE: 5-day SIheff, SIuice, SIvice at the nearest B-SOSE cell, monthly ──────────────────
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
I = minimum(ib):maximum(ib) + 1; J = minimum(jb):maximum(jb) + 1         # +1: the east / north face
ii = ib .- first(I) .+ 1; jj = jb .- first(J) .+ 1
const MASK = runs[1].wet .& (depth[ib, jb] .> 0)
foreach(r -> r.wet == runs[1].wet || @warn("$(r.name)'s land differs from $(runs[1].name)'s: the first run's mask is used"), runs)

all_months = sort(unique(vcat([r.months for r in runs]...)))
bmon = Dict{Tuple{Int,Int}, Month}()
for y in sort(unique(first.(all_months)))
    toks = ("SIheff", "SIuice", "SIvice")
    bad = [t for t in toks if !opens(bfile(t, "$(y)_5day"))]
    isempty(bad) || (@warn "B-SOSE $y skipped: $(join(bad, ", ")) 5-day file missing or unreadable"; continue)
    F = Dict(t => NCDataset(bfile(t, "$(y)_5day")) for t in toks)
    H = pick(F["SIheff"], ("SIheff", "SIHeff", "SIHEFF"))
    U = pick(F["SIuice"], ("SIuice", "SIUICE")); V = pick(F["SIvice"], ("SIvice", "SIVICE"))
    stamps = DateTime.(F["SIheff"]["time"][:])
    for t in toks
        DateTime.(F[t]["time"][:]) == stamps || error("B-SOSE $t $y holds different records from SIheff")
    end
    fa = bfile("SIArea", "$(y)_5day")
    FA = opens(fa) ? NCDataset(fa) : nothing
    if FA === nothing
        @warn "B-SOSE $y: no 5-day SIArea; no extent maps for that year"
    elseif DateTime.(FA["time"][:]) != stamps
        @warn "B-SOSE SIArea $y holds different records from SIheff; not used"; close(FA); FA = nothing
    end
    AA = FA === nothing ? nothing : pick(FA, ("SIarea", "SIArea", "SIAREA"))
    for (n, s) in enumerate(stamps)
        k = ym_of(s - Hour(60)); k in all_months || continue
        Hb = g(H[I, J, n]); Ub = g(U[I, J, n]); Vb = g(V[I, J, n])
        uc = 0.5 .* (Ub[ii, jj] .+ Ub[ii .+ 1, jj])                # XG: the cell's west face, then its east
        vc = 0.5 .* (Vb[ii, jj] .+ Vb[ii, jj .+ 1])                # YG: the cell's south face, then its north
        Ab = AA === nothing ? nothing : z(g(AA[I, J, n])[ii, jj])
        add!(get!(() -> Month(Nx, Ny), bmon, k), z(Hb[ii, jj]), uc, vc, Ab)
    end
    foreach(close, values(F)); FA === nothing || close(FA)
end
isempty(bmon) && error("no B-SOSE 5-day ice records for the runs' months in $BSOSE_DIR")

# monthly means, run and B-SOSE, over the months both have
R = [Dict(k => means(r.mon[k], MASK) for k in r.months if haskey(bmon, k)) for r in runs]
B = Dict(k => means(m, MASK) for (k, m) in bmon)
for (r, Rr) in zip(runs, R)
    missing_ = setdiff(r.months, keys(Rr))
    isempty(missing_) || @warn "$(r.name): no B-SOSE for $(join(label.(missing_), ", ")); left out"
end

# ── statistics ─────────────────────────────────────────────────────────────────────────────────
const W = repeat(cosd.(φ)', Nx)
"cos(lat)-weighted mean over finite cells with lo ≤ φ < hi"
function bandmean(A, lo, hi)
    sel = isfinite.(A) .& ((lo .<= φ' .< hi) .& trues(Nx))
    any(sel) ? sum(A[sel] .* W[sel]) / sum(W[sel]) : NaN
end
"zonal mean per latitude row (NaN where under 10 % of the wet row has a value)"
function zonal(A)
    map(1:Ny) do j
        a = A[:, j]; f = isfinite.(a); nw = count(MASK[:, j])
        nw > 0 && count(f) >= 0.1nw ? mean(a[f]) : NaN
    end
end
avg(Ms) = isempty(Ms) ? nothing :
    (V = mean(m.V for m in Ms), u = nanavg([m.u for m in Ms]), v = nanavg([m.v for m in Ms]))
function nanavg(As)
    S = zeros(Nx, Ny); C = zeros(Int, Nx, Ny)
    for A in As; f = isfinite.(A); S .+= ifelse.(f, A, 0.0); C .+= f; end
    ifelse.(C .> 0, S ./ max.(C, 1), NaN)
end

mkpath(OUTDIR)

# ── maps, per run ──────────────────────────────────────────────────────────────────────────────
const ARROW_SCALE = ARROW_DEG / ARROW_REF          # degrees per m/s
const AI = 1:ARROW_STEP:Nx; const AJ = 1:ARROW_STEP:Ny

function draw_arrows!(ax, F, colour)
    xs = Float64[]; ys = Float64[]; us = Float64[]; vs = Float64[]
    for i in AI, j in AJ
        (isfinite(F.u[i, j]) && isfinite(F.v[i, j])) || continue
        push!(xs, λ[i]); push!(ys, φ[j]); push!(us, F.u[i, j]); push!(vs, F.v[i, j])
    end
    isempty(xs) || arrows2d!(ax, xs, ys, us, vs; lengthscale = ARROW_SCALE, color = colour,
                             shaftwidth = 1, tipwidth = 5, tiplength = 5, minshaftlength = 0)
end

function monthly_maps(path, title, months, D, lim, unit, hot, cold; arrows = nothing)
    nm = length(months); ncol = min(nm, 6); nrow = cld(nm, ncol)
    fig = Figure(size = (430ncol + 120, 300nrow + 150))
    Label(fig[0, 1:ncol], title, fontsize = 18, font = :bold)
    hm = nothing
    for (n, k) in enumerate(months)
        r, c = fldmod1(n, ncol)
        A = D[k]; f = filter(isfinite, A)
        big = isempty(f) ? "" : (x = f[argmax(abs.(f))]; @sprintf("largest %+.2f %s", x, unit))
        ax = Axis(fig[r, c], title = label(k), subtitle = big, limits = (λ[1], λ[end], φ[1], φ[end]),
                  xticklabelsvisible = r == nrow, yticklabelsvisible = c == 1)
        hm = heatmap!(ax, λ, φ, A, colormap = :balance, colorrange = (-lim, lim), nan_color = :gray80)
        arrows === nothing || foreach(((F, col),) -> draw_arrows!(ax, F[k], col), arrows)
    end
    Colorbar(fig[1:nrow, ncol + 1], hm, label = "($unit) red: run $hot; blue: run $cold")
    Label(fig[nrow + 1, 1:ncol], "Run − B-SOSE, monthly means; grey: land in either bathymetry, or (drift) iced in under a " *
          "third of the month's records" * (arrows === nothing ? "." :
          @sprintf(". Arrows: run black, B-SOSE green, %.1f° = %.2f m/s.", ARROW_DEG, ARROW_REF)), fontsize = 12)
    save(path, fig); @info "wrote $path"
end

# ── ice cover against B-SOSE ───────────────────────────────────────────────────────────────────
const CELL_KM2 = [6371.0^2 * deg2rad(λ[2] - λ[1]) * deg2rad(φ[2] - φ[1]) * cosd(φ[j]) for i in 1:Nx, j in 1:Ny]
"extent, 10⁶ km²: the area of compared cells with monthly-mean ℵ ≥ EDGE"
extent(A) = sum(CELL_KM2[MASK .& isfinite.(A) .& (A .>= EDGE)]; init = 0.0) / 1e6
has_cover(F) = any(isfinite, F.A)
const COVER = cgrad([RGBf(1, 1, 1), RGBf(0.72, 0.80, 0.90), RGBf(0.80, 0.15, 0.15), RGBf(0.15, 0.35, 0.80)], 4;
                    categorical = true)

function extent_maps(path, title, Rr)
    ks = sort([k for k in keys(Rr) if has_cover(Rr[k]) && has_cover(B[k])])
    isempty(ks) && (@warn "no month with both the run's ℵ and B-SOSE's SIarea: $path not written"; return)
    nm = length(ks); ncol = min(nm, 6); nrow = cld(nm, ncol)
    fig = Figure(size = (430ncol + 160, 300nrow + 150))
    Label(fig[0, 1:ncol], title, fontsize = 18, font = :bold)
    for (n, k) in enumerate(ks)
        r, c = fldmod1(n, ncol)
        ri = Rr[k].A .>= EDGE; bi = B[k].A .>= EDGE                      # NaN compares false: not ice
        C = ifelse.(MASK, Float64.(ifelse.(ri .& bi, 1, ifelse.(ri, 2, ifelse.(bi, 3, 0)))), NaN)
        er, eb = extent(Rr[k].A), extent(B[k].A)
        iiee = sum(CELL_KM2[MASK .& (ri .⊻ bi)]; init = 0.0) / 1e6
        sub_ = @sprintf("run %.2f, B-SOSE %.2f (%s), IIEE %.2f", er, eb,
                        eb > 0 ? @sprintf("%+.0f %%", 100(er - eb) / eb) : "--", iiee)
        ax = Axis(fig[r, c], title = label(k), subtitle = sub_, limits = (λ[1], λ[end], φ[1], φ[end]),
                  xticklabelsvisible = r == nrow, yticklabelsvisible = c == 1)
        heatmap!(ax, λ, φ, C, colormap = COVER, colorrange = (-0.5, 3.5), nan_color = :gray80)
    end
    Colorbar(fig[1:nrow, ncol + 1], colormap = COVER, limits = (-0.5, 3.5),
             ticks = (0:3, ["open water", "both", "run only", "B-SOSE only"]))
    Label(fig[nrow + 1, 1:ncol], @sprintf("Ice: monthly-mean concentration ≥ %.2f (run ℵ daily, B-SOSE SIarea 5-day). " *
          "Extents and IIEE (the area where only one has ice) in 10⁶ km² over the cells wet in both; grey: land.", EDGE),
          fontsize = 12)
    save(path, fig); @info "wrote $path"
end

for (r, Rr) in zip(runs, R)
    months = sort(collect(keys(Rr))); isempty(months) && continue
    dir = joinpath(OUTDIR, r.name); mkpath(dir)
    ΔV = Dict(k => Rr[k].V .- B[k].V for k in months)
    sp(F) = hypot.(F.u, F.v)
    Δs = Dict(k => sp(Rr[k]) .- sp(B[k]) for k in months)
    Δu = Dict(k => Rr[k].u .- B[k].u for k in months)
    Δv = Dict(k => Rr[k].v .- B[k].v for k in months)
    monthly_maps(joinpath(dir, "$(r.name)_ice_thickness_maps.png"), "$(r.name) — sea-ice h·ℵ, model − B-SOSE SIheff",
                 months, ΔV, H_LIM, "m", "thicker", "thinner")
    monthly_maps(joinpath(dir, "$(r.name)_ice_speed_maps.png"), "$(r.name) — sea-ice speed, model − B-SOSE",
                 months, Δs, VEL_LIM, "m/s", "faster", "slower";
                 arrows = ((Rr, :black), (B, RGBf(0.0, 0.6, 0.2))))
    monthly_maps(joinpath(dir, "$(r.name)_ice_v_maps.png"), "$(r.name) — sea-ice v (northward), model − B-SOSE",
                 months, Δv, VEL_LIM, "m/s", "more northward", "more southward")
    monthly_maps(joinpath(dir, "$(r.name)_ice_u_maps.png"), "$(r.name) — sea-ice u (eastward), model − B-SOSE",
                 months, Δu, VEL_LIM, "m/s", "more eastward", "more westward")
    extent_maps(joinpath(dir, "$(r.name)_ice_extent_maps.png"), "$(r.name) — sea-ice cover, run and B-SOSE", Rr)

    # the fields themselves, per season
    seas = [(s, [k for k in months if k[2] in ms]) for (s, ms) in SEASONS]
    filter!(x -> !isempty(x[2]), seas)
    fig = Figure(size = (1700, 320length(seas) + 120))
    Label(fig[0, 1:4], "$(r.name) — sea ice by season: thickness h·ℵ and drift, run and B-SOSE", fontsize = 18, font = :bold)
    hmV = hmS = nothing
    for (row, (s, ks)) in enumerate(seas)
        Fr = avg([Rr[k] for k in ks]); Fb = avg([B[k] for k in ks])
        for (col, (F, who)) in enumerate(((Fr, r.name), (Fb, "B-SOSE")))
            ax = Axis(fig[row, col], title = "$s $who h·ℵ", limits = (λ[1], λ[end], φ[1], φ[end]))
            hmV = heatmap!(ax, λ, φ, F.V, colormap = :ice, colorrange = (0, 1.5), nan_color = :gray80)
            ax = Axis(fig[row, col + 2], title = "$s $who drift", limits = (λ[1], λ[end], φ[1], φ[end]))
            hmS = heatmap!(ax, λ, φ, hypot.(F.u, F.v), colormap = :viridis, colorrange = (0, SPEED_MAX), nan_color = :gray80)
            draw_arrows!(ax, F, :white)
        end
    end
    Colorbar(fig[1:length(seas), 5], hmV, label = "h·ℵ (m)")
    Colorbar(fig[1:length(seas), 6], hmS, label = "speed (m/s)")
    Label(fig[length(seas) + 1, 1:4], @sprintf("Months: those of the run in each season. Arrows %.1f° = %.2f m/s, every %d cells.",
                                               ARROW_DEG, ARROW_REF, ARROW_STEP), fontsize = 12)
    p = joinpath(dir, "$(r.name)_ice_seasons.png"); save(p, fig); @info "wrote $p"
end

# ── lines, all runs ────────────────────────────────────────────────────────────────────────────
const COLOURS = Makie.wong_colors()
dir = joinpath(OUTDIR, "ice_state"); mkpath(dir)
tag = join(RUNS, "_")
qty = (("h·ℵ (m)", F -> F.V, 1.0), ("u (m/s)", F -> F.u, 1.0), ("v (m/s)", F -> F.v, 1.0))

ref_months = sort(collect(keys(R[1])))
seas = [(s, ms) for (s, ms) in SEASONS if any(k -> k[2] in ms, ref_months)]
fig = Figure(size = (430length(seas) + 100, 900))
Label(fig[0, 1:length(seas)], "Sea ice, zonal mean $(round(λ[1]))–$(round(λ[end]))E: runs and B-SOSE (black)",
      fontsize = 18, font = :bold)
for (c, (s, ms)) in enumerate(seas), (row, (name, f, sc)) in enumerate(qty)
    ax = Axis(fig[row, c], title = row == 1 ? s : "", xlabel = row == 3 ? "latitude" : "", ylabel = c == 1 ? name : "")
    row > 1 && hlines!(ax, 0, color = :gray70)
    for (n, (r, Rr)) in enumerate(zip(runs, R))
        ks = [k for k in keys(Rr) if k[2] in ms]; isempty(ks) && continue
        lines!(ax, φ, sc .* zonal(f(avg([Rr[k] for k in ks]))), color = COLOURS[mod1(n, 7)], label = r.name)
    end
    kb = [k for k in ref_months if k[2] in ms && haskey(B, k)]
    isempty(kb) || lines!(ax, φ, sc .* zonal(f(avg([B[k] for k in kb]))), color = :black, linewidth = 2, label = "B-SOSE")
    row == 1 && c == 1 && axislegend(ax, position = :lt, framevisible = false, labelsize = 10)
end
p = joinpath(dir, "ice_state_zonal_$(tag).png"); save(p, fig); @info "wrote $p"

fig = Figure(size = (430length(BANDS) + 100, 900))
Label(fig[0, 1:length(BANDS)], "Sea ice, monthly band means: runs and B-SOSE (black)", fontsize = 18, font = :bold)
bmonths = sort([k for k in keys(B) if any(Rr -> haskey(Rr, k), R)])
mdate(k) = Date(k[1], k[2], 15)
for (c, (lo, hi)) in enumerate(BANDS), (row, (name, f, sc)) in enumerate(qty)
    ax = Axis(fig[row, c], title = row == 1 ? @sprintf("%.0f–%.0fS", -lo, -hi) : "", ylabel = c == 1 ? name : "",
              xticklabelrotation = π / 4)
    row > 1 && hlines!(ax, 0, color = :gray70)
    for (n, (r, Rr)) in enumerate(zip(runs, R))
        ks = sort(collect(keys(Rr)))
        scatterlines!(ax, datetime2unix.(DateTime.(mdate.(ks))), [sc * bandmean(f(Rr[k]), lo, hi) for k in ks],
                      color = COLOURS[mod1(n, 7)], markersize = 5, label = r.name)
    end
    scatterlines!(ax, datetime2unix.(DateTime.(mdate.(bmonths))), [sc * bandmean(f(B[k]), lo, hi) for k in bmonths],
                  color = :black, linewidth = 2, markersize = 5, label = "B-SOSE")
    tk = bmonths[1:max(1, cld(length(bmonths), 6)):end]
    ax.xticks = (datetime2unix.(DateTime.(mdate.(tk))), label.(tk))
    row == 1 && c == 1 && axislegend(ax, position = :lt, framevisible = false, labelsize = 10)
end
p = joinpath(dir, "ice_state_bands_$(tag).png"); save(p, fig); @info "wrote $p"

# ── table ──────────────────────────────────────────────────────────────────────────────────────
fmt(x) = isfinite(x) ? @sprintf("%7.2f", x) : "     --"
fmtv(x) = isfinite(x) ? @sprintf("%8.3f", x) : "      --"
for (lo, hi) in BANDS
    println(@sprintf("\n%.0f-%.0fS   h·ℵ (m), v (m/s): ", -lo, -hi), join(["$(r.name)" for r in runs], " | "), " | B-SOSE")
    for k in bmonths
        cells = String[]
        for Rr in R
            push!(cells, haskey(Rr, k) ? fmt(bandmean(Rr[k].V, lo, hi)) * fmtv(bandmean(Rr[k].v, lo, hi)) : "     --      --")
        end
        push!(cells, fmt(bandmean(B[k].V, lo, hi)) * fmtv(bandmean(B[k].v, lo, hi)))
        println("  ", label(k), "  ", join(cells, " |"))
    end
end

# extent, 10⁶ km², over the cells wet in both
println(@sprintf("\nextent (ℵ ≥ %.2f, 10⁶ km²): ", EDGE), join(["$(r.name)" for r in runs], " | "), " | B-SOSE")
for k in bmonths
    has_cover(B[k]) || continue
    cells = [haskey(Rr, k) && has_cover(Rr[k]) ? @sprintf("%7.2f", extent(Rr[k].A)) : "     --" for Rr in R]
    println("  ", label(k), "  ", join(cells, " |"), " |", @sprintf("%7.2f", extent(B[k].A)))
end
