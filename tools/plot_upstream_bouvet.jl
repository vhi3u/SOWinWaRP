# ==============================================================================================
# plot_upstream_bouvet.jl -- the output of examples/upstream_bouvet_coarse.jl (NumericalEarth's Bouvet example at
# 1/2°, nested in GLORYS, 1-16 January 2000), which skips the upstream movie section. The same fields, read from its
# JLD2 files, without the run's objects in memory.
#
#     julia --project=. tools/plot_upstream_bouvet.jl
#
# Run it where the example ran (bouvet_nested_surface_fields.jld2, bouvet_nested_free_surface.jld2 are there).
# WRITES plots/upstream_bouvet_snapshots.png: surface speed, T, S, η at days 0, 5, 10, 15;
#        plots/upstream_bouvet_series.png: domain-mean SST, SSS, η, and max surface speed every 6 h.
# STDOUT: the same series once a day: is the example stable and steady, and does anything grow at the open sides?
# ==============================================================================================

using Oceananigans, CairoMakie, Printf, Statistics

const DIR    = "."
const OUTDIR = "plots"

surface = joinpath(DIR, "bouvet_nested_surface_fields.jld2")
free    = joinpath(DIR, "bouvet_nested_free_surface.jld2")
for f in (surface, free); isfile(f) || error("no $f; run this where upstream_bouvet_coarse.jl ran"); end

u = FieldTimeSeries(surface, "u"; backend = OnDisk())
v = FieldTimeSeries(surface, "v"; backend = OnDisk())
T = FieldTimeSeries(surface, "T"; backend = OnDisk())
S = FieldTimeSeries(surface, "S"; backend = OnDisk())
η = FieldTimeSeries(free, "η"; backend = OnDisk())
times = T.times; Nt = length(times)
grid = T.grid
Nx, Ny = size(grid, 1), size(grid, 2)
λ, φ, _ = nodes(grid, Center(), Center(), Center())

bottom = try
    Array(interior(grid.immersed_boundary.bottom_height))[:, :, 1]
catch
    @warn "no immersed bottom in the saved grid: land taken from T == 0"
    nothing
end
land = bottom === nothing ? (Array(interior(T[1], :, :, 1)) .== 0) : bottom .>= 0
masked(a) = (a = Float64.(a); a[land] .= NaN; a)

speed(n) = masked(sqrt.(Array(interior(u[n], 1:Nx, :, 1)) .^ 2 .+ Array(interior(v[n], :, 1:Ny, 1)) .^ 2))
field2(F, n) = masked(Array(interior(F[n], :, :, 1)))
wmean(a) = (w = [cosd(φ[j]) for i in 1:Nx, j in 1:Ny]; ok = isfinite.(a); sum(a[ok] .* w[ok]) / sum(w[ok]))
fmax(a) = maximum(filter(isfinite, a))

# 1/3° next to each open side, where the relaxation band and the boundary sit, against the interior
edge = let k = max(1, round(Int, (1/3) / (λ[2] - λ[1])))
    e = falses(Nx, Ny); e[1:k, :] .= true; e[end-k+1:end, :] .= true; e[:, 1:k] .= true; e[:, end-k+1:end] .= true; e
end
region_max(a, sel) = (b = a[sel .& isfinite.(a)]; isempty(b) ? NaN : maximum(b))

days = times ./ 86400
sst = zeros(Nt); sss = zeros(Nt); ηm = zeros(Nt); smax = zeros(Nt); sedge = zeros(Nt); sint = zeros(Nt)
for n in 1:Nt
    s = speed(n)
    sst[n] = wmean(field2(T, n)); sss[n] = wmean(field2(S, n)); ηm[n] = wmean(field2(η, n))
    smax[n] = fmax(s); sedge[n] = region_max(s, edge); sint[n] = region_max(s, .!edge)
end

println("\n", "="^96)
println("upstream Bouvet example at 1/2° ($(Nx)x$(Ny)), nested in GLORYS from 2000-01-01: surface, cos-weighted means")
println("="^96)
println("   day |    SST    SSS  |  mean η  |  max speed  edge 1/3°  interior  (m/s)")
for n in 1:Nt
    (n == 1 || n == Nt || isapprox(days[n], round(days[n]); atol = 1e-6)) || continue
    @printf("  %4.1f | %6.3f %6.3f | %+7.3f  |    %5.2f      %5.2f      %5.2f\n", days[n], sst[n], sss[n], ηm[n], smax[n], sedge[n], sint[n])
end
println("  edge > interior and growing = the open sides; both steady = a healthy run")

mkpath(OUTDIR)
picks = unique([argmin(abs.(days .- d)) for d in (0, 5, 10, 15)])
fig = Figure(size = (420 * length(picks), 1150))
fields = (("surface speed (m/s)", speed, :deep), ("SST (°C)", n -> field2(T, n), :magma),
          ("SSS (g/kg)", n -> field2(S, n), :haline), ("η (m)", n -> field2(η, n), :balance))
for (r, (label, f, cmap)) in enumerate(fields)
    cr = extrema(filter(isfinite, f(Nt)))
    local hm
    for (c, n) in enumerate(picks)
        ax = Axis(fig[r, c]; title = @sprintf("%s, day %.1f", label, days[n]), aspect = DataAspect(),
                  xlabel = r == length(fields) ? "longitude" : "", ylabel = c == 1 ? "latitude" : "")
        hm = heatmap!(ax, λ, φ, f(n); colorrange = cr, colormap = cmap, nan_color = :lightgray)
    end
    Colorbar(fig[r, length(picks) + 1], hm)
end
save(joinpath(OUTDIR, "upstream_bouvet_snapshots.png"), fig)

fig = Figure(size = (900, 800))
for (r, (y, lab)) in enumerate(((sst, "mean SST (°C)"), (sss, "mean SSS (g/kg)"), (ηm, "mean η (m)")))
    lines!(Axis(fig[r, 1]; ylabel = lab), days, y; color = :black)
end
ax = Axis(fig[4, 1]; ylabel = "max speed (m/s)", xlabel = "day")
lines!(ax, days, sedge; label = "1/3° by the open sides"); lines!(ax, days, sint; label = "interior")
axislegend(ax; position = :lt)
save(joinpath(OUTDIR, "upstream_bouvet_series.png"), fig)
@info "wrote $(joinpath(OUTDIR, "upstream_bouvet_snapshots.png")) and $(joinpath(OUTDIR, "upstream_bouvet_series.png"))"
