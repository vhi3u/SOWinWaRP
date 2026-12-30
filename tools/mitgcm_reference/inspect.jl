# ==============================================================================================================
# inspect.jl -- what MITgcm's reference cases did (run_reference.jl), before anything is compared with them.
#
#     julia tools/mitgcm_reference/inspect.jl
#
# Login node, seconds, no packages. Per case: ocean-cell means once a day of ice area, effective thickness, snow,
# the top-cell temperature and the ice speed, the largest ice speed, and a check that the case did what it was
# built to do:
#   thermo_winter  ice volume grows                    thermo_summer  ice volume falls
#   dyn, full, sph, obc  ice moves, and |u|, |v| <= 0.40 m/s everywhere (i156's SEAICE_clipVelocities)
#   adv            the ice moves (the thickness field changes by > 1 cm somewhere) and stays finite. The volume
#                  change is printed, not judged: the fixed velocity drives ice into the coast with no ice strength
#                  to stop it, scheme 30 (no limiter) rings below zero around the growing pile, and reg_ridge's reset
#                  of every negative cell adds volume in proportion to the pile, so the volume grows ~2x a day from
#                  day 5 (2026-12-29 run: 0.36 -> 9.4 m mean, 1942 m at one cell). MITgcm does this itself; the port
#                  reproduces it exactly (compare_adv.jl). Before 2026-12-29 this check wanted < 1e-3, which was wrong.
# and a SCORE line per case:  SCORE mitgcm_reference <case> <PASS|FAIL> <what>
#
# ENV  OUT (default output/mitgcm_reference)
# ==============================================================================================================

const HERE = @__DIR__
const REPO = normpath(joinpath(HERE, "..", ".."))
include(joinpath(HERE, "mds.jl"))
using Printf

const OUT = abspath(get(ENV, "OUT", joinpath(REPO, "output", "mitgcm_reference")))
const CLIP = 0.40

function inspect_case(name)
    dir = joinpath(OUT, name)
    isdir(dir) || return println("\n$name: not run (no $dir)")
    its = mds_iterations(dir, "state")
    isempty(its) && return println("\n$name: no state.* diagnostics in $dir")
    ocean = findall(<(0), read_input(dir, "bathy.bin"))
    mean_over(A) = sum(A[I] for I in ocean) / length(ocean)
    println("\n══ $name: $(length(its)) snapshots, iterations $(first(its))-$(last(its)) ══")
    @printf("  %6s %8s %9s %9s %9s %9s %9s\n", "day", "area", "heff m", "hsnow m", "THETA °C", "mean|u|", "max|u|")
    vol = Float64[]; umax = 0.0; uvmax = 0.0
    h0 = read_mds(dir, "state", first(its))["SIheff"]; hmove = 0.0
    tbad = 0                                            # ice-surface temperatures outside 200-273.16 K under ice
    for it in its
        d = read_mds(dir, "state", it)
        day = it * 1200 / 86400
        u = get(d, "SIuice", zeros(REF_NX, REF_NY)); v = get(d, "SIvice", zeros(REF_NX, REF_NY))
        speed = sqrt.(u .^ 2 .+ v .^ 2)
        umax = max(umax, maximum(speed)); uvmax = max(uvmax, maximum(abs, u), maximum(abs, v))
        push!(vol, mean_over(d["SIheff"]))
        hmove = max(hmove, maximum(abs, d["SIheff"] .- h0))
        if haskey(d, "SItices")
            tbad += count(I -> d["SIarea"][I] > 0 && !(200 < d["SItices"][I] < 273.16), ocean)
        end
        (it == first(its) || isapprox(day, round(day); atol = 1e-6)) || continue
        @printf("  %6.2f %8.4f %9.5f %9.5f %9.5f %9.5f %9.5f\n", day, mean_over(d["SIarea"]), vol[end],
                mean_over(d["SIhsnow"]), mean_over(d["THETA"]), mean_over(speed), maximum(speed))
    end
    if startswith(name, "thermo")
        grows = vol[end] > vol[1]
        want = name == "thermo_winter"
        ok = grows == want
        what = @sprintf("ice volume %.4f -> %.4f m (%s)", vol[1], vol[end], want ? "should grow" : "should fall")
    elseif name == "adv"
        dvol = abs(vol[end] - vol[1]) / vol[1]
        ok = hmove > 0.01 && isfinite(vol[end])
        what = @sprintf("largest thickness change %.4f m, volume %.6f -> %.6f m (relative change %.1e)",
                        hmove, vol[1], vol[end], dvol)
    else
        ok = umax > 1e-3 && uvmax <= CLIP + 1e-12
        what = @sprintf("max ice speed %.4f m/s, max |u|,|v| %.6f (clip %.2f)", umax, uvmax, CLIP)
    end
    if tbad > 0
        ok = false
        what *= "; $tbad ice cells with SItices outside 200-273.16 K (corrupt run: check nITD >= SEAICE_multDim)"
    end
    println("SCORE mitgcm_reference $name $(ok ? "PASS" : "FAIL") $what")
end

foreach(inspect_case, filter(c -> isdir(joinpath(OUT, c)), ["thermo_winter", "thermo_summer", "dyn", "full", "adv", "sph", "obc", "full_mom"]))
