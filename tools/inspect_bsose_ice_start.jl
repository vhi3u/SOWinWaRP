# ==============================================================================
# inspect_bsose_ice_start.jl
#
# Is the thin ice everywhere in B-SOSE's 5-day files, or does our reader make it?
#
# The bsose_mitice run's first step (2014-03-02) found 76,313 of 76,432 ice-free nest cells holding
# HEFF > 0 (up to 6 mm), 15,083 of them over water warmer than 2 °C; the worst, at nest (349, 229) = B-SOSE
# (889, 407), held 4.8 mm at 1.1 % cover over 10 °C water. This reads the raw 5-day SIheff and SIarea files
# (and the monthly SIheff) around that date and prints:
#   1. each variable's dimensions and attributes (packing, fill values)
#   2. at B-SOSE (889, 407) and its neighbours: every 5-day record from 2014-02-15 to 2014-03-20, scaled and raw
#   3. over the nest box (columns 541-900, rows 179-471) north of 60S: how many cells hold 0 < HEFF < 1 cm, and
#      the smallest positive value, per record
#   4. the monthly SIheff at the same cell, for comparison
#
# CPU, login node:  julia --project=. tools/inspect_bsose_ice_start.jl
# ==============================================================================

using NCDatasets, Dates, Printf

const DIR = "/storage/scratch1/1/vnguyen480/SOWinWaRP/data"
const I0, J0 = 889, 407                   # B-SOSE column and row of nest cell (349, 229)
const IR, JR = 541:900, 179:471           # the nest's B-SOSE columns and rows
const D1, D2 = DateTime(2014, 2, 15), DateTime(2014, 3, 20)

function find_file(name)
    hits = filter(f -> lowercase(f) == lowercase(name), readdir(DIR))
    isempty(hits) && error("$name is not in $DIR")
    return joinpath(DIR, first(hits))
end

varname(ds, names) = first(filter(n -> haskey(ds, n), names))

function describe(path, names)
    NCDataset(path) do ds
        v = ds[varname(ds, names)]
        println("\n== ", basename(path), ": ", name(v), " ", dimnames(v), " ", size(v), " ", eltype(v.var))
        for (k, a) in v.attrib
            println("     ", k, " = ", a)
        end
        for c in ("XC", "YC", "lon", "lat", "longitude", "latitude")
            haskey(ds, c) || continue
            x = vec(Array(ds[c][:]))
            @printf("     %s: %d values, %.4f to %.4f\n", c, length(x), first(x), last(x))
        end
        haskey(ds, "XC") && @printf("     XC[%d] = %.4f, YC[%d] = %.4f (the cell checked)\n",
                                     I0, ds["XC"][I0], J0, ds["YC"][J0])
    end
end

function records(path, names; label)
    NCDataset(path) do ds
        v = ds[varname(ds, names)]
        t = DateTime.(ds["time"][:])
        ks = findall(d -> D1 <= d <= D2, t)
        println("\n== $label at B-SOSE ($I0, $J0) and its 3 x 3 neighbourhood, records $(Date(D1)) to $(Date(D2))")
        for k in ks
            a = Float64.(coalesce.(v[I0-1:I0+1, J0-1:J0+1, k], NaN))
            r = v.var[I0, J0, k]
            @printf("   %s: centre %.4e (raw %s), neighbours %.2e to %.2e\n", t[k], a[2, 2], r, extrema(a)...)
        end
        println("\n== $label over the nest box north of 60S")
        yc = haskey(ds, "YC") ? Float64.(ds["YC"][JR]) : nothing
        north = yc === nothing ? (1:length(JR)) : findall(>(-60), yc)
        for k in ks
            a = Float64.(coalesce.(v[IR, JR[north], k], NaN))
            ocean = isfinite.(a)
            thin = ocean .& (a .> 0) .& (a .< 0.01)
            pos = a[ocean .& (a .> 0)]
            @printf("   %s: %d ocean cells, %d hold 0 < x < 0.01, %d hold x >= 0.01, smallest positive %.3e, %d exactly 0\n",
                    t[k], count(ocean), count(thin), count(ocean .& (a .>= 0.01)),
                    isempty(pos) ? NaN : minimum(pos), count(ocean .& (a .== 0)))
        end
    end
end

heff5 = find_file("SIHeff_bsoseI156_2014_5day.nc")
area5 = find_file("SIArea_bsoseI156_2014_5day.nc")
heffm = find_file("SIheff_bsoseI156_2013to2024_monthly.nc")

describe(heff5, ("SIheff", "SIHeff", "SIHEFF"))
describe(area5, ("SIarea", "SIArea", "SIAREA"))
describe(heffm, ("SIheff", "SIHeff", "SIHEFF"))
records(heff5, ("SIheff", "SIHeff", "SIHEFF"); label = "5-day SIheff")
records(area5, ("SIarea", "SIArea", "SIAREA"); label = "5-day SIarea")

NCDataset(heffm) do ds
    v = ds[varname(ds, ("SIheff", "SIHeff", "SIHEFF"))]
    t = DateTime.(ds["time"][:])
    println("\n== monthly SIheff at B-SOSE ($I0, $J0)")
    for k in findall(d -> DateTime(2014, 1, 1) <= d <= DateTime(2014, 5, 1), t)
        @printf("   %s: %.4e\n", t[k], coalesce(v[I0, J0, k], NaN))
    end
end
