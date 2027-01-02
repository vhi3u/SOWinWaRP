# parent_eta.jl -- B-SOSE's sea level as the nest should see it.
#
# B-SOSE's ETAN holds two things the child does not have:
#   the inverse barometer  B-SOSE is forced by sea-level pressure, so its η carries -(p - p̄)/(ρ₀ g); the child gets its
#                          own from ERA5 (NumericalEarth adds it at the faces), so the parent's is added back here
#   the sea-ice load       ETAN = η - (ρᵢ hᵢ + ρₛ hₛ)/ρ₀ under ice; the child has no load, so it is added back
# Both were large: the inverse barometer was the whole 18 % Δη excess, the ice load drove 5-11 Sv of spurious coastal
# transport through the Flather condition.
#
# NumericalEarth samples the parent's η in one place, sample_parent! at (Center, Center, Nothing): the one-cell η band of
# every open side (the Flather exterior) and the initial η. A method for that location adds X = (p - p̄)/(ρ₀ g) + load/ρ₀
# after the package's sampling. X is monthly, at mid-month, linear in time; on the nest's cells and halos.
# With cadence = :fiveday (a 5-day parent, BSOSEMonthly(; boundary_cadence = :fiveday)) X follows the parent's own
# records: ERA5 msl averaged over each 5-day window and B-SOSE's 5-day SIheff and SIhsnow, at the window's centre.
#
#     set_parent_eta_correction!(start_date, end_date; bdir, era5_dir, λc, φc_halo, wet, rows, cadence = :monthly)
#
# Needs NumericalEarth, Oceananigans, NCDatasets, Dates, Printf and setup_bsose.jl (resolve_bsose_filename, load_coord).

import NumericalEarth.NestedModels: sample_parent!

const ETA_HALO   = 7                       # the grid's halo: X covers every index a band field can hold
const PARENT_ETA = Ref{Any}(nothing)       # (times, Xs)

function bsose_monthly_path(bdir, token)
    want = lowercase("$(token)_bsoseI156_2013to2024_monthly.nc")
    hits = filter(f -> lowercase(f) == want, readdir(bdir))
    isempty(hits) && error("no $(token) monthly file in $bdir")
    return joinpath(bdir, first(hits))
end

function set_parent_eta_correction!(start_date, end_date; bdir, era5_dir, λc, φc_halo, wet, rows, cadence = :monthly)
    cadence in (:monthly, :fiveday) || error("cadence must be :monthly or :fiveday, got :$cadence")
    H, Nx, Ny = ETA_HALO, length(λc), size(wet, 2)
    Δλ = λc[2] - λc[1]
    λh = [λc[1] + (i - 1) * Δλ for i in 1-H:Nx+H]
    interior = (H+1:H+Nx, H+1:H+Ny)

    # ERA5 monthly mean sea-level pressure, nearest ERA5 point
    era5 = filter(f -> startswith(f, "mean_sea_level_pressure_") && endswith(f, ".nc"), readdir(era5_dir))
    function inverse_barometer(m)
        fy = filter(f -> startswith(f, "mean_sea_level_pressure_$(year(m))_"), era5)
        isempty(fy) && error("no ERA5 mean_sea_level_pressure_$(year(m))_*.nc in $era5_dir")
        P = NCDataset(joinpath(era5_dir, first(fy))) do e
            lon, lat = mod.(Float64.(e["longitude"][:]), 360), Float64.(e["latitude"][:])
            sel = findall(d -> year(d) == year(m) && month(d) == month(m), e["valid_time"][:])
            Pm = dropdims(sum(Float64.(e["msl"].var[:, :, first(sel):last(sel)]); dims = 3); dims = 3) ./ length(sel)
            Pm[[argmin(abs.(lon .- mod(x, 360))) for x in λh], [argmin(abs.(lat .- y)) for y in φc_halo]]
        end
        p̄ = sum(P[interior...][wet]) / count(wet)
        return (P .- p̄) ./ (1027.0 * 9.81)
    end

    # B-SOSE monthly SIheff and SIhsnow on B-SOSE's own columns and rows (the nest's cells)
    xc, yc = NCDataset(joinpath(bdir, resolve_bsose_filename(bdir, :surface_heat_flux, 156))) do d
        load_coord(d, "XC", 1), load_coord(d, "YC", 2)
    end
    ii, jj = [argmin(abs.(xc .- x)) for x in λh], [argmin(abs.(yc .- y)) for y in φc_halo]
    maximum(abs.(xc[ii] .- λh)) < 0.01 || error("the nest's columns are not B-SOSE's: the ice load would be shifted")
    jj[H+1:H+Ny] == collect(rows) || error("the nest's rows are not B-SOSE's: the ice load would be shifted")
    fi, fs = bsose_monthly_path(bdir, "SIheff"), bsose_monthly_path(bdir, "SIhsnow")
    month_keys(f) = NCDataset(d -> [(year(t - Day(14)), month(t - Day(14))) for t in DateTime.(d["time"][:])], f)  # stamped at month end
    keys_i, keys_s = month_keys(fi), month_keys(fs)
    function datavar(d, token)
        k = findfirst(k -> lowercase(k) == lowercase(token), collect(keys(d)))
        return k === nothing ? first(k for k in keys(d) if ndims(d[k]) == 3) : collect(keys(d))[k]
    end
    record(f, token, n) = NCDataset(d -> Float64.(coalesce.(d[datavar(d, token)][:, :, n], 0.0)), f)
    function ice_load(m)
        n, ns = findfirst(==((year(m), month(m))), keys_i), findfirst(==((year(m), month(m))), keys_s)
        (n === nothing || ns === nothing) && error("no B-SOSE SIheff/SIhsnow for $(Dates.format(m, "yyyy-mm"))")
        load = 910.0 .* record(fi, "SIheff", n)[ii, jj] .+ 330.0 .* record(fs, "SIhsnow", ns)[ii, jj]
        load[.!isfinite.(load)] .= 0
        return load ./ 1027.0
    end

    times, Xs = Float64[], Matrix{Float64}[]
    if cadence === :fiveday
        fiveday_parent_eta!(times, Xs, start_date, end_date; bdir, era5, era5_dir, λh, φc_halo, interior, wet, ii, jj, datavar)
        PARENT_ETA[] = (times, Xs)
        @info @sprintf("parent η: inverse barometer and B-SOSE ice load added back, %d 5-day records, up to %.2f m", length(Xs),
                       maximum(maximum(X[interior...][wet]) for X in Xs))
        return nothing
    end
    m = DateTime(year(start_date), month(start_date)) - Month(1)
    while m <= DateTime(year(end_date), month(end_date)) + Month(1)
        push!(Xs, inverse_barometer(m) .+ ice_load(m))
        push!(times, Dates.value(m + Millisecond(daysinmonth(m) * 43_200_000) - start_date) / 1000)   # mid-month, s
        m += Month(1)
    end
    PARENT_ETA[] = (times, Xs)
    @info @sprintf("parent η: inverse barometer and B-SOSE ice load added back, %d months, up to %.2f m", length(Xs),
                   maximum(maximum(X[interior...][wet]) for X in Xs))
    return nothing
end

"""
The 5-day X: one per B-SOSE 5-day record (stamped at the window's END) whose window centre lies within 10 days of
[start_date, end_date]; ERA5 msl averaged over the window (both years' files across New Year), B-SOSE's 5-day SIheff
and SIhsnow at that stamp. Times are the window centres, in seconds since start_date, as the parent's own samples.
"""
function fiveday_parent_eta!(times, Xs, start_date, end_date; bdir, era5, era5_dir, λh, φc_halo, interior, wet, ii, jj, datavar)
    fivedayfile(token, y) = (f = filter(x -> lowercase(x) == lowercase("$(token)_bsoseI156_$(y)_5day.nc"), readdir(bdir));
                             isempty(f) ? nothing : joinpath(bdir, first(f)))
    recs = Dict{DateTime, Tuple{String, Int}}[Dict(), Dict()]          # SIheff, SIhsnow: stamp => (file, record)
    for y in year(start_date)-1:year(end_date)+1, (k, token) in enumerate(("SIheff", "SIhsnow"))
        f = fivedayfile(token, y); f === nothing && continue
        NCDataset(f) do d
            for (n, t) in enumerate(DateTime.(d["time"][:])); recs[k][t] = (f, n); end
        end
    end
    lo, hi = start_date - Day(10), end_date + Day(10)
    stamps = sort([t for t in keys(recs[1]) if lo <= t - Hour(60) <= hi])
    isempty(stamps) && error("no B-SOSE 5-day SIheff records around $start_date to $end_date in $bdir")
    # the run's whole span must be bracketed, or the correction would clamp to its end value
    (first(stamps) - Hour(60) <= start_date && last(stamps) - Hour(60) >= end_date) ||
        error("B-SOSE's 5-day SIheff covers window centres $(first(stamps) - Hour(60)) to $(last(stamps) - Hour(60)), not $start_date to $end_date")
    read2(f, n, token) = NCDataset(d -> Float64.(coalesce.(d[datavar(d, token)][:, :, n], 0.0)), f)
    function msl_mean(t0, t1)
        acc, cnt = nothing, 0
        for y in year(t0):year(t1 - Millisecond(1))
            fy = filter(f -> startswith(f, "mean_sea_level_pressure_$(y)_"), era5)
            isempty(fy) && error("no ERA5 mean_sea_level_pressure_$(y)_*.nc in $era5_dir")
            NCDataset(joinpath(era5_dir, first(fy))) do e
                sel = findall(d -> t0 <= d < t1, e["valid_time"][:])
                isempty(sel) && return
                lon, lat = mod.(Float64.(e["longitude"][:]), 360), Float64.(e["latitude"][:])
                P = dropdims(sum(Float64.(e["msl"].var[:, :, first(sel):last(sel)]); dims = 3); dims = 3)
                P = P[[argmin(abs.(lon .- mod(x, 360))) for x in λh], [argmin(abs.(lat .- y)) for y in φc_halo]]
                acc = acc === nothing ? P : acc .+ P
                cnt += length(sel)
            end
        end
        cnt == 0 && error("no ERA5 msl between $t0 and $t1 in $era5_dir")
        return acc ./ cnt
    end
    for t in stamps
        haskey(recs[2], t) || error("no B-SOSE 5-day SIhsnow for $t (download_bsose_5day.sh --vars SIhsnow)")
        P = msl_mean(t - Day(5), t)
        ib = (P .- sum(P[interior...][wet]) / count(wet)) ./ (1027.0 * 9.81)
        load = 910.0 .* read2(recs[1][t]..., "SIheff")[ii, jj] .+ 330.0 .* read2(recs[2][t]..., "SIhsnow")[ii, jj]
        load[.!isfinite.(load)] .= 0
        push!(Xs, ib .+ load ./ 1027.0)
        push!(times, Dates.value(t - Hour(60) - start_date) / 1000)
    end
    return nothing
end

function add_parent_eta_correction!(field, time)
    PARENT_ETA[] === nothing && error("set_parent_eta_correction! was not called before the nest sampled the parent's η")
    times, Xs = PARENT_ETA[]
    n = clamp(searchsortedlast(times, time), 1, length(times) - 1)
    w = clamp((time - times[n]) / (times[n+1] - times[n]), 0.0, 1.0)
    is, js = axes(field.data, 1) .+ ETA_HALO, axes(field.data, 2) .+ ETA_HALO
    X = (1 - w) .* Xs[n][is, js] .+ w .* Xs[n+1][is, js]
    d = parent(field.data)
    d .+= Oceananigans.Architectures.on_architecture(Oceananigans.Architectures.architecture(field), reshape(X, size(d)))
    return nothing
end

function sample_parent!(field, loc::Tuple{Center, Center, Nothing}, source, time)
    invoke(sample_parent!, Tuple{Any, Any, Any, Any}, field, loc, source, time)
    add_parent_eta_correction!(field, time)
    return field
end

@assert which(sample_parent!, Tuple{Any, Tuple{Center, Center, Nothing}, Any, Any}).module == @__MODULE__
@assert which(sample_parent!, Tuple{Any, Tuple{Face, Center, Center}, Any, Any}).module != @__MODULE__
