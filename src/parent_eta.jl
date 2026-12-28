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
#
#     set_parent_eta_correction!(start_date, end_date; bdir, era5_dir, λc, φc_halo, wet, rows)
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

function set_parent_eta_correction!(start_date, end_date; bdir, era5_dir, λc, φc_halo, wet, rows)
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
