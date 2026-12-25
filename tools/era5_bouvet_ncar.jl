# Convert the hourly ERA5 single-level fields NumericalEarth's Bouvet example (examples/bouvet_nested_ocean_simulation.jl,
# run by examples/upstream_bouvet_coarse.jl) reads, from a Globus copy of NSF NCAR's ERA5 (RDA ds633.0, GDEX /d633000/),
# into the files NumericalEarth's `ERA5YearlySingleLevel` reads for the example's region. Nothing is downloaded.
#
#   julia --project=. tools/era5_bouvet_ncar.jl
#
# The example forces 1-16 January 2000 over BoundingBox(grid; padding = 1) = 6°W-21°E, 58°S-49°S. Each output is
# <ERA5_DIR>/<CDS variable>_<2000>_-6.0_21.0_-58.0_-49.0.nc, named by NumericalEarth's own `metadata_filename`, and
# holds every hour of January 2000 only. That is enough: NumericalEarth finds each hour in a yearly file by its date.
# The files hold the region padded by two 0.25° cells, as a CDS area request does, with longitudes running -6.5 → 21.5
# across the prime meridian (NCAR stores 0 → 359.75). An output already on disk is skipped.
#
# SOURCE_DIR holds the 20 NCAR files, flat or in <YYYYMM>/ folders:
#   e5.oper.an.sfc.<param>.ll025sc.2000010100_2000013123.nc                for 128_165_10u 128_166_10v 128_167_2t
#                                                                          128_168_2d 128_134_sp
#   e5.oper.fc.sfc.accumu.<param>.ll025sc.1999121606_2000010106.nc,        for 128_142_lsp 128_143_cp 128_144_sf
#                                     ....2000010106_2000011606.nc,        128_169_ssrd 128_175_strd
#                                     ....2000011606_2000020106.nc
#
# NCAR stores the accumulations in forecast form: 12 hourly steps after each 06 and 18 UTC start, in half-month files.
# Each step is the accumulation over the hour ending at start + step, as ERA5 on the CDS, so it is written at that time.
# Total precipitation is NCAR's large-scale plus convective precipitation; snowfall is 128_144_sf. Mean sea level pressure
# is not converted: the example uses surface pressure.
#
#     SOURCE_DIR=<BSOSE_DIR>/ncar-era5-bouvet  ERA5_DIR=<BSOSE_DIR>/era5-bouvet

using Dates
using NCDatasets: NCDatasets
using NumericalEarth
using NumericalEarth.DataWrangling: metadata_filename

include(joinpath(@__DIR__, "..", "src", "data_paths.jl"))   # so_data_path: ERA5, MEOP, SPIRA in project storage
data_dir   = get(ENV, "BSOSE_DIR", "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
source_dir = get(ENV, "SOURCE_DIR", so_data_path("ncar-era5-bouvet"))
dir        = get(ENV, "ERA5_DIR", so_data_path("era5-bouvet"))

# MUST MATCH the example: BoundingBox(grid; padding = 1) for longitude (-5, 20), latitude (-57, -50)
region  = BoundingBox(longitude = (-6.0, 21.0), latitude = (-58.0, -49.0))
padding = 2 * 0.25
times   = DateTime(2000, 1, 1):Hour(1):DateTime(2000, 1, 31, 23)

analysis = "e5.oper.an.sfc"
forecast = "e5.oper.fc.sfc.accumu"

variables = [(name = :eastward_velocity,               short = "u10",  product = analysis, parameters = ["128_165_10u"]),
             (name = :northward_velocity,              short = "v10",  product = analysis, parameters = ["128_166_10v"]),
             (name = :temperature,                     short = "t2m",  product = analysis, parameters = ["128_167_2t"]),
             (name = :dewpoint_temperature,            short = "d2m",  product = analysis, parameters = ["128_168_2d"]),
             (name = :surface_pressure,                short = "sp",   product = analysis, parameters = ["128_134_sp"]),
             (name = :total_precipitation,             short = "tp",   product = forecast, parameters = ["128_142_lsp", "128_143_cp"]),
             (name = :snowfall,                        short = "sf",   product = forecast, parameters = ["128_144_sf"]),
             (name = :downwelling_shortwave_radiation, short = "ssrd", product = forecast, parameters = ["128_169_ssrd"]),
             (name = :downwelling_longwave_radiation,  short = "strd", product = forecast, parameters = ["128_175_strd"])]

expected_files = Dict(analysis => ["2000010100_2000013123"],
                      forecast => ["1999121606_2000010106", "2000010106_2000011606", "2000011606_2000020106"])

output_path(variable) = joinpath(dir, metadata_filename(ERA5YearlySingleLevel(), variable.name, first(times), region))

# Every .nc file under SOURCE_DIR, flat or one folder down
source_files = let files = String[]
    for entry in readdir(source_dir)
        path = joinpath(source_dir, entry)
        if isdir(path)
            append!(files, [joinpath(path, f) for f in readdir(path) if endswith(f, ".nc")])
        elseif endswith(entry, ".nc")
            push!(files, path)
        end
    end
    files
end

# One parameter's files in time order, or the names of those missing
function parameter_files(product, parameter)
    wanted = ["$product.$parameter.ll025sc.$span.nc" for span in expected_files[product]]
    found  = [findfirst(f -> basename(f) == w, source_files) for w in wanted]
    missing_files = wanted[isnothing.(found)]
    return isempty(missing_files) ? source_files[found] : missing_files
end

# The one variable in an NCAR file laid out on the grid (its name, e.g. VAR_2T or SSRD, differs per parameter)
field_name(ds, dims) = only(name for name in keys(ds) if NCDatasets.dimnames(ds[name]) == dims)

hour_index(time) = Dates.value(time - first(times)) ÷ 3_600_000 + 1

# NCAR's longitudes run 0 → 359.75, so a box across 0° is two index runs: the western one (shifted by -360) first
function longitude_runs(longitudes, (lo, hi))
    shifted = [λ >= 180 ? λ - 360 : λ for λ in longitudes]
    inside(λ) = lo - padding - 1e-6 <= λ <= hi + padding + 1e-6
    west = findall(k -> shifted[k] < 0 && inside(shifted[k]), eachindex(shifted))
    east = findall(k -> shifted[k] >= 0 && inside(shifted[k]), eachindex(shifted))
    runs = filter(!isempty, [west, east])
    for run in runs
        all(diff(run) .== 1) || error("a longitude run of $lo..$hi is not contiguous")
    end
    λ = vcat([shifted[run] for run in runs]...)
    all(diff(λ) .> 0) || error("the longitudes of $lo..$hi do not increase")
    return [first(run):last(run) for run in runs], λ
end

function latitude_range(latitudes, (lo, hi))
    inside = findall(φ -> lo - padding - 1e-6 <= φ <= hi + padding + 1e-6, latitudes)
    all(diff(inside) .== 1) || error("the latitude crop of $lo..$hi is not contiguous")
    return first(inside):last(inside)   # NCAR's latitude runs 90 → -90, like the CDS's; kept as is
end

# `var[runs..., j, rest...]` stitched along longitude
read_runs(var, runs, j, rest...) = cat([var[i, j, rest...] for i in runs]...; dims = 1)

function write_variable(variable, sources)
    path    = output_path(variable)
    written = falses(length(times))
    files   = [NCDatasets.Dataset(source[f]) for source in sources, f in eachindex(first(sources))]

    try
        grid = files[1, 1]
        runs, λ = longitude_runs(grid["longitude"][:], region.longitude)
        j = latitude_range(grid["latitude"][:], region.latitude)

        NCDatasets.Dataset(path * ".part", "c") do dst
            NCDatasets.defDim(dst, "longitude", length(λ))
            NCDatasets.defDim(dst, "latitude", length(j))
            NCDatasets.defDim(dst, "valid_time", length(times))
            NCDatasets.defVar(dst, "longitude", λ, ("longitude",); attrib = ["units" => "degrees_east"])
            NCDatasets.defVar(dst, "latitude", grid["latitude"][j], ("latitude",); attrib = ["units" => "degrees_north"])
            NCDatasets.defVar(dst, "valid_time", [Dates.value(t - DateTime(1900)) ÷ 3_600_000 for t in times], ("valid_time",);
                              attrib = ["units" => "hours since 1900-01-01 00:00:00", "calendar" => "proleptic_gregorian"])

            if variable.product == analysis
                source_name = field_name(grid, ("longitude", "latitude", "time"))
                field = NCDatasets.defVar(dst, variable.short, Float32, ("longitude", "latitude", "valid_time");
                                          chunksizes = [length(λ), length(j), 1], shuffle = true, deflatelevel = 1,
                                          attrib = ["units" => grid[source_name].attrib["units"],
                                                    "long_name" => grid[source_name].attrib["long_name"]])

                for src in files
                    file_times = src["time"][:]
                    all(diff(file_times) .== Hour(1)) || error("an NCAR $(variable.name) file is not hourly")

                    for block in Iterators.partition(findall(t -> first(times) <= t <= last(times), file_times), 24)
                        n = hour_index.(file_times[block])
                        all(diff(n) .== 1) || error("NCAR $(variable.name) hours are not consecutive")
                        field.var[:, :, n] = read_runs(src[source_name].var, runs, j, first(block):last(block))
                        written[n] .= true
                    end
                end
            else
                dims = ("longitude", "latitude", "forecast_hour", "forecast_initial_time")
                source_names = [field_name(src, dims) for src in files[:, 1]]
                field = NCDatasets.defVar(dst, variable.short, Float32, ("longitude", "latitude", "valid_time");
                                          chunksizes = [length(λ), length(j), 1], shuffle = true, deflatelevel = 1,
                                          attrib = ["units" => grid[source_names[1]].attrib["units"],
                                                    "long_name" => String(variable.name)])

                for f in axes(files, 2)
                    srcs   = files[:, f]
                    starts = srcs[1]["forecast_initial_time"][:]
                    steps  = srcs[1]["forecast_hour"][:]

                    for (k, start) in enumerate(starts)
                        valid  = [start + Hour(step) for step in steps]
                        inside = findall(t -> first(times) <= t <= last(times), valid)
                        isempty(inside) && continue

                        steps_inside = first(inside):last(inside)
                        n = hour_index(valid[first(inside)]) .+ (0:length(inside) - 1)
                        field.var[:, :, n] = sum(read_runs(src[name].var, runs, j, steps_inside, k)
                                                 for (src, name) in zip(srcs, source_names))
                        written[n] .= true
                    end
                end
            end
        end
    finally
        foreach(close, files)
    end

    all(written) || error("$path is missing $(count(!, written)) hours, from $(times[findfirst(!, written)])")
    mv(path * ".part", path; force = true)
    @info "Wrote $path"
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    isdir(source_dir) || error("SOURCE_DIR $source_dir does not exist")
    mkpath(dir)
    @info "ERA5 from $source_dir into $dir for $(first(times)) to $(last(times)), region $(region.longitude) x $(region.latitude)"

    todo = [variable for variable in variables if !isfile(output_path(variable))]
    sources = Dict(variable.name => [parameter_files(variable.product, p) for p in variable.parameters] for variable in todo)

    missing_files = unique(vcat([files for variable in todo for files in sources[variable.name]
                                 if !all(isfile, files)]...))
    isempty(missing_files) || error("$source_dir is missing:\n  " * join(missing_files, "\n  "))

    for variable in todo
        write_variable(variable, sources[variable.name])
    end
    @info "All $(length(variables)) ERA5 variables are in $dir"
end
