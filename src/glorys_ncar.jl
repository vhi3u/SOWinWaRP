# glorys_ncar.jl -- NSF NCAR's copy of GLORYS12V1 (GDEX d010049) cut into the files NumericalEarth's
# GLORYSDaily reads. NCAR holds one global file per day with every variable,
#
#     <source>/<YYYY>/mercatorglorys12v1_gl12_mean_<YYYYMMDD>_R<YYYYMMDD>.nc    (or flat in <source>)
#
# the same product, variable names, dimensions and packing as Copernicus' cmems_mod_glo_phy_my_0.083deg_P1D-m.
# A cut keeps one variable over a region plus two native cells, as NumericalEarth's Copernicus backend pads its
# requests, under the file name NumericalEarth gives that Metadatum, so NumericalEarth finds it and downloads
# nothing. Used by tools/prefetch_glorys.jl, which cuts and inpaints everything ahead of the run, and by
# examples/sowinwarp_glorys_baseline.jl, which checks it is all there. Needs Dates, NCDatasets, Logging,
# Oceananigans and NumericalEarth loaded.

const NCAR_MARGIN = 2 / 12            # two native (1/12 deg) cells
const GLORYS_ICE_RECORD_DAYS = 5      # the baseline samples GLORYS ice every 5 days (B-SOSE's cadence)

"The latest NCAR daily file for `date`, or `nothing` if it is missing and `required` is false."
function ncar_glorys_file(source, date; required = true)
    prefix = "mercatorglorys12v1_gl12_mean_" * Dates.format(date, "yyyymmdd") * "_R"
    for folder in (joinpath(source, string(year(date))), source)
        isdir(folder) || continue
        found = sort(filter(f -> startswith(f, prefix) && endswith(f, ".nc"), readdir(folder)))
        isempty(found) || return joinpath(folder, last(found))
    end
    required && error("no NCAR GLORYS file for $(Date(date)) in $source (looked for $(year(date))/$(prefix)*.nc)")
    return nothing
end

"""
    cut_ncar_glorys(src, name, region, path)

Write variable `name` (NCAR's own name: thetao, so, uo, vo, zos, siconc, sithick, ...) of the open NCAR
file `src`, over `region` (a BoundingBox, or `nothing` for the globe) plus NCAR_MARGIN, to `path`. Values
stay packed as NCAR stores them, with every attribute. Written to `path.part<pid>` and renamed, so a file at
`path` is always complete, even with several jobs cutting at once.
"""
function cut_ncar_glorys(src, name, region, path)
    λ, φ = src["longitude"][:], src["latitude"][:]
    pick(x, bounds) = isnothing(bounds) ? (1:length(x)) :
        (k = findall(c -> bounds[1] - NCAR_MARGIN <= c <= bounds[2] + NCAR_MARGIN, x);
         isempty(k) && error("$name: $bounds is outside the NCAR file"); minimum(k):maximum(k))
    i = pick(λ, isnothing(region) ? nothing : region.longitude)
    j = pick(φ, isnothing(region) ? nothing : region.latitude)
    v = src[name]
    dims = dimnames(v)
    index = Tuple(d == "longitude" ? i : d == "latitude" ? j : Colon() for d in dims)

    part = path * ".part" * string(getpid())   # per process: two jobs cutting one file never share a .part
    isfile(part) && rm(part)
    NCDataset(part, "c") do out
        for d in dims
            n = d == "longitude" ? length(i) : d == "latitude" ? length(j) : src.dim[d]
            defDim(out, d, n)
            c = src[d]
            cv = defVar(out, d, eltype(c.var), (d,); attrib = collect(c.attrib))
            cv.var[:] = d == "longitude" ? c.var[i] : d == "latitude" ? c.var[j] : c.var[:]
        end
        ov = defVar(out, name, eltype(v.var), dims; attrib = collect(v.attrib))
        ov.var[ntuple(_ -> Colon(), length(dims))...] = v.var[index...]
    end
    mv(part, path; force = true)
    return path
end

"The region the baseline reads GLORYS sea ice over: the domain plus a degree."
glorys_ice_region(λ₁, λ₂, φ₁, φ₂) = BoundingBox(longitude = (λ₁ - 1, λ₂ + 1), latitude = (φ₁ - 1, φ₂ + 1))

"""
The days the baseline samples GLORYS ice on, for a run from `first_date` to `last_date`: the day before
`first_date`, every `every` days after it, and the day after `last_date`, so the records (placed at noon)
bracket the run. Anchored to the RUN's first date: a converter cutting part of a run must call this with
the run's dates and keep the days in its window, not call it with the window.
"""
function glorys_ice_record_starts(first_date, last_date; every = GLORYS_ICE_RECORD_DAYS)
    starts = collect(floor(first_date, Day) - Day(1):Day(every):last_date)
    last(starts) + Hour(12) < last_date && push!(starts, floor(last_date, Day) + Day(1))
    return starts
end

# ── The GLORYS files a run reads, and their inpainted caches ─────────────────────────────────────
# Shared by tools/prefetch_glorys.jl (cuts and inpaints them ahead of the run) and
# examples/sowinwarp_glorys_baseline.jl (checks them at startup, then holds them all in memory).
# Needs Oceananigans and NumericalEarth loaded.

const GLORYS_OCEAN_NAMES = (:temperature, :salinity, :u_velocity, :v_velocity, :free_surface)
const GLORYS_OPEN_SIDES  = (:west, :east, :north)   # the south row is Antarctica: NumericalEarth's open_boundary_sides drops it
const INPAINT_HALO       = (3, 3, 3)                # regrid_from_metadata!'s default, so the cache is the run's own

"""
    glorys_run_files(dir, run_start, run_end; λ₁, λ₂, φ₁, φ₂, Nx, Ny)

Every GLORYS daily Metadatum a nested run over `run_start`-`run_end` reads, deduplicated by file:
T, S, u, v, η on each open side's strip (the regions NumericalEarth's BoundaryPrescribedComponent asks
for, computed with its own functions); the same five over the domain on the first days (the starting
state, and the temperature GLORYS' seafloor is taken from when there is no deptho); and the ice days.
Returns `(; metadata, first_strip_records, deptho, strips, width, w, padding)`: `first_strip_records`
is each strip variable's first record (to size the parent held in memory), `deptho` the Metadatum of
GLORYS' static seafloor over the nest's snapshot region (fetched from Copernicus only, so not in
`metadata`). The regions depend only on the horizontal extent and resolution, so a one-level stand-in
grid is used.
"""
function glorys_run_files(dir, run_start, run_end; λ₁, λ₂, φ₁, φ₂, Nx, Ny)
    DW = NumericalEarth.DataWrangling
    dataset = DW.GLORYS.GLORYSDaily()
    grid = LatitudeLongitudeGrid(CPU(); size = (Nx, Ny, 1), longitude = (λ₁, λ₂), latitude = (φ₁, φ₂), z = (-1, 0))

    padding = DW.default_horizontal_padding(dataset)
    width   = NumericalEarth.NestedModels.cells_spanning(grid, NumericalEarth.NestedModels.default_relaxation_degrees)
    w       = NumericalEarth.EarthSystemModels.relaxation_zone_width(grid, width)
    δλ, δφ  = DW.axis_padding(padding)
    λ, φ    = (λ₁ - δλ, λ₂ + δλ), (φ₁ - δφ, φ₂ + δφ)
    strips  = (west  = DW.BoundingBox(longitude = (λ₁ - δλ, λ₁ + w + δλ), latitude = φ),
               east  = DW.BoundingBox(longitude = (λ₂ - w - δλ, λ₂ + δλ), latitude = φ),
               north = DW.BoundingBox(longitude = λ, latitude = (φ₂ - w - δφ, φ₂ + δφ)))
    domain  = DW.BoundingBox(grid; padding)

    files = Dict{String, Any}()
    add!(m) = for d in m
        files[joinpath(d.dir, d.filename)] = d
    end
    strip_dates = DW.bracketing_dates(dataset, :temperature, (run_start, run_end))
    first_strip_records = []
    for side in GLORYS_OPEN_SIDES, name in GLORYS_OCEAN_NAMES
        series = DW.Metadata(name; dataset, dates = strip_dates, region = strips[side], dir)
        add!(series)
        push!(first_strip_records, first(series))
    end
    for name in GLORYS_OCEAN_NAMES
        add!(DW.Metadata(name; dataset, dates = DW.bracketing_dates(dataset, :temperature, [run_start]), region = domain, dir))
    end
    add!(DW.Metadatum(:temperature; dataset, date = run_start, region = domain, dir))
    ice_region = glorys_ice_region(λ₁, λ₂, φ₁, φ₂)
    for date in glorys_ice_record_starts(run_start, run_end), name in (:sea_ice_concentration, :sea_ice_thickness)
        add!(DW.Metadatum(name; dataset, date, region = ice_region, dir))
    end
    metadata = [files[k] for k in sort(collect(keys(files)))]
    deptho = DW.Metadatum(:depth; dataset = DW.GLORYS.GLORYSStatic(), region = domain, dir)
    return (; metadata, first_strip_records, deptho, strips, width, w, padding)
end

"Does `m` get inpainted when read (ocean: yes; ice: never), and is its cache still missing?"
needs_inpainting(m) = !isnothing(NumericalEarth.DataWrangling.default_inpainting(m)) &&
                      !isfile(NumericalEarth.DataWrangling.inpainted_metadata_path(m))

"""
    inpaint_glorys!(m)

Inpaint `m` as the run would and write NumericalEarth's cache of it, <file>_inpainted.jld2, beside the
file. `Field(metadatum, arch)` (DataWrangling/metadata_field.jl) loads that cache, silently, whenever its
inpainting_maxiter matches, and only otherwise inpaints. Same inpainting and halo as the run's
regrid_from_metadata!, so the cache is the one the run would have written. Written to a per-process
.part and renamed, so a run reading it meanwhile never sees half a file.
"""
function inpaint_glorys!(m)
    DW = NumericalEarth.DataWrangling
    inpainting = DW.default_inpainting(m)
    field = Logging.with_logger(Logging.ConsoleLogger(stderr, Logging.Warn)) do   # NumericalEarth logs two lines per field
        Field(m, CPU(); inpainting, halo = INPAINT_HALO, cache_inpainted_data = false)
    end
    path = DW.inpainted_metadata_path(m)
    part = path * ".part" * string(getpid())
    DW.jldopen(part, "w") do file
        file["data"] = parent(field)
        file["inpainting_maxiter"] = inpainting.maxiter
    end
    mv(part, path; force = true)
    return nothing
end

# ── examples/sowinwarp_bouvet.jl: ocean-only, so the same files without sea ice ────────────────────
# Shared by tools/prefetch_glorys_bouvet.jl (cuts and inpaints them) and the run (checks them at startup).

"Every GLORYS daily Metadatum the ocean-only Bouvet run reads: glorys_run_files without the sea-ice records."
bouvet_glorys_files(dir, run_start, run_end; kw...) =
    [m for m in glorys_run_files(dir, run_start, run_end; kw...).metadata
     if m.name ∉ (:sea_ice_concentration, :sea_ice_thickness)]

# ── examples/sowinwarp_bouvet_ice.jl: the same, plus the sea ice NumericalEarth's nested_sea_ice_simulation reads ────
# parent_sea_ice (NestedModels/sea_ice_open_boundaries.jl at 768ed1d): h, ℵ, u, v as FieldTimeSeries on the child grid,
# every day of the run (bracketing_dates), over the child's BoundingBox padded by the dataset's default padding: the
# region glorys_run_files already uses for the domain snapshot.
const GLORYS_ICE_NAMES = (:sea_ice_thickness, :sea_ice_concentration, :sea_ice_u_velocity, :sea_ice_v_velocity)

"Every GLORYS daily sea-ice Metadatum nested_sea_ice_simulation(ocean, GLORYSDaily(); dates) reads, deduplicated by file."
function bouvet_glorys_ice_files(dir, run_start, run_end; λ₁, λ₂, φ₁, φ₂, Nx, Ny)
    DW = NumericalEarth.DataWrangling
    dataset = DW.GLORYS.GLORYSDaily()
    grid = LatitudeLongitudeGrid(CPU(); size = (Nx, Ny, 1), longitude = (λ₁, λ₂), latitude = (φ₁, φ₂), z = (-1, 0))
    region = DW.BoundingBox(grid; padding = DW.default_horizontal_padding(dataset))
    files = Dict{String, Any}()
    for name in GLORYS_ICE_NAMES
        for m in DW.Metadata(name; dataset, dates = DW.bracketing_dates(dataset, name, (run_start, run_end)), region, dir)
            files[joinpath(m.dir, m.filename)] = m
        end
    end
    return [files[k] for k in sort(collect(keys(files)))]
end

"The files of `files` that are not cut, or whose inpainted cache is missing."
bouvet_glorys_not_ready(files) = [m for m in files if !isfile(NumericalEarth.DataWrangling.metadata_path(m)) || needs_inpainting(m)]
