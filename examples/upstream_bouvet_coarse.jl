# Run NumericalEarth's Bouvet example at 1/2° without rendering the movie, forced by the ERA5 files
# tools/era5_bouvet_ncar.jl cut from NSF NCAR's copy (the CDS rejects our requests).
# julia --project=. examples/upstream_bouvet_coarse.jl

using NumericalEarth

include(joinpath(@__DIR__, "..", "src", "data_paths.jl"))   # so_data_path: ERA5, MEOP, SPIRA in project storage
data_dir = get(ENV, "BSOSE_DIR", "/storage/scratch1/1/vnguyen480/SOWinWaRP/data")
era5_dir = get(ENV, "ERA5_DIR", so_data_path("era5-bouvet"))

upstream = pkgdir(NumericalEarth, "examples", "bouvet_nested_ocean_simulation.jl")
source = read(upstream, String)
simulation_source = first(split(source, "# ### A movie"; limit = 2))

edits = ["Nx = 8 *" => "Nx = 2 *",
         "Ny = 8 *" => "Ny = 2 *",
         "ERA5PrescribedAtmosphere(arch; start_date, end_date, region)" =>
             "ERA5PrescribedAtmosphere(arch; start_date, end_date, region, dataset = ERA5YearlySingleLevel(), dir = $(repr(era5_dir)))",
         "ERA5PrescribedRadiation(arch;  start_date, end_date, region)" =>
             "ERA5PrescribedRadiation(arch;  start_date, end_date, region, dataset = ERA5YearlySingleLevel(), dir = $(repr(era5_dir)))"]

for (old, _) in edits
    occursin(old, simulation_source) || error("the upstream example no longer contains `$old`")
end
coarse_source = replace(simulation_source, edits...)

@info "Running NumericalEarth's Bouvet example at 1/2°" source = upstream era5_dir
include_string(Main, coarse_source, upstream)
