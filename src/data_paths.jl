# Where the observational and forcing datasets live on PACE.
#
# Scratch is purged after ~45 days untouched, so the data that cannot simply be fetched again
# (ERA5 converted from NCAR, MEOP, SPIRA) live in project storage. B-SOSE, GLORYS and the
# caches stay on scratch (default_bsose_directory in setup_bsose.jl): they can be re-fetched.
#
# so_data_path(name) returns the project copy if it is there, else the old scratch copy, so a
# script works before, during and after the move. When neither exists (a new download) it
# returns the project path, so new data land in project storage.
#
# Plain Julia, no dependencies: tools include it directly, the runs through setup_bsose.jl.

if !@isdefined(so_data_path)

const SO_DATA_DIR      = "/storage/project/r-ldove6-0/vnguyen480/SO_DATA"
const SCRATCH_DATA_DIR = "/storage/scratch1/1/vnguyen480/SOWinWaRP/data"

function so_data_path(name::AbstractString)
    for root in (SO_DATA_DIR, SCRATCH_DATA_DIR)
        p = joinpath(root, name)
        ispath(p) && return p
    end
    return joinpath(SO_DATA_DIR, name)
end

end
