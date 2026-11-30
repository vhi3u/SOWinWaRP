# Make everything examples/sowinwarp_bouvet.jl and examples/sowinwarp_bouvet_ice.jl read from GLORYS ready, so the runs
# load it and never cut or inpaint (no "Inpainting ..." lines in their logs). tools/prefetch_glorys.jl's counterpart for
# those runs. One CPU job:
#
#   ./create_job.sh prefetch_glorys_bouvet cpu 12 none 32G tools/prefetch_glorys_bouvet.jl
#   sbatch slurm_prefetch_glorys_bouvet.sh
#
# It ends with "GLORYS READY" or with an error saying what is missing. Rerun it after any failure: whatever is
# already done is skipped. In order:
#
#   1. check: every GLORYS file the runs read (src/glorys_ncar.jl, glorys_run_files: T, S, u, v and η on the west,
#      east and north strips for every day, and the same five over the domain on the first days; and, for the
#      sea-ice run, bouvet_glorys_ice_files: siconc, sithick, usi and vsi over the domain for every day) that is on
#      disk but does not open is deleted, so it is made again below;
#   2. cut: each missing file, from that day's file in the Globus copy of NSF NCAR's GLORYS12V1 (GDEX d010049),
#      under the name NumericalEarth gives it;
#   3. inpaint: each file as the run would, written as NumericalEarth's own cache of it beside the file
#      (<file>_inpainted.jld2), which the run then loads silently instead of inpainting.
#
# Every file is written to a .part file and renamed, so a file on disk is always whole. Reads no ENV.

using Dates, Printf, Logging
using NCDatasets
using Oceananigans
using NumericalEarth
using NumericalEarth.DataWrangling: Metadatum, dataset_variable_name, metadata_path, default_inpainting,
                                    inpainted_metadata_path, jldopen
using NumericalEarth.DataWrangling.GLORYS: GLORYSDaily

include(joinpath(@__DIR__, "..", "src", "glorys_ncar.jl"))

# MUST MATCH examples/sowinwarp_bouvet.jl and sowinwarp_bouvet_ice.jl: the dates set which days are read, and the domain and resolution
# set every region, which is part of every file name
const data_dir  = "/storage/scratch1/1/vnguyen480/SOWinWaRP/data"
const source    = joinpath(data_dir, "ncar-glorys")
const dir       = joinpath(data_dir, "glorys")
const RUN_START = DateTime(2014, 1, 2)
const RUN_END   = DateTime(2015, 1, 2)
const λ₁, λ₂ = 90.0, 150.0
const φ₁, φ₂ = -70.0, -50.0
const Nx, Ny = 6 * 60, 6 * 20
mkpath(dir)

# A daily GLORYS file is "downloaded" by finding it: step 2 has cut it by the time anything reads it
function NumericalEarth.DataWrangling.Downloads.download(meta::Metadatum{<:GLORYSDaily}; kwargs...)
    path = joinpath(meta.dir, meta.filename)
    isfile(path) || error("$path is not cut")
    return path
end

t₀ = time()
elapsed() = @sprintf("%.2f h", (time() - t₀) / 3600)
files = vcat(bouvet_glorys_files(dir, RUN_START, RUN_END; λ₁, λ₂, φ₁, φ₂, Nx, Ny),
             bouvet_glorys_ice_files(dir, RUN_START, RUN_END; λ₁, λ₂, φ₁, φ₂, Nx, Ny))
@info "GLORYS prefetch for sowinwarp_bouvet, $RUN_START to $RUN_END: $(length(files)) files in $dir"

# ── 1. check what is on disk ─────────────────────────────────────────────────────────────────
opens(path) = try
    NCDataset(close, path); true
catch
    false
end
cache_opens(m) = try
    jldopen(inpainted_metadata_path(m), "r") do file
        haskey(file, "data") && file["inpainting_maxiter"] == default_inpainting(m).maxiter
    end
catch
    false
end

broken = 0
for m in files
    path = metadata_path(m)
    if isfile(path) && !opens(path)
        rm(path); rm(inpainted_metadata_path(m); force = true)
        global broken += 1
    elseif isfile(inpainted_metadata_path(m)) && !cache_opens(m)
        rm(inpainted_metadata_path(m))
        global broken += 1
    end
end
@info "1. check: $broken broken files deleted, to be made again ($(elapsed()))"

# ── 2. cut the missing files from NCAR's daily files ─────────────────────────────────────────
to_cut = Dict{Date, Vector{Any}}()
for m in files
    isfile(metadata_path(m)) || push!(get!(to_cut, Date(m.dates), Any[]), m)
end
if !isempty(to_cut)
    isdir(source) || error("$(sum(length, values(to_cut))) GLORYS files are not cut, and $source is not there to cut them from")
    no_ncar = Date[]
    for (n, day) in enumerate(sort(collect(keys(to_cut))))
        path = ncar_glorys_file(source, DateTime(day); required = false)
        if isnothing(path)
            push!(no_ncar, day)
            continue
        end
        NCDataset(path) do src
            for m in to_cut[day]
                cut_ncar_glorys(src, dataset_variable_name(m), m.region, metadata_path(m))
            end
        end
        n % 30 == 0 && @info "2. cut: $n of $(length(to_cut)) days ($(elapsed()))"
    end
    isempty(no_ncar) || error("no NCAR file in $source for $(length(no_ncar)) days the run needs: " * join(string.(no_ncar), ", "))
end
@info "2. cut: $(sum(length, values(to_cut); init = 0)) files cut ($(elapsed()))"

# ── 3. inpaint ────────────────────────────────────────────────────────────────────────────────
todo = filter(needs_inpainting, files)
for (n, m) in enumerate(todo)
    inpaint_glorys!(m)
    n % 500 == 0 && @info "3. inpaint: $n of $(length(todo)) ($(elapsed()))"
end
@info "3. inpaint: $(length(todo)) files inpainted ($(elapsed()))"

# ── ready? ─────────────────────────────────────────────────────────────────────────────────────
not_ready = bouvet_glorys_not_ready(files)
isempty(not_ready) || error("NOT READY: $(length(not_ready)) GLORYS files not cut or not inpainted, e.g. $(metadata_path(first(not_ready)))")
@info "GLORYS READY: all $(length(files)) files cut and inpainted ($(elapsed())). Submit sowinwarp_bouvet or sowinwarp_bouvet_ice."
