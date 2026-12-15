# tidy_outputs.jl -- move run output from the repo root into one folder per run: output/<short name>/, and clear out
# the root's checkpoints and job scripts.
#
#     julia --project=. tools/tidy_outputs.jl            # list what would move and what would be deleted (changes nothing)
#     MOVE=1 julia --project=. tools/tidy_outputs.jl     # move run output
#     CLEAN=1 julia --project=. tools/tidy_outputs.jl    # delete checkpoints and slurm_*.sh
#
# Deleted with CLEAN=1 (both can be set at once):
#   <run>_checkpoint_iteration<N>.jld2   no run script checkpoints any more, and the code they were written by is gone
#   slurm_*.sh                           create_job.sh writes a fresh one at every submission, and sbatch keeps its own
#                                        copy, so deleting one never touches a queued or running job
# Both skip a file changed in the last MIN_AGE minutes, and checkpoints of a locked run.
#
# A run's files are <prefix>_<suffix>.nc (or .jld2, the old JLD2 writers) with a suffix from RUN_OUTPUT_SUFFIXES
# (src/run_registry.jl). They keep their
# names; only the folder changes, and it is the run's short name (output/cpl/ for the long-named baseline). Every tool
# finds them through run_file, which also still looks in the repo root, so moving is safe at any time a run is not
# writing. The short-name symlinks that tools/link_short_names.jl made in the root (cpl_surface.nc -> the long file)
# are removed with their targets: run_file resolves short names itself.
#
# Left alone: a run with a lock (<run>.lock/, a job is writing it), a file changed in the last MIN_AGE minutes (30;
# a run still writing, or one whose lock was lost), anything whose destination already exists, and every .nc that is
# not a run's (coastal_freshwater_hj.nc etc.).

include(joinpath(@__DIR__, "..", "src", "run_registry.jl"))
using Printf

const ROOT    = normpath(get(ENV, "DIR", joinpath(@__DIR__, "..")))
const MOVE    = get(ENV, "MOVE", "0") == "1"
const CLEAN   = get(ENV, "CLEAN", "0") == "1"
const MIN_AGE = parse(Float64, get(ENV, "MIN_AGE", "30"))    # minutes

# The longest suffix first: x_free_surface.nc is free_surface, not surface; x_sea_ice_fluxes.nc is not sea_ice.
const SUFFIXES = sort(union(RUN_OUTPUT_SUFFIXES, ["face_west", "face_east", "face_north", "surface_fields"]);
                      by = length, rev = true)

"(prefix, suffix) of a run file's name, or nothing."
function split_run_file(f)
    occursin("_checkpoint_iteration", f) && return nothing
    stem = endswith(f, ".nc") ? f[1:end-3] : endswith(f, ".jld2") ? f[1:end-5] : return nothing
    for s in SUFFIXES
        endswith(stem, "_" * s) && length(stem) > length(s) + 1 && return (stem[1:end-length(s)-1], s)
    end
    return nothing
end

locked(run) = isdir(joinpath(ROOT, run * ".lock")) || isdir(joinpath(ROOT, run_short(run) * ".lock"))
age_minutes(p) = (time() - mtime(p)) / 60

moves = Dict{String, Vector{Tuple{String, String}}}()     # folder => [(from, to)]
held  = Dict{String, String}()                            # prefix => why it stays
links = String[]
for f in sort(readdir(ROOT))
    p = joinpath(ROOT, f)
    sp = split_run_file(f)
    sp === nothing && continue
    prefix, _ = sp
    if islink(p)
        # a short-name link (cpl_surface.nc -> long file in the root), or a dangling one
        target = joinpath(ROOT, readlink(p))
        (!ispath(target) || any(r -> r.short == prefix, RUN_REGISTRY)) && push!(links, p)
        continue
    end
    isfile(p) || continue
    if locked(prefix)
        held[prefix] = "locked: a job is writing it ($(run_short(prefix)).lock/)"
        continue
    elseif age_minutes(p) < MIN_AGE
        held[prefix] = @sprintf("%s changed %.0f min ago (still writing?)", f, age_minutes(p))
        continue
    end
    to = joinpath(run_dir(prefix; root = ROOT), f)
    if ispath(to)
        held[prefix] = "$(relpath(to, ROOT)) already exists"
        continue
    end
    push!(get!(moves, run_short(prefix), Tuple{String, String}[]), (p, to))
end
# a run held back for one file keeps all of them in the root, so a run is never split between two places
for prefix in keys(held), folder in (run_short(prefix),)
    haskey(moves, folder) && filter!(((from, _),) -> split_run_file(basename(from))[1] != prefix, moves[folder])
end
filter!(kv -> !isempty(kv.second), moves)

gb(paths) = sum(filesize, paths; init = 0) / 1e9
println(MOVE ? "moving run output into output/<run>/ under $ROOT" : "DRY RUN (MOVE=1 to move): run output into output/<run>/ under $ROOT")
for folder in sort(collect(keys(moves)))
    m = moves[folder]
    @printf("  %-40s %2d files %7.2f GB   from %s_*\n", "output/$folder/", length(m), gb(first.(m)),
            split_run_file(basename(m[1][1]))[1])
end
for (prefix, why) in sort(collect(held))
    println("  stays  ", rpad(prefix, 40), why)
end
isempty(links) || println("  ", length(links), " short-name symlinks in the root to remove (",
                          join(basename.(links[1:min(3, end)]), ", "), length(links) > 3 ? ", ..." : "", ")")

"Move every planned file (a rename on the same filesystem) and drop the links; the number moved."
function move_all(moves, links)
    n = 0
    for (folder, m) in moves, (from, to) in m
        mkpath(dirname(to))
        mv(from, to)
        n += 1
    end
    foreach(rm, links)
    return n
end

# ── checkpoints and job scripts (CLEAN=1) ─────────────────────────────────────────────────────────────────────────────
checkpoint_run(f) = (m = match(r"^(.+)_checkpoint_iteration\d+\.jld2$", f); m === nothing ? nothing : m.captures[1])
doomed = String[]
kept   = String[]
for f in sort(readdir(ROOT))
    p = joinpath(ROOT, f)
    isfile(p) && !islink(p) || continue
    ckrun = checkpoint_run(f)
    (ckrun !== nothing || (startswith(f, "slurm_") && endswith(f, ".sh"))) || continue
    if age_minutes(p) < MIN_AGE || (ckrun !== nothing && locked(ckrun))
        push!(kept, f)
    else
        push!(doomed, p)
    end
end
let ck = filter(p -> checkpoint_run(basename(p)) !== nothing, doomed), sh = setdiff(doomed, ck)
    isempty(ck) || @printf("  %3d checkpoints to delete, %.2f GB (runs: %s)\n", length(ck), gb(ck),
                           join(unique(checkpoint_run.(basename.(ck))), ", "))
    isempty(sh) || @printf("  %3d slurm_*.sh job scripts to delete\n", length(sh))
    isempty(kept) || println("  kept (changed in the last $(round(Int, MIN_AGE)) min, or a locked run): ", join(kept, ", "))
end

if MOVE
    n_moved = move_all(moves, links)
    println("moved $n_moved files into $(length(moves)) folders; removed $(length(links)) links")
end
if CLEAN
    foreach(rm, doomed)
    println("deleted $(length(doomed)) checkpoints and job scripts")
end
MOVE || CLEAN || println("nothing changed (MOVE=1 moves, CLEAN=1 deletes)")
