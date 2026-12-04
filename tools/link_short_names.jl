# link_short_names.jl -- give every registered run its short name: <short>_<suffix>.nc -> <long>_<suffix>.nc symlinks
# in DIR (default "."), and logs/<short>.out/.err -> logs/<long>.out/.err. Nothing is moved or renamed; the long files
# stay where they are, so old notes and plots keep working, and every tool accepts the short name.
#
#     julia --project=. tools/link_short_names.jl            # make the links (safe to rerun)
#     LIST=1 julia --project=. tools/link_short_names.jl     # only print the registry and what exists
#
# The names live in src/run_registry.jl. A link is only made where the long file exists and the short name is free
# (an existing real file with the short name is never touched). Runs named the short way (short == long) need no link.

include(joinpath(@__DIR__, "..", "src", "run_registry.jl"))

const DIR  = get(ENV, "DIR", ".")
const LIST = get(ENV, "LIST", "0") == "1"

made = skipped = 0
for r in RUN_REGISTRY
    pairs = [(joinpath(DIR, "$(r.short)_$(s).nc"), "$(r.long)_$(s).nc") for s in RUN_OUTPUT_SUFFIXES]
    append!(pairs, [(joinpath(DIR, "logs", "$(r.short).$(e)"), "$(r.long).$(e)") for e in ("out", "err")])
    have = [target for (link, target) in pairs if isfile(joinpath(dirname(link), target))]
    if LIST
        println(rpad(r.short, 18), rpad(isempty(have) ? "-" : "$(length(have)) files", 10), r.note)
        continue
    end
    r.short == r.long && continue
    for (link, target) in pairs
        isfile(joinpath(dirname(link), target)) || continue
        if islink(link)
            readlink(link) == target && continue
            rm(link)                                   # a stale link from an earlier registry
        elseif ispath(link)
            @warn "$link is a real file, not a link: left alone"
            global skipped += 1
            continue
        end
        symlink(target, link)                          # relative target: the link and its file share a directory
        global made += 1
    end
end
LIST || @info "short-name links: $made made, $skipped skipped (real files) in $(abspath(DIR))"
