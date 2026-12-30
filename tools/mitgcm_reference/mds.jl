# mds.jl -- read MITgcm MDS output (.meta + big-endian .data) and the binary inputs run_reference.jl writes.
# Included by inspect.jl and compare_thermo.jl.

const REF_NX, REF_NY = 80, 42

"""Parse a .meta file: (dims, prec, nrecords, fields)."""
function read_meta(path)
    txt = read(path, String)
    dimblock = match(r"dimList\s*=\s*\[(.*?)\];"s, txt).captures[1]
    nums = parse.(Int, split(strip(replace(dimblock, r"[,\s]+" => " "))))
    dims = Tuple(nums[1:3:end])
    prec = match(r"dataprec\s*=\s*\[\s*'(\w+)'", txt).captures[1]
    nrec = parse(Int, match(r"nrecords\s*=\s*\[\s*(\d+)", txt).captures[1])
    m = match(r"fldList\s*=\s*\{(.*?)\};"s, txt)
    fields = m === nothing ? String[] : [strip(c.captures[1]) for c in eachmatch(r"'([^']*)'", m.captures[1])]
    return (; dims, prec, nrec, fields)
end

"""Iterations present for `prefix` in `dir` (prefix.0000000018.data -> 18), sorted."""
function mds_iterations(dir, prefix)
    its = Int[]
    for f in readdir(dir)
        m = match(Regex("^" * prefix * raw"\.(\d{10})\.data$"), f)
        m === nothing || push!(its, parse(Int, m.captures[1]))
    end
    return sort(its)
end

"""Read diagnostics file `prefix.<iter>` in `dir` as Dict(field => NX×NY matrix). One level per field (Nr = 1)."""
function read_mds(dir, prefix, iter)
    base = joinpath(dir, string(prefix, ".", lpad(iter, 10, '0')))
    meta = read_meta(base * ".meta")
    T = meta.prec == "float64" ? Float64 : Float32
    nx, ny = meta.dims[1], meta.dims[2]
    raw = Vector{T}(undef, nx * ny * meta.nrec)
    read!(base * ".data", raw)
    raw .= ntoh.(raw)
    A = reshape(Float64.(raw), nx, ny, meta.nrec)
    length(meta.fields) == meta.nrec || error("$base: $(meta.nrec) records for $(length(meta.fields)) fields " *
                                              "(this reader assumes one level per field)")
    return Dict(meta.fields[k] => A[:, :, k] for k in eachindex(meta.fields))
end

"""Read a grid array MITgcm wrote at the start of a run (WRITE_GRID: `DXC.data`/`.meta`, ... in the run folder)."""
function read_grid(dir, name)
    meta = read_meta(joinpath(dir, name * ".meta"))
    T = meta.prec == "float64" ? Float64 : Float32
    raw = Vector{T}(undef, meta.dims[1] * meta.dims[2])
    read!(joinpath(dir, name * ".data"), raw)
    return reshape(Float64.(ntoh.(raw)), meta.dims[1], meta.dims[2])
end

"""Read an input field run_reference.jl wrote (big-endian Float64, NX×NY)."""
function read_input(dir, name)
    raw = Vector{Float64}(undef, REF_NX * REF_NY)
    read!(joinpath(dir, name), raw)
    return reshape(ntoh.(raw), REF_NX, REF_NY)
end

"""The number after `name =` in a namelist file (first match), or `nothing`."""
function namelist_value(path, name)
    m = match(Regex("\\b" * name * raw"\s*=\s*([-+0-9.eEdD]+)"), read(path, String))
    return m === nothing ? nothing : parse(Float64, replace(m.captures[1], r"[dD]" => "e"))
end

"""
A parameter as MITgcm printed it in its log (`(PID.TID ...) NAME = /* ... */` then the value on the next line),
or `nothing`.
"""
function logged_parameter(logpath, name)
    lines = readlines(logpath)
    for (k, l) in enumerate(lines)
        occursin(Regex("\\)\\s*" * name * raw"\s*=\s*/\*"), l) || continue
        k < length(lines) || return nothing
        m = match(r"([-+]?\d+\.\d*E[-+]\d+)", lines[k+1])
        return m === nothing ? nothing : parse(Float64, m.captures[1])
    end
    return nothing
end
