# ==============================================================================================
# spira_profiles.jl -- the Spira et al. (2024) profiles (zenodo 10258138, qc_profile_ds_2dbar.nc: Argo, MEOP, SOCCOM,
# WOD18 ship and glider CTDs, QC'd, on 2 dbar levels) inside a box, read once. Shared by tools/compare_spira_mld.jl
# and tools/spira_winter_water.jl so the two read the same profiles the same way.
#
#     include(joinpath(@__DIR__, "spira_profiles.jl"))
#     P = read_spira_profiles(path; box = (90.0, 150.0, -70.0, -45.0), years = 2013:2021, pmin = -Inf, pmax = Inf,
#                             tnames = ("temp", "ctemp", "TEMP"), snames = ("psal", "asal", "PSAL"))
#     P.lon, P.lat, P.time      one per profile (lon in 0-360)
#     P.pres                    the levels kept (dbar), top first: pmin <= pres <= pmax
#     tnames/snames             the first of each present is read (temp/psal by default; ctemp/asal for TEOS-10)
#     P.T, P.S                  (levels, profiles), NaN where missing
#     P.own                     the file's own `mld` (NaN if absent); P.tv, P.sv the variable names read
#
# Needs NCDatasets, Dates and Printf loaded by the includer.
# LOGIN-NODE SAFE: whole storage chunks along the profile axis are read, each once (a compressed chunk is decompressed
# in full for any read that touches it, so reading scattered runs re-decompressed the same chunks thousands of times).
# ==============================================================================================

spira_f64(A) = Float64.(coalesce.(A, NaN))

function spira_firstkey(ds, names, path)
    k = findfirst(n -> haskey(ds, n), names)
    k === nothing && error("none of $names in $path")
    return names[k]
end

function read_spira_profiles(path; box, years, pmin = -Inf, pmax = Inf,
                             tnames = ("temp", "ctemp", "TEMP"), snames = ("psal", "asal", "PSAL"))
    isfile(path) || error("$path not found (zenodo 10258138, qc_profile_ds_2dbar.nc)")
    NCDataset(path) do ds
        tv, sv = spira_firstkey(ds, tnames, path), spira_firstkey(ds, snames, path)
        dn = dimnames(ds[tv]); length(dn) == 2 || error("$tv has dims $dn, expected (pres, n_prof)")
        presfirst = occursin("pres", lowercase(dn[1]))
        lon = mod.(spira_f64(ds["lon"][:]), 360); lat = spira_f64(ds["lat"][:]); tim = ds["time"][:]
        allpres = spira_f64(ds["pres"][:])
        ks = findall(p -> pmin <= p <= pmax, allpres)
        isempty(ks) && error("no levels in $pmin-$pmax dbar in $path")
        K0, K = first(ks), last(ks)
        pres = allpres[K0:K]
        sel = findall(n -> box[1] <= lon[n] <= box[2] && box[3] <= lat[n] < box[4] && !ismissing(tim[n]) &&
                           year(tim[n]) in years, eachindex(lat))
        @info @sprintf("Spira: %d profiles, %d levels (%.0f-%.0f dbar) read; %d in %.0f-%.0fE %.0f-%.0fS, %s",
                       length(lat), length(pres), pres[1], pres[end], length(sel), box[1], box[2], -box[4], -box[3], years)
        T = fill(NaN, length(pres), length(sel)); S = similar(T)
        storage, cs = chunking(ds[tv])
        pdim = presfirst ? 2 : 1
        cn = storage == :chunked ? cs[pdim] : 4096
        cn * length(allpres) > 5e7 && (@warn "chunks of $cn profiles are too big to hold; reading 8192 at a time (slow)"; cn = 8192)
        @info "Spira $tv: $storage, chunks $(storage == :chunked ? Tuple(cs) : "-"); reading $cn profiles at a time"
        nprof = size(ds[tv], pdim)
        a, nblk, tlast = 1, 0, time()
        while a <= length(sel)
            c0 = (sel[a] - 1) ÷ cn * cn + 1; r = c0:min(c0 + cn - 1, nprof)
            b = something(findlast(<=(last(r)), sel), a)
            keep = sel[a:b] .- c0 .+ 1
            rdv(v) = presfirst ? spira_f64(ds[v][:, r][K0:K, keep]) : permutedims(spira_f64(ds[v][r, :][keep, K0:K]))
            T[:, a:b] = rdv(tv); S[:, a:b] = rdv(sv)
            a = b + 1; nblk += 1
            if time() - tlast > 60
                @info @sprintf("  Spira read: %d/%d profiles (%d chunks)", b, length(sel), nblk); tlast = time()
            end
        end
        own = haskey(ds, "mld") ? spira_f64(ds["mld"][sel]) : fill(NaN, length(sel))
        return (; lon = lon[sel], lat = lat[sel], time = DateTime.(tim[sel]), pres, T, S, own, tv, sv)
    end
end
