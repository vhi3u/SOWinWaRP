# pin_upgrade.jl -- move this checkout to one fixed set of upstream versions, in one resolve, with a way back:
#
#     NumericalEarth  6e6d5389 (ss/nested-ocean-model, 2026-12-01, v0.9.5: the inverse barometer upstream, atmospheric
#                     pressure forwarded to the child, #967 parent ice into ice-free boundary cells, restore fix)
#     Oceananigans    0.118.3  (#6507 radiating velocity boundaries stepped after the barotropic correction, #6524
#                     NetInflow, #6538, #6484)
#     ClimaSeaIce     0.7.4    (the last release that allows Oceananigans 0.118; 0.7.5 needs 0.119)
#
# Chosen 2026-12-05: #676's newer head (e42d8c45, 2026-12-04) carries an unmerged DataWrangling rewrite (#863).
#
#     julia --project=. tools/pin_upgrade.jl            # pin the set
#     julia --project=. tools/pin_upgrade.jl check      # say what the project has, change nothing
#     julia --project=. tools/pin_upgrade.jl rollback   # back to the Manifest before the last pin
#
# Run it in the one checkout, SOWinWaRP-nested (no side checkouts). It moves every later run and tool there to these
# versions; check the queue first, since a job loads its packages when it starts.
# FROM A LOGIN NODE, pin and rollback SUBMIT THEMSELVES as a 1-GPU job (./create_job.sh writes slurm_pin_upgrade.sh;
# your account stays in that gitignored script); the log is out/pin_upgrade. It never precompiles without a GPU:
# precompiling on a CPU node breaks CUDA for every later GPU job in the checkout.

using Pkg, UUIDs

const NE_URL   = "https://github.com/NumericalEarth/NumericalEarth.jl"
const NE_REV   = "6e6d53896bb35fbd7e50e39efcf57210d6f67c47"
const OC_VER   = v"0.118.3"
const CSI_VER  = v"0.7.4"
const WANT     = Dict("NumericalEarth" => v"0.9.5", "Oceananigans" => OC_VER, "ClimaSeaIce" => CSI_VER)
const UUIDS    = Dict("NumericalEarth" => UUID("904d977b-046a-4731-8b86-9235c0d1ef02"),
                      "Oceananigans"   => UUID("9e8cae18-63c1-5223-a75c-80ca9d6e9a09"),
                      "ClimaSeaIce"    => UUID("6ba0ff68-24e6-4315-936c-2e99227c95a4"))

const PROJECT  = dirname(Base.active_project())
const MANIFEST = joinpath(PROJECT, "Manifest.toml")
const JOB      = "pin_upgrade"
const MODE     = isempty(ARGS) ? get(ENV, "PIN_MODE", "pin") : ARGS[1]
MODE in ("pin", "check", "rollback") || error("usage: julia --project=. tools/pin_upgrade.jl [check|rollback]")

has_gpu() = try success(pipeline(`nvidia-smi -L`; stdout = devnull, stderr = devnull)) catch; false end
require_gpu(what) = has_gpu() ||
    error("no GPU on this node: $what precompiles. Run it from a login node (it submits a GPU job) or on a GPU node.")

function submit_job(mode)
    has_gpu() && return false
    haskey(ENV, "SLURM_JOB_ID") && error("inside job $(ENV["SLURM_JOB_ID"]) but this node has no GPU: resubmit with a GPU")
    isfile(joinpath(PROJECT, "create_job.sh")) || error("create_job.sh not found in $PROJECT (copy it in: it holds your account)")
    cd(PROJECT) do
        run(pipeline(`bash create_job.sh $JOB gpu 3 V100 32G tools/pin_upgrade.jl`; stdout = devnull))
        @info strip(read(addenv(`sbatch slurm_$JOB.sh`, "PIN_MODE" => mode), String)) *
              " ($mode, 1 V100, 3 h: Oceananigans recompiles). Log: $(joinpath(PROJECT, "out", JOB)); follow it with  tail -f out/$JOB"
    end
    return true
end

haskey(ENV, "JULIA_CPU_TARGET") || (ENV["JULIA_CPU_TARGET"] = "generic")

"name => (version, git revision or nothing) for the three packages, as the Manifest has them"
function have()
    deps = Pkg.dependencies()
    Dict(name => (d = get(deps, UUIDS[name], nothing);
                  d === nothing ? (nothing, nothing) : (d.version, d.git_revision))
         for name in keys(WANT))
end

function report(label)
    for (name, (v, rev)) in sort(collect(have()))
        @info "$label $name $(something(v, "missing"))" * (rev === nothing ? "" : " at $(first(rev, 9))") *
              (v == WANT[name] ? "" : "   (want $(WANT[name]))")
    end
end

function load_test()
    code = """
        using CUDA, Oceananigans, ClimaSeaIce, NumericalEarth
        CUDA.functional() || error("CUDA is not functional")
        println("  loads: NumericalEarth ", pkgversion(NumericalEarth), ", Oceananigans ", pkgversion(Oceananigans),
                ", ClimaSeaIce ", pkgversion(ClimaSeaIce), ", CUDA ", pkgversion(CUDA), " on ", CUDA.name(CUDA.device()))
        """
    run(`$(Base.julia_cmd()) --project=$PROJECT -e $code`)
end

backups() = sort(filter(f -> startswith(f, "Manifest.toml.prepin-") && endswith(f, ".bak"), readdir(PROJECT));
                 by = f -> mtime(joinpath(PROJECT, f)))

if MODE == "check"
    report("the project has")
    exit(0)
end

if MODE == "rollback"
    submit_job("rollback") && exit(0)
    b = backups(); isempty(b) && error("no Manifest.toml.prepin-*.bak in $PROJECT")
    require_gpu("rollback")
    cp(joinpath(PROJECT, last(b)), MANIFEST; force = true)
    Pkg.instantiate(); Pkg.precompile(); load_test()
    report("rolled back:")
    exit(0)
end

submit_job("pin") && exit(0)
require_gpu("pinning")
report("before:")
ne_rev = something(last(have()["NumericalEarth"]), "unknown")
backup = joinpath(PROJECT, "Manifest.toml.prepin-ne-$(first(ne_rev, 9)).bak")
isfile(MANIFEST) && cp(MANIFEST, backup; force = true)
@info "backed up the Manifest as $(basename(backup)); `rollback` restores it"
t₀ = time()
try
    # one call, so the resolver moves all three (and Breeze, Oceanostics) together
    Pkg.add([PackageSpec(url = NE_URL, rev = NE_REV),
             PackageSpec(name = "Oceananigans", version = OC_VER),
             PackageSpec(name = "ClimaSeaIce", version = CSI_VER)])
    Pkg.precompile()
    load_test()
catch err
    @error "the pin failed; restoring the Manifest from $(basename(backup))" exception = err
    isfile(backup) && cp(backup, MANIFEST; force = true)
    Pkg.instantiate()
    rethrow()
end
report("after:")
all(have()[n][1] == v for (n, v) in WANT) || error("the resolver did not give the wanted versions (above); roll back")
Pkg.status(["NumericalEarth", "Oceananigans", "ClimaSeaIce", "Breeze", "Oceanostics", "CUDA"])
@info "pinned in $(round((time() - t₀) / 60, digits = 1)) min. Commit Manifest.toml and Project.toml in this checkout."
