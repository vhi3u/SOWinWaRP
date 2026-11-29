# pin_oceananigans_main.jl -- move this project to a commit of Oceananigans' main branch (and the ClimaSeaIce release that
# allows Oceananigans 0.118), pinned to that exact commit, with a way back. For the open-boundary fixes merged after the
# 0.118.2 release: #6507 (radiating velocity boundaries stepped AFTER the barotropic correction: spurious flow along open
# sides where a slope balances geostrophic flow, i.e. the ACC crossing the west face) and #6524 (NetInflow, opt-in).
#
#     julia --project=. tools/pin_oceananigans_main.jl            # pin main's head (or OC_REV)
#     julia --project=. tools/pin_oceananigans_main.jl check      # say what main's head is and what the project has
#     julia --project=. tools/pin_oceananigans_main.jl rollback   # back to the Manifest before the last pin
#
# Run it in its own worktree (e.g. SOWinWaRP-oc-main), never in a checkout whose runs must stay on 0.117.2.
# FROM A LOGIN NODE, pin and rollback SUBMIT THEMSELVES as a 1-GPU job (./create_job.sh writes slurm_pin_oceananigans_main.sh,
# your account stays in that gitignored script); the job's log is out/pin_oceananigans_main. It never precompiles without a
# GPU: precompiling on a CPU node breaks CUDA for every later GPU job in this checkout ([[cpu-precompile-breaks-cuda]]).
#
#     OC_REV       the Oceananigans commit to pin   (default: main's head now)
#     CSI_VERSION  the ClimaSeaIce release          (default 0.7.4: the first with compat Oceananigans "0.118")
#     OC_GPU, OC_WALLTIME                          (default V100, 3 h: Oceananigans itself recompiles)

using Pkg, UUIDs

const OC_UUID  = UUID("9e8cae18-63c1-5223-a75c-80ca9d6e9a09")
const OC_URL   = "https://github.com/CliMA/Oceananigans.jl"
const CSI_VER  = VersionNumber(get(ENV, "CSI_VERSION", "0.7.4"))
const PROJECT  = dirname(Base.active_project())
const MANIFEST = joinpath(PROJECT, "Manifest.toml")
const MODE     = isempty(ARGS) ? get(ENV, "OC_MODE", "pin") : ARGS[1]
MODE in ("pin", "check", "rollback") || error("usage: julia --project=. tools/pin_oceananigans_main.jl [check|rollback]")

has_gpu() = try success(pipeline(`nvidia-smi -L`; stdout = devnull, stderr = devnull)) catch; false end
require_gpu(what) = has_gpu() ||
    error("no GPU on this node: $what precompiles. Run it from a login node (it submits a GPU job) or on a GPU node.")

function submit_job(mode)
    has_gpu() && return false
    haskey(ENV, "SLURM_JOB_ID") && error("inside job $(ENV["SLURM_JOB_ID"]) but this node has no GPU: resubmit with a GPU")
    isfile(joinpath(PROJECT, "create_job.sh")) || error("create_job.sh not found in $PROJECT (copy it in: it holds your account)")
    name = "pin_oceananigans_main"
    gpu, hours = get(ENV, "OC_GPU", "V100"), get(ENV, "OC_WALLTIME", "3")
    cd(PROJECT) do
        run(pipeline(`bash create_job.sh $name gpu $hours $gpu 32G tools/pin_oceananigans_main.jl`; stdout = devnull))
        env = ["OC_MODE" => mode]
        haskey(ENV, "OC_REV") && push!(env, "OC_REV" => ENV["OC_REV"])
        @info strip(read(addenv(`sbatch slurm_$name.sh`, env...), String)) *
              " ($mode, 1 $gpu, $hours h). Log: $(joinpath(PROJECT, "out", name)); follow it with  tail -f out/$name"
    end
    return true
end

haskey(ENV, "JULIA_CPU_TARGET") || (ENV["JULIA_CPU_TARGET"] = "generic")

function current()
    info = get(Pkg.dependencies(), OC_UUID, nothing)
    info === nothing && return (label = "not installed", tag = "none")
    rev = info.git_revision
    label = "v$(info.version)" * (info.git_source === nothing ? " (registered release)" : " from $(info.git_source) at $(something(rev, "?"))")
    tag = rev !== nothing && occursin(r"^[0-9a-f]{7,40}$", rev) ? "oc-" * first(rev, 9) : "oc-v$(info.version)"
    return (; label, tag)
end

main_head() = String(first(split(read(`git ls-remote $OC_URL refs/heads/main`, String))))

function load_test()
    code = """
        using CUDA, Oceananigans, ClimaSeaIce, NumericalEarth
        CUDA.functional() || error("CUDA is not functional")
        println("  loads: Oceananigans ", pkgversion(Oceananigans), ", ClimaSeaIce ", pkgversion(ClimaSeaIce),
                ", NumericalEarth ", pkgversion(NumericalEarth), ", CUDA ", pkgversion(CUDA), " on ", CUDA.name(CUDA.device()))
        """
    run(`$(Base.julia_cmd()) --project=$PROJECT -e $code`)
end

backups() = sort(filter(f -> startswith(f, "Manifest.toml.oc-") && endswith(f, ".bak"), readdir(PROJECT));
                 by = f -> mtime(joinpath(PROJECT, f)))

if MODE == "rollback"
    submit_job("rollback") && exit(0)
    b = backups(); isempty(b) && error("no Manifest.toml.oc-*.bak in $PROJECT")
    require_gpu("rollback")
    cp(joinpath(PROJECT, last(b)), MANIFEST; force = true)
    Pkg.instantiate(); Pkg.precompile(); load_test()
    @info "rolled back to $(last(b)): Oceananigans $(current().label)"
    exit(0)
end

now_ = current()
rev = get(ENV, "OC_REV", main_head())
@info "Oceananigans: the project has $(now_.label); pinning $(first(rev, 9)) (main's head unless OC_REV), ClimaSeaIce $CSI_VER"
MODE == "check" && exit(0)

submit_job("pin") && exit(0)
require_gpu("pinning")
backup = joinpath(PROJECT, "Manifest.toml.$(now_.tag).bak")
isfile(MANIFEST) && cp(MANIFEST, backup; force = true)
@info "backed up the Manifest as $(basename(backup)); `rollback` restores it"
t₀ = time()
try
    # one call, so the resolver moves Oceananigans and ClimaSeaIce together (0.7.2 caps Oceananigans below 0.118)
    Pkg.add([PackageSpec(url = OC_URL, rev = rev), PackageSpec(name = "ClimaSeaIce", version = CSI_VER)])
    Pkg.precompile()
    load_test()
catch err
    @error "the pin failed; restoring the Manifest from $(basename(backup))" exception = err
    isfile(backup) && cp(backup, MANIFEST; force = true)
    Pkg.instantiate()
    rethrow()
end
Pkg.status(["NumericalEarth", "Oceananigans", "ClimaSeaIce", "CUDA"])
@info "pinned Oceananigans $(first(rev, 9)) with ClimaSeaIce $CSI_VER in $(round((time() - t₀) / 60, digits = 1)) min. " *
      "Commit Manifest.toml and Project.toml in this worktree once a run works."
