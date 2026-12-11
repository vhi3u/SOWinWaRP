# submit_diagnostics.jl -- at the end of a run script, queue tools/run_diagnostics.jl as a CPU job that starts after
# this GPU job ends (sbatch --dependency=afterok), through the user's own create_job.sh (it holds the account).
#
#     include(joinpath(@__DIR__, "..", "src", "submit_diagnostics.jl"))
#     RUN_DIAGNOSTICS && !SMOKE && submit_diagnostics(RUN_NAME, DIAG_CONTROL)     # after run!(simulation)
#
# A CPU job, not the end of the GPU job: the analysis would hold the V100 for an hour doing nothing on it. Only a run
# that returned from run! submits; if anything goes wrong here the run is not affected, and the message says what to
# type instead.

function submit_diagnostics(run_name, control; hours = 3, mem = "16G")
    root   = normpath(joinpath(@__DIR__, ".."))
    job    = "diag_$(run_name)"
    script = "tools/run_diagnostics.jl $(run_name) $(control)"
    byhand = "on the login node: julia --project=. $script"
    isfile(joinpath(root, "create_job.sh")) || (@warn "no create_job.sh in $root: diagnostics not submitted. Run them $byhand"; return nothing)
    try
        cd(root) do
            run(pipeline(`bash create_job.sh $job cpu $hours none $mem $script`; stdout = devnull))
            dep = get(ENV, "SLURM_JOB_ID", "")
            run(isempty(dep) ? `sbatch slurm_$job.sh` : `sbatch --dependency=afterok:$dep slurm_$job.sh`)
        end
        @info "diagnostics queued: job $job (CPU, $(hours) h, $mem) runs after this one; results in out/$(run_name)_diagnostics/, job log out/$job"
    catch e
        @warn "diagnostics not submitted ($(sprint(showerror, e))). Run them $byhand"
    end
    return nothing
end
