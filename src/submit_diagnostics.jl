# submit_diagnostics.jl -- at the end of a run script, queue two CPU jobs that start after this GPU job ends
# (sbatch --dependency=afterok), through the user's own create_job.sh (it holds the account):
#   diag_<run>     tools/run_diagnostics.jl <run> [<control>]  (3 h, 16G)   results in out/<run>_diagnostics/
#   animate_<run>  tools/run_animations.jl <run>               (2 h, 64G)   movies in animations/
#
#     include(joinpath(@__DIR__, "..", "src", "submit_diagnostics.jl"))
#     RUN_DIAGNOSTICS && !SMOKE && submit_diagnostics(RUN_NAME, DIAG_CONTROL)     # after run!(simulation)
#
# CPU jobs, not the end of the GPU job: the analysis would hold the V100 doing nothing on it. Only a run that returned
# from run! submits; if anything goes wrong here the run is not affected, and the message says what to type instead.

function submit_cpu_job(job, script, hours, mem, what)
    root   = normpath(joinpath(@__DIR__, ".."))
    byhand = "on the login node: julia --project=. $script"
    isfile(joinpath(root, "create_job.sh")) || (@warn "no create_job.sh in $root: $what not submitted. Run it $byhand"; return nothing)
    try
        cd(root) do
            run(pipeline(`bash create_job.sh $job cpu $hours none $mem $script`; stdout = devnull))
            dep = get(ENV, "SLURM_JOB_ID", "")
            run(isempty(dep) ? `sbatch slurm_$job.sh` : `sbatch --dependency=afterok:$dep slurm_$job.sh`)
            rm("slurm_$job.sh"; force = true)   # sbatch keeps its own copy; the root does not need this one
        end
        @info "$what queued: job $job (CPU, $(hours) h, $mem) runs after this one; job log out/$job"
    catch e
        @warn "$what not submitted ($(sprint(showerror, e))). Run it $byhand"
    end
    return nothing
end

function submit_diagnostics(run_name, control = ""; animate = true)      # no control: against B-SOSE and obs only
    submit_cpu_job("diag_$(run_name)", strip("tools/run_diagnostics.jl $(run_name) $(control)"), 3, "16G",
                   "diagnostics (out/$(run_name)_diagnostics/)")
    animate && submit_cpu_job("animate_$(run_name)", "tools/run_animations.jl $(run_name)", 2, "64G",
                              "animations (animations/$(run_name)_*.mp4)")
    return nothing
end
