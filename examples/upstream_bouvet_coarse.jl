# Run NumericalEarth's Bouvet example at 1/2° without rendering the movie.
# julia --project=. examples/upstream_bouvet_coarse.jl

using NumericalEarth

upstream = pkgdir(NumericalEarth, "examples", "bouvet_nested_ocean_simulation.jl")
source = read(upstream, String)
simulation_source = first(split(source, "# ### A movie"; limit = 2))
coarse_source = replace(simulation_source, "Nx = 8 *" => "Nx = 2 *", "Ny = 8 *" => "Ny = 2 *")

@info "Running NumericalEarth's Bouvet example at 1/2°" source = upstream
include_string(Main, coarse_source, upstream)
