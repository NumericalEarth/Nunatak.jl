module NunatakOptimExt

using Nunatak.Inversions: InverseProblem, cost_and_gradient!, control_vector, run_forward!
using Oceananigans: set!
using Optim: Optim, LBFGS
using Optim.NLSolversBase: only_fg!

function Optim.optimize(problem::InverseProblem, method = LBFGS(), options = Optim.Options())
    θ₀ = control_vector(problem)
    scratch = similar(θ₀)
    objective(F, G, θ) = cost_and_gradient!(isnothing(G) ? scratch : G, problem, θ)
    result = Optim.optimize(only_fg!(objective), θ₀, method, options)
    set!(problem, Optim.minimizer(result))
    run_forward!(problem)
    return result
end

end # module
