"""
$(TYPEDEF)

Fit `controls` of a model to observations by minimizing the sum of `misfits` and the controls' regularizations.
Each evaluation sets the controls, fills their halos and calls `forward(model)`, which brings the model fields
that the misfits compare to observations up to date. `history` records the misfit and the regularization of
every evaluation.
"""
struct InverseProblem{M, C, F, W, H}
    model :: M
    controls :: C
    misfits :: F
    forward :: W
    history :: H
end

"""
$(TYPEDSIGNATURES)

Build an [`InverseProblem`](@ref) on `model`. `controls` is a [`Control`](@ref) or a tuple of them, `misfits` a
[`FieldMisfit`](@ref) or a tuple of them. `forward` defaults to [`solve_stress_balance!`](@ref), the forward
function with a gradient. The controls start from the model's current parameters. With Enzyme loaded and
`FixedIterations` Picard iterations, [`cost_and_gradient!`](@ref) evaluates the cost and its gradient; with
Optim loaded, `Optim.optimize(problem, LBFGS())` minimizes it and leaves the model at the minimizer.

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (8, 8), halo = (4, 4), x = (0, 1e5), y = (0, 1e5), topology = (Bounded, Bounded, Flat));

julia> model = IceSheetModel(grid; rheology = GlenFlowLaw(grid; rate_factor = 1e-24),
                             friction = WeertmanFriction(grid; coefficient = 3e6));

julia> controls = Control(model -> model.friction.coefficient; transform = ExponentialTransform(3e6),
                          regularization = GradientPenalty(1e-3));

julia> misfits = VelocityMisfit(zeros(9, 8), zeros(8, 9); uncertainty = 1e-6);

julia> problem = InverseProblem(model; controls, misfits)
InverseProblem with 64 control values and 144 observations
```
"""
function InverseProblem(model; controls, misfits, forward = solve_stress_balance!)
    bound_controls = map(c -> bind_to_model(c, model), flatten(controls))
    bound_misfits = map(m -> bind_to_model(m, model), flatten(misfits))
    FT = eltype(model.grid)
    history = NamedTuple{(:misfit, :regularization), Tuple{FT, FT}}[]
    return InverseProblem(model, bound_controls, bound_misfits, forward, history)
end

flatten(x) = (x,)
flatten(t::Tuple) = Tuple(Iterators.flatten(map(flatten, t)))

Base.length(problem::InverseProblem) = sum(length, problem.controls)

function Base.show(io::IO, problem::InverseProblem)
    Nobservations = sum(number_of_observations, problem.misfits)
    return print(io, "InverseProblem with ", length(problem), " control values and ", Nobservations, " observations")
end

"""
$(TYPEDSIGNATURES)

The current controls of `problem` as one vector, the controls in order and each one's cells inside its mask.
"""
control_vector(problem::InverseProblem) = reduce(vcat, map(control_values, problem.controls))

"""
$(TYPEDSIGNATURES)

Set the controls of `problem` from the vector `θ`, laid out as in [`control_vector`](@ref), and the model's
parameters from them. The model state is not updated.
"""
function set!(problem::InverseProblem, θ)
    offset = 0
    for c in problem.controls
        set_control!(c, problem.model, view(θ, offset+1:offset+length(c)))
        offset += length(c)
    end
    return nothing
end

function run_forward!(problem::InverseProblem)
    model = problem.model
    for c in problem.controls
        fill_halo_regions!(c.parameter(model))
    end
    problem.forward(model)
    return sum(m -> misfit(m, model), problem.misfits)
end

# Runs the forward model, returns the misfit and stores ∂misfit/∂θ in each control's `gradient`; AD extensions add methods.
function misfit_and_parameter_gradients! end

"""
$(TYPEDSIGNATURES)

Set the controls of `problem` to `θ`, then return the cost, misfit plus regularization, and store its gradient
with respect to `θ` in `g`. Requires Enzyme.
"""
function cost_and_gradient!(g, problem::InverseProblem, θ)
    set!(problem, θ)
    J = misfit_and_parameter_gradients!(problem)

    R = zero(J)
    offset = 0
    for c in problem.controls
        R += regularize!(c, c.regularization)
        g[offset+1:offset+length(c)] .= gather_gradient(c)
        offset += length(c)
    end

    push!(problem.history, (; misfit = J, regularization = R))
    return J + R
end
