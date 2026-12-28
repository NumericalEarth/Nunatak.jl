"""
$(TYPEDSIGNATURES)

Take `Nt` time steps of size `Δt`.
"""
function time_steps!(model, Δt, Nt)
    for _ in 1:Nt
        time_step!(model, Δt)
    end
    return nothing
end

"""
    checkpointed_gradient!(dmodel, cost, model, Δt, Nt; checkpoint_interval = ceil(Int, sqrt(Nt)))

Gradient of `cost(model)` after `Nt` time steps of size `Δt` with respect to the initial state and the
parameter fields, accumulated into the shadow `dmodel` (from `Enzyme.make_zero(model)`), and the value
of the cost. The forward run stores `prognostic_state` every `checkpoint_interval` steps; the reverse
pass restores each checkpoint with `restore_prognostic_state!` and differentiates its segment, so only
one segment is taped at a time. `model` is left at the final state. Requires Enzyme. `test/test_enzyme.jl`
checks the gradient against finite differences.
"""
function checkpointed_gradient! end

"""
    stress_balance_gradient!(dmodel, cost, model, workspace = stress_balance_gradient_workspace(model))

Solve the SSA stress balance of `model`, then return `cost(model)` and accumulate its gradient with respect
to the thickness and the parameter fields into the shadow `dmodel` (from `Enzyme.make_zero(model)`).
`cost` reads the solved velocities and does not solve the stress balance itself. The Picard iterations run
without AD and each is reversed by an adjoint linear solve, so AD only sees loop-free code. The gradient
therefore stays exact inside Reactant's `@compile`, which does not apply Nunatak's Enzyme rules. Needs
`FixedIterations` Picard iterations and Enzyme; pass a `workspace` built outside `@compile`.
"""
function stress_balance_gradient! end

"""
$(TYPEDSIGNATURES)

Storage for [`stress_balance_gradient!`](@ref): every Picard iterate of `model`'s velocity solve, the
adjoint velocity, its update over one Picard step and the adjoint solution.

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (8, 8), halo = (4, 4), x = (0, 1e5), y = (0, 1e5), topology = (Bounded, Bounded, Flat));

julia> velocity_solver = StressBalanceSolver(grid; picard_iteration_control = FixedIterations(3));

julia> model = IceSheetModel(grid; velocity_solver, rheology = GlenFlowLaw(grid; rate_factor = 1e-24));

julia> length(stress_balance_gradient_workspace(model).iterates)
4
```
"""
function stress_balance_gradient_workspace(model)
    grid = model.grid
    Npicard = model.velocity_solver.picard.iteration_control.iterations
    iterates = Tuple(velocity_iterate(model.velocities) for _ in 1:Npicard+1)
    return (; iterates, x̄ = VelocityVector(grid), x̄ₖ = velocity_iterate(model.velocities), λ = VelocityVector(grid))
end

# `VelocityVector(grid)` has zero velocity on `Open` sides; iterates need the boundary data of the model.
velocity_iterate(velocities) = VelocityVector(velocity_iterate(velocities.u, (Face(), Center(), nothing)),
                                              velocity_iterate(velocities.v, (Center(), Face(), nothing)))
velocity_iterate(f, loc) = Field(loc, f.grid; boundary_conditions = f.boundary_conditions)
