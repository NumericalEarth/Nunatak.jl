"""
$(TYPEDEF)

Nonlinear stress-balance solver: Picard iterations around a preconditioned conjugate gradient
solve of `ssa_operator!`.

- `linear_solver`: linear solver for the frozen-coefficient problem
- `picard`: `PicardIteration`
- `schedule`: schedule of the velocity solves in `update_state!`; the velocities stay fixed in between
- `iteration`: Picard iterations taken by the last solve
"""
mutable struct StressBalanceSolver{L, P, S}
    linear_solver :: L
    picard :: P
    schedule :: S
    iteration :: Int
end

"""
$(TYPEDSIGNATURES)

Build a `StressBalanceSolver` on `grid` with the Jacobi preconditioner `StressBalanceDiagonalPreconditioner`;
`preconditioner = StressBalanceMultigridPreconditioner(grid)`, or `TriangleMultigridPreconditioner(mesh)` on a
`TriangleMesh`, takes far fewer iterations on large grids.
The velocities are solved in `update_state!` at iterations where `schedule(model)` is true and held fixed
otherwise; `set!` always solves. An `IterationInterval` solves at every stage of its iterations, and
`FinalStage` only at the last.
`adjoint_iteration_control` stops the fixed-point adjoint of converged Picard iterations.

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (4, 4), x = (0, 1), y = (0, 1), topology = (Bounded, Bounded, Flat));

julia> solver = StressBalanceSolver(grid; picard_iteration_control = FixedIterations(5));

julia> solver.picard.iteration_control
FixedIterations(5)

julia> StressBalanceSolver(grid; schedule = IterationInterval(48)).schedule
IterationInterval(48, 0)
```
"""
function StressBalanceSolver(grid;
                             linear_iteration_control = Convergence(eltype(grid); reltol = 1e-8, maxiter = 10_000),
                             picard_iteration_control = Convergence(eltype(grid); reltol = 1e-6, maxiter = 100),
                             adjoint_iteration_control = picard_iteration_control,
                             preconditioner = StressBalanceDiagonalPreconditioner(),
                             schedule = IterationInterval(1))
    linear_solver = VelocityConjugateGradientSolver(stress_balance_operator(grid), grid; iteration_control = linear_iteration_control, preconditioner)
    picard = PicardIteration(grid; iteration_control = picard_iteration_control, adjoint_iteration_control)
    return StressBalanceSolver(linear_solver, picard, schedule, 0)
end

stress_balance_operator(grid) = ssa_operator!

"""
$(TYPEDEF)

Schedule of velocity solves that is true at the final stage of the time steps where `schedule` is true, and at
every stage of the first time step. The velocities solved from the thickness at the end of a step then drive every
stage of the next, so a `SplitRungeKutta3` step takes one solve instead of three; velocity and thickness are then
coupled to first order in time.

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (4, 4), x = (0, 1), y = (0, 1), topology = (Bounded, Bounded, Flat));

julia> StressBalanceSolver(grid; schedule = FinalStage()).schedule
FinalStage(IterationInterval(1))
```

- `schedule`: schedule of the time steps whose final stage solves
"""
struct FinalStage{S}
    schedule :: S
end

FinalStage() = FinalStage(IterationInterval(1))

(final::FinalStage)(model) = final.schedule(model) &
    ((model.clock.stage == model.timestepper.Nstages) | (model.clock.iteration == 0))

Base.summary(final::FinalStage) = string("FinalStage(", summary(final.schedule), ")")
Base.show(io::IO, final::FinalStage) = print(io, summary(final))

Base.summary(solver::StressBalanceSolver) =
    string("StressBalanceSolver(picard = ", solver.picard.iteration_control,
           ", linear = ", solver.linear_solver.iteration_control,
           ", schedule = ", summary(solver.schedule), ")")
