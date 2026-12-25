"""
$(TYPEDEF)

Fixed-point (Picard) iteration on the nonlinear stress balance: freeze the effective
viscosity and friction at the current velocity, solve the linear SPD problem, repeat.

With `Convergence`, reverse-mode AD differentiates the converged solution rather than the iterates:
the adjoint is the fixed point of the adjoint of one Picard step (Christianson 1994), iterated to
`adjoint_iteration_control`, so the tape holds the converged state only. With `FixedIterations` and
`adjoint_iteration_control = DampedRichardson()`, differentiable correction steps follow the Picard
iterations for reverse modes that do not apply Nunatak's Enzyme rules (Reactant).

- `iteration_control`: `Convergence` or `FixedIterations`
- `adjoint_iteration_control`: `Convergence` of the fixed-point adjoint iteration, or `DampedRichardson` correction
  steps
- `previous_velocity`: velocity from the previous Picard iterate
"""
struct PicardIteration{C, A, W}
    iteration_control :: C
    adjoint_iteration_control :: A
    previous_velocity :: W
end

"""
$(TYPEDSIGNATURES)

Build a `PicardIteration` on `grid`.

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (4, 4), x = (0, 1), y = (0, 1), topology = (Bounded, Bounded, Flat));

julia> PicardIteration(grid; iteration_control = Convergence(; reltol = 1e-8)).adjoint_iteration_control
Convergence{Float64}(1.0e-8, 0.0, 1000)
```
"""
PicardIteration(grid; iteration_control = FixedIterations(10), adjoint_iteration_control = iteration_control) =
    PicardIteration(iteration_control, adjoint_iteration_control, VelocityVector(grid))

"""
$(TYPEDSIGNATURES)

Run Picard iterations: `update_coefficients!(x, args...)` freezes the coefficients at `x`,
then `solve!(x, linear_solver, b, args...)` solves the linearized problem. Returns the number
of Picard iterations taken.

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (4, 4), x = (0, 1), y = (0, 1), topology = (Periodic, Periodic, Flat));

julia> double!(q, p) = (interior(q.u) .= 2 .* interior(p.u); interior(q.v) .= 2 .* interior(p.v); nothing);

julia> solver = VelocityConjugateGradientSolver(double!, grid);

julia> picard = PicardIteration(grid; iteration_control = FixedIterations(3));

julia> x = VelocityVector(grid);

julia> picard_solve!(x, picard, solver, x -> nothing, fill!(VelocityVector(grid), 1))
3
```
"""
function picard_solve!(x, picard::PicardIteration{<:FixedIterations}, linear_solver, update_coefficients!, b, args...)
    @trace mincut=true track_numbers=false for _ in 1:picard.iteration_control.iterations
        update_coefficients!(x, args...)
        solve!(x, linear_solver, b, args...)
    end
    return picard.iteration_control.iterations
end

function picard_solve!(x, picard::PicardIteration{<:FixedIterations, <:DampedRichardson}, linear_solver, update_coefficients!, b, args...)
    fixed_picard = PicardIteration(picard.iteration_control, picard.iteration_control, picard.previous_velocity)
    picard_solve!(x, fixed_picard, linear_solver, update_coefficients!, b, args...)
    ignore_derivatives!(x)
    correction = picard.adjoint_iteration_control
    operation! = linear_solver.linear_operation!
    P = linear_solver.preconditioner
    r = linear_solver.residual
    z = linear_solver.search_direction
    q = linear_solver.operator_product

    @trace mincut=true track_numbers=false for _ in 1:correction.iterations
        update_coefficients!(x, args...)
        update_preconditioner!(P, args...)
        operation!(q, x, args...)
        subtract!(r, b, q)
        richardson_solve!(z, linear_solver, r, correction.inner_iterations, args...)
        axpy!(correction.damping, z, x)
    end

    return picard.iteration_control.iterations
end

function ignore_derivatives!(x)
    parent(x.u) .= EnzymeCore.ignore_derivatives(parent(x.u))
    parent(x.v) .= EnzymeCore.ignore_derivatives(parent(x.v))
    return nothing
end

# z ≈ A⁻¹ r from `iterations` steps z ← z + P (r − A z) starting at zero; linear in r, so differentiable.
function richardson_solve!(z, linear_solver, r, iterations, args...)
    operation! = linear_solver.linear_operation!
    P = linear_solver.preconditioner
    e = linear_solver.preconditioned_residual
    q = linear_solver.operator_product
    fill!(z, 0)
    @trace mincut=true track_numbers=false for _ in 1:iterations
        fill_halo_regions!(z)
        operation!(q, z, args...)
        subtract!(e, r, q)
        precondition!(q, P, e, args...)
        axpy!(one(eltype(z.u)), q, z)
    end
    return nothing
end

function picard_solve!(x, picard::PicardIteration{<:Convergence}, linear_solver, update_coefficients!, b, args...)
    control = picard.iteration_control
    x⁻ = picard.previous_velocity
    w = linear_solver.dot_workspace
    iteration = 0
    Δ = typemax(control.reltol)
    X = zero(control.reltol)

    while Δ > max(control.reltol * X, control.abstol) && iteration < control.maxiter
        copyto!(x⁻, x)
        update_coefficients!(x, args...)
        solve!(x, linear_solver, b, args...)
        axpy!(-1, x, x⁻)
        Δ = sqrt(vector_dot!(w, x⁻, x⁻))
        X = sqrt(vector_dot!(w, x, x))
        iteration += 1
    end

    return iteration
end
