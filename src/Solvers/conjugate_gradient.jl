"""
$(TYPEDEF)

Diagonal (Jacobi) preconditioner: `z = r / diagonal`.

- `diagonal`: operator diagonal as a `VelocityVector`
"""
struct JacobiPreconditioner{D}
    diagonal :: D
end

"""
$(TYPEDSIGNATURES)

Apply the preconditioner `P` to the residual `r`, storing the result in `z`.

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (4, 4), x = (0, 1), y = (0, 1), topology = (Periodic, Periodic, Flat));

julia> r = fill!(VelocityVector(grid), 3);

julia> z = VelocityVector(grid);

julia> precondition!(z, JacobiPreconditioner(fill!(VelocityVector(grid), 2)), r);

julia> extrema(interior(z.u))
(1.5, 1.5)
```
"""
precondition!(z, ::Nothing, r, args...) = copyto!(z, r)

# Preconditioners that store state built from the operator coefficients refresh it once per solve.
update_preconditioner!(P, args...) = nothing

function precondition!(z::VelocityVector, P::JacobiPreconditioner, r::VelocityVector, args...)
    return divide!(z, r, P.diagonal)
end

"""
$(TYPEDEF)

Preconditioned conjugate gradient solver for a symmetric positive-definite operator acting on
a `VelocityVector`. The operator follows the Oceananigans convention
`linear_operation!(q, p, args...)`; `adjoint_operation!` defaults to `linear_operation!`
because the Picard (SSA/DIVA) operator is self-adjoint.

- `linear_operation!`: forward operator `linear_operation!(q, p, args...)`
- `adjoint_operation!`: adjoint operator `adjoint_operation!(q, p, args...)`
- `iteration_control`: `Convergence` or `FixedIterations`
- `preconditioner`: preconditioner, `nothing` or `JacobiPreconditioner`
- `residual`: residual
- `preconditioned_residual`: preconditioned residual
- `search_direction`: search direction
- `operator_product`: operator applied to the search direction
- `dot_workspace`: workspace for elementwise products in dot products
- `iteration`: iterations taken by the last solve
"""
mutable struct VelocityConjugateGradientSolver{L, AL, C, P, W}
    linear_operation! :: L
    adjoint_operation! :: AL
    iteration_control :: C
    preconditioner :: P
    residual :: W
    preconditioned_residual :: W
    search_direction :: W
    operator_product :: W
    dot_workspace :: W
    iteration :: Int
end

"""
$(TYPEDSIGNATURES)

Build a `VelocityConjugateGradientSolver` on `grid`.

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (4, 4), x = (0, 1), y = (0, 1), topology = (Periodic, Periodic, Flat));

julia> identity!(q, p) = copyto!(q, p);

julia> solver = VelocityConjugateGradientSolver(identity!, grid; iteration_control = FixedIterations(2));

julia> solver.iteration_control
FixedIterations(2)
```
"""
function VelocityConjugateGradientSolver(linear_operation!, grid;
                                         adjoint_operation! = linear_operation!,
                                         iteration_control = Convergence(eltype(grid)),
                                         preconditioner = nothing)
    template = VelocityVector(grid)
    return VelocityConjugateGradientSolver(linear_operation!, adjoint_operation!,
                                           iteration_control, preconditioner,
                                           template, VelocityVector(grid), VelocityVector(grid), VelocityVector(grid), VelocityVector(grid),
                                           0)
end

"""
$(TYPEDSIGNATURES)

Solve `A x = b` in place, starting from the initial guess in `x`.

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (4, 4), x = (0, 1), y = (0, 1), topology = (Periodic, Periodic, Flat));

julia> double!(q, p) = (interior(q.u) .= 2 .* interior(p.u); interior(q.v) .= 2 .* interior(p.v); nothing);

julia> solver = VelocityConjugateGradientSolver(double!, grid);

julia> b = fill!(VelocityVector(grid), 1);

julia> x = VelocityVector(grid);

julia> solve!(x, solver, b);

julia> extrema(interior(x.u))
(0.5, 0.5)
```
"""
solve!(x, solver::VelocityConjugateGradientSolver, b, args...) =
    conjugate_gradient!(x, solver.linear_operation!, solver, b, args...)

"""
$(TYPEDSIGNATURES)

Solve `Aᵀ λ = b` in place, starting from the initial guess in `λ`.

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (4, 4), x = (0, 1), y = (0, 1), topology = (Periodic, Periodic, Flat));

julia> double!(q, p) = (interior(q.u) .= 2 .* interior(p.u); interior(q.v) .= 2 .* interior(p.v); nothing);

julia> solver = VelocityConjugateGradientSolver(double!, grid);

julia> b = fill!(VelocityVector(grid), 1);

julia> λ = VelocityVector(grid);

julia> adjoint_solve!(λ, solver, b);

julia> extrema(interior(λ.v))
(0.5, 0.5)
```
"""
adjoint_solve!(λ, solver::VelocityConjugateGradientSolver, b, args...) =
    conjugate_gradient!(λ, solver.adjoint_operation!, solver, b, args...)

"""
$(TYPEDSIGNATURES)

Zero `x` on the rows where `operation!` is the identity, such as the wall and ice-free velocity points of
`ssa_operator!`. These points are not unknowns of the solve, so a right-hand side there does not change the
solution elsewhere, but it would enter the initial residual that sets the relative tolerance of the conjugate gradient.
Without a method for `operation!`, `x` is left unchanged.

```jldoctest
julia> using Oceananigans, Nunatak

julia> using Oceananigans.BoundaryConditions: fill_halo_regions!

julia> using Nunatak: ssa_operator!, zero_identity_rows!

julia> grid = RectilinearGrid(size = (4, 4), x = (0, 1), y = (0, 1), topology = (Periodic, Periodic, Flat));

julia> η̄H = Field{Center, Center, Nothing}(grid);

julia> set!(η̄H, (x, y) -> abs(x - 1/2) < 1/4 ? 0 : 1); fill_halo_regions!(η̄H);

julia> x = fill!(VelocityVector(grid), 1);

julia> zero_identity_rows!(x, ssa_operator!, η̄H);

julia> interior(x.u)[:, 1, 1] # the face between the two ice-free cells is not an unknown
4-element Vector{Float64}:
 1.0
 1.0
 0.0
 1.0
```
"""
zero_identity_rows!(x, operation!, args...) = x

function conjugate_gradient!(x, operation!, solver, b, args...)
    r = solver.residual
    z = solver.preconditioned_residual
    p = solver.search_direction
    q = solver.operator_product
    w = solver.dot_workspace

    fill_halo_regions!(x)
    operation!(q, x, args...)
    subtract!(r, b, q)
    update_preconditioner!(solver.preconditioner, args...)
    precondition!(z, solver.preconditioner, r, args...)
    copyto!(p, z)
    ρ = vector_dot!(w, r, z)

    solver.iteration = iterate_conjugate_gradient!(x, operation!, solver, solver.iteration_control, ρ, args...)

    return x
end

function iterate_conjugate_gradient!(x, operation!, solver, control::FixedIterations, ρ, args...)
    @trace mincut=true track_numbers=false for _ in 1:control.iterations
        ρ = conjugate_gradient_step!(x, operation!, solver, ρ, args...)
    end
    return control.iterations
end

function iterate_conjugate_gradient!(x, operation!, solver, control::Convergence, ρ, args...)
    w = solver.dot_workspace
    r = solver.residual
    r₀ = sqrt(vector_dot!(w, r, r))
    tolerance = max(control.reltol * r₀, control.abstol)
    iteration = 0
    residual_norm = r₀

    while residual_norm > tolerance && iteration < control.maxiter
        ρ = conjugate_gradient_step!(x, operation!, solver, ρ, args...)
        residual_norm = sqrt(vector_dot!(w, r, r))
        iteration += 1
    end

    return iteration
end

function conjugate_gradient_step!(x, operation!, solver, ρ, args...)
    r = solver.residual
    z = solver.preconditioned_residual
    p = solver.search_direction
    q = solver.operator_product
    w = solver.dot_workspace

    fill_halo_regions!(p)
    operation!(q, p, args...)
    pq = vector_dot!(w, p, q)
    α = ifelse(iszero(pq), zero(ρ), ρ / pq)

    axpy!(α, p, x)
    axpy!(-α, q, r)

    precondition!(z, solver.preconditioner, r, args...)
    ρ⁺ = vector_dot!(w, r, z)
    β = ifelse(iszero(ρ), zero(ρ), ρ⁺ / ρ)
    xpby!(z, β, p)

    return ρ⁺
end

Base.summary(solver::VelocityConjugateGradientSolver) =
    string("VelocityConjugateGradientSolver(", solver.iteration_control, ")")
