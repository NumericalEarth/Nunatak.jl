"""
$(TYPEDEF)

The pair of depth-averaged velocity components `(u, v)` at `(Face, Center)` and
`(Center, Face)`, treated as one vector by the velocity solvers so that the C-grid
locations are kept.

$(TYPEDFIELDS)
"""
struct VelocityVector{U, V}
    "x-component at `(Face, Center, Nothing)`"
    u :: U
    "y-component at `(Center, Face, Nothing)`"
    v :: V
end

"""
$(TYPEDSIGNATURES)

Return a zero `VelocityVector` on `grid`.

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (4, 3), x = (0, 1), y = (0, 1), topology = (Periodic, Bounded, Flat));

julia> x = VelocityVector(grid);

julia> size(x.u), size(x.v)
((4, 3, 1), (4, 4, 1))
```
"""
VelocityVector(grid) = VelocityVector(Field{Face, Center, Nothing}(grid; boundary_conditions = velocity_boundary_conditions(grid, (Face(), Center(), nothing))),
                                      Field{Center, Face, Nothing}(grid; boundary_conditions = velocity_boundary_conditions(grid, (Center(), Face(), nothing))))

left_side(::TwoSided{L}) where L = L()
left_side(topology) = nothing
right_side(::TwoSided{<:Any, R}) where R = R()
right_side(topology) = nothing

open_side_condition(::DefaultBoundaryCondition, ::Open, ::Face, default) = NormalFlowBoundaryCondition(0)
open_side_condition(::DefaultBoundaryCondition, ::Open, ::Center, default) = ValueBoundaryCondition(0)
open_side_condition(::DefaultBoundaryCondition, side, ℓ, default) = default
open_side_condition(bc, side, ℓ, default) = bc

"""
$(TYPEDSIGNATURES)

Boundary conditions for a velocity component at `loc` on `grid`. The sides given in `bcs` are kept. On `Open` sides the
velocities are boundary values, which default to zero: a `NormalFlowBoundaryCondition` for the normal component and a
`ValueBoundaryCondition` for the tangential one. The other sides take the auxiliary-field defaults.

```jldoctest
julia> using Oceananigans, Nunatak

julia> using Oceananigans.Grids: Open, TwoSided

julia> grid = RectilinearGrid(size = (4, 3), x = (0, 1), y = (0, 1), topology = (TwoSided{Open, Open}, Bounded, Flat));

julia> bcs = Nunatak.velocity_boundary_conditions(grid, (Center(), Face(), nothing));

julia> bcs.west.condition, bcs.south
(0.0, nothing)
```
"""
function velocity_boundary_conditions(grid, loc, bcs = FieldBoundaryConditions())
    x, y = topology(grid, 1)(), topology(grid, 2)()
    west = open_side_condition(bcs.west, left_side(x), loc[1], default_auxiliary_bc(grid, Val(:west), loc))
    east = open_side_condition(bcs.east, right_side(x), loc[1], default_auxiliary_bc(grid, Val(:east), loc))
    south = open_side_condition(bcs.south, left_side(y), loc[2], default_auxiliary_bc(grid, Val(:south), loc))
    north = open_side_condition(bcs.north, right_side(y), loc[2], default_auxiliary_bc(grid, Val(:north), loc))
    return FieldBoundaryConditions(grid, loc; west, east, south, north)
end

Base.similar(x::VelocityVector) = VelocityVector(similar(x.u), similar(x.v))

Adapt.adapt_structure(to, x::VelocityVector) = VelocityVector(adapt(to, x.u), adapt(to, x.v))

fill_halo_regions!(x::VelocityVector, args...; kwargs...) =
    fill_halo_regions!((x.u, x.v), args...; kwargs...)

"""
$(TYPEDSIGNATURES)

`z ← a x + b y` over the `Nx × Ny` cells of each component. On `Bounded` grids the outer wall
faces are boundary values, not unknowns, and are left untouched.
"""
function linear_combination!(z::VelocityVector, a, x::VelocityVector, b, y::VelocityVector)
    linear_combination!(z.u, a, x.u, b, y.u)
    linear_combination!(z.v, a, x.v, b, y.v)
    return z
end

function linear_combination!(z, a, x, b, y)
    launch!(architecture(z.grid), z.grid, :xyz, _linear_combination!, z, a, x, b, y)
    return z
end

@kernel function _linear_combination!(z, a, x, b, y)
    i, j, k = @index(Global, NTuple)
    @inbounds z[i, j, k] = a * x[i, j, k] + b * y[i, j, k]
end

"""
$(TYPEDSIGNATURES)

Set `x` to `y` over the interior.
"""
Base.copyto!(x::VelocityVector, y::VelocityVector) = linear_combination!(x, one(eltype(y.u)), y, zero(eltype(y.u)), y)

function Base.fill!(x::VelocityVector, value)
    interior(x.u) .= value
    interior(x.v) .= value
    return x
end

"""
$(TYPEDSIGNATURES)

`x ← x + α y` over the interior.
"""
axpy!(α, y::VelocityVector, x::VelocityVector) = linear_combination!(x, one(α), x, α, y)

"""
$(TYPEDSIGNATURES)

`x ← y + β x` over the interior.
"""
xpby!(y::VelocityVector, β, x::VelocityVector) = linear_combination!(x, one(β), y, β, x)

"""
$(TYPEDSIGNATURES)

`r ← b − q` over the interior.
"""
subtract!(r::VelocityVector, b::VelocityVector, q::VelocityVector) = linear_combination!(r, one(eltype(b.u)), b, -one(eltype(b.u)), q)

"""
$(TYPEDSIGNATURES)

`z ← x / y` elementwise over the interior.
"""
function divide!(z::VelocityVector, x::VelocityVector, y::VelocityVector)
    divide!(z.u, x.u, y.u)
    divide!(z.v, x.v, y.v)
    return z
end

function divide!(z, x, y)
    launch!(architecture(z.grid), z.grid, :xyz, _divide!, z, x, y)
    return z
end

@kernel function _divide!(z, x, y)
    i, j, k = @index(Global, NTuple)
    @inbounds z[i, j, k] = x[i, j, k] / y[i, j, k]
end

"""
$(TYPEDSIGNATURES)

Dot product over the `Nx × Ny` cells of each component, via the elementwise product in the
workspace `w`. The halos and wall faces of `w` must be zero, as they are for `VelocityVector(grid)`.
"""
function vector_dot!(w::VelocityVector, x::VelocityVector, y::VelocityVector)
    return component_dot!(w.u, x.u, y.u) + component_dot!(w.v, x.v, y.v)
end

function component_dot!(w, x, y)
    launch!(architecture(w.grid), w.grid, :xyz, _product!, w, x, y)
    # halos and wall faces of w stay zero, so the parent sum is the interior sum of this rank
    return all_reduce(+, sum(parent(w)), architecture(w.grid))
end

@kernel function _product!(w, x, y)
    i, j, k = @index(Global, NTuple)
    @inbounds w[i, j, k] = x[i, j, k] * y[i, j, k]
end

"""
$(TYPEDSIGNATURES)

Zero `x` on the faces of `Open` sides, whose velocities are boundary values, not unknowns.
"""
function zero_open_boundary_faces!(x::VelocityVector)
    grid = x.u.grid
    launch!(architecture(grid), grid, :xyz, _zero_open_boundary_faces!, x.u, x.v, grid)
    return x
end

@kernel function _zero_open_boundary_faces!(u, v, grid)
    i, j, k = @index(Global, NTuple)
    @inbounds u[i, j, k] = ifelse(open_faceᶠᶜᶜ(i, j, k, grid), zero(grid), u[i, j, k])
    @inbounds v[i, j, k] = ifelse(open_faceᶜᶠᶜ(i, j, k, grid), zero(grid), v[i, j, k])
end

LinearAlgebra.dot(x::VelocityVector, y::VelocityVector) = vector_dot!(VelocityVector(x.u.grid), x, y)
LinearAlgebra.norm(x::VelocityVector) = sqrt(LinearAlgebra.dot(x, x))
