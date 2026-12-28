module NunatakEnzymeExt

using Nunatak
using Nunatak: VelocityVector, VelocityConjugateGradientSolver, PicardIteration, Convergence, FixedIterations
using Nunatak: axpy!, subtract!, vector_dot!, time_steps!, zero_open_boundary_faces!, zero_identity_rows!
using Nunatak: overwritten_coefficients
using Nunatak: ssa_problem!, update_stress_balance_coefficients!, update_geometry_state!, extend_depth_average!,
               fill_velocity_halos!, stress_balance_gradient_workspace
using Nunatak.Oceananigans.Architectures: ReactantState, architecture
using Nunatak: GlenFlowLaw, ArrheniusRateFactor, MeshField
using Nunatak.Oceananigans: prognostic_state, restore_prognostic_state!, time_step!
using Nunatak.Oceananigans: Field
using Nunatak.Oceananigans.Fields: instantiated_location, new_data
using Nunatak.Oceananigans.BoundaryConditions: fill_halo_regions!
using Nunatak.Oceananigans.BoundaryConditions: BoundaryCondition, FBC, PBC, NormalFlow, Value, PeriodicFillHalo, DistributedFillHalo,
                                               fills_halo, get_boundary_kernels, permute_boundary_conditions,
                                               West, East, South, North, Bottom, Top, WestAndEast, SouthAndNorth, BottomAndTop
using Nunatak.Oceananigans.DistributedComputations: MPI, OneDBuffer, TwoDBuffer, mpi_communicator,
                                                    distributed_fill_halo_event!, fill_corners!, wait_for_messages!
using Nunatak.Oceananigans.Fields: fill_halo_group!, instantiated_location
using Nunatak.Oceananigans.Grids: AbstractGrid, halo_size, offset_data
using Nunatak.Oceananigans.Architectures: CPU, GPU
using Nunatak.Oceananigans.Utils: sync_device!
using KernelAbstractions: Kernel, @kernel, @index
using Enzyme
using Enzyme.EnzymeRules
using Enzyme.EnzymeCore: Annotation

import Nunatak: solve!, picard_solve!, checkpointed_gradient!, stress_balance_gradient!
using Nunatak.Inversions: InverseProblem, misfit, chain_rule!

import Nunatak.Inversions: misfit_and_parameter_gradients!

# Implicit adjoint of x = A(p)⁻¹ b: λ = A⁻ᵀ x̄, b̄ += λ, p̄ -= (∂(A x)/∂p)ᵀ λ.

const Shadowed = Union{Duplicated, MixedDuplicated}

shadow(a::Duplicated) = a.dval
shadow(a::MixedDuplicated) = a.dval[]

duplicated(value, ::Const) = Const(value)
duplicated(value, a::Shadowed) = Duplicated(value, shadow(a))

# Inside a differentiated model the solver is shadowed too; its workspace carries no gradient.
const Solver = Union{Const{<:VelocityConjugateGradientSolver}, Duplicated{<:VelocityConjugateGradientSolver},
                     MixedDuplicated{<:VelocityConjugateGradientSolver}}

# `similar` gives a field default boundary conditions; copies keep those of the original, open-side data included.
function blank(f::Field, copy_conditions = identity)
    loc = instantiated_location(f)
    data = new_data(eltype(f.grid), f.grid, loc, f.indices)
    return Field(loc, f.grid, data, copy_conditions(f.boundary_conditions), f.indices, f.operand, deepcopy(f.status))
end

blank(f::MeshField, copy_conditions = identity) = similar(f)
blank(x::VelocityVector) = VelocityVector(blank(x.u), blank(x.v))

# Enzyme can hand over a shadow whose data arrays have lost their offsets, so shadows are copied through `parent`
# into a `template` that has them.
function copy_vector(x, template = x)
    y = blank(template)
    parent(y.u) .= parent(x.u)
    parent(y.v) .= parent(x.v)
    return y
end

function zeroed(x::VelocityVector)
    y = blank(x)
    fill!(y, 0)
    return y
end

# The solver's own vectors carry homogeneous boundary conditions; the solution's carry the open-side boundary data.
adjoint_vector(solver) = zeroed(solver.dot_workspace)

function zero_shadow!(x̄::VelocityVector)
    parent(x̄.u) .= 0
    parent(x̄.v) .= 0
    return nothing
end

# The cells the solver updates; outer wall faces of `Bounded` grids are boundary values.
solved_cells(f) = view(parent(f), f.grid.Hx .+ (1:f.grid.Nx), f.grid.Hy .+ (1:f.grid.Ny), :)
solved_cells(f::MeshField) = parent(f)

# Later Picard iterations and time steps overwrite the coefficients and the Arrhenius rate factor,
# so the reverse pass needs their values at solve time.
function snapshot(a::Union{Field, MeshField})
    c = blank(a, deepcopy)
    parent(c) .= parent(a)
    return c
end

snapshot(a) = a
snapshot(x::VelocityVector) = VelocityVector(snapshot(x.u), snapshot(x.v))
snapshot(r::GlenFlowLaw) = GlenFlowLaw(snapshot(r.rate_factor), r.exponent, r.strain_rate_regularization)
snapshot(r::ArrheniusRateFactor) = ArrheniusRateFactor(r.parameters, snapshot(r.field))

function EnzymeRules.augmented_primal(config, func::Const{typeof(solve!)}, ::Type{RT},
                                      x::Shadowed,
                                      solver::Solver,
                                      b, args...) where RT

    solve!(x.val, solver.val, b.val, map(a -> a.val, args)...)
    # The solver updates interiors only; ∂(A x)/∂p needs the halos of the solution.
    fill_halo_regions!(x.val)
    tape = (snapshot(x.val), map(a -> snapshot(a.val), args))
    primal = EnzymeRules.needs_primal(config) ? x.val : nothing
    x̄ = EnzymeRules.needs_shadow(config) ? shadow(x) : nothing

    return EnzymeRules.AugmentedReturn(primal, x̄, tape)
end

function EnzymeRules.reverse(config, func::Const{typeof(solve!)}, ::Type{RT}, tape,
                             x::Shadowed,
                             solver::Solver,
                             b, args...) where RT

    solution, vals = tape
    x̄ = copy_vector(shadow(x), solution)
    # Velocities on open boundary faces are boundary data; their adjoint is not part of the solve.
    zero_open_boundary_faces!(x̄)
    # The solution on identity rows does not depend on the parameters, and their cotangent would set the solver tolerance.
    zero_identity_rows!(x̄, solver.val.adjoint_operation!, vals...)

    λ = adjoint_vector(solver.val)
    adjoint_solve!(λ, solver.val, x̄, vals...)

    accumulate_right_hand_side_adjoint!(b, λ)

    q = blank(x̄)
    q̄ = zeroed(x̄)
    axpy!(-1, λ, q̄)
    Enzyme.autodiff(set_runtime_activity(Reverse), Const(solver.val.linear_operation!), Const,
                    Duplicated(q, q̄), Const(solution), map(duplicated, vals, args)...)

    zero_shadow!(shadow(x))

    return (nothing, nothing, nothing, map(a -> nothing, args)...)
end

accumulate_right_hand_side_adjoint!(::Const, λ) = nothing
function accumulate_right_hand_side_adjoint!(b::Shadowed, λ)
    b̄ = shadow(b)
    solved_cells(b̄.u) .+= solved_cells(λ.u)
    solved_cells(b̄.v) .+= solved_cells(λ.v)
    return nothing
end

#####
##### Adjoint of the distributed halo exchange
#####

# A halo cell is a copy of a neighbor's interior cell, so the reverse pass sends the halo shadow back to that
# neighbor, which adds it to the interior shadow. Enzyme cannot differentiate the MPI calls itself.

EnzymeRules.inactive(::typeof(wait_for_messages!), args...) = nothing

exchanged_sides(side) = ()
exchanged_sides(::West) = (:west,)
exchanged_sides(::East) = (:east,)
exchanged_sides(::South) = (:south,)
exchanged_sides(::North) = (:north,)
exchanged_sides(::WestAndEast) = (:west, :east)
exchanged_sides(::SouthAndNorth) = (:south, :north)

const corners = (:southwest, :southeast, :northwest, :northeast)

const opposite = (west = :east, east = :west, south = :north, north = :south,
            southwest = :northeast, southeast = :northwest, northwest = :southeast, northeast = :southwest)

const direction = (west = (-1, 0), east = (1, 0), south = (0, -1), north = (0, 1),
             southwest = (-1, -1), southeast = (1, -1), northwest = (-1, 1), northeast = (1, 1))

adjoint_tag(side) = 32000 + findfirst(==(side), keys(direction))

# Halo and interior index ranges along one axis, the same ones the forward exchange copies between.
along(::OneDBuffer, H, N) = Colon()
along(buffer, H, N) = 1+H:N+H

halo_and_interior(d, buffer, H, N) = d < 0 ? (1:H, 1+H:2H) :
                                     d > 0 ? (1+N+H:N+2H, 1+N:N+H) :
                                     (along(buffer, H, N), along(buffer, H, N))

return_halo_shadows!(::Const, sides, neighbors, arch, grid, buffers) = nothing

function return_halo_shadows!(c, sides, neighbors, arch, grid, buffers)
    c̄ = parent(shadow(c))
    Hx, Hy, _ = halo_size(grid)
    Nx, Ny, _ = size(grid)
    exchanged = filter(((side, rank),) -> !isnothing(rank) && !isnothing(getproperty(buffers, side)), collect(zip(sides, neighbors)))

    communicator = mpi_communicator(arch.communicator)
    regions = map(exchanged) do (side, rank)
        buffer = getproperty(buffers, side)
        dx, dy = direction[side]
        haloˣ, interiorˣ = halo_and_interior(dx, buffer, Hx, Nx)
        haloʸ, interiorʸ = halo_and_interior(dy, buffer, Hy, Ny)
        halo = view(c̄, haloˣ, haloʸ, :)
        buffer.recv .= halo
        halo .= 0
        return (side, rank, buffer, view(c̄, interiorˣ, interiorʸ, :))
    end
    # GPU buffers go through CUDA-aware MPI, also under NCCLDistributed, once packing has finished.
    sync_device!(arch)
    requests = MPI.Request[]
    for (side, rank, buffer, _) in regions
        push!(requests, MPI.Irecv!(buffer.send, communicator; source = rank, tag = adjoint_tag(opposite[side])))
        push!(requests, MPI.Isend(buffer.recv, communicator; dest = rank, tag = adjoint_tag(side)))
    end
    MPI.Waitall(requests)

    for (_, _, buffer, interior) in regions
        interior .+= buffer.send
    end

    return nothing
end

function EnzymeRules.augmented_primal(config, func::Const{typeof(distributed_fill_halo_event!)}, ::Type{RT},
                                      c, kernel!::Annotation{<:DistributedFillHalo}, bcs, loc, arch, grid, buffers, args;
                                      kwargs...) where RT
    distributed_fill_halo_event!(c.val, kernel!.val, bcs.val, loc.val, arch.val, grid.val, buffers.val, args.val; kwargs...)
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end

function EnzymeRules.reverse(config, func::Const{typeof(distributed_fill_halo_event!)}, ::Type{RT}, tape,
                             c, kernel!::Annotation{<:DistributedFillHalo}, bcs, loc, arch, grid, buffers, args;
                             async = false, only_local_halos = false, kwargs...) where RT
    async && error("The adjoint of an asynchronous distributed halo fill is not implemented")
    sides = exchanged_sides(kernel!.val.side)
    neighbors = map(bc -> bc.condition.to, bcs.val)
    only_local_halos || return_halo_shadows!(c, sides, neighbors, arch.val, grid.val, buffers.val)
    return ntuple(_ -> nothing, 8)
end

function EnzymeRules.augmented_primal(config, func::Const{typeof(fill_corners!)}, ::Type{RT},
                                      c, connectivity, arch, grid, buffers; kwargs...) where RT
    fill_corners!(c.val, connectivity.val, arch.val, grid.val, buffers.val; kwargs...)
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end

function EnzymeRules.reverse(config, func::Const{typeof(fill_corners!)}, ::Type{RT}, tape,
                             c, connectivity, arch, grid, buffers;
                             async = false, only_local_halos = false, kwargs...) where RT
    async && error("The adjoint of an asynchronous distributed halo fill is not implemented")
    neighbors = map(side -> getproperty(connectivity.val, side), corners)
    only_local_halos || return_halo_shadows!(c, corners, neighbors, arch.val, grid.val, buffers.val)
    return ntuple(_ -> nothing, 5)
end

#####
##### Fixed-point adjoint of converged Picard iterations (Christianson 1994)
#####

# One Picard step maps the state z = (x, s) to (A(c)⁻¹ b, s′) with c, s′ = update(x, s), where s holds
# the coefficients the update overwrites (DIVA reads its previous βᵇ and F₂). At the fixed point the
# adjoint w = z̄ + (∂z′/∂z)ᵀ w is iterated with λ = A⁻ᵀ w_x, then p̄ = (∂z′/∂p)ᵀ w and b̄ = λ.

const ConvergedPicard = Enzyme.EnzymeCore.Annotation{<:PicardIteration{<:Convergence}}

shadowed_indices(i, ::Const) = ()
shadowed_indices(i, ::Shadowed) = (i,)

# Positions in `args` of the shadowed coefficients that `update!` overwrites.
function state_indices(update!, vals, args)
    written = overwritten_coefficients(update!, vals...)
    return foldl(written; init = ()) do indices, c
        i = findfirst(v -> v === c, vals)
        return (indices..., shadowed_indices(i, args[i])...)
    end
end

scratch_shadow(value, ::Const) = Const(value)
scratch_shadow(value, ::Shadowed) = Duplicated(value, Enzyme.make_zero(value))

reset_shadow!(::Const) = nothing
reset_shadow!(a::Duplicated) = Enzyme.remake_zero!(a.dval)

# The coefficient update of one Picard step, then A(c) x with x frozen at the fixed point.
function picard_coefficient_step!(q, x, xᵖ, operation!, update_coefficients!, args...)
    update_coefficients!(xᵖ, args...)
    operation!(q, x, args...)
    return nothing
end

function picard_step_adjoint!(ȳ, q̄, λ, solution, operation!, update!, shadows)
    q = blank(ȳ)
    xᵖ = copy_vector(solution)
    fill!(q̄, 0)
    axpy!(-1, λ, q̄)
    fill!(ȳ, 0)
    Enzyme.autodiff(set_runtime_activity(Reverse), Const(picard_coefficient_step!), Const,
                    Duplicated(q, q̄), Const(solution), Duplicated(xᵖ, ȳ), Const(operation!), Const(update!), shadows...)
    return nothing
end

function EnzymeRules.augmented_primal(config, func::Const{typeof(picard_solve!)}, ::Type{RT},
                                      x::Shadowed,
                                      picard::ConvergedPicard,
                                      linear_solver::Solver,
                                      update_coefficients!::Const,
                                      b, args...) where RT

    vals = map(a -> a.val, args)
    iterations = picard_solve!(x.val, picard.val, linear_solver.val, update_coefficients!.val, b.val, vals...)
    fill_halo_regions!(x.val)
    tape = (snapshot(x.val), map(snapshot, vals))
    primal = EnzymeRules.needs_primal(config) ? iterations : nothing

    return EnzymeRules.AugmentedReturn(primal, nothing, tape)
end

function EnzymeRules.reverse(config, func::Const{typeof(picard_solve!)}, ::Type{RT}, tape,
                             x::Shadowed,
                             picard::ConvergedPicard,
                             linear_solver::Solver,
                             update_coefficients!::Const,
                             b, args...) where RT

    solution, vals = tape
    solver = linear_solver.val
    operation! = solver.linear_operation!
    update! = update_coefficients!.val
    x̄ = copy_vector(shadow(x), solution)

    state = state_indices(update!, vals, args)
    s̄ = map(i -> copy(parent(shadow(args[i]))), state)
    sweep = map(zero, s̄)

    λ = adjoint_vector(solver)
    λ⁺ = adjoint_vector(solver)
    ȳ = blank(x̄)
    q̄ = blank(x̄)
    r = adjoint_vector(solver)
    scratch = map(scratch_shadow, vals, args)
    control = picard.val.adjoint_iteration_control
    w = solver.dot_workspace
    iteration = 0
    Δ = typemax(control.reltol)
    M = zero(control.reltol)

    while Δ > max(control.reltol * M, control.abstol) && iteration < control.maxiter
        foreach(reset_shadow!, scratch)
        for (n, i) in enumerate(state)
            parent(scratch[i].dval) .= s̄[n] .+ sweep[n]
        end
        picard_step_adjoint!(ȳ, q̄, λ, solution, operation!, update!, scratch)
        for (n, i) in enumerate(state)
            sweep[n] .= parent(scratch[i].dval)
        end
        copyto!(r, x̄)
        axpy!(1, ȳ, r)
        zero_open_boundary_faces!(r)
        zero_identity_rows!(r, solver.adjoint_operation!, vals...)
        copyto!(λ⁺, λ)
        adjoint_solve!(λ⁺, solver, r, vals...)
        subtract!(r, λ⁺, λ)
        copyto!(λ, λ⁺)
        Δ = sqrt(vector_dot!(w, r, r))
        M = sqrt(vector_dot!(w, λ, λ))
        iteration += 1
    end

    Δ > max(control.reltol * M, control.abstol) && @warn "Picard adjoint did not converge in $(control.maxiter) iterations: ‖Δλ‖ = $Δ, ‖λ‖ = $M"

    accumulate_right_hand_side_adjoint!(b, λ)

    for (n, i) in enumerate(state)
        parent(shadow(args[i])) .= s̄[n] .+ sweep[n]
    end
    picard_step_adjoint!(ȳ, q̄, λ, solution, operation!, update!, map(duplicated, vals, args))

    # A converged fixed point does not depend on the initial guess of x or of the lagged coefficients.
    for i in state
        parent(shadow(args[i])) .= 0
    end
    zero_shadow!(shadow(x))

    return (nothing, nothing, nothing, nothing, nothing, map(a -> nothing, args)...)
end

#####
##### Halo filling on serial grids
#####

# The forward fill copies interior values into halos, so its adjoint adds halo shadows back onto their sources and
# zeroes the halos. Each side is reversed with a kernel launched on the forward kernel's index range.

const SerialField = Field{<:Any, <:Any, <:Any, <:Any, <:AbstractGrid{<:Any, <:Any, <:Any, <:Any, <:Union{CPU, GPU}}}
# The boundary data of normal-flow and value conditions are constants; no adjoint is accumulated for them.
const NormalFlowBC = BoundaryCondition{<:NormalFlow{Nothing}}
const ValueBC = BoundaryCondition{<:Value}

has_halo_adjoint(bc) = false
has_halo_adjoint(::Union{Nothing, Missing, FBC, PBC, NormalFlowBC, ValueBC}) = true

single_sides(::WestAndEast) = (West(), East())
single_sides(::SouthAndNorth) = (South(), North())
single_sides(::BottomAndTop) = (Bottom(), Top())
single_sides(side) = (side,)

# Halo cell and the interior cell copied into it by a flux (zero-gradient) fill.
@inline flux_fill_cells(::West, i₁, i₂, grid) = (0, i₁, i₂), (1, i₁, i₂)
@inline flux_fill_cells(::East, i₁, i₂, grid) = (grid.Nx + 1, i₁, i₂), (grid.Nx, i₁, i₂)
@inline flux_fill_cells(::South, i₁, i₂, grid) = (i₁, 0, i₂), (i₁, 1, i₂)
@inline flux_fill_cells(::North, i₁, i₂, grid) = (i₁, grid.Ny + 1, i₂), (i₁, grid.Ny, i₂)
@inline flux_fill_cells(::Bottom, i₁, i₂, grid) = (i₁, i₂, 0), (i₁, i₂, 1)
@inline flux_fill_cells(::Top, i₁, i₂, grid) = (i₁, i₂, grid.Nz + 1), (i₁, i₂, grid.Nz)

# Boundary face set by a normal-flow fill.
@inline normal_flow_cell(::West, i₁, i₂, grid) = (1, i₁, i₂)
@inline normal_flow_cell(::East, i₁, i₂, grid) = (grid.Nx + 1, i₁, i₂)
@inline normal_flow_cell(::South, i₁, i₂, grid) = (i₁, 1, i₂)
@inline normal_flow_cell(::North, i₁, i₂, grid) = (i₁, grid.Ny + 1, i₂)
@inline normal_flow_cell(::Bottom, i₁, i₂, grid) = (i₁, i₂, 1)
@inline normal_flow_cell(::Top, i₁, i₂, grid) = (i₁, i₂, grid.Nz + 1)

@inline adjoint_fill_side!(c̄, side, bc::Union{Nothing, Missing}, i₁, i₂, grid) = nothing
@inline adjoint_fill_side!(c̄, side, bc::NormalFlowBC, i₁, i₂, grid) = @inbounds c̄[normal_flow_cell(side, i₁, i₂, grid)...] = zero(eltype(c̄))

# The value fill sets the halo to 2g - c at the interior cell.
@inline function adjoint_fill_side!(c̄, side, bc::ValueBC, i₁, i₂, grid)
    halo, interior = flux_fill_cells(side, i₁, i₂, grid)
    @inbounds begin
        c̄ʰ = c̄[halo...]
        c̄[halo...] = zero(c̄ʰ)
        c̄[interior...] -= c̄ʰ
    end
    return nothing
end

@inline function adjoint_fill_side!(c̄, side, bc::FBC, i₁, i₂, grid)
    halo, interior = flux_fill_cells(side, i₁, i₂, grid)
    @inbounds begin
        c̄ʰ = c̄[halo...]
        c̄[halo...] = zero(c̄ʰ)
        c̄[interior...] += c̄ʰ
    end
    return nothing
end

@inline adjoint_fill_sides!(c̄, sides::Tuple{Any}, bcs, i₁, i₂, grid) = adjoint_fill_side!(c̄, sides[1], bcs[1], i₁, i₂, grid)

@inline function adjoint_fill_sides!(c̄, sides::Tuple{Any, Any}, bcs, i₁, i₂, grid)
    adjoint_fill_side!(c̄, sides[2], bcs[2], i₁, i₂, grid)
    adjoint_fill_side!(c̄, sides[1], bcs[1], i₁, i₂, grid)
    return nothing
end

@kernel function _adjoint_fill_halo_event!(c̄, sides, bcs, grid)
    i₁, i₂ = @index(Global, NTuple)
    adjoint_fill_sides!(c̄, sides, bcs, i₁, i₂, grid)
end

@inline periodic_cell(::WestAndEast, n, i₁, i₂) = (n, i₁, i₂)
@inline periodic_cell(::SouthAndNorth, n, i₁, i₂) = (i₁, n, i₂)
@inline periodic_cell(::BottomAndTop, n, i₁, i₂) = (i₁, i₂, n)

@inline function adjoint_copy!(p̄, destination, source)
    @inbounds begin
        p̄ᵈ = p̄[destination...]
        p̄[destination...] = zero(p̄ᵈ)
        p̄[source...] += p̄ᵈ
    end
    return nothing
end

# Reverse of the forward loop over i = 1:H, which fills the first halo and then the second.
@kernel function _adjoint_fill_periodic_halo_event!(c̄, side, ::Val{N}, ::Val{H}) where {N, H}
    i₁, i₂ = @index(Global, NTuple)
    p̄ = parent(c̄)
    for i in H:-1:1
        adjoint_copy!(p̄, periodic_cell(side, N + H + i, i₁, i₂), periodic_cell(side, H + i, i₁, i₂))
        adjoint_copy!(p̄, periodic_cell(side, i, i₁, i₂), periodic_cell(side, N + i, i₁, i₂))
    end
end

adjoint_fill_halo_event!(c̄, ::Nothing, side, bcs, grid, fill_normal_flow_bcs) = nothing

function adjoint_fill_halo_event!(c̄, pfh::PeriodicFillHalo{K, N, H}, side, bcs, grid, fill_normal_flow_bcs) where {K, N, H}
    adjoint! = similar(pfh.kernel, _adjoint_fill_periodic_halo_event!(pfh.kernel.backend).f)
    adjoint!(c̄, side, Val(N), Val(H))
    return nothing
end

function adjoint_fill_halo_event!(c̄, kernel!::Kernel, side, bcs, grid, fill_normal_flow_bcs)
    any(bc -> fills_halo(bc, fill_normal_flow_bcs), bcs) || return nothing
    all(has_halo_adjoint, bcs) || throw(ArgumentError("no adjoint for halo filling with boundary conditions $bcs"))
    adjoint! = similar(kernel!, _adjoint_fill_halo_event!(kernel!.backend).f)
    adjoint!(c̄, single_sides(side), bcs, grid)
    return nothing
end

adjoint_fill_halo_events!(c̄, ::Nothing, field, fill_normal_flow_bcs) = nothing

function adjoint_fill_halo_events!(c̄, boundary_conditions, field, fill_normal_flow_bcs)
    loc = instantiated_location(field)
    sides, _ = permute_boundary_conditions(boundary_conditions)
    kernels!, bcs = get_boundary_kernels(boundary_conditions, field.data, field.grid, loc, field.indices)
    foreach(reverse(sides), reverse(values(kernels!)), reverse(values(bcs))) do side, kernel!, side_bcs
        adjoint_fill_halo_event!(c̄, kernel!, side, side_bcs, field.grid, fill_normal_flow_bcs)
    end
    return nothing
end

adjoint_fill_halo_regions!(field, ::Nothing; kwargs...) = nothing

function adjoint_fill_halo_regions!(field, f̄; fill_normal_flow_bcs = true, kwargs...)
    c̄ = offset_data(parent(f̄.data), field.grid, instantiated_location(field), field.indices)
    adjoint_fill_halo_events!(c̄, field.boundary_conditions, field, fill_normal_flow_bcs)
    return nothing
end

adjoint_fill_halo_regions!(fields::Tuple, f̄::Tuple; kwargs...) =
    foreach((field, shadow_field) -> adjoint_fill_halo_regions!(field, shadow_field; kwargs...), fields, f̄)

field_shadow(::Const) = nothing
field_shadow(a::Shadowed) = shadow(a)

const HaloFill = Union{Const{typeof(fill_halo_regions!)}, Const{typeof(fill_halo_group!)}}
const FilledFields = Union{Annotation{<:SerialField}, Annotation{<:Tuple{Vararg{SerialField}}}}

function EnzymeRules.augmented_primal(config, func::HaloFill, ::Type{RT}, fields::FilledFields, args::Annotation...;
                                      kwargs...) where RT
    func.val(fields.val, map(a -> a.val, args)...; kwargs...)
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end

function EnzymeRules.reverse(config, func::HaloFill, ::Type{RT}, tape, fields::FilledFields, args::Annotation...;
                             kwargs...) where RT
    adjoint_fill_halo_regions!(fields.val, field_shadow(fields); kwargs...)
    return ntuple(_ -> nothing, 1 + length(args))
end

# prognostic_state aliases the fields on the CPU, so checkpoints are copies.
checkpoint(model) = deepcopy(prognostic_state(model))

function checkpointed_gradient!(dmodel, cost, model, Δt, Nt; checkpoint_interval = ceil(Int, sqrt(Nt)))
    checkpoints = map(1:checkpoint_interval:Nt) do n
        state = checkpoint(model)
        time_steps!(model, Δt, min(checkpoint_interval, Nt - n + 1))
        return state
    end
    final_state = checkpoint(model)

    _, J = autodiff(set_runtime_activity(ReverseWithPrimal), cost, Active, Duplicated(model, dmodel))

    for (s, n) in Iterators.reverse(enumerate(1:checkpoint_interval:Nt))
        restore_prognostic_state!(model, checkpoints[s])
        autodiff(set_runtime_activity(Reverse), time_steps!, Const, Duplicated(model, dmodel),
                 Const(Δt), Const(min(checkpoint_interval, Nt - n + 1)))
    end

    restore_prognostic_state!(model, final_state)
    return J
end

#####
##### Stress-balance gradient from adjoint Picard steps
#####

# Reactant cannot use runtime activity; strong zeros keep its gradients of overwritten fields finite.
differentiation_mode(arch, mode) = set_runtime_activity(mode)
differentiation_mode(::ReactantState, mode) = set_strong_zero(mode)

solved_dot(a, b) = sum(solved_cells(a.u) .* solved_cells(b.u)) + sum(solved_cells(a.v) .* solved_cells(b.v))

function copy_parent!(y, x)
    parent(y.u) .= parent(x.u)
    parent(y.v) .= parent(x.v)
    return nothing
end

# The SSA problem with its coefficients frozen at the Picard iterate xₖ.
function linearized_stress_balance!(model, xₖ)
    update_geometry_state!(model)
    τ, coefficients = ssa_problem!(model)
    update_stress_balance_coefficients!(xₖ, coefficients...)
    return τ, coefficients
end

# ⟨λ, τ − A(c(xₖ)) xₖ₊₁⟩: its gradient at fixed λ = A⁻ᵀ x̄ₖ₊₁ is the adjoint of the Picard step xₖ → xₖ₊₁.
function picard_residual(model, xₖ, xₖ₊₁, λ)
    τ, coefficients = linearized_stress_balance!(model, xₖ)
    solver = model.velocity_solver.linear_solver
    q = solver.operator_product
    solver.linear_operation!(q, xₖ₊₁, coefficients...)
    return solved_dot(λ, τ) - solved_dot(λ, q)
end

function complete_velocities!(model)
    extend_depth_average!(model.velocities)
    fill_velocity_halos!(model)
    return nothing
end

function stress_balance_gradient!(dmodel, cost, model, workspace = stress_balance_gradient_workspace(model))
    (; iterates, x̄, x̄ₖ, λ) = workspace
    solver = model.velocity_solver.linear_solver
    arch = architecture(model)
    x = VelocityVector(model.velocities.u, model.velocities.v)
    x̄ᵐ = VelocityVector(dmodel.velocities.u, dmodel.velocities.v)
    Npicard = length(iterates) - 1

    copy_parent!(first(iterates), x)
    for k in 1:Npicard
        τ, coefficients = linearized_stress_balance!(model, iterates[k])
        copyto!(iterates[k+1], iterates[k])
        solve!(iterates[k+1], solver, τ, coefficients...)
        fill_halo_regions!(iterates[k+1])
    end
    copy_parent!(x, last(iterates))
    complete_velocities!(model)
    model.velocity_solver.iteration = Npicard

    _, J = autodiff(differentiation_mode(arch, ReverseWithPrimal), cost, Active, Duplicated(model, dmodel))
    mode = differentiation_mode(arch, Reverse)
    autodiff(mode, complete_velocities!, Const, Duplicated(model, dmodel))
    copy_parent!(x̄, x̄ᵐ)
    zero_shadow!(x̄ᵐ)

    for k in Npicard:-1:1
        _, coefficients = linearized_stress_balance!(model, iterates[k])
        zero_shadow!(λ)
        adjoint_solve!(λ, solver, x̄, coefficients...)
        zero_shadow!(x̄ₖ)
        autodiff(mode, picard_residual, Active, Duplicated(model, dmodel), Duplicated(iterates[k], x̄ₖ),
                 Const(iterates[k+1]), Const(λ))
        copy_parent!(x̄, x̄ₖ)
    end

    # The first iterate is the initial guess, which the first coefficient update reads.
    copy_parent!(x̄ᵐ, x̄)
    linearized_stress_balance!(model, iterates[Npicard])
    return J
end


# A fixed number of Picard steps is reversed step by step; a converged solve uses the fixed-point adjoint rule.
velocity_solve_gradient!(::PicardIteration{<:FixedIterations}, dmodel, cost, model) = stress_balance_gradient!(dmodel, cost, model)

# At the fixed point x every Picard step is the same, so the reversed steps form the Neumann series of the
# fixed-point adjoint; they are summed until the adjoint increment λ is small next to the accumulated adjoint Λ.
function velocity_solve_gradient!(picard::PicardIteration{<:Convergence}, dmodel, cost, model)
    solver = model.velocity_solver.linear_solver
    arch = architecture(model)
    control = picard.adjoint_iteration_control
    x = VelocityVector(model.velocities.u, model.velocities.v)
    x̄ᵐ = VelocityVector(dmodel.velocities.u, dmodel.velocities.v)

    solve_stress_balance!(model)
    xₖ = copy_vector(x)
    xₖ₊₁ = copy_vector(x)
    x̄ₖ = copy_vector(x)
    x̄, λ, Λ = (VelocityVector(model.grid) for _ in 1:3)
    foreach(zero_shadow!, (x̄, x̄ₖ, λ, Λ))

    _, J = autodiff(differentiation_mode(arch, ReverseWithPrimal), cost, Active, Duplicated(model, dmodel))
    mode = differentiation_mode(arch, Reverse)
    autodiff(mode, complete_velocities!, Const, Duplicated(model, dmodel))
    copy_parent!(x̄, x̄ᵐ)
    zero_shadow!(x̄ᵐ)

    w = solver.dot_workspace
    iteration = 0
    Δ = typemax(control.reltol)
    M = zero(control.reltol)

    while Δ > max(control.reltol * M, control.abstol) && iteration < control.maxiter
        _, coefficients = linearized_stress_balance!(model, xₖ)
        zero_shadow!(λ)
        adjoint_solve!(λ, solver, x̄, coefficients...)
        axpy!(1, λ, Λ)
        zero_shadow!(x̄ₖ)
        autodiff(mode, picard_residual, Active, Duplicated(model, dmodel), Duplicated(xₖ, x̄ₖ), Const(xₖ₊₁), Const(λ))
        copy_parent!(x̄, x̄ₖ)
        Δ = sqrt(vector_dot!(w, λ, λ))
        M = sqrt(vector_dot!(w, Λ, Λ))
        iteration += 1
    end

    Δ > max(control.reltol * M, control.abstol) && @warn "Picard adjoint did not converge in $(control.maxiter) iterations: ‖λ‖ = $Δ, ‖Λ‖ = $M"

    # A converged fixed point does not depend on the initial guess.
    zero_shadow!(x̄ᵐ)
    linearized_stress_balance!(model, xₖ)
    return J
end

function misfit_and_parameter_gradients!(problem::InverseProblem{<:IceSheetModel, <:Any, <:Any, typeof(solve_stress_balance!)})
    model = problem.model
    misfits = problem.misfits
    dmodel = Enzyme.make_zero(model)
    for c in problem.controls
        fill_halo_regions!(c.parameter(model))
    end
    fill!(model.velocities.u, 0)
    fill!(model.velocities.v, 0)
    update_geometry_state!(model)
    cost = Const(m -> sum(f -> misfit(f, m), misfits))
    J = velocity_solve_gradient!(model.velocity_solver.picard, dmodel, cost, model)
    mode = differentiation_mode(architecture(model), Reverse)
    for c in problem.controls
        autodiff(mode, fill_halo_regions!, Const, Duplicated(c.parameter(model), c.parameter(dmodel)))
        chain_rule!(c, c.parameter(dmodel))
    end
    return J
end

end # module
