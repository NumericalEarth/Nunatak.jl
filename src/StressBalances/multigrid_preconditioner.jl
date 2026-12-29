"""
$(TYPEDEF)

Geometric multigrid V-cycle preconditioner for `ssa_operator!`. Each level halves `Nx`, `Ny` or both, keeping a
direction unchanged once it can no longer be halved (semi-coarsening), and rediscretizes the operator from the
area-weighted average of `η̄H` and the restricted drag; `η̄Hᶠᶠ` is interpolated to the coarse corners as in the
Picard coefficient update. Velocities are transferred on the C grid, linearly along each component's own direction
and with 3/4–1/4 weights across it, and restriction is the transpose of prolongation.
The smoother is ℓ1-Jacobi on points or, by default, on lines in `y`: each sweep solves the tridiagonal block of
every line and adds the absolute couplings that leave it to the diagonal, so every sweep is convergent and the
V-cycle is symmetric positive definite, as conjugate gradients require. Lines resolve the strong `y` coupling of
cells stretched in `x` by semi-coarsening. Wall, ice-free and open-boundary
velocity points are excluded from the transfers. The coarse coefficients are rebuilt at the start of every
conjugate-gradient solve, so the preconditioner follows the coefficients through Picard iterations. On CUDA GPUs
the V-cycle can be recorded once as a CUDA graph and replayed, which launches its hundreds of small kernels at once.

- `levels`: coarse levels, finest first, each a `NamedTuple` of grid, coefficients and work vectors
- `residual`: residual workspace on the finest grid
- `scratch`: line-solve workspace on the finest grid
- `smoother`: smoother, `PointJacobi()` or `LineJacobi()`
- `smoothing_sweeps`: smoothing sweeps before and after each coarse-grid correction
- `coarsest_sweeps`: smoothing sweeps on the coarsest grid
- `recording`: recorded V-cycles, or `nothing` to launch every kernel of every V-cycle
"""
struct StressBalanceMultigridPreconditioner{L, W, T, S, R}
    levels :: L
    residual :: W
    scratch :: T
    smoother :: S
    smoothing_sweeps :: Int
    coarsest_sweeps :: Int
    recording :: R
end

"""
$(TYPEDSIGNATURES)

Build a `StressBalanceMultigridPreconditioner` on `grid`. A direction is halved while its size is even and the coarse
grid keeps at least `minimum_coarse_size` cells, and no fewer cells than halo points, in that direction; coarsening
stops when neither direction can be halved. On a distributed grid every rank halves its own part, so each coarse
grid is partitioned like `grid`; partitions must be equal. Where a rank's part can no longer be halved as the global
grid would be, the level is gathered onto every rank and coarsened further as on one rank (see `Agglomeration`), so the
levels and the V-cycle are those of the serial preconditioner. A level of at most `agglomeration_size` cells in all is
gathered too, since its halo exchanges cost more than solving it on every rank. `smoother` is `PointJacobi()` or `LineJacobi()`; use `LineJacobi()` on
grids much longer in `x` than in `y`, such as flowlines. With `record_v_cycle = true` on a CUDA GPU, the first V-cycle
on a given residual, solution and coefficients is recorded as a CUDA graph, and later ones replay it; distributed
grids need `NCCLDistributed`, whose halo exchanges and reductions stay on the device.

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (32, 16), x = (0, 1), y = (0, 1), topology = (Bounded, Periodic, Flat));

julia> P = StressBalanceMultigridPreconditioner(grid);

julia> map(level -> size(level.grid), P.levels)
((16, 8, 1), (8, 4, 1), (4, 4, 1))

julia> flowline = RectilinearGrid(size = (64, 4), halo = (4, 4), x = (0, 1), y = (0, 1), topology = (Bounded, Bounded, Flat));

julia> map(level -> size(level.grid), StressBalanceMultigridPreconditioner(flowline).levels)
((32, 4, 1), (16, 4, 1), (8, 4, 1), (4, 4, 1))
```
"""
function StressBalanceMultigridPreconditioner(grid; smoother = PointJacobi(), smoothing_sweeps = 2, coarsest_sweeps = 20, minimum_coarse_size = 2,
                                             agglomeration_size = 2^16, record_v_cycle = false)
    levels = coarse_levels(grid, minimum_coarse_size, agglomeration_size)
    isempty(levels) && @warn "$(size(grid)) grid cannot be halved; the multigrid preconditioner reduces to ℓ1-Jacobi sweeps"
    scratch = Field{Center, Center, Nothing}(grid)
    recording = v_cycle_recording(architecture(grid), record_v_cycle)
    return StressBalanceMultigridPreconditioner(levels, VelocityVector(grid), scratch, smoother, smoothing_sweeps, coarsest_sweeps, recording)
end

v_cycle_recording(arch, record_v_cycle) =
    record_v_cycle ? throw(ArgumentError("recording the V-cycle needs a CUDA GPU and CUDA.jl loaded")) : nothing

"""
$(TYPEDEF)

ℓ1-Jacobi smoother on single velocity points for `StressBalanceMultigridPreconditioner`.
"""
struct PointJacobi end

"""
$(TYPEDEF)

ℓ1-block Jacobi smoother on lines in `y` for `StressBalanceMultigridPreconditioner`. It needs fewer iterations than
[`PointJacobi`](@ref) when the cells are much longer in `x` than in `y`, as on the coarse levels of a flowline. Each
line is solved sequentially, so a sweep costs more, most of all on a GPU.
"""
struct LineJacobi end

struct Halved end
struct Unchanged end

coarsening_factor(::Halved) = 2
coarsening_factor(::Unchanged) = 1

# A direction is halved only if every rank can halve its part.
function coarsening(N, H, minimum_coarse_size, arch)
    halvable = iseven(N) & (N ÷ 2 ≥ max(minimum_coarse_size, H))
    return ifelse(all_reduce(min, Int(halvable), arch) == 1, Halved(), Unchanged())
end

function coarse_levels(grid, minimum_coarse_size, agglomeration_size)
    Nx, Ny, _ = size(grid)
    Hx, Hy, _ = halo_size(grid)
    arch = architecture(grid)
    cx, cy = coarsening(Nx, Hx, minimum_coarse_size, arch), coarsening(Ny, Hy, minimum_coarse_size, arch)
    Nxᵍ, Nyᵍ, _ = size(reconstruct_global_grid(grid))
    serial_coarsening = (coarsening(Nxᵍ, Hx, minimum_coarse_size, CPU()), coarsening(Nyᵍ, Hy, minimum_coarse_size, CPU()))
    gathered = ((cx, cy) != serial_coarsening) | small_enough_to_gather(arch, Nxᵍ * Nyᵍ, agglomeration_size)
    gathered && return agglomeration(arch, grid, minimum_coarse_size)
    return coarse_levels(grid, cx, cy, minimum_coarse_size, agglomeration_size)
end

coarse_levels(grid, ::Unchanged, ::Unchanged, minimum_coarse_size, agglomeration_size) =
    agglomeration(architecture(grid), grid, minimum_coarse_size)

small_enough_to_gather(arch, N, agglomeration_size) = false
small_enough_to_gather(::Distributed, N, agglomeration_size) = N ≤ agglomeration_size

agglomeration(arch, grid, minimum_coarse_size) = ()
agglomeration(::Distributed, grid, minimum_coarse_size) = (Agglomeration(grid, minimum_coarse_size),)

"""
$(TYPEDEF)

Last level of a distributed `StressBalanceMultigridPreconditioner`: every rank gathers the level onto a serial copy of
the global grid and continues the V-cycle there with serial `levels`, then takes back its own part. The coarse
problem is solved redundantly on every rank, so only the gathers communicate.

- `grid`: serial copy of the global grid of the level
- `coefficients`: `η̄H`, `η̄Hᶠᶠ`, `βᵘ` and `βᵛ` on `grid`
- `x`: correction on `grid`
- `b`: right-hand side on `grid`
- `q`: residual workspace on `grid`
- `scratch`: line-solve workspace on `grid`
- `levels`: serial coarse levels below `grid`
"""
struct Agglomeration{G, C, V, S, L}
    grid :: G
    coefficients :: C
    x :: V
    b :: V
    q :: V
    scratch :: S
    levels :: L
end

function Agglomeration(grid, minimum_coarse_size)
    global_grid = reconstruct_global_grid(grid)
    coefficients = (η̄H = Field{Center, Center, Nothing}(global_grid),
                    η̄Hᶠᶠ = Field{Face, Face, Nothing}(global_grid),
                    βᵘ = Field{Face, Center, Nothing}(global_grid),
                    βᵛ = Field{Center, Face, Nothing}(global_grid))
    return Agglomeration(global_grid, coefficients, VelocityVector(global_grid), VelocityVector(global_grid),
                         VelocityVector(global_grid), Field{Center, Center, Nothing}(global_grid),
                         coarse_levels(global_grid, minimum_coarse_size, 0))
end

function coarse_levels(grid, cx, cy, minimum_coarse_size, agglomeration_size)
    coarse = coarsened_grid(grid, cx, cy)
    level = (grid = coarse,
             coarsening = (cx, cy),
             η̄H = Field{Center, Center, Nothing}(coarse),
             η̄Hᶠᶠ = Field{Face, Face, Nothing}(coarse),
             βᵘ = Field{Face, Center, Nothing}(coarse),
             βᵛ = Field{Center, Face, Nothing}(coarse),
             x = VelocityVector(coarse),
             b = VelocityVector(coarse),
             q = VelocityVector(coarse),
             scratch = Field{Center, Center, Nothing}(coarse))
    return (level, coarse_levels(coarse, minimum_coarse_size, agglomeration_size)...)
end

function coarsened_grid(grid, cx, cy)
    global_grid = reconstruct_global_grid(grid)
    Nx, Ny, _ = size(global_grid)
    Hx, Hy, _ = halo_size(grid)
    TX, TY, _ = topology(global_grid)
    fx, fy = coarsening_factor(cx), coarsening_factor(cy)
    # Copy coordinates rather than the grid: rebuilding a grid indexes device coordinates element-wise.
    xᶠ = on_architecture(CPU(), global_grid.xᶠᵃᵃ)
    yᶠ = on_architecture(CPU(), global_grid.yᵃᶠᵃ)
    x = [xᶠ[i] for i in 1:fx:Nx+1]
    y = [yᶠ[j] for j in 1:fy:Ny+1]
    coarse = RectilinearGrid(architecture(grid), eltype(grid); size = (Nx ÷ fx, Ny ÷ fy), halo = (Hx, Hy), x, y, topology = (TX, TY, Flat))
    size(coarse, 1) * fx == size(grid, 1) && size(coarse, 2) * fy == size(grid, 2) ||
        throw(ArgumentError("the coarse grid is not partitioned like $(size(grid)) grid; use equal partitions"))
    return coarse
end

# A coarse cell aggregates its fine cells, so its area and edge lengths are exact sums of the fine ones; spacings
# between coarse centers add the fine cells that lie between them.
function coarsened_grid(grid::OrthogonalSphericalShellGrid, cx, cy)
    fine = on_architecture(CPU(), grid)
    Nx, Ny, _ = size(fine)
    Hx, Hy, _ = halo_size(fine)
    TX, TY, _ = topology(fine)
    fx, fy = coarsening_factor(cx), coarsening_factor(cy)
    coarse = OrthogonalSphericalShellGrid(CPU(), eltype(fine); size = (Nx ÷ fx, Ny ÷ fy, 1), z = 0, halo = (Hx, Hy, 0),
                                          topology = (TX, TY, Flat), radius = fine.radius)

    cells(I, f) = f * (I - 1) + 1 : f * I
    face(I, f) = f * (I - 1) + 1
    clamped(A, d, n) = clamp(n, first(axes(A, d)), last(axes(A, d)))
    at(A, i, j) = A[clamped(A, 1, i), clamped(A, 2, j)]
    mean_at(A, is, js) = sum(at(A, i, j) for i in is, j in js) / (length(is) * length(js))
    fill_coarse!(A, value) = foreach(((I, J),) -> A[I, J] = value(I, J), Iterators.product(axes(A)...))

    for (name, is, js) in ((:ᶜᶜᵃ, I -> cells(I, fx), J -> cells(J, fy)), (:ᶠᶜᵃ, I -> face(I, fx):face(I, fx), J -> cells(J, fy)),
                           (:ᶜᶠᵃ, I -> cells(I, fx), J -> face(J, fy):face(J, fy)), (:ᶠᶠᵃ, I -> face(I, fx):face(I, fx), J -> face(J, fy):face(J, fy)))
        for coordinate in (:λ, :φ)
            property = Symbol(coordinate, name)
            fill_coarse!(getproperty(coarse, property), (I, J) -> mean_at(getproperty(fine, property), is(I), js(J)))
        end
    end

    fill_coarse!(coarse.Azᶜᶜᵃ, (I, J) -> sum(at(fine.Azᶜᶜᵃ, i, j) for i in cells(I, fx), j in cells(J, fy)))
    fill_coarse!(coarse.Δxᶜᶜᵃ, (I, J) -> sum(mean_at(fine.Δxᶜᶜᵃ, i:i, cells(J, fy)) for i in cells(I, fx)))
    fill_coarse!(coarse.Δyᶜᶜᵃ, (I, J) -> sum(mean_at(fine.Δyᶜᶜᵃ, cells(I, fx), j:j) for j in cells(J, fy)))
    fill_coarse!(coarse.Δxᶜᶠᵃ, (I, J) -> sum(at(fine.Δxᶜᶠᵃ, i, face(J, fy)) for i in cells(I, fx)))
    fill_coarse!(coarse.Δyᶠᶜᵃ, (I, J) -> sum(at(fine.Δyᶠᶜᵃ, face(I, fx), j) for j in cells(J, fy)))
    fill_coarse!(coarse.Δxᶠᶜᵃ, (I, J) -> center_spacing(cx, I, i -> mean_at(fine.Δxᶜᶜᵃ, i:i, cells(J, fy)), i -> mean_at(fine.Δxᶠᶜᵃ, i:i, cells(J, fy))))
    fill_coarse!(coarse.Δxᶠᶠᵃ, (I, J) -> center_spacing(cx, I, i -> at(fine.Δxᶜᶠᵃ, i, face(J, fy)), i -> at(fine.Δxᶠᶠᵃ, i, face(J, fy))))
    fill_coarse!(coarse.Δyᶜᶠᵃ, (I, J) -> center_spacing(cy, J, j -> mean_at(fine.Δyᶜᶜᵃ, cells(I, fx), j:j), j -> mean_at(fine.Δyᶜᶠᵃ, cells(I, fx), j:j)))
    fill_coarse!(coarse.Δyᶠᶠᵃ, (I, J) -> center_spacing(cy, J, j -> at(fine.Δyᶠᶜᵃ, face(I, fx), j), j -> at(fine.Δyᶠᶠᵃ, face(I, fx), j)))
    fill_coarse!(coarse.Azᶠᶜᵃ, (I, J) -> coarse.Δxᶠᶜᵃ[I, J] * coarse.Δyᶠᶜᵃ[I, J])
    fill_coarse!(coarse.Azᶜᶠᵃ, (I, J) -> coarse.Δxᶜᶠᵃ[I, J] * coarse.Δyᶜᶠᵃ[I, J])
    fill_coarse!(coarse.Azᶠᶠᵃ, (I, J) -> coarse.Δxᶠᶠᵃ[I, J] * coarse.Δyᶠᶠᵃ[I, J])

    return on_architecture(architecture(grid), coarse)
end

# Halved: the coarse centers either side of face `I` sit on fine faces `2I - 2` and `2I`, so the fine cells `2I - 2`
# and `2I - 1` lie between them. Unchanged: the fine spacing at `I`.
center_spacing(::Halved, I, cell_spacing, face_spacing) = sum(cell_spacing(i) for i in 2I-2:2I-1)
center_spacing(::Unchanged, I, cell_spacing, face_spacing) = face_spacing(I)

function precondition!(z::VelocityVector, P::StressBalanceMultigridPreconditioner, r::VelocityVector, η̄H, η̄Hᶠᶠ, βᵘ, βᵛ, args...)
    walls = side_walls(args...)
    replay_v_cycle!(P.recording, z, r, (; η̄H, η̄Hᶠᶠ, βᵘ, βᵛ), walls, P)
    return nothing
end

function replay_v_cycle!(::Nothing, z, r, coefficients, walls, P)
    v_cycle!(z, r, P.residual, P.scratch, coefficients, P.levels, walls, P)
    return nothing
end

update_preconditioner!(P::StressBalanceMultigridPreconditioner, η̄H, η̄Hᶠᶠ, βᵘ, βᵛ, args...) = coarsen_coefficients!(P.levels, η̄H, βᵘ, βᵛ)

coarsen_coefficients!(::Tuple{}, η̄H, βᵘ, βᵛ) = nothing

function coarsen_coefficients!(levels::Tuple, η̄H, βᵘ, βᵛ)
    level = first(levels)
    grid = level.grid
    arch = architecture(grid)
    fill_halo_regions!((βᵘ, βᵛ))
    launch!(arch, grid, :xyz, _coarsen_coefficients!, level.η̄H, level.βᵘ, level.βᵛ, η̄H, βᵘ, βᵛ, level.coarsening..., grid, η̄H.grid)
    fill_halo_regions!(level.η̄H)
    launch!(arch, grid, size(level.η̄Hᶠᶠ), _interpolate_to_corners!, level.η̄Hᶠᶠ, level.η̄H, grid)
    fill_halo_regions!(level.η̄Hᶠᶠ)
    return coarsen_coefficients!(Base.tail(levels), level.η̄H, level.βᵘ, level.βᵛ)
end

function coarsen_coefficients!(levels::Tuple{<:Agglomeration}, η̄H, βᵘ, βᵛ)
    agglomeration = first(levels)
    coefficients = agglomeration.coefficients
    grid = agglomeration.grid
    foreach(gather!, (coefficients.η̄H, coefficients.βᵘ, coefficients.βᵛ), (η̄H, βᵘ, βᵛ))
    launch!(architecture(grid), grid, size(coefficients.η̄Hᶠᶠ), _interpolate_to_corners!, coefficients.η̄Hᶠᶠ, coefficients.η̄H, grid)
    fill_halo_regions!(coefficients.η̄Hᶠᶠ)
    return coarsen_coefficients!(agglomeration.levels, coefficients.η̄H, coefficients.βᵘ, coefficients.βᵛ)
end

# Every rank adds the cells and faces it owns to a zeroed global field, so the sum over ranks assembles it.
function gather!(global_field, local_field)
    grid = local_field.grid
    arch = architecture(grid)
    fill!(global_field, 0)
    launch!(arch, grid, size(local_field), _place_window!, global_field, local_field, window_offsets(grid)...)
    synchronize_before_reduction!(arch)
    all_reduce!(+, parent(global_field), arch)
    fill_halo_regions!(global_field)
    return nothing
end

# MPI reads device buffers outside the stream; NCCL reductions are ordered on it.
synchronize_before_reduction!(arch::Distributed) = synchronize_before_reduction!(arch, arch.communicator)
synchronize_before_reduction!(arch) = nothing
synchronize_before_reduction!(arch, ::MPI.Comm) = sync_device!(arch)
synchronize_before_reduction!(arch, communicator) = nothing

function scatter!(local_field, global_field)
    grid = local_field.grid
    launch!(architecture(grid), grid, size(local_field), _take_window!, local_field, global_field, window_offsets(grid)...)
    return nothing
end

window_offsets(grid) = window_offsets(grid, architecture(grid))
window_offsets(grid, arch) = (0, 0)

# Equal partitions, so a rank's first cell follows `local_index - 1` parts of its size.
function window_offsets(grid, arch::Distributed)
    ri, rj, _ = arch.local_index
    Nx, Ny, _ = size(grid)
    return (ri - 1) * Nx, (rj - 1) * Ny
end

@kernel function _place_window!(global_field, local_field, I₀, J₀)
    i, j, k = @index(Global, NTuple)
    @inbounds global_field[I₀ + i, J₀ + j, k] = local_field[i, j, k]
end

@kernel function _take_window!(local_field, global_field, I₀, J₀)
    i, j, k = @index(Global, NTuple)
    @inbounds local_field[i, j, k] = global_field[I₀ + i, J₀ + j, k]
end

# `x ≈ A⁻¹ b` from a zero initial guess; `q` and `t` are workspace on the same grid.
function v_cycle!(x, b, q, t, coefficients, ::Tuple{}, walls, P)
    smooth_from_zero!(x, b, q, t, coefficients, walls, P.smoother, P.coarsest_sweeps)
    return nothing
end

function v_cycle!(x, b, q, t, coefficients, levels::Tuple{<:Agglomeration}, walls, P)
    agglomeration = first(levels)
    foreach(gather!, (agglomeration.b.u, agglomeration.b.v), (b.u, b.v))
    v_cycle!(agglomeration.x, agglomeration.b, agglomeration.q, agglomeration.scratch, agglomeration.coefficients,
             agglomeration.levels, walls, P)
    foreach(scatter!, (x.u, x.v), (agglomeration.x.u, agglomeration.x.v))
    return nothing
end

function v_cycle!(x, b, q, t, coefficients, levels::Tuple, walls, P)
    coarse = first(levels)
    smooth_from_zero!(x, b, q, t, coefficients, walls, P.smoother, P.smoothing_sweeps)
    fill_velocity_halos!(x)
    ssa_operator!(q, x, coefficients.η̄H, coefficients.η̄Hᶠᶠ, coefficients.βᵘ, coefficients.βᵛ, walls)
    subtract!(q, b, q)
    fill_velocity_halos!(q)
    restrict!(coarse.b, q, coarse.η̄H, coefficients.η̄H, coarse.coarsening)
    coarse_coefficients = (η̄H = coarse.η̄H, η̄Hᶠᶠ = coarse.η̄Hᶠᶠ, βᵘ = coarse.βᵘ, βᵛ = coarse.βᵛ)
    v_cycle!(coarse.x, coarse.b, coarse.q, coarse.scratch, coarse_coefficients, Base.tail(levels), walls, P)
    fill_velocity_halos!(coarse.x)
    prolongate!(x, coarse.x, coefficients.η̄H, coarse.η̄H, coarse.coarsening)
    smooth!(x, b, q, t, coefficients, walls, P.smoother, P.smoothing_sweeps)
    return nothing
end

function smooth!(x, b, q, t, coefficients, walls, smoother, sweeps)
    (; η̄H, η̄Hᶠᶠ, βᵘ, βᵛ) = coefficients
    grid = η̄H.grid
    for _ in 1:sweeps
        fill_velocity_halos!(x)
        ssa_operator!(q, x, η̄H, η̄Hᶠᶠ, βᵘ, βᵛ, walls)
        relax!(x, b, q, t, η̄H, η̄Hᶠᶠ, βᵘ, βᵛ, walls, grid, smoother)
    end
    return nothing
end

# Both components' messages are posted before either is waited on.
function fill_velocity_halos!(x)
    fill_halo_regions!(x; async = true)
    synchronize_communication!((x.u, x.v))
    return nothing
end

# From `x = 0` the first sweep needs neither a halo fill nor the operator, since `A x = 0`.
function smooth_from_zero!(x, b, q, t, coefficients, walls, smoother, sweeps)
    (; η̄H, η̄Hᶠᶠ, βᵘ, βᵛ) = coefficients
    fill!(x, 0)
    fill!(q, 0)
    relax!(x, b, q, t, η̄H, η̄Hᶠᶠ, βᵘ, βᵛ, walls, η̄H.grid, smoother)
    smooth!(x, b, q, t, coefficients, walls, smoother, sweeps - 1)
    return nothing
end

relax!(x, b, q, t, η̄H, η̄Hᶠᶠ, βᵘ, βᵛ, walls, grid, ::PointJacobi) =
    launch!(architecture(grid), grid, :xyz, _smooth!, x.u, x.v, b.u, b.v, q.u, q.v, η̄H, η̄Hᶠᶠ, βᵘ, βᵛ, walls, grid)

relax!(x, b, q, t, η̄H, η̄Hᶠᶠ, βᵘ, βᵛ, walls, grid, ::LineJacobi) =
    launch!(architecture(grid), grid, :xz, _line_smooth!, x.u, x.v, b.u, b.v, q.u, q.v, t, η̄H, η̄Hᶠᶠ, βᵘ, βᵛ, walls, grid)

function restrict!(coarse, fine, coarse_η̄H, fine_η̄H, coarsening)
    grid = coarse_η̄H.grid
    launch!(architecture(grid), grid, :xyz, _restrict!, coarse.u, coarse.v, fine.u, fine.v, coarse_η̄H, fine_η̄H, coarsening..., grid, fine_η̄H.grid)
    return nothing
end

function prolongate!(fine, coarse, fine_η̄H, coarse_η̄H, coarsening)
    grid = fine_η̄H.grid
    launch!(architecture(grid), grid, :xyz, _prolongate!, fine.u, fine.v, coarse.u, coarse.v, fine_η̄H, coarse_η̄H, coarsening..., grid, coarse_η̄H.grid)
    return nothing
end

# ℓ1-Jacobi diagonal: absolute row sum, so `M ≥ A` and the sweep converges undamped.
@inline function x_absolute_row_sum(i, j, k, grid, η̄H, η̄Hᶠᶠ, βᵘ, walls)
    s = @inbounds Azᶠᶜᶜ(i, j, k, grid) * βᵘ[i, j, k] +
        2 * (x_normal_diagonal(i, j, k, grid, η̄H) + x_normal_diagonal(i-1, j, k, grid, η̄H)) +
        4 * (η̄H[i, j, k] + η̄H[i-1, j, k]) +
        2 * (x_shear_diagonal(i, j, k, grid, η̄Hᶠᶠ, walls) + x_shear_diagonal(i, j+1, k, grid, η̄Hᶠᶠ, walls)) +
        2 * (corner_shear_factor(i, j, k, grid, walls) * η̄Hᶠᶠ[i, j, k] + corner_shear_factor(i, j+1, k, grid, walls) * η̄Hᶠᶠ[i, j+1, k])
    return ifelse(excludedᶠᶜᶜ(i, j, k, grid, η̄H) | iszero(s), one(grid), s)
end

@inline function y_absolute_row_sum(i, j, k, grid, η̄H, η̄Hᶠᶠ, βᵛ, walls)
    s = @inbounds Azᶜᶠᶜ(i, j, k, grid) * βᵛ[i, j, k] +
        2 * (y_normal_diagonal(i, j, k, grid, η̄H) + y_normal_diagonal(i, j-1, k, grid, η̄H)) +
        4 * (η̄H[i, j, k] + η̄H[i, j-1, k]) +
        2 * (y_shear_diagonal(i, j, k, grid, η̄Hᶠᶠ, walls) + y_shear_diagonal(i+1, j, k, grid, η̄Hᶠᶠ, walls)) +
        2 * (corner_shear_factor(i, j, k, grid, walls) * η̄Hᶠᶠ[i, j, k] + corner_shear_factor(i+1, j, k, grid, walls) * η̄Hᶠᶠ[i+1, j, k])
    return ifelse(excludedᶜᶠᶜ(i, j, k, grid, η̄H) | iszero(s), one(grid), s)
end

@inline function x_absolute_row_sum(i, j, k, grid::OrthogonalSphericalShellGrid, η̄H, η̄Hᶠᶠ, βᵘ, walls)
    s = @inbounds Azᶠᶜᶜ(i, j, k, grid) * βᵘ[i, j, k] +
        x_normal_coupling(i-1, j, k, grid, η̄H, i, i) + x_normal_coupling(i, j, k, grid, η̄H, i, i) +
        x_normal_coupling(i-1, j, k, grid, η̄H, i-1, i) + x_normal_coupling(i, j, k, grid, η̄H, i, i+1) +
        normal_cross_coupling(i-1, j, k, grid, η̄H, i, j) + normal_cross_coupling(i-1, j, k, grid, η̄H, i, j+1) +
        normal_cross_coupling(i, j, k, grid, η̄H, i, j) + normal_cross_coupling(i, j, k, grid, η̄H, i, j+1) +
        x_shear_coupling(i, j, k, grid, η̄Hᶠᶠ, walls, j, j) + x_shear_coupling(i, j+1, k, grid, η̄Hᶠᶠ, walls, j, j) +
        x_shear_coupling(i, j, k, grid, η̄Hᶠᶠ, walls, j-1, j) + x_shear_coupling(i, j+1, k, grid, η̄Hᶠᶠ, walls, j, j+1) +
        shear_cross_coupling(i, j, k, grid, η̄Hᶠᶠ, walls, j, i-1) + shear_cross_coupling(i, j, k, grid, η̄Hᶠᶠ, walls, j, i) +
        shear_cross_coupling(i, j+1, k, grid, η̄Hᶠᶠ, walls, j, i-1) + shear_cross_coupling(i, j+1, k, grid, η̄Hᶠᶠ, walls, j, i)
    return ifelse(excludedᶠᶜᶜ(i, j, k, grid, η̄H) | iszero(s), one(grid), s)
end

@inline function y_absolute_row_sum(i, j, k, grid::OrthogonalSphericalShellGrid, η̄H, η̄Hᶠᶠ, βᵛ, walls)
    s = @inbounds Azᶜᶠᶜ(i, j, k, grid) * βᵛ[i, j, k] +
        y_normal_coupling(i, j-1, k, grid, η̄H, j, j) + y_normal_coupling(i, j, k, grid, η̄H, j, j) +
        y_normal_coupling(i, j-1, k, grid, η̄H, j-1, j) + y_normal_coupling(i, j, k, grid, η̄H, j, j+1) +
        normal_cross_coupling(i, j-1, k, grid, η̄H, i, j) + normal_cross_coupling(i, j-1, k, grid, η̄H, i+1, j) +
        normal_cross_coupling(i, j, k, grid, η̄H, i, j) + normal_cross_coupling(i, j, k, grid, η̄H, i+1, j) +
        y_shear_coupling(i, j, k, grid, η̄Hᶠᶠ, walls, i, i) + y_shear_coupling(i+1, j, k, grid, η̄Hᶠᶠ, walls, i, i) +
        y_shear_coupling(i, j, k, grid, η̄Hᶠᶠ, walls, i-1, i) + y_shear_coupling(i+1, j, k, grid, η̄Hᶠᶠ, walls, i, i+1) +
        shear_cross_coupling(i, j, k, grid, η̄Hᶠᶠ, walls, j-1, i) + shear_cross_coupling(i, j, k, grid, η̄Hᶠᶠ, walls, j, i) +
        shear_cross_coupling(i+1, j, k, grid, η̄Hᶠᶠ, walls, j-1, i) + shear_cross_coupling(i+1, j, k, grid, η̄Hᶠᶠ, walls, j, i)
    return ifelse(excludedᶜᶠᶜ(i, j, k, grid, η̄H) | iszero(s), one(grid), s)
end

@kernel function _smooth!(xu, xv, bu, bv, qu, qv, η̄H, η̄Hᶠᶠ, βᵘ, βᵛ, walls, grid)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        xu[i, j, k] += (bu[i, j, k] - qu[i, j, k]) / x_absolute_row_sum(i, j, k, grid, η̄H, η̄Hᶠᶠ, βᵘ, walls)
        xv[i, j, k] += (bv[i, j, k] - qv[i, j, k]) / y_absolute_row_sum(i, j, k, grid, η̄H, η̄Hᶠᶠ, βᵛ, walls)
    end
end

# ℓ1-block Jacobi on y lines: the tridiagonal block of each line plus, on its diagonal, the absolute couplings
# leaving the line, so `M ≥ A` as for point ℓ1-Jacobi. Couplings to inactive points are zero in the operator.
@inline x_line_coupling(i, j, k, grid, η̄H, η̄Hᶠᶠ, βᵘ, walls) =
    ifelse(excludedᶠᶜᶜ(i, j-1, k, grid, η̄H) | excludedᶠᶜᶜ(i, j, k, grid, η̄H), zero(grid), x_line_weight(i, j, k, grid, η̄Hᶠᶠ, walls))

@inline y_line_coupling(i, j, k, grid, η̄H, η̄Hᶠᶠ, βᵛ, walls) =
    ifelse(excludedᶜᶠᶜ(i, j-1, k, grid, η̄H) | excludedᶜᶠᶜ(i, j, k, grid, η̄H), zero(grid), y_line_weight(i, j, k, grid, η̄H))

@inline x_line_weight(i, j, k, grid, η̄Hᶠᶠ, walls) = x_shear_diagonal(i, j, k, grid, η̄Hᶠᶠ, walls)
@inline y_line_weight(i, j, k, grid, η̄H) = y_normal_diagonal(i, j-1, k, grid, η̄H)
@inline x_line_weight(i, j, k, grid::OrthogonalSphericalShellGrid, η̄Hᶠᶠ, walls) = x_shear_coupling(i, j, k, grid, η̄Hᶠᶠ, walls, j-1, j)
@inline y_line_weight(i, j, k, grid::OrthogonalSphericalShellGrid, η̄H) = y_normal_coupling(i, j-1, k, grid, η̄H, j-1, j)

# Thomas algorithm for `M δ = b - q` along `j`, with diagonal `s - cⱼ - cⱼ₊₁` and off-diagonals `-c`;
# `t` keeps the eliminated upper diagonal and `q` the eliminated right-hand side.
@inline function line_relax!(x, b, q, t, i, k, grid, absolute_row_sum, line_coupling, coefficients...)
    Ny = size(grid, 2)
    FT = eltype(grid)
    cⱼ = zero(FT)
    tⱼ = zero(FT)
    dⱼ = zero(FT)
    for j in 1:Ny
        s = absolute_row_sum(i, j, k, grid, coefficients...)
        cⱼ₊₁ = ifelse(j == Ny, zero(FT), line_coupling(i, j+1, k, grid, coefficients...))
        m = s - cⱼ - cⱼ₊₁ + cⱼ * tⱼ
        @inbounds dⱼ = (b[i, j, k] - q[i, j, k] + cⱼ * dⱼ) / m
        tⱼ = -cⱼ₊₁ / m
        @inbounds t[i, j, k] = tⱼ
        @inbounds q[i, j, k] = dⱼ
        cⱼ = cⱼ₊₁
    end
    δ = zero(FT)
    for j in Ny:-1:1
        @inbounds δ = q[i, j, k] - t[i, j, k] * δ
        @inbounds x[i, j, k] += δ
    end
    return nothing
end

@kernel function _line_smooth!(xu, xv, bu, bv, qu, qv, t, η̄H, η̄Hᶠᶠ, βᵘ, βᵛ, walls, grid)
    i, k = @index(Global, NTuple)
    line_relax!(xu, bu, qu, t, i, k, grid, x_absolute_row_sum, x_line_coupling, η̄H, η̄Hᶠᶠ, βᵘ, walls)
    line_relax!(xv, bv, qv, t, i, k, grid, y_absolute_row_sum, y_line_coupling, η̄H, η̄Hᶠᶠ, βᵛ, walls)
end

# Fine faces `2I - 1 + a`, `a ∈ -1:1`, restrict onto coarse face `I` with weights 1/2, 1, 1/2; fine centers
# `2J - 1 + b`, `b ∈ -1:2`, onto coarse center `J` with weights 1/4, 3/4, 3/4, 1/4, folded at `Closed` and `Open` sides.
# Across a `Connected` side the stencil reads the filled halo. An `Unchanged` direction transfers point to point.
@inline restriction_offsets(::Face, ::Halved) = (-1, 0, 1)
@inline restriction_offsets(::Center, ::Halved) = (-1, 0, 1, 2)
@inline restriction_offsets(ℓ, ::Unchanged) = (0,)

@inline coarsening_offsets(::Halved) = (0, 1)
@inline coarsening_offsets(::Unchanged) = (0,)

@inline closed_left(::TwoSided{<:Union{Closed, Open}}) = true
@inline closed_left(topology) = false
@inline closed_right(::TwoSided{<:Any, <:Union{Closed, Open}}) = true
@inline closed_right(topology) = false

@inline restriction_index(I, a, N, ::Periodic, ℓ, ::Halved) = mod1(2I - 1 + a, N)
@inline restriction_index(I, a, N, topology::TwoSided, ::Face, ::Halved) = ifelse(closed_left(topology), max(2I - 1 + a, 1), 2I - 1 + a)
@inline restriction_index(I, a, N, topology::TwoSided, ::Center, ::Halved) =
    clamp(2I - 1 + a, ifelse(closed_left(topology), 1, 0), ifelse(closed_right(topology), N, N + 1))
@inline restriction_index(I, a, N, topology, ℓ, ::Unchanged) = I

@inline restriction_weight(I, a, Nc, ::Periodic, ::Face, ::Halved, FT) = ifelse(a == 0, one(FT), one(FT) / 2)
@inline restriction_weight(I, a, Nc, topology::TwoSided, ::Face, ::Halved, FT) =
    ifelse(closed_left(topology) & (2I - 1 + a < 1), zero(FT), restriction_weight(I, a, Nc, Periodic(), Face(), Halved(), FT))
@inline restriction_weight(I, a, Nc, ::Periodic, ::Center, ::Halved, FT) = ifelse((a == 0) | (a == 1), 3 * one(FT) / 4, one(FT) / 4)
@inline restriction_weight(I, a, Nc, topology, ℓ, ::Unchanged, FT) = one(FT)

@inline function restriction_weight(I, a, Nc, topology::TwoSided, ::Center, ::Halved, FT)
    left, right = closed_left(topology) & (I == 1), closed_right(topology) & (I == Nc)
    outside = (left & (a == -1)) | (right & (a == 2))
    folded = (left & (a == 0)) | (right & (a == 1))
    w = restriction_weight(I, a, Nc, Periodic(), Center(), Halved(), FT) + ifelse(folded, one(FT) / 4, zero(FT))
    return ifelse(outside, zero(FT), w)
end

# Coarse parents of fine point `i` with their weights, the transpose of the restriction.
@inline function parents(i, Nc, topology, ::Face, ::Halved, FT)
    I = (i + 1) ÷ 2
    odd = isodd(i)
    I⁺ = ifelse(odd, I, upper_face(I, Nc, topology))
    return I, I⁺, ifelse(odd, one(FT), one(FT) / 2), ifelse(odd, zero(FT), one(FT) / 2)
end

@inline function parents(i, Nc, topology, ::Center, ::Halved, FT)
    I = (i + 1) ÷ 2
    I′ = ifelse(isodd(i), I - 1, I + 1)
    return I, adjacent_center(I′, Nc, topology), 3 * one(FT) / 4, one(FT) / 4
end

@inline parents(i, Nc, topology, ℓ, ::Unchanged, FT) = i, i, one(FT), zero(FT)

@inline upper_face(I, Nc, ::Periodic) = mod1(I + 1, Nc)
@inline upper_face(I, Nc, ::TwoSided) = I + 1

@inline adjacent_center(I, Nc, ::Periodic) = mod1(I, Nc)
@inline adjacent_center(I, Nc, topology::TwoSided) = clamp(I, ifelse(closed_left(topology), 1, 0), ifelse(closed_right(topology), Nc, Nc + 1))

@inline function restrict(I, J, k, ℓx, ℓy, cx, cy, coarse_grid, fine_grid, ϕ, args...)
    TX, TY, _ = topology(fine_grid)
    FT = eltype(fine_grid)
    # Sums over offset tuples unroll at compile time; Reactant cannot differentiate the loop form under `--check-bounds=yes`.
    s = +(map(restriction_offsets(ℓx, cx)) do a
        i = restriction_index(I, a, fine_grid.Nx, TX(), ℓx, cx)
        wx = restriction_weight(I, a, coarse_grid.Nx, TX(), ℓx, cx, FT)
        return +(map(restriction_offsets(ℓy, cy)) do b
            j = restriction_index(J, b, fine_grid.Ny, TY(), ℓy, cy)
            w = wx * restriction_weight(J, b, coarse_grid.Ny, TY(), ℓy, cy, FT)
            return w * ϕ(i, j, k, fine_grid, args...)
        end...)
    end...)
    return s
end

@inline function prolongate(i, j, k, ℓx, ℓy, cx, cy, fine_grid, coarse_grid, ϕ, args...)
    TX, TY, _ = topology(fine_grid)
    FT = eltype(fine_grid)
    I₁, I₂, wx₁, wx₂ = parents(i, coarse_grid.Nx, TX(), ℓx, cx, FT)
    J₁, J₂, wy₁, wy₂ = parents(j, coarse_grid.Ny, TY(), ℓy, cy, FT)
    return wx₁ * (wy₁ * ϕ(I₁, J₁, k, coarse_grid, args...) + wy₂ * ϕ(I₁, J₂, k, coarse_grid, args...)) +
           wx₂ * (wy₁ * ϕ(I₂, J₁, k, coarse_grid, args...) + wy₂ * ϕ(I₂, J₂, k, coarse_grid, args...))
end

@inline area_weighted(i, j, k, grid, ϕ, ℓx, ℓy) = @inbounds Az(i, j, k, grid, ℓx, ℓy, Center()) * ϕ[i, j, k]

@inline function area_weighted_sum(i, j, k, cx, cy, grid, ϕ)
    Σ = +(map(coarsening_offsets(cx)) do a
        return +(map(b -> area_weighted(i + a, j + b, k, grid, ϕ, Center(), Center()), coarsening_offsets(cy))...)
    end...)
    return Σ
end

@kernel function _coarsen_coefficients!(η̄H, βᵘ, βᵛ, fine_η̄H, fine_βᵘ, fine_βᵛ, cx, cy, grid, fine_grid)
    I, J, k = @index(Global, NTuple)
    fx, fy = coarsening_factor(cx), coarsening_factor(cy)
    i, j = fx * (I - 1) + 1, fy * (J - 1) + 1
    @inbounds begin
        η̄H[I, J, k] = area_weighted_sum(i, j, k, cx, cy, fine_grid, fine_η̄H) / Azᶜᶜᶜ(I, J, k, grid)
        βᵘ[I, J, k] = restrict(I, J, k, Face(), Center(), cx, cy, grid, fine_grid, area_weighted, fine_βᵘ, Face(), Center()) / Azᶠᶜᶜ(I, J, k, grid)
        βᵛ[I, J, k] = restrict(I, J, k, Center(), Face(), cx, cy, grid, fine_grid, area_weighted, fine_βᵛ, Center(), Face()) / Azᶜᶠᶜ(I, J, k, grid)
    end
end

@kernel function _restrict!(bu, bv, ru, rv, η̄H, fine_η̄H, cx, cy, grid, fine_grid)
    I, J, k = @index(Global, NTuple)
    @inbounds begin
        bu[I, J, k] = ifelse(excludedᶠᶜᶜ(I, J, k, grid, η̄H), zero(grid), restrict(I, J, k, Face(), Center(), cx, cy, grid, fine_grid, interior_u, ru, fine_η̄H))
        bv[I, J, k] = ifelse(excludedᶜᶠᶜ(I, J, k, grid, η̄H), zero(grid), restrict(I, J, k, Center(), Face(), cx, cy, grid, fine_grid, interior_v, rv, fine_η̄H))
    end
end

@kernel function _prolongate!(xu, xv, cu, cv, η̄H, coarse_η̄H, cx, cy, grid, coarse_grid)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        xu[i, j, k] += ifelse(excludedᶠᶜᶜ(i, j, k, grid, η̄H), zero(grid), prolongate(i, j, k, Face(), Center(), cx, cy, grid, coarse_grid, interior_u, cu, coarse_η̄H))
        xv[i, j, k] += ifelse(excludedᶜᶠᶜ(i, j, k, grid, η̄H), zero(grid), prolongate(i, j, k, Center(), Face(), cx, cy, grid, coarse_grid, interior_v, cv, coarse_η̄H))
    end
end
