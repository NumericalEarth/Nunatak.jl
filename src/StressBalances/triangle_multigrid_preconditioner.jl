"""
$(TYPEDEF)

Algebraic multigrid V-cycle preconditioner for `triangle_ssa_operator!`, by smoothed aggregation. Strongly coupled
nodes are grouped into aggregates, each of which carries the two translations and the rotation of its nodes to the next
level. The transfers are built once, from the operator of `mesh` with uniform viscosity and no drag; the
coarse operators `Pᵀ K P` are recomputed at the start of every conjugate-gradient solve, so the preconditioner follows the
coefficients through Picard iterations. The smoother is ℓ1-Jacobi and the coarsest level is solved directly, which
keeps the V-cycle symmetric positive definite, as conjugate gradients require.

- `mesh`: the mesh
- `levels`: levels above the coarsest, finest first, each a `NamedTuple` of matrices and work vectors
- `coarsest`: coarsest level, with the inverse of its matrix
- `smoothing_sweeps`: smoothing sweeps before and after each coarse correction
"""
struct TriangleMultigridPreconditioner{M, L, C}
    mesh :: M
    levels :: L
    coarsest :: C
    smoothing_sweeps :: Int
end

"""
$(TYPEDSIGNATURES)

Build a `TriangleMultigridPreconditioner` for the stress balance on `mesh`. Two nodes are strongly coupled if the norm
of their block of the operator exceeds `strength_threshold` times that of their diagonal blocks; the threshold is
halved on every level. Coarsening stops at `coarsest_size` unknowns.

```jldoctest
julia> using Oceananigans, Nunatak

julia> mesh = TriangleMesh(CPU(); x = [0.0, 1.0, 1.0, 0.0], y = [0.0, 0.0, 1.0, 1.0], elements = [1 1; 2 3; 3 4]);

julia> P = TriangleMultigridPreconditioner(mesh);

julia> length(P.levels), length(P.coarsest.x) # a mesh this small is solved directly
(0, 8)
```
"""
function TriangleMultigridPreconditioner(mesh::TriangleMesh; smoothing_sweeps = 2, strength_threshold = 0.08,
                                         coarsest_size = 300)
    arch = architecture(mesh)
    finest = matrix_level(compressed_rows(arch, eltype(mesh), nodal_pattern(mesh)))
    finest = (; finest..., element_positions = element_positions(mesh, finest.matrix))
    assemble_matrix!(finest, set!(ElementField(mesh), 1), NodeField(mesh))
    levels, coarsest = aggregation_levels(mesh, finest, rigid_body_modes(mesh), 2, strength_threshold, coarsest_size)
    return TriangleMultigridPreconditioner(mesh, levels, coarsest, smoothing_sweeps)
end

# Compressed sparse rows with sorted columns
struct CompressedRows{I, V}
    offsets :: I
    columns :: I
    values :: V
end

Adapt.adapt_structure(to, A::CompressedRows) = CompressedRows(adapt(to, A.offsets), adapt(to, A.columns), adapt(to, A.values))

function compressed_rows(arch, FT, A::SparseMatrixCSC)
    Aᵀ = sparse(transpose(A))
    return CompressedRows(on_architecture(arch, Aᵀ.colptr), on_architecture(arch, Aᵀ.rowval),
                          on_architecture(arch, Vector{FT}(Aᵀ.nzval)))
end

# The rows of a symmetric matrix are its columns.
function symmetric_host_matrix(A::CompressedRows)
    N = length(A.offsets) - 1
    return SparseMatrixCSC(N, N, Vector(on_architecture(CPU(), A.offsets)), Vector(on_architecture(CPU(), A.columns)),
                           Vector{Float64}(on_architecture(CPU(), A.values)))
end

pattern(A::SparseMatrixCSC) = SparseMatrixCSC(size(A)..., A.colptr, A.rowval, ones(length(A.nzval)))

# Unknowns 2n - 1 and 2n are u and v of node n.
function nodal_pattern(mesh)
    elements = on_architecture(CPU(), mesh.elements)
    Nnodes = length(mesh.x)
    rows = vec([elements[i, e] for i in 1:3, j in 1:3, e in axes(elements, 2)])
    columns = vec([elements[j, e] for i in 1:3, j in 1:3, e in axes(elements, 2)])
    adjacency = sparse(rows, columns, ones(length(rows)), Nnodes, Nnodes) + UniformScaling(1.0)
    return kron(adjacency, sparse(ones(2, 2)))
end

function matrix_level(matrix)
    work_vector() = fill!(similar(matrix.values, length(matrix.offsets) - 1), 0)
    return (; matrix, row_sum = work_vector(), x = work_vector(), b = work_vector(), q = work_vector())
end

#####
##### Positions in the matrices, found once because the patterns do not change
#####

# Position in `K` of the coupling of node n's u with the u of node j of its elements, for every entry of `mesh.node_elements`
function element_positions(mesh, K)
    positions = similar(K.offsets, Int32, 3, length(mesh.node_elements))
    launch!(architecture(mesh), mesh, length(mesh.x), _element_positions!, positions, K, mesh)
    return positions
end

@kernel function _element_positions!(positions, K, mesh)
    n = @index(Global, Linear)
    @inbounds for position in mesh.node_element_offsets[n]:mesh.node_element_offsets[n+1]-1
        e = mesh.node_elements[position]
        for j in 1:3
            positions[j, position] = entry_position(K, 2n - 1, 2mesh.elements[j, e] - 1) % Int32
        end
    end
end

# Position in `C = A B` of every product of an entry of `A` and an entry of `B`, in the order `_multiply_matrices!` meets them
function product_positions(mesh, C, A, B)
    offsets, columns, Boffsets = map(a -> Vector(on_architecture(CPU(), a)), (A.offsets, A.columns, B.offsets))
    first_products = cumsum([1; diff(Boffsets)[columns]])
    row_offsets = on_architecture(architecture(mesh), first_products[offsets])
    positions = similar(C.offsets, Int32, last(first_products) - 1)
    launch!(architecture(mesh), mesh, length(A.offsets) - 1, _product_positions!, positions, row_offsets, C, A, B)
    return (; row_offsets, positions)
end

@kernel function _product_positions!(positions, row_offsets, C, A, B)
    row = @index(Global, Linear)
    @inbounds begin
        n = row_offsets[row]
        for p in A.offsets[row]:A.offsets[row+1]-1
            k = A.columns[p]
            for q in B.offsets[k]:B.offsets[k+1]-1
                positions[n] = entry_position(C, row, B.columns[q]) % Int32
                n += 1
            end
        end
    end
end

#####
##### Transfers, built on the CPU
#####

function aggregation_levels(mesh, level, modes, Nblock, strength_threshold, coarsest_size)
    arch = architecture(mesh)
    FT = eltype(level.x)
    K = symmetric_host_matrix(level.matrix)
    N = size(K, 1)
    N ≤ coarsest_size && return (), (; level..., inverse = fill!(similar(level.x, N, N), 0))
    P, coarse_modes = smoothed_prolongation(K, modes, Nblock, strength_threshold)
    size(P, 2) < 0.8N || throw(ArgumentError(string("aggregation stalls at ", N, " unknowns; use a smaller strength_threshold ",
                                                    "or a larger coarsest_size")))
    KP = pattern(K) * pattern(P)
    level = (; level...,
             prolongation = compressed_rows(arch, FT, P),
             restriction = compressed_rows(arch, FT, sparse(transpose(P))),
             product = compressed_rows(arch, FT, KP))
    coarse = matrix_level(compressed_rows(arch, FT, sparse(transpose(pattern(P))) * KP + UniformScaling(1.0)))
    level = (; level...,
             product_positions = product_positions(mesh, level.product, level.matrix, level.prolongation),
             coarse_positions = product_positions(mesh, coarse.matrix, level.restriction, level.product))
    coarsen_matrix!(mesh, coarse, level)
    levels, coarsest = aggregation_levels(mesh, coarse, coarse_modes, size(modes, 2), strength_threshold / 2, coarsest_size)
    return (level, levels...), coarsest
end

# Two translations and the rotation, zero at constrained components
function rigid_body_modes(mesh)
    x, y = on_architecture(CPU(), mesh.x), on_architecture(CPU(), mesh.y)
    free = .!vec(permutedims([on_architecture(CPU(), mesh.constrained_u) on_architecture(CPU(), mesh.constrained_v)]))
    x₀, x₁ = extrema(x)
    y₀, y₁ = extrema(y)
    L = max(x₁ - x₀, y₁ - y₀)
    modes = zeros(2length(x), 3)
    modes[1:2:end, 1] .= 1
    modes[2:2:end, 2] .= 1
    modes[1:2:end, 3] .= ((y₀ + y₁) / 2 .- y) ./ L
    modes[2:2:end, 3] .= (x .- (x₀ + x₁) / 2) ./ L
    return modes .* free
end

function smoothed_prolongation(K, modes, Nblock, strength_threshold)
    active = [any(!iszero, view(modes, Nblock * (n - 1) .+ (1:Nblock), :)) for n in 1:size(K, 1) ÷ Nblock]
    aggregates, Naggregates = aggregate(strong_couplings(K, Nblock, strength_threshold), active)
    T, coarse_modes = tentative_prolongation(aggregates, Naggregates, modes, Nblock)
    d = diag(K)
    ω = 4 / 3 / largest_eigenvalue(K, d)
    return dropzeros!(T - Diagonal(ω ./ d) * (K * T)), coarse_modes
end

# Couplings between nodes, each a block of `Nblock` unknowns, whose Frobenius norm exceeds the threshold
function strong_couplings(K, Nblock, strength_threshold)
    N = size(K, 1) ÷ Nblock
    rows, columns, values = findnz(K)
    squared_norms = sparse((rows .- 1) .÷ Nblock .+ 1, (columns .- 1) .÷ Nblock .+ 1, values .^ 2, N, N)
    d = diag(squared_norms)
    rows, columns, values = findnz(squared_norms)
    strong = [(n != m) & (a > 0) & (a ≥ strength_threshold^2 * sqrt(d[n] * d[m])) for (n, m, a) in zip(rows, columns, values)]
    return sparse(rows[strong], columns[strong], values[strong], N, N)
end

# Greedy aggregation: a node and its strong neighbours where none is taken, then leftover nodes to an adjacent
# aggregate, then what remains. Nodes without a free component stay in none (0).
function aggregate(couplings, active)
    neighbours(n) = view(rowvals(couplings), nzrange(couplings, n))
    aggregates = zeros(Int, length(active))
    Naggregates = 0
    for n in findall(active)
        (aggregates[n] == 0 && all(m -> aggregates[m] == 0, neighbours(n))) || continue
        Naggregates += 1
        aggregates[n] = Naggregates
        aggregates[neighbours(n)] .= Naggregates
    end
    seeded = copy(aggregates)
    for n in findall(active)
        aggregates[n] == 0 || continue
        k = findfirst(m -> seeded[m] > 0, neighbours(n))
        isnothing(k) || (aggregates[n] = seeded[neighbours(n)[k]])
    end
    for n in findall(active)
        aggregates[n] == 0 || continue
        Naggregates += 1
        aggregates[n] = Naggregates
        for m in neighbours(n)
            aggregates[m] == 0 && (aggregates[m] = Naggregates)
        end
    end
    return aggregates, Naggregates
end

# Modes orthonormalized on every aggregate by Gram–Schmidt; a mode that depends on the others gets an empty column.
function tentative_prolongation(aggregates, Naggregates, modes, Nblock)
    Nmodes = size(modes, 2)
    members = [Int[] for _ in 1:Naggregates]
    for (n, a) in enumerate(aggregates)
        a > 0 && append!(members[a], Nblock * (n - 1) .+ (1:Nblock))
    end
    rows, columns, values = Int[], Int[], Float64[]
    coarse_modes = zeros(Nmodes * Naggregates, Nmodes)
    for a in 1:Naggregates
        Q = modes[members[a], :]
        first_column = Nmodes * (a - 1)
        for k in 1:Nmodes
            qₖ = view(Q, :, k)
            original_norm = norm(qₖ)
            for l in 1:k-1
                r = sum(view(Q, :, l) .* qₖ)
                qₖ .-= r .* view(Q, :, l)
                coarse_modes[first_column + l, k] = r
            end
            r = norm(qₖ)
            independent = r > 1e-8 * original_norm
            qₖ .*= independent ? 1 / r : 0
            independent || continue
            coarse_modes[first_column + k, k] = r
            append!(rows, members[a])
            append!(columns, fill(first_column + k, length(members[a])))
            append!(values, qₖ)
        end
    end
    return sparse(rows, columns, values, size(modes, 1), Nmodes * Naggregates), coarse_modes
end

# Power iteration for the largest eigenvalue of `D⁻¹ K`
function largest_eigenvalue(K, d)
    x = sin.(1:size(K, 1))
    λ = norm(x)
    for _ in 1:20
        x = (K * (x ./ λ)) ./ d
        λ = norm(x)
    end
    return λ
end

#####
##### Matrices of the current coefficients
#####

function update_preconditioner!(P::TriangleMultigridPreconditioner, η̄H, β, args...)
    assemble_matrix!(first((P.levels..., P.coarsest)), η̄H, β)
    coarsen_matrices!(P.mesh, P.levels, P.coarsest)
    invert_matrix!(architecture(P.mesh), P.coarsest)
    return nothing
end

coarsen_matrices!(mesh, ::Tuple{}, coarsest) = nothing

function coarsen_matrices!(mesh, levels::Tuple, coarsest)
    coarser_levels = Base.tail(levels)
    coarsen_matrix!(mesh, first((coarser_levels..., coarsest)), first(levels))
    return coarsen_matrices!(mesh, coarser_levels, coarsest)
end

function assemble_matrix!(level, η̄H, β)
    mesh = β.mesh
    arch = architecture(mesh)
    launch!(arch, mesh, length(β), _assemble_matrix!, level.matrix, η̄H, β, level.element_positions, mesh)
    launch!(arch, mesh, length(level.x), _complete_rows!, level.row_sum, level.matrix)
    return nothing
end

function coarsen_matrix!(mesh, coarse, fine)
    arch = architecture(mesh)
    launch!(arch, mesh, length(fine.x), _multiply_matrices!, fine.product, fine.matrix, fine.prolongation, fine.product_positions)
    launch!(arch, mesh, length(coarse.x), _multiply_matrices!, coarse.matrix, fine.restriction, fine.product, fine.coarse_positions)
    launch!(arch, mesh, length(coarse.x), _complete_rows!, coarse.row_sum, coarse.matrix)
    return nothing
end

# A small diagonal shift keeps the factorization stable where floating ice without drag is free to move.
function invert_matrix!(arch, level)
    FT = eltype(level.inverse)
    K = Matrix(symmetric_host_matrix(level.matrix))
    K[diagind(K)] .*= 1 + sqrt(eps(FT))
    copyto!(level.inverse, on_architecture(arch, Matrix{FT}(inv(cholesky!(Symmetric(K))))))
    return nothing
end

# Position of a stored entry, by bisection of the sorted columns of its row
@inline function entry_position(A, row, column)
    low = @inbounds A.offsets[row]
    high = @inbounds A.offsets[row+1] - 1
    while low < high
        middle = (low + high) ÷ 2
        below = @inbounds A.columns[middle] < column
        low = ifelse(below, middle + 1, low)
        high = ifelse(below, high, middle)
    end
    return low
end

@kernel function _assemble_matrix!(K, η̄H, β, element_positions, mesh)
    n = @index(Global, Linear)
    FT = eltype(mesh.area)
    rowᵘ, rowᵛ = 2n - 1, 2n
    @inbounds begin
        row_length = K.offsets[rowᵛ] - K.offsets[rowᵘ]
        for position in K.offsets[rowᵘ]:K.offsets[rowᵛ+1]-1
            K.values[position] = zero(FT)
        end
        freeᵘ, freeᵛ = !mesh.constrained_u[n], !mesh.constrained_v[n]
        for position in mesh.node_element_offsets[n]:mesh.node_element_offsets[n+1]-1
            e = mesh.node_elements[position]
            i = mesh.node_local_index[position]
            bᵢ = mesh.∂φ∂x[i, e]
            cᵢ = mesh.∂φ∂y[i, e]
            η̄HA = η̄H.data[e] * mesh.area[e]
            for j in 1:3
                m = mesh.elements[j, e]
                bⱼ = mesh.∂φ∂x[j, e]
                cⱼ = mesh.∂φ∂y[j, e]
                freeᵘⱼ, freeᵛⱼ = !mesh.constrained_u[m], !mesh.constrained_v[m]
                # The u and v columns of a node are adjacent, and its u and v rows have the same columns.
                pᵘ = element_positions[j, position]
                pᵛ = pᵘ + row_length
                K.values[pᵘ]   += ifelse(freeᵘ & freeᵘⱼ, η̄HA * (4bⱼ * bᵢ + cⱼ * cᵢ), zero(FT))
                K.values[pᵘ+1] += ifelse(freeᵘ & freeᵛⱼ, η̄HA * (2cⱼ * bᵢ + bⱼ * cᵢ), zero(FT))
                K.values[pᵛ]   += ifelse(freeᵛ & freeᵘⱼ, η̄HA * (2bⱼ * cᵢ + cⱼ * bᵢ), zero(FT))
                K.values[pᵛ+1] += ifelse(freeᵛ & freeᵛⱼ, η̄HA * (4cⱼ * cᵢ + bⱼ * bᵢ), zero(FT))
            end
        end
        Aβ = mesh.node_area[n] * β.data[n]
        K.values[entry_position(K, rowᵘ, rowᵘ)] += ifelse(freeᵘ, Aβ, zero(FT))
        K.values[entry_position(K, rowᵛ, rowᵛ)] += ifelse(freeᵛ, Aβ, zero(FT))
    end
end

# Empty rows (constrained, ice-free or dependent modes) become identity rows.
@kernel function _complete_rows!(row_sum, K)
    row = @index(Global, Linear)
    s = zero(eltype(row_sum))
    @inbounds begin
        for position in K.offsets[row]:K.offsets[row+1]-1
            s += abs(K.values[position])
        end
        diagonal = entry_position(K, row, row)
        K.values[diagonal] = ifelse(iszero(s), one(s), K.values[diagonal])
        row_sum[row] = ifelse(iszero(s), one(s), s)
    end
end

# C = A B, for a `C` that stores every entry of the product, at the positions from `product_positions`
@kernel function _multiply_matrices!(C, A, B, product_positions)
    row = @index(Global, Linear)
    @inbounds begin
        for position in C.offsets[row]:C.offsets[row+1]-1
            C.values[position] = zero(eltype(C.values))
        end
        n = product_positions.row_offsets[row]
        for p in A.offsets[row]:A.offsets[row+1]-1
            k = A.columns[p]
            for q in B.offsets[k]:B.offsets[k+1]-1
                C.values[product_positions.positions[n]] += A.values[p] * B.values[q]
                n += 1
            end
        end
    end
end

#####
##### V-cycle
#####

function precondition!(z::VelocityVector, P::TriangleMultigridPreconditioner, r::VelocityVector, args...)
    mesh = P.mesh
    arch = architecture(mesh)
    finest = first((P.levels..., P.coarsest))
    launch!(arch, mesh, length(r.u), _interleave!, finest.b, r.u, r.v)
    aggregation_v_cycle!(mesh, P.levels, P.coarsest, P.smoothing_sweeps)
    launch!(arch, mesh, length(z.u), _separate!, z.u, z.v, finest.x)
    return nothing
end

function aggregation_v_cycle!(mesh, ::Tuple{}, coarsest, sweeps)
    launch!(architecture(mesh), mesh, length(coarsest.x), _multiply_dense!, coarsest.x, coarsest.inverse, coarsest.b)
    return nothing
end

function aggregation_v_cycle!(mesh, levels::Tuple, coarsest, sweeps)
    arch = architecture(mesh)
    level = first(levels)
    coarser_levels = Base.tail(levels)
    coarse = first((coarser_levels..., coarsest))
    level.x .= level.b ./ level.row_sum
    smooth_level!(mesh, level, sweeps - 1)
    launch!(arch, mesh, length(level.x), _residual!, level.q, level.b, level.matrix, level.x)
    launch!(arch, mesh, length(coarse.x), _multiply!, coarse.b, level.restriction, level.q)
    aggregation_v_cycle!(mesh, coarser_levels, coarsest, sweeps)
    launch!(arch, mesh, length(level.x), _add_product!, level.x, level.prolongation, coarse.x)
    smooth_level!(mesh, level, sweeps)
    return nothing
end

function smooth_level!(mesh, level, sweeps)
    arch = architecture(mesh)
    for _ in 1:sweeps
        launch!(arch, mesh, length(level.x), _residual!, level.q, level.b, level.matrix, level.x)
        level.x .+= level.q ./ level.row_sum
    end
    return nothing
end

@inline function row_product(row, A, x)
    s = zero(eltype(x))
    @inbounds for position in A.offsets[row]:A.offsets[row+1]-1
        s += A.values[position] * x[A.columns[position]]
    end
    return s
end

@kernel function _residual!(q, b, A, x)
    row = @index(Global, Linear)
    @inbounds q[row] = b[row] - row_product(row, A, x)
end

@kernel function _multiply!(y, A, x)
    row = @index(Global, Linear)
    @inbounds y[row] = row_product(row, A, x)
end

@kernel function _add_product!(y, A, x)
    row = @index(Global, Linear)
    @inbounds y[row] += row_product(row, A, x)
end

# `A` is symmetric, so its rows are read as contiguous columns.
@kernel function _multiply_dense!(y, A, x)
    row = @index(Global, Linear)
    s = zero(eltype(y))
    @inbounds for k in axes(A, 1)
        s += A[k, row] * x[k]
    end
    @inbounds y[row] = s
end

@kernel function _interleave!(x, u, v)
    n = @index(Global, Linear)
    @inbounds x[2n-1] = u.data[n]
    @inbounds x[2n] = v.data[n]
end

@kernel function _separate!(u, v, x)
    n = @index(Global, Linear)
    @inbounds u.data[n] = x[2n-1]
    @inbounds v.data[n] = x[2n]
end
