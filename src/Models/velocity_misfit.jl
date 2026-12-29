"""
$(TYPEDSIGNATURES)

The misfits of the depth-averaged velocities `u` and `v` of an `IceSheetModel` to observations `uᵒ` and `vᵒ`
on the velocity faces, as two [`FieldMisfit`](@ref)s. `uncertainty` is one value for both components or a
tuple `(σᵘ, σᵛ)`.

```jldoctest
julia> using Nunatak

julia> misfits = VelocityMisfit(zeros(9, 8), zeros(8, 9); uncertainty = (10, 20));

julia> last(misfits).uncertainty
20
```
"""
function VelocityMisfit(uᵒ, vᵒ; uncertainty = 1)
    σᵘ, σᵛ = velocity_uncertainties(uncertainty)
    return (FieldMisfit(model -> model.velocities.u, uᵒ; uncertainty = σᵘ),
            FieldMisfit(model -> model.velocities.v, vᵒ; uncertainty = σᵛ))
end

velocity_uncertainties(σ) = (σ, σ)
velocity_uncertainties(σ::Tuple) = σ

"""
$(TYPEDSIGNATURES)

Observed velocities on the faces of `grid`, along the grid lines, from map components `uˣ` and `uʸ` given at
the `Nx × Ny` cell centres. A face's direction is the line between its two neighbouring cell centres, so on a
curved grid, whose `λ` and `φ` hold map `x` and `y`, the components rotate with the grid. Faces on the
domain edge are `NaN`. Returns `(uᵒ, vᵒ)` for [`VelocityMisfit`](@ref).

```jldoctest
julia> using Nunatak, Oceananigans

julia> grid = RectilinearGrid(size = (3, 2), x = (0, 3), y = (0, 2), topology = (Bounded, Bounded, Flat));

julia> uᵒ, vᵒ = grid_aligned_velocities(grid, ones(3, 2), zeros(3, 2));

julia> uᵒ
4×2 Matrix{Float64}:
 NaN    NaN
   1.0    1.0
   1.0    1.0
 NaN    NaN
```
"""
function grid_aligned_velocities(grid, uˣ, uʸ)
    cpu_grid = on_architecture(CPU(), grid)
    Nx, Ny = size(cpu_grid, 1), size(cpu_grid, 2)
    FT = eltype(cpu_grid)
    uᵒ = fill(convert(FT, NaN), Nx + 1, Ny)
    vᵒ = fill(convert(FT, NaN), Nx, Ny + 1)
    for j in 1:Ny, i in 2:Nx
        uᵒ[i, j] = face_component(cpu_grid, uˣ, uʸ, (i - 1, j), (i, j))
    end
    for j in 2:Ny, i in 1:Nx
        vᵒ[i, j] = face_component(cpu_grid, uˣ, uʸ, (i, j - 1), (i, j))
    end
    return uᵒ, vᵒ
end

# The mean map velocity of two cell centres projected on the unit vector from the first to the second.
function face_component(grid, uˣ, uʸ, (i₁, j₁), (i₂, j₂))
    x₁, y₁ = map_position(i₁, j₁, grid)
    x₂, y₂ = map_position(i₂, j₂, grid)
    d = hypot(x₂ - x₁, y₂ - y₁)
    ū = (uˣ[i₁, j₁] + uˣ[i₂, j₂]) / 2
    v̄ = (uʸ[i₁, j₁] + uʸ[i₂, j₂]) / 2
    return (ū * (x₂ - x₁) + v̄ * (y₂ - y₁)) / d
end

map_position(i, j, grid) = (xnode(i, j, 1, grid, Center(), Center(), Center()), ynode(i, j, 1, grid, Center(), Center(), Center()))
map_position(i, j, grid::OrthogonalSphericalShellGrid) = (λnode(i, j, 1, grid, Center(), Center(), Center()), φnode(i, j, 1, grid, Center(), Center(), Center()))
