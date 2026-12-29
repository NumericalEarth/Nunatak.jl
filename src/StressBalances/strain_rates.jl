# Wall velocities, and ice-free ones when the stiffness `η̄H` is given, are not unknowns, so strain rates see them as zero.
@inline inactiveᶠᶜᶜ(i, j, k, grid, η̄H = nothing) = peripheral_node(i, j, k, grid, Face(), Center(), Center()) | ice_freeᶠᶜᶜ(i, j, k, grid, η̄H)
@inline inactiveᶜᶠᶜ(i, j, k, grid, η̄H = nothing) = peripheral_node(i, j, k, grid, Center(), Face(), Center()) | ice_freeᶜᶠᶜ(i, j, k, grid, η̄H)

# Normal velocities on `Open` sides are boundary values set by the halo fill: they enter the strain rates but are not unknowns.
@inline open_boundary(i, N, ::TwoSided{Open, Open}) = (i == 1) | (i == N + 1)
@inline open_boundary(i, N, ::TwoSided{Open}) = i == 1
@inline open_boundary(i, N, ::TwoSided{<:Any, Open}) = i == N + 1
@inline open_boundary(i, N, topology) = false

@inline open_faceᶠᶜᶜ(i, j, k, grid) = open_boundary(i, grid.Nx, topology(grid, 1)())
@inline open_faceᶜᶠᶜ(i, j, k, grid) = open_boundary(j, grid.Ny, topology(grid, 2)())

@inline excludedᶠᶜᶜ(i, j, k, grid, η̄H = nothing) = inactiveᶠᶜᶜ(i, j, k, grid, η̄H) | open_faceᶠᶜᶜ(i, j, k, grid)
@inline excludedᶜᶠᶜ(i, j, k, grid, η̄H = nothing) = inactiveᶜᶠᶜ(i, j, k, grid, η̄H) | open_faceᶜᶠᶜ(i, j, k, grid)

@inline interior_u(i, j, k, grid, u, η̄H = nothing) = @inbounds ifelse(inactiveᶠᶜᶜ(i, j, k, grid, η̄H), zero(grid), u[i, j, k])
@inline interior_v(i, j, k, grid, v, η̄H = nothing) = @inbounds ifelse(inactiveᶜᶠᶜ(i, j, k, grid, η̄H), zero(grid), v[i, j, k])

@inline strain_rate_xx(i, j, k, grid, u, v, args...) = ∂xᶜᶜᶜ(i, j, k, grid, interior_u, u, args...)
@inline strain_rate_yy(i, j, k, grid, u, v, args...) = ∂yᶜᶜᶜ(i, j, k, grid, interior_v, v, args...)
@inline shear_gradient(i, j, k, grid, u, v, args...) = ∂yᶠᶠᶜ(i, j, k, grid, interior_u, u, args...) + ∂xᶠᶠᶜ(i, j, k, grid, interior_v, v, args...)

# On curved orthogonal grids the strain rates carry the curvature of the grid lines, in the divergence, tension and
# shear form of the ClimaSeaIce elasto-visco-plastic rheology.
@inline Δy_u(i, j, k, grid, u, args...) = Δyᶠᶜᶜ(i, j, k, grid) * interior_u(i, j, k, grid, u, args...)
@inline Δx_v(i, j, k, grid, v, args...) = Δxᶜᶠᶜ(i, j, k, grid) * interior_v(i, j, k, grid, v, args...)
@inline u_over_Δy(i, j, k, grid, u, args...) = interior_u(i, j, k, grid, u, args...) / Δyᶠᶜᶜ(i, j, k, grid)
@inline v_over_Δx(i, j, k, grid, v, args...) = interior_v(i, j, k, grid, v, args...) / Δxᶜᶠᶜ(i, j, k, grid)
@inline u_over_Δx(i, j, k, grid, u, args...) = interior_u(i, j, k, grid, u, args...) / Δxᶠᶜᶜ(i, j, k, grid)
@inline v_over_Δy(i, j, k, grid, v, args...) = interior_v(i, j, k, grid, v, args...) / Δyᶜᶠᶜ(i, j, k, grid)

@inline strain_rate_divergence(i, j, k, grid, u, v, args...) =
    (δxᶜᵃᵃ(i, j, k, grid, Δy_u, u, args...) + δyᵃᶜᵃ(i, j, k, grid, Δx_v, v, args...)) / Azᶜᶜᶜ(i, j, k, grid)

@inline strain_rate_tension(i, j, k, grid, u, v, args...) =
    (Δyᶜᶜᶜ(i, j, k, grid)^2 * δxᶜᵃᵃ(i, j, k, grid, u_over_Δy, u, args...) -
     Δxᶜᶜᶜ(i, j, k, grid)^2 * δyᵃᶜᵃ(i, j, k, grid, v_over_Δx, v, args...)) / Azᶜᶜᶜ(i, j, k, grid)

@inline strain_rate_xx(i, j, k, grid::OrthogonalSphericalShellGrid, u, v, args...) =
    (strain_rate_divergence(i, j, k, grid, u, v, args...) + strain_rate_tension(i, j, k, grid, u, v, args...)) / 2

@inline strain_rate_yy(i, j, k, grid::OrthogonalSphericalShellGrid, u, v, args...) =
    (strain_rate_divergence(i, j, k, grid, u, v, args...) - strain_rate_tension(i, j, k, grid, u, v, args...)) / 2

@inline shear_gradient(i, j, k, grid::OrthogonalSphericalShellGrid, u, v, args...) =
    (Δxᶠᶠᶜ(i, j, k, grid)^2 * δyᵃᶠᵃ(i, j, k, grid, u_over_Δx, u, args...) +
     Δyᶠᶠᶜ(i, j, k, grid)^2 * δxᶠᵃᵃ(i, j, k, grid, v_over_Δy, v, args...)) / Azᶠᶠᶜ(i, j, k, grid)

# With a zero velocity behind the wall, a mirror ghost doubles the corner shear; free slip removes it.
@inline wall_shear_factor(::FreeSlipWalls, grid) = zero(grid)
@inline wall_shear_factor(::NoSlipWalls, grid) = 2 * one(grid)

# The velocity beyond an ice front is not an unknown, so front corners carry no shear and the front is free slip.
@inline front_corner(i, j, k, grid, ::Nothing = nothing) = false
@inline front_corner(i, j, k, grid, μ) = @inbounds iszero(μ[i-1, j-1, k]) | iszero(μ[i, j-1, k]) | iszero(μ[i-1, j, k]) | iszero(μ[i, j, k])

@inline function strain_rate_xy(i, j, k, grid, u, v, walls, args...)
    ε̇xy = shear_gradient(i, j, k, grid, u, v, args...) / 2
    ε̇xy = ifelse(front_corner(i, j, k, grid, args...), zero(grid), ε̇xy)
    return ifelse(peripheral_node(i, j, k, grid, Face(), Face(), Center()), wall_shear_factor(walls, grid) * ε̇xy, ε̇xy)
end

@inline strain_rate_xy²(i, j, k, grid, u, v, walls, args...) = strain_rate_xy(i, j, k, grid, u, v, walls, args...)^2

@inline function effective_strain_rate²(i, j, k, grid, u, v, walls, args...)
    ε̇xx = strain_rate_xx(i, j, k, grid, u, v, args...)
    ε̇yy = strain_rate_yy(i, j, k, grid, u, v, args...)
    ε̇xy² = ℑxyᶜᶜᵃ(i, j, k, grid, strain_rate_xy², u, v, walls, args...)
    return ε̇xx^2 + ε̇yy^2 + ε̇xx * ε̇yy + ε̇xy²
end
