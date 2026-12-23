"""
$(TYPEDEF)

The penalty ``\\frac{λ}{2} \\int |∇θ|^2 \\, dA`` on the horizontal gradient of a two-dimensional control at
cell centers, summed over the cell faces between two cells inside the control's mask.

```jldoctest
julia> using Nunatak

julia> GradientPenalty(1e-3).λ
0.001
```
"""
struct GradientPenalty{FT}
    λ :: FT
end

@inline x_face_penalty(i, j, grid, θ, m) =
    ifelse(m[i, j, 1] * m[i-1, j, 1] > 0, δxᶠᶜᶜ(i, j, 1, grid, θ)^2 * Azᶠᶜᶜ(i, j, 1, grid) / Δxᶠᶜᶜ(i, j, 1, grid)^2, zero(grid))

@inline y_face_penalty(i, j, grid, θ, m) =
    ifelse(m[i, j, 1] * m[i, j-1, 1] > 0, δyᶜᶠᶜ(i, j, 1, grid, θ)^2 * Azᶜᶠᶜ(i, j, 1, grid) / Δyᶜᶠᶜ(i, j, 1, grid)^2, zero(grid))

@inline x_face_flux(i, j, grid, θ, m) =
    ifelse(m[i, j, 1] * m[i-1, j, 1] > 0, δxᶠᶜᶜ(i, j, 1, grid, θ) * Azᶠᶜᶜ(i, j, 1, grid) / Δxᶠᶜᶜ(i, j, 1, grid)^2, zero(grid))

@inline y_face_flux(i, j, grid, θ, m) =
    ifelse(m[i, j, 1] * m[i, j-1, 1] > 0, δyᶜᶠᶜ(i, j, 1, grid, θ) * Azᶜᶠᶜ(i, j, 1, grid) / Δyᶜᶠᶜ(i, j, 1, grid)^2, zero(grid))

# Each cell holds the penalty on its west and south faces, so every face counts once.
@kernel function _compute_gradient_penalty!(r, grid, θ, m, λ)
    i, j = @index(Global, NTuple)
    @inbounds r[i, j, 1] = λ * (x_face_penalty(i, j, grid, θ, m) + y_face_penalty(i, j, grid, θ, m)) / 2
end

@kernel function _add_gradient_penalty_gradient!(g, grid, θ, m, λ)
    i, j = @index(Global, NTuple)
    @inbounds g[i, j, 1] += λ * (x_face_flux(i, j, grid, θ, m) - x_face_flux(i+1, j, grid, θ, m) +
                                 y_face_flux(i, j, grid, θ, m) - y_face_flux(i, j+1, grid, θ, m))
end

regularize!(c, ::Nothing) = zero(eltype(c.θ))

function compute_gradient_penalty!(r, θ, mask, λ)
    grid = θ.grid
    launch!(architecture(grid), grid, :xy, _compute_gradient_penalty!, r, grid, θ, mask, λ)
    return nothing
end

function add_gradient_penalty_gradient!(g, θ, mask, λ)
    grid = θ.grid
    launch!(architecture(grid), grid, :xy, _add_gradient_penalty_gradient!, g, grid, θ, mask, λ)
    return nothing
end

function regularize!(c, penalty::GradientPenalty)
    λ = convert(eltype(c.θ.grid), penalty.λ)
    compute_gradient_penalty!(c.work, c.θ, c.mask, λ)
    add_gradient_penalty_gradient!(c.gradient, c.θ, c.mask, λ)
    return sum(interior(c.work))
end
