"""
$(TYPEDSIGNATURES)

Compute the area-integrated driving stress `τ = -Az ρᵢ g H ∇s` at the velocity points,
the right-hand side of `ssa_operator!`. Wall faces, and faces that are ice free in the mask `μ` when
it is given, get zero. At calving fronts, faces with ice on one side only, `τ` is the net front force
`μ Δ ⋅ g (ρᵢ H² - ρw D²) / 2` of the ice cell, with `D` its depth below sea level; like the cell's stiffness,
it is scaled by the mask `μ`, so a cell that is nearly ice free is not pushed by the full front force.
When the bed `b` is given, a face whose flotation `f = H + ρw b / ρᵢ` changes sign between its two
centers is split at the interpolated grounding line `θ = f₁ / (f₁ - f₂)`, where the ice is at flotation
with surface `sᵍ = (1 - ρᵢ / ρw) Hᵍ`, and `τ = -Δ ρᵢ g [(H₁ + Hᵍ)(sᵍ - s₁) + (Hᵍ + H₂)(s₂ - sᵍ)] / 2`.
Where the ice base of one cell lies above the surface of the other, as at a rock wall beside an ice shelf, the lower
ice is not pushed: only the thickness of the upper cell enters `H`, and the face is not split.
Given a `maximum_surface_slope` `S`, both of these are clamped to `± Az ρᵢ g H S`; front forces are not.
`H`, `s`, `μ` and `b` need filled halos.

```jldoctest
julia> using Oceananigans, Nunatak

julia> using Nunatak: compute_driving_stress!

julia> using Oceananigans.BoundaryConditions: fill_halo_regions!

julia> grid = RectilinearGrid(size = (4, 4), x = (0, 1), y = (0, 1), topology = (Bounded, Bounded, Flat));

julia> H, s = CenterField(grid), CenterField(grid);

julia> set!(H, 1); set!(s, (x, y) -> x);

julia> τ = VelocityVector(grid);

julia> compute_driving_stress!(τ, H, s, 1, 1, 1)

julia> τ.u[2, 1, 1]
-0.0625

julia> b = CenterField(grid); set!(b, (x, y) -> -2x); set!(H, (x, y) -> 2 - 2x);

julia> set!(s, (x, y) -> max(2 - 4x, 1 - x)); fill_halo_regions!((H, s, b));

julia> compute_driving_stress!(τ, H, s, 1, 2, 1, nothing, b)

julia> τ.u[2, 1, 1]
0.33463541666666663

julia> compute_driving_stress!(τ, H, s, 1, 2, 1, nothing, b, 0.5)

julia> τ.u[2, 1, 1]
0.046875
```
"""
function compute_driving_stress!(τ, H, s, ice_density, ocean_density, gravitational_acceleration, μ = nothing, b = nothing,
                                 maximum_surface_slope = nothing)
    grid = H.grid
    FT = eltype(grid)
    ρᵢ = convert(FT, ice_density)
    ρw = convert(FT, ocean_density)
    g = convert(FT, gravitational_acceleration)
    S = convert_slope(FT, maximum_surface_slope)
    arch = architecture(grid)
    launch!(arch, grid, size(τ.u), _compute_x_driving_stress!, τ.u, H, s, μ, b, S, ρᵢ, ρw, g, grid)
    launch!(arch, grid, size(τ.v), _compute_y_driving_stress!, τ.v, H, s, μ, b, S, ρᵢ, ρw, g, grid)
    return nothing
end

convert_slope(FT, ::Nothing) = nothing
convert_slope(FT, S) = convert(FT, S)

@inline limit_stress(τ, τ¹, ::Nothing) = τ
@inline limit_stress(τ, τ¹, S) = clamp(τ, - τ¹ * S, τ¹ * S)

# Depth-integrated ice pressure minus ocean pressure on the submerged part D of a front cell (sea level at z = 0).
@inline function front_force(i, j, k, grid, H, s, μ, ρᵢ, ρw, g)
    Hᵢ = @inbounds H[i, j, k]
    D = clamp(Hᵢ - @inbounds(s[i, j, k]), zero(grid), Hᵢ)
    return @inbounds(μ[i, j, k]) * g * (ρᵢ * Hᵢ^2 - ρw * D^2) / 2
end

@inline has_ice(i, j, k, μ) = @inbounds μ[i, j, k] > 0

@inline function x_front_stress(i, j, k, grid, H, s, μ, ρᵢ, ρw, g)
    west_ice = has_ice(i-1, j, k, μ) & !has_ice(i, j, k, μ)
    east_ice = !has_ice(i-1, j, k, μ) & has_ice(i, j, k, μ)
    F = ifelse(west_ice, front_force(i-1, j, k, grid, H, s, μ, ρᵢ, ρw, g), zero(grid)) -
        ifelse(east_ice, front_force(i, j, k, grid, H, s, μ, ρᵢ, ρw, g), zero(grid))
    return west_ice | east_ice, Δyᶠᶜᶜ(i, j, k, grid) * F
end

@inline function y_front_stress(i, j, k, grid, H, s, μ, ρᵢ, ρw, g)
    south_ice = has_ice(i, j-1, k, μ) & !has_ice(i, j, k, μ)
    north_ice = !has_ice(i, j-1, k, μ) & has_ice(i, j, k, μ)
    F = ifelse(south_ice, front_force(i, j-1, k, grid, H, s, μ, ρᵢ, ρw, g), zero(grid)) -
        ifelse(north_ice, front_force(i, j, k, grid, H, s, μ, ρᵢ, ρw, g), zero(grid))
    return south_ice | north_ice, Δxᶜᶠᶜ(i, j, k, grid) * F
end

@inline x_front_stress(i, j, k, grid, H, s, ::Nothing, args...) = false, zero(grid)
@inline y_front_stress(i, j, k, grid, H, s, ::Nothing, args...) = false, zero(grid)

# Driving stress over a segment from center 1 to 2 split at the grounding line, per unit face width.
@inline function grounding_line_stress(H₁, H₂, s₁, s₂, b₁, b₂, ρᵢ, ρw, g)
    f₁ = H₁ + ρw / ρᵢ * b₁
    f₂ = H₂ + ρw / ρᵢ * b₂
    straddles = ((f₁ > 0) != (f₂ > 0)) & (H₁ > 0) & (H₂ > 0)
    θ = f₁ / ifelse(straddles, f₁ - f₂, one(f₁))
    Hᵍ = H₁ + θ * (H₂ - H₁)
    sᵍ = (1 - ρᵢ / ρw) * Hᵍ
    return straddles, - ρᵢ * g * ((H₁ + Hᵍ) * (sᵍ - s₁) + (Hᵍ + H₂) * (s₂ - sᵍ)) / 2
end

@inline function x_grounding_line_stress(i, j, k, grid, H, s, b, ρᵢ, ρw, g)
    straddles, τ = @inbounds grounding_line_stress(H[i-1, j, k], H[i, j, k], s[i-1, j, k], s[i, j, k],
                                                   b[i-1, j, k], b[i, j, k], ρᵢ, ρw, g)
    return straddles, Δyᶠᶜᶜ(i, j, k, grid) * τ
end

@inline function y_grounding_line_stress(i, j, k, grid, H, s, b, ρᵢ, ρw, g)
    straddles, τ = @inbounds grounding_line_stress(H[i, j-1, k], H[i, j, k], s[i, j-1, k], s[i, j, k],
                                                   b[i, j-1, k], b[i, j, k], ρᵢ, ρw, g)
    return straddles, Δxᶜᶠᶜ(i, j, k, grid) * τ
end

@inline x_grounding_line_stress(i, j, k, grid, H, s, ::Nothing, args...) = false, zero(grid)
@inline y_grounding_line_stress(i, j, k, grid, H, s, ::Nothing, args...) = false, zero(grid)

# Whether the ice of one cell rests above the surface of the other, and the mean thickness without the lower ice.
@inline function driving_thickness(H₁, H₂, s₁, s₂)
    first_above = s₁ - H₁ > s₂
    second_above = s₂ - H₂ > s₁
    H = (ifelse(second_above, zero(H₁), H₁) + ifelse(first_above, zero(H₂), H₂)) / 2
    return first_above | second_above, H
end

@kernel function _compute_x_driving_stress!(τu, H, s, μ, b, S, ρᵢ, ρw, g, grid)
    i, j, k = @index(Global, NTuple)
    wall = excludedᶠᶜᶜ(i, j, k, grid, μ)
    front, τᶠ = x_front_stress(i, j, k, grid, H, s, μ, ρᵢ, ρw, g)
    straddles, τᵍ = x_grounding_line_stress(i, j, k, grid, H, s, b, ρᵢ, ρw, g)
    step, Hᶠ = @inbounds driving_thickness(H[i-1, j, k], H[i, j, k], s[i-1, j, k], s[i, j, k])
    τ¹ = Azᶠᶜᶜ(i, j, k, grid) * ρᵢ * g * Hᶠ
    τ = limit_stress(ifelse(straddles & !step, τᵍ, - τ¹ * ∂xᶠᶜᶜ(i, j, k, grid, s)), τ¹, S)
    @inbounds τu[i, j, k] = ifelse(wall, zero(grid), ifelse(front, τᶠ, τ))
end

@kernel function _compute_y_driving_stress!(τv, H, s, μ, b, S, ρᵢ, ρw, g, grid)
    i, j, k = @index(Global, NTuple)
    wall = excludedᶜᶠᶜ(i, j, k, grid, μ)
    front, τᶠ = y_front_stress(i, j, k, grid, H, s, μ, ρᵢ, ρw, g)
    straddles, τᵍ = y_grounding_line_stress(i, j, k, grid, H, s, b, ρᵢ, ρw, g)
    step, Hᶠ = @inbounds driving_thickness(H[i, j-1, k], H[i, j, k], s[i, j-1, k], s[i, j, k])
    τ¹ = Azᶜᶠᶜ(i, j, k, grid) * ρᵢ * g * Hᶠ
    τ = limit_stress(ifelse(straddles & !step, τᵍ, - τ¹ * ∂yᶜᶠᶜ(i, j, k, grid, s)), τ¹, S)
    @inbounds τv[i, j, k] = ifelse(wall, zero(grid), ifelse(front, τᶠ, τ))
end
