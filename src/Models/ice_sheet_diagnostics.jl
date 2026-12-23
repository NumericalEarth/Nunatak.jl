#####
##### Scalar ice-sheet diagnostics (ISMIP6 lim, limnsw, iareagr, iareafl, tendligroundf, tendlicalvf)
#####

# Ice-covered fraction of a cell: `H / Hʳ` in a partial front cell, else 1 where there is ice.
@inline ice_area_fraction(i, j, k, H, Hʳ, ::Nothing) = @inbounds ifelse(H[i, j, k] > 0, one(eltype(H)), zero(eltype(H)))

@inline function ice_area_fraction(i, j, k, H, Hʳ, μ)
    a = @inbounds ifelse(Hʳ[i, j, k] > 0, min(H[i, j, k] / Hʳ[i, j, k], one(eltype(H))), ice_area_fraction(i, j, k, H, Hʳ, nothing))
    return ifelse(full_cell(i, j, k, μ), ice_area_fraction(i, j, k, H, Hʳ, nothing), a)
end

@inline cell_volume_integrand(i, j, k, grid, H) = @inbounds H[i, j, k] * Azᶜᶜᶜ(i, j, k, grid)

@inline function grounded_area_integrand(i, j, k, grid, H, Hʳ, μ, φ)
    a = ice_area_fraction(i, j, k, H, Hʳ, μ)
    return @inbounds a * φ[i, j, k] * Azᶜᶜᶜ(i, j, k, grid)
end

@inline function floating_area_integrand(i, j, k, grid, H, Hʳ, μ, φ)
    a = ice_area_fraction(i, j, k, H, Hʳ, μ)
    return @inbounds a * (1 - φ[i, j, k]) * Azᶜᶜᶜ(i, j, k, grid)
end

# The ice of a partial cell is `H / a` thick; only the part above the flotation thickness counts.
@inline function volume_above_flotation_integrand(i, j, k, grid, H, Hʳ, μ, b, ρw_ρᵢ)
    a = ice_area_fraction(i, j, k, H, Hʳ, μ)
    h = @inbounds H[i, j, k] / ifelse(a > 0, a, one(a))
    hᶠ = @inbounds ρw_ρᵢ * max(-b[i, j, k], zero(h))
    return a * max(h - hᶠ, zero(h)) * Azᶜᶜᶜ(i, j, k, grid)
end

@inline grounded_cell(i, j, k, grid, H, b, ρw_ρᵢ) = @inbounds (H[i, j, k] > 0) & (flotation(i, j, k, grid, H, b, ρw_ρᵢ) ≥ 0)
@inline floating_cell(i, j, k, grid, H, b, ρw_ρᵢ) = @inbounds (H[i, j, k] > 0) & (flotation(i, j, k, grid, H, b, ρw_ρᵢ) < 0)

# Upwind volume flux through a face, counted positive from a grounded cell into a floating one.
@inline function grounding_line_face_flux(U, Hᵐ, Hⁿ, gᵐ, fᵐ, gⁿ, fⁿ)
    Q = U * ifelse(U > 0, Hᵐ, Hⁿ)
    return ifelse(gᵐ & fⁿ, Q, ifelse(fᵐ & gⁿ, -Q, zero(Q)))
end

@inline function x_grounding_line_flux(i, j, k, grid, u, H, b, ρw_ρᵢ)
    U = @inbounds u[i, j, k] * Δyᶠᶜᶜ(i, j, k, grid)
    return @inbounds grounding_line_face_flux(U, H[i-1, j, k], H[i, j, k],
                                              grounded_cell(i-1, j, k, grid, H, b, ρw_ρᵢ), floating_cell(i-1, j, k, grid, H, b, ρw_ρᵢ),
                                              grounded_cell(i, j, k, grid, H, b, ρw_ρᵢ), floating_cell(i, j, k, grid, H, b, ρw_ρᵢ))
end

@inline function y_grounding_line_flux(i, j, k, grid, v, H, b, ρw_ρᵢ)
    V = @inbounds v[i, j, k] * Δxᶜᶠᶜ(i, j, k, grid)
    return @inbounds grounding_line_face_flux(V, H[i, j-1, k], H[i, j, k],
                                              grounded_cell(i, j-1, k, grid, H, b, ρw_ρᵢ), floating_cell(i, j-1, k, grid, H, b, ρw_ρᵢ),
                                              grounded_cell(i, j, k, grid, H, b, ρw_ρᵢ), floating_cell(i, j, k, grid, H, b, ρw_ρᵢ))
end

"""
$(TYPEDSIGNATURES)

Total ice volume `∫ H dA` (m³), ISMIP6 `lim` divided by the ice density.

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (4, 4), halo = (4, 4), x = (0, 4e3), y = (0, 4e3), topology = (Bounded, Bounded, Flat));

julia> model = IceSheetModel(grid; velocity_solver = nothing);

julia> set!(model; H = 100);

julia> ice_volume(model)
1.6e9
```
"""
function ice_volume(model)
    grid = model.grid
    return sum(KernelFunctionOperation{Center, Center, Nothing}(cell_volume_integrand, grid, model.geometry.H))
end

"""
$(TYPEDSIGNATURES)

Ice volume above flotation (m³), ISMIP6 `limnsw` divided by the ice density: the thickness in excess of
`ρw max(-b, 0) / ρᵢ`, integrated over the ice-covered area. Floating ice contributes nothing.

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (4, 4), halo = (4, 4), x = (0, 4e3), y = (0, 4e3), topology = (Bounded, Bounded, Flat));

julia> model = IceSheetModel(grid; velocity_solver = nothing, bed = (x, y) -> x < 2e3 ? 100 : -1000);

julia> set!(model; H = 500);

julia> volume_above_flotation(model)
4.0e9
```
"""
function volume_above_flotation(model)
    grid = model.grid
    geometry = model.geometry
    μ = front_mask(model.masking, geometry)
    ρw_ρᵢ = model.constants.ocean_density / model.constants.ice_density
    integrand = KernelFunctionOperation{Center, Center, Nothing}(volume_above_flotation_integrand, grid, geometry.H,
                                                                 geometry.front_thickness, μ, model.bed, ρw_ρᵢ)
    return sum(integrand)
end

"""
$(TYPEDSIGNATURES)

Grounded ice area (m²), ISMIP6 `iareagr`: the ice-covered area weighted by the grounded fraction `φ`.
Partial front cells count the fraction `H / Hʳ` of their area.

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (4, 4), halo = (4, 4), x = (0, 4e3), y = (0, 4e3), topology = (Bounded, Bounded, Flat));

julia> model = IceSheetModel(grid; velocity_solver = nothing, grounding = SubgridGroundedFraction(), bed = 100);

julia> set!(model; H = (x, y) -> x < 2e3 ? 500 : 0);

julia> grounded_area(model)
8.0e6
```
"""
function grounded_area(model)
    grid = model.grid
    geometry = model.geometry
    μ = front_mask(model.masking, geometry)
    integrand = KernelFunctionOperation{Center, Center, Nothing}(grounded_area_integrand, grid, geometry.H,
                                                                 geometry.front_thickness, μ, geometry.φ)
    return sum(integrand)
end

"""
$(TYPEDSIGNATURES)

Floating ice area (m²), ISMIP6 `iareafl`: the ice-covered area weighted by `1 - φ`.

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (4, 4), halo = (4, 4), x = (0, 4e3), y = (0, 4e3), topology = (Bounded, Bounded, Flat));

julia> model = IceSheetModel(grid; velocity_solver = nothing, grounding = SubgridGroundedFraction(), bed = -1000);

julia> set!(model; H = 100);

julia> floating_area(model)
1.6e7
```
"""
function floating_area(model)
    grid = model.grid
    geometry = model.geometry
    μ = front_mask(model.masking, geometry)
    integrand = KernelFunctionOperation{Center, Center, Nothing}(floating_area_integrand, grid, geometry.H,
                                                                 geometry.front_thickness, μ, geometry.φ)
    return sum(integrand)
end

"""
$(TYPEDSIGNATURES)

Volume flux across the grounding line (m³ s⁻¹), ISMIP6 `tendligroundf` divided by the ice density. A cell
with ice is grounded when its flotation function `H + ρw b / ρᵢ` is non-negative and floating otherwise; each face between a grounded and a floating cell
carries the upwind thickness times the depth-averaged velocity, positive from grounded to floating ice.

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (4, 4), halo = (4, 4), x = (0, 4e3), y = (0, 4e3), topology = (Bounded, Bounded, Flat));

julia> model = IceSheetModel(grid; velocity_solver = nothing, grounding = SubgridGroundedFraction(),
                             bed = (x, y) -> x < 2e3 ? 100 : -1000);

julia> set!(model; H = 500, u = 0.25);

julia> grounding_line_flux(model)
500000.0
```
"""
function grounding_line_flux(model)
    grid = model.grid
    H = model.geometry.H
    (; u, v) = model.velocities
    ρw_ρᵢ = model.constants.ocean_density / model.constants.ice_density
    Qˣ = KernelFunctionOperation{Face, Center, Nothing}(x_grounding_line_flux, grid, u, H, model.bed, ρw_ρᵢ)
    Qʸ = KernelFunctionOperation{Center, Face, Nothing}(y_grounding_line_flux, grid, v, H, model.bed, ρw_ρᵢ)
    return sum(Qˣ) + sum(Qʸ)
end

"""
$(TYPEDSIGNATURES)

Ice volume removed by calving since the start of the run (m³), the time integral of ISMIP6 `tendlicalvf`
divided by the ice density. Only a `PartialCellFront` with a calving law calves; otherwise this is zero.

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (4, 4), halo = (4, 4), x = (0, 4e3), y = (0, 4e3), topology = (Bounded, Bounded, Flat));

julia> model = IceSheetModel(grid; velocity_solver = nothing);

julia> calved_volume(model)
0.0
```
"""
calved_volume(model) = calved_volume(model.masking, model.grid)
calved_volume(masking, grid) = zero(grid)
calved_volume(front::PartialCellFront, grid) =
    sum(KernelFunctionOperation{Center, Center, Nothing}(cell_volume_integrand, grid, front.calved_thickness))
