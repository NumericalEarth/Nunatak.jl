"""
$(TYPEDEF)

Depth-integrated stress balance. `shear = nothing` gives the shallow-shelf approximation (SSA);
`shear = DIVAShear()` adds vertical shear through the column integral `F₂` (DIVA). `side_walls` sets the
tangential velocity condition on `Bounded` walls, `FreeSlipWalls()` or `NoSlipWalls()`.
`maximum_surface_slope` caps the driving stress at a face to that of this surface slope, for coarse grids
where neighbouring cells can differ in surface height by kilometres; `nothing` applies no cap. Both share
one velocity operator that takes the depth-integrated viscosity `η̄H` and the effective drag
coefficient `β_eff = β / (1 + β F₂)`; SSA passes `F₂ = 0`.

- `shear`: vertical-shear component: `nothing` (SSA) or `DIVAShear()`
- `side_walls`: tangential condition on `Bounded` walls: `FreeSlipWalls()` or `NoSlipWalls()`
- `maximum_surface_slope`: largest surface slope in the driving stress, or `nothing`
"""
struct DepthIntegrated{S, W, M}
    shear :: S
    side_walls :: W
    maximum_surface_slope :: M
end

"""
$(TYPEDSIGNATURES)

```jldoctest
julia> using Nunatak

julia> DepthIntegrated(side_walls = NoSlipWalls(), maximum_surface_slope = 0.05)
DepthIntegrated{Nothing, NoSlipWalls, Float64}(nothing, NoSlipWalls(), 0.05)
```
"""
DepthIntegrated(; shear = nothing, side_walls = FreeSlipWalls(), maximum_surface_slope = nothing) =
    DepthIntegrated(shear, side_walls, maximum_surface_slope)

"""
$(TYPEDEF)

Tangential stress-free condition on `Bounded` walls: the shear strain rate vanishes at wall corners.
"""
struct FreeSlipWalls end

"""
$(TYPEDEF)

Tangential no-slip condition on `Bounded` walls: the velocity along the wall is zero at the wall, imposed
with a mirror ghost so the shear strain rate at a wall corner is the one-sided `u / (Δy / 2) / 2`. Here `Δy`
is the width of the cell next to the wall, which `Bounded` halos copy, so the condition holds on stretched grids.
"""
struct NoSlipWalls end

"""
$(TYPEDEF)

Vertical-shear component of the depth-integrated viscous approximation (Goldberg 2011;
Lipscomb et al. 2019): the viscosity includes the vertical shear driven by the basal stress, the
depth-averaged velocity feels the drag `β / (1 + β F₂)`, and the velocity profile is reconstructed from the
shear integral after each solve.
"""
struct DIVAShear end

const SSA  = DepthIntegrated{Nothing}
const DIVA = DepthIntegrated{<:DIVAShear}

Base.summary(::SSA) = "DepthIntegrated (SSA)"
Base.summary(::DIVA) = "DepthIntegrated (DIVA)"
