"""
$(TYPEDEF)

Calving law for a [`PartialCellFront`](@ref) that removes, in one step, all the ice of a marine front cell whose
ice is thinner than `thickness`.

- `thickness`: thickness below which a front cell calves (m)
"""
struct ThicknessThresholdCalving{FT}
    thickness :: FT
end

"""
$(TYPEDSIGNATURES)

Build a `ThicknessThresholdCalving` that calves front cells thinner than `thickness`.

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (4, 4), x = (0, 1), y = (0, 1), topology = (Bounded, Bounded, Flat));

julia> ThicknessThresholdCalving(grid; thickness = 200)
ThicknessThresholdCalving(thickness = 200.0)
```
"""
ThicknessThresholdCalving(grid::AbstractGrid; thickness) = ThicknessThresholdCalving(convert(eltype(grid), thickness))

"""
$(TYPEDEF)

Eigencalving law (Levermann et al., 2012, The Cryosphere 6, 273–286): the front retreats at
`c = K max(ε̇₁, 0) max(ε̇₂, 0)`, with `ε̇₁`, `ε̇₂` the principal horizontal strain rates.

- `coefficient`: proportionality constant `K` (m s)
"""
struct EigenCalving{FT}
    coefficient :: FT
end

"""
$(TYPEDSIGNATURES)

Build an `EigenCalving` law with proportionality constant `coefficient` (m s).

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (4, 4), x = (0, 1), y = (0, 1), topology = (Bounded, Bounded, Flat));

julia> EigenCalving(grid; coefficient = 1e17)
EigenCalving(coefficient = 1.0e17)
```
"""
EigenCalving(grid::AbstractGrid; coefficient) = EigenCalving(convert(eltype(grid), coefficient))

"""
$(TYPEDEF)

Von Mises calving law (Morlighem et al., 2016, Geophys. Res. Lett. 43, 2659–2666): the front retreats at
`c = |u| σ̃ / σᵐᵃˣ`, with the tensile von Mises stress `σ̃ = √3 B ε̃^(1/n)`,
`ε̃² = (max(ε̇₁, 0)² + max(ε̇₂, 0)²) / 2`, and `σᵐᵃˣ` blended between its grounded and floating values by the
grounded fraction.

- `stress_threshold`: stress threshold `σᵐᵃˣ` of grounded ice (Pa)
- `floating_stress_threshold`: stress threshold `σᵐᵃˣ` of floating ice (Pa)
"""
struct VonMisesCalving{FT}
    stress_threshold :: FT
    floating_stress_threshold :: FT
end

"""
$(TYPEDSIGNATURES)

Build a `VonMisesCalving` law with grounded threshold `stress_threshold` and floating threshold
`floating_stress_threshold` (Pa).

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (4, 4), x = (0, 1), y = (0, 1), topology = (Bounded, Bounded, Flat));

julia> VonMisesCalving(grid; stress_threshold = 1e6, floating_stress_threshold = 3e5)
VonMisesCalving(stress_threshold = 1.0e6, floating_stress_threshold = 300000.0)
```
"""
function VonMisesCalving(grid::AbstractGrid; stress_threshold, floating_stress_threshold = stress_threshold)
    FT = eltype(grid)
    return VonMisesCalving(convert(FT, stress_threshold), convert(FT, floating_stress_threshold))
end

"""
$(TYPEDEF)

Calving law that sets the velocity of the front (CalvingMIP, Experiments 2 and 4): floating front cells retreat at
`c = max(|u| - w, 0)`, with `|u|` the ice speed and `w` the prescribed front velocity, positive for advance. The front
holds still for `w = 0`. Grounded ice does not calve.

- `front_velocity`: front velocity `w` (m s⁻¹), a number or a function of time
"""
struct FrontVelocityCalving{W}
    front_velocity :: W
end

"""
$(TYPEDSIGNATURES)

Build a `FrontVelocityCalving` with front velocity `front_velocity` (m s⁻¹), a number or a function `w(t)` of time.

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (4, 4), x = (0, 1), y = (0, 1), topology = (Bounded, Bounded, Flat));

julia> FrontVelocityCalving(grid; front_velocity = 1e-5)
FrontVelocityCalving(front_velocity = 1.0e-5)
```
"""
FrontVelocityCalving(grid::AbstractGrid; front_velocity = 0) = FrontVelocityCalving(front_velocity_parameter(grid, front_velocity))

front_velocity_parameter(grid, w::Number) = convert(eltype(grid), w)
front_velocity_parameter(grid, w) = w

"""
$(TYPEDEF)

Calving law that removes, in one step, all the ice of a marine front cell outside the region where `extent` is
positive (CalvingMIP, Experiments 1, 3 and 4): the front cannot advance beyond `extent`.

- `extent`: region the ice may cover, positive inside, a `Field` at `(Center, Center, Nothing)`
"""
struct MaximumExtentCalving{E}
    extent :: E
end

"""
$(TYPEDSIGNATURES)

Build a `MaximumExtentCalving` that keeps the ice where `extent` (a number, function of `(x, y)` or `Field`) is
positive.

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (4, 4), x = (0, 1), y = (0, 1), topology = (Bounded, Bounded, Flat));

julia> MaximumExtentCalving(grid; extent = (x, y) -> x < 0.5)
MaximumExtentCalving()
```
"""
MaximumExtentCalving(grid::AbstractGrid; extent) = MaximumExtentCalving(parameter_field(grid, extent))

Adapt.adapt_structure(to, law::MaximumExtentCalving) = MaximumExtentCalving(adapt(to, law.extent))

Base.summary(law::ThicknessThresholdCalving) = string("ThicknessThresholdCalving(thickness = ", law.thickness, ")")
Base.summary(law::EigenCalving) = string("EigenCalving(coefficient = ", law.coefficient, ")")
Base.summary(law::VonMisesCalving) = string("VonMisesCalving(stress_threshold = ", law.stress_threshold,
                                            ", floating_stress_threshold = ", law.floating_stress_threshold, ")")
Base.summary(law::FrontVelocityCalving) = string("FrontVelocityCalving(front_velocity = ", law.front_velocity, ")")
Base.summary(::MaximumExtentCalving) = "MaximumExtentCalving()"

const CalvingLaw = Union{ThicknessThresholdCalving, EigenCalving, VonMisesCalving, FrontVelocityCalving, MaximumExtentCalving}

Base.show(io::IO, law::CalvingLaw) = print(io, summary(law))

#####
##### Calving rates of full cells
#####

# `ε̇₀` keeps the square root differentiable where the strain rate vanishes.
@inline function principal_strain_rates(i, j, k, grid, u, v, μ, walls, ε̇₀)
    ε̇xx = strain_rate_xx(i, j, k, grid, u, μ)
    ε̇yy = strain_rate_yy(i, j, k, grid, v, μ)
    ε̇xy = ℑxyᶜᶜᵃ(i, j, k, grid, strain_rate_xy, u, v, walls, μ)
    ε̄ = (ε̇xx + ε̇yy) / 2
    r = sqrt(((ε̇xx - ε̇yy) / 2)^2 + ε̇xy^2 + ε̇₀^2)
    return ε̄ + r, ε̄ - r
end

@inline function calving_rate(i, j, k, grid, law::EigenCalving, μ, u, v, η̄H, H, φ, walls, n, ε̇₀, t)
    ε̇₁, ε̇₂ = principal_strain_rates(i, j, k, grid, u, v, μ, walls, ε̇₀)
    return law.coefficient * max(ε̇₁, zero(grid)) * max(ε̇₂, zero(grid))
end

# `B` follows from the depth-averaged viscosity; `ε̃² (ε̃² + ε̇₀²)^((1 - 2n) / 2n)` is `ε̃^(1/n)`, smooth at `ε̃ = 0`.
@inline function calving_rate(i, j, k, grid, law::VonMisesCalving, μ, u, v, η̄H, H, φ, walls, n, ε̇₀, t)
    ε̇₁, ε̇₂ = principal_strain_rates(i, j, k, grid, u, v, μ, walls, ε̇₀)
    ε̃² = (max(ε̇₁, zero(grid))^2 + max(ε̇₂, zero(grid))^2) / 2
    ε̇ₑ² = effective_strain_rate²(i, j, k, grid, u, v, walls, μ) + ε̇₀^2
    @inbounds begin
        Hᵢ = H[i, j, k]
        η̄ = η̄H[i, j, k] / ifelse(Hᵢ > 0, Hᵢ, one(grid))
        σᵐᵃˣ = φ[i, j, k] * law.stress_threshold + (1 - φ[i, j, k]) * law.floating_stress_threshold
    end
    B = 2η̄ * ε̇ₑ²^((n - 1) / 2n)
    σ̃ = √3 * B * ε̃² * (ε̃² + ε̇₀^2)^((1 - 2n) / 2n)
    return front_flow_speed(i, j, k, grid, u, v, μ, ε̇₀) * σ̃ / σᵐᵃˣ
end

# The larger face speed along each axis: a cell that filled after the velocity solve has no velocity on its
# outer face, and the mean of its faces would halve its speed.
@inline front_flow_x(i, j, k, grid, u, μ) =
    max(abs(interior_u(i, j, k, grid, u, μ)), abs(interior_u(i+1, j, k, grid, u, μ)))
@inline front_flow_y(i, j, k, grid, v, μ) =
    max(abs(interior_v(i, j, k, grid, v, μ)), abs(interior_v(i, j+1, k, grid, v, μ)))

@inline function front_flow_speed(i, j, k, grid, u, v, μ, ε̇₀)
    ũ = front_flow_x(i, j, k, grid, u, μ)
    ṽ = front_flow_y(i, j, k, grid, v, μ)
    return sqrt(ũ^2 + ṽ^2 + (ε̇₀ * Δxᶜᶜᶜ(i, j, k, grid))^2)
end

@inline front_velocity(w::Number, t) = w
@inline front_velocity(w, t) = w(t)

@inline function calving_rate(i, j, k, grid, law::FrontVelocityCalving, μ, u, v, η̄H, H, φ, walls, n, ε̇₀, t)
    speed = front_flow_speed(i, j, k, grid, u, v, μ, ε̇₀)
    c = max(speed - front_velocity(law.front_velocity, t), zero(grid))
    return @inbounds (1 - φ[i, j, k]) * c
end

@inline neighbor_value(i, j, k, grid, μ, f, args...) =
    ifelse(full_neighbor(i, j, k, grid, μ), f(i, j, k, grid, args...), zero(grid))

@inline neighbor_count(i, j, k, grid, μ) = ifelse(full_neighbor(i, j, k, grid, μ), 1, 0)

# A partial cell has no stress balance of its own: it takes the mean of `f` over its full neighbors.
@inline function front_cell_value(i, j, k, grid, μ, f, args...)
    Σ = neighbor_value(i-1, j, k, grid, μ, f, args...) + neighbor_value(i+1, j, k, grid, μ, f, args...) +
        neighbor_value(i, j-1, k, grid, μ, f, args...) + neighbor_value(i, j+1, k, grid, μ, f, args...)
    n = neighbor_count(i-1, j, k, grid, μ) + neighbor_count(i+1, j, k, grid, μ) +
        neighbor_count(i, j-1, k, grid, μ) + neighbor_count(i, j+1, k, grid, μ)
    return ifelse(full_cell(i, j, k, μ), f(i, j, k, grid, args...), Σ / max(n, 1))
end

@inline front_calving_rate(i, j, k, grid, law, μ, args...) =
    front_cell_value(i, j, k, grid, μ, calving_rate, law, μ, args...)

#####
##### Fraction of a front cell removed in one step
#####

@inline retreat_fraction(i, j, k, grid, law::ThicknessThresholdCalving, Δt, ℓ, Hᶠ, μ, args...) =
    ifelse(Hᶠ < law.thickness, one(grid), zero(grid))

@inline retreat_fraction(i, j, k, grid, law::MaximumExtentCalving, Δt, ℓ, Hᶠ, μ, args...) =
    @inbounds ifelse(law.extent[i, j, k] > 0, zero(grid), one(grid))

# The front retreats by `c Δt` along each of its ocean faces, of total length `ℓ`.
@inline function retreat_fraction(i, j, k, grid, law, Δt, ℓ, Hᶠ, μ, args...)
    c = front_calving_rate(i, j, k, grid, law, μ, args...)
    return c * Δt * ℓ / Azᶜᶜᶜ(i, j, k, grid)
end

# Rate laws carry the retreat a front cell could not take to the ice behind it; removal laws do not.
@inline residual_retreat(law, r) = r
@inline residual_retreat(::Union{ThicknessThresholdCalving, MaximumExtentCalving}, r) = zero(r)

"""
$(TYPEDSIGNATURES)

Shortest time for a rate calving law to calve a front cell, `A / (c ℓ)`, which bounds the time step in
`cell_advection_timescale` so the front retreats less than a cell per step; infinite without one.
"""
calving_timescale(masking, model) = Inf
calving_timescale(front::PartialCellFront, model) = rate_calving_timescale(front.calving, model)

rate_calving_timescale(::Union{Nothing, ThicknessThresholdCalving, MaximumExtentCalving}, model) = Inf

function rate_calving_timescale(law, model)
    grid = model.grid
    rate = KernelFunctionOperation{Center, Center, Center}(front_retreat_fraction, grid, law, one(grid), front_retreat_arguments(model)...)
    return 1 / maximum(rate)
end
