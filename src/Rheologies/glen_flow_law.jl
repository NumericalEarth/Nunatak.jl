"""
$(TYPEDEF)

Glen's flow law `η = ½ A^(-1/n) ε̇ₑ^((1-n)/n)` with the regularized effective strain rate
`ε̇ₑ² = ... + ε̇₀²`. The rate factor `A` is a `Field` so that gradients with respect to it exist.

- `rate_factor`: rate factor `A` (Pa⁻ⁿ s⁻¹): a `Field` at `(Center, Center, Nothing)`, a `Field` on the σ grid, or an
  `ArrheniusRateFactor`
- `exponent`: flow-law exponent `n`
- `strain_rate_regularization`: strain-rate regularization `ε̇₀` (s⁻¹)
"""
struct GlenFlowLaw{A, FT}
    rate_factor :: A
    exponent :: FT
    strain_rate_regularization :: FT
end

"""
$(TYPEDSIGNATURES)

Build a `GlenFlowLaw` on `grid`. `rate_factor` is required and may be a number, an array,
a function `(x, y)`, a `Field`, a `CenterField` on the σ grid for a prescribed depth-varying `A`,
or an `ArrheniusRateFactor` for `A` that follows the enthalpy.

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (4, 4), x = (0, 1), y = (0, 1), topology = (Periodic, Periodic, Flat));

julia> rheology = GlenFlowLaw(grid; rate_factor = 1e-24);

julia> rheology.exponent
3.0
```
"""
function GlenFlowLaw(grid; rate_factor, exponent = 3, strain_rate_regularization = 1e-13)
    FT = eltype(grid)
    A = parameter_field(grid, rate_factor)
    return GlenFlowLaw(A, convert(FT, exponent), convert(FT, strain_rate_regularization))
end

parameter_field(grid, value::ArrheniusRateFactor, LX = Center, LY = Center) = value

Base.summary(r::GlenFlowLaw) = string("GlenFlowLaw(exponent = ", r.exponent, ")")

materialize_rheology(rheology, σgrid, thermodynamics) = rheology

function materialize_rheology(rheology::GlenFlowLaw, σgrid, thermodynamics)
    rate_factor = materialize_rate_factor(rheology.rate_factor, σgrid, thermodynamics)
    return GlenFlowLaw(rate_factor, rheology.exponent, rheology.strain_rate_regularization)
end

materialize_rate_factor(rate_factor, σgrid, thermodynamics) = rate_factor
materialize_rate_factor(rate_factor::ArrheniusRateFactor, σgrid, thermodynamics) = ArrheniusRateFactor(rate_factor.parameters, CenterField(σgrid))
materialize_rate_factor(::ArrheniusRateFactor, σgrid, ::Nothing) = throw(ArgumentError("ArrheniusRateFactor needs thermodynamics, e.g. EnthalpyThermodynamics"))

rate_factor_field(rate_factor) = rate_factor
rate_factor_field(rate_factor::ArrheniusRateFactor) = rate_factor.field

@inline strain_rate_power(ε̇ₑ², n) = ε̇ₑ²^((1 - n) / 2n)
@inline glen_viscosity(ε̇ₑ², A, n) = A^(-1 / n) * strain_rate_power(ε̇ₑ², n) / 2

struct UniformInDepth end
struct VaryingInDepth end

# Kernels receive plain arrays on the GPU, so the location of A is passed to them as a separate argument.
depth_structure(::Field{<:Any, <:Any, Nothing}) = UniformInDepth()
depth_structure(::Field) = VaryingInDepth()

@inline rate_factor(i, j, k, A, ::UniformInDepth) = @inbounds A[i, j, 1]
@inline rate_factor(i, j, k, A, ::VaryingInDepth) = @inbounds A[i, j, k]

"""
$(TYPEDSIGNATURES)

Compute the Glen viscosity `ησ = ½ A^(-1/n) (ε̇ₑ² + ε̇₀²)^((1-n)/2n)` on the σ grid from the
depth-averaged velocities `u`, `v`, whose halos must be filled. The membrane strain rate is
uniform in the column, so `ησ` varies with depth only through `A`. `walls` (`FreeSlipWalls()` or
`NoSlipWalls()`) sets the shear strain rate at the side walls; with the ice mask `μ` ice-free velocities are zero
and ice-front corners carry no shear.

```jldoctest
julia> using Oceananigans, Nunatak

julia> using Nunatak: compute_viscosity!

julia> grid = RectilinearGrid(size = (4, 4), x = (0, 1), y = (0, 1), topology = (Periodic, Periodic, Flat));

julia> σgrid = SigmaGrid(grid; Nσ = 3);

julia> ησ = CenterField(σgrid);

julia> u, v = XFaceField(grid), YFaceField(grid);

julia> compute_viscosity!(ησ, GlenFlowLaw(grid; rate_factor = 1, exponent = 1), u, v, FreeSlipWalls())

julia> ησ[1, 1, 1]
0.5
```
"""
function compute_viscosity!(ησ, rheology::GlenFlowLaw, u, v, walls, μ = nothing)
    grid = u.grid
    σgrid = ησ.grid
    A = rate_factor_field(rheology.rate_factor)
    n = rheology.exponent
    ε̇₀ = rheology.strain_rate_regularization
    launch!(architecture(grid), grid, :xy, _compute_viscosity!, ησ, u, v, walls, μ, A, depth_structure(A), n, ε̇₀, grid, size(σgrid, 3))
    return nothing
end

# The strain rate, and the viscosity if `A` allows it, are computed once per column.
@kernel function _compute_viscosity!(ησ, u, v, walls, μ, A, structure, n, ε̇₀, grid, Nσ)
    i, j = @index(Global, NTuple)
    ε̇ₑ² = effective_strain_rate²(i, j, 1, grid, u, v, walls, μ) + ε̇₀^2
    set_column_viscosity!(ησ, i, j, Nσ, ε̇ₑ², A, structure, n)
end

@inline function set_column_viscosity!(ησ, i, j, Nσ, ε̇ₑ², A, structure::UniformInDepth, n)
    η = glen_viscosity(ε̇ₑ², rate_factor(i, j, 1, A, structure), n)
    for k in 1:Nσ
        @inbounds ησ[i, j, k] = η
    end
    return nothing
end

@inline function set_column_viscosity!(ησ, i, j, Nσ, ε̇ₑ², A, structure::VaryingInDepth, n)
    ε̇ᵖ = strain_rate_power(ε̇ₑ², n)
    for k in 1:Nσ
        @inbounds ησ[i, j, k] = rate_factor(i, j, k, A, structure)^(-1 / n) * ε̇ᵖ / 2
    end
    return nothing
end

# Glen viscosity with the DIVA vertical shear, lagged one Picard iteration, added to the membrane strain rate
function compute_viscosity!(ησ, rheology::GlenFlowLaw, u, v, βᵇᵘ, βᵇᵛ, uᵇ, vᵇ, walls, μ = nothing)
    grid = u.grid
    σgrid = ησ.grid
    A = rate_factor_field(rheology.rate_factor)
    n = rheology.exponent
    ε̇₀ = rheology.strain_rate_regularization
    launch!(architecture(grid), σgrid, :xyz, _compute_shear_viscosity!, ησ, u, v, walls, μ, βᵇᵘ, βᵇᵛ, uᵇ, vᵇ, A, depth_structure(A), n, ε̇₀, grid, σgrid)
    return nothing
end

@inline basal_stress(i, j, k, grid, β, u) = @inbounds β[i, j, k] * u[i, j, k]

@kernel function _compute_shear_viscosity!(ησ, u, v, walls, μ, βᵇᵘ, βᵇᵛ, uᵇ, vᵇ, A, structure, n, ε̇₀, grid, σgrid)
    i, j, k = @index(Global, NTuple)
    ζ = znode(i, j, k, σgrid, Center(), Center(), Center())
    η⁻ = @inbounds ησ[i, j, k]
    η⁻ = ifelse(iszero(η⁻), typemax(η⁻), η⁻)
    ε̇xz = ℑxᶜᵃᵃ(i, j, 1, grid, basal_stress, βᵇᵘ, uᵇ) * (1 - ζ) / 2η⁻
    ε̇yz = ℑyᵃᶜᵃ(i, j, 1, grid, basal_stress, βᵇᵛ, vᵇ) * (1 - ζ) / 2η⁻
    ε̇ₑ² = effective_strain_rate²(i, j, 1, grid, u, v, walls, μ) + ε̇xz^2 + ε̇yz^2 + ε̇₀^2
    @inbounds ησ[i, j, k] = glen_viscosity(ε̇ₑ², rate_factor(i, j, k, A, structure), n)
end
