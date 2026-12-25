"""
$(TYPEDEF)

Ice-shelf basal melt that grows quadratically with the ocean thermal forcing, the ISMIP6 parameterisations of
Jourdain et al. (2020). Without `sectors` the melt is local (their Eq. 2),

    m = γ₀ (ρw cₚ / ρᵢ L)² max(TF + δT, 0)²,

and with `sectors` it is nonlocal (their Eq. 1),

    m = γ₀ (ρw cₚ / ρᵢ L)² (TF + δT) |⟨TF⟩ + δT|,

where `TF` is the thermal forcing at the ice base, `⟨TF⟩` its mean over the floating ice of the cell's sector,
weighted by cell area and floating fraction, and `δT` the temperature correction. The melt is in m s⁻¹ of ice.

Reference: Jourdain et al. (2020), https://doi.org/10.5194/tc-14-3111-2020

- `exchange_velocity`: exchange velocity `γ₀` (m s⁻¹)
- `temperature_correction`: temperature correction `δT` (K), a two-dimensional `Field`
- `sectors`: sector number of each cell, a two-dimensional `Field`, or `nothing` for the local parameterisation
- `Nsectors`: number of sectors
- `ocean_heat_capacity`: specific heat of sea water `cₚ` (J kg⁻¹ K⁻¹)
- `latent_heat_of_fusion`: latent heat of fusion of ice `L` (J kg⁻¹)
- `basal_thermal_forcing`: thermal forcing at the ice base (K)
- `sector_thermal_forcing`: sector mean of the thermal forcing at the ice base (K), or `nothing`
"""
struct QuadraticBasalMelt{FT, D, S, F, M}
    exchange_velocity :: FT
    temperature_correction :: D
    sectors :: S
    Nsectors :: Int
    ocean_heat_capacity :: FT
    latent_heat_of_fusion :: FT
    basal_thermal_forcing :: F
    sector_thermal_forcing :: M
end

"""
$(TYPEDSIGNATURES)

Build a `QuadraticBasalMelt` on the horizontal `grid`. `exchange_velocity` is `γ₀` in m s⁻¹; the medians
calibrated by Jourdain et al. (2020, Table 2) are 11 100 (local) and 14 500 (nonlocal) m yr⁻¹ for MeanAnt and
49 500 (local) and 159 000 (nonlocal) m yr⁻¹ for PIGL. `temperature_correction` and `sectors` are anything
`set!` accepts; sectors are numbered `1` to the largest value of `sectors`. The default constants are those of
their Table 1. Fill the model's melt rate with [`compute_basal_melt_rate!`](@ref).

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (4, 4), x = (0, 4e4), y = (0, 4e4), topology = (Bounded, Bounded, Flat));

julia> melt = QuadraticBasalMelt(grid; exchange_velocity = 11100 / (365 * 86400));

julia> melt.ocean_heat_capacity, melt.latent_heat_of_fusion, melt.Nsectors
(3974.0, 334000.0, 0)
```
"""
function QuadraticBasalMelt(grid;
                            exchange_velocity,
                            temperature_correction = 0,
                            sectors = nothing,
                            ocean_heat_capacity = 3974,
                            latent_heat_of_fusion = 3.34e5)
    FT = eltype(grid)
    δT = parameter_field(grid, temperature_correction)
    sectors = parameter_field(grid, sectors)
    Nsectors = number_of_sectors(sectors)
    basal_thermal_forcing = Field{Center, Center, Nothing}(grid)
    sector_thermal_forcing = sector_mean_field(grid, sectors)
    return QuadraticBasalMelt(convert(FT, exchange_velocity), δT, sectors, Nsectors, convert(FT, ocean_heat_capacity),
                              convert(FT, latent_heat_of_fusion), basal_thermal_forcing, sector_thermal_forcing)
end

number_of_sectors(::Nothing) = 0
number_of_sectors(sectors) = round(Int, maximum(sectors))

sector_mean_field(grid, ::Nothing) = nothing
sector_mean_field(grid, sectors) = Field{Center, Center, Nothing}(grid)

"""
$(TYPEDSIGNATURES)

Set `model.basal_melt_rate` from the `thermal_forcing` (K) of the ocean with the parameterisation `melt`. The
thermal forcing is either two-dimensional, already at the ice base, or three-dimensional on an ocean grid with the
model's horizontal size, in which case it is interpolated linearly in the vertical to the ice base `s - H` and held
constant above the top and below the bottom cell center. The melt is zero where there is no ice; the model applies
it to the floating fraction of each cell. Call it whenever the thermal forcing or the ice base changes, for example
in a callback.

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (4, 4), halo = (4, 4), x = (0, 4e3), y = (0, 4e3), topology = (Bounded, Bounded, Flat));

julia> model = IceSheetModel(grid; bed = -2000, grounding = SubgridGroundedFraction());

julia> set!(model, H = 500);

julia> melt = QuadraticBasalMelt(grid; exchange_velocity = 11100 / (365 * 86400));

julia> thermal_forcing = Field{Center, Center, Nothing}(grid); set!(thermal_forcing, 1);

julia> compute_basal_melt_rate!(model, melt, thermal_forcing);

julia> round(model.basal_melt_rate[1, 1, 1] * 365 * 86400, digits = 3)
1.971
```
"""
function compute_basal_melt_rate!(model, melt::QuadraticBasalMelt, thermal_forcing)
    grid = model.grid
    arch = architecture(grid)
    H, s = model.geometry.H, model.geometry.s
    TFᵇ = melt.basal_thermal_forcing
    launch!(arch, grid, :xy, _compute_basal_thermal_forcing!, TFᵇ, thermal_forcing, ocean_grid(thermal_forcing, grid), H, s)
    compute_sector_thermal_forcing!(melt.sector_thermal_forcing, melt, H, floating_melt_fraction(model.grounding, model.geometry))
    ρw_cₚ_ρᵢ_L = model.constants.ocean_density * melt.ocean_heat_capacity / (model.constants.ice_density * melt.latent_heat_of_fusion)
    γ = melt.exchange_velocity * ρw_cₚ_ρᵢ_L^2
    launch!(arch, grid, :xy, _compute_quadratic_basal_melt!, model.basal_melt_rate, TFᵇ, melt.sector_thermal_forcing,
            melt.temperature_correction, H, γ)
    fill_halo_regions!(model.basal_melt_rate)
    return nothing
end

ocean_grid(thermal_forcing::Field{<:Any, <:Any, Nothing}, grid) = nothing
function ocean_grid(thermal_forcing, grid)
    Nx, Ny, _ = size(grid)
    Nxᵒ, Nyᵒ, _ = size(thermal_forcing.grid)
    (Nxᵒ, Nyᵒ) == (Nx, Ny) || throw(ArgumentError("the thermal forcing has horizontal size ($Nxᵒ, $Nyᵒ), the ice sheet ($Nx, $Ny)"))
    return thermal_forcing.grid
end

@kernel function _compute_basal_thermal_forcing!(TFᵇ, TF, ocean_grid, H, s)
    i, j = @index(Global, NTuple)
    @inbounds TFᵇ[i, j, 1] = thermal_forcing_at_base(i, j, TF, ocean_grid, s[i, j, 1] - H[i, j, 1])
end

@inline thermal_forcing_at_base(i, j, TF, ::Nothing, zᵇ) = @inbounds TF[i, j, 1]

@inline function thermal_forcing_at_base(i, j, TF, grid, zᵇ)
    Nz = size(grid, 3)
    k⁻ = 1
    for k in 2:Nz-1
        k⁻ = ifelse(znode(i, j, k, grid, Center(), Center(), Center()) <= zᵇ, k, k⁻)
    end
    k⁺ = min(k⁻ + 1, Nz)
    z⁻ = znode(i, j, k⁻, grid, Center(), Center(), Center())
    z⁺ = znode(i, j, k⁺, grid, Center(), Center(), Center())
    Δz = z⁺ - z⁻
    w = ifelse(Δz > 0, clamp((zᵇ - z⁻) / ifelse(Δz > 0, Δz, one(Δz)), zero(zᵇ), one(zᵇ)), zero(zᵇ))
    return @inbounds (1 - w) * TF[i, j, k⁻] + w * TF[i, j, k⁺]
end

compute_sector_thermal_forcing!(::Nothing, melt, H, φ) = nothing

function compute_sector_thermal_forcing!(TFˢ, melt, H, φ)
    grid = H.grid
    arch = architecture(grid)
    weights = Field{Center, Center, Nothing}(grid)
    launch!(arch, grid, :xy, _compute_floating_area!, weights, grid, H, φ)
    sectors, TFᵇ = interior(melt.sectors), interior(melt.basal_thermal_forcing)
    w = interior(weights)
    for n in 1:melt.Nsectors
        in_sector = round.(sectors) .== n
        area = all_reduce(+, sum(w .* in_sector), arch)
        integral = all_reduce(+, sum(w .* TFᵇ .* in_sector), arch)
        mean = ifelse(area > 0, integral / ifelse(area > 0, area, one(area)), zero(area))
        interior(TFˢ) .= ifelse.(in_sector, mean, interior(TFˢ))
    end
    return nothing
end

@inline floating_fraction(i, j, φ::Nothing) = one(i)
@inline floating_fraction(i, j, φ) = @inbounds 1 - φ[i, j, 1]

@kernel function _compute_floating_area!(w, grid, H, φ)
    i, j = @index(Global, NTuple)
    @inbounds w[i, j, 1] = ifelse(H[i, j, 1] > 0, Azᶜᶜᶜ(i, j, 1, grid) * floating_fraction(i, j, φ), zero(eltype(w)))
end

@kernel function _compute_quadratic_basal_melt!(m, TFᵇ, TFˢ, δT, H, γ)
    i, j = @index(Global, NTuple)
    @inbounds begin
        TF = TFᵇ[i, j, 1] + δT[i, j, 1]
        m[i, j, 1] = ifelse(H[i, j, 1] > 0, γ * quadratic_thermal_forcing(i, j, TF, TFˢ, δT), zero(TF))
    end
end

@inline quadratic_thermal_forcing(i, j, TF, ::Nothing, δT) = max(TF, zero(TF))^2
@inline quadratic_thermal_forcing(i, j, TF, TFˢ, δT) = @inbounds TF * abs(TFˢ[i, j, 1] + δT[i, j, 1])
