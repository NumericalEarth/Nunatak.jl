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
