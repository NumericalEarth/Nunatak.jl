"""
$(TYPEDEF)

The parameter is the control itself.

```jldoctest
julia> using Nunatak

julia> IdentityTransform()(0.5)
0.5
```
"""
struct IdentityTransform end

"""
$(TYPEDEF)

The parameter is `reference * exp(θ)` for the control `θ`, so it stays positive whatever `θ` the optimizer tries.

```jldoctest
julia> using Nunatak

julia> transform = ExponentialTransform(3e6);

julia> transform(0.0)
3.0e6
```
"""
struct ExponentialTransform{FT}
    reference :: FT
end

@inline (::IdentityTransform)(θ) = θ
@inline (t::ExponentialTransform)(θ) = t.reference * exp(θ)

@inline inverse_transform(::IdentityTransform, p) = p
@inline inverse_transform(t::ExponentialTransform, p) = log(p / t.reference)

@inline transform_derivative(::IdentityTransform, θ) = one(θ)
@inline transform_derivative(t::ExponentialTransform, θ) = t(θ)

convert_transform(FT, t::IdentityTransform) = t
convert_transform(FT, t::ExponentialTransform) = ExponentialTransform(convert(FT, t.reference))
