"""
$(TYPEDEF)

The misfit ``\\frac{1}{2} \\sum (s - s^o)^2 / σ^2`` between a model field `s = state(model)` and observations
`sᵒ` with uncertainty `σ`, summed over the cells of `s`. Observations that are `NaN` and cells where `σ` is
infinite do not count. At the noise level the misfit is about half the number of observations.

```jldoctest
julia> using Nunatak

julia> misfit = FieldMisfit(model -> model.velocities.u, zeros(9, 8); uncertainty = 10);

julia> misfit.uncertainty
10
```
"""
struct FieldMisfit{S, O, U}
    state :: S
    observations :: O
    uncertainty :: U
end

"""
$(TYPEDSIGNATURES)

Compare `state(model)` with `observations`, anything `set!` takes on that field's location. `uncertainty` is a
number or, like the observations, a field, an array or a function.
"""
FieldMisfit(state, observations; uncertainty = 1) = FieldMisfit(state, observations, uncertainty)

struct BoundMisfit{S, F}
    state :: S
    observations :: F
    weight :: F
end

function bind_to_model(misfit::FieldMisfit, model)
    s = misfit.state(model)
    sᵒ = similar(s)
    set!(sᵒ, misfit.observations)
    σ = similar(s)
    set!(σ, misfit.uncertainty)

    weight = similar(s)
    observed = isfinite.(interior(sᵒ)) .& isfinite.(interior(σ))
    interior(weight) .= ifelse.(observed, 1 ./ interior(σ) .^ 2, 0)
    interior(sᵒ) .= ifelse.(observed, interior(sᵒ), 0)

    return BoundMisfit(misfit.state, sᵒ, weight)
end

function misfit(m::BoundMisfit, model)
    s, sᵒ, w = interior(m.state(model)), interior(m.observations), interior(m.weight)
    return sum(w .* (s .- sᵒ) .^ 2) / 2
end

number_of_observations(m::BoundMisfit) = count(>(0), interior(m.weight))
