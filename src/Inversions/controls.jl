"""
$(TYPEDEF)

A parameter field of a model that an [`InverseProblem`](@ref) adjusts. `parameter` is a function that returns
the field from the model, such as `model -> model.friction.coefficient`. The same function finds the field's
gradient in the shadow model that an AD tool fills. The optimizer works on a control field `θ` that maps to the
parameter through `transform`. Cells where `mask` is zero keep their value and are left out of the control
vector. `regularization` penalizes `θ`, for example with a [`GradientPenalty`](@ref).

```jldoctest
julia> using Nunatak

julia> control = Control(model -> model.friction.coefficient; transform = ExponentialTransform(3e6),
                         regularization = GradientPenalty(1e-3));

julia> summary(control)
"Control(ExponentialTransform{Float64}, GradientPenalty{Float64})"
```
"""
struct Control{P, T, M, R}
    parameter :: P
    transform :: T
    mask :: M
    regularization :: R
end

"""
$(TYPEDSIGNATURES)

Build a [`Control`](@ref) of the field that `parameter(model)` returns. `mask` is `nothing` (every cell), or
anything `set!` takes: a `Field`, an array or a function of the coordinates.
"""
Control(parameter; transform = IdentityTransform(), mask = nothing, regularization = nothing) =
    Control(parameter, transform, mask, regularization)

Base.summary(c::Control) = string("Control(", typeof(c.transform), ", ", typeof(c.regularization), ")")

# A control bound to a model, with its control field θ, mask, gradient and the cells in the control vector.
struct BoundControl{P, T, F, R, I}
    parameter :: P
    transform :: T
    θ :: F
    mask :: F
    gradient :: F
    regularization :: R
    work :: F
    indices :: I
end

function bind_to_model(control::Control, model)
    p = control.parameter(model)
    FT = eltype(p)
    transform = convert_transform(FT, control.transform)

    mask = similar(p)
    set_mask!(mask, control.mask)
    fill_halo_regions!(mask)

    θ = similar(p)
    parent(θ) .= inverse_transform.(Ref(transform), parent(p))
    fill_halo_regions!(θ)

    gradient = similar(p)
    fill!(gradient, 0)
    work = similar(p)
    fill!(work, 0)

    indices = findall(>(0), vec(on_architecture(CPU(), interior(mask))))

    return BoundControl(control.parameter, transform, θ, mask, gradient, control.regularization, work, indices)
end

set_mask!(mask, ::Nothing) = fill!(mask, 1)
set_mask!(mask, value) = set!(mask, value)

Base.length(c::BoundControl) = length(c.indices)

function set_control!(c::BoundControl, model, θ)
    θᶜ = copy(on_architecture(CPU(), interior(c.θ)))
    vec(θᶜ)[c.indices] .= θ
    set!(c.θ, θᶜ)
    fill_halo_regions!(c.θ)

    p = c.parameter(model)
    parent(p) .= ifelse.(parent(c.mask) .> 0, c.transform.(parent(c.θ)), parent(p))
    return nothing
end

control_values(c::BoundControl) = vec(on_architecture(CPU(), interior(c.θ)))[c.indices]

# ∂J/∂θ = T'(θ) ∂J/∂p inside the mask.
function chain_rule!(c::BoundControl, ∂J∂p)
    g, θ, m = interior(c.gradient), interior(c.θ), interior(c.mask)
    g .= ifelse.(m .> 0, transform_derivative.(Ref(c.transform), θ) .* interior(∂J∂p), 0)
    return nothing
end

gather_gradient(c::BoundControl) = vec(on_architecture(CPU(), interior(c.gradient)))[c.indices]
