"""
$(TYPEDSIGNATURES)

Compute the depth-integrated Glen viscosity `η̄H` of each element of a `TriangleMesh` from the nodal velocities
`u`, `v` and thickness `H`. The P1 strain rates are uniform in an element, `ε̇ₑ² = ε̇ₓₓ² + ε̇ᵧᵧ² + ε̇ₓₓ ε̇ᵧᵧ + ε̇ₓᵧ² + ε̇₀²`,
and `η̄H = η(ε̇ₑ², Ā) H̄` with `Ā` and `H̄` the element means of the nodal rate factor and thickness.

```jldoctest
julia> using Oceananigans, Nunatak

julia> using Nunatak: compute_element_viscosity!

julia> mesh = TriangleMesh(CPU(); x = [0.0, 1.0, 1.0, 0.0], y = [0.0, 0.0, 1.0, 1.0], elements = [1 1; 2 3; 3 4]);

julia> rheology = GlenFlowLaw(mesh; rate_factor = 1, exponent = 1);

julia> η̄H, H = ElementField(mesh), set!(NodeField(mesh), 4);

julia> u = VelocityVector(mesh);

julia> compute_element_viscosity!(η̄H, rheology, u.u, u.v, H)

julia> interior(η̄H) # ½ A⁻¹ H for a linear rheology
2-element Vector{Float64}:
 2.0
 2.0
```
"""
function compute_element_viscosity!(η̄H, rheology::GlenFlowLaw, u, v, H)
    mesh = H.mesh
    n = rheology.exponent
    ε̇₀ = rheology.strain_rate_regularization
    launch!(architecture(mesh), mesh, length(η̄H), _compute_element_viscosity!, η̄H, u, v, H, nodal_rate_factor(rheology.rate_factor), n, ε̇₀, mesh)
    return nothing
end

# A rate factor on the σ columns of a mesh acts through `(Σ Δζ Aₖ^(-1/n))^(-n)`, which gives the depth-averaged viscosity.
struct LayeredRateFactor{A, G}
    layers :: A
    σgrid :: G
end

Adapt.adapt_structure(to, A::LayeredRateFactor) = LayeredRateFactor(adapt(to, A.layers), adapt(to, A.σgrid))

nodal_rate_factor(A) = A
nodal_rate_factor(A::ArrheniusRateFactor) = LayeredRateFactor(A.field, A.field.grid)

@inline node_rate_factor(m, A, n) = @inbounds A.data[m]

@inline function node_rate_factor(m, A::LayeredRateFactor, n)
    B = zero(n)
    for k in 1:A.σgrid.Nz
        B += layer_thickness(k, A.σgrid) * @inbounds(A.layers[m, 1, k])^(-1 / n)
    end
    return B^(-n)
end

@kernel function _compute_element_viscosity!(η̄H, u, v, H, A, n, ε̇₀, mesh)
    e = @index(Global, Linear)
    FT = eltype(mesh.area)
    Ā = H̄ = zero(FT)
    @inbounds for i in 1:3
        m = mesh.elements[i, e]
        Ā += node_rate_factor(m, A, n) / 3
        H̄ += H.data[m] / 3
    end
    ε̇ₑ² = element_strain_rate_squared(e, u, v, mesh) + ε̇₀^2
    @inbounds η̄H.data[e] = glen_viscosity(ε̇ₑ², Ā, n) * H̄
end

# ε̇xx² + ε̇yy² + ε̇xx ε̇yy + ε̇xy² of the P1 velocities on element `e`.
@inline function element_strain_rate_squared(e, u, v, mesh)
    FT = eltype(mesh.area)
    ε̇xx = ε̇yy = ε̇xy = zero(FT)
    @inbounds for i in 1:3
        m = mesh.elements[i, e]
        uᵢ = u.data[m]
        vᵢ = v.data[m]
        ε̇xx += mesh.∂φ∂x[i, e] * uᵢ
        ε̇yy += mesh.∂φ∂y[i, e] * vᵢ
        ε̇xy += (mesh.∂φ∂y[i, e] * uᵢ + mesh.∂φ∂x[i, e] * vᵢ) / 2
    end
    return ε̇xx^2 + ε̇yy^2 + ε̇xx * ε̇yy + ε̇xy^2
end

function compute_nodal_basal_drag!(β, friction, u, v, φ, N)
    mesh = β.mesh
    launch!(architecture(mesh), mesh, length(β), _compute_nodal_basal_drag!, β, u, v, φ, N, friction)
    return nothing
end

compute_nodal_basal_drag!(β, ::Nothing, args...) = nothing

@kernel function _compute_nodal_basal_drag!(β, u, v, φ, N, friction)
    n = @index(Global, Linear)
    @inbounds begin
        U = sqrt(u.data[n]^2 + v.data[n]^2 + friction.velocity_regularization^2)
        β.data[n] = φ.data[n] * basal_drag(U, friction.coefficient.data[n], N.data[n], friction) + friction.minimum_drag
    end
end

function update_triangle_stress_balance_coefficients!(x, η̄H, β, H, rheology, friction, φ, N)
    compute_element_viscosity!(η̄H, rheology, x.u, x.v, H)
    compute_nodal_basal_drag!(β, friction, x.u, x.v, φ, N)
    return nothing
end

overwritten_coefficients(::typeof(update_triangle_stress_balance_coefficients!), η̄H, β, H, rheology, friction, args...) = (η̄H, β)
overwritten_coefficients(::typeof(update_triangle_stress_balance_coefficients!), η̄H, β, H, rheology, ::Nothing, args...) = (η̄H,)

"""
$(TYPEDSIGNATURES)

Compute the driving stress on a `TriangleMesh`, `τᵢ = -ρᵢ g ∫ H ∇s φᵢ dA`, integrated exactly for P1 `H` and `s`,
plus the ice-front force `∫ g (ρᵢ H² - ρw D²) / 2 n̂ φᵢ dl` on `mesh.front_segments`, with `D` the depth below sea level
and `n̂` the outward normal, by two-point Gauss quadrature along each segment. Constrained components get zero.

```jldoctest
julia> using Oceananigans, Nunatak

julia> using Nunatak: compute_driving_stress!

julia> mesh = TriangleMesh(CPU(); x = [0.0, 3.0, 3.0, 0.0], y = [0.0, 0.0, 2.0, 2.0], elements = [1 1; 2 3; 3 4],
                           constrained = (falses(4), falses(4)));

julia> H, s = set!(NodeField(mesh), 1), set!(NodeField(mesh), (x, y) -> 3y);

julia> τ = VelocityVector(mesh);

julia> compute_driving_stress!(τ, H, s, 1, 1, 1)

julia> interior(τ.v) # -∂s/∂y × node area
4-element Vector{Float64}:
 -6.0
 -3.0
 -6.0
 -3.0
```
"""
function compute_driving_stress!(τ, H::NodeField, s, ice_density, ocean_density, gravitational_acceleration)
    mesh = H.mesh
    FT = eltype(mesh)
    ρᵢ = convert(FT, ice_density)
    ρw = convert(FT, ocean_density)
    g = convert(FT, gravitational_acceleration)
    arch = architecture(mesh)
    launch!(arch, mesh, length(H), _compute_triangle_driving_stress!, τ.u, τ.v, H, s, ρᵢ, g, mesh)
    # Neighbouring front segments share nodes, so one work item adds all of them.
    launch!(arch, mesh, min(1, size(mesh.front_segments, 2)), _add_front_stress!, τ.u, τ.v, H, s, ρᵢ, ρw, g, mesh)
    return nothing
end

@kernel function _compute_triangle_driving_stress!(τu, τv, H, s, ρᵢ, g, mesh)
    n = @index(Global, Linear)
    FT = eltype(mesh.area)
    τᵘ = τᵛ = zero(FT)
    @inbounds for position in mesh.node_element_offsets[n]:mesh.node_element_offsets[n+1]-1
        e = mesh.node_elements[position]
        ∂s∂x = ∂s∂y = ΣH = zero(FT)
        for j in 1:3
            m = mesh.elements[j, e]
            ∂s∂x += mesh.∂φ∂x[j, e] * s.data[m]
            ∂s∂y += mesh.∂φ∂y[j, e] * s.data[m]
            ΣH += H.data[m]
        end
        ∫Hφ = mesh.area[e] * (H.data[n] + ΣH) / 12
        τᵘ -= ρᵢ * g * ∂s∂x * ∫Hφ
        τᵛ -= ρᵢ * g * ∂s∂y * ∫Hφ
    end
    @inbounds begin
        τu.data[n] = ifelse(mesh.constrained_u[n], zero(FT), τᵘ)
        τv.data[n] = ifelse(mesh.constrained_v[n], zero(FT), τᵛ)
    end
end

@inline function triangle_front_force(H, s, ρᵢ, ρw, g)
    D = clamp(H - s, zero(H), H)
    return g * (ρᵢ * H^2 - ρw * D^2) / 2
end

@kernel function _add_front_stress!(τu, τv, H, s, ρᵢ, ρw, g, mesh)
    FT = eltype(mesh.area)
    ξ₁ = (1 - 1 / sqrt(convert(FT, 3))) / 2
    @inbounds for f in axes(mesh.front_segments, 2)
        n₁ = mesh.front_segments[1, f]
        n₂ = mesh.front_segments[2, f]
        F₁ = F₂ = zero(FT)
        for ξ in (ξ₁, 1 - ξ₁)
            Hξ = (1 - ξ) * H.data[n₁] + ξ * H.data[n₂]
            sξ = (1 - ξ) * s.data[n₁] + ξ * s.data[n₂]
            F = triangle_front_force(Hξ, sξ, ρᵢ, ρw, g) * mesh.front_lengths[f] / 2
            F₁ += (1 - ξ) * F
            F₂ += ξ * F
        end
        nx = mesh.front_normals[1, f]
        ny = mesh.front_normals[2, f]
        τu.data[n₁] += ifelse(mesh.constrained_u[n₁], zero(FT), nx * F₁)
        τv.data[n₁] += ifelse(mesh.constrained_v[n₁], zero(FT), ny * F₁)
        τu.data[n₂] += ifelse(mesh.constrained_u[n₂], zero(FT), nx * F₂)
        τv.data[n₂] += ifelse(mesh.constrained_v[n₂], zero(FT), ny * F₂)
    end
end

ice_sheet_geometry(mesh::TriangleMesh) =
    (; H = NodeField(mesh), s = NodeField(mesh), b = NodeField(mesh), φ = NodeField(mesh), N = NodeField(mesh))

ice_sheet_auxiliary_fields(mesh::TriangleMesh) = (; η̄H = ElementField(mesh), β = NodeField(mesh), τ = VelocityVector(mesh))

function update_geometry!(geometry, constants, grounding = nothing, law = nothing, Hw = nothing)
    (; H, s, b, φ, N) = geometry
    mesh = H.mesh
    ρᵢ = constants.ice_density
    ρw = constants.ocean_density
    g = constants.gravitational_acceleration
    launch!(architecture(mesh), mesh, length(H), _update_triangle_geometry!, s, φ, N, H, b, ρᵢ, ρw, g, grounding, law, Hw, mesh)
    return nothing
end

@kernel function _update_triangle_geometry!(s, φ, N, H, b, ρᵢ, ρw, g, grounding, law, Hw, mesh)
    n = @index(Global, Linear)
    @inbounds begin
        Hₙ = H.data[n]
        bₙ = b.data[n]
        s.data[n] = max(bₙ + Hₙ, (1 - ρᵢ / ρw) * Hₙ)
        φ.data[n] = grounded_fraction(n, grounding, H, b, ρw / ρᵢ, mesh)
        Nᵒ = effective_pressure(n, grounding, H, b, ρᵢ, ρw, g, mesh)
        N.data[n] = effective_pressure(n, 1, ρᵢ * g * Hₙ, Nᵒ, Hw, law)
    end
end

@inline unclamped_effective_pressure(n, H, b, ρᵢ, ρw, g) = @inbounds ρᵢ * g * H.data[n] + ρw * g * min(b.data[n], zero(b.data[n]))

@inline effective_pressure(n, grounding, H, b, ρᵢ, ρw, g, mesh) = max(unclamped_effective_pressure(n, H, b, ρᵢ, ρw, g), zero(eltype(H.data)))

# A floating node takes the mean effective pressure over the grounded part of its median-dual cell, so it keeps the drag scaled by φ.
@inline function effective_pressure(n, ::SubgridGroundedFraction{false}, H, b, ρᵢ, ρw, g, mesh)
    Nᵢ = unclamped_effective_pressure(n, H, b, ρᵢ, ρw, g)
    ∫N = φA = zero(Nᵢ)
    @inbounds for position in mesh.node_element_offsets[n]:mesh.node_element_offsets[n+1]-1
        e = mesh.node_elements[position]
        i = mesh.node_local_index[position]
        Nⱼ = unclamped_effective_pressure(mesh.elements[mod1(i + 1, 3), e], H, b, ρᵢ, ρw, g)
        Nₖ = unclamped_effective_pressure(mesh.elements[mod1(i + 2, 3), e], H, b, ρᵢ, ρw, g)
        Nᶜ = (Nᵢ + Nⱼ + Nₖ) / 3
        ∫N += mesh.area[e] * (triangle_positive_mean(Nᵢ, (Nᵢ + Nⱼ) / 2, Nᶜ) + triangle_positive_mean(Nᵢ, Nᶜ, (Nᵢ + Nₖ) / 2)) / 6
        φA += mesh.area[e] * (triangle_grounded_fraction(Nᵢ, (Nᵢ + Nⱼ) / 2, Nᶜ) + triangle_grounded_fraction(Nᵢ, Nᶜ, (Nᵢ + Nₖ) / 2)) / 6
    end
    return ifelse(Nᵢ > 0, Nᵢ, ∫N / ifelse(φA > 0, φA, one(φA)))
end

# Mean of max(N, 0) over a triangle when N is linear between vertex values N₁, N₂, N₃.
@inline function triangle_positive_mean(N₁, N₂, N₃)
    a = min(N₁, N₂, N₃)
    c = max(N₁, N₂, N₃)
    b = N₁ + N₂ + N₃ - a - c
    one_positive = c^3 / (3 * nonzero((c - a) * (c - b)))
    one_negative = (a + b + c) / 3 - a^3 / (3 * nonzero((b - a) * (c - a)))
    mean = ifelse(b > 0, one_negative, one_positive)
    return ifelse(a >= 0, (a + b + c) / 3, ifelse(c <= 0, zero(a), mean))
end

@inline flotation(n, H, b, ρw_ρᵢ) = @inbounds H.data[n] + ρw_ρᵢ * b.data[n]

@inline function grounded_fraction(n, ::Nothing, H, b, ρw_ρᵢ, mesh)
    f = flotation(n, H, b, ρw_ρᵢ)
    return ifelse(f > 0, one(f), zero(f))
end

# Inside each element the dual cell of node n is two triangles (node, edge midpoint, centroid), each a sixth of the element.
@inline function grounded_fraction(n, ::SubgridGroundedFraction{false}, H, b, ρw_ρᵢ, mesh)
    fᵢ = flotation(n, H, b, ρw_ρᵢ)
    φA = zero(fᵢ)
    @inbounds for position in mesh.node_element_offsets[n]:mesh.node_element_offsets[n+1]-1
        e = mesh.node_elements[position]
        i = mesh.node_local_index[position]
        fⱼ = flotation(mesh.elements[mod1(i + 1, 3), e], H, b, ρw_ρᵢ)
        fₖ = flotation(mesh.elements[mod1(i + 2, 3), e], H, b, ρw_ρᵢ)
        fᶜ = (fᵢ + fⱼ + fₖ) / 3
        φᵉ = triangle_grounded_fraction(fᵢ, (fᵢ + fⱼ) / 2, fᶜ) + triangle_grounded_fraction(fᵢ, fᶜ, (fᵢ + fₖ) / 2)
        φA += mesh.area[e] * φᵉ / 6
    end
    return @inbounds φA / mesh.node_area[n]
end

"""
$(TYPEDSIGNATURES)

Solve the shallow-shelf stress balance on a `TriangleMesh` for the nodal velocity `x`, starting from its current value:
update the `geometry` from `H` and `b` with the `grounding` treatment of `update_geometry!`, compute the driving stress,
then run the Picard iterations of `solver`.
Constrained components of `x` are boundary data: they keep their value, so setting them before the solve prescribes
the velocity there (zero by default).
`geometry` and `auxiliary` come from `ice_sheet_geometry(mesh)` and `ice_sheet_auxiliary_fields(mesh)`; `friction` may be `nothing`.
Returns `x`.

```jldoctest
julia> using Oceananigans, Nunatak

julia> using Nunatak: ice_sheet_geometry, ice_sheet_auxiliary_fields

julia> L = 1e4; x = [0, L, L, 0, 2L, 2L]; y = [0, 0, L, L, 0, L];

julia> mesh = TriangleMesh(CPU(); x, y, elements = [1 1 2 2; 2 3 5 6; 3 4 6 3], front_segments = [5; 6;;],
                           constrained = ((x, y) -> x == 0, (x, y) -> y == 0 || y == L));

julia> geometry, auxiliary = ice_sheet_geometry(mesh), ice_sheet_auxiliary_fields(mesh);

julia> set!(geometry.H, 500); set!(geometry.b, -1000);

julia> rheology = GlenFlowLaw(mesh; rate_factor = 1e-15, exponent = 1);

julia> velocity = VelocityVector(mesh);

julia> solve_stress_balance!(velocity, StressBalanceSolver(mesh), geometry, auxiliary, rheology, nothing, IceSheetConstants(mesh));

julia> free = [2, 3, 5, 6];

julia> round.(interior(velocity.u)[free] ./ x[free] .* 1e10; digits = 6) # uniform strain rate of a free shelf (10⁻¹⁰ s⁻¹)
4-element Vector{Float64}:
 1.20454
 1.20454
 1.20454
 1.20454
```
"""
function solve_stress_balance!(x, solver::StressBalanceSolver, geometry, auxiliary, rheology, friction, constants;
                               grounding = nothing)
    (; H, s, φ, N) = geometry
    (; η̄H, β, τ) = auxiliary
    update_geometry!(geometry, constants, grounding)
    compute_driving_stress!(τ, H, s, constants.ice_density, constants.ocean_density, constants.gravitational_acceleration)
    # The identity rows of constrained components keep the prescribed velocity.
    τ.u.data .= ifelse.(H.mesh.constrained_u, x.u.data, τ.u.data)
    τ.v.data .= ifelse.(H.mesh.constrained_v, x.v.data, τ.v.data)
    coefficients = (η̄H, β, H, rheology, friction, φ, N)
    solver.iteration = picard_solve!(x, solver.picard, solver.linear_solver, update_triangle_stress_balance_coefficients!, τ, coefficients...)
    return x
end
