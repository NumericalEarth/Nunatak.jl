# Oceananigans' third-order WENO at the faces between the dual cells of a mesh. The two stencils of the scheme need the
# differences H⁰ - H⁻ and H⁺ - H⁰ along a line of equally spaced points. On the edge from node n⁰ to n⁺ the point upwind
# of n⁰ is H⁻ = H⁺ - 2 ∇H⁰⋅(x⁺ - x⁰), with the nodal slope ∇H⁰, so the edge of the mesh needs no other treatment.
struct ThicknessReconstruction{S, F}
    scheme :: S
    ∂H∂x :: F
    ∂H∂y :: F
end

Adapt.adapt_structure(to, r::ThicknessReconstruction) = ThicknessReconstruction(adapt(to, r.scheme), adapt(to, r.∂H∂x), adapt(to, r.∂H∂y))
Base.summary(r::ThicknessReconstruction) = summary(r.scheme)

# The limiter of a bounded WENO is a cell-centered field, which is one value per node on a mesh.
CenterField(mesh::TriangleMesh) = NodeField(mesh)

mesh_advection(::Nothing, mesh) = nothing
mesh_advection(advection::UpwindBiased{1}, mesh) = advection
mesh_advection(advection::WENO{2}, mesh) = ThicknessReconstruction(materialize_advection(advection, mesh), NodeField(mesh), NodeField(mesh))
mesh_advection(advection, mesh) =
    throw(ArgumentError("the thickness on a TriangleMesh is advected by UpwindBiased(order = 1), WENO(order = 3) or nothing, got $(summary(advection))"))

# A nodal thickness with the slopes and the scheme that reconstruct it at the faces.
struct ReconstructedThickness{H, R}
    thickness :: H
    reconstruction :: R
end

Adapt.adapt_structure(to, H::ReconstructedThickness) = ReconstructedThickness(adapt(to, H.thickness), adapt(to, H.reconstruction))
Base.eltype(H::ReconstructedThickness) = eltype(H.thickness)
@inline Base.getindex(H::ReconstructedThickness, i, j, k) = @inbounds H.thickness[i, j, k]

reconstructed_thickness!(::UpwindBiased{1}, H) = H

function reconstructed_thickness!(reconstruction::ThicknessReconstruction, H)
    mesh = H.mesh
    compute_nodal_slopes!(reconstruction.∂H∂x, reconstruction.∂H∂y, H, mesh)
    H̃ = ReconstructedThickness(H, reconstruction)
    compute_thickness_limiter!(reconstruction.scheme, H̃, mesh)
    return H̃
end

function compute_nodal_slopes!(∂H∂x, ∂H∂y, H, mesh)
    launch!(architecture(mesh), mesh, length(H), _compute_nodal_slopes!, ∂H∂x, ∂H∂y, H, mesh)
    return nothing
end

# Area-weighted mean of the slopes of the elements around each node.
@kernel function _compute_nodal_slopes!(∂H∂x, ∂H∂y, H, mesh)
    n = @index(Global, Linear)
    Sˣ = Sʸ = zero(eltype(mesh.area))
    @inbounds begin
        for position in mesh.node_element_offsets[n]:mesh.node_element_offsets[n+1]-1
            e = mesh.node_elements[position]
            for l in 1:3
                Hₗ = H.data[mesh.elements[l, e]]
                Sˣ += mesh.area[e] * mesh.∂φ∂x[l, e] * Hₗ
                Sʸ += mesh.area[e] * mesh.∂φ∂y[l, e] * Hₗ
            end
        end
        ∂H∂x.data[n] = Sˣ / 3mesh.node_area[n]
        ∂H∂y.data[n] = Sʸ / 3mesh.node_area[n]
    end
end

compute_thickness_limiter!(scheme, H, mesh) = nothing

function compute_thickness_limiter!(scheme::BoundsPreservingWENO, H, mesh)
    θ = scheme.bounds.limiter
    launch!(architecture(mesh), mesh, length(θ), _compute_thickness_limiter!, θ, scheme, H, mesh)
    return nothing
end

@kernel function _compute_thickness_limiter!(θ, scheme, H, mesh)
    n = @index(Global, Linear)
    @inbounds θ.data[n] = bounds_preserving_limiter(n, 1, 1, mesh, scheme, H)
end

# Extrema over the faces of dual cell n. Together its faces take the share 2ω̂₁ of the ice, as in one direction of a grid,
# so the bounds hold while the outflow of a step is less than 2ω̂₁ of the cell.
@inline function reconstruction_extrema_x(n, j, k, mesh::TriangleMesh, scheme, H, m, M, ω̂₁)
    Hₙ = @inbounds H[n, 1, 1]
    @inbounds for position in mesh.node_element_offsets[n]:mesh.node_element_offsets[n+1]-1
        e = mesh.node_elements[position]
        i = mesh.node_local_index[position]
        for l in 1:2
            Ĥ = thickness_at_face(n, mesh.elements[mod1(i + l, 3), e], H, mesh)
            p̃ = (Hₙ - 2ω̂₁ * Ĥ) / (1 - 2ω̂₁)
            m = min(m, p̃, Ĥ)
            M = max(M, p̃, Ĥ)
        end
    end
    return m, M
end

@inline reconstruction_extrema_y(n, j, k, ::TriangleMesh, scheme, H, m, M, ω̂₁) = (m, M)
@inline reconstruction_extrema_z(n, j, k, ::TriangleMesh, scheme, H, m, M, ω̂₁) = (m, M)

# Thickness at the face between the dual cells of n⁰ and n⁺, reconstructed from the side of n⁰.
@inline function thickness_at_face(n⁰, n⁺, H, mesh)
    (; scheme, ∂H∂x, ∂H∂y) = H.reconstruction
    @inbounds begin
        H⁰ = H[n⁰, 1, 1]
        δ⁺ = H[n⁺, 1, 1] - H⁰
        δ⁻ = 2 * (∂H∂x.data[n⁰] * (mesh.x[n⁺] - mesh.x[n⁰]) + ∂H∂y.data[n⁰] * (mesh.y[n⁺] - mesh.y[n⁰])) - δ⁺
    end
    ω = biased_weno_weights((δ⁻, δ⁺), mesh, scheme)
    return weno_reconstruction(scheme, H⁰, (δ⁻, δ⁺), ω)
end

@inline limited_thickness_at_face(n⁰, n⁺, H, mesh) = limited_thickness(thickness_at_face(n⁰, n⁺, H, mesh), n⁰, H, H.reconstruction.scheme, mesh)

@inline limited_thickness(Ĥ, n, H, scheme, mesh) = Ĥ
@inline limited_thickness(Ĥ, n, H, scheme::BoundsPreservingWENO, mesh) = rescaled_reconstruction(Ĥ, n, 1, 1, mesh, scheme.bounds.limiter, H)
