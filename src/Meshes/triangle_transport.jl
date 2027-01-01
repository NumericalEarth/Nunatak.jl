"""
$(TYPEDSIGNATURES)

Store in `G` the thickness tendency `-∇⋅(H u) + a - m - mᵍ` on the nodes of a `TriangleMesh`, with upwind fluxes
through the median-dual cells. The cell of node `i` holds a third of the area of each element
around it (`mesh.node_area`); inside an element its boundary towards node `j` runs from the midpoint of the edge
`ij` to the centroid, with outward normal times length `Aₑ (∇φⱼ - ∇φᵢ) / 3`. The flux through that segment is the
P1 velocity at the segment's midpoint times this normal, times the thickness of the node the ice leaves, or with a
`WENO` `advection` of an `IceSheetModel` the thickness reconstructed from that node at the segment. Each segment is
evaluated from both of its nodes with opposite signs, so volume is conserved exactly. Ice leaves through
`mesh.front_segments`, each node of a segment carrying the upwind outflow `H max(u⋅n̂, 0) ℓ / 2`; other edges on the
boundary of the mesh carry no flux.

`a` and `m` are `NodeField`s of the surface mass balance and the basal melt rate. With a nodal grounded fraction `φ`
the melt acts on the floating part only, `(1 - φ) m`. `mᵍ` is the grounded melt of the thermodynamics, or `nothing`.

```jldoctest
julia> using Oceananigans, Nunatak

julia> using Nunatak: compute_thickness_tendency!

julia> mesh = TriangleMesh(CPU(); x = [0.0, 1.0, 1.0, 0.0], y = [0.0, 0.0, 1.0, 1.0], elements = [1 1; 2 3; 3 4]);

julia> H, a, m, G = set!(NodeField(mesh), 1), NodeField(mesh), NodeField(mesh), NodeField(mesh);

julia> velocities = VelocityVector(mesh); set!(velocities.u, 1);

julia> interior(compute_thickness_tendency!(G, H, velocities, a, m)) # ice flowing in x piles up at the closed x = 1 side
4-element Vector{Float64}:
 -1.5
  3.0
  1.5
 -3.0
```
"""
function compute_thickness_tendency!(G::NodeField, H::NodeField, velocities, a::NodeField, m::NodeField, φ = nothing, mᵍ = nothing;
                                     advection = UpwindBiased(order = 1))
    mesh = H.mesh
    H̃ = reconstructed_thickness!(advection, H)
    arch = architecture(mesh)
    launch!(arch, mesh, length(mesh.x), _compute_triangle_thickness_tendency!, G, H̃, velocities.u, velocities.v, a, m, φ, mᵍ, mesh)
    launch!(arch, mesh, min(1, size(mesh.front_segments, 2)), _add_front_outflow!, G, H, velocities.u, velocities.v, -1, mesh)
    return G
end

# Upwind flux out of local node i of element e through the dual-cell segment towards local node j; k is the third node.
@inline function segment_outflow(i, j, k, e, H, u, v, mesh)
    @inbounds begin
        nᵢ = mesh.elements[i, e]
        nⱼ = mesh.elements[j, e]
        nₖ = mesh.elements[k, e]
        Sˣ = mesh.area[e] * (mesh.∂φ∂x[j, e] - mesh.∂φ∂x[i, e]) / 3
        Sʸ = mesh.area[e] * (mesh.∂φ∂y[j, e] - mesh.∂φ∂y[i, e]) / 3
        ũ = 5 * (u.data[nᵢ] + u.data[nⱼ]) / 12 + u.data[nₖ] / 6
        ṽ = 5 * (v.data[nᵢ] + v.data[nⱼ]) / 12 + v.data[nₖ] / 6
        q = Sˣ * ũ + Sʸ * ṽ
        return upwind_flux(q, nᵢ, nⱼ, H, mesh)
    end
end

@inline upwind_flux(q, nᵢ, nⱼ, H, mesh) = @inbounds q * ifelse(q > 0, H.data[nᵢ], H.data[nⱼ])

# Without a thickness, the volume leaving per unit thickness, which bounds the explicit time step.
@inline upwind_flux(q, nᵢ, nⱼ, ::Nothing, mesh) = max(q, zero(q))

@inline upwind_flux(q, nᵢ, nⱼ, H::ReconstructedThickness, mesh) =
    q * limited_thickness_at_face(ifelse(q > 0, nᵢ, nⱼ), ifelse(q > 0, nⱼ, nᵢ), H, mesh)

@inline function dual_cell_outflow(n, H, u, v, mesh)
    F = zero(eltype(mesh.area))
    @inbounds for position in mesh.node_element_offsets[n]:mesh.node_element_offsets[n+1]-1
        e = mesh.node_elements[position]
        i = mesh.node_local_index[position]
        j = mod1(i + 1, 3)
        k = mod1(i + 2, 3)
        F += segment_outflow(i, j, k, e, H, u, v, mesh) + segment_outflow(i, k, j, e, H, u, v, mesh)
    end
    return F
end

@kernel function _compute_triangle_thickness_tendency!(G, H, u, v, a, m, φ, mᵍ, mesh)
    n = @index(Global, Linear)
    @inbounds G.data[n] = - dual_cell_outflow(n, H, u, v, mesh) / mesh.node_area[n] + a.data[n] - nodal_melt(n, m, φ) - grounded_melt(n, 1, mᵍ)
end

# Neighbouring front segments share nodes, so one work item adds all of them.
@kernel function _add_front_outflow!(F, H, u, v, sign, mesh)
    @inbounds for f in axes(mesh.front_segments, 2)
        ℓ = mesh.front_lengths[f] / 2
        nx = mesh.front_normals[1, f]
        ny = mesh.front_normals[2, f]
        for k in 1:2
            n = mesh.front_segments[k, f]
            q = (u.data[n] * nx + v.data[n] * ny) * ℓ
            F.data[n] += sign * front_outflow(q, n, H) / mesh.node_area[n]
        end
    end
end

@inline front_outflow(q, n, H) = @inbounds max(q, zero(q)) * H.data[n]
@inline front_outflow(q, n, ::Nothing) = max(q, zero(q))

@inline nodal_melt(n, m, ::Nothing) = @inbounds m.data[n]
@inline nodal_melt(n, m, φ) = @inbounds (1 - φ.data[n]) * m.data[n]

"""
$(TYPEDSIGNATURES)

Shortest time for the upwind fluxes of `velocities` to empty a median-dual cell of `mesh`,
`minimum(node_area / Σ outflow per unit thickness)`, the stable step of a forward-Euler stage.
"""
function cell_advection_timescale(mesh::TriangleMesh, velocities)
    rate = NodeField(mesh)
    arch = architecture(mesh)
    launch!(arch, mesh, length(rate), _dual_cell_emptying_rate!, rate, velocities.u, velocities.v, mesh)
    launch!(arch, mesh, min(1, size(mesh.front_segments, 2)), _add_front_outflow!, rate, nothing, velocities.u, velocities.v, 1, mesh)
    return 1 / maximum(rate.data)
end

@kernel function _dual_cell_emptying_rate!(rate, u, v, mesh)
    n = @index(Global, Linear)
    @inbounds rate.data[n] = dual_cell_outflow(n, nothing, u, v, mesh) / mesh.node_area[n]
end
