# The σ columns of a mesh: column `n` along x is node `n`, so the grid column kernels serve the mesh unchanged.
function SigmaGrid(mesh::TriangleMesh; Nσ = 10, bed_refinement = 2)
    return RectilinearGrid(architecture(mesh), eltype(mesh); size = (length(mesh.x), Nσ), halo = (1, 1),
                           x = (0, 1), z = sigma_faces(Nσ; bed_refinement), topology = (Bounded, Flat, Bounded))
end

surface_field(mesh::TriangleMesh) = NodeField(mesh)
transport_fields(mesh::TriangleMesh) = (; front_outflow = NodeField(mesh))

# The mesh seen by the column transport, with the volume leaving each node through the front per unit thickness and area.
struct MeshColumns{M, F}
    mesh :: M
    front_outflow :: F
end

Adapt.adapt_structure(to, columns::MeshColumns) = MeshColumns(adapt(to, columns.mesh), adapt(to, columns.front_outflow))

transport_grid(model::TriangleIceSheetModel, thermodynamics) = MeshColumns(model.grid, thermodynamics.state.front_outflow)

# A function of (x, y, ζ) on the mesh, evaluated on the σ columns, whose x ∈ (0, 1) counts the nodes and whose y is Flat.
struct NodeColumnFunction{F, V} <: Function
    func :: F
    x :: V
    y :: V
end

function (f::NodeColumnFunction)(xσ, ζ)
    n = clamp(ceil(Int, xσ * length(f.x)), 1, length(f.x))
    return @inbounds f.func(f.x[n], f.y[n], ζ)
end

column_value(mesh::TriangleMesh, value::Function) =
    NodeColumnFunction(value, on_architecture(CPU(), mesh.x), on_architecture(CPU(), mesh.y))

basal_drag(model::TriangleIceSheetModel) = (model.auxiliary.β, nothing)
layer_velocities(model::TriangleIceSheetModel) = (model.velocities.u, model.velocities.v)
basal_velocities(model::TriangleIceSheetModel) = (model.velocities.u, model.velocities.v)

function step_thermodynamics!(model::TriangleIceSheetModel, thermodynamics, Δt)
    compute_front_outflow!(thermodynamics.state.front_outflow, model.velocities)
    compute_strain_heating!(thermodynamics.state.Φ, model, model.stress_balance)
    advance_enthalpy!(model, thermodynamics, Δt)
    return nothing
end

function compute_front_outflow!(rate, velocities)
    mesh = rate.mesh
    fill!(rate.data, 0)
    launch!(architecture(mesh), mesh, min(1, size(mesh.front_segments, 2)), _add_front_outflow!, rate, nothing,
            velocities.u, velocities.v, 1, mesh)
    return nothing
end

# Friction heat τᵇ⋅uᵇ = β |u|² of the nodal drag.
@inline frictional_heating(i, j, β, ::Nothing, u, v) = @inbounds β[i, j, 1] * (u[i, j, 1]^2 + v[i, j, 1]^2)

# Enthalpy of layer k carried by the upwind thickness flux through the median-dual cells.
struct LayerEnthalpy{H, E}
    thickness :: H
    enthalpy :: E
    layer :: Int
end

@inline function upwind_flux(q, nᵢ, nⱼ, c::LayerEnthalpy)
    H, E, k = c.thickness, c.enthalpy, c.layer
    return @inbounds q * ifelse(q > 0, H.data[nᵢ] * E[nᵢ, 1, k], H.data[nⱼ] * E[nⱼ, 1, k])
end

# Ice leaving through the front carries the enthalpy of its node.
@inline function volume_flux_divergence(i, j, k, columns::MeshColumns, u, v, H)
    (; mesh, front_outflow) = columns
    return @inbounds dual_cell_outflow(i, H, u, v, mesh) / mesh.node_area[i] + front_outflow.data[i] * H.data[i]
end

@inline function enthalpy_flux_divergence(i, j, k, columns::MeshColumns, u, v, H, E)
    (; mesh, front_outflow) = columns
    return @inbounds dual_cell_outflow(i, LayerEnthalpy(H, E, k), u, v, mesh) / mesh.node_area[i] +
                     front_outflow.data[i] * H.data[i] * E[i, 1, k]
end

# The mesh thickness always evolves, so the layer mass balance uses the change it had since the last energy step.
@inline layer_thickness_tendency(i, j, columns::MeshColumns, σgrid, ::Nothing, H, Hⁿ, uσ, vσ, a, m, φ, mᵍ, parameters, Δt) =
    (column_thickness(i, j, H, parameters) - column_thickness(i, j, Hⁿ, parameters)) / Δt

compute_strain_heating!(Φ, model::TriangleIceSheetModel, ::SSA) = compute_mesh_membrane_heating!(Φ, model, model.rheology)

compute_mesh_membrane_heating!(Φ, model, rheology) = (fill!(parent(Φ), 0); return nothing)

# Membrane heating 4 η ε̇ₑ² of each element, shared by its nodes in proportion to their part of its area.
function compute_mesh_membrane_heating!(Φ, model, rheology::GlenFlowLaw)
    mesh = model.grid
    (; u, v) = model.velocities
    A = rate_factor_field(rheology.rate_factor)
    launch!(architecture(mesh), model.σgrid, :xyz, _compute_mesh_membrane_heating!, Φ, u, v, A,
            rheology.exponent, rheology.strain_rate_regularization, mesh)
    return nothing
end

@kernel function _compute_mesh_membrane_heating!(Φ, u, v, A, n, ε̇₀, mesh)
    i, j, k = @index(Global, NTuple)
    FT = eltype(mesh.area)
    heat = zero(FT)
    @inbounds for position in mesh.node_element_offsets[i]:mesh.node_element_offsets[i+1]-1
        e = mesh.node_elements[position]
        Ā = zero(FT)
        for l in 1:3
            Ā += A[mesh.elements[l, e], 1, k] / 3
        end
        ε̇ₑ² = element_strain_rate_squared(e, u, v, mesh)
        heat += mesh.area[e] / 3 * 4 * glen_viscosity(ε̇ₑ² + ε̇₀^2, Ā, n) * ε̇ₑ²
    end
    @inbounds Φ[i, j, k] = heat / mesh.node_area[i]
end
