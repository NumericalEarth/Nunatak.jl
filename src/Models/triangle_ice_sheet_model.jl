const TriangleIceSheetModel = IceSheetModel{<:Any, <:Any, <:TriangleMesh}

"""
$(TYPEDSIGNATURES)

Build a shallow-shelf `IceSheetModel` on a `TriangleMesh`. The thickness `H`, the bed, the surface mass balance,
the basal melt rate and the velocities `u`, `v` are `NodeField`s. With a `rheology` the velocities are solved on the
mesh in `update_state!` by a `StressBalanceSolver`; pass `velocity_solver = nothing` to keep them fixed.
Constrained velocity components keep the values they are set to. The thickness is stepped by the split Runge-Kutta
time stepper with the upwind fluxes of `compute_thickness_tendency!`, and clipped at zero. Ice leaves through the
front segments of the mesh; the rest of its boundary is closed.

`advection` is `UpwindBiased(order = 1)` by default. `WENO(order = 3, bounds = (0.0, 1e5))` reconstructs the thickness at
the faces of the median-dual cells and is much less diffusive; the bounds keep it between 0 and 100 km. `advection =
nothing` keeps the thickness fixed.

With `grounding = SubgridGroundedFraction()` the nodal grounded fraction `φ` of `update_geometry!` is the grounded
part of each median-dual cell, which scales the basal drag by `φ` and the basal melt by `1 - φ`. With
`grounding = nothing` `φ` is a 0/1 flotation flag and the melt acts everywhere.

With `thermodynamics = EnthalpyThermodynamics(mesh)` every node carries a σ column of `Nσ` layers, and the enthalpy
is carried between the median-dual cells by the depth-averaged velocity and leaves through the front with the ice.
`set!(model; T)` takes the temperature as a function of `(x, y, ζ)` on the nodes. With
`GlenFlowLaw(mesh; rate_factor = ArrheniusRateFactor(mesh))` the rate factor follows the enthalpy of every layer, and
the viscosity of the depth-averaged flow uses `(Σ Δζ Aₖ^(-1/n))^(-n)` on each node. The ice masks and calving of the grid model
are not available on a mesh yet.

```jldoctest
julia> using Oceananigans, Nunatak

julia> L = 1e4; x = [0, L, L, 0, 2L, 2L]; y = [0, 0, L, L, 0, L];

julia> mesh = TriangleMesh(CPU(); x, y, elements = [1 1 2 2; 2 3 5 6; 3 4 6 3], front_segments = [5; 6;;],
                           constrained = ((x, y) -> x == 0, (x, y) -> y == 0 || y == L));

julia> model = IceSheetModel(mesh; rheology = GlenFlowLaw(mesh; rate_factor = 1e-15, exponent = 1), bed = -1000);

julia> set!(model; H = 500)

julia> time_step!(model, 1e6)

julia> summary(model)
"IceSheetModel{CPU, TriangleMesh}(time = 11.574 days, iteration = 1)"
```
"""
function IceSheetModel(mesh::TriangleMesh;
                       Nσ = 10,
                       bed_refinement = 2,
                       clock = Clock{Float64}(; time = 0, kernel_time_type = eltype(mesh)),
                       constants = IceSheetConstants(mesh),
                       rheology = nothing,
                       friction = nothing,
                       bed = 0,
                       surface_mass_balance = 0,
                       basal_melt_rate = 0,
                       grounding = nothing,
                       thermodynamics = nothing,
                       velocity_solver = default_velocity_solver(mesh, rheology, DepthIntegrated()),
                       advection = UpwindBiased(eltype(mesh); order = 1),
                       timestepper = :SplitRungeKutta3)

    bed = parameter_field(mesh, bed)
    geometry = merge(ice_sheet_geometry(mesh), (; b = bed, clipped_thickness = NodeField(mesh)))
    velocities = (; u = NodeField(mesh), v = NodeField(mesh))
    surface_mass_balance = parameter_field(mesh, surface_mass_balance)
    basal_melt_rate = parameter_field(mesh, basal_melt_rate)
    timestepper = TimeStepper(timestepper, mesh, (; H = geometry.H))
    σgrid = SigmaGrid(mesh; Nσ, bed_refinement)
    thermodynamics = materialize_thermodynamics(thermodynamics, mesh, σgrid, clock)
    rheology = materialize_rheology(rheology, σgrid, thermodynamics)

    model = IceSheetModel(architecture(mesh), mesh, σgrid, clock, constants, DepthIntegrated(), rheology, friction,
                          grounding, nothing, thermodynamics, velocities, geometry, bed, nothing, surface_mass_balance,
                          basal_melt_rate, ice_sheet_auxiliary_fields(mesh), velocity_solver, timestepper,
                          mesh_advection(advection, mesh))

    update_thermal_diagnostics!(model, thermodynamics)
    return model
end

fields(model::TriangleIceSheetModel) = (; model.velocities..., model.geometry..., a = model.surface_mass_balance, m = model.basal_melt_rate)

update_geometry_state!(model::TriangleIceSheetModel) =
    update_geometry!(model.geometry, model.constants, model.grounding, effective_pressure_law(model.thermodynamics)...)

function update_velocities!(model::TriangleIceSheetModel, solver::StressBalanceSolver)
    velocities = VelocityVector(model.velocities.u, model.velocities.v)
    solve_stress_balance!(velocities, solver, model.geometry, model.auxiliary, model.rheology, model.friction, model.constants;
                          model.grounding)
    return nothing
end

function compute_thickness_tendency!(G, model::TriangleIceSheetModel)
    compute_thickness_tendency!(G, model.geometry.H, model.velocities, model.surface_mass_balance, model.basal_melt_rate,
                                floating_melt_fraction(model.grounding, model.geometry), coupled_grounded_melt(model.thermodynamics);
                                model.advection)
    return nothing
end

advance_thickness!(::TriangleIceSheetModel, ::Nothing, Δτ) = nothing

function advance_thickness!(model::TriangleIceSheetModel, advection, Δτ)
    mesh = model.grid
    G = model.timestepper.Gⁿ.H
    final_stage = model.clock.stage == model.timestepper.Nstages
    compute_thickness_tendency!(G, model)
    launch!(architecture(mesh), mesh, length(G), _triangle_thickness_substep!, model.geometry.H,
            model.geometry.clipped_thickness, model.timestepper.Ψ⁻.H, G, Δτ, final_stage)
    return nothing
end

@kernel function _triangle_thickness_substep!(H, Hᶜ, H⁻, G, Δτ, final_stage)
    n = @index(Global, Linear)
    @inbounds begin
        H★ = H⁻.data[n] + Δτ * G.data[n]
        H.data[n] = max(zero(H★), H★)
        Hᶜ.data[n] += ifelse(final_stage, max(zero(H★), -H★), zero(H★))
    end
end

function Base.show(io::IO, model::TriangleIceSheetModel)
    print(io, summary(model), '\n')
    print(io, "├── mesh: ", summary(model.grid), '\n')
    print(io, "├── constants: ", summary(model.constants), '\n')
    print(io, "├── rheology: ", summary(model.rheology), '\n')
    print(io, "├── friction: ", summary(model.friction), '\n')
    print(io, "├── grounding: ", summary(model.grounding), '\n')
    print(io, "├── velocity_solver: ", summary(model.velocity_solver), '\n')
    print(io, "├── advection: ", summary(model.advection), '\n')
    print(io, "└── timestepper: ", summary(model.timestepper))
    return nothing
end
