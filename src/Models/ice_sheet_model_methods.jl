const ISM = IceSheetModel

"""
$(TYPEDSIGNATURES)

Set the ice thickness `H` and the depth-averaged velocities `u`, `v`, then update the state.
Given velocities are the initial guess of the stress-balance solve. With thermodynamics, `E` sets the
enthalpy and `T` the temperature of cold ice, as functions of `(x, y, ζ)`, a number or a `Field`.
With a `PartialCellFront`, setting `H` flags every cell holding ice as full.
"""
function set!(model::ISM; H = nothing, u = nothing, v = nothing, E = nothing, T = nothing)
    set_thickness!(model, H)
    set_if_given!(model.velocities.u, u)
    set_if_given!(model.velocities.v, v)
    update_geometry_state!(model)
    set_thermal_state!(model, model.thermodynamics, E, T)
    update_velocities!(model, model.velocity_solver)
    fill_velocity_halos!(model)
    return nothing
end

set_thickness!(model, ::Nothing) = nothing

function set_thickness!(model, H)
    set!(model.geometry.H, H)
    initialize_front!(model.geometry, model.masking)
    reset_bed_deformation!(model.bed_deformation, model)
    return nothing
end

set_if_given!(field, ::Nothing) = nothing
set_if_given!(field, value) = set!(field, value)

set_thermal_state!(model, ::Nothing, ::Nothing, ::Nothing) = nothing

function set_thermal_state!(model, thermodynamics, E, T)
    (; state, parameters) = thermodynamics
    σgrid = model.σgrid
    set_if_given!(state.E, column_value(model.grid, E))
    set_enthalpy_from_temperature!(state.E, state.T, column_value(model.grid, T), σgrid, model.geometry.H, parameters, model.constants)
    parent(state.Hⁿ) .= parent(model.geometry.H)
    update_thermal_diagnostics!(model, thermodynamics)
    return nothing
end

column_value(grid, value) = value

set_enthalpy_from_temperature!(E, T, ::Nothing, σgrid, H, parameters, constants) = nothing

function set_enthalpy_from_temperature!(E, T, value, σgrid, H, parameters, constants)
    set!(T, value)
    launch!(architecture(σgrid), σgrid, :xyz, _set_enthalpy_from_temperature!, E, T, σgrid, H, parameters, constants)
    return nothing
end

@kernel function _set_enthalpy_from_temperature!(E, T, σgrid, H, parameters, constants)
    i, j, k = @index(Global, NTuple)
    p = layer_pressure(i, j, k, σgrid, H, constants)
    @inbounds E[i, j, k] = enthalpy(T[i, j, k], zero(p), p, parameters)
end

set!(model::ISM, new_clock::Clock) = set!(model.clock, new_clock)

architecture(model::ISM) = model.architecture
iteration(model::ISM) = model.clock.iteration
prettytime(model::ISM) = prettytime(model.clock.time)
initialize!(::ISM) = nothing
reset!(::ISM) = nothing
default_included_properties(::ISM) = [:grid]
checkpointer_address(::ISM) = "IceSheetModel"

fields(model::ISM) = (; u = model.velocities.u, v = model.velocities.v, model.geometry...,
                                     b = model.bed, a = model.surface_mass_balance, m = model.basal_melt_rate)

prognostic_fields(model::ISM) = (; H = model.geometry.H)

function update_state!(model::ISM, callbacks = [])
    update_geometry_state!(model)
    maybe_update_velocities!(model, model.velocity_solver)
    fill_velocity_halos!(model)
    maybe_step_thermodynamics!(model, model.thermodynamics)
    return nothing
end

"""
$(TYPEDSIGNATURES)

Diagnose the geometry of `model` and solve its stress balance starting from rest, so that the velocities depend
on the current thickness and parameters alone. This is the forward function of a velocity [`InverseProblem`](@ref):
with Enzyme loaded and `FixedIterations` Picard iterations, its gradient comes from adjoint Picard steps.

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (8, 8), halo = (4, 4), x = (0, 1e5), y = (0, 1e5), topology = (Bounded, Bounded, Flat));

julia> velocity_solver = StressBalanceSolver(grid; picard_iteration_control = FixedIterations(3));

julia> model = IceSheetModel(grid; velocity_solver, rheology = GlenFlowLaw(grid; rate_factor = 1e-24),
                             friction = WeertmanFriction(grid; coefficient = 3e6));

julia> set!(model; H = (x, y) -> 1000 - 5e-3 * x);

julia> solve_stress_balance!(model)

julia> model.velocity_solver.iteration
3
```
"""
function solve_stress_balance!(model::ISM)
    fill!(model.velocities.u, 0)
    fill!(model.velocities.v, 0)
    update_geometry_state!(model)
    update_velocities!(model, model.velocity_solver)
    fill_velocity_halos!(model)
    return nothing
end

function update_geometry_state!(model::ISM)
    fill_halo_regions!(model.geometry.H, model.clock, fields(model))
    update_geometry!(model.geometry, model.grounding, model.masking, model.bed, model.constants, model.thermodynamics)
    return nothing
end

fill_velocity_halos!(model::ISM) = fill_halo_regions!((model.velocities.u, model.velocities.v), model.clock, fields(model))

maybe_update_velocities!(model, ::Nothing) = nothing

function maybe_update_velocities!(model, solver)
    @trace track_numbers=false if solver.schedule(model)
        update_velocities!(model, solver)
    end
    return nothing
end

function update_geometry!(geometry, grounding, masking, b, constants, thermodynamics)
    (; H, s, φ, φᵘ, φᵛ, N, ice_mask) = geometry
    compute_surface_elevation!(s, grounding, H, b, constants)
    compute_grounded_fractions!(φ, φᵘ, φᵛ, grounding, H, b, constants)
    compute_effective_pressure!(N, H, b, constants, effective_pressure_law(thermodynamics)...)
    compute_ice_mask!(ice_mask, masking, H)
    fill_halo_regions!((s, N, ice_mask))
    return nothing
end

effective_pressure_law(::Nothing) = ()
effective_pressure_law(thermodynamics) = (thermodynamics.effective_pressure, thermodynamics.state.Hw)

update_velocities!(model, ::Nothing) = nothing
update_velocities!(model, solver::StressBalanceSolver) = update_velocities!(model, solver, model.stress_balance)

function update_velocities!(model, solver::StressBalanceSolver, ::SSA)
    x = VelocityVector(model.velocities.u, model.velocities.v)
    τ, coefficients = ssa_problem!(model)
    solver.iteration = picard_solve!(x, solver.picard, solver.linear_solver, update_stress_balance_coefficients!, τ, coefficients...)
    extend_depth_average!(model.velocities)
    return nothing
end

# The driving stress and the coefficients that each Picard iteration updates in place.
function ssa_problem!(model)
    (; H, s, φᵘ, φᵛ, N, ice_mask) = model.geometry
    (; ησ, η̄H, η̄Hᶠᶠ, F₂, βᵘ, βᵛ, τᵘ, τᵛ) = model.auxiliary
    constants = model.constants
    τ = VelocityVector(τᵘ, τᵛ)
    b = grounding_line_bed(model.grounding, model.bed)
    compute_driving_stress!(τ, H, s, constants.ice_density, constants.ocean_density, constants.gravitational_acceleration, ice_mask, b,
                            model.stress_balance.maximum_surface_slope)
    coefficients = (η̄H, η̄Hᶠᶠ, βᵘ, βᵛ, ησ, F₂, H, model.rheology, model.friction, φᵘ, φᵛ, N, ice_mask, model.stress_balance.side_walls)
    return τ, coefficients
end

function update_velocities!(model, solver::StressBalanceSolver, ::DIVA)
    (; H, s, φᵘ, φᵛ, N, ice_mask) = model.geometry
    (; ησ, η̄H, η̄Hᶠᶠ, F₂, βᵘ, βᵛ, βᵇᵘ, βᵇᵛ, τᵘ, τᵛ) = model.auxiliary
    (; uᵇ, vᵇ) = model.velocities
    constants = model.constants
    τ = VelocityVector(τᵘ, τᵛ)
    x = VelocityVector(model.velocities.u, model.velocities.v)
    b = grounding_line_bed(model.grounding, model.bed)
    compute_driving_stress!(τ, H, s, constants.ice_density, constants.ocean_density, constants.gravitational_acceleration, ice_mask, b,
                            model.stress_balance.maximum_surface_slope)
    coefficients = (η̄H, η̄Hᶠᶠ, βᵘ, βᵛ, ησ, F₂, H, model.rheology, model.friction, φᵘ, φᵛ, N, ice_mask, βᵇᵘ, βᵇᵛ, uᵇ, vᵇ, model.stress_balance.side_walls)
    solver.iteration = picard_solve!(x, solver.picard, solver.linear_solver, update_diva_coefficients!, τ, coefficients...)
    fill_halo_regions!(ησ)
    compute_velocity_profile!(model.velocities, βᵇᵘ, βᵇᵛ, F₂, ησ, H)
    return nothing
end

friction_coefficient(::Nothing) = nothing
friction_coefficient(friction) = friction.coefficient

function update_velocities!(model, ::ShallowIceSolver)
    (; H, s, φᵘ, φᵛ, N) = model.geometry
    (; βᵘ, βᵛ) = model.auxiliary
    (; uᵇ, vᵇ) = model.velocities
    ρᵢg = model.constants.ice_density * model.constants.gravitational_acceleration
    # The face rate factor and friction coefficient average across the halo at periodic and wall faces.
    fill_halo_regions!(rate_factor_field(model.rheology.rate_factor))
    fill_halo_regions!(friction_coefficient(model.friction))
    compute_shallow_ice_velocities!(model.velocities, H, s, φᵘ, φᵛ, model.rheology, model.friction, ρᵢg)
    fill_halo_regions!((uᵇ, vᵇ))
    compute_basal_drag!(βᵘ, βᵛ, model.friction, uᵇ, vᵇ, φᵘ, φᵛ, N)
    return nothing
end

# Under SSA the velocity is uniform in the column.
function extend_depth_average!(velocities)
    (; u, v, uᵇ, vᵇ, uσ, vσ) = velocities
    parent(uᵇ) .= parent(u)
    parent(vᵇ) .= parent(v)
    σgrid = uσ.grid
    launch!(architecture(σgrid), σgrid, size(uσ), _extend_depth_average!, uσ, u)
    launch!(architecture(σgrid), σgrid, size(vσ), _extend_depth_average!, vσ, v)
    return nothing
end

@kernel function _extend_depth_average!(uσ, u)
    i, j, k = @index(Global, NTuple)
    @inbounds uσ[i, j, k] = u[i, j, 1]
end

function prognostic_state(model::ISM)
    return (clock = prognostic_state(model.clock),
            geometry = prognostic_state(model.geometry),
            velocities = prognostic_state(model.velocities),
            thermodynamics = prognostic_state(model.thermodynamics),
            bed_deformation = prognostic_state(model.bed_deformation),
            timestepper = prognostic_state(model.timestepper))
end

function restore_prognostic_state!(restored::ISM, from)
    restore_prognostic_state!(restored.clock, from.clock)
    restore_prognostic_state!(restored.geometry, from.geometry)
    restore_prognostic_state!(restored.velocities, from.velocities)
    restore_prognostic_state!(restored.thermodynamics, from.thermodynamics)
    restore_prognostic_state!(restored.bed_deformation, get(from, :bed_deformation, nothing))
    update_deformed_bed!(restored.bed, restored.bed_deformation)
    restore_prognostic_state!(restored.timestepper, from.timestepper)
    update_thermal_diagnostics!(restored, restored.thermodynamics)
    return restored
end

restore_prognostic_state!(::ISM, ::Nothing) = nothing

function Base.summary(model::ISM)
    A = Base.summary(architecture(model))
    G = nameof(typeof(model.grid))
    return string("IceSheetModel{$A, $G}",
                  "(time = ", prettytime(model.clock.time),
                  ", iteration = ", prettysummary(model.clock.iteration), ")")
end

function Base.show(io::IO, model::ISM)
    print(io, summary(model), '\n')
    print(io, "├── grid: ", summary(model.grid), '\n')
    print(io, "├── constants: ", summary(model.constants), '\n')
    print(io, "├── σgrid: ", size(model.σgrid, 3), " σ levels", '\n')
    print(io, "├── stress_balance: ", summary(model.stress_balance), '\n')
    print(io, "├── rheology: ", summary(model.rheology), '\n')
    print(io, "├── friction: ", summary(model.friction), '\n')
    print(io, "├── grounding: ", summary(model.grounding), '\n')
    print(io, "├── masking: ", summary(model.masking), '\n')
    print(io, "├── thermodynamics: ", summary(model.thermodynamics), '\n')
    print(io, "├── velocity_solver: ", summary(model.velocity_solver), '\n')
    print(io, "├── advection: ", summary(model.advection), '\n')
    print(io, "└── timestepper: ", summary(model.timestepper))
    return nothing
end
