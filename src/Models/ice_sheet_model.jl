"""
$(TYPEDEF)

Depth-integrated (SSA/DIVA) ice-sheet model on a horizontal Oceananigans grid with a
fixed σ column for the vertical velocity structure.

- `architecture`: architecture
- `grid`: horizontal grid (Flat in z)
- `σgrid`: σ column grid
- `clock`: clock
- `constants`: `IceSheetConstants`
- `stress_balance`: `DepthIntegrated` stress balance
- `rheology`: rheology, e.g. `GlenFlowLaw`
- `friction`: basal friction law
- `grounding`: grounding-line treatment
- `masking`: ice mask, e.g. `SmoothIceMask`
- `thermodynamics`: `EnthalpyThermodynamics`, or `nothing`
- `velocities`: velocities `(u, v, uᵇ, vᵇ, uσ, vσ)`
- `geometry`: geometry `(H, s, φ, φᵘ, φᵛ, N, ice_mask, clipped_thickness)`
- `bed`: bed elevation
- `bed_deformation`: `BedDeformation` updating `bed` by glacial isostatic adjustment, or `nothing` for a fixed bed
- `surface_mass_balance`: surface mass balance (m s⁻¹ ice equivalent)
- `basal_melt_rate`: basal melt rate (m s⁻¹ ice equivalent, positive melts)
- `auxiliary`: stress-balance diagnostics
- `velocity_solver`: `StressBalanceSolver`, or `nothing` to keep the velocities fixed
- `timestepper`: time stepper
- `advection`: advection scheme for the ice thickness
"""
struct IceSheetModel{TS, Arch, G, SG, C, PC, SB, R, F, GR, MK, TH, U, GE, B, BD, A, M, AU, VS, AD} <: AbstractModel{TS, Arch}
    architecture :: Arch
    grid :: G
    σgrid :: SG
    clock :: C
    constants :: PC
    stress_balance :: SB
    rheology :: R
    friction :: F
    grounding :: GR
    masking :: MK
    thermodynamics :: TH
    velocities :: U
    geometry :: GE
    bed :: B
    bed_deformation :: BD
    surface_mass_balance :: A
    basal_melt_rate :: M
    auxiliary :: AU
    velocity_solver :: VS
    timestepper :: TS
    advection :: AD
end

"""
$(TYPEDSIGNATURES)

Build an `IceSheetModel` on the horizontal `grid` (z must be `Flat`). With a `rheology` the
velocities are solved by a `StressBalanceSolver` in `update_state!`; pass `velocity_solver = nothing`
to keep them fixed. The thickness is transported by the depth-averaged velocity with `advection`,
fifth-order WENO limited to `0 ≤ H ≤ 100 km` by default, which needs a horizontal halo of at least 4;
`UpwindBiased(order = 1)` works with any halo; `advection = nothing` keeps the thickness fixed, for example for a
thermal spin-up on fixed geometry. Cells thinner than `masking.minimum_thickness` are
ice free and drop out of the stress balance; see `SmoothIceMask`. `masking = PartialCellFront(grid)` instead
advances calving fronts with partially filled cells.

With `stress_balance = ShallowIce()` the velocities follow from the local surface slope through a
`ShallowIceSolver` (no linear solve), the default thickness advection is `Centered(order = 2)` so the
flux is the diffusive flux of Mahaffy (1976), and `friction` must be `nothing` or a `WeertmanFriction`.
`cell_diffusion_timescale(model)` then bounds the stable explicit time step.

`boundary_conditions` is a `NamedTuple` of `FieldBoundaryConditions` for the thickness `H` and the depth-averaged
velocities `u`, `v`. On `Open` sides of the grid the velocities are boundary values, zero by default, set for example by
a parent model through a `NormalFlowBoundaryCondition` for the normal component and a `ValueBoundaryCondition` for the
tangential one; the stress balance is solved for the interior velocities only.

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (8, 8), halo = (4, 4), x = (0, 1e5), y = (0, 1e5), topology = (Bounded, Bounded, Flat));

julia> model = IceSheetModel(grid; rheology = GlenFlowLaw(grid; rate_factor = 1e-24));

julia> summary(model)
"IceSheetModel{CPU, RectilinearGrid}(time = 0 seconds, iteration = 0)"
```
"""
function IceSheetModel(grid;
                       Nσ = 10,
                       bed_refinement = 2,
                       clock = Clock(grid),
                       constants = IceSheetConstants(grid),
                       stress_balance = DepthIntegrated(),
                       rheology = nothing,
                       friction = nothing,
                       grounding = nothing,
                       masking = SmoothIceMask(grid),
                       thermodynamics = nothing,
                       bed = 0,
                       bed_deformation = nothing,
                       surface_mass_balance = 0,
                       basal_melt_rate = 0,
                       velocity_solver = default_velocity_solver(grid, rheology, stress_balance),
                       advection = default_thickness_advection(grid, stress_balance),
                       timestepper = :SplitRungeKutta3,
                       boundary_conditions = NamedTuple())

    validate_stress_balance(stress_balance, rheology, friction)
    validate_velocity_solver(stress_balance, velocity_solver)
    σgrid = SigmaGrid(grid; Nσ, bed_refinement)
    velocities = ice_sheet_velocities(grid, σgrid, boundary_conditions)
    geometry = ice_sheet_geometry(grid, boundary_conditions)
    auxiliary = ice_sheet_auxiliary_fields(grid, σgrid)

    bed = parameter_field(grid, bed)
    surface_mass_balance = parameter_field(grid, surface_mass_balance)
    basal_melt_rate = parameter_field(grid, basal_melt_rate)
    thermodynamics = materialize_thermodynamics(thermodynamics, grid, σgrid, clock)
    rheology = materialize_rheology(rheology, σgrid, thermodynamics)

    timestepper = TimeStepper(timestepper, grid, (; H = geometry.H))
    check_advection_halo(advection, grid)
    advection = materialize_advection(advection, grid)

    model = IceSheetModel(architecture(grid), grid, σgrid, clock, constants, stress_balance, rheology, friction,
                          grounding, masking, thermodynamics, velocities, geometry, bed, bed_deformation, surface_mass_balance,
                          basal_melt_rate, auxiliary, velocity_solver, timestepper, advection)

    update_thermal_diagnostics!(model, thermodynamics)
    return model
end

# The finite upper bound keeps the limiter's reverse-mode derivative finite; Inf gives 0 * Inf = NaN.
default_thickness_advection(grid, stress_balance) = WENO(eltype(grid); order = 5, bounds = (zero(grid), convert(eltype(grid), 1e5)))

# Centered face thickness makes the shallow-ice flux the diffusive flux of Mahaffy (1976).
default_thickness_advection(grid, ::ShallowIce) = Centered(eltype(grid); order = 2)

check_advection_halo(advection, grid) = nothing

# The limiter is also computed in the first halo layer, so its stencil reaches one cell further.
function check_advection_halo(advection::BoundsPreservingWENO{N}, grid) where N
    Hx, Hy, _ = halo_size(grid)
    min(Hx, Hy) > N || throw(ArgumentError("bounded WENO(order = $(2N - 1)) needs a horizontal halo of at least $(N + 1), got ($Hx, $Hy)"))
    return nothing
end
