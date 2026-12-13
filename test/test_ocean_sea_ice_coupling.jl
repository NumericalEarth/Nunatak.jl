using NumericalEarth: IceShelfOceanInterface, OceanSeaIceModel, PrescribedAtmosphere, PrescribedRadiation,
                      ice_shelf_tracer_forcing, ocean_simulation, sea_ice_simulation, update_ice_sheet!
using NumericalEarth.EarthSystemModels: ThreeEquationHeatFlux
using NumericalEarth.Oceans: TEOS10EquationOfState
using NumericalEarth.EarthSystemModels.InterfaceComputations: covered_surface

thin_shelf_top_height(x, y) = x < 5e3 ? -15 : 0

function set_prescribed_forcing!(atmosphere, radiation)
    for (fts, value) in ((atmosphere.temperature, 263),
                         (atmosphere.specific_humidity, 1e-3),
                         (atmosphere.velocities.u, 0),
                         (atmosphere.velocities.v, 0),
                         (atmosphere.pressure, 101325),
                         (atmosphere.precipitation_flux.rain, 0),
                         (atmosphere.precipitation_flux.snow, 0),
                         (radiation.downwelling_shortwave, 0),
                         (radiation.downwelling_longwave, 250))
        fill!(parent(fts), value)
    end
    return nothing
end

covered_columns(grid) = Array(interior(compute!(Field(KernelFunctionOperation{Center, Center, Nothing}(covered_surface, grid)))))[:, :, 1]

@testset "Ocean-coupled ice sheet with sea ice: the sea ice mask follows the ice front" begin
    reference_tracers = (T = (x, y, z) -> -1, S = (x, y, z) -> 34.5)
    equation_of_state = TEOS10EquationOfState()
    top_pressure = TopPressure(reference_tracers)
    underlying_grid = RectilinearGrid(arch; size = (8, 4, 10), halo = (4, 4, 4), x = (0, 10e3), y = (0, 4e3),
                                      z = MutableVerticalDiscretization(collect(-100:10:0)),
                                      topology = (Bounded, Periodic, Bounded))
    boundaries = GridFittedVerticalBoundaries(; bottom_height = -100, top_height = thin_shelf_top_height)
    grid = ImmersedBoundaryGrid(underlying_grid, boundaries)

    free_surface = SplitExplicitFreeSurface(grid; substeps = 10)
    interface = IceShelfOceanInterface(grid; free_surface, flux_formulation = ThreeEquationHeatFlux())
    ocean = ocean_simulation(grid; free_surface, Δt = 60,
                             momentum_advection = nothing,
                             tracer_advection = nothing,
                             closure = nothing,
                             coriolis = nothing,
                             radiative_forcing = nothing,
                             bottom_drag_coefficient = 0,
                             equation_of_state,
                             top_pressure,
                             forcing = ice_shelf_tracer_forcing(interface))
    set!(ocean.model, T = -1, S = 34.5)

    sea_ice = sea_ice_simulation(grid, ocean; dynamics = nothing, advection = nothing)
    set!(sea_ice.model, h = 1, ℵ = 0.5)

    atmosphere_grid = RectilinearGrid(arch; size = (8, 4, 1), x = (0, 10e3), y = (0, 4e3), z = (-1, 0),
                                      topology = (Bounded, Periodic, Bounded))
    atmosphere = PrescribedAtmosphere(atmosphere_grid, [0.0, 1e9])
    radiation = PrescribedRadiation(atmosphere_grid, [0.0, 1e9])
    set_prescribed_forcing!(atmosphere, radiation)
    coupled_model = OceanSeaIceModel(ocean, sea_ice; atmosphere, radiation)

    T = CenterField(underlying_grid)
    S = CenterField(underlying_grid)
    set!(T, reference_tracers.T)
    set!(S, reference_tracers.S)

    ρᵢ, ρ₀ = 917, 1020
    ice_grid = RectilinearGrid(arch; size = (8, 4), halo = (4, 4), x = (0, 10e3), y = (0, 4e3),
                               topology = (Bounded, Periodic, Flat))
    constants = IceSheetConstants(ice_grid; ice_density = ρᵢ, ocean_density = ρ₀)
    ice_sheet_model = IceSheetModel(ice_grid; constants, grounding = SubgridGroundedFraction(floating_melt = false), velocity_solver = nothing)
    set!(ice_sheet_model; H = (x, y) -> - ρ₀ / ρᵢ * thin_shelf_top_height(x, y))
    ice_sheet = OceanCoupledIceSheet(ice_sheet_model, grid; reference_tracers = (; T, S), coupling_interval = 600)

    shelf = [x < 5e3 for x in xnodes(grid, Center()), y in ynodes(grid, Center())]
    @test covered_columns(grid) == shelf

    Δt = 60
    time_step!(coupled_model, Δt)
    update_ice_sheet!(ice_sheet, interface, ocean.model)
    h = Array(interior(sea_ice.model.ice_thickness))[:, :, 1]
    ℵ = Array(interior(sea_ice.model.ice_concentration))[:, :, 1]
    @test all(iszero, h[shelf]) && all(iszero, ℵ[shelf])
    @test all(>(0), h[.!shelf]) && all(>(0), ℵ[.!shelf])

    # 3.3 m of ice melts per coupling interval, so the 16.7 m shelf is gone within the hour
    set!(interface.fluxes.freshwater, (x, y) -> x < 5e3 ? 5e-3 : 0)
    for _ in 1:60
        time_step!(coupled_model, Δt)
        update_ice_sheet!(ice_sheet, interface, ocean.model)
    end

    @test all(iszero, Array(interior(ice_sheet_model.geometry.H)))
    @test all(iszero, Array(interior(ice_sheet.draft)))
    @test all(iszero, covered_columns(ocean.model.grid))

    set!(interface.fluxes.freshwater, 0)
    set!(sea_ice.model, h = 1, ℵ = 0.5)
    time_step!(coupled_model, Δt)
    h = Array(interior(sea_ice.model.ice_thickness))[:, :, 1]
    ℵ = Array(interior(sea_ice.model.ice_concentration))[:, :, 1]
    @test all(>(0), h) && all(>(0), ℵ)
    @test all(isfinite, Array(interior(ocean.model.free_surface.displacement)))
end
