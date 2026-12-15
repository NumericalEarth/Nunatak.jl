using NumericalEarth: IceShelfOceanInterface, compute_ice_shelf_fluxes!, ice_shelf_tracer_forcing, update_ice_sheet!
using NumericalEarth.EarthSystemModels: ThreeEquationHeatFlux
using NumericalEarth.IceShelves: compute_draft_index!

coupling_test_top_height(x, y) = x < 6e3 ? -75 + 60x / 6e3 : 0
flat_shelf_top_height(x, y) = x < 5e3 ? -50 : 0

function coupling_test_ocean(reference_tracers, top_height; size = (8, 4, 10))
    top_pressure = TopPressure(reference_tracers)
    underlying_grid = RectilinearGrid(arch; size, x = (0, 10e3), y = (0, 4e3),
                                      z = MutableVerticalDiscretization(collect(-100:10:0)),
                                      topology = (Bounded, Periodic, Bounded))
    boundaries = GridFittedVerticalBoundaries(; bottom_height = -100, top_height)
    grid = ImmersedBoundaryGrid(underlying_grid, boundaries)

    free_surface = SplitExplicitFreeSurface(grid; substeps = 10)
    interface = IceShelfOceanInterface(grid; free_surface, flux_formulation = ThreeEquationHeatFlux())
    model = HydrostaticFreeSurfaceModel(grid; free_surface, timestepper = :SplitRungeKutta3,
                                        tracers = (:T, :S), buoyancy = SeawaterBuoyancy(),
                                        forcing = ice_shelf_tracer_forcing(interface),
                                        vertical_coordinate = ZStarCoordinate(),
                                        top_pressure)
    set!(model, T = 1, S = 34.5)
    compute_ice_shelf_fluxes!(interface, model)
    return model, interface
end

volume_integral(c) = Array(interior(compute!(Field(Integral(c)))))[1]
area_integral(field) = sum(Array(interior(field))) * 10e3 * 4e3 / prod(size(field)[1:2])

@testset "Ocean-coupled ice sheet" begin
    reference_tracers = (T = (x, y, z) -> 1, S = (x, y, z) -> 34.5)
    model, interface = coupling_test_ocean(reference_tracers, coupling_test_top_height)
    grid = model.grid

    T = CenterField(grid.underlying_grid)
    S = CenterField(grid.underlying_grid)
    set!(T, reference_tracers.T)
    set!(S, reference_tracers.S)

    ρᵢ, ρ₀ = 917, 1020
    ice_grid = RectilinearGrid(arch; size = (8, 4), halo = (4, 4), x = (0, 10e3), y = (0, 4e3),
                               topology = (Bounded, Periodic, Flat))
    constants = IceSheetConstants(ice_grid; ice_density = ρᵢ, ocean_density = ρ₀)
    ice_sheet_model = IceSheetModel(ice_grid; constants, grounding = SubgridGroundedFraction(floating_melt = false), velocity_solver = nothing)
    set!(ice_sheet_model; H = (x, y) -> - ρ₀ / ρᵢ * coupling_test_top_height(x, y))

    Δt, coupling_interval = 60, 600
    ice_sheet = OceanCoupledIceSheet(ice_sheet_model, grid; reference_tracers = (; T, S), coupling_interval)
    @test Array(interior(ice_sheet.draft)) ≈ - coupling_test_top_height.(xnodes(grid, Center()), ynodes(grid, Center())')
    @test_throws ArgumentError OceanCoupledIceSheet(ice_sheet_model, RectilinearGrid(arch; size = (4, 4, 4), extent = (1, 1, 1));
                                                    reference_tracers, coupling_interval)
    @test_throws ArgumentError OceanCoupledIceSheet(IceSheetModel(ice_grid; constants, velocity_solver = nothing), grid;
                                                    reference_tracers, coupling_interval)
    @test_throws ArgumentError OceanCoupledIceSheet(IceSheetModel(ice_grid; constants, grounding = SubgridGroundedFraction(),
                                                                  velocity_solver = nothing), grid;
                                                    reference_tracers, coupling_interval)
    @test all(==(-100), Array(interior(ice_sheet_model.bed)))

    @test !update_ice_sheet!(ice_sheet, interface, model)

    Jʷ = 1e-4
    set!(interface.fluxes.freshwater, (x, y) -> x < 6e3 ? Jʷ : 0)
    H₀ = Array(interior(ice_sheet.thickness))
    volume = CenterField(grid)
    set!(volume, 1)
    V₀ = volume_integral(volume)
    D₀ = area_integral(ice_sheet.draft)

    for _ in 1:9
        time_step!(model, Δt)
        @test !update_ice_sheet!(ice_sheet, interface, model)
    end
    @test ice_sheet_model.clock.time == 0
    @test Array(interior(ice_sheet.thickness)) == H₀

    remeshes = 0
    for _ in 1:51
        time_step!(model, Δt)
        remeshes += update_ice_sheet!(ice_sheet, interface, model)
    end

    H = Array(interior(ice_sheet.thickness))
    melted = [x < 6e3 ? ρ₀ / ρᵢ * Jʷ * 3600 : 0 for x in xnodes(grid, Center()), y in ynodes(grid, Center())]
    @test ice_sheet_model.clock.time ≈ 3600
    @test remeshes == 0  # 0.4 m of melt stays below the one-cell (10 m) remesh threshold
    @test H ≈ H₀ .- melted
    @test H == Array(interior(ice_sheet_model.geometry.H))
    @test Array(interior(ice_sheet.draft)) ≈ ρᵢ / ρ₀ * H
    @test all(isfinite, Array(interior(model.free_surface.displacement)))
    @test volume_integral(volume) - V₀ ≈ D₀ - area_integral(ice_sheet.draft) rtol = 1e-8

    fresh = IceShelfOceanInterface(model.grid)
    compute_draft_index!(fresh.k_draft, model.grid, ice_sheet.draft)
    @test Array(interior(interface.k_draft)) == Array(interior(fresh.k_draft))

    for _ in 1:3
        time_step!(model, Δt)
        update_ice_sheet!(ice_sheet, interface, model)
    end
    restarted_model = IceSheetModel(ice_grid; constants, grounding = SubgridGroundedFraction(floating_melt = false), velocity_solver = nothing)
    restarted = OceanCoupledIceSheet(restarted_model, grid; reference_tracers = (; T, S), coupling_interval)
    Oceananigans.restore_prognostic_state!(restarted, Oceananigans.prognostic_state(ice_sheet))
    @test restarted_model.clock.time ≈ 3600
    @test restarted.elapsed_time[] ≈ 3Δt
    @test Array(interior(restarted.accumulated_melt)) == Array(interior(ice_sheet.accumulated_melt))
    @test Array(interior(restarted_model.geometry.H)) == Array(interior(ice_sheet_model.geometry.H))
    @test Array(interior(restarted.draft)) == Array(interior(ice_sheet.draft))
end

@testset "Ocean-coupled ice sheet on a coarser grid, remeshing the ocean" begin
    reference_tracers = (T = (x, y, z) -> 1, S = (x, y, z) -> 34.5)
    model, interface = coupling_test_ocean(reference_tracers, flat_shelf_top_height; size = (8, 8, 10))
    grid = model.grid

    T = CenterField(grid.underlying_grid)
    S = CenterField(grid.underlying_grid)
    set!(T, reference_tracers.T)
    set!(S, reference_tracers.S)

    ρᵢ, ρ₀ = 917, 1020
    ice_grid = RectilinearGrid(arch; size = (4, 4), halo = (4, 4), x = (0, 10e3), y = (0, 4e3),
                               topology = (Bounded, Periodic, Flat))
    constants = IceSheetConstants(ice_grid; ice_density = ρᵢ, ocean_density = ρ₀)
    ice_sheet_model = IceSheetModel(ice_grid; constants, grounding = SubgridGroundedFraction(floating_melt = false), velocity_solver = nothing)
    set!(ice_sheet_model; H = (x, y) -> - ρ₀ / ρᵢ * flat_shelf_top_height(x, y))

    ice_sheet = OceanCoupledIceSheet(ice_sheet_model, grid; reference_tracers = (; T, S), coupling_interval = 600)
    @test Array(interior(ice_sheet.draft)) ≈ - flat_shelf_top_height.(xnodes(grid, Center()), ynodes(grid, Center())')

    # The melt edge splits the second ice cell, so regrid! must share its melt between two ocean columns.
    Jʷ = 4e-3
    set!(interface.fluxes.freshwater, (x, y) -> x < 3.75e3 ? Jʷ : 0)
    volume = CenterField(grid)
    set!(volume, 1)
    V₀ = volume_integral(volume)
    D₀ = area_integral(ice_sheet.draft)
    Hⁱ₀ = area_integral(ice_sheet_model.geometry.H)

    remeshes = 0
    for _ in 1:60
        time_step!(model, 60)
        remeshes += update_ice_sheet!(ice_sheet, interface, model)
    end

    @test ice_sheet_model.clock.time ≈ 3600
    @test remeshes > 0
    draft = [x < 2.5e3 ? 50 - Jʷ * 3600 : x < 5e3 ? 50 - Jʷ * 3600 / 2 : 0 for x in xnodes(grid, Center()), y in ynodes(grid, Center())]
    @test Array(interior(ice_sheet.draft)) ≈ draft
    @test Hⁱ₀ - area_integral(ice_sheet_model.geometry.H) ≈ ρ₀ / ρᵢ * Jʷ * 3600 * 3.75e3 * 4e3
    @test area_integral(ice_sheet.thickness) ≈ area_integral(ice_sheet_model.geometry.H)
    @test all(isfinite, Array(interior(model.free_surface.displacement)))
    @test volume_integral(volume) - V₀ ≈ D₀ - area_integral(ice_sheet.draft) rtol = 1e-8
    @test ρ₀ * (volume_integral(volume) - V₀) ≈ ρᵢ * (Hⁱ₀ - area_integral(ice_sheet_model.geometry.H)) rtol = 1e-8

    fresh = IceShelfOceanInterface(model.grid)
    compute_draft_index!(fresh.k_draft, model.grid, ice_sheet.draft)
    @test Array(interior(interface.k_draft)) == Array(interior(fresh.k_draft))
end

@testset "Ocean-coupled ice sheet exchanging every ocean step conserves mass" begin
    reference_tracers = (T = (x, y, z) -> 1, S = (x, y, z) -> 34.5)
    model, interface = coupling_test_ocean(reference_tracers, flat_shelf_top_height)
    grid = model.grid

    T = CenterField(grid.underlying_grid)
    S = CenterField(grid.underlying_grid)
    set!(T, reference_tracers.T)
    set!(S, reference_tracers.S)

    ρᵢ, ρ₀, Δt = 917, 1020, 60
    ice_grid = RectilinearGrid(arch; size = (8, 4), halo = (4, 4), x = (0, 10e3), y = (0, 4e3),
                               topology = (Bounded, Periodic, Flat))
    constants = IceSheetConstants(ice_grid; ice_density = ρᵢ, ocean_density = ρ₀)
    ice_sheet_model = IceSheetModel(ice_grid; constants, grounding = SubgridGroundedFraction(floating_melt = false), velocity_solver = nothing)
    set!(ice_sheet_model; H = (x, y) -> - ρ₀ / ρᵢ * flat_shelf_top_height(x, y))
    ice_sheet = OceanCoupledIceSheet(ice_sheet_model, grid; reference_tracers = (; T, S), coupling_interval = Δt)

    Jʷ = 4e-3
    set!(interface.fluxes.freshwater, (x, y) -> x < 5e3 ? Jʷ : 0)
    volume = CenterField(grid)
    set!(volume, 1)
    V₀ = volume_integral(volume)
    Hⁱ₀ = area_integral(ice_sheet_model.geometry.H)

    for _ in 1:60
        time_step!(model, Δt)
        update_ice_sheet!(ice_sheet, interface, model)
    end

    @test ice_sheet_model.clock.time ≈ 3600
    @test Hⁱ₀ - area_integral(ice_sheet_model.geometry.H) ≈ ρ₀ / ρᵢ * Jʷ * 3600 * 5e3 * 4e3
    @test all(isfinite, Array(interior(model.free_surface.displacement)))
    @test ρ₀ * (volume_integral(volume) - V₀) ≈ ρᵢ * (Hⁱ₀ - area_integral(ice_sheet_model.geometry.H)) rtol = 1e-8
end

@testset "Ocean melt is capped by the ice the coupled sheet has left" begin
    reference_tracers = (T = (x, y, z) -> 1, S = (x, y, z) -> 34.5)
    model, interface = coupling_test_ocean(reference_tracers, flat_shelf_top_height)
    grid = model.grid

    T = CenterField(grid.underlying_grid)
    S = CenterField(grid.underlying_grid)
    set!(T, reference_tracers.T)
    set!(S, reference_tracers.S)

    ρᵢ, ρ₀, Δt = 917, 1020, 60
    ice_grid = RectilinearGrid(arch; size = (8, 4), halo = (4, 4), x = (0, 10e3), y = (0, 4e3),
                               topology = (Bounded, Periodic, Flat))
    constants = IceSheetConstants(ice_grid; ice_density = ρᵢ, ocean_density = ρ₀)
    ice_sheet_model = IceSheetModel(ice_grid; constants, grounding = SubgridGroundedFraction(floating_melt = false), velocity_solver = nothing)
    set!(ice_sheet_model; H = (x, y) -> x < 5e3 ? 2e-5 : 0)
    ice_sheet = OceanCoupledIceSheet(ice_sheet_model, grid; reference_tracers = (; T, S), coupling_interval = 5Δt)

    compute_ice_shelf_fluxes!(interface, model)
    @test any(Array(interior(interface.fluxes.freshwater)) .* Δt .> Array(interior(ice_sheet.draft)))

    volume = CenterField(grid)
    set!(volume, 1)
    V₀ = volume_integral(volume)
    Hⁱ₀ = area_integral(ice_sheet_model.geometry.H)

    simulation = Simulation(model; Δt, stop_iteration = 20, verbose = false)
    add_callback!(simulation, sim -> update_ice_sheet!(ice_sheet, interface, sim), IterationInterval(1))
    add_callback!(simulation, sim -> compute_ice_shelf_fluxes!(interface, sim, ice_sheet), IterationInterval(1))
    compute_ice_shelf_fluxes!(interface, simulation, ice_sheet)
    run!(simulation)

    @test maximum(Array(interior(ice_sheet_model.geometry.H))) < 1e-12
    @test maximum(Array(interior(ice_sheet_model.geometry.clipped_thickness))) < 1e-12
    @test all(isfinite, Array(interior(model.free_surface.displacement)))
    @test ρ₀ * (volume_integral(volume) - V₀) ≈ ρᵢ * (Hⁱ₀ - area_integral(ice_sheet_model.geometry.H)) rtol = 1e-7
end

@testset "Closed box keeps its salt, and the ocean heat lost at the interface melts the coupled sheet" begin
    reference_tracers = (T = (x, y, z) -> 5, S = (x, y, z) -> 34.5)
    model, interface = coupling_test_ocean(reference_tracers, coupling_test_top_height)
    grid = model.grid
    set!(model, T = 5)

    T = CenterField(grid.underlying_grid)
    S = CenterField(grid.underlying_grid)
    set!(T, reference_tracers.T)
    set!(S, reference_tracers.S)

    ρᵢ, ρ₀, Δt = 917, 1020, 60
    ice_grid = RectilinearGrid(arch; size = (8, 4), halo = (4, 4), x = (0, 10e3), y = (0, 4e3),
                               topology = (Bounded, Periodic, Flat))
    constants = IceSheetConstants(ice_grid; ice_density = ρᵢ, ocean_density = ρ₀)
    ice_sheet_model = IceSheetModel(ice_grid; constants, grounding = SubgridGroundedFraction(floating_melt = false), velocity_solver = nothing)
    set!(ice_sheet_model; H = (x, y) -> - ρ₀ / ρᵢ * coupling_test_top_height(x, y))
    ice_sheet = OceanCoupledIceSheet(ice_sheet_model, grid; reference_tracers = (; T, S), coupling_interval = 5Δt)
    compute_ice_shelf_fluxes!(interface, model, ice_sheet; Δt)

    ρc = interface.properties.reference_density * interface.properties.heat_capacity
    ΣS₀ = volume_integral(model.tracers.S)
    ΣT₀ = volume_integral(model.tracers.T)
    ΔΣT = zero(ΣT₀)
    ℰ = interface.properties.latent_heat
    Hⁱ₀ = area_integral(ice_sheet_model.geometry.H)
    ΣQ = zero(ΣT₀)

    for _ in 1:30
        ΣQ += Δt * area_integral(interface.fluxes.interface_heat)
        ΔΣT += Δt * (area_integral(interface.fluxes.freshwater_heat_content) - area_integral(interface.fluxes.interface_heat) / ρc)
        time_step!(model, Δt)
        update_ice_sheet!(ice_sheet, interface, model)
        compute_ice_shelf_fluxes!(interface, model, ice_sheet; Δt)
    end

    @test ice_sheet_model.clock.time ≈ 1800
    @test ΔΣT < 0
    @test volume_integral(model.tracers.S) ≈ ΣS₀ rtol = 1e-12
    @test volume_integral(model.tracers.T) - ΣT₀ ≈ ΔΣT rtol = 1e-8
    @test ΣQ ≈ ℰ * ρᵢ * (Hⁱ₀ - area_integral(ice_sheet_model.geometry.H)) rtol = 1e-8
end

@testset "Closed box keeps its water, salt and interface heat as the grounding line advances and retreats" begin
    reference_tracers = (T = (x, y, z) -> 5, S = (x, y, z) -> 34.5)
    model, interface = coupling_test_ocean(reference_tracers, coupling_test_top_height)
    grid = model.grid
    set!(model, T = 5)

    T = CenterField(grid.underlying_grid)
    S = CenterField(grid.underlying_grid)
    set!(T, reference_tracers.T)
    set!(S, reference_tracers.S)

    ρᵢ, ρ₀, Δt = 917, 1020, 60
    ice_grid = RectilinearGrid(arch; size = (8, 4), halo = (4, 4), x = (0, 10e3), y = (0, 4e3),
                               topology = (Bounded, Periodic, Flat))
    constants = IceSheetConstants(ice_grid; ice_density = ρᵢ, ocean_density = ρ₀)
    ice_sheet_model = IceSheetModel(ice_grid; constants, grounding = SubgridGroundedFraction(floating_melt = false), velocity_solver = nothing)
    set!(ice_sheet_model; H = (x, y) -> - ρ₀ / ρᵢ * coupling_test_top_height(x, y))
    ice_sheet = OceanCoupledIceSheet(ice_sheet_model, grid; reference_tracers = (; T, S), coupling_interval = Δt)
    compute_ice_shelf_fluxes!(interface, model, ice_sheet; Δt)

    # The first column thickens from floating to grounded beyond the top of the film at -90 m, and thins back
    d₁ = - coupling_test_top_height(625, 0)
    first_column_draft(s) = d₁ + (105 - d₁) * s
    thickness(s) = (x, y) -> x < 1.25e3 ? ρ₀ / ρᵢ * first_column_draft(s) : - ρ₀ / ρᵢ * coupling_test_top_height(x, y)
    Nramp, Nhold = 40, 20
    ramp = vcat(range(0, 1, length = Nramp), fill(nothing, Nhold), range(1, 0, length = Nramp), fill(nothing, Nhold))

    volume = CenterField(grid)
    set!(volume, 1)
    ρc = interface.properties.reference_density * interface.properties.heat_capacity
    V₀ = volume_integral(volume)
    ΣS₀ = volume_integral(model.tracers.S)
    ΣT₀ = volume_integral(model.tracers.T)
    ΔV = zero(V₀)
    ΔΣT = zero(ΣT₀)
    grounded = false
    finite = true

    for (n, s) in enumerate(ramp)
        ΔV += Δt * area_integral(interface.fluxes.freshwater)
        ΔΣT += Δt * (area_integral(interface.fluxes.freshwater_heat_content) - area_integral(interface.fluxes.interface_heat) / ρc)
        isnothing(s) || set!(ice_sheet_model; H = thickness(s))
        time_step!(model, Δt)
        update_ice_sheet!(ice_sheet, interface, model)
        compute_ice_shelf_fluxes!(interface, model, ice_sheet; Δt)
        finite &= all(isfinite, Array(interior(model.free_surface.displacement)))
        n == Nramp + Nhold && (grounded = all(iszero, Array(interior(interface.k_draft))[1, :, 1]))
    end

    @test finite
    @test grounded
    @test all(>(0), Array(interior(interface.k_draft))[1, :, 1])
    @test volume_integral(volume) - V₀ ≈ ΔV rtol = 1e-9
    @test volume_integral(model.tracers.S) ≈ ΣS₀ rtol = 1e-12
    @test volume_integral(model.tracers.T) - ΣT₀ ≈ ΔΣT rtol = 1e-8
end

@testset "Ocean-coupled ice sheet exchanges only where its grid overlaps the ocean" begin
    reference_tracers = (T = (x, y, z) -> 1, S = (x, y, z) -> 34.5)
    model, interface = coupling_test_ocean(reference_tracers, flat_shelf_top_height)
    grid = model.grid

    T = CenterField(grid.underlying_grid)
    S = CenterField(grid.underlying_grid)
    set!(T, reference_tracers.T)
    set!(S, reference_tracers.S)

    # The ice reaches 5 km west of the ocean, the ocean 2.5 km east of the ice; they share 0 ≤ x ≤ 7.5 km.
    ρᵢ, ρ₀, Δt, m₀ = 917, 1020, 60, 1e-5
    ice_grid = RectilinearGrid(arch; size = (5, 4), halo = (4, 4), x = (-5e3, 7.5e3), y = (0, 4e3),
                               topology = (Bounded, Periodic, Flat))
    constants = IceSheetConstants(ice_grid; ice_density = ρᵢ, ocean_density = ρ₀)
    grounding = SubgridGroundedFraction(floating_melt = false)
    ice_sheet_model = IceSheetModel(ice_grid; constants, grounding, velocity_solver = nothing, bed = -200,
                                    basal_melt_rate = (x, y) -> x < 0 ? m₀ : 0)
    set!(ice_sheet_model; H = (x, y) -> x < 0 ? 500 : - ρ₀ / ρᵢ * flat_shelf_top_height(x, y))
    ice_sheet = OceanCoupledIceSheet(ice_sheet_model, grid; reference_tracers = (; T, S), coupling_interval = Δt)

    @test Array(interior(ice_sheet.draft)) ≈ - flat_shelf_top_height.(xnodes(grid, Center()), ynodes(grid, Center())')
    @test Array(interior(ice_sheet_model.bed))[:, :, 1] == [x < 0 ? -200 : -100 for x in xnodes(ice_grid, Center()), y in ynodes(ice_grid, Center())]

    misaligned_grid = RectilinearGrid(arch; size = (5, 4), halo = (4, 4), x = (-4e3, 7e3), y = (0, 4e3), topology = (Bounded, Periodic, Flat))
    separate_grid = RectilinearGrid(arch; size = (5, 4), halo = (4, 4), x = (-20e3, -5e3), y = (0, 4e3), topology = (Bounded, Periodic, Flat))
    for disjoint_grid in (misaligned_grid, separate_grid)
        @test_throws ArgumentError OceanCoupledIceSheet(IceSheetModel(disjoint_grid; grounding, velocity_solver = nothing), grid;
                                                        reference_tracers = (; T, S), coupling_interval = Δt)
    end

    Jʷ = 4e-3
    set!(interface.fluxes.freshwater, (x, y) -> x < 3.75e3 ? Jʷ : 0)
    volume = CenterField(grid)
    set!(volume, 1)
    V₀ = volume_integral(volume)
    H₀ = Array(interior(ice_sheet_model.geometry.H))[:, :, 1]
    overlap_ice_volume(H) = sum(Array(interior(H))[3:5, :, 1]) * 2.5e3 * 1e3
    Hⁱ₀ = overlap_ice_volume(ice_sheet_model.geometry.H)

    for _ in 1:60
        time_step!(model, Δt)
        update_ice_sheet!(ice_sheet, interface, model)
    end

    H = Array(interior(ice_sheet_model.geometry.H))[:, :, 1]
    @test ice_sheet_model.clock.time ≈ 3600
    @test H[1:2, :] ≈ H₀[1:2, :] .- m₀ * 3600
    @test Hⁱ₀ - overlap_ice_volume(ice_sheet_model.geometry.H) ≈ ρ₀ / ρᵢ * Jʷ * 3600 * 3.75e3 * 4e3
    @test area_integral(ice_sheet.thickness) ≈ overlap_ice_volume(ice_sheet_model.geometry.H)
    @test all(iszero, Array(interior(ice_sheet.draft))[7:8, :, 1])
    @test all(isfinite, Array(interior(model.free_surface.displacement)))
    @test ρ₀ * (volume_integral(volume) - V₀) ≈ ρᵢ * (Hⁱ₀ - overlap_ice_volume(ice_sheet_model.geometry.H)) rtol = 1e-8

    fresh = IceShelfOceanInterface(model.grid)
    compute_draft_index!(fresh.k_draft, model.grid, ice_sheet.draft)
    @test Array(interior(interface.k_draft)) == Array(interior(fresh.k_draft))
end
