using Nunatak: SigmaGrid

@testset "Enthalpy thermodynamics on a triangle mesh" begin
    N, L = 4, 40e3
    mesh = split_square_mesh(N, L; arch)
    Nn = length(mesh.x)
    x = on_architecture(CPU(), mesh.x)
    y = on_architecture(CPU(), mesh.y)

    @testset "The σ columns of a mesh are one per node" begin
        σgrid = SigmaGrid(mesh; Nσ = 6)
        @test size(σgrid) == (Nn, 1, 6)
        model = IceSheetModel(mesh; Nσ = 6, thermodynamics = EnthalpyThermodynamics(mesh))
        @test size(model.thermodynamics.state.E) == (Nn, 1, 6)
        @test model.thermodynamics.state.Hw isa NodeField
    end

    @testset "Still ice on a mesh warms node by node like the columns of a grid" begin
        Hₙ = @. 800 + 400 * y / L
        Gₙ = @. 0.04 + 0.04 * x / L
        constants = IceSheetConstants(mesh; ice_density = 910)
        thermodynamics = EnthalpyThermodynamics(mesh; geothermal_flux = (x, y) -> 0.04 + 0.04 * x / L, surface_temperature = 263.15)
        model = IceSheetModel(mesh; Nσ = 8, thermodynamics, constants)
        set!(model; H = (x, y) -> 800 + 400 * y / L, T = 272)

        column_of(x) = clamp(ceil(Int, x), 1, Nn)
        grid = RectilinearGrid(arch; size = (Nn, 1), x = (0, Nn), y = (0, 1), topology = (Periodic, Periodic, Flat))
        grid_thermodynamics = EnthalpyThermodynamics(grid; geothermal_flux = (x, y) -> Gₙ[column_of(x)], surface_temperature = 263.15)
        columns = IceSheetModel(grid; Nσ = 8, thermodynamics = grid_thermodynamics, constants = IceSheetConstants(grid; ice_density = 910),
                                velocity_solver = nothing, advection = UpwindBiased(order = 1))
        set!(columns; H = (x, y) -> Hₙ[column_of(x)], T = 272)

        for _ in 1:5
            time_step!(model, 1e9)
            time_step!(columns, 1e9)
        end

        E = Array(interior(model.thermodynamics.state.E))
        @test E ≈ Array(interior(columns.thermodynamics.state.E)) rtol = 1e-12
        @test on_architecture(CPU(), model.thermodynamics.state.Hw.data) ≈ vec(Array(interior(columns.thermodynamics.state.Hw))) rtol = 1e-12
        @test maximum(on_architecture(CPU(), model.thermodynamics.state.Hw.data)) > 0
        @test on_architecture(CPU(), model.geometry.H.data) ≈ vec(Array(interior(columns.geometry.H))) rtol = 1e-12
        @test minimum(on_architecture(CPU(), model.geometry.H.data) .- Hₙ) < 0
    end

    @testset "The temperature is set on the nodes from a function of (x, y, ζ)" begin
        model = IceSheetModel(mesh; Nσ = 4, thermodynamics = EnthalpyThermodynamics(mesh))
        set!(model; H = 1000, T = (x, y, ζ) -> 240 + 10 * x / L + 5 * y / L + ζ)
        ζ = collect(znodes(model.σgrid, Center()))
        @test Array(interior(model.thermodynamics.state.T)) ≈ [240 + 10 * x[n] / L + 5 * y[n] / L + ζ[k] for n in 1:Nn, _ in 1:1, k in 1:4]
    end

    # Stretching flow u = γ x through a front at x = L, fed by the accumulation γ H₀, keeps the thickness steady.
    @testset "Ice flowing out through the front takes the enthalpy of its node with it" begin
        N₈, H₀, γ, Δt = 8, 1000, 1e-11, 2e9
        front = permutedims(hcat(N₈ + 1 .+ (N₈ + 1) .* (0:N₈-1), N₈ + 1 .+ (N₈ + 1) .* (1:N₈)))
        shelf = split_square_mesh(N₈, L; arch, front_segments = front)
        Tᶜ, Tʷ = 250, 265
        warm(x, y) = abs(x - 0.8L) < L / 4 && abs(y - L / 2) < L / 5
        thermodynamics = EnthalpyThermodynamics(shelf; surface_temperature = Tᶜ, geothermal_flux = 0, thermal_conductivity = 1e-12)
        model = IceSheetModel(shelf; Nσ = 6, thermodynamics, constants = IceSheetConstants(shelf; ice_density = 910),
                              surface_mass_balance = γ * H₀)
        set!(model; H = H₀, u = (x, y) -> γ * x, T = (x, y, ζ) -> ifelse(warm(x, y), Tʷ, Tᶜ))

        (; parameters) = model.thermodynamics
        ρ = model.constants.ice_density
        A = on_architecture(CPU(), shelf.node_area)
        Δζ = diff(collect(znodes(model.σgrid, Face())))
        Eₛ = parameters.heat_capacity * (Tᶜ - parameters.reference_temperature)
        column_energy(E, H) = ρ .* H .* vec(sum(E .* reshape(Δζ, 1, 1, :), dims = 3))

        E₀ = Array(interior(model.thermodynamics.state.E))
        for _ in 1:3
            E = Array(interior(model.thermodynamics.state.E))
            H = on_architecture(CPU(), model.geometry.H.data)
            time_step!(model, Δt)
            r = on_architecture(CPU(), model.thermodynamics.state.front_outflow.data)
            E⁺ = Array(interior(model.thermodynamics.state.E))
            H⁺ = on_architecture(CPU(), model.geometry.H.data)
            change = sum(A .* (column_energy(E⁺, H⁺) .- column_energy(E, H)))
            expected = Δt * sum(A .* (ρ * γ * H₀ * Eₛ .- r .* column_energy(E, H)))
            @test change ≈ expected rtol = 1e-8
        end

        E = Array(interior(model.thermodynamics.state.E))
        @test sum(A .* on_architecture(CPU(), model.thermodynamics.state.front_outflow.data)) ≈ γ * L * L
        @test on_architecture(CPU(), model.geometry.H.data) ≈ fill(H₀, length(A)) rtol = 1e-10
        @test minimum(E) ≥ minimum(E₀) - 1e-9 * maximum(E₀)
        @test maximum(E) ≤ maximum(E₀) + 1e-9 * maximum(E₀)
    end

    @testset "A uniform temperature stays uniform when $(summary(advection)) carries the thickness" for advection in (WENO(order = 3, bounds = (0.0, 1e5)), nothing)
        T₀ = 250
        thermodynamics = EnthalpyThermodynamics(mesh; surface_temperature = T₀, geothermal_flux = 0)
        model = IceSheetModel(mesh; Nσ = 6, thermodynamics, advection)
        set!(model; H = (x, y) -> 800 + 400 * sin(π * x / L) * y / L, u = (x, y) -> 1e-6 * x / L, v = (x, y) -> -1e-6 * y / L, T = T₀)
        for _ in 1:5
            time_step!(model, 1e9)
        end
        @test Array(interior(model.thermodynamics.state.T)) ≈ fill(T₀, Nn, 1, 6) rtol = 1e-10
    end

    @testset "The Arrhenius rate factor of the columns sets the viscosity of the depth-averaged flow" begin
        front = permutedims(hcat(N + 1 .+ (N + 1) .* (0:N-1), N + 1 .+ (N + 1) .* (1:N)))
        shelf = split_square_mesh(N, L; arch, front_segments = front,
                                  constrained = ((x, y) -> x == 0, (x, y) -> y == 0 || y == L))
        solver() = StressBalanceSolver(shelf; linear_iteration_control = Convergence(; reltol = 1e-12, maxiter = 10_000),
                                       picard_iteration_control = Convergence(; reltol = 1e-10, maxiter = 500))
        T(x, y, ζ) = 250 + 15 * x / L + 3 * ζ
        model = IceSheetModel(shelf; Nσ = 6, rheology = GlenFlowLaw(shelf; rate_factor = ArrheniusRateFactor(shelf)),
                              bed = -2000, thermodynamics = EnthalpyThermodynamics(shelf), velocity_solver = solver())
        set!(model; H = 500, T, u = (x, y) -> 1e-9 * x)

        A = Array(interior(model.rheology.rate_factor.field))
        Δζ = diff(collect(znodes(model.σgrid, Face())))
        Aₑ = vec(sum(reshape(Δζ, 1, 1, :) .* A .^ (-1 / 3), dims = 3)) .^ (-3)
        @test A[1, 1, end] != A[1, 1, 1]
        @test Aₑ[end] > Aₑ[1]

        uniform = IceSheetModel(shelf; rheology = GlenFlowLaw(shelf; rate_factor = Aₑ), bed = -2000, velocity_solver = solver())
        set!(uniform; H = 500, u = (x, y) -> 1e-9 * x)
        @test on_architecture(CPU(), model.velocities.u.data) ≈ on_architecture(CPU(), uniform.velocities.u.data) rtol = 1e-8
        @test on_architecture(CPU(), model.auxiliary.η̄H.data) ≈ on_architecture(CPU(), uniform.auxiliary.η̄H.data) rtol = 1e-8
    end

    @testset "A mesh model with thermodynamics restarts from its prognostic state" begin
        front = permutedims(hcat(N + 1 .+ (N + 1) .* (0:N-1), N + 1 .+ (N + 1) .* (1:N)))
        shelf = split_square_mesh(N, L; arch, front_segments = front,
                                  constrained = ((x, y) -> x == 0, (x, y) -> y == 0 || y == L))
        function shelf_model()
            solver = StressBalanceSolver(shelf; linear_iteration_control = Convergence(; reltol = 1e-12, maxiter = 10_000),
                                         picard_iteration_control = Convergence(; reltol = 1e-10, maxiter = 500))
            model = IceSheetModel(shelf; Nσ = 6, rheology = GlenFlowLaw(shelf; rate_factor = ArrheniusRateFactor(shelf)),
                                  bed = -2000, thermodynamics = EnthalpyThermodynamics(shelf; geothermal_flux = 0.05),
                                  velocity_solver = solver)
            set!(model; H = (x, y) -> 600 - 200 * x / L, T = (x, y, ζ) -> 255 + 5 * ζ)
            return model
        end
        model = shelf_model()
        for _ in 1:2
            time_step!(model, 1e8)
        end
        state = deepcopy(Oceananigans.prognostic_state(model))
        for _ in 1:2
            time_step!(model, 1e8)
        end

        restored = shelf_model()
        Oceananigans.restore_prognostic_state!(restored, state)
        for _ in 1:2
            time_step!(restored, 1e8)
        end
        @test restored.clock.time == model.clock.time
        @test Array(interior(restored.thermodynamics.state.E)) ≈ Array(interior(model.thermodynamics.state.E)) rtol = 1e-12
        @test on_architecture(CPU(), restored.geometry.H.data) ≈ on_architecture(CPU(), model.geometry.H.data) rtol = 1e-12
        @test on_architecture(CPU(), restored.velocities.u.data) ≈ on_architecture(CPU(), model.velocities.u.data) rtol = 1e-10
    end

    @testset "Membrane and friction heating on a mesh match the grid for the same flow" begin
        temperature(x, y, ζ) = 250 + 10 * ζ
        grid = RectilinearGrid(arch; size = (N, N), x = (0, L), y = (0, L), topology = (Bounded, Bounded, Flat))
        columns = IceSheetModel(grid; Nσ = 6, rheology = GlenFlowLaw(grid; rate_factor = ArrheniusRateFactor(grid)),
                                friction = WeertmanFriction(grid; coefficient = 3e4), thermodynamics = EnthalpyThermodynamics(grid),
                                advection = UpwindBiased(order = 1))
        model = IceSheetModel(mesh; Nσ = 6, rheology = GlenFlowLaw(mesh; rate_factor = ArrheniusRateFactor(mesh)),
                              friction = WeertmanFriction(mesh; coefficient = 3e4), thermodynamics = EnthalpyThermodynamics(mesh))
        set!(columns; H = 500, T = temperature)
        set!(model; H = 500, T = temperature)
        interior_cells = (2:N-1, 2:N-1)

        function heat_columns!(u, v)
            set!(columns.velocities.u, u)
            set!(columns.velocities.v, v)
            τ, coefficients = Nunatak.ssa_problem!(columns)
            Nunatak.update_stress_balance_coefficients!(VelocityVector(columns.velocities.u, columns.velocities.v), coefficients...)
            Nunatak.compute_strain_heating!(columns.thermodynamics.state.Φ, columns, columns.stress_balance)
            return nothing
        end

        function heat_mesh!(u, v)
            copyto!(model.velocities.u.data, u.(x, y))
            copyto!(model.velocities.v.data, v.(x, y))
            geometry = model.geometry
            Nunatak.update_triangle_stress_balance_coefficients!(VelocityVector(model.velocities.u, model.velocities.v),
                                                                 model.auxiliary.η̄H, model.auxiliary.β, geometry.H,
                                                                 model.rheology, model.friction, geometry.φ, geometry.N)
            Nunatak.compute_strain_heating!(model.thermodynamics.state.Φ, model, model.stress_balance)
            return nothing
        end

        A = Array(interior(model.rheology.rate_factor.field))
        @test A[1, 1, end] != A[1, 1, 1]
        @test Array(interior(columns.rheology.rate_factor.field))[2, 2, :] ≈ A[1, 1, :] rtol = 1e-12

        stretching(x, y) = 3e-11 * x + 1e-11 * y
        shearing(x, y) = -2e-11 * x - 1e-11 * y
        heat_columns!(stretching, shearing)
        heat_mesh!(stretching, shearing)
        Φ = Array(interior(model.thermodynamics.state.Φ))
        Φᶜ = Array(interior(columns.thermodynamics.state.Φ))
        @test maximum(Φ[:, 1, 1]) ≈ minimum(Φ[:, 1, 1]) rtol = 1e-12
        @test Φ[1, 1, end] != Φ[1, 1, 1]
        for k in 1:6
            @test Φᶜ[interior_cells..., k] ≈ fill(Φ[1, 1, k], N - 2, N - 2) rtol = 1e-12
        end

        sliding(x, y) = 3e-6
        crossing(x, y) = -1e-6
        heat_columns!(sliding, crossing)
        heat_mesh!(sliding, crossing)
        cpu(field) = Array(interior(field))
        nodal(field) = reshape(on_architecture(CPU(), field.data), :, 1, 1)
        βᵘ, βᵛ = cpu(columns.auxiliary.βᵘ), cpu(columns.auxiliary.βᵛ)
        u, v = cpu(columns.velocities.u), cpu(columns.velocities.v)
        Fᶜ = [Nunatak.frictional_heating(i, j, βᵘ, βᵛ, u, v) for i in interior_cells[1], j in interior_cells[2]]
        F = [Nunatak.frictional_heating(n, 1, nodal(model.auxiliary.β), nothing, nodal(model.velocities.u), nodal(model.velocities.v)) for n in 1:Nn]
        @test maximum(F) > 0
        @test maximum(F) ≈ minimum(F) rtol = 1e-12
        @test Fᶜ ≈ fill(F[1], N - 2, N - 2) rtol = 1e-12
    end

    @testset "A till sets the effective pressure on a mesh like on the columns of a grid" begin
        Hₙ = @. 800 + 400 * y / L
        till = TillEffectivePressure(mesh; maximum_water_thickness = 1e-3)
        thermodynamics = EnthalpyThermodynamics(mesh; geothermal_flux = 0.08, surface_temperature = 263.15, effective_pressure = till)
        model = IceSheetModel(mesh; Nσ = 8, thermodynamics)
        set!(model; H = (x, y) -> 800 + 400 * y / L, T = 272)

        column_of(x) = clamp(ceil(Int, x), 1, Nn)
        grid = RectilinearGrid(arch; size = (Nn, 1), x = (0, Nn), y = (0, 1), topology = (Periodic, Periodic, Flat))
        grid_thermodynamics = EnthalpyThermodynamics(grid; geothermal_flux = 0.08, surface_temperature = 263.15,
                                                     effective_pressure = TillEffectivePressure(grid; maximum_water_thickness = 1e-3))
        columns = IceSheetModel(grid; Nσ = 8, thermodynamics = grid_thermodynamics, velocity_solver = nothing,
                                advection = UpwindBiased(order = 1))
        set!(columns; H = (x, y) -> Hₙ[column_of(x)], T = 272)

        for _ in 1:5
            time_step!(model, 1e9)
            time_step!(columns, 1e9)
        end

        constants = model.constants
        P₀ = constants.ice_density * constants.gravitational_acceleration .* on_architecture(CPU(), model.geometry.H.data)
        Nᵐ = on_architecture(CPU(), model.geometry.N.data)
        @test maximum(on_architecture(CPU(), model.thermodynamics.state.Hw.data)) > 0
        @test minimum(Nᵐ ./ P₀) < 1 / 2
        @test Nᵐ ≈ vec(Array(interior(columns.geometry.N))) rtol = 1e-12
    end

    @testset "A stretching shelf heats its columns and keeps a finite enthalpy" begin
        front = permutedims(hcat(N + 1 .+ (N + 1) .* (0:N-1), N + 1 .+ (N + 1) .* (1:N)))
        shelf = split_square_mesh(N, L; arch, front_segments = front,
                                  constrained = ((x, y) -> x == 0, (x, y) -> y == 0 || y == L))
        model = IceSheetModel(shelf; rheology = GlenFlowLaw(shelf; rate_factor = 1e-24), bed = -2000,
                              thermodynamics = EnthalpyThermodynamics(shelf))
        set!(model; H = 500, T = 250)
        time_step!(model, 1e7)
        Φ = Array(interior(model.thermodynamics.state.Φ))
        @test all(isfinite, Array(interior(model.thermodynamics.state.E)))
        @test all(≥(0), Φ)
        @test maximum(Φ) > 0
    end
end
