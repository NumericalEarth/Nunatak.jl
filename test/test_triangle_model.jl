using Oceananigans.Advection: cell_advection_timescale
using Nunatak: ice_sheet_geometry, ice_sheet_auxiliary_fields

mesh_volume(model) = sum(on_architecture(CPU(), model.grid.node_area) .* on_architecture(CPU(), model.geometry.H.data))

@testset "Ice-sheet model on a triangle mesh" begin
    N, L, H₀ = 8, 40e3, 500
    mesh = split_square_mesh(N, L; arch)
    x = on_architecture(CPU(), mesh.x)

    @testset "A uniform stretching flow thins the ice at the rate of the Runge-Kutta scheme" begin
        ε̇, Δt, Nt = 1e-10, 1e9, 5
        model = IceSheetModel(mesh)
        set!(model; H = H₀, u = (x, y) -> ε̇ * x)
        for _ in 1:Nt
            time_step!(model, Δt)
        end
        z = ε̇ * Δt
        H = on_architecture(CPU(), model.geometry.H.data)
        # Ice piles up at the closed x = L side, downstream of every other node.
        @test maximum(abs, H[x .< L] .- H₀ * (1 - z + z^2 / 2 - z^3 / 6)^Nt) < 1e-12 * H₀
        @test mesh_volume(model) ≈ H₀ * L^2 rtol = 1e-12
        @test model.clock.iteration == Nt
        @test model.clock.time ≈ Nt * Δt
    end

    @testset "Volume changes only by the sources" begin
        a, m, Δt, Nt = 2e-8, 5e-9, 1e8, 4
        model = IceSheetModel(mesh; surface_mass_balance = a, basal_melt_rate = m)
        set!(model; H = (x, y) -> H₀ * (1 + x / L), u = (x, y) -> 1e-10 * x, v = (x, y) -> 1e-10 * (y - L / 2))
        V₀ = mesh_volume(model)
        for _ in 1:Nt
            time_step!(model, Δt)
        end
        @test mesh_volume(model) ≈ V₀ + (a - m) * L^2 * Nt * Δt rtol = 1e-12
        @test all(iszero, on_architecture(CPU(), model.geometry.clipped_thickness.data))
    end

    @testset "The advective time scale halves when the velocity doubles" begin
        model = IceSheetModel(mesh)
        set!(model; u = 1e-6, v = 5e-7)
        τ = cell_advection_timescale(model)
        set!(model; u = 2e-6, v = 1e-6)
        @test 0 < τ < Inf
        @test cell_advection_timescale(model) ≈ τ / 2
    end

    @testset "The velocities are solved again on the stepped thickness of a free shelf" begin
        A, b = 1e-24, -2000
        front = permutedims(hcat(N + 1 .+ (N + 1) .* (0:N-1), N + 1 .+ (N + 1) .* (1:N)))
        shelf = split_square_mesh(N, L; arch, front_segments = front,
                                  constrained = ((x, y) -> x == 0, (x, y) -> y == 0 || y == L))
        solver() = StressBalanceSolver(shelf; linear_iteration_control = Convergence(; reltol = 1e-12, maxiter = 10_000),
                                       picard_iteration_control = Convergence(; reltol = 1e-10, maxiter = 500))
        rheology = GlenFlowLaw(shelf; rate_factor = A)
        model = IceSheetModel(shelf; rheology, bed = b, velocity_solver = solver())
        set!(model; H = H₀, u = (x, y) -> 1e-9 * x)
        u₀ = copy(on_architecture(CPU(), model.velocities.u.data))
        V₀ = mesh_volume(model)
        time_step!(model, cell_advection_timescale(model) / 2)

        geometry, auxiliary = ice_sheet_geometry(shelf), ice_sheet_auxiliary_fields(shelf)
        set!(geometry.H, model.geometry.H.data)
        set!(geometry.b, b)
        velocity = VelocityVector(shelf)
        set!(velocity.u, (x, y) -> 1e-9 * x)
        solve_stress_balance!(velocity, solver(), geometry, auxiliary, rheology, nothing, IceSheetConstants(shelf))

        u₁ = on_architecture(CPU(), model.velocities.u.data)
        û = on_architecture(CPU(), velocity.u.data)
        @test maximum(abs, u₁ .- u₀) > 1e-3 * maximum(abs, u₀)
        @test maximum(abs, u₁ .- û) < 1e-6 * maximum(abs, û)
        @test mesh_volume(model) ≈ V₀ rtol = 1e-12
        @test all(≥(0), on_architecture(CPU(), model.geometry.H.data))
    end
end
