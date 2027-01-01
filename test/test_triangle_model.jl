using Oceananigans.Advection: cell_advection_timescale
using Nunatak: ice_sheet_geometry, ice_sheet_auxiliary_fields, update_geometry!, compute_thickness_tendency!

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

    @testset "The thickness stays fixed without advection" begin
        model = IceSheetModel(mesh; surface_mass_balance = 1e-8, advection = nothing)
        set!(model; H = H₀, u = (x, y) -> 1e-10 * x)
        time_step!(model, 1e8)
        @test all(==(H₀), on_architecture(CPU(), model.geometry.H.data))
        @test model.clock.iteration == 1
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
        @test mesh_volume(model) < V₀
        @test all(≥(0), on_architecture(CPU(), model.geometry.H.data))
    end

    @testset "Sub-grid grounded fraction" begin
        constants = IceSheetConstants(mesh)
        r = constants.ocean_density / constants.ice_density
        b, γ = -1000, 1000
        thickness(H₁) = (x, y) -> H₁ + γ * x / L
        nodal(field) = on_architecture(CPU(), field.data)
        area = on_architecture(CPU(), mesh.node_area)

        function grounded_fraction(grounding, H₁)
            geometry = ice_sheet_geometry(mesh)
            set!(geometry.H, thickness(H₁))
            set!(geometry.b, b)
            update_geometry!(geometry, constants, grounding)
            return nodal(geometry.φ)
        end

        # The flotation function is linear in x, so the grounded area x > xᵍ is exact.
        H₁ = 500
        xᵍ = (-r * b - H₁) / γ * L
        φ = grounded_fraction(SubgridGroundedFraction(), H₁)
        @test 0 < xᵍ < L
        @test sum(area .* φ) ≈ L * (L - xᵍ) rtol = 1e-12
        @test all(0 .≤ φ .≤ 1)
        @test any(0 .< φ .< 1)
        @test sum(area .* grounded_fraction(nothing, H₁)) ≠ sum(area .* φ)

        # A small rise of the ice changes the fraction a little, where the flag jumps.
        δH = 1
        Δφ = grounded_fraction(SubgridGroundedFraction(), H₁ + δH) .- φ
        @test 0 < maximum(Δφ) < 0.1
        @test all(≥(-1e-12), Δφ)

        # Floating nodes with a grounded part keep a positive effective pressure; the others match the nodal value.
        # The grounding line at 0.53 L lies inside the dual cell of the floating nodes at L / 2.
        H₂ = -r * b - γ * 0.53
        φ₂ = grounded_fraction(SubgridGroundedFraction(), H₂)
        geometry = ice_sheet_geometry(mesh)
        set!(geometry.H, thickness(H₂))
        set!(geometry.b, b)
        update_geometry!(geometry, constants, SubgridGroundedFraction())
        g = constants.gravitational_acceleration
        Nⁿ = max.(constants.ice_density * g .* nodal(geometry.H) .+ constants.ocean_density * g * b, 0)
        N = nodal(geometry.N)
        partial = (Nⁿ .== 0) .& (φ₂ .> 0)
        @test any(partial)
        @test all(N[partial] .> 0)
        @test all(N[partial] .≤ maximum(Nⁿ))
        @test N[.!partial] ≈ Nⁿ[.!partial]

        # The melt acts on the floating part of each dual cell only.
        a, m = 2e-8, 5e-9
        model = IceSheetModel(mesh; bed = b, surface_mass_balance = a, basal_melt_rate = m,
                              grounding = SubgridGroundedFraction())
        set!(model; H = thickness(H₁))
        G = NodeField(mesh)
        compute_thickness_tendency!(G, model)
        @test nodal(model.geometry.φ) ≈ φ
        @test sum(area .* nodal(G)) ≈ a * L^2 - m * sum(area .* (1 .- φ)) rtol = 1e-12
        grounded = φ .≈ 1
        @test any(grounded)
        @test nodal(G)[grounded] ≈ fill(a, count(grounded))
        @test model.grounding isa SubgridGroundedFraction
    end
end
