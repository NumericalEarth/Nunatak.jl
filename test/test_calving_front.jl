using Nunatak: compute_driving_stress!, compute_surface_elevation!

@testset "Calving front" begin
    @testset "Front force of floating, marine and land cliffs" begin
        Nx, Ny = 6, 4
        grid = RectilinearGrid(arch; size = (Nx, Ny), x = (0, 6e3), y = (0, 4e3), topology = (Bounded, Bounded, Flat))
        ρᵢ, ρw, g, H₀ = 918, 1028, 9.81, 500
        for (b, D) in ((-2000, ρᵢ * H₀ / ρw), (-300, 300), (100, 0))
            H, s, μ = CenterField(grid), CenterField(grid), CenterField(grid)
            set!(H, (x, y) -> ifelse(x < 3e3, H₀, 0))
            set!(μ, (x, y) -> ifelse(x < 3e3, 1, 0))
            # Surface of floating or grounded ice; zero where the open ocean or land is bare.
            set!(s, (x, y) -> ifelse(x < 3e3, max(b + H₀, H₀ * (1 - ρᵢ / ρw)), 0))
            fill_halo_regions!((H, s, μ))
            τ = VelocityVector(grid)
            compute_driving_stress!(τ, H, s, ρᵢ, ρw, g, μ)
            τu = Array(interior(τ.u))
            @test τu[4, :, 1] ≈ fill(1e3 * g * (ρᵢ * H₀^2 - ρw * D^2) / 2, Ny)
            @test all(iszero, τu[5:end, :, 1])
        end
    end

    @testset "Front force is scaled by the mask like the stiffness" begin
        Nx, Ny = 6, 4
        grid = RectilinearGrid(arch; size = (Nx, Ny), x = (0, 6e3), y = (0, 4e3), topology = (Bounded, Bounded, Flat))
        ρᵢ, ρw, g, H₀, μ₀ = 918, 1028, 9.81, 1, 1e-6
        H, s, μ = CenterField(grid), CenterField(grid), CenterField(grid)
        set!(H, (x, y) -> ifelse(x < 3e3, H₀, 0))
        set!(μ, (x, y) -> ifelse(x < 3e3, μ₀, 0))
        set!(s, (x, y) -> ifelse(x < 3e3, H₀ * (1 - ρᵢ / ρw), 0))
        fill_halo_regions!((H, s, μ))
        τ = VelocityVector(grid)
        compute_driving_stress!(τ, H, s, ρᵢ, ρw, g, μ)
        D = ρᵢ * H₀ / ρw
        @test Array(interior(τ.u))[4, :, 1] ≈ fill(μ₀ * 1e3 * g * (ρᵢ * H₀^2 - ρw * D^2) / 2, Ny)
    end

    @testset "A rock wall does not push on the ice below it" begin
        Nx, Δ, ρᵢ, ρw, g, S = 6, 1e3, 918, 1028, 9.81, 0.01
        grid = RectilinearGrid(arch; size = (Nx, Nx), x = (0, Nx * Δ), y = (0, Nx * Δ), topology = (Bounded, Bounded, Flat))
        constants = IceSheetConstants(grid; ice_density = ρᵢ, ocean_density = ρw, gravitational_acceleration = g)
        for along in ((x, y) -> x, (x, y) -> y), H₁ in (1e-6, 200)
            # Ice of thickness H₁ on rock 600 m above sea level, beside a 100 m thick ice shelf
            H, b, s = CenterField(grid), CenterField(grid), CenterField(grid)
            set!(H, (x, y) -> ifelse(along(x, y) < 3e3, H₁, 100))
            set!(b, (x, y) -> ifelse(along(x, y) < 3e3, 600, -500))
            fill_halo_regions!((H, b))
            compute_surface_elevation!(s, SubgridGroundedFraction(), H, b, constants)
            fill_halo_regions!(s)
            drop = 600 + H₁ - (1 - ρᵢ / ρw) * 100
            for bed in (nothing, b)
                τ, τˢ = VelocityVector(grid), VelocityVector(grid)
                compute_driving_stress!(τ, H, s, ρᵢ, ρw, g, nothing, bed)
                compute_driving_stress!(τˢ, H, s, ρᵢ, ρw, g, nothing, bed, S)
                component(τ) = along(1, 0) == 1 ? Array(interior(τ.u))[4, 2, 1] : Array(interior(τ.v))[2, 4, 1]
                @test component(τ) ≈ Δ * ρᵢ * g * H₁ / 2 * drop
                @test component(τˢ) ≈ Δ^2 * ρᵢ * g * H₁ / 2 * S
            end
        end
    end

    @testset "Confined floating shelf matches the analytic spreading rate" begin
        L, x_front, H₀, A, Nx = 64e3, 40e3, 500, 1e-24, 32
        grid = RectilinearGrid(arch; size = (Nx, 4), halo = (4, 4), x = (0, L), y = (0, 4L / Nx), topology = (Bounded, Bounded, Flat))
        velocity_solver = StressBalanceSolver(grid; linear_iteration_control = Convergence(; reltol = 1e-12, maxiter = 10_000),
                                              picard_iteration_control = Convergence(; reltol = 1e-10, maxiter = 500))
        model = IceSheetModel(grid; velocity_solver, rheology = GlenFlowLaw(grid; rate_factor = A),
                              friction = WeertmanFriction(grid; coefficient = 1e6),
                              grounding = SubgridGroundedFraction(), bed = -2000)
        set!(model; H = (x, y) -> ifelse(x < x_front, H₀, 0), u = (x, y) -> 1e-9 * x)
        c = model.constants
        ρ′ = c.ice_density * (1 - c.ice_density / c.ocean_density)
        ε̇ = A * (ρ′ * c.gravitational_acceleration * H₀ / 4)^3
        x = xnodes(grid, Face())
        u = Array(interior(model.velocities.u, :, 2, 1))
        ice = x .<= x_front
        @test maximum(abs, u[ice] .- ε̇ .* x[ice]) / (ε̇ * x_front) < 1e-6
        @test maximum(abs, Array(interior(model.velocities.v))) < 1e-12 * ε̇ * x_front
    end

    @testset "Uniform floating slab spreads isotropically on any front shape" begin
        # Uniform thickness gives an isotropic membrane stress, so u = ε̇ x, v = ε̇ y on any front and fronts are free slip.
        # One quadrant against free-slip walls at x = 0 and y = 0, which remove the rigid translations and rotation.
        Δ, Nx, H₀, A = 10e3, 21, 500, 9.31e-26
        grid = RectilinearGrid(arch; size = (Nx, Nx), halo = (4, 4), x = (0, Nx * Δ), y = (0, Nx * Δ),
                               topology = (Bounded, Bounded, Flat))
        velocity_solver = StressBalanceSolver(grid; linear_iteration_control = Convergence(; reltol = 1e-12, maxiter = 10_000),
                                              picard_iteration_control = Convergence(; reltol = 1e-11, maxiter = 500))
        a = 120e3
        for shape in ((x, y) -> max(abs(x), abs(y)) < a, (x, y) -> abs(x) + abs(y) < sqrt(2) * a, (x, y) -> x^2 + y^2 < (1.2a)^2)
            model = IceSheetModel(grid; velocity_solver, rheology = GlenFlowLaw(grid; rate_factor = A, strain_rate_regularization = 1e-20),
                                  grounding = SubgridGroundedFraction(), masking = PartialCellFront(grid), bed = -2000)
            c = model.constants
            ρ′ = c.ice_density * (1 - c.ice_density / c.ocean_density)
            ε̇ = A * (ρ′ * c.gravitational_acceleration * H₀ / 2)^3 / 9
            set!(model; H = (x, y) -> ifelse(shape(x, y), H₀, 0), u = (x, y) -> ε̇ * x / 2, v = (x, y) -> ε̇ * y / 2)
            μ = Array(interior(model.geometry.ice_mask, :, :, 1))
            u, v = Array(interior(model.velocities.u, :, :, 1)), Array(interior(model.velocities.v, :, :, 1))
            xᶠ, yᶠ = xnodes(grid, Face()), ynodes(grid, Face())
            iceᵘ = [μ[max(i - 1, 1), j] + μ[min(i, Nx), j] > 0 for i in 1:Nx+1, j in 1:Nx]
            iceᵛ = [μ[i, max(j - 1, 1)] + μ[i, min(j, Nx)] > 0 for i in 1:Nx, j in 1:Nx+1]
            @test maximum(abs, (u .- ε̇ .* xᶠ)[iceᵘ]) < 1e-6 * ε̇ * a
            @test maximum(abs, (v .- ε̇ .* yᶠ')[iceᵛ]) < 1e-6 * ε̇ * a
        end
    end

    @testset "Steady shelf with constant flux converges at second order" begin
        # With uH = q and a floating front, ∂u/∂x = A (ρ′ g H / 4)ⁿ fixes H(x); the west wall gives u = q/H - q/H₀.
        L, x_front, H₀, A, n = 256e3, 192e3, 1e3, 1e-25, 3
        q = H₀ * 1e-5
        errors = map((64, 128)) do Nx
            grid = RectilinearGrid(arch; size = (Nx, 4), halo = (4, 4), x = (0, L), y = (0, 4L / Nx), topology = (Bounded, Bounded, Flat))
            velocity_solver = StressBalanceSolver(grid; linear_iteration_control = Convergence(; reltol = 1e-12, maxiter = 20_000),
                                                  picard_iteration_control = Convergence(; reltol = 1e-11, maxiter = 500))
            model = IceSheetModel(grid; velocity_solver, rheology = GlenFlowLaw(grid; rate_factor = A),
                                  friction = WeertmanFriction(grid; coefficient = 1e6),
                                  grounding = SubgridGroundedFraction(), bed = -2000)
            c = model.constants
            ρ′ = c.ice_density * (1 - c.ice_density / c.ocean_density)
            k = (n + 1) * (A / q) * (ρ′ * c.gravitational_acceleration / 4)^n
            H(x) = (H₀^-(n + 1) + k * x)^(-1 / (n + 1))
            set!(model; H = (x, y) -> ifelse(x < x_front, H(x), 0), u = (x, y) -> 1e-9 * x)
            x = xnodes(grid, Face())
            ice = x .<= x_front
            u = Array(interior(model.velocities.u, :, 2, 1))[ice]
            u_exact = q ./ H.(x[ice]) .- q / H₀
            return maximum(abs, u .- u_exact) / maximum(u_exact)
        end
        @test errors[2] < 5e-3
        @test errors[1] / errors[2] > 3
    end
end
