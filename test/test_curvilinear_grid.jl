using Nunatak: ssa_operator!, strain_rate_xx, strain_rate_yy, strain_rate_xy, side_walls, x_diagonal, y_diagonal,
               x_absolute_row_sum, y_absolute_row_sum
using Oceananigans.Grids: OrthogonalSphericalShellGrid
using Oceananigans.Operators: Azᶠᶜᶜ, Azᶜᶠᶜ
using Oceananigans.AbstractOperations: KernelFunctionOperation

# Quarter annulus r ∈ [L, 2L], θ ∈ [0, π/2] with exact polar metrics: i runs along r and j along θ.
function quarter_annulus(N; L = 1)
    grid = OrthogonalSphericalShellGrid(CPU(), Float64; size = (N, N, 1), z = 0, halo = (4, 4, 0),
                                        topology = (Bounded, Bounded, Flat))
    Δr, Δθ = L / N, π / 2N
    r(i, ℓ) = L + (i - ifelse(ℓ === :c, 1 / 2, 1)) * Δr
    θ(j, ℓ) = (j - ifelse(ℓ === :c, 1 / 2, 1)) * Δθ
    for (ℓx, ℓy, suffix) in ((:c, :c, "ᶜᶜᵃ"), (:f, :c, "ᶠᶜᵃ"), (:c, :f, "ᶜᶠᵃ"), (:f, :f, "ᶠᶠᵃ"))
        λ, φ, Δx, Δy, Az = (getproperty(grid, Symbol(name, suffix)) for name in ("λ", "φ", "Δx", "Δy", "Az"))
        for j in axes(λ, 2), i in axes(λ, 1)
            ρ, ϑ = r(i, ℓx), θ(j, ℓy)
            λ[i, j], φ[i, j] = ρ * cos(ϑ), ρ * sin(ϑ)
            Δx[i, j], Δy[i, j], Az[i, j] = Δr, ρ * Δθ, ρ * Δr * Δθ
        end
    end
    return on_architecture(arch, grid), (i, j) -> (r(i, :f), θ(j, :c)), (i, j) -> (r(i, :c), θ(j, :f))
end

# Radial and azimuthal components of a Cartesian vector field F at the u and v points, times an optional weight.
function polar_components(grid, uᵖ, vᵖ, F; weight = (i, j, ℓ) -> 1)
    Nx, Ny = size(grid, 1), size(grid, 2)
    radial(r, θ) = (X = F(r * cos(θ), r * sin(θ)); X[1] * cos(θ) + X[2] * sin(θ))
    azimuthal(r, θ) = (X = F(r * cos(θ), r * sin(θ)); X[2] * cos(θ) - X[1] * sin(θ))
    u = [weight(i, j, :u) * radial(uᵖ(i, j)...) for i in 1:Nx+1, j in 1:Ny, k in 1:1]
    v = [weight(i, j, :v) * azimuthal(vᵖ(i, j)...) for i in 1:Nx, j in 1:Ny+1, k in 1:1]
    w = VelocityVector(grid)
    set!(w.u, u)
    set!(w.v, v)
    fill_halo_regions!(w)
    return w
end

function annulus_operator(p, grid; η̄H = 1, β = 1)
    q = VelocityVector(grid)
    fill_halo_regions!(p)
    ssa_operator!(q, p, ssa_coefficients(grid; η̄H, β)..., FreeSlipWalls())
    return q
end

function annulus_manufactured_error(N)
    grid, uᵖ, vᵖ = quarter_annulus(N)
    bump(X, Y) = sin(π * (hypot(X, Y) - 1))^2 * sin(2 * atan(Y, X))^2
    U(X, Y) = bump(X, Y) * cos(2X + Y)
    V(X, Y) = bump(X, Y) * sin(X - 2Y)
    h = 1e-4
    ∂X(f) = (X, Y) -> (f(X + h, Y) - f(X - h, Y)) / 2h
    ∂Y(f) = (X, Y) -> (f(X, Y + h) - f(X, Y - h)) / 2h
    Txx(X, Y) = 2 * (2 * ∂X(U)(X, Y) + ∂Y(V)(X, Y))
    Tyy(X, Y) = 2 * (2 * ∂Y(V)(X, Y) + ∂X(U)(X, Y))
    Txy(X, Y) = ∂Y(U)(X, Y) + ∂X(V)(X, Y)
    forcing(X, Y) = (U(X, Y) - ∂X(Txx)(X, Y) - ∂Y(Txy)(X, Y), V(X, Y) - ∂Y(Tyy)(X, Y) - ∂X(Txy)(X, Y))

    cpu_grid = on_architecture(CPU(), grid)
    area(i, j, ℓ) = ℓ === :u ? Azᶠᶜᶜ(i, j, 1, cpu_grid) : Azᶜᶠᶜ(i, j, 1, cpu_grid)
    rhs = polar_components(grid, uᵖ, vᵖ, forcing; weight = area)
    exact = polar_components(grid, uᵖ, vᵖ, (X, Y) -> (U(X, Y), V(X, Y)))

    solver = VelocityConjugateGradientSolver(ssa_operator!, grid;
                                             iteration_control = Convergence(; reltol = 1e-12, maxiter = 10_000))
    x = VelocityVector(grid)
    solve!(x, solver, rhs, ssa_coefficients(grid; η̄H = 1, β = 1)..., FreeSlipWalls())
    error = max(maximum(abs, Array(interior(x.u)) .- Array(interior(exact.u))),
                maximum(abs, Array(interior(x.v)) .- Array(interior(exact.v))))
    return error / max(maximum(abs, Array(interior(exact.u))), maximum(abs, Array(interior(exact.v))))
end

# Columns of the operator from unit vectors: the u and v rows of every column, on the CPU.
function assembled_operator(grid, coefficients)
    unit = VelocityVector(grid)
    Nu, Nv = length(interior(unit.u)), length(interior(unit.v))
    A = zeros(Nu + Nv, Nu + Nv)
    for n in 1:Nu+Nv
        fill!(unit, 0)
        n ≤ Nu ? (interior(unit.u)[n] = 1) : (interior(unit.v)[n - Nu] = 1)
        column = annulus_operator_with(unit, grid, coefficients)
        A[:, n] = vcat(vec(Array(interior(column.u))), vec(Array(interior(column.v))))
    end
    return A
end

function annulus_operator_with(p, grid, coefficients)
    q = VelocityVector(grid)
    fill_halo_regions!(p)
    ssa_operator!(q, p, coefficients..., FreeSlipWalls())
    return q
end

strain_rate_field(grid, ε̇, LX, LY, args...) = Array(interior(Field(KernelFunctionOperation{LX, LY, Center}(ε̇, grid, args...)), :, :, 1))

@testset "Curvilinear grid" begin
    N = 16
    grid, uᵖ, vᵖ = quarter_annulus(N)

    rotation = polar_components(grid, uᵖ, vᵖ, (X, Y) -> (-Y, X))
    inside = 3:N-2
    for (ε̇, LX, LY, args) in ((strain_rate_xx, Center, Center, ()),
                              (strain_rate_yy, Center, Center, ()),
                              (strain_rate_xy, Face, Face, (FreeSlipWalls(),)))
        @test maximum(abs, strain_rate_field(grid, ε̇, LX, LY, rotation.u, rotation.v, args...)[inside, inside]) < 1e-12
    end

    cpu_grid = on_architecture(CPU(), grid)
    Xᶜ = [cpu_grid.λᶜᶜᵃ[i, j] for i in 1:N, j in 1:N]
    Yᶜ = [cpu_grid.φᶜᶜᵃ[i, j] for i in 1:N, j in 1:N]
    uᵒ, vᵒ = grid_aligned_velocities(grid, ones(N, N), zeros(N, N))
    @test all(isnan, uᵒ[[1, N+1], :]) && all(isnan, vᵒ[:, [1, N+1]])
    @test maximum(abs, uᵒ[2:N, :] .- [cos(last(uᵖ(i, j))) for i in 2:N, j in 1:N]) < 1e-12
    @test maximum(abs, vᵒ[:, 2:N] .+ [sin(last(vᵖ(i, j))) for i in 1:N, j in 2:N]) < 1e-12
    uᵒ, _ = grid_aligned_velocities(grid, -Yᶜ, Xᶜ)
    @test maximum(abs, uᵒ[2:N, :]) < 1e-12

    haloed = OrthogonalSphericalShellGrid(CPU(), Float64; size = (4, 4, 1), z = (0, 1), halo = (4, 4, 1),
                                          topology = (Bounded, Bounded, Flat))
    @test_throws ArgumentError SigmaGrid(haloed)

    p = polar_components(grid, uᵖ, vᵖ, (X, Y) -> (sin(3X) * cos(Y), X * Y - cos(2Y)))
    q = polar_components(grid, uᵖ, vᵖ, (X, Y) -> (exp(-X) * Y, sin(X + 2Y)))
    η̄H(X, Y) = 1 + X^2 + Y^2 / 2
    β(X, Y) = 1 + X * Y
    Ap = annulus_operator(p, grid; η̄H, β)
    Aq = annulus_operator(q, grid; η̄H, β)
    @test dot(Ap, q) ≈ dot(p, Aq) rtol = 1e-12
    @test dot(Ap, p) > 0

    errors = [annulus_manufactured_error(N) for N in (16, 32)]
    @info "Annulus manufactured-solution error" errors ratio = errors[1] / errors[2]
    @test errors[2] < 0.1
    @test errors[1] / errors[2] > 3.5

    ice_grid, _, _ = quarter_annulus(N; L = 1e5)
    model = IceSheetModel(ice_grid; rheology = GlenFlowLaw(ice_grid; rate_factor = 1e-24),
                          friction = WeertmanFriction(ice_grid; coefficient = 3e6))
    @test model.σgrid isa OrthogonalSphericalShellGrid
    @test size(model.velocities.uσ) == (N + 1, N, 10)
    set!(model; H = (X, Y) -> 1000 + hypot(X, Y) / 1e3)
    u, v = Array(interior(model.velocities.u)), Array(interior(model.velocities.v))
    @test model.velocity_solver.iteration > 0
    @test all(isfinite, u) && all(isfinite, v)
    @test maximum(abs, u) > 0
    @test maximum(abs, v) < 1e-8 * maximum(abs, u)

    simulation = Simulation(model; Δt = 1e5, stop_iteration = 3)
    run!(simulation)
    @test all(isfinite, Array(interior(model.geometry.H)))

    if arch isa CPU
        Nᵃ = 6
        small, _, _ = quarter_annulus(Nᵃ)
        coefficients = ssa_coefficients(small; η̄H, β)
        walls = side_walls(FreeSlipWalls())
        A = assembled_operator(small, coefficients)
        u_rows = LinearIndices((Nᵃ + 1, Nᵃ))
        v_rows = LinearIndices((Nᵃ, Nᵃ + 1)) .+ length(u_rows)
        for i in 3:Nᵃ-1, j in 2:Nᵃ-1
            r = u_rows[i, j]
            @test x_diagonal(i, j, 1, small, coefficients[1], coefficients[2], coefficients[3], walls) ≈ A[r, r]
            @test x_absolute_row_sum(i, j, 1, small, coefficients[1], coefficients[2], coefficients[3], walls) ≈ sum(abs, A[r, :])
        end
        for i in 2:Nᵃ-1, j in 3:Nᵃ-1
            r = v_rows[i, j]
            @test y_diagonal(i, j, 1, small, coefficients[1], coefficients[2], coefficients[4], walls) ≈ A[r, r]
            @test y_absolute_row_sum(i, j, 1, small, coefficients[1], coefficients[2], coefficients[4], walls) ≈ sum(abs, A[r, :])
        end
    end

    fine, _, _ = quarter_annulus(32)
    P = StressBalanceMultigridPreconditioner(fine)
    coarse_grid = first(P.levels).grid
    @test coarse_grid isa OrthogonalSphericalShellGrid
    @test size(coarse_grid) == (16, 16, 1)
    reference = on_architecture(CPU(), first(quarter_annulus(16)))
    cpu_coarse_grid = on_architecture(CPU(), coarse_grid)
    for metric in (:Azᶜᶜᵃ, :Δxᶜᶠᵃ, :Δyᶠᶜᵃ, :Δxᶠᶜᵃ, :Δyᶜᶠᵃ, :Azᶠᶜᵃ, :Azᶜᶠᵃ)
        @test [getproperty(cpu_coarse_grid, metric)[i, j] for i in 1:16, j in 1:16] ≈ [getproperty(reference, metric)[i, j] for i in 1:16, j in 1:16]
    end

    iterations = map((StressBalanceDiagonalPreconditioner(), P)) do preconditioner
        coefficients = ssa_coefficients(fine; η̄H, β)
        b = annulus_operator_with(polar_components(fine, quarter_annulus(32)[2:3]..., (X, Y) -> (sin(3X) * cos(Y), X * Y - cos(2Y))), fine, coefficients)
        solver = VelocityConjugateGradientSolver(ssa_operator!, fine; preconditioner,
                                                 iteration_control = Convergence(; reltol = 1e-10, maxiter = 10_000))
        x = VelocityVector(fine)
        solve!(x, solver, b, coefficients..., FreeSlipWalls())
        return solver.iteration, Array(interior(x.u))
    end
    @info "Annulus conjugate-gradient iterations" diagonal = iterations[1][1] multigrid = iterations[2][1]
    @test iterations[2][1] < iterations[1][1]
    @test iterations[2][2] ≈ iterations[1][2] rtol = 1e-6
end
