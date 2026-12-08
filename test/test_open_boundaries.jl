using Oceananigans.BoundaryConditions: NormalFlow, Value
using Oceananigans.Grids: Open, TwoSided, halo_size
using Oceananigans.Advection: cell_advection_timescale
using Oceananigans.TimeSteppers: update_state!

periodic_profile(ξ) = sin(2π * ξ / 64e3)

function nesting_test_model(grid, thickness, bed, coefficient; exponent, preconditioner, shear = nothing, boundary_conditions = NamedTuple())
    velocity_solver = StressBalanceSolver(grid; preconditioner = preconditioner(grid),
                                          linear_iteration_control = Convergence(; reltol = 1e-13, maxiter = 10_000),
                                          picard_iteration_control = Convergence(; reltol = 1e-12, maxiter = 500))
    model = IceSheetModel(grid; Nσ = 4, velocity_solver, boundary_conditions, bed,
                          rheology = GlenFlowLaw(grid; rate_factor = 1e-24, exponent),
                          friction = WeertmanFriction(grid; coefficient, exponent = 1),
                          stress_balance = DepthIntegrated(; shear, side_walls = NoSlipWalls()))
    set!(model.geometry.H, thickness)
    update_state!(model)
    return model
end

boundary_column(a) = on_architecture(arch, reshape(a, :, 1))

# A child on the parent cells o+1:o+16 across the open sides, driven by the parent's normal velocity at the open
# faces and its tangential velocity averaged onto them. Thickness varies only along the open sides.
function x_nesting_models(; o = 8, kwargs...)
    parent_grid = RectilinearGrid(arch; size = (32, 16), halo = (4, 4), x = (0, 64e3), y = (0, 32e3), topology = (Periodic, Bounded, Flat))
    child_grid = RectilinearGrid(arch; size = (16, 16), halo = (4, 4), x = (o * 2e3, (o + 16) * 2e3), y = (0, 32e3),
                                 topology = (TwoSided{Open, Open}, Bounded, Flat))
    thickness(x, y) = 400 + 6e-3 * y
    bed(x, y) = 150 + 100 * periodic_profile(x)
    coefficient(x, y) = 1e6 * (1.5 + periodic_profile(x + 1e4)) * (1 + y / 32e3)
    parent = nesting_test_model(parent_grid, thickness, bed, coefficient; kwargs...)
    u, v = Array(interior(parent.velocities.u)), Array(interior(parent.velocities.v))
    boundary_conditions = (u = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(boundary_column(u[o + 1, :, 1])),
                                                       east = NormalFlowBoundaryCondition(boundary_column(u[o + 17, :, 1]))),
                           v = FieldBoundaryConditions(west = ValueBoundaryCondition(boundary_column((v[o, :, 1] .+ v[o + 1, :, 1]) ./ 2)),
                                                       east = ValueBoundaryCondition(boundary_column((v[o + 16, :, 1] .+ v[o + 17, :, 1]) ./ 2))))
    child = nesting_test_model(child_grid, thickness, bed, coefficient; boundary_conditions, kwargs...)
    return parent, child
end

function self_nesting_errors(::Val{1}; o = 8, kwargs...)
    parent, child = x_nesting_models(; o, kwargs...)
    u, v = Array(interior(parent.velocities.u)), Array(interior(parent.velocities.v))
    return (Array(interior(child.velocities.u)), u[o + 1:o + 17, :, 1:1]), (Array(interior(child.velocities.v)), v[o + 1:o + 16, :, 1:1])
end

function self_nesting_errors(::Val{2}; o = 8, kwargs...)
    parent_grid = RectilinearGrid(arch; size = (16, 32), halo = (4, 4), x = (0, 32e3), y = (0, 64e3), topology = (Bounded, Periodic, Flat))
    child_grid = RectilinearGrid(arch; size = (16, 16), halo = (4, 4), x = (0, 32e3), y = (o * 2e3, (o + 16) * 2e3),
                                 topology = (Bounded, TwoSided{Open, Open}, Flat))
    thickness(x, y) = 400 + 6e-3 * x
    bed(x, y) = 150 + 100 * periodic_profile(y)
    coefficient(x, y) = 1e6 * (1.5 + periodic_profile(y + 1e4)) * (1 + x / 32e3)
    parent = nesting_test_model(parent_grid, thickness, bed, coefficient; kwargs...)
    u, v = Array(interior(parent.velocities.u)), Array(interior(parent.velocities.v))
    boundary_conditions = (u = FieldBoundaryConditions(south = ValueBoundaryCondition(boundary_column((u[:, o, 1] .+ u[:, o + 1, 1]) ./ 2)),
                                                       north = ValueBoundaryCondition(boundary_column((u[:, o + 16, 1] .+ u[:, o + 17, 1]) ./ 2))),
                           v = FieldBoundaryConditions(south = NormalFlowBoundaryCondition(boundary_column(v[:, o + 1, 1])),
                                                       north = NormalFlowBoundaryCondition(boundary_column(v[:, o + 17, 1]))))
    child = nesting_test_model(child_grid, thickness, bed, coefficient; boundary_conditions, kwargs...)
    return (Array(interior(child.velocities.u)), u[:, o + 1:o + 16, 1:1]), (Array(interior(child.velocities.v)), v[:, o + 1:o + 17, 1:1])
end

relative_error((child, parent)) = maximum(abs, child .- parent) / maximum(abs, parent)

# The parent's velocities at the child's open sides as in `x_nesting_models`, and its thickness averaged onto them.
function x_boundary_data(parent, o)
    u, v, H = Array(interior(parent.velocities.u)), Array(interior(parent.velocities.v)), Array(interior(parent.geometry.H))
    return (u = (u[o + 1, :, 1], u[o + 17, :, 1]),
            v = ((v[o, :, 1] .+ v[o + 1, :, 1]) ./ 2, (v[o + 16, :, 1] .+ v[o + 17, :, 1]) ./ 2),
            H = ((H[o, :, 1] .+ H[o + 1, :, 1]) ./ 2, (H[o + 16, :, 1] .+ H[o + 17, :, 1]) ./ 2))
end

function set_boundary_data!(child, data)
    for (field, (west, east)) in ((child.velocities.u, data.u), (child.velocities.v, data.v), (child.geometry.H, data.H))
        copyto!(field.boundary_conditions.west.condition, boundary_column(west))
        copyto!(field.boundary_conditions.east.condition, boundary_column(east))
    end
    return nothing
end

# A child stepped alongside its parent, with the thickness varying across the open sides so that ice flows through them.
function time_stepped_nesting_errors(; o = 8, Nt = 10, exponent = 3, cfl = 1 / 10,
                                     preconditioner = grid -> StressBalanceDiagonalPreconditioner())
    parent_grid = RectilinearGrid(arch; size = (32, 16), halo = (4, 4), x = (0, 64e3), y = (0, 32e3), topology = (Periodic, Bounded, Flat))
    child_grid = RectilinearGrid(arch; size = (16, 16), halo = (4, 4), x = (o * 2e3, (o + 16) * 2e3), y = (0, 32e3),
                                 topology = (TwoSided{Open, Open}, Bounded, Flat))
    thickness(x, y) = 400 + 6e-3 * y + 100 * periodic_profile(x + 2e4)
    bed(x, y) = 150 + 100 * periodic_profile(x)
    coefficient(x, y) = 1e6 * (1.5 + periodic_profile(x + 1e4)) * (1 + y / 32e3)
    parent = nesting_test_model(parent_grid, thickness, bed, coefficient; exponent, preconditioner)

    data = x_boundary_data(parent, o)
    boundary_conditions = (u = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(boundary_column(data.u[1])),
                                                       east = NormalFlowBoundaryCondition(boundary_column(data.u[2]))),
                           v = FieldBoundaryConditions(west = ValueBoundaryCondition(boundary_column(data.v[1])),
                                                       east = ValueBoundaryCondition(boundary_column(data.v[2]))),
                           H = FieldBoundaryConditions(west = ValueBoundaryCondition(boundary_column(data.H[1])),
                                                       east = ValueBoundaryCondition(boundary_column(data.H[2]))))
    child = nesting_test_model(child_grid, thickness, bed, coefficient; exponent, preconditioner, boundary_conditions)

    Δt = cfl * cell_advection_timescale(parent)
    H₀ = Array(interior(parent.geometry.H))[o + 1:o + 16, :, 1:1]
    for _ in 1:Nt
        set_boundary_data!(child, x_boundary_data(parent, o))
        time_step!(child, Δt)
        time_step!(parent, Δt)
    end

    H = Array(interior(parent.geometry.H))[o + 1:o + 16, :, 1:1]
    u = Array(interior(parent.velocities.u))[o + 1:o + 17, :, 1:1]
    change = maximum(abs, H .- H₀)
    return (Array(interior(child.geometry.H)), H), (Array(interior(child.velocities.u)), u), change
end

@testset "Open sides" begin
    @testset "Velocity boundary conditions" begin
        grid = RectilinearGrid(arch; size = (4, 3), x = (0, 1), y = (0, 1), topology = (TwoSided{Open, Open}, Bounded, Flat))
        x = VelocityVector(grid)
        @test x.u.boundary_conditions.west.classification isa NormalFlow
        @test x.v.boundary_conditions.east.classification isa Value
        @test isnothing(x.v.boundary_conditions.south)
        fill!(x, 1)
        fill_halo_regions!(x)
        Hx, Hy, _ = halo_size(grid)
        @test all(iszero, Array(interior(x.u))[[1, 5], :, 1])
        @test all(Array(parent(x.v))[[Hx, Hx + 5], Hy .+ (1:4), 1] .== -1)
    end

    for dimension in (1, 2), exponent in (1, 3),
        (name, preconditioner) in (("diagonal", grid -> StressBalanceDiagonalPreconditioner()), ("multigrid", StressBalanceMultigridPreconditioner))

        @testset "Self nesting across direction $dimension, n = $exponent, $name preconditioner" begin
            u, v = self_nesting_errors(Val(dimension); exponent, preconditioner)
            @info "Child vs parent velocities" dimension exponent name relative_error(u) relative_error(v)
            # With n = 1 the viscosity does not depend on the velocities, so the child's equations are the parent's.
            tolerance = exponent == 1 ? 1e-9 : 1e-4
            @test relative_error(u) < tolerance
            @test relative_error(v) < tolerance
        end
    end

    @testset "Self nesting across direction 1, n = 3, DIVA" begin
        u, v = self_nesting_errors(Val(1); exponent = 3, shear = DIVAShear(), preconditioner = grid -> StressBalanceDiagonalPreconditioner())
        @info "Child vs parent velocities, DIVA" relative_error(u) relative_error(v)
        @test relative_error(u) < 1e-4
        @test relative_error(v) < 1e-4
    end

    # Next to an open side WENO drops order as at a wall, so the child's edge columns differ from the parent's by an
    # amount that does not shrink with Δt. Away from them the child and parent differ only by the order of their steps.
    @testset "Time-stepped self nesting across direction 1, n = 3" begin
        (Hᶜ, Hᵖ), u, change = time_stepped_nesting_errors(; Nt = 10, cfl = 1 / 10)
        (Hᶜ₄, Hᵖ₄), u₄, _ = time_stepped_nesting_errors(; Nt = 40, cfl = 1 / 40)
        interior = 4:13
        interior_error = maximum(abs, view(Hᶜ .- Hᵖ, interior, :, :))
        interior_error₄ = maximum(abs, view(Hᶜ₄ .- Hᵖ₄, interior, :, :))
        @info "Child vs parent after time steps" change interior_error interior_error₄ relative_error(u) relative_error(u₄)
        @test interior_error₄ < interior_error / 3
        @test relative_error(u₄) < relative_error(u) / 3
        @test maximum(abs, Hᶜ₄ .- Hᵖ₄) < 5e-2 * change
    end
end
