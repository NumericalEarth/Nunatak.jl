using Enzyme
using Nunatak: ice_sheet_velocities, ice_sheet_auxiliary_fields, update_diva_coefficients!, compute_velocity_profile!, ssa_operator!
using Oceananigans.Advection: cell_advection_timescale
using Oceananigans.Diagnostics: cell_diffusion_timescale
using Oceananigans.TimeSteppers: update_state!

function sum_of_squares(f)
    Nx, Ny, _ = size(f)
    J = zero(eltype(f))
    for j in 1:Ny, i in 1:Nx
        @inbounds J += f[i, j, 1]^2
    end
    return J
end

function driving_stress_cost(τ, H, s)
    fill_halo_regions!(H)
    toy_driving_stress!(τ, H, s)
    return sum_of_squares(τ)
end

function grounded_fraction_cost(φ, φᵘ, φᵛ, constants, H, b)
    fill_halo_regions!(H)
    Nunatak.compute_grounded_fractions!(φ, φᵘ, φᵛ, SubgridGroundedFraction(), H, b, constants)
    return sum_of_squares(φ) + sum_of_squares(φᵘ) + sum_of_squares(φᵛ)
end

function velocity_cost(x, solver, b, ηH)
    fill_halo_regions!(ηH)
    fill!(x, 0)
    solve!(x, solver, b, ηH)
    return sum_of_squares(x.u) + sum_of_squares(x.v)
end

function ssa_velocity_cost(x, solver, b, η̄H, η̄Hᶠᶠ, βᵘ, βᵛ)
    fill_halo_regions!((η̄H, η̄Hᶠᶠ, βᵘ, βᵛ))
    fill!(x, 0)
    solve!(x, solver, b, η̄H, η̄Hᶠᶠ, βᵘ, βᵛ, FreeSlipWalls())
    return sum_of_squares(x.u) + sum_of_squares(x.v)
end

function sum_of_column_squares(f)
    Nx, Ny, Nz = size(f)
    J = zero(eltype(f))
    for k in 1:Nz, j in 1:Ny, i in 1:Nx
        @inbounds J += f[i, j, k]^2
    end
    return J
end

function diva_velocity_cost(velocities, picard, solver, τ, η̄H, η̄Hᶠᶠ, βᵘ, βᵛ, ησ, F₂, H, rheology, friction, φᵘ, φᵛ, N, βᵇᵘ, βᵇᵛ)
    (; u, v, uᵇ, vᵇ, uσ, vσ) = velocities
    for field in (u, v, ησ, F₂, βᵇᵘ, βᵇᵛ)
        fill!(field, 0)
    end
    fill_halo_regions!((rheology.rate_factor, friction.coefficient))
    coefficients = (η̄H, η̄Hᶠᶠ, βᵘ, βᵛ, ησ, F₂, H, rheology, friction, φᵘ, φᵛ, N, nothing, βᵇᵘ, βᵇᵛ, uᵇ, vᵇ, FreeSlipWalls())
    picard_solve!(VelocityVector(u, v), picard, solver, update_diva_coefficients!, τ, coefficients...)
    fill_halo_regions!(ησ)
    compute_velocity_profile!(velocities, βᵇᵘ, βᵇᵛ, F₂, ησ, H)
    return sum_of_squares(u) + sum_of_squares(v) + sum_of_column_squares(uσ) + sum_of_column_squares(vσ)
end

# Sliding and deformation of comparable size, so the gradient runs through both βᵇ and the shear integrals.
function diva_problem(; Lx = 8e4, Ly = 6e4, τ₀ = 1e4, picard_control = FixedIterations(3))
    grid = RectilinearGrid(size = (8, 6), x = (0, Lx), y = (0, Ly), topology = (Bounded, Periodic, Flat))
    σgrid = SigmaGrid(grid; Nσ = 6)
    velocities = ice_sheet_velocities(grid, σgrid)
    (; ησ, η̄H, η̄Hᶠᶠ, F₂, βᵘ, βᵛ, βᵇᵘ, βᵇᵛ) = ice_sheet_auxiliary_fields(grid, σgrid)

    H = CenterField(grid)
    set!(H, (x, y) -> 1000 + x / 1e2 + 100 * sin(2π * y / Ly))
    fill_halo_regions!(H)
    φᵘ, φᵛ = XFaceField(grid), YFaceField(grid)
    set!(φᵘ, 1)
    set!(φᵛ, 1)

    Az = (Lx / 8) * (Ly / 6)
    τ = VelocityVector(grid)
    set!(τ.u, (x, y) -> τ₀ * Az * sin(π * x / Lx) * (1 + sin(2π * y / Ly) / 5))
    set!(τ.v, (x, y) -> τ₀ * Az * cos(π * x / Lx) / 5)

    rheology = GlenFlowLaw(grid; rate_factor = (x, y) -> 1e-21 * (1 + cos(2π * y / Ly) / 5), strain_rate_regularization = 1e-16)
    friction = WeertmanFriction(grid; coefficient = (x, y) -> 1e6 * (1 + x / Lx))

    solver = VelocityConjugateGradientSolver(ssa_operator!, grid; iteration_control = Convergence(; reltol = 1e-14, maxiter = 10_000))
    picard = PicardIteration(grid; iteration_control = picard_control)

    return (velocities, picard, solver, τ, η̄H, η̄Hᶠᶠ, βᵘ, βᵛ, ησ, F₂, H, rheology, friction, φᵘ, φᵛ, nothing, βᵇᵘ, βᵇᵛ)
end

function ridge_model(picard_iteration_control; L = 64e3, adjoint_iteration_control = picard_iteration_control,
                     preconditioner = grid -> StressBalanceDiagonalPreconditioner())
    grid = RectilinearGrid(arch; size = (16, 4), halo = (4, 4), x = (0, L), y = (0, 16e3), topology = (Bounded, Periodic, Flat))
    velocity_solver = StressBalanceSolver(grid; linear_iteration_control = Convergence(; reltol = 1e-14, maxiter = 10_000),
                                          picard_iteration_control, adjoint_iteration_control, preconditioner = preconditioner(grid))
    model = IceSheetModel(grid; velocity_solver, rheology = GlenFlowLaw(grid; rate_factor = 1e-24),
                          friction = WeertmanFriction(grid; coefficient = (x, y) -> 3e6 * (1 + x / L)), surface_mass_balance = 1e-8)
    set!(model; H = (x, y) -> 500 + 300 * exp(-((x - L / 2) / 12e3)^2) * (1 + sin(2π * y / 16e3) / 5))
    return model
end

function thickness_cost(model, H₀, Δt, Nt)
    parent(model.geometry.H) .= parent(H₀)
    for _ in 1:Nt
        time_step!(model, Δt)
    end
    return sum_of_squares(model.geometry.H)
end

thickness_sum_of_squares(model) = sum_of_squares(model.geometry.H)

function restored_thickness_cost(model, state₀, H₀, Δt, Nt)
    Oceananigans.restore_prognostic_state!(model, state₀)
    parent(model.geometry.H) .= parent(H₀)
    for _ in 1:Nt
        time_step!(model, Δt)
    end
    return sum_of_squares(model.geometry.H)
end

# Diagnosed velocities must come from H₀, not from the end of the previous evaluation.
function diagnosed_thickness_cost(model, H₀, Δt, Nt)
    parent(model.geometry.H) .= parent(H₀)
    update_state!(model)
    for _ in 1:Nt
        time_step!(model, Δt)
    end
    return sum_of_squares(model.geometry.H)
end

function energy_cost(model, H₀, E₀, mᵍ₀, Δt, Nt)
    (; E, Hw, mᵍ, Hⁿ) = model.thermodynamics.state
    parent(model.geometry.H) .= parent(H₀)
    parent(Hⁿ) .= parent(H₀)
    parent(E) .= parent(E₀)
    parent(mᵍ) .= parent(mᵍ₀)
    fill!(Hw, 0)
    for _ in 1:Nt
        time_step!(model, Δt)
    end
    return sum_of_column_squares(E) / 1e8 + sum_of_squares(Hw) + sum_of_squares(model.geometry.H) / 1e6
end

function ice_cap_velocity_cost(model, H₀)
    parent(model.geometry.H) .= parent(H₀)
    fill!(model.velocities.u, 0)
    fill!(model.velocities.v, 0)
    Oceananigans.TimeSteppers.update_state!(model)
    return sum_of_squares(model.velocities.u) + sum_of_squares(model.velocities.v)
end

velocity_sum_of_squares(model) = sum_of_squares(model.velocities.u) + sum_of_squares(model.velocities.v)

function weighted_velocity_cost(model, H₀, Wu, Wv)
    ice_cap_velocity_cost(model, H₀)
    return sum(parent(Wu) .* parent(model.velocities.u)) + sum(parent(Wv) .* parent(model.velocities.v))
end

# One eigencalving step from the front `(H, μ, Hʳ)`.
function calving_cost(model, front₀, Δt)
    H₀, μ₀, Hʳ₀ = front₀
    parent(model.geometry.H) .= parent(H₀)
    parent(model.geometry.ice_mask) .= parent(μ₀)
    parent(model.geometry.front_thickness) .= parent(Hʳ₀)
    fill!(model.masking.calved_thickness, 0)
    Nunatak.advance_front!(model.masking, model, Δt)
    return sum_of_squares(model.geometry.H)
end

function centered_difference(cost, field, index, h)
    i, j = index
    field[i, j, 1] += h
    J⁺ = cost()
    field[i, j, 1] -= 2h
    J⁻ = cost()
    field[i, j, 1] += h
    return (J⁺ - J⁻) / 2h
end

@testset "Enzyme gradients" begin
    grid = toy_grid()

    @testset "Driving stress kernel through launch!" begin
        H = Field{Center, Center, Nothing}(grid)
        s = Field{Center, Center, Nothing}(grid)
        τ = Field{Face, Center, Nothing}(grid)
        set!(H, (x, y) -> 1000 + 200 * sin(2π * x) * cos(2π * y))
        set!(s, (x, y) -> 1e-3 * cos(2π * x) + 1e-4 * sin(2π * y))
        fill_halo_regions!(s)

        dH = Enzyme.make_zero(H)
        dτ = Enzyme.make_zero(τ)
        autodiff(set_runtime_activity(Reverse), driving_stress_cost, Active,
                 Duplicated(τ, dτ), Duplicated(H, dH), Const(s))

        for index in ((1, 1), (3, 5), (8, 2))
            fd = centered_difference(() -> driving_stress_cost(τ, H, s), H, index, 1.0)
            ad = dH[index..., 1]
            @info "∂J/∂H" index ad fd
            @test abs(ad - fd) < 1e-6 * abs(fd)
        end
    end

    @testset "Grounded fraction kernels through launch!" begin
        grounding_grid = RectilinearGrid(size = (12, 8), x = (0, 12), y = (0, 8), topology = (Bounded, Periodic, Flat))
        constants = IceSheetConstants(grounding_grid)
        ρ = constants.ice_density / constants.ocean_density
        H, b = CenterField(grounding_grid), CenterField(grounding_grid)
        set!(H, (x, y) -> 1000 + 10x)
        set!(b, (x, y) -> ρ * (30 * (6 + sin(2π * y / 8) - x) - 1000 - 10x))
        fill_halo_regions!(b)
        φ, φᵘ, φᵛ = CenterField(grounding_grid), XFaceField(grounding_grid), YFaceField(grounding_grid)

        dH = Enzyme.make_zero(H)
        autodiff(set_runtime_activity(Reverse), grounded_fraction_cost, Active,
                 Duplicated(φ, Enzyme.make_zero(φ)), Duplicated(φᵘ, Enzyme.make_zero(φᵘ)), Duplicated(φᵛ, Enzyme.make_zero(φᵛ)),
                 Const(constants), Duplicated(H, dH), Const(b))

        for index in ((7, 2), (6, 5), (7, 7))
            fd = centered_difference(() -> grounded_fraction_cost(φ, φᵘ, φᵛ, constants, H, b), H, index, 1e-3)
            ad = dH[index..., 1]
            @info "∂J/∂H through φ" index ad fd
            @test abs(ad - fd) < 1e-6 * abs(fd)
        end
    end

    @testset "Custom adjoint of solve!" begin
        ηH = toy_viscosity(grid)
        b = toy_right_hand_side(grid)
        x = VelocityVector(grid)
        solver = VelocityConjugateGradientSolver(toy_operator!, grid;
                                                 iteration_control = Convergence(; reltol = 1e-14, maxiter = 1000))

        dηH = Enzyme.make_zero(ηH)
        db = Enzyme.make_zero(b)
        dx = Enzyme.make_zero(x)
        autodiff(set_runtime_activity(Reverse), velocity_cost, Active,
                 Duplicated(x, dx), Const(solver), Duplicated(b, db), Duplicated(ηH, dηH))

        cost() = velocity_cost(x, solver, b, ηH)

        for index in ((1, 1), (4, 6), (7, 3))
            fd = centered_difference(cost, ηH, index, 1e-4)
            ad = dηH[index..., 1]
            @info "∂J/∂ηH" index ad fd
            @test abs(ad - fd) < 1e-6 * abs(fd)
        end

        fd = centered_difference(cost, b.u, (2, 3), 1e-4)
        ad = db.u[2, 3, 1]
        @info "∂J/∂bᵘ" ad fd
        @test abs(ad - fd) < 1e-6 * abs(fd)
    end

    @testset "Custom adjoint of solve! through the SSA operator" for preconditioner in
            (grid -> StressBalanceDiagonalPreconditioner(), StressBalanceMultigridPreconditioner)
        grid = RectilinearGrid(size = (8, 6), x = (0, 1), y = (0, 1), topology = (Bounded, Periodic, Flat))
        coefficients = ssa_coefficients(grid)
        b = toy_right_hand_side(grid)
        x = VelocityVector(grid)
        solver = VelocityConjugateGradientSolver(ssa_operator!, grid; preconditioner = preconditioner(grid),
                                                 iteration_control = Convergence(; reltol = 1e-14, maxiter = 10_000))

        shadows = map(Enzyme.make_zero, coefficients)
        autodiff(set_runtime_activity(Reverse), ssa_velocity_cost, Active,
                 Duplicated(x, Enzyme.make_zero(x)), Const(solver), Duplicated(b, Enzyme.make_zero(b)),
                 map(Duplicated, coefficients, shadows)...)

        # Free-slip walls leave the y-mean v mode resisted only by drag, so Float64 differences drown in roundoff.
        big_grid = RectilinearGrid(BigFloat; size = (8, 6), x = (0, 1), y = (0, 1), topology = (Bounded, Periodic, Flat))
        big_coefficients = ssa_coefficients(big_grid)
        big_b = toy_right_hand_side(big_grid)
        big_x = VelocityVector(big_grid)
        big_solver = VelocityConjugateGradientSolver(ssa_operator!, big_grid;
                                                     iteration_control = Convergence(; reltol = big"1e-40", maxiter = 10_000))
        cost() = ssa_velocity_cost(big_x, big_solver, big_b, big_coefficients...)

        dη̄H, dη̄Hᶠᶠ, dβᵘ, dβᵛ = shadows
        for (name, field, shadow, index) in (("η̄H", big_coefficients[1], dη̄H, (3, 2)),
                                             ("η̄Hᶠᶠ", big_coefficients[2], dη̄Hᶠᶠ, (4, 5)),
                                             ("βᵘ", big_coefficients[3], dβᵘ, (5, 3)),
                                             ("βᵛ", big_coefficients[4], dβᵛ, (2, 4)))
            fd = centered_difference(cost, field, index, big"1e-15")
            ad = shadow[index..., 1]
            @info "∂J/∂$name" index ad fd
            @test abs(ad - fd) < 1e-6 * abs(fd)
        end
    end

    @testset "DIVA Picard iterations through update_diva_coefficients! and solve!" begin
        problem = diva_problem()
        velocities, picard, solver, τ = problem[1:4]
        rheology, friction = problem[12:13]
        shadows = map(Enzyme.make_zero, problem)
        arguments = map(problem, shadows) do value, shadow
            value isa Union{Nothing, PicardIteration, VelocityConjugateGradientSolver} ? Const(value) : Duplicated(value, shadow)
        end
        autodiff(set_runtime_activity(Reverse), diva_velocity_cost, Active, arguments...)

        cost() = diva_velocity_cost(problem...)
        dA, dC = shadows[12].rate_factor, shadows[13].coefficient
        for (name, field, shadow, index) in (("A", rheology.rate_factor, dA, (3, 2)),
                                             ("A", rheology.rate_factor, dA, (6, 5)),
                                             ("C", friction.coefficient, dC, (4, 3)),
                                             ("C", friction.coefficient, dC, (7, 6)))
            fd = centered_difference(cost, field, index, 1e-4 * field[index..., 1])
            ad = shadow[index..., 1]
            @info "∂J/∂$name through DIVA" index ad fd
            @test abs(ad - fd) < 1e-6 * abs(fd)
        end
    end

    @testset "Fixed-point adjoint of converged DIVA Picard iterations" begin
        problem = diva_problem(; picard_control = Convergence(; reltol = 1e-12, maxiter = 300))
        rheology, friction = problem[12:13]
        shadows = map(Enzyme.make_zero, problem)
        arguments = map(problem, shadows) do value, shadow
            value isa Union{Nothing, PicardIteration, VelocityConjugateGradientSolver} ? Const(value) : Duplicated(value, shadow)
        end
        autodiff(set_runtime_activity(Reverse), diva_velocity_cost, Active, arguments...)

        cost() = diva_velocity_cost(problem...)
        dA, dC = shadows[12].rate_factor, shadows[13].coefficient
        for (name, field, shadow, index) in (("A", rheology.rate_factor, dA, (3, 2)),
                                             ("A", rheology.rate_factor, dA, (6, 5)),
                                             ("C", friction.coefficient, dC, (4, 3)),
                                             ("C", friction.coefficient, dC, (7, 6)))
            fd = centered_difference(cost, field, index, 1e-4 * field[index..., 1])
            ad = shadow[index..., 1]
            @info "∂J/∂$name through converged DIVA" index ad fd
            @test abs(ad - fd) < 1e-6 * abs(fd)
        end

        taped = diva_problem(; picard_control = FixedIterations(60))
        taped_shadows = map(Enzyme.make_zero, taped)
        taped_arguments = map(taped, taped_shadows) do value, shadow
            value isa Union{Nothing, PicardIteration, VelocityConjugateGradientSolver} ? Const(value) : Duplicated(value, shadow)
        end
        autodiff(set_runtime_activity(Reverse), diva_velocity_cost, Active, taped_arguments...)
        for (fixed_point, unrolled) in ((dA, taped_shadows[12].rate_factor), (dC, taped_shadows[13].coefficient))
            a, b = Array(interior(fixed_point)), Array(interior(unrolled))
            @info "Fixed-point vs taped Picard adjoint" maximum(abs, a .- b) / maximum(abs, b)
            @test a ≈ b rtol = 1e-8
        end
    end

    @testset "Fixed-point adjoint of converged SSA Picard iterations" begin
        model = ridge_model(Convergence(; reltol = 1e-12, maxiter = 300))
        H₀ = deepcopy(model.geometry.H)
        dH₀, dmodel = Enzyme.make_zero(H₀), Enzyme.make_zero(model)
        autodiff(set_runtime_activity(Reverse), ice_cap_velocity_cost, Active, Duplicated(model, dmodel), Duplicated(H₀, dH₀))

        cost() = ice_cap_velocity_cost(model, H₀)
        dC = dmodel.friction.coefficient
        for (name, field, shadow, index) in (("H", H₀, dH₀, (6, 2)),
                                             ("H", H₀, dH₀, (10, 3)),
                                             ("C", model.friction.coefficient, dC, (7, 2)))
            fd = centered_difference(cost, field, index, 1e-4 * field[index..., 1])
            ad = shadow[index..., 1]
            @info "∂J/∂$name through converged SSA" index ad fd
            @test abs(ad - fd) < 1e-5 * abs(fd)
        end

        taped = ridge_model(FixedIterations(60))
        taped_H₀ = deepcopy(taped.geometry.H)
        taped_dH₀, taped_dmodel = Enzyme.make_zero(taped_H₀), Enzyme.make_zero(taped)
        autodiff(set_runtime_activity(Reverse), ice_cap_velocity_cost, Active, Duplicated(taped, taped_dmodel), Duplicated(taped_H₀, taped_dH₀))
        for (fixed_point, unrolled) in ((dH₀, taped_dH₀), (dC, taped_dmodel.friction.coefficient))
            a, b = Array(interior(fixed_point)), Array(interior(unrolled))
            @info "Fixed-point vs taped SSA Picard adjoint" maximum(abs, a .- b) / maximum(abs, b)
            @test a ≈ b rtol = 1e-8
        end
    end

    @testset "Fixed-point SSA adjoint with open sides" begin
        _, model = x_nesting_models(; exponent = 3, preconditioner = grid -> StressBalanceDiagonalPreconditioner())
        H₀ = deepcopy(model.geometry.H)
        dH₀, dmodel = Enzyme.make_zero(H₀), Enzyme.make_zero(model)
        autodiff(set_runtime_activity(Reverse), ice_cap_velocity_cost, Active, Duplicated(model, dmodel), Duplicated(H₀, dH₀))

        cost() = ice_cap_velocity_cost(model, H₀)
        dC = dmodel.friction.coefficient
        for (name, field, shadow, index) in (("H", H₀, dH₀, (1, 5)),
                                             ("H", H₀, dH₀, (16, 9)),
                                             ("C", model.friction.coefficient, dC, (2, 7)),
                                             ("C", model.friction.coefficient, dC, (15, 12)))
            fd = centered_difference(cost, field, index, 1e-4 * field[index..., 1])
            ad = shadow[index..., 1]
            @info "∂J/∂$name through converged SSA with open sides" index ad fd
            @test abs(ad - fd) < 1e-5 * abs(fd)
        end
    end

    @testset "Fixed-point adjoint with the multigrid preconditioner" begin
        gradients = map((grid -> StressBalanceDiagonalPreconditioner(), StressBalanceMultigridPreconditioner)) do preconditioner
            model = ridge_model(Convergence(; reltol = 1e-12, maxiter = 300); preconditioner)
            H₀ = deepcopy(model.geometry.H)
            dH₀, dmodel = Enzyme.make_zero(H₀), Enzyme.make_zero(model)
            autodiff(set_runtime_activity(Reverse), ice_cap_velocity_cost, Active, Duplicated(model, dmodel), Duplicated(H₀, dH₀))
            return Array(interior(dH₀)), Array(interior(dmodel.friction.coefficient))
        end
        for (diagonal, multigrid) in zip(gradients...)
            @info "Multigrid vs diagonal preconditioner SSA adjoint" maximum(abs, multigrid .- diagonal) / maximum(abs, diagonal)
            @test multigrid ≈ diagonal rtol = 1e-8
        end
    end

    @testset "Stress-balance gradient from adjoint Picard steps ($Npicard Picard iterations)" for Npicard in (1, 3)
        model = ridge_model(FixedIterations(Npicard))
        H₀ = deepcopy(model.geometry.H)
        dH₀, dmodel = Enzyme.make_zero(H₀), Enzyme.make_zero(model)
        autodiff(set_runtime_activity(Reverse), ice_cap_velocity_cost, Active, Duplicated(model, dmodel), Duplicated(H₀, dH₀))

        adjoint = ridge_model(FixedIterations(Npicard))
        fill!(adjoint.velocities.u, 0)
        fill!(adjoint.velocities.v, 0)
        dadjoint = Enzyme.make_zero(adjoint)
        J = stress_balance_gradient!(dadjoint, velocity_sum_of_squares, adjoint)
        @test J ≈ ice_cap_velocity_cost(model, H₀) rtol = 1e-12
        for (rules, steps) in ((dH₀, dadjoint.geometry.H), (dmodel.friction.coefficient, dadjoint.friction.coefficient))
            a, b = Array(interior(rules)), Array(interior(steps))
            @info "Adjoint Picard steps vs Enzyme rules" Npicard maximum(abs, a .- b) / maximum(abs, a)
            @test a ≈ b rtol = 1e-10
        end
    end

    @testset "Unconverged fixed-point adjoint warns" begin
        model = ridge_model(Convergence(; reltol = 1e-12, maxiter = 300); adjoint_iteration_control = Convergence(; reltol = 1e-12, maxiter = 1))
        H₀ = deepcopy(model.geometry.H)
        @test_logs (:warn, r"Picard adjoint did not converge") match_mode = :any autodiff(set_runtime_activity(Reverse), ice_cap_velocity_cost, Active,
                                                                                         Duplicated(model, Enzyme.make_zero(model)),
                                                                                         Duplicated(H₀, Enzyme.make_zero(H₀)))
    end

    @testset "Checkpointed gradient through converged Picard and Arrhenius energy steps" begin
        L = 64e3
        grid = RectilinearGrid(arch; size = (16, 4), halo = (4, 4), x = (0, L), y = (0, 16e3), topology = (Bounded, Periodic, Flat))
        velocity_solver = StressBalanceSolver(grid; linear_iteration_control = Convergence(; reltol = 1e-14, maxiter = 10_000),
                                              picard_iteration_control = Convergence(; reltol = 1e-12, maxiter = 300))
        thermodynamics = EnthalpyThermodynamics(grid; geothermal_flux = (x, y) -> 0.06 + 0.3 * x / L, surface_temperature = 255)
        model = IceSheetModel(grid; Nσ = 6, velocity_solver, thermodynamics, rheology = GlenFlowLaw(grid; rate_factor = ArrheniusRateFactor(grid)),
                              friction = WeertmanFriction(grid; coefficient = (x, y) -> 3e6 * (1 + x / L)), surface_mass_balance = 1e-8)
        set!(model; H = (x, y) -> 500 + 300 * exp(-((x - L / 2) / 12e3)^2) * (1 + sin(2π * y / 16e3) / 5),
             T = (x, y, ζ) -> 240 + 30 * (1 - ζ) * (1 + x / L))
        Δt = cell_advection_timescale(model) / 200
        Nt = 4
        state₀ = deepcopy(Oceananigans.prognostic_state(model))
        H₀ = deepcopy(model.geometry.H)
        J₀ = restored_thickness_cost(model, state₀, H₀, Δt, Nt)
        @test restored_thickness_cost(model, state₀, H₀, Δt, Nt) == J₀

        gradients = map((1, Nt)) do checkpoint_interval
            Oceananigans.restore_prognostic_state!(model, state₀)
            dmodel = Enzyme.make_zero(model)
            J = checkpointed_gradient!(dmodel, thickness_sum_of_squares, model, Δt, Nt; checkpoint_interval)
            @test J ≈ J₀
            return Array(interior(dmodel.geometry.H)), Array(interior(dmodel.thermodynamics.geothermal_flux))
        end
        for (one_step, whole_run) in zip(gradients...)
            @info "Checkpoint interval 1 vs $Nt through energy steps" maximum(abs, one_step .- whole_run) / maximum(abs, one_step)
            @test one_step ≈ whole_run rtol = 1e-8
        end
    end

    @testset "Checkpointed gradient through converged Picard time steps" begin
        model = ridge_model(Convergence(; reltol = 1e-12, maxiter = 300))
        update_state!(model)
        Δt = cell_advection_timescale(model) / 200
        Nt = 6
        state₀ = deepcopy(Oceananigans.prognostic_state(model))
        H₀ = deepcopy(model.geometry.H)

        cost() = restored_thickness_cost(model, state₀, H₀, Δt, Nt)
        J₀ = cost()
        Oceananigans.restore_prognostic_state!(model, state₀)
        dmodel = Enzyme.make_zero(model)
        J = checkpointed_gradient!(dmodel, thickness_sum_of_squares, model, Δt, Nt; checkpoint_interval = 2)
        @test J ≈ J₀

        for (name, field, shadow, index) in (("H₀", H₀, dmodel.geometry.H, (6, 2)),
                                             ("H₀", H₀, dmodel.geometry.H, (10, 3)),
                                             ("C", model.friction.coefficient, dmodel.friction.coefficient, (7, 2)),
                                             ("a", model.surface_mass_balance, dmodel.surface_mass_balance, (9, 3)))
            fd = centered_difference(cost, field, index, 1e-4 * abs(field[index..., 1]))
            ad = shadow[index..., 1]
            @info "∂J/∂$name through $Nt checkpointed converged time steps" index ad fd
            @test abs(ad - fd) < 1e-5 * abs(fd)
        end
    end

    @testset "Thickness transport through time_step!" begin
        L = 16e3
        transport_grid = RectilinearGrid(arch; size = (16, 4), halo = (4, 4), x = (0, L), y = (0, 4e3), topology = (Bounded, Periodic, Flat))
        model = IceSheetModel(transport_grid; velocity_solver = nothing, surface_mass_balance = 1e-8,
                              basal_melt_rate = (x, y) -> 1e-9 * x / L)
        set!(model; H = (x, y) -> 100 + 50 * exp(-((x - L / 4) / 2e3)^2), u = (x, y) -> 1e-6 * sin(π * x / L))
        H₀ = deepcopy(model.geometry.H)
        Δt = 0.5 * cell_advection_timescale(model)
        Nt = 8

        dmodel = Enzyme.make_zero(model)
        autodiff(set_runtime_activity(Reverse), thickness_cost, Active,
                 Duplicated(model, dmodel), Const(H₀), Const(Δt), Const(Nt))

        cost() = thickness_cost(model, H₀, Δt, Nt)
        for (name, field, shadow, index) in (("a", model.surface_mass_balance, dmodel.surface_mass_balance, (5, 2)),
                                             ("m", model.basal_melt_rate, dmodel.basal_melt_rate, (9, 3)),
                                             ("u", model.velocities.u, dmodel.velocities.u, (6, 1)),
                                             ("u", model.velocities.u, dmodel.velocities.u, (11, 4)))
            fd = centered_difference(cost, field, index, 1e-6 * abs(field[index..., 1]))
            ad = shadow[index..., 1]
            @info "∂J/∂$name through $Nt time steps" index ad fd
            @test abs(ad - fd) < 1e-6 * abs(fd)
        end

        # Segments of 3, 3 and 2 steps reproduce the gradient taped in one pass.
        parent(model.geometry.H) .= parent(H₀)
        dcheckpointed = Enzyme.make_zero(model)
        J = checkpointed_gradient!(dcheckpointed, thickness_sum_of_squares, model, Δt, Nt; checkpoint_interval = 3)
        @test J ≈ cost()
        for name in (:surface_mass_balance, :basal_melt_rate)
            @test parent(getproperty(dcheckpointed, name)) ≈ parent(getproperty(dmodel, name)) rtol = 1e-12
        end
        @test parent(dcheckpointed.velocities.u) ≈ parent(dmodel.velocities.u) rtol = 1e-12

        for index in ((4, 2), (9, 3))
            fd = centered_difference(cost, H₀, index, 1e-6 * H₀[index..., 1])
            ad = dcheckpointed.geometry.H[index..., 1]
            @info "∂J/∂H₀ through $Nt checkpointed time steps" index ad fd
            @test abs(ad - fd) < 1e-6 * abs(fd)
        end
    end

    @testset "Surface mass balance through the partial-cell front" begin
        Δx, U, Hⁱ = 1e3, 1, 100
        channel_grid = RectilinearGrid(arch; size = (16, 4), halo = (4, 4), x = (0, 16Δx), y = (0, 4Δx), topology = (Bounded, Periodic, Flat))
        model = IceSheetModel(channel_grid; velocity_solver = nothing, advection = UpwindBiased(order = 1),
                              surface_mass_balance = (x, y) -> ifelse(x < Δx, U * Hⁱ / Δx, -1e-6),
                              masking = PartialCellFront(channel_grid))
        set!(model; H = (x, y) -> ifelse(x < 4Δx, Hⁱ, 0), u = (x, y) -> ifelse(0 < x < 16Δx, U, 0))
        H₀ = deepcopy(model.geometry.H)
        state₀ = deepcopy(Oceananigans.prognostic_state(model))
        Δt = Δx / U / 4
        Nt = 6

        dmodel = Enzyme.make_zero(model)
        autodiff(set_runtime_activity(Reverse), thickness_cost, Active,
                 Duplicated(model, dmodel), Const(H₀), Const(Δt), Const(Nt))
        @test !any(isnan, parent(dmodel.surface_mass_balance))

        cost() = (Oceananigans.restore_prognostic_state!(model, state₀); thickness_cost(model, H₀, Δt, Nt))
        for index in ((3, 2), (5, 3))
            fd = centered_difference(cost, model.surface_mass_balance, index, 1e-9)
            ad = dmodel.surface_mass_balance[index..., 1]
            @info "∂J/∂a through the partial-cell front" index ad fd
            @test abs(ad - fd) < 1e-6 * abs(fd)
        end
    end

    @testset "Eigencalving retreat through advance_front!" begin
        Δx, Hⁱ, a, b = 1e3, 100, 1e-9, 1e-9
        calving_grid = RectilinearGrid(arch; size = (12, 6), halo = (4, 4), x = (0, 12Δx), y = (0, 6Δx), topology = (Bounded, Bounded, Flat))
        model = IceSheetModel(calving_grid; velocity_solver = nothing, bed = -500, rheology = GlenFlowLaw(calving_grid; rate_factor = 1e-24),
                              masking = PartialCellFront(calving_grid; calving = EigenCalving(calving_grid; coefficient = 1e13)))
        set!(model; H = (x, y) -> ifelse(x < 4Δx, Hⁱ, 0), u = (x, y) -> a * x, v = (x, y) -> b * y)
        front₀ = deepcopy((model.geometry.H, model.geometry.ice_mask, model.geometry.front_thickness))
        Δt = 1e7

        dmodel = Enzyme.make_zero(model)
        autodiff(set_runtime_activity(Reverse), calving_cost, Active, Duplicated(model, dmodel), Const(front₀), Const(Δt))
        @test !any(isnan, parent(dmodel.velocities.u))

        for index in ((4, 2), (4, 3))
            fd = centered_difference(() -> calving_cost(model, front₀, Δt), model.velocities.u, index, 1e-12)
            ad = dmodel.velocities.u[index..., 1]
            @info "∂J/∂u through eigencalving" index ad fd
            @test fd != 0
            @test abs(ad - fd) < 1e-5 * abs(fd)
        end
    end

    @testset "Shallow-ice thickness evolution through time_step!" begin
        L = 16e3
        sia_grid = RectilinearGrid(arch; size = (16, 4), halo = (4, 4), x = (0, L), y = (0, 4e3), topology = (Bounded, Periodic, Flat))
        model = IceSheetModel(sia_grid; stress_balance = ShallowIce(), rheology = GlenFlowLaw(sia_grid; rate_factor = 1e-24),
                              friction = WeertmanFriction(sia_grid; coefficient = 1e10, exponent = 1),
                              constants = IceSheetConstants(sia_grid; ice_density = 910))
        set!(model; H = (x, y) -> 500 + 300 * exp(-((x - L / 2) / 3e3)^2))
        H₀ = deepcopy(model.geometry.H)
        Δt = cell_diffusion_timescale(model) / 4
        Nt = 6

        dmodel = Enzyme.make_zero(model)
        dH₀ = Enzyme.make_zero(H₀)
        autodiff(set_runtime_activity(Reverse), diagnosed_thickness_cost, Active,
                 Duplicated(model, dmodel), Duplicated(H₀, dH₀), Const(Δt), Const(Nt))

        cost() = diagnosed_thickness_cost(model, H₀, Δt, Nt)
        @test cost() == cost()
        for (name, field, shadow, index) in (("H₀", H₀, dH₀, (6, 2)),
                                             ("H₀", H₀, dH₀, (10, 3)),
                                             ("C", model.friction.coefficient, dmodel.friction.coefficient, (7, 2)))
            fd = centered_difference(cost, field, index, 1e-6 * abs(field[index..., 1]))
            ad = shadow[index..., 1]
            @info "∂J/∂$name through $Nt shallow-ice time steps" index ad fd
            @test abs(ad - fd) < 1e-6 * abs(fd)
        end
    end

    @testset "Ice cap velocities through the smooth ice mask" begin
        model = ice_cap_model(; Nx = 10, masking_kw = (; minimum_thickness = 10, transition_thickness = 400),
                              linear_iteration_control = Convergence(; reltol = 1e-14, maxiter = 10_000),
                              picard_iteration_control = FixedIterations(4))
        H₀ = deepcopy(model.geometry.H)
        dH₀ = Enzyme.make_zero(H₀)
        autodiff(set_runtime_activity(Reverse), ice_cap_velocity_cost, Active,
                 Duplicated(model, Enzyme.make_zero(model)), Duplicated(H₀, dH₀))

        cost() = ice_cap_velocity_cost(model, H₀)
        for index in ((4, 3), (5, 5))
            fd = centered_difference(cost, H₀, index, 1e-4 * H₀[index..., 1])
            ad = dH₀[index..., 1]
            @info "∂J/∂H through the ice mask" index ad fd
            @test abs(ad - fd) < 1e-5 * abs(fd)
        end
    end

    @testset "Marine ice velocities across the grounding line (driving_stress = $driving_stress)" for driving_stress in (false, true)
        marine_grid = RectilinearGrid(arch; size = (16, 4), halo = (4, 4), x = (0, 64e3), y = (0, 16e3), topology = (Bounded, Bounded, Flat))
        velocity_solver = StressBalanceSolver(marine_grid; linear_iteration_control = Convergence(; reltol = 1e-14, maxiter = 10_000),
                                              picard_iteration_control = FixedIterations(4))
        model = IceSheetModel(marine_grid; velocity_solver, rheology = GlenFlowLaw(marine_grid; rate_factor = 1e-24),
                              friction = WeertmanFriction(marine_grid; coefficient = 3e6),
                              grounding = SubgridGroundedFraction(; driving_stress), bed = (x, y) -> -200 - 1e-2 * x)
        set!(model; H = (x, y) -> ifelse(x < 56e3, 1000 - 1e-2 * x - 100 * ((y - 8e3) / 8e3)^2, 0))
        φ = Array(interior(model.geometry.φ))
        @test 0 < φ[9, 2, 1] < 1 && 0 < φ[10, 2, 1] < 1

        H₀ = deepcopy(model.geometry.H)
        dH₀ = Enzyme.make_zero(H₀)
        autodiff(set_runtime_activity(Reverse), ice_cap_velocity_cost, Active,
                 Duplicated(model, Enzyme.make_zero(model)), Duplicated(H₀, dH₀))

        cost() = ice_cap_velocity_cost(model, H₀)
        for index in ((8, 2), (9, 3), (10, 2), (12, 2))
            fd = centered_difference(cost, H₀, index, 1e-4 * H₀[index..., 1])
            ad = dH₀[index..., 1]
            @info "∂J/∂H across the grounding line" index φ[index..., 1] ad fd
            @test abs(ad - fd) < 1e-4 * abs(fd)
        end
    end

    # Closed-wall faces are identity rows of the SSA operator, so a large cotangent there must not set the adjoint tolerance.
    @testset "Velocity gradient with a large cotangent on closed-wall faces" begin
        shelf_grid = RectilinearGrid(arch; size = (16, 8), halo = (4, 4), x = (0, 64e3), y = (0, 32e3), topology = (Bounded, Bounded, Flat))
        velocity_solver = StressBalanceSolver(shelf_grid; linear_iteration_control = Convergence(; reltol = 1e-13, maxiter = 10_000),
                                              picard_iteration_control = Convergence(; reltol = 1e-12, maxiter = 500))
        model = IceSheetModel(shelf_grid; Nσ = 4, velocity_solver, rheology = GlenFlowLaw(shelf_grid; rate_factor = 1e-24),
                              friction = WeertmanFriction(shelf_grid; coefficient = 1e6, exponent = 1),
                              bed = (x, y) -> -200 - 2e-3 * x, stress_balance = DepthIntegrated(side_walls = NoSlipWalls()))
        set!(model; H = (x, y) -> 400 - 3e-3 * x)
        H₀ = deepcopy(model.geometry.H)

        Wu, Wv = Enzyme.make_zero(model.velocities.u), Enzyme.make_zero(model.velocities.v)
        interior(Wu) .= 1
        interior(Wv) .= 1
        view(interior(Wu), 1, :, 1) .= 1e5
        view(interior(Wv), :, 1, 1) .= 1e5

        dmodel = Enzyme.make_zero(model)
        autodiff(set_runtime_activity(Reverse), weighted_velocity_cost, Active,
                 Duplicated(model, dmodel), Const(H₀), Const(Wu), Const(Wv))

        cost() = weighted_velocity_cost(model, H₀, Wu, Wv)
        C = model.friction.coefficient
        for index in ((2, 4), (8, 4))
            fd = centered_difference(cost, C, index, 1e-4 * C[index..., 1])
            ad = dmodel.friction.coefficient[index..., 1]
            @info "∂J/∂C with wall-face cotangents" index ad fd
            @test abs(ad - fd) < 1e-5 * abs(fd)
        end
    end

    @testset "Enthalpy, basal water and thickness through time_step!" begin
        L = 16e3
        energy_grid = RectilinearGrid(arch; size = (8, 2), halo = (4, 2), x = (0, L), y = (0, 4e3), topology = (Bounded, Periodic, Flat))
        thermodynamics = EnthalpyThermodynamics(energy_grid; geothermal_flux = (x, y) -> 0.04 + 0.3 * x / L,
                                                surface_temperature = (x, y) -> 250 + 5 * y / 4e3)
        model = IceSheetModel(energy_grid; Nσ = 6, velocity_solver = nothing, thermodynamics, surface_mass_balance = 1e-8,
                              advection = UpwindBiased(order = 1))
        set!(model; H = (x, y) -> 600 + 100 * cos(π * x / L), u = (x, y) -> 3e-6 * sin(π * x / L),
             T = (x, y, ζ) -> 250 + (20 + 6 * x / L) * (1 - ζ))
        (; state) = model.thermodynamics
        H₀, E₀, mᵍ₀ = deepcopy(model.geometry.H), deepcopy(state.E), deepcopy(state.mᵍ)
        Δt = 3e8
        Nt = 4
        @test energy_cost(model, H₀, E₀, mᵍ₀, Δt, Nt) > 0
        Hw = Array(interior(state.Hw))
        @test any(iszero, Hw) && any(>(0), Hw)

        dmodel = Enzyme.make_zero(model)
        autodiff(set_runtime_activity(Reverse), energy_cost, Active, Duplicated(model, dmodel),
                 Const(H₀), Const(E₀), Const(mᵍ₀), Const(Δt), Const(Nt))

        cost() = energy_cost(model, H₀, E₀, mᵍ₀, Δt, Nt)
        dthermodynamics = dmodel.thermodynamics
        for (name, field, shadow, index) in (("G", model.thermodynamics.geothermal_flux, dthermodynamics.geothermal_flux, (2, 1)),
                                             ("G", model.thermodynamics.geothermal_flux, dthermodynamics.geothermal_flux, (7, 2)),
                                             ("Tₛ", model.thermodynamics.surface_temperature, dthermodynamics.surface_temperature, (4, 2)),
                                             ("u", model.velocities.u, dmodel.velocities.u, (5, 1)))
            fd = centered_difference(cost, field, index, 1e-6 * abs(field[index..., 1]))
            ad = shadow[index..., 1]
            @info "∂J/∂$name through $Nt energy steps" index ad fd
            @test abs(ad - fd) < 1e-5 * abs(fd)
        end
    end
end
