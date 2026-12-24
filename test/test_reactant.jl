# Reactant raises KernelAbstractions kernels through CUDA.jl, whatever the target backend.
using CUDA
using Enzyme
using Reactant
using Oceananigans.Architectures: ReactantState
using Oceananigans.TimeSteppers: update_state!

reactant_test_thickness(x, y) = 400 - 3e-3 * x

# Converged linear solves, so the time step does not amplify round-off differences between the two.
fixed_picard_solver(grid) = StressBalanceSolver(grid; linear_iteration_control = FixedIterations(200),
                                                picard_iteration_control = FixedIterations(3))

function reactant_test_shelf(arch; velocity_solver = fixed_picard_solver)
    grid = RectilinearGrid(arch; size = (16, 8), halo = (4, 4), x = (0, 64e3), y = (0, 32e3),
                           topology = (Bounded, Bounded, Flat))
    model = IceSheetModel(grid; Nσ = 4, velocity_solver = velocity_solver(grid),
                          rheology = GlenFlowLaw(grid; rate_factor = 1e-24, exponent = 3),
                          friction = WeertmanFriction(grid; coefficient = 1e6, exponent = 1),
                          bed = (x, y) -> -200 - 2e-3 * x,
                          stress_balance = DepthIntegrated(side_walls = NoSlipWalls()))
    set!(model.geometry.H, reactant_test_thickness)
    return model
end

reactant_velocity_cost(model) = sum(abs2, interior(model.velocities.u)) + sum(abs2, interior(model.velocities.v))

function reactant_velocity_gradient!(dmodel, model, workspace)
    stress_balance_gradient!(dmodel, reactant_velocity_cost, model, workspace)
    return nothing
end

function reactant_solved_velocity_cost(model, H₀)
    parent(model.geometry.H) .= parent(H₀)
    fill!(model.velocities.u, 0)
    fill!(model.velocities.v, 0)
    update_state!(model)
    return reactant_velocity_cost(model)
end

function reactant_evolved_thickness_cost(model, H₀, Δt, Nt)
    parent(model.geometry.H) .= parent(H₀)
    fill!(model.velocities.u, 0)
    fill!(model.velocities.v, 0)
    update_state!(model)
    @trace track_numbers = false for _ in 1:Nt
        time_step!(model, Δt)
    end
    return sum(abs2, interior(model.geometry.H))
end

relative_difference(a, b) = maximum(abs, Array(interior(a)) - Array(interior(b))) / maximum(abs, Array(interior(a)))

@testset "Reactant" begin
    cpu = reactant_test_shelf(CPU())
    traced = reactant_test_shelf(ReactantState())

    update! = @compile raise = true update_state!(traced)
    update!(traced)
    update_state!(cpu)
    @test relative_difference(cpu.velocities.u, traced.velocities.u) < 1e-10
    @test relative_difference(cpu.velocities.v, traced.velocities.v) < 1e-10

    Δt = 3e6
    step! = @compile raise = true time_step!(traced, Δt)
    # Reactant skips the extra update_state! that the first CPU time_step! does at iteration 0.
    cpu.clock.iteration = 1
    step!(traced, Δt)
    time_step!(cpu, Δt)
    @test relative_difference(cpu.geometry.H, traced.geometry.H) < 1e-10
    @test relative_difference(cpu.velocities.u, traced.velocities.u) < 1e-10

    @testset "Stress-balance gradient from adjoint Picard steps" begin
        cpu = reactant_test_shelf(CPU())
        traced = reactant_test_shelf(ReactantState())
        dcpu, dtraced = Enzyme.make_zero(cpu), Enzyme.make_zero(traced)
        stress_balance_gradient!(dcpu, reactant_velocity_cost, cpu)
        workspace = stress_balance_gradient_workspace(traced)
        gradient! = @compile raise = true raise_first = true sync = true reactant_velocity_gradient!(dtraced, traced, workspace)
        gradient!(dtraced, traced, workspace)
        @test relative_difference(dcpu.geometry.H, dtraced.geometry.H) < 1e-10
        @test relative_difference(dcpu.friction.coefficient, dtraced.friction.coefficient) < 1e-10
    end

    converged_solver(grid) =
        StressBalanceSolver(grid; preconditioner = StressBalanceMultigridPreconditioner(grid),
                            linear_iteration_control = Convergence(; reltol = 1e-13, maxiter = 10_000),
                            picard_iteration_control = Convergence(; reltol = 1e-12, maxiter = 500))
    corrected_solver(grid) =
        StressBalanceSolver(grid; preconditioner = StressBalanceMultigridPreconditioner(grid),
                            linear_iteration_control = FixedIterations(60), picard_iteration_control = FixedIterations(30),
                            adjoint_iteration_control = DampedRichardson())

    @testset "Converged-solution gradient from damped Richardson corrections" begin
        cpu = reactant_test_shelf(CPU(); velocity_solver = converged_solver)
        traced = reactant_test_shelf(ReactantState(); velocity_solver = corrected_solver)
        H₀ = set!(Field{Center, Center, Nothing}(cpu.grid), reactant_test_thickness)
        H₀ᵗ = set!(Field{Center, Center, Nothing}(traced.grid), reactant_test_thickness)
        dcpu, dH₀ = Enzyme.make_zero(cpu), Enzyme.make_zero(H₀)
        autodiff(set_runtime_activity(Reverse), reactant_solved_velocity_cost, Active, Duplicated(cpu, dcpu), Duplicated(H₀, dH₀))
        dtraced, dH₀ᵗ = Enzyme.make_zero(traced), Enzyme.make_zero(H₀ᵗ)
        gradient!(model, dmodel, H₀, dH₀) =
            autodiff(set_strong_zero(Reverse), reactant_solved_velocity_cost, Active, Duplicated(model, dmodel), Duplicated(H₀, dH₀))
        compiled! = @compile raise = true raise_first = true sync = true gradient!(traced, dtraced, H₀ᵗ, dH₀ᵗ)
        compiled!(traced, dtraced, H₀ᵗ, dH₀ᵗ)
        @test relative_difference(dH₀, dH₀ᵗ) < 1e-7
    end

    @testset "Gradient through time steps with damped Richardson corrections" begin
        Δt, Nt = 3e5, 1
        cpu = reactant_test_shelf(CPU(); velocity_solver = converged_solver)
        traced = reactant_test_shelf(ReactantState(); velocity_solver = corrected_solver)
        cpu.clock.iteration = 1
        H₀ = set!(Field{Center, Center, Nothing}(cpu.grid), reactant_test_thickness)
        H₀ᵗ = set!(Field{Center, Center, Nothing}(traced.grid), reactant_test_thickness)
        dcpu, dH₀ = Enzyme.make_zero(cpu), Enzyme.make_zero(H₀)
        autodiff(set_runtime_activity(Reverse), reactant_evolved_thickness_cost, Active,
                 Duplicated(cpu, dcpu), Duplicated(H₀, dH₀), Const(Δt), Const(Nt))
        dtraced, dH₀ᵗ = Enzyme.make_zero(traced), Enzyme.make_zero(H₀ᵗ)
        gradient!(model, dmodel, H₀, dH₀) =
            autodiff(set_strong_zero(Reverse), reactant_evolved_thickness_cost, Active,
                     Duplicated(model, dmodel), Duplicated(H₀, dH₀), Const(Δt), Const(Nt))
        compiled! = @compile raise = true raise_first = true sync = true gradient!(traced, dtraced, H₀ᵗ, dH₀ᵗ)
        compiled!(traced, dtraced, H₀ᵗ, dH₀ᵗ)
        @test relative_difference(dH₀, dH₀ᵗ) < 1e-7
        @test relative_difference(dcpu.friction.coefficient, dtraced.friction.coefficient) < 1e-7
    end
end
