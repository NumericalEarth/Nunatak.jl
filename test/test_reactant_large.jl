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

@testset "Reactant gradients through converged solves" begin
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
