function reactant_velocity_gradient!(dmodel, model, workspace)
    stress_balance_gradient!(dmodel, reactant_velocity_cost, model, workspace)
    return nothing
end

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
end
