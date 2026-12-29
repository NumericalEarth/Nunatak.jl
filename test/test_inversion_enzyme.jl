using Enzyme
using Optim: Optim, LBFGS

@testset "Inversions with Enzyme" begin
    for picard_iteration_control in (FixedIterations(20), Convergence(; reltol = 1e-12, maxiter = 200))
        @testset "Gradient of the cost matches finite differences ($(nameof(typeof(picard_iteration_control))) Picard)" begin
            model = inversion_ice_stream(arch; picard_iteration_control)
            solve_stress_balance!(model)
            uᵒ = 1.2 .* Array(interior(model.velocities.u, :, :, 1))
            vᵒ = Array(interior(model.velocities.v, :, :, 1)) .+ 1e-7
            σ = 1e-7
            mask = (x, y) -> x < 90e3
            controls = Control(m -> m.friction.coefficient; transform = ExponentialTransform(3e6), mask,
                               regularization = GradientPenalty(1e-6))
            problem = InverseProblem(model; controls, misfits = VelocityMisfit(uᵒ, vᵒ; uncertainty = σ))

            θ = 0.3 .* sin.(1:length(problem))
            g = similar(θ)
            J = cost_and_gradient!(g, problem, θ)
            @test J ≈ sum(values(last(problem.history)))

            scratch = similar(θ)
            for n in (1, 20, 41)
                δ = 1e-5
                θ⁺, θ⁻ = copy(θ), copy(θ)
                θ⁺[n] += δ
                θ⁻[n] -= δ
                fd = (cost_and_gradient!(scratch, problem, θ⁺) - cost_and_gradient!(scratch, problem, θ⁻)) / 2δ
                @test isapprox(g[n], fd; rtol = 1e-4)
            end
        end
    end

    for picard_iteration_control in (FixedIterations(20), Convergence(; reltol = 1e-12, maxiter = 500))
        @testset "Gradient with flow through open sides ($(nameof(typeof(picard_iteration_control))) Picard)" begin
            _, model = x_nesting_models(; exponent = 3, preconditioner = grid -> StressBalanceDiagonalPreconditioner(), picard_iteration_control)
            uᵒ = 1.2 .* Array(interior(model.velocities.u, :, :, 1))
            vᵒ = Array(interior(model.velocities.v, :, :, 1))
            controls = Control(m -> m.friction.coefficient; transform = ExponentialTransform(1e6))
            problem = InverseProblem(model; controls, misfits = VelocityMisfit(uᵒ, vᵒ; uncertainty = maximum(abs, uᵒ) / 10))

            function forward_misfit(θ)
                set!(problem, θ)
                return Nunatak.Inversions.run_forward!(problem)
            end

            θ = 0.3 .* sin.(1:length(problem))
            g = similar(θ)
            @test cost_and_gradient!(g, problem, θ) ≈ forward_misfit(θ) rtol = 1e-8

            for n in (17, 120, 200)
                δ = 1e-4
                θ⁺, θ⁻ = copy(θ), copy(θ)
                θ⁺[n] += δ
                θ⁻[n] -= δ
                @test g[n] ≈ (forward_misfit(θ⁺) - forward_misfit(θ⁻)) / 2δ rtol = 1e-4
            end
        end
    end

    @testset "L-BFGS recovers friction in a twin experiment" begin
        model = inversion_ice_stream(arch)
        mask = [x < 90e3 for x in xnodes(model.grid, Center()), y in ynodes(model.grid, Center())]
        γ = [0.5 * exp(-((x - 40e3)^2 + (y - 30e3)^2) / 15e3^2) for x in xnodes(model.grid, Center()), y in ynodes(model.grid, Center())]
        set!(model.friction.coefficient, 3e6 .* exp.(γ .* mask))
        solve_stress_balance!(model)
        uᵒ = Array(interior(model.velocities.u, :, :, 1))
        vᵒ = Array(interior(model.velocities.v, :, :, 1))
        σ = 1e-3 * maximum(abs, uᵒ)
        set!(model.friction.coefficient, 3e6)

        controls = Control(m -> m.friction.coefficient; transform = ExponentialTransform(3e6), mask,
                           regularization = GradientPenalty(1e-9))
        problem = InverseProblem(model; controls, misfits = VelocityMisfit(uᵒ, vᵒ; uncertainty = σ))
        result = Optim.optimize(problem, LBFGS(), Optim.Options(iterations = 30))

        J₀ = sum(values(first(problem.history)))
        @test Optim.minimum(result) < 1e-3 * J₀
        C = Array(interior(model.friction.coefficient, :, :, 1))
        @test C[1:9, :] ≈ 3e6 .* exp.(reshape(control_vector(problem), 9, 6))
        @test maximum(abs, log.(C[1:9, :] ./ 3e6) .- γ[1:9, :]) < 0.1
    end
end
