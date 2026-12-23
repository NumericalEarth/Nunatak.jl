using Nunatak.Inversions: bind_to_model, regularize!

function penalty_and_gradient(control, model)
    c = bind_to_model(control, model)
    fill!(c.gradient, 0)
    R = regularize!(c, c.regularization)
    return R, Array(interior(c.gradient, :, :, 1))
end

@testset "Inversions" begin
    @testset "Gradient penalty" begin
        grid = RectilinearGrid(arch; size = (6, 5), halo = (4, 4), x = (0, 3e3), y = (0, 4e3), topology = (Bounded, Bounded, Flat))
        model = (; p = Nunatak.parameter_field(grid, (x, y) -> 2e-3 * x))
        λ = 0.3
        R, _ = penalty_and_gradient(Control(m -> m.p; regularization = GradientPenalty(λ)), model)
        Δx, Δy = 500, 800
        @test R ≈ λ / 2 * (2e-3)^2 * 5 * 5 * Δx * Δy

        set!(model.p, (x, y) -> sin(x / 1e3) * cos(y / 2e3))
        mask = [i + j < 9 for i in 1:6, j in 1:5]
        control = Control(m -> m.p; mask, regularization = GradientPenalty(λ))
        R, g = penalty_and_gradient(control, model)
        p = Array(interior(model.p, :, :, 1))
        for (i, j) in ((2, 2), (3, 4), (5, 3), (6, 5))
            δ = 1e-6
            p⁺, p⁻ = copy(p), copy(p)
            p⁺[i, j] += δ
            p⁻[i, j] -= δ
            set!(model.p, p⁺)
            R⁺, _ = penalty_and_gradient(control, model)
            set!(model.p, p⁻)
            R⁻, _ = penalty_and_gradient(control, model)
            fd = mask[i, j] ? (R⁺ - R⁻) / 2δ : 0.0
            @test isapprox(g[i, j], fd; rtol = 1e-6, atol = 1e-12 * abs(R) / δ)
        end
        set!(model.p, p)
    end

    @testset "Controls and misfits" begin
        model = inversion_ice_stream(arch)
        grounded = (x, y) -> x < 90e3
        controls = Control(m -> m.friction.coefficient; transform = ExponentialTransform(3e6), mask = grounded)
        uᵒ = fill(NaN, 13, 6)
        uᵒ[3:5, 2:4] .= 1e-6
        misfits = VelocityMisfit(uᵒ, zeros(12, 7); uncertainty = (1e-7, Inf))
        problem = InverseProblem(model; controls, misfits)
        @test length(problem) == 9 * 6
        @test sprint(show, problem) == "InverseProblem with 54 control values and 9 observations"

        θ = control_vector(problem)
        @test all(abs.(θ) .< 1e-12)
        set!(problem, fill(log(2), length(θ)))
        C = Array(interior(model.friction.coefficient, :, :, 1))
        @test all(C[1:9, :] .≈ 6e6)
        @test all(C[10:12, :] .≈ 3e6)
    end
end
