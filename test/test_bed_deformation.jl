using Nunatak: deform_bed!

const seconds_per_year = 365.25 * 86400

# Disc load of Bueler et al. (2007, §6): radius 1000 km and thickness 1000 m on a 4000 km wide grid.
function disc_model(; N = 65, mantle = ViscousHalfSpace(), H₀ = 1000, R = 1e6, L = 4e6)
    grid = RectilinearGrid(arch; size = (N, N), halo = (4, 4), x = (-L / 2, L / 2), y = (-L / 2, L / 2),
                           topology = (Bounded, Bounded, Flat))
    model = IceSheetModel(grid; velocity_solver = nothing, constants = IceSheetConstants(grid; ice_density = 910),
                          bed_deformation = BedDeformation(grid; mantle))
    set!(model; H = (x, y) -> ifelse(x^2 + y^2 ≤ R^2, H₀, 0))
    set!(model.bed_deformation.reference_thickness, 0)
    return model
end

centre_uplift(model) = Array(interior(model.bed))[cld(size(model.grid, 1), 2), cld(size(model.grid, 2), 2), 1]

besselj1(x; Nτ = 400) = sum(cos(τ - x * sin(τ)) for τ in range(0, π; length = Nτ + 1)[1:end-1] .+ π / 2Nτ) / Nτ

# Centre uplift of the disc on the viscous half-space, equation (43) of Bueler et al. (2007), by the midpoint rule.
function disc_centre_uplift(t; H₀ = 1000, R = 1e6, ρᵢ = 910, ρₘ = 3300, g = 9.81, D = 5e24, η = 1e21, κᵐᵃˣ = 2e-4, Nκ = 20000)
    Δκ = κᵐᵃˣ / Nκ
    integral = sum(1:Nκ) do n
        κ = (n - 1 / 2) * Δκ
        β = ρₘ * g + D * κ^4
        return (exp(-β * t / (2η * κ)) - 1) / β * besselj1(κ * R)
    end
    return ρᵢ * g * H₀ * R * integral * Δκ
end

@testset "Bed deformation" begin
    @testset "Disc load matches the viscous half-space solution of Bueler et al. (2007)" begin
        model = disc_model()
        t = 20e3 * seconds_per_year
        time_step!(model, t)
        @test centre_uplift(model) ≈ disc_centre_uplift(t) rtol = 1e-3
    end

    @testset "Wide load approaches local isostasy at equilibrium" begin
        model = disc_model(; R = 1.6e6)
        time_step!(model, 1e7 * seconds_per_year)
        @test centre_uplift(model) ≈ -910 / 3300 * 1000 rtol = 1e-3
    end

    @testset "The uplift under a fixed load does not depend on the time step" begin
        one_step = disc_model()
        ten_steps = disc_model()
        t = 5e3 * seconds_per_year
        time_step!(one_step, t)
        for _ in 1:10
            time_step!(ten_steps, t / 10)
        end
        @test Array(interior(ten_steps.bed)) ≈ Array(interior(one_step.bed)) rtol = 1e-8
    end

    @testset "Relaxed asthenosphere relaxes every wavelength on one time scale" begin
        τ = 3e3 * seconds_per_year
        mantle = RelaxedAsthenosphere(; relaxation_time = τ)
        transient = disc_model(; mantle)
        equilibrium = disc_model(; mantle)
        time_step!(transient, τ)
        time_step!(equilibrium, 1e3τ)
        @test Array(interior(transient.bed)) ≈ (1 - exp(-1)) * Array(interior(equilibrium.bed)) rtol = 1e-8
    end

    @testset "Load from floating ice is the displaced ocean" begin
        grid = RectilinearGrid(arch; size = (16, 16), halo = (4, 4), x = (0, 1.6e6), y = (0, 1.6e6), topology = (Bounded, Bounded, Flat))
        model = IceSheetModel(grid; velocity_solver = nothing, bed = -1000, bed_deformation = BedDeformation(grid))
        set!(model; H = 0)
        set!(model.geometry.H, 500)
        deform_bed!(model.bed_deformation, model, 1e4 * seconds_per_year)
        @test all(Array(interior(model.bed)) .== -1000)
    end

    @testset "set! resets the reference and the state restores the deformed bed" begin
        model = disc_model()
        time_step!(model, 5e3 * seconds_per_year)
        restored = disc_model()
        Oceananigans.restore_prognostic_state!(restored, Oceananigans.prognostic_state(model))
        @test Array(interior(restored.bed)) == Array(interior(model.bed))
        set!(model; H = 0)
        @test all(iszero, Array(interior(model.bed_deformation.uplift)))
        @test Array(interior(model.bed_deformation.reference_bed)) == Array(interior(restored.bed))
    end

    @testset "Padding below twice the grid is rejected" begin
        grid = RectilinearGrid(arch; size = (4, 4), x = (0, 1), y = (0, 1), topology = (Bounded, Bounded, Flat))
        @test_throws ArgumentError BedDeformation(grid; padding = 1)
    end
end
