function floating_shelf(grid; H, bed = -2000)
    model = IceSheetModel(grid; bed, grounding = SubgridGroundedFraction())
    set!(model; H)
    return model
end

melt_factor(model, melt) = melt.exchange_velocity * (model.constants.ocean_density * melt.ocean_heat_capacity /
                                                     (model.constants.ice_density * melt.latent_heat_of_fusion))^2

@testset "Local quadratic basal melt" begin
    grid = RectilinearGrid(arch; size = (4, 4), halo = (4, 4), x = (0, 4e3), y = (0, 4e3), topology = (Bounded, Bounded, Flat))
    model = floating_shelf(grid; H = (x, y) -> x < 3e3 ? 500 : 0)
    TF = Field{Center, Center, Nothing}(grid)
    set!(TF, (x, y) -> x / 1e3)

    melt = QuadraticBasalMelt(grid; exchange_velocity = 3.5e-4, temperature_correction = -1)
    compute_basal_melt_rate!(model, melt, TF)
    m = Array(interior(model.basal_melt_rate, :, 1, 1))
    γ = melt_factor(model, melt)
    @test m[1] == 0
    @test m[2] ≈ γ * 0.5^2
    @test m[3] ≈ γ * 1.5^2
    @test m[4] == 0
end

@testset "Thermal forcing interpolated to the ice base" begin
    grid = RectilinearGrid(arch; size = (4, 4), halo = (4, 4), x = (0, 4e3), y = (0, 4e3), topology = (Bounded, Periodic, Flat))
    ocean_grid = RectilinearGrid(arch; size = (4, 4, 10), x = (0, 4e3), y = (0, 4e3), z = (-1000, 0), topology = (Bounded, Periodic, Bounded))
    TF = CenterField(ocean_grid)
    set!(TF, (x, y, z) -> 1 - z / 500)

    thicknesses = [200, 500, 900, 1100]
    model = floating_shelf(grid; H = (x, y) -> thicknesses[ceil(Int, x / 1e3)])
    melt = QuadraticBasalMelt(grid; exchange_velocity = 3.5e-4)
    compute_basal_melt_rate!(model, melt, TF)

    ρᵢ_ρw = model.constants.ice_density / model.constants.ocean_density
    zᵇ = clamp.(-ρᵢ_ρw .* thicknesses, -950, -50)
    expected = 1 .- zᵇ ./ 500
    @test Array(interior(melt.basal_thermal_forcing, :, 1, 1)) ≈ expected
    @test Array(interior(model.basal_melt_rate, :, 1, 1)) ≈ melt_factor(model, melt) .* expected .^ 2

    wrong_grid = RectilinearGrid(arch; size = (3, 4, 10), x = (0, 4e3), y = (0, 4e3), z = (-1000, 0), topology = (Bounded, Periodic, Bounded))
    @test_throws ArgumentError compute_basal_melt_rate!(model, melt, CenterField(wrong_grid))
end

@testset "Nonlocal quadratic basal melt with sector means" begin
    grid = RectilinearGrid(arch; size = (6, 4), halo = (4, 4), x = (0, 6e3), y = (0, 4e3), topology = (Bounded, Periodic, Flat))
    model = IceSheetModel(grid; bed = (x, y) -> x < 1e3 ? -100 : -2000, grounding = SubgridGroundedFraction())
    set!(model; H = 500)

    TF = Field{Center, Center, Nothing}(grid)
    TF₀ = [10, 1, 3, 0.5, 0.5, -0.5]
    set!(TF, (x, y) -> TF₀[ceil(Int, x / 1e3)])

    melt = QuadraticBasalMelt(grid; exchange_velocity = 3.5e-4, sectors = (x, y) -> x < 3e3 ? 1 : 2,
                              temperature_correction = (x, y) -> x < 3e3 ? 0 : 0.25)
    compute_basal_melt_rate!(model, melt, TF)

    @test melt.Nsectors == 2
    φ = Array(interior(model.geometry.φ, :, 1, 1))
    @test φ[1] > 1 / 2 && φ[3] == 0
    w = 1 .- φ
    sector_mean(range) = sum(w[range] .* TF₀[range]) / sum(w[range])
    TFˢ = Array(interior(melt.sector_thermal_forcing, :, 1, 1))
    @test TFˢ[1:3] ≈ fill(sector_mean(1:3), 3)
    @test TFˢ[4:6] ≈ fill(sector_mean(4:6), 3)
    @test TFˢ[1] < sum(TF₀[1:3]) / 3

    γ = melt_factor(model, melt)
    δT = [0, 0, 0, 0.25, 0.25, 0.25]
    expected = γ .* (TF₀ .+ δT) .* abs.(TFˢ .+ δT)
    @test Array(interior(model.basal_melt_rate, :, 1, 1)) ≈ expected
    @test Array(interior(model.basal_melt_rate, :, 1, 1))[6] < 0
end
