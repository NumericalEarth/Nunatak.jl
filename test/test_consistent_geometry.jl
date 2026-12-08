using Nunatak: make_consistent_geometry!, compute_grounded_fractions!

@testset "Consistent geometry from category fractions" begin
    grid = RectilinearGrid(arch; size = (6, 2), x = (0, 6), y = (0, 2), topology = (Bounded, Periodic, Flat))
    constants = IceSheetConstants(grid)
    ρw_ρᵢ = constants.ocean_density / constants.ice_density
    H, b, grounded, floating = CenterField(grid), CenterField(grid), CenterField(grid), CenterField(grid)
    H₀ = [800, 800, 500, 500, 300, NaN]
    b₀ = [-800, 100, -300, -1000, -200, -400]
    set!(H, repeat(H₀, 1, 2))
    set!(b, repeat(b₀, 1, 2))
    set!(grounded, repeat([1, 0.8, 0.3, 0, 0.2, 0], 1, 2))
    set!(floating, repeat([0, 0, 0.4, 1, 0.2, 0], 1, 2))

    make_consistent_geometry!(H, b, grounded, floating, constants)
    fill_halo_regions!((H, b))
    Hᶜ, bᶜ = Array(interior(H, :, 1, 1)), Array(interior(b, :, 1, 1))
    f = Hᶜ .+ ρw_ρᵢ .* bᶜ

    @test Hᶜ[1] ≈ 1 + 800ρw_ρᵢ && bᶜ[1] == -800
    @test Hᶜ[2] == 800 && bᶜ[2] == 100
    @test Hᶜ[3] == 500 && f[3] ≈ -1
    @test Hᶜ[4] == 500 && bᶜ[4] == -1000
    @test Hᶜ[5:6] == [0, 0] && bᶜ[5:6] == [-200, -400]
    @test all(f[1:2] .>= 1)
    @test all(f[3:4] .<= -1)

    φ, φᵘ, φᵛ = CenterField(grid), XFaceField(grid), YFaceField(grid)
    compute_grounded_fractions!(φ, φᵘ, φᵛ, SubgridGroundedFraction(), H, b, constants)
    φᵘ = Array(interior(φᵘ, :, 1, 1))
    @test φᵘ[2] == 1
    @test 0 < φᵘ[3] < 1
    @test φᵘ[4] == 0
end
