# Channel with a grounded half (bed `b₁`) and a floating half (bed `b₂`), split at x = Nx Δx / 2.
function diagnostics_model(; Nx = 8, Ny = 4, Δx = 1e3, b₁ = 100, b₂ = -1000, masking = grid -> SmoothIceMask(grid))
    grid = RectilinearGrid(arch; size = (Nx, Ny), halo = (4, 4), x = (0, Nx * Δx), y = (0, Ny * Δx),
                           topology = (Bounded, Bounded, Flat))
    bed = (x, y) -> ifelse(x < Nx * Δx / 2, b₁, b₂)
    return IceSheetModel(grid; velocity_solver = nothing, grounding = SubgridGroundedFraction(), bed, masking = masking(grid))
end

@testset "Ice-sheet diagnostics" begin
    Nx, Ny, Δx, H₀ = 8, 4, 1e3, 500
    A = Nx * Ny * Δx^2
    ρw_ρᵢ = 1028 / 918

    @testset "Volume and volume above flotation" begin
        for b₁ in (100, -100)
            model = diagnostics_model(; Nx, Ny, Δx, b₁)
            set!(model; H = H₀)
            @test ice_volume(model) ≈ H₀ * A
            @test volume_above_flotation(model) ≈ (H₀ - ρw_ρᵢ * max(-b₁, 0)) * A / 2
        end
    end

    @testset "Grounded and floating areas add up to the ice-covered area" begin
        model = diagnostics_model(; Nx, Ny, Δx)
        set!(model; H = (x, y) -> ifelse(x < (Nx - 1) * Δx, H₀, 0))
        @test grounded_area(model) + floating_area(model) ≈ (Nx - 1) * Ny * Δx^2
        @test abs(grounded_area(model) - A / 2) ≤ Ny * Δx^2
        @test floating_area(model) > 0
    end

    @testset "Grounding-line flux is the upwind flux across grounded-floating faces" begin
        model = diagnostics_model(; Nx, Ny, Δx)
        for U in (1e-5, -1e-5)
            set!(model; H = H₀, u = U, v = 0)
            @test grounding_line_flux(model) ≈ U * H₀ * Ny * Δx
        end

        grounded = diagnostics_model(; Nx, Ny, Δx, b₂ = 100)
        set!(grounded; H = H₀, u = 1e-5)
        @test grounding_line_flux(grounded) == 0
    end

    @testset "Grounding-line flux in y matches x" begin
        grid = RectilinearGrid(arch; size = (Ny, Nx), halo = (4, 4), x = (0, Ny * Δx), y = (0, Nx * Δx),
                               topology = (Bounded, Bounded, Flat))
        bed = (x, y) -> ifelse(y < Nx * Δx / 2, 100, -1000)
        model = IceSheetModel(grid; velocity_solver = nothing, grounding = SubgridGroundedFraction(), bed)
        set!(model; H = H₀, v = 1e-5)
        @test grounding_line_flux(model) ≈ 1e-5 * H₀ * Ny * Δx
    end

    @testset "Partial front cells count their ice-covered fraction" begin
        model = diagnostics_model(; Nx, Ny, Δx, b₁ = -1000, masking = grid -> PartialCellFront(grid))
        set!(model; H = (x, y) -> ifelse(x < 4Δx, H₀, 0))
        H, Hʳ = model.geometry.H, model.geometry.front_thickness
        interior(H, 5, :, 1) .= H₀ / 4
        interior(Hʳ, 5, :, 1) .= H₀
        fill_halo_regions!((H, Hʳ))
        @test floating_area(model) ≈ (4 + 1 / 4) * Ny * Δx^2
        @test ice_volume(model) ≈ (4 + 1 / 4) * H₀ * Ny * Δx^2
        @test calved_volume(model) == 0
    end
end
