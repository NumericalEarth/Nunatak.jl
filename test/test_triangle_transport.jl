using Oceananigans.Advection: cell_advection_timescale
using Nunatak: compute_thickness_tendency!, mesh_advection

function transported_bump_error(N)
    L, U = 64e3, 1e-5
    mesh = split_square_mesh(N, L; arch)
    bump(x₀) = (x, y) -> 100 * exp(-((x - x₀)^2 + (y - L / 2)^2) / (L / 10)^2)
    H, a, m, G = set!(NodeField(mesh), bump(L / 4)), NodeField(mesh), NodeField(mesh), NodeField(mesh)
    velocities = VelocityVector(mesh)
    set!(velocities.u, U)
    Nt = 5N ÷ 4
    Δt = L / 4 / U / Nt
    minimum_thickness = minimum(H.data)
    for _ in 1:Nt
        compute_thickness_tendency!(G, H, velocities, a, m)
        H.data .+= Δt .* G.data
        minimum_thickness = min(minimum_thickness, minimum(H.data))
    end
    exact = on_architecture(CPU(), set!(NodeField(mesh), bump(L / 2)).data)
    node_area = on_architecture(CPU(), mesh.node_area)
    error = sum(node_area .* abs.(on_architecture(CPU(), H.data) .- exact)) / sum(node_area .* exact)
    return error, minimum_thickness
end

# The same bump carried by a model, with its largest thickness and the largest volume clipped at zero per unit area.
function model_transported_bump(N, advection)
    L, U = 64e3, 1e-5
    mesh = split_square_mesh(N, L; arch)
    bump(x₀) = (x, y) -> 100 * exp(-((x - x₀)^2 + (y - L / 2)^2) / (L / 10)^2)
    model = IceSheetModel(mesh; advection)
    set!(model; H = bump(L / 4), u = U)
    node_area = on_architecture(CPU(), mesh.node_area)
    volume() = sum(node_area .* on_architecture(CPU(), model.geometry.H.data))
    V₀ = volume()
    Nt = 5N ÷ 4
    for _ in 1:Nt
        time_step!(model, L / 4 / U / Nt)
    end
    H = on_architecture(CPU(), model.geometry.H.data)
    exact = on_architecture(CPU(), set!(NodeField(mesh), bump(L / 2)).data)
    error = sum(node_area .* abs.(H .- exact)) / sum(node_area .* exact)
    clipped = maximum(on_architecture(CPU(), model.geometry.clipped_thickness.data))
    return (; error, maximum = maximum(H), clipped, volume_change = volume() / V₀ - 1)
end

@testset "Upwind thickness transport on a triangle mesh" begin
    N, L, U = 16, 64e3, 1e-5
    mesh = split_square_mesh(N, L; arch)
    x, y, node_area = map(a -> on_architecture(CPU(), a), (mesh.x, mesh.y, mesh.node_area))
    interior_nodes = @. (0 < x < L) & (0 < y < L)
    H, a, m, G = NodeField(mesh), NodeField(mesh), NodeField(mesh), NodeField(mesh)
    velocities = VelocityVector(mesh)

    @testset "Volume changes only by the sources" begin
        scrambled(k) = sin.(k .* (1:length(x)))
        set!(H, 500 .* (1 .+ scrambled(7)))
        set!(velocities.u, U .* scrambled(11))
        set!(velocities.v, U .* scrambled(13))
        set!(a, 1e-8 .* (1 .+ scrambled(17)))
        set!(m, 1e-8 .* (1 .+ scrambled(19)))
        compute_thickness_tendency!(G, H, velocities, a, m)
        Ĝ, â, m̂ = map(f -> on_architecture(CPU(), f.data), (G, a, m))
        @test sum(node_area .* Ĝ) ≈ sum(node_area .* (â .- m̂)) atol = 1e-12 * sum(node_area .* abs.(Ĝ))
    end

    @testset "Uniform thickness stays uniform in a divergence-free flow" begin
        set!(H, 500)
        set!(velocities.u, (x, y) -> U * x / L)
        set!(velocities.v, (x, y) -> -U * y / L)
        set!(a, 0)
        set!(m, 0)
        compute_thickness_tendency!(G, H, velocities, a, m)
        Ĝ = on_architecture(CPU(), G.data)
        @test maximum(abs, Ĝ[interior_nodes]) < 1e-12 * 500 * U / L
    end

    @testset "Ice leaves through front segments" begin
        right = findall((x .== L) .& (y .< L))
        front = permutedims(hcat(right, right .+ (N + 1)))
        local H, a, m, G, velocities
        fronted = split_square_mesh(N, L; arch, front_segments = front)
        H, a, m, G = NodeField(fronted), NodeField(fronted), NodeField(fronted), NodeField(fronted)
        velocities = VelocityVector(fronted)
        set!(H, 500)
        set!(velocities.u, U)
        compute_thickness_tendency!(G, H, velocities, a, m)
        @test sum(node_area .* on_architecture(CPU(), G.data)) ≈ -500 * U * L
        set!(velocities.u, -U)
        compute_thickness_tendency!(G, H, velocities, a, m)
        @test sum(node_area .* on_architecture(CPU(), G.data)) ≈ 0 atol = 1e-12 * 500 * U * L
    end

    @testset "A transported bump stays positive and converges at first order" begin
        coarse_error, coarse_minimum = transported_bump_error(32)
        fine_error, fine_minimum = transported_bump_error(64)
        @info "Transported bump, relative L1 error" coarse_error fine_error
        @test coarse_minimum ≥ 0
        @test fine_minimum ≥ 0
        @test fine_error < 0.7 * coarse_error
    end

    @testset "WENO on a mesh, bounds = $bounds" for bounds in (nothing, (0.0, 1e5))
        weno = WENO(; order = 3, bounds)
        advection = mesh_advection(weno, mesh)
        scrambled(k) = sin.(k .* (1:length(x)))

        # Thickness with ice-free nodes in a scrambled flow
        set!(H, max.(0, 500 .* scrambled(7)))
        set!(velocities.u, U .* scrambled(11))
        set!(velocities.v, U .* scrambled(13))
        set!(a, 0)
        set!(m, 0)
        compute_thickness_tendency!(G, H, velocities, a, m; advection)
        Ĥ, Ĝ = map(f -> on_architecture(CPU(), f.data), (H, G))
        @test sum(node_area .* Ĝ) ≈ 0 atol = 1e-12 * sum(node_area .* abs.(Ĝ))
        τ = cell_advection_timescale(mesh, velocities)
        @test isnothing(bounds) || minimum(Ĥ .+ τ / 2 .* Ĝ) ≥ -1e-9

        # A thickness linear in x and y is reconstructed exactly
        set!(H, (x, y) -> 500 + 0.01x + 0.005y)
        set!(velocities.u, U)
        set!(velocities.v, -U / 2)
        compute_thickness_tendency!(G, H, velocities, a, m; advection)
        Ĝ = on_architecture(CPU(), G.data)
        @test all(≈(-0.0075U; rtol = 1e-8), Ĝ[interior_nodes])

        coarse, fine = model_transported_bump(32, weno), model_transported_bump(64, weno)
        upwind = model_transported_bump(64, UpwindBiased(order = 1))
        @info "Transported bump with WENO" bounds coarse fine upwind
        @test fine.error < 0.4 * coarse.error
        @test fine.error < 0.25 * upwind.error
        @test fine.maximum < 100
        @test isnothing(bounds) || abs(fine.volume_change) < 1e-10
        @test isnothing(bounds) || fine.clipped < 1e-6
    end

    @testset "Only first-order upwind and third-order WENO are available" begin
        @test_throws ArgumentError IceSheetModel(mesh; advection = WENO(order = 5))
        @test_throws ArgumentError IceSheetModel(mesh; advection = Centered(order = 2))
    end
end
