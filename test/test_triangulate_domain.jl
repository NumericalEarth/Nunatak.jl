using DelaunayTriangulation: DelaunayTriangulation

function rectangle_boundary(Lx, Ly)
    return [:free_slip => [(0.0, 0.0), (Lx, 0.0)],
            :front     => [(Lx, 0.0), (Lx, Ly)],
            :free_slip => [(Lx, Ly), (0.0, Ly)],
            :no_slip   => [(0.0, Ly), (0.0, 0.0)]]
end

function element_centroids(x, y, elements)
    xᶜ = [sum(x[elements[:, e]]) / 3 for e in axes(elements, 2)]
    yᶜ = [sum(y[elements[:, e]]) / 3 for e in axes(elements, 2)]
    return xᶜ, yᶜ
end

function minimum_element_angle(x, y, elements)
    θmin = 180.0
    for e in axes(elements, 2), i in 1:3
        n₀, n₁, n₂ = elements[i, e], elements[mod1(i + 1, 3), e], elements[mod1(i + 2, 3), e]
        a = (x[n₁] - x[n₀], y[n₁] - y[n₀])
        b = (x[n₂] - x[n₀], y[n₂] - y[n₀])
        θmin = min(θmin, acosd(clamp((a[1] * b[1] + a[2] * b[2]) / (hypot(a...) * hypot(b...)), -1, 1)))
    end
    return θmin
end

@testset "Triangulated domain" begin
    Lx, Ly = 8.0, 4.0

    @testset "Uniform spacing" begin
        h = 0.5
        mesh = triangulate_domain(arch; boundary = rectangle_boundary(Lx, Ly), spacing = h)
        @test Nunatak.architecture(mesh) == arch
        x, y, elements, area, node_area = map(a -> on_architecture(CPU(), a), (mesh.x, mesh.y, mesh.elements, mesh.area, mesh.node_area))
        front, normals, lengths = map(a -> on_architecture(CPU(), a), (mesh.front_segments, mesh.front_normals, mesh.front_lengths))
        constrained_u, constrained_v = map(a -> on_architecture(CPU(), a), (mesh.constrained_u, mesh.constrained_v))

        @test sum(area) ≈ Lx * Ly
        @test sum(node_area) ≈ Lx * Ly
        @test all(16 .* area .^ 2 .≤ 3h^4 * (1 + 1e-10))
        @test minimum_element_angle(x, y, elements) ≥ 29.9

        maximum_area = sqrt(3) / 4 * h^2
        @test size(elements, 2) ≥ Lx * Ly / maximum_area
        @test size(elements, 2) ≤ 6Lx * Ly / maximum_area

        @test all(x[front] .== Lx)
        @test sum(lengths) ≈ Ly
        @test all(normals[1, :] .≈ 1)
        @test all(abs.(normals[2, :]) .< 1e-12)

        @test constrained_u == (x .== 0)
        @test constrained_v == ((x .== 0) .| (y .== 0) .| (y .== Ly))
    end

    @testset "Graded spacing" begin
        spacing(x, y) = 0.2 + 0.2x
        mesh = triangulate_domain(arch; boundary = rectangle_boundary(Lx, Ly), spacing)
        x, y, elements, area = map(a -> on_architecture(CPU(), a), (mesh.x, mesh.y, mesh.elements, mesh.area))
        xᶜ, yᶜ = element_centroids(x, y, elements)

        @test sum(area) ≈ Lx * Ly
        @test all(16 .* area .^ 2 .≤ 3 .* spacing.(xᶜ, yᶜ) .^ 4 .* (1 + 1e-10))

        fine = xᶜ .< 2
        coarse = xᶜ .> 6
        @test sum(area[fine]) / count(fine) < sum(area[coarse]) / count(coarse) / 3

        uniform = triangulate_domain(arch; boundary = rectangle_boundary(Lx, Ly), spacing = 0.2)
        @test length(mesh.x) < length(uniform.x) / 3
    end

    @testset "Reproducible mesh" begin
        spacing(x, y) = 0.1 + 0.05x
        mesh₁, mesh₂ = (triangulate_domain(arch; boundary = rectangle_boundary(Lx, Ly), spacing) for _ in 1:2)
        @test Array(mesh₁.x) == Array(mesh₂.x)
        @test Array(mesh₁.y) == Array(mesh₂.y)
        @test Array(mesh₁.elements) == Array(mesh₂.elements)
    end

    @testset "Invalid outlines" begin
        open_outline = [:no_slip => [(0.0, 0.0), (Lx, 0.0)], :front => [(Lx, 0.0), (Lx, Ly), (0.0, Ly)]]
        @test_throws ArgumentError triangulate_domain(arch; boundary = open_outline, spacing = 1)

        clockwise = [:no_slip => [(0.0, 0.0), (0.0, Ly), (Lx, Ly)], :front => [(Lx, Ly), (Lx, 0.0), (0.0, 0.0)]]
        @test_throws ArgumentError triangulate_domain(arch; boundary = clockwise, spacing = 1)

        slanted = [:free_slip => [(0.0, 0.0), (Lx, Ly)], :front => [(Lx, Ly), (0.0, Ly), (0.0, 0.0)]]
        @test_throws ArgumentError triangulate_domain(arch; boundary = slanted, spacing = 1)

        unknown = [:wall => [(0.0, 0.0), (Lx, 0.0), (Lx, Ly)], :front => [(Lx, Ly), (0.0, Ly), (0.0, 0.0)]]
        @test_throws ArgumentError triangulate_domain(arch; boundary = unknown, spacing = 1)
    end
end
