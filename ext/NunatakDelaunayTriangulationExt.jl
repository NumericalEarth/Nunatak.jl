module NunatakDelaunayTriangulationExt

using DelaunayTriangulation: triangulate, refine!, get_points, get_point, get_boundary_nodes, getxy,
                             each_solid_triangle, each_solid_vertex, triangle_vertices
using Oceananigans.Architectures: CPU
using Nunatak: Nunatak, TriangleMesh, element_signed_area
using Random: Xoshiro

function Nunatak.triangulate_domain(arch = CPU(); boundary, spacing, minimum_angle = 30)
    kinds = map(first, boundary)
    points, boundary_nodes = outline(map(last, boundary))
    rng = Xoshiro(0) # the insertion order is random: a fixed seed gives the same mesh every time
    tri = triangulate(points; boundary_nodes, rng)
    target_spacing = spacing_function(spacing)
    refine!(tri; rng, min_angle = minimum_angle, custom_constraint = (tri, T) -> exceeds_spacing(tri, T, target_spacing))
    return triangle_mesh(arch, tri, kinds)
end

spacing_function(spacing::Number) = (x, y) -> float(spacing)
spacing_function(spacing) = spacing

function outline(sections)
    FT = float(eltype(first(first(sections))))
    points = NTuple{2, FT}[]
    boundary_nodes = Vector{Int}[]
    Nsections = length(sections)
    for (k, section) in enumerate(sections)
        next = mod1(k + 1, Nsections)
        length(section) ≥ 2 || throw(ArgumentError("boundary section $k needs at least two points"))
        last(section) == first(sections[next]) || throw(ArgumentError("boundary section $k does not end where section $next starts"))
        start = length(points) + 1
        append!(points, NTuple{2, FT}.(section[1:end-1]))
        push!(boundary_nodes, collect(start:length(points)))
    end
    for k in 1:Nsections
        push!(boundary_nodes[k], first(boundary_nodes[mod1(k + 1, Nsections)]))
    end
    signed_area = sum(n -> cross(points[n], points[mod1(n + 1, length(points))]), eachindex(points)) / 2
    signed_area > 0 || throw(ArgumentError("boundary must be traced counter-clockwise"))
    return points, boundary_nodes
end

cross((x₁, y₁), (x₂, y₂)) = x₁ * y₂ - x₂ * y₁

# Refine while the area exceeds that of an equilateral triangle with the target edge length h
function exceeds_spacing(tri, T, spacing)
    i, j, k = triangle_vertices(T)
    (x₁, y₁), (x₂, y₂), (x₃, y₃) = getxy(get_point(tri, i)), getxy(get_point(tri, j)), getxy(get_point(tri, k))
    area = abs(element_signed_area((x₁, x₂, x₃), (y₁, y₂, y₃), (1, 2, 3)))
    h = spacing((x₁ + x₂ + x₃) / 3, (y₁ + y₂ + y₃) / 3)
    return 16area^2 > 3h^4
end

function triangle_mesh(arch, tri, kinds)
    vertices = sort!(collect(each_solid_vertex(tri)))
    index = zeros(Int, length(get_points(tri)))
    index[vertices] .= eachindex(vertices)
    x = [first(getxy(get_point(tri, n))) for n in vertices]
    y = [last(getxy(get_point(tri, n))) for n in vertices]
    triangles = collect(each_solid_triangle(tri))
    elements = [index[triangle_vertices(T)[i]] for i in 1:3, T in triangles]

    constrained_u = zeros(Bool, length(x))
    constrained_v = zeros(Bool, length(x))
    front_segments = Int[]
    for (kind, section) in zip(kinds, get_boundary_nodes(tri))
        nodes = index[section]
        apply_boundary_condition!(Val(kind), constrained_u, constrained_v, front_segments, nodes, x, y)
    end

    return TriangleMesh(arch; x, y, elements, constrained = (constrained_u, constrained_v),
                        front_segments = reshape(front_segments, 2, :))
end

function apply_boundary_condition!(::Val{:no_slip}, constrained_u, constrained_v, front_segments, nodes, x, y)
    constrained_u[nodes] .= true
    constrained_v[nodes] .= true
    return nothing
end

function apply_boundary_condition!(::Val{:free_slip}, constrained_u, constrained_v, front_segments, nodes, x, y)
    n₁, n₂ = first(nodes), last(nodes)
    if x[n₁] == x[n₂]
        constrained_u[nodes] .= true
    elseif y[n₁] == y[n₂]
        constrained_v[nodes] .= true
    else
        throw(ArgumentError("a :free_slip boundary section must be aligned with x or y"))
    end
    return nothing
end

function apply_boundary_condition!(::Val{:front}, constrained_u, constrained_v, front_segments, nodes, x, y)
    for m in 1:length(nodes) - 1
        push!(front_segments, nodes[m], nodes[m + 1])
    end
    return nothing
end

apply_boundary_condition!(::Val{:open}, args...) = nothing

apply_boundary_condition!(::Val{kind}, args...) where kind =
    throw(ArgumentError("unknown boundary kind :$kind; use :no_slip, :free_slip, :front or :open"))

end # module
