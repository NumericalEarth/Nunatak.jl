"""
    triangulate_domain(arch = CPU(); boundary, spacing, minimum_angle = 30)

Generate an unstructured `TriangleMesh` on `arch` that fills a polygonal domain, with elements
whose edge length follows `spacing`. Needs `using DelaunayTriangulation`, which provides the
constrained Delaunay refinement.

`boundary` traces the outline counter-clockwise as a vector of `kind => points` sections, where
`points` is a vector of `(x, y)` vertices and each section starts where the previous one ends.
The last section closes the outline at the first vertex. The section `kind` sets the velocity
condition on its nodes:

- `:no_slip` constrains both velocity components
- `:free_slip` constrains the normal component, and needs a section aligned with `x` or `y`
- `:front` adds the section's edges to the ice-front segments
- `:open` leaves the velocity free

`spacing` is the target edge length, either a number or a function `(x, y) -> length`
evaluated at element centroids. Elements are refined until their area is at most that of an
equilateral triangle with this edge length and their smallest angle is at least
`minimum_angle` degrees. The same arguments always give the same mesh.

```jldoctest
julia> using Oceananigans, Nunatak, DelaunayTriangulation

julia> boundary = [:free_slip => [(0.0, 0.0), (4e3, 0.0)],
                   :front     => [(4e3, 0.0), (4e3, 2e3)],
                   :free_slip => [(4e3, 2e3), (0.0, 2e3)],
                   :no_slip   => [(0.0, 2e3), (0.0, 0.0)]];

julia> mesh = triangulate_domain(CPU(); boundary, spacing = 250);

julia> round(Int, sum(mesh.front_lengths))
2000
```
"""
function triangulate_domain end
