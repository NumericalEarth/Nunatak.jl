# Triangle meshes

Besides Oceananigans grids, the SSA velocity solve runs on unstructured meshes of linear (P1) triangles, which can
follow a coastline and refine where the flow needs it. The formulation is the one of ISSM and DJUICE; the kernels
run on CPUs and GPUs and the solve is differentiable with Enzyme, like the structured one. A shallow-shelf
[`IceSheetModel`](@ref) steps the thickness forward on a mesh, with a sub-grid grounded fraction; calving, DIVA
and thermodynamics on triangles are not available yet.

## Building a mesh

[`TriangleMesh`](@ref) takes node coordinates and a `3 × Nelements` matrix of node indices, for example from
Triangulate.jl. Elements are reoriented counter-clockwise, and degenerate elements are rejected. Each velocity
component can be constrained on a set of nodes (by default every boundary node), and boundary edges listed
in `front_segments` carry the ice-front stress. Values live on nodes ([`NodeField`](@ref)) or elements
([`ElementField`](@ref)); `set!` accepts a number, a function of ``(x, y)`` or a vector.

With DelaunayTriangulation.jl loaded, [`triangulate_domain`](@ref) generates the mesh from a polygonal outline
whose sections are labelled no-slip, free-slip, front or open, refining it to a target edge length that can vary in
space, for example finer around the grounding line.

## Discretisation

With P1 basis functions ``\phi_i`` the gradients ``b_i = \partial \phi_i / \partial x`` and
``c_i = \partial \phi_i / \partial y`` are constant on each element ``e`` of area ``A_e``, so the element
integrals are exact in closed form. With the depth-integrated viscosity ``\overline{\eta H}_e = \eta_e \bar H_e``,
``\bar H_e`` the mean of the three nodal thicknesses, the viscous block coupling local nodes ``i`` and ``j`` is

```math
\overline{\eta H}_e A_e
\begin{pmatrix} 4 b_i b_j + c_i c_j & 2 b_i c_j + c_i b_j \\ 2 c_i b_j + b_i c_j & 4 c_i c_j + b_i b_j \end{pmatrix} .
```

The element viscosity follows Glen's law from the element strain rates, with the same regularisation as on the
grid. Basal drag is lumped on the nodes, ``A_n \beta_n \mathbf{u}_n`` with ``A_n = \sum_{e \ni n} A_e / 3``, as the
C-grid does on its velocity points; ISSM integrates it with a consistent mass matrix, which differs at
``O(h^2)``. The driving stress is ``-\rho_i g \, \nabla s \int_e H \phi_n \, dA`` with the exact integral
``A_e (2 H_n + H_j + H_k)/12``. On a front segment the load adds
``\int \left(\tfrac{1}{2} \rho_i g H^2 - \tfrac{1}{2} \rho_w g D^2\right) \phi_n \hat{\mathbf{n}} \, dl``, ``D`` the
submerged depth, integrated with two Gauss points.

The operator is applied by a kernel over nodes that gathers the contributions of the elements around each node,
so it needs no atomic operations. Constrained rows are the identity, and the right-hand side holds the velocity
the solve starts from at constrained nodes, zero unless it is set. The residual therefore vanishes at constrained
nodes and so do the search directions of the conjugate-gradient solve, which works on the free nodes only, where
the operator is symmetric. Prescribed velocities at constrained nodes enter the free rows through the first
residual. The existing conjugate-gradient solver, diagonal preconditioner and Picard iteration are reused.
In gradients the constrained velocities are boundary data, not unknowns.

## Solving

`solve_stress_balance!(velocity, solver, geometry, auxiliary, rheology, friction, constants)` updates the
flotation surface and grounded fraction, computes the driving stress and runs the Picard iteration;
`StressBalanceSolver(mesh)` selects the triangle operator. With the default diagonal preconditioner the
conjugate-gradient iterations grow as the mesh is refined;
`StressBalanceSolver(mesh; preconditioner = TriangleMultigridPreconditioner(mesh))` keeps them nearly constant.
[`TriangleMultigridPreconditioner`](@ref) is an algebraic multigrid by smoothed aggregation, which needs no hierarchy
of meshes: it groups neighbouring nodes into the unknowns of the next level. The example
[An ice shelf in a bay on a triangle mesh](../literated/triangle_ice_shelf.md) walks through a complete solve,
and the [validation page](../validation.md) compares the velocities with DJUICE on the same meshes.

## Thickness transport

The thickness lives at the nodes, and each node owns its median-dual cell: a third of the area of every element
around it. Inside an element the cell of node ``i`` meets the cell of node ``j`` along the segment from the
midpoint of edge ``ij`` to the centroid, whose outward normal times length is ``A_e (\nabla\phi_j - \nabla\phi_i)/3``.
`compute_thickness_tendency!(G, H, velocities, a, m)` sums upwind fluxes through these segments, with
the velocity at the segment midpoint, and adds the surface mass balance minus the basal melt. Each segment is
evaluated from both of its nodes with opposite signs, so volume is conserved to round-off without atomic
operations. Ice leaves through the front segments, each node of a segment carrying the upwind outflow
``H \max(\mathbf{u}\cdot\hat{\mathbf{n}}, 0)\,\ell/2``; the rest of the boundary is closed.

By default the thickness of the upwind node is used, which is first-order accurate and diffusive.
`IceSheetModel(mesh; advection = WENO(order = 3, bounds = (0.0, 1e5)))` uses the third-order WENO scheme of Oceananigans
instead. On the edge from the upwind node ``i`` to node ``j`` its two stencils need the difference ``H_j - H_i`` and
the difference on the far side of ``i``, which follows from the slope ``\nabla H_i`` averaged over the elements
around ``i``:

```math
\delta^+ = H_j - H_i, \qquad \delta^- = 2 \nabla H_i \cdot (\mathbf{x}_j - \mathbf{x}_i) - \delta^+ .
```

At the edge of the mesh the slope comes from the elements inside, which extrapolates the thickness past the edge.
The bounds use the limiter of Zhang and Shu (2010), as on a grid. The temperature is carried with first-order fluxes.

![The median-dual cell of a node and the face through which the upwind flux to a neighbour passes](../assets/schematics/triangle_dual_cell.svg)

## Time stepping

`IceSheetModel(mesh; rheology, friction, bed, surface_mass_balance, basal_melt_rate)` holds the thickness, bed,
sources and velocities as node fields. `time_step!` advances the thickness with the same split Runge-Kutta scheme
as on a grid, clipping it at zero, and `update_state!` solves the velocities again after each stage, by default;
`velocity_solver = nothing` keeps them as set. `cell_advection_timescale(model)` is the shortest time for the
upwind fluxes to empty a dual cell, which bounds the time step. The σ column, ice masks and calving of the grid
model are not available on a mesh yet.

## Grounding line

By default the grounded fraction ``\varphi`` of a node is one where the flotation function
``f = H + \rho_w b / \rho_i`` is positive and zero elsewhere, so the basal drag switches off abruptly as a node
goes afloat. With `IceSheetModel(mesh; grounding = SubgridGroundedFraction())`, ``f`` is taken linear on each
element and ``\varphi`` is the grounded part of the node's median-dual cell. Inside an element that cell is two
triangles, from the node to an edge midpoint and the centroid, each a sixth of the element, on which the grounded
part of a linear ``f`` is exact. ``\varphi`` then moves continuously as the grounding line crosses an element; it
scales the basal drag by ``\varphi`` and the basal melt by ``1 - \varphi``, as on a grid.

![The grounded part of a node's median-dual cell inside one element crossed by the grounding line](../assets/schematics/triangle_grounded_fraction.svg)
