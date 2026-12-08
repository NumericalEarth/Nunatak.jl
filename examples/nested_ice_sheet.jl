# # Nesting a regional model in a larger one
#
# A regional ice-sheet model can cover part of a larger one and take the ice flowing in and out through its sides
# from it. Here a child model covers the middle half of a periodic channel and is stepped alongside a parent
# model of the whole channel. Since both solve the same equations on the same cells, the child should reproduce
# the parent. The example shows how to
#
#   * open the sides of a grid with the `TwoSided{Open, Open}` topology,
#   * prescribe velocities and thickness at open sides with boundary conditions,
#   * update the boundary data from the parent before each time step.
#
# ## Install dependencies
#
# ```julia
# using Pkg
# pkg"add Oceananigans, CairoMakie"
# pkg"add https://github.com/NumericalEarth/Nunatak.jl"
# ```

using Oceananigans
using Oceananigans.Units
using Oceananigans.Grids: TwoSided, Open
using Oceananigans.Advection: cell_advection_timescale
using Nunatak
using CairoMakie
using Printf

year = years = 31556926seconds

# ## The grids
#
# The parent channel is periodic along x and 2 km cells across both directions. The child covers the parent's
# cells `o+1:o+Nxᶜ` in x. Its x-direction is `TwoSided{Open, Open}`: both sides are open, and the ice velocities and
# thickness there are boundary data instead of unknowns.

Δx = 2kilometers
Nxᵖ, Ny = 64, 32
Nxᶜ, o = 32, 16

parent_grid = RectilinearGrid(CPU(); size = (Nxᵖ, Ny), halo = (4, 4),
                              x = (0, Nxᵖ * Δx), y = (0, Ny * Δx),
                              topology = (Periodic, Bounded, Flat))

child_grid = RectilinearGrid(CPU(); size = (Nxᶜ, Ny), halo = (4, 4),
                             x = (o * Δx, (o + Nxᶜ) * Δx), y = (0, Ny * Δx),
                             topology = (TwoSided{Open, Open}, Bounded, Flat))

# ## Geometry and friction
#
# The bed and the friction coefficient vary along the channel, and the ice thickens across it. Thickness varying
# along the channel makes ice flow through the child's open sides.

Lx = Nxᵖ * Δx
periodic_profile(x) = sin(2π * x / Lx)

thickness(x, y) = 400 + 6e-3 * y + 100 * periodic_profile(x + Lx / 3)
bed(x, y) = 150 + 100 * periodic_profile(x)
friction_coefficient(x, y) = 1e10 * (1.5 + periodic_profile(x + Lx / 6)) * (1 + y / (Ny * Δx))

# ## Boundary data from the parent
#
# Velocities live on cell faces, so the parent's u at the child's west face is the parent's u at face `o + 1`,
# and at the east face `o + Nxᶜ + 1`. The tangential velocity v and the thickness live at cell centres in x and
# are averaged onto the open faces.

column(a) = reshape(a, :, 1)

function boundary_data(parent)
    u, v, H = Array(interior(parent.velocities.u)), Array(interior(parent.velocities.v)), Array(interior(parent.geometry.H))
    face_average(a, i) = column((a[i, :, 1] .+ a[i+1, :, 1]) ./ 2)
    return (u = (column(u[o+1, :, 1]), column(u[o+Nxᶜ+1, :, 1])),
            v = (face_average(v, o), face_average(v, o + Nxᶜ)),
            H = (face_average(H, o), face_average(H, o + Nxᶜ)))
end

# The normal velocity is set with a `NormalFlowBoundaryCondition`, the tangential velocity and thickness with
# `ValueBoundaryCondition`s.

function open_side_conditions(data)
    return (u = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(data.u[1]),
                                        east = NormalFlowBoundaryCondition(data.u[2])),
            v = FieldBoundaryConditions(west = ValueBoundaryCondition(data.v[1]),
                                        east = ValueBoundaryCondition(data.v[2])),
            H = FieldBoundaryConditions(west = ValueBoundaryCondition(data.H[1]),
                                        east = ValueBoundaryCondition(data.H[2])))
end

# ## The models
#
# Both models solve the shallow-shelf approximation with Glen's flow law and Weertman sliding.

function ice_sheet_model(grid; boundary_conditions = NamedTuple())
    model = IceSheetModel(grid; boundary_conditions, bed,
                          rheology = GlenFlowLaw(grid; rate_factor = 1e-24, exponent = 3),
                          friction = WeertmanFriction(grid; coefficient = friction_coefficient, exponent = 1),
                          stress_balance = DepthIntegrated(; side_walls = NoSlipWalls()))
    set!(model.geometry.H, thickness)
    return model
end

parent = ice_sheet_model(parent_grid)
Oceananigans.TimeSteppers.update_state!(parent)
child = ice_sheet_model(child_grid; boundary_conditions = open_side_conditions(boundary_data(parent)))

# ## Stepping the models together
#
# Before each step the child takes the parent's current velocities and thickness at its open sides. The boundary
# data are copied into the arrays the boundary conditions hold.

function set_boundary_data!(child, data)
    for (field, (west, east)) in ((child.velocities.u, data.u), (child.velocities.v, data.v), (child.geometry.H, data.H))
        copyto!(field.boundary_conditions.west.condition, west)
        copyto!(field.boundary_conditions.east.condition, east)
    end
    return nothing
end

Δt = cell_advection_timescale(parent) / 20
Hᵖ₀ = Array(interior(parent.geometry.H, :, :, 1))
thickness_difference(child, parent) = Array(interior(child.geometry.H, :, :, 1)) .- Array(interior(parent.geometry.H, o+1:o+Nxᶜ, :, 1))

for n in 1:40
    set_boundary_data!(child, boundary_data(parent))
    time_step!(child, Δt)
    time_step!(parent, Δt)
    n % 10 == 0 && @info @sprintf("t = %5.2f a, max |child - parent| thickness = %.3f m",
                                  parent.clock.time / year, maximum(abs, thickness_difference(child, parent)))
end

# ## Comparing the child with the parent
#
# We plot the parent's thickness change with the child's extent marked, the speed along the middle of the
# channel in both models, and the child's thickness minus the parent's.

Hᵖ = Array(interior(parent.geometry.H, :, :, 1))
ΔH = thickness_difference(child, parent)
xᵖ, xᶜ, y = xnodes(parent_grid, Center()), xnodes(child_grid, Center()), ynodes(parent_grid, Center())
xuᵖ, xuᶜ = xnodes(parent_grid, Face()), xnodes(child_grid, Face())
j = Ny ÷ 2
uᵖ = Array(interior(parent.velocities.u, :, j, 1))
uᶜ = Array(interior(child.velocities.u, :, j, 1))

fig = Figure(size = (900, 750))

ax = Axis(fig[1, 1]; xlabel = "x (km)", ylabel = "y (km)", aspect = DataAspect(),
          title = @sprintf("Parent thickness change after %.0f years", parent.clock.time / year))
change = maximum(abs, Hᵖ .- Hᵖ₀)
hm = heatmap!(ax, xᵖ ./ kilometer, y ./ kilometer, Hᵖ .- Hᵖ₀; colormap = :balance, colorrange = (-change, change))
vlines!(ax, [o, o + Nxᶜ] .* Δx ./ kilometer; color = :black, linestyle = :dash)
Colorbar(fig[1, 2], hm; label = "m")

lower = fig[2, 1:2] = GridLayout()

ax = Axis(lower[1, 1]; xlabel = "x (km)", ylabel = "u (m/a)", title = "Velocity along y = $(round(Int, y[j] / kilometer)) km")
lines!(ax, xuᵖ[1:Nxᵖ] ./ kilometer, uᵖ .* year; label = "parent")
scatter!(ax, xuᶜ ./ kilometer, uᶜ .* year; color = :orange, markersize = 7, label = "child")
axislegend(ax; position = :lt)

ax = Axis(lower[1, 2]; xlabel = "x (km)", ylabel = "y (km)", aspect = DataAspect(), title = "Child minus parent thickness")
hm = heatmap!(ax, xᶜ ./ kilometer, y ./ kilometer, ΔH; colormap = :balance, colorrange = (-1, 1) .* maximum(abs, ΔH))
Colorbar(lower[1, 3], hm; label = "m")

save("nested_ice_sheet.png", fig)

# The child follows the parent to within about one percent of the thickness change. Next to the open sides the
# advection scheme lowers its order, as it does at a wall, so the child's edge columns do not see the parent's
# cells beyond them. Away from the sides the two differ because the child's boundary data lag the parent by up
# to one step, a difference that shrinks with the time step.
