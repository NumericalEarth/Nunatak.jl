"""
    OceanCoupledIceSheet(ice_sheet_model, grid; reference_tracers, coupling_interval)

Return an ice sheet for the ice-shelf cavity of a NumericalEarth ocean on `grid` whose thickness is evolved by
`ice_sheet_model`, an [`IceSheetModel`](@ref). Every ocean time step the basal melt `ρ₀ Jʷ / ρᵢ` of the
ice-shelf interface is accumulated; every `coupling_interval` its time mean is added to the `basal_melt_rate`
`ice_sheet_model` was built with (which may, e.g., calve ice beyond a front), the ice sheet takes one step over
the interval, and the ocean ice base moves to the floating draft `ρᵢ H / ρ₀` of the new thickness. Melt and
thickness pass between the grids with the conservative `regrid!` of Oceananigans, so the ice sheet grid may
have a different resolution than `grid`, provided both have the same horizontal topology and grid type; a
coarser ice sheet grid smears the ice front over its cells. The grids may also cover different domains: melt
and thickness then pass only where they overlap, whose edges must be cell faces of both grids, ocean columns
outside the ice sheet grid stay open and ice outside `grid` feels no ocean melt. Over the overlap the bed of
`ice_sheet_model` is set to the bottom height of `grid`, and `ice_sheet_model` needs `grounding = SubgridGroundedFraction(floating_melt = false)`: the ocean keeps a thin film
beneath grounded ice that does not melt it, and the ice loses exactly the melt the ocean gains. `ρᵢ` and `ρ₀` are the
`ice_density` and `ocean_density` of `ice_sheet_model.constants`, which should match the reference density of the ocean.
Step it with `NumericalEarth.update_ice_sheet!`, e.g. as the callback `Callback(ice_sheet; parameters = interface)`.
Requires `NumericalEarth` to be loaded.

Example
=======

```jldoctest
using Oceananigans
using NumericalEarth
using Nunatak

underlying_grid = RectilinearGrid(size = (8, 8, 4), x = (0, 4e3), y = (0, 4e3), z = (-100, 0), topology = (Bounded, Bounded, Bounded))
grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(-100))
ice_grid = RectilinearGrid(size = (4, 4), halo = (4, 4), x = (0, 4e3), y = (0, 4e3), topology = (Bounded, Bounded, Flat))
ice_sheet_model = IceSheetModel(ice_grid; grounding = SubgridGroundedFraction(floating_melt = false), velocity_solver = nothing)
set!(ice_sheet_model; H = 100)

ice_sheet = OceanCoupledIceSheet(ice_sheet_model, grid; reference_tracers = (T = 1, S = 34.5), coupling_interval = 3600)
round(maximum(ice_sheet.draft), digits = 2)

# output
89.3
```
"""
function OceanCoupledIceSheet end
