module NunatakNumericalEarthExt

using Nunatak: Nunatak, IceSheetModel, SubgridGroundedFraction
using NumericalEarth.IceShelves: AbstractIceSheet, move_ice_base!, refresh_top_pressure!, _compute_floating_draft!
using Oceananigans: Oceananigans, time_step!, prognostic_state, restore_prognostic_state!
using Oceananigans.Architectures: CPU, architecture, on_architecture
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Fields: Field, interior, regrid!, set!
using Oceananigans.Grids: Bounded, Center, Face, Flat, LatitudeLongitudeGrid, RectilinearGrid,
                          constructor_arguments, halo_size, nodes, pop_flat_elements, topology
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid, bottom_height_field
using Oceananigans.TimeSteppers: update_state!
using Oceananigans.Utils: launch!, unparameterized_type
using Oceananigans.AbstractOperations: KernelFunctionOperation
using KernelAbstractions: @kernel, @index

import NumericalEarth.IceShelves: evolve_ice_thickness!, meltable_water

# The columns `indices` of a horizontal grid, with `field` on a grid covering only them.
struct ExchangeWindow{F, I}
    field :: F
    indices :: I
end

struct CoupledIceSheet{M, H, D, A, B, W, R, FT} <: AbstractIceSheet
    ice_sheet_model :: M
    thickness :: H
    draft :: D
    accumulated_melt :: A
    background_melt :: B
    windows :: W
    reference_tracers :: R
    coupling_interval :: FT
    elapsed_time :: Base.RefValue{FT}
    ice_density :: FT
    reference_density :: FT
end

# The columns of `grid` as a grid with a `Flat` vertical axis, which `regrid!` pairs with the ice sheet grid.
horizontal_grid(grid::ImmersedBoundaryGrid) = horizontal_grid(grid.underlying_grid)

function horizontal_grid(grid)
    args, kwargs = constructor_arguments(grid)
    TX, TY, _ = topology(grid)
    kwargs[:topology] = (TX, TY, Flat)
    kwargs[:size] = pop_flat_elements(size(grid), kwargs[:topology])
    kwargs[:halo] = pop_flat_elements(halo_size(grid), kwargs[:topology])
    delete!(kwargs, :z)
    GridType = unparameterized_type(typeof(grid))
    return GridType(args[:architecture], args[:number_type]; kwargs...)
end

horizontal_keys(::RectilinearGrid) = (:x, :y)
horizontal_keys(::LatitudeLongitudeGrid) = (:longitude, :latitude)

function cell_faces(grid, dimension)
    faces = on_architecture(CPU(), nodes(grid, Face(), Face(), Center(); with_halos = true)[dimension])
    return [faces[n] for n in 1:size(grid, dimension) + 1]
end

function face_range(faces, start, stop, name)
    tolerance = sqrt(eps(eltype(faces))) * (last(faces) - first(faces))
    first_face = findfirst(face -> abs(face - start) ≤ tolerance, faces)
    last_face = findfirst(face -> abs(face - stop) ≤ tolerance, faces)
    isnothing(first_face) | isnothing(last_face) &&
        throw(ArgumentError("the $name grid needs cell faces at both edges, $start and $stop, of its overlap with the other grid"))
    return first_face:last_face-1
end

function overlap_ranges(ice_faces, ocean_faces, dimension)
    start = max(first(ice_faces), first(ocean_faces))
    stop = min(last(ice_faces), last(ocean_faces))
    stop > start || throw(ArgumentError("the ice sheet and ocean grids do not overlap in dimension $dimension"))
    return face_range(ice_faces, start, stop, "ice sheet"), face_range(ocean_faces, start, stop, "ocean")
end

function overlap_indices(ice_grid, ocean_grid)
    ranges = ntuple(d -> overlap_ranges(cell_faces(ice_grid, d), cell_faces(ocean_grid, d), d), 2)
    return map(first, ranges), map(last, ranges)
end

function window_grid(grid, indices)
    args, coordinate_kwargs = constructor_arguments(grid)
    kwargs = Dict{Symbol, Any}(coordinate_kwargs)
    for (dimension, range) in enumerate(indices)
        length(range) == size(grid, dimension) && continue
        topology(grid, dimension) === Bounded ||
            throw(ArgumentError("the ice sheet and ocean grids must overlap over all of non-Bounded dimension $dimension"))
        kwargs[horizontal_keys(grid)[dimension]] = cell_faces(grid, dimension)[first(range):last(range)+1]
    end
    window_size = (length.(indices)..., 1)
    kwargs[:size] = pop_flat_elements(window_size, topology(grid))
    kwargs[:halo] = pop_flat_elements(min.(halo_size(grid), window_size), topology(grid))
    GridType = unparameterized_type(typeof(grid))
    return GridType(args[:architecture], args[:number_type]; kwargs...)
end

exchange_window(grid, indices) = ExchangeWindow(Field{Center, Center, Nothing}(window_grid(grid, indices)), indices)

window_view(field, window) = view(interior(field), window.indices..., :)

# Regrid the `source` window of `field` onto the `target` window grid.
function regrid_window!(target, source, field)
    interior(source.field) .= window_view(field, source)
    regrid!(target.field, source.field)
    return interior(target.field)
end

function compute_draft!(ice_sheet)
    H = ice_sheet.thickness
    windows = ice_sheet.windows
    fill!(H, 0)
    window_view(H, windows.ocean) .= regrid_window!(windows.ocean, windows.ice, ice_sheet.ice_sheet_model.geometry.H)
    grid = ice_sheet.draft.grid
    launch!(architecture(grid), grid, :xy, _compute_floating_draft!, ice_sheet.draft, H,
            ice_sheet.ice_density, ice_sheet.reference_density)
    return nothing
end

validate_grounding(grounding) =
    throw(ArgumentError("an ocean-coupled ice sheet needs `grounding = SubgridGroundedFraction(floating_melt = false)`: the ocean already keeps grounded ice from melting, so the ice must take the ocean melt in full to conserve mass"))

validate_grounding(::SubgridGroundedFraction{<:Any, false}) = nothing

function Nunatak.OceanCoupledIceSheet(ice_sheet_model::IceSheetModel, grid; reference_tracers, coupling_interval)
    validate_grounding(ice_sheet_model.grounding)
    ice_grid = ice_sheet_model.grid
    exchange_grid = horizontal_grid(grid)
    topology(ice_grid) == topology(exchange_grid) ||
        throw(ArgumentError("the ice sheet grid has topology $(topology(ice_grid)), the ocean columns $(topology(exchange_grid))"))

    ice_indices, ocean_indices = overlap_indices(ice_grid, exchange_grid)
    windows = (ice = exchange_window(ice_grid, ice_indices), ocean = exchange_window(exchange_grid, ocean_indices))

    FT = eltype(grid)
    H = Field{Center, Center, Nothing}(exchange_grid)
    d = Field{Center, Center, Nothing}(grid)
    M = Field{Center, Center, Nothing}(exchange_grid)
    m₀ = Field{Center, Center, Nothing}(ice_grid)
    set!(m₀, ice_sheet_model.basal_melt_rate)

    constants = ice_sheet_model.constants
    ρᵢ = convert(FT, constants.ice_density)
    ρ₀ = convert(FT, constants.ocean_density)
    # The ocean bottom is the bed, so both models put the grounding line in the same place.
    b = Field{Center, Center, Nothing}(exchange_grid)
    interior(b) .= interior(bottom_height_field(grid))
    window_view(ice_sheet_model.bed, windows.ice) .= regrid_window!(windows.ice, windows.ocean, b)
    fill_halo_regions!(ice_sheet_model.bed)
    update_state!(ice_sheet_model)

    ice_sheet = CoupledIceSheet(ice_sheet_model, H, d, M, m₀, windows, reference_tracers, convert(FT, coupling_interval),
                                Ref(zero(FT)), ρᵢ, ρ₀)
    compute_draft!(ice_sheet)

    return ice_sheet
end

function evolve_ice_thickness!(ice_sheet::CoupledIceSheet, interface, model)
    Δt = model.clock.last_Δt
    isfinite(Δt) || return refresh_top_pressure!(model, ice_sheet.draft, ice_sheet.reference_tracers)

    grid = model.grid
    arch = architecture(grid)
    ρᵢ = ice_sheet.ice_density
    ρ₀ = ice_sheet.reference_density
    M = ice_sheet.accumulated_melt
    launch!(arch, grid, :xy, _accumulate_melt!, M, interface.fluxes.freshwater, Δt, ρᵢ, ρ₀)

    τ = ice_sheet.elapsed_time[] += Δt
    τ + Δt / 2 < ice_sheet.coupling_interval && return false

    ice_sheet_model = ice_sheet.ice_sheet_model
    windows = ice_sheet.windows
    m = ice_sheet_model.basal_melt_rate
    parent(M) ./= τ
    parent(m) .= parent(ice_sheet.background_melt)
    window_view(m, windows.ice) .+= regrid_window!(windows.ice, windows.ocean, M)
    fill!(M, 0)
    fill_halo_regions!(m)
    time_step!(ice_sheet_model, τ)
    ice_sheet.elapsed_time[] = 0

    compute_draft!(ice_sheet)

    return move_ice_base!(interface, model, ice_sheet.draft, ice_sheet.reference_tracers)
end

Oceananigans.prognostic_state(ice_sheet::CoupledIceSheet) =
    (; ice_sheet_model = prognostic_state(ice_sheet.ice_sheet_model),
       accumulated_melt = prognostic_state(ice_sheet.accumulated_melt),
       elapsed_time = ice_sheet.elapsed_time[])

function Oceananigans.restore_prognostic_state!(ice_sheet::CoupledIceSheet, state)
    restore_prognostic_state!(ice_sheet.ice_sheet_model, state.ice_sheet_model)
    restore_prognostic_state!(ice_sheet.accumulated_melt, state.accumulated_melt)
    ice_sheet.elapsed_time[] = state.elapsed_time
    compute_draft!(ice_sheet)
    return ice_sheet
end

Oceananigans.restore_prognostic_state!(ice_sheet::CoupledIceSheet, ::Nothing) = ice_sheet

@kernel function _accumulate_melt!(M, Jʷ, Δt, ρᵢ, ρ₀)
    i, j = @index(Global, NTuple)
    @inbounds M[i, j, 1] += Δt * ρ₀ / ρᵢ * Jʷ[i, j, 1]
end

# The draft not yet melted since the last exchange, which caps the ocean melt.
meltable_water(ice_sheet::CoupledIceSheet) =
    KernelFunctionOperation{Center, Center, Nothing}(unmelted_draft, ice_sheet.draft.grid, ice_sheet.draft, ice_sheet.accumulated_melt,
                                                     ice_sheet.ice_density, ice_sheet.reference_density)

@inline unmelted_draft(i, j, k, grid, d, M, ρᵢ, ρ₀) = @inbounds d[i, j, 1] - ρᵢ / ρ₀ * M[i, j, 1]

end # module
