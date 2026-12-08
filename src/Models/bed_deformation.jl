using Oceananigans.Grids: XYRegularRG
using Oceananigans.Solvers: FFTW, plan_forward_transform, plan_backward_transform

"""
$(TYPEDEF)

Viscous mantle half-space of Bueler et al. (2007): a load at horizontal wavenumber `κ` relaxes on the
time scale `2ηκ / (ρₘ g + D κ⁴)`, so long wavelengths adjust fastest.

$(TYPEDFIELDS)
"""
struct ViscousHalfSpace{FT}
    "mantle viscosity `η` (Pa s)"
    viscosity :: FT
end

"""
$(TYPEDSIGNATURES)

Build a `ViscousHalfSpace` with floating-point type `FT`.

```jldoctest
julia> using Nunatak

julia> ViscousHalfSpace(Float32; viscosity = 1e21)
ViscousHalfSpace{Float32}(1.0f21)
```
"""
ViscousHalfSpace(FT::DataType = Float64; viscosity = 1e21) = ViscousHalfSpace{FT}(convert(FT, viscosity))

"""
$(TYPEDEF)

Relaxed asthenosphere of the elastic-lithosphere relaxed-asthenosphere (ELRA) model: every wavenumber
relaxes towards its equilibrium on the single `relaxation_time`.

$(TYPEDFIELDS)
"""
struct RelaxedAsthenosphere{FT}
    "relaxation time `τ` (s)"
    relaxation_time :: FT
end

"""
$(TYPEDSIGNATURES)

Build a `RelaxedAsthenosphere` with floating-point type `FT`; the default `relaxation_time` is 3000 years.

```jldoctest
julia> using Nunatak

julia> RelaxedAsthenosphere(; relaxation_time = 3000 * 365.25 * 86400)
RelaxedAsthenosphere{Float64}(9.46728e10)
```
"""
RelaxedAsthenosphere(FT::DataType = Float64; relaxation_time = 3000 * 365.25 * 86400) = RelaxedAsthenosphere{FT}(convert(FT, relaxation_time))

@inline relaxation_rate(mantle::ViscousHalfSpace, β, κ) = β / (2 * mantle.viscosity * κ)
@inline relaxation_rate(mantle::RelaxedAsthenosphere, β, κ) = 1 / mantle.relaxation_time

"""
$(TYPEDEF)

Glacial isostatic adjustment of the bed under an elastic plate on a `ViscousHalfSpace` or a
`RelaxedAsthenosphere`, following Bueler et al. (2007, Ann. Glaciol. 46). The uplift `u` solves

    ∂ₜ(2η |∇| u) + ρₘ g u + D ∇⁴u = σ

with `σ = -g Δm` and `Δm` the change of the column mass from the reference state. The column mass is
`max(ρᵢ H, ρw d)` with `d` the reference ocean depth, so floating ice adds no load. The equation is solved in
Fourier space on a periodic box `padding` times larger than the grid, whose uplift is shifted so that its
mean on the lines farthest from the grid vanishes. Each mode relaxes exactly towards its equilibrium
`σ̂ / (ρₘ g + D κ⁴)` over a time step with the load held fixed. On a distributed grid every rank gathers the
load onto the global grid and solves the global problem, then takes its own part of the uplift.

$(TYPEDFIELDS)
"""
struct BedDeformation{M, FT, R, L, U, A, P}
    "`ViscousHalfSpace` or `RelaxedAsthenosphere`"
    mantle :: M
    "flexural rigidity `D` of the lithosphere (N m)"
    flexural_rigidity :: FT
    "mantle density `ρₘ` (kg m⁻³)"
    mantle_density :: FT
    "bed elevation in isostatic equilibrium with `reference_thickness`"
    reference_bed :: R
    "ice thickness of the reference state"
    reference_thickness :: R
    "surface load `σ` (Pa) on the grid"
    surface_load :: R
    "surface load gathered onto the global grid"
    global_surface_load :: L
    "uplift on the padded periodic grid"
    uplift :: U
    "complex work arrays `(load, state)` on the padded grid"
    spectra :: A
    "in-place `(forward, backward)` Fourier transforms of the work arrays"
    transforms :: P
end

"""
$(TYPEDSIGNATURES)

Build a `BedDeformation` for an `IceSheetModel` on `grid`, which must be regularly spaced in x and y.
`set!(model; H)` declares the model's bed and thickness to be in isostatic equilibrium and resets the uplift;
each time step then updates `model.bed`. The default `flexural_rigidity` and `mantle_density` are
those of Bueler et al. (2007).

```jldoctest
julia> using Oceananigans, Nunatak

julia> grid = RectilinearGrid(size = (8, 8), halo = (4, 4), x = (0, 8e5), y = (0, 8e5), topology = (Bounded, Bounded, Flat));

julia> bed_deformation = BedDeformation(grid);

julia> size(bed_deformation.uplift)
(16, 16, 1)
```
"""
function BedDeformation(grid::XYRegularRG;
                        mantle = ViscousHalfSpace(eltype(grid)),
                        flexural_rigidity = 5e24,
                        mantle_density = 3300,
                        padding = 2)

    padding isa Integer && padding ≥ 2 || throw(ArgumentError("padding must be an integer of at least 2, got $padding"))
    FT = eltype(grid)
    global_grid = reconstruct_global_grid(grid)
    arch = architecture(global_grid)
    Nx, Ny = size(global_grid)
    Lx = padding * Nx * global_grid.Δxᶜᵃᵃ
    Ly = padding * Ny * global_grid.Δyᵃᶜᵃ
    padded_grid = RectilinearGrid(arch, FT; size = (padding * Nx, padding * Ny), halo = (1, 1),
                                  x = (0, Lx), y = (0, Ly), topology = (Periodic, Periodic, Flat))

    uplift = Field{Center, Center, Nothing}(padded_grid)
    load = on_architecture(arch, zeros(Complex{FT}, padding * Nx, padding * Ny))
    state = on_architecture(arch, zeros(Complex{FT}, padding * Nx, padding * Ny))
    forward = plan_forward_transform(load, Periodic(), [1, 2], FFTW.ESTIMATE)
    backward = plan_backward_transform(load, Periodic(), [1, 2], FFTW.ESTIMATE)

    return BedDeformation(mantle, convert(FT, flexural_rigidity), convert(FT, mantle_density),
                          Field{Center, Center, Nothing}(grid), Field{Center, Center, Nothing}(grid),
                          Field{Center, Center, Nothing}(grid), Field{Center, Center, Nothing}(global_grid), uplift, (; load, state), (; forward, backward))
end

Base.summary(bd::BedDeformation) = string("BedDeformation(", nameof(typeof(bd.mantle)), ", D = ", bd.flexural_rigidity,
                                          ", ρₘ = ", bd.mantle_density, ")")

Base.show(io::IO, bd::BedDeformation) = print(io, summary(bd))

reset_bed_deformation!(::Nothing, model) = nothing

function reset_bed_deformation!(bd::BedDeformation, model)
    parent(bd.reference_bed) .= parent(model.bed)
    parent(bd.reference_thickness) .= parent(model.geometry.H)
    fill!(bd.uplift, 0)
    return nothing
end

deform_bed!(::Nothing, model, Δt) = nothing

function deform_bed!(bd::BedDeformation, model, Δt)
    grid = model.grid
    (; ice_density, ocean_density, gravitational_acceleration) = model.constants
    launch!(architecture(grid), grid, :xy, _surface_load!, bd.surface_load, model.geometry.H, bd.reference_thickness,
            bd.reference_bed, ice_density, ocean_density, gravitational_acceleration)
    gather!(bd.global_surface_load, bd.surface_load)

    padded_grid = bd.uplift.grid
    arch = architecture(padded_grid)
    Nx, Ny = size(bd.global_surface_load)
    (; load, state) = bd.spectra
    (; forward, backward) = bd.transforms
    Nxp, Nyp = size(load)

    launch!(arch, padded_grid, (Nxp, Nyp), _pad_load!, load, state, bd.global_surface_load, bd.uplift, Nx, Ny)

    forward * load
    forward * state

    ρₘg = bd.mantle_density * gravitational_acceleration
    launch!(arch, padded_grid, (Nxp, Nyp), _relax_uplift!, state, load, bd.mantle, bd.flexural_rigidity, ρₘg, Δt,
            convert(eltype(grid), 2π) / padded_grid.Lx, convert(eltype(grid), 2π) / padded_grid.Ly)

    backward * state

    iᶠ = Nx + (Nxp - Nx) ÷ 2 + 1
    jᶠ = Ny + (Nyp - Ny) ÷ 2 + 1
    far_field = (sum(real, view(state, iᶠ, :)) + sum(real, view(state, :, jᶠ))) / (Nxp + Nyp)

    launch!(arch, padded_grid, (Nxp, Nyp), _store_uplift!, bd.uplift, state, far_field)
    update_deformed_bed!(model.bed, bd)
    return nothing
end

update_deformed_bed!(bed, ::Nothing) = nothing

function update_deformed_bed!(bed, bd::BedDeformation)
    grid = bed.grid
    launch!(architecture(grid), grid, :xy, _update_deformed_bed!, bed, bd.reference_bed, bd.uplift, window_offsets(grid)...)
    fill_halo_regions!(bed)
    return nothing
end

@inline column_mass(H, d, ρᵢ, ρw) = max(ρᵢ * H, ρw * d)

@kernel function _surface_load!(σ, H, H₀, b₀, ρᵢ, ρw, g)
    i, j = @index(Global, NTuple)
    @inbounds begin
        d = max(-b₀[i, j, 1], zero(ρw))
        σ[i, j, 1] = -g * (column_mass(H[i, j, 1], d, ρᵢ, ρw) - column_mass(H₀[i, j, 1], d, ρᵢ, ρw))
    end
end

@kernel function _pad_load!(σ̂, Û, σ, U, Nx, Ny)
    i, j = @index(Global, NTuple)
    inside = (i ≤ Nx) & (j ≤ Ny)
    @inbounds begin
        σᵢⱼ = σ[min(i, Nx), min(j, Ny), 1]
        σ̂[i, j] = ifelse(inside, σᵢⱼ, zero(σᵢⱼ))
        Û[i, j] = U[i, j, 1]
    end
end

@inline wavenumber(i, N, Δk) = Δk * ifelse(i - 1 ≤ N ÷ 2, i - 1, i - 1 - N)

@kernel function _relax_uplift!(Û, σ̂, mantle, D, ρₘg, Δt, Δkˣ, Δkʸ)
    i, j = @index(Global, NTuple)
    Nx, Ny = size(Û)
    κ = sqrt(wavenumber(i, Nx, Δkˣ)^2 + wavenumber(j, Ny, Δkʸ)^2)
    β = ρₘg + D * κ^4
    decay = exp(-Δt * relaxation_rate(mantle, β, κ))
    @inbounds begin
        Ûᵉ = σ̂[i, j] / β
        Û[i, j] = Ûᵉ + (Û[i, j] - Ûᵉ) * decay
    end
end

@kernel function _store_uplift!(U, Û, far_field)
    i, j = @index(Global, NTuple)
    @inbounds U[i, j, 1] = real(Û[i, j]) - far_field
end

@kernel function _update_deformed_bed!(b, b₀, U, I₀, J₀)
    i, j = @index(Global, NTuple)
    @inbounds b[i, j, 1] = b₀[i, j, 1] + U[I₀ + i, J₀ + j, 1]
end

prognostic_state(bd::BedDeformation) = (uplift = prognostic_state(bd.uplift),
                                        reference_bed = prognostic_state(bd.reference_bed),
                                        reference_thickness = prognostic_state(bd.reference_thickness))

function restore_prognostic_state!(restored::BedDeformation, from::NamedTuple)
    restore_prognostic_state!(restored.uplift, from.uplift)
    restore_prognostic_state!(restored.reference_bed, from.reference_bed)
    restore_prognostic_state!(restored.reference_thickness, from.reference_thickness)
    return restored
end
