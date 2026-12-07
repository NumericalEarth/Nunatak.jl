"""
$(TYPEDSIGNATURES)

Depth-averaged velocities `(u, v)` on the C-grid, basal velocities `(uᵇ, vᵇ)`, and the
vertical structure `(uσ, vσ)` on the σ grid. The DIVA reconstruction fills `uᵇ`, `vᵇ`, `uσ`, `vσ`;
under SSA they equal the depth average. `boundary_conditions.u` and `.v` set the boundary conditions of `u` and `v`;
see `velocity_boundary_conditions`.
"""
function ice_sheet_velocities(grid, σgrid, boundary_conditions = NamedTuple())
    ubcs = velocity_boundary_conditions(grid, (Face(), Center(), nothing), get(boundary_conditions, :u, FieldBoundaryConditions()))
    vbcs = velocity_boundary_conditions(grid, (Center(), Face(), nothing), get(boundary_conditions, :v, FieldBoundaryConditions()))
    u  = Field{Face, Center, Nothing}(grid; boundary_conditions = ubcs)
    v  = Field{Center, Face, Nothing}(grid; boundary_conditions = vbcs)
    uᵇ = Field{Face, Center, Nothing}(grid)
    vᵇ = Field{Center, Face, Nothing}(grid)
    uσ = Field{Face, Center, Center}(σgrid)
    vσ = Field{Center, Face, Center}(σgrid)
    return (; u, v, uᵇ, vᵇ, uσ, vσ)
end

"""
$(TYPEDSIGNATURES)

Ice thickness `H`, surface elevation `s`, grounded fraction `φ`, effective pressure `N`, ice mask,
`clipped_thickness` and `front_thickness` at `(Center, Center)`, and the grounded fractions `φᵘ`, `φᵛ` at the
velocity points. `clipped_thickness` accumulates the thickness added by clipping `H` at zero, so the volume budget
closes. `front_thickness` is the thickness of the ice in partially filled front cells of a `PartialCellFront`. `boundary_conditions.H` sets the horizontal boundary conditions of `H`.
"""
function ice_sheet_geometry(grid, boundary_conditions = NamedTuple())
    bcs = get(boundary_conditions, :H, FieldBoundaryConditions())
    Hbcs = FieldBoundaryConditions(grid, (Center(), Center(), nothing); bcs.west, bcs.east, bcs.south, bcs.north)
    H = Field{Center, Center, Nothing}(grid; boundary_conditions = Hbcs)
    s = Field{Center, Center, Nothing}(grid)
    φ = Field{Center, Center, Nothing}(grid)
    φᵘ = Field{Face, Center, Nothing}(grid)
    φᵛ = Field{Center, Face, Nothing}(grid)
    N = Field{Center, Center, Nothing}(grid)
    ice_mask = Field{Center, Center, Nothing}(grid)
    clipped_thickness = Field{Center, Center, Nothing}(grid)
    front_thickness = Field{Center, Center, Nothing}(grid)
    return (; H, s, φ, φᵘ, φᵛ, N, ice_mask, clipped_thickness, front_thickness)
end

"""
$(TYPEDSIGNATURES)

Diagnostic fields of the stress balance: viscosity on the σ grid `ησ`, depth-integrated
viscosity `η̄H` at cell centers and `η̄Hᶠᶠ` at corners, the DIVA integral `F₂`, the drag
coefficients `βᵘ`, `βᵛ` of the depth-averaged operator, the friction-law drag at the bed `βᵇᵘ`, `βᵇᵛ`
(DIVA only; under SSA `βᵘ`, `βᵛ` are the bed drag) and driving stresses `τᵘ`, `τᵛ`.
"""
function ice_sheet_auxiliary_fields(grid, σgrid)
    ησ    = Field{Center, Center, Center}(σgrid)
    η̄H    = Field{Center, Center, Nothing}(grid)
    η̄Hᶠᶠ  = Field{Face, Face, Nothing}(grid)
    F₂    = Field{Center, Center, Nothing}(grid)
    βᵘ    = Field{Face, Center, Nothing}(grid)
    βᵛ    = Field{Center, Face, Nothing}(grid)
    βᵇᵘ   = Field{Face, Center, Nothing}(grid)
    βᵇᵛ   = Field{Center, Face, Nothing}(grid)
    τᵘ    = Field{Face, Center, Nothing}(grid)
    τᵛ    = Field{Center, Face, Nothing}(grid)
    return (; ησ, η̄H, η̄Hᶠᶠ, F₂, βᵘ, βᵛ, βᵇᵘ, βᵇᵛ, τᵘ, τᵛ)
end
