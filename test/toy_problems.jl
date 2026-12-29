using KernelAbstractions: @kernel, @index
using Oceananigans.Utils: launch!
using Oceananigans.Architectures: architecture
using Oceananigans.Operators: ℑxᶠᵃᵃ, ∂xᶠᶜᶜ
using Oceananigans.Grids: Open, TwoSided
using Oceananigans.TimeSteppers: update_state!

# q = p + Σ ηH (p - p_neighbor): identity plus a weighted graph Laplacian, SPD on periodic grids.
function toy_operator!(q, p, ηH)
    grid = ηH.grid
    launch!(architecture(grid), grid, :xy, _toy_operator!, q.u, q.v, p.u, p.v, ηH)
    return nothing
end

@kernel function _toy_operator!(qu, qv, pu, pv, ηH)
    i, j = @index(Global, NTuple)
    @inbounds begin
        qu[i, j, 1] = pu[i, j, 1] + ηH[i, j, 1]   * (pu[i, j, 1] - pu[i+1, j, 1]) +
                                    ηH[i-1, j, 1] * (pu[i, j, 1] - pu[i-1, j, 1])
        qv[i, j, 1] = pv[i, j, 1] + ηH[i, j, 1]   * (pv[i, j, 1] - pv[i, j+1, 1]) +
                                    ηH[i, j-1, 1] * (pv[i, j, 1] - pv[i, j-1, 1])
    end
end

toy_update_coefficients!(x, ηH) = nothing

function toy_grid(arch = CPU(); N = 8)
    return RectilinearGrid(arch; size = (N, N), x = (0, 1), y = (0, 1), topology = (Periodic, Periodic, Flat))
end

function toy_viscosity(grid)
    ηH = Field{Center, Center, Nothing}(grid)
    set!(ηH, (x, y) -> 1 + sin(2π * x)^2 + cos(2π * y)^2 / 2)
    fill_halo_regions!(ηH)
    return ηH
end

function toy_right_hand_side(grid)
    b = VelocityVector(grid)
    set!(b.u, (x, y) -> sin(2π * x) * cos(4π * y))
    set!(b.v, (x, y) -> cos(2π * x) + x * y)
    return b
end

# Toy driving stress τ = ρg ℑx(H) ∂x s for the Enzyme kernel gate.
function toy_driving_stress!(τ, H, s)
    grid = H.grid
    launch!(architecture(grid), grid, :xy, _toy_driving_stress!, τ, H, s, grid)
    return nothing
end

@kernel function _toy_driving_stress!(τ, H, s, grid)
    i, j = @index(Global, NTuple)
    @inbounds τ[i, j, 1] = 910 * 9.81 * ℑxᶠᵃᵃ(i, j, 1, grid, H) * ∂xᶠᶜᶜ(i, j, 1, grid, s)
end

# Square [0, L]² split into N × N cells of two triangles each; odd cells are listed clockwise on purpose.
function split_square_mesh(N, L; arch = CPU(), kwargs...)
    node(i, j) = i + (N + 1) * (j - 1)
    x = [L * (i - 1) / N for i in 1:N+1, j in 1:N+1]
    y = [L * (j - 1) / N for i in 1:N+1, j in 1:N+1]
    elements = zeros(Int, 3, 2N^2)
    for j in 1:N, i in 1:N
        c = i + N * (j - 1)
        lower = (node(i, j), node(i + 1, j), node(i + 1, j + 1))
        upper = (node(i, j), node(i + 1, j + 1), node(i, j + 1))
        elements[:, 2c - 1] .= isodd(c) ? reverse(lower) : lower
        elements[:, 2c]     .= isodd(c) ? reverse(upper) : upper
    end
    return TriangleMesh(arch; x = vec(x), y = vec(y), elements, kwargs...)
end

# q = p + Σₑ Aₑ (∇φⱼ ⋅ ∇φᵢ) pⱼ: identity plus a P1 stiffness matrix, SPD, assembled by node gather.
function toy_mesh_operator!(q, p, mesh)
    launch!(architecture(mesh), mesh, length(mesh.x), _toy_mesh_operator!, q.u, q.v, p.u, p.v, mesh)
    return nothing
end

@kernel function _toy_mesh_operator!(qu, qv, pu, pv, mesh)
    n = @index(Global, Linear)
    @inbounds begin
        su = pu.data[n]
        sv = pv.data[n]
        for position in mesh.node_element_offsets[n]:mesh.node_element_offsets[n+1]-1
            e = mesh.node_elements[position]
            i = mesh.node_local_index[position]
            for j in 1:3
                m = mesh.elements[j, e]
                w = mesh.area[e] * (mesh.∂φ∂x[j, e] * mesh.∂φ∂x[i, e] + mesh.∂φ∂y[j, e] * mesh.∂φ∂y[i, e])
                su += w * pu.data[m]
                sv += w * pv.data[m]
            end
        end
        qu.data[n] = su
        qv.data[n] = sv
    end
end

toy_mesh_mass_operator!(q, p, mesh) = (q.u.data .= mesh.node_area .* p.u.data; q.v.data .= mesh.node_area .* p.v.data; nothing)

function inversion_ice_stream(arch; Nx = 12, Ny = 6, Lx = 120e3, Ly = 60e3, picard_iteration_control = FixedIterations(20))
    grid = RectilinearGrid(arch; size = (Nx, Ny), halo = (4, 4), x = (0, Lx), y = (0, Ly), topology = (Bounded, Bounded, Flat))
    velocity_solver = StressBalanceSolver(grid; linear_iteration_control = Convergence(; reltol = 1e-12, maxiter = 10_000),
                                          picard_iteration_control)
    model = IceSheetModel(grid; velocity_solver,
                          rheology = GlenFlowLaw(grid; rate_factor = 1e-24),
                          friction = WeertmanFriction(grid; coefficient = 3e6),
                          grounding = SubgridGroundedFraction(),
                          bed = (x, y) -> 100 - 1e-2 * x)
    set!(model; H = (x, y) -> ifelse(x < 100e3, 1500 - 7e-3 * x - 200 * ((y - Ly / 2) / (Ly / 2))^2, zero(x)))
    return model
end

# Ice dome on a flat bed, thinning to `H_edge` outside radius R.
function ice_cap_model(; L = 200e3, Nx = 20, R = 60e3, H₀ = 1000, H_edge = 0, masking_kw = (;),
                       linear_iteration_control = Convergence(; reltol = 1e-10, maxiter = 10_000),
                       picard_iteration_control = Convergence(; reltol = 1e-8, maxiter = 200))
    grid = RectilinearGrid(arch; size = (Nx, Nx), halo = (4, 4), x = (0, L), y = (0, L), topology = (Bounded, Bounded, Flat))
    velocity_solver = StressBalanceSolver(grid; linear_iteration_control, picard_iteration_control)
    model = IceSheetModel(grid; velocity_solver, rheology = GlenFlowLaw(grid; rate_factor = 1e-24),
                          friction = WeertmanFriction(grid; coefficient = 3e6),
                          masking = SmoothIceMask(grid; masking_kw...))
    dome(x, y) = (r = hypot(x - L / 2, y - L / 2); r < R ? H₀ * sqrt(1 - (r / R)^2) + H_edge : H_edge)
    set!(model; H = dome)
    return model
end

function ssa_coefficients(grid; η̄H = (x, y) -> 1 + x^2 + sin(2π * y)^2 / 2,
                                β = (x, y) -> 1 + x * y)
    η̄Hᶜᶜ = Field{Center, Center, Nothing}(grid)
    η̄Hᶠᶠ = Field{Face, Face, Nothing}(grid)
    βᵘ = Field{Face, Center, Nothing}(grid)
    βᵛ = Field{Center, Face, Nothing}(grid)
    set!(η̄Hᶜᶜ, η̄H)
    set!(η̄Hᶠᶠ, η̄H)
    set!(βᵘ, β)
    set!(βᵛ, β)
    fill_halo_regions!((η̄Hᶜᶜ, η̄Hᶠᶠ, βᵘ, βᵛ))
    return η̄Hᶜᶜ, η̄Hᶠᶠ, βᵘ, βᵛ
end

periodic_profile(ξ) = sin(2π * ξ / 64e3)

function nesting_test_model(grid, thickness, bed, coefficient; exponent, preconditioner, shear = nothing, boundary_conditions = NamedTuple(),
                            picard_iteration_control = Convergence(; reltol = 1e-12, maxiter = 500))
    velocity_solver = StressBalanceSolver(grid; preconditioner = preconditioner(grid),
                                          linear_iteration_control = Convergence(; reltol = 1e-13, maxiter = 10_000),
                                          picard_iteration_control)
    model = IceSheetModel(grid; Nσ = 4, velocity_solver, boundary_conditions, bed,
                          rheology = GlenFlowLaw(grid; rate_factor = 1e-24, exponent),
                          friction = WeertmanFriction(grid; coefficient, exponent = 1),
                          stress_balance = DepthIntegrated(; shear, side_walls = NoSlipWalls()))
    set!(model.geometry.H, thickness)
    update_state!(model)
    return model
end

boundary_column(a) = on_architecture(arch, reshape(a, :, 1))

# A child on the parent cells o+1:o+16 across the open sides, driven by the parent's normal velocity at the open
# faces and its tangential velocity averaged onto them. Thickness varies only along the open sides.
function x_nesting_models(; o = 8, kwargs...)
    parent_grid = RectilinearGrid(arch; size = (32, 16), halo = (4, 4), x = (0, 64e3), y = (0, 32e3), topology = (Periodic, Bounded, Flat))
    child_grid = RectilinearGrid(arch; size = (16, 16), halo = (4, 4), x = (o * 2e3, (o + 16) * 2e3), y = (0, 32e3),
                                 topology = (TwoSided{Open, Open}, Bounded, Flat))
    thickness(x, y) = 400 + 6e-3 * y
    bed(x, y) = 150 + 100 * periodic_profile(x)
    coefficient(x, y) = 1e6 * (1.5 + periodic_profile(x + 1e4)) * (1 + y / 32e3)
    parent = nesting_test_model(parent_grid, thickness, bed, coefficient; kwargs...)
    u, v = Array(interior(parent.velocities.u)), Array(interior(parent.velocities.v))
    boundary_conditions = (u = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(boundary_column(u[o + 1, :, 1])),
                                                       east = NormalFlowBoundaryCondition(boundary_column(u[o + 17, :, 1]))),
                           v = FieldBoundaryConditions(west = ValueBoundaryCondition(boundary_column((v[o, :, 1] .+ v[o + 1, :, 1]) ./ 2)),
                                                       east = ValueBoundaryCondition(boundary_column((v[o + 16, :, 1] .+ v[o + 17, :, 1]) ./ 2))))
    child = nesting_test_model(child_grid, thickness, bed, coefficient; boundary_conditions, kwargs...)
    return parent, child
end
