using Nunatak: triangle_ssa_operator!, update_preconditioner!, symmetric_host_matrix, zero_open_boundary_faces!

# Floating ice without drag beside grounded ice, with an ice-free hole
function mesh_coefficients(mesh; hole = true)
    η̄H, β = ElementField(mesh), NodeField(mesh)
    set!(η̄H, (x, y) -> ifelse(hole & ((x - 0.7)^2 + (y - 0.4)^2 < 0.04), 0, 10^(2x)))
    set!(β, (x, y) -> ifelse((x < 0.5) & (y > 0.2), 100, 0))
    return η̄H, β
end

function free_vector(mesh, seed)
    v = VelocityVector(mesh)
    set!(v.u, (x, y) -> sin(17seed * x + 5y) + cos(3x - 11seed * y))
    set!(v.v, (x, y) -> cos(23seed * x * y) - sin(9x + seed))
    return zero_open_boundary_faces!(v)
end

node_values(v) = vec(permutedims([Array(interior(v.u)) Array(interior(v.v))]))

@testset "Multigrid preconditioner on a triangle mesh" begin
    channel = ((x, y) -> x == 0, (x, y) -> y == 0 || y == 1)
    mesh = split_square_mesh(24, 1.0; arch, constrained = channel)
    η̄H, β = mesh_coefficients(mesh)
    P = TriangleMultigridPreconditioner(mesh; coarsest_size = 60)
    @test length(P.levels) ≥ 2
    update_preconditioner!(P, η̄H, β)

    # The assembled matrix is the operator the kernels apply
    p, q, Ap = free_vector(mesh, 1.3), free_vector(mesh, 2.7), VelocityVector(mesh)
    triangle_ssa_operator!(Ap, p, η̄H, β)
    K = symmetric_host_matrix(first(P.levels).matrix)
    @test K * node_values(p) ≈ node_values(Ap) rtol = 1e-12
    @test K ≈ K' rtol = 1e-12

    # Coarse matrices are Pᵀ K P: they give the energy of the prolonged velocity
    level, coarse = P.levels[1], P.levels[2]
    offsets, columns, values = map(Array, (level.prolongation.offsets, level.prolongation.columns, level.prolongation.values))
    ξ = [ifelse(k in columns, sin(k), 0.0) for k in 1:length(coarse.x)] # dependent modes have identity rows
    prolonged = [sum(values[k] * ξ[columns[k]] for k in offsets[i]:offsets[i+1]-1; init = 0.0) for i in eachindex(level.x)]
    empty_rows = [all(iszero, values[offsets[i]:offsets[i+1]-1]) for i in eachindex(level.x)]
    @test empty_rows == vec(permutedims([Array(mesh.constrained_u) Array(mesh.constrained_v)]))
    @test ξ' * symmetric_host_matrix(coarse.matrix) * ξ ≈ prolonged' * K * prolonged rtol = 1e-10

    # Symmetric positive definite, as conjugate gradients require
    Mp, Mq = VelocityVector(mesh), VelocityVector(mesh)
    precondition!(Mp, P, p, η̄H, β)
    precondition!(Mq, P, q, η̄H, β)
    @test dot(Mp, q) ≈ dot(p, Mq) rtol = 1e-10
    @test dot(Mp, p) > 0

    @testset "Iterations stay nearly constant as the mesh is refined" begin
        control = Convergence(; reltol = 1e-10, maxiter = 10_000)
        iterations = map((16, 32, 64)) do N
            mesh = split_square_mesh(N, 1.0; arch, constrained = channel)
            η̄H, β = mesh_coefficients(mesh; hole = false)
            b = free_vector(mesh, 1.3)
            solutions = map((StressBalanceDiagonalPreconditioner(), TriangleMultigridPreconditioner(mesh))) do preconditioner
                solver = VelocityConjugateGradientSolver(triangle_ssa_operator!, mesh; iteration_control = control, preconditioner)
                x = solve!(VelocityVector(mesh), solver, b, η̄H, β)
                return node_values(x), solver.iteration
            end
            @test solutions[1][1] ≈ solutions[2][1] rtol = 1e-6
            return map(last, solutions)
        end
        @info "Conjugate-gradient iterations (diagonal, multigrid) on triangle meshes" iterations
        @test iterations[3][2] < iterations[3][1] / 4
        @test iterations[3][2] < 1.5 * iterations[2][2]
    end

    @testset "The stress balance does not depend on the preconditioner" begin
        N, L = 24, 48e3
        mesh = split_square_mesh(N, L; arch, constrained = ((x, y) -> x == 0 || x == L, (x, y) -> y == 0 || y == L))
        velocities = map((StressBalanceDiagonalPreconditioner(), TriangleMultigridPreconditioner(mesh))) do preconditioner
            solver = StressBalanceSolver(mesh; preconditioner,
                                         linear_iteration_control = Convergence(; reltol = 1e-12, maxiter = 10_000),
                                         picard_iteration_control = Convergence(; reltol = 1e-10, maxiter = 500))
            model = IceSheetModel(mesh; rheology = GlenFlowLaw(mesh; rate_factor = 1e-24), bed = 0, velocity_solver = solver,
                                  friction = WeertmanFriction(mesh; coefficient = 1e10, exponent = 1))
            set!(model; H = (x, y) -> 1000 + x / 1e2 + 50 * sin(2π * y / L))
            return node_values(model.velocities)
        end
        @test velocities[1] ≈ velocities[2] rtol = 1e-7
    end
end
