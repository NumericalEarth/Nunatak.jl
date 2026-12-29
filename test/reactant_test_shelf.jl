# Reactant raises KernelAbstractions kernels through CUDA.jl, whatever the target backend.
using CUDA
using Enzyme
using Reactant
using Oceananigans.Architectures: ReactantState
using Oceananigans.TimeSteppers: update_state!

reactant_test_thickness(x, y) = 400 - 3e-3 * x

# Converged linear solves, so the time step does not amplify round-off differences between the two.
fixed_picard_solver(grid) = StressBalanceSolver(grid; linear_iteration_control = FixedIterations(200),
                                                picard_iteration_control = FixedIterations(3))

function reactant_test_shelf(arch; velocity_solver = fixed_picard_solver)
    grid = RectilinearGrid(arch; size = (16, 8), halo = (4, 4), x = (0, 64e3), y = (0, 32e3),
                           topology = (Bounded, Bounded, Flat))
    model = IceSheetModel(grid; Nσ = 4, velocity_solver = velocity_solver(grid),
                          rheology = GlenFlowLaw(grid; rate_factor = 1e-24, exponent = 3),
                          friction = WeertmanFriction(grid; coefficient = 1e6, exponent = 1),
                          bed = (x, y) -> -200 - 2e-3 * x,
                          stress_balance = DepthIntegrated(side_walls = NoSlipWalls()))
    set!(model.geometry.H, reactant_test_thickness)
    return model
end

reactant_velocity_cost(model) = sum(abs2, interior(model.velocities.u)) + sum(abs2, interior(model.velocities.v))

relative_difference(a, b) = maximum(abs, Array(interior(a)) - Array(interior(b))) / maximum(abs, Array(interior(a)))
