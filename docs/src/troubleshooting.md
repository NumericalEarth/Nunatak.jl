# Troubleshooting

Common problems in a run, how to recognise them, and the settings that address them.

## The velocity solve does not converge

Neither the conjugate-gradient solve nor the Picard iteration warns when it stops at `maxiter`. The solver returns
whatever velocity it has, and the run continues. Check the iteration counts after a solve:

```julia
model.velocity_solver.iteration                # Picard iterations of the last solve
model.velocity_solver.linear_solver.iteration  # conjugate-gradient iterations of the last linear solve
```

A count equal to `maxiter` means the solve did not converge. The defaults of [`StressBalanceSolver`](@ref) are

| Iteration | Default control |
|---|---|
| Conjugate gradients | `Convergence(reltol = 1e-8, maxiter = 10_000)` |
| Picard | `Convergence(reltol = 1e-6, maxiter = 100)` |

The conjugate-gradient count roughly doubles each time the grid is refined with the default diagonal preconditioner
(see [Numerics](model/numerics.md#Velocity-solve)). On large grids, switch to multigrid:

```julia
velocity_solver = StressBalanceSolver(grid; preconditioner = StressBalanceMultigridPreconditioner(grid))
model = IceSheetModel(grid; velocity_solver, ...)
```

On flowlines and other grids much longer in `x` than in `y`, use
`StressBalanceMultigridPreconditioner(grid; smoother = LineJacobi())`. The multigrid preconditioner warns when the
grid cannot be halved, and then reduces to Jacobi sweeps. On a `TriangleMesh`, use
`TriangleMultigridPreconditioner(mesh)`.

In a time-dependent run the velocity changes little between steps, so a few Picard iterations per step are usually
enough. The conjugate gradients can then stop early too, because their tolerance is relative to a residual that is
already small. For forward runs with multigrid, a good starting point is

```julia
velocity_solver = StressBalanceSolver(grid; preconditioner = StressBalanceMultigridPreconditioner(grid),
                                      picard_iteration_control = FixedIterations(2),
                                      linear_iteration_control = Convergence(reltol = 1e-2, maxiter = 10_000))
```

See [Numerics](model/numerics.md#Solver-tolerance-in-time-dependent-runs) for its effect on a retreating grounding
line. Keep the tighter default for a single solve from rest and for gradients and inversions.

## Very large speeds at steep margins

Real geometries (bed and thickness data interpolated to a coarse grid) can have surface cliffs a single cell wide,
for example at nunataks or at the edges of fjords. The depth-integrated balances then produce very large driving
stresses and speeds there. Removing thin ice at those cells does not fix it.

`DepthIntegrated(; maximum_surface_slope)` clamps the driving stress at each face, including grounding-line faces,
to ``\rho_i g H S_{max}`` per unit area. Front forces are not clamped. See
[Stress balances](model/stress_balances.md#Boundary-conditions) for details.

```julia
stress_balance = DepthIntegrated(; maximum_surface_slope = 0.02)
```

Choose ``S_{max}`` above the steepest slopes the data should resolve, and check how many faces the cap affects.

## Choosing the time step

The thickness equation is advanced explicitly, so the time step must respect two limits:

- **Advection** (all stress balances): `Nunatak.cell_advection_timescale(model)` is the shortest time for the
  depth-averaged flow to cross a cell. It also includes the calving and energy-step limits when those are
  active.
- **Diffusion** (shallow ice only): `Nunatak.cell_diffusion_timescale(model)` is the explicit limit of the
  shallow-ice flux. It is infinite for the depth-integrated balances.

A `TimeStepWizard` keeps the step at a fraction of these limits as the geometry changes. For shallow-ice flow, the
[ice cap example](literated/ice_cap.md) uses a tenth of the diffusive limit, because a quarter goes unstable once the
cap is thick:

```julia
conjure_time_step_wizard!(simulation, IterationInterval(10); diffusive_cfl = 0.1, cell_diffusion_timescale,
                          max_Δt = 50years)
```

Use a diffusive CFL well below the textbook value of ``1/2``.

## NaNs or a sudden blow-up

Check these before changing the physics:

1. The iteration counts above, to see whether the velocity solve converged in the steps before the blow-up.
2. The time step against `cell_advection_timescale` and, for shallow ice, `cell_diffusion_timescale`.
3. Where the blow-up starts: the location of the largest speed or of the first NaN in `model.velocities.u`,
   `model.velocities.v` and `model.geometry.H`. A single steep cell points to
   [the slope cap](#Very-large-speeds-at-steep-margins); a front cell points to the front treatment.
4. The halo: the default WENO advection needs a horizontal halo of at least 4.
