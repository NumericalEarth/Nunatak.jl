# Inversions

Ice-sheet models depend on fields that cannot be measured directly, most importantly the basal friction
coefficient and the rate factor. An *inversion* infers them from what can be measured, usually surface velocities,
by minimizing

```math
J(θ) = \frac{1}{2} \sum_k \frac{(s_k(θ) - s_k^o)^2}{σ_k^2} + R(θ),
```

where ``θ`` are the controls, ``s_k`` the modelled quantities, ``s_k^o`` the observations with uncertainties
``σ_k``, and ``R`` a regularization that keeps the problem well posed when the data are noisy or sparse.

The `Nunatak.Inversions` module sets up this problem from four pieces:

| Piece | What it describes |
|:------|:------------------|
| [`Control`](@ref) | a parameter field of the model, how the optimizer's variable maps to it, where it may change, and how it is regularized |
| [`FieldMisfit`](@ref), [`VelocityMisfit`](@ref) | a model field compared to observations with uncertainties |
| [`GradientPenalty`](@ref) | the regularization ``\frac{λ}{2} \int |∇θ|^2 \, dA`` |
| [`InverseProblem`](@ref) | the model, its controls and misfits, and the forward function that updates the model |

The module only uses Oceananigans fields and functions that return them from the model, so the same code works
for any model whose parameters are fields.

## Setting up a problem

```julia
using Oceananigans, Nunatak, Enzyme, Optim

controls = Control(model -> model.friction.coefficient;
                   transform = ExponentialTransform(3e6),     # C = 3e6 exp(θ) stays positive
                   mask = grounded,                           # floating cells keep their value
                   regularization = GradientPenalty(1e2))

misfits = VelocityMisfit(uᵒ, vᵒ; uncertainty = σ)

problem = InverseProblem(model; controls, misfits)

result = Optim.optimize(problem, LBFGS(), Optim.Options(iterations = 100))
```

After `optimize`, the model holds the optimal friction and the velocities it gives. `problem.history` records the
misfit and the regularization at every evaluation.

## Controls

- **Transforms.** [`IdentityTransform`](@ref) optimizes the parameter itself. [`ExponentialTransform`](@ref)
  optimizes ``θ = \log(p / p_0)``, which keeps ``p`` positive and makes relative changes equally easy everywhere.
- **Masks.** A mask is a field, array or function of the coordinates. Cells where it is zero keep the model's
  value and are not part of the control vector. The gradient penalty only couples cells that are both inside the
  mask, so it does not smooth across a grounding line.
- **Several controls.** Pass a tuple, for example friction and rate factor. Their cells are stacked in one vector,
  in the order given; [`control_vector`](@ref) returns it.

## Misfits and uncertainties

[`FieldMisfit`](@ref) takes the observations on the grid of the field it is compared to, as an array, field or
function. `NaN` observations and infinite uncertainties drop out, so gaps in the data need no special handling.
With ``σ`` set to the observational error, a fit down to the noise has a misfit of about half the number of
observations, which helps to choose ``λ``: increase it until the misfit reaches that level (the discrepancy
principle).

## The forward function

Each evaluation sets the controls, fills their halos and calls `forward(model)`, which defaults to
[`solve_stress_balance!`](@ref). It solves the stress balance starting from rest, so the cost depends on the
controls alone.

How its gradient is computed depends on the Picard iteration control of the velocity solver (see
[Gradients and adjoints](gradients.md)). With `FixedIterations`, every Picard step is reversed with one adjoint
linear solve, so AD only differentiates the misfit and a single Picard step. With `Convergence`, the solve is
reversed by the fixed-point adjoint of the converged solution, which does not depend on how the iteration got
there.

## Gradients and optimizers

[`cost_and_gradient!`](@ref) returns ``J`` and its gradient with respect to the control vector. The misfit part is
differentiated with Enzyme, which is implemented for `forward = solve_stress_balance!`.
The regularization's gradient is computed directly. Enzyme must be loaded. Gradients are computed on the CPU; the
GPU path through Reactant is not wired into the toolkit yet.

`Optim.optimize(problem, method, options)` is provided when Optim.jl is loaded. Any other optimizer can call
`cost_and_gradient!(g, problem, θ)` directly, starting from `control_vector(problem)`.

The [friction inversion example](literated/friction_inversion.md) runs a complete twin experiment. The
[Antarctic friction inversion](antarctic_inversion.md) applies the toolkit to BedMachine geometry and ITS_LIVE
velocities.
