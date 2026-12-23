# # Inverting for basal friction
#
# Ice-sheet models need the friction between the ice and its bed, which cannot be observed directly. It is
# usually inferred from surface velocities, which satellites measure, by an inversion: find the friction for which
# the modelled velocities match the observed ones. This example runs a twin experiment. We make synthetic
# observations from a known friction field, add noise, and recover the friction with Nunatak's inversion toolkit.
# The example shows how to
#
#   * declare the friction coefficient as a [`Control`](@ref) with a positivity-preserving transform,
#   * compare the velocities to observations with a [`VelocityMisfit`](@ref),
#   * regularize with a [`GradientPenalty`](@ref),
#   * minimise with L-BFGS from Optim.jl, using gradients that Enzyme computes through the velocity solve.
#
# ## Install dependencies
#
# ```julia
# using Pkg
# pkg"add Oceananigans, Enzyme, Optim, CairoMakie"
# pkg"add Nunatak"
# ```

using Oceananigans
using Oceananigans.Units
using Nunatak
using Enzyme
using Optim: Optim, LBFGS
using CairoMakie
using Printf
using Random

year = years = 31556926seconds

# ## The ice stream
#
# A 1500 m thick ice stream thins toward a floating shelf at x = 140 km. Its bed slopes down to below sea level.

Lx, Ly = 160kilometers, 80kilometers
Nx, Ny = 40, 20

grid = RectilinearGrid(CPU(); size = (Nx, Ny), halo = (4, 4), x = (0, Lx), y = (0, Ly), topology = (Bounded, Bounded, Flat))

thickness(x, y) = ifelse(x < 140kilometers, 1500 - 7e-3 * x - 200 * ((y - Ly / 2) / (Ly / 2))^2, 0.0)

# The friction coefficient starts from a uniform ``C_0``.

C₀ = 3e6

# Picard iterations converge the nonlinear viscosity; we run a fixed number so that every cost evaluation does the
# same work.

velocity_solver = StressBalanceSolver(grid; linear_iteration_control = Convergence(; reltol = 1e-12, maxiter = 10_000),
                                      picard_iteration_control = FixedIterations(30))

model = IceSheetModel(grid; velocity_solver,
                      rheology = GlenFlowLaw(grid; rate_factor = 1e-24),
                      friction = WeertmanFriction(grid; coefficient = C₀),
                      grounding = SubgridGroundedFraction(),
                      bed = (x, y) -> 100 - 1e-2 * x)

set!(model; H = thickness)

# ## Synthetic observations
#
# The true friction has two sticky patches and one slippery patch. We solve for the velocities it gives and add
# noise of 1% of their root-mean-square value.

bump(x, y, x₀, y₀, r) = exp(-((x - x₀)^2 + (y - y₀)^2) / r^2)

true_friction(x, y) = 0.8 * bump(x, y, 30kilometers, 25kilometers, 8kilometers) +
                      0.8 * bump(x, y, 50kilometers, 55kilometers, 8kilometers) -
                      1.0 * bump(x, y, 40kilometers, 40kilometers, 10kilometers)

xᶜ, yᶜ = xnodes(grid, Center()), ynodes(grid, Center())
γ_true = [true_friction(x, y) for x in xᶜ, y in yᶜ]

set!(model.friction.coefficient, C₀ .* exp.(γ_true))
solve_stress_balance!(model)

u_true = Array(interior(model.velocities.u, :, :, 1))
v_true = Array(interior(model.velocities.v, :, :, 1))
grounded = Array(interior(model.geometry.φ, :, :, 1)) .> 0.5

rng = Xoshiro(1)
noise = 0.01 * sqrt(sum(abs2, u_true) / length(u_true))
uᵒ = u_true .+ noise .* randn(rng, size(u_true))
vᵒ = v_true .+ noise .* randn(rng, size(v_true))

@info @sprintf("%d of %d cells grounded, max |u| = %.1f m/a, noise σ = %.2f m/a",
               count(grounded), length(grounded), maximum(abs, u_true) * year, noise * year)

# ## The inverse problem
#
# The control is the friction coefficient, written as ``C = C_0 \exp(γ)`` by an [`ExponentialTransform`](@ref) so
# that ``C`` stays positive whatever ``γ`` the optimiser tries. Only grounded cells feel friction, so the mask
# leaves the floating cells out of the control.
#
# The misfit is ``\frac{1}{2} \sum (u - u^o)^2 / σ^2`` over both velocity components, with the noise level as the
# uncertainty ``σ``. A fit down to the noise then has a misfit of about half the number of observations.
# Noise makes the inversion ill posed, so we add the penalty ``\frac{λ}{2} \int |∇γ|^2 \, dA`` on faces between
# grounded cells.
#
# Each evaluation sets the friction, then calls the default forward function, `solve_stress_balance!`, which starts
# the velocities from rest every time, so the cost depends on the friction alone. Its gradient comes from one adjoint linear solve per Picard
# iteration, so it costs about as much as a forward solve.

function invert_friction(λ)
    set!(model.friction.coefficient, C₀)
    controls = Control(model -> model.friction.coefficient; transform = ExponentialTransform(C₀),
                       mask = grounded, regularization = GradientPenalty(λ))
    problem = InverseProblem(model; controls, misfits = VelocityMisfit(uᵒ, vᵒ; uncertainty = noise))

    Optim.optimize(problem, LBFGS(), Optim.Options(iterations = 100, g_tol = 1e-6, show_trace = true, show_every = 5))

    γ = log.(Array(interior(model.friction.coefficient, :, :, 1)) ./ C₀)
    u = Array(interior(model.velocities.u, :, :, 1))
    v = Array(interior(model.velocities.v, :, :, 1))
    history = [h.misfit + h.regularization for h in problem.history]
    χ² = 2 * last(problem.history).misfit / (length(uᵒ) + length(vᵒ))

    return (; λ, γ, u, v, history, χ²)
end

# ## Running the inversion
#
# We run L-BFGS from ``γ = 0`` for two regularization strengths.

inversions = [invert_friction(λ) for λ in (1e4, 1e2)]

for r in inversions
    γ_error = sqrt(sum(abs2, (r.γ .- γ_true)[grounded]) / count(grounded))
    @info @sprintf("λ = %.0e: %d cost evaluations, χ²/N = %.2f, rms γ error on grounded ice %.3f",
                   r.λ, length(r.history), r.χ², γ_error)
end

# ## Plotting
#
# The stronger regularization, ``λ = 10^4``, smooths the patches away; ``λ = 10^2`` recovers them and fits
# the velocities down to the noise. Only grounded ice, inside the black contour, constrains the friction.

masked(a) = ifelse.(grounded, a, NaN)
centred_speed(u, v) = sqrt.(((u[1:end-1, :] .+ u[2:end, :]) ./ 2) .^ 2 .+ ((v[:, 1:end-1] .+ v[:, 2:end]) ./ 2) .^ 2)

x, y = xᶜ ./ kilometer, yᶜ ./ kilometer

fig = Figure(size = (1400, 800))

panels = [(γ_true, "true γ"), (inversions[1].γ, "inverted γ, λ = 1e4"), (inversions[2].γ, "inverted γ, λ = 1e2")]
for (n, (γ, title)) in enumerate(panels)
    ax = Axis(fig[1, n]; title, xlabel = "x (km)", ylabel = "y (km)", aspect = DataAspect())
    hm = heatmap!(ax, x, y, masked(γ); colormap = :balance, colorrange = (-1, 1))
    contour!(ax, x, y, Float64.(grounded); levels = [0.5], color = :black)
    n == 3 && Colorbar(fig[1, 4], hm; label = "γ = log(C / C₀)")
end

ax = Axis(fig[2, 1]; title = "observed speed", xlabel = "x (km)", ylabel = "y (km)", aspect = DataAspect())
hm = heatmap!(ax, x, y, log10.(max.(centred_speed(uᵒ, vᵒ) .* year, 1)); colormap = :viridis)
Colorbar(fig[3, 1], hm; label = "log₁₀ speed (m/a)", vertical = false, flipaxis = false)

r = inversions[2]
ax = Axis(fig[2, 2]; title = "inverted − observed speed (m/a), λ = 1e2", xlabel = "x (km)", aspect = DataAspect())
hm = heatmap!(ax, x, y, (centred_speed(r.u, r.v) .- centred_speed(uᵒ, vᵒ)) .* year; colormap = :balance,
              colorrange = (-300, 300))
Colorbar(fig[3, 2], hm; vertical = false, flipaxis = false)

ax = Axis(fig[2, 3]; title = "cost during L-BFGS", xlabel = "evaluation", ylabel = "J", yscale = log10)
for r in inversions
    lines!(ax, r.history; label = @sprintf("λ = %.0e", r.λ))
end
axislegend(ax)

save("friction_inversion.png", fig)
