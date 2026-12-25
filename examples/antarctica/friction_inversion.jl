# # Basal friction under the Antarctic Ice Sheet
#
# This example infers the basal friction coefficient of the grounded Antarctic Ice Sheet from satellite surface
# velocities. It uses the same toolkit as the friction inversion twin experiment, on real data:
#
#   * ice thickness and bed elevation from BedMachine Antarctica v4.1 (Morlighem et al., 2020),
#     block-averaged from 500 m to the model grid;
#   * surface velocities from the ITS_LIVE v2 Antarctic mosaic, read remotely from its cloud-optimized GeoTIFFs.
#
# The ice is isothermal, so the example needs no thermal spin-up. The docs build does not run it, because
# BedMachine needs a NASA Earthdata login and the run takes too long. The "Antarctic friction inversion" page of
# the documentation explains how to get the data and run it.
#
# ## Install dependencies
#
# From the Nunatak repository,
#
# ```
# julia --project=examples/antarctica -e 'using Pkg; Pkg.instantiate()'
# julia --project=examples/antarctica -t 16 examples/antarctica/friction_inversion.jl
# ```

using ArchGDAL
using NCDatasets
using JLD2
using Oceananigans
using Oceananigans.Units
using Nunatak
using Enzyme
using Optim: Optim, LBFGS
using CairoMakie
using Printf
using Statistics

year = years = 31556926seconds

# ## Settings
#
# Edit these to change the run. The grid spacing must be a multiple of BedMachine's 500 m.

bedmachine = "NSIDC-0756_BedMachineAntarctica_19700101-20191001_V04.1.nc"
Δx = 32kilometers
λ = 1.0
Niterations = 30
Npicard = 30

# ## Geometry from BedMachine
#
# BedMachine has 13333 × 13333 cells of 500 m, with x ascending from -3333 km and y descending from 3333 km.
# We average blocks of `Δn × Δn` cells, reading one strip of rows at a time so the full grid never sits in memory.

Δn = round(Int, Δx / 500)
Nxᵇ = Nyᵇ = 13333 ÷ Δn
x₀ = y₀ = -3333250.0

function read_bedmachine(name, transform)
    averaged = zeros(Nxᵇ, Nyᵇ)
    NCDataset(bedmachine) do ds
        for b in 1:Nyᵇ
            rows = 13333 - b * Δn + 1 : 13333 - (b - 1) * Δn
            strip = reverse(transform.(Float64.(coalesce.(ds[name][1:Nxᵇ * Δn, rows], NaN))), dims = 2)
            for a in 1:Nxᵇ
                averaged[a, b] = mean(@view strip[(a - 1) * Δn + 1 : a * Δn, :])
            end
        end
    end
    return averaged
end

thickness = read_bedmachine("thickness", identity)
bed_elevation = read_bedmachine("bed", identity)

# The multigrid preconditioner coarsens by factors of two, so we pad the grid to a multiple of 32 cells.
# The padding repeats the last row and column of the bed and holds no ice.

Nx, Ny = cld.((Nxᵇ, Nyᵇ), 32) .* 32
pad(A) = A[min.(1:Nx, Nxᵇ), min.(1:Ny, Nyᵇ)]
inside = falses(Nx, Ny)
inside[1:Nxᵇ, 1:Nyᵇ] .= true
H₀ = ifelse.(inside, pad(thickness), 0.0)
bed = pad(bed_elevation)

grid = RectilinearGrid(CPU(); size = (Nx, Ny), halo = (4, 4), x = (x₀, x₀ + Nx * Δx), y = (y₀, y₀ + Ny * Δx),
                       topology = (Bounded, Bounded, Flat))

constants = IceSheetConstants(grid)

# Averaging leaves small islands and fringes of thin ice. Floating ice thinner than `Hmin` has almost no viscosity
# and no basal drag, so it barely resists motion and makes the adjoint stress balance close to singular. We remove it,
# then keep only connected patches of ice that touch grounded ice and have at least `Nmin` cells.

function remove_islands(H, bed, constants; Nmin = 10, Hmin = 50)
    grounded = constants.ice_density .* H .> -constants.ocean_density .* min.(bed, 0)
    ice = (H .> 0) .& (grounded .| (H .>= Hmin))
    keep = falses(size(H))
    seen = falses(size(H))
    neighbours = (CartesianIndex(1, 0), CartesianIndex(-1, 0), CartesianIndex(0, 1), CartesianIndex(0, -1))
    for start in findall(ice)
        seen[start] && continue
        patch, stack = CartesianIndex{2}[], [start]
        seen[start] = true
        while !isempty(stack)
            c = pop!(stack)
            push!(patch, c)
            for d in neighbours
                n = c + d
                checkbounds(Bool, ice, n) && ice[n] && !seen[n] || continue
                seen[n] = true
                push!(stack, n)
            end
        end
        keep[patch] .= any(c -> grounded[c], patch) && length(patch) >= Nmin
    end
    return ifelse.(keep, H, zero(eltype(H)))
end

H = remove_islands(H₀, bed, constants)
ρᵢ, ρw = constants.ice_density, constants.ocean_density
grounded = (H .> 0) .& (ρᵢ .* H .> -ρw .* min.(bed, 0))
@info @sprintf("%d × %d cells of %.0f km, %d with ice, %d grounded", Nx, Ny, Δx / kilometer, count(H .> 0), count(grounded))

# ## Surface velocities from ITS_LIVE
#
# The mosaic is stored at 120 m with overviews at 120 m × 2ᵏ. We read the coarsest overview with at least 8 × 8
# pixels per model cell, and average its valid pixels in each cell. `vx` and `vy` are the components along the
# polar stereographic x and y axes, in m/a.

itslive(name) = "/vsicurl/https://its-live-data.s3.amazonaws.com/velocity_mosaic/v2/static/cog/ITS_LIVE_velocity_120m_RGI19A_0000_v02_$name.tif"
ArchGDAL.setconfigoption("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")

function read_velocity(name)
    return ArchGDAL.read(itslive(name)) do dataset
        x₁, Δxᵖ, _, y₁, _, Δyᵖ = ArchGDAL.getgeotransform(dataset)
        band = ArchGDAL.getband(dataset, 1)
        level = clamp(floor(Int, log2(Δx / (8 * Δxᵖ))), 1, ArchGDAL.noverview(band))
        overview = ArchGDAL.getoverview(band, level - 1)
        raw = ArchGDAL.read(overview)
        nodata = something(ArchGDAL.getnodatavalue(band), NaN)
        values = ifelse.(raw .== nodata, NaN, Float64.(raw) .* ArchGDAL.getscale(band) .+ ArchGDAL.getoffset(band))
        Δxᵒ = Δxᵖ * ArchGDAL.width(band) / size(raw, 1)
        Δyᵒ = Δyᵖ * ArchGDAL.height(band) / size(raw, 2)
        total, Npixels = zeros(Nx, Ny), zeros(Int, Nx, Ny)
        for j in axes(raw, 2), i in axes(raw, 1)
            a = floor(Int, (x₁ + (i - 0.5) * Δxᵒ - x₀) / Δx) + 1
            b = floor(Int, (y₁ + (j - 0.5) * Δyᵒ - y₀) / Δx) + 1
            isfinite(values[i, j]) && 1 ≤ a ≤ Nx && 1 ≤ b ≤ Ny || continue
            total[a, b] += values[i, j]
            Npixels[a, b] += 1
        end
        return ifelse.(Npixels .> 0, total ./ max.(Npixels, 1), NaN) ./ year
    end
end

uᶜ = ifelse.(H .> 0, read_velocity("vx"), NaN)
vᶜ = ifelse.(H .> 0, read_velocity("vy"), NaN)

# The model's velocities live on cell faces. Face `i` of `u` lies between cells `i - 1` and `i`, so we average the
# two cells; a face next to an ice-free cell or a wall carries no observation. The uncertainty is 10 m/a plus 5 % of
# the observed speed.

uᵒ = fill(NaN, Nx + 1, Ny)
vᵒ = fill(NaN, Nx, Ny + 1)
uᵒ[2:Nx, :] .= (uᶜ[1:Nx-1, :] .+ uᶜ[2:Nx, :]) ./ 2
vᵒ[:, 2:Ny] .= (vᶜ[:, 1:Ny-1] .+ vᶜ[:, 2:Ny]) ./ 2
σ₀ = 10 / year
σᵘ, σᵛ = σ₀ .+ 0.05 .* abs.(uᵒ), σ₀ .+ 0.05 .* abs.(vᵒ)
Nobservations = count(isfinite, uᵒ) + count(isfinite, vᵒ)
@info @sprintf("%d velocity observations", Nobservations)

# ## The ice sheet model
#
# We use the depth-integrated (SSA) stress balance with a regularized Coulomb sliding law. The rate factor is the
# value Cuffey and Paterson (2010) recommend for ice at -10 °C. The friction coefficient starts uniform at ``C_0``.
# A cap on the surface slope keeps the driving stress bounded where the coarse grid steepens the ice margins.

C₀ = 1e4 * year^(1 / 3)

rheology = GlenFlowLaw(grid; rate_factor = 3.5e-25, strain_rate_regularization = 1e-5 / year)

# A small `minimum_drag` on all ice, floating included, removes the unresisted modes of a ragged free-slip front,
# which the adjoint solve cannot converge with.

friction = RegularizedCoulombFriction(grid; coefficient = C₀, coulomb_coefficient = 0.5, exponent = 1 / 3,
                                      velocity_regularization = 1e-5 / year, minimum_drag = 1e3)

# Every cost evaluation runs the same fixed number of Picard iterations, which the adjoint needs.

velocity_solver = StressBalanceSolver(grid; preconditioner = StressBalanceMultigridPreconditioner(grid),
                                      linear_iteration_control = Convergence(; reltol = 1e-6, maxiter = 50_000),
                                      picard_iteration_control = FixedIterations(Npicard))

model = IceSheetModel(grid; constants, rheology, friction, velocity_solver, bed,
                      surface_mass_balance = 0, basal_melt_rate = 0,
                      stress_balance = DepthIntegrated(; side_walls = FreeSlipWalls(), maximum_surface_slope = 0.02),
                      grounding = SubgridGroundedFraction(), masking = PartialCellFront(grid))

set!(model; H)

# ## The inverse problem
#
# The control is ``θ = \log(C / C_0)`` on grounded cells. Floating ice has no basal friction, so its cells keep
# ``C_0`` and drop out of the control. The gradient penalty with strength `λ` smooths ``θ``.

controls = Control(model -> model.friction.coefficient; transform = ExponentialTransform(C₀),
                   mask = grounded, regularization = GradientPenalty(λ))

misfits = (FieldMisfit(model -> model.velocities.u, uᵒ; uncertainty = σᵘ),
           FieldMisfit(model -> model.velocities.v, vᵒ; uncertainty = σᵛ))

problem = InverseProblem(model; controls, misfits)

# ## Running the inversion
#
# After every accepted L-BFGS step we save the friction coefficient, so a run stopped by a time limit keeps its
# progress. Setting the friction coefficient from that file before building the `InverseProblem` restarts from it.

output = @sprintf("antarctic_friction_inversion_%dkm_lambda%g.jld2", Δx / kilometer, λ)

save_friction(θ) = jldsave(output; C = Array(interior(model.friction.coefficient))[:, :, 1], θ, λ, Δx)

function save_iterate(state)
    set!(problem, state.x)
    save_friction(state.x)
    return false
end

wall_clock = time_ns()
result = Optim.optimize(problem, LBFGS(), Optim.Options(; iterations = Niterations, show_trace = true,
                                                         callback = save_iterate))
save_friction(Optim.minimizer(result))

χ² = 2 * last(problem.history).misfit / Nobservations
@info @sprintf("%d cost evaluations in %.1f h, χ²/N = %.2f", length(problem.history), (time_ns() - wall_clock) / 3.6e12, χ²)

# Following the discrepancy principle, a fit down to the observational error has ``χ^2/N ≈ 1``. A value well above
# one means the model cannot fit the data at this resolution and `λ`; well below one means the fit follows the noise
# and `λ` should increase.

# ## Plotting
#
# We show the observed and modelled speeds, and the inverted friction coefficient on grounded ice.

centred_speed(u, v) = sqrt.(((u[1:end-1, :] .+ u[2:end, :]) ./ 2) .^ 2 .+ ((v[:, 1:end-1] .+ v[:, 2:end]) ./ 2) .^ 2)
u = Array(interior(model.velocities.u))[:, :, 1]
v = Array(interior(model.velocities.v))[:, :, 1]
C = Array(interior(model.friction.coefficient))[:, :, 1]

ice(a) = ifelse.(H .> 0, a, NaN)
x = (x₀ .+ ((1:Nx) .- 0.5) .* Δx) ./ kilometer
y = (y₀ .+ ((1:Ny) .- 0.5) .* Δx) ./ kilometer

fig = Figure(size = (1500, 500))

ax = Axis(fig[1, 1]; title = "observed speed", xlabel = "x (km)", ylabel = "y (km)", aspect = DataAspect())
heatmap!(ax, x, y, ice(log10.(max.(sqrt.(uᶜ .^ 2 .+ vᶜ .^ 2) .* year, 1))); colormap = :viridis, colorrange = (0, 3.5))

ax = Axis(fig[1, 2]; title = "modelled speed", xlabel = "x (km)", aspect = DataAspect())
hm = heatmap!(ax, x, y, ice(log10.(max.(centred_speed(u, v) .* year, 1))); colormap = :viridis, colorrange = (0, 3.5))
Colorbar(fig[1, 3], hm; label = "log₁₀ speed (m/a)")

ax = Axis(fig[1, 4]; title = "inverted friction", xlabel = "x (km)", aspect = DataAspect())
hm = heatmap!(ax, x, y, ifelse.(grounded, log10.(C ./ C₀), NaN); colormap = :balance, colorrange = (-2, 2))
Colorbar(fig[1, 5], hm; label = "log₁₀ (C / C₀)")

save("antarctic_friction_inversion.png", fig)
