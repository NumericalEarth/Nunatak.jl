module Nunatak

export SigmaGrid, sigma_faces
export TriangleMesh, triangulate_domain, NodeField, ElementField, solve_stress_balance!
export IceSheetModel
export DepthIntegrated, DIVAShear, FreeSlipWalls, NoSlipWalls, ShallowIce, ShallowIceSolver
export GlenFlowLaw, ArrheniusRateFactor
export EnthalpyThermodynamics, TillEffectivePressure
export WeertmanFriction, RegularizedCoulombFriction
export SubgridGroundedFraction, IceSheetConstants, SmoothIceMask, PartialCellFront
export BedDeformation, ViscousHalfSpace, RelaxedAsthenosphere
export QuadraticBasalMelt, compute_basal_melt_rate!
export ThicknessThresholdCalving, EigenCalving, VonMisesCalving, FrontVelocityCalving, MaximumExtentCalving
export StressBalanceSolver, FinalStage
export VelocityVector, VelocityConjugateGradientSolver, JacobiPreconditioner, StressBalanceDiagonalPreconditioner,
       StressBalanceMultigridPreconditioner, PointJacobi, LineJacobi, TriangleMultigridPreconditioner
export Convergence, FixedIterations, DampedRichardson, PicardIteration
export solve!, adjoint_solve!, precondition!, picard_solve!
export checkpointed_gradient!, stress_balance_gradient!, stress_balance_gradient_workspace
export ice_volume, volume_above_flotation, grounded_area, floating_area, grounding_line_flux, calved_volume
export InverseProblem, Control, FieldMisfit, VelocityMisfit, grid_aligned_velocities, GradientPenalty, IdentityTransform, ExponentialTransform
export cost_and_gradient!, control_vector

using Adapt
using DocStringExtensions
using EnzymeCore: EnzymeCore
using KernelAbstractions: @kernel, @index
using LinearAlgebra: LinearAlgebra, Diagonal, Symmetric, UniformScaling, cholesky!, diag, diagind, norm

using Oceananigans
using Oceananigans: AbstractModel
using Oceananigans.Advection: div_Uc, UpwindBiased, BoundsPreservingWENO, materialize_advection, update_bounds_preserving_limiter!,
                             bounds_preserving_limiter, biased_weno_weights, weno_reconstruction,
                             _advective_tracer_flux_x, _advective_tracer_flux_y,
                             LeftBias, RightBias, upwind_biased_product, rescaled_reconstruction
# Oceananigans 0.120 renamed the biased face interpolations.
@static if isdefined(Oceananigans.Advection, :biased_interpolate_xᶠᶜᶜ)
    using Oceananigans.Advection: biased_interpolate_xᶠᶜᶜ, biased_interpolate_yᶜᶠᶜ
else
    const biased_interpolate_xᶠᶜᶜ = Oceananigans.Advection._biased_interpolate_xᶠᵃᵃ
    const biased_interpolate_yᶜᶠᶜ = Oceananigans.Advection._biased_interpolate_yᵃᶠᵃ
end
using Oceananigans.Architectures: on_architecture, device, convert_to_device
using Oceananigans.BoundaryConditions: DefaultBoundaryCondition, default_auxiliary_bc
using Oceananigans.DistributedComputations: Distributed, MPI, all_reduce, all_reduce!, reconstruct_global_grid, synchronize_communication!
using Oceananigans.Fields: interior, ZeroField
using Oceananigans.Grids: AbstractGrid, RectilinearGrid, OrthogonalSphericalShellGrid, Flat, Bounded, Periodic, TwoSided, Closed, Open,
                          topology, xnode, ynode, halo_size, znode,
                          cpu_face_constructor_x, cpu_face_constructor_y, pop_flat_elements, peripheral_node, inactive_cell, generate_coordinate,
                          λnode, φnode
using Oceananigans.Solvers: BatchedTridiagonalSolver
using Oceananigans.Operators: δxᶠᶜᶜ, δyᶠᶜᶜ, δxᶜᶠᶜ, δyᶜᶠᶜ, ∂xᶜᶜᶜ, ∂yᶜᶜᶜ, ∂xᶠᶠᶜ, ∂yᶠᶠᶜ, ∂xᶠᶜᶜ, ∂yᶜᶠᶜ,
                              Δxᶠᶠᶜ, Δyᶠᶠᶜ, Δxᶠᶜᶜ, Δyᶠᶜᶜ, Δxᶜᶠᶜ, Δyᶜᶠᶜ, Δxᶜᶜᶜ, Δyᶜᶜᶜ, Az, Azᶠᶜᶜ, Azᶜᶠᶜ, Azᶜᶜᶜ, Axᶠᶜᶜ, Ayᶜᶠᶜ, Vᶜᶜᶜ, δxᶜᵃᵃ, δyᵃᶜᵃ,
                              ℑxᶠᵃᵃ, ℑyᵃᶠᵃ, ℑxᶜᵃᵃ, ℑyᵃᶜᵃ, ℑxyᶜᶜᵃ, ℑxyᶠᶠᵃ, ℑxyᶠᶜᵃ, ℑxyᶜᶠᵃ, δxᶠᵃᵃ, δyᵃᶠᵃ, Azᶠᶠᶜ
using Oceananigans.TimeSteppers: TimeStepper, Clock, SplitRungeKuttaTimeStepper
using Oceananigans.Utils: prettysummary, sync_device!
using ReactantCore: @trace
using SparseArrays: SparseMatrixCSC, sparse, findnz, nzrange, rowvals, dropzeros!

import Oceananigans.Advection: cell_advection_timescale, reconstruction_extrema_x, reconstruction_extrema_y, reconstruction_extrema_z
import Oceananigans.Diagnostics: cell_diffusion_timescale
import Oceananigans: fields, prognostic_fields, initialize!, prognostic_state, restore_prognostic_state!, boundary_conditions
import Oceananigans.Architectures: architecture
import Oceananigans.BoundaryConditions: fill_halo_regions!
import Oceananigans.Fields: set!, CenterField
import Oceananigans.OutputWriters: checkpointer_address, default_included_properties
import Oceananigans.Simulations: iteration
import Oceananigans.TimeSteppers: update_state!, reset!, cache_current_fields!, rk_substep!
import Oceananigans.Utils: prettytime, launch!

include("Grids/sigma_grid.jl")
include("Fields/parameter_fields.jl")
include("Meshes/triangle_mesh.jl")
include("Meshes/triangulate_domain.jl")
include("StressBalances/depth_integrated.jl")
include("StressBalances/column_integrals.jl")
include("StressBalances/strain_rates.jl")
include("StressBalances/ssa_operator.jl")
include("StressBalances/driving_stress.jl")
include("Rheologies/arrhenius_rate_factor.jl")
include("Rheologies/glen_flow_law.jl")
include("Frictions/frictions.jl")
include("StressBalances/stress_balance_coefficients.jl")
include("StressBalances/diva.jl")
include("Models/ice_sheet_constants.jl")
include("Thermodynamics/till_effective_pressure.jl")
include("Groundings/subgrid_grounded_fraction.jl")
include("Solvers/iteration_controls.jl")
include("Solvers/velocity_vector.jl")
include("Meshes/mesh_fields.jl")
include("Meshes/thickness_reconstruction.jl")
include("Meshes/triangle_transport.jl")
include("Solvers/conjugate_gradient.jl")
include("StressBalances/diagonal_preconditioner.jl")
include("StressBalances/multigrid_preconditioner.jl")
include("Solvers/picard.jl")
include("StressBalances/stress_balance_solver.jl")
include("StressBalances/triangle_ssa_operator.jl")
include("StressBalances/triangle_coefficients.jl")
include("StressBalances/triangle_multigrid_preconditioner.jl")
include("StressBalances/shallow_ice.jl")
include("Models/smooth_ice_mask.jl")
include("Models/partial_cell_front.jl")
include("Models/calving.jl")
include("Thermodynamics/enthalpy_thermodynamics.jl")
include("Thermodynamics/enthalpy_conversions.jl")
include("Thermodynamics/layer_transport.jl")
include("Thermodynamics/strain_heating.jl")
include("Thermodynamics/column_energy_solve.jl")
include("Models/ice_sheet_fields.jl")
include("Models/checkpointed_gradient.jl")
include("Models/bed_deformation.jl")
include("Models/ice_sheet_model.jl")
include("Models/ice_sheet_model_methods.jl")
include("Models/ice_sheet_diagnostics.jl")
include("Inversions/Inversions.jl")
using .Inversions
include("Models/velocity_misfit.jl")
include("Models/time_stepping.jl")
include("BasalMelts/quadratic_basal_melt.jl")
include("Models/triangle_ice_sheet_model.jl")
include("Thermodynamics/mesh_thermodynamics.jl")

end # module Nunatak
