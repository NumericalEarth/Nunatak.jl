module Inversions

export InverseProblem, Control, FieldMisfit, GradientPenalty, IdentityTransform, ExponentialTransform
export cost_and_gradient!, control_vector

using DocStringExtensions
using KernelAbstractions: @kernel, @index

using Oceananigans
using Oceananigans.Architectures: architecture, on_architecture
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Fields: interior
using Oceananigans.Operators: δxᶠᶜᶜ, δyᶜᶠᶜ, Δxᶠᶜᶜ, Δyᶜᶠᶜ, Azᶠᶜᶜ, Azᶜᶠᶜ
using Oceananigans.Utils: launch!

using ..Nunatak: solve_stress_balance!

import Oceananigans.Fields: set!

include("transforms.jl")
include("controls.jl")
include("misfits.jl")
include("regularizations.jl")
include("inverse_problem.jl")

end # module Inversions
