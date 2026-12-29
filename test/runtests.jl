using Test
using LinearAlgebra: dot, norm
using Oceananigans
using Oceananigans.Architectures: on_architecture
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Nunatak
using Documenter
using MPI: mpiexec

const arch = get(ENV, "TEST_ARCHITECTURE", "CPU") == "GPU" ? GPU() : CPU()
const group = get(ENV, "TEST_GROUP", "all")
@info "Testing on" arch group

run_group(name) = group == "all" || group == name

include("toy_problems.jl")

@testset "Nunatak" begin
    if run_group("core")
        include("test_sigma_grid.jl")
        include("test_conjugate_gradient.jl")
        include("test_triangle_mesh.jl")
        include("test_triangulate_domain.jl")
        include("test_triangle_stress_balance.jl")
        include("test_triangle_multigrid.jl")
        include("test_triangle_transport.jl")
        include("test_triangle_model.jl")
        include("test_ssa_operator.jl")
        include("test_curvilinear_grid.jl")
        include("test_glen_viscosity.jl")
        include("test_friction.jl")
        include("test_ice_mask.jl")
        include("test_multigrid_preconditioner.jl")
        include("test_open_boundaries.jl")
        include("test_grounding.jl")
        include("test_consistent_geometry.jl")
        include("test_basal_melt.jl")
        include("test_calving_front.jl")
        include("test_front_advance.jl")
        include("test_calving.jl")
        include("test_bed_deformation.jl")
        include("test_ice_sheet_diagnostics.jl")
        include("test_diva.jl")
        include("test_shallow_ice.jl")
        include("test_thickness.jl")
        include("test_thermodynamics.jl")
        include("test_mesh_thermodynamics.jl")
        include("test_till_effective_pressure.jl")
        include("test_rate_factor.jl")
        include("test_model.jl")
        include("test_halo_adjoint.jl")
        include("test_inversion.jl")

        if arch isa CPU
            @testset "Distributed" begin
                test_file = joinpath(@__DIR__, "test_distributed.jl")
                command = `$(mpiexec()) -n 4 $(Base.julia_cmd()) --heap-size-hint=3G --project=$(Base.active_project()) $test_file`
                @test success(pipeline(command; stdout, stderr))
            end
        end
    end

    if run_group("ad") && arch isa CPU
        # The MPI ranks run while this process is alive, so they go before the memory-heavy AD tests.
        @testset "Distributed Enzyme" begin
            test_file = joinpath(@__DIR__, "test_distributed_enzyme.jl")
            command = `$(mpiexec()) -n 4 $(Base.julia_cmd()) --heap-size-hint=3G --project=$(Base.active_project()) $test_file`
            @test success(pipeline(command; stdout, stderr))
        end

        include("test_enzyme.jl")
        include("test_triangle_enzyme.jl")
        include("test_inversion_enzyme.jl")

        @testset "Doctests" begin
            doctest(Nunatak; manual = false)
        end
    end

    if (run_group("reactant") || run_group("reactant_large")) && arch isa CPU
        include("reactant_test_shelf.jl")
        run_group("reactant") && include("test_reactant.jl")
        # Needs about 46 GB of memory, more than a standard GitHub runner has, so CI does not run this group.
        run_group("reactant_large") && include("test_reactant_large.jl")
    end
end
