module NunatakCUDAExt

using CUDA: CUDA, CUDABackend, CuGraphExec
using Nunatak: Nunatak
using Oceananigans.Architectures: GPU
using Oceananigans.DistributedComputations: Distributed

struct VCycleGraphs
    executables :: Dict{UInt, CuGraphExec}
end

Nunatak.v_cycle_recording(::Union{GPU{<:CUDABackend}, Distributed{<:GPU{<:CUDABackend}}}, record_v_cycle) =
    record_v_cycle ? VCycleGraphs(Dict{UInt, CuGraphExec}()) : nothing

# A graph replays the kernels on the arrays it was recorded with, so it is kept for each set of them.
function Nunatak.replay_v_cycle!(graphs::VCycleGraphs, z, r, coefficients, walls, P)
    key = objectid((z, r, coefficients, walls))
    launch_v_cycle!(get(graphs.executables, key, nothing), graphs, key, z, r, coefficients, walls, P)
    return nothing
end

function launch_v_cycle!(executable::CuGraphExec, graphs, key, args...)
    CUDA.launch(executable)
    return nothing
end

# The first V-cycle runs directly, which also compiles its kernels, and is then recorded without running.
function launch_v_cycle!(::Nothing, graphs, key, args...)
    Nunatak.replay_v_cycle!(nothing, args...)
    graph = CUDA.capture() do
        Nunatak.replay_v_cycle!(nothing, args...)
    end
    graphs.executables[key] = CUDA.instantiate(graph)
    return nothing
end

end # module
