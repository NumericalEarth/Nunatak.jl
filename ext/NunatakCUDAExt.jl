module NunatakCUDAExt

using CUDA: CUDA, CUDABackend, CuGraphExec
using Nunatak: Nunatak
using Oceananigans.Architectures: GPU
using Oceananigans.DistributedComputations: Distributed

struct VCycleGraphs
    executables :: Dict{UInt, CuGraphExec}
end

const CUDAArchitecture = Union{GPU{<:CUDABackend}, Distributed{<:GPU{<:CUDABackend}}}

Nunatak.v_cycle_recording(arch::CUDAArchitecture, record_v_cycle) = v_cycle_recording(arch, Val(record_v_cycle))
v_cycle_recording(arch, ::Val{false}) = nothing

# The graphs replay NCCL operations, so they are destroyed at exit before the communicators they use, whose
# `atexit` hook was registered earlier and so runs later. Unreachable graphs are destroyed by their finalizers.
function v_cycle_recording(arch, ::Val{true})
    graphs = VCycleGraphs(Dict{UInt, CuGraphExec}())
    recording = WeakRef(graphs)
    atexit(() -> destroy_v_cycle_graphs!(recording.value))
    return graphs
end

function destroy_v_cycle_graphs!(graphs)
    destroy_executables!(graphs)
    GC.gc(true)
    CUDA.synchronize()
    return nothing
end

destroy_executables!(::Nothing) = nothing

function destroy_executables!(graphs::VCycleGraphs)
    CUDA.synchronize()
    for executable in values(graphs.executables)
        finalize(executable)
        finalize(executable.graph)
    end
    empty!(graphs.executables)
    return nothing
end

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
