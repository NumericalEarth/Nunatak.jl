"""
$(TYPEDEF)

Iterate until the residual norm falls below `max(reltol ‖r₀‖, abstol)` or `maxiter` is reached.
The trip count depends on the data, so reverse-mode AD goes through a custom adjoint instead.

- `reltol`: relative tolerance
- `abstol`: absolute tolerance
- `maxiter`: maximum number of iterations
"""
struct Convergence{FT}
    reltol :: FT
    abstol :: FT
    maxiter :: Int
end

"""
$(TYPEDSIGNATURES)

```jldoctest
julia> using Nunatak

julia> Convergence(; reltol = 1e-10, maxiter = 50)
Convergence{Float64}(1.0e-10, 0.0, 50)
```
"""
function Convergence(FT = Float64; reltol = sqrt(eps(FT)), abstol = 0, maxiter = 1000)
    return Convergence(convert(FT, reltol), convert(FT, abstol), maxiter)
end

"""
$(TYPEDEF)

Iterate exactly `iterations` times. A fixed trip count traces to straight-line code, which
Reactant reverse mode differentiates cheaply (pattern of Breeze.jl `Solvers.FixedIterations`).

- `iterations`: number of iterations
"""
struct FixedIterations
    iterations :: Int
end

"""
$(TYPEDEF)

Differentiable correction after `FixedIterations` Picard iterations, for reverse modes that do not apply
Nunatak's Enzyme rules (Reactant). The Picard solution `x★` is held without derivatives, then `iterations`
steps `x ← x + damping M (b − A(x) x)` follow, with `M` the approximation of `A(x)⁻¹` from `inner_iterations`
preconditioned Richardson iterations. Each step contracts the error of the derivative by about
`max(|1 − damping a|, |1 − damping b|)` for the spectrum `[a, b]` of `M J`, `J` the Newton Jacobian;
Glen's law with exponent `n` puts it near `[1/n, 1]`, so `damping = 2n / (n + 1)` is the best choice when
`M` is accurate. The default suits `n = 3` with a multigrid preconditioner.

- `iterations`: number of correction steps
- `inner_iterations`: preconditioned Richardson iterations approximating each linear solve
- `damping`: step length
"""
struct DampedRichardson{FT}
    iterations :: Int
    inner_iterations :: Int
    damping :: FT
end

"""
$(TYPEDSIGNATURES)

```jldoctest
julia> using Nunatak

julia> DampedRichardson(; iterations = 20)
DampedRichardson{Float64}(20, 10, 1.4)
```
"""
DampedRichardson(FT = Float64; iterations = 30, inner_iterations = 10, damping = 1.4) =
    DampedRichardson(iterations, inner_iterations, convert(FT, damping))
