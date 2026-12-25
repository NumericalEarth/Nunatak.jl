# Antarctic friction inversion

The script `examples/antarctica/friction_inversion.jl` infers the basal friction coefficient of the grounded
Antarctic Ice Sheet from observed surface velocities. It applies the [inversion toolkit](inversions.md) to real
data, and is the step after the [twin experiment](literated/friction_inversion.md), where the true friction is known.

The documentation build does not run this script: one of its inputs needs a login, and it takes too long. With the
default 32 km grid, 30 L-BFGS iterations take about 20 minutes on 16 CPU threads, and the cost grows
at least as ``1/Δx^2`` on finer grids.

## Data

| Input | Source | Access |
|:------|:-------|:-------|
| Ice thickness and bed elevation | BedMachine Antarctica v4.1 (Morlighem et al., 2020), NSIDC data set NSIDC-0756 | Free NASA Earthdata login; download the NetCDF file (about 1.2 GB) into the working directory |
| Surface velocities | ITS_LIVE v2 Antarctic velocity mosaic (Gardner et al., 2018) | Public; the script reads one coarse overview of the cloud-optimized GeoTIFFs over HTTP |

BedMachine is block-averaged from 500 m to the model grid. Patches of ice that are smaller than ten cells or that
do not touch grounded ice are removed. ITS_LIVE pixels are averaged in each cell, then onto the cell faces where
the model's velocities live. The uncertainty of each observation is 10 m/a plus 5 % of the observed speed.

## Model

- Depth-integrated (SSA) stress balance with free-slip walls, a sub-grid grounded fraction, and partial cells at
  calving fronts.
- Glen's flow law with a uniform rate factor, ``A = 3.5 × 10^{-25}\,\mathrm{Pa^{-3}\,s^{-1}}``, the value for ice at
  -10 °C (Cuffey and Paterson, 2010). Real Antarctic ice is colder near the surface and warmer near the bed; an
  isothermal rate factor puts that difference into the inverted friction.
- Regularized Coulomb sliding. The control is ``θ = \log(C / C_0)`` on grounded cells, with a
  [`GradientPenalty`](@ref) of strength ``λ``.
- A cap of 0.02 on the surface slope in the driving stress, since coarse grids make the ice margins too steep.

## Running

```
julia --project=examples/antarctica -e 'using Pkg; Pkg.instantiate()'
julia --project=examples/antarctica -t 16 examples/antarctica/friction_inversion.jl
```

The settings at the top of the script set the grid spacing `Δx` (32 km by default), `λ`, the number of L-BFGS
iterations and the number of Picard iterations. Gradients are computed on the CPU, so use as many threads as the
machine has.

After every accepted L-BFGS step the script saves the friction coefficient to
`antarctic_friction_inversion_<Δx>km_lambda<λ>.jld2`. To continue a run, load `C` from that file and
`set!(model.friction.coefficient, C)` before building the [`InverseProblem`](@ref): the controls start from the
model's current parameters.

## Choosing λ

Run the inversion for several ``λ``, for example 0.1, 1, 10 and 100, and compare ``χ^2/N``, twice the final misfit
divided by the number of observations. By the discrepancy principle, choose the largest ``λ`` with
``χ^2/N ≈ 1``. A larger ``λ`` gives a smoother friction that no longer fits the data; a smaller one fits the noise.
At coarse resolution the model may not reach ``χ^2/N ≈ 1`` for any ``λ``, because the grid cannot represent narrow
ice streams; the inverted friction then also absorbs that error.

## Going further

- **Temperature.** Replace the uniform rate factor by `ArrheniusRateFactor` with an enthalpy field from a thermal
  spin-up, set with `set!(model; E)`.
- **Resolution.** Finer grids resolve the ice streams but cost more per evaluation: the number of cells grows as
  ``1/Δx^2``, and the linear solves need more iterations.

## References

- Cuffey, K. M. and Paterson, W. S. B. (2010). *The Physics of Glaciers*, 4th edition. Butterworth-Heinemann.
- Gardner, A. S. et al. (2018). Increased West Antarctic and unchanged East Antarctic ice discharge over the last
  7 years. *The Cryosphere*, 12, 521–547.
- Morlighem, M. et al. (2020). Deep glacial troughs and stabilizing ridges unveiled beneath the margins of the
  Antarctic ice sheet. *Nature Geoscience*, 13, 132–137.
