# How ice flows: SIA, SSA and DIVA

This page explains, without assuming a background in glaciology, what the three stress balances in Nunatak describe
and when to use each one. The equations themselves are on the [Stress balances](stress_balances.md) page.

## Ice is a very slow fluid

On the time scales of ice-sheet models, years to millennia, glacier ice behaves like an extremely viscous fluid. It
spreads under its own weight, like a pancake batter that takes centuries to move a few kilometres. Two properties
make it unusual:

- **It is shear-thinning.** The harder ice is pushed, the softer it becomes. With Glen's flow law and the usual
  exponent ``n = 3``, doubling the stress makes the ice deform about eight times faster (see
  [Rheology and sliding](rheology_and_sliding.md)).
- **It is much softer when warm.** Ice near its melting point deforms many times faster than ice at −30 °C, which
  is why the [thermodynamics](thermodynamics.md) matter for the flow.

A typical ice sheet has

- an **ice divide**, the high point from which ice flows outwards;
- a slow **interior**, where the ice is frozen or stuck to the bed and moves metres per year;
- **ice streams**, fast rivers of ice sliding over wet, slippery beds at hundreds of metres to kilometres per year;
- a **grounding line**, where the ice becomes thin enough to float;
- an **ice shelf**, floating on the ocean, which ends at a **calving front** where icebergs break off.

## Why approximate?

The complete description of slow viscous flow is the Stokes equations: three velocity components and the pressure,
at every point of a three-dimensional ice sheet. Solving them for a whole ice sheet over thousands of years is very
expensive.

Ice sheets, however, are thin. Antarctica is a few kilometres thick and a few thousand kilometres across, an
aspect ratio of about 1:1000. In such a thin layer some
stresses are much smaller than others and can be dropped. The approximations differ in *which* stresses they keep,
and each turns the three-dimensional problem into a two-dimensional one for the horizontal velocity.

## What pushes and what resists

Every approximation balances the same push against different kinds of resistance.

**The push** is the **driving stress**, ``\tau_d = \rho_i g H \nabla s``: the weight of the column of ice (density
``\rho_i``, gravity ``g``, thickness ``H``) times the slope of the ice surface ``s``. It is a difference in
pressure. The pressure at any depth in the ice is the weight of the ice above it, so the uphill side of a column, under
thicker ice, presses harder than the downhill side, and the column is pushed downhill. Ice therefore flows down the
slope of its *surface*, even where the bed underneath slopes the other way. Typical driving stresses are of order 100 kPa,
about atmospheric pressure.

**The resistance** comes from three places:

1. **Drag at the bed** (basal friction), large where the ice is frozen to rock and small where it slides over
   water-soaked sediment. Floating ice feels none.
2. **Vertical shear**: layers of ice sliding over the layers below, like a deck of cards pushed from the top.
3. **Membrane stresses**: stretching or squeezing along the flow, and shearing between fast and slow ice side by side,
   for example at the edges of an ice stream or where a shelf rubs against the walls of a bay. Through these stresses
   one part of the ice holds back, or pulls, another part far away. When a shelf held in a bay slows the ice
   upstream, this is called **buttressing**.

The three approximations below keep different parts of this resistance. The **shallow-ice approximation (SIA)**
keeps bed drag and vertical shear, so each column of ice balances its own driving stress. The **shallow-shelf
approximation (SSA)** keeps bed drag and membrane stresses, so columns push and pull on each other but do not shear
internally. The **depth-integrated viscosity approximation (DIVA)** keeps all three.

![Force balance on a column of ice in the shallow-ice and shallow-shelf approximations](../assets/schematics/force_balance.svg)

![Velocity at each height in the ice column in the three approximations](../assets/schematics/velocity_profiles.svg)

## Shallow-ice approximation (SIA)

**Picture:** a thick, slow ice sheet stuck to its bed. The driving stress is resisted almost entirely by drag at the
bed, and the ice moves by shearing, mostly in its lowest, warmest and most stressed part. The velocity grows from
zero at a frozen bed to its largest value at the surface (left panel above).

**What it keeps:** only the vertical shear. Membrane stresses are dropped, so neighbouring columns of ice do not push
or pull each other.

**Consequences:**

- The velocity at a point depends only on the thickness and surface slope *at that point*. For a frozen bed and
  ``n = 3``, the surface speed grows like ``H^4 |\nabla s|^3``: double the thickness and the ice flows sixteen times
  faster. There is no system of equations to solve, so SIA is cheap.
- The thickness then evolves like a nonlinear diffusion that flattens bumps in the surface. Explicit time steps must
  stay below a diffusive limit that shrinks with the square of the grid spacing, so fine grids need many short steps.
- Basal sliding can be added with a friction law: the sliding speed is set so that the bed drag balances the
  driving stress locally.

**Where it fails:** wherever membrane stresses matter, that is, ice shelves (no bed drag at all, so the SIA has
nothing to balance the push with; in Nunatak floating ice is held still under `ShallowIce()`), ice streams,
grounding lines, and ice divides in detail.

**Use it for:** slow, land-based ice sheets and ice caps, idealized tests such as the Halfar dome and EISMINT, and
quick, cheap experiments.

## Shallow-shelf approximation (SSA)

**Picture:** a floating ice shelf, or an ice stream sliding over a slippery bed. With little or no drag underneath
there is almost no vertical shear, so the whole column moves at the same speed, like a plug (middle panel above).

**What it keeps:** the membrane stresses and the bed drag. Vertical shear is dropped.

**Consequences:**

- Every column of ice pushes and pulls on its neighbours, so the velocity everywhere depends on the ice everywhere
  else. Thinning one part of a shelf can speed up ice far upstream. This is how SSA captures buttressing and the
  behaviour of grounding lines.
- The velocity comes from a coupled, nonlinear two-dimensional problem over the whole domain. Nunatak solves it with
  Picard iterations around a preconditioned conjugate-gradient solver (see [Numerics](numerics.md)). Each step costs
  more than with the SIA, but the time step is limited by how far the ice moves per step rather than by the
  diffusive limit of the SIA.

**Where it fails:** in slow, sticky regions. With no vertical shear, ice frozen to its bed would hardly move in the SSA,
whereas in reality it creeps by shearing.

**Use it for:** ice shelves and ice streams, marine ice sheets and grounding-line studies such as MISMIP+, and
calving experiments. `DepthIntegrated()` is the default stress balance of [`IceSheetModel`](@ref).

## Depth-integrated viscosity approximation (DIVA)

**Picture:** both at once. Ice slides at the bed *and* shears above it (right panel above).

**What it keeps:** the membrane stresses of the SSA plus the vertical shear driven by the bed drag
[Goldberg2011, Lipscomb2019](@citep). It solves the same kind of two-dimensional problem as the SSA, but

- the viscosity felt by the ice includes the vertical shear, and
- the bed drag is reduced, because part of the motion now comes from the ice deforming above the bed instead of
  sliding.

After the solve, the sliding velocity at the bed and the full velocity profile through the column are reconstructed.

**Consequences:**

- Where the bed is slippery or the ice floats, there is little vertical shear and DIVA reduces to the SSA.
- Where the bed is sticky, most of the motion comes from shearing, as in the SIA.
- One set of equations therefore covers the interior, ice streams and ice shelves, and the transitions between them.
  DIVA uses the same solver as the SSA plus integrals through each column, so it costs about as much.

**Use it for:** whole ice sheets with both slow and fast flow, such as Antarctica or Greenland, and whenever you are
unsure which of the other two applies.

## Choosing a stress balance

The sketch below shows where on an ice sheet each approximation applies; DIVA covers all three regions.

![An ice sheet from its divide to an ice shelf, with the regions where each approximation applies](../assets/schematics/ice_sheet_regimes.svg)

| | SIA | SSA | DIVA |
|---|---|---|---|
| Keyword | `ShallowIce()` | `DepthIntegrated()` | `DepthIntegrated(shear = DIVAShear())` |
| Ice moves by | shearing over the bed | sliding, as a plug | sliding and shearing |
| Resistance from | bed drag, locally | bed drag and neighbouring ice | bed drag and neighbouring ice |
| Floating ice | held still | yes | yes |
| Velocity solve | none, local formula | coupled 2D problem | coupled 2D problem |
| Cost per step | lowest | higher | about the SSA |
| Good for | slow ice sheets and ice caps | shelves, streams, grounding lines | whole ice sheets |

All three are selected with the `stress_balance` keyword of [`IceSheetModel`](@ref):

```julia
model = IceSheetModel(grid; stress_balance = DepthIntegrated(shear = DIVAShear()), rheology, friction, bed)
```

The [Stress balances](stress_balances.md) page gives the equations, the boundary conditions at walls, open sides
and calving fronts, and the discretization.
