from ..model import P

PH = "Physics and solvers"

P("studies", "Studies, boundary conditions and loads", PH, kw="study add physics boundary condition load dirichlet neumann robin displacement force flux convection radiation heat source initial condition amplitude time window named selection",
  summary="What a study is and which BCs / loads each physics accepts.",
  body=r'''
:::facts
GUI | Physics (tree) ▸ Add Study; each study has its own BCs, loads, time settings
Console | [[cmd:create_study]]  [[cmd:remove_study]]  [[cmd:move_study]]  [[cmd:delete_bc_or_load]]  [[cmd:list_bcs_and_loads]]
:::

## Study types
| Physics | Time type | Status | Page |
|---|---|---|---|
| Solid Mechanics | Stationary | implemented | [[solid-stationary]] |
| Solid Mechanics | Transient | implemented | [[solid-transient]] |
| Heat Transfer | Stationary | implemented | [[heat-stationary]] |
| Heat Transfer | Transient | implemented | [[heat-transient]] |
| Solid Mechanics | Eigenfrequency, Linear Buckling | selectable, **not implemented** | [[limitations]] |

Several studies can coexist; each solves independently unless linked by [[coupling]].

## Boundary conditions and loads
:::figure bc_types | The three boundary-condition families for the thermal problem. Structural BCs follow the same Dirichlet / Neumann idea.
:::

### Solid mechanics
| Item | Applies to | Inputs | Console |
|---|---|---|---|
| Displacement BC (Dirichlet) | points, edges | fix Ux / Uy (+ prescribed value); beams: rotation | [[cmd:add_displacement_bc]] |
| Point force | points | Fx, Fy, Mz | [[cmd:add_point_force]] |
| Distributed load | edges | (q<sub>x</sub>, q<sub>y</sub>) at start and end of the curve, global or local axes | [[cmd:add_distributed_load]] |
| Distributed moment | edges (beams) | m<sub>z</sub> | [[cmd:add_distributed_moment]] — **stored but not assembled; no effect** |
| Initial displacement / velocity | whole model | u₀, v₀ (transient) | [[cmd:set_initial_disp_vel]] |

### Heat transfer
| Item | Applies to | Inputs | Console |
|---|---|---|---|
| Prescribed temperature (Dirichlet) | points, edges | T | [[cmd:add_prescribed_temperature]] |
| Heat flux (Neumann) | edges | q, positive = **into** the body | [[cmd:add_heat_flux]] |
| Convection (Robin) | edges | h, T<sub>∞</sub> | [[cmd:add_convection_bc]] |
| Heat source | surfaces | Q̇ in W/m³ | [[cmd:add_heat_source]] |
| Radiation | edges | ε, T<sub>surr</sub> | [[cmd:add_radiation_bc]] — **stored but not assembled; no effect** |
| Initial temperature | whole model / selection | T₀ | [[cmd:set_global_initial_temperature]]  [[cmd:set_initial_temperature]] |

## Time dependence of a load (transient studies)
Many items accept an **amplitude** `amp` (expression in `t`) and a **time window** `t_start … t_end`. The applied value is value × amp(*t*) inside the window, zero outside.

| Amplitude example | Meaning |
|---|---|
| `1` | constant (default) |
| `sin(2*pi*50*t)` | 50 Hz harmonic |
| `1-exp(-t/0.1)` | smooth ramp-up |

Allowed names: `t, pi, e, sin, cos, tan, tanh, exp, log, sqrt, abs`.

:::warn Silent fallback
If an amplitude expression cannot be parsed, COFFEE uses **1.0** (constant) instead of reporting an error. Check the response against what you intended.
:::
''')

# ───────────────────────────── solid stationary ─────────────────────────────
P("solid-stationary", "Solid mechanics — stationary", PH + "/Solid mechanics", kw="static linear elasticity stiffness matrix K u = F displacement stress strain reaction plane stress plane strain isoparametric gauss shape function jacobian B matrix D matrix partition dirichlet von mises",
  summary="Linear elastic equilibrium: K U = F with constraints, recovery of strain, stress and reactions.",
  body=r'''
:::facts
GUI | Physics ▸ Study (Solid Mechanics / Stationary) ▸ BCs + Loads; Solve ({{F5}})
Console | [[cmd:create_study]]("Solid Mechanics", "Stationary") · [[cmd:solve]]
Elements | truss, Euler–Bernoulli / Timoshenko beam (2- and 3-node), T3, T6, Q4, Q8 — [[solid-elements]]
Assumes | small strains, linear isotropic material, static loads
Output | U, rotation (beams), reactions, ε and σ at nodes, von Mises, principal, Tresca — [[post-quantities]]
:::

:::plain
Each element behaves like a (multi-dimensional) spring. Assemble all springs into one big system $\mathbf{K}\mathbf{U}=\mathbf{F}$, fix the supports, solve for displacements; strains come from the displacement gradients, stresses from Hooke's law.
:::

## Inputs
| Input | Symbol | Unit | Where |
|---|---|---|---|
| Young's modulus, Poisson's ratio | $E,\ \nu$ | Pa, – | [[mat-model]] |
| Thickness, planar state | $t$ | m | [[elem-settings]] |
| Section area, inertia (1-D) | $A,\ I_z$ | m², m⁴ | [[elem-settings]] |
| Supports, forces, tractions | $\bar{\mathbf{u}},\ \mathbf{F}$ | m, N | [[studies]] |

## Formulation

### Governing equations
$$ \nabla\cdot\mathbf{\sigma} = \mathbf{0}\ \text{in}\ \Omega,\qquad \mathbf{u}=\bar{\mathbf{u}}\ \text{on}\ \Gamma_u,\qquad \mathbf{\sigma}\mathbf{n}=\bar{\mathbf{t}}\ \text{on}\ \Gamma_t $$ #strong
^ Equilibrium without body force (COFFEE has no body-force / gravity input).

$$ \mathbf{\varepsilon} = \mathbf{B}\,\mathbf{u}^{(e)}, \qquad \mathbf{\sigma} = \mathbf{D}\,\mathbf{\varepsilon} $$ #hooke
^ Strain from nodal displacements, stress from Hooke's law. Vectors use Voigt order $[xx,\ yy,\ xy]$ with engineering shear strain $\gamma_{xy}$.

### Constitutive matrix

:::matrix \mathbf{D}_{\sigma} = \dfrac{E}{1-\nu^{2}}
1 & \nu & 0
\nu & 1 & 0
0 & 0 & \dfrac{1-\nu}{2}
:::
^ Plane stress ($\sigma_z=0$) — thin plates.

:::matrix \mathbf{D}_{\varepsilon} = \dfrac{E}{(1+\nu)(1-2\nu)}
1-\nu & \nu & 0
\nu & 1-\nu & 0
0 & 0 & \dfrac{1-2\nu}{2}
:::
^ Plane strain ($\varepsilon_z=0$) — long bodies; then $\sigma_z=\nu(\sigma_x+\sigma_y)$, minus the thermal part $E\alpha\,\Delta T$ when a thermal load is active (see [[coupling]]).

### Element stiffness (isoparametric)
The element geometry and the displacement use the same shape functions $N_i(\xi,\eta)$:

$$ \mathbf{x}=\sum_i N_i(\xi,\eta)\,\mathbf{x}_i,\qquad \mathbf{u}=\sum_i N_i(\xi,\eta)\,\mathbf{u}_i $$ #iso

$$ \mathbf{K}^{(e)} = \int_{\Omega^{(e)}} t\,\mathbf{B}^{\mathsf{T}}\mathbf{D}\,\mathbf{B}\,\mathrm{d}A \;\approx\; \sum_{g} w_g\; t\;\mathbf{B}^{\mathsf{T}}\mathbf{D}\,\mathbf{B}\,\det\mathbf{J}\,\Big|_{(\xi_g,\eta_g)} $$ #ke
^ Numerical integration over Gauss points $g$ with weights $w_g$; rule per element in [[elem-settings]].

:::matrix \mathbf{J}=
\partial x/\partial\xi & \partial y/\partial\xi
\partial x/\partial\eta & \partial y/\partial\eta
:::
$$ \nabla_{x}N_i=\mathbf{J}^{-1}\,\nabla_{\xi}N_i,\qquad \nabla_{\xi}=(\partial_\xi,\ \partial_\eta)^{\mathsf{T}},\ \ \nabla_{x}=(\partial_x,\ \partial_y)^{\mathsf{T}} $$ #jac
^ The Jacobian maps natural to physical derivatives; $\det\mathbf{J}\le 0$ means an inverted element (bad mesh).

### Loads
| Load | Equivalent nodal force |
|---|---|
| Point force | added directly to the node's DOFs |
| Distributed load on an edge segment of length $L$, end values $\mathbf{q}_a,\mathbf{q}_b$ | $\mathbf{f}_a=\dfrac{L}{6}(2\mathbf{q}_a+\mathbf{q}_b),\quad \mathbf{f}_b=\dfrac{L}{6}(2\mathbf{q}_b+\mathbf{q}_a)$ |

The load $\mathbf{q}$ varies linearly along the **whole curve** (value at its first point → value at its last point). Components may be in *global* axes or in the edge's *local* (tangent, normal) frame. Thickness is **not** multiplied into distributed loads: $\mathbf{q}$ is force per length of edge.

### Solving with constraints
Partition DOFs into free (f) and constrained (c):

$$ \mathbf{K}_{ff}\mathbf{U}_f+\mathbf{K}_{fc}\bar{\mathbf{U}}_c=\mathbf{F}_f,\qquad \mathbf{K}_{cf}\mathbf{U}_f+\mathbf{K}_{cc}\bar{\mathbf{U}}_c=\mathbf{F}_c+\mathbf{R} $$ #part
^ Free (f) and constrained (c) DOFs; $\bar{\mathbf{U}}_c$ are the prescribed values, $\mathbf{R}$ the unknown reactions.

$$ \mathbf{U}_f=\mathbf{K}_{ff}^{-1}\left(\mathbf{F}_f-\mathbf{K}_{fc}\bar{\mathbf{U}}_c\right),\qquad \mathbf{R}=\mathbf{K}_{cf}\mathbf{U}_f+\mathbf{K}_{cc}\bar{\mathbf{U}}_c-\mathbf{F}_c $$ #solve
^ Reactions $\mathbf{R}$ are the forces the supports must supply. Solver details: [[linear-solver]].

## Procedure
1. Build element matrices → assemble sparse $\mathbf{K}$ (scipy).
2. Assemble $\mathbf{F}$ from point forces and edge tractions.
3. Apply Dirichlet values, solve {eq:solve}.
4. Recover strain and stress at Gauss points, extrapolate to nodes, average between elements ([[post-quantities]]).

## Output
Nodal displacements (and rotations for beams), reaction forces, strain/stress fields for continuum elements. **Beams and trusses report displacements only** — stress and strain are stored as undefined (NaN).

## Checks you can do
- Sum of reactions = sum of applied loads (equilibrium).
- Refine the mesh: displacements converge from below (FE is stiffer than reality).
- Stress is less accurate than displacement and is *discontinuous* between elements before averaging.

:::warn Rigid-body motion
If the model is not fully supported, $\mathbf{K}_{ff}$ is singular. COFFEE then falls back to a least-squares solution — displacements may look plausible but contain arbitrary rigid motion. See [[errors]].
:::
''')

P("solid-elements", "Element library", PH + "/Solid mechanics", kw="truss beam euler bernoulli timoshenko T3 T6 Q4 Q8 triangle quadrilateral shape functions nodes degrees of freedom gauss quadrature locking hermite 2-node 3-node",
  summary="Every element: nodes, DOFs, shape functions, integration.",
  body=r'''
## Summary
| Element | Nodes | DOF / node | Unknown field | Shape functions | Typical use |
|---|---|---|---|---|---|
| Truss | 2 | 2 ($u,v$) | axial force only | linear | pin-jointed frames |
| Beam (EB or Timoshenko) | 2 | 3 ($u,v,\theta$) | axial + bending | linear + Hermite / linear | frames |
| Beam, quadratic | 3 | 3 | axial + bending | quadratic | smoother beams |
| **T3** | 3 | 2 | displacement | linear | simple, needs fine mesh |
| **T6** | 6 | 2 | displacement | quadratic | accurate triangles |
| **Q4** | 4 | 2 | displacement | bilinear | simple quads |
| **Q8** | 8 | 2 | displacement | serendipity quadratic | accurate quads |

:::figure elements | Node numbering in natural coordinates. Corner nodes first, then mid-side nodes. × marks a Gauss point.
:::

## Continuum shape functions
| Element | $N_i(\xi,\eta)$ |
|---|---|
| T3 | $N_1=1-\xi-\eta,\ N_2=\xi,\ N_3=\eta$ |
| T6 | with $\lambda=1-\xi-\eta$: $N_{1}=\lambda(2\lambda-1),\ N_2=\xi(2\xi-1),\ N_3=\eta(2\eta-1),\ N_4=4\lambda\xi,\ N_5=4\xi\eta,\ N_6=4\eta\lambda$ |
| Q4 | $N_i=\tfrac14(1+\xi\xi_i)(1+\eta\eta_i)$ |
| Q8 corners | $N_i=\tfrac14(1+\xi\xi_i)(1+\eta\eta_i)(\xi\xi_i+\eta\eta_i-1)$ |
| Q8 mid-side | $N_i=\tfrac12(1-\xi^2)(1+\eta\eta_i)$ or $\tfrac12(1+\xi\xi_i)(1-\eta^2)$ |

Each shape function is 1 at its own node and 0 at the others, and $\sum N_i=1$.

## 1-D elements
:::figure beam_dofs | Beam element: axial u, transverse v and rotation θ at each end.
:::

:::matrix \mathbf{K}^{(e)}_{truss}=\dfrac{EA}{L}
1 & -1
-1 & 1
:::
^ Truss in local axis; rotated to global with the direction cosines.

:::matrix \mathbf{K}^{(e)}_{EB}=\dfrac{EI}{L^{3}}
12 & 6L & -12 & 6L
6L & 4L^{2} & -6L & 2L^{2}
-12 & -6L & 12 & -6L
6L & 2L^{2} & -6L & 4L^{2}
:::
^ Euler–Bernoulli bending block for $(v_1,\theta_1,v_2,\theta_2)$, added to the axial $EA/L$ terms; cubic Hermite shape functions.

| Theory | Includes | Notes |
|---|---|---|
| Euler–Bernoulli | bending only | for slender beams ($L/h \gtrsim 10$) |
| Timoshenko | bending + shear deformation, $G=\tfrac{E}{2(1+\nu)}$, shear factor $\kappa=5/6$ | thick beams; use reduced integration if it **locks** ([[elem-settings]]) |

## Integration rules
Gauss points per element: see the table in [[elem-settings]]. Rule of thumb: the rule must integrate $\mathbf{B}^{\mathsf{T}}\mathbf{D}\mathbf{B}$ exactly for undistorted elements; fewer points are cheaper but can add zero-energy modes.

:::tip Choosing an element
Start with **Q8** (or **T6**) — quadratic elements capture bending with few elements. Use **Q4/T3** only on fine meshes; T3 is the stiffest and needs the finest mesh.
:::
''')

# ───────────────────────────── heat stationary ─────────────────────────────
P("heat-stationary", "Heat transfer — stationary", PH + "/Heat transfer", kw="steady state conduction fourier thermal conductivity temperature k T flux convection film coefficient robin neumann dirichlet heat source gradient",
  summary="Steady conduction: (K + K_conv) T = Q with prescribed T, flux, convection and sources.",
  body=r'''
:::facts
GUI | Physics ▸ Study (Heat Transfer / Stationary)
Console | [[cmd:create_study]]("Heat Transfer", "Stationary")
Elements | T3, T6, Q4, Q8 and 1-D rods (same shape functions as [[solid-elements]], one DOF per node)
Assumes | constant conductivity $k$, no radiation, no time dependence
Requires | at least one Prescribed Temperature boundary
Output | T at nodes; heat flux $\mathbf{q}$ and gradient $\nabla T$ — [[post-quantities]]
:::

:::plain
Heat flows from hot to cold at a rate proportional to the temperature gradient. In steady state, heat entering any region equals heat leaving plus what is generated inside.
:::

## Inputs
| Input | Symbol | Unit | Where |
|---|---|---|---|
| Conductivity | $k$ | W/(m·K) | [[mat-model]] |
| Thickness | $t$ | m | [[elem-settings]] |
| Prescribed T, flux, convection, source | $\bar T,\ \bar q,\ h,\ T_\infty,\ \dot Q$ | K, W/m², W/(m²·K), K, W/m³ | [[studies]] |

## Formulation
$$ -\nabla\cdot(k\nabla T)=\dot Q\ \ \text{in}\ \Omega $$ #heat
^ Fourier conduction with volumetric source $\dot Q$.

| Boundary | Condition |
|---|---|
| $\Gamma_T$ (Dirichlet) | $T=\bar T$ |
| $\Gamma_q$ (Neumann) | $-k\,\partial T/\partial n=\bar q$ (positive = heat **into** the body) |
| $\Gamma_c$ (Robin) | $-k\,\partial T/\partial n=h\,(T-T_\infty)$ |

### Element matrices
With $\mathbf{B}=\nabla N$ (temperature gradient operator):

$$ \mathbf{K}^{(e)}=\int_{\Omega^{(e)}} k\,t\,\mathbf{B}^{\mathsf{T}}\mathbf{B}\,\mathrm{d}A,\qquad \mathbf{f}_Q^{(e)}=\int_{\Omega^{(e)}} \dot Q\,t\,\mathbf{N}^{\mathsf{T}}\,\mathrm{d}A $$ #kth

On a boundary segment of length $L_s$ and thickness $t_s$ (linear edge shape functions):

:::matrix \mathbf{K}_{c}^{(s)}=\dfrac{h\,t_s L_s}{6}
2 & 1
1 & 2
:::
^ Convection adds this to $\mathbf{K}$ ...

$$ \mathbf{f}_c^{(s)}=\frac{h\,T_\infty\,t_s L_s}{2}[1,\ 1]^{\mathsf{T}},\qquad \mathbf{f}_q^{(s)}=\frac{\bar q\,t_s L_s}{2}[1,\ 1]^{\mathsf{T}} $$ #fq
^ ... and these go to the right-hand side.

### System
$$ \left(\mathbf{K}+\mathbf{K}_c\right)\mathbf{T}=\mathbf{f}_Q+\mathbf{f}_q+\mathbf{f}_c $$ #system
^ Solved with prescribed-temperature DOFs partitioned out, exactly like displacement constraints ([[solid-stationary#solving-with-constraints|solving with constraints]]).

### Recovery
$$ \nabla T=\mathbf{B}\,\mathbf{T}^{(e)},\qquad \mathbf{q}=-k\,\nabla T $$ #flux
^ Gradient and heat flux at Gauss points, extrapolated to nodes like stresses.

## Output and checks
- Temperature field, flux components $q_x,q_y$, magnitude $|\mathbf{q}|$, gradient components.
- **Energy balance:** total heat in (flux + source + convection at $T_\infty$) = heat out through convective boundaries.
- The stationary solver **requires at least one Prescribed Temperature** boundary; without it the run stops with *“model has no Dirichlet boundary”* ([[errors]]).

:::warn Check your model
Radiation entries are not assembled. Beam meshes are not supported for heat transfer — use truss (1-D) or triangle / quadrilateral (2-D) meshes.
:::
''')

# ───────────────────────────── transient solid ─────────────────────────────
P("solid-transient", "Solid mechanics — transient", PH + "/Solid mechanics", kw="dynamics newmark mass matrix damping rayleigh time integration beta gamma acceleration velocity vibration impact harmonic initial conditions time step stability",
  summary="Structural dynamics: M a + C v + K u = F(t) integrated with Newmark-β.",
  body=r'''
:::facts
GUI | Physics ▸ Study (Solid Mechanics / Transient) ▸ Time settings
Console | [[cmd:create_study]]("Solid Mechanics", "Transient") · [[cmd:set_time_settings]] · [[cmd:set_initial_disp_vel]]
Scheme | Newmark-β (default β = ¼, γ = ½: average acceleration)
Needs | density ρ in the material; time settings; (optional) initial $\mathbf{u}_0,\mathbf{v}_0$
:::

:::plain
Same springs as the stationary case, but now each node also has mass and moves in time. Newton's second law for all nodes: mass × acceleration + damping × velocity + stiffness × displacement = applied force.
:::

## Inputs
| Input | Symbol | Unit | Default |
|---|---|---|---|
| Start, end time | $t_0,\ t_{end}$ | s | 0, 1 |
| Time step | $\Delta t$ | s | 0.01 |
| Save every | – | s | 0.1 |
| Newmark parameters | $\beta,\ \gamma$ | – | 0.25, 0.5 |
| Rayleigh damping | $\alpha_R,\ \beta_R$ | 1/s, s | 0, 0 |

## Formulation
$$ \mathbf{M}\,\ddot{\mathbf{u}}+\mathbf{C}\,\dot{\mathbf{u}}+\mathbf{K}\,\mathbf{u}=\mathbf{F}(t) $$ #eom

$$ \mathbf{M}^{(e)}=\int_{\Omega^{(e)}}\rho\,t\,\mathbf{N}^{\mathsf{T}}\mathbf{N}\,\mathrm{d}A,\qquad \mathbf{C}=\alpha_R\,\mathbf{M}+\beta_R\,\mathbf{K} $$ #mass
^ Consistent mass matrix (per displacement component) and Rayleigh damping.

### Newmark update
$$ a_0=\frac{1}{\beta\Delta t^{2}},\quad a_1=\frac{\gamma}{\beta\Delta t},\quad a_2=\frac{1}{\beta\Delta t},\quad a_3=\frac{1}{2\beta}-1,\quad a_4=\frac{\gamma}{\beta}-1,\quad a_5=\frac{\Delta t}{2}\Big(\frac{\gamma}{\beta}-2\Big) $$ #coef

$$ \mathbf{K}_{eff}\,\mathbf{u}_{n+1}=\mathbf{F}_{n+1}+\mathbf{M}(a_0\mathbf{u}_n+a_2\dot{\mathbf{u}}_n+a_3\ddot{\mathbf{u}}_n)+\mathbf{C}(a_1\mathbf{u}_n+a_4\dot{\mathbf{u}}_n+a_5\ddot{\mathbf{u}}_n) $$ #newmark
^ With $\mathbf{K}_{eff}=\mathbf{K}+a_0\mathbf{M}+a_1\mathbf{C}$. One linear solve per step; $\mathbf{K}_{eff}$ is factorised once and reused ([[linear-solver]]).

$$ \ddot{\mathbf{u}}_{n+1}=a_0(\mathbf{u}_{n+1}-\mathbf{u}_n)-a_2\dot{\mathbf{u}}_n-a_3\ddot{\mathbf{u}}_n,\qquad \dot{\mathbf{u}}_{n+1}=\dot{\mathbf{u}}_n+\Delta t\big[(1-\gamma)\ddot{\mathbf{u}}_n+\gamma\ddot{\mathbf{u}}_{n+1}\big] $$ #update

### Start of the simulation
Initial acceleration from equilibrium at $t_0$: $\ \mathbf{M}\ddot{\mathbf{u}}_0=\mathbf{F}_0-\mathbf{C}\dot{\mathbf{u}}_0-\mathbf{K}\mathbf{u}_0$.

## Choosing the time step
| Rule | Why |
|---|---|
| $\Delta t \lesssim T_{min}/20$ | resolve the fastest mode you care about ($T_{min}$ = its period) |
| $\Delta t \lesssim T_{load}/20$ | resolve the load's time variation |
| β = ¼, γ = ½ | unconditionally stable, no numerical damping |
| γ > ½ | adds numerical damping (needs β ≥ ¼(γ+½)² for stability) |

:::warn
With very small β (explicit-like settings) the scheme becomes **conditionally stable**; COFFEE warns when it detects growth and suggests reducing Δt or adding Rayleigh damping.
:::

## Output
Displacement (and velocity/acceleration internally) at every *save* time; stress/strain recovered as in [[solid-stationary]]. View with [[post-animation]] or [[post-line]] against time.

''')

# ───────────────────────────── transient heat ─────────────────────────────
P("heat-transient", "Heat transfer — transient", PH + "/Heat transfer", kw="unsteady cooling heating diffusion capacitance theta method crank nicolson backward euler forward euler density specific heat cp rho time step initial temperature",
  summary="C dT/dt + K T = f(t) with the generalised-θ method.",
  body=r'''
:::facts
GUI | Physics ▸ Study (Heat Transfer / Transient) ▸ Time settings + Initial temperature
Console | [[cmd:create_study]]("Heat Transfer", "Transient") · [[cmd:set_time_settings]] · [[cmd:set_global_initial_temperature]]
Scheme | generalised-θ (default θ = ½, Crank–Nicolson), first 2 steps Backward Euler
Needs | $k,\ \rho,\ c_p$; initial temperature; time settings
:::

## Inputs
| Input | Symbol | Unit | Default |
|---|---|---|---|
| Time settings | $t_0,\ t_{end},\ \Delta t$, save-every | s | 0, 1, 0.01, 0.1 |
| θ | $\theta$ | – | 0.5 |
| Initial temperature | $T_0$ | K | — **required** |

## Formulation
$$ \rho c_p\,\frac{\partial T}{\partial t}=\nabla\cdot(k\nabla T)+\dot Q $$ #pde

$$ \mathbf{C}\,\dot{\mathbf{T}}+(\mathbf{K}+\mathbf{K}_c)\,\mathbf{T}=\mathbf{f}(t),\qquad \mathbf{C}^{(e)}=\int_{\Omega^{(e)}}\rho c_p\,t\,\mathbf{N}^{\mathsf{T}}\mathbf{N}\,\mathrm{d}A $$ #semi
^ Semi-discrete system: $\mathbf{K}$, $\mathbf{K}_c$, loads as in [[heat-stationary]]; $\mathbf{C}$ is the consistent capacitance matrix.

### θ-method

$$ \left(\frac{\mathbf{C}}{\Delta t}+\theta\,\mathbf{K}\right)\mathbf{T}_{n+1}=\left(\frac{\mathbf{C}}{\Delta t}-(1-\theta)\,\mathbf{K}\right)\mathbf{T}_n+\theta\,\mathbf{f}_{n+1}+(1-\theta)\,\mathbf{f}_n $$ #theta
^ $\mathbf{K}$ here includes $\mathbf{K}_c$.

| θ | Scheme | Accuracy | Stability |
|---|---|---|---|
| 0 | Forward Euler | 1st order | conditional (tiny Δt) |
| ½ | Crank–Nicolson | 2nd order | unconditional, may ring |
| 1 | Backward Euler | 1st order | unconditional, monotone |

:::impl Start-up smoothing
When θ < 1, the **first two steps use θ = 1** to damp the spurious oscillation Crank–Nicolson produces after a sudden temperature jump; later steps use your θ.
:::

## Boundary and load handling in transient runs
- Prescribed temperatures, flux, convection and sources accept `amp(t)` and time windows ([[studies]]).
- Flux, convection and source totals are **split equally over the nodes** of their named selection; the default thickness for these boundary terms is 1.0 (a different value than in [[heat-stationary]], where edge segments are weighted by length).
- The convection conductance is not multiplied by `amp(t)`.

:::warn Differences from the stationary solver
Because of the node-wise split, a transient run converging to steady state may differ slightly from the stationary result on non-uniform meshes. Compare both when accuracy matters.
:::

## Choosing the time step
Characteristic diffusion time of one element: $\ \tau_e \approx \dfrac{\rho c_p\,h^{2}}{k}$.
Use $\Delta t \lesssim \tau_e/5$ to resolve the front; larger steps are stable but smear it.

## Output
Temperature at each save time; flux and gradient recovered per step. See [[post-animation]], [[post-line]], [[post-table]].
''')

P("coupling", "Thermo-mechanical coupling", PH + "/Coupling", kw="thermal stress thermoelastic expansion alpha parent study one-way two-way temperature from heat transfer bimetal thermal strain heating",
  summary="Use a heat-transfer study as the temperature source for a structural study (and the reverse heating term).",
  body=r'''
:::facts
GUI | Physics ▸ Study ▸ Coupling
Console | [[cmd:set_coupling]](study_id, parent_study_id, T0) · [[cmd:clear_coupling]] · [[cmd:valid_coupling_parents]]
Needs | $\alpha$ in the material; a *parent* heat study on the **same mesh**; reference temperature $T_0$
:::

## Concept
| Direction | What passes | Effect |
|---|---|---|
| Heat → structure | temperature field $T(\mathbf{x},t)$ | thermal strain, thermal load |
| Structure → heat | volumetric strain rate | thermoelastic heating (transient) |

## Formulation
Total strain splits into mechanical and thermal parts:

$$ \mathbf{\varepsilon}=\mathbf{\varepsilon}_{mech}+\mathbf{\varepsilon}_{th},\qquad \mathbf{\varepsilon}_{th}=\alpha^{*}\,(T-T_0)\,[1,\ 1,\ 0]^{\mathsf{T}} $$ #eigen
^ $T_0$ = stress-free reference temperature (the value you enter when setting the coupling).

The effective coefficient $\alpha^{*}$ depends on the planar state of the element:

$$ \alpha^{*}=\alpha\ \ (\mathrm{plane\ stress}),\qquad \alpha^{*}=(1+\nu)\,\alpha\ \ (\mathrm{plane\ strain}) $$ #alphastar
^ In plane strain the free thermal expansion $\alpha\,\Delta T$ in the $z$ direction is prevented. The resulting $\sigma_z$ acts back on the in-plane strains through Poisson's ratio, which is what the factor $(1+\nu)$ accounts for.

$$ \mathbf{f}_{th}^{(e)}=\int_{\Omega^{(e)}} t\,\mathbf{B}^{\mathsf{T}}\mathbf{D}\,\mathbf{\varepsilon}_{th}\,\mathrm{d}A,\qquad \mathbf{K}\mathbf{U}=\mathbf{F}+\mathbf{f}_{th} $$ #fth
^ Thermal strain acts like an equivalent load. $T$ is sampled at the Gauss points from the parent solution.

$$ \mathbf{\sigma}=\mathbf{D}\,(\mathbf{\varepsilon}-\mathbf{\varepsilon}_{th}) $$ #sig
^ Stress is produced only by the *constrained* part of the thermal strain: a free body expands without stress.

$$ \sigma_z=0\ \ (\mathrm{plane\ stress}),\qquad \sigma_z=\nu\,(\sigma_x+\sigma_y)-E\,\alpha\,(T-T_0)\ \ (\mathrm{plane\ strain}) $$ #sigz
^ $\sigma_z$ enters the von Mises, Tresca and principal stresses.

:::impl Coefficients used in the code
- Effective expansion coefficient: $\alpha^{*}=\alpha$ for plane stress and $\alpha^{*}=(1+\nu)\,\alpha$ for plane strain. It is used in the thermal load, in the stress recovery and in the transient solver.
- Thermoelastic heating coefficient: $\beta_c=\dfrac{E\,\alpha}{1-\nu}$ for plane stress and $\beta_c=\dfrac{E\,\alpha}{1-2\nu}$ for plane strain; it multiplies $T_0$ and $\mathrm{d}(\varepsilon_x+\varepsilon_y)/\mathrm{d}t$.
:::

## Typical workflow
1. Study 1: Heat Transfer (stationary or transient) — set BCs and solve.
2. Study 2: Solid Mechanics with **Coupling → parent = Study 1**, enter $T_0$.
3. Add only the *mechanical* BCs to study 2 (supports; temperature comes from study 1).
4. Solve; plot σ or displacement in study 2.

## Rules
- A *solid* study takes a **heat-transfer** study as parent (any time type).
- A *heat* study takes a **solid** study of the **same time type** as parent (this carries the thermoelastic heating term).
- [[cmd:valid_coupling_parents]] lists the eligible parent ids for a study.
- Both studies must use the same mesh.

:::note Verification
The bimetallic-strip benchmark in [[verification]] exercises this path.
:::
''')

P("linear-solver", "Linear solver", PH + "/Solvers", kw="sparse lu superlu factorization conditioning condition number singular least squares lstsq direct solver performance memory scipy",
  summary="How K U = F is actually solved, and what happens when it is ill-conditioned.",
  body=r'''
:::facts
Library | scipy.sparse (SuperLU)
Applies to | all four study types
:::

## Procedure (stationary studies)
1. Partition free / constrained DOFs ([[solid-stationary#solving-with-constraints|solving with constraints]]).
2. Compute the condition number of $\mathbf{K}_{ff}$.
3. Choose the method:

| Condition | Method |
|---|---|
| $\kappa(\mathbf{K}_{ff}) < 1/\varepsilon_{mach}$ ($\approx 4.5\times10^{15}$) | **Sparse LU** (SuperLU, COLAMD ordering, partial pivoting) |
| otherwise (singular / nearly) | **Least squares** (Moore–Penrose pseudo-inverse) |

4. Reactions $\mathbf{R}=\mathbf{K}_{cf}\mathbf{U}_f+\mathbf{K}_{cc}\bar{\mathbf{U}}_c-\mathbf{F}_c$.

## Transient studies
The effective matrix ($\mathbf{K}_{eff}$ for Newmark, $\tfrac{\mathbf C}{\Delta t}+\theta\mathbf K$ for θ-method) is **factorised once**, then every time step is a cheap back-substitution.

## Performance notes
| Topic | Behaviour |
|---|---|
| Memory | sparse storage; LU fill-in grows with 2-D mesh size |
| Condition check | computed on a **dense** copy of $\mathbf{K}_{ff}$ — it dominates run time for very large meshes (tens of thousands of DOFs) |
| Least-squares fallback | also dense: slow and memory hungry; a sign the model is unsupported |

:::tip
A fallback message in the log almost always means a modelling issue (missing support, disconnected mesh), not a solver problem. See [[errors]].
:::
''')

P("solve", "Solve panel, time settings and parametric sweep", PH + "/Solvers", kw="run F5 solve time settings sweep range parameter output directory study order multiple",
  summary="Running studies; sweeping a parameter; where results go.",
  body=r'''
:::facts
GUI | Solve (tree) ▸ ⚡ Solve, or {{F5}}
Console | [[cmd:solve]](sweep_param, sweep_values, output_dir) · [[cmd:set_time_settings]]
:::

## What Solve does
- Solves **every configured study**, in study order (parents before children).
- Validates each study first; messages such as *missing time settings* or *not yet implemented* appear in the log ([[errors]]).
- Runs in a background thread; the tree is disabled while busy.

## Time settings (transient studies)
| Field | Unit | Meaning |
|---|---|---|
| Start, End | s | simulation interval |
| Step Δt | s | integration step |
| Save every | s | result sampling (multiple of Δt is best) |
| Newmark β, γ / Rayleigh α, β | – | solid only ([[solid-transient]]) |
| θ | – | heat only ([[heat-transient]]) |

## Parametric sweep
Re-solve for several values of one [[parameters|parameter]]; geometry and mesh are rebuilt at every value if they depend on it.

| Input | Example |
|---|---|
| Parameter | `h_mesh` |
| Range | `range(0.1, 0.02, 0.02)`-style start, step, stop — or an explicit list from the console |
| Output directory | optional folder for per-step results |

:::code
solve(sweep_param="h_mesh", sweep_values=[0.1, 0.05, 0.025])
:::

Results of a sweep are selected in [[post-overview]] by *sweep index*.
''')
