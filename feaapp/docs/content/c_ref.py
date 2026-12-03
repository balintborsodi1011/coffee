from ..model import P, PAGES

R = "Reference"

P("notation", "Notation and symbols", R, kw="symbols nomenclature variables greek letters units list sigma epsilon nu rho alpha lambda xi eta",
  summary="Every symbol used in this documentation, with SI unit.",
  body=r'''
## Geometry and discretisation
| Symbol | Meaning | Unit |
|---|---|---|
| $\Omega,\ \Gamma$ | domain, boundary | – |
| $\mathbf{x}=(x,y)$ | physical coordinates | m |
| $\xi,\ \eta$ | natural (element) coordinates | – |
| $N_i$ | shape function of node $i$ | – |
| $\mathbf{J},\ \det\mathbf{J}$ | Jacobian, its determinant | – |
| $h,\ h_g,\ h_\ell$ | element size, global, local | m |
| $t$ | thickness | m |
| $A,\ I_z,\ L$ | section area, second moment, element length | m², m⁴, m |
| $w_g$ | Gauss weight | – |

## Mechanics
| Symbol | Meaning | Unit |
|---|---|---|
| $\mathbf{u},\ \mathbf{U}$ | displacement (field, global vector) | m |
| $\theta$ | rotation (beams) | rad |
| $\boldsymbol{\varepsilon},\ \gamma_{xy}$ | strain, engineering shear strain | – |
| $\boldsymbol{\sigma},\ \tau_{xy}$ | stress, shear stress | Pa |
| $\sigma_1,\sigma_2,\sigma_3$ | principal stresses | Pa |
| $\sigma_{vm}$ | von Mises stress | Pa |
| $E,\ \nu,\ G$ | Young's modulus, Poisson's ratio, shear modulus | Pa, –, Pa |
| $\rho$ | density | kg/m³ |
| $\mathbf{D}$ | constitutive matrix | Pa |
| $\mathbf{B}$ | strain–displacement matrix | 1/m |
| $\mathbf{K},\ \mathbf{M},\ \mathbf{C}$ | stiffness, mass, damping | N/m, kg, N·s/m |
| $\mathbf{F},\ \mathbf{R}$ | load, reaction vector | N |
| $\alpha_R,\ \beta_R$ | Rayleigh coefficients | 1/s, s |
| $\beta,\ \gamma$ | Newmark parameters | – |

## Heat transfer
| Symbol | Meaning | Unit |
|---|---|---|
| $T,\ T_0,\ T_\infty$ | temperature, initial / reference, ambient | K |
| $k$ | thermal conductivity | W/(m·K) |
| $c_p$ | specific heat | J/(kg·K) |
| $\alpha$ | thermal expansion coefficient | 1/K |
| $\mathbf{q},\ \bar q$ | heat flux (vector, prescribed) | W/m² |
| $\dot Q$ | volumetric heat source | W/m³ |
| $h$ | film (convection) coefficient | W/(m²·K) |
| $\mathbf{K}$ (thermal), $\mathbf{C}$ (capacitance) | conduction, heat-capacity matrix | W/K, J/K |
| $\theta$ | time-integration parameter | – |
| $\Delta t$ | time step | s |

:::note
$\theta$ means *rotation* in beam pages and *integration parameter* in heat-transient pages; the context is always stated.
:::
''')

P("shortcuts", "Keyboard shortcuts", R, kw="keys hotkeys keyboard F1 F2 F5 ctrl shortcut",
  summary="All keyboard shortcuts.",
  body=r'''
## Application
| Key | Action |
|---|---|
| {{F1}} | Command Reference |
| {{F2}} | Documentation |
| {{F5}} | Solve |
| {{Ctrl+N}} / {{Ctrl+O}} | New / Open |
| {{Ctrl+S}} / {{Ctrl+Shift+S}} | Save / Save As |
| {{Ctrl+,}} | Preferences |
| {{Ctrl+Q}} | Exit |

## Documentation window
| Key | Action |
|---|---|
| {{Ctrl+K}} | focus search |
| {{Enter}} (in search) | open best match |
| {{Esc}} | clear search / find |
| {{Ctrl+F}} | find in page |
| {{Alt+←}} / {{Alt+→}} | back / forward |
| {{F2}} | close |

## Canvas
Click selects a node, element or entity; hold {{Ctrl}} to add to the selection.
''')

P("files", "Files and formats", R, kw="save open fea.zip npz brep step iges csv gif mp4 json archive format export import",
  summary="What COFFEE reads and writes.",
  body=r'''
| Format | Use |
|---|---|
| `.fea.zip` | the model: parameters, geometry history, selections, materials, studies, element settings, mesh, results, postprocessing views |
| `.brep` `.step` `.iges` | geometry import ([[geo-rebuild]]); `.brep` export |
| `.csv` `.tsv` `.txt` | table export ([[post-table]]) |
| `.gif` `.mp4` | animation export ([[post-animation]]); MP4 needs `ffmpeg` |

## Inside `.fea.zip`
| Entry | Content |
|---|---|
| `manifest.json` | version, creation time |
| `params.json`, `ledger.json` | [[parameters]], geometry history |
| `named_sel.json`, `materials.json` | [[named-selections]], [[mat-model]] and assignments |
| `studies.json`, `elem_settings.json` | [[studies]], [[elem-settings]] |
| `mesh_cfg.json`, `mesh_state.npz` | mesh settings; the **exact mesh** the results belong to |
| `results/study_N.npz` | result arrays per study |
| `postproc.json` | postprocessing views |

:::tip
A `.fea.zip` is an ordinary zip archive, so the JSON files can be inspected with any tool.
:::
''')

P("preferences", "Preferences", R, kw="settings options theme font default colormap mesh size order integration units startup fit",
  summary="Options ▸ Preferences ({{Ctrl+,}}): defaults applied to new models.",
  body=r'''
Stored in `~/.fea_settings.json`.

| Group | Setting | Default |
|---|---|---|
| Appearance | theme, font size, font family, canvas background, accent colour | Dark, 12, Segoe UI |
| Startup | length / force / pressure units | m, N, Pa |
| Startup | planar state, integration, mesh size, element order | Plane Stress, Enhanced, 0.1, 2 |
| Solver | method, sparse backend | Auto (sparse LU), scipy |
| Display | node / element ids, colormap, deformation scale | off, jet, 1 |
| Display | auto-fit view on mesh / result | on, on |
''')

P("errors", "Messages and troubleshooting", R, kw="error warning message fails not working singular mechanism missing no mesh no material initial temperature dirichlet time settings constrained dt unstable overshoot ringing fallback least squares",
  summary="Solver messages, what they mean and how to fix them.",
  body=r'''
## Before solving
| Message (abridged) | Cause | Fix |
|---|---|---|
| No mesh — generate a mesh first. | nothing meshed | [[meshing]] |
| N element(s) have no material assignment | a surface/edge has no material | [[mat-assign]] — cover every selection that contains elements |
| Material … is missing: E, ν … / missing thermal conductivity (k) | property not set | [[mat-model]] |
| Material … has no density (ρ) | transient run | add ρ |
| … no element-settings assignment / thickness missing / area (A) missing / integration scheme missing | [[elem-settings]] incomplete for that selection | set and Apply |
| Beam element meshes are not supported for heat transfer | beam mesh in a heat study | use truss or 2-D elements |
| The solver for … is not yet implemented | eigenfrequency / buckling study | see [[limitations]] |

## Boundary conditions
| Message | Cause | Fix |
|---|---|---|
| No displacement BCs applied — model is a mechanism | zero supports | add a Displacement BC ([[studies]]) |
| No Prescribed Temperature BC applied — model has no Dirichlet boundary | stationary heat needs one | add Prescribed Temperature |
| No global initial temperature defined | transient heat | add *Global Initial Temperature* |
| All DOFs constrained / prescribed … nothing to solve | every DOF fixed | remove or relax a BC |

## Time settings
| Message | Fix |
|---|---|
| No time settings found for this study | Physics ▸ Study ▸ Time Settings ▸ Apply |
| Invalid time settings: t∈[…], dt=… | need $t_{end}>t_0$ and $\Delta t>0$ |

## Results look wrong
| Symptom | Likely cause | Check |
|---|---|---|
| Huge, arbitrary displacements | under-constrained model → least-squares fallback ([[linear-solver]]) | add supports; look for disconnected parts |
| Stress spikes at a point load or re-entrant corner | singularity, not a bug | refine; stress there is mesh-dependent |
| Stress jumps between elements | normal for unaveraged FE stress | refine; enable nodal averaging ([[post-quantities]]) |
| Dynamics blow up (growing oscillation) | Δt too large or β/γ unstable | smaller Δt, Rayleigh damping ([[solid-transient]]) |
| Temperature overshoot / undershoot early on | Crank–Nicolson ringing | smaller Δt or θ = 1 ([[heat-transient]]) |
| Load has no effect | amplitude expression failed (fallback 1.0), time window misses the simulation, or the item is *not assembled* (radiation, distributed moment) | [[studies]] |
| Thermal stress is zero | coupling not set, α = 0, or $T=T_0$ everywhere | [[coupling]] |
| Temperature in °C looks wrong | °C input has no offset | [[units]] |
''')

P("limitations", "Limitations", R, kw="not supported not implemented unsupported restrictions nonlinear contact plasticity 3d eigenfrequency buckling radiation moment anisotropic",
  summary="What COFFEE does not do (yet).",
  body=r'''
| Area | Limitation |
|---|---|
| Geometry | 2-D only (plane stress / strain, 1-D rods and beams in the plane) |
| Material | linear isotropic, temperature-independent properties; no plasticity, creep, anisotropy |
| Kinematics | small strain and displacement; no geometric nonlinearity, no contact |
| Loads | no body force / gravity input; no pressure-follower loads |
| Studies | eigenfrequency and linear buckling selectable but **not implemented** |
| Assembly | radiation BC and distributed moment are **stored but not assembled** |
| Beams / trusses | displacements only; no stress or strain output; no heat transfer on beam meshes |
| Heat | constant properties; no phase change; transient flux/convection/source split equally over nodes ([[heat-transient]]) |
| Coupling | one-way temperature → stress, plus thermoelastic heating term; no contact conductance |
| Units | temperature input has no offset conversion ([[units]]) |
| Solver | direct solver only; condition check is dense ([[linear-solver]]) |
| Console | Element Settings cannot be set from the console |
''')

P("verification", "Verification and validation", R, kw="benchmark validation cantilever frequency analytical comparison bimetal convergence accuracy test patch",
  summary="Benchmarks used to check the formulations, and how to run your own.",
  body=r'''
## Benchmarks
The formulations were checked against closed-form and published results, including a cantilever's natural frequencies and a bimetallic strip under uniform heating (thermo-mechanical coupling). Details are in the accompanying thesis.

| Benchmark | Exercises |
|---|---|
| Cantilever free vibration vs. analytical frequencies | [[solid-transient]], [[solid-elements]] |
| Bimetallic strip heated uniformly | [[coupling]], [[heat-transient]] |

## Do your own check
1. **Equilibrium:** reactions = applied loads.
2. **Convergence:** halve $h$; the quantity of interest should change less each time.
3. **Hand calculation:** compare with a closed-form (beam, bar, 1-D conduction).
4. **Energy balance (heat):** heat in = heat out at steady state.

:::note
Quadratic elements (T6, Q8) usually converge in far fewer elements than linear ones for smooth problems.
:::
''')

P("glossary", "Glossary", R, kw="definition terms meaning what is node element dof stiffness shape function gauss point dirichlet neumann robin reaction singular conditioning isoparametric locking hourglass mesh convergence",
  summary="FEA vocabulary in one line each.",
  body=r'''
| Term | Meaning |
|---|---|
| **Node** | point where unknowns (displacement, temperature) are stored |
| **Element** | small piece of the body with simple interpolation inside |
| **DOF** | degree of freedom: one unknown at a node (e.g. $u_x$) |
| **Mesh** | all nodes and elements |
| **Shape function** | polynomial that interpolates nodal values inside an element |
| **Isoparametric** | geometry and unknown use the same shape functions |
| **Stiffness matrix** $\mathbf{K}$ | relates nodal displacements to nodal forces |
| **Mass / capacitance matrix** | inertia / heat storage counterpart of $\mathbf{K}$ |
| **Assembly** | summing element matrices into the global matrix |
| **Gauss point** | location where integrals and stresses are evaluated |
| **Dirichlet BC** | prescribed value (support, fixed temperature) |
| **Neumann BC** | prescribed flux / traction (load, heat flux) |
| **Robin BC** | flux depends on the unknown (convection) |
| **Reaction** | force a support exerts to hold its constraint |
| **Mechanism** | under-supported model that can move without deforming; $\mathbf{K}$ singular |
| **Condition number** | sensitivity of the solution to errors; huge = nearly singular |
| **Plane stress** | thin body, $\sigma_z=0$ |
| **Plane strain** | thick body, $\varepsilon_z=0$ |
| **von Mises stress** | single-number equivalent stress for yielding |
| **Shear locking** | spurious stiffness of thick-beam / low-order elements in bending |
| **Hourglass mode** | zero-energy deformation pattern from too few Gauss points |
| **Newmark** | time integration for dynamics |
| **θ-method** | time integration for diffusion |
| **Convergence** | result stops changing as the mesh is refined |
| **Singularity** | point where the exact stress is infinite (sharp re-entrant corner, point load) |
''')

P("references", "References", R, kw="bibliography books textbooks reading cook bathe hughes zienkiewicz",
  summary="Where the formulations come from.",
  body=r'''
- R. D. Cook, D. S. Malkus, M. E. Plesha, R. J. Witt — *Concepts and Applications of Finite Element Analysis*, 4th ed., Wiley.
- K.-J. Bathe — *Finite Element Procedures*, Prentice Hall.
- T. J. R. Hughes — *The Finite Element Method*, Dover.
- O. C. Zienkiewicz, R. L. Taylor — *The Finite Element Method*, Vols. 1–3, Butterworth-Heinemann.
- N. M. Newmark (1959) — A method of computation for structural dynamics, *J. Eng. Mech. Div. ASCE* 85.
- C. Geuzaine, J.-F. Remacle (2009) — Gmsh: a 3-D finite element mesh generator, *Int. J. Numer. Meth. Eng.* 79.
- X. S. Li — SuperLU, *ACM Trans. Math. Software* 31 (2005).
''')

P("index", "Index (A–Z)", R, kw="alphabetical keyword lookup index",
  summary="Every page and heading in alphabetical order.",
  body="")
