from ..model import P

# ───────────────────────────── parameters / units ─────────────────────────────
P("parameters", "Parameters and expressions", "Modeling", kw="variable name expression unit sweep param symbolic formula",
  summary="Named values you can use in any numeric field; the basis of parametric sweeps.",
  body=r'''
:::facts
GUI | Parameters (tree)
Console | [[cmd:set_parameter]]  [[cmd:delete_parameter]]
Used by | geometry, mesh sizes, materials, loads, time settings, sweeps
:::

## Inputs
| Field | Meaning |
|---|---|
| Name | identifier (letters, digits, `_`), e.g. `L`, `h_mesh` |
| Expression | number or formula using other parameters |
| Unit | physical category of the value (length, force, …) — see [[units]] |

## Expression syntax
| You write | Meaning |
|---|---|
| `2*L + 0.01` | arithmetic: `+ - * / **` and parentheses |
| `sqrt(x)`, `sin(x)`, `exp(x)` … | standard math functions |
| `pi` | π |
| `L/10` | refer to other parameters by name |

## Rules
- A parameter has **one unit category**; fields accept it only where that category fits (a length parameter in a length field).
- Changing a parameter **rebuilds** geometry that depends on it ([[geo-rebuild]]) and re-meshes if the mesh size uses it.
- A **sweep** re-solves the model for a list of values of one parameter ([[solve]]).

:::tip
Tie the mesh size to a parameter (`h_mesh`) and sweep it to run a mesh-convergence study in one go.
:::
''')

P("units", "Units", "Modeling", kw="SI conversion kPa MPa GPa mm cm inch psi degC kelvin length force temperature",
  summary="All quantities are converted to SI before solving.",
  body=r'''
:::facts
Rule | every input field has a unit selector; values are converted to **SI** internally
Solver units | m, N, Pa, kg, s, K, W
:::

## Categories
| Category | Examples |
|---|---|
| Length | m, cm, mm, in, ft |
| Force | N, kN, lbf |
| Pressure / stress | Pa, kPa, MPa, GPa, psi |
| Distributed load | N/m, kN/m |
| Heat flux / source | W/m², W/m³ |
| Film coefficient | W/(m²·K) |
| Time | s, ms, min, h |

:::warn Temperature units
For *inputs*, a temperature unit is a **scale only**: `°C` and `K` are both multiplied by 1. Type absolute temperatures in **K** (or consistently in one unit) — a value typed as 20 °C is stored as 20, not 293.15. Postprocessing plots do apply the °C offset on display.
:::
''')

# ───────────────────────────── geometry ─────────────────────────────
G = "Modeling/Geometry"
P("geo-point", "Point", G, kw="vertex node coordinate", summary="Create a point at (x, y).",
  body=r'''
:::facts
Console | [[cmd:add_point]]
Dimension | 0 (points are entities of dimension 0)
:::
| Input | Unit | Note |
|---|---|---|
| x, y | length | accept parameters |

Points are the end-points of lines and the anchors for [[geo-line]]. Their ids are shown in the Inspector.
''')

P("geo-line", "Line", G, kw="segment edge curve truss beam", summary="Straight segment between two points.",
  body=r'''
:::facts
Console | [[cmd:add_line]](p1, p2)
Dimension | 1
Meshes to | truss / beam elements ([[meshing]]) or boundary edges of surfaces
:::
Needs two existing [[geo-point]] ids. Lines are the geometry for **1-D models**: a truss or frame is a set of lines meshed with [[solid-elements]].
''')

P("geo-circle", "Circle", G, kw="curve hole round", summary="Full circle by centre and radius.",
  body=r'''
:::facts
Console | [[cmd:add_circle]](cx, cy, r)
Dimension | 1 (closed curve)
:::
A circle is only a **curve**. To get an area, use [[geo-disk]] or build a surface with [[geo-surface]]. For a hole, subtract a disk from a rectangle ([[geo-boolean]]).
''')

P("geo-ellipse", "Ellipse / arc", G, kw="arc elliptical curve angle", summary="Ellipse or elliptical arc.",
  body=r'''
:::facts
Console | [[cmd:add_ellipse]](cx, cy, a, b, rot_deg, a1_deg, a2_deg)
Dimension | 1
:::
| Input | Meaning | Default |
|---|---|---|
| a, b | semi-axes (a along the rotated x-axis) | — |
| rot | rotation of the axes | 0° |
| a1, a2 | start / end angle of the arc | 0°, 360° |

Set a = b for a circular arc.
''')

P("geo-surface", "Surface from curves", G, kw="face area closed loop boundary", summary="Planar surface bounded by closed curves.",
  body=r'''
:::facts
Console | [[cmd:add_surface]](curve_ids)
Dimension | 2
:::
The curves must form a **closed loop** (or loops, for holes). The surface is what you assign a material to and what the 2-D mesher fills with triangles or quadrilaterals.
''')

P("geo-disk", "Disk", G, kw="circle area ellipse filled", summary="Filled circle or ellipse (surface).",
  body=r'''
:::facts
Console | [[cmd:add_disk]](cx, cy, rx, ry)
Dimension | 2
:::
`ry` omitted → circular disk of radius `rx`. Typical use: the tool in a Boolean *difference* to make a hole.
''')

P("geo-rectangle", "Rectangle", G, kw="box plate block rounded corner fillet", summary="Axis-aligned rectangle, optionally with rounded corners.",
  body=r'''
:::facts
Console | [[cmd:add_rectangle]](x, y, w, h, r)
Dimension | 2 (surface) with 4 boundary curves
:::
| Input | Unit | Meaning |
|---|---|---|
| x, y | length | lower-left corner |
| w, h | length | width, height |
| r | length | corner radius (0 = sharp) |

For a sharp rectangle the boundary curves are numbered bottom, right, top, left (1…4 on an empty model) — check the Inspector before building selections.
''')

P("geo-boolean", "Boolean operations", G, kw="union intersection difference fragment cut hole subtract combine merge",
  summary="Combine surfaces: union, intersection, difference, fragment.",
  body=r'''
:::facts
Console | [[cmd:boolean]](op, obj_ids, tool_ids, rm_obj, rm_tool)
Operates on | surfaces (2-D)
:::

## Operations
| Operation | Result | Typical use |
|---|---|---|
| **Union** | one region covering both | joining parts |
| **Intersection** | only the overlap | trimming |
| **Difference** | object minus tool | holes, notches |
| **Fragment** | all pieces, shared edges merged | multi-material parts, conforming meshes |

## Options
- **Remove object / Remove tool:** delete the inputs after the operation (default: yes).

:::tip Multi-material parts
Use **Fragment** so neighbouring regions share edges and nodes — the mesh is then conforming and heat/force can flow across the interface.
:::
''')

P("geo-transform", "Translate, rotate, dilate", G, kw="move copy scale rotate mirror transform", summary="Move, rotate or scale entities, with optional copy.",
  body=r'''
:::facts
Console | [[cmd:translate]]  [[cmd:rotate]]  [[cmd:dilate]]
:::
| Operation | Inputs |
|---|---|
| Translate | dx, dy |
| Rotate | centre (cx, cy), angle (degrees, counter-clockwise) |
| Dilate (scale) | centre (cx, cy), factors sx, sy |

Each takes the entity **dimension** and ids; `copy=True` keeps the original.
''')

P("geo-rebuild", "Rebuild, import, export", G, kw="ledger replay brep step iges import export clear parameter update",
  summary="Replay the geometry history after parameter changes; exchange CAD files.",
  body=r'''
:::facts
Console | `rebuild_geometry()`  `import_geometry(path)`  `export_geometry(path)`  `clear_all_geometry()`
:::
- Every geometry action is recorded in a **ledger**. *Rebuild Now* replays it with the current [[parameters]], so geometry follows parameter values.
- **Import:** `.brep`, `.step`, `.iges`. **Export:** `.brep`.
- Rebuilding or clearing geometry **clears the mesh** (and everything that depends on it).
''')

P("named-selections", "Named selections", "Modeling", kw="group set ns edge surface point boundary region id",
  summary="Names for groups of points, edges or surfaces — the handles for materials, BCs and loads.",
  body=r'''
:::facts
GUI | Named Selections (tree)
Console | [[cmd:create_named_selection]](name, dim, ids)  [[cmd:delete_named_selection]]
:::

## Inputs
| Input | Meaning |
|---|---|
| Name | label shown in menus |
| Dimension | 0 point, 1 edge, 2 surface |
| Ids | geometry entities (pick on canvas or type) |

## Where selections are used
| Dimension | Used for |
|---|---|
| 2 (surface) | [[mat-assign]] |
| 1 (edge) | displacement BCs, distributed loads, temperature / flux / convection ([[studies]]) |
| 0 (point) | point forces, prescribed displacements, prescribed temperatures |

:::note
Selections refer to **geometry**, not mesh entities, so they survive re-meshing.
:::
''')

# ───────────────────────────── materials ─────────────────────────────
P("mat-model", "Material models", "Modeling/Materials", kw="young modulus poisson density conductivity specific heat expansion E nu rho k cp alpha steel aluminium property",
  summary="Linear isotropic material properties and their valid ranges.",
  body=r'''
:::facts
GUI | Material ▸ Model
Console | [[cmd:set_material]](name, E=…, nu=…, rho=…, k=…, cp=…, alpha=…)  [[cmd:delete_material]]
Type | linear, isotropic, temperature-independent
:::

## Properties
| Name | Symbol | SI unit | Valid range | Used by |
|---|---|---|---|---|
| Young's modulus | $E$ | Pa | > 0 | all solid studies |
| Poisson's ratio | $\nu$ | – | −1 … 0.5 | 2-D solids, Timoshenko beams |
| Density | $\rho$ | kg/m³ | > 0 | transient solid (mass), transient heat |
| Thermal conductivity | $k$ | W/(m·K) | real | heat studies |
| Specific heat | $c_p$ | J/(kg·K) | real | transient heat |
| Thermal expansion | $\alpha$ | 1/K | real (≈10⁻⁵) | [[coupling]] |

Each value may be a number or a [[parameters|parameter]]. Only the properties needed by a study have to be filled in.

:::note Validation
*Save* rejects out-of-range values (e.g. E ≤ 0). Properties a study does not use are not checked.
:::
''')

P("mat-assign", "Material assignment", "Modeling/Materials", kw="assign material region surface named selection",
  summary="Link a material to a surface (or edge, for 1-D models) selection.",
  body=r'''
:::facts
GUI | Material ▸ Assignment
Console | [[cmd:assign_material]](ns_id, material)  [[cmd:delete_material_assignment]]
:::
- One material per [[named-selections|named selection]]; every element of the mesh must be covered by an assignment before solving.
- For **truss / beam** meshes assign to the **edge** selection; the section area and inertia come from [[elem-settings]].
- To make a multi-material part: [[geo-boolean|fragment]] the regions, one selection per region, one material each.
''')

# ───────────────────────────── meshing ─────────────────────────────
P("meshing", "Meshing", "Modeling/Meshing", kw="mesh element size triangle quadrilateral quad order quadratic linear algorithm frontal delaunay meshadapt bamg local refinement truss beam second-order generate clear",
  summary="Element family, order, algorithm, global and local sizes.",
  body=r'''
:::facts
GUI | Meshing (tree) ▸ **Generate Mesh**
Console | [[cmd:generate_mesh]](dim, family, eorder, algo, msize, local_sizes, theory)  [[cmd:clear_mesh]]  [[cmd:add_local_mesh_size]]
Mesher | Gmsh
:::

## Inputs
| Input | Options | Default | Notes |
|---|---|---|---|
| Dimension | 1-D / 2-D | 2 | 1-D meshes lines, 2-D meshes surfaces |
| Family | Truss, Beam (1-D); Triangle, Quadrilateral (2-D) | Triangle | see [[solid-elements]] |
| Order | 1 (linear), 2 (quadratic) | from Preferences | quadratic = mid-side nodes |
| Beam theory | Euler–Bernoulli, Timoshenko | – | beams only |
| Algorithm | Frontal-Delaunay, Automatic, MeshAdapt, Delaunay, BAMG | Frontal-Delaunay | see below |
| Global size $h_g$ | length / parameter | 0.1 | target edge length |
| Local sizes | entity, size $h_\ell$, radius $r$ | – | refinement near points / curves |

## Algorithms
| Algorithm | Character |
|---|---|
| Frontal-Delaunay | good-quality triangles / quads; the default |
| Automatic | Gmsh picks per surface (MeshAdapt on general surfaces) |
| MeshAdapt | robust on awkward geometry |
| Delaunay | fast for large meshes |
| BAMG | Gmsh's BAMG mesher, used here for isotropic meshes |

## Size control
The element size field is the **minimum** of the global size and every local field:

$$ h(\mathbf{x}) = \min\Big( h_g,\; \min_i h_i(\mathbf{x}) \Big), \qquad h_i = h_\ell + \frac{d_i}{r}\,(h_g - h_\ell)\ \ (d_i<r) $$ #size
^ Linear transition from the local size $h_\ell$ (at distance 0 from the entity) to $h_g$ (at distance $r$).

:::figure size_field | Local refinement: size grows linearly with distance d until it reaches the global size.
:::

## Quadrilaterals
Quad meshes are produced by **recombining** a triangle mesh, so regions can contain a few triangles where recombination fails; the solver handles mixed T/Q meshes with the matching element type.

:::tip How fine?
Run the problem on two sizes (e.g. $h$ and $h/2$). If the result you care about changes by less than your tolerance, the mesh is fine — see [[verification]]. Refine near holes, notches and supports where gradients are large.
:::

:::warn Re-meshing cascade
Changing the mesh family (truss / beam / plane) invalidates [[elem-settings]] and studies built on the old mesh. COFFEE asks for confirmation first.
:::
''')

P("elem-settings", "Element settings", "Modeling/Meshing", kw="thickness plane stress strain section area inertia integration reduced enhanced full gauss shear locking beam cross-section",
  summary="Per-mesh settings: thickness, planar state, beam section, integration rule.",
  body=r'''
:::facts
GUI | Element Settings (tree)
Stored | one entry per named selection (surface for 2-D, edge for 1-D)
Console | none — set in the GUI. Solving without it reports the missing items
:::

## 2-D elements (T3, T6, Q4, Q8)
| Input | Options | Default | Effect |
|---|---|---|---|
| Planar state | Plane stress / Plane strain | Plane stress | selects $\mathbf{D}$ in [[solid-stationary]] |
| Thickness $t$ | length | – | multiplies every element integral; out-of-plane size |
| Integration | Enhanced / Reduced | Enhanced | number of Gauss points, see below |

| Element | Enhanced | Reduced |
|---|---|---|
| T3 | 3 points | 1 point |
| T6 | 4 points | 3 points |
| Q4 | 2×2 = 4 | 1 point |
| Q8 | 3×3 = 9 | 2×2 = 4 |

:::warn Reduced integration
One-point Q4 integration has **hourglass** modes (zero-energy deformation patterns) — use it only if you know why. Enhanced is the safe default.
:::

## 1-D elements (truss, beam)
| Input | Symbol | Unit |
|---|---|---|
| Cross-section area | $A$ | m² |
| Second moment of area | $I_z$ | m⁴ |
| Integration | Full Gauss (default) / Reduced (1-pt) | – |

For **Timoshenko** beams, *Reduced (1-pt)* relieves **shear locking** in thin beams. Euler–Bernoulli beams do not lock.
''')
