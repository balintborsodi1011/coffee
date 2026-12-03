from ..model import P

P("home", "COFFEE Documentation", "", kw="welcome start index help manual",
  summary="Finite-element analysis of trusses, beams and 2-D solids — structural and thermal.",
  body=r'''
:::facts
Search | {{Ctrl+K}} — type any word, symbol or message (e.g. *stiffness*, *sigma*, *bc*, *singular*)
Navigate | contents tree on the left; {{Alt+←}} / {{Alt+→}} back / forward; {{Ctrl+F}} find in page
Close | {{F2}} again, or {{Esc}} in the search box clears the query
:::

## I want to…

| Task | Go to |
|---|---|
| Run my first analysis in 5 minutes | [[quickstart]] and [[tut-plate]] |
| Understand the window layout | [[interface]] |
| Draw geometry or cut a hole | [[geo-rectangle]], [[geo-boolean]] |
| Pick a material, assign it | [[mat-model]], [[mat-assign]] |
| Choose element type / mesh size | [[meshing]], [[solid-elements]] |
| Fix, load, heat or cool a boundary | [[studies]] |
| Know what equations are solved | [[solid-stationary]], [[heat-stationary]], [[solid-transient]], [[heat-transient]] |
| Couple temperature and stress | [[coupling]] |
| Plot stress, temperature, animations | [[post-overview]] |
| Script everything | [[console]] |
| Decode an error message | [[errors]] |
| Look up a symbol or an unfamiliar word | [[notation]], [[glossary]] |
| See what COFFEE cannot do | [[limitations]] |

## The 30-second picture

:::figure workflow | The left-hand tree follows this order. Work top to bottom; later steps depend on earlier ones.
:::

:::plain
A finite-element model cuts a body into many small pieces (**elements**) joined at **nodes**. Inside each element the unknown (displacement or temperature) is a simple polynomial; the solver finds the nodal values that satisfy equilibrium (or energy balance) everywhere at once. Everything else — stress, heat flux — is computed from those nodal values.
:::

## How each page is organised
Physics and solver pages follow one template so you can jump straight to the part you need:

| Block | Contains |
|---|---|
| **At a glance** | where it is in the GUI, console commands, what it applies to |
| **Inputs** | table of every setting: symbol, unit, default, valid range |
| **Formulation** | the equations actually implemented, numbered, one-line captions |
| **Procedure** | what the solver does, step by step |
| **Output** | which fields you get and where they are evaluated |
| **Limits** | what is not covered; behaviours that can surprise you |
''')

P("quickstart", "Quick start", "Getting started", kw="workflow steps first analysis begin tutorial order",
  summary="The nine steps from empty window to result plot.",
  body=r'''
:::facts
Time | about 5 minutes
Needs | nothing — start with an empty model (File ▸ New)
:::

## The workflow

| # | Tree item | What you do | Details |
|---|---|---|---|
| 1 | Parameters | (optional) define named values such as `L`, `h_mesh` | [[parameters]] |
| 2 | Geometry | draw points, lines, circles, rectangles; combine with Boolean operations | [[geo-rectangle]] |
| 3 | Named Selections | give names to the surfaces / edges / points you will refer to | [[named-selections]] |
| 4 | Material | define E, ν, ρ, k, c<sub>p</sub>, α and assign to a surface selection | [[mat-model]] |
| 5 | Meshing | choose element family, order, size; **Generate** | [[meshing]] |
| 6 | Element Settings | thickness, plane stress/strain, beam sections, integration | [[elem-settings]] |
| 7 | Physics | add studies; add boundary conditions and loads to each | [[studies]] |
| 8 | Solve | set time settings (transient), options; press {{F5}} | [[solve]] |
| 9 | Postprocessing | add Contour / Deformed / Line / Animation / Table views | [[post-overview]] |

:::warn Order matters
Changing geometry clears the mesh; changing the mesh *family* (truss / beam / plane) clears Element Settings and studies that depend on it. COFFEE asks for confirmation before it does this.
:::

## Minimal script
The same steps from the console (see [[console]]). Run it line by line or paste it in.

:::code
add_rectangle(0, 0, 1.0, 0.1)                      # 1 m × 0.1 m plate
create_named_selection("Plate", 2, [1])            # surface 1  -> selection id 1
create_named_selection("Fixed", 1, [4])            # left edge  -> id 2
create_named_selection("Tip",   1, [2])            # right edge -> id 3
set_material("Steel", E="200e9", nu="0.3", rho="7850")
assign_material(1, "Steel")
generate_mesh(dim=2, family="Quadrilateral", eorder=2, msize=0.02)
# Element Settings: set thickness / plane stress in the GUI (no console command)
sid = create_study("Solid Mechanics", "Stationary")
add_displacement_bc(sid, 2)                        # clamp the left edge
add_distributed_load(sid, 3, q1y=-1000, q2y=-1000) # 1 kN/m downward on the right edge
solve()
:::
''')

P("interface", "Interface tour", "Getting started", kw="window layout canvas inspector console tree panel selection view",
  summary="Where everything is in the main window.",
  body=r'''
## Main areas

| Area | Purpose |
|---|---|
| **Tree navigator** (left) | one entry per workflow step; selecting an entry shows its options panel |
| **Options panel** | the form for the selected tree item (inputs, Apply / Generate buttons) |
| **Canvas** (centre) | geometry, mesh and result plots; click to select entities |
| **Inspector** | properties of the item under the cursor / selected nodes and elements |
| **Console** (bottom) | type commands; every GUI action has a command ([[console]]) |
| **Menus** | File (new/open/save/import/export), Options ▸ Preferences, Help |

## Help system
| Key | Opens |
|---|---|
| {{F1}} | Command Reference (every console command, searchable) |
| {{F2}} | this documentation — opens at the page for the selected tree item |
| {{F5}} | Solve (when a model is ready) |

:::tip
Selection modes on the canvas switch between picking **nodes** and **elements**; the Inspector then shows their coordinates, connectivity and (after solving) result values. See [[shortcuts]].
:::
''')

P("tut-plate", "Tutorial: cantilever plate", "Getting started", kw="example tutorial plane stress cantilever beam validation quad tip load",
  summary="A clamped plate under an edge load — geometry to von Mises plot, with a hand-check.",
  body=r'''
:::facts
Physics | Solid Mechanics ▸ Stationary
Element | Q8 (quadratic quadrilateral), plane stress
Time | 10 minutes
:::

## Problem
A plate of length $L=1$ m, height $h=0.1$ m, thickness $t=0.01$ m is clamped on its left edge and loaded by a total downward force $P=100$ N on its right edge (steel, $E=200$ GPa, $\nu=0.3$).

## Steps
1. **Geometry ▸ Rectangle:** corner (0, 0), width 1, height 0.1. Note the surface and edge ids shown in the Inspector.
2. **Named Selections:** *Plate* = surface; *Fixed* = left edge; *Tip* = right edge.
3. **Material ▸ Model:** `Steel`: E = 200e9 Pa, ν = 0.3, ρ = 7850 kg/m³. **Assignment:** Plate → Steel.
4. **Meshing:** 2-D, Quadrilateral, order 2, size 0.02 m ▸ Generate.
5. **Element Settings:** plane stress, thickness 0.01 m, integration *Enhanced* ([[elem-settings]]).
6. **Physics:** add *Solid Mechanics / Stationary*. Add *Displacement BC* on *Fixed* (Ux = Uy = 0). Add *Distributed load* on *Tip*: q<sub>y</sub> = −1000 N/m at both ends (total force = q × edge length = 1000 × 0.1 = 100 N).
7. **Solve** ({{F5}}), then Postprocessing ▸ Contour ▸ von Mises, and Deformed.

:::warn Check the load unit
Distributed loads are **force per length of edge** and thickness is **not** multiplied in (see [[solid-stationary]]). Total force = q × edge length. Verify it with the reaction force on the clamped edge in a Table view.
:::

## Hand check (Euler–Bernoulli)

$$ \delta_{tip} = \frac{P L^{3}}{3 E I}, \qquad I = \frac{t h^{3}}{12} $$ #cant
^ Tip deflection of a cantilever; compare with the maximum |U<sub>y</sub>| on the right edge.

With these numbers {eq:cant} gives about 2.0×10⁻⁴ m. Shear deformation adds a few percent at $L/h=10$, so expect the FE value to be slightly larger.

## Same thing as a script
:::note
Element Settings (step 5) have **no console command**: do that step in the GUI before `solve()`.
:::
:::code
add_rectangle(0, 0, 1.0, 0.1)
create_named_selection("Plate", 2, [1]); create_named_selection("Fixed", 1, [4]); create_named_selection("Tip", 1, [2])
set_material("Steel", E="200e9", nu="0.3", rho="7850"); assign_material(1, "Steel")
generate_mesh(dim=2, family="Quadrilateral", eorder=2, msize=0.02)
sid = create_study("Solid Mechanics", "Stationary")
add_displacement_bc(sid, 2)
add_distributed_load(sid, 3, q1y=-1000, q2y=-1000)
solve()
pp = create_postproc("contour")
configure_postproc(pp, study_id=sid, quantity="vmises")
:::
''')
