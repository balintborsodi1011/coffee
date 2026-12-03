from ..model import P

P("console", "Console and scripting", "Scripting", kw="python command script automate batch console help namespace parameter sweep macro loop",
  summary="Every GUI action has a console command; scripts are plain Python.",
  body=r'''
:::facts
Open | Console (bottom of the window)
Help | `help()` lists commands; `help('name')` shows one — or press {{F1}} for the searchable Command Reference
:::

## Basics
- The console runs Python with all commands already in scope.
- Commands act on the **live model**, with the same checks and confirmation as the GUI.
- Ids: geometry ids shown in the Inspector; named-selection and study ids are **returned** by the commands that create them.

## Command groups
| Group | Examples |
|---|---|
| Geometry | [[cmd:add_rectangle]] [[cmd:boolean]] [[cmd:translate]] |
| Parameters | [[cmd:set_parameter]] |
| Selections & materials | [[cmd:create_named_selection]] [[cmd:set_material]] [[cmd:assign_material]] |
| Meshing | [[cmd:generate_mesh]] [[cmd:add_local_mesh_size]] |
| Physics | [[cmd:create_study]] [[cmd:add_displacement_bc]] [[cmd:add_heat_flux]] |
| Solve | [[cmd:set_time_settings]] [[cmd:set_coupling]] [[cmd:solve]] |
| Postprocessing | [[cmd:create_postproc]] [[cmd:configure_postproc]] [[cmd:export_table]] |
| File | `new_model`, `open_model`, `save_model`, `save_model_as` |

## Example: thermal plate
:::code
add_rectangle(0, 0, 0.2, 0.1)
create_named_selection("Plate", 2, [1])
create_named_selection("Left", 1, [4])
create_named_selection("Right", 1, [2])
set_material("Alu", k="200", rho="2700", cp="900")
assign_material(1, "Alu")
generate_mesh(dim=2, family="Quadrilateral", eorder=2, msize=0.01)
# (set thickness in Element Settings first)
sid = create_study("Heat Transfer", "Stationary")
add_prescribed_temperature(sid, 2, T=400)
add_convection_bc(sid, 3, h=25, Tinf=300)
solve()
:::

## Parametric study
:::code
set_parameter("h_mesh", 0.05, "m")
generate_mesh(msize="h_mesh")
solve(sweep_param="h_mesh", sweep_values=[0.05, 0.025, 0.0125])
:::

:::warn Not scriptable
Element Settings (thickness, planar state, sections) have no console command; set them in the GUI before `solve()`.
:::
''')
