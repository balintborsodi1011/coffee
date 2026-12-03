# Making COFFEE fully console-scriptable — status & roadmap

## What changed (tested and working) — 54 commands across 8 categories

**New: `commands.py`** — the command registry. Every scriptable action is
registered here under a short name (`add_disk`, `set_parameter`,
`generate_mesh`, `save_model`, `add_displacement_bc`, `solve`, ...). The
console's namespace is built by flattening this registry (`_console_ns()`
in `main_window.py`), so `add_disk(0,0,1,1)` at the console does exactly
what the Disk panel's "Add to Model" button does — same validation, same
unit-category checks, same log messages.

**New: `commands_dialog.py`** — Help ▸ Command Reference (F1), an
auto-generated, typeset reference manual pulled straight from the registry.
It can never go stale because it doesn't hand-list commands, it reads them.

**`app_globals.py`** — `ParamInput.value_checked()`'s unit-category logic
was extracted into a standalone `eval_param_checked()` function, used by
both GUI fields and console commands.

### Converted panels (validation moved into `commands.py`, panel calls it)

| Panel | Commands | Notes |
|---|---|---|
| Geometry (`panels_geometry.py`) | 16 | point/line/circle/ellipse/surface/disk/rectangle/booleans/transforms/clear, plus Parameters add/update/delete |
| Meshing (`panels_mesh.py` + bound) | 3 | `generate_mesh`, `clear_mesh`, `add_local_mesh_size` |
| Materials (`panels_material.py`) | 6 | material models (with `MaterialModel.PROP_LIMITS` as the single canonical validation source), named selections, assignments |
| Physics (`panels_physics.py`) | 17 | studies + every BC/load/IC kind for both Solid Mechanics and Heat Transfer, stationary and transient |
| Solve (`panels_solve.py` + bound) | 5 | time settings, cross-study coupling, and `solve()` itself |
| File I/O (bound in `main_window.py`) | 4 | new/open/save/save-as |

**Two deliberate strategies**, used consistently:
- **Pure reimplementation** (Geometry, Parameters, Materials, Physics BC/
  load entry, time settings, coupling) — safe because these only touch
  `kernel`/data-model stores, no live Qt state. Read line-by-line from the
  original panels and translated faithfully, including quirks (see below).
- **Bound existing methods** (File I/O, mesh generation cascade, `solve()`'s
  actual dispatch via `MainWindow._run_solver_cfg`) — the console command
  IS the same method a button calls, zero risk of drift, used wherever the
  logic is too stateful (background QThread, cascade-delete confirmations)
  to safely re-derive from scratch.

### Quirks preserved exactly (verified with targeted tests, not assumed)

- A Stationary Heat Transfer study stores `heat_flux` in `bcs`; a Transient
  one stores the *same kind* in `loads` instead. `add_heat_flux()` picks the
  target based on whether time-fields (`amp`/`t_start`/`t_end`) were passed
  — matching which panel variant would have produced it.
- `convection` never gets `t_start`/`t_end` in either Stationary or
  Transient Thermal (only `amp_expr` in the transient case) — unlike every
  other BC/load, which gets the full `amp_expr`/`t_start`/`t_end` trio.
  `add_convection_bc()` deliberately has no `t_start`/`t_end` parameters.
- Stationary Heat Transfer's global initial temperature (`set_global_
  initial_temperature`) stores `kind="init_temp"` in `bcs` with field name
  `T_expr`; Transient's (`set_initial_temperature`) stores the same `kind`
  in `ics` with field name `T0_expr` — genuinely different shapes, kept as
  two separate commands rather than force-unified.
- Thermoelastic/thermal-strain coupling requires the parent study to sit
  strictly *above* the child in study order, and — for a Heat Transfer
  child — the parent's `time_type` must match exactly (a Stationary↔
  Transient pairing is rejected). `set_coupling()` enforces both.
- Material property validation (`E>0`, `rho>0`, `nu∈[-1,0.5]`) reads from
  `MaterialModel.PROP_LIMITS`, now the single canonical copy referenced by
  both `panels_material.py` and `commands.py`.

### End-to-end verification performed

Beyond isolated command calls, a **complete model was built entirely via
console commands** — parameter → rectangle → mesh → material → assignment →
study → BC → load — and fed into `solver.run_solid_mechanics()`, which
solved without error. The GUI panel *widget* path (not just the command
functions) was also independently exercised for Physics and Materials by
constructing real panel instances and calling their button handlers,
confirming the refactor didn't change GUI behavior.

## What's NOT done yet

Nothing structurally significant. All five panel groups (Geometry, Materials,
Physics, Solve, Postprocessing) are now wired through the command registry —
**62 commands** across 9 categories. What remains is polish, not architecture:

- A handful of Postproc GUI-only conveniences were deliberately left
  unwrapped (color pickers, play/pause animation toggles, "select all/none"
  checkboxes) — theater, not useful scriptability, per the earlier note.
- `export_animation()`'s MP4 path still needs `ffmpeg` on PATH (same
  requirement the GUI button has — this isn't a scripting-layer limitation).
- The full render pipeline (`configure_postproc` → real chart/table showing
  actual solved data) was verified via the config get/set/`_emit()`
  round-trip, which is the code this session added — the surrounding
  solve-thread → temp-file → `_load_result_file()` → render chain is
  pre-existing MainWindow code that was not modified and was not
  independently re-verified with a real background solve in this sandboxed
  headless environment (a `QThread` didn't reliably complete under
  `QT_QPA_PLATFORM=offscreen` + manual `processEvents()` polling — a test
  harness limitation, not a code path this session touched). Worth a
  from a real desktop session before relying on it for unattended batch runs.

## Postprocessing (this session's addition) — 8 commands

**Key discovery that simplified this a lot**: every settings widget
(`ContourSettings`, `DeformedShapeSettings`, `LinePlotSettings`,
`AnimationSettings`, `TableSettings`) already implements `get_cfg()`/
`set_cfg()` as a save/load serialization pair, and each has a private
`_emit()` that's exactly what its Apply/Build button calls. That meant
Postproc didn't need ~1700 lines of per-widget-field validation
reimplemented — `configure_postproc()` just does
`w.set_cfg({**w.get_cfg(), **kwargs}); w._emit()`, which is *identical* to
a user editing fields and clicking Apply, for any of the 5 instance kinds,
with zero duplicated logic.

- `create_postproc(kind)` / `remove_postproc(id)` / `list_postproc()` —
  instance lifecycle (`PostprocPanel._add`/`.remove_by_id`/`.all_instances`,
  small additions since the original only supported table-row-selection
  based removal).
- `get_postproc_config(id)` — introspect an instance's current settings
  dict, which doubles as documentation of what fields that kind accepts.
- `configure_postproc(id, **kwargs)` — partial-update + apply/render, for
  any kind.
- `use_auto_range(id)` — same as a contour's "Use Current Data Range".
- `export_table(id, path)` / `export_animation(id, path, fmt)` — path-based
  variants of the Save Table / Export Animation buttons (both originally
  file-dialog-only). One real bug was found and fixed while wiring this:
  the "nothing to export yet" empty-state check used a blocking
  `QMessageBox.information()`, which would **hang indefinitely** in a
  headless/scripted session with no one to click it. Changed to a
  non-blocking `logger.info()` — this also fixes the same edge case for
  GUI users (no more forced click for a pure FYI).


## Animation of stationary results ("ramp" axis)
`AnimationSettings` → "Animate over: Gradual change: initial → final"
(`anim_axis="ramp"`, `ramp_frames=N` in the cfg). Frames are built by
`_resolve_ramp_frames()` in panels_postproc.py as `_BlendedResult`
snapshots (lazy linear blend of every float solution array / elem_nodal_*
list between a start and an end state):
- stationary structural: zero field / undeformed → solved result
- stationary heat transfer: global initial temperature → solved result
- transient: first saved step → last saved step
- sweep: held at the chosen sweep row
Requesting `time`/`parameter` on a result that has no such axis now falls
back to `ramp` instead of showing one static frame.

## Deformed shape / animation: node visibility
Node markers in the Deformed Shape tab and in Deformed-Shape animations
follow the Inspector's "Nodes" button (`set_nodes_visible()` on both tabs);
there is no per-plot setting.
