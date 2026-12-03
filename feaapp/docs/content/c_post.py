from ..model import P

PP = "Postprocessing"

P("post-overview", "Postprocessing overview", PP, kw="results views contour deformed line animation table instance study sweep index time index plot export",
  summary="Five view types; every view picks a study, a sweep step and a time step.",
  body=r'''
:::facts
GUI | Postprocessing (tree) ▸ + Contour / Deformed / Line / Animation / Table
Console | [[cmd:create_postproc]]  [[cmd:configure_postproc]]  [[cmd:get_postproc_config]]  [[cmd:list_postproc]]  [[cmd:remove_postproc]]
:::

## Views
| View | Shows | Page |
|---|---|---|
| **Contour** | colour map of a field on the mesh | [[post-contour]] |
| **Deformed** | deformed shape (scaled), optional undeformed outline | [[post-deformed]] |
| **Line plot** | a quantity along a polyline, or at chosen points | [[post-line]] |
| **Animation** | field vs time, sweep, or load ramp; export MP4/GIF | [[post-animation]] |
| **Table** | numeric values per node; export CSV | [[post-table]] |

## Common selectors
| Setting | Meaning | Default |
|---|---|---|
| Study | which study's results | – |
| Sweep index | which parameter value (−1 = last) | −1 |
| Time index | which saved time step (−1 = last; stationary: ignored) | −1 |
| Quantity | the field, see [[post-quantities]] | von Mises |

## Scripting a view
:::code
pp = create_postproc("contour")
print(get_postproc_config(pp))        # shows every key this view accepts
configure_postproc(pp, study_id=1, quantity="u_mag", cmap="viridis")
:::

:::note
Several instances of the same kind can exist side by side (e.g. one contour of σ, one of U). Results are saved with the model ([[files]]).
:::
''')

P("post-quantities", "Result quantities and how they are computed", PP, kw="von mises tresca principal stress strain displacement rotation temperature heat flux gradient extrapolation nodal averaging gauss point recovery smoothing units",
  summary="Definition, unit and availability of every plottable quantity.",
  body=r'''
## Quantity table
| Key | Name | Unit | Available for |
|---|---|---|---|
| `u_mag`, `ux`, `uy` | displacement magnitude, components | m | all solid |
| `rz` | rotation | rad | beams |
| `sxx`, `syy`, `sxy` | $\sigma_{xx},\ \sigma_{yy},\ \tau_{xy}$ | Pa | 2-D solids |
| `s1`, `s2`, `s3` | principal stresses | Pa | 2-D solids |
| `vmises` | von Mises | Pa | 2-D solids |
| `tresca` | Tresca | Pa | 2-D solids |
| `exx`, `eyy`, `exy` | $\varepsilon_{xx},\ \varepsilon_{yy},\ \gamma_{xy}$ | – | 2-D solids |
| `T` | temperature | K | heat |
| `qmag`, `qx`, `qy` | heat flux | W/m² | heat |
| `gmag`, `gx`, `gy` | temperature gradient | K/m | heat |

:::warn Trusses and beams
Stress and strain are **not defined** for truss and beam elements; they are stored as undefined and never offered in pickers. Plot displacements and rotation instead.
:::

## Definitions
$$ \sigma_{1,2}=\frac{\sigma_{xx}+\sigma_{yy}}{2}\pm\sqrt{\Big(\frac{\sigma_{xx}-\sigma_{yy}}{2}\Big)^{2}+\tau_{xy}^{2}} $$ #princ
^ In-plane principal stresses; $\sigma_3=\sigma_z$ (0 in plane stress).

$$ \sigma_{vm}=\sqrt{\frac{1}{2}\left[(\sigma_1-\sigma_2)^2+(\sigma_2-\sigma_3)^2+(\sigma_3-\sigma_1)^2\right]},\qquad \sigma_{Tresca}=\max_{i,j}|\sigma_i-\sigma_j| $$ #vm
^ Equivalent stresses for yield checks: $\sigma_{vm}\ge\sigma_y$ (ductile) or $\sigma_{Tresca}\ge\sigma_y$.

## From Gauss points to a smooth plot
1. Strain and stress are computed at **Gauss points** (most accurate locations).
2. They are **extrapolated** to the element's nodes using the shape functions (Enhanced rule: T3 3 pts, T6 4 pts, Q4 4 pts, Q8 9 pts).
3. **Nodal averaging** (setting *nodal_avg*): values from all elements that share a node are averaged → continuous field. Switch it **off** to see the raw, element-wise (jumping) field — a quick way to judge mesh quality: big jumps = refine.

:::tip
Smooth, nearly-continuous contours with nodal averaging *off* mean the mesh is fine for that quantity.
:::

## Display units
Each plot has a unit selector (e.g. Pa, MPa, GPa); temperature plots can show K or °C (offset applied for display only).
''')

P("post-contour", "Contour plot", PP, kw="colormap color map cmap range legend colorbar fix range min max nodal average refinement field",
  summary="Colour map of any quantity.",
  body=r'''
:::facts
Console | `create_postproc("contour")` · [[cmd:use_auto_range]]
:::
| Setting (key) | Meaning | Default |
|---|---|---|
| Quantity (`quantity`), unit (`unit`) | field and display unit | von Mises, Pa |
| Colormap (`cmap`) | jet, viridis, … | jet |
| Nodal averaging (`nodal_avg`) | smooth across elements | on |
| Refinement (`refinement`) | sub-division used to draw high-order elements smoothly | 10 |
| Fix range (`fix_range`, `vmin`, `vmax`) | lock colour limits — needed to compare plots | off |
| Colorbar format (`cbar_format`) | Scientific / fixed | Scientific |
| Title (`title`) | custom title | auto |

*Use Current Data Range* copies the plotted min/max into the range fields.

:::tip Comparing runs
Fix the range to the same limits in every plot; otherwise each plot autoscales and colours mean different values.
:::
''')

P("post-deformed", "Deformed shape", PP, kw="deformation scale factor undeformed outline displacement magnification",
  summary="Mesh displaced by the solution, with an exaggeration factor.",
  body=r'''
| Setting (key) | Meaning | Default |
|---|---|---|
| Scale (`deform_scale`) | factor multiplying displacements | 1 |
| Show undeformed (`show_undeformed`) | draw original outline | on |
| Refinement (`refinement`) | smoothing of high-order edges | 10 |

$$ \mathbf{x}_{plot}=\mathbf{x}+s\,\mathbf{u} $$ #def
^ $s$ = scale factor. Real deformations are usually tiny; use $s$ so the largest displacement is roughly 5–10 % of the model size.

:::warn
The scale is a display factor only. Never read distances off an exaggerated plot.
:::
''')

P("post-line", "Line plot", PP, kw="polyline path points distance sample spacing x-axis cut section profile graph",
  summary="Plot a field along a path or at selected points.",
  body=r'''
| Setting (key) | Meaning | Default |
|---|---|---|
| Quantity (`quantity`) | field to plot | von Mises |
| Mode (`x_mode`) | `polyline` (sample along a path) or points | polyline |
| Polyline (`polyline_pts`) | vertices of the path, in model coordinates | – |
| Sample spacing (`sample_spacing`) | distance between samples | 0.05 |
| X axis (`polyline_xaxis`) | distance along path / x / y | distance |
| Style | `line_width`, `marker`, `line_color`, `show_grid`, `show_legend`, `number_format` | – |

Values at sample points are interpolated from the (averaged) nodal field with the element shape functions.

:::tip Stress concentration
Draw a path from the hole edge outward and plot $\sigma_{xx}$: the value should decay towards the nominal stress. Refine until the peak stops moving.
:::
''')

P("post-animation", "Animation", PP, kw="movie video gif mp4 ffmpeg frames fps ramp time sweep loop export",
  summary="Animate a contour, deformed shape or line plot over time, sweep or load ramp.",
  body=r'''
:::facts
Console | `create_postproc("animation")` · [[cmd:export_animation]](inst_id, path, fmt)
Export | **GIF**, or **MP4** (needs `ffmpeg` on PATH)
:::
| Setting (key) | Meaning | Default |
|---|---|---|
| Plot type (`plot_type`) | contour / deformed / line | contour |
| Axis (`anim_axis`) | `time` (transient results), `parameter` (sweep), `ramp` (stationary) | time |
| Ramp frames (`ramp_frames`), return (`ramp_return`) | ramp scale 0 → 1 (→ 0) | 20, off |
| Frames per second (`fps`), loop (`loop`) | playback | 12, on |
| All contour / deformed / line settings | as in those views | – |

## Ramp animation
For **stationary** results, the field is scaled linearly from zero to the final solution (linear model ⇒ exact). Enable *return* to see load → unload.

:::note
Fix the colour range for animations, otherwise the legend rescales every frame.
:::
''')

P("post-table", "Table", PP, kw="csv export numeric values nodes columns filter rows reaction coordinates spreadsheet tsv",
  summary="Numeric nodal values; export to CSV/TSV/TXT.",
  body=r'''
:::facts
Console | `create_postproc("table")` · [[cmd:export_table]](inst_id, path)
:::
| Setting (key) | Meaning | Default |
|---|---|---|
| Columns (`columns`) | quantities to show | all solid quantities |
| Node id / x / y | coordinate columns | on |
| Rows (`max_rows_choice`) | limit rows (0 = all) | all |
| Node filter (`node_filter_mode`, `selected_node_ids`) | all nodes or a selection | all |
| Sweep / time indices | which results to tabulate | all |

The export delimiter follows the extension: `.csv` comma, `.tsv` tab, `.txt` as shown.

:::tip
Use a table to check equilibrium: filter the supported nodes and sum their reaction components against the applied load.
:::
''')
