"""
commands.py — Central command registry for COFFEE.

WHY THIS FILE EXISTS
─────────────────────
Every action that used to live only inside a GUI button's `_on_apply`/
`_commit`/etc. handler is registered here as a plain, named command. GUI
panels and the console call the *exact same function*, so:

  • Console scripting has full parity with the GUI — anything you can click,
    you can call from the console with the same validation, the same
    permission checks, and the same success/failure messages.
  • There is exactly ONE place that decides whether an action is allowed and
    ONE place that decides what gets printed to the console for it. Panel
    code no longer sprinkles its own logger.warn/info calls for things a
    command already reports — it calls the command and lets the command
    speak.

TWO KINDS OF COMMANDS
──────────────────────
1. Pure commands (@command) — plain functions with no dependency on any Qt
   widget or MainWindow instance. Take already-stringifiable expressions or
   plain values, validate them (unit categories, ranges, required state),
   call the kernel/stores, log the single authoritative message, and return
   a result. These are reimplemented here from scratch, extracted out of
   panel handlers. Currently: Geometry, Parameters.

2. Bound commands (register_bound) — for actions that are inherently tied to
   a live MainWindow/panel instance (file I/O, mesh generation cascades,
   solve, postprocessing). Rather than risk behavioral drift by duplicating
   hundreds of lines of stateful UI-orchestration logic, these register the
   EXISTING handler method itself. Calling the command calls the identical
   method the GUI button calls — zero duplication, zero drift, and it still
   respects every condition/confirmation the GUI path has (e.g. an
   interactive confirm dialog will still appear if the method shows one).

HOW TO ADD A NEW COMMAND
──────────────────────────
Pure command:
    @command("do_thing", category="Geometry",
             help="One-line description shown in the Command Reference.")
    def cmd_do_thing(x: float, y: float = 0.0):
        ...validate...
        ...call kernel/store...
        logger.info("Did the thing")

Bound command (inside a panel's __init__ or MainWindow's setup):
    registry.register_bound(self, "_on_apply", "add_widget",
                             category="Widgets", help="...")
"""
from __future__ import annotations
import inspect
import math
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Any

from .data_model import (
    logger, param_store, ledger, Parameter,
    UNIT_CATEGORIES, UNIT_LOOKUP, check_dimensional_consistency,
    MaterialModel, MaterialAssignment, NamedSelection,
    mat_store, mat_assign_store, named_sel_store,
    Study, study_store,
)
from .app_globals import eval_param_checked

import importlib as _il
import sys as _sys


def _k():
    """Live kernel singleton — always reads from the module, never stale
    (mirrors the pattern already used by panels_geometry.py)."""
    m = _sys.modules.get("feaapp.kernel") or _il.import_module("feaapp.kernel")
    return m.kernel


# ──────────────────────────────────────────────────────────────────────────────
#  REGISTRY
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class CommandArg:
    name: str
    annotation: str
    default: Optional[str] = None


@dataclass
class Command:
    name: str
    category: str
    func: Callable
    help: str
    signature: str
    args: List[CommandArg] = field(default_factory=list)
    bound: bool = False  # True if this wraps an existing GUI handler method


class CommandRegistry:
    def __init__(self):
        self._commands: Dict[str, Command] = {}
        self._order: List[str] = []

    # ── registration ────────────────────────────────────────────────────
    def register(self, name: str, category: str = "General", help: str = ""):
        """Decorator for pure commands."""
        def deco(func: Callable) -> Callable:
            self._add(name, category, func, help or (func.__doc__ or "").strip())
            return func
        return deco

    def register_bound(self, owner: Any, method_name: str, name: str,
                        category: str = "General", help: str = ""):
        """Register an EXISTING bound method on `owner` (a MainWindow or
        panel instance) as a console command, verbatim — no new logic, so
        behavior can never diverge from the GUI path that calls the same
        method."""
        func = getattr(owner, method_name)
        self._add(name, category, func, help or (func.__doc__ or "").strip(),
                   bound=True)
        return func

    def _add(self, name, category, func, help_text, bound=False):
        try:
            sig = inspect.signature(func)
        except (TypeError, ValueError):
            sig = None
        args = []
        if sig is not None:
            for pname, p in sig.parameters.items():
                if pname == "self":
                    continue
                ann = p.annotation.__name__ if hasattr(p.annotation, "__name__") else str(p.annotation) if p.annotation is not inspect._empty else "any"
                default = repr(p.default) if p.default is not inspect._empty else None
                args.append(CommandArg(pname, ann, default))
        sig_str = str(sig) if sig is not None else "(...)"
        if name in self._commands:
            logger.warn(f"Command '{name}' redefined.")
        else:
            self._order.append(name)
        self._commands[name] = Command(name, category, func, help_text, sig_str, args, bound)

    # ── access ──────────────────────────────────────────────────────────
    def get(self, name: str) -> Optional[Command]:
        return self._commands.get(name)

    def all(self) -> List[Command]:
        return [self._commands[n] for n in self._order]

    def by_category(self) -> Dict[str, List[Command]]:
        out: Dict[str, List[Command]] = {}
        for c in self.all():
            out.setdefault(c.category, []).append(c)
        return out

    def namespace(self) -> Dict[str, Callable]:
        """Flat {command_name: callable} — dropped straight into the
        console's execution namespace."""
        return {n: self._commands[n].func for n in self._order}

    def help_text(self, name: Optional[str] = None) -> str:
        if name is not None:
            c = self.get(name)
            if c is None:
                return f"No such command: '{name}'"
            return f"{c.name}{c.signature}\n    [{c.category}]  {c.help}"
        lines = ["Available console commands — call help('name') for details:\n"]
        for cat, cmds in self.by_category().items():
            lines.append(f"── {cat} " + "─" * max(0, 40 - len(cat)))
            for c in cmds:
                lines.append(f"  {c.name}{c.signature}")
        return "\n".join(lines)


registry = CommandRegistry()
command = registry.register


def console_help(name: Optional[str] = None) -> str:
    """`help()` — list every scriptable command. `help('add_disk')` — details
    on one command. Also available from the Help ▸ Command Reference menu."""
    text = registry.help_text(name)
    logger.info(text)
    return text


# ──────────────────────────────────────────────────────────────────────────────
#  SHARED PARSING HELPERS  (also used by panels_geometry.py to avoid drift)
# ──────────────────────────────────────────────────────────────────────────────
def parse_tags(text) -> List[int]:
    """Parse a tag list from either a GUI-style string ("1, 2, 3") or an
    already-Pythonic list/tuple of ints — so console callers can pass either
    add_surface("1,2,3,4") or add_surface([1,2,3,4])."""
    if isinstance(text, (list, tuple)):
        return [int(t) for t in text]
    return [int(x) for x in re.split(r'[\s,;]+', str(text).strip()) if x]


def _infer_expr_category(expr: str, param_units: dict) -> Optional[str]:
    """Infer the unit category of an expression given a map of param→unit.
    Returns None if the expression is a plain number or the category can't
    be determined. Canonical implementation — panels_geometry.py imports
    this rather than keeping its own copy."""
    expr = expr.strip()
    if not expr:
        return None
    try:
        float(expr)
        return None
    except ValueError:
        pass
    referenced = [name for name in param_units if re.search(r'\b' + re.escape(name) + r'\b', expr)]
    if not referenced:
        return None
    cats = {UNIT_LOOKUP.get(param_units[n], ('dimensionless', 1.0))[0] for n in referenced}
    cats.discard('dimensionless')
    if len(cats) == 1:
        return cats.pop()
    return None


_UNIT_DEFAULTS = {
    "length": "m", "area": "m²", "second_moment": "m⁴", "angle": "rad",
    "time": "s", "frequency": "Hz", "angular_velocity": "rad/s",
    "velocity": "m/s", "force": "N", "distributed_load": "N/m",
    "pressure": "Pa", "stiffness": "N/m", "damping": "N·s/m",
    "mass": "kg", "density": "kg/m³", "mass_moment": "kg·m²",
    "temperature": "K", "thermal_cond": "W/(m·K)", "specific_heat": "J/(kg·K)",
    "heat_flux": "W/m²", "heat_transfer_coeff": "W/(m²·K)", "dimensionless": "",
}


# ──────────────────────────────────────────────────────────────────────────────
#  GEOMETRY COMMANDS
#  All coordinate/dimension args accept either a float or a parameter
#  expression string ("W/2", "R"), exactly like the GUI's ParamInput fields —
#  and are validated by the exact same eval_param_checked() function.
# ──────────────────────────────────────────────────────────────────────────────
def _len(expr, field_name: str) -> Optional[float]:
    v = eval_param_checked(str(expr), "length")
    return v

def _num(expr) -> Optional[float]:
    """Unitless numeric field (e.g. angles handled separately, dilate scale)."""
    return eval_param_checked(str(expr), None)


@command("add_point", "Geometry")
def add_point(x, y):
    """Add a 0D point at (x, y). Values may be numbers or parameter
    expressions (length category only), same as the Geometry ▸ Point panel."""
    xv, yv = _len(x, "x"), _len(y, "y")
    if xv is None or yv is None:
        return None
    return _k().add_point(xv, yv, _exprs=dict(x=str(x), y=str(y)))


@command("add_line", "Geometry")
def add_line(p1: int, p2: int):
    """Add a line between existing points p1 and p2. p1/p2 are the point
    IDs shown in the '#' column of the Points table (stable — unaffected by
    deleting other points), not raw gmsh tags."""
    try:
        p1, p2 = int(p1), int(p2)
    except (TypeError, ValueError):
        logger.warn("Enter valid integer point IDs.")
        return None
    return _k().add_line(p1, p2)


@command("add_circle", "Geometry")
def add_circle(cx, cy, r):
    """Add a circle of radius r centred at (cx, cy). Length-category
    expressions accepted for all three."""
    cxv, cyv, rv = _len(cx, "cx"), _len(cy, "cy"), _len(r, "r")
    if None in (cxv, cyv, rv):
        return None
    if rv <= 0:
        logger.warn("Radius must be > 0")
        return None
    return _k().add_circle(cxv, cyv, rv, _exprs=dict(cx=str(cx), cy=str(cy), r=str(r)))


@command("add_ellipse", "Geometry")
def add_ellipse(cx, cy, a, b, rot_deg=0.0, a1_deg=0.0, a2_deg=360.0):
    """Add an ellipse/elliptic arc. cx,cy,a,b are length-category
    expressions; rot_deg/a1_deg/a2_deg are angles in degrees
    (a1=0, a2=360 → full ellipse)."""
    cxv, cyv, av, bv = _len(cx, "cx"), _len(cy, "cy"), _len(a, "a"), _len(b, "b")
    if None in (cxv, cyv, av, bv):
        return None
    if av <= 0 or bv <= 0:
        logger.warn("Semi-axes must be > 0")
        return None
    rot = math.radians(_num(rot_deg) or 0.0)
    a1 = math.radians(_num(a1_deg) if _num(a1_deg) is not None else 0.0)
    a2 = math.radians(_num(a2_deg) if _num(a2_deg) is not None else 360.0)
    return _k().add_ellipse(cxv, cyv, av, bv, rot, a1, a2,
                             _exprs=dict(cx=str(cx), cy=str(cy), a=str(a), b=str(b)))


@command("add_surface", "Geometry")
def add_surface(curve_ids):
    """Add a plane surface bounded by a closed loop of curves. curve_ids are
    the curve IDs shown in the '#' column of the Lines/Circles/Ellipses
    tables (stable — not raw gmsh tags). May be "1,2,3,4" or [1,2,3,4]."""
    nums = parse_tags(curve_ids)
    if len(nums) < 2:
        logger.warn("Need >=2 curve IDs.")
        return None
    return _k().add_surface_from_curves(nums)


@command("add_disk", "Geometry")
def add_disk(cx, cy, rx, ry=None):
    """Add a disk (rx=ry → circular) centred at (cx, cy)."""
    cxv, cyv, rxv = _len(cx, "cx"), _len(cy, "cy"), _len(rx, "rx")
    if None in (cxv, cyv, rxv):
        return None
    # Same class of bug as add_rectangle's r: ry is documented/defaulted as
    # optional (ry=None → circular, rx=ry), but the Disk panel always passes
    # ry as a (possibly empty) string rather than omitting the argument, so
    # ry="" used to be run through the required-field validator, return
    # None, and silently abort the whole disk — no entity, no ledger entry,
    # no warning — any time "Radius Y" was left blank. Treat blank/None the
    # same way: fall back to rx, exactly like omitting ry from the console.
    ry_str = "" if ry is None else str(ry).strip()
    ryv = rxv if not ry_str else _len(ry_str, "ry")
    if ryv is None:
        return None
    if rxv <= 0 or ryv <= 0:
        logger.warn("Radii must be > 0")
        return None
    return _k().add_disk(cxv, cyv, rxv, ryv,
                          _exprs=dict(cx=str(cx), cy=str(cy), rx=str(rx), ry=str(ry) if ry_str else str(rx)))


@command("add_rectangle", "Geometry")
def add_rectangle(x, y, w, h, r=0.0):
    """Add a rectangle at origin (x,y), width w, height h, optional corner
    radius r. All length-category expressions."""
    xv, yv, wv, hv = _len(x, "x"), _len(y, "y"), _len(w, "w"), _len(h, "h")
    if None in (xv, yv, wv, hv):
        return None
    # r is documented/defaulted as optional (r=0.0), but the GUI panel always
    # passes it as a (possibly empty) string rather than omitting the
    # argument, so an empty field never gets to use that default. eval via
    # _len() then correctly-but-unhelpfully treats "" as an invalid required
    # value and returns None — which used to make the WHOLE rectangle
    # silently fail to create (no ledger entry, no gmsh entity, no warning)
    # any time the Corner Radius field was left blank. Treat a blank/None r
    # as "use the default" explicitly, same as omitting it from the console,
    # instead of running it through the required-field validator.
    r_str = "" if r is None else str(r).strip()
    rv = 0.0 if not r_str else _len(r_str, "r")
    if rv is None:
        return None
    if wv <= 0 or hv <= 0:
        logger.warn("Width and height must be > 0")
        return None
    return _k().add_rectangle(xv, yv, wv, hv, r=rv,
                               _exprs=dict(x=str(x), y=str(y), w=str(w), h=str(h), r=str(r)))


_BOOL_OPS = ("union", "intersect", "difference", "fragment")

def _ids_to_live_tag_str(ids, dim) -> str:
    """Resolve a list of stable entity IDs (the '#' column shown in the
    geometry tables) to a comma-separated string of their CURRENT live gmsh
    tags. This is the boundary where every id the user typed/selected gets
    converted to whatever gmsh tag is actually correct right now — doing it
    here (rather than trusting a tag captured earlier) is what keeps Boolean
    and Transform operations correct even if some unrelated deletion
    elsewhere in the model has since renumbered gmsh's tags."""
    from .data_model import ledger
    id_list = parse_tags(ids)
    tags = []
    for i in id_list:
        t = ledger.tag_of(i, dim)
        if t is None:
            logger.warn(f"Entity #{i} does not exist — skipped.")
        else:
            tags.append(t)
    return ",".join(str(t) for t in tags)


@command("boolean", "Geometry")
def boolean(op: str, obj_ids, tool_ids, rm_obj: bool = True, rm_tool: bool = True):
    """Boolean operation between surfaces. op is one of
    'union'|'intersect'|'difference'|'fragment'. obj_ids/tool_ids are the
    surface IDs shown in the '#' column of the geometry tables (stable —
    not raw gmsh tags), e.g. boolean('difference', '1', '2')."""
    if op not in _BOOL_OPS:
        logger.warn(f"Unknown boolean op '{op}' — expected one of {_BOOL_OPS}.")
        return None
    obj_s = _ids_to_live_tag_str(obj_ids, 2)
    tool_s = _ids_to_live_tag_str(tool_ids, 2)
    if not obj_s or not tool_s:
        logger.warn("Boolean op needs valid object and tool surfaces.")
        return None
    return _k().boolean_op(op, obj_s, tool_s, rm_obj=bool(rm_obj), rm_tool=bool(rm_tool))


def _transform(kind: str, dim: int, ids, copy: bool, **kw):
    tags_s = _ids_to_live_tag_str(ids, dim)
    if not tags_s:
        logger.warn("No valid entities to transform.")
        return None
    fn = getattr(_k(), kind)
    return fn(dim, tags_s, *kw.values(), copy=bool(copy),
              _exprs={k: str(v) for k, v in kw.items()} or None)


@command("translate", "Geometry")
def translate(dim: int, tags, dx, dy, copy: bool = False):
    """Translate entities of dimension `dim` (0/1/2) with the given tags by
    (dx, dy) [length-category expressions]. copy=True keeps the original."""
    dxv, dyv = _len(dx, "dx"), _len(dy, "dy")
    if dxv is None or dyv is None:
        return None
    return _transform("translate", int(dim), tags, copy, dx=dxv, dy=dyv)


@command("rotate", "Geometry")
def rotate(dim: int, tags, cx, cy, angle_deg, copy: bool = False):
    """Rotate entities of dimension `dim` about (cx, cy) by angle_deg
    degrees. copy=True keeps the original."""
    cxv, cyv, ang = _len(cx, "cx"), _len(cy, "cy"), _num(angle_deg)
    if None in (cxv, cyv, ang):
        return None
    return _transform("rotate", int(dim), tags, copy, cx=cxv, cy=cyv, angle=ang)


@command("dilate", "Geometry")
def dilate(dim: int, tags, cx, cy, sx, sy, copy: bool = False):
    """Scale entities of dimension `dim` about (cx, cy) by factors
    (sx, sy). copy=True keeps the original."""
    cxv, cyv, sxv, syv = _len(cx, "cx"), _len(cy, "cy"), _num(sx), _num(sy)
    if None in (cxv, cyv, sxv, syv):
        return None
    if sxv <= 0 or syv <= 0:
        logger.warn("Scale factors must be > 0")
        return None
    return _transform("dilate", int(dim), tags, copy, cx=cxv, cy=cyv, sx=sxv, sy=syv)


@command("clear_geometry", "Geometry")
def clear_geometry():
    """Remove every geometry entity and operation (kernel.reset())."""
    _k().reset()


# ──────────────────────────────────────────────────────────────────────────────
#  PARAMETER COMMANDS
# ──────────────────────────────────────────────────────────────────────────────
@command("set_parameter", "Parameters")
def set_parameter(name: str, expr, unit: Optional[str] = None):
    """Add or update a named parameter, exactly like the Parameters panel's
    Add/Update button: validates the name, checks dimensional consistency of
    `expr` against existing parameters, infers/validates the unit category,
    and triggers the same live-rebuild of dependent geometry on value
    change. If `unit` is omitted, a sensible default for the inferred
    category is used (or the existing unit, when updating)."""
    name = name.strip()
    expr = str(expr).strip()
    if not name:
        logger.warn("Parameter name required.")
        return False
    if not param_store.is_valid_name(name):
        logger.warn(f"Invalid parameter name: '{name}'")
        return False
    if not expr:
        logger.warn("Expression required.")
        return False

    existing_names = [p.name for p in param_store.all() if p.name != name]
    param_units = {p.name: p.unit for p in param_store.all() if p.name != name}
    ok, dim_err = check_dimensional_consistency(expr, param_units)
    if not ok:
        logger.warn(f"Dimensional error: {dim_err}")
        return False

    is_update = name in param_store.names()
    old = next((p for p in param_store.all() if p.name == name), None)

    inferred_cat = _infer_expr_category(expr, param_units)
    if unit is not None:
        final_unit = unit
    elif inferred_cat is not None:
        allowed = sorted(UNIT_CATEGORIES.get(inferred_cat, {"": 1.0}).keys(), key=str)
        cur = old.unit if old else None
        final_unit = cur if cur in allowed else _UNIT_DEFAULTS.get(inferred_cat, allowed[0] if allowed else "")
    else:
        final_unit = old.unit if old else "m"

    ns = param_store._ns()
    test_ns = {n: ns.get(n, 1.0) for n in existing_names}
    try:
        eval(expr, {"__builtins__": {}, "math": math, "pi": math.pi, **test_ns})
    except Exception as e:
        logger.warn(f"Expression error: {e}")
        return False

    if is_update:
        value_changed = (old.expr != expr or old.unit != final_unit)
        param_store.update(name, expr, final_unit)
        if value_changed and callable(param_store.changed_cb):
            param_store.changed_cb(value_change=True)
        logger.info(f"Updated param {name} = {expr} [{final_unit}]")
    else:
        param_store.add(Parameter(name, expr, final_unit))
        logger.info(f"Added param {name} = {expr} [{final_unit}]")
    return True


@command("delete_parameter", "Parameters")
def delete_parameter(name: str):
    """Delete a named parameter — cascades to delete any geometry that
    depends on it, exactly like the Parameters panel's Delete button."""
    if name not in param_store.names():
        logger.warn(f"No such parameter: '{name}'")
        return False
    if callable(param_store.changed_cb):
        param_store.changed_cb(deleted_name=name)
    param_store.remove(name)
    logger.info(f"Deleted param {name}")
    return True


# ──────────────────────────────────────────────────────────────────────────────
#  MESH COMMANDS (thin — kernel.generate_mesh already does the real work;
#  these exist to give the console the same default-filling convenience as
#  the Meshing panel). Cascade-clear / MainWindow bookkeeping around mesh
#  generation is registered separately as a bound command in main_window.py
#  under the same name — see MainWindow._register_console_commands().
# ──────────────────────────────────────────────────────────────────────────────
@command("add_local_mesh_size", "Meshing")
def add_local_mesh_size(dim: int, tags, size, radius=0.5):
    """Build a local-mesh-size entry {dim, tags, size, radius, size_expr,
    radius_expr} to pass into generate_mesh(local_sizes=[...]).
    dim: 0=points, 1=curves, 2=surfaces. size/radius accept a float or a
    length-category parameter name/expression, same as the Meshing panel's
    fields — generate_mesh() re-validates/re-normalizes them again, so
    passing the raw values through here is sufficient."""
    return dict(dim=int(dim), tags=parse_tags(tags), size=size, radius=radius)


# ──────────────────────────────────────────────────────────────────────────────
#  MATERIAL / NAMED SELECTION COMMANDS
# ──────────────────────────────────────────────────────────────────────────────
@command("set_material", "Materials")
def set_material(name: str, **props):
    """Create or update a material model — same rules as Material Modeling's
    Save Model button: E>0, rho>0, nu in [-1, 0.5], k/cp/alpha are
    unrestricted real numbers; every value may be a number or a parameter
    name/expression. Saving with a name that already exists on a different
    model UPDATES that model (merge-by-name), matching the GUI exactly.

    Pass property values as keyword args using the property key, and
    optionally a unit via '<key>_unit' (defaults to the property's standard
    SI unit otherwise):
        set_material("Steel", E="200e9", nu="0.3", rho="7850")
        set_material("Steel", E="200e9", E_unit="Pa")
    Properties not passed are left unset (new model) or unchanged (update)."""
    name = name.strip()
    if not name:
        logger.warn("Enter a model name.")
        return None

    prop_defs = {k: (label, cat, default_unit) for k, label, cat, default_unit in MaterialModel.PROPS}
    unknown = [k for k in props if not k.endswith("_unit") and k not in prop_defs]
    if unknown:
        logger.warn(f"Unknown material properties: {unknown}. Valid keys: {list(prop_defs)}")
        return None

    # Validate every provided value BEFORE mutating anything — same
    # fail-fast behaviour as the GUI's Save Model button. A key that is
    # simply absent from `props` means "leave this property unchanged"
    # (useful for scripted partial updates); an explicit empty string means
    # "clear this property", matching the GUI's "leave blank if not
    # applicable" convention.
    validated = {}
    for key, (label, cat, default_unit) in prop_defs.items():
        if key not in props:
            continue
        txt = str(props[key]).strip()
        unit = props.get(f"{key}_unit", default_unit)
        if not txt:
            validated[key] = ("", unit)   # explicit clear
            continue
        val = eval_param_checked(txt, None)
        if val is None:
            logger.warn(f"Property '{key}': cannot evaluate '{txt}'.")
            return None
        lo, hi, allow_neg = MaterialModel.PROP_LIMITS.get(key, (None, None, True))
        if not allow_neg and val <= 0:
            logger.warn(f"Property '{key}' must be > 0 (got {val}).")
            return None
        if lo is not None and val <= lo:
            logger.warn(f"Property '{key}' must be > {lo} (got {val}).")
            return None
        if hi is not None and val > hi:
            logger.warn(f"Property '{key}' must be ≤ {hi} (got {val}).")
            return None
        validated[key] = (txt, unit)

    existing = next((m for m in mat_store.all() if m.name == name), None)
    if existing is not None:
        m = existing
    else:
        m = MaterialModel(name)
        mat_store.add(m)
    m.name = name
    for key, (expr, unit) in validated.items():
        m.set_prop(key, expr, unit)
    logger.info(f"Saved material model '{name}'")
    return m.id


@command("delete_material", "Materials")
def delete_material(name_or_id):
    """Delete a material model by name or id — cascades to remove any
    assignment of it, same as Material Modeling's Delete button."""
    m = mat_store.by_id(name_or_id) if isinstance(name_or_id, int) else \
        next((mm for mm in mat_store.all() if mm.name == name_or_id), None)
    if m is None:
        logger.warn(f"No such material model: {name_or_id!r}")
        return False
    mat_store.remove(m.id)
    logger.info(f"Deleted material model '{m.name}'")
    return True


@command("create_named_selection", "Materials")
def create_named_selection(name: str, dim: int, ids):
    """Create a Named Selection (gmsh physical group) from the given
    entities — the scripted equivalent of the Named Selections panel's
    Create button (which instead reads whatever is currently selected in
    the Inspector). dim: 0=points, 1=curves, 2=surfaces. ids are the stable
    entity IDs shown in the '#' column of the geometry tables (not raw gmsh
    tags — those get resolved fresh every time the group is applied, so the
    selection survives later, unrelated geometry edits). ids may be
    "1,2,3" or [1,2,3]."""
    name = name.strip()
    if not name:
        logger.warn("Enter a name for the named selection.")
        return None
    id_list = parse_tags(ids)
    if not id_list:
        logger.warn("No entities given.")
        return None
    ns = NamedSelection(name, int(dim), [], entity_uids=id_list)
    named_sel_store.add(ns)
    named_sel_store.apply_to_gmsh()
    if not ns.tags:
        logger.warn(f"Named selection '{name}' created but no member entities resolved — check the IDs.")
    logger.info(f"Created named selection '{name}' dim={dim} entities={id_list}")
    return ns.id


@command("delete_named_selection", "Materials")
def delete_named_selection(ns_id: int):
    """Delete a named selection by id — cascades to remove any material
    assignment on it, same as the Named Selections panel's Delete button."""
    ns = named_sel_store.get(int(ns_id))
    if ns is None:
        logger.warn(f"No such named selection: #{ns_id}")
        return False
    mat_assign_store.remove_by_ns(ns.id)
    named_sel_store.remove(ns.id)
    logger.info(f"Removed named selection #{ns_id}")
    return True


@command("assign_material", "Materials")
def assign_material(ns_id: int, material_name_or_id):
    """Assign a material model to a named selection (physical group), same
    as Material Assignment's Assign button. Like the GUI (whose dropdown
    only lists unassigned groups), this refuses if the group already has an
    assignment — call delete_material_assignment(ns_id) first to reassign."""
    ns = named_sel_store.get(int(ns_id))
    if ns is None:
        logger.warn(f"No such named selection: #{ns_id}")
        return None
    if mat_assign_store.is_assigned(ns.id):
        logger.warn(f"Named selection #{ns_id} already has a material assigned "
                     f"— delete the existing assignment first.")
        return None
    m = mat_store.by_id(material_name_or_id) if isinstance(material_name_or_id, int) else \
        next((mm for mm in mat_store.all() if mm.name == material_name_or_id), None)
    if m is None:
        logger.warn(f"No such material model: {material_name_or_id!r}")
        return None
    mat_assign_store.add(MaterialAssignment(ns.id, m.id))
    logger.info(f"Assigned material '{m.name}' to group #{ns.id}")
    return True


@command("delete_material_assignment", "Materials")
def delete_material_assignment(ns_id: int):
    """Remove the material assignment on named selection ns_id, same as
    selecting it in Material Assignment's table and clicking Delete Selected."""
    ns_id = int(ns_id)
    a = next((x for x in mat_assign_store.all() if x.ns_id == ns_id), None)
    if a is None:
        logger.warn(f"Named selection #{ns_id} has no material assignment.")
        return False
    mat_assign_store.remove(a.id)
    logger.info(f"Removed material assignment from group #{ns_id}")
    return True


# ──────────────────────────────────────────────────────────────────────────────
#  PHYSICS COMMANDS  (study management + BC/load/IC entry)
#
#  Design note: the GUI has SEPARATE panel classes for Stationary vs
#  Transient studies (_StationarySolidPanel / _TransientSolidPanel, etc.),
#  but for most BC/load kinds the only real difference is that the
#  transient variant's dict also carries amp_expr/t_start/t_end. Where the
#  target list (bcs vs loads) and field names are identical between the two
#  variants, ONE command here serves both — passing amp/t_start/t_end (or
#  not) produces the same dict shape the corresponding panel would have
#  produced. Where stationary and transient genuinely diverge (different
#  target list, different field names, e.g. heat_flux or init_temp), that
#  divergence is preserved exactly and documented in the docstring — this
#  was verified line-by-line against panels_physics.py, not assumed.
# ──────────────────────────────────────────────────────────────────────────────
def _study(study_id) -> Optional[Study]:
    s = study_store.by_id(int(study_id))
    if s is None:
        logger.warn(f"No such study: #{study_id}")
    return s


def _require_group(ns_id, label="physical group"):
    if ns_id is None:
        logger.warn(f"Select a {label} first.")
        return False
    return True


def _require_curve_chain(ns_id):
    """Distributed loads interpolate q1->q2 along arc length in a single
    direction of travel, so the target curve group must be one connected,
    non-branching path (an open chain or a closed loop) — not several
    disjoint curves, and not a branch point where 3+ curves meet. Blocks
    the add outright (with a console warning explaining why) rather than
    silently falling back to some best-effort ordering, since a wrong
    silent guess here means a wrong load distribution in the results."""
    ns = named_sel_store.get(ns_id)
    if ns is None:
        logger.warn(f"No such physical group: #{ns_id}")
        return False
    if ns.dim != 1:
        logger.warn(f"'{ns.name}' is not a curve group — distributed loads need a curve group.")
        return False
    if not ns.tags:
        logger.warn(f"'{ns.name}' currently has no curves.")
        return False
    from .kernel import kernel
    info = kernel.curve_group_chain_info(ns.tags)
    if not info.get('ok'):
        logger.warn(f"Can't add a distributed load on '{ns.name}': {info.get('reason','invalid curve group.')}")
        return False
    return True


def _time_fields(amp, t_start, t_end) -> dict:
    """Build the amp_expr/t_start/t_end trio exactly as the transient panels
    do, only when at least one was given (mirrors: stationary panels simply
    don't have these widgets at all)."""
    if amp is None and t_start is None and t_end is None:
        return {}
    return dict(amp_expr=str(amp) if amp is not None else "1",
                t_start=str(t_start) if t_start is not None else "0",
                t_end=str(t_end) if t_end is not None else "inf")


def create_study(physics: str, time_type: str):
    """Placeholder — real implementation is registered by
    MainWindow._register_console_commands() once a mesh exists to validate
    against. Calling this directly (without a running app) will fail."""
    logger.warn("No active window — create_study() must be called from a running app.")
    return None


@command("remove_study", "Physics")
def remove_study(study_id: int):
    """Delete a study, same as clicking its ✕ in the Studies table."""
    s = _study(study_id)
    if s is None:
        return False
    study_store.remove(s.id)
    logger.info(f"Removed {s.label}")
    return True


@command("move_study", "Physics")
def move_study(study_id: int, direction: str):
    """Reorder a study up or down one position, same as the Studies panel's
    Move Up/Move Down buttons. direction: 'up' or 'down'."""
    s = _study(study_id)
    if s is None:
        return False
    studies = study_store.all()  # already sorted by .order
    idx = next((i for i, x in enumerate(studies) if x.id == s.id), None)
    if direction == "up":
        if idx is None or idx == 0:
            return False
        other = studies[idx - 1]
    elif direction == "down":
        if idx is None or idx >= len(studies) - 1:
            return False
        other = studies[idx + 1]
    else:
        logger.warn("direction must be 'up' or 'down'")
        return False
    s.order, other.order = other.order, s.order
    study_store.reorder()
    return True


# ── Solid Mechanics — BCs & Loads (stationary + transient unified) ─────────
@command("add_displacement_bc", "Physics")
def add_displacement_bc(study_id, ns_id,
                         fix_x: bool = True, ux=0.0, ux_unit: str = "m",
                         fix_y: bool = True, uy=0.0, uy_unit: str = "m",
                         fix_z: bool = False, rz=0.0, rz_unit: str = "rad",
                         amp=None, t_start=None, t_end=None):
    """Add a Solid Mechanics displacement BC on a point/curve group — same
    as the Boundary Conditions tab's Add Displacement BC button (stationary
    or transient study; pass amp/t_start/t_end for a time-varying
    prescription, matching the Transient panel's extra fields)."""
    s = _study(study_id)
    if s is None:
        return None
    if not _require_group(ns_id):
        return None
    if not any([fix_x, fix_y, fix_z]):
        logger.warn("Check at least one DOF.")
        return None
    entry = dict(kind="disp", ns_id=int(ns_id),
                 fix_x=bool(fix_x), ux_expr=str(ux), ux_unit=ux_unit,
                 fix_y=bool(fix_y), uy_expr=str(uy), uy_unit=uy_unit,
                 fix_z=bool(fix_z), rz_expr=str(rz), rz_unit=rz_unit,
                 **_time_fields(amp, t_start, t_end))
    s.bcs.append(entry)
    logger.info(f"Added displacement BC to {s.label}")
    return len(s.bcs) - 1


@command("add_point_force", "Physics")
def add_point_force(study_id, ns_id, fx=0.0, fx_unit: str = "N",
                     fy=-1000.0, fy_unit: str = "N",
                     mz=0.0, mz_unit: str = "N·m",
                     amp=None, t_start=None, t_end=None):
    """Add a concentrated point force/moment on a point group — same as
    Loads ▸ Add Point Force / Moment. Mz applies only to beam meshes."""
    s = _study(study_id)
    if s is None:
        return None
    if not _require_group(ns_id):
        return None
    entry = dict(kind="force", ns_id=int(ns_id),
                 fx_expr=str(fx), fx_unit=fx_unit,
                 fy_expr=str(fy), fy_unit=fy_unit,
                 mz_expr=str(mz), mz_unit=mz_unit,
                 **_time_fields(amp, t_start, t_end))
    s.loads.append(entry)
    logger.info(f"Added point force/moment to {s.label}")
    return len(s.loads) - 1


@command("add_distributed_moment", "Physics")
def add_distributed_moment(study_id, ns_id, mz=0.0, mz_unit: str = "N·m/m",
                            amp=None, t_start=None, t_end=None):
    """Add a distributed moment along a beam curve — same as Loads ▸ Add
    Distributed Moment."""
    s = _study(study_id)
    if s is None:
        return None
    if not _require_group(ns_id):
        return None
    entry = dict(kind="moment_dist", ns_id=int(ns_id),
                 mz_expr=str(mz), mz_unit=mz_unit,
                 **_time_fields(amp, t_start, t_end))
    s.loads.append(entry)
    logger.info(f"Added distributed moment to {s.label}")
    return len(s.loads) - 1


@command("add_distributed_load", "Physics")
def add_distributed_load(study_id, ns_id, q1x=0.0, q1x_unit: str = "N/m",
                          q1y=-1000.0, q1y_unit: str = "N/m",
                          q2x=0.0, q2x_unit: str = "N/m",
                          q2y=-1000.0, q2y_unit: str = "N/m",
                          csys: str = "Global",
                          amp=None, t_start=None, t_end=None):
    """Add a linearly-varying distributed load along a curve — same as
    Loads ▸ Add Distributed Load. csys: 'Global' or 'Local'
    (X=tangent, Y=normal). Each of the 4 components has its own unit field,
    matching the GUI's 4 independent unit combos."""
    s = _study(study_id)
    if s is None:
        return None
    if not _require_group(ns_id):
        return None
    if not _require_curve_chain(ns_id):
        return None
    if csys not in ("Global", "Local"):
        logger.warn("csys must be 'Global' or 'Local'")
        return None
    entry = dict(kind="dist_load", ns_id=int(ns_id), csys=csys,
                 q1x_expr=str(q1x), q1x_unit=q1x_unit, q1y_expr=str(q1y), q1y_unit=q1y_unit,
                 q2x_expr=str(q2x), q2x_unit=q2x_unit, q2y_expr=str(q2y), q2y_unit=q2y_unit,
                 **_time_fields(amp, t_start, t_end))
    s.loads.append(entry)
    logger.info(f"Added distributed load to {s.label}")
    return len(s.loads) - 1


@command("set_initial_disp_vel", "Physics")
def set_initial_disp_vel(study_id, ux0=0.0, uy0=0.0, vx0=0.0, vy0=0.0,
                          ux0_unit: str = "m", uy0_unit: str = "m",
                          vx0_unit: str = "m/s", vy0_unit: str = "m/s"):
    """Set the Transient Solid Mechanics study's uniform initial
    displacement/velocity field — same as Initial Conditions ▸ Apply Initial
    Conditions. Replaces any previous 'disp_vel' entry (only one allowed)."""
    s = _study(study_id)
    if s is None:
        return None
    s.ics = [ic for ic in getattr(s, "ics", []) if ic.get("kind") != "disp_vel"]
    s.ics.insert(0, dict(kind="disp_vel",
                          ux0_expr=str(ux0), ux0_unit=ux0_unit,
                          uy0_expr=str(uy0), uy0_unit=uy0_unit,
                          vx0_expr=str(vx0), vx0_unit=vx0_unit,
                          vy0_expr=str(vy0), vy0_unit=vy0_unit))
    logger.info(f"Set initial displacement/velocity for {s.label}")
    return True


# ── Heat Transfer — BCs & Loads ─────────────────────────────────────────────
@command("set_global_initial_temperature", "Physics")
def set_global_initial_temperature(study_id, T, T_unit: str = "K"):
    """Set the Stationary Heat Transfer study's global initial/ambient
    temperature — same as Initial Temp ▸ Set Global Initial Temperature.
    Mandatory for the solver. Stored in bcs (not ics) — this matches the
    Stationary Thermal panel exactly; the Transient Thermal panel's
    equivalent is set_initial_temperature(), which stores in ics with
    different field names (T0, not T) — the two are not interchangeable,
    matching the underlying app."""
    s = _study(study_id)
    if s is None:
        return None
    s.bcs = [bc for bc in s.bcs if bc.get("kind") != "init_temp"]
    s.bcs.insert(0, dict(kind="init_temp", T_expr=str(T), T_unit=T_unit))
    logger.info(f"Set global initial temperature for {s.label}")
    return True


@command("set_initial_temperature", "Physics")
def set_initial_temperature(study_id, T0, T0_unit: str = "K"):
    """Set the Transient Heat Transfer study's initial temperature — same
    as Initial Conditions ▸ Set Initial Temperature. Mandatory for the
    solver. Stored in ics (not bcs), field name T0 — see
    set_global_initial_temperature() for the Stationary equivalent."""
    s = _study(study_id)
    if s is None:
        return None
    s.ics = [ic for ic in getattr(s, "ics", [])
             if ic.get("kind") not in ("init_temp", "time_settings")]
    s.ics.insert(0, dict(kind="init_temp", T0_expr=str(T0), T0_unit=T0_unit))
    logger.info(f"Set initial temperature for {s.label}")
    return True


@command("add_prescribed_temperature", "Physics")
def add_prescribed_temperature(study_id, ns_id, T=300.0, T_unit: str = "K",
                                amp=None, t_start=None, t_end=None):
    """Add a prescribed-temperature (Dirichlet) BC on a point/curve group —
    same as Boundary Conditions ▸ Add Prescribed Temperature (stationary or
    transient — pass amp/t_start/t_end for T(t) = T · amp(t))."""
    s = _study(study_id)
    if s is None:
        return None
    if not _require_group(ns_id):
        return None
    entry = dict(kind="temp_bc", ns_id=int(ns_id), T_expr=str(T), T_unit=T_unit,
                 **_time_fields(amp, t_start, t_end))
    s.bcs.append(entry)
    logger.info(f"Added prescribed temperature to {s.label}")
    return len(s.bcs) - 1


@command("add_convection_bc", "Physics")
def add_convection_bc(study_id, ns_id, h, h_unit: str = "W/(m²·K)",
                       *, Tinf, Tinf_unit: str = "K", amp=None):
    """Add a convection (Robin) BC — q = h·(T − T∞) — on a curve group,
    same as Boundary Conditions ▸ Add Convection BC. Pass `amp` for the
    Transient panel's time-varying multiplier. NOTE: unlike the other
    transient BCs/loads, convection has no t_start/t_end in the underlying
    app (no such fields exist in its Transient panel) — only amp_expr is
    added when amp is given."""
    s = _study(study_id)
    if s is None:
        return None
    if not _require_group(ns_id):
        return None
    entry = dict(kind="convection", ns_id=int(ns_id),
                 h_expr=str(h), h_unit=h_unit,
                 Tinf_expr=str(Tinf), Tinf_unit=Tinf_unit)
    if amp is not None:
        entry["amp_expr"] = str(amp)
    s.bcs.append(entry)
    logger.info(f"Added convection BC to {s.label}")
    return len(s.bcs) - 1


@command("add_radiation_bc", "Physics")
def add_radiation_bc(study_id, ns_id, emissivity: float = 0.9,
                      Tsurr=293.15, Tsurr_unit: str = "K"):
    """Add a Stefan-Boltzmann radiation BC on a curve group (Transient Heat
    Transfer only) — same as Boundary Conditions ▸ Add Radiation BC. Stored
    for future solver support (not yet assembled), matching the GUI's own
    note. emissivity must be in (0, 1]."""
    s = _study(study_id)
    if s is None:
        return None
    if not _require_group(ns_id):
        return None
    try:
        eps = float(emissivity)
        if not (0 < eps <= 1):
            raise ValueError
    except (TypeError, ValueError):
        logger.warn("Emissivity must be a number in (0, 1].")
        return None
    s.bcs.append(dict(kind="radiation", ns_id=int(ns_id), emissivity=eps,
                       Tsurr_expr=str(Tsurr), Tsurr_unit=Tsurr_unit))
    logger.info(f"Added radiation BC to {s.label}")
    return len(s.bcs) - 1


@command("add_heat_flux", "Physics")
def add_heat_flux(study_id, ns_id, q=0.0, q_unit: str = "W/m²",
                   amp=None, t_start=None, t_end=None):
    """Add a heat flux (Neumann) BC on a curve group — same as Loads ▸ Add
    Heat Flux. Positive = into domain. NOTE (matches the underlying app
    exactly): a STATIONARY study stores this in bcs; passing amp/t_start/
    t_end (i.e. a TRANSIENT study) stores it in loads instead — this isn't
    an inconsistency introduced here, it mirrors where each panel puts it."""
    s = _study(study_id)
    if s is None:
        return None
    if not _require_group(ns_id):
        return None
    time_fields = _time_fields(amp, t_start, t_end)
    entry = dict(kind="heat_flux", ns_id=int(ns_id),
                 q_expr=str(q), q_unit=q_unit, **time_fields)
    target = s.loads if time_fields else s.bcs
    target.append(entry)
    logger.info(f"Added heat flux to {s.label}")
    return len(target) - 1


@command("add_heat_source", "Physics")
def add_heat_source(study_id, ns_id, Q=0.0, Q_unit: str = "W/m³",
                     amp="1", t_start="0", t_end="inf"):
    """Add a volumetric heat source on a surface group (Transient Heat
    Transfer only) — same as Loads ▸ Add Heat Source."""
    s = _study(study_id)
    if s is None:
        return None
    if not _require_group(ns_id):
        return None
    s.loads.append(dict(kind="heat_source", ns_id=int(ns_id),
                         Q_expr=str(Q), Q_unit=Q_unit,
                         amp_expr=str(amp), t_start=str(t_start), t_end=str(t_end)))
    logger.info(f"Added heat source to {s.label}")
    return len(s.loads) - 1


@command("delete_bc_or_load", "Physics")
def delete_bc_or_load(study_id, category: str, index: int):
    """Delete one entry by position — same as clicking ✕ in the Applied
    tab's table. category: 'bc', 'load', or 'ic'. index: 0-based position
    within that list (see a study's applied entries via
    list_bcs_and_loads())."""
    s = _study(study_id)
    if s is None:
        return False
    lst = {"bc": s.bcs, "load": s.loads, "ic": getattr(s, "ics", [])}.get(category)
    if lst is None:
        logger.warn("category must be 'bc', 'load', or 'ic'")
        return False
    if not (0 <= index < len(lst)):
        logger.warn(f"No entry at {category}[{index}] — study has {len(lst)}.")
        return False
    lst.pop(index)
    logger.info(f"Removed {category}[{index}] from {s.label}")
    return True


@command("list_bcs_and_loads", "Physics")
def list_bcs_and_loads(study_id):
    """Return {'ics': [...], 'bcs': [...], 'loads': [...]} for a study —
    the scripted equivalent of reading the Applied tab's table, useful for
    finding the index to pass to delete_bc_or_load()."""
    s = _study(study_id)
    if s is None:
        return None
    return dict(ics=list(getattr(s, "ics", [])), bcs=list(s.bcs), loads=list(s.loads))


# ── Solve panel: time settings & cross-study coupling ──────────────────────
@command("set_time_settings", "Solve")
def set_time_settings(study_id, t_start, t_end, dt, save_every,
                       t_start_unit: str = "s", t_end_unit: str = "s",
                       dt_unit: str = "s", save_unit: str = "s",
                       newmark_beta=0.25, newmark_gamma=0.5,
                       rayleigh_alpha=0.0, rayleigh_beta=0.0,
                       mass_form: str = "Consistent", theta=0.5):
    """Set a Transient study's time-domain/integration settings — same as
    the Solve panel's per-study Time Settings ▸ Apply Time Settings button.
    Required before solve() will run a transient study. Solid Mechanics
    studies use newmark_beta/newmark_gamma/rayleigh_alpha/rayleigh_beta/
    mass_form ('Consistent'|'Lumped (HRZ)'); Heat Transfer studies use theta
    (0.5=Crank-Nicolson, 1.0=Backward Euler). t_start/t_end/dt/
    save_every are REQUIRED — there are no physics-dependent fallbacks."""
    s = _study(study_id)
    if s is None:
        return None
    is_solid = (s.physics == "Solid Mechanics")
    s.ics = [ic for ic in getattr(s, "ics", []) if ic.get("kind") != "time_settings"]
    entry = dict(kind="time_settings",
                 t_start=str(t_start), t_start_unit=t_start_unit,
                 t_end=str(t_end), t_end_unit=t_end_unit,
                 dt=str(dt), dt_unit=dt_unit,
                 save_every=str(save_every), save_unit=save_unit)
    if is_solid:
        entry.update(newmark_beta=str(newmark_beta), newmark_gamma=str(newmark_gamma),
                      rayleigh_alpha=str(rayleigh_alpha), rayleigh_beta=str(rayleigh_beta),
                      mass_form=mass_form)
    else:
        entry.update(theta=str(theta))
    s.ics.append(entry)
    logger.info(f"Time settings saved for '{s.label}'.")
    return True


@command("set_coupling", "Solve")
def set_coupling(study_id, parent_study_id, T0, T0_unit: str = "K"):
    """Link a study to a cross-study coupling source — same as the Solve
    panel's Coupling ▸ Set/Update Coupling button. A Solid Mechanics study
    pulls a 'thermal_strain' load (ε=α·(T−T_ref)) from a Heat Transfer study
    above it; a Heat Transfer study pulls a 'thermoelastic' load from a
    Solid Mechanics study above it with the SAME time_type (a stationary
    pairing is accepted but always contributes zero heat — matches the GUI
    exactly). `parent_study_id` must be one of the ids returned by
    valid_coupling_parents(study_id)."""
    s = _study(study_id)
    if s is None:
        return None
    is_solid = (s.physics == "Solid Mechanics")
    parent_physics = "Heat Transfer" if is_solid else "Solid Mechanics"
    parent = study_store.by_id(int(parent_study_id))
    if parent is None or parent.physics != parent_physics or not (parent.order < s.order):
        logger.warn(f"No eligible {parent_physics} study above '{s.label}' with id {parent_study_id}.")
        return None
    if not is_solid and parent.time_type != s.time_type:
        logger.warn(f"Source study time type ({parent.time_type}) must match "
                    f"'{s.label}' ({s.time_type}) for a Heat Transfer coupling.")
        return None
    kind = "thermal_strain" if is_solid else "thermoelastic"
    s.loads = [ld for ld in s.loads if ld.get("kind") != kind]
    entry = dict(kind=kind, parent_study_id=parent.id)
    if is_solid:
        entry.update(T_ref_expr=str(T0), T_ref_unit=T0_unit)
    else:
        entry.update(T0_expr=str(T0), T0_unit=T0_unit)
    s.loads.append(entry)
    logger.info(f"Set coupling on '{s.label}' ← '{parent.label}'")
    return True


@command("clear_coupling", "Solve")
def clear_coupling(study_id):
    """Remove a study's cross-study coupling load, same as the Solve
    panel's Remove Coupling button."""
    s = _study(study_id)
    if s is None:
        return False
    kind = "thermal_strain" if s.physics == "Solid Mechanics" else "thermoelastic"
    before = len(s.loads)
    s.loads = [ld for ld in s.loads if ld.get("kind") != kind]
    logger.info(f"Cleared coupling on '{s.label}'")
    return len(s.loads) != before


@command("valid_coupling_parents", "Solve")
def valid_coupling_parents(study_id):
    """List the study ids eligible as a coupling source for `study_id` —
    use one of these with set_coupling()."""
    s = _study(study_id)
    if s is None:
        return None
    parent_physics = "Heat Transfer" if s.physics == "Solid Mechanics" else "Solid Mechanics"
    parents = study_store.valid_coupling_parents(s, parent_physics)
    if s.physics != "Solid Mechanics":
        parents = [p for p in parents if p.time_type == s.time_type]
    return [p.id for p in parents]