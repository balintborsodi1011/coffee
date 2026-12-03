"""
data_model.py — Logger, history ledger, unit system, parameter / material / study stores.
"""

import gmsh

_STUDY_ICONS = {"Solid Mechanics": "🔩", "Heat Transfer": "🌡"}
_TIME_ICONS  = {"Stationary": "⏸", "Transient": "▶", "Eigenfrequency": "〜", "Linear Buckling": "⚠"}

import math, re
from typing import Optional, List, Dict, Tuple
from PySide6.QtCore import Signal, QObject

class ConsoleLogger(QObject):
    log_signal=Signal(str,str)
    def info (self,m): self.log_signal.emit(str(m),"#9acd9a")
    def warn (self,m): self.log_signal.emit(f"⚠  {m}","#e0b040")
    def error(self,m): self.log_signal.emit(f"✖  {m}","#d9534f")
    def cmd  (self,m): self.log_signal.emit(f"»  {m}","#88aaff")

logger=ConsoleLogger()

# ──────────────────────────────────────────────────────────────────────────────
#  HISTORY LEDGER
# ──────────────────────────────────────────────────────────────────────────────
class HistoryEntry:
    _counter=0
    def __init__(self,kind,label,inputs,outputs,params,input_uids=None):
        HistoryEntry._counter+=1
        self.uid=HistoryEntry._counter; self.kind=kind; self.label=label
        self.inputs=list(inputs); self.outputs=list(outputs); self.params=dict(params)
        # input_uids: UIDs of entries this one directly depends on.
        # UID-based links prevent false cascades when gmsh reuses tag numbers.
        self.input_uids: List[int] = list(input_uids) if input_uids else []
    def __repr__(self): return f"<Entry #{self.uid} {self.kind}: {self.label}>"

class HistoryLedger:
    ledger_changed=None
    def __init__(self): self._entries=[]
    def record(self,e):
        self._entries.append(e)
        if callable(self.ledger_changed): self.ledger_changed()
    def all(self): return list(self._entries)
    def by_kind(self,*kinds): return [e for e in self._entries if e.kind in kinds]
    def entry_by_uid(self,uid):
        for e in self._entries:
            if e.uid==uid: return e
        return None
    def producers_of(self, dimtags):
        """Return UIDs of entries whose outputs overlap with dimtags."""
        dt_set=set(tuple(d) for d in dimtags)
        return [e.uid for e in self._entries if dt_set & set(tuple(x) for x in e.outputs)]

    def tag_of(self, uid, dim=None):
        """Resolve a stable entry UID (the '#' shown in the geometry tables)
        to its CURRENT live gmsh tag. This is the single source of truth for
        entity identity: gmsh tags are reassigned/compacted by OCC every time
        rebuild_from_ledger() runs (e.g. after any delete elsewhere in the
        model), but an entry's `.outputs` is kept up to date in place after
        every rebuild — so this always reflects what's live right now.
        Returns None if the entry doesn't exist or has no output of `dim`."""
        if uid is None: return None
        e = self.entry_by_uid(uid)
        if e is None: return None
        for d, t in e.outputs:
            if dim is None or d == dim:
                return t
        return None

    def tags_of(self, uids, dim=None):
        """Resolve a list of UIDs to live tags, silently skipping any that
        no longer resolve (e.g. the referenced entity was deleted)."""
        out = []
        for u in uids:
            t = self.tag_of(u, dim)
            if t is not None: out.append(t)
        return out

    def uid_of_tag(self, dim, tag):
        """Reverse lookup: which entry currently owns live entity (dim,tag)?
        Used to translate a raw canvas/Inspector pick (which is necessarily a
        live gmsh tag) back into the stable UID that should be stored/shown,
        so what the user sees and types always matches the table's '#' column."""
        for e in self._entries:
            if (dim, tag) in e.outputs:
                return e.uid
        return None
    def _owner_group(self, uid):
        """Return the atomic owner+children group `uid` belongs to (including
        uid itself). Boolean results, rectangles/disks, and copy-transforms
        each mint one lightweight child ledger entry per boundary point/edge
        they produce (see OCCKernel._register_children) so every sub-entity
        has its own UID — but you can't delete just one edge of a CAD
        primitive without rebuilding the whole thing, so they're always
        treated as a single all-or-nothing deletion unit."""
        entry = self.entry_by_uid(uid)
        if entry is None: return {uid}
        owner_uid = entry.params.get('owner_uid')
        root = owner_uid if owner_uid is not None else uid
        group = {root}
        group.update(e.uid for e in self._entries if e.params.get('owner_uid') == root)
        return group

    def dependents_of(self,uid):
        """Return UIDs of all entries that transitively depend on uid.
        Uses input_uids (UID links) when available; dimtag-overlap as fallback.
        Also expands uid to its full owner/child group first (see
        _owner_group) — deleting one boundary point/edge of a composite shape
        deletes the whole shape, and deleting the shape deletes all of its
        boundary points/edges — so nothing is ever left half-deleted with
        dangling ledger rows."""
        seed = self._owner_group(uid)
        frontier=set(seed); all_deps=set()
        while frontier:
            # Collect dimtags produced by frontier (for fallback)
            produced=set()
            for e in self._entries:
                if e.uid in frontier:
                    produced.update(tuple(x) for x in e.outputs)
            next_f=set()
            for e in self._entries:
                if e.uid in all_deps or e.uid in frontier: continue
                if e.input_uids:
                    if any(u in frontier for u in e.input_uids): next_f.add(e.uid)
                else:
                    if produced and any(tuple(x) in produced for x in e.inputs): next_f.add(e.uid)
            # Any newly-discovered dependent brings its OWN owner-group along
            # too — e.g. if a boolean gets swept in because one of its inputs
            # was deleted, the boolean's own boundary points/edges (its
            # children) must be deleted with it, not left as ledger garbage
            # pointing at whatever entity later happens to reuse their tag.
            expanded=set()
            for u in next_f:
                expanded.update(self._owner_group(u))
            all_deps.update(frontier); frontier=expanded-all_deps
        all_deps.update(seed)
        all_deps.discard(uid)
        return [e.uid for e in self._entries if e.uid in all_deps]
    def remove_entries(self,uids):
        self._entries=[e for e in self._entries if e.uid not in uids]
        if callable(self.ledger_changed): self.ledger_changed()
    def clear(self):
        self._entries=[]; HistoryEntry._counter=0
        if callable(self.ledger_changed): self.ledger_changed()

ledger=HistoryLedger()

# ──────────────────────────────────────────────────────────────────────────────
#  PARAMETER STORE  (COMSOL-style named parameters with units)
# ──────────────────────────────────────────────────────────────────────────────
# Supported unit categories and their SI multipliers
UNIT_CATEGORIES = {
    "length": {
        "m":1.0,"mm":1e-3,"cm":1e-2,"km":1e3,"in":0.0254,"ft":0.3048,
        "μm":1e-6,"nm":1e-9,
    },
    "pressure": {
        "Pa":1.0,"kPa":1e3,"MPa":1e6,"GPa":1e9,"psi":6894.76,"ksi":6894760.0,
    },
    "density": {
        "kg/m³":1.0,"kg/m3":1.0,"g/cm³":1000.0,"g/cm3":1000.0,"lb/in³":27679.9,
    },
    "thermal_cond": {
        "W/(m·K)":1.0,"W/(m*K)":1.0,"W/mK":1.0,
    },
    "specific_heat": {
        "J/(kg·K)":1.0,"J/(kg*K)":1.0,"J/kgK":1.0,
    },
    "force": {
        "N":1.0,"kN":1e3,"MN":1e6,"lbf":4.44822,"kip":4448.22,
    },
    "distributed_load": {
        "N/m":1.0,"kN/m":1e3,"MN/m":1e6,"N/mm":1e3,"lbf/ft":14.5939,
    },
    "temperature": {
        "K":1.0,"°C":1.0,"C":1.0,
    },
    "heat_flux": {
        "W/m²":1.0,"W/m2":1.0,"kW/m²":1e3,"kW/m2":1e3,
        "W/cm²":1e4,"W/cm2":1e4,
    },
    "heat_transfer_coeff": {
        "W/(m²·K)":1.0,"W/(m2·K)":1.0,"W/(m²K)":1.0,"W/m²K":1.0,
        "W/(m2K)":1.0,"kW/(m²·K)":1e3,
    },
    "dimensionless": {
        "":1.0,"1":1.0,"-":1.0,
    },
    "thermal_expansion": {
        "1/K":1.0,"1/°C":1.0,"µm/m/K":1e-6,"ppm/K":1e-6,
    },
    "angle": {
        "deg":math.pi/180,"rad":1.0,"°":math.pi/180,
    },
    # NOTE: 'displacement' was a duplicate of 'length'; merged into 'length'.
    # Cross-sectional area  [m²]
    "area": {
        "m²":1.0,"m^2":1.0,"mm²":1e-6,"mm^2":1e-6,
        "cm²":1e-4,"cm^2":1e-4,"in²":6.4516e-4,"in^2":6.4516e-4,
        "ft²":9.2903e-2,"ft^2":9.2903e-2,
    },
    # Second moment of area  [m⁴]
    "second_moment": {
        "m⁴":1.0,"m^4":1.0,"mm⁴":1e-12,"mm^4":1e-12,
        "cm⁴":1e-8,"cm^4":1e-8,"in⁴":4.16231e-7,"in^4":4.16231e-7,
    },
    # Velocity  [m/s]
    "velocity": {
        "m/s":1.0,"mm/s":1e-3,"cm/s":1e-2,"km/s":1e3,"in/s":0.0254,"ft/s":0.3048,
    },
    # Stiffness (spring coefficient) [N/m]
    "stiffness": {
        "N/m":1.0,"kN/m":1e3,"MN/m":1e6,"N/mm":1e3,"lbf/in":175.127,
    },
    # Damping coefficient [N·s/m]
    "damping": {
        "N·s/m":1.0,"N*s/m":1.0,"N·s/mm":1e3,"kN·s/m":1e3,
    },
    # Mass [kg]
    "mass": {
        "kg":1.0,"g":1e-3,"mg":1e-6,"lb":0.453592,"slug":14.5939,
    },
    # Mass moment of inertia [kg·m²]
    "mass_moment": {
        "kg·m²":1.0,"kg*m²":1.0,"kg·m2":1.0,"g·cm²":1e-7,
        "lb·in²":2.926e-4,"lb·ft²":0.042140,
    },
    # Angular velocity / frequency  [rad/s]
    "angular_velocity": {
        "rad/s":1.0,"1/s":1.0,"rpm":math.pi/30,"Hz":2*math.pi,
        "kHz":2000*math.pi,"deg/s":math.pi/180,
    },
    # Time  [s]
    "time": {
        "s":1.0,"ms":1e-3,"μs":1e-6,"min":60.0,"h":3600.0,
    },
    # Frequency  [Hz = 1/s]  — kept separate from angular_velocity for clarity
    "frequency": {
        "Hz":1.0,"kHz":1e3,"MHz":1e6,"rpm":1/60,
    },
    # Moment / torque  [N·m]
    "moment": {
        "N·m":1.0,"N*m":1.0,"kN·m":1e3,"kN*m":1e3,
        "N·mm":1e-3,"N*mm":1e-3,"lbf·in":0.112985,"lbf·ft":1.35582,
    },
    # Distributed moment per unit length  [N·m/m = N]
    "moment_per_length": {
        "N·m/m":1.0,"N*m/m":1.0,"kN·m/m":1e3,"N·mm/mm":1.0,
        "N·m/mm":1e3,"lbf·in/in":4.44822,
    },
    # Volumetric heat generation  [W/m³]
    "heat_generation": {
        "W/m³":1.0,"W/m3":1.0,"kW/m³":1e3,"kW/m3":1e3,
        "MW/m³":1e6,"W/cm³":1e6,"W/cm3":1e6,
    },
}
# Flat lookup: unit_string → (category, multiplier)
UNIT_LOOKUP: Dict[str,Tuple[str,float]] = {}
for _cat, _units in UNIT_CATEGORIES.items():
    for _u, _m in _units.items():
        UNIT_LOOKUP[_u] = (_cat, _m)

LENGTH_UNITS  = set(UNIT_CATEGORIES["length"].keys())
ANGLE_UNITS   = set(UNIT_CATEGORIES["angle"].keys())

_INVALID_PARAM_NAMES = {
    'True','False','None','and','or','not','if','else','for','in','is',
    'import','class','def','return','lambda','global','x','y','z',
}

# ── Dimensional analysis for unit inference ────────────────────────────────
# Dimension vectors: (length, mass, time)  — the three SI base dimensions
# sufficient for structural mechanics.  Each entry is an exponent.
# e.g. Force = kg·m/s² → (1, 1, -2)
#      Pressure = N/m² = kg/(m·s²) → (-1, 1, -2)
_DIM_ZERO = (0, 0, 0)   # kept for any legacy references


class _DimError:
    """Sentinel returned by _DimTag operators when a dimensional rule is violated.
    Never raises — violations are recorded on the shared _dim_errors list so that
    check_dimensional_consistency can inspect them after eval() returns normally.
    This avoids any risk of exceptions escaping through eval() into user code."""
    __slots__ = ("msg",)
    DIMENSIONLESS = "dimensionless"
    def __init__(self, msg: str): self.msg = msg
    # Make _DimError behave enough like _DimTag that chained expressions don't blow up
    def __add__(self, o): return self
    def __radd__(self, o): return self
    def __sub__(self, o): return self
    def __rsub__(self, o): return self
    def __mul__(self, o): return self
    def __rmul__(self, o): return self
    def __truediv__(self, o): return self
    def __rtruediv__(self, o): return self
    def __pow__(self, o): return self
    def __rpow__(self, o): return self
    def __neg__(self): return self
    def __abs__(self): return self
    def __float__(self): return 1.0
    def __int__(self): return 1
    def __bool__(self): return True


class _DimTag:
    """
    Category-tagged value used for dimensional consistency checking.

    Rules enforced:
      + / -  : both operands must share the same category (or one is dimensionless).
               Same physical quantity (e.g. mm + m) is fine because they share
               category "length".  length + force → error.
      * / /  : forbidden between ANY two parameters.  Only plain numeric literals
               (not _DimTag) may scale a parameter: '2 * L' is fine, 'n * L' is not.
      **     : exponent must be dimensionless.
      math   : trig/log/exp functions always return dimensionless.

    Violations are recorded on _DimTag._errors (a list supplied by
    check_dimensional_consistency) and returned as _DimError sentinels.
    No exception is ever raised, so eval() cannot propagate errors to callers.
    """
    __slots__ = ("cat",)
    DIMENSIONLESS = "dimensionless"
    _errors: List[str] = []   # set to a fresh list by check_dimensional_consistency

    def __init__(self, cat: str):
        self.cat = cat

    def _record(self, msg: str) -> '_DimError':
        _DimTag._errors.append(msg)
        return _DimError(msg)

    def __add__(self, o):
        if isinstance(o, _DimError): return o
        if isinstance(o, _DimTag):
            a, b = self.cat, o.cat
            if a != self.DIMENSIONLESS and b != self.DIMENSIONLESS and a != b:
                return self._record(
                    f"Cannot add [{a}] and [{b}] — "
                    f"parameters must express the same physical quantity"
                )
            return _DimTag(self.cat if self.cat != self.DIMENSIONLESS else o.cat)
        return self
    def __radd__(self, o): return self

    def __sub__(self, o):
        if isinstance(o, _DimError): return o
        if isinstance(o, _DimTag):
            a, b = self.cat, o.cat
            if a != self.DIMENSIONLESS and b != self.DIMENSIONLESS and a != b:
                return self._record(
                    f"Cannot subtract [{b}] from [{a}] — "
                    f"parameters must express the same physical quantity"
                )
            return _DimTag(self.cat if self.cat != self.DIMENSIONLESS else o.cat)
        return self
    def __rsub__(self, o): return self

    def __mul__(self, o):
        if isinstance(o, _DimError): return o
        if isinstance(o, _DimTag):
            return self._record(
                f"Cannot multiply parameter [{self.cat}] by parameter [{o.cat}] — "
                f"use a plain numeric literal to scale a parameter (e.g. '2 * L')"
            )
        return self   # plain number * DimTag → keep category
    def __rmul__(self, o): return self

    def __truediv__(self, o):
        if isinstance(o, _DimError): return o
        if isinstance(o, _DimTag):
            return self._record(
                f"Cannot divide parameter [{self.cat}] by parameter [{o.cat}] — "
                f"use a plain numeric literal as divisor (e.g. 'L / 2')"
            )
        return self   # DimTag / plain number → keep category
    def __rtruediv__(self, o): return self

    def __pow__(self, n):
        if isinstance(n, _DimError): return n
        if isinstance(n, _DimTag) and n.cat != self.DIMENSIONLESS:
            return self._record("Exponent must be a dimensionless scalar")
        if self.cat != self.DIMENSIONLESS:
            return self._record(
                f"Cannot raise [{self.cat}] to a power — "
                f"only dimensionless values may be exponentiated"
            )
        return self
    def __rpow__(self, base): return self

    def __neg__(self): return self
    def __abs__(self): return self
    def __float__(self): return 1.0
    def __int__(self): return 1
    def __bool__(self): return True


def _tag_for_unit(unit: str) -> '_DimTag':
    """Return a _DimTag for the category of the given unit string."""
    cat = UNIT_LOOKUP.get(unit, ("dimensionless", 1.0))[0]
    return _DimTag(cat)


def check_dimensional_consistency(expr: str, param_units: Dict[str, str]) -> Tuple[bool, str]:
    """
    Check whether `expr` is dimensionally consistent given `param_units`
    (map of param name → unit string).

    Returns (True, "") if the expression is valid, or (False, error_message)
    if it mixes incompatible physical quantities.

    Uses a no-raise collector pattern: _DimTag operators never raise exceptions;
    they record violations on _DimTag._errors and return _DimError sentinels.
    This guarantees the TypeError can never escape through eval() to the caller.
    """
    if not expr.strip():
        return True, ""

    # Install a fresh error collector — thread-local safety is not required
    # because this is a single-threaded Qt application.
    _DimTag._errors = []

    tag_ns: dict = {
        name: _tag_for_unit(unit)
        for name, unit in param_units.items()
    }
    safe_builtins = {
        "__builtins__": {},
        "math": math,
        "pi":   _DimTag(_DimTag.DIMENSIONLESS),
        "sqrt": lambda x: x,
        "abs":  lambda x: x,
        "exp":  lambda x: _DimTag(_DimTag.DIMENSIONLESS),
        "log":  lambda x: _DimTag(_DimTag.DIMENSIONLESS),
        "sin":  lambda x: _DimTag(_DimTag.DIMENSIONLESS),
        "cos":  lambda x: _DimTag(_DimTag.DIMENSIONLESS),
        "tan":  lambda x: _DimTag(_DimTag.DIMENSIONLESS),
    }
    try:
        eval(expr, {**safe_builtins, **tag_ns})
    except Exception:
        pass   # numeric/syntax errors are caught elsewhere; dimensional errors use collector

    if _DimTag._errors:
        return False, _DimTag._errors[0]
    return True, ""


# Keep infer_unit as a simple wrapper that returns the category name for the
# live hint label — used only for display, not for blocking.
def infer_unit(expr: str, param_units: Dict[str, str]) -> str:
    """Return the category of the expression result for display, or ''."""
    if not expr.strip():
        return ""
    _DimTag._errors = []
    tag_ns = {name: _tag_for_unit(unit) for name, unit in param_units.items()}
    safe_builtins = {
        "__builtins__": {}, "math": math,
        "pi": _DimTag(_DimTag.DIMENSIONLESS),
        "sqrt": lambda x: x, "abs": lambda x: x,
        "exp":  lambda x: _DimTag(_DimTag.DIMENSIONLESS),
        "log":  lambda x: _DimTag(_DimTag.DIMENSIONLESS),
        "sin":  lambda x: _DimTag(_DimTag.DIMENSIONLESS),
        "cos":  lambda x: _DimTag(_DimTag.DIMENSIONLESS),
        "tan":  lambda x: _DimTag(_DimTag.DIMENSIONLESS),
    }
    try:
        result = eval(expr, {**safe_builtins, **tag_ns})
        if isinstance(result, _DimTag) and result.cat != _DimTag.DIMENSIONLESS:
            return result.cat
        return ""
    except Exception:
        return ""


class Parameter:
    """A named scalar parameter with a unit.
    
    Design contract:
      - `expr` is a numerical expression whose raw value is in the parameter's
        declared `unit`.  E.g. expr="1.5", unit="m" → SI value = 1.5 m.
      - When `expr` references other parameters, those params are already resolved
        to SI in the evaluation namespace (`ns`).  Therefore compound expressions
        like "a+b" yield a result in SI automatically — the unit of *this* parameter
        must be "m" (or another base SI unit) to avoid double-conversion.
      - In the ParametersPanel SI-value display we always call `si_value()`; the
        unit multiplier is intentionally NOT applied when the expression contains
        parameter references, because those references are already in SI.
    """
    def __init__(self, name:str, expr:str, unit:str):
        self.name=name; self.expr=expr; self.unit=unit

    def _expr_refs_params(self, ns: dict) -> bool:
        """Return True if the expression contains any parameter name from ns."""
        return any(name in self.expr for name in ns)

    def si_value(self, ns:dict) -> float:
        """Evaluate expr in the context of `ns` (param name→SI value mapping).
        The unit multiplier is applied only when the expression is a pure literal
        (no parameter references); compound expressions are assumed to already be SI.
        """
        raw=eval(self.expr, {"__builtins__":{},"math":math,"pi":math.pi,**ns})
        # Only apply unit multiplier for plain numeric literals — when the expression
        # references other parameters, those are already SI so no double-conversion.
        if not self._expr_refs_params(ns):
            _, mult = UNIT_LOOKUP.get(self.unit, ("dimensionless",1.0))
            return float(raw)*mult
        return float(raw)

    def category(self) -> str:
        return UNIT_LOOKUP.get(self.unit,("dimensionless",1.0))[0]

class ParameterStore:
    """Global ordered list of named parameters. Parameters can reference each
    other in order (earlier params are in scope when evaluating later ones)."""
    changed_cb=None
    def __init__(self): self._params: List[Parameter]=[]
    def all(self) -> List[Parameter]: return list(self._params)
    def names(self) -> List[str]: return [p.name for p in self._params]
    def by_name(self, name: str) -> Optional['Parameter']:
        return next((p for p in self._params if p.name==name), None)
    def _ns(self) -> dict:
        """Build evaluation namespace: name → SI float."""
        ns={}
        for p in self._params:
            try: ns[p.name]=p.si_value(ns)
            except: ns[p.name]=0.0
        return ns
    def si_value(self, name:str) -> Optional[float]:
        ns=self._ns(); return ns.get(name)
    def eval_expr(self, expr:str) -> Optional[float]:
        """Evaluate an arbitrary expression in parameter namespace."""
        try:
            ns=self._ns()
            return float(eval(expr,{"__builtins__":{},"math":math,"pi":math.pi,**ns}))
        except: return None
    def add(self, p:Parameter):
        self._params.append(p)
        if callable(self.changed_cb): self.changed_cb()
    def update(self, name:str, expr:str, unit:str):
        for p in self._params:
            if p.name==name: p.expr=expr; p.unit=unit; break
        if callable(self.changed_cb): self.changed_cb()
    def remove(self, name:str):
        self._params=[p for p in self._params if p.name!=name]
        if callable(self.changed_cb): self.changed_cb()
    def is_valid_name(self, name:str) -> bool:
        if not re.match(r'^[A-Za-z_][A-Za-z0-9_]*$', name): return False
        if name in _INVALID_PARAM_NAMES: return False
        try:
            import keyword; return not keyword.iskeyword(name)
        except: return True
    def all_si(self) -> dict:
        return self._ns()

param_store = ParameterStore()


# ──────────────────────────────────────────────────────────────────────────────
#  OCC KERNEL
# ──────────────────────────────────────────────────────────────────────────────

class MaterialModel:
    _counter=0
    PROPS=[
        ("E",    "Young's modulus",      "pressure",  "Pa"),
        ("nu",   "Poisson's ratio",      "dimensionless",""),
        ("rho",  "Density",              "density",   "kg/m³"),
        ("k",    "Thermal conductivity", "thermal_cond","W/(m·K)"),
        ("cp",   "Specific heat cap.",   "specific_heat","J/(kg·K)"),
        ("alpha","Thermal expansion (α)","thermal_expansion","1/K"),
    ]
    # Per-property validation rules: (min_exclusive_or_none, max_or_none, allow_negative).
    # Canonical location — panels_material.py and commands.py both reference
    # this same dict so the console can never validate a property differently
    # than the GUI does.
    PROP_LIMITS = {
        "E":   (0.0, None, False),      # strictly positive
        "nu":  (-1.0, 0.5, True),       # [-1, 0.5]
        "rho": (0.0, None, False),      # strictly positive
        "k":   (None, None, True),      # real number
        "cp":  (None, None, True),      # real number
        "alpha": (None, None, True),    # real number (usually small, e.g. ~1e-5)
    }
    def __init__(self, name:str):
        MaterialModel._counter+=1
        self.id=MaterialModel._counter
        self.name=name
        # Each prop stores (expr_string, unit_string) or ("","") if unset
        self.props: Dict[str,Tuple[str,str]] = {k:("","") for k,*_ in self.PROPS}

    def set_prop(self, key:str, expr:str, unit:str):
        self.props[key]=(expr,unit)

    def get_si(self, key:str) -> Optional[float]:
        expr,unit=self.props.get(key,("",""))
        if not expr: return None
        v=param_store.eval_expr(expr)
        if v is None: return None
        _,mult=UNIT_LOOKUP.get(unit,("dimensionless",1.0))
        return v*mult

class MaterialStore:
    changed_cb=None
    def __init__(self): self._models: List[MaterialModel]=[]
    def all(self) -> List[MaterialModel]: return list(self._models)
    def by_id(self, mid:int) -> Optional[MaterialModel]:
        return next((m for m in self._models if m.id==mid),None)
    def names(self) -> List[str]: return [m.name for m in self._models]
    def add(self, m:MaterialModel):
        self._models.append(m)
        if callable(self.changed_cb): self.changed_cb()
    def remove(self, mid:int):
        self._models=[m for m in self._models if m.id!=mid]
        # Cascade: delete material assignments referencing this material
        mat_assign_store.remove_by_mat(mid)
        if callable(self.changed_cb): self.changed_cb()
    def clear(self): self._models=[]; MaterialModel._counter=0
        
class MaterialAssignment:
    _counter=0
    def __init__(self, ns_id:int, mat_id:int):
        MaterialAssignment._counter+=1
        self.id=MaterialAssignment._counter
        self.ns_id=ns_id; self.mat_id=mat_id

class MaterialAssignmentStore:
    changed_cb=None
    def __init__(self): self._assigns: List[MaterialAssignment]=[]
    def all(self) -> List[MaterialAssignment]: return list(self._assigns)
    def add(self, a:MaterialAssignment):
        self._assigns.append(a)
        if callable(self.changed_cb): self.changed_cb()
    def remove(self, aid:int):
        self._assigns=[a for a in self._assigns if a.id!=aid]
        if callable(self.changed_cb): self.changed_cb()
    def remove_by_mat(self, mat_id:int):
        self._assigns=[a for a in self._assigns if a.mat_id!=mat_id]
        if callable(self.changed_cb): self.changed_cb()
    def remove_by_ns(self, ns_id:int):
        self._assigns=[a for a in self._assigns if a.ns_id!=ns_id]
        if callable(self.changed_cb): self.changed_cb()
    def is_assigned(self, ns_id:int) -> bool:
        return any(a.ns_id==ns_id for a in self._assigns)

mat_store = MaterialStore()
mat_assign_store = MaterialAssignmentStore()

# ──────────────────────────────────────────────────────────────────────────────
#  MATERIAL PANELS
# ──────────────────────────────────────────────────────────────────────────────

class Study:
    _counter = 0
    def __init__(self, order: int, physics: str, time_type: str):
        Study._counter += 1
        self.id       = Study._counter
        self.order    = order
        self.physics  = physics
        self.time_type= time_type
        # BCs: list of {ns_id, type, value}
        self.bcs:  List[dict] = []
        # ICs (only for transient / eigenfreq): list of {field, value}
        self.ics:  List[dict] = []
        # Loads: list of {ns_id, type, value}
        self.loads: List[dict] = []

    @property
    def label(self) -> str:
        pi=_STUDY_ICONS.get(self.physics,"⚡")
        ti=_TIME_ICONS.get(self.time_type,"")
        return f"{pi}{ti}  Study {self.order} — {self.physics} / {self.time_type}"

    @property
    def tree_key(self) -> str:
        return f"study_{self.id}"

class StudyStore:
    changed_cb = None   # called with (action, study)
    def __init__(self): self._studies: List[Study] = []
    def all(self) -> List[Study]:  return list(self._studies)
    def by_id(self, sid: int) -> Optional[Study]:
        return next((s for s in self._studies if s.id==sid), None)
    def add(self, s: Study):
        self._studies.append(s)
        self._studies.sort(key=lambda x: x.order)
        if callable(self.changed_cb): self.changed_cb("add", s)
    def remove(self, sid: int):
        s = self.by_id(sid)
        if s:
            self._studies = [x for x in self._studies if x.id!=sid]
            if callable(self.changed_cb): self.changed_cb("remove", s)
    def reorder(self):
        """Re-sort by order field and fire changed."""
        self._studies.sort(key=lambda x: x.order)
        if callable(self.changed_cb): self.changed_cb("reorder", None)

    # ── Cross-study coupling (thermal_strain / thermoelastic loads) ────────
    def valid_coupling_parents(self, child: 'Study', parent_physics: str) -> List['Study']:
        """Studies usable as a coupling-load source for `child`: must have the
        requested physics and sit strictly ABOVE `child` in the study
        hierarchy (lower .order). Enforcing a strict order — rather than just
        'not equal' — is what guarantees the coupling graph can never contain
        a cycle, since .order is a single total ordering shared by all
        studies."""
        return [s for s in self._studies
                if s.id != child.id and s.physics == parent_physics
                and s.order < child.order]

    def is_coupling_parent_valid(self, child: 'Study', parent_study_id,
                                 parent_physics: str) -> bool:
        """Re-checked at solve time (not just when the load was created),
        since the user may have reordered or deleted the parent study since
        then."""
        parent = self.by_id(parent_study_id)
        if parent is None:
            return False
        if parent.physics != parent_physics:
            return False
        if not (parent.order < child.order):
            return False
        return True

study_store = StudyStore()

# ──────────────────────────────────────────────────────────────────────────────
#  PHYSICS PANEL (study manager)
# ──────────────────────────────────────────────────────────────────────────────


class NamedSelection:
    _counter=0
    def __init__(self,name,dim,tags,entity_uids=None):
        NamedSelection._counter+=1
        self.id=NamedSelection._counter
        self.name=name; self.dim=dim   # 1=curve, 2=surface
        self.tags=list(tags)           # LIVE gmsh entity tags — refreshed by
                                        # apply_to_gmsh() on every call; treat
                                        # as a snapshot valid "right now" only,
                                        # never persist logic against it.
        # entity_uids: stable ledger UIDs of the member entities (the same
        # numbers shown in the '#' column of the geometry tables). This is
        # the actual source of truth for group membership — `.tags` is just
        # a cache derived from it, re-derived every apply_to_gmsh() call, so
        # the group survives gmsh renumbering its tags after an unrelated
        # deletion+rebuild elsewhere in the model. May be empty for legacy
        # selections loaded from an older save file that predates this field
        # — apply_to_gmsh() falls back to the raw `.tags` snapshot for those.
        self.entity_uids = list(entity_uids) if entity_uids else []
        self.gmsh_tag=-1               # physical group tag in gmsh (set after addPhysicalGroup)
    def type_label(self): return {0:"Point Group",1:"Curve Group",2:"Surface Group"}.get(self.dim,"Group")

class NamedSelectionStore:
    """Manages named selections (gmsh physical groups). Survives geometry rebuilds
    by re-deriving live entity tags from stable UID references on every apply."""
    changed_cb=None
    def __init__(self): self._items: List[NamedSelection]=[]
    def all(self): return list(self._items)
    def get(self, ns_id: int): return next((s for s in self._items if s.id==ns_id), None)
    def add(self,ns: NamedSelection):
        self._items.append(ns)
        if callable(self.changed_cb): self.changed_cb()
    def remove(self,ns_id):
        self._items=[s for s in self._items if s.id!=ns_id]
        if callable(self.changed_cb): self.changed_cb()
    def clear(self): self._items=[]; NamedSelection._counter=0
    def apply_to_gmsh(self):
        """(Re-)register all named selections as physical groups in the current gmsh model.
        Always call this after ANY geometry rebuild (deletion, load, etc.) —
        it's what keeps existing named selections pointing at the correct
        entities even though gmsh may have renumbered every tag after the
        edit. Call sites that skip this leave named selections referencing
        stale/wrong tags until the next call happens to fire."""
        for ns in self._items:
            if ns.entity_uids:
                # Re-derive from stable UIDs — the robust path.
                fresh = []
                for uid in ns.entity_uids:
                    t = ledger.tag_of(uid, ns.dim)
                    if t is not None:
                        fresh.append(t)
                    else:
                        logger.warn(f"Named selection '{ns.name}': entity #{uid} no longer exists — removed from group.")
                ns.tags = fresh
            else:
                # Legacy selection with no UID provenance (old save file) —
                # fall back to filtering the raw snapshot against what's
                # currently live. This is the old, renumbering-unsafe
                # behaviour; kept only so old files don't silently lose
                # their groups on first load.
                ns.tags=[t for t in ns.tags if (ns.dim,t) in [(d,tt) for d,tt in gmsh.model.getEntities(ns.dim)]]

        for dim in [0,1,2]:
            for _,ptag in gmsh.model.getPhysicalGroups(dim):
                try: gmsh.model.removePhysicalGroups([(dim,ptag)])
                except: pass
        for ns in self._items:
            if ns.tags:
                try:
                    ns.gmsh_tag=gmsh.model.addPhysicalGroup(ns.dim, ns.tags, -1, ns.name)
                except Exception as e:
                    logger.warn(f"Physical group {ns.name}: {e}")
        try: gmsh.model.occ.synchronize()
        except: pass

named_sel_store=NamedSelectionStore()

def boundary_order(e):
    nn=len(e.node_ids); et=str(e.etype).lower()
    if "tri" in et: return [0,1,2] if nn==3 else [0,3,1,4,2,5]
    if "quad" in et:
        if nn==4: return [0,1,2,3]
        if nn in(8,9): return [0,4,1,5,2,6,3,7]
    return list(range(nn))


# ── Global singletons ─────────────────────────────────────────────────────────
logger            = ConsoleLogger()
ledger            = HistoryLedger()
param_store       = ParameterStore()
named_sel_store   = NamedSelectionStore()
mat_store         = MaterialStore()
mat_assign_store  = MaterialAssignmentStore()
study_store       = StudyStore()


# ── Element Settings ──────────────────────────────────────────────────────────

class ElemSettingsEntry:
    """
    Per-named-selection element settings.

    dim == 1  (Curve group — Truss / Beam):
        A_expr, A_unit       — cross-section area  [m²]   (must be > 0)
        Iz_expr, Iz_unit     — 2nd moment of area  [m⁴]   (must be > 0)
        theory               — 'Euler-Bernoulli' | 'Timoshenko'  (synced from the mesh config)

    dim == 2  (Surface group — continuum):
        planar_state         — 'Plane Stress' | 'Plane Strain'
        thickness_expr, thickness_unit   — thickness v  [m]  (must be > 0)
    """
    _counter = 0

    def __init__(self, ns_id: int, dim: int, fields: dict):
        ElemSettingsEntry._counter += 1
        self.id     = ElemSettingsEntry._counter
        self.ns_id  = ns_id
        self.dim    = dim       # 1 or 2
        self.fields = dict(fields)


class ElemSettingsStore:
    """One ElemSettingsEntry per named selection (keyed by ns_id)."""

    def __init__(self):
        self._entries: List['ElemSettingsEntry'] = []

    def all(self) -> List['ElemSettingsEntry']:
        return list(self._entries)

    def get_by_ns(self, ns_id: int) -> Optional['ElemSettingsEntry']:
        return next((e for e in self._entries if e.ns_id == ns_id), None)

    def add_or_replace(self, entry: 'ElemSettingsEntry'):
        self._entries = [e for e in self._entries if e.ns_id != entry.ns_id]
        self._entries.append(entry)

    def remove_by_ns(self, ns_id: int):
        self._entries = [e for e in self._entries if e.ns_id != ns_id]

    def clear(self):
        self._entries = []
        ElemSettingsEntry._counter = 0


elem_settings_store = ElemSettingsStore()