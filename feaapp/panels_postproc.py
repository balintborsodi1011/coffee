"""
panels_postproc.py — Postprocessing panel and per-instance settings panels.

Architecture
────────────
PostprocPanel (left stack, key="postproc")
    • Shows a table of all postprocessing instances (contour / line plot / table).
    • Add / Delete buttons.
    • Clicking a row switches the left stack to that instance's settings panel
      AND switches the centre canvas tab to its display tab.

Per-instance settings panels (left stack, key="pp_<id>")
    • ContourSettings   — quantity, colourmap, deform scale → "Apply" redraws tab
    • LinePlotSettings  — field, x-axis → "Plot" redraws tab
    • TableSettings     — column set, row limit → "Refresh" repopulates tab

Centre-area tab widget (managed by MainWindow)
    • Tab 0  : MeshCanvas  (geometry / mesh / result — existing behaviour)
    • Tab N+ : one QWidget per postproc instance, created/destroyed by MainWindow
               on signals from PostprocPanel.

Signals from PostprocPanel  (consumed by MainWindow)
    instance_added   (id: int, kind: str, name: str)
    instance_removed (id: int)
    instance_selected(id: int)          → switch left stack + canvas tab
"""

import math
from typing import Optional, List, Dict

import numpy as np
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel, QPushButton,
    QComboBox, QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView,
    QSizePolicy, QScrollArea, QMessageBox, QFileDialog, QMenu, QToolButton,
    QCheckBox, QDoubleSpinBox, QLineEdit, QListWidget, QListWidgetItem,
    QStackedWidget, QColorDialog, QSpinBox, QSlider, QProgressDialog,
)
from PySide6.QtCore import Qt, Signal, QTimer
from PySide6.QtGui import QColor

from .app_globals import C, _section, _lbl, style_btn
from .data_model import study_store, logger


class PlotCancelled(Exception):
    """Raised internally (by a progress_callback's paired cancel_check) to
    unwind out of one of the _compute_* functions below once the user has
    clicked "Cancel Plot". Mirrors SolverCancelled in main_window.py. Never
    surfaces past MainWindow.PlotWorker.run()."""
    pass

# ── Result quantities ─────────────────────────────────────────────────────────
QUANTITIES = [
    ("von Mises Stress",       "vmises", "[Pa]"),
    ("Displacement Magnitude", "u_mag",  "[m]"),
    ("Displacement Ux",        "ux",     "[m]"),
    ("Displacement Uy",        "uy",     "[m]"),
    ("Rotation Rz",            "rz",     "[rad]"),   # beam only (3rd DOF/node)
    ("Stress σxx",             "sxx",    "[Pa]"),
    ("Stress σyy",             "syy",    "[Pa]"),
    ("Stress τxy",             "sxy",    "[Pa]"),
    ("Tresca Stress",          "tresca", "[Pa]"),
    ("Principal Stress σ1",    "s1",     "[Pa]"),
    ("Principal Stress σ2",    "s2",     "[Pa]"),
    ("Principal Stress σ3",    "s3",     "[Pa]"),
    ("Strain εxx",             "exx",    "[-]"),
    ("Strain εyy",             "eyy",    "[-]"),
    ("Strain γxy",             "exy",    "[-]"),
    # ── Thermal (Heat Transfer) ──────────────────────────────────────────
    ("Temperature",            "T",      "[K]"),
    ("Heat Flux |q|",          "qmag",   "[W/m²]"),
    ("Heat Flux qx",           "qx",     "[W/m²]"),
    ("Heat Flux qy",           "qy",     "[W/m²]"),
    ("Temp Gradient |∇T|",     "gmag",   "[K/m]"),
    ("Temp Gradient ∂T/∂x",   "gx",     "[K/m]"),
    ("Temp Gradient ∂T/∂y",   "gy",     "[K/m]"),
]
QTY_LABELS = {q: (label, unit) for label, q, unit in QUANTITIES}
QTY_NAMES  = [label for label, q, unit in QUANTITIES]
QTY_KEYS   = [q     for label, q, unit in QUANTITIES]

# Which of the QTY_KEYS quantities apply to a solid-mechanics vs a
# heat-transfer study — used to build the Table postproc object's
# customizable column picker per the selected study's physics.
#
# "rz" (rotation) only exists for beam elements (3 DOF/node), so it's kept out
# of the generic solid set and only offered when the active mesh is a beam.
THERMAL_QTY_KEYS = ["T", "qmag", "qx", "qy", "gmag", "gx", "gy"]
SOLID_QTY_KEYS   = [q for q in QTY_KEYS if q not in
                     ("T", "qmag", "qx", "qy", "gmag", "gx", "gy", "rz")]

# Stress / strain quantities. For BEAM elements these are not defined in this
# model (the solver stores NaN for them) — they must never be offered, and a
# stale reference to one must render as "undefined", not as a number or zero.
STRESS_STRAIN_KEYS = frozenset(
    ["vmises", "sxx", "syy", "sxy", "tresca", "s1", "s2", "s3",
     "exx", "eyy", "exy"])
BEAM_QTY_KEYS = [q for q in QTY_KEYS
                 if q in ("u_mag", "ux", "uy", "rz")]

# Element family of the CURRENT mesh ('beam' | 'truss' | 'solid' | None).
# Pushed in by MainWindow whenever the mesh changes (see
# set_active_element_family) so every field picker — which only knows its
# Study, not the mesh — can narrow its choices without being rewired.
_ACTIVE_FAMILY: Optional[str] = None


def set_active_element_family(family: Optional[str]) -> None:
    global _ACTIVE_FAMILY
    _ACTIVE_FAMILY = family


def active_element_family() -> Optional[str]:
    return _ACTIVE_FAMILY


def result_family(result) -> Optional[str]:
    """'beam' / 'truss' / None for a result object. Uses the solver's explicit
    tag when present; otherwise infers 'beam' from the presence of a rotation
    array (only 3-DOF/node beam results carry one; truss / continuum results
    leave it None), which keeps results loaded from older .npz files working."""
    fam = getattr(result, "element_family", None)
    if fam:
        return fam
    ur = getattr(result, "ur", None)
    if ur is not None and hasattr(ur, "__len__") and len(ur) > 0:
        return "beam"
    return None


def solid_keys_for_family(family: Optional[str]) -> List[str]:
    """Mechanics quantity keys that are DEFINED for a given element family."""
    return BEAM_QTY_KEYS if family == "beam" else SOLID_QTY_KEYS


def qty_keys_for_study(study) -> List[str]:
    """Which QTY_KEYS quantities are meaningful for a given Study — e.g. a
    Heat Transfer study should never offer von Mises stress, and a Solid
    Mechanics study should never offer Temperature. Used to dynamically
    filter every field picker (Line plot, Contour, Table) by the currently
    selected study's physics AND the current mesh's element family (beams
    offer displacement + rotation only — stress/strain are undefined for
    them). Falls back to the solid-mechanics set when no study is selected
    yet, since that's the more common case."""
    if study is not None and getattr(study, "physics", None) == "Heat Transfer":
        return THERMAL_QTY_KEYS
    return solid_keys_for_family(_ACTIVE_FAMILY)


# Palette used to auto-assign a distinct colour to each point/series in a
# multi-point Line Plot (vs. Time / vs. Parameter) when the user hasn't
# picked one explicitly.
_SERIES_PALETTE = [C["accent"], C["accent2"], C["accent3"], C["sel_c"],
                    C["red"], C["geo_surf"], "#cc88ff", "#ffaa55"]


def _default_series_color(i: int) -> str:
    return _SERIES_PALETTE[i % len(_SERIES_PALETTE)]


# Marker style choices for the Line Plot — display name → matplotlib marker code
LINE_MARKERS = {
    "None": "", "Circle": "o", "Square": "s", "Triangle": "^",
    "Diamond": "D", "Cross": "x", "Plus": "+", "Star": "*",
}

CMAPS = ["jet", "viridis", "plasma", "inferno", "RdBu_r", "coolwarm", "turbo"]

# ── Selectable display units for contour/colourbar values ────────────────────
# The solver always works (and stores results) in SI base units. Each entry
# below is (display_name, scale, offset) such that
#     displayed_value = raw_SI_value * scale + offset
# Temperature is the only category where offset != 0 (K → °C / °F).
UNIT_CATEGORIES_PP: Dict[str, list] = {
    "stress":       [("Pa", 1.0, 0.0), ("kPa", 1e-3, 0.0),
                      ("MPa", 1e-6, 0.0), ("GPa", 1e-9, 0.0)],
    "length":       [("m", 1.0, 0.0), ("mm", 1e3, 0.0),
                      ("cm", 1e2, 0.0), ("km", 1e-3, 0.0)],
    "temperature":  [("K", 1.0, 0.0), ("°C", 1.0, -273.15),
                      ("°F", 9.0/5.0, -459.67)],
    "heat_flux":    [("W/m²", 1.0, 0.0), ("kW/m²", 1e-3, 0.0)],
    "temp_grad":    [("K/m", 1.0, 0.0), ("°C/m", 1.0, 0.0), ("°F/m", 9.0/5.0, 0.0)],
    "angle":        [("rad", 1.0, 0.0), ("mrad", 1e3, 0.0),
                      ("deg", 180.0 / math.pi, 0.0)],
    "dimensionless":[("-", 1.0, 0.0)],
}
# Which unit category each result quantity belongs to
QTY_CATEGORY: Dict[str, str] = {
    "vmises": "stress", "sxx": "stress", "syy": "stress", "sxy": "stress",
    "tresca": "stress", "s1": "stress", "s2": "stress", "s3": "stress",
    "u_mag": "length", "ux": "length", "uy": "length", "rz": "angle",
    "exx": "dimensionless", "eyy": "dimensionless", "exy": "dimensionless",
    "T": "temperature",
    "qmag": "heat_flux", "qx": "heat_flux", "qy": "heat_flux",
    "gmag": "temp_grad", "gx": "temp_grad", "gy": "temp_grad",
}


# ── Colourbar tick-number formatting options ──────────────────────────────
CBAR_FORMATS = ["Scientific", "Auto", "Fixed (2 dp)", "Fixed (4 dp)", "Plain integer"]


def _fmt_cbar_tick(v: float, fmt: str) -> str:
    """Format one colourbar tick value per the user's chosen number style."""
    if fmt == "Scientific":
        return f"{v:.3e}"
    if fmt == "Fixed (2 dp)":
        return f"{v:.2f}"
    if fmt == "Fixed (4 dp)":
        return f"{v:.4f}"
    if fmt == "Plain integer":
        return f"{v:.0f}"
    return f"{v:.4g}"   # "Auto" — Python picks plain vs. exponential by magnitude


def units_for_qty(quantity: str) -> list:
    """List of (name, scale, offset) unit choices available for a quantity."""
    cat = QTY_CATEGORY.get(quantity, "dimensionless")
    return UNIT_CATEGORIES_PP.get(cat, [("-", 1.0, 0.0)])


def default_unit_for_qty(quantity: str) -> str:
    return units_for_qty(quantity)[0][0]


def _unit_conv_factors(quantity: str, unit_name: Optional[str]):
    """Resolve (display_name, scale, offset) for quantity+unit_name, falling
    back to the quantity's base SI unit if unit_name is None/unrecognised."""
    choices = units_for_qty(quantity)
    if unit_name:
        for name, scale, offset in choices:
            if name == unit_name:
                return name, scale, offset
    return choices[0]


def convert_display(values: np.ndarray, quantity: str, unit_name: Optional[str] = None):
    """Convert a raw SI-unit array to the chosen display unit.
    Returns (converted_array, resolved_unit_name)."""
    name, scale, offset = _unit_conv_factors(quantity, unit_name)
    return np.asarray(values, dtype=float) * scale + offset, name



def _get_field(result, quantity: str) -> np.ndarray:
    # Build a zero array the same size as the nodal result — works for both result types
    _ref = getattr(result, "node_vmises", None)
    if _ref is None: _ref = getattr(result, "T", None)
    z = np.zeros(len(result.node_ids)) if _ref is None else _ref * 0
    m = {
        "vmises": getattr(result, "node_vmises", z),
        "u_mag":  getattr(result, "u_mag",       z),
        "ux":     getattr(result, "ux",           z),
        "uy":     getattr(result, "uy",           z),
        "sxx":    getattr(result, "node_sxx",    z),
        "syy":    getattr(result, "node_syy",    z),
        "sxy":    getattr(result, "node_sxy",    z),
        "tresca": getattr(result, "node_tresca", z),
        "s1":     getattr(result, "node_s1",     z),
        "s2":     getattr(result, "node_s2",     z),
        "s3":     getattr(result, "node_s3",     z),
        "exx":    getattr(result, "node_exx",    z),
        "eyy":    getattr(result, "node_eyy",    z),
        "exy":    getattr(result, "node_exy",    z),
        # thermal
        "T":      getattr(result, "T",           z),
        "qmag":   getattr(result, "node_qmag",   z),
        "qx":     getattr(result, "node_qx",     z),
        "qy":     getattr(result, "node_qy",     z),
        "gmag":   getattr(result, "node_gmag",   z),
        "gx":     getattr(result, "node_gx",     z),
        "gy":     getattr(result, "node_gy",     z),
    }
    # ── Undefined-vs-zero ────────────────────────────────────────────────
    # Quantities that don't exist for this result are NaN, never 0.0. A zero
    # would claim "this was computed and is nil"; for a beam's stress/strain
    # (or a non-beam's rotation) the truth is "not defined".
    n_nodes = len(result.node_ids)
    if quantity == "rz":
        ur = getattr(result, "ur", None)
        if ur is not None and len(ur) == n_nodes:
            return np.asarray(ur, dtype=float)
        return np.full(n_nodes, np.nan)
    if quantity in STRESS_STRAIN_KEYS and result_family(result) == "beam":
        return np.full(n_nodes, np.nan)
    # For thermal results the primary field is T, not vmises
    fallback = getattr(result, "T", None)
    if fallback is None or (hasattr(fallback, '__len__') and len(fallback) == 0):
        fallback = getattr(result, "node_vmises", z)
    if fallback is None: fallback = z
    return m.get(quantity, fallback)


def _get_field_by_meshidx(result, quantity: str, node_ids: list,
                          nid2idx_mesh: dict) -> np.ndarray:
    """`_get_field()` reindexed from the result's own node ordering onto a
    given mesh node ordering (node_ids / nid2idx_mesh), so it can be indexed
    directly by an element-interpolation cache built against that mesh.
    NaN for any mesh node missing from this particular result snapshot."""
    field_by_res = _get_field(result, quantity)
    nid2idx_res = {n: i for i, n in enumerate(result.node_ids)}
    out = np.full(len(node_ids), np.nan)
    for n in node_ids:
        ri = nid2idx_res.get(n)
        if ri is not None and ri < len(field_by_res):
            out[nid2idx_mesh[n]] = field_by_res[ri]
    return out


# ── True FE (isoparametric) point interpolation ───────────────────────────
# Used by the Line Plot's "Along Polyline" sampling and its point-based
# "vs. Time" / "vs. Parameter" series: given an arbitrary (x,y) location,
# find which element contains it and evaluate the same nodal-averaged field
# the Contour tab shows (result.node_* via _get_field) through that
# element's own shape functions — i.e. the exact contour surface, not an
# approximation of it.

def _locate_in_triangle(p, corners):
    """Barycentric location of p within a triangle's 3 corner nodes.
    Returns (xi, eta, inside, violation) in the _tri_shape parametrization,
    or None for a degenerate (zero-area) triangle."""
    p0, p1, p2 = corners[0], corners[1], corners[2]
    v0 = p1 - p0; v1 = p2 - p0; v2 = np.asarray(p, dtype=float) - p0
    d00 = v0 @ v0; d01 = v0 @ v1; d11 = v1 @ v1
    d20 = v2 @ v0; d21 = v2 @ v1
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-14:
        return None
    xi  = (d11 * d20 - d01 * d21) / denom
    eta = (d00 * d21 - d01 * d20) / denom
    viol = max(0.0, -xi, -eta, (xi + eta) - 1.0)
    if viol <= 1e-6:
        return xi, eta, True, 0.0
    xi_c  = min(max(xi, 0.0), 1.0)
    eta_c = min(max(eta, 0.0), 1.0 - xi_c)
    return xi_c, eta_c, False, viol


def _locate_in_quad(p, corners):
    """Location of p within a quad's 4 corner nodes via Newton-Raphson
    inversion of the bilinear Q4 mapping. Returns (xi, eta, inside,
    violation) in [-1,1]^2, or None if the solve fails to converge."""
    p = np.asarray(p, dtype=float)
    xi = eta = 0.0
    converged = False
    for _ in range(30):
        N = _quad4_shape(xi, eta)
        dNdxi  = 0.25 * np.array([-(1 - eta),  (1 - eta),  (1 + eta), -(1 + eta)])
        dNdeta = 0.25 * np.array([-(1 - xi),  -(1 + xi),   (1 + xi),   (1 - xi)])
        pos = N @ corners
        J = np.array([[dNdxi @ corners[:, 0], dNdeta @ corners[:, 0]],
                      [dNdxi @ corners[:, 1], dNdeta @ corners[:, 1]]])
        res = p - pos
        try:
            delta = np.linalg.solve(J, res)
        except np.linalg.LinAlgError:
            return None
        xi += delta[0]; eta += delta[1]
        if abs(delta[0]) < 1e-9 and abs(delta[1]) < 1e-9:
            converged = True
            break
        if abs(xi) > 6 or abs(eta) > 6:
            return None
    if not converged:
        return None
    viol = max(0.0, abs(xi) - 1.0, abs(eta) - 1.0)
    if viol <= 1e-6:
        return xi, eta, True, 0.0
    xi_c  = min(max(xi, -1.0), 1.0)
    eta_c = min(max(eta, -1.0), 1.0)
    return xi_c, eta_c, False, viol


class _ElemInterpCache(list):
    """List of per-element interpolation records (see
    _build_elem_interp_cache) that optionally carries vectorised segment
    arrays for a pure-1D (truss / beam) mesh: seg_A / seg_B are (n,2) arrays
    of each element's end-node coordinates, row-aligned with the list."""
    seg_A = None
    seg_B = None


def _is_1d_element(elem) -> bool:
    """Line element (truss / beam): 2 or 3 nodes and not a tri/quad. Same
    test the solver uses to classify a mesh as 1D."""
    nn = len(elem.node_ids)
    etype = str(getattr(elem, "etype", "")).lower()
    return nn in (2, 3) and "tri" not in etype and "quad" not in etype


def _locate_point_1d(point, cache):
    """Locate `point` on a 1D (truss/beam) mesh: orthogonal projection onto
    every element's end-to-end segment (vectorised), nearest wins. Returns
    (idxs, N) with the element's own shape functions — linear [1-t, t] for a
    2-node element, quadratic [xi(xi-1)/2, xi(xi+1)/2, 1-xi^2] for a 3-node
    element in this app's node order [end1, end2, mid]."""
    A, B = cache.seg_A, cache.seg_B
    p = np.asarray(point, dtype=float)
    d = B - A
    L2 = np.einsum("ij,ij->i", d, d)
    safe = np.where(L2 > 0, L2, 1.0)
    t = np.clip(np.einsum("ij,ij->i", p - A, d) / safe, 0.0, 1.0)
    t = np.where(L2 > 0, t, 0.0)
    proj = A + t[:, None] * d
    k = int(np.argmin(np.einsum("ij,ij->i", proj - p, proj - p)))
    rec = cache[k]
    tk = float(t[k])
    if rec["nn_use"] == 3:
        xi = 2.0 * tk - 1.0
        N = np.array([xi * (xi - 1.0) / 2.0, xi * (xi + 1.0) / 2.0, 1.0 - xi * xi])
    else:
        N = np.array([1.0 - tk, tk])
    return rec["idxs"], N


def _build_elem_interp_cache(mesh, nid2idx_mesh: dict):
    """One-time (per render) per-element geometry records for point
    location + shape-function interpolation, plus a cKDTree over element
    centroids for fast candidate lookup. Mirrors exactly the corner/order
    logic the Contour tab's nodal-averaging render uses (see ContourTab),
    so a Line Plot always samples the same field the contour would show.

    1D (truss / beam) meshes are handled by their own records
    (is_1d=True) — previously every line element was either skipped (2-node:
    too few nodes for the triangle path) or misread as a 3-node triangle
    (quadratic beam), leaving the cache empty and every line-plot value NaN."""
    from scipy.spatial import cKDTree
    cache = _ElemInterpCache()
    cents = []
    segA, segB = [], []
    n_1d = 0
    for elem in mesh.elements:
        nids_e = elem.node_ids
        nn_e = len(nids_e)
        if _is_1d_element(elem):
            idxs = [nid2idx_mesh.get(n) for n in nids_e[:nn_e]]
            if None in idxs:
                continue
            coords_full = np.array([mesh.nodes[n].coords for n in nids_e[:nn_e]],
                                   dtype=float)
            rec = dict(is_1d=True, is_q=False, eorder=2 if nn_e == 3 else 1,
                       nn_use=nn_e, corners=coords_full[:2],
                       idxs=np.array(idxs))
            cache.append(rec)
            cents.append(coords_full[:2].mean(axis=0))
            segA.append(coords_full[0]); segB.append(coords_full[1])
            n_1d += 1
            continue
        etype_e = str(getattr(elem, "etype", "")).lower()
        is_q = any(k in etype_e for k in ("quad", "quadrilateral"))
        eorder = 2 if ((is_q and nn_e >= 8) or (not is_q and nn_e >= 6)) else 1
        nn_use = (8 if (is_q and eorder == 2) else
                  4 if is_q else
                  6 if eorder == 2 else 3)
        idxs = [nid2idx_mesh.get(n) for n in nids_e[:nn_use]]
        if None in idxs or len(idxs) < nn_use:
            continue
        coords_full = np.array([mesh.nodes[n].coords for n in nids_e[:nn_use]])
        corner_n = 4 if is_q else 3
        rec = dict(is_1d=False, is_q=is_q, eorder=eorder, nn_use=nn_use,
                   corners=coords_full[:corner_n], idxs=np.array(idxs))
        cache.append(rec)
        cents.append(rec["corners"].mean(axis=0))
    if n_1d and n_1d == len(cache):          # pure 1D mesh → vectorised path
        cache.seg_A = np.array(segA)
        cache.seg_B = np.array(segB)
    cent_arr = np.array(cents) if cents else np.zeros((0, 2))
    tree = cKDTree(cent_arr) if len(cent_arr) else None
    return cache, tree


def _locate_point(point, elem_cache: list, cent_tree, k: int = 12):
    """Find shape-function interpolation weights for `point`: tries the k
    nearest elements (by centroid) for an exact containment hit; if the
    point falls just outside every nearby element (floating-point slop on
    a curved boundary, or a polyline vertex drawn right on the edge), falls
    back to whichever nearby candidate is least-outside, so boundary points
    still get a sensible value instead of NaN. Returns (idxs, N) — where a
    nodal field is interpolated as float(N @ field[idxs]) — or None if the
    mesh has no usable elements at all."""
    if not elem_cache:
        return None
    if getattr(elem_cache, "seg_A", None) is not None:
        return _locate_point_1d(point, elem_cache)
    n = len(elem_cache)
    kk = min(max(k, 1), n)
    if cent_tree is not None:
        _, idxs = cent_tree.query(point, k=kk)
        cand_idx = np.atleast_1d(idxs)
    else:
        cand_idx = np.arange(n)

    best = None   # (violation, idxs, N)
    for ci in cand_idx:
        rec = elem_cache[int(ci)]
        if rec.get("is_1d"):
            continue          # line elements only live in a pure-1D cache
        if rec["is_q"]:
            res = _locate_in_quad(point, rec["corners"])
            shape_fn = _quad8_shape if (rec["eorder"] == 2 and rec["nn_use"] == 8) else _quad4_shape
        else:
            res = _locate_in_triangle(point, rec["corners"])
            shape_fn = _tri6_shape if (rec["eorder"] == 2 and rec["nn_use"] == 6) else _tri_shape
        if res is None:
            continue
        xi, eta, inside, viol = res
        N = shape_fn(xi, eta)
        if inside:
            return rec["idxs"], N
        if best is None or viol < best[0]:
            best = (viol, rec["idxs"], N)
    if best is not None:
        return best[1], best[2]
    return None


def _interp_field_value(field: np.ndarray, loc) -> float:
    """Evaluate a nodal field at a previously-located point (see
    _locate_point). NaN if the point couldn't be located at all."""
    if loc is None:
        return float("nan")
    idxs, N = loc
    vals = np.asarray(field)[idxs]
    if np.any(np.isnan(vals)):
        return float("nan")
    return float(np.asarray(N) @ vals)


def _sample_along_polyline(mesh, result, quantity: str, vertices, spacing: float):
    """Sample `quantity` along a user-drawn polyline through the mesh, using
    true per-element FE (isoparametric shape-function) interpolation of the
    nodal-averaged field — the exact same field/averaging the Contour tab
    renders (result.node_* via _get_field), not an approximation of it.

    vertices : ordered list of (x, y) control points defining the polyline.
    spacing  : arc-length sampling interval (model units).

    Returns (s_vals, xy_vals, f_vals):
        s_vals  — cumulative arc length at each sample point
        xy_vals — (N,2) array of sample coordinates
        f_vals  — interpolated field value at each sample
    """
    verts = np.asarray(vertices, dtype=float)
    if len(verts) < 2 or result is None or mesh is None or not mesh.elements:
        return np.zeros(0), np.zeros((0, 2)), np.zeros(0)

    node_ids = list(mesh.nodes.keys())
    if not node_ids:
        return np.zeros(0), np.zeros((0, 2)), np.zeros(0)
    nid2idx_mesh = {n: i for i, n in enumerate(node_ids)}
    field = _get_field_by_meshidx(result, quantity, node_ids, nid2idx_mesh)
    elem_cache, cent_tree = _build_elem_interp_cache(mesh, nid2idx_mesh)

    seg_vecs = np.diff(verts, axis=0)
    seg_lens = np.linalg.norm(seg_vecs, axis=1)
    total_len = float(seg_lens.sum())
    if total_len <= 0:
        return np.zeros(0), np.zeros((0, 2)), np.zeros(0)

    spacing = max(float(spacing), 1e-9)
    n_samples = max(2, int(total_len / spacing) + 1)
    s_vals = np.linspace(0.0, total_len, n_samples)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])

    xy_vals = np.zeros((n_samples, 2))
    for i, s in enumerate(s_vals):
        seg_i = int(np.searchsorted(cum, s, side="right")) - 1
        seg_i = min(max(seg_i, 0), len(seg_lens) - 1)
        seg_len = seg_lens[seg_i]
        t = (s - cum[seg_i]) / seg_len if seg_len > 1e-12 else 0.0
        xy_vals[i] = verts[seg_i] + t * seg_vecs[seg_i]

    f_vals = np.array([
        _interp_field_value(field, _locate_point(pt, elem_cache, cent_tree))
        for pt in xy_vals
    ])
    return s_vals, xy_vals, f_vals


def _get_elem_field(result, quantity: str) -> np.ndarray:
    """Per-element constant (mean) field — used for min/max with no-averaging."""
    _ref = getattr(result, "node_vmises", None)
    if _ref is None: _ref = getattr(result, "T", None)
    z = np.zeros(len(result.node_ids)) if _ref is None else _ref * 0
    ev = getattr(result, "elem_vmises", getattr(result, "elem_qmag", z))
    m = {
        "vmises": ev,
        "u_mag":  getattr(result, "u_mag", z),
        "ux":     getattr(result, "ux",    z),
        "uy":     getattr(result, "uy",    z),
        "sxx":    getattr(result, "elem_sxx",    z),
        "syy":    getattr(result, "elem_syy",    z),
        "sxy":    getattr(result, "elem_sxy",    z),
        "tresca": getattr(result, "elem_tresca", z),
        "s1":     getattr(result, "elem_s1",     z),
        "s2":     getattr(result, "elem_s2",     z),
        "s3":     getattr(result, "elem_s3",     z),
        "exx":    getattr(result, "elem_exx",    z),
        "eyy":    getattr(result, "elem_eyy",    z),
        "exy":    getattr(result, "elem_exy",    z),
        # thermal
        "T":      getattr(result, "T",           z),   # nodal T used as fallback
        "qmag":   getattr(result, "elem_qmag",   z),
        "qx":     getattr(result, "elem_qx",     z),
        "qy":     getattr(result, "elem_qy",     z),
        "gmag":   getattr(result, "elem_gmag",   z),
        "gx":     getattr(result, "elem_gx",     z),
        "gy":     getattr(result, "elem_gy",     z),
    }
    ne = len(np.asarray(ev)) if ev is not None else 0
    if quantity == "rz":
        # Rotation is a nodal DOF; there is no per-element constant for it.
        return np.full(ne, np.nan)
    if quantity in STRESS_STRAIN_KEYS and result_family(result) == "beam":
        return np.full(ne, np.nan)
    return m.get(quantity, ev)


def _get_elem_nodal_field(result, quantity: str) -> list:
    """Per-element per-local-node stress list (no-averaging smooth rendering).
    Returns result.elem_nodal_* if it has entries with >= 3 values, else None.
    """
    nodal = {
        "vmises": getattr(result, "elem_nodal_vmises", None),
        "sxx":    getattr(result, "elem_nodal_sxx",    None),
        "syy":    getattr(result, "elem_nodal_syy",    None),
        "sxy":    getattr(result, "elem_nodal_sxy",    None),
        "tresca": getattr(result, "elem_nodal_tresca", None),
        "s1":     getattr(result, "elem_nodal_s1",     None),
        "s2":     getattr(result, "elem_nodal_s2",     None),
        "s3":     getattr(result, "elem_nodal_s3",     None),
        "exx":    getattr(result, "elem_nodal_exx",    None),
        "eyy":    getattr(result, "elem_nodal_eyy",    None),
        "exy":    getattr(result, "elem_nodal_exy",    None),
        # thermal
        "T":      getattr(result, "elem_nodal_T",     None),
        "qmag":   getattr(result, "elem_nodal_qmag",  None),
        "qx":     getattr(result, "elem_nodal_qx",    None),
        "qy":     getattr(result, "elem_nodal_qy",    None),
        "gmag":   getattr(result, "elem_nodal_gmag",  None),
        "gx":     getattr(result, "elem_nodal_gx",    None),
        "gy":     getattr(result, "elem_nodal_gy",    None),
    }
    if quantity == "rz" or (quantity in STRESS_STRAIN_KEYS
                            and result_family(result) == "beam"):
        return None   # undefined — caller falls back to the (NaN) nodal field
    lst = nodal.get(quantity)
    # Validate: must be a non-empty list whose first entry has >= 3 values
    if lst is not None and isinstance(lst, list) and len(lst) > 0:
        first = lst[0]
        if hasattr(first, '__len__') and len(first) >= 3:
            return lst
    return None


# ══════════════════════════════════════════════════════════════════════════════
#  Helpers: shape-function interpolation — isoparametric per-element rendering
# ══════════════════════════════════════════════════════════════════════════════

def _tri_shape(xi, eta):
    """Linear T3 shape functions N = [(1-xi-eta), xi, eta]."""
    return np.array([(1 - xi - eta), xi, eta])

def _tri6_shape(xi, eta):
    """Quadratic T6 shape functions."""
    return np.array([
        (1 - xi - eta) * (2*(1 - xi - eta) - 1),
        xi * (2*xi - 1),
        eta * (2*eta - 1),
        4*xi*(1 - xi - eta),
        4*xi*eta,
        4*eta*(1 - xi - eta),
    ])

def _quad4_shape(xi, eta):
    """Bilinear Q4 shape functions."""
    return 0.25 * np.array([
        (1 - xi)*(1 - eta),
        (1 + xi)*(1 - eta),
        (1 + xi)*(1 + eta),
        (1 - xi)*(1 + eta),
    ])

def _quad8_shape(xi, eta):
    """Serendipity Q8 shape functions."""
    return np.array([
        -0.25*(1-xi)*(1-eta)*(1+xi+eta),
        -0.25*(1+xi)*(1-eta)*(1-xi+eta),
        -0.25*(1+xi)*(1+eta)*(1-xi-eta),
        -0.25*(1-xi)*(1+eta)*(1+xi-eta),
         0.5*(1-xi**2)*(1-eta),
         0.5*(1+xi)*(1-eta**2),
         0.5*(1-xi**2)*(1+eta),
         0.5*(1-xi)*(1-eta**2),
    ])


def _sample_tri_smooth(coords_def, scalar_vals, n_subdiv=8):
    """
    Sample a triangle isoparametrically at a triangular grid of sub-points.
    Returns (x_pts, y_pts, z_pts) suitable for ax.tripcolor or ax.scatter.
    Uses the corner nodes for geometry (T3 mapping), full shape functions for scalar.
    """
    n = n_subdiv
    xi_list, eta_list = [], []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            xi_list.append(i / n)
            eta_list.append(j / n)
    xi_pts  = np.array(xi_list)
    eta_pts = np.array(eta_list)

    # Geometry: always T3 corners
    c0, c1, c2 = coords_def[0], coords_def[1], coords_def[2]
    N0 = 1.0 - xi_pts - eta_pts
    x_pts = N0*c0[0] + xi_pts*c1[0] + eta_pts*c2[0]
    y_pts = N0*c0[1] + xi_pts*c1[1] + eta_pts*c2[1]

    sv = np.asarray(scalar_vals)
    if len(sv) == 3:
        z_pts = N0*sv[0] + xi_pts*sv[1] + eta_pts*sv[2]
    else:  # T6
        z_pts = (
            ((1-xi_pts-eta_pts)*(2*(1-xi_pts-eta_pts)-1)) * sv[0] +
            (xi_pts*(2*xi_pts-1))                          * sv[1] +
            (eta_pts*(2*eta_pts-1))                        * sv[2] +
            (4*xi_pts*(1-xi_pts-eta_pts))                  * sv[3] +
            (4*xi_pts*eta_pts)                             * sv[4] +
            (4*eta_pts*(1-xi_pts-eta_pts))                 * sv[5]
        )

    # Build local triangulation indices
    tris = []
    pt_idx = {}
    k = 0
    for i in range(n + 1):
        for j in range(n + 1 - i):
            pt_idx[(i, j)] = k; k += 1
    for i in range(n):
        for j in range(n - i):
            a = pt_idx[(i,   j  )]
            b = pt_idx[(i+1, j  )]
            c = pt_idx[(i,   j+1)]
            tris.append([a, b, c])
            if i + j + 1 < n:
                d = pt_idx[(i+1, j+1)]
                tris.append([b, d, c])

    return x_pts, y_pts, z_pts, np.array(tris)


def _sample_quad_smooth(coords_def, scalar_vals, n_subdiv=6):
    """
    Sample a quad element isoparametrically at an n×n grid.
    Returns (x_pts, y_pts, z_pts, tris) suitable for tripcolor.
    """
    n = n_subdiv
    xi_1d  = np.linspace(-1.0, 1.0, n)
    eta_1d = np.linspace(-1.0, 1.0, n)
    XI, ETA = np.meshgrid(xi_1d, eta_1d)
    xi_pts  = XI.ravel()
    eta_pts = ETA.ravel()

    sv = np.asarray(scalar_vals)
    if len(sv) == 4:  # Q4
        N = np.stack([
            0.25*(1-xi_pts)*(1-eta_pts),
            0.25*(1+xi_pts)*(1-eta_pts),
            0.25*(1+xi_pts)*(1+eta_pts),
            0.25*(1-xi_pts)*(1+eta_pts),
        ], axis=1)
    else:  # Q8
        N = np.stack([
            -0.25*(1-xi_pts)*(1-eta_pts)*(1+xi_pts+eta_pts),
            -0.25*(1+xi_pts)*(1-eta_pts)*(1-xi_pts+eta_pts),
            -0.25*(1+xi_pts)*(1+eta_pts)*(1-xi_pts-eta_pts),
            -0.25*(1-xi_pts)*(1+eta_pts)*(1+xi_pts-eta_pts),
             0.5*(1-xi_pts**2)*(1-eta_pts),
             0.5*(1+xi_pts)*(1-eta_pts**2),
             0.5*(1-xi_pts**2)*(1+eta_pts),
             0.5*(1-xi_pts)*(1-eta_pts**2),
        ], axis=1)

    x_pts = N @ coords_def[:len(sv), 0]
    y_pts = N @ coords_def[:len(sv), 1]
    z_pts = N @ sv

    # Grid triangulation
    def idx(i, j): return i * n + j
    tris = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b = idx(i,j), idx(i+1,j)
            c, d = idx(i,j+1), idx(i+1,j+1)
            tris.append([a, b, d])
            tris.append([a, d, c])

    return x_pts, y_pts, z_pts, np.array(tris)


def _build_element_grid_tri(nodes_xy, scalar_vals, shape_fn, grid_pts):
    """Parametric triangular grid in (ξ,η) space → global coords + Z values for contourf."""
    n = grid_pts
    xi_1d  = np.linspace(0.0, 1.0, n)
    eta_1d = np.linspace(0.0, 1.0, n)
    XI, ETA = np.meshgrid(xi_1d, eta_1d)
    mask = (XI >= 0) & (ETA >= 0) & (XI + ETA <= 1.0 + 1e-10)
    xi_pts  = XI[mask]
    eta_pts = ETA[mask]
    n0, n1, n2 = nodes_xy[0], nodes_xy[1], nodes_xy[2]
    N0 = 1.0 - xi_pts - eta_pts; N1 = xi_pts; N2 = eta_pts
    x_pts = N0*n0[0] + N1*n1[0] + N2*n2[0]
    y_pts = N0*n0[1] + N1*n1[1] + N2*n2[1]
    scalar_vals = np.asarray(scalar_vals)
    if len(scalar_vals) == 3:
        Z_pts = N0*scalar_vals[0] + N1*scalar_vals[1] + N2*scalar_vals[2]
    else:
        sv = scalar_vals
        Z_pts = (
            ((1-xi_pts-eta_pts)*(2*(1-xi_pts-eta_pts)-1)) * sv[0] +
            (xi_pts*(2*xi_pts-1))                          * sv[1] +
            (eta_pts*(2*eta_pts-1))                        * sv[2] +
            (4*xi_pts*(1-xi_pts-eta_pts))                  * sv[3] +
            (4*xi_pts*eta_pts)                             * sv[4] +
            (4*eta_pts*(1-xi_pts-eta_pts))                 * sv[5]
        )
    Z = np.full(XI.shape, np.nan); GX = np.full(XI.shape, np.nan); GY = np.full(XI.shape, np.nan)
    Z[mask] = Z_pts; GX[mask] = x_pts; GY[mask] = y_pts
    return Z, GX, GY


def _build_element_grid_quad(nodes_xy, scalar_vals, shape_fn, grid_pts):
    """Regular (ξ,η)∈[-1,1]² grid → global coords + Z values for contourf."""
    xi_1d  = np.linspace(-1.0, 1.0, grid_pts)
    eta_1d = np.linspace(-1.0, 1.0, grid_pts)
    XI, ETA = np.meshgrid(xi_1d, eta_1d)
    xi_pts  = XI.ravel(); eta_pts = ETA.ravel()
    scalar_vals = np.asarray(scalar_vals)
    if len(scalar_vals) == 4:
        N = np.stack([0.25*(1-xi_pts)*(1-eta_pts), 0.25*(1+xi_pts)*(1-eta_pts),
                      0.25*(1+xi_pts)*(1+eta_pts), 0.25*(1-xi_pts)*(1+eta_pts)], axis=1)
    else:
        N = np.stack([
            -0.25*(1-xi_pts)*(1-eta_pts)*(1+xi_pts+eta_pts),
            -0.25*(1+xi_pts)*(1-eta_pts)*(1-xi_pts+eta_pts),
            -0.25*(1+xi_pts)*(1+eta_pts)*(1-xi_pts-eta_pts),
            -0.25*(1-xi_pts)*(1+eta_pts)*(1+xi_pts-eta_pts),
             0.5*(1-xi_pts**2)*(1-eta_pts),  0.5*(1+xi_pts)*(1-eta_pts**2),
             0.5*(1-xi_pts**2)*(1+eta_pts),  0.5*(1-xi_pts)*(1-eta_pts**2),
        ], axis=1)
    x_pts = N @ nodes_xy[:len(scalar_vals), 0]
    y_pts = N @ nodes_xy[:len(scalar_vals), 1]
    Z_pts = N @ scalar_vals
    return Z_pts.reshape(XI.shape), x_pts.reshape(XI.shape), y_pts.reshape(XI.shape)


def _boundary_pts_deformed(elem, nids_full, coords_def, n_edge=12):
    """
    Return (xs, ys) of the deformed element boundary as a closed polygon.
    For linear elements: just corner pts. For quadratic: shape-function traced.
    Produces crisp vector edges matching the mesh viewer style.
    """
    from .kernel import boundary_order
    bo = boundary_order(elem)
    nn_full = len(nids_full)
    etype = str(getattr(elem, 'etype', '')).lower()
    is_q  = any(k in etype for k in ('quad', 'quadrilateral'))
    eorder = 2 if ((is_q and nn_full >= 8) or (not is_q and nn_full >= 6)) else 1

    if eorder == 1:
        pts = coords_def[[bo[i] for i in range(len(bo))]]
        # Append closing point so callers can uniformly use pts[:-1] for polygons
        # and np.stack([pts[:-1], pts[1:]], axis=1) for edge segments.
        xs = np.append(pts[:, 0], pts[0, 0])
        ys = np.append(pts[:, 1], pts[0, 1])
        return xs, ys

    # Quadratic — trace each edge with shape functions
    shape_fn = _tri6_shape if not is_q else _quad8_shape
    n_corners = 4 if is_q else 3
    n_edges   = n_corners
    # Edge definitions in local (xi,eta) space
    if not is_q:
        # T6: 3 edges, parameterised along unit triangle edges
        edges = [
            (np.array([0.,0.]), np.array([1.,0.])),   # node0→node1
            (np.array([1.,0.]), np.array([0.,1.])),   # node1→node2
            (np.array([0.,1.]), np.array([0.,0.])),   # node2→node0
        ]
    else:
        # Q8: 4 edges
        edges = [
            (np.array([-1.,-1.]), np.array([ 1.,-1.])),
            (np.array([ 1.,-1.]), np.array([ 1., 1.])),
            (np.array([ 1., 1.]), np.array([-1., 1.])),
            (np.array([-1., 1.]), np.array([-1.,-1.])),
        ]

    xs, ys = [], []
    for (p0, p1) in edges:
        for t in np.linspace(0., 1., n_edge, endpoint=False):
            xi_e  = p0[0] + t*(p1[0]-p0[0])
            eta_e = p0[1] + t*(p1[1]-p0[1])
            N = shape_fn(xi_e, eta_e)
            nn = len(N)
            xs.append(float(N @ coords_def[:nn, 0]))
            ys.append(float(N @ coords_def[:nn, 1]))
    xs.append(xs[0]); ys.append(ys[0])
    return np.array(xs), np.array(ys)


# ── Gauss point physical coordinates ─────────────────────────────────────────

def _gauss_points_physical(elem, mesh_nodes, result=None, nid2idx=None,
                           deform_scale=0.0, gauss='Enhanced', elem_idx=None):
    """
    Map Gauss integration points to physical (deformed) coordinates.
    elem_idx: if provided, look up per-element gauss from result.elem_gauss_map.
    Returns list of (x, y) tuples.
    """
    if elem_idx is not None and result is not None:
        gauss = getattr(result, 'elem_gauss_map', {}).get(elem_idx, gauss)
    nids  = elem.node_ids
    etype = str(getattr(elem, 'etype', '')).lower()
    is_q  = any(k in etype for k in ('quad', 'quadrilateral'))
    nn    = len(nids)
    eorder = 2 if ((is_q and nn >= 8) or (not is_q and nn >= 6)) else 1

    # Get node coords (deformed)
    coords = []
    for nid in nids:
        if nid not in mesh_nodes: continue
        c = mesh_nodes[nid].coords.copy().astype(float)
        if result is not None and nid2idx is not None and nid in nid2idx and deform_scale != 0.0:
            i = nid2idx[nid]
            ux_i = float(getattr(result, 'ux', [0]*len(nid2idx))[i]) if hasattr(result, 'ux') else 0.0
            uy_i = float(getattr(result, 'uy', [0]*len(nid2idx))[i]) if hasattr(result, 'uy') else 0.0
            c = c + np.array([ux_i, uy_i], dtype=float) * deform_scale
        coords.append(c)
    if not coords: return []
    coords = np.array(coords)

    # Select Gauss points in reference space
    if not is_q:
        if eorder == 1:  # T3
            if gauss == 'Reduced':
                gp = np.array([[1/3, 1/3]])
            else:
                gp = np.array([[0.5,0.5],[0.5,0.],[0.,0.5]])
        else:  # T6
            if gauss == 'Reduced':
                gp = np.array([[0.5,0.5],[0.5,0.],[0.,0.5]])
            else:
                gp = np.array([[1/3,1/3],[3/5,1/5],[1/5,3/5],[1/5,1/5]])
    else:
        if eorder == 1:  # Q4
            if gauss == 'Reduced':
                gp = np.array([[0.,0.]])
            else:
                s = 1./np.sqrt(3.)
                gp = np.array([[-s,-s],[s,-s],[s,s],[-s,s]])
        else:  # Q8
            if gauss == 'Reduced':
                s = 1./np.sqrt(3.)
                gp = np.array([[-s,-s],[s,-s],[s,s],[-s,s]])
            else:
                pts = np.array([
                    [-0.7745966692,-.7745966692],[0.7745966692,-.7745966692],
                    [0.7745966692,0.7745966692],[-0.7745966692,0.7745966692],
                    [0.,-.7745966692],[0.7745966692,0.],[0.,0.7745966692],
                    [-0.7745966692,0.],[0.,0.]])
                gp = pts

    # Map reference Gauss points → physical coordinates
    shape_fn = (_tri_shape if (not is_q and eorder==1) else
                _tri6_shape if (not is_q) else
                _quad4_shape if eorder==1 else _quad8_shape)
    physical = []
    for (xi, eta) in gp:
        N  = shape_fn(xi, eta)
        nn_use = min(len(N), len(coords))
        x  = float(N[:nn_use] @ coords[:nn_use, 0])
        y  = float(N[:nn_use] @ coords[:nn_use, 1])
        physical.append((x, y))
    return physical



# ══════════════════════════════════════════════════════════════════════════════
#  FigureTabMixin — shared toolbar, save-with-background, hover/select
# ══════════════════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════════════════
#  Animation frame helpers — shared by AnimationTab / AnimationSettings
# ══════════════════════════════════════════════════════════════════════════════

# Names that must never be blended between two states: geometry / identity,
# not solution fields.
_BLEND_SKIP = frozenset({"node_ids", "node_coords", "mesh"})


class _BlendedElemList(list):
    """Lazy per-element list (stand-in for result.elem_nodal_*) whose rows
    are blended on first access. Subclasses `list` because
    _get_elem_nodal_field() insists on isinstance(lst, list); __len__ /
    __getitem__ / __iter__ are overridden so nothing is materialised until
    a row is actually read (the "No averaging" contour mode reads them all,
    but only for the one quantity actually plotted)."""

    def __init__(self, l1, l0, lam, base=0.0):
        super().__init__()
        self._l1, self._l0, self._lam, self._base = l1, l0, lam, base

    def __len__(self):
        return len(self._l1)

    def _row(self, i):
        a1 = self._l1[i]
        if a1 is None:
            return None
        a1 = np.asarray(a1, dtype=float)
        a0 = None
        if self._l0 is not None and i < len(self._l0) and self._l0[i] is not None:
            a0 = np.asarray(self._l0[i], dtype=float)
            if a0.shape != a1.shape:
                a0 = None
        if a0 is None:
            a0 = np.full_like(a1, self._base)
        return a0 + self._lam * (a1 - a0)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self._row(k) for k in range(*i.indices(len(self)))]
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        return self._row(i)

    def __iter__(self):
        for i in range(len(self)):
            yield self._row(i)


class _BlendedResult:
    """A result snapshot that is `lam` of the way from a start state `r0`
    to an end state `r1` (lam = 0 → r0, lam = 1 → r1), used to animate the
    gradual change of a stationary (or transient start→end) result.

    Every floating-point solution array (ux, uy, ur, node_vmises, T, …) and
    every ragged per-element list (elem_nodal_*) is linearly interpolated,
    on demand, via __getattr__; everything else (node_ids, mesh, kind, …)
    passes straight through to `r1`. Blending is exact for a linear
    stationary study loaded proportionally (the usual meaning of "load
    factor"); for a transient start→end blend it is a visual interpolation
    between the two saved states.

    r0 may be None, meaning "zero state": all fields start at 0, except
    that the temperature field `T` starts at `T0` when given (a stationary
    thermal study's global initial temperature)."""

    def __init__(self, r1, r0=None, lam=1.0, T0=None):
        object.__setattr__(self, "_r1", r1)
        object.__setattr__(self, "_r0", r0)
        object.__setattr__(self, "_lam", float(lam))
        object.__setattr__(self, "_T0", T0)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        r1, r0, lam, T0 = self._r1, self._r0, self._lam, self._T0
        v1 = getattr(r1, name)                    # AttributeError propagates
        if name in _BLEND_SKIP:
            return v1
        base = float(T0) if (name in ("T", "elem_nodal_T") and T0 is not None) else 0.0
        v0 = getattr(r0, name, None) if r0 is not None else None

        if isinstance(v1, np.ndarray) and v1.dtype.kind == "f":
            if not (isinstance(v0, np.ndarray) and v0.shape == v1.shape):
                v0 = np.full_like(v1, base)
            return v0 + lam * (v1 - v0)

        if isinstance(v1, list) and len(v1) > 0:
            first = v1[0]
            if first is not None and hasattr(first, "__len__") \
                    and not isinstance(first, (str, bytes, dict)):
                try:
                    if np.asarray(first).dtype.kind == "f":
                        return _BlendedElemList(
                            v1, v0 if isinstance(v0, list) else None, lam, base)
                except Exception:
                    pass
        return v1


def _stationary_initial_temperature(cfg):
    """Global initial temperature of a stationary heat-transfer study (the
    state a thermal ramp starts from), or None if it can't be determined."""
    try:
        study = study_store.by_id(cfg.get("study_id"))
        if study is None:
            return None
        from .solver import _eval_expr_si
        for bc in getattr(study, "bcs", []):
            if bc.get("kind") == "init_temp":
                v = _eval_expr_si(bc.get("T_expr", "0"), bc.get("T_unit", "K"))
                if v is not None:
                    return float(v)
    except Exception:
        pass
    return None


RAMP_DEFAULT_FRAMES = 20


def _resolve_ramp_frames(raw, cfg):
    """Frames for the 'ramp' animation axis — a gradual change from an
    initial state to the final state, for results that have no time axis
    of their own (stationary studies) but also usable on a transient result
    (first saved step → last saved step).

      • stationary structural → undeformed / zero-field → solved result
      • stationary thermal    → global initial temperature → solved result
      • transient             → first saved step → last saved step

    A parametric sweep is held at the settings panel's chosen sweep row
    (same fixed-step convention as the other axes). Frame values are the
    progress in percent (0 … 100). With cfg['ramp_return'] the cycle is
    0 → 100 → 0 % (load, then unload), `ramp_frames` frames in total."""
    n = max(2, int(cfg.get("ramp_frames", RAMP_DEFAULT_FRAMES) or RAMP_DEFAULT_FRAMES))
    ramp_return = bool(cfg.get("ramp_return", False))
    if ramp_return and n % 2 == 0:
        n += 1                    # odd count so the peak lands exactly on lam = 1
    fixed_sweep  = cfg.get("sweep_index", -1)
    is_sweep     = bool(getattr(raw, "is_sweep", False))
    is_transient = bool(getattr(raw, "is_transient", False))
    sidx = fixed_sweep if (is_sweep and fixed_sweep is not None and fixed_sweep >= 0) else 0

    r0 = None
    if is_sweep and is_transient:
        if hasattr(raw, "set_sweep_index"):
            raw.set_sweep_index(sidx)
        nt = len(getattr(raw, "save_times", None) or [])
        if nt == 0:
            return [], "Progress", "%"
        r0, r1 = raw.get(sidx, 0), raw.get(sidx, nt - 1)
    elif is_transient:
        nt = len(getattr(raw, "save_times", None) or [])
        if nt == 0:
            return [], "Progress", "%"
        r0, r1 = raw.get(0), raw.get(nt - 1)
    elif is_sweep:
        r1 = raw.get(sidx)
    else:
        r1 = raw
    if r1 is None:
        return [], "Progress", "%"

    T0 = None
    if r0 is None and getattr(r1, "kind", "") == "thermal":
        T0 = _stationary_initial_temperature(cfg)
        if T0 is None:                       # no initial temperature known:
            T = np.asarray(getattr(r1, "T", []), dtype=float)   # start from
            T0 = float(np.nanmin(T)) if T.size else 0.0          # the coldest node

    steps = []
    for k in range(n):
        lam = k / (n - 1)
        if ramp_return:           # load then unload: 0 -> 1 -> 0
            lam = 1.0 - abs(2.0 * lam - 1.0)
        steps.append((_BlendedResult(r1, r0, lam, T0), 100.0 * lam))
    return steps, "Progress", "%"


def _resolve_animation_frames(raw, cfg):
    """Walk `raw` (the unresolved multi-step result container — see
    MainWindow._load_result_file) along whichever axis cfg['anim_axis']
    selects, holding the other axis fixed at the settings panel's chosen
    index. Returns (steps, axis_label, axis_unit) where `steps` is a list
    of (result_snapshot, axis_value) tuples, one per animation frame.

    anim_axis: 'time' (transient time steps), 'parameter' (sweep values) or
    'ramp' (gradual change from the initial to the final state — works for
    stationary results too). If 'time'/'parameter' is requested but the
    result has no such axis (e.g. a stationary study), the animation falls
    back to 'ramp' instead of showing a single static frame.

    Mirrors exactly the fixed-step convention already used by
    ContourSettings/LinePlotSettings ('sweep_index'/'time_index' in cfg —
    -1 meaning 'not fixed / use the first one')."""
    if raw is None:
        return [], "Step", None

    anim_axis    = cfg.get("anim_axis", "time")
    fixed_sweep  = cfg.get("sweep_index", -1)
    fixed_time   = cfg.get("time_index", -1)
    is_sweep     = bool(getattr(raw, "is_sweep", False))
    is_transient = bool(getattr(raw, "is_transient", False))

    if anim_axis == "ramp" \
            or (anim_axis == "time" and not is_transient) \
            or (anim_axis == "parameter" and not is_sweep):
        return _resolve_ramp_frames(raw, cfg)

    if anim_axis == "time" and is_transient:
        times = list(getattr(raw, "save_times", None) or [])
        if not times:
            return [], "Time", "s"
        sidx = fixed_sweep if (is_sweep and fixed_sweep is not None and fixed_sweep >= 0) else 0
        if is_sweep and hasattr(raw, "set_sweep_index"):
            raw.set_sweep_index(sidx)
            times = list(getattr(raw, "save_times", None) or times)
        steps = []
        for ti in range(len(times)):
            r = raw.get(sidx, ti) if is_sweep else raw.get(ti)
            steps.append((r, float(times[ti])))
        return steps, "Time", "s"

    if anim_axis == "parameter" and is_sweep:
        values = list(getattr(raw, "sweep_values", None) or [])
        if not values:
            return [], (getattr(raw, "sweep_param", None) or "Parameter"), None
        tidx = fixed_time if (is_transient and fixed_time is not None and fixed_time >= 0) else 0
        steps = []
        for si in range(len(values)):
            r = raw.get(si, tidx) if is_transient else raw.get(si)
            steps.append((r, float(values[si])))
        return steps, (getattr(raw, "sweep_param", None) or "Parameter"), None

    # Neither a transient nor a swept result available for the requested
    # axis — fall back to a single static "frame" so the tab can still
    # show something (and say why there's only one frame).
    single = raw.get(0) if (is_sweep and hasattr(raw, "get")) else raw
    return [(single, 0.0)], "Step", None


def _contour_frame_arrays(mesh, result, quantity: str, unit_name, refinement: int,
                          nodal_avg: bool):
    """Compute one animation frame's contour fill data. Mirrors the fill-
    construction half of ContourTab.render(), factored out so it can be
    called once per frame without a live ContourTab widget (no colourbar,
    title, or hover wiring here — the caller owns those, once, up front).

    Returns (triangulation, z_values, edge_segments, display_unit, label)
    or None if this result/mesh combination has nothing plottable."""
    if result is None or mesh is None or not mesh.elements:
        return None

    nodes    = mesh.nodes
    node_ids = result.node_ids
    nid2idx  = {nid: i for i, nid in enumerate(node_ids)}
    disp_unit, qty_scale, qty_offset = _unit_conv_factors(quantity, unit_name)
    field = np.asarray(_get_field(result, quantity), dtype=float) * qty_scale + qty_offset
    label, _base_unit = QTY_LABELS.get(quantity, (quantity, ""))
    if len(field) == 0:
        return None

    elem_data = []
    for elem in mesh.elements:
        nids_e  = elem.node_ids
        nn_e    = len(nids_e)
        etype_e = str(getattr(elem, "etype", "")).lower()
        is_q_e  = any(k in etype_e for k in ("quad", "quadrilateral"))
        eorder_e= 2 if ((is_q_e and nn_e >= 8) or (not is_q_e and nn_e >= 6)) else 1
        nn_use  = (8 if (is_q_e and eorder_e == 2) else
                   4 if is_q_e else
                   6 if eorder_e == 2 else 3)
        idxs = [nid2idx.get(n) for n in nids_e[:nn_use]]
        if None in idxs or len(idxs) < nn_use:
            continue
        coords_elem = np.array([nodes[n].coords for n in nids_e[:nn_use]])
        elem_data.append((elem, coords_elem, np.array(idxs), is_q_e, eorder_e, nn_use, nids_e))

    if not elem_data:
        return None

    elem_nodal = None if nodal_avg else _get_elem_nodal_field(result, quantity)

    all_x, all_y, all_z, all_tris = [], [], [], []
    edge_segments = []
    offset = 0
    for ei, (elem, coords_elem, idxs, is_q_e, eorder_e, nn_use, nids_e) in enumerate(elem_data):
        if nodal_avg:
            s = field[idxs]
        else:
            s = None
            if elem_nodal is not None and ei < len(elem_nodal) and elem_nodal[ei] is not None:
                en = np.asarray(elem_nodal[ei], dtype=float) * qty_scale + qty_offset
                if len(en) >= nn_use:
                    s = en[:nn_use]
                elif len(en) >= 3:
                    s = np.concatenate([en, np.full(nn_use - len(en), en[-1])])
            if s is None:
                s = field[idxs]
        try:
            fn = _sample_tri_smooth if not is_q_e else _sample_quad_smooth
            kw = (dict(n_subdiv=max(4, refinement)) if not is_q_e
                  else dict(n_subdiv=max(4, refinement // 2)))
            x_s, y_s, z_s, t_s = fn(coords_elem, s, **kw)
            all_x.append(x_s); all_y.append(y_s); all_z.append(z_s)
            all_tris.append(t_s + offset); offset += len(x_s)
        except Exception:
            pass
        bx, by = _boundary_pts_deformed(elem, nids_e[:nn_use], coords_elem)
        pts = np.column_stack([bx, by])
        edge_segments.extend(np.stack([pts[:-1], pts[1:]], axis=1).tolist())

    if not all_x:
        return None

    import matplotlib.tri as mtri
    triang = mtri.Triangulation(np.concatenate(all_x), np.concatenate(all_y),
                                np.vstack(all_tris))
    z = np.concatenate(all_z)
    return triang, z, edge_segments, disp_unit, label


def _deformed_frame_geometry(mesh, result, deform_scale: float, refinement: int):
    """Compute one animation frame's deformed-shape geometry. Mirrors the
    geometry-construction half of DeformedShapeTab.render() — both the 1D
    truss/beam (Hermitian shape function) branch and the 2D tri/quad
    branch — factored out so it can be called once per animation frame
    without a live DeformedShapeTab widget (no title/hover/gauss-point
    wiring here — the caller owns those, once, up front).

    Returns a dict with is_1d, undef_segs, def_segs, undef_patches (2D
    only), def_patches (2D only), node_x, node_y — or None if this
    result has no displacement field (e.g. a thermal study)."""
    if result is None or mesh is None or getattr(result, "kind", "") == "thermal":
        return None
    nodes    = mesh.nodes
    node_ids = result.node_ids
    nid2idx  = {nid: i for i, nid in enumerate(node_ids)}
    elems    = mesh.elements
    if not elems:
        return None

    sample   = elems[0]
    nn_s     = len(sample.node_ids)
    etype_s  = str(getattr(sample, "etype", "")).lower()
    is_1d_mesh = (nn_s in (2, 3) and "tri" not in etype_s and "quad" not in etype_s)

    undef_segs, def_segs, undef_patches, def_patches = [], [], [], []

    if is_1d_mesh:
        has_rotation = hasattr(result, "ur") and result.ur is not None and len(result.ur) > 0
        for elem in elems:
            nids = elem.node_ids
            nn = len(nids)
            if nn < 2:
                continue
            n1, n2 = nids[0], nids[1]
            if n1 not in nodes or n2 not in nodes:
                continue
            p1_orig = nodes[n1].coords.astype(float)
            p2_orig = nodes[n2].coords.astype(float)
            undef_segs.append([p1_orig, p2_orig])
            i1 = nid2idx.get(n1); i2 = nid2idx.get(n2)
            if i1 is None or i2 is None:
                continue
            p1_def = p1_orig + np.array([result.ux[i1], result.uy[i1]]) * deform_scale
            p2_def = p2_orig + np.array([result.ux[i2], result.uy[i2]]) * deform_scale

            if not has_rotation:
                def_segs.append([p1_def, p2_def])
            elif nn == 2:
                L_vec = p2_orig - p1_orig
                L = float(np.linalg.norm(L_vec))
                if L < 1e-15:
                    continue
                theta = float(np.arctan2(L_vec[1], L_vec[0]))
                c, s = np.cos(theta), np.sin(theta)
                T = np.array([[c, s, 0, 0, 0, 0],
                              [-s, c, 0, 0, 0, 0],
                              [0, 0, 1, 0, 0, 0],
                              [0, 0, 0, c, s, 0],
                              [0, 0, 0, -s, c, 0],
                              [0, 0, 0, 0, 0, 1]])
                T_inv = np.array([[c, -s], [s, c]])
                disp_global = np.array([[result.ux[i1]*deform_scale],
                                        [result.uy[i1]*deform_scale],
                                        [float(result.ur[i1])*deform_scale],
                                        [result.ux[i2]*deform_scale],
                                        [result.uy[i2]*deform_scale],
                                        [float(result.ur[i2])*deform_scale]])
                disp_local = T @ disp_global
                n_pts = max(30, refinement * 5)
                xi_range = np.linspace(0.0, L, n_pts)
                def_pts = []
                for xi in xi_range:
                    N1 = 1 - xi/L
                    N2 = 1 - 3*(xi/L)**2 + 2*(xi/L)**3
                    N3 = xi - 2*xi**2/L + xi**3/L**2
                    N4 = xi/L
                    N5 = 3*(xi/L)**2 - 2*(xi/L)**3
                    N6 = -(xi**2)/L + xi**3/L**2
                    X = N1*disp_local[0,0] + N4*disp_local[3,0]
                    Y = N2*disp_local[1,0] + N3*disp_local[2,0] + N5*disp_local[4,0] + N6*disp_local[5,0]
                    U_local  = np.array([[X], [Y]])
                    U_global = T_inv @ U_local
                    t = xi / L
                    gx = U_global[0,0] + p1_orig[0] + t*(p2_orig[0]-p1_orig[0])
                    gy = U_global[1,0] + p1_orig[1] + t*(p2_orig[1]-p1_orig[1])
                    def_pts.append([gx, gy])
                def_pts = np.array(def_pts)
                def_segs.extend(np.stack([def_pts[:-1], def_pts[1:]], axis=1).tolist())
            else:
                n3 = nids[2]
                if n3 not in nodes:
                    continue
                i3 = nid2idx.get(n3)
                if i3 is None:
                    continue
                L_vec = p2_orig - p1_orig
                L = float(np.linalg.norm(L_vec))
                if L < 1e-15:
                    continue
                theta = float(np.arctan2(L_vec[1], L_vec[0]))
                c, s = np.cos(theta), np.sin(theta)
                T = np.array([[c, s, 0, 0, 0, 0, 0, 0, 0],
                              [-s, c, 0, 0, 0, 0, 0, 0, 0],
                              [0, 0, 1, 0, 0, 0, 0, 0, 0],
                              [0, 0, 0, c, s, 0, 0, 0, 0],
                              [0, 0, 0, -s, c, 0, 0, 0, 0],
                              [0, 0, 0, 0, 0, 1, 0, 0, 0],
                              [0, 0, 0, 0, 0, 0, c, s, 0],
                              [0, 0, 0, 0, 0, 0, -s, c, 0],
                              [0, 0, 0, 0, 0, 0, 0, 0, 1]])
                T_inv = np.array([[c, -s], [s, c]])
                disp_global = np.array([
                    [result.ux[i1]*deform_scale], [result.uy[i1]*deform_scale],
                    [float(result.ur[i1])*deform_scale],
                    [result.ux[i2]*deform_scale], [result.uy[i2]*deform_scale],
                    [float(result.ur[i2])*deform_scale],
                    [result.ux[i3]*deform_scale], [result.uy[i3]*deform_scale],
                    [float(result.ur[i3])*deform_scale],
                ])
                disp_local = T @ disp_global
                n_pts = max(40, refinement * 5)
                xi_range = np.linspace(0.0, L, n_pts)
                def_pts = []
                for xi in xi_range:
                    N1 = 2*xi**2/L**2 - 3*xi/L + 1
                    N2 = 66*xi**3/L**3 - 23*xi**2/L**2 - 68*xi**4/L**4 + 24*xi**5/L**5 + 1
                    N3 = xi - 6*xi**2/L + 13*xi**3/L**2 - 12*xi**4/L**3 + 4*xi**5/L**4
                    N4 = 2*xi**2/L**2 - xi/L
                    N5 = 7*xi**2/L**2 - 34*xi**3/L**3 + 52*xi**4/L**4 - 24*xi**5/L**5
                    N6 = 5*xi**3/L**2 - xi**2/L - 8*xi**4/L**3 + 4*xi**5/L**4
                    N7 = 4*xi/L - 4*xi**2/L**2
                    N8 = 16*xi**2/L**2 - 32*xi**3/L**3 + 16*xi**4/L**4
                    N9 = 32*xi**3/L**2 - 8*xi**2/L - 40*xi**4/L**3 + 16*xi**5/L**4
                    X = N1*disp_local[0,0] + N4*disp_local[3,0] + N7*disp_local[6,0]
                    Y = (N2*disp_local[1,0] + N3*disp_local[2,0] +
                         N5*disp_local[4,0] + N6*disp_local[5,0] +
                         N8*disp_local[7,0] + N9*disp_local[8,0])
                    U_local  = np.array([[X], [Y]])
                    U_global = T_inv @ U_local
                    t = xi / L
                    gx = U_global[0,0] + p1_orig[0] + t*(p2_orig[0]-p1_orig[0])
                    gy = U_global[1,0] + p1_orig[1] + t*(p2_orig[1]-p1_orig[1])
                    def_pts.append([gx, gy])
                def_pts = np.array(def_pts)
                def_segs.extend(np.stack([def_pts[:-1], def_pts[1:]], axis=1).tolist())
    else:
        for elem in elems:
            nids    = elem.node_ids
            nn      = len(nids)
            etype_e = str(getattr(elem, "etype", "")).lower()
            is_q    = any(k in etype_e for k in ("quad", "quadrilateral"))
            eorder  = 2 if ((is_q and nn >= 8) or (not is_q and nn >= 6)) else 1
            nn_use  = (8 if (is_q and eorder == 2) else
                       4 if is_q else
                       6 if eorder == 2 else 3)
            idxs = [nid2idx.get(n) for n in nids[:nn_use]]
            if None in idxs or len(idxs) < nn_use:
                continue
            coords_def = np.array([
                [nodes[n].coords[0] + result.ux[nid2idx[n]] * deform_scale,
                 nodes[n].coords[1] + result.uy[nid2idx[n]] * deform_scale]
                for n in nids[:nn_use]
            ])
            n_corners = 4 if is_q else 3
            corners_orig = np.array([nodes[nids[i]].coords
                                     for i in range(min(n_corners, len(nids)))])
            if len(corners_orig) >= 3:
                undef_patches.append(corners_orig)
                pts_u = np.vstack([corners_orig, corners_orig[:1]])
                undef_segs.extend(np.stack([pts_u[:-1], pts_u[1:]], axis=1).tolist())

            bx, by = _boundary_pts_deformed(elem, nids[:nn_use], coords_def)
            pts_d = np.column_stack([bx, by])
            def_patches.append(pts_d[:-1])
            def_segs.extend(np.stack([pts_d[:-1], pts_d[1:]], axis=1).tolist())

    node_x = np.array([nodes[n].coords[0] + result.ux[nid2idx[n]] * deform_scale
                       for n in node_ids if n in nodes and n in nid2idx])
    node_y = np.array([nodes[n].coords[1] + result.uy[nid2idx[n]] * deform_scale
                       for n in node_ids if n in nodes and n in nid2idx])

    return dict(is_1d=is_1d_mesh, undef_segs=undef_segs, def_segs=def_segs,
               undef_patches=undef_patches, def_patches=def_patches,
               node_x=node_x, node_y=node_y)


# ══════════════════════════════════════════════════════════════════════════════
#  Background-aware figure export — used by every "⬇ Save…" menu
#  (Model tab in canvas.py, Contour / Deformed shape / Line plot tabs here).
#
#  The on-screen figures use a dark theme (light text, dim frame).  Saving that
#  unchanged onto a white page leaves near-invisible text and a dark frame, so
#  the figure is temporarily restyled for the chosen background, saved, and then
#  restored exactly.
# ══════════════════════════════════════════════════════════════════════════════

# (menu label, key) — key None = save exactly what is shown on screen
SAVE_BACKGROUNDS = [
    ("Current background",        None),
    ("White background",          "white"),
    ("Black background",          "black"),
    ("Transparent (dark text)",   "transparent"),        # white pages / LaTeX / Word
    ("Transparent (light text)",  "transparent-light"),  # dark slides
]

_EXPORT_DARK_TEXT  = "#111111"
_EXPORT_LIGHT_TEXT = "#f0f0f0"
# key -> (background colour, text colour, transparent?, light background?)
_EXPORT_STYLES = {
    "white":             ("white", _EXPORT_DARK_TEXT,  False, True),
    "black":             ("black", _EXPORT_LIGHT_TEXT, False, False),
    "transparent":       ("none",  _EXPORT_DARK_TEXT,  True,  True),
    "transparent-light": ("none",  _EXPORT_LIGHT_TEXT, True,  False),
}


def _export_is_colorbar_axes(ax) -> bool:
    return (getattr(ax, "_colorbar", None) is not None
            or ax.get_label() == "<colorbar>")


def _export_darken(color, factor=0.62):
    """Darken a colour that would be too pale on a white page (e.g. the
    yellow series colour in the line plot).  Dark colours pass through."""
    import colorsys
    from matplotlib.colors import to_rgba
    r, g, b, a = to_rgba(color)
    if 0.299 * r + 0.587 * g + 0.114 * b < 0.55:
        return color
    h, sat, v = colorsys.rgb_to_hsv(r, g, b)
    r, g, b = colorsys.hsv_to_rgb(h, min(1.0, sat * 1.15), v * factor)
    return (r, g, b, a)


def save_figure(fig, path, bg=None, dpi=150, hide=(), frame="hide"):
    """Save `fig` to `path` with background mode `bg` (see SAVE_BACKGROUNDS).

    hide  — artists (hover tooltip, highlight marker, …) to hide in the file.
    frame — "hide": no box around the plot (mesh / contour / deformed views);
            "line": keep the axes frame, recoloured to the text colour
                    (line graphs need their axes).
    The figure on screen is left untouched.
    """
    from matplotlib.text import Text

    if bg is None:
        fig.savefig(path, dpi=dpi, bbox_inches="tight",
                    facecolor=fig.get_facecolor(), edgecolor="none")
        return

    face, fg, transparent, light_bg = _EXPORT_STYLES[bg]
    undo = []                                   # restored in reverse order

    try:
        # transient overlays
        for art in hide:
            if art is not None:
                was = art.get_visible()
                art.set_visible(False)
                undo.append(lambda a=art, v=was: a.set_visible(v))

        # figure + axes backgrounds
        old = fig.patch.get_facecolor()
        fig.patch.set_facecolor(face)
        undo.append(lambda c=old: fig.patch.set_facecolor(c))
        for ax in fig.get_axes():
            old = ax.get_facecolor()
            ax.set_facecolor(face)
            undo.append(lambda a=ax, c=old: a.set_facecolor(c))

        # all text: titles, axis labels, tick labels, legend entries
        for t in fig.findobj(Text):
            if t.get_bbox_patch() is not None:  # tooltip-style annotation
                continue
            old = t.get_color()
            t.set_color(fg)
            undo.append(lambda t=t, c=old: t.set_color(c))

        for ax in fig.get_axes():
            is_cbar = _export_is_colorbar_axes(ax)

            # tick marks, tick labels and grid lines (also reaches new ticks)
            orig = {}
            for name, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
                ticks = axis.get_major_ticks()
                if ticks:
                    orig[name] = (ticks[0].tick1line.get_color(),
                                  ticks[0].label1.get_color(),
                                  ticks[0].gridline.get_color())
            ax.tick_params(which="both", color=fg, labelcolor=fg, grid_color=fg)
            for name, (tc, lc, gc) in orig.items():
                undo.append(lambda a=ax, n=name, tc=tc, lc=lc, gc=gc:
                            a.tick_params(axis=n, which="both", color=tc,
                                          labelcolor=lc, grid_color=gc))

            # axes frame
            if is_cbar or frame == "line":
                for sp in ax.spines.values():
                    oc, ow = sp.get_edgecolor(), sp.get_linewidth()
                    sp.set_edgecolor(fg)
                    sp.set_linewidth(0.5 if is_cbar else 0.8)
                    undo.append(lambda s=sp, c=oc, w=ow:
                                (s.set_edgecolor(c), s.set_linewidth(w)))
            else:
                for sp in ax.spines.values():
                    vis = sp.get_visible()
                    sp.set_visible(False)
                    undo.append(lambda s=sp, v=vis: s.set_visible(v))

            # pale plot-line colours are unreadable on a light background
            if light_bg and not is_cbar:
                lines = list(ax.lines)
                leg = ax.get_legend()
                if leg is not None:
                    lines += list(leg.get_lines())
                for ln in lines:
                    oc = ln.get_color()
                    ln.set_color(_export_darken(oc))
                    undo.append(lambda l=ln, c=oc: l.set_color(c))

            # legend frame
            leg = ax.get_legend()
            if leg is not None:
                fr = leg.get_frame()
                of, oe = fr.get_facecolor(), fr.get_edgecolor()
                fr.set_facecolor(face)
                fr.set_edgecolor("none")
                undo.append(lambda f=fr, a=of, b=oe:
                            (f.set_facecolor(a), f.set_edgecolor(b)))

        # NB: with transparent=True matplotlib clears the axes patches, but an
        # explicit facecolor= taken from the figure would repaint it opaque —
        # that was the cause of the "transparent export does nothing" bug.
        fig.savefig(path, dpi=dpi, bbox_inches="tight",
                    transparent=transparent, facecolor=face, edgecolor="none")
    finally:
        for fn in reversed(undo):
            try:
                fn()
            except Exception:
                pass


class FigureTabMixin:
    """
    Mixin for QWidget-based matplotlib tabs (ContourTab, DeformedShapeTab, LinePlotTab).

    Usage in __init__:
        lay = QVBoxLayout(self)
        # ... build self._fig, self._ax, self._mpl (FigureCanvasQTAgg) ...
        lay.addWidget(self._mpl)
        self._ftm_init(self._fig, self._mpl, lay)   # ← attaches toolbar above canvas

    Usage at end of render():
        self._ftm_post_render(mesh, result, nid2idx, deform_scale,
                              field=field_array_or_None, quantity=qty_str_or_None)

    Concrete subclasses must declare as class attributes:
        info_signal      = Signal(str)
        status_signal    = Signal(str)
        selection_signal = Signal(list)
    """

    _ftm_hover_mode: str = "node"
    _ftm_export_frame: str = "hide"     # "line" keeps the axes frame in exports

    # ─────────────────────────────────── init ──────────────────────────────────
    def _ftm_init(self, fig, canvas, layout):
        self._ftm_fig    = fig
        self._ftm_canvas = canvas
        self._ftm_sel    = {}     # {("node"|"element", id): artist}
        self._ftm_cids   = []     # mpl event connection ids
        # hover KD-tree data — populated by _ftm_post_render
        self._ftm_ntree  = None
        self._ftm_etree  = None
        self._ftm_nids   = []
        self._ftm_ncoords= None
        self._ftm_ecents = None
        self._ftm_einfo  = []
        self._ftm_thresh = 0.05
        self._ftm_result = None
        self._ftm_nid2idx= {}
        self._ftm_field  = None
        self._ftm_qty    = None
        self._ftm_deform = 0.0
        self._ftm_mesh   = None
        self._ftm_annot  = None
        self._ftm_hilite = None
        self._ftm_build_toolbar(fig, canvas, layout)

    # ─────────────────────────────────── toolbar ───────────────────────────────
    def _ftm_build_toolbar(self, fig, canvas, layout):
        from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(2)

        nav = NavigationToolbar2QT(canvas, None)
        nav.setStyleSheet(
            f"QToolBar{{background:{C['bg1']};border:none;spacing:1px;}}"
            f"QToolButton{{background:{C['bg2']};border:1px solid {C['border']};"
            f"  border-radius:3px;padding:2px;color:{C['text']};min-width:22px;}}"
            f"QToolButton:hover{{background:{C['bg3']};}}"
            f"QToolButton:checked{{background:{C['bg3']};border-color:{C['accent3']};}}"
        )
        row.addWidget(nav)

        save_btn = QToolButton()
        save_btn.setText("⬇ Save…")
        save_btn.setPopupMode(QToolButton.InstantPopup)
        save_btn.setStyleSheet(
            f"QToolButton{{background:{C['bg2']};border:1px solid {C['border']};"
            f"  border-radius:3px;padding:3px 8px;"
            f"  color:{C['accent3']};font-weight:bold;font-size:11px;}}"
            f"QToolButton:hover{{background:{C['bg3']};}}"
            f"QToolButton::menu-indicator{{width:0px;}}"
        )
        m = QMenu(save_btn)
        m.setStyleSheet(
            f"QMenu{{background:{C['bg1']};color:{C['text']};"
            f"  border:1px solid {C['border']};padding:2px;}}"
            f"QMenu::item{{padding:5px 20px;}}"
            f"QMenu::item:selected{{background:{C['bg3']};}}"
        )
        for lbl, bg in SAVE_BACKGROUNDS:
            act = m.addAction(lbl)
            act.triggered.connect(lambda _=False, b=bg: self._ftm_save(b))
        save_btn.setMenu(m)
        row.addWidget(save_btn)
        row.addStretch()
        # insert toolbar row ABOVE the canvas (index 0 in layout)
        layout.insertLayout(0, row)

    def _ftm_save(self, bg):
        """Save figure with optional background override."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Figure", "",
            "PNG (*.png);;PDF (*.pdf);;SVG (*.svg);;All Files (*)")
        if not path:
            return
        save_figure(self._ftm_fig, path, bg,
                    hide=[self._ftm_annot, self._ftm_hilite],
                    frame=self._ftm_export_frame)

    # ─────────────────────────────────── post-render ───────────────────────────
    def _ftm_post_render(self, mesh, result, nid2idx,
                         deform_scale=0.0, field=None, quantity=None):
        """
        Build KD-trees from (deformed) node positions and wire mouse events.
        Call at the very end of render(), after the figure is drawn.
        """
        from scipy.spatial import cKDTree

        self._ftm_mesh   = mesh
        self._ftm_result = result
        self._ftm_nid2idx= nid2idx
        self._ftm_deform = deform_scale
        self._ftm_field  = field
        self._ftm_qty    = quantity

        nodes = mesh.nodes
        nids  = list(nodes.keys())
        coords = []
        for nid in nids:
            c = nodes[nid].coords.copy().astype(float)
            if result is not None and nid in nid2idx and deform_scale != 0.0:
                i = nid2idx[nid]
                ux_i = float(getattr(result, "ux", [0]*len(nid2idx))[i]) if hasattr(result, "ux") else 0.0
                uy_i = float(getattr(result, "uy", [0]*len(nid2idx))[i]) if hasattr(result, "uy") else 0.0
                c += np.array([ux_i, uy_i], dtype=float) * deform_scale
            coords.append(c)

        self._ftm_nids    = nids
        self._ftm_ncoords = np.array(coords) if coords else np.zeros((0, 2))
        self._ftm_ntree   = (cKDTree(self._ftm_ncoords)
                             if len(self._ftm_ncoords) > 0 else None)

        # Element centroids (deformed average of member nodes)
        ecents, einfo = [], []
        nid_pos = {nid: i for i, nid in enumerate(nids)}
        for elem in mesh.elements:
            valid_idx = [nid_pos[n] for n in elem.node_ids if n in nid_pos]
            if not valid_idx:
                continue
            ecents.append(self._ftm_ncoords[valid_idx].mean(axis=0))
            einfo.append(elem)
        self._ftm_ecents = np.array(ecents) if ecents else np.zeros((0, 2))
        self._ftm_einfo  = einfo
        self._ftm_etree  = (cKDTree(self._ftm_ecents)
                            if len(self._ftm_ecents) > 0 else None)

        # Pick threshold = 2.5% of bounding box diagonal
        if len(self._ftm_ncoords) > 1:
            xr = float(self._ftm_ncoords[:, 0].max() - self._ftm_ncoords[:, 0].min())
            yr = float(self._ftm_ncoords[:, 1].max() - self._ftm_ncoords[:, 1].min())
            self._ftm_thresh = 0.025 * max(xr, yr, 1e-6)
        else:
            self._ftm_thresh = 0.05

        # Annotation + node-highlight artist (recreated each render because
        # clf() destroys the old axes and all artists on them)
        ax = self._ax
        self._ftm_annot = ax.annotate(
            "", xy=(0, 0), xytext=(14, 14), textcoords="offset points",
            bbox=dict(boxstyle="round,pad=0.45", fc=C["bg2"], ec=C["accent"], lw=1),
            fontsize=8, color=C["text_hi"], zorder=20)
        self._ftm_annot.set_visible(False)

        self._ftm_hilite = ax.scatter([], [], c=C["hi_c"], s=80, zorder=18,
                                      linewidths=1.5, edgecolors="#ffffff")
        self._ftm_hilite.set_visible(False)

        # Clear old selection artists (axes were rebuilt by clf())
        self._ftm_sel.clear()

        # Disconnect stale event connections, wire fresh ones
        for cid in self._ftm_cids:
            try: self._ftm_canvas.mpl_disconnect(cid)
            except: pass
        self._ftm_cids = [
            self._ftm_canvas.mpl_connect("motion_notify_event", self._ftm_on_motion),
            self._ftm_canvas.mpl_connect("button_press_event",  self._ftm_on_click),
        ]

    def set_hover_mode(self, mode: str):
        """Called by MainWindow when inspector hover-mode button changes."""
        self._ftm_hover_mode = mode

    # ─────────────────────────────────── mouse ─────────────────────────────────
    def _ftm_on_motion(self, event):
        if event.inaxes != self._ax or event.xdata is None:
            return
        x, y = event.xdata, event.ydata
        if self._ftm_hover_mode == "node":
            self._ftm_hov_node(x, y)
        else:
            self._ftm_hov_elem(x, y)
        self._ftm_canvas.draw_idle()

    def _ftm_on_click(self, event):
        if event.inaxes != self._ax or event.button != 1 or event.xdata is None:
            return
        x, y = event.xdata, event.ydata
        ctrl = bool(QApplication.keyboardModifiers() & Qt.ControlModifier)
        if not ctrl:
            self._ftm_clear_sel()
        if self._ftm_hover_mode == "node":
            self._ftm_click_node(x, y)
        else:
            self._ftm_click_elem(x, y)
        self.selection_signal.emit(list(self._ftm_sel.keys()))
        self._ftm_canvas.draw_idle()

    def _ftm_hov_node(self, x, y):
        if self._ftm_ntree is None:
            return
        dist, idx = self._ftm_ntree.query([x, y])
        if dist < self._ftm_thresh * 3:
            nid   = self._ftm_nids[idx]
            coord = self._ftm_ncoords[idx]
            self._ftm_hilite.set_offsets([coord])
            self._ftm_hilite.set_visible(True)
            self._ftm_annot.xy = coord
            self._ftm_annot.set_text(f"Node {nid}\n({coord[0]:.4f},{coord[1]:.4f})")
            self._ftm_annot.set_visible(True)
            self.info_signal.emit(self._ftm_node_html(nid, idx))
            self.status_signal.emit(f"Node {nid}  ({coord[0]:.4f},{coord[1]:.4f})")
        else:
            self._ftm_hilite.set_visible(False)
            self._ftm_annot.set_visible(False)

    def _ftm_hov_elem(self, x, y):
        if self._ftm_etree is None:
            return
        _, idx = self._ftm_etree.query([x, y])
        elem   = self._ftm_einfo[idx]
        cent   = self._ftm_ecents[idx]
        self._ftm_hilite.set_visible(False)
        self._ftm_annot.xy = cent
        self._ftm_annot.set_text(f"Elem {elem.id}\n{elem.etype}")
        self._ftm_annot.set_visible(True)
        self.info_signal.emit(self._ftm_elem_html(elem))
        self.status_signal.emit(f"Element {elem.id}  [{elem.etype}]")

    def _ftm_click_node(self, x, y):
        if self._ftm_ntree is None:
            return
        dist, idx = self._ftm_ntree.query([x, y])
        if dist > self._ftm_thresh * 4:
            return
        nid   = self._ftm_nids[idx]
        coord = self._ftm_ncoords[idx]
        key   = ("node", nid)
        if key in self._ftm_sel:
            try: self._ftm_sel.pop(key).remove()
            except: self._ftm_sel.pop(key, None)
        else:
            art = self._ax.scatter([coord[0]], [coord[1]],
                                   c=C["sel_c"], s=60, zorder=15, linewidths=0)
            self._ftm_sel[key] = art

    def _ftm_click_elem(self, x, y):
        if self._ftm_etree is None:
            return
        _, idx = self._ftm_etree.query([x, y])
        elem   = self._ftm_einfo[idx]
        key    = ("element", elem.id)
        if key in self._ftm_sel:
            try: self._ftm_sel.pop(key).remove()
            except: self._ftm_sel.pop(key, None)
        else:
            from matplotlib.patches import Polygon as _MPoly
            from .kernel import boundary_order
            nid_pos = {nid: i for i, nid in enumerate(self._ftm_nids)}
            bo  = boundary_order(elem)
            pts = [self._ftm_ncoords[nid_pos[elem.node_ids[i]]]
                   for i in bo if elem.node_ids[i] in nid_pos]
            if len(pts) >= 3:
                art = _MPoly(np.array(pts), closed=True, fc=C["sel_c"],
                             ec="#ffff00", alpha=0.45, zorder=12, lw=1.2)
                self._ax.add_patch(art)
                self._ftm_sel[key] = art

    def _ftm_clear_sel(self):
        for art in self._ftm_sel.values():
            try: art.remove()
            except: pass
        self._ftm_sel.clear()

    # ─────────── rich info HTML — subclasses override ──────────────────────────
    def _ftm_node_html(self, nid, idx) -> str:
        coord = self._ftm_ncoords[idx]
        return (f"<b style='color:{C['accent']}'>Node {nid}</b>"
                f"<br>x={coord[0]:.6f}<br>y={coord[1]:.6f}")

    def _ftm_elem_html(self, elem) -> str:
        return (f"<b style='color:{C['accent2']}'>Element {elem.id}</b>"
                f"<br>{elem.etype}"
                f"<br>Nodes: {', '.join(str(n) for n in elem.node_ids)}")


# ══════════════════════════════════════════════════════════════════════════════
#  Centre-area display widgets (live inside canvas tab widget)
# ══════════════════════════════════════════════════════════════════════════════

def _compute_contour_data(mesh, result, quantity: str, cmap: str,
                          refinement: int = 10, nodal_avg: bool = True,
                          unit: Optional[str] = None,
                          vmin: Optional[float] = None, vmax: Optional[float] = None,
                          progress_callback=None, cancel_check=None) -> Optional[dict]:
    """Heavy numeric fill-construction for ContourTab.render() — the
    per-element smooth-sampling loop that used to run inline inside
    render(). Factored out to a pure numpy/matplotlib.tri function (no
    Qt widget or live Figure/Axes ever touched here) so MainWindow can
    run it on a background QThread while ContourTab.apply_computed()
    does the actual (fast) drawing on the GUI thread afterwards.

    progress_callback(pct:int, text:str) and cancel_check() (raises
    PlotCancelled if the user hit Cancel) are both optional — a caller
    on the GUI thread (e.g. ContourTab.render()'s synchronous fallback)
    can simply omit them.

    Returns a plain dict for apply_computed(), or None if mesh/result
    aren't usable at all (caller shows nothing)."""
    if result is None or mesh is None:
        return None

    nodes    = mesh.nodes
    node_ids = result.node_ids
    nid2idx  = {nid: i for i, nid in enumerate(node_ids)}
    disp_unit, qty_scale, qty_offset = _unit_conv_factors(quantity, unit)

    def _conv(arr):
        return np.asarray(arr, dtype=float) * qty_scale + qty_offset

    field = _conv(_get_field(result, quantity))
    label, _base_unit = QTY_LABELS.get(quantity, (quantity, ""))
    unit_disp = f"[{disp_unit}]" if disp_unit and disp_unit != "-" else ""

    if len(field) == 0:
        return dict(nid2idx=nid2idx, field=field, empty_title="No result data")

    elems = mesh.elements
    if not elems:
        return dict(nid2idx=nid2idx, field=field, empty_title=None)

    # ── Build per-element metadata ────────────────────────────────────
    elem_data = []
    for ei, elem in enumerate(elems):
        nids_e  = elem.node_ids
        nn_e    = len(nids_e)
        etype_e = str(getattr(elem, "etype", "")).lower()
        is_q_e  = any(k in etype_e for k in ("quad", "quadrilateral"))
        eorder_e= 2 if ((is_q_e and nn_e >= 8) or (not is_q_e and nn_e >= 6)) else 1
        nn_use  = (8 if (is_q_e and eorder_e==2) else
                   4 if is_q_e else
                   6 if eorder_e==2 else 3)
        idxs = [nid2idx.get(n) for n in nids_e[:nn_use]]
        if None in idxs or len(idxs) < nn_use:
            continue
        coords_elem = np.array([nodes[n].coords for n in nids_e[:nn_use]])
        elem_data.append((ei, elem, coords_elem, np.array(idxs),
                           is_q_e, eorder_e, nn_use, nids_e))

    if not elem_data:
        return dict(nid2idx=nid2idx, field=field, empty_title="No plottable elements")

    n_elems = len(elem_data)

    def _tick(i, phase_frac, phase_label):
        if cancel_check:
            cancel_check()
        if progress_callback and (i % 25 == 0 or i == n_elems - 1):
            pct = int(100 * phase_frac * (i + 1) / n_elems)
            progress_callback(min(pct, 99), f"{phase_label} {i + 1}/{n_elems}")

    # ── Global min/max (auto, from data) ────────────────────────────────
    if nodal_avg:
        global_min, global_max = float("inf"), float("-inf")
        for i, (ei, elem, coords_elem, idxs, is_q_e, eorder_e, nn_use, nids_e) in enumerate(elem_data):
            _tick(i, 0.5, "Scanning data range")
            try:
                s = field[idxs]
                fn = _sample_tri_smooth if not is_q_e else _sample_quad_smooth
                kw = dict(n_subdiv=max(4, refinement)) if not is_q_e else dict(n_subdiv=max(4, refinement//2))
                _, _, z_s, _ = fn(coords_elem, s, **kw)
                if z_s.size > 0:
                    global_min = min(global_min, float(z_s.min()))
                    global_max = max(global_max, float(z_s.max()))
            except Exception:
                pass
    else:
        _en_range = _get_elem_nodal_field(result, quantity)
        _all_range = []
        if _en_range:
            for (ei, *_rest) in elem_data:
                if ei < len(_en_range) and _en_range[ei] is not None:
                    _all_range.extend(_conv(_en_range[ei]).tolist())
        if not _all_range:
            for (ei, elem, coords_elem, idxs, *_rest) in elem_data:
                _all_range.extend(field[idxs].tolist())
        vals = np.array(_all_range)
        global_min = float(vals.min()) if vals.size else 0.0
        global_max = float(vals.max()) if vals.size else 1.0

    if global_min == global_max:
        global_max = global_min + 1.0

    last_auto_range = (float(global_min), float(global_max))

    if vmin is not None:
        global_min = float(vmin)
    if vmax is not None:
        global_max = float(vmax)
    if global_min >= global_max:
        global_max = global_min + 1.0

    # ── Fill data ─────────────────────────────────────────────────────
    import matplotlib.tri as mtri
    edge_segments = []
    gauss_xy      = []
    triang = None; z_flat = None

    if nodal_avg:
        all_x_tri, all_y_tri, all_z_tri, all_tris_tri = [], [], [], []
        tri_offset = 0
        for i, (ei, elem, coords_elem, idxs, is_q_e, eorder_e, nn_use, nids_e) in enumerate(elem_data):
            _tick(i, 1.0 if not nodal_avg else 0.5, "Building fill")
            s = field[idxs]
            try:
                if not is_q_e:
                    x_s, y_s, z_s, t_s = _sample_tri_smooth(coords_elem, s, n_subdiv=max(4, refinement))
                else:
                    x_s, y_s, z_s, t_s = _sample_quad_smooth(coords_elem, s, n_subdiv=max(4, refinement//2))
                all_x_tri.append(x_s); all_y_tri.append(y_s); all_z_tri.append(z_s)
                all_tris_tri.append(t_s + tri_offset); tri_offset += len(x_s)
            except Exception:
                pass
            bx, by = _boundary_pts_deformed(elem, nids_e[:nn_use], coords_elem)
            pts = np.column_stack([bx, by])
            edge_segments.extend(np.stack([pts[:-1], pts[1:]], axis=1).tolist())
            for (gx_p, gy_p) in _gauss_points_physical(
                    elem, nodes, result=result, nid2idx=None,
                    deform_scale=0.0, elem_idx=ei):
                gauss_xy.append((gx_p, gy_p))
        if all_x_tri:
            triang = mtri.Triangulation(
                np.concatenate(all_x_tri), np.concatenate(all_y_tri), np.vstack(all_tris_tri))
            z_flat = np.concatenate(all_z_tri)
    else:
        elem_nodal = _get_elem_nodal_field(result, quantity)
        all_x_tri2, all_y_tri2, all_z_tri2, all_tris_tri2 = [], [], [], []
        tri_offset2 = 0
        for i, (ei, elem, coords_elem, idxs, is_q_e, eorder_e, nn_use, nids_e) in enumerate(elem_data):
            _tick(i, 0.5, "Building fill")
            bx, by = _boundary_pts_deformed(elem, nids_e[:nn_use], coords_elem)
            pts = np.column_stack([bx, by])
            edge_segments.extend(np.stack([pts[:-1], pts[1:]], axis=1).tolist())
            for (gx_p, gy_p) in _gauss_points_physical(
                    elem, nodes, result=result, nid2idx=None,
                    deform_scale=0.0, elem_idx=ei):
                gauss_xy.append((gx_p, gy_p))

            scalar_local = None
            if elem_nodal is not None and ei < len(elem_nodal):
                en = _conv(elem_nodal[ei])
                if len(en) >= nn_use:
                    scalar_local = en[:nn_use]
                elif len(en) >= 3:
                    scalar_local = np.concatenate(
                        [en, np.full(nn_use - len(en), en[-1])])
            if scalar_local is None:
                scalar_local = field[idxs].astype(float)

            try:
                if not is_q_e:
                    x_s, y_s, z_s, t_s = _sample_tri_smooth(
                        coords_elem, scalar_local, n_subdiv=max(4, refinement))
                else:
                    x_s, y_s, z_s, t_s = _sample_quad_smooth(
                        coords_elem, scalar_local, n_subdiv=max(4, refinement//2))
                all_x_tri2.append(x_s); all_y_tri2.append(y_s); all_z_tri2.append(z_s)
                all_tris_tri2.append(t_s + tri_offset2); tri_offset2 += len(x_s)
            except Exception:
                pass

        if all_x_tri2:
            triang = mtri.Triangulation(
                np.concatenate(all_x_tri2), np.concatenate(all_y_tri2),
                np.vstack(all_tris_tri2))
            z_flat = np.concatenate(all_z_tri2)

    nx = np.array([nodes[n].coords[0] for n in node_ids if n in nodes])
    ny = np.array([nodes[n].coords[1] for n in node_ids if n in nodes])

    if progress_callback:
        progress_callback(100, "Finalizing…")

    return dict(
        nid2idx=nid2idx, field=field, empty_title=None,
        triang=triang, z=z_flat, edge_segments=edge_segments, gauss_xy=gauss_xy,
        node_x=nx, node_y=ny,
        global_min=global_min, global_max=global_max, last_auto_range=last_auto_range,
        disp_unit=disp_unit, unit_disp=unit_disp, label=label,
    )


class ContourTab(FigureTabMixin, QWidget):
    """Contour plot — full toolbar, background-aware save, node/element hover & select."""
    info_signal      = Signal(str)
    status_signal    = Signal(str)
    selection_signal = Signal(list)

    def __init__(self):
        QWidget.__init__(self)
        self._result = None
        self._mesh   = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        try:
            from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
            from matplotlib.figure import Figure
            self._fig = Figure(facecolor=C["bg0"])
            self._ax  = self._fig.add_subplot(111)
            self._mpl = FigureCanvasQTAgg(self._fig)
            self._mpl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            lay.addWidget(self._mpl)
            self._ftm_init(self._fig, self._mpl, lay)   # toolbar above canvas
            self._has_mpl = True
        except Exception:
            self._has_mpl = False
            lay.addWidget(QLabel("matplotlib not available"))

    # Override info HTML to include the plotted field value at hover
    def _ftm_node_html(self, nid, idx) -> str:
        coord = self._ftm_ncoords[idx]
        r, nid2idx = self._ftm_result, self._ftm_nid2idx
        lines = [f"<b style='color:{C['accent']}'>Node {nid}</b>",
                 f"x={coord[0]:.6f}  y={coord[1]:.6f}"]
        if r is not None and nid in nid2idx:
            i = nid2idx[nid]
            if self._ftm_field is not None:
                lab, _base_unit = QTY_LABELS.get(self._ftm_qty, (self._ftm_qty or "", ""))
                disp_unit = getattr(self, '_unit', None) or _base_unit.strip("[]")
                lines.append(f"<b>{lab}:</b> {self._ftm_field[i]:.4g} {disp_unit}")
            if getattr(r, 'kind', '') == 'thermal':
                T = getattr(r, 'T', None)
                if T is not None and i < len(T):
                    lines.append(f"T={T[i]:.4g} K")
                qx = getattr(r, 'node_qx', None); qy = getattr(r, 'node_qy', None)
                if qx is not None and i < len(qx):
                    lines += [f"qx={qx[i]:.4g} W/m²", f"qy={qy[i]:.4g} W/m²"]
            else:
                ux = getattr(r, 'ux', None); uy = getattr(r, 'uy', None)
                if ux is not None and i < len(ux):
                    lines += [f"ux={ux[i]:.4g} m", f"uy={uy[i]:.4g} m"]
        return "<br>".join(lines)

    def _ftm_elem_html(self, elem) -> str:
        lab, _base_unit = QTY_LABELS.get(self._ftm_qty, (self._ftm_qty or "", ""))
        disp_unit = getattr(self, '_unit', None) or _base_unit.strip("[]")
        idxs = [self._ftm_nid2idx[n] for n in elem.node_ids if n in self._ftm_nid2idx]
        val_str = ""
        if idxs and self._ftm_field is not None:
            val_str = (f"<br><b>{lab} (avg):</b>"
                       f" {float(self._ftm_field[idxs].mean()):.4g} {disp_unit}")
        return (f"<b style='color:{C['accent2']}'>Element {elem.id}</b>"
                f"<br>{elem.etype}"
                f"<br>Nodes: {', '.join(str(n) for n in elem.node_ids)}{val_str}")

    # ------------------------------------------------------------------
    def set_nodes_visible(self, vis: bool):
        """Toggle node scatter in postproc tab (mirroring MeshCanvas)."""
        self._nodes_visible = vis
        if hasattr(self, '_node_scatter') and self._node_scatter is not None:
            self._node_scatter.set_visible(vis)
            self._mpl.draw_idle()

    def get_last_auto_range(self):
        """Return the (min, max) data range from the most recent render, in
        whatever display unit that render used — or None if nothing has
        been rendered yet. Backs the settings panel's 'Use Current Data
        Range' button."""
        return getattr(self, '_last_auto_range', None)

    def set_gauss_visible(self, vis: bool, gauss: str = 'Enhanced'):
        # Toggle Gauss-point display; re-render if scatter not yet created
        self._gauss_visible = vis
        self._gauss_setting = gauss
        if hasattr(self, '_gauss_scatter') and self._gauss_scatter is not None:
            self._gauss_scatter.set_visible(vis)
            self._mpl.draw_idle()
        elif vis and getattr(self, '_mesh', None) is not None and getattr(self, '_result', None) is not None:
            from .app_globals import app_settings
            last = getattr(self, '_last_render_kwargs', {})
            self.render(self._mesh, self._result,
                        getattr(self, '_qty', 'vmises'),
                        getattr(self, '_cmap', app_settings.get('result_colormap', 'jet')),
                        **last)

    def render(self, mesh, result, quantity: str, cmap: str,
               refinement: int = 10, gauss: str = 'Enhanced',
               nodal_avg: bool = True, unit: Optional[str] = None,
               vmin: Optional[float] = None, vmax: Optional[float] = None,
               cbar_format: str = "Scientific", title: Optional[str] = None):
        """
        Synchronous convenience wrapper: runs _compute_contour_data() inline
        on the calling thread, then apply_computed() to draw it. Used by
        callers that don't go through MainWindow's background dispatch
        (console/script use, restoring a saved model, the Gauss-point
        toggle's implicit re-render). Interactive Apply clicks go through
        MainWindow._pp_render_one, which runs _compute_contour_data() on a
        QThread and calls apply_computed() here once it's done, so the GUI
        never blocks on a large/high-refinement mesh.

        unit         : display unit name (e.g. "MPa", "°C") — see
                       units_for_qty(quantity) for the valid choices. None
                       falls back to that quantity's base SI unit.
        vmin, vmax   : fixed colourbar limits, given in the *display* unit
                       chosen above. None on either means auto-scale that
                       end from the data, matching the previous behaviour.
        cbar_format  : how colourbar tick numbers are formatted — one of
                       "Scientific", "Auto", "Fixed (2 dp)", "Fixed (4 dp)",
                       "Plain integer". See _fmt_cbar_tick().
        title        : custom plot title. None/empty keeps the previous
                       auto-generated title (quantity, range, averaging mode).
        """
        self._last_render_kwargs = dict(
            refinement=refinement, gauss=gauss, nodal_avg=nodal_avg,
            unit=unit, vmin=vmin, vmax=vmax,
            cbar_format=cbar_format, title=title)
        if not self._has_mpl or result is None:
            self._mesh = mesh; self._result = result
            self._qty = quantity; self._cmap = cmap
            return
        data = _compute_contour_data(mesh, result, quantity, cmap, refinement,
                                     nodal_avg, unit, vmin, vmax)
        self.apply_computed(mesh, result, quantity, cmap, nodal_avg, vmin, vmax,
                            cbar_format, title, data)

    def apply_computed(self, mesh, result, quantity: str, cmap: str,
                       nodal_avg: bool, vmin: Optional[float], vmax: Optional[float],
                       cbar_format: str, title: Optional[str], data: Optional[dict]):
        """Fast draw phase — consumes the dict returned by
        _compute_contour_data() (built either inline or on a background
        QThread) and does all the actual matplotlib Figure/Axes/Canvas
        work, which must stay on the GUI thread. This is the only part of
        a Contour render that touches self._fig/self._ax/self._mpl."""
        self._mesh = mesh; self._result = result
        self._qty = quantity; self._cmap = cmap
        if not self._has_mpl or result is None or data is None:
            return

        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection

        self._fig.clf()
        ax = self._fig.add_subplot(111)
        self._ax = ax
        ax.set_facecolor(C["bg0"])
        self._fig.patch.set_facecolor(C["bg0"])

        nid2idx = data["nid2idx"]
        field   = data["field"]

        if data.get("empty_title") is not None:
            ax.set_title(data["empty_title"], color=C["text_dim"])
            self._mpl.draw()
            return
        if data.get("triang") is None:
            self._mpl.draw()
            return

        global_min = data["global_min"]; global_max = data["global_max"]
        disp_unit  = data["disp_unit"];  unit_disp  = data["unit_disp"]
        label      = data["label"]
        self._unit = disp_unit
        self._last_auto_range = data["last_auto_range"]

        norm = plt.Normalize(vmin=global_min, vmax=global_max)
        ax.tripcolor(data["triang"], data["z"], cmap=cmap, norm=norm,
                     shading='gouraud', zorder=2)

        edge_segments = data["edge_segments"]
        if edge_segments:
            ax.add_collection(LineCollection(edge_segments, colors=C['elem_e'],
                                             linewidths=0.8, zorder=5, alpha=0.9))

        self._node_scatter = ax.scatter(data["node_x"], data["node_y"],
                                        c=C['node_c'], s=8, zorder=7, linewidths=0)
        self._node_scatter.set_visible(getattr(self, '_nodes_visible', True))

        gauss_xy = data["gauss_xy"]
        if gauss_xy:
            gxs, gys = zip(*gauss_xy)
            self._gauss_scatter = ax.scatter(gxs, gys, c='#ff3300', s=120,
                                             marker='+', linewidths=1.5,
                                             zorder=9)
            self._gauss_scatter.set_visible(getattr(self, '_gauss_visible', False))
        else:
            self._gauss_scatter = None

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cb = self._fig.colorbar(sm, ax=ax, shrink=0.7, pad=0.02)
        ticks = np.linspace(global_min, global_max, 6)
        cb.set_ticks(ticks)
        cb.ax.set_yticklabels([_fmt_cbar_tick(v, cbar_format) for v in ticks],
                              color=C["text_dim"], fontsize=7)
        cb.set_label(f"{label} {unit_disp}", color=C["text_dim"], fontsize=8)
        cb.ax.yaxis.set_tick_params(color=C["text_dim"])

        ax.autoscale_view()
        ax.set_aspect("equal"); ax.margins(0.05)
        clip_note = "  (fixed range)" if (vmin is not None or vmax is not None) else ""
        if title:
            plot_title = title
        else:
            plot_title = (
                f"{label}  [{global_min:.4g} … {global_max:.4g} {disp_unit}]"
                f"  ({'nodal avg' if nodal_avg else 'no averaging'}){clip_note}")
        ax.set_title(plot_title, color=C["text_dim"], fontsize=9, pad=6)
        ax.tick_params(colors=C["text_dim"])
        for sp in ax.spines.values():
            sp.set_edgecolor(C["border"])

        self._fig.tight_layout(pad=1.0)
        self._ftm_post_render(mesh, result, nid2idx, 0.0,
                              field=field, quantity=quantity)
        self._mpl.draw()


class DeformedShapeTab(FigureTabMixin, QWidget):
    """Deformed shape — toolbar, background-aware save, node/element hover & select."""
    info_signal      = Signal(str)
    status_signal    = Signal(str)
    selection_signal = Signal(list)

    def __init__(self):
        QWidget.__init__(self)
        self._result = None
        self._mesh   = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        try:
            from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
            from matplotlib.figure import Figure
            self._fig = Figure(facecolor=C["bg0"])
            self._ax  = self._fig.add_subplot(111)
            self._mpl = FigureCanvasQTAgg(self._fig)
            self._mpl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            lay.addWidget(self._mpl)
            self._ftm_init(self._fig, self._mpl, lay)
            self._has_mpl = True
        except Exception:
            self._has_mpl = False
            lay.addWidget(QLabel("matplotlib not available"))

    def _ftm_node_html(self, nid, idx) -> str:
        coord = self._ftm_ncoords[idx]
        r, nid2idx = self._ftm_result, self._ftm_nid2idx
        lines = [f"<b style='color:{C['accent']}'>Node {nid}</b>",
                 f"x={coord[0]:.6f}  y={coord[1]:.6f}"]
        if r is not None and nid in nid2idx:
            i = nid2idx[nid]
            lines += [f"ux={r.ux[i]:.4g} m",
                      f"uy={r.uy[i]:.4g} m",
                      f"|u|={r.u_mag[i]:.4g} m"]
        return "<br>".join(lines)

    def _ftm_elem_html(self, elem) -> str:
        r, nid2idx = self._ftm_result, self._ftm_nid2idx
        idxs = [nid2idx[n] for n in elem.node_ids if n in nid2idx]
        disp = (f"<br><b>|u| (avg):</b> {float(r.u_mag[idxs].mean()):.4g} m"
                if r is not None and idxs else "")
        return (f"<b style='color:{C['accent2']}'>Element {elem.id}</b>"
                f"<br>{elem.etype}"
                f"<br>Nodes: {', '.join(str(n) for n in elem.node_ids)}{disp}")


    # ------------------------------------------------------------------
    def set_nodes_visible(self, vis: bool):
        self._nodes_visible = vis
        if hasattr(self, '_node_scatter') and self._node_scatter is not None:
            self._node_scatter.set_visible(vis)
            self._mpl.draw_idle()

    def set_gauss_visible(self, vis: bool, gauss: str = 'Enhanced'):
        self._gauss_visible = vis
        self._gauss_setting = gauss
        if hasattr(self, '_gauss_scatter') and self._gauss_scatter is not None:
            self._gauss_scatter.set_visible(vis)
            self._mpl.draw()   # draw() not draw_idle() — ensures immediate repaint

    def render(self, mesh, result, deform_scale: float,
               show_undeformed: bool = True, refinement: int = 10,
               gauss: str = 'Enhanced'):
        """
        Deformed shape: semi-transparent yellow fill + crisp orange boundary edges.
        Node markers follow the Inspector's "Nodes" button (set_nodes_visible).
        Handles both 2D (tri/quad) and 1D (truss/beam) elements.
        Beam deformed shape uses Hermitian shape functions (from post.py logic).
        Not available for thermal results.
        """
        self._mesh = mesh; self._result = result
        if not self._has_mpl or result is None:
            return
        if getattr(result, 'kind', '') == 'thermal':
            self._fig.clf()
            ax = self._fig.add_subplot(111)
            ax.set_facecolor(C["bg0"]); self._fig.patch.set_facecolor(C["bg0"])
            ax.text(0.5, 0.5, "Deformed shape is not available\nfor Heat Transfer results.",
                    ha='center', va='center', color=C.get('text_dim', '#888'),
                    fontsize=12, transform=ax.transAxes)
            ax.axis('off'); self._mpl.draw(); return

        from matplotlib.collections import LineCollection
        from matplotlib.patches import Polygon as MPoly

        self._fig.clf()
        ax = self._fig.add_subplot(111)
        self._ax = ax
        ax.set_facecolor(C["bg0"])
        self._fig.patch.set_facecolor(C["bg0"])

        nodes    = mesh.nodes
        node_ids = result.node_ids
        nid2idx  = {nid: i for i, nid in enumerate(node_ids)}
        elems    = mesh.elements
        if not elems:
            self._mpl.draw(); return

        # Detect 1D vs 2D mesh from first element
        sample = elems[0]
        nn_s    = len(sample.node_ids)
        etype_s = str(getattr(sample, 'etype', '')).lower()
        is_1d_mesh = (nn_s in (2, 3) and 'tri' not in etype_s and 'quad' not in etype_s)

        undef_segs = []
        def_segs   = []
        gauss_xy   = []

        if is_1d_mesh:
            # ── 1D truss/beam deformed shape ──────────────────────────────
            # Check if beam DOFs (rotation) are available
            has_rotation = hasattr(result, 'ur') and result.ur is not None and len(result.ur) > 0

            for elem in elems:
                nids = elem.node_ids
                nn   = len(nids)
                if nn < 2: continue

                # Undeformed line
                n1, n2 = nids[0], nids[1]
                if n1 not in nodes or n2 not in nodes: continue
                p1_orig = nodes[n1].coords.astype(float)
                p2_orig = nodes[n2].coords.astype(float)

                if show_undeformed:
                    undef_segs.append([p1_orig, p2_orig])

                # Deformed node positions
                i1 = nid2idx.get(n1); i2 = nid2idx.get(n2)
                if i1 is None or i2 is None: continue

                p1_def = p1_orig + np.array([result.ux[i1], result.uy[i1]]) * deform_scale
                p2_def = p2_orig + np.array([result.ux[i2], result.uy[i2]]) * deform_scale

                if not has_rotation:
                    # Truss: straight line between deformed endpoints
                    def_segs.append([p1_def, p2_def])
                elif nn == 2:
                    # Linear beam: Hermitian cubic shape functions (matches post.py exactly)
                    L_vec = p2_orig - p1_orig
                    L = float(np.linalg.norm(L_vec))
                    if L < 1e-15: continue
                    theta = float(np.arctan2(L_vec[1], L_vec[0]))
                    c, s = np.cos(theta), np.sin(theta)

                    # Rotation matrices (post.py style)
                    T = np.array([[c, s, 0, 0, 0, 0],
                                  [-s, c, 0, 0, 0, 0],
                                  [0, 0, 1, 0, 0, 0],
                                  [0, 0, 0, c, s, 0],
                                  [0, 0, 0, -s, c, 0],
                                  [0, 0, 0, 0, 0, 1]])
                    T_inv = np.array([[c, -s], [s, c]])

                    # Scaled global displacements (not + position, just displacements)
                    disp_global = np.array([[result.ux[i1]*deform_scale],
                                            [result.uy[i1]*deform_scale],
                                            [float(result.ur[i1])*deform_scale],
                                            [result.ux[i2]*deform_scale],
                                            [result.uy[i2]*deform_scale],
                                            [float(result.ur[i2])*deform_scale]])
                    disp_local = T @ disp_global

                    n_pts = max(30, refinement * 5)
                    xi_range = np.linspace(0.0, L, n_pts)
                    def_pts = []
                    for xi in xi_range:
                        # post.py calculate_coordinates for linear beam
                        N1 = 1 - xi/L
                        N2 = 1 - 3*(xi/L)**2 + 2*(xi/L)**3
                        N3 = xi - 2*xi**2/L + xi**3/L**2
                        N4 = xi/L
                        N5 = 3*(xi/L)**2 - 2*(xi/L)**3
                        N6 = -(xi**2)/L + xi**3/L**2
                        X = N1*disp_local[0,0] + N4*disp_local[3,0]
                        Y = N2*disp_local[1,0] + N3*disp_local[2,0] + N5*disp_local[4,0] + N6*disp_local[5,0]
                        U_local = np.array([[X], [Y]])
                        U_global = T_inv @ U_local
                        # Parametric undeformed position along element
                        t = xi / L
                        gx = U_global[0,0] + p1_orig[0] + t*(p2_orig[0]-p1_orig[0])
                        gy = U_global[1,0] + p1_orig[1] + t*(p2_orig[1]-p1_orig[1])
                        def_pts.append([gx, gy])

                    def_pts = np.array(def_pts)
                    segs = np.stack([def_pts[:-1], def_pts[1:]], axis=1)
                    def_segs.extend(segs.tolist())

                else:
                    # Quadratic beam (3 nodes): shape functions exactly from post.py
                    n3 = nids[2]
                    if n3 not in nodes: continue
                    i3 = nid2idx.get(n3)
                    if i3 is None: continue

                    L_vec = p2_orig - p1_orig
                    L = float(np.linalg.norm(L_vec))
                    if L < 1e-15: continue
                    theta = float(np.arctan2(L_vec[1], L_vec[0]))
                    c, s = np.cos(theta), np.sin(theta)

                    T = np.array([[c, s, 0, 0, 0, 0, 0, 0, 0],
                                  [-s, c, 0, 0, 0, 0, 0, 0, 0],
                                  [0, 0, 1, 0, 0, 0, 0, 0, 0],
                                  [0, 0, 0, c, s, 0, 0, 0, 0],
                                  [0, 0, 0, -s, c, 0, 0, 0, 0],
                                  [0, 0, 0, 0, 0, 1, 0, 0, 0],
                                  [0, 0, 0, 0, 0, 0, c, s, 0],
                                  [0, 0, 0, 0, 0, 0, -s, c, 0],
                                  [0, 0, 0, 0, 0, 0, 0, 0, 1]])
                    T_inv = np.array([[c, -s], [s, c]])

                    disp_global = np.array([
                        [result.ux[i1]*deform_scale],
                        [result.uy[i1]*deform_scale],
                        [float(result.ur[i1])*deform_scale],
                        [result.ux[i2]*deform_scale],
                        [result.uy[i2]*deform_scale],
                        [float(result.ur[i2])*deform_scale],
                        [result.ux[i3]*deform_scale],
                        [result.uy[i3]*deform_scale],
                        [float(result.ur[i3])*deform_scale],
                    ])
                    disp_local = T @ disp_global

                    n_pts = max(40, refinement * 5)
                    xi_range = np.linspace(0.0, L, n_pts)
                    def_pts = []
                    for xi in xi_range:
                        # post.py calculate_coordinates for quadratic beam
                        N1 = 2*xi**2/L**2 - 3*xi/L + 1
                        N2 = 66*xi**3/L**3 - 23*xi**2/L**2 - 68*xi**4/L**4 + 24*xi**5/L**5 + 1
                        N3 = xi - 6*xi**2/L + 13*xi**3/L**2 - 12*xi**4/L**3 + 4*xi**5/L**4
                        N4 = 2*xi**2/L**2 - xi/L
                        N5 = 7*xi**2/L**2 - 34*xi**3/L**3 + 52*xi**4/L**4 - 24*xi**5/L**5
                        N6 = 5*xi**3/L**2 - xi**2/L - 8*xi**4/L**3 + 4*xi**5/L**4
                        N7 = 4*xi/L - 4*xi**2/L**2
                        N8 = 16*xi**2/L**2 - 32*xi**3/L**3 + 16*xi**4/L**4
                        N9 = 32*xi**3/L**2 - 8*xi**2/L - 40*xi**4/L**3 + 16*xi**5/L**4
                        X = N1*disp_local[0,0] + N4*disp_local[3,0] + N7*disp_local[6,0]
                        Y = (N2*disp_local[1,0] + N3*disp_local[2,0] +
                             N5*disp_local[4,0] + N6*disp_local[5,0] +
                             N8*disp_local[7,0] + N9*disp_local[8,0])
                        U_local = np.array([[X], [Y]])
                        U_global = T_inv @ U_local
                        t = xi / L
                        gx = U_global[0,0] + p1_orig[0] + t*(p2_orig[0]-p1_orig[0])
                        gy = U_global[1,0] + p1_orig[1] + t*(p2_orig[1]-p1_orig[1])
                        def_pts.append([gx, gy])

                    def_pts = np.array(def_pts)
                    segs = np.stack([def_pts[:-1], def_pts[1:]], axis=1)
                    def_segs.extend(segs.tolist())

        else:
            # ── 2D tri/quad deformed shape (original logic) ───────────────
            for elem in elems:
                nids   = elem.node_ids
                nn     = len(nids)
                etype_e= str(getattr(elem, 'etype', '')).lower()
                is_q   = any(k in etype_e for k in ('quad', 'quadrilateral'))
                eorder = 2 if ((is_q and nn >= 8) or (not is_q and nn >= 6)) else 1
                nn_use = (8 if (is_q and eorder==2) else
                          4 if is_q else
                          6 if eorder==2 else 3)

                idxs = [nid2idx.get(n) for n in nids[:nn_use]]
                if None in idxs or len(idxs) < nn_use:
                    continue

                # Deformed coords
                coords_def = np.array([
                    [nodes[n].coords[0] + result.ux[nid2idx[n]] * deform_scale,
                     nodes[n].coords[1] + result.uy[nid2idx[n]] * deform_scale]
                    for n in nids[:nn_use]
                ])
                # Undeformed corner coords (always linear polygon for undeformed)
                n_corners = 4 if is_q else 3
                corners_orig = np.array([nodes[nids[i]].coords
                                         for i in range(min(n_corners, len(nids)))])

                # Undeformed overlay fill (behind, alpha)
                if show_undeformed and len(corners_orig) >= 3:
                    patch_u = MPoly(corners_orig, closed=True,
                                    fc='lightblue', ec='none', alpha=0.35, zorder=1)
                    ax.add_patch(patch_u)
                    pts_u = np.vstack([corners_orig, corners_orig[:1]])
                    segs_u = np.stack([pts_u[:-1], pts_u[1:]], axis=1)
                    undef_segs.extend(segs_u.tolist())

                # Deformed fill: crisp boundary polygon
                bx, by = _boundary_pts_deformed(elem, nids[:nn_use], coords_def)
                pts_d = np.column_stack([bx, by])
                patch_d = MPoly(pts_d[:-1], closed=True,
                                fc='#ffee55', ec='none', alpha=0.55, zorder=2)
                ax.add_patch(patch_d)
                segs_d = np.stack([pts_d[:-1], pts_d[1:]], axis=1)
                def_segs.extend(segs_d.tolist())

                # Gauss points — always collect so scatter exists for toggling
                for (gx_p, gy_p) in _gauss_points_physical(
                        elem, nodes, result, nid2idx, deform_scale, gauss):
                    gauss_xy.append((gx_p, gy_p))

        # Draw edges as LineCollections (crisp, one draw call each)
        if is_1d_mesh:
            # 1D: undeformed reference lines (blue)
            if show_undeformed and undef_segs:
                ax.add_collection(LineCollection(undef_segs, colors='#4488cc',
                                                 linewidths=1.5, zorder=3, alpha=0.7,
                                                 label='Undeformed'))
            # 1D: deformed lines (orange)
            if def_segs:
                ax.add_collection(LineCollection(def_segs, colors='#dd7700',
                                                 linewidths=2.0, zorder=4,
                                                 label='Deformed'))
        else:
            # 2D: filled patches + edge outlines
            if undef_segs:
                ax.add_collection(LineCollection(undef_segs, colors='#4488cc',
                                                 linewidths=1.0, zorder=3, alpha=0.8))
            if def_segs:
                ax.add_collection(LineCollection(def_segs, colors='#dd7700',
                                                 linewidths=1.2, zorder=4))

        # Node scatter (deformed positions, toggleable)
        all_x = np.array([nodes[n].coords[0] + result.ux[nid2idx[n]] * deform_scale
                          for n in node_ids if n in nodes])
        all_y = np.array([nodes[n].coords[1] + result.uy[nid2idx[n]] * deform_scale
                          for n in node_ids if n in nodes])
        self._node_scatter = ax.scatter(all_x, all_y, c=C['node_c'], s=8,
                                        zorder=6, linewidths=0)
        self._node_scatter.set_visible(getattr(self, '_nodes_visible', True))

        # Gauss scatter
        if gauss_xy:
            gxs, gys = zip(*gauss_xy)
            self._gauss_scatter = ax.scatter(gxs, gys, c='#ff3300', s=120,
                                             marker='+', linewidths=1.5,
                                             zorder=8)
            self._gauss_scatter.set_visible(getattr(self, '_gauss_visible', False))
        else:
            self._gauss_scatter = None

        ax.autoscale_view()
        ax.set_aspect("equal"); ax.margins(0.05)
        title = "Deformed shape" + (" + undeformed" if show_undeformed else "")
        ax.set_title(f"{title}  (scale ×{deform_scale:.3g})",
                     color=C["text_dim"], fontsize=9, pad=6)
        ax.tick_params(colors=C["text_dim"])
        for sp in ax.spines.values():
            sp.set_edgecolor(C["border"])

        self._fig.tight_layout(pad=1.0)
        self._ftm_post_render(mesh, result, nid2idx, deform_scale)
        self._mpl.draw()



def _compute_line_series(mesh, result, cfg: dict, raw=None,
                         idx_sweep: Optional[int] = None, idx_time: Optional[int] = None,
                         progress_callback=None, cancel_check=None):
    """Heavy series-building for LinePlotTab's 'time'/'parameter' x-axis
    modes — walks every saved transient time-step or sweep value for
    every plotted point, which is the part that can take a while on a
    fine-grained transient result. Pure numpy, no Qt/mpl objects touched
    here, so it's safe to run on a background QThread ('polyline' mode is
    a single cheap sample pass and is included here too for a uniform
    call site, but never takes long enough to need progress reporting).

    Returns (series, xlabel) — series is a list of
    (xv, yv, series_label, color) tuples for LinePlotTab.apply_computed()."""
    quantity = cfg.get("quantity", "vmises")
    x_mode   = cfg.get("x_mode", "polyline")
    series: List[tuple] = []
    xlabel = ""
    if (result is not None and quantity in STRESS_STRAIN_KEYS
            and result_family(result) == "beam"):
        logger.warn(f"'{QTY_LABELS.get(quantity, (quantity,))[0]}' is not defined "
                    f"for beam elements — pick a displacement or rotation "
                    f"quantity instead.")

    if x_mode == "polyline":
        verts = cfg.get("polyline_pts") or []
        spacing = float(cfg.get("sample_spacing", 0.05))
        xaxis_kind = cfg.get("polyline_xaxis", "distance")
        xlabel = {"x": "X [m]", "y": "Y [m]"}.get(xaxis_kind, "Distance along line [m]")
        label, _unit = QTY_LABELS.get(quantity, (quantity, ""))
        title_ov = (cfg.get("title") or "").strip() or None
        if result is not None and mesh is not None and len(verts) >= 2:
            s_vals, xy_vals, f_vals = _sample_along_polyline(
                mesh, result, quantity, verts, spacing)
            if len(s_vals):
                if xaxis_kind == "x":
                    xv = xy_vals[:, 0]
                elif xaxis_kind == "y":
                    xv = xy_vals[:, 1]
                else:
                    xv = s_vals
                color = cfg.get("line_color") or C["accent"]
                series.append((xv, f_vals, title_ov or label, color))
        if progress_callback:
            progress_callback(100, "Done")
        return series, xlabel

    elif x_mode in ("time", "parameter"):
        points = cfg.get("points") or []
        is_sweep     = raw is not None and getattr(raw, "is_sweep",     False)
        is_transient = raw is not None and getattr(raw, "is_transient", False)
        if x_mode == "time":
            xlabel = "Time [s]"
        else:
            xlabel = (getattr(raw, "sweep_param", None) if raw is not None else None) or "Parameter"

        if result is not None and mesh is not None and points and mesh.elements:
            node_ids = list(mesh.nodes.keys())
            nid2idx_mesh = {n: i for i, n in enumerate(node_ids)}
            elem_cache, cent_tree = _build_elem_interp_cache(mesh, nid2idx_mesh)
            # Memoized per distinct mesh instance (keyed by id()), seeded
            # with the outer mesh's own cache above. A "parameter" sweep
            # over mesh size hands back a different mesh per step (see
            # _extract_step()'s r.mesh) — _val_for_mesh() below rebuilds
            # (once per distinct mesh, not once per point/step pair) the
            # interpolation cache for whichever mesh a given step actually
            # used, instead of reusing this one for every step regardless.
            _mesh_cache = {id(mesh): (node_ids, nid2idx_mesh, elem_cache, cent_tree)}

            def _cache_for(m):
                key = id(m)
                hit = _mesh_cache.get(key)
                if hit is not None:
                    return hit
                nids = list(m.nodes.keys())
                n2i = {n: i for i, n in enumerate(nids)}
                ecache, ctree = _build_elem_interp_cache(m, n2i)
                entry = (nids, n2i, ecache, ctree)
                _mesh_cache[key] = entry
                return entry

            n_pts = len(points)
            for i, pt in enumerate(points):
                if cancel_check:
                    cancel_check()
                loc = _locate_point((pt["x"], pt["y"]), elem_cache, cent_tree)
                color = pt.get("color") or _default_series_color(i)
                slabel = pt.get("label") or f"Point {i+1}"

                fixed_sweep = idx_sweep if idx_sweep is not None else 0
                fixed_time  = idx_time  if idx_time  is not None else 0
                pt_xy = (pt["x"], pt["y"])

                def _val(r):
                    if r is None:
                        return float("nan")
                    f = _get_field_by_meshidx(r, quantity, node_ids, nid2idx_mesh)
                    return _interp_field_value(f, loc)

                def _val_for_mesh(r):
                    """Like _val(), but uses r's OWN mesh (r.mesh) when it
                    carries one that differs from the outer `mesh` — a
                    mesh-size sweep changes node/element numbering between
                    steps, so re-locating the point and re-mapping the
                    field on that step's actual mesh is required, not
                    optional; reusing the outer cache would silently read
                    the wrong node's value (or the wrong location
                    entirely). Falls back to _val() when there's no
                    per-step mesh (transient steps, or a sweep that
                    doesn't touch mesh size)."""
                    if r is None:
                        return float("nan")
                    r_mesh = getattr(r, 'mesh', None)
                    if r_mesh is None or r_mesh is mesh:
                        return _val(r)
                    nids, n2i, ecache, ctree = _cache_for(r_mesh)
                    r_loc = _locate_point(pt_xy, ecache, ctree)
                    f = _get_field_by_meshidx(r, quantity, nids, n2i)
                    return _interp_field_value(f, r_loc)

                if x_mode == "time":
                    if is_transient and raw is not None and raw.save_times:
                        xv = np.array(raw.save_times, dtype=float)
                        n_steps = len(xv)
                        yv = np.empty(n_steps)
                        for t_i in range(n_steps):
                            if cancel_check and t_i % 10 == 0:
                                cancel_check()
                            yv[t_i] = _val(raw.get(fixed_sweep, t_i) if is_sweep else raw.get(t_i))
                            if progress_callback and (t_i % 5 == 0 or t_i == n_steps - 1):
                                pct = int(100 * (i + (t_i + 1) / max(n_steps, 1)) / max(n_pts, 1))
                                progress_callback(min(pct, 99),
                                    f"Point {i+1}/{n_pts}: step {t_i+1}/{n_steps}")
                    else:
                        xv = np.array([0.0]); yv = np.array([_val(result)])
                else:  # parameter
                    if is_sweep and raw is not None and raw.sweep_values:
                        xv = np.array(raw.sweep_values, dtype=float)
                        n_steps = len(xv)
                        yv = np.empty(n_steps)
                        for s_i in range(n_steps):
                            if cancel_check and s_i % 10 == 0:
                                cancel_check()
                            yv[s_i] = _val_for_mesh(raw.get(s_i, fixed_time) if is_transient else raw.get(s_i))
                            if progress_callback and (s_i % 5 == 0 or s_i == n_steps - 1):
                                pct = int(100 * (i + (s_i + 1) / max(n_steps, 1)) / max(n_pts, 1))
                                progress_callback(min(pct, 99),
                                    f"Point {i+1}/{n_pts}: value {s_i+1}/{n_steps}")
                    else:
                        xv = np.array([0.0]); yv = np.array([_val(result)])
                series.append((xv, yv, slabel, color))
            if progress_callback:
                progress_callback(100, "Done")
        return series, xlabel

    return series, xlabel


class LinePlotTab(FigureTabMixin, QWidget):
    """Line plot — toolbar and background-aware save.

    Supports three fundamentally different x-axis modes (see
    LinePlotSettings for the controls that build the cfg dict):
      • 'polyline'  — field sampled along a user-drawn polyline through the
                       model, x = distance along the line (or X/Y coordinate)
      • 'time'      — field at one or more points, x = time (transient study)
      • 'parameter' — field at one or more points, x = swept parameter value
    'time' and 'parameter' can plot several points at once as separate
    coloured series with a legend.
    """
    _ftm_export_frame = "line"          # keep axes frame + grid in exports
    info_signal      = Signal(str)
    status_signal    = Signal(str)
    selection_signal = Signal(list)

    def __init__(self):
        QWidget.__init__(self)
        self._result = None
        self._mesh   = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        try:
            from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
            from matplotlib.figure import Figure
            self._fig = Figure(facecolor=C["bg1"], figsize=(6, 4))
            self._ax  = self._fig.add_subplot(111)
            self._mpl = FigureCanvasQTAgg(self._fig)
            self._mpl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            lay.addWidget(self._mpl)
            self._ftm_init(self._fig, self._mpl, lay)
            self._has_mpl = True
        except Exception:
            self._has_mpl = False
            lay.addWidget(QLabel("matplotlib not available"))

    def render(self, mesh, result, cfg: dict, raw=None,
               idx_sweep: Optional[int] = None, idx_time: Optional[int] = None):
        """
        Synchronous convenience wrapper: computes the series inline on the
        calling thread via _compute_line_series(), then apply_computed()
        to draw them. Used by callers that don't go through MainWindow's
        background dispatch (console/script use, restoring a saved
        model). Interactive Plot/Apply clicks go through
        MainWindow._pp_render_one, which runs _compute_line_series() on a
        QThread — important for 'time'/'parameter' mode on a transient
        result with many saved steps, which is the slow case.

        mesh, result : current mesh and the resolved single snapshot (used
                       directly for 'polyline' mode, and as the fallback for
                       'time'/'parameter' mode when raw carries no extra
                       steps, e.g. a plain non-sweep, non-transient result).
        cfg          : dict from LinePlotSettings.get_cfg().
        raw          : the *unresolved* multi-step container (has
                       .is_sweep, .is_transient, .sweep_values, .save_times,
                       .get()) — needed to build a time- or parameter-series.
        idx_sweep    : which sweep row to hold fixed when plotting vs. time.
        idx_time     : which time snapshot to hold fixed when plotting vs.
                       a swept parameter.
        """
        self._mesh = mesh; self._result = result
        if not self._has_mpl:
            return
        series, xlabel = _compute_line_series(mesh, result, cfg, raw, idx_sweep, idx_time)
        self.apply_computed(mesh, result, series, xlabel, cfg)

    def apply_computed(self, mesh, result, series: list, xlabel: str, cfg: dict):
        """Fast draw phase — consumes the (xv, yv, label, color) series
        list built either inline or on a background QThread by
        _compute_line_series(), and does the actual (cheap) matplotlib
        plotting. This is the only part of a Line Plot render that
        touches self._fig/self._ax/self._mpl."""
        self._mesh = mesh; self._result = result
        if not self._has_mpl:
            return

        quantity  = cfg.get("quantity", "vmises")
        invert    = bool(cfg.get("invert_axes", False))
        lw        = float(cfg.get("line_width", 1.4))
        marker    = LINE_MARKERS.get(cfg.get("marker", "None"), "")
        numfmt    = cfg.get("number_format", "Auto")
        show_grid = cfg.get("show_grid", True)
        show_leg  = cfg.get("show_legend", True)
        title_ov  = (cfg.get("title") or "").strip() or None

        label, unit = QTY_LABELS.get(quantity, (quantity, ""))
        ylabel = f"{label} {unit}".strip()

        ax = self._ax; ax.clear()
        ax.set_facecolor(C["bg0"])
        self._fig.patch.set_facecolor(C["bg1"])

        xlabel_final, ylabel_final = (ylabel, xlabel) if invert else (xlabel, ylabel)

        for xv, yv, slabel, color in series:
            xv2, yv2 = (yv, xv) if invert else (xv, yv)
            ax.plot(xv2, yv2, color=color, linewidth=lw,
                    marker=marker, markersize=5, label=slabel)

        ax.set_xlabel(xlabel_final, color=C["text_dim"], fontsize=8)
        ax.set_ylabel(ylabel_final, color=C["text_dim"], fontsize=8)
        ax.set_title(title_ov or label, color=C["text_dim"], fontsize=9)
        ax.tick_params(colors=C["text_dim"], labelsize=7)
        for sp in ax.spines.values():
            sp.set_edgecolor(C["border"])
        if show_grid:
            ax.grid(True, color=C["border"], alpha=0.4, linewidth=0.5)
        if show_leg and len(series) > 1:
            leg = ax.legend(fontsize=7, facecolor=C["bg2"], edgecolor=C["border"],
                            labelcolor=C["text"])
        if numfmt:
            from matplotlib.ticker import FuncFormatter
            fmt_fn = lambda v, pos, _f=numfmt: _fmt_cbar_tick(v, _f)
            ax.xaxis.set_major_formatter(FuncFormatter(fmt_fn))
            ax.yaxis.set_major_formatter(FuncFormatter(fmt_fn))

        if not series:
            ax.text(0.5, 0.5, "No data — configure and click Plot",
                    ha="center", va="center", color=C["text_dim"],
                    fontsize=9, transform=ax.transAxes)

        self._fig.tight_layout()
        self._mpl.draw()


def _compute_contour_anim_frames(mesh, steps, quantity: str, unit, refinement: int,
                                 nodal_avg: bool, progress_callback=None, cancel_check=None) -> dict:
    """Per-frame contour data for AnimationTab — the loop that used to run
    inline inside _build_contour_frames(). Each frame is built by the
    already-pure _contour_frame_arrays(), so this whole function touches
    no Qt widget or live Figure/Axes and is safe to run on a background
    QThread while a per-frame progress bar (mirroring the transient
    solver's) keeps the user informed."""
    frames = []
    gmin, gmax = float("inf"), float("-inf")
    disp_unit, label = "", quantity
    n = len(steps)
    for i, (r, _v) in enumerate(steps):
        if cancel_check:
            cancel_check()
        # Use the mesh this frame's step was actually solved on, when known
        # (a mesh-size sweep animated over "parameter" changes mesh between
        # frames — see _save_sweep_result_file()/_extract_step()); fall
        # back to the single mesh passed in otherwise (transient animation,
        # or a sweep that doesn't touch mesh size).
        m_i = getattr(r, 'mesh', None) or mesh
        out = _contour_frame_arrays(m_i, r, quantity, unit, refinement, nodal_avg)
        if out is None:
            frames.append(None)
        else:
            triang, z, edges, disp_unit, label = out
            if z.size:
                gmin = min(gmin, float(np.nanmin(z)))
                gmax = max(gmax, float(np.nanmax(z)))
            frames.append((triang, z, edges))
        if progress_callback:
            progress_callback(int(100 * (i + 1) / max(n, 1)), f"Building frame {i+1}/{n}")
    return dict(frames=frames, gmin=gmin, gmax=gmax, disp_unit=disp_unit, label=label)


def _compute_deformed_anim_frames(mesh, steps, deform_scale: float, show_undeformed: bool,
                                  refinement: int, progress_callback=None, cancel_check=None) -> dict:
    """Per-frame deformed-shape geometry for AnimationTab. Same threading
    rationale as _compute_contour_anim_frames() above."""
    frames = []
    xmin = ymin = float("inf"); xmax = ymax = float("-inf")
    is_1d = False
    n = len(steps)
    for i, (r, _v) in enumerate(steps):
        if cancel_check:
            cancel_check()
        # Same per-frame mesh preference as _compute_contour_anim_frames().
        m_i = getattr(r, 'mesh', None) or mesh
        geo = _deformed_frame_geometry(m_i, r, deform_scale, refinement)
        frames.append(geo)
        if geo is not None:
            is_1d = geo["is_1d"]
            allx = list(geo["node_x"]); ally = list(geo["node_y"])
            if show_undeformed:
                for seg in geo["undef_segs"]:
                    allx.extend(p[0] for p in seg); ally.extend(p[1] for p in seg)
            if allx:
                xmin = min(xmin, min(allx)); xmax = max(xmax, max(allx))
                ymin = min(ymin, min(ally)); ymax = max(ymax, max(ally))
        if progress_callback:
            progress_callback(int(100 * (i + 1) / max(n, 1)), f"Building frame {i+1}/{n}")
    return dict(frames=frames, is_1d=is_1d, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)


def _compute_line_anim_frames(mesh, steps, quantity: str, verts, spacing: float, xaxis_kind: str,
                              progress_callback=None, cancel_check=None) -> dict:
    """Per-frame line-along-a-polyline sampling for AnimationTab. Same
    threading rationale as _compute_contour_anim_frames() above."""
    frames = []
    gmin, gmax = float("inf"), float("-inf")
    xref = None
    n = len(steps)
    for i, (r, _v) in enumerate(steps):
        if cancel_check:
            cancel_check()
        if r is None or len(verts) < 2:
            frames.append(None)
        else:
            # Same per-frame mesh preference as _compute_contour_anim_frames().
            m_i = getattr(r, 'mesh', None) or mesh
            s_vals, xy_vals, f_vals = _sample_along_polyline(m_i, r, quantity, verts, spacing)
            if len(s_vals) == 0:
                frames.append(None)
            else:
                if xaxis_kind == "x":
                    xv = xy_vals[:, 0]
                elif xaxis_kind == "y":
                    xv = xy_vals[:, 1]
                else:
                    xv = s_vals
                if xref is None:
                    xref = xv
                finite = f_vals[np.isfinite(f_vals)]
                if finite.size:
                    gmin = min(gmin, float(finite.min()))
                    gmax = max(gmax, float(finite.max()))
                frames.append((xv, f_vals))
        if progress_callback:
            progress_callback(int(100 * (i + 1) / max(n, 1)), f"Building frame {i+1}/{n}")
    return dict(frames=frames, gmin=gmin, gmax=gmax, xref=xref)


class AnimationTab(QWidget):
    """Playable animation of a Contour, Deformed Shape, or Line-along-a-path
    plot across a transient study's time axis or a parametric sweep.

    All frames are pre-computed once by render() (fired from the "Build
    Animation" button in AnimationSettings); play/pause, the frame
    scrubber, speed, and looping are then all local to this tab — driven
    by a QTimer — and don't touch the solver or re-fetch anything.
    Exporting to MP4/GIF re-plays the same cached frames through
    matplotlib's animation writers.
    """

    def __init__(self):
        super().__init__()
        self._mesh          = None
        self._plot_type     = "contour"
        self._contour_frames: list = []
        self._deformed_frames: list = []
        self._nodes_visible = True        # driven by the Inspector's "Nodes" button
        self._line_frames:    list = []
        self._axis_values:    list = []
        self._axis_label     = "Step"
        self._axis_unit      = None
        self._n_frames       = 0
        self._cur_frame      = 0
        self._fps            = 12
        self._speed          = 1.0
        self._title_base     = ""
        self._default_title  = "Animation"

        lay = QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(0)

        self._has_mpl = True
        try:
            from matplotlib.backends.backend_qtagg import (FigureCanvasQTAgg,
                                                            NavigationToolbar2QT)
            from matplotlib.figure import Figure
            self._fig = Figure(facecolor=C["bg0"])
            self._ax  = self._fig.add_subplot(111)
            self._mpl = FigureCanvasQTAgg(self._fig)
            self._mpl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        except Exception:
            self._has_mpl = False

        # ── Top row: pan/zoom toolbar (still-frame save built in) + Export ──
        toolrow = QHBoxLayout(); toolrow.setContentsMargins(4, 2, 4, 2); toolrow.setSpacing(2)
        if self._has_mpl:
            nav = NavigationToolbar2QT(self._mpl, None)
            nav.setStyleSheet(
                f"QToolBar{{background:{C['bg1']};border:none;spacing:1px;}}"
                f"QToolButton{{background:{C['bg2']};border:1px solid {C['border']};"
                f"  border-radius:3px;padding:2px;color:{C['text']};min-width:22px;}}"
                f"QToolButton:hover{{background:{C['bg3']};}}")
            toolrow.addWidget(nav)
        toolrow.addStretch()
        self._export_btn = QToolButton(); self._export_btn.setText("⬇ Export…")
        self._export_btn.setPopupMode(QToolButton.InstantPopup)
        self._export_btn.setEnabled(False)
        self._export_btn.setStyleSheet(
            f"QToolButton{{background:{C['bg2']};border:1px solid {C['border']};"
            f"  border-radius:3px;padding:3px 8px;color:{C['accent3']};font-weight:bold;"
            f"  font-size:11px;}}"
            f"QToolButton:hover{{background:{C['bg3']};}}"
            f"QToolButton::menu-indicator{{width:0px;}}")
        emenu = QMenu(self._export_btn)
        emenu.setStyleSheet(
            f"QMenu{{background:{C['bg1']};color:{C['text']};"
            f"  border:1px solid {C['border']};padding:2px;}}"
            f"QMenu::item{{padding:5px 20px;}}"
            f"QMenu::item:selected{{background:{C['bg3']};}}")
        act_mp4 = emenu.addAction("Export MP4 Video…")
        act_mp4.triggered.connect(lambda: self._export("mp4"))
        act_gif = emenu.addAction("Export GIF Animation…")
        act_gif.triggered.connect(lambda: self._export("gif"))
        self._export_btn.setMenu(emenu)
        toolrow.addWidget(self._export_btn)
        lay.addLayout(toolrow)

        if self._has_mpl:
            lay.addWidget(self._mpl, 1)
        else:
            lay.addWidget(QLabel("matplotlib not available"))

        # ── Playback bar ─────────────────────────────────────────────────
        ctrl = QWidget(); ctrl.setObjectName("console_widget")
        crow = QVBoxLayout(ctrl); crow.setContentsMargins(10, 6, 10, 8); crow.setSpacing(4)

        slrow = QHBoxLayout(); slrow.setSpacing(6)
        self._play_btn = QPushButton("▶  Play"); style_btn(self._play_btn, "btn_run")
        self._play_btn.setEnabled(False)
        self._play_btn.clicked.connect(self._toggle_play)
        slrow.addWidget(self._play_btn)
        stop_btn = QPushButton("⏹"); style_btn(stop_btn, "")
        stop_btn.setFixedWidth(34)
        stop_btn.clicked.connect(self._on_stop)
        slrow.addWidget(stop_btn)
        self._slider = QSlider(Qt.Horizontal)
        self._slider.setMinimum(0); self._slider.setMaximum(0)
        self._slider.valueChanged.connect(self._on_slider_moved)
        slrow.addWidget(self._slider, 1)
        crow.addLayout(slrow)

        info_row = QHBoxLayout(); info_row.setSpacing(10)
        self._frame_lbl = QLabel("No animation built yet — configure and click "
                                 "\"Build Animation\".")
        self._frame_lbl.setStyleSheet(f"color:{C['text_dim']};font-size:11px;")
        info_row.addWidget(self._frame_lbl, 1)
        info_row.addWidget(_lbl("Speed:", True))
        self._speed_combo = QComboBox()
        self._speed_combo.addItems(["0.25x", "0.5x", "1x", "1.5x", "2x", "4x"])
        self._speed_combo.setCurrentText("1x")
        self._speed_combo.currentTextChanged.connect(self._on_speed_changed)
        info_row.addWidget(self._speed_combo)
        self._loop_chk = QCheckBox("Loop")
        self._loop_chk.setChecked(True)
        self._loop_chk.setStyleSheet(f"color:{C['text']};")
        info_row.addWidget(self._loop_chk)
        crow.addLayout(info_row)

        lay.addWidget(ctrl)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_tick)

    # ── Build (called from MainWindow._pp_render_one) ──────────────────────
    #
    # Building an animation is split into three phases so MainWindow can
    # run the slow middle one (build_job's returned callable) on a
    # background QThread instead of blocking the GUI:
    #   1. begin_render()  — fast, main thread: resolve which result
    #      snapshot belongs to each frame, or bail out with a message if
    #      there's nothing to animate.
    #   2. build_job()      — fast, main thread: returns a zero-Qt-touching
    #      callable(progress_cb, cancel_check) that does the actual
    #      per-frame number crunching (this is what used to freeze the UI
    #      on a long transient/sweep with a fine mesh or high refinement).
    #   3. finish_render()  — fast, main thread: consumes the computed
    #      frame data, builds the static Figure/Axes chrome (colourbar
    #      etc.), and arms playback.
    # render() below chains all three inline for callers that don't need
    # (or can't use) the background path — console/script use, restoring
    # a saved model. The interactive "Build Animation" button goes through
    # MainWindow._pp_render_one instead, which runs build_job()'s callable
    # on a QThread and calls finish_render() once it's done.

    def begin_render(self, mesh, result, cfg: dict, raw=None, idx_sweep=None, idx_time=None):
        """Phase 1 — resolve frame steps and validate. Returns the list of
        (result_snapshot, axis_value) steps to build, or None if there's
        nothing to animate (the "no data" message is already shown in the
        tab in that case, matching the previous render() behaviour)."""
        self._pause()
        self._mesh = mesh
        if raw is None:
            raw = result
        plot_type = cfg.get("plot_type", "contour")
        steps, axis_label, axis_unit = _resolve_animation_frames(raw, cfg)

        if not steps or mesh is None or not self._has_mpl:
            self._n_frames = 0
            self._slider.setMaximum(0)
            self._play_btn.setEnabled(False)
            self._export_btn.setEnabled(False)
            self._frame_lbl.setText(
                "No animatable data — run the study first.")
            return None

        self._plot_type    = plot_type
        self._axis_label   = axis_label
        self._axis_unit    = axis_unit
        self._axis_values  = [v for _r, v in steps]
        self._title_base   = (cfg.get("title") or "").strip()
        self._fps           = max(1, int(cfg.get("fps", 12)))
        self._loop_chk.setChecked(bool(cfg.get("loop", True)))
        return steps

    def build_job(self, mesh, steps, cfg: dict):
        """Phase 2 — returns a callable(progress_cb, cancel_check) that
        performs the actual per-frame number crunching. Safe to run on a
        background QThread: it only touches mesh/result data and numpy/
        matplotlib.tri objects, never self._fig/self._ax/self._mpl."""
        plot_type = self._plot_type
        if plot_type == "contour":
            quantity   = cfg.get("quantity", "vmises")
            unit       = cfg.get("unit")
            refinement = int(cfg.get("refinement", 10))
            nodal_avg  = bool(cfg.get("nodal_avg", True))
            return lambda pc, cc: _compute_contour_anim_frames(
                mesh, steps, quantity, unit, refinement, nodal_avg, pc, cc)
        elif plot_type == "deformed":
            deform_scale    = float(cfg.get("deform_scale", 1.0))
            show_undeformed = bool(cfg.get("show_undeformed", True))
            refinement      = int(cfg.get("refinement", 10))
            return lambda pc, cc: _compute_deformed_anim_frames(
                mesh, steps, deform_scale, show_undeformed, refinement, pc, cc)
        else:
            quantity   = cfg.get("quantity", "vmises")
            verts      = cfg.get("polyline_pts") or []
            spacing    = float(cfg.get("sample_spacing", 0.05))
            xaxis_kind = cfg.get("polyline_xaxis", "distance")
            return lambda pc, cc: _compute_line_anim_frames(
                mesh, steps, quantity, verts, spacing, xaxis_kind, pc, cc)

    def finish_render(self, computed: dict, cfg: dict):
        """Phase 3 — consume the dict returned by build_job()'s callable,
        build the static Figure/Axes chrome, and arm playback. Must run on
        the GUI thread (only place this class touches self._fig/self._ax
        during a build, besides per-frame _render_*_frame() during
        playback, which also stays on the GUI thread via QTimer)."""
        plot_type = self._plot_type
        ok = (self._finalize_contour_frames(computed, cfg) if plot_type == "contour"
              else self._finalize_deformed_frames(computed, cfg) if plot_type == "deformed"
              else self._finalize_line_frames(computed, cfg))
        if not ok:
            self._n_frames = 0
            self._slider.setMaximum(0)
            self._play_btn.setEnabled(False)
            self._export_btn.setEnabled(False)
            self._frame_lbl.setText(
                "Nothing to animate — check the quantity/points/vertices in "
                "the settings panel (deformed shape needs a structural, non-"
                "thermal study with a displacement field).")
            return

        self._n_frames = len(self._axis_values)
        self._slider.blockSignals(True)
        self._slider.setMaximum(max(0, self._n_frames - 1))
        self._slider.setValue(0)
        self._slider.blockSignals(False)
        self._play_btn.setEnabled(self._n_frames > 1)
        self._export_btn.setEnabled(True)
        self._set_frame(0)

    def render(self, mesh, result, cfg: dict, raw=None, idx_sweep=None, idx_time=None):
        """Synchronous convenience wrapper — chains begin_render() →
        build_job() → finish_render() inline on the calling thread. Used
        by callers that don't go through MainWindow's background dispatch
        (console/script use, restoring a saved model). Interactive "Build
        Animation" clicks go through MainWindow._pp_render_one, which runs
        build_job()'s callable on a QThread with a per-frame progress bar
        instead — the important path for a long transient/sweep, which is
        exactly what used to freeze the UI here."""
        steps = self.begin_render(mesh, result, cfg, raw, idx_sweep, idx_time)
        if steps is None:
            return
        job = self.build_job(mesh, steps, cfg)
        computed = job(None, None)
        self.finish_render(computed, cfg)

    def _finalize_contour_frames(self, computed: dict, cfg: dict) -> bool:
        frames = computed["frames"]
        gmin, gmax = computed["gmin"], computed["gmax"]
        disp_unit, label = computed["disp_unit"], computed["label"]
        cmap        = cfg.get("cmap", "jet")
        cbar_format = cfg.get("cbar_format", "Scientific")

        if all(fr is None for fr in frames):
            return False

        if bool(cfg.get("fix_range", False)) and cfg.get("vmin") is not None \
                and cfg.get("vmax") is not None:
            gmin, gmax = float(cfg["vmin"]), float(cfg["vmax"])
        if gmin == float("inf"):
            gmin, gmax = 0.0, 1.0
        if gmin >= gmax:
            gmax = gmin + 1.0

        self._contour_frames = frames
        self._cmap           = cmap
        self._qty_label       = label
        self._disp_unit      = disp_unit
        self._default_title  = label

        import matplotlib.pyplot as plt
        self._norm = plt.Normalize(vmin=gmin, vmax=gmax)

        self._fig.clf()
        self._ax = self._fig.add_subplot(111)
        self._ax.set_facecolor(C["bg0"]); self._fig.patch.set_facecolor(C["bg0"])
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=self._norm); sm.set_array([])
        cb = self._fig.colorbar(sm, ax=self._ax, shrink=0.7, pad=0.02)
        ticks = np.linspace(gmin, gmax, 6)
        cb.set_ticks(ticks)
        cb.ax.set_yticklabels([_fmt_cbar_tick(v, cbar_format) for v in ticks],
                              color=C["text_dim"], fontsize=7)
        unit_disp = f"[{disp_unit}]" if disp_unit and disp_unit != "-" else ""
        cb.set_label(f"{label} {unit_disp}", color=C["text_dim"], fontsize=8)
        cb.ax.yaxis.set_tick_params(color=C["text_dim"])
        return True

    def _finalize_deformed_frames(self, computed: dict, cfg: dict) -> bool:
        frames = computed["frames"]
        if all(fr is None for fr in frames):
            return False
        xmin, xmax = computed["xmin"], computed["xmax"]
        ymin, ymax = computed["ymin"], computed["ymax"]
        show_undeformed = bool(cfg.get("show_undeformed", True))
        deform_scale    = float(cfg.get("deform_scale", 1.0))

        if xmin == float("inf"):
            xmin, xmax, ymin, ymax = 0.0, 1.0, 0.0, 1.0
        padx = 0.05 * max(xmax - xmin, 1e-9)
        pady = 0.05 * max(ymax - ymin, 1e-9)

        self._deformed_frames     = frames
        self._deformed_show_undef = show_undeformed
        self._deform_scale        = deform_scale
        self._deformed_xlim       = (xmin - padx, xmax + padx)
        self._deformed_ylim       = (ymin - pady, ymax + pady)
        self._default_title       = "Deformed shape" + (" + undeformed" if show_undeformed else "")

        self._fig.clf()
        self._ax = self._fig.add_subplot(111)
        self._ax.set_facecolor(C["bg0"]); self._fig.patch.set_facecolor(C["bg0"])
        return True

    def _finalize_line_frames(self, computed: dict, cfg: dict) -> bool:
        """Counterpart of _finalize_contour_frames()/_finalize_deformed_frames()
        for plot_type == "line". Note: prior to this refactor this branch
        was dead code (render() called a self._build_line_frames() method
        that was never defined, so building a Line animation raised an
        AttributeError) — fixed here as part of splitting compute from draw."""
        frames = computed["frames"]
        xref    = computed["xref"]
        gmin, gmax = computed["gmin"], computed["gmax"]
        if all(fr is None for fr in frames):
            return False

        quantity   = cfg.get("quantity", "vmises")
        xaxis_kind = cfg.get("polyline_xaxis", "distance")
        label, unit = QTY_LABELS.get(quantity, (quantity, ""))

        if gmin == float("inf"):
            gmin, gmax = 0.0, 1.0
        if gmin >= gmax:
            gmax = gmin + 1.0
        pad = 0.05 * (gmax - gmin)

        self._line_frames   = frames
        self._line_color    = cfg.get("line_color") or C["accent"]
        self._line_width    = float(cfg.get("line_width", 1.4))
        self._marker        = LINE_MARKERS.get(cfg.get("marker", "None"), "")
        self._show_grid     = bool(cfg.get("show_grid", True))
        self._xlabel = {"x": "X [m]", "y": "Y [m]"}.get(xaxis_kind, "Distance along line [m]")
        self._ylabel = f"{label} {unit}".strip()
        self._y_range        = (gmin - pad, gmax + pad)
        self._qty_label       = label
        self._default_title  = label

        self._fig.clf()
        self._ax = self._fig.add_subplot(111)
        self._ax.set_facecolor(C["bg0"]); self._fig.patch.set_facecolor(C["bg1"])
        (self._line_artist,) = self._ax.plot([], [], color=self._line_color,
                                             linewidth=self._line_width,
                                             marker=self._marker, markersize=5)
        self._ax.set_xlabel(self._xlabel, color=C["text_dim"], fontsize=8)
        self._ax.set_ylabel(self._ylabel, color=C["text_dim"], fontsize=8)
        self._ax.tick_params(colors=C["text_dim"], labelsize=7)
        for sp in self._ax.spines.values():
            sp.set_edgecolor(C["border"])
        if self._show_grid:
            self._ax.grid(True, color=C["border"], alpha=0.4, linewidth=0.5)
        if xref is not None and len(xref):
            self._ax.set_xlim(float(np.min(xref)), float(np.max(xref)))
        self._ax.set_ylim(*self._y_range)
        return True


    # ── Frame rendering ──────────────────────────────────────────────────
    def _frame_title(self, i: int) -> str:
        v = self._axis_values[i]
        unit_s = f" {self._axis_unit}" if self._axis_unit else ""
        axis_txt = f"{self._axis_label} = {v:.4g}{unit_s}"
        base = self._title_base or self._default_title
        return f"{base}   |   {axis_txt}   [{i + 1}/{self._n_frames}]"

    def _render_contour_frame(self, i: int):
        ax = self._ax
        ax.clear()
        ax.set_facecolor(C["bg0"])
        fr = self._contour_frames[i] if i < len(self._contour_frames) else None
        if fr is None:
            ax.set_title("No data at this step", color=C["text_dim"])
            self._mpl.draw_idle(); return
        triang, z, edges = fr
        ax.tripcolor(triang, z, cmap=self._cmap, norm=self._norm, shading="gouraud", zorder=2)
        if edges:
            from matplotlib.collections import LineCollection
            ax.add_collection(LineCollection(edges, colors=C["elem_e"],
                                             linewidths=0.8, zorder=5, alpha=0.9))
        ax.set_aspect("equal"); ax.margins(0.05)
        ax.tick_params(colors=C["text_dim"])
        for sp in ax.spines.values():
            sp.set_edgecolor(C["border"])
        ax.set_title(self._frame_title(i), color=C["text_dim"], fontsize=9, pad=6)
        self._mpl.draw_idle()

    def _render_deformed_frame(self, i: int):
        ax = self._ax
        ax.clear()
        ax.set_facecolor(C["bg0"])
        fr = self._deformed_frames[i] if i < len(self._deformed_frames) else None
        if fr is None:
            ax.set_title("No data at this step", color=C["text_dim"])
            self._mpl.draw_idle(); return
        from matplotlib.collections import LineCollection
        from matplotlib.patches import Polygon as MPoly
        is_1d = fr["is_1d"]
        if self._deformed_show_undef and fr["undef_segs"]:
            ax.add_collection(LineCollection(fr["undef_segs"], colors="#4488cc",
                                             linewidths=1.5 if is_1d else 1.0,
                                             zorder=3, alpha=0.7 if is_1d else 0.8))
        if not is_1d:
            if self._deformed_show_undef:
                for poly in fr["undef_patches"]:
                    ax.add_patch(MPoly(poly, closed=True, fc="lightblue", ec="none",
                                       alpha=0.35, zorder=1))
            for poly in fr["def_patches"]:
                ax.add_patch(MPoly(poly, closed=True, fc="#ffee55", ec="none",
                                   alpha=0.55, zorder=2))
        if fr["def_segs"]:
            ax.add_collection(LineCollection(fr["def_segs"], colors="#dd7700",
                                             linewidths=2.0 if is_1d else 1.2, zorder=4))
        if self._nodes_visible and fr["node_x"].size:
            ax.scatter(fr["node_x"], fr["node_y"], c=C["node_c"], s=8, zorder=6, linewidths=0)
        ax.set_xlim(*self._deformed_xlim); ax.set_ylim(*self._deformed_ylim)
        ax.set_aspect("equal")
        ax.tick_params(colors=C["text_dim"])
        for sp in ax.spines.values():
            sp.set_edgecolor(C["border"])
        ax.set_title(f"{self._frame_title(i)}   (scale \u00d7{self._deform_scale:.3g})",
                    color=C["text_dim"], fontsize=9, pad=6)
        self._mpl.draw_idle()

    def _render_line_frame(self, i: int):
        fr = self._line_frames[i] if i < len(self._line_frames) else None
        if fr is None:
            self._line_artist.set_data([], [])
        else:
            xv, yv = fr
            self._line_artist.set_data(xv, yv)
        self._ax.set_title(self._frame_title(i), color=C["text_dim"], fontsize=9)
        self._mpl.draw_idle()

    def set_nodes_visible(self, vis: bool):
        """Inspector "Nodes" button → show/hide node markers in the
        deformed-shape animation (redraws the current frame; exports use
        the same setting)."""
        self._nodes_visible = bool(vis)
        if self._n_frames and self._plot_type == "deformed":
            self._set_frame(self._cur_frame)

    def _set_frame(self, i: int):
        if self._n_frames == 0:
            return
        i = max(0, min(i, self._n_frames - 1))
        self._cur_frame = i
        if self._plot_type == "contour":
            self._render_contour_frame(i)
        elif self._plot_type == "deformed":
            self._render_deformed_frame(i)
        else:
            self._render_line_frame(i)
        self._slider.blockSignals(True)
        self._slider.setValue(i)
        self._slider.blockSignals(False)
        v = self._axis_values[i]
        unit_s = f" {self._axis_unit}" if self._axis_unit else ""
        self._frame_lbl.setText(
            f"Frame {i + 1} / {self._n_frames}   —   {self._axis_label} = {v:.4g}{unit_s}")

    # ── Playback ────────────────────────────────────────────────────────
    def _toggle_play(self):
        self._pause() if self._timer.isActive() else self._play()

    def _play(self):
        if self._n_frames <= 1:
            return
        if self._cur_frame >= self._n_frames - 1 and not self._loop_chk.isChecked():
            self._cur_frame = 0
        interval = max(10, int(1000.0 / (self._fps * self._speed)))
        self._timer.start(interval)
        self._play_btn.setText("⏸  Pause")

    def _pause(self):
        self._timer.stop()
        self._play_btn.setText("▶  Play")

    def _on_stop(self):
        self._pause()
        self._set_frame(0)

    def _on_tick(self):
        nxt = self._cur_frame + 1
        if nxt >= self._n_frames:
            if self._loop_chk.isChecked():
                nxt = 0
            else:
                self._pause()
                return
        self._set_frame(nxt)

    def _on_slider_moved(self, val: int):
        self._set_frame(val)

    def _on_speed_changed(self, text: str):
        try:
            self._speed = float(text.replace("x", ""))
        except ValueError:
            self._speed = 1.0
        if self._timer.isActive():
            self._timer.start(max(10, int(1000.0 / (self._fps * self._speed))))

    # ── GIF export with ONE shared palette ──────────────────────────────
    # A GIF frame can only hold 256 colours. matplotlib's PillowWriter lets
    # Pillow pick an adaptive palette for every frame separately; since most
    # of a frame is dark background + mesh lines, the smooth colourbar
    # gradient was squeezed into a handful of bands whose colours changed
    # from frame to frame (the colourbar "twitched"). Here every frame is
    # rendered first, a single palette is built from the colour map plus a
    # sample of all frames, and every frame is mapped onto it without
    # dithering — so identical pixels get identical colours in every frame.
    def _export_gif(self, path: str, fps: int, resume_frame: int, was_playing: bool):
        from PIL import Image
        n = self._n_frames
        progress = QProgressDialog("Exporting GIF\u2026", "Cancel", 0, n + 2, self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        try:
            frames = []
            for i in range(n):
                if progress.wasCanceled():
                    return
                self._set_frame(i)
                self._fig.canvas.draw()
                rgba = np.asarray(self._fig.canvas.buffer_rgba())
                frames.append(Image.fromarray(rgba[..., :3].copy(), "RGB"))
                progress.setValue(i + 1)
                QApplication.processEvents()

            # Palette source: ~12 evenly spaced frames stacked vertically,
            # plus the colour map itself so the full colourbar range is
            # always represented (contour animations).
            w, h = frames[0].size
            sample_idx = sorted(set(np.linspace(0, n - 1, min(n, 12)).astype(int)))
            parts = [frames[k] for k in sample_idx]
            cmap_name = getattr(self, "_cmap", None)
            if self._plot_type == "contour" and cmap_name:
                try:
                    import matplotlib
                    ramp = (matplotlib.colormaps[cmap_name](np.linspace(0, 1, 256))[:, :3]
                            * 255).astype(np.uint8)
                    strip = np.repeat(ramp[None, :, :], 60, axis=0)          # 60 x 256 x 3
                    strip = np.repeat(strip, max(1, w // 256), axis=1)       # ~frame width
                    parts.append(Image.fromarray(strip, "RGB"))
                except Exception:
                    pass
            total_h = sum(p.size[1] for p in parts)
            sheet = Image.new("RGB", (w, total_h))
            y = 0
            for p_ in parts:
                sheet.paste(p_, (0, y)); y += p_.size[1]
            pal_img = sheet.quantize(colors=256, method=Image.Quantize.MEDIANCUT,
                                     dither=Image.Dither.NONE)
            progress.setValue(n + 1)
            QApplication.processEvents()

            q = [f.quantize(palette=pal_img, dither=Image.Dither.NONE) for f in frames]
            q[0].save(path, save_all=True, append_images=q[1:], optimize=False,
                      duration=int(round(1000.0 / fps)),
                      loop=0 if self._loop_chk.isChecked() else 1, disposal=1)
            progress.setValue(n + 2)
            logger.info(f"Animation exported \u2192 {path}")
        except Exception as e:
            logger.error(f"Animation export failed: {e}")
            QMessageBox.warning(self, "Export failed", f"Could not export animation:\n{e}")
        finally:
            progress.close()
            self._set_frame(resume_frame)
            if was_playing:
                self._play()

    # ── Export ──────────────────────────────────────────────────────────
    def _export(self, fmt: str, path: Optional[str] = None):
        """Export the built animation. Pass `path` to skip the file dialog
        (console/script use) — must already include the correct extension."""
        if self._n_frames == 0:
            logger.warn("Build the animation first (click \u201cBuild Animation\u201d).")
            return
        filters = {"mp4": "MP4 Video (*.mp4)", "gif": "GIF Animation (*.gif)"}
        if path is None:
            path, _ = QFileDialog.getSaveFileName(
                self, "Export Animation", f"animation.{fmt}", filters[fmt])
            if not path:
                return

        was_playing = self._timer.isActive()
        self._pause()
        resume_frame = self._cur_frame

        fps = max(1, int(round(self._fps * self._speed)))

        if fmt == "gif":
            self._export_gif(path, fps, resume_frame, was_playing)
            return

        from matplotlib.animation import FuncAnimation, PillowWriter

        def _update(i):
            self._set_frame(i)
            return []

        anim = FuncAnimation(self._fig, _update, frames=self._n_frames,
                             blit=False, repeat=False)

        progress = QProgressDialog(f"Exporting {fmt.upper()}\u2026", "Cancel",
                                   0, self._n_frames, self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)

        def _progress_cb(cur_frame, total_frames):
            progress.setValue(cur_frame)
            QApplication.processEvents()

        try:
            if fmt == "mp4":
                from matplotlib.animation import FFMpegWriter
                writer = FFMpegWriter(fps=fps, bitrate=2400)
            else:
                writer = PillowWriter(fps=fps)
            anim.save(path, writer=writer, progress_callback=_progress_cb)
            logger.info(f"Animation exported \u2192 {path}")
        except FileNotFoundError:
            QMessageBox.warning(
                self, "Export failed",
                "MP4 export needs the ffmpeg command-line tool, which isn't "
                "installed (or isn't on PATH) on this machine.\n\n"
                "Install ffmpeg and try again, or export as GIF instead — "
                "GIF export doesn't need any external tool.")
        except Exception as e:
            logger.error(f"Animation export failed: {e}")
            QMessageBox.warning(self, "Export failed", f"Could not export animation:\n{e}")
        finally:
            progress.close()
            self._set_frame(resume_frame)
            if was_playing:
                self._play()


def _compute_table_rows(mesh, result, cfg: dict, raw=None,
                        idx_sweep: Optional[int] = None, idx_time: Optional[int] = None,
                        progress_callback=None, cancel_check=None):
    """Heavy row-building for ResultTableTab — walks every included
    (sweep, time) step and every node, which is the part that can take a
    while on a fine mesh and/or a long transient result with many saved
    steps. Pure Python/numpy, no Qt objects touched here, so it's safe to
    run on a background QThread (same idea as _compute_line_series() and
    _compute_contour_data() above — see MainWindow._pp_render_one).

    node_filter_mode / selected_node_ids in cfg (see TableSettings' NODE
    SELECTION section) restrict which node IDs are turned into rows —
    normally every node in the mesh becomes a row, which is far more data
    than anyone wants to look at (or export) for a transient result with
    many saved steps; restricting to a handful of Inspector-picked nodes
    keeps the table (and the time it takes to build it) proportional to
    what's actually being inspected.

    Returns (headers, all_rows) — plain lists of strings, ready for
    ResultTableTab.apply_computed()."""
    if result is None:
        return [], []

    is_thermal = getattr(result, 'kind', '') == 'thermal'
    # Beam results only define displacement + rotation; stress/strain columns
    # are undefined for them and are not offered (a stale saved column list is
    # filtered below rather than rendered as zeros).
    avail_keys = (THERMAL_QTY_KEYS if is_thermal
                  else solid_keys_for_family(result_family(result)))

    # ── Resolve selected columns (fully user-customizable) ─────────────
    sel_keys = cfg.get("columns")
    if not sel_keys:                       # default / legacy cfg: all of them
        sel_keys = list(avail_keys)
    else:
        sel_keys = [k for k in sel_keys if k in avail_keys]  # drop stale keys
    show_id = cfg.get("show_node_id", True)
    show_x  = cfg.get("show_x", True)
    show_y  = cfg.get("show_y", True)

    max_r = {0: 100, 1: 500}.get(cfg.get("max_rows_choice", 0), None)

    # ── Resolve which nodes to include as rows ──────────────────────────
    # "selected" restricts to whichever mesh-node IDs were snapshotted from
    # the Inspector (see TableSettings._use_inspector_selection) — None/
    # empty falls back to every node, same as before this option existed.
    node_filter_mode   = cfg.get("node_filter_mode", "all")
    selected_node_ids  = cfg.get("selected_node_ids") or []
    node_filter_set    = (set(selected_node_ids)
                          if node_filter_mode == "selected" and selected_node_ids
                          else None)

    # ── Resolve which (sweep, time) steps to include ────────────────────
    is_sweep_raw     = raw is not None and getattr(raw, 'is_sweep',     False)
    is_transient_raw = raw is not None and getattr(raw, 'is_transient', False)

    sel_sweep_idxs = cfg.get("sweep_indices")
    if not sel_sweep_idxs:
        sel_sweep_idxs = [idx_sweep if idx_sweep is not None else 0]
    sel_time_idxs = cfg.get("time_indices")
    if not sel_time_idxs:
        sel_time_idxs = [idx_time if idx_time is not None else 0]

    steps = []   # list of (sweep_val_or_None, time_val_or_None, result_obj)
    if is_sweep_raw and is_transient_raw:
        for s_i in sel_sweep_idxs:
            if s_i >= len(raw.sweep_values):
                continue
            raw.set_sweep_index(s_i)   # so raw.save_times reflects this row
            s_val = raw.sweep_values[s_i]
            for t_i in sel_time_idxs:
                if t_i >= len(raw.save_times):
                    continue
                t_val = raw.save_times[t_i]
                steps.append((s_val, t_val, raw.get(s_i, t_i)))
    elif is_sweep_raw:
        for s_i in sel_sweep_idxs:
            if s_i >= len(raw.sweep_values):
                continue
            s_val = raw.sweep_values[s_i]
            steps.append((s_val, None, raw.get(s_i)))
    elif is_transient_raw:
        for t_i in sel_time_idxs:
            if t_i >= len(raw.save_times):
                continue
            t_val = raw.save_times[t_i]
            steps.append((None, t_val, raw.get(t_i)))
    else:
        steps = [(None, None, result)]

    sweep_label = getattr(raw, 'sweep_param', None) or "Sweep value"
    show_sweep_col = any(s is not None for s, _, _ in steps)
    show_time_col  = any(t is not None for _, t, _ in steps)

    # ── Build header row ─────────────────────────────────────────────
    headers: List[str] = []
    if show_sweep_col: headers.append(sweep_label)
    if show_time_col:  headers.append("Time [s]")
    if show_id: headers.append("Node ID")
    if show_x:  headers.append("X [m]")
    if show_y:  headers.append("Y [m]")
    for k in sel_keys:
        lab, unit = QTY_LABELS.get(k, (k, ""))
        headers.append(f"{lab} {unit}".strip())

    # ── Build rows across every included step ───────────────────────
    all_rows: List[List[str]] = []
    n_steps_total = len(steps)
    for step_i, (s_val, t_val, r_obj) in enumerate(steps):
        if cancel_check:
            cancel_check()
        if r_obj is None:
            continue
        nid2idx = {nid: i for i, nid in enumerate(r_obj.node_ids)}
        nids = r_obj.node_ids
        if node_filter_set is not None:
            # Preserve mesh order rather than selection-click order, and
            # silently drop any selected id that isn't in this step's
            # result (e.g. stale selection from a since-remeshed model).
            nids = [nid for nid in nids if nid in node_filter_set]
        if max_r is not None:
            nids = nids[:max_r]
        field_cache = {k: _get_field(r_obj, k) for k in sel_keys}
        for row_i_in_step, nid in enumerate(nids):
            if cancel_check and row_i_in_step % 2000 == 0:
                cancel_check()
            idx = nid2idx.get(nid, 0)
            # Use this STEP's own node_coords (paired with its own node_ids,
            # both indexed by `idx`) rather than the outer `mesh.nodes` —
            # for a mesh-size sweep, node id `nid` in step's own mesh isn't
            # necessarily the same physical point as `nid` in whatever mesh
            # is currently loaded in the GUI, so looking X/Y up there could
            # show the wrong location (or "?") even though the step's own
            # coords are right there.
            coords = r_obj.node_coords[idx] if idx < len(r_obj.node_coords) else None
            row: List[str] = []
            if show_sweep_col:
                row.append(f"{s_val:.6g}" if s_val is not None else "")
            if show_time_col:
                row.append(f"{t_val:.6g}" if t_val is not None else "")
            if show_id: row.append(str(nid))
            if show_x:  row.append(f"{coords[0]:.6g}" if coords is not None else "?")
            if show_y:  row.append(f"{coords[1]:.6g}" if coords is not None else "?")
            for k in sel_keys:
                arr = field_cache.get(k)
                if arr is None or idx >= len(arr):
                    row.append("—")
                else:
                    v = float(arr[idx])
                    # NaN == "not defined for this element type" (e.g. beam
                    # stress) — shown as a dash, never as 0.
                    row.append("—" if np.isnan(v) else f"{v:.6g}")
            all_rows.append(row)
        if progress_callback:
            pct = int(100 * (step_i + 1) / max(n_steps_total, 1))
            progress_callback(min(pct, 99), f"Step {step_i+1}/{n_steps_total}")

    if progress_callback:
        progress_callback(100, "Done")
    return headers, all_rows


class ResultTableTab(QWidget):
    """Scrollable per-node result table.

    Columns are fully user-selectable (see TableSettings' column picker),
    and — when the loaded result is a parametric sweep and/or a transient
    study — rows can span every sweep step and/or every saved time step in
    one table, not just whichever single step is currently selected. Rows
    can also be restricted to a set of Inspector-picked nodes rather than
    every node in the mesh (see TableSettings' NODE SELECTION section) —
    important for keeping a transient result's table a manageable size. A
    "Save Table" button exports whatever is currently shown to CSV/TSV/TXT.
    """

    def __init__(self):
        super().__init__()
        self._result = None
        self._mesh   = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)

        toolbar = QHBoxLayout(); toolbar.setContentsMargins(0, 0, 0, 4)
        toolbar.addStretch()
        self._save_btn = QPushButton("💾  Save Table…")
        style_btn(self._save_btn, "btn_add")
        # NOTE: must NOT connect directly to self._save_table — QPushButton's
        # clicked signal passes its `checked: bool` argument through to
        # whatever it's connected to, and _save_table's first parameter is
        # `path`. Connecting directly meant every click actually called
        # _save_table(False): `if path is None` was skipped (False is not
        # None), so the file dialog never opened, and it fell straight
        # through to os.path.splitext(False), which raises — silently
        # swallowed by _save_table's own except block. The lambda drops the
        # unwanted bool so path stays None and the dialog opens as intended.
        self._save_btn.clicked.connect(lambda: self._save_table())
        toolbar.addWidget(self._save_btn)
        lay.addLayout(toolbar)

        self._tbl = QTableWidget()
        self._tbl.setAlternatingRowColors(True)
        self._tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        # Interactive avoids the per-cell measurement cost of ResizeToContents
        self._tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self._tbl.horizontalHeader().setDefaultSectionSize(110)
        lay.addWidget(self._tbl)

    def render(self, mesh, result, cfg: dict, raw=None,
               idx_sweep: Optional[int] = None, idx_time: Optional[int] = None):
        """
        Synchronous convenience wrapper: computes the rows inline on the
        calling thread via _compute_table_rows(), then apply_computed() to
        populate the table. Used by callers that don't go through
        MainWindow's background dispatch (console/script use, restoring a
        saved model). Interactive Refresh clicks go through
        MainWindow._pp_render_one, which runs _compute_table_rows() on a
        QThread — the same background-plot path Contour/Line Plot/Animation
        already use — important for a transient result with many saved
        steps and/or a large "all nodes" table, which is the slow case.

        mesh, result : the mesh and a resolved single snapshot — used only as
                       the fallback for a plain, non-sweep, non-transient
                       result (where 'raw' carries no extra steps to pick from).
        cfg          : dict from TableSettings.get_cfg() — see 'columns',
                       'max_rows_choice', 'sweep_indices', 'time_indices',
                       'node_filter_mode', 'selected_node_ids'.
        raw          : the *unresolved* multi-step container as returned by
                       MainWindow._load_result_file() (has .is_sweep,
                       .is_transient, .sweep_values, .save_times, .get()) —
                       needed only to pull the steps named in
                       cfg['sweep_indices']/['time_indices']. None for a
                       plain single-step result.
        idx_sweep, idx_time : fallback single-step indices, used only if cfg
                       carries no explicit sweep_indices/time_indices (e.g.
                       an old saved cfg from before the checklist UI).
        """
        self._mesh = mesh; self._result = result
        headers, all_rows = _compute_table_rows(mesh, result, cfg, raw=raw,
                                                idx_sweep=idx_sweep, idx_time=idx_time)
        self.apply_computed(headers, all_rows)

    def apply_computed(self, headers: List[str], all_rows: List[List[str]]):
        """Populate the table from data already built by _compute_table_rows()
        (normally on a background QThread — see MainWindow._pp_render_one).
        This half stays on the GUI thread since it only touches Qt widgets."""
        tbl = self._tbl
        # Block repaints and signals during population — each setItem() would
        # otherwise trigger a layout/paint pass, freezing the UI on large meshes.
        tbl.setUpdatesEnabled(False)
        tbl.blockSignals(True)
        try:
            tbl.setColumnCount(len(headers))
            tbl.setHorizontalHeaderLabels(headers)
            tbl.setRowCount(len(all_rows))

            BATCH = 200  # pump event loop every N rows to keep window responsive
            for row_i, row_vals in enumerate(all_rows):
                for col_i, val in enumerate(row_vals):
                    item = QTableWidgetItem(val)
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                    tbl.setItem(row_i, col_i, item)
                if row_i % BATCH == BATCH - 1:
                    QApplication.processEvents()
        finally:
            tbl.blockSignals(False)
            tbl.setUpdatesEnabled(True)
            tbl.resizeColumnsToContents()

    def _save_table(self, path: Optional[str] = None):
        """Export the currently-shown table to a delimited text file. The
        chosen file extension picks the delimiter: .csv → comma,
        .tsv/.txt → tab. Pass `path` to skip the file dialog (console/script use)."""
        if self._tbl.rowCount() == 0 or self._tbl.columnCount() == 0:
            logger.info("Nothing to export yet — render the table first (click Apply).")
            return
        if path is None:
            path, _ = QFileDialog.getSaveFileName(
                self, "Save Table", "table_export.csv",
                "CSV Files (*.csv);;Tab-separated Values (*.tsv);;"
                "Text Files (*.txt);;All Files (*)")
            if not path:
                return
        import os, csv
        ext = os.path.splitext(path)[1].lower()
        delim = "," if ext == ".csv" else "\t"
        try:
            headers = [self._tbl.horizontalHeaderItem(c).text()
                      for c in range(self._tbl.columnCount())]
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f, delimiter=delim)
                w.writerow(headers)
                for r in range(self._tbl.rowCount()):
                    row = []
                    for c in range(self._tbl.columnCount()):
                        item = self._tbl.item(r, c)
                        row.append(item.text() if item else "")
                    w.writerow(row)
            logger.info(f"Table exported → {path}")
        except Exception as e:
            logger.error(f"Failed to export table: {e}")
            QMessageBox.warning(self, "Save Table", f"Could not save file:\n{e}")


# ══════════════════════════════════════════════════════════════════════════════
#  Per-instance settings panels (shown in the left stack)
# ══════════════════════════════════════════════════════════════════════════════

def _make_sweep_row(parent_widget: 'QWidget'):
    """Create (row_widget, label_widget, combo_widget) for the sweep step selector.
    The row is hidden by default; show/hide via update_sweep_values()."""
    row = QWidget()
    rl  = QHBoxLayout(row); rl.setContentsMargins(0, 0, 0, 0); rl.setSpacing(6)
    lbl = QLabel("Param value:")
    lbl.setStyleSheet(f"color:{C['text_dim']};font-size:11px;")
    combo = QComboBox()
    combo.setStyleSheet(
        f"QComboBox{{background:{C['bg3']};border:1px solid {C['accent3']};"        f"color:{C['accent3']};border-radius:4px;padding:3px 7px;"        f"font-weight:bold;font-size:11px;}}"        f"QComboBox:focus{{border-color:{C['accent3']};}}"        f"QComboBox QAbstractItemView{{background:{C['bg2']};"        f"border:1px solid {C['border']};selection-background-color:{C['accent3']};}}")
    rl.addWidget(lbl); rl.addWidget(combo, 1)
    row.setVisible(False)
    return row, lbl, combo


class ContourSettings(QWidget):
    """Left-panel settings for one ContourTab instance."""
    apply_requested = Signal(dict)         # emits cfg dict to MainWindow
    use_auto_range_requested = Signal()    # "Use Current Data Range" clicked

    def __init__(self, name: str):
        super().__init__()
        lay = QVBoxLayout(self); lay.setContentsMargins(10, 10, 10, 10); lay.setSpacing(10)

        hdr = QLabel(f"📊  {name}")
        hdr.setStyleSheet(f"color:{C['text_hi']};font-weight:bold;font-size:13px;")
        lay.addWidget(hdr)

        g = _section("CONTOUR SETTINGS")
        f = QFormLayout(); f.setSpacing(6)

        self._study = QComboBox()
        self._refresh_studies()
        f.addRow(_lbl("Study:", True), self._study)

        self._qty = QComboBox(); self._qty.addItems(QTY_NAMES)
        self._qty.currentIndexChanged.connect(self._on_qty_changed)
        f.addRow(_lbl("Quantity:", True), self._qty)

        self._unit = QComboBox()
        f.addRow(_lbl("Unit:", True), self._unit)

        self._cmap = QComboBox(); self._cmap.addItems(CMAPS)
        f.addRow(_lbl("Colour map:", True), self._cmap)

        self._avg = QComboBox()
        self._avg.addItems(["Nodal averaging (On)", "No averaging"])
        f.addRow(_lbl("Nodal avg:", True), self._avg)

        self._ref = QComboBox()
        self._ref.addItems(["10", "20", "5"])
        f.addRow(_lbl("Refinement:", True), self._ref)

        # Colourbar tick-number format — lives here (not in the range-override
        # section below) because it applies to every render, whether or not
        # the colourbar range itself is manually fixed.
        self._cbar_fmt = QComboBox(); self._cbar_fmt.addItems(CBAR_FORMATS)
        f.addRow(_lbl("Number format:", True), self._cbar_fmt)

        g.layout().addLayout(f)

        self._on_qty_changed()  # populate unit combo for the initial quantity

        # Parametric sweep selector (hidden unless a sweep result is loaded)
        self._sweep_row, self._sweep_lbl, self._sweep_combo = _make_sweep_row(self)
        g.layout().addWidget(self._sweep_row)

        # Transient time-step selector (hidden unless a transient result is loaded)
        self._time_row, self._time_lbl, self._time_combo = _make_sweep_row(self)
        self._time_lbl.setText("Time [s]:")
        g.layout().addWidget(self._time_row)

        lay.addWidget(g)

        # ── Colourbar range override ────────────────────────────────────────
        rg = _section("COLOURBAR RANGE")
        rf = QFormLayout(); rf.setSpacing(6)
        self._fix_range = QCheckBox("Fix range (values shown in the Unit above)")
        self._fix_range.setStyleSheet(f"color:{C['text']};")
        self._fix_range.toggled.connect(self._on_fix_range_toggled)
        rg.layout().addWidget(self._fix_range)
        self._cmin = QDoubleSpinBox()
        self._cmin.setRange(-1e12, 1e12); self._cmin.setDecimals(4); self._cmin.setValue(0.0)
        self._cmax = QDoubleSpinBox()
        self._cmax.setRange(-1e12, 1e12); self._cmax.setDecimals(4); self._cmax.setValue(1.0)
        rf.addRow(_lbl("Min:", True), self._cmin)
        rf.addRow(_lbl("Max:", True), self._cmax)
        rg.layout().addLayout(rf)
        self._cmin.setEnabled(False); self._cmax.setEnabled(False)
        # Lets the user pick the limits from the actual data (last render)
        # instead of having to type exact numbers in — click it, then the
        # spinbox up/down arrows can still nudge from there if desired.
        self._use_auto_btn = QPushButton("⤓  Paste min/max range")
        style_btn(self._use_auto_btn, "btn_add")
        self._use_auto_btn.clicked.connect(lambda: self.use_auto_range_requested.emit())
        rg.layout().addWidget(self._use_auto_btn)
        lay.addWidget(rg)

        # ── Plot title override ─────────────────────────────────────────────
        tg = _section("PLOT TITLE")
        self._title_edit = QLineEdit()
        self._title_edit.setPlaceholderText("Auto (quantity, range, averaging mode)")
        tg.layout().addWidget(self._title_edit)
        lay.addWidget(tg)

        btn = QPushButton("🔄  Apply")
        style_btn(btn, "btn_run")
        btn.clicked.connect(self._emit)
        lay.addWidget(btn)
        lay.addStretch()

    def _on_qty_changed(self):
        """Repopulate the Unit combo for whichever quantity is now selected,
        trying to keep the same unit selected if the new quantity's category
        still offers it (e.g. switching between two stress quantities keeps
        'MPa' selected)."""
        prev_unit = self._unit.currentText()
        qty = QTY_KEYS[self._qty.currentIndex()] if self._qty.count() else "vmises"
        choices = units_for_qty(qty)
        self._unit.blockSignals(True)
        self._unit.clear()
        for name, _scale, _offset in choices:
            self._unit.addItem(name)
        idx = self._unit.findText(prev_unit)
        self._unit.setCurrentIndex(idx if idx >= 0 else 0)
        self._unit.blockSignals(False)

    def _on_fix_range_toggled(self, checked: bool):
        self._cmin.setEnabled(checked)
        self._cmax.setEnabled(checked)

    def apply_auto_range(self, vmin: float, vmax: float):
        """Fill Min/Max from an externally-supplied data range (the last
        render's actual min/max) and turn on 'Fix range' so it takes effect
        next Apply — the picker MainWindow wires to the 'Use Current Data
        Range' button."""
        self._fix_range.setChecked(True)
        self._cmin.setValue(float(vmin))
        self._cmax.setValue(float(vmax))

    def update_sweep_values(self, sweep_param, sweep_values):
        """Called by MainWindow after loading a result to show/hide the sweep selector."""
        if sweep_param and sweep_values:
            self._sweep_row.setVisible(True)
            self._sweep_lbl.setText(f"{sweep_param}:")
            prev_idx = self._sweep_combo.currentIndex()
            self._sweep_combo.blockSignals(True)
            self._sweep_combo.clear()
            for v in sweep_values:
                self._sweep_combo.addItem(f"{v:.6g}", userData=sweep_values.index(v))
            self._sweep_combo.setCurrentIndex(max(0, min(prev_idx, len(sweep_values)-1)))
            self._sweep_combo.blockSignals(False)
        else:
            self._sweep_row.setVisible(False)
            self._sweep_combo.clear()

    def update_time_values(self, save_times):
        """Show/populate time-step selector for transient results."""
        if save_times:
            self._time_row.setVisible(True)
            prev_idx = self._time_combo.currentIndex()
            self._time_combo.blockSignals(True)
            self._time_combo.clear()
            for i, t in enumerate(save_times):
                self._time_combo.addItem(f"t = {t:.6g} s", userData=i)
            self._time_combo.setCurrentIndex(max(0, min(prev_idx, len(save_times)-1)))
            self._time_combo.blockSignals(False)
        else:
            self._time_row.setVisible(False)
            self._time_combo.clear()

    def _refresh_studies(self):
        prev_id = self._study.currentData()   # preserve current selection
        self._study.blockSignals(True)
        self._study.clear()
        for s in study_store.all():
            self._study.addItem(s.label, userData=s.id)
        if self._study.count() == 0:
            self._study.addItem("(no studies)", userData=None)
        # Restore previous selection if still valid
        for i in range(self._study.count()):
            if self._study.itemData(i) == prev_id:
                self._study.setCurrentIndex(i)
                break
        self._study.blockSignals(False)

    def _emit(self):
        self._refresh_studies()
        self.apply_requested.emit(self.get_cfg())

    def get_cfg(self) -> dict:
        sid = self._study.currentData()
        sidx = self._sweep_combo.currentData()
        if sidx is None: sidx = -1
        tidx = self._time_combo.currentData()
        if tidx is None: tidx = -1
        fixed = self._fix_range.isChecked()
        return dict(
            study_id    = sid,
            sweep_index = sidx,
            time_index  = tidx,
            quantity    = QTY_KEYS[self._qty.currentIndex()],
            unit        = self._unit.currentText(),
            cmap        = self._cmap.currentText(),
            nodal_avg   = self._avg.currentIndex() == 0,
            refinement  = int(self._ref.currentText()),
            fix_range   = fixed,
            vmin        = float(self._cmin.value()) if fixed else None,
            vmax        = float(self._cmax.value()) if fixed else None,
            cbar_format = self._cbar_fmt.currentText(),
            title       = self._title_edit.text().strip() or None,
        )

    def set_cfg(self, cfg: dict):
        """Apply a previously-saved cfg dict to this widget's controls —
        the counterpart to get_cfg(), used to restore a postproc instance's
        settings panel when a model is reopened."""
        self._refresh_studies()
        sid = cfg.get("study_id")
        if sid is not None:
            for i in range(self._study.count()):
                if self._study.itemData(i) == sid:
                    self._study.setCurrentIndex(i); break
        qty = cfg.get("quantity", "vmises")
        if qty in QTY_KEYS:
            self._qty.setCurrentIndex(QTY_KEYS.index(qty))   # triggers _on_qty_changed
        unit = cfg.get("unit")
        if unit:
            idx = self._unit.findText(unit)
            if idx >= 0: self._unit.setCurrentIndex(idx)
        idx = self._cmap.findText(cfg.get("cmap", "jet"))
        if idx >= 0: self._cmap.setCurrentIndex(idx)
        self._avg.setCurrentIndex(0 if cfg.get("nodal_avg", True) else 1)
        ref = str(cfg.get("refinement", 10))
        idx = self._ref.findText(ref)
        if idx >= 0: self._ref.setCurrentIndex(idx)
        fixed = bool(cfg.get("fix_range", False))
        self._fix_range.setChecked(fixed)
        idx = self._cbar_fmt.findText(cfg.get("cbar_format", "Scientific"))
        if idx >= 0: self._cbar_fmt.setCurrentIndex(idx)
        self._title_edit.setText(cfg.get("title") or "")
        if cfg.get("vmin") is not None:
            self._cmin.setValue(float(cfg["vmin"]))
        if cfg.get("vmax") is not None:
            self._cmax.setValue(float(cfg["vmax"]))


class DeformedShapeSettings(QWidget):
    """Left-panel settings for one DeformedShapeTab instance."""
    apply_requested = Signal(dict)

    def __init__(self, name: str):
        super().__init__()
        lay = QVBoxLayout(self); lay.setContentsMargins(10, 10, 10, 10); lay.setSpacing(10)

        hdr = QLabel(f"🔀  {name}")
        hdr.setStyleSheet(f"color:{C['text_hi']};font-weight:bold;font-size:13px;")
        lay.addWidget(hdr)

        g = _section("DEFORMED SHAPE SETTINGS")
        f = QFormLayout(); f.setSpacing(6)

        self._study = QComboBox()
        self._refresh_studies()
        f.addRow(_lbl("Study:", True), self._study)

        from .app_globals import _dspin
        self._scale = _dspin(lo=0.0, hi=1e6, val=1.0, step=0.5, dec=3)
        f.addRow(_lbl("Deform scale:", True), self._scale)

        self._undef = QComboBox()
        self._undef.addItems(["Def + undeformed", "Deformed only"])
        f.addRow(_lbl("Display:", True), self._undef)

        self._ref = QComboBox()
        self._ref.addItems(["10", "20", "5"])
        f.addRow(_lbl("Refinement:", True), self._ref)

        g.layout().addLayout(f)

        # Parametric sweep selector
        self._sweep_row, self._sweep_lbl, self._sweep_combo = _make_sweep_row(self)
        g.layout().addWidget(self._sweep_row)

        # Transient time-step selector
        self._time_row, self._time_lbl, self._time_combo = _make_sweep_row(self)
        self._time_lbl.setText("Time [s]:")
        g.layout().addWidget(self._time_row)

        lay.addWidget(g)

        btn = QPushButton("🔄  Apply")
        style_btn(btn, "btn_run")
        btn.clicked.connect(self._emit)
        lay.addWidget(btn)
        lay.addStretch()

    def update_sweep_values(self, sweep_param, sweep_values):
        if sweep_param and sweep_values:
            self._sweep_row.setVisible(True)
            self._sweep_lbl.setText(f"{sweep_param}:")
            prev_idx = self._sweep_combo.currentIndex()
            self._sweep_combo.blockSignals(True)
            self._sweep_combo.clear()
            for v in sweep_values:
                self._sweep_combo.addItem(f"{v:.6g}", userData=sweep_values.index(v))
            self._sweep_combo.setCurrentIndex(max(0, min(prev_idx, len(sweep_values)-1)))
            self._sweep_combo.blockSignals(False)
        else:
            self._sweep_row.setVisible(False)
            self._sweep_combo.clear()

    def update_time_values(self, save_times):
        if save_times:
            self._time_row.setVisible(True)
            prev_idx = self._time_combo.currentIndex()
            self._time_combo.blockSignals(True)
            self._time_combo.clear()
            for i, t in enumerate(save_times):
                self._time_combo.addItem(f"t = {t:.6g} s", userData=i)
            self._time_combo.setCurrentIndex(max(0, min(prev_idx, len(save_times)-1)))
            self._time_combo.blockSignals(False)
        else:
            self._time_row.setVisible(False)
            self._time_combo.clear()

    def _refresh_studies(self):
        prev_id = self._study.currentData()
        self._study.blockSignals(True)
        self._study.clear()
        for s in study_store.all():
            self._study.addItem(s.label, userData=s.id)
        if self._study.count() == 0:
            self._study.addItem("(no studies)", userData=None)
        for i in range(self._study.count()):
            if self._study.itemData(i) == prev_id:
                self._study.setCurrentIndex(i)
                break
        self._study.blockSignals(False)

    def _emit(self):
        self._refresh_studies()
        self.apply_requested.emit(self.get_cfg())

    def get_cfg(self) -> dict:
        sidx = self._sweep_combo.currentData()
        if sidx is None: sidx = -1
        tidx = self._time_combo.currentData()
        if tidx is None: tidx = -1
        return dict(
            study_id       = self._study.currentData(),
            sweep_index    = sidx,
            time_index     = tidx,
            deform_scale   = self._scale.value(),
            show_undeformed= self._undef.currentIndex() == 0,
            refinement     = int(self._ref.currentText()),
        )

    def set_cfg(self, cfg: dict):
        self._refresh_studies()
        sid = cfg.get("study_id")
        if sid is not None:
            for i in range(self._study.count()):
                if self._study.itemData(i) == sid:
                    self._study.setCurrentIndex(i); break
        self._scale.setValue(float(cfg.get("deform_scale", 1.0)))
        self._undef.setCurrentIndex(0 if cfg.get("show_undeformed", True) else 1)
        ref = str(cfg.get("refinement", 10))
        idx = self._ref.findText(ref)
        if idx >= 0: self._ref.setCurrentIndex(idx)


class LinePlotSettings(QWidget):
    """Left-panel settings for one LinePlotTab instance.

    X-axis modes:
      • Along Polyline — field sampled along a drawn polyline (list of
        vertices) at a customizable sampling distance.
      • vs. Time       — field at one or more points, plotted across every
        saved time step of a transient study (several points → several
        coloured series with a legend).
      • vs. Parameter  — field at one or more points, plotted across every
        step of a parametric sweep.
    The Y axis is always the selected field; 'Invert X/Y axes' swaps them.
    """
    apply_requested = Signal(dict)

    _XMODE_ITEMS = [("Along Polyline", "polyline"),
                     ("vs. Time",       "time"),
                     ("vs. Parameter",  "parameter")]

    def __init__(self, name: str):
        super().__init__()
        self._inspector = None
        self._mesh_provider = None   # callable → current Mesh or None
        self._polyline_pts: List[tuple] = []   # [(x,y), ...]
        self._points: List[dict] = []          # [{'x','y','label','color'}, ...]
        self._has_sweep = False
        self._has_time  = False

        lay = QVBoxLayout(self); lay.setContentsMargins(10, 10, 10, 10); lay.setSpacing(10)

        hdr = QLabel(f"📈  {name}")
        hdr.setStyleSheet(f"color:{C['text_hi']};font-weight:bold;font-size:13px;")
        lay.addWidget(hdr)

        g = _section("LINE PLOT SETTINGS")
        f = QFormLayout(); f.setSpacing(6)

        self._study = QComboBox()
        self._refresh_studies()
        self._study.currentIndexChanged.connect(self._on_study_changed)
        f.addRow(_lbl("Study:", True), self._study)

        self._qty = QComboBox()
        f.addRow(_lbl("Field (Y axis):", True), self._qty)
        self._populate_qty()

        self._xmode = QComboBox()
        self._xmode.addItems([lbl for lbl, _key in self._XMODE_ITEMS])
        self._xmode.currentIndexChanged.connect(self._on_xmode_changed)
        f.addRow(_lbl("X axis source:", True), self._xmode)

        self._invert = QCheckBox("Invert X / Y axes")
        self._invert.setStyleSheet(f"color:{C['text']};")
        f.addRow("", self._invert)

        g.layout().addLayout(f)

        # Parametric sweep / transient time-step selectors — which one(s)
        # apply depends on the x-axis mode (see _refresh_axis_rows).
        self._sweep_row, self._sweep_lbl, self._sweep_combo = _make_sweep_row(self)
        g.layout().addWidget(self._sweep_row)
        self._time_row, self._time_lbl, self._time_combo = _make_sweep_row(self)
        self._time_lbl.setText("Time [s]:")
        g.layout().addWidget(self._time_row)

        lay.addWidget(g)

        # ── Mode-specific pages ─────────────────────────────────────────────
        self._stack = QStackedWidget()
        self._stack.addWidget(self._build_polyline_page())
        self._stack.addWidget(self._build_points_page())
        lay.addWidget(self._stack)

        # ── Style / customization ───────────────────────────────────────────
        sg = _section("STYLE")
        sf = QFormLayout(); sf.setSpacing(6)

        self._title_edit = QLineEdit()
        self._title_edit.setPlaceholderText("Auto (field name)")
        sf.addRow(_lbl("Plot title:", True), self._title_edit)

        from .app_globals import _dspin
        self._lw = _dspin(lo=0.2, hi=10.0, val=1.4, step=0.2, dec=1)
        sf.addRow(_lbl("Line width:", True), self._lw)

        self._marker = QComboBox(); self._marker.addItems(list(LINE_MARKERS.keys()))
        sf.addRow(_lbl("Point marker:", True), self._marker)

        self._numfmt = QComboBox(); self._numfmt.addItems(CBAR_FORMATS)
        sf.addRow(_lbl("Number format:", True), self._numfmt)

        self._line_color = C["accent"]
        self._line_color_btn = QPushButton()
        self._style_color_btn(self._line_color_btn, self._line_color)
        self._line_color_btn.clicked.connect(self._pick_line_color)
        sf.addRow(_lbl("Line colour\n(Polyline mode):", True), self._line_color_btn)

        sg.layout().addLayout(sf)

        self._grid_chk = QCheckBox("Show grid"); self._grid_chk.setChecked(True)
        self._grid_chk.setStyleSheet(f"color:{C['text']};")
        sg.layout().addWidget(self._grid_chk)
        self._legend_chk = QCheckBox("Show legend (multi-series only)")
        self._legend_chk.setChecked(True)
        self._legend_chk.setStyleSheet(f"color:{C['text']};")
        sg.layout().addWidget(self._legend_chk)

        lay.addWidget(sg)

        btn = QPushButton("📈  Plot")
        style_btn(btn, "btn_run")
        btn.clicked.connect(self._emit)
        lay.addWidget(btn)
        lay.addStretch()

        self._on_xmode_changed()

    # ── Page builders ──────────────────────────────────────────────────────

    def _build_polyline_page(self) -> QWidget:
        w = QWidget(); lay = QVBoxLayout(w); lay.setContentsMargins(0, 4, 0, 4); lay.setSpacing(6)

        pg = _section("POLYLINE VERTICES")
        from .app_globals import _dspin
        self._vx = _dspin(lo=-1e6, hi=1e6, val=0.0, step=0.01, dec=4)
        self._vy = _dspin(lo=-1e6, hi=1e6, val=0.0, step=0.01, dec=4)
        vrow = QHBoxLayout(); vrow.setSpacing(4)
        vrow.addWidget(_lbl("X:", True)); vrow.addWidget(self._vx)
        vrow.addWidget(_lbl("Y:", True)); vrow.addWidget(self._vy)
        pg.layout().addLayout(vrow)
        badd = QPushButton("+ Add Vertex"); style_btn(badd, "btn_add")
        badd.clicked.connect(self._add_vertex)
        pg.layout().addWidget(badd)

        self._vtx_table = QTableWidget(0, 2)
        self._vtx_table.setHorizontalHeaderLabels(["X", "Y"])
        self._vtx_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self._vtx_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._vtx_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._vtx_table.setAlternatingRowColors(True)
        self._vtx_table.setFixedHeight(100)
        pg.layout().addWidget(self._vtx_table)

        brow = QHBoxLayout(); brow.setSpacing(4)
        bpick = QPushButton("◀ Add Inspector Selection"); style_btn(bpick, "btn_add")
        bpick.clicked.connect(self._add_vertices_from_inspector)
        bdel = QPushButton("✕  Remove"); style_btn(bdel, "btn_del")
        bdel.clicked.connect(self._del_vertex)
        brow.addWidget(bpick); brow.addWidget(bdel)
        pg.layout().addLayout(brow)
        pg.layout().addWidget(_lbl(
            "Order matters — vertices are connected in the order shown, "
            "defining the line the field is sampled along.", True))
        lay.addWidget(pg)

        sg = _section("SAMPLING")
        sf = QFormLayout(); sf.setSpacing(6)
        self._spacing = _dspin(lo=1e-6, hi=1e6, val=0.05, step=0.01, dec=5)
        sf.addRow(_lbl("Sample spacing:", True), self._spacing)
        self._poly_xaxis = QComboBox()
        self._poly_xaxis.addItems(["Distance along line", "X coordinate", "Y coordinate"])
        sf.addRow(_lbl("X axis shows:", True), self._poly_xaxis)
        sg.layout().addLayout(sf)
        lay.addWidget(sg)
        lay.addStretch()
        return w

    def _build_points_page(self) -> QWidget:
        w = QWidget(); lay = QVBoxLayout(w); lay.setContentsMargins(0, 4, 0, 4); lay.setSpacing(6)

        pg = _section("POINTS  (one series each)")
        from .app_globals import _dspin
        self._plabel = QLineEdit(); self._plabel.setPlaceholderText("Label (optional)")
        pg.layout().addWidget(self._plabel)
        self._px = _dspin(lo=-1e6, hi=1e6, val=0.0, step=0.01, dec=4)
        self._py = _dspin(lo=-1e6, hi=1e6, val=0.0, step=0.01, dec=4)
        prow = QHBoxLayout(); prow.setSpacing(4)
        prow.addWidget(_lbl("X:", True)); prow.addWidget(self._px)
        prow.addWidget(_lbl("Y:", True)); prow.addWidget(self._py)
        pg.layout().addLayout(prow)
        badd = QPushButton("+ Add Point"); style_btn(badd, "btn_add")
        badd.clicked.connect(self._add_point)
        pg.layout().addWidget(badd)

        self._pt_table = QTableWidget(0, 4)
        self._pt_table.setHorizontalHeaderLabels(["Label", "X", "Y", "Colour"])
        self._pt_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self._pt_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._pt_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._pt_table.setAlternatingRowColors(True)
        self._pt_table.setFixedHeight(110)
        pg.layout().addWidget(self._pt_table)

        brow = QHBoxLayout(); brow.setSpacing(4)
        bpick = QPushButton("◀ Add Inspector Selection"); style_btn(bpick, "btn_add")
        bpick.clicked.connect(self._add_points_from_inspector)
        bdel = QPushButton("✕  Remove"); style_btn(bdel, "btn_del")
        bdel.clicked.connect(self._del_point)
        brow.addWidget(bpick); brow.addWidget(bdel)
        pg.layout().addLayout(brow)

        bcolor = QPushButton("🎨  Set Colour for Selected")
        style_btn(bcolor, "btn_xform")
        bcolor.clicked.connect(self._set_selected_point_color)
        pg.layout().addWidget(bcolor)
        pg.layout().addWidget(_lbl(
            "Multiple points plot as separate series with a legend — each "
            "point evaluated at its nearest mesh node.", True))
        lay.addWidget(pg)
        lay.addStretch()
        return w

    # ── Inspector / mesh linking ────────────────────────────────────────────

    def link_inspector(self, inspector):
        self._inspector = inspector

    def link_mesh_provider(self, provider):
        """provider: zero-arg callable returning the current Mesh (or None).
        Lets this panel resolve coordinates for nodes picked in the
        Inspector, without needing a direct reference to MainWindow."""
        self._mesh_provider = provider

    def _add_vertices_from_inspector(self):
        pts = self._nodes_from_inspector()
        if not pts:
            return
        for x, y, _nid in pts:
            self._polyline_pts.append((x, y))
        self._refresh_vtx_table()

    def _add_points_from_inspector(self):
        pts = self._nodes_from_inspector()
        if not pts:
            return
        for x, y, nid in pts:
            i = len(self._points)
            self._points.append(dict(x=x, y=y, label=f"Node {nid}",
                                     color=_default_series_color(i)))
        self._refresh_pt_table()

    def _nodes_from_inspector(self):
        if self._inspector is None:
            logger.warn("Inspector not connected.")
            return []
        mesh = self._mesh_provider() if callable(self._mesh_provider) else None
        if mesh is None:
            logger.warn("No mesh loaded yet.")
            return []
        sel = self._inspector.get_selection()
        out = []
        for kind, tag in sel:
            if kind == "node" and tag in mesh.nodes:
                c = mesh.nodes[tag].coords
                out.append((float(c[0]), float(c[1]), tag))
        if not out:
            logger.warn("No mesh nodes selected in Inspector "
                        "(switch Inspector to Mesh → Node mode and click some nodes).")
        return out

    # ── Vertex / point table management ─────────────────────────────────────

    def _add_vertex(self):
        self._polyline_pts.append((self._vx.value(), self._vy.value()))
        self._refresh_vtx_table()

    def _del_vertex(self):
        rows = sorted(set(i.row() for i in self._vtx_table.selectedItems()), reverse=True)
        for r in rows:
            if r < len(self._polyline_pts):
                self._polyline_pts.pop(r)
        self._refresh_vtx_table()

    def _refresh_vtx_table(self):
        t = self._vtx_table
        t.setRowCount(0)
        for x, y in self._polyline_pts:
            r = t.rowCount(); t.insertRow(r)
            t.setItem(r, 0, QTableWidgetItem(f"{x:.4g}"))
            t.setItem(r, 1, QTableWidgetItem(f"{y:.4g}"))

    def _add_point(self):
        i = len(self._points)
        label = self._plabel.text().strip() or f"Point {i+1}"
        self._points.append(dict(x=self._px.value(), y=self._py.value(),
                                 label=label, color=_default_series_color(i)))
        self._plabel.clear()
        self._refresh_pt_table()

    def _del_point(self):
        rows = sorted(set(i.row() for i in self._pt_table.selectedItems()), reverse=True)
        for r in rows:
            if r < len(self._points):
                self._points.pop(r)
        self._refresh_pt_table()

    def _set_selected_point_color(self):
        rows = sorted(set(i.row() for i in self._pt_table.selectedItems()))
        if not rows:
            logger.warn("Select one or more points in the table first.")
            return
        col = QColorDialog.getColor(QColor(self._points[rows[0]].get("color", "#ffffff")), self)
        if not col.isValid():
            return
        hexc = col.name()
        for r in rows:
            if r < len(self._points):
                self._points[r]["color"] = hexc
        self._refresh_pt_table()

    def _refresh_pt_table(self):
        t = self._pt_table
        t.setRowCount(0)
        for p in self._points:
            r = t.rowCount(); t.insertRow(r)
            t.setItem(r, 0, QTableWidgetItem(p.get("label", "")))
            t.setItem(r, 1, QTableWidgetItem(f"{p['x']:.4g}"))
            t.setItem(r, 2, QTableWidgetItem(f"{p['y']:.4g}"))
            citem = QTableWidgetItem(p.get("color", ""))
            citem.setBackground(QColor(p.get("color", "#ffffff")))
            t.setItem(r, 3, citem)

    # ── Style ────────────────────────────────────────────────────────────────

    def _style_color_btn(self, btn, hexcolor):
        btn.setText(hexcolor)
        btn.setStyleSheet(
            f"QPushButton{{background:{hexcolor};border:1.5px solid {C['border_btn']};"
            f"border-radius:4px;padding:4px;color:#000;font-weight:bold;}}")

    def _pick_line_color(self):
        col = QColorDialog.getColor(QColor(self._line_color), self)
        if not col.isValid():
            return
        self._line_color = col.name()
        self._style_color_btn(self._line_color_btn, self._line_color)

    # ── Field list / x-axis-mode reactivity ─────────────────────────────────

    def _current_study(self):
        sid = self._study.currentData()
        return study_store.by_id(sid) if sid is not None else None

    def _populate_qty(self):
        prev = self._qty.currentData()
        keys = qty_keys_for_study(self._current_study())
        self._qty.blockSignals(True)
        self._qty.clear()
        for label, key, unit in QUANTITIES:
            if key in keys:
                self._qty.addItem(label, userData=key)
        idx = self._qty.findData(prev)
        self._qty.setCurrentIndex(idx if idx >= 0 else 0)
        self._qty.blockSignals(False)

    def _on_study_changed(self):
        self._populate_qty()

    def _on_xmode_changed(self):
        key = self._XMODE_ITEMS[self._xmode.currentIndex()][1]
        self._stack.setCurrentIndex(0 if key == "polyline" else 1)
        self._line_color_btn.setEnabled(key == "polyline")
        self._refresh_axis_rows()

    def _refresh_axis_rows(self):
        """Show/hide the sweep & time selectors depending on the current
        x-axis mode: whichever axis IS the sweep/time doesn't also need a
        fixed-step picker, but the other one (held constant) still does."""
        key = self._XMODE_ITEMS[self._xmode.currentIndex()][1]
        if key == "polyline":
            self._sweep_row.setVisible(self._has_sweep)
            self._time_row.setVisible(self._has_time)
        elif key == "time":
            self._sweep_row.setVisible(self._has_sweep)   # picks which sweep row's time series
            self._time_row.setVisible(False)               # time itself IS the x-axis
        else:  # parameter
            self._sweep_row.setVisible(False)               # parameter itself IS the x-axis
            self._time_row.setVisible(self._has_time)       # picks which time snapshot

    # ── Sweep / time metadata (pushed by MainWindow after loading a result) ──

    def update_sweep_values(self, sweep_param, sweep_values):
        self._has_sweep = bool(sweep_param and sweep_values)
        if self._has_sweep:
            self._sweep_lbl.setText(f"{sweep_param}:")
            prev_idx = self._sweep_combo.currentIndex()
            self._sweep_combo.blockSignals(True)
            self._sweep_combo.clear()
            for v in sweep_values:
                self._sweep_combo.addItem(f"{v:.6g}", userData=sweep_values.index(v))
            self._sweep_combo.setCurrentIndex(max(0, min(prev_idx, len(sweep_values)-1)))
            self._sweep_combo.blockSignals(False)
        else:
            self._sweep_combo.clear()
        self._refresh_axis_rows()

    def update_time_values(self, save_times):
        self._has_time = bool(save_times)
        if self._has_time:
            prev_idx = self._time_combo.currentIndex()
            self._time_combo.blockSignals(True)
            self._time_combo.clear()
            for i, t in enumerate(save_times):
                self._time_combo.addItem(f"t = {t:.6g} s", userData=i)
            self._time_combo.setCurrentIndex(max(0, min(prev_idx, len(save_times)-1)))
            self._time_combo.blockSignals(False)
        else:
            self._time_combo.clear()
        self._refresh_axis_rows()

    def _refresh_studies(self):
        prev_id = self._study.currentData()   # preserve current selection
        self._study.blockSignals(True)
        self._study.clear()
        for s in study_store.all():
            self._study.addItem(s.label, userData=s.id)
        if self._study.count() == 0:
            self._study.addItem("(no studies)", userData=None)
        # Restore previous selection if still valid
        for i in range(self._study.count()):
            if self._study.itemData(i) == prev_id:
                self._study.setCurrentIndex(i)
                break
        self._study.blockSignals(False)

    def _emit(self):
        self._refresh_studies()
        self.apply_requested.emit(self.get_cfg())

    def get_cfg(self) -> dict:
        sidx = self._sweep_combo.currentData()
        if sidx is None: sidx = -1
        tidx = self._time_combo.currentData()
        if tidx is None: tidx = -1
        return dict(
            study_id       = self._study.currentData(),
            sweep_index    = sidx,
            time_index     = tidx,
            quantity       = self._qty.currentData() or "vmises",
            x_mode         = self._XMODE_ITEMS[self._xmode.currentIndex()][1],
            invert_axes    = self._invert.isChecked(),
            polyline_pts   = list(self._polyline_pts),
            sample_spacing = self._spacing.value(),
            polyline_xaxis = {"Distance along line": "distance",
                              "X coordinate": "x",
                              "Y coordinate": "y"}[self._poly_xaxis.currentText()],
            points         = [dict(p) for p in self._points],
            title          = self._title_edit.text().strip() or None,
            line_width     = self._lw.value(),
            marker         = self._marker.currentText(),
            line_color     = self._line_color,
            number_format  = self._numfmt.currentText(),
            show_grid      = self._grid_chk.isChecked(),
            show_legend    = self._legend_chk.isChecked(),
        )

    def set_cfg(self, cfg: dict):
        self._refresh_studies()
        sid = cfg.get("study_id")
        if sid is not None:
            for i in range(self._study.count()):
                if self._study.itemData(i) == sid:
                    self._study.setCurrentIndex(i); break
        self._populate_qty()
        qty = cfg.get("quantity", "vmises")
        idx = self._qty.findData(qty)
        if idx >= 0:
            self._qty.setCurrentIndex(idx)

        xmode_keys = [k for _l, k in self._XMODE_ITEMS]
        xmode = cfg.get("x_mode", "polyline")
        if xmode in xmode_keys:
            self._xmode.setCurrentIndex(xmode_keys.index(xmode))
        self._invert.setChecked(bool(cfg.get("invert_axes", False)))

        self._polyline_pts = [tuple(p) for p in cfg.get("polyline_pts", [])]
        self._refresh_vtx_table()
        self._spacing.setValue(float(cfg.get("sample_spacing", 0.05)))
        xaxis_map_inv = {"distance": "Distance along line", "x": "X coordinate", "y": "Y coordinate"}
        idxp = self._poly_xaxis.findText(xaxis_map_inv.get(cfg.get("polyline_xaxis", "distance"),
                                                            "Distance along line"))
        if idxp >= 0: self._poly_xaxis.setCurrentIndex(idxp)

        self._points = [dict(p) for p in cfg.get("points", [])]
        self._refresh_pt_table()

        self._title_edit.setText(cfg.get("title") or "")
        self._lw.setValue(float(cfg.get("line_width", 1.4)))
        m_idx = self._marker.findText(cfg.get("marker", "None"))
        if m_idx >= 0: self._marker.setCurrentIndex(m_idx)
        self._line_color = cfg.get("line_color") or C["accent"]
        self._style_color_btn(self._line_color_btn, self._line_color)
        nf_idx = self._numfmt.findText(cfg.get("number_format", "Auto"))
        if nf_idx >= 0: self._numfmt.setCurrentIndex(nf_idx)
        self._grid_chk.setChecked(bool(cfg.get("show_grid", True)))
        self._legend_chk.setChecked(bool(cfg.get("show_legend", True)))

        self._on_xmode_changed()


class AnimationSettings(QWidget):
    """Left-panel settings for one AnimationTab instance.

    Wraps a Contour, a Deformed Shape, or a Line-Plot-along-a-path render
    and steps it through every saved time step of a transient study, or
    every step of a parametric sweep, building one frame per step.
    Playback (play / pause / scrub / speed / loop) and video export live
    on the AnimationTab itself once it's built — this panel only controls
    what each frame looks like and which axis drives the animation.
    """
    apply_requested = Signal(dict)

    _PLOT_TYPES = [("Contour", "contour"), ("Deformed Shape", "deformed"),
                   ("Line Plot (along path)", "line")]
    _AXIS_ITEMS = [("Time steps (transient)", "time"), ("Parameter sweep", "parameter"),
                   ("Gradual change: initial \u2192 final", "ramp")]

    def __init__(self, name: str):
        super().__init__()
        self._inspector      = None
        self._mesh_provider  = None
        self._polyline_pts: List[tuple] = []
        self._has_sweep = False
        self._has_time  = False

        lay = QVBoxLayout(self); lay.setContentsMargins(10, 10, 10, 10); lay.setSpacing(10)

        hdr = QLabel(f"🎬  {name}")
        hdr.setStyleSheet(f"color:{C['text_hi']};font-weight:bold;font-size:13px;")
        lay.addWidget(hdr)

        g = _section("ANIMATION SETTINGS")
        f = QFormLayout(); f.setSpacing(6)

        self._study = QComboBox()
        self._refresh_studies()
        self._study.currentIndexChanged.connect(self._on_study_changed)
        f.addRow(_lbl("Study:", True), self._study)

        self._plot_type = QComboBox()
        self._plot_type.addItems([lbl for lbl, _k in self._PLOT_TYPES])
        self._plot_type.currentIndexChanged.connect(self._on_plot_type_changed)
        f.addRow(_lbl("Plot type:", True), self._plot_type)

        self._qty = QComboBox()
        self._qty_lbl = _lbl("Quantity:", True)
        f.addRow(self._qty_lbl, self._qty)
        self._populate_qty()

        self._unit = QComboBox()
        self._unit_lbl = _lbl("Unit:", True)
        f.addRow(self._unit_lbl, self._unit)
        self._qty.currentIndexChanged.connect(self._on_qty_changed)
        self._on_qty_changed()

        self._axis = QComboBox()
        self._axis.addItems([lbl for lbl, _k in self._AXIS_ITEMS])
        self._axis.currentIndexChanged.connect(self._on_axis_changed)
        f.addRow(_lbl("Animate over:", True), self._axis)

        # Frame count for the "gradual change" axis (stationary results have
        # no time steps of their own, so the number of in-between frames is
        # a free choice).
        self._ramp_frames = QSpinBox(); self._ramp_frames.setRange(2, 500)
        self._ramp_frames.setValue(RAMP_DEFAULT_FRAMES)
        self._ramp_frames.setToolTip(
            "Number of frames from the initial state (first frame) to the "
            "final result (last frame).")
        self._ramp_frames_lbl = _lbl("Number of frames:", True)
        f.addRow(self._ramp_frames_lbl, self._ramp_frames)
        self._ramp_return = QCheckBox("Load, then unload (0 → 100 → 0 %)")
        self._ramp_return.setStyleSheet(f"color:{C['text']};")
        self._ramp_return.setToolTip(
            "Play the structure loading up to the final state and then back "
            "to the initial state. The frame count covers the whole cycle.")
        f.addRow("", self._ramp_return)

        g.layout().addLayout(f)

        self._ramp_note = _lbl(
            "Gradual change works for stationary results: the field / shape "
            "grows from the initial state (undeformed, zero field; for heat "
            "transfer the global initial temperature) to the solved result. "
            "On a transient study it blends the first saved step into the "
            "last one. Time / Parameter animations automatically fall back "
            "to this when the study has no time steps or sweep.", True)
        self._ramp_note.setWordWrap(True)
        g.layout().addWidget(self._ramp_note)

        # Fixed-step selector for whichever axis ISN'T driving the animation
        # (same convention as ContourSettings/LinePlotSettings's sweep/time
        # rows, just applied to the leftover axis here).
        self._sweep_row, self._sweep_lbl, self._sweep_combo = _make_sweep_row(self)
        g.layout().addWidget(self._sweep_row)
        self._time_row, self._time_lbl, self._time_combo = _make_sweep_row(self)
        self._time_lbl.setText("Time [s]:")
        g.layout().addWidget(self._time_row)

        lay.addWidget(g)

        # ── Mode-specific pages ─────────────────────────────────────────
        self._stack = QStackedWidget()
        self._stack.addWidget(self._build_contour_page())
        self._stack.addWidget(self._build_deformed_page())
        self._stack.addWidget(self._build_line_page())
        lay.addWidget(self._stack)

        # ── Playback defaults (live speed/loop/scrub controls are on the
        #    animation tab itself; these just seed the initial build) ─────
        pg = _section("PLAYBACK")
        pf = QFormLayout(); pf.setSpacing(6)
        self._fps = QSpinBox(); self._fps.setRange(1, 60); self._fps.setValue(12)
        pf.addRow(_lbl("Frames per second:", True), self._fps)
        pg.layout().addLayout(pf)
        self._loop_chk = QCheckBox("Loop by default")
        self._loop_chk.setChecked(True)
        self._loop_chk.setStyleSheet(f"color:{C['text']};")
        pg.layout().addWidget(self._loop_chk)
        lay.addWidget(pg)

        tg = _section("PLOT TITLE")
        self._title_edit = QLineEdit()
        self._title_edit.setPlaceholderText("Auto (quantity name)")
        tg.layout().addWidget(self._title_edit)
        lay.addWidget(tg)

        btn = QPushButton("🎬  Build Animation")
        style_btn(btn, "btn_run")
        btn.clicked.connect(self._emit)
        lay.addWidget(btn)
        lay.addWidget(_lbl(
            "Play/pause, speed, looping, the frame scrubber, and video "
            "export (MP4 / GIF) are all on the animation tab itself once "
            "it's built.", True))
        lay.addStretch()

        self._on_plot_type_changed()
        self._on_axis_changed()

    # ── Page builders ─────────────────────────────────────────────────────
    def _build_contour_page(self) -> QWidget:
        w = QWidget(); f = QFormLayout(w); f.setSpacing(6); f.setContentsMargins(0, 4, 0, 4)
        self._cmap = QComboBox(); self._cmap.addItems(CMAPS)
        f.addRow(_lbl("Colour map:", True), self._cmap)
        self._avg = QComboBox()
        self._avg.addItems(["Nodal averaging (On)", "No averaging"])
        f.addRow(_lbl("Nodal avg:", True), self._avg)
        self._ref = QComboBox(); self._ref.addItems(["10", "20", "5"])
        f.addRow(_lbl("Refinement:", True), self._ref)
        self._cbar_fmt = QComboBox(); self._cbar_fmt.addItems(CBAR_FORMATS)
        f.addRow(_lbl("Number format:", True), self._cbar_fmt)

        self._fix_range = QCheckBox("Override colour range (else: auto across\nall frames — recommended)")
        self._fix_range.setStyleSheet(f"color:{C['text']};")
        self._fix_range.toggled.connect(self._on_fix_range_toggled)
        f.addRow("", self._fix_range)
        self._cmin = QDoubleSpinBox(); self._cmin.setRange(-1e12, 1e12); self._cmin.setDecimals(4)
        self._cmax = QDoubleSpinBox(); self._cmax.setRange(-1e12, 1e12); self._cmax.setDecimals(4)
        self._cmax.setValue(1.0)
        self._cmin.setEnabled(False); self._cmax.setEnabled(False)
        f.addRow(_lbl("Min:", True), self._cmin)
        f.addRow(_lbl("Max:", True), self._cmax)
        return w

    def _build_deformed_page(self) -> QWidget:
        w = QWidget(); f = QFormLayout(w); f.setSpacing(6); f.setContentsMargins(0, 4, 0, 4)
        from .app_globals import _dspin
        self._def_scale = _dspin(lo=0.0, hi=1e6, val=1.0, step=0.5, dec=3)
        f.addRow(_lbl("Deform scale:", True), self._def_scale)
        self._def_undef = QComboBox()
        self._def_undef.addItems(["Def + undeformed", "Deformed only"])
        f.addRow(_lbl("Display:", True), self._def_undef)
        self._def_ref = QComboBox(); self._def_ref.addItems(["10", "20", "5"])
        f.addRow(_lbl("Refinement:", True), self._def_ref)
        note = _lbl(
            "Not available for Heat Transfer studies (no displacement "
            "field). The view stays fixed across all frames — it doesn't "
            "re-zoom to the moving shape as it plays.", True)
        f.addRow("", note)
        return w

    def _build_line_page(self) -> QWidget:
        w = QWidget(); lay = QVBoxLayout(w); lay.setContentsMargins(0, 4, 0, 4); lay.setSpacing(6)
        from .app_globals import _dspin

        pg = _section("POLYLINE VERTICES")
        self._vx = _dspin(lo=-1e6, hi=1e6, val=0.0, step=0.01, dec=4)
        self._vy = _dspin(lo=-1e6, hi=1e6, val=0.0, step=0.01, dec=4)
        vrow = QHBoxLayout(); vrow.setSpacing(4)
        vrow.addWidget(_lbl("X:", True)); vrow.addWidget(self._vx)
        vrow.addWidget(_lbl("Y:", True)); vrow.addWidget(self._vy)
        pg.layout().addLayout(vrow)
        badd = QPushButton("+ Add Vertex"); style_btn(badd, "btn_add")
        badd.clicked.connect(self._add_vertex)
        pg.layout().addWidget(badd)

        self._vtx_table = QTableWidget(0, 2)
        self._vtx_table.setHorizontalHeaderLabels(["X", "Y"])
        self._vtx_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self._vtx_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._vtx_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._vtx_table.setAlternatingRowColors(True)
        self._vtx_table.setFixedHeight(90)
        pg.layout().addWidget(self._vtx_table)

        brow = QHBoxLayout(); brow.setSpacing(4)
        bpick = QPushButton("◀ Add Inspector Selection"); style_btn(bpick, "btn_add")
        bpick.clicked.connect(self._add_vertices_from_inspector)
        bdel = QPushButton("✕  Remove"); style_btn(bdel, "btn_del")
        bdel.clicked.connect(self._del_vertex)
        brow.addWidget(bpick); brow.addWidget(bdel)
        pg.layout().addLayout(brow)
        pg.layout().addWidget(_lbl(
            "Order matters — vertices are connected in the order shown. "
            "The field is resampled along this same path for every frame.", True))
        lay.addWidget(pg)

        sg = _section("SAMPLING")
        sf = QFormLayout(); sf.setSpacing(6)
        self._spacing = _dspin(lo=1e-6, hi=1e6, val=0.05, step=0.01, dec=5)
        sf.addRow(_lbl("Sample spacing:", True), self._spacing)
        self._poly_xaxis = QComboBox()
        self._poly_xaxis.addItems(["Distance along line", "X coordinate", "Y coordinate"])
        sf.addRow(_lbl("X axis shows:", True), self._poly_xaxis)
        sg.layout().addLayout(sf)
        lay.addWidget(sg)

        lg = _section("LINE STYLE")
        lf = QFormLayout(); lf.setSpacing(6)
        self._lw = _dspin(lo=0.2, hi=10.0, val=1.4, step=0.2, dec=1)
        lf.addRow(_lbl("Line width:", True), self._lw)
        self._marker = QComboBox(); self._marker.addItems(list(LINE_MARKERS.keys()))
        lf.addRow(_lbl("Point marker:", True), self._marker)
        self._line_color = C["accent"]
        self._line_color_btn = QPushButton()
        self._style_color_btn(self._line_color_btn, self._line_color)
        self._line_color_btn.clicked.connect(self._pick_line_color)
        lf.addRow(_lbl("Line colour:", True), self._line_color_btn)
        lg.layout().addLayout(lf)
        self._grid_chk = QCheckBox("Show grid"); self._grid_chk.setChecked(True)
        self._grid_chk.setStyleSheet(f"color:{C['text']};")
        lg.layout().addWidget(self._grid_chk)
        lg.layout().addWidget(_lbl(
            "Y axis range is computed automatically across every frame so "
            "the plot doesn't jump around as the animation plays.", True))
        lay.addWidget(lg)
        lay.addStretch()
        return w

    # ── Style helpers ─────────────────────────────────────────────────────
    def _style_color_btn(self, btn, hexcolor):
        btn.setText(hexcolor)
        btn.setStyleSheet(
            f"QPushButton{{background:{hexcolor};border:1.5px solid {C['border_btn']};"
            f"border-radius:4px;padding:4px;color:#000;font-weight:bold;}}")

    def _pick_line_color(self):
        col = QColorDialog.getColor(QColor(self._line_color), self)
        if not col.isValid():
            return
        self._line_color = col.name()
        self._style_color_btn(self._line_color_btn, self._line_color)

    # ── Inspector / mesh linking (mirrors LinePlotSettings) ────────────────
    def link_inspector(self, inspector):
        self._inspector = inspector

    def link_mesh_provider(self, provider):
        self._mesh_provider = provider

    def _add_vertices_from_inspector(self):
        if self._inspector is None:
            logger.warn("Inspector not connected.")
            return
        mesh = self._mesh_provider() if callable(self._mesh_provider) else None
        if mesh is None:
            logger.warn("No mesh loaded yet.")
            return
        sel = self._inspector.get_selection()
        added = 0
        for kind, tag in sel:
            if kind == "node" and tag in mesh.nodes:
                c = mesh.nodes[tag].coords
                self._polyline_pts.append((float(c[0]), float(c[1])))
                added += 1
        if not added:
            logger.warn("No mesh nodes selected in Inspector "
                        "(switch Inspector to Mesh → Node mode and click some nodes).")
        self._refresh_vtx_table()

    # ── Vertex table management ─────────────────────────────────────────
    def _add_vertex(self):
        self._polyline_pts.append((self._vx.value(), self._vy.value()))
        self._refresh_vtx_table()

    def _del_vertex(self):
        rows = sorted(set(i.row() for i in self._vtx_table.selectedItems()), reverse=True)
        for r in rows:
            if r < len(self._polyline_pts):
                self._polyline_pts.pop(r)
        self._refresh_vtx_table()

    def _refresh_vtx_table(self):
        t = self._vtx_table
        t.setRowCount(0)
        for x, y in self._polyline_pts:
            r = t.rowCount(); t.insertRow(r)
            t.setItem(r, 0, QTableWidgetItem(f"{x:.4g}"))
            t.setItem(r, 1, QTableWidgetItem(f"{y:.4g}"))

    # ── Field list / study reactivity ───────────────────────────────────
    def _current_study(self):
        sid = self._study.currentData()
        return study_store.by_id(sid) if sid is not None else None

    def _populate_qty(self):
        prev = self._qty.currentData()
        keys = qty_keys_for_study(self._current_study())
        self._qty.blockSignals(True)
        self._qty.clear()
        for label, key, unit in QUANTITIES:
            if key in keys:
                self._qty.addItem(label, userData=key)
        idx = self._qty.findData(prev)
        self._qty.setCurrentIndex(idx if idx >= 0 else 0)
        self._qty.blockSignals(False)

    def _on_study_changed(self):
        self._populate_qty()

    def _on_qty_changed(self):
        prev_unit = self._unit.currentText()
        qty = self._qty.currentData() or "vmises"
        choices = units_for_qty(qty)
        self._unit.blockSignals(True)
        self._unit.clear()
        for name, _scale, _offset in choices:
            self._unit.addItem(name)
        idx = self._unit.findText(prev_unit)
        self._unit.setCurrentIndex(idx if idx >= 0 else 0)
        self._unit.blockSignals(False)

    def _on_plot_type_changed(self):
        key = self._PLOT_TYPES[self._plot_type.currentIndex()][1]
        self._stack.setCurrentIndex({"contour": 0, "deformed": 1, "line": 2}.get(key, 0))
        # Deformed Shape has no quantity concept (it's driven by ux/uy/ur) —
        # hide those rows the same way DeformedShapeSettings never shows them.
        show_qty = key != "deformed"
        self._qty_lbl.setVisible(show_qty); self._qty.setVisible(show_qty)
        self._unit_lbl.setVisible(show_qty); self._unit.setVisible(show_qty)

    def _on_fix_range_toggled(self, checked: bool):
        self._cmin.setEnabled(checked)
        self._cmax.setEnabled(checked)

    def _on_axis_changed(self):
        self._refresh_axis_rows()

    def _refresh_axis_rows(self):
        key = self._AXIS_ITEMS[self._axis.currentIndex()][1]
        is_ramp = key == "ramp"
        self._ramp_frames.setVisible(is_ramp); self._ramp_frames_lbl.setVisible(is_ramp)
        self._ramp_return.setVisible(is_ramp)
        self._ramp_note.setVisible(is_ramp)
        if key == "ramp":
            self._sweep_row.setVisible(self._has_sweep)   # which sweep row to ramp
            self._time_row.setVisible(False)               # transient: first → last step
        elif key == "time":
            self._sweep_row.setVisible(self._has_sweep)   # which sweep row to animate
            self._time_row.setVisible(False)               # time itself IS the animation axis
        else:
            self._sweep_row.setVisible(False)               # parameter itself IS the axis
            self._time_row.setVisible(self._has_time)       # which time snapshot to animate

    # ── Sweep / time metadata (pushed by MainWindow after loading a result) ──
    def update_sweep_values(self, sweep_param, sweep_values):
        self._has_sweep = bool(sweep_param and sweep_values)
        if self._has_sweep:
            self._sweep_lbl.setText(f"{sweep_param}:")
            prev_idx = self._sweep_combo.currentIndex()
            self._sweep_combo.blockSignals(True)
            self._sweep_combo.clear()
            for v in sweep_values:
                self._sweep_combo.addItem(f"{v:.6g}", userData=sweep_values.index(v))
            self._sweep_combo.setCurrentIndex(max(0, min(prev_idx, len(sweep_values) - 1)))
            self._sweep_combo.blockSignals(False)
        else:
            self._sweep_combo.clear()
        self._refresh_axis_rows()

    def update_time_values(self, save_times):
        self._has_time = bool(save_times)
        if self._has_time:
            prev_idx = self._time_combo.currentIndex()
            self._time_combo.blockSignals(True)
            self._time_combo.clear()
            for i, t in enumerate(save_times):
                self._time_combo.addItem(f"t = {t:.6g} s", userData=i)
            self._time_combo.setCurrentIndex(max(0, min(prev_idx, len(save_times) - 1)))
            self._time_combo.blockSignals(False)
        else:
            self._time_combo.clear()
        self._refresh_axis_rows()

    def _refresh_studies(self):
        prev_id = self._study.currentData()
        self._study.blockSignals(True)
        self._study.clear()
        for s in study_store.all():
            self._study.addItem(s.label, userData=s.id)
        if self._study.count() == 0:
            self._study.addItem("(no studies)", userData=None)
        for i in range(self._study.count()):
            if self._study.itemData(i) == prev_id:
                self._study.setCurrentIndex(i)
                break
        self._study.blockSignals(False)

    def _emit(self):
        self._refresh_studies()
        self.apply_requested.emit(self.get_cfg())

    def get_cfg(self) -> dict:
        sidx = self._sweep_combo.currentData()
        if sidx is None: sidx = -1
        tidx = self._time_combo.currentData()
        if tidx is None: tidx = -1
        fixed = self._fix_range.isChecked()
        plot_type = self._PLOT_TYPES[self._plot_type.currentIndex()][1]
        refinement = int(self._def_ref.currentText()) if plot_type == "deformed" \
                     else int(self._ref.currentText())
        return dict(
            study_id       = self._study.currentData(),
            plot_type      = plot_type,
            anim_axis      = self._AXIS_ITEMS[self._axis.currentIndex()][1],
            sweep_index    = sidx,
            time_index     = tidx,
            ramp_frames    = int(self._ramp_frames.value()),
            ramp_return    = self._ramp_return.isChecked(),
            quantity       = self._qty.currentData() or "vmises",
            unit           = self._unit.currentText(),
            cmap           = self._cmap.currentText(),
            nodal_avg      = self._avg.currentIndex() == 0,
            refinement     = refinement,
            cbar_format    = self._cbar_fmt.currentText(),
            fix_range      = fixed,
            vmin           = float(self._cmin.value()) if fixed else None,
            vmax           = float(self._cmax.value()) if fixed else None,
            deform_scale   = self._def_scale.value(),
            show_undeformed= self._def_undef.currentIndex() == 0,
            polyline_pts   = list(self._polyline_pts),
            sample_spacing = self._spacing.value(),
            polyline_xaxis = {"Distance along line": "distance",
                              "X coordinate": "x",
                              "Y coordinate": "y"}[self._poly_xaxis.currentText()],
            line_width     = self._lw.value(),
            marker         = self._marker.currentText(),
            line_color     = self._line_color,
            show_grid      = self._grid_chk.isChecked(),
            fps            = int(self._fps.value()),
            loop           = self._loop_chk.isChecked(),
            title          = self._title_edit.text().strip() or None,
        )

    def set_cfg(self, cfg: dict):
        self._refresh_studies()
        sid = cfg.get("study_id")
        if sid is not None:
            for i in range(self._study.count()):
                if self._study.itemData(i) == sid:
                    self._study.setCurrentIndex(i); break
        self._populate_qty()

        plot_type_keys = [k for _l, k in self._PLOT_TYPES]
        pt = cfg.get("plot_type", "contour")
        if pt in plot_type_keys:
            self._plot_type.setCurrentIndex(plot_type_keys.index(pt))

        qty = cfg.get("quantity", "vmises")
        idx = self._qty.findData(qty)
        if idx >= 0:
            self._qty.setCurrentIndex(idx)
        unit = cfg.get("unit")
        if unit:
            idxu = self._unit.findText(unit)
            if idxu >= 0: self._unit.setCurrentIndex(idxu)

        axis_keys = [k for _l, k in self._AXIS_ITEMS]
        ax = cfg.get("anim_axis", "time")
        if ax in axis_keys:
            self._axis.setCurrentIndex(axis_keys.index(ax))
        self._ramp_frames.setValue(int(cfg.get("ramp_frames", RAMP_DEFAULT_FRAMES)))
        self._ramp_return.setChecked(bool(cfg.get("ramp_return", False)))

        idxc = self._cmap.findText(cfg.get("cmap", "jet"))
        if idxc >= 0: self._cmap.setCurrentIndex(idxc)
        self._avg.setCurrentIndex(0 if cfg.get("nodal_avg", True) else 1)
        ref = str(cfg.get("refinement", 10))
        if pt == "deformed":
            idxr = self._def_ref.findText(ref)
            if idxr >= 0: self._def_ref.setCurrentIndex(idxr)
        else:
            idxr = self._ref.findText(ref)
            if idxr >= 0: self._ref.setCurrentIndex(idxr)
        idxf = self._cbar_fmt.findText(cfg.get("cbar_format", "Scientific"))
        if idxf >= 0: self._cbar_fmt.setCurrentIndex(idxf)

        fixed = bool(cfg.get("fix_range", False))
        self._fix_range.setChecked(fixed)
        if cfg.get("vmin") is not None: self._cmin.setValue(float(cfg["vmin"]))
        if cfg.get("vmax") is not None: self._cmax.setValue(float(cfg["vmax"]))

        self._def_scale.setValue(float(cfg.get("deform_scale", 1.0)))
        self._def_undef.setCurrentIndex(0 if cfg.get("show_undeformed", True) else 1)

        self._polyline_pts = [tuple(p) for p in cfg.get("polyline_pts", [])]
        self._refresh_vtx_table()
        self._spacing.setValue(float(cfg.get("sample_spacing", 0.05)))
        xaxis_map_inv = {"distance": "Distance along line", "x": "X coordinate", "y": "Y coordinate"}
        idxp = self._poly_xaxis.findText(
            xaxis_map_inv.get(cfg.get("polyline_xaxis", "distance"), "Distance along line"))
        if idxp >= 0: self._poly_xaxis.setCurrentIndex(idxp)

        self._lw.setValue(float(cfg.get("line_width", 1.4)))
        m_idx = self._marker.findText(cfg.get("marker", "None"))
        if m_idx >= 0: self._marker.setCurrentIndex(m_idx)
        self._line_color = cfg.get("line_color") or C["accent"]
        self._style_color_btn(self._line_color_btn, self._line_color)
        self._grid_chk.setChecked(bool(cfg.get("show_grid", True)))

        self._fps.setValue(int(cfg.get("fps", 12)))
        self._loop_chk.setChecked(bool(cfg.get("loop", True)))
        self._title_edit.setText(cfg.get("title") or "")

        self._on_plot_type_changed()
        self._on_axis_changed()


class TableSettings(QWidget):
    """Left-panel settings for one ResultTableTab instance."""
    apply_requested = Signal(dict)

    def __init__(self, name: str):
        super().__init__()
        self._pending_sweep_indices: Optional[list] = None
        self._pending_time_indices:  Optional[list] = None
        self._inspector = None
        self._selected_node_ids: List[int] = []
        lay = QVBoxLayout(self); lay.setContentsMargins(10, 10, 10, 10); lay.setSpacing(10)

        hdr = QLabel(f"📋  {name}")
        hdr.setStyleSheet(f"color:{C['text_hi']};font-weight:bold;font-size:13px;")
        lay.addWidget(hdr)

        g = _section("TABLE SETTINGS")
        f = QFormLayout(); f.setSpacing(6)

        self._study = QComboBox()
        self._refresh_studies()
        self._study.currentIndexChanged.connect(self._on_study_changed)
        f.addRow(_lbl("Study:", True), self._study)

        self._rows = QComboBox()
        self._rows.addItems(["100 rows", "500 rows", "All rows"])
        f.addRow(_lbl("Rows per step:", True), self._rows)

        g.layout().addLayout(f)
        lay.addWidget(g)

        # ── Fully customizable column picker ────────────────────────────────
        cg = _section("COLUMNS")
        cn = _lbl("Tick the quantities to include as columns. The set on\n"
                  "offer depends on the selected study's physics.", True)
        cg.layout().addWidget(cn)
        self._col_list = QListWidget()
        self._col_list.setFixedHeight(200)
        self._col_list.setStyleSheet(
            f"QListWidget{{background:{C['bg3']};border:1px solid {C['border']};}}")
        cg.layout().addWidget(self._col_list)
        colbtns = QHBoxLayout()
        ball = QPushButton("Select all"); style_btn(ball, "")
        ball.clicked.connect(lambda: self._set_all_checked(self._col_list, True))
        bnone = QPushButton("Select none"); style_btn(bnone, "")
        bnone.clicked.connect(lambda: self._set_all_checked(self._col_list, False))
        colbtns.addWidget(ball); colbtns.addWidget(bnone)
        cg.layout().addLayout(colbtns)
        lay.addWidget(cg)
        self._rebuild_column_list()   # populate for the initially-selected study

        # ── Node selection — restrict rows to Inspector-picked nodes ────────
        # Every node in the mesh becomes a row by default, which is far more
        # data than needed (and far slower to build/export) once a transient
        # result has many saved steps. Snapshotting the Inspector's current
        # mesh-node selection (rather than binding live) mirrors how
        # MeshingPanel's local-size picker works — what's included is
        # exactly whatever was selected when the button was clicked, not
        # whatever happens to be selected later when Refresh is pressed.
        ng = _section("NODE SELECTION")
        nn = _lbl("By default every mesh node becomes a row. Switch to Inspector\n"
                  "mode: mesh → node, click (or box-select) the nodes you want, then\n"
                  "click below to restrict this table to just those nodes.", True)
        ng.layout().addWidget(nn)
        self._node_mode = QComboBox()
        self._node_mode.addItems(["All nodes", "Selected nodes (Inspector)"])
        self._node_mode.currentIndexChanged.connect(self._on_node_mode_changed)
        ng.layout().addWidget(self._node_mode)
        self._node_sel_label = _lbl("No nodes captured yet.", True)
        ng.layout().addWidget(self._node_sel_label)
        node_btn_row = QHBoxLayout()
        buse = QPushButton("◀  Use Inspector Selection"); style_btn(buse, "btn_add")
        buse.clicked.connect(self._use_inspector_selection)
        bclr = QPushButton("✕  Clear"); style_btn(bclr, "btn_del")
        bclr.clicked.connect(self._clear_node_selection)
        node_btn_row.addWidget(buse); node_btn_row.addWidget(bclr)
        ng.layout().addLayout(node_btn_row)
        lay.addWidget(ng)

        # ── Sweep steps to include (tickbox list, like COLUMNS) ─────────────
        # Hidden entirely until a parameter-sweep result is actually loaded
        # (update_sweep_values() below) — a plain, non-sweep study never
        # shows this section.
        self._sweep_section = _section("PARAMETER SWEEP STEPS")
        self._sweep_hdr = _lbl("Tick which sweep steps to include as rows.", True)
        self._sweep_section.layout().addWidget(self._sweep_hdr)
        self._sweep_list = QListWidget()
        self._sweep_list.setFixedHeight(120)
        self._sweep_list.setStyleSheet(
            f"QListWidget{{background:{C['bg3']};border:1px solid {C['border']};}}")
        self._sweep_section.layout().addWidget(self._sweep_list)
        swbtns = QHBoxLayout()
        sball = QPushButton("Select all"); style_btn(sball, "")
        sball.clicked.connect(lambda: self._set_all_checked(self._sweep_list, True))
        sbnone = QPushButton("Select none"); style_btn(sbnone, "")
        sbnone.clicked.connect(lambda: self._set_all_checked(self._sweep_list, False))
        swbtns.addWidget(sball); swbtns.addWidget(sbnone)
        self._sweep_section.layout().addLayout(swbtns)
        self._sweep_section.setVisible(False)
        lay.addWidget(self._sweep_section)

        # ── Time steps to include (tickbox list, like COLUMNS) ──────────────
        # Hidden entirely for a Stationary study (no time axis to speak of),
        # and only populated once a transient result has actually been
        # loaded (update_time_values() below).
        self._time_section = _section("TRANSIENT TIME STEPS")
        tn = _lbl("Tick which saved time steps to include as rows.", True)
        self._time_section.layout().addWidget(tn)
        self._time_list = QListWidget()
        self._time_list.setFixedHeight(120)
        self._time_list.setStyleSheet(
            f"QListWidget{{background:{C['bg3']};border:1px solid {C['border']};}}")
        self._time_section.layout().addWidget(self._time_list)
        tbtns = QHBoxLayout()
        tball = QPushButton("Select all"); style_btn(tball, "")
        tball.clicked.connect(lambda: self._set_all_checked(self._time_list, True))
        tbnone = QPushButton("Select none"); style_btn(tbnone, "")
        tbnone.clicked.connect(lambda: self._set_all_checked(self._time_list, False))
        tbtns.addWidget(tball); tbtns.addWidget(tbnone)
        self._time_section.layout().addLayout(tbtns)
        self._time_section.setVisible(False)
        lay.addWidget(self._time_section)

        # Reflect the initially-selected study's time_type right away, so a
        # Transient study shows the (still-empty, pending Refresh) time-step
        # picker immediately instead of only after the first successful load.
        self._sync_time_section_visibility()

        btn = QPushButton("🔄  Refresh Table")
        style_btn(btn, "btn_run")
        btn.clicked.connect(self._emit)
        lay.addWidget(btn)
        lay.addStretch()

    # ── Column picker ────────────────────────────────────────────────────
    def _current_study_qty_keys(self) -> List[str]:
        sid = self._study.currentData()
        study = study_store.by_id(sid) if sid is not None else None
        return qty_keys_for_study(study)

    def _current_study_is_transient(self) -> bool:
        sid = self._study.currentData()
        study = study_store.by_id(sid) if sid is not None else None
        return bool(study and getattr(study, "time_type", "Stationary") == "Transient")

    def _rebuild_column_list(self):
        """Repopulate the column checklist for whichever study is now
        selected, preserving the checked/unchecked state of any quantity
        key that still applies (e.g. switching between two solid studies
        keeps the same quantities ticked)."""
        prev_checked = {
            self._col_list.item(i).data(Qt.UserRole): self._col_list.item(i).checkState()
            for i in range(self._col_list.count())
        }
        self._col_list.clear()

        def _add(label, key, default_checked=True):
            it = QListWidgetItem(label)
            it.setData(Qt.UserRole, key)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            state = prev_checked.get(key)
            if state is None:
                state = Qt.Checked if default_checked else Qt.Unchecked
            it.setCheckState(state)
            self._col_list.addItem(it)

        _add("Node ID", "_node_id")
        _add("X", "_x")
        _add("Y", "_y")
        for k in self._current_study_qty_keys():
            lab, unit = QTY_LABELS.get(k, (k, ""))
            _add(f"{lab} {unit}".strip(), k)

    def _set_all_checked(self, list_widget: QListWidget, checked: bool):
        state = Qt.Checked if checked else Qt.Unchecked
        for i in range(list_widget.count()):
            list_widget.item(i).setCheckState(state)

    # ── Node selection (Inspector) ──────────────────────────────────────
    def link_inspector(self, inspector):
        """Wired automatically by MainWindow (see the generic hasattr(...,
        'link_inspector') hook in _on_pp_instance_added), same as
        LinePlotSettings/DeformedShapeSettings."""
        self._inspector = inspector

    def _use_inspector_selection(self):
        if self._inspector is None:
            logger.warn("Inspector not connected.")
            return
        sel = self._inspector.get_selection()
        node_ids = sorted({tag for kind, tag in sel if kind == "node"})
        if not node_ids:
            logger.warn("No mesh nodes selected in Inspector "
                        "(switch Inspector to Mesh → Node mode and click, "
                        "or right-drag to box-select, some nodes).")
            return
        self._selected_node_ids = node_ids
        self._node_mode.blockSignals(True)
        self._node_mode.setCurrentIndex(1)
        self._node_mode.blockSignals(False)
        self._update_node_sel_label()

    def _clear_node_selection(self):
        self._selected_node_ids = []
        self._node_mode.blockSignals(True)
        self._node_mode.setCurrentIndex(0)
        self._node_mode.blockSignals(False)
        self._update_node_sel_label()

    def _on_node_mode_changed(self, idx):
        if idx == 1 and not self._selected_node_ids:
            # Switched to "Selected nodes" with nothing captured yet — pull
            # whatever's currently selected in the Inspector right away
            # instead of silently rendering an empty table.
            self._use_inspector_selection()
        else:
            self._update_node_sel_label()

    def _update_node_sel_label(self):
        n = len(self._selected_node_ids)
        if self._node_mode.currentIndex() == 1 and n:
            self._node_sel_label.setText(f"{n} node{'s' if n != 1 else ''} captured.")
        elif self._node_mode.currentIndex() == 1:
            self._node_sel_label.setText("No nodes captured yet.")
        else:
            self._node_sel_label.setText(
                f"{n} node{'s' if n != 1 else ''} captured (inactive — All nodes selected)."
                if n else "No nodes captured yet.")

    def _sync_time_section_visibility(self):
        """Show/hide the time-step checklist purely from the selected
        study's time_type — independent of whether it's been solved yet.
        A Transient study should offer the (possibly still-empty, pending
        Refresh) picker as soon as it's selected; a Stationary one never
        shows it at all."""
        is_transient = self._current_study_is_transient()
        self._time_section.setVisible(is_transient)
        if not is_transient:
            self._time_list.clear()

    def _on_study_changed(self):
        self._rebuild_column_list()
        self._sync_time_section_visibility()
        # The section being visible isn't enough on its own — its list is
        # still empty until something actually loads the new study's result
        # and calls update_sweep_values()/update_time_values(). Auto-trigger
        # that load now (same as clicking "Refresh Table") so a Transient
        # study's available time steps show up immediately on selection,
        # not only after the user manually refreshes.
        self._emit()

    def update_sweep_values(self, sweep_param, sweep_values):
        """Repopulate the sweep-step checklist. Preserves whichever steps
        the user already had ticked across a refresh; on first population
        (or after set_cfg() staged a restore), falls back to the pending/
        default selection instead."""
        prev_checked = {
            self._sweep_list.item(i).data(Qt.UserRole): self._sweep_list.item(i).checkState()
            for i in range(self._sweep_list.count())
        }
        self._sweep_list.clear()
        if sweep_param and sweep_values:
            self._sweep_section.setVisible(True)
            self._sweep_hdr.setText(f"Tick which \"{sweep_param}\" steps to include as rows.")
            pending = set(self._pending_sweep_indices) if self._pending_sweep_indices else None
            for i, v in enumerate(sweep_values):
                it = QListWidgetItem(f"{v:.6g}")
                it.setData(Qt.UserRole, i)
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                if i in prev_checked:
                    state = prev_checked[i]
                elif pending is not None:
                    state = Qt.Checked if i in pending else Qt.Unchecked
                else:
                    state = Qt.Checked if i == 0 else Qt.Unchecked
                it.setCheckState(state)
                self._sweep_list.addItem(it)
            self._pending_sweep_indices = None
        else:
            self._sweep_section.setVisible(False)

    def update_time_values(self, save_times):
        """Repopulate the time-step checklist — only ever shown for a
        Transient study (see _current_study_is_transient())."""
        prev_checked = {
            self._time_list.item(i).data(Qt.UserRole): self._time_list.item(i).checkState()
            for i in range(self._time_list.count())
        }
        self._time_list.clear()
        if save_times and self._current_study_is_transient():
            self._time_section.setVisible(True)
            pending = set(self._pending_time_indices) if self._pending_time_indices else None
            for i, t in enumerate(save_times):
                it = QListWidgetItem(f"t = {t:.6g} s")
                it.setData(Qt.UserRole, i)
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                if i in prev_checked:
                    state = prev_checked[i]
                elif pending is not None:
                    state = Qt.Checked if i in pending else Qt.Unchecked
                else:
                    state = Qt.Checked if i == 0 else Qt.Unchecked
                it.setCheckState(state)
                self._time_list.addItem(it)
            self._pending_time_indices = None
        else:
            self._time_section.setVisible(False)

    def _refresh_studies(self):
        prev_id = self._study.currentData()   # preserve current selection
        self._study.blockSignals(True)
        self._study.clear()
        for s in study_store.all():
            self._study.addItem(s.label, userData=s.id)
        if self._study.count() == 0:
            self._study.addItem("(no studies)", userData=None)
        # Restore previous selection if still valid
        for i in range(self._study.count()):
            if self._study.itemData(i) == prev_id:
                self._study.setCurrentIndex(i)
                break
        self._study.blockSignals(False)

    def _emit(self):
        self._refresh_studies()
        self.apply_requested.emit(self.get_cfg())

    def _checked_indices(self, list_widget: QListWidget) -> list:
        return [list_widget.item(i).data(Qt.UserRole)
                for i in range(list_widget.count())
                if list_widget.item(i).checkState() == Qt.Checked]

    def get_cfg(self) -> dict:
        columns = []
        show_id = show_x = show_y = True
        for i in range(self._col_list.count()):
            it = self._col_list.item(i)
            if it.checkState() != Qt.Checked:
                if it.data(Qt.UserRole) == "_node_id": show_id = False
                elif it.data(Qt.UserRole) == "_x":      show_x = False
                elif it.data(Qt.UserRole) == "_y":      show_y = False
                continue
            key = it.data(Qt.UserRole)
            if key == "_node_id": show_id = True
            elif key == "_x":     show_x = True
            elif key == "_y":     show_y = True
            else: columns.append(key)
        return dict(
            study_id          = self._study.currentData(),
            sweep_indices     = self._checked_indices(self._sweep_list),
            time_indices      = self._checked_indices(self._time_list),
            columns           = columns,
            show_node_id      = show_id,
            show_x            = show_x,
            show_y            = show_y,
            max_rows_choice   = self._rows.currentIndex(),
            node_filter_mode  = "selected" if self._node_mode.currentIndex() == 1 else "all",
            selected_node_ids = list(self._selected_node_ids),
        )

    def set_cfg(self, cfg: dict):
        self._refresh_studies()
        sid = cfg.get("study_id")
        if sid is not None:
            for i in range(self._study.count()):
                if self._study.itemData(i) == sid:
                    self._study.setCurrentIndex(i); break
        self._rebuild_column_list()
        cols = cfg.get("columns")
        if cols is not None:
            wanted = set(cols)
            show_id = cfg.get("show_node_id", True)
            show_x  = cfg.get("show_x", True)
            show_y  = cfg.get("show_y", True)
            for i in range(self._col_list.count()):
                it = self._col_list.item(i)
                key = it.data(Qt.UserRole)
                if key == "_node_id": checked = show_id
                elif key == "_x":     checked = show_x
                elif key == "_y":     checked = show_y
                else:                 checked = key in wanted
                it.setCheckState(Qt.Checked if checked else Qt.Unchecked)
        self._rows.setCurrentIndex(int(cfg.get("max_rows_choice", 0)))
        self._selected_node_ids = list(cfg.get("selected_node_ids") or [])
        self._node_mode.blockSignals(True)
        self._node_mode.setCurrentIndex(
            1 if cfg.get("node_filter_mode") == "selected" else 0)
        self._node_mode.blockSignals(False)
        self._update_node_sel_label()
        # Sweep/time checklists aren't populated yet at restore time (that
        # happens once the actual result loads and calls update_sweep_values/
        # update_time_values) — stage the desired selection for them to pick
        # up. Fall back to the old singular sweep_index/time_index keys from
        # a cfg saved before this checklist UI existed.
        if "sweep_indices" in cfg:
            self._pending_sweep_indices = list(cfg.get("sweep_indices") or [])
        elif cfg.get("sweep_index", -1) not in (None, -1):
            self._pending_sweep_indices = [cfg["sweep_index"]]
        if "time_indices" in cfg:
            self._pending_time_indices = list(cfg.get("time_indices") or [])
        elif cfg.get("time_index", -1) not in (None, -1):
            self._pending_time_indices = [cfg["time_index"]]
        self._sync_time_section_visibility()


# ══════════════════════════════════════════════════════════════════════════════
#  PostprocPanel — instance manager shown in the left stack
# ══════════════════════════════════════════════════════════════════════════════

class PostprocPanel(QWidget):
    """
    Manages postprocessing instances.  Emits signals that MainWindow acts on
    to create/destroy canvas tabs and left-stack settings panels.
    """
    instance_added    = Signal(int, str, str)  # (id, kind, name)
    instance_removed  = Signal(int)            # id
    instance_selected = Signal(int)            # id  → switch stack + tab

    _counter = 0

    def clear_all(self):
        """Remove all instance rows from the table (called on file open/new)."""
        while self._tbl.rowCount() > 0:
            self._tbl.removeRow(0)
        self._instances.clear()
        # Also drop any not-yet-consumed restore cfgs from a previous file —
        # otherwise a leftover entry could get matched against an unrelated
        # instance in the next-opened file if ids happen to collide.
        if hasattr(self, "_restore_cfgs"):
            self._restore_cfgs.clear()

    def __init__(self):
        super().__init__()
        self._instances: List[dict] = []   # {id, kind, name}
        lay = QVBoxLayout(self); lay.setContentsMargins(10, 10, 10, 10); lay.setSpacing(10)

        hdr = QLabel("📊  Postprocessing")
        hdr.setStyleSheet(f"color:{C['text_hi']};font-weight:bold;font-size:13px;")
        lay.addWidget(hdr)

        # ── Add buttons ────────────────────────────────────────────────────
        add_row = QHBoxLayout(); add_row.setSpacing(6)
        for label, kind in [("+ Contour",   "contour"),
                             ("+ Deformed",  "deformed"),
                             ("+ Line",      "line"),
                             ("+ Animation", "animation"),
                             ("+ Table",     "table")]:
            b = QPushButton(label)
            style_btn(b, "btn_add")
            b.clicked.connect(lambda _=False, k=kind: self._add(k))
            add_row.addWidget(b)
        lay.addLayout(add_row)

        # ── Instance table ─────────────────────────────────────────────────
        g = _section("INSTANCES")
        self._tbl = QTableWidget(0, 2)
        self._tbl.setHorizontalHeaderLabels(["Name", "Type"])
        self._tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self._tbl.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self._tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._tbl.setAlternatingRowColors(True)
        self._tbl.setFixedHeight(160)
        self._tbl.itemSelectionChanged.connect(self._on_row_selected)
        g.layout().addWidget(self._tbl)

        del_btn = QPushButton("✕  Remove Selected")
        style_btn(del_btn, "btn_del")
        del_btn.clicked.connect(self._remove_selected)
        g.layout().addWidget(del_btn)
        lay.addWidget(g)

        # ── Status ─────────────────────────────────────────────────────────
        self._status = QLabel("No result loaded — run the solver first.")
        self._status.setStyleSheet(f"color:{C['text_dim']};font-size:11px;")
        self._status.setWordWrap(True)
        lay.addWidget(self._status)
        lay.addStretch()

    # ── Public ─────────────────────────────────────────────────────────────
    def update_status(self, mesh, result):
        n = len(result.node_ids)
        # Detect thermal results by kind ('thermal' for stationary,
        # 'transient_thermal' for the raw TransientResult returned straight
        # from the solver) — falling back to attribute sniffing so this
        # stays correct even if a new result kind is added later.
        kind = getattr(result, 'kind', '')
        T = getattr(result, 'T', None)
        vm = getattr(result, 'node_vmises', None)
        is_thermal = kind in ('thermal', 'transient_thermal') or (
            T is not None and vm is None)
        if is_thermal:
            if T is not None and len(T) > 0:
                self._status.setText(
                    f"✓ Thermal result — {n} nodes  |  "
                    f"T: {T.min():.3g} … {T.max():.3g} K")
            else:
                self._status.setText(f"✓ Thermal result — {n} nodes")
        elif vm is not None and len(vm) > 0:
            fmin = vm.min(); fmax = vm.max()
            self._status.setText(
                f"✓ Result loaded — {n} nodes  |  "
                f"σVM: {fmin:.3g} … {fmax:.3g} Pa")
        else:
            self._status.setText(f"✓ Result loaded — {n} nodes")

    # ── Internal ───────────────────────────────────────────────────────────
    def _next_id(self) -> int:
        PostprocPanel._counter += 1
        return PostprocPanel._counter

    def _add(self, kind: str) -> int:
        labels = {"contour": "Contour", "deformed": "Deformed", "line": "Line Plot",
                  "animation": "Animation", "table": "Table"}
        count  = sum(1 for inst in self._instances if inst["kind"] == kind) + 1
        name   = f"{labels[kind]} {count}"
        inst_id = self._next_id()
        self._instances.append({"id": inst_id, "kind": kind, "name": name})

        r = self._tbl.rowCount(); self._tbl.insertRow(r)
        self._tbl.setItem(r, 0, QTableWidgetItem(name))
        self._tbl.setItem(r, 1, QTableWidgetItem(labels[kind]))
        self._tbl.selectRow(r)

        self.instance_added.emit(inst_id, kind, name)
        return inst_id

    def _remove_selected(self):
        rows = sorted(set(i.row() for i in self._tbl.selectedItems()), reverse=True)
        if not rows:
            return
        for r in rows:
            if r < len(self._instances):
                inst = self._instances.pop(r)
                self._tbl.removeRow(r)
                self.instance_removed.emit(inst["id"])

    def remove_by_id(self, inst_id: int) -> bool:
        """Remove one instance by id, same effect as selecting its row and
        clicking Remove — the console/script-friendly counterpart to
        _remove_selected() (which reads the table's current selection)."""
        row = next((r for r, inst in enumerate(self._instances) if inst["id"] == inst_id), None)
        if row is None:
            return False
        inst = self._instances.pop(row)
        self._tbl.removeRow(row)
        self.instance_removed.emit(inst["id"])
        return True

    def all_instances(self) -> list:
        """Public accessor: [{'id':..,'kind':..,'name':..}, ...] for every
        postproc instance — used by the console's list_postproc()."""
        return [dict(inst) for inst in self._instances]

    def _on_row_selected(self):
        rows = list(set(i.row() for i in self._tbl.selectedItems()))
        if rows and rows[0] < len(self._instances):
            self.instance_selected.emit(self._instances[rows[0]]["id"])

    def select_instance(self, inst_id: int):
        """Programmatically select an instance's row — used to keep the
        table in sync when the instance is instead selected via the tree
        navigator. Signals are blocked so this can't re-emit
        instance_selected and loop back through MainWindow."""
        for r, inst in enumerate(self._instances):
            if inst["id"] == inst_id:
                if r not in set(i.row() for i in self._tbl.selectedItems()):
                    self._tbl.blockSignals(True)
                    self._tbl.selectRow(r)
                    self._tbl.blockSignals(False)
                break

    def _restore_instance(self, inst: dict):
        # Restore a saved postprocessing instance (called during file open)
        labels = {"contour": "Contour", "deformed": "Deformed",
                  "line": "Line Plot", "animation": "Animation", "table": "Table"}
        kind = inst.get("kind", "contour")
        name = inst.get("name", labels.get(kind, "Plot"))
        inst_id = inst.get("id", self._next_id())
        if any(i["id"] == inst_id for i in self._instances):
            inst_id = self._next_id()
        PostprocPanel._counter = max(PostprocPanel._counter, inst_id)
        self._instances.append({"id": inst_id, "kind": kind, "name": name})
        r = self._tbl.rowCount(); self._tbl.insertRow(r)
        self._tbl.setItem(r, 0, QTableWidgetItem(name))
        self._tbl.setItem(r, 1, QTableWidgetItem(labels.get(kind, kind)))
        # Stash cfg BEFORE emitting instance_added — that signal is handled
        # synchronously (direct connection, same thread) by
        # MainWindow._on_pp_instance_added, which looks up
        # self._restore_cfgs[inst_id] to apply + render the saved state right
        # away. Emitting first meant the dict entry didn't exist yet when the
        # slot ran, so a restored instance's settings/graph were silently
        # never applied.
        if not hasattr(self, "_restore_cfgs"):
            self._restore_cfgs = {}
        self._restore_cfgs[inst_id] = inst.get("cfg", {})
        self.instance_added.emit(inst_id, kind, name)