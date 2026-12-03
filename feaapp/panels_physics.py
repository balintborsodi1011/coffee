"""
panels_physics.py — Physics study management.

Fixes applied:
  Fix 2: Applied tab shows a 3-col table (Kind | Group | –) plus a detail
          panel below that expands every field of the selected row.
  Fix 3: Moment load (Mz) added to solid panel.  The solver skips Mz for
          non-beam meshes but stores the value regardless so the BC is not lost.
  Transient panels: _TransientSolidPanel and _TransientThermalPanel mirror
          the stationary panels with time-domain IC / amplitude controls.
"""
from typing import Optional, List, Dict, Tuple
import math

_SOLID_TIME_OPTIONS = ["Stationary", "Transient", "Eigenfrequency", "Linear Buckling"]
_HEAT_TIME_OPTIONS  = ["Stationary", "Transient"]
_PHYSICS_OPTIONS    = ["Solid Mechanics", "Heat Transfer"]
_STUDY_ICONS = {"Solid Mechanics": "🔩", "Heat Transfer": "🌡"}

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel, QPushButton,
    QComboBox, QGroupBox, QTableWidget, QTableWidgetItem, QLineEdit,
    QHeaderView, QAbstractItemView, QSizePolicy, QMessageBox,
    QCheckBox, QTabWidget, QScrollArea, QFrame, QDoubleSpinBox, QSpinBox,
    QStackedWidget,
)
from PySide6.QtCore import Qt, Signal
from .app_globals import C, _section, _lbl, _scroll_wrap, _eval_param, ParamInput, style_btn
from .data_model import logger, study_store, named_sel_store, Study, UNIT_CATEGORIES, UNIT_LOOKUP
from .panels_elem_settings import _infer_mesh_type
from . import commands as _cmd


def _allowed_physics_for(mt: Optional[dict]) -> List[str]:
    """Physics types valid for a given mesh element type (see _infer_mesh_type).

    Beam meshes (3 DOF/node: ux, uy, rz) have no thermal formulation in this
    solver — run_heat_transfer() rejects them outright. Truss and 2-D
    continuum meshes support both Solid Mechanics and Heat Transfer.
    Returns [] if mt is None (no mesh)."""
    if mt is None:
        return []
    if mt.get('dim') == 1 and mt.get('family') == 'Beam':
        return ["Solid Mechanics"]
    return list(_PHYSICS_OPTIONS)

_TAB_SS = (
    f"QTabWidget::pane{{border:1px solid {C['border']};background:{C['bg1']};}}"
    f"QTabBar::tab{{background:{C['bg2']};color:{C['text_dim']};"
    f"  padding:5px 10px;border:1px solid {C['border']};"
    f"  border-bottom:none;border-radius:3px 3px 0 0;margin-right:2px;}}"
    f"QTabBar::tab:selected{{background:{C['bg1']};color:{C['text_hi']};"
    f"  border-color:{C['accent']};}}"
)


# ─────────────────────────────────────────────────────────────────────────────
#  Shared helpers
# ─────────────────────────────────────────────────────────────────────────────

class _UnitEdit(QWidget):
    def __init__(self, unit_cat, default_unit, placeholder="0.0 or param"):
        super().__init__()
        lay = QHBoxLayout(self); lay.setContentsMargins(0,0,0,0); lay.setSpacing(3)
        self._cat = unit_cat
        self._edit = QLineEdit(); self._edit.setPlaceholderText(placeholder)
        self._edit.textChanged.connect(self._validate)
        units = list(UNIT_CATEGORIES.get(unit_cat, {"":1.0}).keys())
        self._unit = QComboBox(); self._unit.addItems(units)
        if default_unit in units: self._unit.setCurrentText(default_unit)
        lay.addWidget(self._edit, stretch=3); lay.addWidget(self._unit, stretch=1)

    def _validate(self, txt):
        from .app_globals import _eval_param_silent
        txt = txt.strip()
        if not txt: self._edit.setStyleSheet(""); return
        self._edit.setStyleSheet("" if _eval_param_silent(txt) is not None
                                 else f"border:1px solid {C['red']};")

    def si_value(self):
        txt = self._edit.text().strip()
        if not txt: return None
        raw = _eval_param(txt)
        if raw is None: return None
        _, mult = UNIT_LOOKUP.get(self._unit.currentText(), ("", 1.0))
        return raw * mult

    def setText(self, t): self._edit.setText(t)
    def setUnit(self, u):
        idx = self._unit.findText(u)
        if idx >= 0: self._unit.setCurrentIndex(idx)
    def text(self): return self._edit.text()
    def unit(self): return self._unit.currentText()


def _ns_combo(dims=(0,1,2)):
    cb = QComboBox()
    cb.addItem("(select physical group)", userData=None)
    for ns in named_sel_store.all():
        if ns.dim in dims:
            cb.addItem(f"[{ns.type_label()}]  {ns.name}", userData=ns.id)
    return cb


def _repopulate_ns_combo(cb, dims=(0,1)):
    cur = cb.currentData()
    cb.blockSignals(True); cb.clear()
    cb.addItem("(select physical group)", userData=None)
    for ns in named_sel_store.all():
        if ns.dim in dims:
            cb.addItem(f"[{ns.type_label()}]  {ns.name}", userData=ns.id)
    for i in range(cb.count()):
        if cb.itemData(i) == cur: cb.setCurrentIndex(i); break
    cb.blockSignals(False)


def _scroll(w):
    """No longer wraps in a nested QScrollArea — the whole study panel is
    already placed inside a single outer QScrollArea by main_window, and a
    second, inner scroll area per section caused content to be constrained
    to a narrow viewport (forcing a horizontal scrollbar to appear well
    before it was needed, instead of the panel simply growing downward).
    Kept as a thin pass-through so existing call sites don't need to change."""
    return w


# ─────────────────────────────────────────────────────────────────────────────
#  Fix 2: Applied table — 3 cols + detail panel
# ─────────────────────────────────────────────────────────────────────────────

def _make_applied_widget():
    """Returns (outer_widget, table, detail_label).
    The table has 3 cols: Kind | Group | (delete btn).
    Selecting a row populates the detail label below."""
    outer = QWidget(); lay = QVBoxLayout(outer); lay.setContentsMargins(8,8,8,8); lay.setSpacing(6)

    tbl = QTableWidget(0, 3)
    tbl.setHorizontalHeaderLabels(["Kind", "Group", ""])
    tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
    tbl.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
    tbl.horizontalHeader().setSectionResizeMode(2, QHeaderView.Fixed)
    tbl.setColumnWidth(2, 36)
    tbl.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
    tbl.setSelectionMode(QAbstractItemView.SingleSelection)
    tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
    tbl.setAlternatingRowColors(True)
    tbl.setMinimumHeight(120)
    tbl.setMaximumHeight(200)
    lay.addWidget(tbl)

    # Detail panel
    sep = QFrame(); sep.setFrameShape(QFrame.HLine)
    sep.setStyleSheet(f"color:{C['border']};")
    lay.addWidget(sep)

    detail_hdr = QLabel("Selected entry details:")
    detail_hdr.setStyleSheet(f"color:{C['text_dim']};font-size:11px;font-weight:bold;")
    lay.addWidget(detail_hdr)

    detail_lbl = QLabel("—  select a row above  —")
    detail_lbl.setStyleSheet(
        f"color:{C['text']};font-size:11px;padding:6px 8px;"
        f"background:{C['bg3']};border-radius:4px;")
    detail_lbl.setWordWrap(True)
    detail_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
    lay.addWidget(detail_lbl)
    lay.addStretch()

    return outer, tbl, detail_lbl


# ══════════════════════════════════════════════════════════════════════════════
#  PhysicsPanel
# ══════════════════════════════════════════════════════════════════════════════
class PhysicsPanel(QWidget):
    study_added   = Signal(object)
    study_removed = Signal(object)

    def __init__(self):
        super().__init__()
        self._mesh_type: Optional[dict] = None   # set by on_mesh_changed()
        lay = QVBoxLayout(self); lay.setContentsMargins(10,10,10,10); lay.setSpacing(8)
        hdr = QLabel("⚡  Studies")
        hdr.setStyleSheet(f"color:{C['text_hi']};font-weight:bold;font-size:13px;")
        lay.addWidget(hdr)

        # ── Mesh-type status banner ───────────────────────────────────────
        self._mesh_banner = QLabel("")
        self._mesh_banner.setWordWrap(True)
        self._mesh_banner.setStyleSheet(f"font-size:10px;padding:5px 8px;border-radius:4px;")
        lay.addWidget(self._mesh_banner)

        g = _section("NEW STUDY")
        f = QFormLayout(); f.setSpacing(6)
        self._phys_cb = QComboBox(); self._phys_cb.addItems(_PHYSICS_OPTIONS)
        self._time_cb = QComboBox(); self._time_cb.addItems(_SOLID_TIME_OPTIONS)
        self._phys_cb.currentTextChanged.connect(self._on_phys_changed)
        f.addRow(_lbl("Physics:", True), self._phys_cb)
        f.addRow(_lbl("Analysis:", True), self._time_cb)
        g.layout().addLayout(f)
        self._btn_add = QPushButton("＋  Add Study"); style_btn(self._btn_add, "btn_add")
        self._btn_add.clicked.connect(self._add_study)
        g.layout().addWidget(self._btn_add)
        lay.addWidget(g)

        g2 = _section("STUDIES")
        self._tbl = QTableWidget(0, 3)
        self._tbl.setHorizontalHeaderLabels(["Study", "Order", ""])
        self._tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self._tbl.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self._tbl.horizontalHeader().setSectionResizeMode(2, QHeaderView.Fixed)
        self._tbl.setColumnWidth(2, 36)
        self._tbl.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._tbl.setSelectionMode(QAbstractItemView.SingleSelection)
        self._tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._tbl.setAlternatingRowColors(True); self._tbl.setFixedHeight(140)
        g2.layout().addWidget(self._tbl)
        brow = QHBoxLayout(); brow.setSpacing(4)
        self._btn_up = QPushButton("▲  Move Up"); self._btn_dn = QPushButton("▼  Move Down")
        self._btn_up.clicked.connect(self._move_up); self._btn_dn.clicked.connect(self._move_down)
        brow.addWidget(self._btn_up); brow.addWidget(self._btn_dn)
        g2.layout().addLayout(brow)
        lay.addWidget(g2)
        lay.addStretch()
        self._sid_for_row = []
        self._apply_no_mesh_state()   # initial state until on_mesh_changed() fires
        self.refresh()

    # ── Public API: called from main_window whenever the mesh changes ─────

    def on_mesh_changed(self, mesh, mesh_cfg: Optional[dict] = None):
        """Called whenever the actual mesh changes (generated, loaded, or
        cleared). mesh=None means no mesh is present. A study can only be
        created once a mesh exists, and the available physics types are
        restricted to what the current mesh's element type supports."""
        self._mesh_type = _infer_mesh_type(mesh, mesh_cfg)
        if self._mesh_type is None:
            self._apply_no_mesh_state()
        else:
            self._apply_mesh_state(self._mesh_type)
            # Warn (don't block) if existing studies are no longer
            # compatible with the new mesh — e.g. mesh was regenerated as
            # Beam after a Heat Transfer study was created on a Truss mesh.
            allowed = _allowed_physics_for(self._mesh_type)
            incompatible = [s for s in study_store.all() if s.physics not in allowed]
            if incompatible:
                names = ", ".join(s.label for s in incompatible)
                logger.warn(
                    f"Mesh changed to {self._mesh_type['label']} — existing "
                    f"stud{'y is' if len(incompatible)==1 else 'ies are'} no "
                    f"longer compatible: {names}. Solving will fail until "
                    f"removed or the mesh is changed back.")

    # ── Mesh-state helpers ──────────────────────────────────────────────────

    def _apply_no_mesh_state(self):
        self._mesh_banner.setText(
            "⬡  No mesh in the model yet.\n"
            "Generate a mesh in the Meshing panel first — a study can only "
            "be created once a mesh exists.")
        self._mesh_banner.setStyleSheet(
            f"color:{C['text_dim']};font-size:11px;padding:5px 8px;"
            f"border-radius:4px;background:{C['bg3']};")
        self._phys_cb.setEnabled(False)
        self._time_cb.setEnabled(False)
        self._btn_add.setEnabled(False)

    def _apply_mesh_state(self, mt: dict):
        allowed = _allowed_physics_for(mt)
        self._mesh_banner.setText(
            f"⬡  Mesh:  {mt['label']}\n"
            f"Available physics:  {', '.join(allowed)}")
        self._mesh_banner.setStyleSheet(
            f"color:{C['accent3']};font-size:10px;padding:5px 8px;"
            f"border-radius:4px;background:{C['bg3']};")
        self._phys_cb.setEnabled(True)
        self._time_cb.setEnabled(True)
        self._btn_add.setEnabled(True)

        prev = self._phys_cb.currentText()
        self._phys_cb.blockSignals(True)
        self._phys_cb.clear()
        self._phys_cb.addItems(allowed)
        if prev in allowed:
            self._phys_cb.setCurrentText(prev)
        self._phys_cb.blockSignals(False)
        self._on_phys_changed(self._phys_cb.currentText())

    def _on_phys_changed(self, txt):
        self._time_cb.blockSignals(True); self._time_cb.clear()
        self._time_cb.addItems(_SOLID_TIME_OPTIONS if txt == "Solid Mechanics"
                               else _HEAT_TIME_OPTIONS)
        self._time_cb.blockSignals(False)

    def _add_study(self):
        if self._mesh_type is None:
            QMessageBox.warning(
                self, "No Mesh",
                "A study can only be created once a mesh exists.\n"
                "Go to Meshing → Generate Mesh first.")
            return
        allowed = _allowed_physics_for(self._mesh_type)
        phys = self._phys_cb.currentText()
        if phys not in allowed:
            QMessageBox.warning(
                self, "Incompatible Physics",
                f"'{phys}' is not available for the current mesh "
                f"({self._mesh_type['label']}).\n"
                f"Available: {', '.join(allowed)}.")
            return
        # Delegates to MainWindow._cmd_create_study — the same function the
        # console's create_study() calls — so this button and a script can
        # never diverge in what mesh-compatibility check gets applied.
        self.window()._cmd_create_study(phys, self._time_cb.currentText())

    def _selected_row(self):
        rows = self._tbl.selectionModel().selectedRows()
        return rows[0].row() if rows else -1

    def _move_up(self):
        row = self._selected_row()
        if row <= 0: return
        studies = study_store.all()
        _cmd.move_study(studies[row].id, "up")
        self.refresh(); self._tbl.selectRow(row-1)

    def _move_down(self):
        row = self._selected_row(); studies = study_store.all()
        if row < 0 or row >= len(studies)-1: return
        _cmd.move_study(studies[row].id, "down")
        self.refresh(); self._tbl.selectRow(row+1)

    def refresh(self):
        self._tbl.blockSignals(True); self._tbl.setRowCount(0); self._sid_for_row = []
        for i, s in enumerate(study_store.all()):
            r = self._tbl.rowCount(); self._tbl.insertRow(r)
            self._tbl.setItem(r, 0, QTableWidgetItem(s.label))
            self._tbl.setItem(r, 1, QTableWidgetItem(str(i+1)))
            btn = QPushButton("✕"); style_btn(btn, "btn_del", compact=True); btn.setFixedWidth(28)
            btn.clicked.connect(lambda _, sid=s.id: _cmd.remove_study(sid))
            self._tbl.setCellWidget(r, 2, btn); self._sid_for_row.append(s.id)
        self._tbl.blockSignals(False)


# ══════════════════════════════════════════════════════════════════════════════
#  Base mixin: NS name lookup + table populate used by all panels
# ══════════════════════════════════════════════════════════════════════════════
class _StudyPanelBase(QWidget):
    """Base for the four study-type panels.

    Sections used to live in a QTabWidget's tabs. They are now pages of an
    internal QStackedWidget with no visible tab bar — the tree navigator
    drives which page is shown (see show_section()). The 'applied' section
    is the default page shown when the study's own tree node (not one of
    its sub-branches) is selected."""
    def __init__(self):
        super().__init__()
        self._stack = QStackedWidget()
        self._section_idx: Dict[str, int] = {}
        self.sections_for_tree: List[Tuple[str, str]] = []  # [(key,label), ...] excl. 'applied'

    def _add_section(self, key: str, widget: QWidget):
        idx = self._stack.addWidget(widget)
        self._section_idx[key] = idx

    def show_section(self, key: Optional[str]):
        idx = self._section_idx.get(key) if key else None
        if idx is None:
            idx = self._section_idx.get("applied", 0)
            key = "applied"
        if key == "applied" and hasattr(self, "_refresh_summary"):
            self._refresh_summary()
        self._stack.setCurrentIndex(idx)

    def _ns_name(self, ns_id):
        if ns_id is None: return "(global)"
        ns = next((n for n in named_sel_store.all() if n.id == ns_id), None)
        return ns.name if ns else f"NS#{ns_id}"

    def _populate_applied_table(self, tbl, detail_lbl, entries, del_cb):
        """entries: list of dicts with _cat ('bc'|'load') and _idx fields added."""
        tbl.setRowCount(0)
        for e in entries:
            r = tbl.rowCount(); tbl.insertRow(r)
            tbl.setItem(r, 0, QTableWidgetItem(self._kind_label(e)))
            tbl.setItem(r, 1, QTableWidgetItem(self._ns_name(e.get("ns_id"))))
            btn = QPushButton("✕"); style_btn(btn, "btn_del", compact=True); btn.setFixedWidth(28)
            cat  = e.get("_cat", "bc")
            idx  = e.get("_idx", 0)
            btn.clicked.connect(lambda _, c=cat, i=idx: del_cb(c, i))
            tbl.setCellWidget(r, 2, btn)
        # Wire selection → detail.
        # Disconnect any previous _on_sel closures first — _populate_applied_table
        # is called on every refresh, and repeated connect() calls accumulate stale
        # closures that still reference the old entries list, causing IndexError when
        # the selected row index exceeds the old list's length.
        # PySide6 emits a RuntimeWarning (not an exception) when disconnecting a
        # signal on a C++ object that has already been garbage-collected; we suppress
        # it with warnings.catch_warnings so it never reaches the user's console.
        import warnings as _warnings
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", RuntimeWarning)
            try:
                tbl.itemSelectionChanged.disconnect()
            except (RuntimeError, TypeError, AttributeError):
                pass
        def _on_sel():
            rows = tbl.selectionModel().selectedRows()
            if not rows: detail_lbl.setText("—  select a row above  —"); return
            row_idx = rows[0].row()
            if row_idx < 0 or row_idx >= len(entries):
                detail_lbl.setText("—  select a row above  —"); return
            detail_lbl.setText(self._detail_text(entries[row_idx]))
        tbl.itemSelectionChanged.connect(_on_sel)

    def _kind_label(self, e): return e.get("kind", "?")
    def _detail_text(self, e): return str(e)

    # ── Curve-group chain check (used by Distributed Load sections) ────────
    def _resolve_ns_curve_chain(self, ns_id):
        """Run the kernel's curve-chain analysis on a curve-group Named
        Selection's CURRENT live tags. A distributed load's q1→q2 traction
        only has one unambiguous meaning when the group is a single
        connected, non-branching path (open chain or closed loop) — this
        is what actually gets checked, not just "does the group exist"."""
        if ns_id is None:
            return dict(ok=False, reason="Select a physical group first.")
        ns = next((n for n in named_sel_store.all() if n.id == ns_id), None)
        if ns is None:
            return dict(ok=False, reason="Selected physical group no longer exists.")
        if not ns.tags:
            return dict(ok=False, reason=f"'{ns.name}' currently has no curves.")
        from .kernel import kernel as _kernel
        return _kernel.curve_group_chain_info(ns.tags)

    def _chain_info_text(self, info):
        if not info.get('ok'):
            return f"\u26a0  {info.get('reason','Invalid curve group.')}"
        if info.get('closed'):
            return ("Closed loop — no distinct start/end point; q\u2081 is applied "
                    "at an arbitrary point on the loop and q\u2082 where the loop "
                    "returns to it.")
        sx, sy = info['start_xy']; ex, ey = info['end_xy']
        su = info['start_uid'] if info['start_uid'] is not None else '?'
        eu = info['end_uid']   if info['end_uid']   is not None else '?'
        return (f"Start: P{su} ({sx:.3f}, {sy:.3f})    \u2192    "
                f"End: P{eu} ({ex:.3f}, {ey:.3f})")

    def _wire_dist_load_chain_ui(self, ns_combo, info_label, add_btn):
        """Keep info_label/add_btn in sync with ns_combo's current curve
        group. Returns the update function so callers can also invoke it
        manually (e.g. from refresh_ns(), whose _repopulate_ns_combo()
        blocks signals while rebuilding the combo, so currentIndexChanged
        won't fire on its own right after a repopulate)."""
        def _update():
            ns_id = ns_combo.currentData()
            if ns_id is None:
                info_label.setText("")
                add_btn.setEnabled(True)
                return
            info = self._resolve_ns_curve_chain(ns_id)
            ok = info.get('ok', False)
            info_label.setText(self._chain_info_text(info))
            info_label.setStyleSheet(
                f"color:{C['red'] if not ok else C['text_dim']};font-size:10.5px;")
            add_btn.setEnabled(ok)
        ns_combo.currentIndexChanged.connect(_update)
        _update()
        return _update


# ══════════════════════════════════════════════════════════════════════════════
#  Stationary Solid panel  [ BCs | Loads | Applied ]
# ══════════════════════════════════════════════════════════════════════════════
class _StationarySolidPanel(_StudyPanelBase):
    def __init__(self, study):
        super().__init__()
        self._study = study
        lay = QVBoxLayout(self); lay.setContentsMargins(0,0,0,0)
        self._add_section("applied", self._build_applied_tab())
        self._add_section("bc",      self._build_bc_tab())
        self._add_section("loads",   self._build_loads_tab())
        self.sections_for_tree = [
            ("bc",    "📌  Boundary Conditions"),
            ("loads", "⬇  Loads"),
        ]
        lay.addWidget(self._stack)
        self.show_section("applied")

    # ── BC tab ────────────────────────────────────────────────────────────
    def _build_bc_tab(self):
        inner = QWidget(); lay = QVBoxLayout(inner); lay.setContentsMargins(8,8,8,8); lay.setSpacing(8)
        lay.addWidget(self._build_disp_bc()); lay.addStretch()
        return _scroll(inner)

    def _build_disp_bc(self):
        g = _section("DISPLACEMENT BC  (Points or Curves)")
        note = QLabel(
            "Fix Ux, Uy and/or Rz on the selected physical group.\n"
            "Rz is enforced only on beam element meshes.\n"
            "Accepts numbers or parameter expressions (e.g. 0, u_max, -delta).")
        note.setStyleSheet(f"color:{C['text_dim']};font-size:11px;"); note.setWordWrap(True)
        g.layout().addWidget(note)
        f = QFormLayout(); f.setSpacing(5)
        self._dbc_ns = _ns_combo(dims=(0,1)); f.addRow(_lbl("Physical group:", True), self._dbc_ns)
        dof_cfg = [
            ("_dbc_fix_x", "_dbc_ux", "Fix Ux", "length", "m",   "0", True),
            ("_dbc_fix_y", "_dbc_uy", "Fix Uy", "length", "m",   "0", True),
            ("_dbc_fix_z", "_dbc_rz", "Fix Rz", "angle",  "rad", "0", False),
        ]
        for fix_attr, val_attr, label, cat, unit, default, checked in dof_cfg:
            cb = QCheckBox(label); cb.setChecked(checked)
            cb.setStyleSheet(f"color:{C['text']};")
            w  = _UnitEdit(cat, unit, "0.0 or param"); w.setText(default)
            setattr(self, fix_attr, cb); setattr(self, val_attr, w)
            row = QHBoxLayout(); row.addWidget(cb); row.addWidget(w, stretch=1)
            f.addRow("", row)
        g.layout().addLayout(f)
        btn = QPushButton("＋  Add Displacement BC"); style_btn(btn, "btn_add")
        btn.clicked.connect(self._add_disp_bc); g.layout().addWidget(btn)
        return g

    def _add_disp_bc(self):
        ns_id = self._dbc_ns.currentData()
        if ns_id is None:
            QMessageBox.warning(self, "No Group", "Select a physical group first."); return
        if not any([self._dbc_fix_x.isChecked(), self._dbc_fix_y.isChecked(),
                    self._dbc_fix_z.isChecked()]):
            QMessageBox.warning(self, "Nothing Fixed", "Check at least one DOF."); return
        _cmd.add_displacement_bc(
            self._study.id, ns_id,
            fix_x=self._dbc_fix_x.isChecked(), ux=self._dbc_ux.text(), ux_unit=self._dbc_ux.unit(),
            fix_y=self._dbc_fix_y.isChecked(), uy=self._dbc_uy.text(), uy_unit=self._dbc_uy.unit(),
            fix_z=self._dbc_fix_z.isChecked(), rz=self._dbc_rz.text(), rz_unit=self._dbc_rz.unit())
        self._refresh_summary()

    # ── Loads tab ─────────────────────────────────────────────────────────
    def _build_loads_tab(self):
        inner = QWidget(); lay = QVBoxLayout(inner); lay.setContentsMargins(8,8,8,8); lay.setSpacing(8)
        lay.addWidget(self._build_point_force())
        lay.addWidget(self._build_moment_load())   # Fix 3
        lay.addWidget(self._build_dist_load())
        lay.addStretch()
        return _scroll(inner)

    def _build_point_force(self):
        g = _section("POINT FORCE  (Points)")
        note = QLabel(
            "Concentrated force/moment at physical point group nodes.\n"
            "Fx / Fy: force components.  Mz: moment — applied to beam "
            "DOFs only; ignored for continuum elements.")
        note.setStyleSheet(f"color:{C['text_dim']};font-size:11px;"); note.setWordWrap(True)
        g.layout().addWidget(note)
        f = QFormLayout(); f.setSpacing(5)
        self._pf_ns = _ns_combo(dims=(0,)); f.addRow(_lbl("Physical group:", True), self._pf_ns)
        self._pf_fx = _UnitEdit("force",  "N",    "0 or param");     self._pf_fx.setText("0")
        self._pf_fy = _UnitEdit("force",  "N",    "-1000 or param"); self._pf_fy.setText("-1000")
        self._pf_mz = _UnitEdit("moment", "N·m",  "0 or param");     self._pf_mz.setText("0")
        f.addRow(_lbl("Fx:", True), self._pf_fx)
        f.addRow(_lbl("Fy:", True), self._pf_fy)
        f.addRow(_lbl("Mz (beam only):", True), self._pf_mz)
        g.layout().addLayout(f)
        btn = QPushButton("＋  Add Point Force / Moment"); style_btn(btn, "btn_add")
        btn.clicked.connect(self._add_point_force); g.layout().addWidget(btn)
        return g

    def _add_point_force(self):
        ns_id = self._pf_ns.currentData()
        if ns_id is None:
            QMessageBox.warning(self, "No Group", "Select a physical group first."); return
        _cmd.add_point_force(self._study.id, ns_id,
            fx=self._pf_fx.text(), fx_unit=self._pf_fx.unit(),
            fy=self._pf_fy.text(), fy_unit=self._pf_fy.unit(),
            mz=self._pf_mz.text(), mz_unit=self._pf_mz.unit())
        self._refresh_summary()

    # Fix 3: standalone moment section (redundant with Mz in point force,
    # kept for clarity; references the same data format)
    def _build_moment_load(self):
        g = _section("MOMENT LOAD  (Curves — Beam elements)")
        note = QLabel(
            "Apply a distributed moment per unit length along a beam curve.\n"
            "This load is stored as 'moment_dist' and is ignored by the solver "
            "if the mesh does not contain beam elements.")
        note.setStyleSheet(f"color:{C['text_dim']};font-size:11px;"); note.setWordWrap(True)
        g.layout().addWidget(note)
        f = QFormLayout(); f.setSpacing(5)
        self._ml_ns = _ns_combo(dims=(1,)); f.addRow(_lbl("Physical group:", True), self._ml_ns)
        self._ml_mz = _UnitEdit("moment_per_length", "N·m/m", "0 or param"); self._ml_mz.setText("0")
        f.addRow(_lbl("mz  [N·m/m]:", True), self._ml_mz)
        g.layout().addLayout(f)
        btn = QPushButton("＋  Add Distributed Moment"); style_btn(btn, "btn_add")
        btn.clicked.connect(self._add_moment_load); g.layout().addWidget(btn)
        return g

    def _add_moment_load(self):
        ns_id = self._ml_ns.currentData()
        if ns_id is None:
            QMessageBox.warning(self, "No Group", "Select a physical group first."); return
        _cmd.add_distributed_moment(self._study.id, ns_id,
            mz=self._ml_mz.text(), mz_unit=self._ml_mz.unit())
        self._refresh_summary()

    def _build_dist_load(self):
        g = _section("DISTRIBUTED LOAD  (Curves)")
        note = QLabel(
            "Linearly varying traction along a curve.\n"
            "Global: world X/Y.  Local: X=tangent, Y=normal.")
        note.setStyleSheet(f"color:{C['text_dim']};font-size:11px;"); note.setWordWrap(True)
        g.layout().addWidget(note)
        f = QFormLayout(); f.setSpacing(5)
        self._dl_ns = _ns_combo(dims=(1,)); f.addRow(_lbl("Physical group:", True), self._dl_ns)
        self._dl_chain_lbl = QLabel(""); self._dl_chain_lbl.setWordWrap(True)
        f.addRow(_lbl("", True), self._dl_chain_lbl)
        self._dl_csys = QComboBox(); self._dl_csys.addItems(["Global", "Local"])
        f.addRow(_lbl("Coordinate system:", True), self._dl_csys)
        for attr, label, default in [
            ("_dl_q1x", "q₁x  start:", "0"), ("_dl_q1y", "q₁y  start:", "-1000"),
            ("_dl_q2x", "q₂x  end:",   "0"), ("_dl_q2y", "q₂y  end:",   "-1000"),
        ]:
            w = _UnitEdit("distributed_load", "N/m", "value or param"); w.setText(default)
            setattr(self, attr, w); f.addRow(_lbl(label, True), w)
        g.layout().addLayout(f)
        btn = QPushButton("＋  Add Distributed Load"); style_btn(btn, "btn_add")
        btn.clicked.connect(self._add_dist_load); g.layout().addWidget(btn)
        self._dl_add_btn = btn
        self._update_dl_chain = self._wire_dist_load_chain_ui(self._dl_ns, self._dl_chain_lbl, btn)
        return g

    def _add_dist_load(self):
        ns_id = self._dl_ns.currentData()
        if ns_id is None:
            QMessageBox.warning(self, "No Group", "Select a physical group first."); return
        info = self._resolve_ns_curve_chain(ns_id)
        if not info.get('ok'):
            QMessageBox.warning(self, "Invalid Curve Group",
                "This physical group can't be used for a distributed load:\n\n"
                f"{info.get('reason','Invalid curve group.')}")
            return
        _cmd.add_distributed_load(self._study.id, ns_id,
            csys=self._dl_csys.currentText(),
            q1x=self._dl_q1x.text(), q1x_unit=self._dl_q1x.unit(),
            q1y=self._dl_q1y.text(), q1y_unit=self._dl_q1y.unit(),
            q2x=self._dl_q2x.text(), q2x_unit=self._dl_q2x.unit(),
            q2y=self._dl_q2y.text(), q2y_unit=self._dl_q2y.unit())
        self._refresh_summary()

    # ── Applied tab ───────────────────────────────────────────────────────
    def _build_applied_tab(self):
        outer, self._summary_tbl, self._detail_lbl = _make_applied_widget()
        self._refresh_summary(); return outer

    # ── Summary helpers ───────────────────────────────────────────────────
    def _kind_label(self, e):
        return {"disp": "Disp BC", "force": "Point Force/Moment",
                "moment_dist": "Dist Moment", "dist_load": "Dist Load",
                "thermal_strain": "Thermal Strain (coupling)",
                }.get(e.get("kind","?"), e.get("kind","?"))

    def _detail_text(self, e):
        k = e.get("kind", "")
        ns = self._ns_name(e.get("ns_id"))
        if k == "disp":
            parts = []
            if e.get("fix_x"): parts.append(f"Ux = {e.get('ux_expr','0')} {e.get('ux_unit','m')}")
            if e.get("fix_y"): parts.append(f"Uy = {e.get('uy_expr','0')} {e.get('uy_unit','m')}")
            if e.get("fix_z"): parts.append(f"Rz = {e.get('rz_expr','0')} {e.get('rz_unit','rad')}")
            return f"Group: {ns}\n" + "\n".join(parts)
        elif k == "force":
            return (f"Group: {ns}\n"
                    f"Fx = {e.get('fx_expr','0')} {e.get('fx_unit','N')}\n"
                    f"Fy = {e.get('fy_expr','0')} {e.get('fy_unit','N')}\n"
                    f"Mz = {e.get('mz_expr','0')} {e.get('mz_unit','N·m')}  (beam only)")
        elif k == "moment_dist":
            return (f"Group: {ns}\n"
                    f"mz = {e.get('mz_expr','0')} {e.get('mz_unit','N·m/m')}")
        elif k == "dist_load":
            cs = e.get("csys","Global")
            return (f"Group: {ns}  [{cs}]\n"
                    f"q₁ = ({e.get('q1x_expr','0')}, {e.get('q1y_expr','0')}) {e.get('q1x_unit','N/m')}\n"
                    f"q₂ = ({e.get('q2x_expr','0')}, {e.get('q2y_expr','0')}) {e.get('q2x_unit','N/m')}")
        elif k == "thermal_strain":
            parent = study_store.by_id(e.get('parent_study_id'))
            src = parent.label if parent else f"study #{e.get('parent_study_id')} (missing)"
            return (f"Source: {src}\nT_ref = {e.get('T_ref_expr','293.15')} {e.get('T_ref_unit','K')}\n"
                    f"(configured in the Solve panel)")
        return str(e)

    def _refresh_summary(self):
        tbl = self._summary_tbl; tbl.setRowCount(0)
        all_entries = []
        for i, e in enumerate(self._study.bcs):
            all_entries.append({**e, "_cat": "bc", "_idx": i})
        for i, e in enumerate(self._study.loads):
            all_entries.append({**e, "_cat": "load", "_idx": i})
        self._populate_applied_table(tbl, self._detail_lbl, all_entries, self._del_entry)

    def _del_entry(self, cat, idx):
        _cmd.delete_bc_or_load(self._study.id, cat, idx)
        self._refresh_summary()

    def refresh_ns(self):
        for attr, dims in [("_dbc_ns",(0,1)), ("_pf_ns",(0,)),
                           ("_ml_ns",(1,)),   ("_dl_ns",(1,))]:
            cb = getattr(self, attr, None)
            if cb: _repopulate_ns_combo(cb, dims)
        if hasattr(self, "_update_dl_chain"): self._update_dl_chain()


# ══════════════════════════════════════════════════════════════════════════════
#  Transient Solid panel  [ ICs | BCs | Loads | Time Settings | Applied ]
# ══════════════════════════════════════════════════════════════════════════════
class _TransientSolidPanel(_StudyPanelBase):
    """Mirrors _StationarySolidPanel with initial conditions and time settings.
    The solver integration (Newmark-β) parameters are configured here.
    BCs and loads are identical in kind to the stationary case but each entry
    also stores an optional time-activation window (t_start, t_end) and an
    amplitude expression (default '1' → constant load)."""
    def __init__(self, study):
        super().__init__()
        self._study = study
        lay = QVBoxLayout(self); lay.setContentsMargins(0,0,0,0)
        self._add_section("applied", self._build_applied_tab())
        self._add_section("ic",      self._build_ic_tab())
        self._add_section("bc",      self._build_bc_tab())
        self._add_section("loads",   self._build_loads_tab())
        self.sections_for_tree = [
            ("ic",    "🕐  Initial Conditions"),
            ("bc",    "📌  Boundary Conditions"),
            ("loads", "⬇  Loads"),
        ]
        lay.addWidget(self._stack)
        self.show_section("applied")

    # ── Initial conditions ─────────────────────────────────────────────────
    def _build_ic_tab(self):
        inner = QWidget(); lay = QVBoxLayout(inner); lay.setContentsMargins(8,8,8,8); lay.setSpacing(8)

        g = _section("INITIAL DISPLACEMENT  (optional)")
        note = QLabel("Uniform initial displacement field (u₀).  Leave blank for zero.")
        note.setStyleSheet(f"color:{C['text_dim']};font-size:11px;"); note.setWordWrap(True)
        g.layout().addWidget(note)
        f = QFormLayout(); f.setSpacing(5)
        self._ic_ux0 = _UnitEdit("length", "m", "0 or param"); self._ic_ux0.setText("0")
        self._ic_uy0 = _UnitEdit("length", "m", "0 or param"); self._ic_uy0.setText("0")
        f.addRow(_lbl("Ux₀:", True), self._ic_ux0)
        f.addRow(_lbl("Uy₀:", True), self._ic_uy0)
        g.layout().addLayout(f)
        lay.addWidget(g)

        g2 = _section("INITIAL VELOCITY  (optional)")
        note2 = QLabel("Uniform initial velocity field (v₀).  Leave blank for zero.")
        note2.setStyleSheet(f"color:{C['text_dim']};font-size:11px;"); note2.setWordWrap(True)
        g2.layout().addWidget(note2)
        f2 = QFormLayout(); f2.setSpacing(5)
        self._ic_vx0 = _UnitEdit("velocity", "m/s", "0 or param"); self._ic_vx0.setText("0")
        self._ic_vy0 = _UnitEdit("velocity", "m/s", "0 or param"); self._ic_vy0.setText("0")
        f2.addRow(_lbl("vx₀:", True), self._ic_vx0)
        f2.addRow(_lbl("vy₀:", True), self._ic_vy0)
        g2.layout().addLayout(f2)
        lay.addWidget(g2)

        btn = QPushButton("＋  Apply Initial Conditions"); style_btn(btn, "btn_add")
        btn.clicked.connect(self._add_ics)
        lay.addWidget(btn); lay.addStretch()
        return _scroll(inner)

    def _add_ics(self):
        _cmd.set_initial_disp_vel(self._study.id,
            ux0=self._ic_ux0.text(), ux0_unit=self._ic_ux0.unit(),
            uy0=self._ic_uy0.text(), uy0_unit=self._ic_uy0.unit(),
            vx0=self._ic_vx0.text(), vx0_unit=self._ic_vx0.unit(),
            vy0=self._ic_vy0.text(), vy0_unit=self._ic_vy0.unit())
        self._refresh_summary()

    # ── BC tab — same BCs as stationary, plus time window ─────────────────
    def _build_bc_tab(self):
        inner = QWidget(); lay = QVBoxLayout(inner); lay.setContentsMargins(8,8,8,8); lay.setSpacing(8)
        lay.addWidget(self._build_disp_bc_transient()); lay.addStretch()
        return _scroll(inner)

    def _build_disp_bc_transient(self):
        g = _section("DISPLACEMENT BC  (Points or Curves)")
        note = QLabel(
            "Prescribe Ux, Uy and/or Rz with a time-varying amplitude.\n\n"
            "Value field  — the peak displacement (e.g. 0.01 m).\n"
            "Amplitude expr  — multiplied by the value at every timestep:\n"
            "  '1'                     → constant (step application)\n"
            "  't/t_ramp'              → linear ramp (e.g. t/0.5)\n"
            "  'sin(2*pi*f*t)'         → sinusoidal prescribed motion\n"
            "  '0.5*(1-cos(pi*t/tr))' → smooth half-cosine ramp\n\n"
            "Reactions are computed and reported in the console after solving.\n"
            "Rz is enforced only on beam element meshes.")
        note.setStyleSheet(f"color:{C['text_dim']};font-size:11px;"); note.setWordWrap(True)
        g.layout().addWidget(note)
        f = QFormLayout(); f.setSpacing(5)
        self._tdbc_ns = _ns_combo(dims=(0,1)); f.addRow(_lbl("Physical group:", True), self._tdbc_ns)
        for fix_attr, val_attr, label, cat, unit, default, checked in [
            ("_tdbc_fix_x","_tdbc_ux","Prescribe Ux","length","m",  "0",True),
            ("_tdbc_fix_y","_tdbc_uy","Prescribe Uy","length","m",  "0",True),
            ("_tdbc_fix_z","_tdbc_rz","Prescribe Rz","angle","rad", "0",False),
        ]:
            cb = QCheckBox(label); cb.setChecked(checked)
            cb.setStyleSheet(f"color:{C['text']};")
            w  = _UnitEdit(cat, unit, "0.0 or param"); w.setText(default)
            setattr(self, fix_attr, cb); setattr(self, val_attr, w)
            row = QHBoxLayout(); row.addWidget(cb); row.addWidget(w, stretch=1)
            f.addRow("", row)
        self._tdbc_amp  = QLineEdit("1"); self._tdbc_amp.setPlaceholderText("amp(t): 1, t/0.5, sin(2*pi*f*t), …")
        self._tdbc_ts   = _UnitEdit("time","s","0 or param"); self._tdbc_ts.setText("0")
        self._tdbc_te   = QLineEdit("inf"); self._tdbc_te.setPlaceholderText("end time or inf")
        f.addRow(_lbl("Amplitude expr:", True), self._tdbc_amp)
        f.addRow(_lbl("t_start:",        True), self._tdbc_ts)
        f.addRow(_lbl("t_end:",          True), self._tdbc_te)
        g.layout().addLayout(f)
        btn = QPushButton("＋  Add Displacement BC"); style_btn(btn, "btn_add")
        btn.clicked.connect(self._add_disp_bc_transient); g.layout().addWidget(btn)
        return g

    def _add_disp_bc_transient(self):
        ns_id = self._tdbc_ns.currentData()
        if ns_id is None:
            QMessageBox.warning(self, "No Group", "Select a physical group first."); return
        if not any([self._tdbc_fix_x.isChecked(), self._tdbc_fix_y.isChecked(),
                    self._tdbc_fix_z.isChecked()]):
            QMessageBox.warning(self, "Nothing Fixed", "Check at least one DOF."); return
        _cmd.add_displacement_bc(
            self._study.id, ns_id,
            fix_x=self._tdbc_fix_x.isChecked(), ux=self._tdbc_ux.text(), ux_unit=self._tdbc_ux.unit(),
            fix_y=self._tdbc_fix_y.isChecked(), uy=self._tdbc_uy.text(), uy_unit=self._tdbc_uy.unit(),
            fix_z=self._tdbc_fix_z.isChecked(), rz=self._tdbc_rz.text(), rz_unit=self._tdbc_rz.unit(),
            amp=self._tdbc_amp.text(), t_start=self._tdbc_ts.text(), t_end=self._tdbc_te.text())
        self._refresh_summary()

    # ── Loads tab ─────────────────────────────────────────────────────────
    # NOTE: the "thermal_strain" cross-study coupling used to be configured
    # here. It has moved to the Solve panel (panels_solve.py) so both
    # stationary and transient Solid Mechanics studies can use it from one
    # place. This tab's Applied summary still displays it (see _kind_label /
    # _detail_text below) since it's stored the same way, in study.loads.
    def _build_loads_tab(self):
        inner = QWidget(); lay = QVBoxLayout(inner); lay.setContentsMargins(8,8,8,8); lay.setSpacing(8)
        lay.addWidget(self._build_point_force_transient())
        lay.addWidget(self._build_moment_load_transient())
        lay.addWidget(self._build_dist_load_transient())
        lay.addStretch()
        return _scroll(inner)

    def _build_point_force_transient(self):
        g = _section("POINT FORCE / MOMENT  (Points)")
        note = QLabel(
            "Concentrated force/moment with time-dependent amplitude amp(t).\n"
            "Mz is applied only to beam DOFs; ignored for continuum elements.")
        note.setStyleSheet(f"color:{C['text_dim']};font-size:11px;"); note.setWordWrap(True)
        g.layout().addWidget(note)
        f = QFormLayout(); f.setSpacing(5)
        self._tpf_ns = _ns_combo(dims=(0,)); f.addRow(_lbl("Physical group:", True), self._tpf_ns)
        self._tpf_fx  = _UnitEdit("force",  "N",   "0 or param");    self._tpf_fx.setText("0")
        self._tpf_fy  = _UnitEdit("force",  "N",   "0 or param");    self._tpf_fy.setText("-1000")
        self._tpf_mz  = _UnitEdit("moment", "N·m", "0 or param");    self._tpf_mz.setText("0")
        self._tpf_amp = QLineEdit("1"); self._tpf_amp.setPlaceholderText("amp(t), e.g. sin(2*pi*f*t)")
        self._tpf_ts  = _UnitEdit("time","s","0"); self._tpf_ts.setText("0")
        self._tpf_te  = QLineEdit("inf")
        f.addRow(_lbl("Fx:", True), self._tpf_fx)
        f.addRow(_lbl("Fy:", True), self._tpf_fy)
        f.addRow(_lbl("Mz (beam only):", True), self._tpf_mz)
        f.addRow(_lbl("Amplitude expr:", True), self._tpf_amp)
        f.addRow(_lbl("t_start:", True), self._tpf_ts)
        f.addRow(_lbl("t_end:",   True), self._tpf_te)
        g.layout().addLayout(f)
        btn = QPushButton("＋  Add Point Force / Moment"); style_btn(btn, "btn_add")
        btn.clicked.connect(self._add_point_force_transient); g.layout().addWidget(btn)
        return g

    def _add_point_force_transient(self):
        ns_id = self._tpf_ns.currentData()
        if ns_id is None:
            QMessageBox.warning(self, "No Group", "Select a physical group first."); return
        _cmd.add_point_force(self._study.id, ns_id,
            fx=self._tpf_fx.text(), fx_unit=self._tpf_fx.unit(),
            fy=self._tpf_fy.text(), fy_unit=self._tpf_fy.unit(),
            mz=self._tpf_mz.text(), mz_unit=self._tpf_mz.unit(),
            amp=self._tpf_amp.text(), t_start=self._tpf_ts.text(), t_end=self._tpf_te.text())
        self._refresh_summary()

    def _build_moment_load_transient(self):
        g = _section("DISTRIBUTED MOMENT  (Curves — Beam elements)")
        note = QLabel("Distributed moment per unit length along a beam curve, with amp(t).")
        note.setStyleSheet(f"color:{C['text_dim']};font-size:11px;"); note.setWordWrap(True)
        g.layout().addWidget(note)
        f = QFormLayout(); f.setSpacing(5)
        self._tml_ns  = _ns_combo(dims=(1,)); f.addRow(_lbl("Physical group:", True), self._tml_ns)
        self._tml_mz  = _UnitEdit("moment_per_length","N·m/m","0 or param"); self._tml_mz.setText("0")
        self._tml_amp = QLineEdit("1"); self._tml_amp.setPlaceholderText("amp(t)")
        self._tml_ts  = _UnitEdit("time","s","0"); self._tml_ts.setText("0")
        self._tml_te  = QLineEdit("inf")
        f.addRow(_lbl("mz  [N·m/m]:", True), self._tml_mz)
        f.addRow(_lbl("Amplitude expr:", True), self._tml_amp)
        f.addRow(_lbl("t_start:", True), self._tml_ts)
        f.addRow(_lbl("t_end:",   True), self._tml_te)
        g.layout().addLayout(f)
        btn = QPushButton("＋  Add Distributed Moment"); style_btn(btn, "btn_add")
        btn.clicked.connect(self._add_moment_transient); g.layout().addWidget(btn)
        return g

    def _add_moment_transient(self):
        ns_id = self._tml_ns.currentData()
        if ns_id is None:
            QMessageBox.warning(self, "No Group", "Select a physical group first."); return
        _cmd.add_distributed_moment(self._study.id, ns_id,
            mz=self._tml_mz.text(), mz_unit=self._tml_mz.unit(),
            amp=self._tml_amp.text(), t_start=self._tml_ts.text(), t_end=self._tml_te.text())
        self._refresh_summary()

    def _build_dist_load_transient(self):
        g = _section("DISTRIBUTED LOAD  (Curves)")
        note = QLabel("Linearly varying traction with time-dependent amplitude amp(t).")
        note.setStyleSheet(f"color:{C['text_dim']};font-size:11px;"); note.setWordWrap(True)
        g.layout().addWidget(note)
        f = QFormLayout(); f.setSpacing(5)
        self._tdl_ns   = _ns_combo(dims=(1,)); f.addRow(_lbl("Physical group:", True), self._tdl_ns)
        self._tdl_chain_lbl = QLabel(""); self._tdl_chain_lbl.setWordWrap(True)
        f.addRow(_lbl("", True), self._tdl_chain_lbl)
        self._tdl_csys = QComboBox(); self._tdl_csys.addItems(["Global","Local"])
        f.addRow(_lbl("Coordinate system:", True), self._tdl_csys)
        for attr, label, default in [
            ("_tdl_q1x","q₁x  start:","0"), ("_tdl_q1y","q₁y  start:","-1000"),
            ("_tdl_q2x","q₂x  end:",  "0"), ("_tdl_q2y","q₂y  end:",  "-1000"),
        ]:
            w = _UnitEdit("distributed_load","N/m","value or param"); w.setText(default)
            setattr(self, attr, w); f.addRow(_lbl(label, True), w)
        self._tdl_amp = QLineEdit("1"); self._tdl_amp.setPlaceholderText("amp(t)")
        self._tdl_ts  = _UnitEdit("time","s","0"); self._tdl_ts.setText("0")
        self._tdl_te  = QLineEdit("inf")
        f.addRow(_lbl("Amplitude expr:", True), self._tdl_amp)
        f.addRow(_lbl("t_start:", True), self._tdl_ts)
        f.addRow(_lbl("t_end:",   True), self._tdl_te)
        g.layout().addLayout(f)
        btn = QPushButton("＋  Add Distributed Load"); style_btn(btn, "btn_add")
        btn.clicked.connect(self._add_dist_load_transient); g.layout().addWidget(btn)
        self._tdl_add_btn = btn
        self._update_tdl_chain = self._wire_dist_load_chain_ui(self._tdl_ns, self._tdl_chain_lbl, btn)
        return g

    def _add_dist_load_transient(self):
        ns_id = self._tdl_ns.currentData()
        if ns_id is None:
            QMessageBox.warning(self, "No Group", "Select a physical group first."); return
        info = self._resolve_ns_curve_chain(ns_id)
        if not info.get('ok'):
            QMessageBox.warning(self, "Invalid Curve Group",
                "This physical group can't be used for a distributed load:\n\n"
                f"{info.get('reason','Invalid curve group.')}")
            return
        _cmd.add_distributed_load(self._study.id, ns_id,
            csys=self._tdl_csys.currentText(),
            q1x=self._tdl_q1x.text(), q1x_unit=self._tdl_q1x.unit(),
            q1y=self._tdl_q1y.text(), q1y_unit=self._tdl_q1y.unit(),
            q2x=self._tdl_q2x.text(), q2x_unit=self._tdl_q2x.unit(),
            q2y=self._tdl_q2y.text(), q2y_unit=self._tdl_q2y.unit(),
            amp=self._tdl_amp.text(), t_start=self._tdl_ts.text(), t_end=self._tdl_te.text())
        self._refresh_summary()

    # ── Applied tab ───────────────────────────────────────────────────────
    def _build_applied_tab(self):
        outer, self._summary_tbl, self._detail_lbl = _make_applied_widget()
        self._refresh_summary(); return outer

    def _kind_label(self, e):
        return {"disp":"Disp BC","force":"Point Force/Moment",
                "moment_dist":"Dist Moment","dist_load":"Dist Load",
                "disp_vel":"Initial Disp/Vel","time_settings":"Time Settings",
                "thermal_strain":"Thermal Strain (coupling)",
                }.get(e.get("kind","?"), e.get("kind","?"))

    def _detail_text(self, e):
        k = e.get("kind","")
        ns = self._ns_name(e.get("ns_id"))
        amp = e.get("amp_expr","1"); ts = e.get("t_start","0"); te = e.get("t_end","inf")
        time_str = f"\namp(t) = {amp}  |  active [{ts}, {te}]"
        if k == "disp_vel":
            return (f"Ux₀={e.get('ux0_expr','0')} {e.get('ux0_unit','m')},  "
                    f"Uy₀={e.get('uy0_expr','0')} {e.get('uy0_unit','m')}\n"
                    f"vx₀={e.get('vx0_expr','0')} {e.get('vx0_unit','m/s')},  "
                    f"vy₀={e.get('vy0_expr','0')} {e.get('vy0_unit','m/s')}")
        if k == "time_settings":
            return (f"t ∈ [{e.get('t_start','0')}, {e.get('t_end','1')}] {e.get('t_end_unit','s')}\n"
                    f"Δt = {e.get('dt','0.01')} {e.get('dt_unit','s')},  "
                    f"save every {e.get('save_every','0.1')} {e.get('save_unit','s')}\n"
                    f"Newmark β={e.get('newmark_beta',0.25)}, γ={e.get('newmark_gamma',0.5)}\n"
                    f"Rayleigh α={e.get('rayleigh_alpha',0)}, β={e.get('rayleigh_beta',0)}\n"
                    f"Mass: {e.get('mass_form','Consistent')}")
        if k == "disp":
            parts = []
            if e.get("fix_x"): parts.append(f"Ux={e.get('ux_expr','0')} {e.get('ux_unit','m')}")
            if e.get("fix_y"): parts.append(f"Uy={e.get('uy_expr','0')} {e.get('uy_unit','m')}")
            if e.get("fix_z"): parts.append(f"Rz={e.get('rz_expr','0')} {e.get('rz_unit','rad')}")
            return f"Group: {ns}\n" + "\n".join(parts) + time_str
        if k == "force":
            return (f"Group: {ns}\n"
                    f"Fx={e.get('fx_expr','0')} {e.get('fx_unit','N')},  "
                    f"Fy={e.get('fy_expr','0')} {e.get('fy_unit','N')},  "
                    f"Mz={e.get('mz_expr','0')} {e.get('mz_unit','N·m')}" + time_str)
        if k == "moment_dist":
            return f"Group: {ns}\nmz={e.get('mz_expr','0')} {e.get('mz_unit','N·m/m')}" + time_str
        if k == "dist_load":
            return (f"Group: {ns}  [{e.get('csys','Global')}]\n"
                    f"q₁=({e.get('q1x_expr','0')},{e.get('q1y_expr','0')})  "
                    f"q₂=({e.get('q2x_expr','0')},{e.get('q2y_expr','0')})" + time_str)
        if k == "thermal_strain":
            parent = study_store.by_id(e.get('parent_study_id'))
            src = parent.label if parent else f"study #{e.get('parent_study_id')} (missing)"
            return (f"Source: {src}\nT_ref = {e.get('T_ref_expr','293.15')} {e.get('T_ref_unit','K')}\n"
                    f"(configured in the Solve panel)")
        return str(e)

    def _refresh_summary(self):
        tbl = self._summary_tbl; tbl.setRowCount(0)
        all_entries = []
        for i, e in enumerate(getattr(self._study, 'ics', [])):
            all_entries.append({**e, "_cat": "ic", "_idx": i})
        for i, e in enumerate(self._study.bcs):
            all_entries.append({**e, "_cat": "bc", "_idx": i})
        for i, e in enumerate(self._study.loads):
            all_entries.append({**e, "_cat": "load", "_idx": i})
        self._populate_applied_table(tbl, self._detail_lbl, all_entries, self._del_entry)

    def _del_entry(self, cat, idx):
        _cmd.delete_bc_or_load(self._study.id, cat, idx)
        self._refresh_summary()

    def refresh_ns(self):
        for attr, dims in [
            ("_tdbc_ns",(0,1)), ("_tpf_ns",(0,)),
            ("_tml_ns",(1,)),   ("_tdl_ns",(1,))
        ]:
            cb = getattr(self, attr, None)
            if cb: _repopulate_ns_combo(cb, dims)
        if hasattr(self, "_update_tdl_chain"): self._update_tdl_chain()


# ══════════════════════════════════════════════════════════════════════════════
#  Stationary Thermal panel  [ Initial Temp | BCs | Loads | Applied ]
# ══════════════════════════════════════════════════════════════════════════════
class _StationaryThermalPanel(_StudyPanelBase):
    def __init__(self, study):
        super().__init__()
        self._study = study
        lay = QVBoxLayout(self); lay.setContentsMargins(0,0,0,0)
        self._add_section("applied", self._build_applied_tab())
        self._add_section("temp",    self._build_init_tab())
        self._add_section("bc",      self._build_bc_tab())
        self._add_section("loads",   self._build_loads_tab())
        self.sections_for_tree = [
            ("temp",  "🌡  Initial Temp"),
            ("bc",    "📌  Boundary Conditions"),
            ("loads", "⬇  Loads"),
        ]
        lay.addWidget(self._stack)
        self.show_section("applied")

    def _build_init_tab(self):
        inner = QWidget(); lay = QVBoxLayout(inner); lay.setContentsMargins(8,8,8,8); lay.setSpacing(8)
        lay.addWidget(self._build_init_temp()); lay.addStretch(); return inner

    def _build_bc_tab(self):
        inner = QWidget(); lay = QVBoxLayout(inner); lay.setContentsMargins(8,8,8,8); lay.setSpacing(8)
        lay.addWidget(self._build_prescribed_temp())
        lay.addWidget(self._build_convection()); lay.addStretch()
        return _scroll(inner)

    def _build_loads_tab(self):
        inner = QWidget(); lay = QVBoxLayout(inner); lay.setContentsMargins(8,8,8,8); lay.setSpacing(8)
        lay.addWidget(self._build_heat_flux()); lay.addStretch(); return inner

    def _build_applied_tab(self):
        outer, self._summary_tbl, self._detail_lbl = _make_applied_widget()
        self._refresh_summary(); return outer

    def _build_init_temp(self):
        g = _section("GLOBAL INITIAL TEMPERATURE  (mandatory)")
        note = QLabel(
            "Sets the initial / ambient temperature for the whole model.\n"
            "Prescribed Temperature BCs override this locally on their nodes.\n"
            "The solver aborts if this BC is missing.")
        note.setStyleSheet(f"color:{C['text_dim']};font-size:11px;"); note.setWordWrap(True)
        g.layout().addWidget(note)
        f = QFormLayout(); f.setSpacing(5)
        self._it_T = _UnitEdit("temperature","K","293.15 or param"); self._it_T.setText("293.15")
        f.addRow(_lbl("T₀:", True), self._it_T); g.layout().addLayout(f)
        btn = QPushButton("＋  Set Global Initial Temperature"); style_btn(btn, "btn_add")
        btn.clicked.connect(self._add_init_temp); g.layout().addWidget(btn)
        return g

    def _add_init_temp(self):
        _cmd.set_global_initial_temperature(self._study.id,
            T=self._it_T.text(), T_unit=self._it_T.unit())
        self._refresh_summary()

    def _build_prescribed_temp(self):
        g = _section("PRESCRIBED TEMPERATURE  (Points or Curves)")
        note = QLabel("Dirichlet BC: fix temperature on selected physical group.")
        note.setStyleSheet(f"color:{C['text_dim']};font-size:11px;"); note.setWordWrap(True)
        g.layout().addWidget(note)
        f = QFormLayout(); f.setSpacing(5)
        self._ptbc_ns = _ns_combo(dims=(0,1)); f.addRow(_lbl("Physical group:", True), self._ptbc_ns)
        self._ptbc_T  = _UnitEdit("temperature","K","300 or param"); self._ptbc_T.setText("300")
        f.addRow(_lbl("Temperature T:", True), self._ptbc_T); g.layout().addLayout(f)
        btn = QPushButton("＋  Add Prescribed Temperature"); style_btn(btn, "btn_add")
        btn.clicked.connect(self._add_temp_bc); g.layout().addWidget(btn)
        return g

    def _add_temp_bc(self):
        ns_id = self._ptbc_ns.currentData()
        if ns_id is None:
            QMessageBox.warning(self, "No Group", "Select a physical group first."); return
        _cmd.add_prescribed_temperature(self._study.id, ns_id,
            T=self._ptbc_T.text(), T_unit=self._ptbc_T.unit())
        self._refresh_summary()

    def _build_heat_flux(self):
        g = _section("HEAT FLUX  (Curves, Neumann BC)")
        note = QLabel("Uniform normal heat flux on a curve.  Positive = into domain.")
        note.setStyleSheet(f"color:{C['text_dim']};font-size:11px;"); note.setWordWrap(True)
        g.layout().addWidget(note)
        f = QFormLayout(); f.setSpacing(5)
        self._hf_ns = _ns_combo(dims=(1,)); f.addRow(_lbl("Physical group:", True), self._hf_ns)
        self._hf_q  = _UnitEdit("heat_flux","W/m²","1000 or param"); self._hf_q.setText("0")
        f.addRow(_lbl("Heat flux q:", True), self._hf_q); g.layout().addLayout(f)
        btn = QPushButton("＋  Add Heat Flux"); style_btn(btn, "btn_add")
        btn.clicked.connect(self._add_heat_flux); g.layout().addWidget(btn)
        return g

    def _add_heat_flux(self):
        ns_id = self._hf_ns.currentData()
        if ns_id is None:
            QMessageBox.warning(self, "No Group", "Select a physical group first."); return
        _cmd.add_heat_flux(self._study.id, ns_id,
            q=self._hf_q.text(), q_unit=self._hf_q.unit())
        self._refresh_summary()

    def _build_convection(self):
        g = _section("CONVECTION  (Curves, Robin BC)")
        note = QLabel("q = h·(T − T∞).  Adds stiffness term h·T and load h·T∞.")
        note.setStyleSheet(f"color:{C['text_dim']};font-size:11px;"); note.setWordWrap(True)
        g.layout().addWidget(note)
        f = QFormLayout(); f.setSpacing(5)
        self._conv_ns   = _ns_combo(dims=(1,)); f.addRow(_lbl("Physical group:", True), self._conv_ns)
        self._conv_h    = _UnitEdit("heat_transfer_coeff","W/(m²·K)","25 or param")
        self._conv_Tinf = _UnitEdit("temperature","K","293.15 or param")
        self._conv_h.setText("25"); self._conv_Tinf.setText("293.15")
        f.addRow(_lbl("h [W/(m²·K)]:", True), self._conv_h)
        f.addRow(_lbl("T∞ (ambient):", True), self._conv_Tinf)
        g.layout().addLayout(f)
        btn = QPushButton("＋  Add Convection BC"); style_btn(btn, "btn_add")
        btn.clicked.connect(self._add_convection); g.layout().addWidget(btn)
        return g

    def _add_convection(self):
        ns_id = self._conv_ns.currentData()
        if ns_id is None:
            QMessageBox.warning(self, "No Group", "Select a physical group first."); return
        _cmd.add_convection_bc(self._study.id, ns_id,
            h=self._conv_h.text(), h_unit=self._conv_h.unit(),
            Tinf=self._conv_Tinf.text(), Tinf_unit=self._conv_Tinf.unit())
        self._refresh_summary()

    def _kind_label(self, e):
        return {"init_temp":"Init Temp","temp_bc":"Temp BC",
                "heat_flux":"Heat Flux","convection":"Convection",
                "thermoelastic":"Thermoelastic Effect (coupling)",
                }.get(e.get("kind","?"), e.get("kind","?"))

    def _detail_text(self, e):
        k = e.get("kind",""); ns = self._ns_name(e.get("ns_id"))
        if k == "init_temp":
            return f"T₀ = {e.get('T_expr','0')} {e.get('T_unit','K')}  (global initial temperature)"
        if k == "temp_bc":
            return f"Group: {ns}\nT = {e.get('T_expr','0')} {e.get('T_unit','K')}"
        if k == "heat_flux":
            return f"Group: {ns}\nq = {e.get('q_expr','0')} {e.get('q_unit','W/m²')}"
        if k == "convection":
            return (f"Group: {ns}\n"
                    f"h = {e.get('h_expr','0')} {e.get('h_unit','W/(m²·K)')}\n"
                    f"T∞ = {e.get('Tinf_expr','0')} {e.get('Tinf_unit','K')}")
        if k == "thermoelastic":
            parent = study_store.by_id(e.get('parent_study_id'))
            src = parent.label if parent else f"study #{e.get('parent_study_id')} (missing)"
            return (f"Source: {src}\nT0 = {e.get('T0_expr','293.15')} {e.get('T0_unit','K')}\n"
                    f"(configured in the Solve panel; contributes 0 in a stationary study — "
                    f"see Solve panel note)")
        return str(e)

    def _refresh_summary(self):
        tbl = self._summary_tbl; tbl.setRowCount(0)
        all_entries = []
        for i, e in enumerate(self._study.bcs):
            all_entries.append({**e, "_cat":"bc", "_idx":i})
        for i, e in enumerate(self._study.loads):
            all_entries.append({**e, "_cat":"load", "_idx":i})
        self._populate_applied_table(tbl, self._detail_lbl, all_entries, self._del_entry)

    def _del_entry(self, cat, idx):
        _cmd.delete_bc_or_load(self._study.id, cat, idx)
        self._refresh_summary()

    def refresh_ns(self):
        for attr, dims in [("_ptbc_ns",(0,1)), ("_hf_ns",(1,)), ("_conv_ns",(1,))]:
            cb = getattr(self, attr, None)
            if cb: _repopulate_ns_combo(cb, dims)


# ══════════════════════════════════════════════════════════════════════════════
#  Transient Thermal panel  [ ICs | BCs | Loads | Time Settings | Applied ]
# ══════════════════════════════════════════════════════════════════════════════
class _TransientThermalPanel(_StudyPanelBase):
    """Mirrors _StationaryThermalPanel with time settings and amplitude controls.
    Additional BCs unique to transient thermal:
      • Time-varying prescribed temperature (amp(t) multiplier)
      • Radiation BC: q = ε·σ·(T⁴ − T_surr⁴)  — stored for future solver support
    The same BCs as stationary thermal are present; loads gain amp(t) fields."""

    def __init__(self, study):
        super().__init__()
        self._study = study
        lay = QVBoxLayout(self); lay.setContentsMargins(0,0,0,0)
        self._add_section("applied", self._build_applied_tab())
        self._add_section("ic",      self._build_ic_tab())
        self._add_section("bc",      self._build_bc_tab())
        self._add_section("loads",   self._build_loads_tab())
        self.sections_for_tree = [
            ("ic",    "🌡  Initial Conditions"),
            ("bc",    "📌  Boundary Conditions"),
            ("loads", "⬇  Loads"),
        ]
        lay.addWidget(self._stack)
        self.show_section("applied")

    # ── IC tab ────────────────────────────────────────────────────────────
    def _build_ic_tab(self):
        inner = QWidget(); lay = QVBoxLayout(inner); lay.setContentsMargins(8,8,8,8); lay.setSpacing(8)
        g = _section("INITIAL TEMPERATURE  (mandatory)")
        note = QLabel(
            "Sets the uniform initial temperature T₀ over the entire model.\n"
            "Prescribed Temperature BCs are enforced from t=0, overriding T₀ locally.\n"
            "This value is required — the solver aborts without it.")
        note.setStyleSheet(f"color:{C['text_dim']};font-size:11px;"); note.setWordWrap(True)
        g.layout().addWidget(note)
        f = QFormLayout(); f.setSpacing(5)
        self._tt_T0 = _UnitEdit("temperature","K","293.15 or param"); self._tt_T0.setText("293.15")
        f.addRow(_lbl("T₀:", True), self._tt_T0)
        g.layout().addLayout(f)
        btn = QPushButton("＋  Set Initial Temperature"); style_btn(btn, "btn_add")
        btn.clicked.connect(self._add_init_temp)
        g.layout().addWidget(btn); lay.addWidget(g); lay.addStretch()
        return inner

    def _add_init_temp(self):
        _cmd.set_initial_temperature(self._study.id,
            T0=self._tt_T0.text(), T0_unit=self._tt_T0.unit())
        self._refresh_summary()

    # ── BC tab ────────────────────────────────────────────────────────────
    def _build_bc_tab(self):
        inner = QWidget(); lay = QVBoxLayout(inner); lay.setContentsMargins(8,8,8,8); lay.setSpacing(8)
        lay.addWidget(self._build_prescribed_temp())
        lay.addWidget(self._build_convection())
        lay.addWidget(self._build_radiation())
        lay.addStretch()
        return _scroll(inner)

    def _build_prescribed_temp(self):
        g = _section("PRESCRIBED TEMPERATURE  (Points or Curves)")
        note = QLabel(
            "Dirichlet BC: T(t) = T_base · amp(t).\n"
            "amp(t) = '1' for constant; use e.g. 'sin(2*pi*f*t)' for oscillating.")
        note.setStyleSheet(f"color:{C['text_dim']};font-size:11px;"); note.setWordWrap(True)
        g.layout().addWidget(note)
        f = QFormLayout(); f.setSpacing(5)
        self._ttp_ns  = _ns_combo(dims=(0,1)); f.addRow(_lbl("Physical group:", True), self._ttp_ns)
        self._ttp_T   = _UnitEdit("temperature","K","300 or param"); self._ttp_T.setText("300")
        self._ttp_amp = QLineEdit("1"); self._ttp_amp.setPlaceholderText("amp(t), e.g. 1")
        self._ttp_ts  = _UnitEdit("time","s","0"); self._ttp_ts.setText("0")
        self._ttp_te  = QLineEdit("inf")
        f.addRow(_lbl("T_base:", True), self._ttp_T)
        f.addRow(_lbl("Amplitude expr:", True), self._ttp_amp)
        f.addRow(_lbl("t_start:", True), self._ttp_ts)
        f.addRow(_lbl("t_end:",   True), self._ttp_te)
        g.layout().addLayout(f)
        btn = QPushButton("＋  Add Prescribed Temperature"); style_btn(btn, "btn_add")
        btn.clicked.connect(self._add_temp_bc); g.layout().addWidget(btn)
        return g

    def _add_temp_bc(self):
        ns_id = self._ttp_ns.currentData()
        if ns_id is None:
            QMessageBox.warning(self,"No Group","Select a physical group first."); return
        _cmd.add_prescribed_temperature(self._study.id, ns_id,
            T=self._ttp_T.text(), T_unit=self._ttp_T.unit(),
            amp=self._ttp_amp.text(), t_start=self._ttp_ts.text(), t_end=self._ttp_te.text())
        self._refresh_summary()

    def _build_convection(self):
        g = _section("CONVECTION  (Curves, Robin BC)")
        note = QLabel(
            "q = h·(T − T∞).  h and T∞ may both have amp(t) multipliers.\n"
            "amp(t) = '1' for time-invariant convection (most common case).")
        note.setStyleSheet(f"color:{C['text_dim']};font-size:11px;"); note.setWordWrap(True)
        g.layout().addWidget(note)
        f = QFormLayout(); f.setSpacing(5)
        self._tconv_ns   = _ns_combo(dims=(1,)); f.addRow(_lbl("Physical group:", True), self._tconv_ns)
        self._tconv_h    = _UnitEdit("heat_transfer_coeff","W/(m²·K)","25 or param")
        self._tconv_Tinf = _UnitEdit("temperature","K","293.15 or param")
        self._tconv_h.setText("25"); self._tconv_Tinf.setText("293.15")
        self._tconv_amp  = QLineEdit("1"); self._tconv_amp.setPlaceholderText("amp(t)")
        f.addRow(_lbl("h [W/(m²·K)]:", True), self._tconv_h)
        f.addRow(_lbl("T∞ (ambient):", True), self._tconv_Tinf)
        f.addRow(_lbl("Amplitude expr:", True), self._tconv_amp)
        g.layout().addLayout(f)
        btn = QPushButton("＋  Add Convection BC"); style_btn(btn, "btn_add")
        btn.clicked.connect(self._add_convection); g.layout().addWidget(btn)
        return g

    def _add_convection(self):
        ns_id = self._tconv_ns.currentData()
        if ns_id is None:
            QMessageBox.warning(self,"No Group","Select a physical group first."); return
        _cmd.add_convection_bc(self._study.id, ns_id,
            h=self._tconv_h.text(), h_unit=self._tconv_h.unit(),
            Tinf=self._tconv_Tinf.text(), Tinf_unit=self._tconv_Tinf.unit(),
            amp=self._tconv_amp.text())
        self._refresh_summary()

    def _build_radiation(self):
        g = _section("RADIATION  (Curves — stored for future solver support)")
        note = QLabel(
            "Stefan-Boltzmann radiation: q = ε·σ·(T⁴ − T_surr⁴).\n"
            "Currently stored in the study but not yet assembled in the solver.\n"
            "σ = 5.67×10⁻⁸ W/(m²·K⁴).")
        note.setStyleSheet(f"color:{C['text_dim']};font-size:11px;"); note.setWordWrap(True)
        g.layout().addWidget(note)
        f = QFormLayout(); f.setSpacing(5)
        self._rad_ns    = _ns_combo(dims=(1,)); f.addRow(_lbl("Physical group:", True), self._rad_ns)
        self._rad_eps   = QLineEdit("0.9"); self._rad_eps.setPlaceholderText("emissivity ε ∈ (0,1]")
        self._rad_Tsurr = _UnitEdit("temperature","K","293.15 or param"); self._rad_Tsurr.setText("293.15")
        f.addRow(_lbl("Emissivity ε:", True), self._rad_eps)
        f.addRow(_lbl("T_surr:",       True), self._rad_Tsurr)
        g.layout().addLayout(f)
        btn = QPushButton("＋  Add Radiation BC"); style_btn(btn, "btn_add")
        btn.clicked.connect(self._add_radiation); g.layout().addWidget(btn)
        return g

    def _add_radiation(self):
        ns_id = self._rad_ns.currentData()
        if ns_id is None:
            QMessageBox.warning(self,"No Group","Select a physical group first."); return
        try:
            eps = float(self._rad_eps.text())
            if not (0 < eps <= 1): raise ValueError
        except ValueError:
            QMessageBox.warning(self,"Invalid ε","Emissivity must be a number in (0, 1]."); return
        _cmd.add_radiation_bc(self._study.id, ns_id, emissivity=eps,
            Tsurr=self._rad_Tsurr.text(), Tsurr_unit=self._rad_Tsurr.unit())
        self._refresh_summary()

    # ── Loads tab ─────────────────────────────────────────────────────────
    # NOTE: the "thermoelastic" cross-study coupling used to be configured
    # here. It has moved to the Solve panel (panels_solve.py) so both
    # stationary and transient Heat Transfer studies can use it from one
    # place. This tab's Applied summary still displays it (see _kind_label /
    # _detail_text below) since it's stored the same way, in study.loads.
    def _build_loads_tab(self):
        inner = QWidget(); lay = QVBoxLayout(inner); lay.setContentsMargins(8,8,8,8); lay.setSpacing(8)
        lay.addWidget(self._build_heat_flux()); lay.addWidget(self._build_heat_source())
        lay.addStretch(); return _scroll(inner)

    def _build_heat_flux(self):
        g = _section("HEAT FLUX  (Curves, Neumann BC)")
        note = QLabel("Normal heat flux q(t) = q_base · amp(t).  Positive = into domain.")
        note.setStyleSheet(f"color:{C['text_dim']};font-size:11px;"); note.setWordWrap(True)
        g.layout().addWidget(note)
        f = QFormLayout(); f.setSpacing(5)
        self._thf_ns  = _ns_combo(dims=(1,)); f.addRow(_lbl("Physical group:", True), self._thf_ns)
        self._thf_q   = _UnitEdit("heat_flux","W/m²","0 or param"); self._thf_q.setText("0")
        self._thf_amp = QLineEdit("1"); self._thf_amp.setPlaceholderText("amp(t)")
        self._thf_ts  = _UnitEdit("time","s","0"); self._thf_ts.setText("0")
        self._thf_te  = QLineEdit("inf")
        f.addRow(_lbl("Heat flux q:", True), self._thf_q)
        f.addRow(_lbl("Amplitude expr:", True), self._thf_amp)
        f.addRow(_lbl("t_start:", True), self._thf_ts)
        f.addRow(_lbl("t_end:",   True), self._thf_te)
        g.layout().addLayout(f)
        btn = QPushButton("＋  Add Heat Flux"); style_btn(btn, "btn_add")
        btn.clicked.connect(self._add_heat_flux); g.layout().addWidget(btn)
        return g

    def _add_heat_flux(self):
        ns_id = self._thf_ns.currentData()
        if ns_id is None:
            QMessageBox.warning(self,"No Group","Select a physical group first."); return
        _cmd.add_heat_flux(self._study.id, ns_id,
            q=self._thf_q.text(), q_unit=self._thf_q.unit(),
            amp=self._thf_amp.text(), t_start=self._thf_ts.text(), t_end=self._thf_te.text())
        self._refresh_summary()

    def _build_heat_source(self):
        g = _section("VOLUMETRIC HEAT SOURCE  (Surfaces)")
        note = QLabel(
            "Uniform heat generation rate Q̇ [W/m³] over a surface group.\n"
            "Q̇(t) = Q_base · amp(t).")
        note.setStyleSheet(f"color:{C['text_dim']};font-size:11px;"); note.setWordWrap(True)
        g.layout().addWidget(note)
        f = QFormLayout(); f.setSpacing(5)
        self._ths_ns  = _ns_combo(dims=(2,)); f.addRow(_lbl("Physical group:", True), self._ths_ns)
        self._ths_Q   = _UnitEdit("heat_generation","W/m³","0 or param"); self._ths_Q.setText("0")
        self._ths_amp = QLineEdit("1"); self._ths_amp.setPlaceholderText("amp(t)")
        self._ths_ts  = _UnitEdit("time","s","0"); self._ths_ts.setText("0")
        self._ths_te  = QLineEdit("inf")
        f.addRow(_lbl("Q̇  [W/m³]:", True), self._ths_Q)
        f.addRow(_lbl("Amplitude expr:", True), self._ths_amp)
        f.addRow(_lbl("t_start:", True), self._ths_ts)
        f.addRow(_lbl("t_end:",   True), self._ths_te)
        g.layout().addLayout(f)
        btn = QPushButton("＋  Add Heat Source"); style_btn(btn, "btn_add")
        btn.clicked.connect(self._add_heat_source); g.layout().addWidget(btn)
        return g

    def _add_heat_source(self):
        ns_id = self._ths_ns.currentData()
        if ns_id is None:
            QMessageBox.warning(self,"No Group","Select a physical group first."); return
        _cmd.add_heat_source(self._study.id, ns_id,
            Q=self._ths_Q.text(), Q_unit=self._ths_Q.unit(),
            amp=self._ths_amp.text(), t_start=self._ths_ts.text(), t_end=self._ths_te.text())
        self._refresh_summary()

    # ── Applied tab ───────────────────────────────────────────────────────
    def _build_applied_tab(self):
        outer, self._summary_tbl, self._detail_lbl = _make_applied_widget()
        self._refresh_summary(); return outer

    def _kind_label(self, e):
        return {"init_temp":"Init Temp","temp_bc":"Temp BC","convection":"Convection",
                "radiation":"Radiation","heat_flux":"Heat Flux",
                "heat_source":"Heat Source","time_settings":"Time Settings",
                "thermoelastic":"Thermoelastic Effect (coupling)",
                }.get(e.get("kind","?"), e.get("kind","?"))

    def _detail_text(self, e):
        k = e.get("kind",""); ns = self._ns_name(e.get("ns_id"))
        amp = e.get("amp_expr","1"); ts = e.get("t_start","0"); te = e.get("t_end","inf")
        time_str = f"\namp(t) = {amp}  |  active [{ts}, {te}]"
        if k == "init_temp":
            return f"T₀ = {e.get('T0_expr','0')} {e.get('T0_unit','K')}  (global initial temperature)"
        if k == "temp_bc":
            return f"Group: {ns}\nT_base = {e.get('T_expr','0')} {e.get('T_unit','K')}" + time_str
        if k == "convection":
            return (f"Group: {ns}\n"
                    f"h = {e.get('h_expr','0')} {e.get('h_unit','W/(m²·K)')}\n"
                    f"T∞ = {e.get('Tinf_expr','0')} {e.get('Tinf_unit','K')}" + time_str)
        if k == "radiation":
            return (f"Group: {ns}\n"
                    f"ε = {e.get('emissivity','?')}\n"
                    f"T_surr = {e.get('Tsurr_expr','0')} {e.get('Tsurr_unit','K')}")
        if k == "heat_flux":
            return f"Group: {ns}\nq = {e.get('q_expr','0')} {e.get('q_unit','W/m²')}" + time_str
        if k == "heat_source":
            return f"Group: {ns}\nQ̇ = {e.get('Q_expr','0')} {e.get('Q_unit','W/m³')}" + time_str
        if k == "time_settings":
            return (f"t ∈ [{e.get('t_start','0')}, {e.get('t_end','100')}] {e.get('t_end_unit','s')}\n"
                    f"Δt = {e.get('dt','1')} {e.get('dt_unit','s')},  "
                    f"save every {e.get('save_every','10')} {e.get('save_unit','s')}\n"
                    f"θ = {e.get('theta',0.5)}  (Crank-Nicolson=0.5, Backward Euler=1.0)")
        if k == "thermoelastic":
            parent = study_store.by_id(e.get('parent_study_id'))
            src = parent.label if parent else f"study #{e.get('parent_study_id')} (missing)"
            return (f"Source: {src}\nT0 = {e.get('T0_expr','293.15')} {e.get('T0_unit','K')}\n"
                    f"(configured in the Solve panel)")
        return str(e)

    def _refresh_summary(self):
        tbl = self._summary_tbl; tbl.setRowCount(0)
        all_entries = []
        for i, e in enumerate(getattr(self._study,'ics',[])):
            all_entries.append({**e, "_cat":"ic","_idx":i})
        for i, e in enumerate(self._study.bcs):
            all_entries.append({**e, "_cat":"bc","_idx":i})
        for i, e in enumerate(self._study.loads):
            all_entries.append({**e, "_cat":"load","_idx":i})
        self._populate_applied_table(tbl, self._detail_lbl, all_entries, self._del_entry)

    def _del_entry(self, cat, idx):
        _cmd.delete_bc_or_load(self._study.id, cat, idx)
        self._refresh_summary()

    def refresh_ns(self):
        for attr, dims in [
            ("_ttp_ns",(0,1)), ("_tconv_ns",(1,)), ("_rad_ns",(1,)),
            ("_thf_ns",(1,)),  ("_ths_ns",(2,))
        ]:
            cb = getattr(self, attr, None)
            if cb: _repopulate_ns_combo(cb, dims)


# ══════════════════════════════════════════════════════════════════════════════
#  StudyPanel — dispatcher
# ══════════════════════════════════════════════════════════════════════════════
class StudyPanel(QWidget):
    solve_requested = Signal()

    def __init__(self, study: Study):
        super().__init__()
        self._study = study
        lay = QVBoxLayout(self); lay.setContentsMargins(10,10,10,10); lay.setSpacing(8)

        icon = _STUDY_ICONS.get(study.physics, "⚡")
        t = QLabel(f"{icon}  Study {study.order}")
        t.setStyleSheet(f"color:{C['text_hi']};font-weight:bold;font-size:13px;")
        lay.addWidget(t)
        lay.addWidget(_lbl(f"{study.physics}  ·  {study.time_type}", dim=True))

        if study.physics == "Solid Mechanics" and study.time_type == "Transient":
            self._inner = _TransientSolidPanel(study)
        elif study.physics == "Solid Mechanics":
            self._inner = _StationarySolidPanel(study)
        elif study.physics == "Heat Transfer" and study.time_type == "Transient":
            self._inner = _TransientThermalPanel(study)
        else:
            self._inner = _StationaryThermalPanel(study)

        lay.addWidget(self._inner)
        lay.addStretch()

    def refresh_ns(self):
        if hasattr(self._inner, "refresh_ns"):
            self._inner.refresh_ns()

    @property
    def sections_for_tree(self) -> List[Tuple[str, str]]:
        return getattr(self._inner, "sections_for_tree", [])

    def show_section(self, key: Optional[str]):
        if hasattr(self._inner, "show_section"):
            self._inner.show_section(key)