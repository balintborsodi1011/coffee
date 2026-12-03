"""
panels_elem_settings.py — Element Settings panel.

The element type shown and the filtering of named selections are driven
exclusively by the ACTUAL MESH that exists in the model space.

Call on_mesh_changed(mesh, mesh_cfg) whenever the mesh changes:
  • After a successful Generate Mesh
  • After a file is loaded and the mesh is rebuilt
  • After a model reset (pass mesh=None)

When mesh is None: a "No mesh yet" placeholder is shown and all assignment
controls are disabled.

When a mesh exists: _infer_mesh_type() reads the MeshElement.etype strings
from the real mesh to determine dim/family. eorder and beam theory come from
mesh_cfg (stored at generation time) because gmsh etype strings don't encode
Euler-Bernoulli vs Timoshenko. The NS combo is filtered to the mesh dimension
so only geometrically compatible groups can receive element settings.
"""
from typing import Optional
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel, QPushButton,
    QComboBox, QLineEdit, QStackedWidget, QTableWidget, QTableWidgetItem,
    QHeaderView, QAbstractItemView, QMessageBox,
)
from PySide6.QtCore import Qt

from .app_globals import C, _section, _lbl, _eval_param, _eval_param_silent, style_btn
from .data_model import (
    logger, named_sel_store, elem_settings_store,
    ElemSettingsEntry, UNIT_CATEGORIES, UNIT_LOOKUP,
)


# ── Unit-aware line-edit ──────────────────────────────────────────────────────

class _UnitEdit(QWidget):
    def __init__(self, unit_cat: str, default_unit: str, placeholder: str = "value or param"):
        super().__init__()
        lay = QHBoxLayout(self); lay.setContentsMargins(0,0,0,0); lay.setSpacing(3)
        self._cat  = unit_cat
        self._edit = QLineEdit()
        self._edit.setPlaceholderText(placeholder)
        self._edit.textChanged.connect(self._validate)
        units = list(UNIT_CATEGORIES.get(unit_cat, {"": 1.0}).keys())
        self._unit = QComboBox(); self._unit.addItems(units)
        if default_unit in units: self._unit.setCurrentText(default_unit)
        lay.addWidget(self._edit, stretch=3); lay.addWidget(self._unit, stretch=1)

    def _validate(self, txt: str):
        txt = txt.strip()
        if not txt: self._edit.setStyleSheet(""); return
        ok = _eval_param_silent(txt) is not None
        self._edit.setStyleSheet("" if ok else f"border:1px solid {C['red']};")

    def si_value(self) -> Optional[float]:
        txt = self._edit.text().strip()
        if not txt: return None
        raw = _eval_param(txt)
        if raw is None: return None
        _, mult = UNIT_LOOKUP.get(self._unit.currentText(), ("", 1.0))
        return raw * mult

    def text(self) -> str:  return self._edit.text()
    def unit(self) -> str:  return self._unit.currentText()
    def setText(self, t: str): self._edit.setText(t)
    def setUnit(self, u: str):
        idx = self._unit.findText(u)
        if idx >= 0: self._unit.setCurrentIndex(idx)


# ── Mesh-type inference from actual Mesh object ───────────────────────────────

def _infer_mesh_type(mesh, mesh_cfg: Optional[dict]) -> Optional[dict]:
    """Read the true element type from the mesh's MeshElement.etype strings.

    Returns a dict with keys:
      dim     — 1 or 2
      family  — 'Truss' | 'Beam' | 'Triangle' | 'Quadrilateral'
      eorder  — 1 or 2   (from mesh_cfg; not reliably extractable from etype alone)
      theory  — 'Euler-Bernoulli' | 'Timoshenko' | None  (from mesh_cfg)
      label   — human-readable description string

    Returns None if mesh is None or has no elements.
    """
    if mesh is None or not getattr(mesh, 'elements', None):
        return None

    # Sample the first element's etype string
    sample = mesh.elements[0]
    etype_s = str(getattr(sample, 'etype', '')).lower()
    nn      = len(getattr(sample, 'node_ids', []))

    cfg = mesh_cfg or {}

    # Determine dimension and family from the etype string + node count
    # gmsh etype strings: "Line 2", "Line 3", "Triangle 3", "Triangle 6",
    #                     "Quadrilateral 4", "Quadrilateral 8"
    if 'tri' in etype_s:
        dim = 2; family = 'Triangle'
    elif 'quad' in etype_s:
        dim = 2; family = 'Quadrilateral'
    elif 'line' in etype_s or nn in (2, 3):
        dim = 1
        # Truss vs Beam: read from mesh_cfg (stored at generation time)
        family = cfg.get('etype', 'Truss')  # 'Truss' or 'Beam'
        if family not in ('Truss', 'Beam'):
            family = 'Truss'  # safe fallback
    else:
        return None  # unknown element type

    eorder = cfg.get('eorder', 1 if nn in (2, 3, 4) else 2)
    theory = cfg.get('theory', None)  # 'Euler-Bernoulli' | 'Timoshenko' | None

    # Build a readable label
    if dim == 1:
        if family == 'Truss':
            label = f"Truss — linear  [{etype_s}]"
        else:
            order_s  = "quadratic" if eorder == 2 else "linear"
            theory_s = theory or "Euler-Bernoulli"
            label = f"Beam — {order_s}  ({theory_s})  [{etype_s}]"
    else:
        order_s = "quadratic (order 2)" if eorder == 2 else "linear (order 1)"
        label = f"{family} — {order_s}  [{etype_s}]"

    return dict(dim=dim, family=family, eorder=eorder, theory=theory, label=label)


# ══════════════════════════════════════════════════════════════════════════════

class ElementSettingsPanel(QWidget):
    """Assigns element-level physical properties to Named Selections.

    Driven exclusively by on_mesh_changed(mesh, mesh_cfg).
    Never reads from the Meshing panel's dropdowns.
    """

    def __init__(self):
        super().__init__()
        self._mesh_type: Optional[dict] = None  # set by on_mesh_changed
        lay = QVBoxLayout(self); lay.setContentsMargins(10,10,10,10); lay.setSpacing(10)

        hdr = QLabel("🔧  Element Settings")
        hdr.setStyleSheet(f"color:{C['text_hi']};font-weight:bold;font-size:13px;")
        lay.addWidget(hdr)

        # ── Mesh-type status banner ───────────────────────────────────────
        self._banner = QLabel("")
        self._banner.setWordWrap(True)
        self._banner.setStyleSheet(
            f"font-size:10px;padding:5px 8px;border-radius:4px;")
        lay.addWidget(self._banner)

        # ── Named-selection picker ────────────────────────────────────────
        pg = _section("NAMED SELECTION")
        pf = QFormLayout(); pf.setSpacing(6)
        self._ns_cb = QComboBox()
        self._ns_cb.currentIndexChanged.connect(self._on_ns_changed)
        pf.addRow(_lbl("Group:", True), self._ns_cb)
        pg.layout().addLayout(pf)
        lay.addWidget(pg)

        # ── Stacked content: 0=no-mesh, 1=1D, 2=2D ───────────────────────
        self._stack = QStackedWidget()
        self._stack.addWidget(self._build_no_mesh_page())   # 0
        self._stack.addWidget(self._build_1d_page())        # 1
        self._stack.addWidget(self._build_2d_page())        # 2
        lay.addWidget(self._stack)

        # ── Assign button ─────────────────────────────────────────────────
        self._btn_add = QPushButton("＋  Assign / Update Settings")
        style_btn(self._btn_add, "btn_add")
        lay.addWidget(self._btn_add)
        self._btn_add.clicked.connect(self._on_add)

        # ── Summary table ─────────────────────────────────────────────────
        sg = _section("ASSIGNED SETTINGS")
        self._tbl = QTableWidget(0, 4)
        self._tbl.setHorizontalHeaderLabels(["Group", "Dim", "Settings", ""])
        self._tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self._tbl.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self._tbl.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self._tbl.horizontalHeader().setSectionResizeMode(3, QHeaderView.Fixed)
        self._tbl.setColumnWidth(3, 36)
        self._tbl.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._tbl.setAlternatingRowColors(True)
        self._tbl.setMinimumHeight(130)
        sg.layout().addWidget(self._tbl)
        lay.addWidget(sg)
        lay.addStretch()

        # Initial state: no mesh
        self._apply_no_mesh_state()

    # ── Public API: called from main_window ───────────────────────────────

    def on_mesh_changed(self, mesh, mesh_cfg: Optional[dict]):
        """Called whenever the actual mesh changes (generated, loaded, or cleared).
        mesh=None means no mesh is present."""
        self._mesh_type = _infer_mesh_type(mesh, mesh_cfg)
        if self._mesh_type is None:
            self._apply_no_mesh_state()
        else:
            self._apply_mesh_state(self._mesh_type)
        self._refresh_table()

    def refresh_ns(self):
        """Called when the named-selection store changes."""
        self._rebuild_ns_combo()
        self._refresh_table()

    # ── State helpers ─────────────────────────────────────────────────────

    def _apply_no_mesh_state(self):
        """No mesh: show placeholder, disable all assignment controls."""
        self._banner.setText(
            "⬡  No mesh in the model yet.\n"
            "Generate a mesh in the Meshing panel first — element settings\n"
            "are only available once a mesh exists.")
        self._banner.setStyleSheet(
            f"color:{C['text_dim']};font-size:11px;padding:5px 8px;"
            f"border-radius:4px;background:{C['bg3']};")
        self._stack.setCurrentIndex(0)
        self._btn_add.setEnabled(False)
        self._ns_cb.blockSignals(True); self._ns_cb.clear()
        self._ns_cb.addItem("(no mesh — generate a mesh first)", userData=None)
        self._ns_cb.blockSignals(False)

    def _apply_mesh_state(self, mt: dict):
        """Mesh present: update banner, rebuild NS combo, set correct stack page."""
        self._banner.setText(f"⬡  Mesh:  {mt['label']}")
        self._banner.setStyleSheet(
            f"color:{C['accent3']};font-size:10px;padding:5px 8px;"
            f"border-radius:4px;background:{C['bg3']};")
        self._rebuild_ns_combo()
        # Select the right stack page based on the NS currently selected
        self._on_ns_changed(self._ns_cb.currentIndex())

    def _rebuild_ns_combo(self):
        """Rebuild NS combo filtered to the current mesh dimension (if known)."""
        if self._mesh_type is None:
            return  # handled by _apply_no_mesh_state

        prev_id = self._ns_cb.currentData()
        self._ns_cb.blockSignals(True); self._ns_cb.clear()
        self._ns_cb.addItem("(select named selection)", userData=None)

        mesh_dim = self._mesh_type.get('dim', 0)
        already  = {e.ns_id for e in elem_settings_store.all()}

        for ns in named_sel_store.all():
            if ns.dim not in (1, 2): continue
            if ns.dim != mesh_dim:   continue   # only show matching dimension
            icon  = "〰" if ns.dim == 1 else "▭"
            mark  = " ✓" if ns.id in already else ""
            label = f"{icon}  [{ns.type_label()}]  {ns.name}{mark}"
            self._ns_cb.addItem(label, userData=ns.id)

        for i in range(self._ns_cb.count()):
            if self._ns_cb.itemData(i) == prev_id:
                self._ns_cb.setCurrentIndex(i); break

        self._ns_cb.blockSignals(False)
        self._btn_add.setEnabled(self._ns_cb.count() > 1)

    # ── Page builders ─────────────────────────────────────────────────────

    def _build_no_mesh_page(self) -> QWidget:
        w = QWidget(); l = QVBoxLayout(w); l.setContentsMargins(0,4,0,4)
        lbl = QLabel(
            "Element settings become available after a mesh is generated.\n\n"
            "  • 1D mesh (Truss / Beam)  →  cross-section properties\n"
            "  • 2D mesh (Tri / Quad)    →  planar state, thickness, integration")
        lbl.setStyleSheet(f"color:{C['text_dim']};font-size:11px;")
        lbl.setWordWrap(True); l.addWidget(lbl)
        return w

    def _build_1d_page(self) -> QWidget:
        w = QWidget(); outer = QVBoxLayout(w); outer.setContentsMargins(0,0,0,0)
        g = _section("1D PROPERTIES  (Truss / Beam)")

        # Locked elem-type display (read-only — comes from actual mesh)
        self._1d_type_lbl = QLabel("—")
        self._1d_type_lbl.setStyleSheet(
            f"color:{C['accent3']};font-size:10px;"
            f"padding:3px 6px;background:{C['bg3']};border-radius:3px;")
        type_row = QFormLayout(); type_row.setSpacing(4)
        type_row.addRow(_lbl("Element type (from mesh):", True), self._1d_type_lbl)
        g.layout().addLayout(type_row)

        note = QLabel(
            "Truss: axial stiffness — A required.\n"
            "Beam: full bending/axial — A and I_z required.")
        note.setStyleSheet(f"color:{C['text_dim']};font-size:11px;")
        note.setWordWrap(True); g.layout().addWidget(note)

        f = QFormLayout(); f.setSpacing(6)
        self._1d_A   = _UnitEdit("area", "m²", "e.g. 0.01 or A_cross")
        self._1d_Iz     = _UnitEdit("second_moment", "m⁴", "e.g. 8.33e-6 or I_z")
        self._1d_Iz_lbl = _lbl("I_z  [m⁴]:", True)
        # Integration order — beam only (Truss has no shear; order is irrelevant)
        self._1d_integ     = QComboBox()
        self._1d_integ.addItems([
            "Full Gauss  (default)",
            "Reduced (1-pt)  — Timoshenko shear-locking relief",
        ])
        self._1d_integ.setToolTip(
            "Full Gauss: default integration order per element type.\n"
            "Reduced (1-pt): single Gauss point — relieves shear locking for\n"
            "Timoshenko beams; may under-integrate bending for E-B elements.")
        self._1d_integ_lbl = _lbl("Integration:", True)
        f.addRow(_lbl("A  [m²]:", True), self._1d_A)
        f.addRow(self._1d_Iz_lbl, self._1d_Iz)
        f.addRow(self._1d_integ_lbl, self._1d_integ)
        g.layout().addLayout(f)
        outer.addWidget(g)

        # Beam-only rows are shown/hidden by _on_ns_changed based on mesh family
        self._1d_Iz.setVisible(False)
        self._1d_Iz_lbl.setVisible(False)
        self._1d_integ.setVisible(False)
        self._1d_integ_lbl.setVisible(False)
        return w

    def _build_2d_page(self) -> QWidget:
        w = QWidget(); outer = QVBoxLayout(w); outer.setContentsMargins(0,0,0,0)
        g = _section("2D PROPERTIES  (Continuum)")

        self._2d_type_lbl = QLabel("—")
        self._2d_type_lbl.setStyleSheet(
            f"color:{C['accent3']};font-size:10px;"
            f"padding:3px 6px;background:{C['bg3']};border-radius:3px;")
        type_row = QFormLayout(); type_row.setSpacing(4)
        type_row.addRow(_lbl("Element type (from mesh):", True), self._2d_type_lbl)
        g.layout().addLayout(type_row)

        f = QFormLayout(); f.setSpacing(6)
        self._2d_planar = QComboBox()
        self._2d_planar.addItems(["Plane Stress", "Plane Strain"])
        self._2d_thick  = _UnitEdit("length", "m", "e.g. 0.01 or t_plate")
        self._2d_integ  = QComboBox()
        self._2d_integ.addItems(["Enhanced", "Reduced"])
        f.addRow(_lbl("Planar state:", True), self._2d_planar)
        f.addRow(_lbl("Thickness  [m]:", True), self._2d_thick)
        f.addRow(_lbl("Integration:", True), self._2d_integ)
        g.layout().addLayout(f)
        outer.addWidget(g)
        return w

    # ── NS combo change ───────────────────────────────────────────────────

    def _on_ns_changed(self, _idx: int):
        ns_id = self._ns_cb.currentData()
        ns    = named_sel_store.get(ns_id) if ns_id is not None else None
        mt    = self._mesh_type

        if ns is None or mt is None:
            self._stack.setCurrentIndex(0 if mt is None else 0)
            self._btn_add.setEnabled(False)
            return

        self._btn_add.setEnabled(True)

        if mt['dim'] == 1:
            self._stack.setCurrentIndex(1)
            # Update the type display label from the real mesh
            self._1d_type_lbl.setText(mt['label'])
            is_beam = (mt['family'] == 'Beam')
            self._1d_Iz.setVisible(is_beam)
            self._1d_Iz_lbl.setVisible(is_beam)
            self._1d_integ.setVisible(is_beam)
            self._1d_integ_lbl.setVisible(is_beam)
            # Load previously saved values for this NS if any
            entry = elem_settings_store.get_by_ns(ns_id)
            if entry:
                f = entry.fields
                self._1d_A.setText(f.get("A_expr", ""))
                self._1d_A.setUnit(f.get("A_unit", "m²"))
                if is_beam:
                    self._1d_Iz.setText(f.get("Iz_expr", ""))
                    self._1d_Iz.setUnit(f.get("Iz_unit", "m⁴"))
                    saved_integ = f.get("integration", "Full Gauss  (default)")
                    idx_i = self._1d_integ.findText(saved_integ)
                    if idx_i >= 0: self._1d_integ.setCurrentIndex(idx_i)
        else:
            self._stack.setCurrentIndex(2)
            self._2d_type_lbl.setText(mt['label'])
            entry = elem_settings_store.get_by_ns(ns_id)
            if entry:
                f = entry.fields
                idx = self._2d_planar.findText(f.get("planar_state", "Plane Stress"))
                if idx >= 0: self._2d_planar.setCurrentIndex(idx)
                self._2d_thick.setText(f.get("thickness_expr", ""))
                self._2d_thick.setUnit(f.get("thickness_unit", "m"))
                idx2 = self._2d_integ.findText(f.get("integration", "Enhanced"))
                if idx2 >= 0: self._2d_integ.setCurrentIndex(idx2)

    # ── Validate and save ─────────────────────────────────────────────────

    def _on_add(self):
        ns_id = self._ns_cb.currentData()
        ns    = named_sel_store.get(ns_id) if ns_id is not None else None
        mt    = self._mesh_type

        if ns is None:
            QMessageBox.warning(self, "No Selection", "Select a Named Selection first.")
            return
        if mt is None:
            QMessageBox.warning(self, "No Mesh",
                "Generate a mesh before assigning element settings.")
            return

        if mt['dim'] == 1:
            A_si = self._1d_A.si_value()
            errors = []
            if A_si is None:
                errors.append("A: enter a valid number or parameter expression.")
            elif A_si <= 0:
                errors.append(f"A must be positive (got {A_si:.4g}).")

            Iz_si = None
            is_beam = (mt['family'] == 'Beam')
            if is_beam:
                Iz_si = self._1d_Iz.si_value()
                if Iz_si is None:
                    errors.append("I_z: enter a valid number or parameter expression.")
                elif Iz_si <= 0:
                    errors.append(f"I_z must be positive (got {Iz_si:.4g}).")

            if errors:
                QMessageBox.warning(self, "Invalid Input", "\n".join(errors))
                return

            fields = dict(
                elem_type = mt['family'],           # 'Truss' or 'Beam' — from mesh
                eorder    = mt.get('eorder', 1),    # also from mesh
                theory    = mt.get('theory'),        # from mesh_cfg
                A_expr    = self._1d_A.text(),
                A_unit    = self._1d_A.unit(),
            )
            if is_beam:
                fields.update(
                    Iz_expr     = self._1d_Iz.text(),
                    Iz_unit     = self._1d_Iz.unit(),
                    integration = self._1d_integ.currentText(),
                )

        else:   # 2D
            t_si = self._2d_thick.si_value()
            if t_si is None:
                QMessageBox.warning(self, "Invalid Input",
                    "Thickness: enter a valid number or parameter expression.")
                return
            if t_si <= 0:
                QMessageBox.warning(self, "Invalid Input",
                    f"Thickness must be positive (got {t_si:.4g}).")
                return
            fields = dict(
                elem_type      = mt['family'],       # 'Triangle' or 'Quadrilateral'
                eorder         = mt.get('eorder', 1),
                planar_state   = self._2d_planar.currentText(),
                thickness_expr = self._2d_thick.text(),
                thickness_unit = self._2d_thick.unit(),
                integration    = self._2d_integ.currentText(),
            )

        entry = ElemSettingsEntry(ns_id, ns.dim, fields)
        elem_settings_store.add_or_replace(entry)
        logger.info(
            f"Element settings → '{ns.name}' "
            f"({'1D ' + fields['elem_type'] if ns.dim==1 else '2D ' + fields.get('elem_type','')})"
        )
        self.refresh_ns()

    # ── Summary table ─────────────────────────────────────────────────────

    def _refresh_table(self):
        self._tbl.setRowCount(0)
        for entry in elem_settings_store.all():
            ns      = named_sel_store.get(entry.ns_id)
            ns_name = ns.name if ns else f"NS#{entry.ns_id}"
            r = self._tbl.rowCount(); self._tbl.insertRow(r)
            self._tbl.setItem(r, 0, QTableWidgetItem(ns_name))
            self._tbl.setItem(r, 1, QTableWidgetItem("1D" if entry.dim==1 else "2D"))
            self._tbl.setItem(r, 2, QTableWidgetItem(self._detail(entry)))
            btn = QPushButton("✕"); style_btn(btn, "btn_del", compact=True); btn.setFixedWidth(28)
            nid = entry.ns_id
            btn.clicked.connect(lambda _, n=nid: self._del_entry(n))
            self._tbl.setCellWidget(r, 3, btn)

    @staticmethod
    def _detail(entry) -> str:
        f = entry.fields
        if entry.dim == 1:
            etype = f.get("elem_type", "Truss")
            base  = f"[{etype}]  A={f.get('A_expr','?')} {f.get('A_unit','m²')}"
            if etype == "Beam":
                base += (f",  I_z={f.get('Iz_expr','?')} {f.get('Iz_unit','m⁴')}"
                         f",  {f.get('theory','?')}"
                         f",  integ={f.get('integration','Full Gauss  (default)')}")
            return base
        return (f"{f.get('planar_state','?')},  "
                f"v={f.get('thickness_expr','?')} {f.get('thickness_unit','m')},  "
                f"integ={f.get('integration','Enhanced')}")

    def _del_entry(self, ns_id: int):
        elem_settings_store.remove_by_ns(ns_id)
        self._refresh_table()
        self._rebuild_ns_combo()