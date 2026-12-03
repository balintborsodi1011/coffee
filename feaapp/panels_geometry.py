"""
panels_geometry.py — Geometry creation, boolean, transform panels + ParametersPanel.

Export Geometry (.brep) button is embedded at the bottom of the Geometry section
(accessible from any geo panel via a shared toolbar).
"""
import math, re
from typing import Optional, List, Dict, Tuple
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel, QPushButton,
    QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox, QGroupBox,
    QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView,
    QScrollArea, QSizePolicy, QFileDialog, QMessageBox, QSplitter,
)
from PySide6.QtCore import Qt, Signal
from .app_globals import C, _section, _lbl, _dspin, _ispin, _scroll_wrap, _eval_param, _eval_param_silent, ParamInput, style_btn
from .data_model import logger, param_store, ledger, named_sel_store, HistoryEntry, Parameter
import importlib as _il, sys as _sys
def _k():
    """Return the live kernel singleton — always reads from the module, never stale."""
    m = _sys.modules.get("feaapp.kernel") or _il.import_module("feaapp.kernel")
    return m.kernel
from .data_model import UNIT_CATEGORIES, UNIT_LOOKUP, LENGTH_UNITS, ANGLE_UNITS, check_dimensional_consistency
from .canvas import EntityTable, InspectorApplyField
from . import commands as _cmd
from .commands import _infer_expr_category  # canonical implementation lives in commands.py

class _BaseGeoPanel(QWidget):
    KINDS=(); TABLE_LABEL="ENTITIES IN MODEL"; TABLE_DIM=2
    def __init__(self,title,btn_label="Add to Model",btn_style="btn_run"):
        super().__init__()
        lay=QVBoxLayout(self); lay.setContentsMargins(10,10,10,10); lay.setSpacing(8)
        hdr=QLabel(title); hdr.setStyleSheet(f"color:{C['text_hi']};font-weight:bold;font-size:13px;"); lay.addWidget(hdr)

        # Top region: form + button (fixed size)
        top_w=QWidget()
        top_lay=QVBoxLayout(top_w); top_lay.setContentsMargins(0,0,0,0); top_lay.setSpacing(6)
        self._form_w=QWidget(); self._form=QFormLayout(self._form_w); self._form.setSpacing(6)
        top_lay.addWidget(self._form_w)
        self.btn=QPushButton(btn_label); self.btn.setObjectName(btn_style)
        self.btn.clicked.connect(self._on_apply); top_lay.addWidget(self.btn)
        top_w.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

        if self.KINDS:
            # Splitter between form area and table area
            splitter=QSplitter(Qt.Vertical)
            splitter.addWidget(top_w)
            tbl_container=QWidget()
            tc_lay=QVBoxLayout(tbl_container); tc_lay.setContentsMargins(0,0,0,0); tc_lay.setSpacing(4)
            self.entity_table=EntityTable(self.KINDS, self.TABLE_LABEL)
            self.entity_table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            tc_lay.addWidget(self.entity_table)
            splitter.addWidget(tbl_container)
            splitter.setStretchFactor(0,0)
            splitter.setStretchFactor(1,1)
            lay.addWidget(splitter, stretch=1)
        else:
            self.entity_table=None
            lay.addWidget(top_w)
            lay.addStretch()

    def _row(self,label,widget): self._form.addRow(_lbl(label,dim=True),widget)

    def _inspector_apply_fields(self):
        """Return all InspectorApplyField children."""
        return [w for w in self.findChildren(InspectorApplyField)]

    def link_canvas(self, canvas):
        """No-op — kept for compatibility; inspector wiring done via link_inspector."""
        pass

    def link_inspector(self, inspector):
        """Wire all InspectorApplyField widgets to the inspector."""
        for f in self._inspector_apply_fields():
            f._inspector = inspector
    def _on_apply(self): raise NotImplementedError
    def refresh(self):
        if self.entity_table: self.entity_table.refresh()
    def select_by_dimtags(self,dimtags):
        if not self.entity_table: return
        # TABLE_DIM=None means match any dim (used by transform panels)
        if self.TABLE_DIM is not None:
            tags={tag for dim,tag in dimtags if dim==self.TABLE_DIM}
        else:
            tags={tag for dim,tag in dimtags}
        uids=[]
        for e in ledger.all():
            if e.kind in self.KINDS:
                if self.TABLE_DIM is not None:
                    out_tags={tag for dim,tag in e.outputs if dim==self.TABLE_DIM}
                else:
                    out_tags={tag for dim,tag in e.outputs}
                if out_tags&tags: uids.append(e.uid)
        self.entity_table.select_uids(uids)

# ──────────────────────────────────────────────────────────────────────────────
#  GEO PANELS
# ──────────────────────────────────────────────────────────────────────────────
class PointPanel(_BaseGeoPanel):
    KINDS=("point",); TABLE_LABEL="POINTS IN MODEL"; TABLE_DIM=0
    def __init__(self):
        super().__init__("●  Add Point")
        self.x=ParamInput("0.0 or param [m]", unit_cat="length")
        self.y=ParamInput("0.0 or param [m]", unit_cat="length")
        self._row("X [m]:",self.x); self._row("Y [m]:",self.y)
        self._form_w.layout().addRow(_lbl("Length parameters only in coordinate fields",dim=True))
    def _on_apply(self):
        _cmd.add_point(self.x.text, self.y.text)

class LinePanel(_BaseGeoPanel):
    KINDS=("line",); TABLE_LABEL="LINES IN MODEL"; TABLE_DIM=1
    def __init__(self):
        super().__init__("╱  Add Line")
        self.p1_f=InspectorApplyField("e.g. 1", dim_filter=0, multi=False)
        self.p2_f=InspectorApplyField("e.g. 2", dim_filter=0, multi=False)
        self._row("Start point ID:",self.p1_f); self._row("End point ID:",self.p2_f)
        self._form_w.layout().addRow(_lbl("Select a Point in Inspector, then click ◀ Apply for each field",dim=True))
    def _on_apply(self):
        _cmd.add_line(self.p1_f.text.strip(), self.p2_f.text.strip())

class CirclePanel(_BaseGeoPanel):
    KINDS=("circle",); TABLE_LABEL="CIRCLES IN MODEL"; TABLE_DIM=1
    def __init__(self):
        super().__init__("◯  Add Circle")
        self.cx=ParamInput("0.0 or param [m]","length"); self.cy=ParamInput("0.0 or param [m]","length")
        self.r=ParamInput("1.0 or param [m]","length")
        self._row("Center X [m]:",self.cx); self._row("Center Y [m]:",self.cy); self._row("Radius [m]:",self.r)
        self._form_w.layout().addRow(_lbl("Length parameters only",dim=True))
    def _on_apply(self):
        _cmd.add_circle(self.cx.text, self.cy.text, self.r.text)

class EllipsePanel(_BaseGeoPanel):
    KINDS=("ellipse","circle"); TABLE_LABEL="ELLIPSES / ARCS IN MODEL"; TABLE_DIM=1
    def __init__(self):
        super().__init__("⬭  Add Ellipse / Arc")
        self.cx=ParamInput("0.0 or param [m]","length"); self.cy=ParamInput("0.0 or param [m]","length")
        self.a=ParamInput("2.0 or param [m]","length"); self.b=ParamInput("1.0 or param [m]","length")
        self.rot=ParamInput("0.0 [deg]",None)  # rotation of ellipse axes, degrees
        self.a1=ParamInput("0.0 [deg]",None)   # start angle, degrees
        self.a2=ParamInput("360.0 [deg]",None) # end angle, degrees (360=full)
        self._row("Center X [m]:",self.cx); self._row("Center Y [m]:",self.cy)
        self._row("Semi-axis a [m]:",self.a); self._row("Semi-axis b [m]:",self.b)
        self._row("Axis rotation [deg]:",self.rot)
        self._form_w.layout().addRow(_lbl("── Arc angles (360° = full ellipse) ──",dim=True))
        self._row("Start angle [deg]:",self.a1); self._row("End angle [deg]:",self.a2)
        self._form_w.layout().addRow(_lbl("a=b → circle/circular arc; a≠b → ellipse",dim=True))
        self._form_w.layout().addRow(_lbl("Length parameters only in dimension fields",dim=True))
    def _on_apply(self):
        rot_txt = self.rot.text.strip() or "0.0"
        a1_txt = self.a1.text.strip() or "0.0"
        a2_txt = self.a2.text.strip() or "360.0"
        _cmd.add_ellipse(self.cx.text, self.cy.text, self.a.text, self.b.text,
                          rot_txt, a1_txt, a2_txt)

class SurfacePanel(_BaseGeoPanel):
    KINDS=("surface",); TABLE_LABEL="PLANE SURFACES IN MODEL"; TABLE_DIM=2
    def __init__(self):
        super().__init__("▭  Surface from Curve Loop")
        self.tags_f=InspectorApplyField("e.g. 1, 2, 3, 4", dim_filter=1, multi=True)
        self._row("Curve IDs (closed loop):",self.tags_f)
        clr=QPushButton("✕ Clear"); clr.setFixedWidth(70)
        clr.setStyleSheet(f"padding:2px;font-size:10px;"); clr.clicked.connect(lambda: self.tags_f.setText(""))
        self._form_w.layout().addRow(_lbl("Curves must form a single closed boundary.",dim=True))
        self._form_w.layout().addRow(_lbl("Select curves in Inspector, then ◀ Apply (multi-select OK)",dim=True))
        self._form_w.layout().addRow(_lbl("",dim=True), clr)
    def _on_apply(self):
        _cmd.add_surface(self.tags_f.text)

class DiskPanel(_BaseGeoPanel):
    KINDS=("disk",); TABLE_LABEL="DISKS IN MODEL"; TABLE_DIM=2
    def __init__(self):
        super().__init__("⬤  Add Disk")
        self.cx=ParamInput("0.0 or param [m]","length"); self.cy=ParamInput("0.0 or param [m]","length")
        self.rx=ParamInput("1.0 or param [m]","length"); self.ry=ParamInput("1.0 or param [m]","length")
        self._row("Center X [m]:",self.cx); self._row("Center Y [m]:",self.cy)
        self._row("Radius X [m]:",self.rx); self._row("Radius Y [m]:",self.ry)
        self._form_w.layout().addRow(_lbl("rx=ry → circular disk | Length params only",dim=True))
    def _on_apply(self):
        _cmd.add_disk(self.cx.text, self.cy.text, self.rx.text, self.ry.text)

class RectanglePanel(_BaseGeoPanel):
    KINDS=("rect",); TABLE_LABEL="RECTANGLES IN MODEL"; TABLE_DIM=2
    def __init__(self):
        super().__init__("▬  Add Rectangle")
        self.x=ParamInput("0.0 or param [m]","length"); self.y=ParamInput("0.0 or param [m]","length")
        self.w=ParamInput("4.0 or param [m]","length"); self.h=ParamInput("3.0 or param [m]","length")
        self.r=ParamInput("0.0 or param [m]","length")
        # No pre-filled values — fields start empty with grey placeholder text only
        self._row("Origin X [m]:",self.x); self._row("Origin Y [m]:",self.y)
        self._row("Width [m]:",self.w); self._row("Height [m]:",self.h)
        self._row("Corner radius [m]:",self.r)
        self._form_w.layout().addRow(_lbl("Length parameters only",dim=True))
    def _on_apply(self):
        _cmd.add_rectangle(self.x.text, self.y.text, self.w.text, self.h.text, self.r.text)

class _BoolPanel(_BaseGeoPanel):
    OP="union"; ICON="⊕"
    KINDS=("union","intersect","difference","fragment"); TABLE_LABEL="BOOLEAN OPS IN MODEL"; TABLE_DIM=2
    def __init__(self):
        super().__init__(f"{self.ICON}  Boolean {self.OP.capitalize()}",
                         btn_label=f"Execute {self.OP.capitalize()}",btn_style="btn_bool")
        self.obj_f=InspectorApplyField("e.g. 1", dim_filter=2, multi=False)   # single-pick, mutual excl.
        self.tool_f=InspectorApplyField("e.g. 2", dim_filter=2, multi=False)
        self.rm_obj=QComboBox(); self.rm_obj.addItems(["Yes","No"])
        self.rm_tool=QComboBox(); self.rm_tool.addItems(["Yes","No"])
        self._row("Object surface ID:",self.obj_f); self._row("Tool surface ID:",self.tool_f)
        self._row("Remove objects?",self.rm_obj); self._row("Remove tools?",self.rm_tool)
        descs={"union":"A ∪ B — merge.","intersect":"A ∩ B — keep overlap.",
               "difference":"A − B — cut B from A.","fragment":"Fragment all."}
        self._form_w.layout().addRow(_lbl(descs.get(self.OP,""),dim=True))
        self._form_w.layout().addRow(_lbl("Select surface in Inspector, then ◀ Apply to each field",dim=True))
    def _on_apply(self):
        _cmd.boolean(self.OP, self.obj_f.text, self.tool_f.text,
            rm_obj=self.rm_obj.currentText()=="Yes", rm_tool=self.rm_tool.currentText()=="Yes")

class UnionPanel(_BoolPanel):      OP="union";      ICON="⊕"
class IntersectPanel(_BoolPanel):  OP="intersect";  ICON="⊗"
class DifferencePanel(_BoolPanel): OP="difference"; ICON="⊖"
class FragmentPanel(_BoolPanel):   OP="fragment";   ICON="⊘"

class _XformPanel(_BaseGeoPanel):
    KINDS=("translate","rotate","dilate"); TABLE_LABEL="TRANSFORMS IN MODEL"; TABLE_DIM=None
    def __init__(self,title):
        super().__init__(title,btn_label="Apply",btn_style="btn_xform")
        self.dim=QComboBox(); self.dim.addItems(["0 — Point","1 — Curve","2 — Surface"]); self.dim.setCurrentIndex(2)
        self.tags_f=InspectorApplyField("e.g. 1, 2", dim_filter=2, multi=True)   # multi: pick several entities
        self.copy=QComboBox(); self.copy.addItems(["No (move)","Yes (copy)"])
        self._row("Entity dimension:",self.dim); self._row("Entity IDs:",self.tags_f); self._row("Keep original?",self.copy)
        self._form_w.layout().addRow(_lbl("Select entities in Inspector, then ◀ Apply to Tags field",dim=True))
        self.dim.currentIndexChanged.connect(self._update_pick_dim)

    def _update_pick_dim(self):
        self.tags_f._dim = self.dim.currentIndex()

    def _dim_idx(self): return self.dim.currentIndex()
    def _copy(self): return self.copy.currentIndex()==1

class TranslatePanel(_XformPanel):
    KINDS=("translate","rotate","dilate"); TABLE_LABEL="TRANSFORMS IN MODEL"; TABLE_DIM=None
    def __init__(self):
        super().__init__("↔  Translate")
        self.dx=ParamInput("ΔX e.g. 1.0 or param [m]","length")
        self.dy=ParamInput("ΔY e.g. 0.0 or param [m]","length")
        self._row("ΔX [m]:",self.dx); self._row("ΔY [m]:",self.dy)
    def _on_apply(self):
        _cmd.translate(self._dim_idx(), self.tags_f.text, self.dx.text, self.dy.text, self._copy())

class RotatePanel(_XformPanel):
    KINDS=("translate","rotate","dilate"); TABLE_LABEL="TRANSFORMS IN MODEL"; TABLE_DIM=None
    def __init__(self):
        super().__init__("↻  Rotate")
        self.cx=ParamInput("center X e.g. 0.0 or param [m]","length")
        self.cy=ParamInput("center Y e.g. 0.0 or param [m]","length")
        self.ang=ParamInput("angle e.g. 90 [deg]",None)  # degrees
        self._row("Center X [m]:",self.cx); self._row("Center Y [m]:",self.cy)
        self._row("Angle [deg]:",self.ang)
    def _on_apply(self):
        _cmd.rotate(self._dim_idx(), self.tags_f.text, self.cx.text, self.cy.text,
                    self.ang.text, self._copy())

class DilatePanel(_XformPanel):
    KINDS=("translate","rotate","dilate"); TABLE_LABEL="TRANSFORMS IN MODEL"; TABLE_DIM=None
    def __init__(self):
        super().__init__("⇲  Dilate / Scale")
        self.cx=ParamInput("center X e.g. 0.0 or param [m]","length")
        self.cy=ParamInput("center Y e.g. 0.0 or param [m]","length")
        self.sx=ParamInput("scale X e.g. 2.0 or param",None)
        self.sy=ParamInput("scale Y e.g. 2.0 or param",None)
        self._row("Center X [m]:",self.cx); self._row("Center Y [m]:",self.cy)
        self._row("Scale X:",self.sx); self._row("Scale Y:",self.sy)
    def _on_apply(self):
        _cmd.dilate(self._dim_idx(), self.tags_f.text, self.cx.text, self.cy.text,
                    self.sx.text, self.sy.text, self._copy())

class ClearPanel(_BaseGeoPanel):
    KINDS=()
    def __init__(self):
        super().__init__("🗑  Clear All Geometry",btn_label="Clear All",btn_style="btn_del")
        self._form_w.layout().addRow(_lbl("Removes every entity and operation.",dim=True))
    def _on_apply(self): _cmd.clear_geometry()

# ──────────────────────────────────────────────────────────────────────────────
#  OTHER PANELS
# ──────────────────────────────────────────────────────────────────────────────

class ParametersPanel(QWidget):
    """Table of user-defined named parameters with name, expression, unit, and live SI value.

    Rules:
    • Unit column is always a QComboBox — no free-text editing allowed.
    • Unit combos are FILTERED by the parameter's current category (length→only length units, etc.)
    • Renaming or deleting a parameter triggers cascade deletion of dependent geometry.
    • Changing value or unit → live rebuild of dependent geometry (no deletion).
    • The SI Value column updates live whenever param_store changes.
    """
    # Per-category sorted unit lists (used for table combos and the add form)
    _UNITS_BY_CAT: Dict[str, List[str]] = {
        cat: sorted(units.keys(), key=str)
        for cat, units in UNIT_CATEGORIES.items()
    }
    # Human-readable category labels for the add/edit form picker
    _CAT_LABELS: Dict[str, str] = {
        "length":            "Length  [m]",
        "area":              "Area  [m²]",
        "second_moment":     "Second Moment of Area  [m⁴]",
        "angle":             "Angle  [rad / deg]",
        "time":              "Time  [s]",
        "frequency":         "Frequency  [Hz]",
        "angular_velocity":  "Angular Velocity  [rad/s]",
        "velocity":          "Velocity  [m/s]",
        "force":             "Force  [N]",
        "distributed_load":  "Distributed Load  [N/m]",
        "pressure":          "Pressure / Stress  [Pa]",
        "stiffness":         "Spring Stiffness  [N/m]",
        "damping":           "Damping Coefficient  [N·s/m]",
        "mass":              "Mass  [kg]",
        "density":           "Density  [kg/m³]",
        "mass_moment":       "Mass Moment of Inertia  [kg·m²]",
        "temperature":       "Temperature  [K / °C]",
        "thermal_cond":      "Thermal Conductivity  [W/(m·K)]",
        "specific_heat":     "Specific Heat  [J/(kg·K)]",
        "heat_flux":         "Heat Flux  [W/m²]",
        "heat_transfer_coeff":"Heat Transfer Coeff  [W/(m²·K)]",
        "dimensionless":     "Dimensionless  [ — ]",
    }
    # Fallback flat sorted list (for table-cell combos when category is unknown)
    _ALL_UNITS = sorted(set(u for units in UNIT_CATEGORIES.values() for u in units), key=str)

    def __init__(self):
        super().__init__()
        lay=QVBoxLayout(self); lay.setContentsMargins(10,10,10,10); lay.setSpacing(8)
        t=QLabel("⚙  Parameters"); t.setStyleSheet(f"color:{C['text_hi']};font-weight:bold;font-size:13px;"); lay.addWidget(t)
        lay.addWidget(_lbl("Define named scalar parameters with units. Use parameter names instead of numbers in geometry inputs.",dim=True))

        # ── Table ──────────────────────────────────────────────────────────
        tg=_section("PARAMETERS")
        self._table=QTableWidget(0,4)
        self._table.setHorizontalHeaderLabels(["Name","Expression","Unit","SI Value"])
        self._table.horizontalHeader().setSectionResizeMode(0,QHeaderView.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(1,QHeaderView.Interactive)
        self._table.setColumnWidth(1,160)
        self._table.horizontalHeader().setSectionResizeMode(2,QHeaderView.Interactive)
        self._table.setColumnWidth(2,110)
        self._table.horizontalHeader().setSectionResizeMode(3,QHeaderView.ResizeToContents)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setAlternatingRowColors(True)
        self._table.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Expanding)
        # Only name and expression cells are directly editable; unit is via combo, SI Value is read-only
        self._table.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.SelectedClicked)
        self._table.itemChanged.connect(self._on_item_changed)
        tg.layout().addWidget(self._table)
        row=QHBoxLayout()
        ba=QPushButton("＋  Add Parameter"); style_btn(ba, "btn_add"); ba.clicked.connect(self._add_row)
        bd=QPushButton("✕  Delete Selected"); style_btn(bd, "btn_del"); bd.clicked.connect(self._del_row)
        row.addWidget(ba); row.addWidget(bd); tg.layout().addLayout(row)
        lay.addWidget(tg,stretch=1)

        # ── Add form ───────────────────────────────────────────────────────
        ag=_section("ADD / EDIT PARAMETER")
        af=QFormLayout(); af.setSpacing(6)
        self._name_e=QLineEdit(); self._name_e.setPlaceholderText("e.g. W  or  radius_plate")
        self._expr_e=QLineEdit(); self._expr_e.setPlaceholderText("e.g. 1.5  or  W*2  or  pi/4")

        # Two-level unit picker: category combo drives the unit combo
        self._cat_e  = QComboBox()
        self._unit_e = QComboBox()
        cat_order = list(self._CAT_LABELS.keys())
        for cat in cat_order:
            self._cat_e.addItem(self._CAT_LABELS[cat], userData=cat)
        self._cat_e.setCurrentText(self._CAT_LABELS.get("length","length"))
        self._cat_e.currentIndexChanged.connect(self._on_form_cat_changed)
        self._on_form_cat_changed(self._cat_e.currentIndex())   # populate unit combo

        af.addRow(_lbl("Name:",True),       self._name_e)
        af.addRow(_lbl("Expression:",True), self._expr_e)
        af.addRow(_lbl("Unit type:",True),  self._cat_e)
        af.addRow(_lbl("Unit:",True),       self._unit_e)
        ag.layout().addLayout(af)
        badd=QPushButton("＋  Add / Update"); style_btn(badd, "btn_run"); badd.clicked.connect(self._commit)
        ag.layout().addWidget(badd)
        lay.addWidget(ag)

        self._refresh()

    def _on_form_cat_changed(self, idx: int):
        """Repopulate the unit combo when the category selector changes."""
        cat = self._cat_e.itemData(idx)
        if cat is None:
            return
        units = self._UNITS_BY_CAT.get(cat, [""])
        prev  = self._unit_e.currentText()
        self._unit_e.blockSignals(True)
        self._unit_e.clear()
        self._unit_e.addItems(units)
        if prev in units:
            self._unit_e.setCurrentText(prev)
        else:
            # Pick a sensible default for the category
            defaults = {
                "length":"m","area":"m²","second_moment":"m⁴","angle":"rad",
                "time":"s","frequency":"Hz","angular_velocity":"rad/s",
                "velocity":"m/s","force":"N","distributed_load":"N/m",
                "pressure":"Pa","stiffness":"N/m","damping":"N·s/m",
                "mass":"kg","density":"kg/m³","mass_moment":"kg·m²",
                "temperature":"K","thermal_cond":"W/(m·K)","specific_heat":"J/(kg·K)",
                "heat_flux":"W/m²","heat_transfer_coeff":"W/(m²·K)","dimensionless":"",
            }
            d = defaults.get(cat, units[0] if units else "")
            if d in units:
                self._unit_e.setCurrentText(d)
        self._unit_e.blockSignals(False)

    def _make_unit_combo(self, current_unit: str) -> QComboBox:
        """Create a unit QComboBox filtered to the same category as current_unit."""
        cat = UNIT_LOOKUP.get(current_unit, ("dimensionless", 1.0))[0]
        allowed = self._UNITS_BY_CAT.get(cat, self._ALL_UNITS)
        cb = QComboBox()
        cb.addItems(allowed)
        idx = cb.findText(current_unit)
        if idx >= 0: cb.setCurrentIndex(idx)
        return cb

    def _si_value_str(self, p: 'Parameter') -> str:
        """Format the SI value of a parameter for display."""
        try:
            ns = param_store._ns()
            v = p.si_value(ns)
            if abs(v) == 0: return "0"
            if abs(v) >= 1e4 or (abs(v) < 1e-3 and v != 0):
                return f"{v:.4e}"
            return f"{v:.6g}"
        except:
            return "—"

    def _refresh(self):
        self._table.blockSignals(True); self._table.setRowCount(0)
        for p in param_store.all():
            r = self._table.rowCount(); self._table.insertRow(r)
            # Name — editable text cell
            ni = QTableWidgetItem(p.name)
            self._table.setItem(r, 0, ni)
            # Expression — editable text cell
            ei = QTableWidgetItem(p.expr)
            self._table.setItem(r, 1, ei)
            # Unit — category-filtered QComboBox widget
            cb = self._make_unit_combo(p.unit)
            cb.currentTextChanged.connect(lambda unit, pname=p.name: self._on_unit_changed(pname, unit))
            self._table.setCellWidget(r, 2, cb)
            # SI Value — read-only display cell
            sv = QTableWidgetItem(self._si_value_str(p))
            sv.setFlags(sv.flags() & ~Qt.ItemIsEditable)
            sv.setForeground(Qt.white) if False else None   # let stylesheet handle color
            self._table.setItem(r, 3, sv)
        self._table.blockSignals(False)

    def _refresh_si_column(self):
        """Update only the SI Value column without rebuilding combos (called after value changes)."""
        self._table.blockSignals(True)
        params = param_store.all()
        for r, p in enumerate(params):
            if r < self._table.rowCount():
                sv = self._table.item(r, 3)
                if sv:
                    sv.setText(self._si_value_str(p))
                else:
                    sv = QTableWidgetItem(self._si_value_str(p))
                    sv.setFlags(sv.flags() & ~Qt.ItemIsEditable)
                    self._table.setItem(r, 3, sv)
        self._table.blockSignals(False)

    def _on_unit_changed(self, param_name: str, new_unit: str):
        """Called when unit combo changes — update param and trigger live rebuild."""
        p=next((x for x in param_store.all() if x.name==param_name),None)
        if p is None or p.unit==new_unit: return
        p.unit=new_unit
        # Value/unit change → live rebuild, no cascade deletion
        if callable(param_store.changed_cb): param_store.changed_cb(value_change=True)

    def _on_item_changed(self,item):
        """Live edit in table → update param_store."""
        r=item.row(); col=item.column()
        params=param_store.all()
        if r>=len(params): return
        p=params[r]
        if col==0:
            new_name=item.text().strip()
            if new_name==p.name: return
            if not param_store.is_valid_name(new_name):
                self._table.blockSignals(True); item.setText(p.name); self._table.blockSignals(False)
                logger.warn(f"'{new_name}' is not a valid parameter name."); return
            old_name=p.name
            # Name change → cascade delete all geometry using this param name
            if callable(param_store.changed_cb): param_store.changed_cb(renamed_from=old_name)
            p.name=new_name
            # Re-wire the unit combo for this row (it captured the old name in closure)
            cb=self._table.cellWidget(r,2)
            if cb:
                try: cb.currentTextChanged.disconnect()
                except: pass
                cb.currentTextChanged.connect(lambda unit,pname=new_name: self._on_unit_changed(pname,unit))
        elif col==1:
            new_expr=item.text().strip()
            if new_expr==p.expr: return
            # Dimensional consistency check — revert and warn if invalid
            param_units = {q.name: q.unit for q in param_store.all() if q.name != p.name}
            ok, dim_err = check_dimensional_consistency(new_expr, param_units)
            if not ok:
                self._table.blockSignals(True); item.setText(p.expr); self._table.blockSignals(False)
                logger.warn(f"Dimensional error: {dim_err}"); return
            p.expr=new_expr
            # Infer category from expression — if it references another param, lock unit combo
            inferred_cat = _infer_expr_category(new_expr, param_units)
            if inferred_cat is not None:
                cb = self._table.cellWidget(r, 2)
                if cb:
                    allowed = sorted(UNIT_CATEGORIES.get(inferred_cat, {"": 1.0}).keys(), key=str)
                    cur = cb.currentText()
                    try: cb.currentTextChanged.disconnect()
                    except: pass
                    cb.blockSignals(True)
                    cb.clear(); cb.addItems(allowed)
                    default_map = {
                        "length":"m","pressure":"Pa","force":"N","angle":"rad",
                        "density":"kg/m³","area":"m²","second_moment":"m⁴",
                        "velocity":"m/s","angular_velocity":"rad/s","time":"s",
                        "frequency":"Hz","stiffness":"N/m","damping":"N·s/m",
                        "mass":"kg","mass_moment":"kg·m²","temperature":"K",
                        "thermal_cond":"W/(m·K)","specific_heat":"J/(kg·K)",
                        "heat_flux":"W/m²","heat_transfer_coeff":"W/(m²·K)",
                    }
                    new_unit = cur if cur in allowed else default_map.get(inferred_cat, allowed[0])
                    cb.setCurrentText(new_unit)
                    cb.blockSignals(False)
                    cb.currentTextChanged.connect(lambda unit, pname=p.name: self._on_unit_changed(pname, unit))
                    if p.unit != new_unit:
                        p.unit = new_unit
            # Value change → live rebuild
            if callable(param_store.changed_cb): param_store.changed_cb(value_change=True)

    def _add_row(self):
        name=f"p{len(param_store.all())+1}"
        # Make sure name is unique
        existing=param_store.names()
        while name in existing: name=f"p{int(name[1:])+1}"
        param_store.add(Parameter(name,"0.0","m"))
        # Don't call changed_cb with value_change — new params don't need rebuild
        self._refresh()
        self._table.setCurrentCell(self._table.rowCount()-1,0)
        self._table.editItem(self._table.currentItem())

    def _del_row(self):
        rows=sorted(set(i.row() for i in self._table.selectedItems()),reverse=True)
        params=param_store.all()
        for r in rows:
            if r<len(params):
                _cmd.delete_parameter(params[r].name)
        self._refresh()

    def _commit(self):
        """Add/Update button — delegates all validation and the actual store
        mutation to commands.set_parameter() (the same function console
        scripts call), then does GUI-only bookkeeping (syncing the
        category/unit combos, clearing the form)."""
        name=self._name_e.text().strip()
        expr=self._expr_e.text().strip()
        # If the expression's category can be inferred, sync the category
        # combo to it BEFORE committing so the unit combo offers the right
        # choices — same UX as before, just no longer duplicating the
        # validation/dimensional-consistency logic itself.
        param_units = {p.name: p.unit for p in param_store.all() if p.name != name}
        inferred_cat = _infer_expr_category(expr, param_units)
        if inferred_cat is not None:
            for i in range(self._cat_e.count()):
                if self._cat_e.itemData(i) == inferred_cat:
                    self._cat_e.setCurrentIndex(i)
                    break
        unit = self._unit_e.currentText().strip() or None
        ok = _cmd.set_parameter(name, expr, unit)
        if not ok:
            return
        self._name_e.clear(); self._expr_e.clear()
        self._on_form_cat_changed(self._cat_e.currentIndex())
        self._refresh()

# ──────────────────────────────────────────────────────────────────────────────
#  MATERIAL DATA STORES
# ──────────────────────────────────────────────────────────────────────────────