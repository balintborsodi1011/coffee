"""
panels_material.py — Material modelling, assignment, named-selections, rebuild panels.
"""
from typing import Optional, List, Dict, Tuple
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel, QPushButton,
    QLineEdit, QComboBox, QDoubleSpinBox, QGroupBox,
    QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView,
    QScrollArea, QMessageBox, QSizePolicy,
)
from PySide6.QtCore import Qt, Signal
from .app_globals import C, _section, _lbl, _dspin, _scroll_wrap, _eval_param, _eval_param_silent, style_btn
from .kernel import kernel
from .data_model import (logger, param_store, named_sel_store, mat_store,
    mat_assign_store, ledger, MaterialModel, MaterialAssignment, UNIT_CATEGORIES)
from .canvas import InspectorApplyField
from . import commands as _cmd

class MaterialModelingPanel(QWidget):
    """Define material models with validation:
    E, rho > 0 ; k, cp are real (any sign OK for k, but physically >0) ;
    nu ∈ (−1.0, 0.5] ; names must be unique (saving with existing name updates that model).
    """
    models_changed=Signal()

    # Per-property validation rules — sourced from MaterialModel.PROP_LIMITS
    # (the canonical copy commands.py also validates against), not
    # redefined here, so GUI and console can never diverge.
    _PROP_LIMITS = MaterialModel.PROP_LIMITS

    def __init__(self):
        super().__init__()
        lay=QVBoxLayout(self); lay.setContentsMargins(10,10,10,10); lay.setSpacing(8)
        t=QLabel("🧱  Material Modeling"); t.setStyleSheet(f"color:{C['text_hi']};font-weight:bold;font-size:13px;"); lay.addWidget(t)

        # Models table
        tg=_section("MATERIAL MODELS")
        self._tbl=QTableWidget(0,2)
        self._tbl.setHorizontalHeaderLabels(["Name","Properties defined"])
        self._tbl.horizontalHeader().setSectionResizeMode(0,QHeaderView.ResizeToContents)
        self._tbl.horizontalHeader().setSectionResizeMode(1,QHeaderView.Stretch)
        self._tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._tbl.setSelectionMode(QAbstractItemView.SingleSelection)
        self._tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._tbl.setAlternatingRowColors(True)
        self._tbl.setFixedHeight(130)
        self._tbl.selectionModel().selectionChanged.connect(self._on_select)
        tg.layout().addWidget(self._tbl)
        rb=QHBoxLayout()
        badd=QPushButton("＋  New Model"); style_btn(badd, "btn_add"); badd.clicked.connect(self._new_model)
        bdel=QPushButton("✕  Delete"); style_btn(bdel, "btn_del"); bdel.clicked.connect(self._del_model)
        rb.addWidget(badd); rb.addWidget(bdel); tg.layout().addLayout(rb)
        lay.addWidget(tg)

        # Properties editor
        eg=_section("PROPERTIES  (leave blank if not applicable)")
        ef=QFormLayout(); ef.setSpacing(6)
        self._name_e=QLineEdit(); self._name_e.setPlaceholderText("e.g. Steel")
        ef.addRow(_lbl("Model name:",True),self._name_e)
        self._prop_inputs: Dict[str,Tuple[QLineEdit,QComboBox]] = {}
        for key,label,cat,default_unit in MaterialModel.PROPS:
            row_w=QWidget(); row_h=QHBoxLayout(row_w); row_h.setContentsMargins(0,0,0,0); row_h.setSpacing(4)
            lo, hi, allow_neg = self._PROP_LIMITS.get(key, (None, None, True))
            hint = ""
            if key == "E":   hint = "> 0"
            elif key == "nu": hint = "−1 to 0.5"
            elif key == "rho": hint = "> 0"
            expr_e=QLineEdit(); expr_e.setPlaceholderText(f"value or param  ({hint})" if hint else "value or param")
            # Connect live validation
            expr_e.textChanged.connect(lambda txt,k=key,w=expr_e: self._validate_prop(k,txt,w))
            unit_c=QComboBox()
            units_for_cat=list(UNIT_CATEGORIES.get(cat,{"":1.0}).keys())
            unit_c.addItems(units_for_cat)
            if default_unit in units_for_cat: unit_c.setCurrentText(default_unit)
            row_h.addWidget(expr_e,stretch=3); row_h.addWidget(unit_c,stretch=1)
            self._prop_inputs[key]=(expr_e,unit_c)
            ef.addRow(_lbl(f"{label}:",True),row_w)
        eg.layout().addLayout(ef)
        bsave=QPushButton("💾  Save Model"); style_btn(bsave, "btn_run"); bsave.clicked.connect(self._save_model)
        eg.layout().addWidget(bsave)
        lay.addWidget(eg); lay.addStretch()
        self._current_id: Optional[int]=None
        self._refresh_table()

    def _validate_prop(self, key: str, txt: str, widget: QLineEdit):
        """Live validation: colour the field border red/green/neutral."""
        txt = txt.strip()
        if not txt: widget.setStyleSheet(""); return
        # Use silent evaluator — never warn while the user is still typing
        val = _eval_param_silent(txt)
        if val is None:
            widget.setStyleSheet(f"border:1px solid {C['red']};"); return
        lo, hi, allow_neg = self._PROP_LIMITS.get(key, (None, None, True))
        ok = True
        if not allow_neg and val <= 0: ok = False
        if lo is not None and val <= lo: ok = False
        if hi is not None and val > hi:  ok = False
        widget.setStyleSheet("" if ok else f"border:1px solid {C['red']};")

    def _refresh_table(self):
        self._tbl.blockSignals(True); self._tbl.setRowCount(0)
        for m in mat_store.all():
            r=self._tbl.rowCount(); self._tbl.insertRow(r)
            self._tbl.setItem(r,0,QTableWidgetItem(m.name))
            defined=[k for k,v in m.props.items() if v[0]]
            self._tbl.setItem(r,1,QTableWidgetItem(", ".join(defined) if defined else "—"))
        self._tbl.blockSignals(False)

    def _on_select(self):
        rows=sorted(set(i.row() for i in self._tbl.selectedItems()))
        if not rows: self._current_id=None; return
        models=mat_store.all()
        if rows[0]>=len(models): return
        m=models[rows[0]]; self._current_id=m.id
        self._name_e.setText(m.name)
        for key,(expr_e,unit_c) in self._prop_inputs.items():
            expr,unit=m.props.get(key,("",""))
            expr_e.setText(expr)
            if unit and unit_c.findText(unit)>=0: unit_c.setCurrentText(unit)

    def _new_model(self):
        m=MaterialModel(f"Material {MaterialModel._counter+1}")
        mat_store.add(m); self._refresh_table()
        self._tbl.selectRow(self._tbl.rowCount()-1)
        self.models_changed.emit()

    def _del_model(self):
        if self._current_id is None: return
        m = mat_store.by_id(self._current_id)
        if m is not None:
            _cmd.delete_material(m.id)
        self._current_id=None
        self._refresh_table(); self.models_changed.emit()

    def _save_model(self):
        """Save Model button — delegates all validation and the store
        mutation to commands.set_material() (the same function console
        scripts call); this method only pulls values out of the widgets."""
        name=self._name_e.text().strip()
        kwargs = {}
        for key,(expr_e,unit_c) in self._prop_inputs.items():
            # Always include every key — blank means "clear this property",
            # matching the fact that the form represents the FULL state of
            # the model being saved (this is how the original GUI behaved:
            # blanking a previously-set field and clicking Save clears it).
            kwargs[key] = expr_e.text().strip()
            kwargs[f"{key}_unit"] = unit_c.currentText()
        mid = _cmd.set_material(name, **kwargs)
        if mid is None:
            return
        # A brand-new model may have been created under a merged/existing
        # name — track its id so subsequent edits update it in place.
        m = mat_store.by_id(mid)
        if m is not None:
            self._current_id = m.id
        self._refresh_table(); self.models_changed.emit()

    def refresh(self): self._refresh_table()


class MaterialAssignmentPanel(QWidget):
    """Assign material models to physical groups (Named Selections)."""
    def __init__(self):
        super().__init__()
        lay=QVBoxLayout(self); lay.setContentsMargins(10,10,10,10); lay.setSpacing(8)
        t=QLabel("🔗  Material Assignment"); t.setStyleSheet(f"color:{C['text_hi']};font-weight:bold;font-size:13px;"); lay.addWidget(t)
        lay.addWidget(_lbl("Assign a material model to a physical group (Named Selection).",dim=True))

        # Assignment form
        fg=_section("NEW ASSIGNMENT")
        ff=QFormLayout(); ff.setSpacing(6)
        self._ns_combo=QComboBox()
        self._mat_combo=QComboBox()
        ff.addRow(_lbl("Physical group:",True),self._ns_combo)
        ff.addRow(_lbl("Material model:",True),self._mat_combo)
        fg.layout().addLayout(ff)
        badd=QPushButton("＋  Assign"); style_btn(badd, "btn_add"); badd.clicked.connect(self._assign)
        fg.layout().addWidget(badd); lay.addWidget(fg)

        # Assignments table
        tg=_section("CURRENT ASSIGNMENTS")
        self._tbl=QTableWidget(0,2)
        self._tbl.setHorizontalHeaderLabels(["Physical Group","Material"])
        self._tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self._tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._tbl.setAlternatingRowColors(True)
        self._tbl.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Expanding)
        tg.layout().addWidget(self._tbl)
        bdel=QPushButton("✕  Delete Selected"); style_btn(bdel, "btn_del"); bdel.clicked.connect(self._del)
        tg.layout().addWidget(bdel); lay.addWidget(tg,stretch=1)

        self._assign_ids: List[int]=[]
        self.refresh()

    def refresh(self):
        # Rebuild combos
        self._ns_combo.blockSignals(True); self._mat_combo.blockSignals(True)
        self._ns_combo.clear(); self._mat_combo.clear()
        # Only show unassigned physical groups
        assigned_ns={a.ns_id for a in mat_assign_store.all()}
        for ns in named_sel_store.all():
            if ns.id not in assigned_ns:
                self._ns_combo.addItem(ns.name, userData=ns.id)
        for m in mat_store.all():
            self._mat_combo.addItem(m.name, userData=m.id)
        self._ns_combo.blockSignals(False); self._mat_combo.blockSignals(False)

        # Rebuild table
        self._tbl.blockSignals(True); self._tbl.setRowCount(0); self._assign_ids=[]
        ns_map={ns.id:ns.name for ns in named_sel_store.all()}
        mat_map={m.id:m.name for m in mat_store.all()}
        for a in mat_assign_store.all():
            r=self._tbl.rowCount(); self._tbl.insertRow(r)
            self._tbl.setItem(r,0,QTableWidgetItem(ns_map.get(a.ns_id,f"NS#{a.ns_id}")))
            self._tbl.setItem(r,1,QTableWidgetItem(mat_map.get(a.mat_id,f"Mat#{a.mat_id}")))
            self._assign_ids.append(a.id)
        self._tbl.blockSignals(False)

    def _assign(self):
        ns_id=self._ns_combo.currentData(); mat_id=self._mat_combo.currentData()
        if ns_id is None: logger.warn("No unassigned physical groups available."); return
        if mat_id is None: logger.warn("No material models defined."); return
        _cmd.assign_material(ns_id, mat_id)
        self.refresh()

    def _del(self):
        rows=sorted(set(i.row() for i in self._tbl.selectedItems()),reverse=True)
        for r in rows:
            if r<len(self._assign_ids): mat_assign_store.remove(self._assign_ids[r])
        self.refresh()


class MaterialPanel(QWidget):
    """Container panel shown when 'Material' is selected in tree (placeholder only).
    Actual content is in sub-panels."""
    def __init__(self):
        super().__init__()
        lay=QVBoxLayout(self); lay.setContentsMargins(20,30,20,20)
        lay.addWidget(_lbl("🧱  Material",dim=False))
        lay.addWidget(_lbl("Select 'Material Modeling' or 'Material Assignment' from the tree.",dim=True))
        lay.addStretch()

class NamedSelectionsPanel(QWidget):
    """Panel for creating and managing gmsh Physical Groups (Named Selections).
    Supports points (dim=0), curves (dim=1), and surfaces (dim=2)."""
    create_from_inspector=Signal(str, int)  # name, dim — MainWindow handles actual creation

    DIM_MAP={"Points (0D)":0,"Curves (1D)":1,"Surfaces (2D)":2}

    def __init__(self):
        super().__init__()
        lay=QVBoxLayout(self); lay.setContentsMargins(10,10,10,10); lay.setSpacing(8)
        t=QLabel("🏷  Named Selections"); t.setStyleSheet(f"color:{C['text_hi']};font-weight:bold;font-size:13px;"); lay.addWidget(t)

        cg=_section("CREATE FROM INSPECTOR SELECTION"); cf=QFormLayout(); cf.setSpacing(6)
        self.name_edit=QLineEdit(); self.name_edit.setPlaceholderText("e.g. FixedEdge")
        self.dim_combo=QComboBox(); self.dim_combo.addItems(list(self.DIM_MAP.keys()))
        self.dim_combo.setCurrentIndex(1)  # default to Curves
        cf.addRow(_lbl("Name:",True),self.name_edit)
        cf.addRow(_lbl("Entity type:",True),self.dim_combo)
        cg.layout().addLayout(cf)
        btn_create=QPushButton("＋  Create Named Selection from Inspector Selection")
        style_btn(btn_create, "btn_add"); btn_create.clicked.connect(self._on_create)
        cg.layout().addWidget(btn_create)
        cg.layout().addWidget(_lbl("Switch Inspector to Point/Curve/Surface mode, select entities, then click Create.",dim=True))
        lay.addWidget(cg)

        lg=_section("NAMED SELECTIONS IN MODEL")
        self._table=QTableWidget(0,4)
        self._table.setHorizontalHeaderLabels(["#","Name","Type","Tags"])
        self._table.horizontalHeader().setSectionResizeMode(0,QHeaderView.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(1,QHeaderView.Stretch)
        self._table.horizontalHeader().setSectionResizeMode(2,QHeaderView.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(3,QHeaderView.Stretch)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SingleSelection)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.setAlternatingRowColors(True)
        self._table.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Expanding)
        lg.layout().addWidget(self._table)
        btn_del=QPushButton("✕  Delete Selected"); style_btn(btn_del, "btn_del")
        btn_del.clicked.connect(self._on_delete); lg.layout().addWidget(btn_del)
        lay.addWidget(lg,stretch=1)
        self._ns_for_row: List[int]=[]

    def refresh(self):
        self._table.blockSignals(True); self._table.setRowCount(0); self._ns_for_row=[]
        for ns in named_sel_store.all():
            r=self._table.rowCount(); self._table.insertRow(r)
            self._table.setItem(r,0,QTableWidgetItem(str(ns.id)))
            self._table.setItem(r,1,QTableWidgetItem(ns.name))
            self._table.setItem(r,2,QTableWidgetItem(ns.type_label()))
            # Show the stable entity UIDs (the same "#" column numbers as the
            # Points/Lines/Surfaces tables) — NOT ns.tags, which is a
            # snapshot of the live, mutable gmsh tag re-derived on every
            # apply_to_gmsh() call. Showing .tags here was the third
            # inconsistent ID users could see for the same entity (canvas
            # label vs table row vs this panel all disagreeing). Legacy
            # selections loaded from an old save file with no UID
            # provenance fall back to the raw tags, since that's genuinely
            # all they have.
            member_ids = ns.entity_uids if ns.entity_uids else ns.tags
            self._table.setItem(r,3,QTableWidgetItem(", ".join(str(t) for t in member_ids)))
            self._ns_for_row.append(ns.id)
        self._table.blockSignals(False)

    def selected_ns_id(self):
        rows=sorted(set(i.row() for i in self._table.selectedItems()))
        return self._ns_for_row[rows[0]] if rows and rows[0]<len(self._ns_for_row) else None

    def _on_create(self):
        name=self.name_edit.text().strip()
        if not name: logger.warn("Enter a name for the named selection."); return
        dim=self.DIM_MAP[self.dim_combo.currentText()]
        self.create_from_inspector.emit(name, dim)
        self.name_edit.clear()

    def _on_delete(self):
        ns_id=self.selected_ns_id()
        if ns_id is None: return
        _cmd.delete_named_selection(ns_id)
        self.refresh()



class RebuildPanel(QWidget):
    """Rebuild geometry from ledger + geometry I/O + clear."""
    rebuild_requested   = Signal()
    export_brep_requested = Signal()
    import_geo_requested  = Signal()
    clear_geo_requested   = Signal()

    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self); lay.setContentsMargins(16,20,16,20); lay.setSpacing(10)
        t = QLabel("🔄  Rebuild Geometry")
        t.setStyleSheet(f"color:{C['text_hi']};font-weight:bold;font-size:13px;")
        lay.addWidget(t)

        rg = _section("REBUILD FROM LEDGER")
        rg.layout().addWidget(_lbl(
            "Replays all geometry operations using current parameter values.\n"
            "Use this after editing parameter values to update shapes.", dim=True))
        btn_rebuild = QPushButton("🔄  Rebuild Now"); style_btn(btn_rebuild, "btn_run")
        btn_rebuild.clicked.connect(self.rebuild_requested)
        rg.layout().addWidget(btn_rebuild)
        rg.layout().addWidget(_lbl("⚠  Mesh will be cleared and must be regenerated.", dim=True))
        lay.addWidget(rg)

        gg = _section("GEOMETRY  I/O")
        btn_imp = QPushButton("📂  Import Geometry (.brep / .step / .iges)…")
        style_btn(btn_imp, "btn_add"); btn_imp.clicked.connect(self.import_geo_requested)
        btn_exp = QPushButton("⬇  Export Geometry (.brep)…")
        style_btn(btn_exp, "btn_add"); btn_exp.clicked.connect(self.export_brep_requested)
        gg.layout().addWidget(btn_imp); gg.layout().addWidget(btn_exp)
        lay.addWidget(gg)

        cg = _section("CLEAR")
        btn_clr = QPushButton("🗑  Clear All Geometry"); style_btn(btn_clr, "btn_del")
        btn_clr.clicked.connect(self.clear_geo_requested)
        cg.layout().addWidget(btn_clr)
        cg.layout().addWidget(_lbl("Removes every entity, operation, and mesh.", dim=True))
        lay.addWidget(cg)
        lay.addStretch()