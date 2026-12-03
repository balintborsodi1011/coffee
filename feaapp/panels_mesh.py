"""
panels_mesh.py — Meshing panel.

Element type is defined HERE as the single authoritative source.
The Element Settings panel inherits the 1D element type from this panel.

New signal: mesh_type_changed(dict) — fires whenever dim/etype/eorder/theory
changes, so ElemSettings can lock its type selector and show/hide fields.
"""
from typing import List, Optional
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel, QPushButton,
    QComboBox, QSpinBox, QStackedWidget,
    QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView,
)
from PySide6.QtCore import Signal
from .app_globals import C, _section, _lbl, style_btn, ParamInput
from .data_model import logger


class MeshingPanel(QWidget):
    mesh_requested       = Signal(dict)
    export_msh_requested = Signal()
    export_vtk_requested = Signal()
    export_brep_requested= Signal()
    import_geo_requested = Signal()
    local_size_requested = Signal(dict)
    clear_mesh_requested = Signal()

    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self); lay.setContentsMargins(10,10,10,10); lay.setSpacing(10)
        t = QLabel("⬡  Meshing")
        t.setStyleSheet(f"color:{C['text_hi']};font-weight:bold;font-size:13px;")
        lay.addWidget(t)

        # ── Dimension selector ─────────────────────────────────────────────
        dg = _section("MESH TARGET")
        df = QFormLayout(); df.setSpacing(6)
        self.dim_sel = QComboBox()
        self.dim_sel.addItems(["2D — Surfaces (Tri / Quad)", "1D — Curves (Truss / Beam)"])
        self.dim_sel.currentIndexChanged.connect(self._on_dim_changed)
        df.addRow(_lbl("Mesh dimension:", True), self.dim_sel)
        dg.layout().addLayout(df)
        lay.addWidget(dg)

        # ── Options stack: page 0 = 2D, page 1 = 1D ───────────────────────
        self._opt_stack = QStackedWidget()
        self._opt_stack.addWidget(self._build_2d_page())
        self._opt_stack.addWidget(self._build_1d_page())
        lay.addWidget(self._opt_stack)

        # ── Mesh size ──────────────────────────────────────────────────────
        # ParamInput (unit_cat="length") instead of a plain spinbox: element
        # size accepts a float literal OR a length-category parameter name/
        # expression, exactly like a geometry coordinate field. This is what
        # lets a parametric sweep drive mesh density — see get_mesh_cfg()
        # (which carries the raw expression alongside the evaluated value)
        # and MainWindow.SolveWorker (which re-evaluates it and re-meshes
        # whenever the swept parameter is referenced here).
        sg = _section("GLOBAL MESH SIZE")
        sf = QFormLayout(); sf.setSpacing(6)
        from .settings import app_settings as _as
        self.msize = ParamInput("0.1 or param [m]", unit_cat="length")
        self.msize.setText(str(_as.get("default_mesh_size", 0.1)))
        sf.addRow(_lbl("Element size [m]:", True), self.msize)
        sf.addRow("", _lbl("Length parameter or expression accepted", True))
        sg.layout().addLayout(sf)
        lay.addWidget(sg)

        # ── Local mesh sizing ──────────────────────────────────────────────
        lg = _section("LOCAL MESH SIZE  (Inspector selection)")
        lf = QFormLayout(); lf.setSpacing(6)
        self._local_dim = QComboBox()
        self._local_dim.addItems(["0 — Points", "1 — Curves", "2 — Surfaces"])
        # Local size/transition-distance are length-category quantities too,
        # so they get the same ParamInput treatment as the global element
        # size above — a parametric sweep over a param referenced here will
        # also trigger a re-mesh (see mesh_cfg_depends_on() in kernel.py).
        self._local_size = ParamInput("0.05 or param [m]", unit_cat="length")
        self._local_size.setText("0.05")
        self._local_radius = ParamInput("0.5 or param [m]", unit_cat="length")
        self._local_radius.setText("0.5")
        lf.addRow(_lbl("Entity type:",True), self._local_dim)
        lf.addRow(_lbl("Local size [m]:", True), self._local_size)
        lf.addRow(_lbl("Transition dist [m]:",True), self._local_radius)
        lg.layout().addLayout(lf)
        self._local_table = QTableWidget(0,4)
        self._local_table.setHorizontalHeaderLabels(["Dim","Tags","Size","Trans."])
        self._local_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self._local_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._local_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._local_table.setAlternatingRowColors(True)
        self._local_table.setFixedHeight(90)
        lg.layout().addWidget(self._local_table)
        rb = QHBoxLayout()
        badd_loc = QPushButton("◀ Apply Inspector Selection"); style_btn(badd_loc, "btn_add")
        badd_loc.clicked.connect(self._apply_local_size)
        bdel_loc = QPushButton("✕  Remove"); style_btn(bdel_loc, "btn_del")
        bdel_loc.clicked.connect(self._del_local_size)
        rb.addWidget(badd_loc); rb.addWidget(bdel_loc)
        lg.layout().addLayout(rb)
        lay.addWidget(lg)

        # ── Generate ───────────────────────────────────────────────────────
        btn_gen = QPushButton("⟳  Generate Mesh"); style_btn(btn_gen, "btn_run")
        btn_gen.clicked.connect(self._req)
        lay.addWidget(btn_gen)

        # ── Mesh I/O ───────────────────────────────────────────────────────
        mg = _section("MESH  I/O")
        btn_msh = QPushButton("⬇  Export Mesh (.msh)…"); style_btn(btn_msh, "btn_add")
        btn_msh.clicked.connect(lambda: self.export_msh_requested.emit())
        btn_vtk = QPushButton("⬇  Export Mesh (.vtk)…"); style_btn(btn_vtk, "btn_add")
        btn_vtk.clicked.connect(lambda: self.export_vtk_requested.emit())
        mg.layout().addWidget(btn_msh); mg.layout().addWidget(btn_vtk)
        lay.addWidget(mg)

        # ── Clear mesh ─────────────────────────────────────────────────────
        cg = _section("CLEAR MESH")
        cn = _lbl("Removes the current mesh entirely. If any Element Settings\n"
                  "or Studies depend on it, you'll be warned before they're\n"
                  "deleted along with it.", True)
        cg.layout().addWidget(cn)
        btn_clear = QPushButton("🗑  Clear Mesh"); style_btn(btn_clear, "btn_del")
        btn_clear.clicked.connect(lambda: self.clear_mesh_requested.emit())
        cg.layout().addWidget(btn_clear)
        lay.addWidget(cg)

        lay.addStretch()
        self._local_sizes: List[dict] = []
        self._inspector = None

    # ── Page builders ──────────────────────────────────────────────────────

    def _build_2d_page(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        f.setSpacing(6)
        f.setContentsMargins(0, 4, 0, 4)

        self.etype = QComboBox()
        self.etype.addItems(["Triangle", "Quadrilateral"])

        from .settings import app_settings as _as

        self.eorder = QComboBox()
        self.eorder.addItem("Linear", 1)
        self.eorder.addItem("Quadratic", 2)

        default_order = _as.get("default_elem_order", 2)
        index = self.eorder.findData(default_order)
        self.eorder.setCurrentIndex(index if index >= 0 else 1)

        self.algo = QComboBox()
        self.algo.addItems([
            "Frontal-Delaunay",
            "Automatic",
            "MeshAdapt",
            "Delaunay",
            "BAMG"
        ])

        f.addRow(_lbl("Element type:", True), self.etype)
        f.addRow(_lbl("Element order:", True), self.eorder)
        f.addRow(_lbl("Algorithm:", True), self.algo)

        return w

    def _build_1d_page(self) -> QWidget:
        w = QWidget(); lay = QVBoxLayout(w); lay.setContentsMargins(0,4,0,4); lay.setSpacing(4)
        f = QFormLayout(); f.setSpacing(6)
        self.elem_1d = QComboBox()
        self.elem_1d.addItems([
            "Truss — linear",
            "Beam — linear  (Euler-Bernoulli)",
            "Beam — linear  (Timoshenko)",
            "Beam — quadratic  (Euler-Bernoulli)",
            "Beam — quadratic  (Timoshenko)",
        ])
        f.addRow(_lbl("Element type:",True), self.elem_1d)
        lay.addLayout(f)
        note = QLabel(
            "This is the single authoritative element-type source.\n"
            "Element Settings inherits it — cross-section and beam-theory\n"
            "inputs are shown/hidden automatically based on this choice."
        )
        note.setStyleSheet(f"color:{C['text_dim']};font-size:11px;")
        note.setWordWrap(True); lay.addWidget(note)
        return w

    # ── Change handlers ────────────────────────────────────────────────────

    def _on_dim_changed(self, idx):
        self._opt_stack.setCurrentIndex(idx)

    # ── Public API ─────────────────────────────────────────────────────────

    def get_mesh_type(self) -> dict:
        """Compact dict describing the current element-type selection.
        Keys: dim (1|2), family ('Truss'|'Beam'|'Triangle'|'Quadrilateral'),
              eorder (1|2), theory ('Euler-Bernoulli'|'Timoshenko'|None)."""
        if self.dim_sel.currentIndex() == 0:
            return dict(dim=2, family=self.etype.currentText(),
                        eorder=self.eorder.currentData(), theory=None)
        txt = self.elem_1d.currentText()
        if "Truss" in txt:
            return dict(dim=1, family="Truss", eorder=1, theory=None)
        eorder = 2 if "quadratic" in txt.lower() else 1
        theory = "Timoshenko" if "Timoshenko" in txt else "Euler-Bernoulli"
        return dict(dim=1, family="Beam", eorder=eorder, theory=theory)

    def get_mesh_cfg(self) -> Optional[dict]:
        """Full config dict for kernel.generate_mesh(). Returns None (after
        value_checked() has already logged a warning) if the element-size
        field doesn't evaluate to a valid length — same "bail out, don't
        silently substitute a default" convention the geometry panels use.

        Alongside the evaluated 'msize' float, the cfg also carries the raw
        'msize_expr' text. That's what makes mesh size parametric: a plain
        float bakes in an evaluated value with no memory of where it came
        from, but the expression string can be re-evaluated later — in
        particular by a parametric sweep, once the swept parameter's value
        has changed — via kernel.resolve_mesh_cfg()."""
        msize_text = self.msize.text
        msize = self.msize.value_checked()
        if msize is None:
            return None
        if msize <= 0:
            logger.warn("Element size must be > 0.")
            return None
        mt = self.get_mesh_type()
        if mt["dim"] == 2:
            return dict(dim=2, etype=mt["family"], eorder=mt["eorder"],
                        algo=self.algo.currentText(), gauss="Enhanced",
                        msize=msize, msize_expr=msize_text,
                        local_sizes=list(self._local_sizes))
        return dict(dim=1, etype=mt["family"], eorder=mt["eorder"],
                    theory=mt["theory"], algo="Automatic", gauss="Enhanced",
                    msize=msize, msize_expr=msize_text,
                    local_sizes=list(self._local_sizes))

    # ── Inspector / local sizing ───────────────────────────────────────────

    def link_inspector(self, inspector): self._inspector = inspector

    def _apply_local_size(self):
        if self._inspector is None: logger.warn("Inspector not connected."); return
        from .data_model import ledger
        sel = self._inspector.get_selection()
        dim = self._local_dim.currentIndex()
        kind_w = {0:"point",1:"curve",2:"surface"}[dim]
        tags = [tag for kind,tag in sel if kind==kind_w]
        if not tags: logger.warn(f"No {kind_w}s selected in Inspector."); return
        # Store stable UIDs, not raw gmsh tags: tags get renumbered by any
        # later, unrelated geometry deletion + rebuild, which would otherwise
        # silently point this refinement at the wrong (or no) entities the
        # next time "Generate Mesh" is clicked.
        uids = [u for t in tags if (u := ledger.uid_of_tag(dim, t)) is not None]
        if not uids: logger.warn("Could not resolve selection to model entities."); return
        size_text = self._local_size.text; radius_text = self._local_radius.text
        size = self._local_size.value_checked()
        if size is None: return
        if size <= 0: logger.warn("Local size must be > 0."); return
        radius = self._local_radius.value_checked()
        if radius is None: return
        if radius <= 0: logger.warn("Transition distance must be > 0."); return
        # size_expr/radius_expr carry the raw text alongside the evaluated
        # value, same as msize/msize_expr above — needed so a parametric
        # sweep over a param referenced here can re-evaluate it and re-mesh.
        entry = dict(dim=dim, uids=list(uids), size=size, radius=radius,
                     size_expr=size_text, radius_expr=radius_text)
        self._local_sizes.append(entry)
        r = self._local_table.rowCount(); self._local_table.insertRow(r)
        self._local_table.setItem(r,0,QTableWidgetItem(str(dim)))
        self._local_table.setItem(r,1,QTableWidgetItem(", ".join(str(u) for u in uids)))
        # Show the raw text the user typed (a literal like "0.05" or a
        # param name like "h_local") rather than the baked float, so a
        # parametric local size reads back as parametric in the table.
        self._local_table.setItem(r,2,QTableWidgetItem(size_text))
        self._local_table.setItem(r,3,QTableWidgetItem(radius_text))
        self.local_size_requested.emit(entry)

    def _del_local_size(self):
        rows = sorted(set(i.row() for i in self._local_table.selectedItems()), reverse=True)
        for r in rows:
            if r < len(self._local_sizes): self._local_sizes.pop(r)
            self._local_table.removeRow(r)

    def _req(self):
        cfg = self.get_mesh_cfg()
        if cfg is None:
            return
        self.mesh_requested.emit(cfg)