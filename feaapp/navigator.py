"""
navigator.py — Left tree navigator and bottom console widget.
"""
from typing import Optional, List, Dict, Union
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QTextEdit,
    QTreeWidget, QTreeWidgetItem, QSizePolicy,
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QTextCursor
from .app_globals import C
from .data_model import logger

class ConsoleWidget(QWidget):
    def __init__(self):
        super().__init__(); self.setObjectName("console_widget")
        lay=QVBoxLayout(self); lay.setContentsMargins(0,0,0,0); lay.setSpacing(0)
        hdr=QLabel("  ▶  Console")
        hdr.setStyleSheet(f"background:{C['bg1']};color:{C['text_dim']};font-size:11px;font-weight:bold;letter-spacing:2px;padding:4px 10px;border-top:1px solid {C['border']};border-bottom:1px solid {C['border']};")
        lay.addWidget(hdr)
        self.out=QTextEdit(); self.out.setObjectName("console_out"); self.out.setReadOnly(True); self.out.setMinimumHeight(70); lay.addWidget(self.out)
        self.inp=QLineEdit(); self.inp.setObjectName("console_in")
        self.inp.setPlaceholderText("Python — e.g. add_disk(0,0,1,1)  or  help()  (F1 for full reference)")
        self.inp.returnPressed.connect(self._run); lay.addWidget(self.inp)
        logger.log_signal.connect(lambda t,c: self._write(t,c))
        self._write("COFFEE — OCC kernel ready. Empty model. Type help() for scriptable commands (F1 for the full reference).",C['text_dim'])
    def _write(self,text,colour=None):
        colour=colour or C['text']
        self.out.moveCursor(QTextCursor.End)
        self.out.insertHtml(f"<span style='color:{colour};'>{text.replace(chr(10),'<br>')}</span><br>")
        self.out.moveCursor(QTextCursor.End)
    def _run(self):
        cmd=self.inp.text().strip()
        if not cmd: return
        self.inp.clear(); logger.cmd(cmd)
        ns=self.window()._console_ns()
        try:
            r=eval(cmd,{"__builtins__":__builtins__},ns)
            if r is not None: self._write(str(r),C['text_hi'])
        except SyntaxError:
            try: exec(cmd,{"__builtins__":__builtins__},ns)
            except Exception as e: logger.error(str(e))
        except Exception as e: logger.error(str(e))

# ──────────────────────────────────────────────────────────────────────────────
#  TREE NAVIGATOR
# ──────────────────────────────────────────────────────────────────────────────
TREE_DEF=[
    ("⚙  Parameters","params",[]),
    ("📐  Geometry",None,[
        ("0D",None,[("●  Point","geo_point")]),
        ("1D",None,[("╱  Line","geo_line"),("◯  Circle","geo_circle"),("⬭  Ellipse / Arc","geo_ellipse")]),
        ("2D",None,[("▭  Surface","geo_surface"),("⬤  Disk","geo_disk"),("▬  Rectangle","geo_rect")]),
        ("Boolean",None,[("⊕  Union","geo_union"),("⊗  Intersection","geo_intersect"),
                         ("⊖  Difference","geo_difference"),("⊘  Fragment","geo_fragment")]),
        ("Transformation",None,[("↔  Translate","geo_translate"),("↻  Rotate","geo_rotate"),("⇲  Dilate","geo_dilate")]),
        ("🔄  Rebuild Geometry","geo_rebuild"),
    ]),
    ("🏷  Named Selections","named_sel",[]),
    ("🧱  Material",None,[
        ("🔬  Material Modeling","mat_model"),
        ("🔗  Material Assignment","mat_assign"),
    ]),
    ("⬡  Meshing","meshing",[]),
    ("🔧  Element Settings","elem_settings",[]),
    ("⚡  Physics","physics",[]),
    ("⚡  Solve","action_solve",[]),
    ("📊  Postprocessing","action_postproc",[]),
]
class TreeNavigator(QTreeWidget):
    item_selected=Signal(str)
    def __init__(self):
        super().__init__(); self.setHeaderHidden(True); self.setRootIsDecorated(True)
        self.setIndentation(14); self.setFixedWidth(215)
        self._build(None,TREE_DEF); self.currentItemChanged.connect(self._on_change)
        self._physics_item = None
        self._study_items: Dict[int, QTreeWidgetItem] = {}
        self._study_section_items: Dict[int, Dict[str, QTreeWidgetItem]] = {}
        self._postproc_item = None
        self._pp_items: Dict[int, QTreeWidgetItem] = {}
        for i in range(self.topLevelItemCount()):
            it=self.topLevelItem(i)
            if "Geometry" in it.text(0): it.setExpanded(True)
            if "Physics" in it.text(0): self._physics_item=it
            if "Postprocessing" in it.text(0): self._postproc_item=it

    def _build(self,parent,items):
        for entry in items:
            label=entry[0]; key=entry[1]; children=entry[2] if len(entry)>2 else []
            it=QTreeWidgetItem([label]); it.setData(0,Qt.UserRole,key)
            if parent is None: self.addTopLevelItem(it)
            else: parent.addChild(it)
            if children: self._build(it,children)

    def add_study_item(self, study, sections=None):
        if self._physics_item is None: return
        it=QTreeWidgetItem([study.label])
        it.setData(0, Qt.UserRole, study.tree_key)
        self._physics_item.addChild(it)
        self._study_items[study.id] = it
        self._study_section_items[study.id] = {}
        for key, label in (sections or []):
            child = QTreeWidgetItem([label])
            child.setData(0, Qt.UserRole, f"{study.tree_key}__{key}")
            it.addChild(child)
            self._study_section_items[study.id][key] = child
        self._physics_item.setExpanded(True)
        it.setExpanded(True)

    def remove_study_item(self, study):
        it=self._study_items.pop(study.id, None)
        if it and self._physics_item:
            self._physics_item.removeChild(it)
        self._study_section_items.pop(study.id, None)

    def update_study_item(self, study):
        it=self._study_items.get(study.id)
        if it: it.setText(0, study.label)

    def add_pp_item(self, inst_id: int, key: str, label: str):
        if self._postproc_item is None: return
        it = QTreeWidgetItem([label])
        it.setData(0, Qt.UserRole, key)
        self._postproc_item.addChild(it)
        self._pp_items[inst_id] = it
        self._postproc_item.setExpanded(True)

    def remove_pp_item(self, inst_id: int):
        it = self._pp_items.pop(inst_id, None)
        if it and self._postproc_item:
            self._postproc_item.removeChild(it)

    def update_pp_item(self, inst_id: int, label: str):
        it = self._pp_items.get(inst_id)
        if it: it.setText(0, label)

    def select_pp_item(self, inst_id: int):
        """Programmatically select a postproc instance's tree row — used to
        keep the tree in sync when the instance is instead selected via the
        Postprocessing panel's table. Doesn't re-emit item_selected for a
        row that's already current, so calling this from the handler of
        item_selected itself (the tree→table direction) can't loop."""
        it = self._pp_items.get(inst_id)
        if it is not None and self.currentItem() is not it:
            self.setCurrentItem(it)

    def _on_change(self,cur,_):
        if cur:
            key=cur.data(0,Qt.UserRole)
            if key: self.item_selected.emit(key)


# ──────────────────────────────────────────────────────────────────────────────
#  MODEL FILE I/O   (.fea.zip archive format)
# ──────────────────────────────────────────────────────────────────────────────
# A .fea.zip file contains:
#   manifest.json   — file format version, creation info
#   params.json     — parameter store (name/expr/unit for each parameter)
#   ledger.json     — geometry ledger entries in creation order
#   named_sel.json  — named selections
#   materials.json  — material models and assignments
#   studies.json    — physics studies (BCs, ICs, loads)
#   geometry.brep   — BREP geometry export (OpenCascade native, readable by gmsh)
#   mesh.msh        — gmsh mesh file (v4 ASCII, optional; skipped if no mesh)
#   mesh.vtk        — VTK mesh (optional alternate format for other tools)
#
# Opening the file restores everything: parameters → geometry rebuild → named
# selections → materials → studies → mesh (if present).

MODEL_FORMAT_VERSION = "1.0"
MODEL_FILE_EXT = ".fea.zip"