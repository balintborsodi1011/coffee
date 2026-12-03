"""
canvas.py — Matplotlib mesh canvas, entity table, inspector apply field, inspector panel.
"""

import re
import gmsh
from PySide6.QtWidgets import QApplication, QLineEdit, QTextEdit
import importlib as _il, sys as _sys
def _get_kernel():
    _m = _sys.modules.get('feaapp.kernel') or _il.import_module('feaapp.kernel')
    return _m.kernel
from .data_model import ledger, param_store

def _uid_label(dim: int, tag: int):
    """Resolve a LIVE gmsh tag to the stable ledger UID for display.

    The canvas was labeling points/curves/surfaces with their raw gmsh tag
    (e.g. "P4"), which is just whatever number OCC happens to currently
    have assigned that entity — it gets renumbered on every rebuild. The
    Points/Lines/Surfaces tables, on the other hand, show ledger.uid (the
    "#" column), which is permanent. So a point could show as "P4" on the
    canvas while the SAME point shows as "5" in the table — very confusing.
    This makes the canvas show the same stable number as the table.

    Falls back to the raw tag prefixed with "?" if no ledger entry currently
    owns this exact (dim, tag) — shouldn't normally happen, but safer to
    flag it visibly than to silently mislabel something.
    """
    u = ledger.uid_of_tag(dim, tag)
    return u if u is not None else f"?{tag}"

import math
from typing import Optional, List, Tuple
import numpy as np
import matplotlib; matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.patches import Polygon as MPoly, PathPatch
from matplotlib.path import Path as MPath
from matplotlib.widgets import RectangleSelector
from scipy.spatial import cKDTree
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView,
    QGroupBox, QComboBox, QCheckBox, QScrollArea, QSizePolicy,
    QFileDialog, QMenu, QToolButton,
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QTextCursor, QColor
from .app_globals import C, _section, _lbl, _scroll_wrap, style_btn
from .data_model import logger, named_sel_store
from .kernel import boundary_order, Mesh, MeshNode, MeshElement

def _make_label(e) -> str:
    """Reconstruct a human-readable label for a ledger entry, substituting
    stored expression strings (from e.params['_exprs']) for the baked numerics
    so the table stays current when parameters change value."""
    kind   = e.kind
    p      = e.params
    exprs  = p.get('_exprs', {})

    def _v(key, fmt='.3f', default=0.0):
        """Return 'ExprName' if key has an expression, else formatted numeric."""
        if key in exprs:
            return exprs[key]           # show the raw param expression, e.g. "W"
        val = p.get(key, default)
        try:    return format(float(val), fmt)
        except: return str(val)

    _DIM_LETTER = {0: 'P', 1: 'C', 2: 'S'}

    def _uid_list_txt(uids, dim):
        if not uids: return "?"
        pre = _DIM_LETTER.get(dim, '')
        return ",".join(f"{pre}{u}" for u in uids)

    if kind in ('union', 'intersect', 'difference', 'fragment'):
        obj_uids, tool_uids = p.get('obj_uids'), p.get('tool_uids')
        if obj_uids is None or tool_uids is None:
            return e.label  # legacy entry from before UID-based boolean refs existed
        # The label used to be frozen at creation time as raw gmsh tags
        # ("Union [1]∘[2]→[1]") — correct for a moment, but gmsh recycles
        # those tag numbers for the very next thing it creates, so the text
        # silently went stale (and, after a rebuild, is wrong from the very
        # first redraw since tags restart from 1). obj_uids/tool_uids are
        # stable — same numbers as the '#' column — so build the text from
        # those, and re-resolve the CURRENT output live every time this is
        # rendered instead of ever baking in a tag number.
        obj_txt  = _uid_list_txt(obj_uids,  p.get('obj_dim', 2))
        tool_txt = _uid_list_txt(tool_uids, p.get('tool_dim', 2))
        if e.outputs:
            # A boolean can legitimately emit several disjoint output faces
            # that are ALL still owned by this same entry (not individually
            # registered elsewhere) — resolving each one separately would
            # print the same uid repeated (e.g. "S23,S23"), which reads like
            # a bug rather than "2 separate pieces, one entry".
            seen_lbls = []
            for d, t in e.outputs:
                u = ledger.uid_of_tag(d, t)
                lbl = f"{_DIM_LETTER.get(d,'')}{u}" if u is not None else "?"
                if lbl not in seen_lbls: seen_lbls.append(lbl)
            out_txt = ",".join(seen_lbls)
            if len(e.outputs) > len(seen_lbls):
                out_txt += f"  ({len(e.outputs)} faces)"
        else:
            out_txt = "(consumed)"
        return f"{kind.capitalize()} {obj_txt} \u2218 {tool_txt} \u2192 {out_txt}"

    if kind in ('translate', 'rotate', 'dilate'):
        dim_idx = p.get('dim', 2)
        ent_txt = _uid_list_txt(e.input_uids, dim_idx) if e.input_uids else "?"
        tag = "copy of " if p.get('copy') else ""
        if kind == 'translate':
            return f"Translate {tag}{ent_txt} d=({_v('dx')},{_v('dy')})"
        if kind == 'rotate':
            return f"Rotate {tag}{ent_txt} {_v('angle','.1f')}\u00b0"
        return f"Dilate {tag}{ent_txt} s=({_v('sx')},{_v('sy')})"

    if kind == 'point':
        if 'x' in p or 'x' in exprs:
            return f"P({_v('x')}, {_v('y')})"
        # Derived point (a boundary vertex of a rect/disk/boolean/copy) has no
        # stored x/y of its own — it was never placed by the user, it just
        # emerged from the parent op. Read its actual current position from
        # the live model instead of silently defaulting to (0.000, 0.000).
        k = _get_kernel()
        if k is not None and e.outputs:
            try:
                xy = k.point_coords(e.outputs[0][1])
                return f"P({xy[0]:.3f}, {xy[1]:.3f})"
            except Exception:
                pass
        return "P(?, ?)"  # entity doesn't currently exist — row is shown greyed out
    if kind == 'line':
        if 'p1_uid' in p:
            return f"Line P{p.get('p1_uid','?')}→P{p.get('p2_uid','?')}"
        # Derived edge (a boundary curve of a rect/disk/boolean/copy) has no
        # stored endpoints — resolve its actual current endpoints from the
        # live model, same as an explicit line, instead of showing "P?→P?".
        if e.outputs:
            try:
                ctag = e.outputs[0][1]
                bnd = gmsh.model.getBoundary([(1,ctag)], combined=False, oriented=False, recursive=False)
                uids = [ledger.uid_of_tag(0, pt) for _, pt in bnd]
                if len(uids) == 2:
                    return f"Line P{uids[0] if uids[0] is not None else '?'}→P{uids[1] if uids[1] is not None else '?'}"
            except Exception:
                pass
        return e.label  # e.g. a closed-loop edge with no endpoints — fall back to the stored label
    if kind == 'circle':
        return f"Circle r={_v('r')} @({_v('cx','.2f')},{_v('cy','.2f')})"
    if kind in ('ellipse',):
        return f"Ellipse/Arc a={_v('a')} b={_v('b')}"
    if kind == 'disk':
        return f"Disk rx={_v('rx')} ry={_v('ry')} @({_v('cx','.2f')},{_v('cy','.2f')})"
    if kind == 'rect':
        return f"Rect {_v('w','.2f')}×{_v('h','.2f')} @({_v('x','.2f')},{_v('y','.2f')})"
    # boolean ops and transforms are handled above (need live UID resolution);
    # surface/imported/anything else — fall back to the stored label
    return e.label


class EntityTable(QWidget):
    selection_changed=Signal(list)  # list of selected UIDs
    delete_requested =Signal(list)  # UIDs to delete (incl. deps)

    def __init__(self,kinds,label):
        super().__init__(); self._kinds=kinds
        lay=QVBoxLayout(self); lay.setContentsMargins(0,0,0,0); lay.setSpacing(4)
        g=_section(label)
        self._table=QTableWidget(0,3)
        self._table.setHorizontalHeaderLabels(["#","Type","Description"])
        self._table.horizontalHeader().setSectionResizeMode(0,QHeaderView.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(1,QHeaderView.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(2,QHeaderView.Stretch)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self._table.setAlternatingRowColors(True)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._table.itemSelectionChanged.connect(self._on_sel)
        g.layout().addWidget(self._table)
        btn=QPushButton("✕  Delete Selected (+ dependants)"); style_btn(btn, "btn_del")
        btn.clicked.connect(self._on_delete); g.layout().addWidget(btn)
        lay.addWidget(g)
        self._uid_for_row: List[int]=[]

    def refresh(self):
        self._table.blockSignals(True); self._table.setRowCount(0); self._uid_for_row=[]
        # An entry stays in the ledger forever (so deleting a boolean/copy can
        # restore its inputs), even after its entity has been consumed by a
        # later op — .outputs gets cleared to [] at that point (see
        # OCCKernel._invalidate_consumed) so it can never be confused with a
        # live entity, but the row itself is still shown, just greyed out,
        # so its history/identity isn't hidden from the user.
        k = _get_kernel()
        live_by_dim = None
        if k is not None:
            try:
                live_by_dim = {0: set(k.all_points()), 1: set(k.all_curves()), 2: set(k.all_surfaces())}
            except Exception:
                live_by_dim = None
        grey = QColor("#5a5a72")  # text_dim ("#e6e9f6") is actually BRIGHTER than
        # normal text in this dark palette (used for bold section headers) —
        # using it here made "greyed out" rows look the same or brighter,
        # not dimmer. This is an explicit muted grey, distinct from every
        # other color in the palette, that reads as clearly de-emphasized
        # against the dark backgrounds (bg0/bg1/bg2).
        for e in sorted(ledger.by_kind(*self._kinds),key=lambda x:x.uid):
            exists = True
            if live_by_dim is not None:
                exists = bool(e.outputs) and any(t in live_by_dim.get(d, ()) for d, t in e.outputs)
            r=self._table.rowCount(); self._table.insertRow(r)
            items = [QTableWidgetItem(str(e.uid)), QTableWidgetItem(e.kind.capitalize()),
                     QTableWidgetItem(_make_label(e))]
            for col, item in enumerate(items):
                if not exists:
                    item.setForeground(grey)
                self._table.setItem(r, col, item)
            self._uid_for_row.append(e.uid)
        self._table.blockSignals(False)

    def select_uids(self,uids):
        self._table.blockSignals(True); self._table.clearSelection()
        for row,uid in enumerate(self._uid_for_row):
            if uid in uids: self._table.selectRow(row)
        self._table.blockSignals(False)

    def selected_uids(self):
        rows=sorted(set(i.row() for i in self._table.selectedItems()))
        return [self._uid_for_row[r] for r in rows if r<len(self._uid_for_row)]

    def _on_sel(self): self.selection_changed.emit(self.selected_uids())

    def _on_delete(self):
        sel=self.selected_uids()
        if not sel: return
        all_del=set(sel)
        for uid in sel: all_del.update(ledger.dependents_of(uid))
        self.delete_requested.emit(sorted(all_del))

# ──────────────────────────────────────────────────────────────────────────────
#  MATPLOTLIB CANVAS
# ──────────────────────────────────────────────────────────────────────────────

class MeshCanvas(FigureCanvasQTAgg):
    status_signal   =Signal(str)
    info_signal     =Signal(str)
    selection_signal=Signal(list)

    def __init__(self):
        self.fig=Figure(facecolor=C['bg0'])
        super().__init__(self.fig)
        self.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Expanding)
        self.ax=self.fig.add_subplot(111); self._style_ax()
        self.mesh=None; self.view_mode="geometry"; self.hover_mode="surface"; self._sel={}
        self._nodes_visible=True  # toggle for node scatter display
        self._nids=[]; self._ncoords=None; self._ntree=None; self._nthresh=0.05
        self._einfo=[]; self._ecents=None; self._etree=None
        self._annot=None; self._hilite=None
        self._geo_pts=[]   # (tag, xy)
        self._geo_crvs=[]  # (tag, pts Nx2)
        self._geo_sfs=[]   # (tag, verts, cent, hit_mpath)
        self._gpt_coords=None; self._gpt_tree=None
        self._gcv_mids=None;   self._gcv_tree=None
        self._rect_sel=None
        # Geometry hover highlight artists (created fresh each refresh_geometry)
        self._geo_hilite_pt=None    # scatter artist for hovered point
        self._geo_hilite_crv=None   # line artist for hovered curve
        self._geo_hilite_sf=None    # PathPatch for hovered surface
        self._geo_hov_tag=None      # currently hovered geo entity tag
        self.mpl_connect("motion_notify_event",self._on_hover)
        self.mpl_connect("button_press_event", self._on_click)

    def _style_ax(self,title="Geometry Viewer"):
        ax=self.ax; ax.set_facecolor(C['bg0'])
        ax.tick_params(colors=C['text_dim'],labelsize=8)
        for sp in ax.spines.values(): sp.set_edgecolor(C['border'])
        ax.set_title(title,color=C['text_dim'],fontsize=10,pad=8)

    def set_view_mode(self,mode):
        self.view_mode=mode; self._clear_sel(redraw=False)
        if mode=="mesh" and self.mesh: self._draw_mesh()
        else: self.refresh_geometry()

    def set_hover_mode(self,mode):
        self.hover_mode=mode; self._clear_sel(redraw=False)
        if self._annot: self._annot.set_visible(False)
        if self._hilite: self._hilite.set_visible(False)
        # Always redraw geometry so highlights/visibility stays correct
        if self.view_mode=="geometry": self.refresh_geometry()
        else: self.draw_idle()

    def refresh_geometry(self):
        if _get_kernel() is None: return
        self.view_mode="geometry"
        ax=self.ax; ax.cla(); self._style_ax()
        self._geo_pts=[]; self._geo_crvs=[]; self._geo_sfs=[]
        all_xy=[]

        # surfaces — use tessellation-based surface_rings (no n= param)
        for stag in _get_kernel().all_surfaces():
            outer, holes = _get_kernel().surface_rings(stag)
            if outer is None or len(outer) < 2:
                continue
            all_xy.append(outer)
            all_v = []; all_c = []
            for ring in [outer] + holes:
                if len(ring) < 2: continue
                v = np.vstack([ring, ring[0]])
                codes = [MPath.MOVETO] + [MPath.LINETO]*(len(v)-2) + [MPath.CLOSEPOLY]
                all_v.append(v); all_c.extend(codes)
            if not all_v: continue
            verts = np.vstack(all_v)
            try:
                mpath = MPath(verts, all_c)
                patch = PathPatch(mpath, fc=C['geo_surf'], ec=C['geo_line'],
                                  lw=1.5, alpha=0.5, zorder=1)
                ax.add_patch(patch)
                cent = outer.mean(axis=0)
                ax.text(cent[0], cent[1], f"S{_uid_label(2, stag)}", color=C['text_hi'],
                        fontsize=7.5, ha='center', va='center', zorder=6, fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.2', fc=C['bg2'], ec='none', alpha=0.7))
                self._geo_sfs.append((stag, verts, cent, mpath))
            except Exception as exc:
                logger.warn(f"surf {stag} draw: {exc}")

        # curves — use tessellation cache
        for ctag in _get_kernel().all_curves():
            pts = _get_kernel().curve_pts(ctag)
            if len(pts) < 2: continue
            all_xy.append(pts)
            ax.plot(pts[:,0], pts[:,1], color=C['geo_line'], lw=1.6, zorder=2,
                    solid_capstyle='round')
            mid = pts[len(pts)//2]
            ax.text(mid[0], mid[1], f" C{_uid_label(1, ctag)}", color=C['text_dim'], fontsize=6.5, zorder=5)
            self._geo_crvs.append((ctag, pts))

        # ALL points — always shown regardless of hover mode
        # Curve-boundary points shown smaller/dimmer; standalone points shown brighter
        all_pt_tags = _get_kernel().all_points()
        # Find which points are curve endpoints (boundary children)
        child_pts = set()
        for _, ct in gmsh.model.getEntities(1):
            try:
                for _, pt in gmsh.model.getBoundary([(1,ct)], oriented=False, combined=False):
                    child_pts.add(abs(pt))
            except: pass
        for ptag in all_pt_tags:
            xy = _get_kernel().point_coords(ptag)
            all_xy.append(xy.reshape(1, 2))
            is_child = ptag in child_pts
            if self.hover_mode == "point":
                color = C['sel_c']; sz = 55; alpha = 1.0
            elif is_child:
                color = C['geo_pt']; sz = 22; alpha = 0.55
            else:
                color = C['geo_pt']; sz = 40; alpha = 1.0
            ax.scatter([xy[0]], [xy[1]], c=color, s=sz, zorder=7,
                       linewidths=0, alpha=alpha)
            ax.text(xy[0], xy[1], f" P{_uid_label(0, ptag)}",
                    color=C['text_dim'], fontsize=7, va='center', zorder=8)
            self._geo_pts.append((ptag, xy))

        # KD trees
        if self._geo_pts:
            coords = np.array([p for _, p in self._geo_pts])
            self._gpt_coords = coords; self._gpt_tree = cKDTree(coords)
        else:
            self._gpt_coords = None; self._gpt_tree = None
        if self._geo_crvs:
            mids = np.array([pts[len(pts)//2] for _, pts in self._geo_crvs])
            self._gcv_mids = mids; self._gcv_tree = cKDTree(mids)
        else:
            self._gcv_mids = None; self._gcv_tree = None

        # Axis limits: set symmetric range then enforce equal aspect via box
        if all_xy:
            ap = np.vstack(all_xy)
            xmin, xmax = float(ap[:,0].min()), float(ap[:,0].max())
            ymin, ymax = float(ap[:,1].min()), float(ap[:,1].max())
            xr = xmax - xmin; yr = ymax - ymin
            cx = (xmin + xmax) / 2; cy = (ymin + ymax) / 2
            half = max(xr, yr) / 2 * 1.18   # 18% padding, symmetric
            ax.set_xlim(cx - half, cx + half)
            ax.set_ylim(cy - half, cy + half)
        else:
            ax.set_xlim(-2, 2); ax.set_ylim(-2, 2)
        # adjustable='box' shrinks the axes box to achieve equal aspect
        # without overriding our explicit data limits
        ax.set_aspect('equal', adjustable='box')

        self._annot = ax.annotate("", xy=(0, 0), xytext=(14, 14),
            textcoords="offset points",
            bbox=dict(boxstyle="round,pad=0.45", fc=C['bg2'], ec=C['accent'], lw=1),
            fontsize=8, color=C['text_hi'], zorder=10)
        self._annot.set_visible(False); self._hilite = None
        # Geo hover highlight artists — invisible until hover activates them
        self._geo_hov_tag = None
        self._geo_hilite_pt  = ax.scatter([],[], c=C['hi_c'], s=140, zorder=12,
                                           linewidths=1.5, edgecolors="#ffffff", alpha=0.9)
        self._geo_hilite_pt.set_visible(False)
        self._geo_hilite_crv, = ax.plot([],[], color=C['hi_c'], lw=4, zorder=11, alpha=0.85)
        self._geo_hilite_crv.set_visible(False)
        self._geo_hilite_sf  = PathPatch(MPath(np.zeros((3,2))),
                                          fc=C['hi_c'], ec="#ffaa22", alpha=0.35, zorder=3, lw=2.5)
        self._geo_hilite_sf.set_visible(False)
        ax.add_patch(self._geo_hilite_sf)
        self._setup_rect_sel()
        ax.set_title(
            f"Geometry  ·  {len(self._geo_sfs)} surf  ·  {len(self._geo_crvs)} curves"
            f"  ·  {len(self._geo_pts)} pts",
            color=C['text_dim'], fontsize=9, pad=8)
        self.fig.tight_layout(pad=1.0)
        # Render Agg buffer then request Qt widget repaint.
        # Called from QTimer.singleShot so we are NOT inside another event handler —
        # self.draw() works without re-entrancy problems here.
        self.draw()

    def set_nodes_visible(self, vis: bool):
        self._nodes_visible=vis
        # If we have a node scatter artist, toggle its visibility without full redraw
        if hasattr(self,'_node_scatter') and self._node_scatter is not None:
            self._node_scatter.set_visible(vis)
            self.draw_idle()

    def _draw_mesh(self):
        mesh=self.mesh; ax=self.ax; ax.cla(); self._style_ax("Mesh Viewer")
        self._einfo=[]; ec=[]
        for elem in mesh.elements:
            bo=boundary_order(elem)
            pts=np.array([mesh.nodes[elem.node_ids[i]].coords for i in bo])
            ec.append(pts.mean(axis=0)); self._einfo.append(elem)
            ax.add_patch(MPoly(pts,closed=True,fc=C['elem_c'],ec=C['elem_e'],lw=0.6,alpha=0.55,zorder=1))
        self._nids=list(mesh.nodes.keys())
        # Guard: if no nodes (e.g. target_dim=0/1 with no matching elements) show empty
        if self._nids:
            raw=np.array([mesh.nodes[n].coords for n in self._nids])
            # Ensure 2D array — each coord should be shape (2,)
            if raw.ndim==1:
                raw=raw.reshape(-1,2) if raw.size%2==0 else np.zeros((0,2))
            self._ncoords=raw
        else:
            self._ncoords=np.zeros((0,2))
        if len(self._ncoords)>0:
            self._node_scatter=ax.scatter(self._ncoords[:,0],self._ncoords[:,1],
                                          c=C['node_c'],s=10,zorder=3,linewidths=0)
            self._node_scatter.set_visible(self._nodes_visible)
            self._ntree=cKDTree(self._ncoords)
            xr=float(self._ncoords[:,0].max()-self._ncoords[:,0].min()) if len(self._ncoords)>1 else 1.0
            yr=float(self._ncoords[:,1].max()-self._ncoords[:,1].min()) if len(self._ncoords)>1 else 1.0
            self._nthresh=0.03*max(xr,yr,0.01)
        else:
            self._node_scatter=None; self._ntree=None; self._nthresh=0.01
        if ec: self._ecents=np.array(ec); self._etree=cKDTree(self._ecents)
        else:  self._ecents=None; self._etree=None
        self._annot=ax.annotate("",xy=(0,0),xytext=(14,14),textcoords="offset points",
            bbox=dict(boxstyle="round,pad=0.45",fc=C['bg2'],ec=C['accent'],lw=1),fontsize=8,color=C['text_hi'],zorder=10)
        self._annot.set_visible(False)
        self._hilite=MPoly(np.array([[0,0],[1,0],[.5,1]]),closed=True,fc=C['hi_c'],ec="#ffaa22",alpha=0.6,zorder=2,visible=False)
        ax.add_patch(self._hilite)
        self._node_hilite=ax.scatter([],[],c=C['hi_c'],s=80,zorder=8,linewidths=1.5,edgecolors="#ffffff")
        self._node_hilite.set_visible(False)
        self._hilite_node=self._node_hilite
        self._setup_rect_sel(); ax.set_aspect("equal"); ax.autoscale_view()
        n=len(mesh.nodes); ne=len(mesh.elements)
        ax.set_title(f"Mesh  {n} nodes · {ne} elements",color=C['text_dim'],fontsize=10,pad=8)
        self._sel.clear(); self.draw()

    def show_mesh(self,mesh): self.mesh=mesh; self.view_mode="mesh"; self._draw_mesh()

    def show_result(self, mesh, result, quantity: str = 'vmises',
                    cmap: str = 'jet', deform_scale: float = 1.0):
        """Display a FEM solver result field as a coloured contour on the mesh.
        Uses isoparametric tripcolor sampling so T6 curved boundaries are
        correctly colored — the geometry AND field both use all 6 nodes.
        """
        import numpy as np
        import matplotlib.pyplot as plt
        import matplotlib.tri as mtri
        self.mesh = mesh
        self.view_mode = "result"
        self.fig.clf()
        self.ax = self.fig.add_subplot(111)
        ax = self.ax
        ax.set_facecolor(C['bg0']); self.fig.patch.set_facecolor(C['bg0'])

        nodes    = mesh.nodes
        node_ids = result.node_ids
        nid2idx  = {nid: i for i, nid in enumerate(node_ids)}

        # Select field
        field_map = {
            'vmises': (result.node_vmises,        "von Mises Stress [Pa]"),
            'u_mag':  (result.u_mag,               "Displacement Magnitude [m]"),
            'ux':     (result.ux,                  "Displacement Ux [m]"),
            'uy':     (result.uy,                  "Displacement Uy [m]"),
            'sxx':    (getattr(result,'node_sxx',  result.node_vmises*0), "Stress σxx [Pa]"),
            'syy':    (getattr(result,'node_syy',  result.node_vmises*0), "Stress σyy [Pa]"),
            'sxy':    (getattr(result,'node_sxy',  result.node_vmises*0), "Stress τxy [Pa]"),
        }
        field, label = field_map.get(quantity, (result.node_vmises, "von Mises Stress [Pa]"))

        if len(field) == 0:
            ax.set_title("No result data", color=C['text_dim']); self.draw(); return

        fmin, fmax = float(field.min()), float(field.max())
        if fmin == fmax: fmax = fmin + 1.0

        cmap_obj = plt.get_cmap(cmap)
        norm_obj = plt.Normalize(vmin=fmin, vmax=fmax)

        # Deformed node coordinates
        ux_d = result.ux * deform_scale
        uy_d = result.uy * deform_scale
        xs = np.array([nodes[nid].coords[0] + ux_d[nid2idx[nid]] for nid in node_ids])
        ys = np.array([nodes[nid].coords[1] + uy_d[nid2idx[nid]] for nid in node_ids])

        # Accumulate all sample points and triangles for a single tripcolor call
        all_x = []; all_y = []; all_z = []; all_tris = []
        n_subdiv = 8   # sub-divisions per element edge

        for elem in mesh.elements:
            nids = elem.node_ids
            nn   = len(nids)
            etype_e = str(getattr(elem, 'etype', '')).lower()
            is_q    = any(k in etype_e for k in ('quad', 'quadrilateral'))
            eorder  = 2 if ((is_q and nn >= 8) or (not is_q and nn >= 6)) else 1
            nn_use  = 8 if (is_q and eorder==2) else 4 if is_q else 6 if eorder==2 else 3
            if nn < nn_use: nn_use = nn
            idx = [nid2idx.get(n) for n in nids[:nn_use]]
            if None in idx or len(idx) < 3: continue

            coords_def = np.column_stack([xs[idx], ys[idx]])
            scalar_vals = field[np.array(idx)]

            base = len(all_x)

            if not is_q:
                # ── Triangle (T3 or T6) ────────────────────────────────────
                n = n_subdiv
                xi_list, eta_list = [], []
                for i in range(n + 1):
                    for j in range(n + 1 - i):
                        xi_list.append(i / n); eta_list.append(j / n)
                xi_pts  = np.array(xi_list)
                eta_pts = np.array(eta_list)

                if eorder == 2 and nn_use == 6:
                    # T6 isoparametric geometry mapping
                    N_geo = np.stack([
                        (1-xi_pts-eta_pts)*(2*(1-xi_pts-eta_pts)-1),
                        xi_pts*(2*xi_pts-1),
                        eta_pts*(2*eta_pts-1),
                        4*xi_pts*(1-xi_pts-eta_pts),
                        4*xi_pts*eta_pts,
                        4*eta_pts*(1-xi_pts-eta_pts),
                    ], axis=1)
                    x_s = N_geo @ coords_def[:6, 0]
                    y_s = N_geo @ coords_def[:6, 1]
                    z_s = N_geo @ scalar_vals[:6]
                else:
                    # T3 linear geometry
                    N0 = 1.0 - xi_pts - eta_pts
                    x_s = N0*coords_def[0,0] + xi_pts*coords_def[1,0] + eta_pts*coords_def[2,0]
                    y_s = N0*coords_def[0,1] + xi_pts*coords_def[1,1] + eta_pts*coords_def[2,1]
                    if nn_use == 3:
                        z_s = N0*scalar_vals[0] + xi_pts*scalar_vals[1] + eta_pts*scalar_vals[2]
                    else:
                        N_geo = np.stack([
                            (1-xi_pts-eta_pts)*(2*(1-xi_pts-eta_pts)-1),
                            xi_pts*(2*xi_pts-1), eta_pts*(2*eta_pts-1),
                            4*xi_pts*(1-xi_pts-eta_pts),
                            4*xi_pts*eta_pts, 4*eta_pts*(1-xi_pts-eta_pts),
                        ], axis=1)
                        z_s = N_geo @ scalar_vals[:6]

                all_x.extend(x_s); all_y.extend(y_s); all_z.extend(z_s)

                # Build local triangulation
                pt_idx = {}; k = 0
                for i in range(n + 1):
                    for j in range(n + 1 - i):
                        pt_idx[(i, j)] = k; k += 1
                for i in range(n):
                    for j in range(n - i):
                        a = base + pt_idx[(i,   j  )]
                        b = base + pt_idx[(i+1, j  )]
                        c = base + pt_idx[(i,   j+1)]
                        all_tris.append([a, b, c])
                        if i + j + 1 < n:
                            d = base + pt_idx[(i+1, j+1)]
                            all_tris.append([b, d, c])
            else:
                # ── Quad (Q4 or Q8) ────────────────────────────────────────
                n = n_subdiv
                xi_1d  = np.linspace(-1.0, 1.0, n)
                eta_1d = np.linspace(-1.0, 1.0, n)
                XI, ETA = np.meshgrid(xi_1d, eta_1d)
                xi_pts = XI.ravel(); eta_pts = ETA.ravel()

                if eorder == 2 and nn_use == 8:
                    N_geo = np.stack([
                        -0.25*(1-xi_pts)*(1-eta_pts)*(1+xi_pts+eta_pts),
                        -0.25*(1+xi_pts)*(1-eta_pts)*(1-xi_pts+eta_pts),
                        -0.25*(1+xi_pts)*(1+eta_pts)*(1-xi_pts-eta_pts),
                        -0.25*(1-xi_pts)*(1+eta_pts)*(1+xi_pts-eta_pts),
                         0.5*(1-xi_pts**2)*(1-eta_pts),
                         0.5*(1+xi_pts)*(1-eta_pts**2),
                         0.5*(1-xi_pts**2)*(1+eta_pts),
                         0.5*(1-xi_pts)*(1-eta_pts**2),
                    ], axis=1)
                else:
                    N_geo = np.stack([
                        0.25*(1-xi_pts)*(1-eta_pts),
                        0.25*(1+xi_pts)*(1-eta_pts),
                        0.25*(1+xi_pts)*(1+eta_pts),
                        0.25*(1-xi_pts)*(1+eta_pts),
                    ], axis=1)

                x_s = N_geo @ coords_def[:nn_use, 0]
                y_s = N_geo @ coords_def[:nn_use, 1]
                z_s = N_geo @ scalar_vals[:nn_use]

                all_x.extend(x_s); all_y.extend(y_s); all_z.extend(z_s)

                def _gi(i, j): return base + i * n + j
                for i in range(n - 1):
                    for j in range(n - 1):
                        a, b = _gi(i, j), _gi(i+1, j)
                        c, d = _gi(i, j+1), _gi(i+1, j+1)
                        all_tris.append([a, b, d])
                        all_tris.append([a, d, c])

        if not all_tris:
            ax.set_title("No renderable elements", color=C['text_dim']); self.draw(); return

        all_x = np.array(all_x); all_y = np.array(all_y); all_z = np.array(all_z)
        triang = mtri.Triangulation(all_x, all_y, np.array(all_tris))
        tpc = ax.tripcolor(triang, all_z, cmap=cmap_obj, norm=norm_obj,
                           shading='gouraud', alpha=0.95)
        tpc.set_rasterized(True)

        # Colorbar
        sm = plt.cm.ScalarMappable(cmap=cmap_obj, norm=norm_obj)
        sm.set_array([])
        cb = self.fig.colorbar(sm, ax=ax, shrink=0.7, pad=0.02)
        cb.set_label(label, color=C['text_dim'], fontsize=9)
        cb.ax.yaxis.set_tick_params(color=C['text_dim'])
        plt.setp(cb.ax.yaxis.get_ticklabels(), color=C['text_dim'])

        ax.autoscale_view()
        ax.set_aspect('equal'); ax.margins(0.05)
        ax.set_title(f"{label}  (scale ×{deform_scale:.3g})",
                     color=C['text_dim'], fontsize=10, pad=8)
        ax.tick_params(colors=C['text_dim'])
        for spine in ax.spines.values(): spine.set_edgecolor(C['border'])
        self.draw()

    def _setup_rect_sel(self):
        if self._rect_sel:
            try: self._rect_sel.set_active(False)
            except: pass
        self._rect_sel=RectangleSelector(self.ax,self._on_box_select,useblit=True,button=[3],
            minspanx=3,minspany=3,spancoords='pixels',interactive=False,
            props=dict(facecolor=C['sel_c'],edgecolor=C['sel_c'],alpha=0.12,fill=True,linestyle='--',linewidth=1))

    def _on_box_select(self,eclick,erelease):
        x0,x1=sorted([eclick.xdata,erelease.xdata]); y0,y1=sorted([eclick.ydata,erelease.ydata])
        if None in(x0,x1,y0,y1): return
        ctrl=bool(QApplication.keyboardModifiers()&Qt.ControlModifier)
        if not ctrl: self._clear_sel(redraw=False)
        if self.view_mode=="mesh": self._box_mesh(x0,y0,x1,y1)
        else: self._box_geo(x0,y0,x1,y1)

    def _box_mesh(self,x0,y0,x1,y1):
        if self.hover_mode=="node" and self._ncoords is not None:
            for i,(nx,ny) in enumerate(self._ncoords):
                if x0<=nx<=x1 and y0<=ny<=y1: self._toggle_node(self.mesh.nodes[self._nids[i]],redraw=False)
        elif self.hover_mode=="element" and self._ecents is not None:
            for i,(cx,cy) in enumerate(self._ecents):
                if x0<=cx<=x1 and y0<=cy<=y1: self._toggle_elem(self._einfo[i],redraw=False)
        self._emit_sel(); self.draw_idle()

    def _box_geo(self,x0,y0,x1,y1):
        if self.hover_mode=="point" and self._gpt_coords is not None:
            for i,(px,py) in enumerate(self._gpt_coords):
                if x0<=px<=x1 and y0<=py<=y1: self._toggle_geo_pt(self._geo_pts[i][0],redraw=False)
        elif self.hover_mode=="line" and self._gcv_mids is not None:
            for i,(mx,my) in enumerate(self._gcv_mids):
                if x0<=mx<=x1 and y0<=my<=y1: self._toggle_geo_crv(self._geo_crvs[i][0],redraw=False)
        elif self.hover_mode=="surface":
            for stag,_,cent,_ in self._geo_sfs:
                if x0<=cent[0]<=x1 and y0<=cent[1]<=y1: self._toggle_geo_sf(stag,redraw=False)
        self._emit_sel(); self.draw_idle()

    def _on_click(self,event):
        if event.inaxes!=self.ax or event.button!=1: return
        x,y=event.xdata,event.ydata
        if x is None or not np.isfinite(x): return

        # Pick mode: intercept for COMSOL-style tag picking
        if self._pick_callback is not None:
            self._handle_pick_click(x,y); return

        ctrl=bool(QApplication.keyboardModifiers()&Qt.ControlModifier)
        if not ctrl: self._clear_sel(redraw=False)
        if self.view_mode=="mesh": self._click_mesh(x,y)
        else: self._click_geo(x,y)

    def _handle_pick_click(self,x,y):
        """In pick mode, find nearest entity of the allowed dim and call callback."""
        thr=self._geo_thresh()
        dim_f=self._pick_dim
        picked_dim=None; picked_tag=None

        # Try surface (dim 2)
        if dim_f is None or dim_f==2:
            tag=self._sf_hit(x,y)
            if tag is not None: picked_dim=2; picked_tag=tag

        # Try curve (dim 1) if no surface hit or curve specifically requested
        if picked_tag is None and (dim_f is None or dim_f==1) and self._geo_crvs:
            best_dist,best_ctag=1e9,None
            for ctag,pts in self._geo_crvs:
                d=np.min(np.linalg.norm(pts-np.array([x,y]),axis=1))
                if d<best_dist: best_dist=d; best_ctag=ctag
            if best_ctag is not None and best_dist<thr*8:
                picked_dim=1; picked_tag=best_ctag

        # Try point (dim 0)
        if picked_tag is None and (dim_f is None or dim_f==0) and self._gpt_tree:
            dist,idx=self._gpt_tree.query([x,y])
            if dist<thr*2:
                picked_dim=0; picked_tag=self._geo_pts[idx][0]

        if picked_tag is not None and self._pick_callback:
            cb=self._pick_callback
            self.stop_pick()
            cb(picked_dim, picked_tag)

    def _click_mesh(self,x,y):
        if self.hover_mode=="node" and self._ntree:
            dist,idx=self._ntree.query([x,y])
            if dist<self._nthresh*4: self._toggle_node(self.mesh.nodes[self._nids[idx]]); return
        elif self.hover_mode=="element" and self._etree:
            _,idx=self._etree.query([x,y]); self._toggle_elem(self._einfo[idx]); return
        self._emit_sel(); self.draw_idle()

    def _geo_thresh(self):
        if self._geo_sfs:
            cents=np.array([c for _,_,c,_ in self._geo_sfs])
            if len(cents)>0:
                xr=cents[:,0].max()-cents[:,0].min() if len(cents)>1 else 2
                yr=cents[:,1].max()-cents[:,1].min() if len(cents)>1 else 2
                return max(0.05*max(xr,yr,0.1),0.05)
        return 0.2

    def _sf_hit(self,x,y):
        # _geo_sfs is populated (and each surface's patch drawn) in the same
        # order as all_surfaces()/gmsh entity/tag order — i.e. creation
        # order. Surfaces added later are drawn ON TOP of earlier ones, but
        # this used to walk the list front-to-back and return the FIRST
        # containing surface, so at any point where a later surface
        # overlapped an earlier one, the earlier (visually underneath) one
        # always won the click — the later surface was completely
        # unclickable inside the overlap no matter how the user tried to
        # pick it. That's exactly what broke selecting a "tool" surface for
        # Boolean Union whenever it overlapped or sat inside a rectangle
        # drawn beforehand: both the Object and Tool fields kept resolving
        # to the same rectangle, so the union silently fused a surface with
        # itself. Walking back-to-front makes the hit test agree with what's
        # actually drawn on top.
        for stag,_,_,hpath in reversed(self._geo_sfs):
            try:
                if hpath.contains_point([x,y]): return stag
            except: pass
        return None

    def _click_geo(self,x,y):
        thr=self._geo_thresh()
        if self.hover_mode=="point" and self._gpt_tree:
            dist,idx=self._gpt_tree.query([x,y])
            if dist<thr*2: self._toggle_geo_pt(self._geo_pts[idx][0]); return
        elif self.hover_mode=="line" and self._geo_crvs:
            best_dist,best_ctag=1e9,None
            for ctag,pts in self._geo_crvs:
                d=np.min(np.linalg.norm(pts-np.array([x,y]),axis=1))
                if d<best_dist: best_dist=d; best_ctag=ctag
            if best_ctag is not None and best_dist<thr*8: self._toggle_geo_crv(best_ctag); return
        elif self.hover_mode=="surface":
            tag=self._sf_hit(x,y)
            if tag is not None: self._toggle_geo_sf(tag); return
        self._emit_sel(); self.draw_idle()

    def _toggle_node(self,node,redraw=True):
        key=("node",node.id)
        if key in self._sel:
            try: self._sel.pop(key).remove()
            except: self._sel.pop(key,None)
        else:
            art=self.ax.scatter([node.coords[0]],[node.coords[1]],c=C['sel_c'],s=60,zorder=8,linewidths=0)
            self._sel[key]=art
        if redraw: self._emit_sel(); self.draw_idle()

    def _toggle_elem(self,elem,redraw=True):
        key=("element",elem.id)
        if key in self._sel:
            try: self._sel.pop(key).remove()
            except: self._sel.pop(key,None)
        else:
            bo=boundary_order(elem)
            pts=np.array([self.mesh.nodes[elem.node_ids[i]].coords for i in bo])
            art=MPoly(pts,closed=True,fc=C['sel_c'],ec="#ffff00",alpha=0.45,zorder=4,lw=1.2)
            self.ax.add_patch(art); self._sel[key]=art
        if redraw: self._emit_sel(); self.draw_idle()

    def _toggle_geo_pt(self,ptag,redraw=True):
        key=("point",ptag)
        if key in self._sel:
            try: self._sel.pop(key).remove()
            except: self._sel.pop(key,None)
        else:
            xy=_get_kernel().point_coords(ptag)
            art=self.ax.scatter([xy[0]],[xy[1]],c=C['sel_c'],s=90,zorder=9,linewidths=1.5,edgecolors="#ffffff")
            self._sel[key]=art
        if redraw: self._emit_sel(); self.draw_idle()

    def _toggle_geo_crv(self,ctag,redraw=True):
        key=("curve",ctag)
        if key in self._sel:
            try: self._sel.pop(key).remove()
            except: self._sel.pop(key,None)
        else:
            pts=_get_kernel().curve_pts(ctag,n=80)
            if len(pts)>1:
                art,=self.ax.plot(pts[:,0],pts[:,1],color=C['sel_c'],lw=3.5,zorder=5,alpha=0.85)
                self._sel[key]=art
        if redraw: self._emit_sel(); self.draw_idle()

    def _toggle_geo_sf(self,stag,redraw=True):
        key=("surface",stag)
        if key in self._sel:
            try: self._sel.pop(key).remove()
            except: self._sel.pop(key,None)
        else:
            rec=next((r for r in self._geo_sfs if r[0]==stag),None)
            if rec:
                verts,_,hpath=rec[1],rec[2],rec[3]
                try:
                    art=PathPatch(MPath(verts,hpath.codes),fc=C['sel_c'],ec="#ffff00",alpha=0.32,zorder=3,lw=2)
                    self.ax.add_patch(art); self._sel[key]=art
                except: pass
        if redraw: self._emit_sel(); self.draw_idle()

    def select_geo_entities(self,dimtags):
        self._clear_sel(redraw=False)
        for dim,tag in dimtags:
            if dim==0: self._toggle_geo_pt(tag,redraw=False)
            elif dim==1: self._toggle_geo_crv(tag,redraw=False)
            elif dim==2: self._toggle_geo_sf(tag,redraw=False)
        self._emit_sel(); self.draw_idle()

    # ── Pick mode (COMSOL-style tag picking into a field) ──────────────────
    _pick_callback = None  # callable(dim, tag) or None
    _pick_dim: Optional[int] = None  # which dim to pick (0/1/2/None=any)

    def start_pick(self, callback, dim_filter=None):
        """Enter pick mode. callback(dim,tag) called on next click."""
        self._pick_callback = callback
        self._pick_dim = dim_filter
        self.setCursor(Qt.CrossCursor)

    def stop_pick(self):
        """Exit pick mode."""
        self._pick_callback = None
        self._pick_dim = None
        self.setCursor(Qt.ArrowCursor)

    def _clear_sel(self,redraw=True):
        for art in self._sel.values():
            try: art.remove()
            except: pass
        self._sel.clear()
        if redraw: self._emit_sel(); self.draw_idle()

    def _emit_sel(self): self.selection_signal.emit(list(self._sel.keys()))

    def _on_hover(self,event):
        if event.inaxes!=self.ax:
            # Mouse left the axes — clear geo highlights
            if self.view_mode=="geometry":
                changed=False
                if self._geo_hilite_pt and self._geo_hilite_pt.get_visible(): self._geo_hilite_pt.set_visible(False); changed=True
                if self._geo_hilite_crv and self._geo_hilite_crv.get_visible(): self._geo_hilite_crv.set_visible(False); changed=True
                if self._geo_hilite_sf and self._geo_hilite_sf.get_visible(): self._geo_hilite_sf.set_visible(False); changed=True
                if self._annot and self._annot.get_visible(): self._annot.set_visible(False); changed=True
                self._geo_hov_tag=None
                if changed: self.draw_idle()
            return
        x,y=event.xdata,event.ydata
        if x is None or not np.isfinite(x): return
        if self.view_mode=="mesh" and self.mesh:
            getattr(self,f"_hov_{self.hover_mode}",lambda a,b:None)(x,y)
        elif self.view_mode=="geometry":
            getattr(self,f"_hov_geo_{self.hover_mode}",lambda a,b:None)(x,y)
        self.draw_idle()

    def _hov_node(self,x,y):
        if self._ntree is None: return
        dist,idx=self._ntree.query([x,y])
        nh=getattr(self,'_hilite_node',None)
        if dist<self._nthresh:
            n=self.mesh.nodes[self._nids[idx]]
            if nh is not None: nh.set_offsets([n.coords]); nh.set_visible(True)
            if self._hilite: self._hilite.set_visible(False)
            self._annot.xy=n.coords; self._annot.set_text(f"Node {n.id}\n({n.coords[0]:.5f},{n.coords[1]:.5f})"); self._annot.set_visible(True)
            col=C['accent']
            self.info_signal.emit(f"<b style='color:{col}'>Node {n.id}</b><br>x={n.coords[0]:.6f}<br>y={n.coords[1]:.6f}")
            self.status_signal.emit(f"Node {n.id}  ({n.coords[0]:.4f},{n.coords[1]:.4f})")
        else:
            if nh is not None: nh.set_visible(False)
            if self._annot: self._annot.set_visible(False)

    def _hov_element(self,x,y):
        if self._annot: self._annot.set_visible(False)
        if self._etree is None: return
        _,idx=self._etree.query([x,y]); elem=self._einfo[idx]
        bo=boundary_order(elem); pts=np.array([self.mesh.nodes[elem.node_ids[i]].coords for i in bo])
        self._hilite.set_xy(pts); self._hilite.set_visible(True); c=pts.mean(axis=0)
        nstr=", ".join(str(elem.node_ids[i]) for i in range(len(elem.node_ids)))
        self._annot.xy=c; self._annot.set_text(f"Elem {elem.id}\n{elem.etype}"); self._annot.set_visible(True)
        self.info_signal.emit(f"<b style='color:{C['accent2']}'>Element {elem.id}</b><br>{elem.etype}<br>Nodes:{nstr}")
        self.status_signal.emit(f"Element {elem.id}  [{elem.etype}]")

    def _geo_hide_hilite(self):
        """Hide all geo hover highlights."""
        if self._geo_hilite_pt:  self._geo_hilite_pt.set_visible(False)
        if self._geo_hilite_crv: self._geo_hilite_crv.set_visible(False)
        if self._geo_hilite_sf:  self._geo_hilite_sf.set_visible(False)
        if self._annot: self._annot.set_visible(False)
        self._geo_hov_tag = None

    def _hov_geo_point(self,x,y):
        if self._gpt_tree is None:
            self._geo_hide_hilite(); return
        dist,idx=self._gpt_tree.query([x,y])
        thr=self._geo_thresh()*2
        if dist<thr:
            ptag,pos=self._geo_pts[idx]
            if self._geo_hov_tag == ('pt', ptag): return  # already shown
            self._geo_hov_tag = ('pt', ptag)
            uid = _uid_label(0, ptag)
            self._geo_hilite_crv.set_visible(False)
            self._geo_hilite_sf.set_visible(False)
            self._geo_hilite_pt.set_offsets([pos])
            self._geo_hilite_pt.set_visible(True)
            self._annot.xy=pos; self._annot.set_text(f"P{uid}\n({pos[0]:.4f},{pos[1]:.4f})"); self._annot.set_visible(True)
            col=C['accent']
            self.info_signal.emit(f"<b style='color:{col}'>Point {uid}</b><br>x={pos[0]:.6f}<br>y={pos[1]:.6f}")
            self.status_signal.emit(f"Point {uid}  ({pos[0]:.4f},{pos[1]:.4f})")
        else:
            self._geo_hide_hilite()

    def _hov_geo_line(self,x,y):
        if not self._geo_crvs:
            self._geo_hide_hilite(); return
        thr=self._geo_thresh(); best_dist,best_i=1e9,-1
        for i,(_,pts) in enumerate(self._geo_crvs):
            d=np.min(np.linalg.norm(pts-np.array([x,y]),axis=1))
            if d<best_dist: best_dist=d; best_i=i
        if best_i>=0 and best_dist<thr*8:
            ctag,pts=self._geo_crvs[best_i]
            if self._geo_hov_tag == ('crv', ctag): return
            self._geo_hov_tag = ('crv', ctag)
            uid = _uid_label(1, ctag)
            self._geo_hilite_pt.set_visible(False)
            self._geo_hilite_sf.set_visible(False)
            self._geo_hilite_crv.set_data(pts[:,0], pts[:,1])
            self._geo_hilite_crv.set_visible(True)
            mid=pts[len(pts)//2]
            self._annot.xy=mid; self._annot.set_text(f"Curve {uid}"); self._annot.set_visible(True)
            col=C['accent3']
            self.info_signal.emit(f"<b style='color:{col}'>Curve {uid}</b>")
            self.status_signal.emit(f"Curve {uid}")
        else:
            self._geo_hide_hilite()

    def _hov_geo_surface(self,x,y):
        tag=self._sf_hit(x,y)
        if tag is None:
            self._geo_hide_hilite(); return
        if self._geo_hov_tag == ('sf', tag): return
        self._geo_hov_tag = ('sf', tag)
        rec=next((r for r in self._geo_sfs if r[0]==tag),None)
        if rec:
            verts,cent,hpath=rec[1],rec[2],rec[3]
            uid = _uid_label(2, tag)
            self._geo_hilite_pt.set_visible(False)
            self._geo_hilite_crv.set_visible(False)
            try:
                self._geo_hilite_sf.set_path(MPath(verts, hpath.codes))
            except Exception:
                self._geo_hilite_sf.set_path(MPath(verts))
            self._geo_hilite_sf.set_visible(True)
            self._annot.xy=cent; self._annot.set_text(f"Surface {uid}"); self._annot.set_visible(True)
            col=C['sel_c']
            self.info_signal.emit(f"<b style='color:{col}'>Surface {uid}</b>")
            self.status_signal.emit(f"Surface {uid}")

# ──────────────────────────────────────────────────────────────────────────────
#  INSPECTOR-APPLY FIELD  (replaces PickField canvas-pick buttons)
# ──────────────────────────────────────────────────────────────────────────────

class InspectorApplyField(QWidget):
    """Entity-ID input field with an 'Apply from Inspector' button.
    Clicking the button reads the Inspector's current selection and fills the
    field with the matching entities' STABLE ledger UIDs — the same numbers
    shown in the '#' column of the geometry tables — not raw gmsh tags.

    This matters: gmsh tags are reassigned/compacted every time the model is
    rebuilt (e.g. after deleting ANY entity elsewhere), so a raw tag typed or
    captured now can silently point at a different entity later. UIDs never
    change for the lifetime of an entity, so a value shown here always means
    the same thing as the matching '#' in the table, no matter what else has
    been deleted in the meantime. (filtered by dim_filter and multi rules)
    dim_filter: 0=points, 1=curves, 2=surfaces, None=any.
    multi: True = accumulate IDs; False = accept exactly one ID.
    """
    def __init__(self, placeholder="e.g. 1", dim_filter=None, multi=False):
        super().__init__()
        self._dim = dim_filter
        self._multi = multi
        lay = QHBoxLayout(self); lay.setContentsMargins(0,0,0,0); lay.setSpacing(4)
        self._edit = QLineEdit(); self._edit.setPlaceholderText(placeholder)
        self._btn = QPushButton("◀ Apply")
        self._btn.setFixedWidth(60)
        self._btn.setToolTip("Apply Inspector selection to this field")
        self._btn.setStyleSheet(
            f"QPushButton{{background:{C['bg3']};border:1.5px solid {C['border_btn']};"
            f"border-radius:4px;color:{C['accent3']};font-weight:bold;font-size:11px;padding:2px;}}"
            f"QPushButton:hover{{background:#1e3a24;border-color:{C['accent3']};}}"
        )
        self._btn.clicked.connect(self._apply_from_inspector)
        lay.addWidget(self._edit, stretch=1)
        lay.addWidget(self._btn)
        # Inspector reference — set by MainWindow after construction
        self._inspector = None

    @property
    def text(self): return self._edit.text()
    def setText(self, t): self._edit.setText(t)

    def _apply_from_inspector(self):
        if self._inspector is None:
            logger.warn("Inspector not connected to this field."); return
        sel = self._inspector.get_selection()
        # Map dim_filter to kind string
        dim_to_kind = {0:"point", 1:"curve", 2:"surface", None:None}
        kind_wanted = dim_to_kind.get(self._dim)
        # Filter selection
        if kind_wanted:
            tags = [tag for kind,tag in sel if kind==kind_wanted]
        else:
            tags = [tag for kind,tag in sel]
        if not tags:
            kind_name = kind_wanted or "entity"
            logger.warn(f"No {kind_name}s in Inspector selection. Switch Inspector to the correct mode and select entities first.")
            return
        # Translate the raw (live, mutable) gmsh tags the Inspector reports
        # into stable ledger UIDs — see class docstring. dim_filter is None
        # for "any dim" fields; resolve each picked tag against its own kind.
        kind_to_dim = {"point":0, "curve":1, "surface":2}
        ids = []
        for kind, t in sel:
            if kind_wanted and kind != kind_wanted:
                continue
            d = self._dim if self._dim is not None else kind_to_dim.get(kind)
            u = ledger.uid_of_tag(d, t) if d is not None else None
            if u is not None:
                ids.append(u)
        if not ids:
            logger.warn("Could not resolve the Inspector selection to model entities.")
            return
        if not self._multi:
            # Single-value mode: only take first id, replace
            if len(ids) > 1:
                logger.warn(f"This field accepts exactly 1 entity; using first of {len(ids)} selected (#{ids[0]}).")
            self._edit.setText(str(ids[0]))
        else:
            # Multi-value mode: accumulate
            current = self._edit.text().strip()
            existing = [x.strip() for x in re.split(r'[\s,;]+', current) if x.strip()]
            for i in ids:
                if str(i) not in existing:
                    existing.append(str(i))
            self._edit.setText(", ".join(existing))

    # Keep PickField-compatible API so link_canvas doesn't break
    def link_canvas(self, canvas): pass
    _canvas = None   # compatibility attribute


# ──────────────────────────────────────────────────────────────────────────────
#  BASE GEO PANEL
# ──────────────────────────────────────────────────────────────────────────────

class InspectorPanel(QWidget):
    hover_mode_changed=Signal(str); view_mode_changed=Signal(str)
    clear_sel_signal=Signal()
    nodes_visible_changed=Signal(bool)
    gauss_visible_changed=Signal(bool)
    selection_used=Signal(list)

    def __init__(self):
        super().__init__(); self.setObjectName("inspector_panel")
        lay=QVBoxLayout(self); lay.setContentsMargins(10,10,10,10); lay.setSpacing(8)
        t=QLabel("🔍  Inspector"); t.setStyleSheet(f"color:{C['text_hi']};font-weight:bold;font-size:13px;"); lay.addWidget(t)
        vg=_section("VIEW"); vrow=QHBoxLayout(); vrow.setSpacing(6)
        self.btn_mesh=QPushButton("⬡  Mesh")
        self.btn_geo=QPushButton("📐  Geometry"); self.btn_geo.setObjectName("view_active")
        self.btn_mesh.clicked.connect(lambda: self._set_view("mesh"))
        self.btn_geo.clicked.connect(lambda: self._set_view("geometry"))
        vrow.addWidget(self.btn_mesh); vrow.addWidget(self.btn_geo); vg.layout().addLayout(vrow); lay.addWidget(vg)
        self.mesh_mode_grp=_section("MESH HOVER MODE")
        mrow=QHBoxLayout(); mrow.setSpacing(6)
        self.btn_node=QPushButton("●  Node"); self.btn_node.setObjectName("mode_active_node")
        self.btn_elem=QPushButton("▦  Element")
        self.btn_node.clicked.connect(lambda: self._set_hover("node"))
        self.btn_elem.clicked.connect(lambda: self._set_hover("element"))
        mrow.addWidget(self.btn_node); mrow.addWidget(self.btn_elem)
        self.mesh_mode_grp.layout().addLayout(mrow); self.mesh_mode_grp.setVisible(False); lay.addWidget(self.mesh_mode_grp)
        self.geo_mode_grp=_section("GEOMETRY SELECT MODE")
        grow=QHBoxLayout(); grow.setSpacing(4)
        self.btn_pt=QPushButton("●  Point"); self.btn_ln=QPushButton("╱  Curve")
        self.btn_sf=QPushButton("▭  Surface"); self.btn_sf.setObjectName("mode_active_sf")
        self.btn_pt.clicked.connect(lambda: self._set_hover("point"))
        self.btn_ln.clicked.connect(lambda: self._set_hover("line"))
        self.btn_sf.clicked.connect(lambda: self._set_hover("surface"))
        grow.addWidget(self.btn_pt); grow.addWidget(self.btn_ln); grow.addWidget(self.btn_sf)
        self.geo_mode_grp.layout().addLayout(grow); lay.addWidget(self.geo_mode_grp)
        ig=_section("HOVERED ENTITY")
        self.info_box=QTextEdit(); self.info_box.setReadOnly(True); self.info_box.setFixedHeight(72)
        self.info_box.setPlaceholderText("Hover over an entity…"); ig.layout().addWidget(self.info_box); lay.addWidget(ig)
        sg=_section("CURRENT SELECTION")
        self.sel_table=QTableWidget(0,2); self.sel_table.setHorizontalHeaderLabels(["Type","#"])
        self.sel_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.sel_table.setFixedHeight(110); self.sel_table.setAlternatingRowColors(True)
        self.sel_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.sel_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        sg.layout().addWidget(self.sel_table)
        brow=QHBoxLayout(); brow.setSpacing(4)
        bc=QPushButton("✕  Clear"); style_btn(bc, "btn_del"); bc.clicked.connect(self.clear_sel_signal)
        brow.addWidget(bc); sg.layout().addLayout(brow); lay.addWidget(sg)
        lay.addWidget(_lbl("Left-click=select · Ctrl+click=multi · Right-drag=box",dim=True))

        # Node visibility toggle (mesh mode)
        vg2=_section("MESH DISPLAY OPTIONS")
        self._show_nodes_btn=QPushButton("●  Nodes: Visible")
        self._show_nodes_btn.setObjectName("mode_active_node")
        self._show_nodes_btn.setCheckable(True); self._show_nodes_btn.setChecked(True)
        self._show_nodes_btn.clicked.connect(self._toggle_nodes)
        vg2.layout().addWidget(self._show_nodes_btn)

        self._show_gauss_btn=QPushButton("✦  Gauss pts: Hidden")
        self._show_gauss_btn.setCheckable(True); self._show_gauss_btn.setChecked(False)
        self._show_gauss_btn.clicked.connect(self._toggle_gauss)
        vg2.layout().addWidget(self._show_gauss_btn)

        vg2.layout().addWidget(_lbl("Hiding nodes speeds up display for large meshes (>10k elements). Selection still works.",dim=True))
        lay.addWidget(vg2)
        st=_section("MESH STATS")
        self.stats=QLabel("No mesh loaded."); self.stats.setWordWrap(True)
        self.stats.setStyleSheet(f"color:{C['text']};font-size:11px;background:{C['bg2']};border-radius:4px;padding:7px;")
        st.layout().addWidget(self.stats); lay.addWidget(st); lay.addStretch()

        # Internal state: current selection as list of (kind, tag) for external use
        self._current_sel: list = []

    def update_info(self,html): self.info_box.setHtml(html)

    def update_selection(self,sel):
        """sel is a list of (kind, tag) tuples from canvas._sel.keys() — tag
        is the LIVE gmsh tag. Displayed as the stable ledger UID (via
        _uid_label) so this table always agrees with the canvas labels,
        hover tooltips, and the Points/Lines/Surfaces tables' '#' column."""
        self._current_sel = list(sel)
        self.sel_table.setRowCount(0)
        kind_to_dim = {"point":0, "curve":1, "surface":2}
        for kind,eid in sel:
            r=self.sel_table.rowCount(); self.sel_table.insertRow(r)
            self.sel_table.setItem(r,0,QTableWidgetItem(kind.capitalize()))
            d = kind_to_dim.get(kind)
            label = _uid_label(d, eid) if d is not None else eid
            self.sel_table.setItem(r,1,QTableWidgetItem(str(label)))

    def get_selection(self):
        """Return current selection as list of (kind, tag)."""
        return list(self._current_sel)

    def update_stats(self,mesh):
        n=len(mesh.nodes); ne=len(mesh.elements); et={}
        for e in mesh.elements: et[e.etype]=et.get(e.etype,0)+1
        self.stats.setText("\n".join([f"Nodes:{n}",f"Elements:{ne}",""]+[f"  {k}:{v}" for k,v in et.items()]))

    def _toggle_nodes(self):
        vis=self._show_nodes_btn.isChecked()
        self._show_nodes_btn.setText("●  Nodes: Visible" if vis else "●  Nodes: Hidden")
        self._show_nodes_btn.setObjectName("mode_active_node" if vis else "")
        self._show_nodes_btn.setStyle(self._show_nodes_btn.style())
        self.nodes_visible_changed.emit(vis)

    def _toggle_gauss(self):
        vis=self._show_gauss_btn.isChecked()
        self._show_gauss_btn.setText("✦  Gauss pts: Visible" if vis else "✦  Gauss pts: Hidden")
        self._show_gauss_btn.setObjectName("mode_active_node" if vis else "")
        self._show_gauss_btn.setStyle(self._show_gauss_btn.style())
        self.gauss_visible_changed.emit(vis)

    def _set_view(self,mode):
        self.mesh_mode_grp.setVisible(mode=="mesh"); self.geo_mode_grp.setVisible(mode=="geometry")
        for b,a in[(self.btn_mesh,mode=="mesh"),(self.btn_geo,mode=="geometry")]:
            b.setObjectName("view_active" if a else ""); b.setStyle(b.style())
        self._set_hover("node" if mode=="mesh" else "surface"); self.view_mode_changed.emit(mode)

    def _set_hover(self,mode):
        for b in[self.btn_node,self.btn_elem,self.btn_pt,self.btn_ln,self.btn_sf]: b.setObjectName(""); b.setStyle(b.style())
        m={"node":(self.btn_node,"mode_active_node"),"element":(self.btn_elem,"mode_active_elem"),
           "point":(self.btn_pt,"mode_active_pt"),"line":(self.btn_ln,"mode_active_ln"),"surface":(self.btn_sf,"mode_active_sf")}
        if mode in m:
            btn,name=m[mode]; btn.setObjectName(name); btn.setStyle(btn.style())
        self.hover_mode_changed.emit(mode)

# ──────────────────────────────────────────────────────────────────────────────
#  CANVAS TOOLBAR WRAPPER
#  Wraps MeshCanvas + NavigationToolbar2QT + background-aware Save button
#  inside a plain QWidget so the Model tab has the same toolbar as the
#  postprocessing tabs.
# ──────────────────────────────────────────────────────────────────────────────

class CanvasToolbarWidget(QWidget):
    """
    Drop-in wrapper for MeshCanvas that adds:
      • NavigationToolbar2QT  (zoom, pan, home, back/forward, coordinates)
      • ⬇ Save… dropdown      (current / white / black / transparent background)

    Usage in MainWindow._build_ui():
        self.canvas = MeshCanvas()
        wrapper = CanvasToolbarWidget(self.canvas)
        self.canvas_tabs.addTab(wrapper, "🗺  Model")

    All MeshCanvas signals (info_signal, status_signal, selection_signal) pass
    through unchanged.  Use `wrapper.canvas` to reach the MeshCanvas.
    """

    def __init__(self, canvas: 'MeshCanvas', parent=None):
        super().__init__(parent)
        self.canvas = canvas

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        # ── toolbar row ────────────────────────────────────────────────────────
        from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
        tb_row = QHBoxLayout()
        tb_row.setContentsMargins(2, 2, 2, 2)
        tb_row.setSpacing(2)

        nav = NavigationToolbar2QT(canvas, None)
        nav.setStyleSheet(
            f"QToolBar{{background:{C['bg1']};border:none;spacing:1px;}}"
            f"QToolButton{{background:{C['bg2']};border:1px solid {C['border']};"
            f"  border-radius:3px;padding:2px;color:{C['text']};min-width:22px;}}"
            f"QToolButton:hover{{background:{C['bg3']};}}"
            f"QToolButton:checked{{background:{C['bg3']};border-color:{C['accent3']};}}"
        )
        tb_row.addWidget(nav)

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
        from .panels_postproc import SAVE_BACKGROUNDS
        for label, bg in SAVE_BACKGROUNDS:
            act = m.addAction(label)
            act.triggered.connect(lambda _=False, b=bg: self._save_canvas(b))
        save_btn.setMenu(m)
        tb_row.addWidget(save_btn)
        tb_row.addStretch()

        lay.addLayout(tb_row)
        lay.addWidget(canvas, stretch=1)

    # ── save ──────────────────────────────────────────────────────────────────
    def _save_canvas(self, bg):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Figure", "",
            "PNG (*.png);;PDF (*.pdf);;SVG (*.svg);;All Files (*)")
        if not path:
            return
        from .panels_postproc import save_figure
        try:
            save_figure(self.canvas.fig, path, bg,
                        hide=[getattr(self.canvas, "_annot", None)])
        finally:
            self.canvas.draw_idle()