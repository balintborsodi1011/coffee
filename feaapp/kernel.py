"""
kernel.py — OpenCASCADE geometry kernel, mesh data structures, import utilities.
"""
import math, re
from collections import defaultdict
from typing import Optional, List, Dict, Tuple
import numpy as np
import gmsh
from .app_globals import C, _eval_param
from .data_model import (logger, param_store, ledger, HistoryEntry, named_sel_store,
    UNIT_CATEGORIES, UNIT_LOOKUP, LENGTH_UNITS, ANGLE_UNITS)

class OCCKernel:
    def __init__(self):
        self.changed = None   # instance-level; set by MainWindow so it survives reassignment
        gmsh.initialize(); gmsh.option.setNumber("General.Verbosity",0); gmsh.model.add("cad")

    def reset_inplace(self):
        """Wipe the gmsh model without creating a new OCCKernel instance.
        Preserves self.changed so callers don't need to re-wire the callback."""
        try:
            ents = gmsh.model.getEntities()
            if ents: gmsh.model.occ.remove(ents, recursive=True)
            self._sync()
            self._tess_pts = {}
        except Exception as e:
            logger.error(f"reset_inplace: {e}")

    def _sync(self): gmsh.model.occ.synchronize()
    def _notify(self):
        self._rebuild_tess()   # always refresh tessellation cache before redraw
        if callable(self.changed): self.changed()
    def _rec(self,e): ledger.record(e); self._notify()

    def all_points(self):
        """All 0D entities in the model."""
        return [t for _,t in gmsh.model.getEntities(0)]

    def free_points(self):
        """Points not referenced by any curve boundary (for backward compat)."""
        return self.all_points()  # show ALL points; filtering was causing confusion

    def all_curves(self): return [t for _,t in gmsh.model.getEntities(1)]
    def all_surfaces(self): return [t for _,t in gmsh.model.getEntities(2)]

    def point_coords(self,tag):
        try: return np.array(gmsh.model.getValue(0,tag,[])[:2])
        except: return np.zeros(2)

    # ── Display tessellation ───────────────────────────────────────────────
    # We generate a coarse 1-D mesh to get robust curve tessellation points.
    # This is stored in _tess_pts: {ctag: Nx2 array} and rebuilt on demand.
    _tess_pts: dict = {}

    def _rebuild_tess(self):
        """Cache curve tessellation points for drawing.

        Sampled PER-CURVE via the curve's own parametrization, each wrapped
        in its own try/except — rather than the old approach of a single
        shared gmsh.model.mesh.generate(1) call for the WHOLE model. That
        shared call meshes every curve in the model at once: one degenerate
        or collapsed edge (very common right after a boolean op — OCC often
        leaves tiny/near-zero-length edges from tolerancing) made the single
        generate(1) call throw, which silently emptied _tess_pts for every
        curve in the model, not just the offending one. That was the actual
        cause of curves intermittently going invisible after booleans.
        Sampling per-curve means a bad curve only loses its own tessellation
        (and gets a warning logged), everything else keeps drawing normally."""
        self._tess_pts = {}
        curves = self.all_curves()
        if not curves:
            return
        try:
            xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(-1, -1)
            diag = max(xmax - xmin, ymax - ymin, 0.01)
        except:
            diag = 1.0
        n_pts = 60  # divisions per curve — plenty smooth for circles/arcs

        for ctag in curves:
            try:
                lo, hi = gmsh.model.getParametrizationBounds(1, ctag)
                # getParametrizationBounds returns 1-element numpy arrays,
                # not scalars — feeding those straight into np.linspace/
                # getValue produces nested-array parameter values that gmsh's
                # SWIG binding rejects ("Invalid data for input vector of
                # doubles") for EVERY sample point. Must coerce to float first.
                lo = float(lo[0]) if hasattr(lo, '__len__') else float(lo)
                hi = float(hi[0]) if hasattr(hi, '__len__') else float(hi)
                if lo == hi:
                    logger.warn(f"tessellation: curve {ctag} has degenerate parametrization — skipped.")
                    continue
                ts = np.linspace(lo, hi, n_pts)
                pts = np.array([gmsh.model.getValue(1, ctag, [float(t)])[:2] for t in ts])
                if len(pts) >= 2:
                    self._tess_pts[ctag] = pts
                else:
                    logger.warn(f"tessellation: curve {ctag} produced too few points — skipped.")
            except Exception as ex:
                logger.warn(f"tessellation: curve {ctag} failed ({ex}).")

    def curve_pts(self, ctag, n=None):
        """Return Nx2 array of points along curve ctag."""
        if ctag in self._tess_pts:
            return self._tess_pts[ctag]
        # Fallback: parametric sampling (curve wasn't tessellated in the
        # last _rebuild_tess pass, e.g. it's brand new since then)
        try:
            lo, hi = gmsh.model.getParametrizationBounds(1, ctag)
            # getParametrizationBounds returns 1-element numpy arrays, not
            # scalars — must coerce before np.linspace/getValue or every
            # sample point silently fails (see _rebuild_tess for details).
            lo = float(lo[0]) if hasattr(lo, '__len__') else float(lo)
            hi = float(hi[0]) if hasattr(hi, '__len__') else float(hi)
            if lo == hi:
                logger.warn(f"curve_pts: curve {ctag} has degenerate parametrization.")
                return np.zeros((0, 2))
            ts = np.linspace(lo, hi, 60)
            pts = np.array([gmsh.model.getValue(1, ctag, [float(t)])[:2] for t in ts])
            return pts
        except Exception as ex:
            logger.warn(f"curve_pts: curve {ctag} failed ({ex}).")
            return np.zeros((0, 2))

    def surface_rings(self, stag):
        """Return (outer_pts_array, [hole_pts_arrays]) for surface stag.
        Uses tessellation-cached curve points for reliability."""
        try:
            bnd = gmsh.model.getBoundary([(2, stag)], oriented=True, combined=False)
        except Exception as e:
            logger.warn(f"getBoundary S{stag}: {e}")
            return None, []
        if not bnd:
            return None, []

        seg_pts = []
        for _, signed_c in bnd:
            ctag = abs(signed_c)
            pts = self.curve_pts(ctag)
            if len(pts) < 2:
                continue
            if signed_c < 0:
                pts = pts[::-1]
            seg_pts.append(pts)

        if not seg_pts:
            return None, []

        rings = self._chain_to_rings(seg_pts)

        def signed_area(pts):
            if len(pts) < 3: return 0.0
            x, y = pts[:, 0], pts[:, 1]
            return 0.5 * float(np.sum(x[:-1]*y[1:] - x[1:]*y[:-1]))

        rings_a = [(r, signed_area(r)) for r in rings]
        rings_a.sort(key=lambda x: abs(x[1]), reverse=True)
        outer = rings_a[0][0] if rings_a else None
        holes = [r for r, _ in rings_a[1:]]
        return outer, holes

    def _chain_to_rings(self, segs):
        used = [False]*len(segs); rings = []
        while not all(used):
            si = next(i for i, u in enumerate(used) if not u)
            used[si] = True; ring = list(segs[si]); cur = ring[-1]; changed = True
            while changed:
                changed = False
                for j, pts in enumerate(segs):
                    if used[j]: continue
                    if np.linalg.norm(pts[0] - cur) < 1e-4:
                        ring.extend(pts[1:]); cur = ring[-1]; used[j] = True; changed = True; break
                    elif np.linalg.norm(pts[-1] - cur) < 1e-4:
                        ring.extend(pts[::-1][1:]); cur = ring[-1]; used[j] = True; changed = True; break
            rings.append(np.array(ring))
        return rings

    # ── 0D ────────────────────────────────────────────────────────────────
    def _boundary_walk(self, top_dts):
        """Return (curves, points) — ordered lists of the boundary sub-entities
        of the given top-level dimtags (a surface's edges, then those edges'
        endpoints; or a curve's own endpoints), NOT including the top-level
        entities themselves. Uses the same deterministic OCC traversal at
        both creation time and rebuild time so ordering stays consistent
        (required so rebuild can re-associate freshly-recreated tags with
        the correct child ledger entry, positionally)."""
        curves = []
        for d, t in top_dts:
            if d != 2: continue
            try:
                for cd, ct in gmsh.model.getBoundary([(2, t)], combined=False, oriented=False, recursive=False):
                    if (cd, ct) not in curves: curves.append((cd, ct))
            except Exception:
                pass
        points, seen_pts = [], set()
        for cd, ct in curves:
            try:
                for pd, pt in gmsh.model.getBoundary([(cd, ct)], combined=False, oriented=False, recursive=False):
                    if (pd, pt) not in seen_pts:
                        seen_pts.add((pd, pt)); points.append((pd, pt))
            except Exception:
                pass
        for d, t in top_dts:
            if d != 1: continue
            try:
                for pd, pt in gmsh.model.getBoundary([(1, t)], combined=False, oriented=False, recursive=False):
                    if (pd, pt) not in seen_pts:
                        seen_pts.add((pd, pt)); points.append((pd, pt))
            except Exception:
                pass
        return curves, points

    def _register_children(self, owner_uid, owner_label, top_dts):
        """Create ONE ledger entry per boundary sub-entity of a just-created
        composite shape (rectangle/disk/circle-arc/boolean result/copy),
        each getting its OWN unique, permanent UID.

        Earlier this folded every sub-entity into the PARENT's single UID —
        which meant every point/curve of e.g. a boolean result showed the
        SAME id, made them indistinguishable from each other, and collided
        with unrelated entities elsewhere (Named Selections, etc). Giving
        each one its own row/UID here fixes that: they're individually
        addressable, same as any point/line you created explicitly.

        These are still fundamentally owned by the parent op though — you
        can't detach one edge from a CAD primitive without rebuilding it —
        so params.owner_uid marks that relationship, and
        HistoryLedger.dependents_of() treats owner+children as one atomic
        deletion group (delete any one of them, the whole group goes)."""
        curves, points = self._boundary_walk(top_dts)
        for i, (cd, ct) in enumerate(curves):
            ledger.record(HistoryEntry("line", f"{owner_label} edge", [], [(cd, ct)],
                dict(owner_uid=owner_uid, owner_idx=i, derived=True)))
        for i, (pd, pt) in enumerate(points):
            ledger.record(HistoryEntry("point", f"{owner_label} vertex", [], [(pd, pt)],
                dict(owner_uid=owner_uid, owner_idx=i, derived=True)))

    def _reassoc_children(self, owner_uid, new_top_dts, children_by_owner):
        """Rebuild-time counterpart to _register_children: after an owner
        entry (rect/disk/boolean/copy) has been replayed and has fresh live
        tags, re-walk its boundary the SAME way and reassign each freshly
        rebuilt sub-entity tag to the correct existing child ledger entry
        (matched by owner_idx, per kind) — so the child keeps its OWN UID
        forever, it just gets pointed at wherever that entity landed this
        time."""
        kids = children_by_owner.get(owner_uid)
        if not kids: return
        curves, points = self._boundary_walk(new_top_dts)
        line_kids  = sorted((k for k in kids if k.kind == 'line'),  key=lambda k: k.params.get('owner_idx', 0))
        point_kids = sorted((k for k in kids if k.kind == 'point'), key=lambda k: k.params.get('owner_idx', 0))
        if len(line_kids) != len(curves) or len(point_kids) != len(points):
            logger.warn(f"rebuild: owner #{owner_uid} topology changed "
                        f"({len(curves)} edges/{len(points)} verts now vs "
                        f"{len(line_kids)}/{len(point_kids)} tracked) — some derived IDs may be stale.")
        for k, dt in zip(line_kids, curves): k.outputs = [dt]
        for k, dt in zip(point_kids, points): k.outputs = [dt]

    def _register_extra_pieces(self, owner_uid, owner_label, out_dts):
        """A boolean op (fragment especially, but any of them given disjoint
        inputs) or a copy-transform of several selected entities at once can
        legitimately produce MORE THAN ONE resulting top-level entity from a
        single command. The op's own ledger entry keeps exactly the FIRST
        one (out_dts[0]) as its output; every additional one is registered
        here as its own entry — own UID, own row in its geometry table,
        independently selectable for Named Selections / material assignment
        / meshing — instead of all of them sharing the operation's single
        UID. That sharing was flat-out wrong for fragment in particular:
        the entire point of a fragment is to split geometry into pieces you
        can address independently, so uid_of_tag() calling every piece
        "the same entity" (matching whichever entry it happened to hit
        first) was more than a display glitch. Still owner_uid-linked to
        the operation, same as a boundary point/edge, so deleting the
        operation deletes every piece with it."""
        for i, dt in enumerate(out_dts[1:]):
            dim = dt[0]
            kind = {0: 'point', 1: 'line', 2: 'surface'}.get(dim, 'surface')
            ledger.record(HistoryEntry(kind, f"{owner_label} piece", [], [dt],
                dict(owner_uid=owner_uid, owner_idx=i, derived=True)))

    def _reassoc_extra_pieces(self, owner_uid, new_out_dts, children_by_owner):
        """Rebuild-time counterpart to _register_extra_pieces: re-point each
        previously-registered extra-piece child at wherever its entity
        landed this time, matched by owner_idx — same convention as
        _reassoc_children for boundary points/edges."""
        kids = children_by_owner.get(owner_uid)
        if not kids: return
        piece_kids = sorted(
            (k for k in kids if k.params.get('derived') and k.params.get('owner_idx') is not None
             and k.label.endswith(' piece')),
            key=lambda k: k.params.get('owner_idx', 0))
        extra = new_out_dts[1:]
        if len(piece_kids) != len(extra):
            logger.warn(f"rebuild: owner #{owner_uid} now produces {len(extra)} extra "
                        f"piece(s) vs {len(piece_kids)} tracked — some derived piece IDs may be stale.")
        for k, dt in zip(piece_kids, extra): k.outputs = [dt]

    def _consumers_of(self, uid):
        """UIDs of entries that are currently LIVE (non-empty .outputs) and
        list `uid` in their own input_uids — i.e. entities that still, right
        now, depend on entity #uid to exist. Used by _invalidate_consumed to
        decide whether an upstream point/curve has been fully orphaned."""
        return [e.uid for e in ledger.all() if e.outputs and uid in e.input_uids]

    def _invalidate_consumed(self, uids):
        """Clear .outputs on entries whose entities were just consumed by a
        boolean op (rm_obj/rm_tool), on their full owner-group of derived
        children, AND on any upstream input entity left with no remaining
        live consumer.

        Consumed entries stay in the ledger forever (so deleting the boolean
        can restore its inputs) but their entity no longer exists. Left
        alone, their STALE .outputs kept claiming the old tag number — and
        since gmsh immediately recycles a freed tag for whatever's created
        next, a totally different, brand-new entity would often land on
        that exact same tag. uid_of_tag() then had two entries claiming one
        live tag and always returned the older (stale) one — which is
        exactly what caused selecting e.g. P33 to highlight P4 on the
        canvas, or a curve to register in Named Selections under the wrong
        number. Clearing the stale entries' .outputs the moment they're
        consumed means only the real, current owner ever matches.

        The owner_uid walk alone only catches the boundary sub-entities that
        rect/disk/circle/ellipse/boolean/copy register for THEMSELVES (see
        _register_children) — it says nothing about a plain surface built
        from manually-created add_point()/add_line() entries. Those points
        and lines are recorded as the surface's input_uids, not as its
        owner_uid children, so a boolean consuming that surface (e.g.
        unioning a hand-built triangle with a disk) left P1/P2/P3/C1/C2/C3
        with stale .outputs forever — exactly the bug where a brand-new
        fused corner vertex ended up mislabeled with an old point's id
        everywhere (canvas, Inspector, Named Selections). Fixed by cascading
        upstream through input_uids: once an entity has zero remaining live
        consumers, IT is fully consumed too, so its own inputs get the same
        check, recursively — but only when nothing still legitimately uses
        it (e.g. an edge shared with another surface that survives the
        boolean is correctly left alone)."""
        if not uids: return
        queue = list(uids)
        seen = set()
        touched = False
        while queue:
            u = queue.pop()
            if u in seen: continue
            seen.add(u)
            e = ledger.entry_by_uid(u)
            if e is None: continue
            e.outputs = []
            touched = True
            for ce in ledger.all():
                if ce.params.get('owner_uid') == u and ce.uid not in seen:
                    queue.append(ce.uid)
            for iu in e.input_uids:
                if iu not in seen and not self._consumers_of(iu):
                    queue.append(iu)
        # Mutating .outputs in place is invisible to the UI unless something
        # tells it to re-read the ledger: HistoryLedger.record()/remove_
        # entries()/clear() all fire ledger.ledger_changed() themselves, but
        # this method only ever mutates EXISTING entries, so without an
        # explicit notification here the Point/Line/Surface tables kept
        # showing whatever they last rendered — usually the snapshot from
        # the ledger.record() call for the boolean's own new entry, which
        # happens BEFORE this invalidation runs. That's what caused
        # "consumed" rows (the original construction points/lines/surfaces)
        # to stay looking fully live until some unrelated, later ledger
        # change happened to force a fresh repaint.
        if touched and callable(ledger.ledger_changed):
            ledger.ledger_changed()

    def add_point(self,x,y,z=0.0,_exprs=None):
        try:
            tag=gmsh.model.occ.addPoint(x,y,0.0); self._sync()
            p=dict(x=x,y=y)
            if _exprs: p['_exprs']=_exprs
            ledger.record(HistoryEntry("point",f"P({x:.3f},{y:.3f})",[],[(0,tag)],p))
            logger.info(f"Point {tag}  ({x:.4f},{y:.4f})"); self._notify(); return tag
        except Exception as e: logger.error(f"add_point: {e}"); return None

    # ── 1D ────────────────────────────────────────────────────────────────
    def add_line(self,p1_uid,p2_uid):
        """p1_uid/p2_uid are stable point UIDs — the same numbers shown in the
        Points table's '#' column — NOT raw gmsh tags. Tags are resolved to
        whatever is live right now, so this is correct even if an unrelated
        deletion elsewhere in the model has since renumbered gmsh's tags."""
        try:
            p1_tag = ledger.tag_of(p1_uid, dim=0)
            p2_tag = ledger.tag_of(p2_uid, dim=0)
            if p1_tag is None or p2_tag is None:
                bad = p1_uid if p1_tag is None else p2_uid
                logger.error(f"add_line: point #{bad} does not exist.")
                return None
            tag=gmsh.model.occ.addLine(p1_tag,p2_tag); self._sync()
            ledger.record(HistoryEntry("line",f"Line P{p1_uid}→P{p2_uid}",
                [(0,p1_tag),(0,p2_tag)],[(1,tag)],
                dict(p1_uid=p1_uid,p2_uid=p2_uid),
                input_uids=[p1_uid,p2_uid]))
            logger.info(f"Line {tag}  (P{p1_uid}\u2192P{p2_uid})"); self._notify(); return tag
        except Exception as e: logger.error(f"add_line: {e}"); return None

    def add_circle(self,cx,cy,r,_exprs=None):
        try:
            tag=gmsh.model.occ.addCircle(cx,cy,0.0,r); self._sync()
            p=dict(cx=cx,cy=cy,r=r)
            if _exprs: p['_exprs']=_exprs
            ent = HistoryEntry("circle",f"Circle r={r:.3f}@({cx:.2f},{cy:.2f})",[],[(1,tag)],p)
            ledger.record(ent)
            self._register_children(ent.uid, "Circle", [(1,tag)])
            logger.info(f"Circle {tag}  r={r:.4f}"); self._notify(); return tag
        except Exception as e: logger.error(f"add_circle: {e}"); return None

    def add_ellipse(self,cx,cy,a,b,angle=0.0,angle1=0.0,angle2=2*math.pi,_exprs=None):
        """Add ellipse or elliptic arc.
        `angle` (axis rotation) is not directly supported by gmsh's addEllipse as a
        scalar — it is silently ignored here; full axis rotation would require xAxis/zAxis
        vectors.  angle1/angle2 are the arc start/end angles in radians.
        """
        try:
            full = abs(angle2-angle1 - 2*math.pi) < 1e-9
            if abs(a-b)<1e-9 and full:
                tag=gmsh.model.occ.addCircle(cx,cy,0.0,a,-1,0.0,2*math.pi)
                kind='circle'
            else:
                # gmsh signature: addEllipse(x,y,z,a,b,tag=-1,angle1=0,angle2=2π,zAxis=[],xAxis=[])
                # Pass angle1/angle2 as keyword args to avoid positional slot confusion.
                tag=gmsh.model.occ.addEllipse(cx,cy,0.0,a,b,-1,angle1,angle2)
                kind='ellipse'
            self._sync()
            p=dict(cx=cx,cy=cy,a=a,b=b,angle=angle,angle1=angle1,angle2=angle2)
            if _exprs: p['_exprs']=_exprs
            ent = HistoryEntry(kind,f"{'Circle' if kind=='circle' else 'Ellipse/Arc'} a={a:.3f} b={b:.3f}",[],[(1,tag)],p)
            ledger.record(ent)
            self._register_children(ent.uid, "Ellipse/Arc" if kind=='ellipse' else "Circle", [(1,tag)])
            logger.info(f"Ellipse/Arc {tag}"); self._notify(); return tag
        except Exception as e: logger.error(f"add_ellipse: {e}"); return None

    # ── 2D ────────────────────────────────────────────────────────────────
    def add_surface_from_curves(self,curve_uids):
        """curve_uids are stable curve UIDs (the Lines/Circles/Ellipses table's
        '#' column), NOT raw gmsh tags — see add_line for why that matters."""
        try:
            curve_tags = []
            for u in curve_uids:
                t = ledger.tag_of(u, dim=1)
                if t is None:
                    logger.error(f"add_surface: curve #{u} does not exist.")
                    return None
                curve_tags.append(t)
            cl=gmsh.model.occ.addCurveLoop(curve_tags); tag=gmsh.model.occ.addPlaneSurface([cl]); self._sync()
            # Normalize face orientation. addRectangle/addDisk are OCC
            # primitives that always come out with the same (+Z) face
            # normal, but a curve loop's winding — and therefore its face
            # normal — depends entirely on which order/direction the
            # underlying curves happen to chain in, which is effectively
            # arbitrary for a loop the user assembled by multi-selecting
            # curves in the Inspector. A -Z face sitting exactly where a +Z
            # face would be looks IDENTICAL on this app's flat top-down
            # canvas, so there's no visual sign anything is off — but OCC's
            # boolean fuse will not merge two faces of opposite orientation
            # into one, even when they share an exact edge with zero area
            # overlap: it just hands back both faces, individually trimmed
            # and de-duplicated along the shared edge, as if nothing had
            # been asked to merge. That is exactly what made Union look like
            # a no-op for "rectangle ∪ curve-loop surface": the operation
            # ran, new tags got allocated, the shared edge/points were
            # correctly deduplicated — the two faces just never actually
            # became one. Rebuilding the loop with every curve direction
            # reversed (via negated tags — reordering the tag list alone
            # does NOT change the winding gmsh computes) when the normal
            # comes out backwards keeps every 2D surface in this app on the
            # same convention, so a later union with anything else always
            # fuses into a single face as expected.
            try:
                nrm = gmsh.model.getNormal(tag, [0.5, 0.5])
                if nrm[2] < 0:
                    gmsh.model.occ.remove([(2, tag)], recursive=False)
                    self._sync()
                    cl = gmsh.model.occ.addCurveLoop([-t for t in reversed(curve_tags)])
                    tag = gmsh.model.occ.addPlaneSurface([cl])
                    self._sync()
            except Exception as ex:
                logger.warn(f"add_surface: could not verify/normalize face orientation ({ex}).")
            ledger.record(HistoryEntry("surface",f"Surface from curves {list(curve_uids)}",
                [(1,t) for t in curve_tags],[(2,tag)],
                dict(curves_uid=list(curve_uids)),
                input_uids=list(curve_uids)))
            logger.info(f"Surface {tag}"); self._notify(); return tag
        except Exception as e: logger.error(f"add_surface: {e}"); return None


    def add_disk(self,cx,cy,rx,ry=None,_exprs=None):
        if ry is None: ry=rx
        try:
            tag=gmsh.model.occ.addDisk(cx,cy,0.0,rx,ry); self._sync()
            p=dict(cx=cx,cy=cy,rx=rx,ry=ry)
            if _exprs: p['_exprs']=_exprs
            ent = HistoryEntry("disk",f"Disk rx={rx:.3f} ry={ry:.3f}@({cx:.2f},{cy:.2f})",[],[(2,tag)],p)
            ledger.record(ent)
            self._register_children(ent.uid, "Disk", [(2,tag)])
            logger.info(f"Disk {tag}"); self._notify(); return tag
        except Exception as e: logger.error(f"add_disk: {e}"); return None

    def add_rectangle(self,x,y,w,h,z=0.0,r=0.0,_exprs=None):
        try:
            tag=gmsh.model.occ.addRectangle(x,y,0.0,w,h,-1,r); self._sync()
            p=dict(x=x,y=y,w=w,h=h,r=r)
            if _exprs: p['_exprs']=_exprs
            ent = HistoryEntry("rect",f"Rect {w:.2f}x{h:.2f}@({x:.2f},{y:.2f})",[],[(2,tag)],p)
            ledger.record(ent)
            self._register_children(ent.uid, "Rect", [(2,tag)])
            logger.info(f"Rectangle {tag}"); self._notify(); return tag
        except Exception as e: logger.error(f"add_rect: {e}"); return None

    # ── Boolean ───────────────────────────────────────────────────────────
    @staticmethod
    def _parse_dt(s,dim=2):
        nums=[int(x) for x in re.split(r'[\s,;]+',s.strip()) if x]
        return [(dim,n) for n in nums]

    def _export_brep_str(self, dimtags):
        """Export given dimtags to a temporary BREP string for undo snapshots."""
        import tempfile, os
        if not dimtags: return None
        try:
            with tempfile.NamedTemporaryFile(suffix='.brep', delete=False) as f:
                fname = f.name
            gmsh.model.occ.exportShapes(dimtags, fname, "brep")
            with open(fname, 'r') as f:
                data = f.read()
            os.unlink(fname)
            return data
        except:
            return None

    def _import_brep_str(self, brep_data):
        """Import a BREP string back into OCC, return list of new (dim,tag)."""
        import tempfile, os
        if not brep_data: return []
        try:
            with tempfile.NamedTemporaryFile(suffix='.brep', delete=False, mode='w') as f:
                f.write(brep_data); fname = f.name
            out = gmsh.model.occ.importShapes(fname)
            os.unlink(fname)
            return list(out)
        except:
            return []

    def boolean_op(self, op, obj_str, tool_str, rm_obj=True, rm_tool=True):
        try:
            objs = self._parse_dt(obj_str); tools = self._parse_dt(tool_str)
            snap_obj  = self._export_brep_str(objs)  if rm_obj  else None
            snap_tool = self._export_brep_str(tools) if rm_tool else None
            fn = {"union":    gmsh.model.occ.fuse,
                  "intersect":gmsh.model.occ.intersect,
                  "difference":gmsh.model.occ.cut,
                  "fragment": gmsh.model.occ.fragment}[op]
            out, _ = fn(objs, tools, removeObject=rm_obj, removeTool=rm_tool)
            self._sync()
            out_dts = list(set(out))
            inp = (objs if rm_obj else []) + (tools if rm_tool else [])
            ot = [t for _,t in objs]; tt = [t for _,t in tools]
            # Record which ledger entries produced the object/tool inputs so
            # rebuild can resolve them by STABLE UID, not raw gmsh tag.
            # Storing raw tags here (as the old code did via objs=ot,
            # tools=tt) breaks on the SECOND+ rebuild: gmsh restarts tag
            # numbering from 1 every time rebuild_from_ledger wipes the
            # model, so a frozen tag captured once at command time will
            # eventually collide with a different, unrelated entity — the
            # boolean then silently fuses/cuts/consumes the WRONG surface,
            # which is what was deleting construction points and causing
            # gmsh tag numbers to appear "reused" for a different entity.
            obj_uids  = ledger.producers_of(objs)
            tool_uids = ledger.producers_of(tools)
            ent = HistoryEntry(op,
                f"{op.capitalize()} {ot}∘{tt}→{[t for _,t in out_dts]}",
                inp, out_dts[:1],
                dict(op=op, obj_uids=obj_uids, tool_uids=tool_uids,
                     rm_obj=rm_obj, rm_tool=rm_tool,
                     snap_obj=snap_obj, snap_tool=snap_tool,
                     obj_dim=2, tool_dim=2),
                input_uids=obj_uids + tool_uids)
            ledger.record(ent)
            # Each resulting surface's boundary edges/points get their OWN
            # unique UID (see _register_children) — NOT the boolean's UID.
            # Merging them all under one shared id used to make every edge
            # and vertex of the result show the SAME number, indistinguishable
            # from each other and colliding with unrelated entities elsewhere
            # (Named Selections etc) — exactly the "duplicate IDs" problem.
            self._register_children(ent.uid, op.capitalize(), out_dts)
            # A fragment (or any boolean given disjoint inputs) can produce
            # SEVERAL resulting surfaces from one command — those also each
            # need their own UID, not just their boundary sub-entities (see
            # _register_extra_pieces).
            self._register_extra_pieces(ent.uid, op.capitalize(), out_dts)
            if rm_obj:  self._invalidate_consumed(obj_uids)
            if rm_tool: self._invalidate_consumed(tool_uids)
            logger.info(f"Boolean {op} → {[t for _,t in out_dts]}")
            self._notify(); return out_dts
        except Exception as e:
            logger.error(f"Bool {op}: {e}"); return []

    # ── Rebuild from ledger (canonical re-execution) ───────────────────────
    def rebuild_from_ledger(self, entries):
        """Clear gmsh and replay every entry in `entries` (ordered by uid).
        Updates each entry's .outputs (and .inputs for consumed shapes) in place
        so the ledger stays consistent with the live model.

        Tag-mapping strategy: gmsh resets tag counters when we clear, so fresh
        primitives get the same tags as before.  For booleans the OCC kernel
        re-assigns output tags based on topology; we record whatever tags come
        back and store them.

        We maintain a `tag_map: dict[(dim,old_tag) -> (dim,new_tag)]` that is
        updated after every step so downstream entries can look up new tags for
        entities that were produced earlier.
        """
        try:
            # 1. Wipe the model
            ents = gmsh.model.getEntities()
            if ents:
                try: gmsh.model.occ.remove(ents, recursive=True)
                except: pass
            self._sync()
            self._tess_pts = {}
        except Exception as ex:
            logger.error(f"rebuild_from_ledger wipe: {ex}")

        tag_map: Dict[Tuple[int,int], Tuple[int,int]] = {}

        def remap(dimtags):
            """Apply tag_map to a list of (dim,tag) pairs."""
            return [tag_map.get(dt, dt) for dt in dimtags]

        def remap_tags(dim, tags):
            return [tag_map.get((dim,t), (dim,t))[1] for t in tags]

        # Derived child entries (individual boundary points/edges of a
        # rect/disk/boolean/copy — see _register_children) don't get replayed
        # independently: they have no x/y or p1_uid/p2_uid of their own, they
        # only exist as a byproduct of their owner. Their .outputs get set by
        # _reassoc_children right after the owner entry is processed below.
        children_by_owner: Dict[int, list] = {}
        for ce in entries:
            ow = ce.params.get('owner_uid')
            if ow is not None:
                children_by_owner.setdefault(ow, []).append(ce)

        for e in sorted(entries, key=lambda x: x.uid):
            kind = e.kind; p = e.params
            if p.get('derived'):
                continue  # handled by its owner's _reassoc_children call below
            old_outputs = list(e.outputs)
            new_outputs = []
            # Re-evaluate any stored expression strings against current param values
            _exprs = p.get('_exprs', {})
            def _reval(key, default):
                """Re-evaluate a param expression stored in _exprs, or fall back to stored numeric."""
                expr_str = _exprs.get(key)
                if expr_str:
                    v = param_store.eval_expr(expr_str)
                    if v is not None: return v
                return p.get(key, default)
            try:
                if kind == 'point':
                    tag = gmsh.model.occ.addPoint(_reval('x',0), _reval('y',0), 0.0)
                    self._sync()
                    new_outputs = [(0, tag)]

                elif kind == 'line':
                    if 'p1_uid' in p:
                        # UID-based reference (current format): resolve via the
                        # ledger directly. Since entries are replayed in uid
                        # order and each entry's .outputs is updated in place
                        # as we go, this always sees the freshly-rebuilt tag
                        # of the point — no separate tag_map bookkeeping needed.
                        p1 = ledger.tag_of(p['p1_uid'], dim=0)
                        p2 = ledger.tag_of(p['p2_uid'], dim=0)
                    else:
                        # Legacy entries saved before UID-based refs existed.
                        p1 = tag_map.get((0, p['p1']), (0, p['p1']))[1]
                        p2 = tag_map.get((0, p['p2']), (0, p['p2']))[1]
                    if p1 is None or p2 is None:
                        logger.error(f"rebuild: line #{e.uid} references a missing point — skipped.")
                        continue
                    tag = gmsh.model.occ.addLine(p1, p2)
                    self._sync()
                    new_outputs = [(1, tag)]

                elif kind == 'circle':
                    tag = gmsh.model.occ.addCircle(_reval('cx',0), _reval('cy',0), 0.0, _reval('r',1))
                    self._sync()
                    new_outputs = [(1, tag)]
                    self._reassoc_children(e.uid, new_outputs, children_by_owner)

                elif kind == 'ellipse':
                    a1=p.get('angle1',0.0); a2=p.get('angle2',2*math.pi)
                    tag = gmsh.model.occ.addEllipse(_reval('cx',0), _reval('cy',0), 0.0,
                        _reval('a',2), _reval('b',1), -1, p.get('angle', 0.0), a1, a2)
                    self._sync()
                    new_outputs = [(1, tag)]
                    self._reassoc_children(e.uid, new_outputs, children_by_owner)

                elif kind == 'disk':
                    tag = gmsh.model.occ.addDisk(_reval('cx',0), _reval('cy',0), 0.0, _reval('rx',1), _reval('ry',1))
                    self._sync()
                    new_outputs = [(2, tag)]
                    self._reassoc_children(e.uid, new_outputs, children_by_owner)

                elif kind == 'rect':
                    tag = gmsh.model.occ.addRectangle(_reval('x',0), _reval('y',0), 0.0, _reval('w',1), _reval('h',1), -1, _reval('r',0))
                    self._sync()
                    new_outputs = [(2, tag)]
                    self._reassoc_children(e.uid, new_outputs, children_by_owner)

                elif kind == 'surface':
                    if 'curves_uid' in p:
                        new_curve_tags = []
                        missing_uid = None
                        for u in p['curves_uid']:
                            t = ledger.tag_of(u, dim=1)
                            if t is None:
                                missing_uid = u; break
                            new_curve_tags.append(t)
                        if missing_uid is not None:
                            logger.error(f"rebuild: surface #{e.uid} references missing curve #{missing_uid} — skipped.")
                            continue
                    else:
                        # Legacy entries — curves may have been remapped via tag_map.
                        new_curve_tags = remap_tags(1, p['curves'])
                    cl = gmsh.model.occ.addCurveLoop(new_curve_tags)
                    tag = gmsh.model.occ.addPlaneSurface([cl])
                    self._sync()
                    new_outputs = [(2, tag)]

                elif kind in ('union', 'intersect', 'difference', 'fragment'):
                    obj_dim = p.get('obj_dim', 2)
                    tool_dim = p.get('tool_dim', 2)
                    if 'obj_uids' in p:
                        # Current format: resolve object/tool surfaces by
                        # stable UID (same pattern as add_surface_from_curves) —
                        # correct no matter how many times the model has been
                        # rebuilt/renumbered since this boolean was recorded.
                        objs, tools = [], []
                        missing = False
                        for u in p['obj_uids']:
                            t = ledger.tag_of(u, obj_dim)
                            if t is None: missing = True; break
                            objs.append((obj_dim, t))
                        if not missing:
                            for u in p['tool_uids']:
                                t = ledger.tag_of(u, tool_dim)
                                if t is None: missing = True; break
                                tools.append((tool_dim, t))
                        if missing:
                            logger.error(f"rebuild: boolean #{e.uid} references a missing entity — skipped.")
                            continue
                    else:
                        # Legacy entries saved before UID-based boolean refs
                        # existed — fall back to the old (fragile) tag_map lookup.
                        objs  = [(obj_dim,  tag_map.get((obj_dim,  t), (obj_dim,  t))[1]) for t in p.get('objs',  [])]
                        tools = [(tool_dim, tag_map.get((tool_dim, t), (tool_dim, t))[1]) for t in p.get('tools', [])]
                    rm_obj  = p.get('rm_obj',  True)
                    rm_tool = p.get('rm_tool', True)
                    fn = {"union":    gmsh.model.occ.fuse,
                          "intersect":gmsh.model.occ.intersect,
                          "difference":gmsh.model.occ.cut,
                          "fragment": gmsh.model.occ.fragment}[kind]
                    out, _ = fn(objs, tools, removeObject=rm_obj, removeTool=rm_tool)
                    self._sync()
                    new_outputs = list(set(out))
                    self._reassoc_children(e.uid, new_outputs, children_by_owner)
                    if rm_obj:  self._invalidate_consumed(p.get('obj_uids', []))
                    if rm_tool: self._invalidate_consumed(p.get('tool_uids', []))

                elif kind == 'translate':
                    dim_idx = p['dim']
                    dx = _reval('dx', 0.0); dy = _reval('dy', 0.0); dz = _reval('dz', 0.0)
                    if p.get('copy'):
                        # Copy transform: re-copy from the ORIGINAL source
                        # entities, resolved by stable UID (e.input_uids).
                        # The old fallback used old_outputs (the COPY's own
                        # tag from the previous rebuild) remapped through
                        # tag_map — but tag_map is only populated for tags
                        # that were an old_outputs of some OTHER entry
                        # reprocessed this same pass, so that lookup almost
                        # always missed and silently returned the stale,
                        # possibly-now-reused raw tag instead.
                        if e.input_uids:
                            src_dts = [(dim_idx, t) for u in e.input_uids
                                       if (t := ledger.tag_of(u, dim_idx)) is not None]
                        else:
                            src_dts = [(dim_idx, tag_map.get(dt, dt)[1]) for dt in e.inputs] if e.inputs else \
                                      [(dim_idx, tag_map.get((dim_idx, t), (dim_idx, t))[1]) for _, t in old_outputs]
                        ndt = gmsh.model.occ.copy(src_dts)
                        gmsh.model.occ.translate(ndt, dx, dy, dz)
                        self._sync()
                        new_outputs = list(ndt)
                        self._reassoc_children(e.uid, new_outputs, children_by_owner)
                    else:
                        dts = [(dim_idx, tag_map.get((dim_idx, t), (dim_idx, t))[1]) for _, t in old_outputs]
                        gmsh.model.occ.translate(dts, dx, dy, dz)
                        self._sync()
                        new_outputs = dts  # same tags, just moved

                elif kind == 'rotate':
                    dim_idx = p['dim']
                    cx = _reval('cx', 0.0); cy = _reval('cy', 0.0)
                    angle_deg = _reval('angle', 0.0)
                    if p.get('copy'):
                        if e.input_uids:
                            src_dts = [(dim_idx, t) for u in e.input_uids
                                       if (t := ledger.tag_of(u, dim_idx)) is not None]
                        else:
                            src_dts = [(dim_idx, tag_map.get(dt, dt)[1]) for dt in e.inputs] if e.inputs else \
                                      [(dim_idx, tag_map.get((dim_idx, t), (dim_idx, t))[1]) for _, t in old_outputs]
                        ndt = gmsh.model.occ.copy(src_dts)
                        gmsh.model.occ.rotate(ndt, cx, cy, 0, 0, 0, 1, math.radians(angle_deg))
                        self._sync()
                        new_outputs = list(ndt)
                        self._reassoc_children(e.uid, new_outputs, children_by_owner)
                    else:
                        dts = [(dim_idx, tag_map.get((dim_idx, t), (dim_idx, t))[1]) for _, t in old_outputs]
                        gmsh.model.occ.rotate(dts, cx, cy, 0, 0, 0, 1, math.radians(angle_deg))
                        self._sync()
                        new_outputs = dts

                elif kind == 'dilate':
                    dim_idx = p['dim']
                    cx = _reval('cx', 0.0); cy = _reval('cy', 0.0)
                    sx = _reval('sx', 1.0); sy = _reval('sy', 1.0)
                    if p.get('copy'):
                        if e.input_uids:
                            src_dts = [(dim_idx, t) for u in e.input_uids
                                       if (t := ledger.tag_of(u, dim_idx)) is not None]
                        else:
                            src_dts = [(dim_idx, tag_map.get(dt, dt)[1]) for dt in e.inputs] if e.inputs else \
                                      [(dim_idx, tag_map.get((dim_idx, t), (dim_idx, t))[1]) for _, t in old_outputs]
                        ndt = gmsh.model.occ.copy(src_dts)
                        gmsh.model.occ.dilate(ndt, cx, cy, 0, sx, sy, 1)
                        self._sync()
                        new_outputs = list(ndt)
                        self._reassoc_children(e.uid, new_outputs, children_by_owner)
                    else:
                        dts = [(dim_idx, tag_map.get((dim_idx, t), (dim_idx, t))[1]) for _, t in old_outputs]
                        gmsh.model.occ.dilate(dts, cx, cy, 0, sx, sy, 1)
                        self._sync()
                        new_outputs = dts

                else:
                    logger.warn(f"rebuild_from_ledger: unknown kind '{kind}', skipping")
                    continue

                # Build tag_map for this step: old_outputs → new_outputs (by position)
                for i, old_dt in enumerate(old_outputs):
                    if i < len(new_outputs):
                        tag_map[old_dt] = new_outputs[i]

                # A boolean, or a copy-transform of several selected entities
                # at once, can legitimately produce MORE than one resulting
                # top-level entity from a single command. Only the first is
                # this entry's own output — the rest are separately-tracked
                # "piece" children (see _register_extra_pieces) that need
                # re-pointing at wherever they landed this rebuild, same as
                # boundary points/edges via _reassoc_children.
                is_multi_output_kind = kind in ('union', 'intersect', 'difference', 'fragment') or \
                                       (kind in ('translate', 'rotate', 'dilate') and p.get('copy'))
                if is_multi_output_kind and len(new_outputs) > 1:
                    self._reassoc_extra_pieces(e.uid, new_outputs, children_by_owner)
                    new_outputs = new_outputs[:1]

                # Update the entry's outputs in place (and inputs if they reference rebuilt shapes)
                e.outputs = new_outputs
                e.inputs  = remap(e.inputs)

                logger.info(f"  Rebuilt {kind} #{e.uid}: {old_outputs} → {new_outputs}")

            except Exception as ex:
                logger.error(f"rebuild_from_ledger step {kind} #{e.uid}: {ex}")
                import traceback as _tb; logger.error(_tb.format_exc())

        self._sync()
        self._rebuild_tess()
        # Every entry's .outputs was just rewritten in place above without
        # ever going through ledger.record()/remove_entries() — the only two
        # places that normally fire ledger.ledger_changed() — so the Point/
        # Line/Surface tables have no idea any of this happened unless we
        # tell them explicitly. Same reasoning as _invalidate_consumed().
        if callable(ledger.ledger_changed):
            ledger.ledger_changed()
        logger.info("rebuild_from_ledger complete.")

    # ── Transforms ────────────────────────────────────────────────────────
    def _dts(self,dim_idx,tags_str):
        nums=[int(x) for x in re.split(r'[\s,;]+',tags_str.strip()) if x]
        return [(dim_idx,n) for n in nums]

    def translate(self, dim_idx, tags_str, dx, dy, dz=0.0, copy=False, _exprs=None):
        try:
            dt = self._dts(dim_idx, tags_str)
            snap = self._export_brep_str(dt) if not copy else None
            in_uids = ledger.producers_of(dt)
            if copy:
                ndt = gmsh.model.occ.copy(dt); gmsh.model.occ.translate(ndt,dx,dy,dz)
                self._sync(); out=list(ndt); inp=[]
            else:
                gmsh.model.occ.translate(dt,dx,dy,dz); out=dt; inp=dt
            self._sync()
            p = dict(dim=dim_idx,dx=dx,dy=dy,dz=dz,copy=copy,snap=snap)
            if _exprs: p['_exprs'] = _exprs
            ent = HistoryEntry("translate",
                f"Translate {[t for _,t in dt]} d=({dx:.3f},{dy:.3f})",
                inp, out[:1] if copy else out, p, input_uids=in_uids)
            ledger.record(ent)
            if copy:
                # The copy dragged along fresh boundary curves/points — give
                # each its own unique UID rather than sharing the translate's.
                self._register_children(ent.uid, "Translate", out)
                # Copying SEVERAL selected entities at once produces several
                # new top-level entities from one command — each of those
                # also needs its own UID (see _register_extra_pieces), not
                # just their boundary sub-entities.
                self._register_extra_pieces(ent.uid, "Translate", out)
            logger.info(f"Translate {dt}"); self._notify()
        except Exception as e: logger.error(f"Translate: {e}")

    def rotate(self, dim_idx, tags_str, cx, cy, angle_deg, copy=False, _exprs=None):
        try:
            dt = self._dts(dim_idx, tags_str)
            snap = self._export_brep_str(dt) if not copy else None
            in_uids = ledger.producers_of(dt)
            if copy:
                ndt = gmsh.model.occ.copy(dt); gmsh.model.occ.rotate(ndt,cx,cy,0,0,0,1,math.radians(angle_deg))
                self._sync(); out=list(ndt); inp=[]
            else:
                gmsh.model.occ.rotate(dt,cx,cy,0,0,0,1,math.radians(angle_deg)); out=dt; inp=dt
            self._sync()
            p = dict(dim=dim_idx,cx=cx,cy=cy,angle=angle_deg,copy=copy,snap=snap)
            if _exprs: p['_exprs'] = _exprs
            ent = HistoryEntry("rotate",
                f"Rotate {[t for _,t in dt]} {angle_deg:.1f}deg",
                inp, out[:1] if copy else out, p, input_uids=in_uids)
            ledger.record(ent)
            if copy:
                self._register_children(ent.uid, "Rotate", out)
                self._register_extra_pieces(ent.uid, "Rotate", out)
            logger.info(f"Rotate {dt}"); self._notify()
        except Exception as e: logger.error(f"Rotate: {e}")

    def dilate(self, dim_idx, tags_str, cx, cy, sx, sy, copy=False, _exprs=None):
        try:
            dt = self._dts(dim_idx, tags_str)
            snap = self._export_brep_str(dt) if not copy else None
            in_uids = ledger.producers_of(dt)
            if copy:
                ndt = gmsh.model.occ.copy(dt); gmsh.model.occ.dilate(ndt,cx,cy,0,sx,sy,1)
                self._sync(); out=list(ndt); inp=[]
            else:
                gmsh.model.occ.dilate(dt,cx,cy,0,sx,sy,1); out=dt; inp=dt
            self._sync()
            p = dict(dim=dim_idx,cx=cx,cy=cy,sx=sx,sy=sy,copy=copy,snap=snap)
            if _exprs: p['_exprs'] = _exprs
            ent = HistoryEntry("dilate",
                f"Dilate {[t for _,t in dt]} s=({sx:.3f},{sy:.3f})",
                inp, out[:1] if copy else out, p, input_uids=in_uids)
            ledger.record(ent)
            if copy:
                self._register_children(ent.uid, "Dilate", out)
                self._register_extra_pieces(ent.uid, "Dilate", out)
            logger.info(f"Dilate {dt}"); self._notify()
        except Exception as e: logger.error(f"Dilate: {e}")

    # ── Delete / Reset ─────────────────────────────────────────────────────
    def remove_dimtags(self,dimtags):
        if not dimtags: return
        try:
            for d in [2,1,0]:
                these=[(dd,t) for dd,t in dimtags if dd==d]
                if these: gmsh.model.occ.remove(these,recursive=True)
            self._sync(); self._notify()
        except Exception as e:
            logger.error(f"remove: {e}")
            try: self._sync(); self._notify()
            except: pass

    def reset(self):
        try:
            ents=gmsh.model.getEntities()
            if ents: gmsh.model.occ.remove(ents,recursive=True)
            self._sync(); self._tess_pts={}; ledger.clear(); self._notify(); logger.info("Cleared.")
        except Exception as e: logger.error(f"reset: {e}")

    # ── Mesh ──────────────────────────────────────────────────────────────
    def clear_mesh(self):
        """Remove any existing mesh (and its size fields) without generating
        a new one. Used by the Meshing panel's "Clear Mesh" button."""
        try:
            gmsh.model.mesh.clear()
            for fid in list(gmsh.model.mesh.field.list()):
                try: gmsh.model.mesh.field.remove(fid)
                except: pass
            logger.info("Mesh cleared.")
        except Exception as e:
            logger.error(f"clear_mesh: {e}")

    def generate_mesh(self,msize=0.3,etype="Quadrilateral",eorder=2,target_dim=2,algo="Frontal-Delaunay",local_sizes=None):
        ALGO={"Automatic":1,"MeshAdapt":1,"Delaunay":5,"Frontal-Delaunay":6,"BAMG":7}
        want_quads = etype.lower().startswith("quad")

        # Clear any existing mesh and size fields from a previous run.
        gmsh.model.mesh.clear()
        try:
            for fid in list(gmsh.model.mesh.field.list()):
                try: gmsh.model.mesh.field.remove(fid)
                except: pass
        except: pass

        # Sync OCC so geometry is current.
        self._sync()

        # Control recombination exclusively via the global RecombineAll option.
        # Do NOT call setRecombine() per-entity: that flag lives on the GFace
        # geometry object and persists across mesh.clear(), meaning a prior quad
        # run permanently prevents triangle generation. The global option is reset
        # on every call here, so switching between quad and triangle always works.
        gmsh.option.setNumber("Mesh.Algorithm", ALGO.get(algo, 6))
        gmsh.option.setNumber("Mesh.RecombineAll", 1 if want_quads else 0)

        if local_sizes:
            # Background-field approach for local refinement.
            # CharacteristicLengthFromPoints=1 seeds boundary vertices with the
            # correct size so boundary edges are properly resolved.
            # CharacteristicLengthExtendFromBoundary=1 allows boundary sizes to
            # propagate into the surface — without this, boundaries are left unseeded
            # and gmsh uses a default heuristic, making surface boundaries coarser
            # than requested regardless of msize.
            # The background Min field then drives interior sizing.
            gmsh.option.setNumber("Mesh.CharacteristicLengthFromPoints", 1)
            gmsh.option.setNumber("Mesh.CharacteristicLengthFromCurvature", 0)
            gmsh.option.setNumber("Mesh.CharacteristicLengthExtendFromBoundary", 1)
            gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 0)
            gmsh.option.setNumber("Mesh.CharacteristicLengthMax", msize)

            size_fields = []
            for ls in local_sizes:
                dim=ls['dim']; sz=ls['size']
                radius = ls.get('radius', msize)
                if 'uids' in ls:
                    tags = ledger.tags_of(ls['uids'], dim)
                    if not tags:
                        logger.warn(f"Local mesh size: none of {ls['uids']} exist anymore — skipped.")
                        continue
                else:
                    # Legacy entries saved before UID-based refs existed.
                    tags = ls.get('tags', [])
                try:
                    dist_id = gmsh.model.mesh.field.add("Distance")
                    if dim == 0:
                        gmsh.model.mesh.field.setNumbers(dist_id, "PointsList", tags)
                    elif dim == 1:
                        gmsh.model.mesh.field.setNumbers(dist_id, "CurvesList", tags)
                    else:
                        gmsh.model.mesh.field.setNumbers(dist_id, "SurfacesList", tags)
                    gmsh.model.mesh.field.setNumber(dist_id, "Sampling", 200)

                    thresh_id = gmsh.model.mesh.field.add("Threshold")
                    gmsh.model.mesh.field.setNumber(thresh_id, "InField", dist_id)
                    gmsh.model.mesh.field.setNumber(thresh_id, "SizeMin", sz)
                    gmsh.model.mesh.field.setNumber(thresh_id, "SizeMax", msize)
                    gmsh.model.mesh.field.setNumber(thresh_id, "DistMin", 0.0)
                    gmsh.model.mesh.field.setNumber(thresh_id, "DistMax", radius)
                    size_fields.append(thresh_id)
                except Exception as e:
                    logger.warn(f"Local size field error dim={dim} tags={tags}: {e}")

            if size_fields:
                try:
                    min_f = gmsh.model.mesh.field.add("Min")
                    gmsh.model.mesh.field.setNumbers(min_f, "FieldsList", size_fields)
                    gmsh.model.mesh.field.setAsBackgroundMesh(min_f)
                except Exception as e:
                    logger.warn(f"Min field setup error: {e}")
        else:
            # Uniform global size.
            # Setting Min==Max==msize forces exactly that size everywhere, including
            # on surface boundary edges.
            # CharacteristicLengthFromPoints=1 seeds boundary vertices with msize.
            # CharacteristicLengthExtendFromBoundary=1 propagates that size along
            # boundary curves so boundary edges are meshed at the requested size —
            # without this, boundary edges are left at gmsh's default (too coarse).
            gmsh.option.setNumber("Mesh.CharacteristicLengthMin", msize)
            gmsh.option.setNumber("Mesh.CharacteristicLengthMax", msize)
            gmsh.option.setNumber("Mesh.CharacteristicLengthFromPoints", 1)
            gmsh.option.setNumber("Mesh.CharacteristicLengthFromCurvature", 0)
            gmsh.option.setNumber("Mesh.CharacteristicLengthExtendFromBoundary", 1)

        gmsh.option.setNumber("Mesh.ElementOrder", eorder)
        from .data_model import named_sel_store as _nss
        _nss.apply_to_gmsh()
        gmsh.model.mesh.generate(target_dim)
        return _import_mesh(target_dim)

    # ── Curve-group chain analysis (distributed loads etc.) ─────────────────
    def curve_chain_endpoints(self, curve_tags):
        """Analyse a set of LIVE curve tags (as used by a Named Selection)
        and determine whether they form a single, unambiguous path — either
        one open chain with two free ends, or one closed loop.

        A distributed load's q1→q2 traction is interpolated along arc
        length in a single direction of travel; that direction is only
        well-defined when the selected curves are (a) all mutually
        connected — no disjoint pieces — and (b) non-branching — no point
        touched by 3+ of the selected curves. Both conditions are checked
        here rather than left to best-effort ordering at solve time.

        Returns a dict:
          ok: bool
          reason: str            (only set when ok is False)
          closed: bool           (only set when ok is True)
          order: [(curve_tag, start_pt_tag, end_pt_tag), ...] walked in
                 travel order (only set when ok is True)
          start_tag / end_tag: point tags of the chain's two free ends,
                 both None when closed is True (only set when ok is True)
        """
        curve_tags = list(dict.fromkeys(curve_tags))  # de-dup, keep order
        if not curve_tags:
            return dict(ok=False, reason="The group has no curves.")

        endpoints = {}                 # curve_tag -> (p1_tag, p2_tag)
        incidence = defaultdict(list)  # point_tag -> [curve_tags]
        for ct in curve_tags:
            try:
                bnd = gmsh.model.getBoundary([(1, ct)], combined=False,
                                             oriented=False, recursive=False)
            except Exception:
                return dict(ok=False, reason=f"Could not read curve {ct}'s endpoints.")
            pts = sorted(set(t for _, t in bnd))
            if len(pts) == 0:
                # A full closed curve (e.g. a whole circle) has no distinct
                # endpoint at all — fine on its own, but it can't be chained
                # to anything else since there's nowhere to attach.
                if len(curve_tags) == 1:
                    return dict(ok=True, closed=True, order=[(ct, None, None)],
                                start_tag=None, end_tag=None)
                return dict(ok=False, reason=(
                    f"Curve {ct} is a full closed loop with no endpoints — "
                    f"it can't be combined with other curves in one group."))
            if len(pts) == 1:
                p = pts[0]; endpoints[ct] = (p, p); incidence[p].append(ct)
            elif len(pts) == 2:
                p1, p2 = pts; endpoints[ct] = (p1, p2)
                incidence[p1].append(ct); incidence[p2].append(ct)
            else:
                return dict(ok=False, reason=f"Curve {ct} has unsupported topology.")

        for pt, cs in incidence.items():
            if len(cs) > 2:
                return dict(ok=False, reason=(
                    f"Point (tag {pt}) is shared by {len(cs)} curves in this "
                    f"group — the group branches, so there's no single "
                    f"start\u2192end direction to interpolate along."))

        # Connected components, walking curve-to-curve via shared points.
        visited, components = set(), []
        for ct in curve_tags:
            if ct in visited: continue
            comp = {ct}; frontier = [ct]; visited.add(ct)
            while frontier:
                cur = frontier.pop()
                for pt in endpoints[cur]:
                    for other in incidence[pt]:
                        if other not in visited:
                            visited.add(other); comp.add(other); frontier.append(other)
            components.append(comp)
        if len(components) > 1:
            return dict(ok=False, reason=(
                f"Selected curves form {len(components)} disconnected "
                f"pieces, not one continuous path."))

        deg1_pts = [pt for pt, cs in incidence.items() if len(cs) == 1]

        def _walk(start_pt):
            order = []; remaining = set(curve_tags); cur = start_pt
            while remaining:
                for ct in remaining:
                    p1, p2 = endpoints[ct]
                    if p1 == cur: order.append((ct, p1, p2)); cur = p2; break
                    if p2 == cur: order.append((ct, p2, p1)); cur = p1; break
                else:
                    return None, None
                remaining.discard(order[-1][0])
            return order, cur

        if len(deg1_pts) == 0:
            # Closed loop — no free end, so start anywhere deterministically.
            start_pt = endpoints[curve_tags[0]][0]
            order, _ = _walk(start_pt)
            if order is None:
                return dict(ok=False, reason="Could not trace a single path through the selected curves.")
            return dict(ok=True, closed=True, order=order, start_tag=None, end_tag=None)
        elif len(deg1_pts) == 2:
            order, end_pt = _walk(deg1_pts[0])
            if order is None:
                return dict(ok=False, reason="Could not trace a single path through the selected curves.")
            return dict(ok=True, closed=False, order=order,
                        start_tag=deg1_pts[0], end_tag=end_pt)
        else:
            return dict(ok=False, reason="Selected curves don't form a simple path.")

    def curve_group_chain_info(self, curve_tags):
        """curve_chain_endpoints(), enriched with the stable point UIDs and
        live coordinates the UI needs to show 'Start: P# (x,y)  End: P# (y)'
        for a curve-group Named Selection."""
        info = self.curve_chain_endpoints(curve_tags)
        if not info.get('ok'):
            return info
        if info.get('closed'):
            info['start_uid'] = info['end_uid'] = None
            info['start_xy']  = info['end_xy']  = None
        else:
            st, en = info['start_tag'], info['end_tag']
            info['start_uid'] = ledger.uid_of_tag(0, st)
            info['end_uid']   = ledger.uid_of_tag(0, en)
            info['start_xy']  = self.point_coords(st)
            info['end_xy']    = self.point_coords(en)
        return info

    def finalize(self):
        try: gmsh.finalize()
        except: pass


kernel: Optional[OCCKernel]=None

# ──────────────────────────────────────────────────────────────────────────────
#  MESH DATA
# ──────────────────────────────────────────────────────────────────────────────
class MeshNode:
    def __init__(self,id,x,y): self.id=id; self.coords=np.array([x,y])

class MeshElement:
    def __init__(self,id,etype,node_ids,entity_tag=0): self.id=id; self.etype=etype; self.node_ids=node_ids; self.entity_tag=entity_tag

class Mesh:
    def __init__(self):
        self.nodes={}; self.elements=[]
        self.orig2new: dict = {}  # gmsh original node tag → remapped index (0-based)

GMSH_ALGO_2D={"Automatic":1,"MeshAdapt":1,"Delaunay":5,"Frontal-Delaunay":6,"BAMG":7}

# ──────────────────────────────────────────────────────────────────────────────
#  NAMED SELECTIONS (gmsh Physical Groups)
# ──────────────────────────────────────────────────────────────────────────────

def boundary_order(e):
    nn=len(e.node_ids); et=str(e.etype).lower()
    if "tri" in et: return [0,1,2] if nn==3 else [0,3,1,4,2,5]
    if "quad" in et:
        if nn==4: return [0,1,2,3]
        if nn in(8,9): return [0,4,1,5,2,6,3,7]
    return list(range(nn))

def _import_mesh(target_dim=2):
    node_tags,node_coords,_=gmsh.model.mesh.getNodes()
    coords2d=node_coords.reshape(-1,3)[:,:2]
    mesh=Mesh()
    for tag,c in zip(node_tags,coords2d): mesh.nodes[int(tag)]=MeshNode(int(tag),c[0],c[1])
    # Iterate per-entity so we can record which geometric entity each element belongs to.
    eid=0; drop=set()
    for entity_dim, entity_tag in gmsh.model.getEntities(target_dim):
        etypes, _, econns = gmsh.model.mesh.getElements(entity_dim, entity_tag)
        for etype, conn in zip(etypes, econns):
            prop = gmsh.model.mesh.getElementProperties(etype); edim, nn = prop[1], prop[3]
            if edim != target_dim: continue
            for c in np.array(conn, dtype=int).reshape(-1, nn):
                if len(c) == 9:
                    drop.add(int(c[8]))
                    mesh.elements.append(MeshElement(eid, "Quadrilateral 8", c[:8].tolist(), entity_tag=entity_tag))
                else:
                    mesh.elements.append(MeshElement(eid, prop[0], c.tolist(), entity_tag=entity_tag))
                eid += 1
    for d in drop: mesh.nodes.pop(d,None)
    used=set(n for e in mesh.elements for n in e.node_ids)
    mesh.nodes={k:v for k,v in mesh.nodes.items() if k in used}
    old=sorted(mesh.nodes); imap={o:i for i,o in enumerate(old)}
    # Store original-gmsh-tag → remapped-index map so the solver can use
    # gmsh.model.mesh.getNodesForPhysicalGroup() results directly.
    mesh.orig2new = dict(imap)   # {original_gmsh_tag: remapped_0based_index}
    mesh.nodes={imap[o]:MeshNode(imap[o],*mesh.nodes[o].coords) for o in old}
    for e in mesh.elements: e.node_ids=[imap[n] for n in e.node_ids]
    return mesh


# ──────────────────────────────────────────────────────────────────────────────
#  MESH PERSISTENCE  (exact save / restore — NOT regenerate)
#
#  Result arrays (study_N.npz) are indexed by the mesh's node numbering and the
#  element order of the mesh they were solved on. Regenerating the mesh from
#  mesh_cfg on file open does NOT reproduce that numbering: gmsh meshing is only
#  deterministic for some algorithms (BAMG, for one, returns a different mesh on
#  every call, even inside one session), and even deterministic algorithms can
#  change with the gmsh version or after any geometry re-numbering. Any
#  difference silently puts every saved result on the wrong node/element, which
#  is the "scrambled deformed shape / contour" symptom.
#
#  So the mesh is persisted verbatim and put back verbatim:
#    • the gmsh model's mesh, per entity (node tags, coords, parametric coords,
#      element tags + connectivity) — the solver still queries gmsh directly for
#      physical-group nodes and curve nodes, so gmsh must hold the real mesh;
#    • the app-side Mesh (remapped node indices, element order, entity tags,
#      orig2new) — exactly what the results were indexed against.
#  Entities are stored with their stable ledger UID so they can be re-attached
#  to the right live gmsh entity even if OCC re-numbered tags after a rebuild.
# ──────────────────────────────────────────────────────────────────────────────
MESH_STATE_VERSION = 1


def snapshot_mesh_state(mesh) -> Optional[dict]:
    """Capture `mesh` + the gmsh mesh it came from as a dict of numpy arrays
    (np.savez-ready). Returns None if there is nothing to save, or if the
    live gmsh mesh no longer matches `mesh` (then storing it would be wrong —
    the caller falls back to saving only mesh_cfg)."""
    if mesh is None or not getattr(mesh, 'nodes', None) or not mesh.elements:
        return None
    try:
        # Consistency guard: gmsh's live mesh must be the one `mesh` was imported from.
        g_tags, g_xyz, _ = gmsh.model.mesh.getNodes()
        g_xy = {int(t): c for t, c in zip(g_tags, np.asarray(g_xyz).reshape(-1, 3)[:, :2])}
        o2n = getattr(mesh, 'orig2new', None) or {}
        if len(o2n) != len(mesh.nodes):
            raise ValueError("orig2new does not cover the mesh nodes")
        for orig, idx in o2n.items():
            if orig not in g_xy or not np.allclose(g_xy[orig], mesh.nodes[idx].coords, atol=1e-12):
                raise ValueError(f"gmsh node {orig} differs from the app mesh")

        S: Dict[str, np.ndarray] = {}
        ents = []
        for dim in (0, 1, 2):
            for d, t in gmsh.model.getEntities(dim):
                i = len(ents)
                uid = ledger.uid_of_tag(d, t)
                ents.append((d, t, -1 if uid is None else uid))
                nt, nc, npar = gmsh.model.mesh.getNodes(d, t, includeBoundary=False,
                                                        returnParametricCoord=True)
                S[f"nt_{i}"] = np.asarray(nt, dtype=np.int64)
                S[f"nc_{i}"] = np.asarray(nc, dtype=np.float64)
                S[f"np_{i}"] = np.asarray(npar, dtype=np.float64)
                etypes, etags, enodes = gmsh.model.mesh.getElements(d, t)
                S[f"et_{i}"] = np.asarray(etypes, dtype=np.int64)
                for k, (ee, nn) in enumerate(zip(etags, enodes)):
                    S[f"ee_{i}_{k}"] = np.asarray(ee, dtype=np.int64)
                    S[f"en_{i}_{k}"] = np.asarray(nn, dtype=np.int64)
        S["ent_table"] = np.asarray(ents, dtype=np.int64).reshape(-1, 3)

        # App-side Mesh, in its own (remapped) index space and element order.
        nids = np.asarray(sorted(mesh.nodes), dtype=np.int64)
        S["m_node_ids"] = nids
        S["m_node_xy"] = np.asarray([mesh.nodes[n].coords for n in nids], dtype=np.float64).reshape(-1, 2)
        S["m_elem_id"] = np.asarray([e.id for e in mesh.elements], dtype=np.int64)
        S["m_elem_etype"] = np.asarray([str(e.etype) for e in mesh.elements])
        S["m_elem_tag"] = np.asarray([e.entity_tag for e in mesh.elements], dtype=np.int64)
        S["m_elem_len"] = np.asarray([len(e.node_ids) for e in mesh.elements], dtype=np.int64)
        S["m_elem_conn"] = np.concatenate(
            [np.asarray(e.node_ids, dtype=np.int64) for e in mesh.elements])
        # Dimension the elements were imported from (their entity_tag refers to
        # an entity of THIS dimension): 1 for Truss/Beam line meshes, else 2.
        S["m_target_dim"] = np.asarray(
            [1 if "line" in str(mesh.elements[0].etype).lower() else 2], dtype=np.int64)
        S["m_o2n_keys"] = np.asarray(list(o2n.keys()), dtype=np.int64)
        S["m_o2n_vals"] = np.asarray(list(o2n.values()), dtype=np.int64)
        S["version"] = np.asarray([MESH_STATE_VERSION], dtype=np.int64)
        return S
    except Exception as ex:
        logger.warn(f"Mesh not stored in file (will be regenerated on open): {ex}")
        return None


def restore_mesh_state(S) -> Optional['Mesh']:
    """Inverse of snapshot_mesh_state(): put the saved mesh back into gmsh
    (attached to the live entities, matched by ledger UID) and rebuild the
    app-side Mesh exactly as it was when the results were computed.

    `S` is an np.load()-style mapping. Returns None — leaving gmsh's mesh
    cleared and logging why — if the saved mesh cannot be attached to the
    current geometry; the caller should then fall back to regenerating."""
    try:
        if int(S["version"][0]) != MESH_STATE_VERSION:
            raise ValueError(f"unsupported mesh-state version {int(S['version'][0])}")
        ent = np.asarray(S["ent_table"]).reshape(-1, 3)
        live = {d: {t for _, t in gmsh.model.getEntities(d)} for d in (0, 1, 2)}

        # Saved entity → live gmsh tag. Prefer the stable UID; raw tag only for
        # entities that never had a UID.
        tagmap = {}
        for i, (d, t, uid) in enumerate(ent):
            d, t, uid = int(d), int(t), int(uid)
            lt = ledger.tag_of(uid, d) if uid >= 0 else t
            if lt is None or lt not in live[d]:
                raise ValueError(f"saved mesh entity (dim {d}, uid {uid}, tag {t}) "
                                 f"has no counterpart in the rebuilt geometry")
            tagmap[(d, t)] = int(lt)
        if len({(d, lt) for (d, _), lt in tagmap.items()}) != len(tagmap):
            raise ValueError("two saved mesh entities map onto the same live entity")

        gmsh.model.mesh.clear()
        for i, (d, t, uid) in enumerate(ent):
            d = int(d); lt = tagmap[(d, int(t))]
            nt = np.asarray(S[f"nt_{i}"])
            if len(nt):
                par = np.asarray(S[f"np_{i}"])
                gmsh.model.mesh.addNodes(d, lt, nt.tolist(),
                                         np.asarray(S[f"nc_{i}"]).tolist(),
                                         par.tolist() if len(par) else [])
            etypes = np.asarray(S[f"et_{i}"]).tolist()
            if etypes:
                gmsh.model.mesh.addElements(
                    d, lt, etypes,
                    [np.asarray(S[f"ee_{i}_{k}"]).tolist() for k in range(len(etypes))],
                    [np.asarray(S[f"en_{i}_{k}"]).tolist() for k in range(len(etypes))])

        # App-side Mesh, verbatim (same node indices, same element order).
        mesh = Mesh()
        tdim = int(S["m_target_dim"][0])
        for n, xy in zip(S["m_node_ids"], S["m_node_xy"]):
            mesh.nodes[int(n)] = MeshNode(int(n), float(xy[0]), float(xy[1]))
        conn = np.asarray(S["m_elem_conn"]); lens = np.asarray(S["m_elem_len"])
        off = np.concatenate([[0], np.cumsum(lens)])
        for k in range(len(lens)):
            saved_tag = int(S["m_elem_tag"][k])
            mesh.elements.append(MeshElement(
                int(S["m_elem_id"][k]), str(S["m_elem_etype"][k]),
                conn[off[k]:off[k + 1]].tolist(),
                entity_tag=tagmap.get((tdim, saved_tag), saved_tag)))
        mesh.orig2new = {int(a): int(b) for a, b in zip(S["m_o2n_keys"], S["m_o2n_vals"])}
        return mesh
    except Exception as ex:
        logger.warn(f"Could not restore the saved mesh ({ex}) — regenerating it instead.")
        try: gmsh.model.mesh.clear()
        except Exception: pass
        return None


# ──────────────────────────────────────────────────────────────────────────────
#  PARAMETRIC MESH-SIZE RESOLUTION
#
#  Mesh size fields (global element size + local size/transition-distance)
#  are entered through a ParamInput (unit_cat="length"), same as a geometry
#  coordinate field: the GUI/console bakes the CURRENT evaluated value into
#  'msize'/'size'/'radius' at the moment the field is read, but also keeps
#  the raw text around in the matching '*_expr' key. Baking a value alone
#  would make mesh size look parametric in the panel while actually being
#  frozen the moment "Generate Mesh" is clicked — resolve_mesh_cfg() is what
#  lets a *later* re-evaluation (in particular, a parametric sweep step
#  where the referenced parameter's value has just been changed) pick up
#  the new value and drive a re-mesh instead of silently reusing the old one.
# ──────────────────────────────────────────────────────────────────────────────

def resolve_mesh_cfg(cfg: dict) -> Optional[dict]:
    """Return a copy of `cfg` with 'msize' and every local_sizes entry's
    'size'/'radius' freshly re-evaluated from their '*_expr' text against
    the CURRENT parameter values (param_store). Call this again — right
    before kernel.generate_mesh(**resolved) — any time a parameter that the
    mesh-size fields reference may have changed, e.g. between steps of a
    parametric sweep.

    cfg without '*_expr' keys (e.g. a hand-built console dict, or an older
    saved mesh_cfg.json from before mesh size was parametric) is returned
    unchanged — there's nothing to re-evaluate.

    Returns None (after eval_param_checked() has already logged a warning)
    if any expression fails to evaluate or resolves to a non-length
    parameter, or evaluates to a non-positive size — the caller should
    abort the re-mesh rather than fall back to a stale value."""
    from .app_globals import eval_param_checked
    out = dict(cfg)
    msize_expr = cfg.get('msize_expr')
    if msize_expr is not None:
        v = eval_param_checked(str(msize_expr), "length")
        if v is None:
            return None
        if v <= 0:
            logger.warn(f"Mesh size expression '{msize_expr}' evaluates to "
                        f"{v} — must be > 0. Re-mesh aborted.")
            return None
        out['msize'] = v
    resolved_local = []
    for ls in cfg.get('local_sizes') or []:
        entry = dict(ls)
        for key, expr_key, label in (
            ('size', 'size_expr', 'Local mesh size'),
            ('radius', 'radius_expr', 'Local mesh transition distance'),
        ):
            expr = ls.get(expr_key)
            if expr is None:
                continue
            v = eval_param_checked(str(expr), "length")
            if v is None:
                return None
            if v <= 0:
                logger.warn(f"{label} expression '{expr}' evaluates to "
                            f"{v} — must be > 0. Re-mesh aborted.")
                return None
            entry[key] = v
        resolved_local.append(entry)
    out['local_sizes'] = resolved_local
    return out


def mesh_cfg_depends_on(cfg: Optional[dict], param_name: str) -> bool:
    """True if `cfg`'s msize/local-size expressions reference `param_name`
    (whole-word match, the same convention eval_param_checked/ParamInput use
    to detect a parameter reference inside free text). Used by the solver's
    parametric sweep to decide, for each swept parameter, whether the mesh
    needs to be regenerated before that sweep step is solved — a sweep over
    a parameter the mesh doesn't reference leaves the mesh untouched, same
    as before mesh size was parametric."""
    if not cfg:
        return False
    pat = re.compile(r'\b' + re.escape(param_name) + r'\b')
    exprs = [cfg.get('msize_expr')]
    for ls in cfg.get('local_sizes') or []:
        exprs.append(ls.get('size_expr'))
        exprs.append(ls.get('radius_expr'))
    return any(e and pat.search(str(e)) for e in exprs)


kernel = OCCKernel()