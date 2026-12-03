"""fea/main_window.py — Main application window."""

import re
import sys, math, os, time, traceback, threading
from collections import OrderedDict
from typing import Optional, List, Dict, Any
import numpy as np
import gmsh
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QSplitter, QStackedWidget, QLabel, QPushButton, QStatusBar, QTabWidget,
    QFileDialog, QMessageBox, QToolBar, QMenu, QProgressBar,
)
from PySide6.QtCore import Qt, Signal, QTimer, QThread, QObject
from PySide6.QtGui import QAction, QCursor
from .app_globals import C, SS
from .file_io import MODEL_FILE_EXT, _save_model_zip, _load_model_zip, LoadedModel
from .data_model import (logger, param_store, ledger, named_sel_store, mat_store,
    mat_assign_store, study_store, elem_settings_store,
    HistoryEntry, NamedSelection, MaterialModel, MaterialAssignment, Study)
from .kernel import (kernel, OCCKernel, _import_mesh, resolve_mesh_cfg,
    mesh_cfg_depends_on, Mesh, MeshNode, MeshElement)
from .canvas import MeshCanvas, InspectorPanel
from .app_globals import _section, _lbl, _scroll_wrap
from .canvas import EntityTable, InspectorApplyField
from .panels_geometry import (PointPanel, LinePanel, CirclePanel, EllipsePanel,
    SurfacePanel, DiskPanel, RectanglePanel, UnionPanel, IntersectPanel,
    DifferencePanel, FragmentPanel, TranslatePanel, RotatePanel, DilatePanel,
    ParametersPanel)
from .panels_material import MaterialPanel, MaterialModelingPanel, MaterialAssignmentPanel, NamedSelectionsPanel, RebuildPanel
from .panels_mesh import MeshingPanel
from .panels_elem_settings import ElementSettingsPanel
from .panels_physics import PhysicsPanel, StudyPanel
from .panels_solve import SolvePanel
from .panels_postproc import (PostprocPanel, ContourSettings,
    LinePlotSettings, TableSettings, DeformedShapeSettings, AnimationSettings,
    ContourTab, LinePlotTab, ResultTableTab, DeformedShapeTab, AnimationTab,
    PlotCancelled as _PostprocPlotCancelled,
    _compute_contour_data, _compute_line_series)
from .navigator import TreeNavigator, ConsoleWidget
from .settings import OptionsDialog, app_settings
from .solver import run_solid_mechanics, run_beam_truss, SolverResult, run_heat_transfer, ThermalResult
from .app_globals import DEBUG
from .commands import registry as cmd_registry, console_help
from .commands_dialog import CommandReferenceDialog
from .docs import DocumentationWindow, page_for_tree_key


def _reactions_to_json(result) -> str:
    """Serialise a structural result's support reactions (per-node
    (Rx, Ry[, Mz]) and per-named-selection totals) to a JSON string so they
    can ride along in the result .npz. Previously these lived only in the
    one-line solve message and were gone after reload."""
    import json as _json
    rf = getattr(result, "reaction_forces", None) or {}
    rt = getattr(result, "reaction_totals", None) or {}
    return _json.dumps({"forces": {str(k): [float(x) for x in v] for k, v in rf.items()},
                        "totals": {str(k): {kk: float(vv) for kk, vv in v.items()}
                                   for k, v in rt.items()}})


def _reactions_from_json(result, blob) -> None:
    """Inverse of _reactions_to_json(); silently leaves the result's
    (empty) defaults in place if the blob is missing or malformed."""
    import json as _json
    try:
        obj = _json.loads(str(blob))
        result.reaction_forces = {int(k): tuple(v) for k, v in obj.get("forces", {}).items()}
        result.reaction_totals = {int(k): dict(v) for k, v in obj.get("totals", {}).items()}
    except Exception:
        pass


def _atomic_savez(path: str, **arrays):
    """np.savez to a temp file, then os.replace() onto `path`.

    np.savez(path, ...) truncates and rewrites the target in place, so any
    reader that already has the old file open (a lazy NpzFile, as used by the
    postprocessing loaders) sees it shrink mid-read and dies with EOFError.
    Writing to a sibling temp file and swapping it in makes the update
    all-or-nothing: readers see either the complete old file or the complete
    new one. Retries briefly because on Windows os.replace can transiently
    raise PermissionError if another reader has the target open."""
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    last = None
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as e:
            last = e
            time.sleep(0.1)
    try: os.remove(tmp)
    except OSError: pass
    raise last


class _RowArray:
    """Disk-backed view of a large, fixed-shape numeric array inside an .npz.

    Indexing with an int reads ONLY that row (one time-step's worth of data)
    straight from the stored .npy member and returns an independent copy, so
    nothing keeps the whole (n_steps, N) array alive. np.savez stores members
    uncompressed, which is what makes the seek cheap. Anything other than an
    int index (slices, tuples, np.asarray, iteration, .tolist()) falls back
    to loading the full array once."""
    def __init__(self, owner, key, shape, dtype, data_off):
        self._o = owner; self._key = key; self.shape = shape
        self.dtype = dtype; self._off = data_off
        self.ndim = len(shape)
        self._row_items = int(np.prod(shape[1:])) if len(shape) > 1 else 1
        self._row_bytes = self._row_items * dtype.itemsize

    def __len__(self): return self.shape[0]

    def _full(self): return self._o._load_full(self._key)

    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            i = int(idx)
            if i < 0: i += self.shape[0]
            if not 0 <= i < self.shape[0]:
                raise IndexError(f"index {idx} out of range for '{self._key}'")
            return self._o._read_row(self._key, self._off + i * self._row_bytes,
                                     self.shape[1:], self.dtype, self._row_bytes)
        return self._full()[idx]

    def __array__(self, dtype=None, copy=None):
        a = self._full()
        return a.astype(dtype) if dtype is not None else a
    def __iter__(self): return iter(self._full())
    def tolist(self): return self._full().tolist()


class _CachedNpz:
    """Low-memory reader for a result .npz, replacing a long-lived NpzFile.

    Design goals (this used to hold the whole file in RAM, several times
    over):
      * NO persistent file handle and NO in-memory copy of the file. Each
        read opens the zip, reads what it needs, closes it — so a re-solve's
        atomic os.replace() is never blocked on Windows.
      * Big numeric per-step arrays (>= _ROW_MIN_BYTES, ndim >= 2, plain
        dtype) are exposed as _RowArray: `d["ux"][idx]` reads one row only.
      * Small arrays are loaded once and cached (they're tiny).
      * Object arrays (ragged data) are loaded whole; elem_nodal_* are never
        cached since only the contour view reads them, one step at a time.
      * A (mtime, size) fingerprint taken at open time is re-checked on every
        read: if a newer solve replaced the file, we raise a clear error
        instead of mixing rows from two different runs.
    Supports only `in` and `[]`, which is all the loaders use."""
    _ROW_MIN_BYTES = 1 << 20
    _NO_CACHE_PREFIX = "elem_nodal_"

    def __init__(self, path):
        self._path = path
        self._lock = threading.Lock()
        self._small = {}
        self._rows = {}
        st = os.stat(path)
        self._sig = (st.st_mtime_ns, st.st_size)
        with np.load(path, allow_pickle=True) as z:
            self._keys = set(z.files)

    def _check(self):
        st = os.stat(self._path)
        if (st.st_mtime_ns, st.st_size) != self._sig:
            raise RuntimeError(
                "Result file was replaced by a newer run while it was being "
                "read - refresh the plot.")

    def __contains__(self, key): return key in self._keys

    def _load_full(self, key):
        self._check()
        with np.load(self._path, allow_pickle=True) as z:
            return z[key]

    def _read_row(self, key, off, row_shape, dtype, nbytes):
        self._check()
        import zipfile
        with zipfile.ZipFile(self._path) as zf:
            with zf.open(key + ".npy") as f:
                f.seek(off)
                buf = f.read(nbytes)
        if len(buf) != nbytes:
            raise EOFError(f"short read for '{key}' (result file truncated)")
        return np.frombuffer(buf, dtype=dtype).reshape(row_shape).copy()

    def _probe(self, key):
        """Return a _RowArray if `key` qualifies for row-wise reading, else None."""
        import zipfile
        from numpy.lib import format as npf
        with zipfile.ZipFile(self._path) as zf:
            info = zf.getinfo(key + ".npy")
            if info.compress_type != zipfile.ZIP_STORED:
                return None
            with zf.open(info) as f:
                ver = npf.read_magic(f)
                shape, fortran, dtype = (npf.read_array_header_1_0(f) if ver == (1, 0)
                                         else npf.read_array_header_2_0(f))
                off = f.tell()
        if (fortran or dtype.hasobject or len(shape) < 2 or
                int(np.prod(shape)) * dtype.itemsize < self._ROW_MIN_BYTES):
            return None
        return _RowArray(self, key, shape, dtype, off)

    def __getitem__(self, key):
        if key not in self._keys:
            raise KeyError(key)
        with self._lock:
            if key in self._rows: return self._rows[key]
            if key in self._small: return self._small[key]
            self._check()
            if key.startswith(self._NO_CACHE_PREFIX):
                return self._load_full(key)
            ra = self._probe(key)
            if ra is not None:
                self._rows[key] = ra
                return ra
            arr = self._load_full(key)
            self._small[key] = arr
            return arr


class _LRUDict(dict):
    """Tiny bounded dict for per-step extracted results. A sequential sweep
    over time steps (line plot) only ever needs the step it is on, so keeping
    every extracted step alive (~25 arrays each) was a major RAM sink."""
    def __init__(self, maxlen=6):
        super().__init__(); self._max = maxlen; self._order = []
    def __getitem__(self, k):
        v = super().__getitem__(k)
        if k in self._order: self._order.remove(k)
        self._order.append(k)
        return v
    def __setitem__(self, k, v):
        if k in self._order: self._order.remove(k)
        self._order.append(k)
        super().__setitem__(k, v)
        while len(self._order) > self._max:
            super().pop(self._order.pop(0), None)


class _LazyElemNodalList(list):
    """Stand-in for the eagerly-built `elem_nodal_*` ragged per-element
    lists (one row per element, used only by the Contour tab's "No
    averaging" smooth-rendering mode). Building these — converting an
    (n_elements, n_local_nodes) numpy array into a plain Python list via a
    per-element loop, for all ~11 elem_nodal_* fields — used to happen
    unconditionally every time a transient/sweep snapshot was extracted,
    even for callers like the Line Plot's "vs. Time" series that only ever
    touch node_*/elem_* (non-ragged) fields and never look at this data at
    all. For a several-thousand-element mesh sampled over a few hundred
    timesteps, that was seconds of pure waste per plot.

    IMPORTANT: `factory` must be a zero-arg callable that performs the
    actual `d[attr][idx]`-style npz lookup — NOT an already-fetched array.
    `d[attr]` on an NpzFile unpickles that entire (possibly large, ragged
    object-dtype) array straight out of the zip the moment it's evaluated,
    regardless of whether anyone downstream ever looks at it. Passing an
    already-evaluated array here just moves that eager, wasted zip/pickle
    read one line earlier — it doesn't defer it. Every call site below
    therefore wraps its `d[...]` access in a lambda so the read is
    deferred to first real use, same as the per-element list conversion
    already was.

    Must subclass `list` (not just duck-type it) because
    `_get_elem_nodal_field()` in panels_postproc.py explicitly checks
    `isinstance(lst, list)` to decide whether "No averaging" data is
    available for a given quantity; overriding __len__/__getitem__/__iter__
    below preserves that contract exactly while deferring BOTH the npz
    read and the per-element materialization to the first real access
    (and caching after that), so a caller that never touches this field
    (e.g. a "vs. Time" line plot) never opens the zip entry for it at
    all."""
    def __init__(self, factory):
        super().__init__()
        self._factory = factory
        self._arr = None
        self._fetched = False
        self._cache = None

    def _ensure_arr(self):
        if not self._fetched:
            self._arr = self._factory()
            self._fetched = True
        return self._arr

    def _materialize(self):
        if self._cache is None:
            self._cache = list(self._ensure_arr())
        return self._cache

    def __len__(self):
        return len(self._ensure_arr())

    def __getitem__(self, i):
        return self._materialize()[i]

    def __iter__(self):
        return iter(self._materialize())

    def __bool__(self):
        return len(self._ensure_arr()) > 0


GMSH_ALGO_2D = {"Automatic":1,"MeshAdapt":1,"Delaunay":5,"Frontal-Delaunay":6,"BAMG":7}


class SolverCancelled(Exception):
    """Raised internally to unwind out of a solve loop once the user has
    requested cancellation. Never surfaces past SolveWorker.run()."""
    pass


class SolveWorker(QObject):
    """Runs the full solve (all studies × all sweep steps) on a background
    thread so the GUI stays responsive during long transient runs.

    Everything this class touches is either (a) plain Python/numpy data
    (mesh, studies, param_store, result-writing helpers — none of which
    touch Qt widgets), or (b) Qt signals, which are safe to emit from a
    worker thread since Qt auto-queues delivery to slots that live on the
    main thread. No widget is read or written here — that stays in
    MainWindow, on the main thread, in the *_finished/*_progress slots.
    """
    progress = Signal(int, str)         # (0-100, status text)
    finished = Signal(object)           # last_result (or None)
    failed   = Signal(str)              # unhandled exception text
    # Emitted when a sweep step needs the mesh re-generated because the
    # swept parameter is referenced by a mesh-size expression (see
    # mesh_cfg_depends_on() in kernel.py). Connected with
    # Qt.BlockingQueuedConnection in MainWindow, so gmsh/OCC — which is not
    # meant to be touched from two threads at once — is only ever driven
    # from the main thread: emit() blocks this worker thread until the
    # main-thread slot has actually finished remeshing and filled `holder`.
    # Args: (resolved_mesh_cfg, holder) where holder is a plain dict the
    # slot fills in-place with either {'mesh': Mesh} or {'error': str}.
    remesh_requested = Signal(object, object)

    def __init__(self, owner, studies, study_cfgs, sweep_param, sweep_values,
                 out_dir, element_type, is_1d_mesh, mesh):
        super().__init__()
        self._owner = owner            # MainWindow — only its non-UI helper
                                        # methods (file writers) are called
        self._studies = studies
        self._study_cfgs = study_cfgs
        self._sweep_param = sweep_param
        self._sweep_values = sweep_values
        self._out_dir = out_dir
        self._element_type = element_type
        self._is_1d_mesh = is_1d_mesh
        self._mesh = mesh
        self.cancel_event = threading.Event()

    def request_cancel(self):
        self.cancel_event.set()

    def _check_cancel(self):
        if self.cancel_event.is_set():
            raise SolverCancelled()

    def run(self):
        from .solver import (run_solid_mechanics, run_beam_truss, run_heat_transfer,
                             run_solid_transient, run_thermal_transient, TransientResult)
        owner = self._owner
        studies = self._studies
        study_cfgs = self._study_cfgs
        sweep_param = self._sweep_param
        sweep_values = self._sweep_values
        out_dir = self._out_dir
        element_type = self._element_type
        is_1d_mesh = self._is_1d_mesh
        mat_params = {}
        is_sweep = sweep_param is not None and len(sweep_values) > 1
        n_sweep = max(len(sweep_values), 1)
        n_studies = max(len(studies), 1)
        total_units = n_sweep * n_studies

        # Snapshot the swept parameter's original expr so it can be restored
        # once the sweep finishes — a sweep step is meant to be a temporary
        # "what if" evaluation, not a permanent edit to the model.
        swept_param_obj = None
        orig_expr = None
        if sweep_param:
            swept_param_obj = next((x for x in param_store.all() if x.name == sweep_param), None)
            if swept_param_obj is not None:
                orig_expr = swept_param_obj.expr

        # If the swept parameter is referenced by the current mesh's
        # size/local-size expressions, the mesh itself needs to change with
        # it — a msize of "h" swept over several values of h is a mesh
        # convergence study, not a load/material sweep on a fixed mesh.
        # mesh_for_step starts as the mesh already generated in the GUI and
        # only gets swapped out, per sweep step, when that's actually true.
        mesh_cfg = getattr(owner, '_mesh_cfg', None)
        remesh_on_sweep = bool(sweep_param) and mesh_cfg_depends_on(mesh_cfg, sweep_param)
        base_mesh = self._mesh
        mesh_for_step = base_mesh
        warned_topology_change = False

        last_result = None
        try:
            for sweep_idx, sv in enumerate(sweep_values):
                self._check_cancel()
                coupled_results: Dict[int, object] = {}

                if sweep_param and sv is not None:
                    if swept_param_obj is not None:
                        swept_param_obj.expr = str(sv)
                        logger.info(f"  Sweep: {sweep_param} = {sv}")

                if remesh_on_sweep:
                    resolved_cfg = resolve_mesh_cfg(mesh_cfg)
                    if resolved_cfg is None:
                        logger.error(
                            f"  Sweep: mesh size expression failed to resolve at "
                            f"{sweep_param}={sv} — skipping this sweep step.")
                        continue
                    holder: dict = {}
                    self.remesh_requested.emit(resolved_cfg, holder)
                    if 'error' in holder:
                        logger.error(
                            f"  Sweep: re-mesh failed at {sweep_param}={sv}: "
                            f"{holder['error']} — skipping this sweep step.")
                        continue
                    new_mesh = holder.get('mesh')
                    if new_mesh is None:
                        logger.error(
                            f"  Sweep: re-mesh returned nothing at "
                            f"{sweep_param}={sv} — skipping this sweep step.")
                        continue
                    if not warned_topology_change and len(new_mesh.nodes) != len(base_mesh.nodes):
                        logger.info(
                            f"  Sweep: mesh size changed node/element count "
                            f"({len(base_mesh.nodes)} → {len(new_mesh.nodes)} nodes). "
                            "Each step's own node IDs, coordinates, and element "
                            "connectivity are tracked separately, so stationary-study "
                            "postprocessing (contour/deformed/table/animation/line-vs-"
                            "parameter) stays correctly matched per step. The one "
                            "remaining exception: a TRANSIENT study run under this same "
                            "sweep still shares one mesh across all sweep rows in its "
                            "combined result file — prefer scalar summary quantities "
                            "there.")
                        warned_topology_change = True
                    mesh_for_step = new_mesh
                    logger.info(
                        f"  Sweep: re-meshed for {sweep_param}={sv} "
                        f"({len(mesh_for_step.nodes)} nodes, {len(mesh_for_step.elements)} elements)")

                for study_idx, study in enumerate(studies):
                    self._check_cancel()
                    completed_units = sweep_idx * n_studies + study_idx
                    base_pct = int(100 * completed_units / total_units)
                    sc = study_cfgs.get(study.id, {})
                    # Integration scheme is defined per named selection in
                    # Element Settings (fields['integration']) and read by the
                    # solvers per element. `gauss` here is only a legacy
                    # fallback default, so its absence is not an error.
                    gauss = sc.get('gauss', 'Enhanced')
                    tag = f"[{study.label}]" + (f" {sweep_param}={sv}" if sv is not None else "")
                    self.progress.emit(base_pct, f"Solving {tag} …")

                    def _make_prog(_tag, _completed, _total):
                        def _cb(pct, t):
                            self._check_cancel()
                            overall = int(100 * (_completed + pct/100.0) / _total)
                            self.progress.emit(min(overall, 99),
                                                f"{_tag}  {pct:5.1f}%  t={t:.4g} s")
                            logger.info(f"{_tag}  {pct:5.1f}%  t={t:.4g} s")
                        return _cb

                    # ── Transient solid (Newmark-β) ─────────────────────────
                    if (study.physics == "Solid Mechanics" and study.time_type == "Transient"):
                        tr = run_solid_transient(
                            mesh_for_step, study, mat_params,
                            named_sel_store=named_sel_store,
                            mat_assign_store=mat_assign_store,
                            mat_store=mat_store,
                            elem_settings_store=elem_settings_store,
                            progress_callback=_make_prog(tag, completed_units, total_units),
                            element_type=element_type,
                            study_store=study_store,
                            coupled_parents=coupled_results)
                        last_result = tr
                        if tr.success:
                            coupled_results[study.id] = tr
                            logger.info(f"{tag}  {tr.message}")
                            if is_sweep:
                                acc = owner._sweep_accumulator.setdefault(
                                    study.id, {"sweep_param": sweep_param,
                                               "sweep_values": [], "is_transient": True,
                                               "kind": "transient_solid",
                                               "save_times_list": [], "snapshots_list": [],
                                               "meshes": []})
                                acc["sweep_values"].append(float(sv))
                                acc["save_times_list"].append(list(tr.save_times))
                                acc["snapshots_list"].append(list(tr.snapshots))
                                # One mesh per SWEEP ROW (not per time-step —
                                # the whole transient run for this sv used the
                                # same mesh_for_step throughout), threaded to
                                # _save_transient_sweep_result_file() so it can
                                # save each row's own connectivity instead of
                                # assuming every row shares row 0's mesh.
                                acc["meshes"].append(mesh_for_step)
                            else:
                                owner._save_transient_result_file(
                                    study.id, tr.save_times, tr.snapshots, 'transient_solid')
                            if out_dir:
                                owner._write_transient_result(
                                    tr, out_dir, study, sv, sweep_param, 'transient_solid')
                        else:
                            logger.error(f"{tag}  FAILED: {tr.message}")
                        continue

                    # ── Transient thermal (Crank-Nicolson / generalised-θ) ──
                    elif (study.physics == "Heat Transfer" and study.time_type == "Transient"):
                        tr = run_thermal_transient(
                            mesh_for_step, study, mat_params,
                            named_sel_store=named_sel_store,
                            mat_assign_store=mat_assign_store,
                            mat_store=mat_store,
                            elem_settings_store=elem_settings_store,
                            progress_callback=_make_prog(tag, completed_units, total_units),
                            study_store=study_store,
                            coupled_parents=coupled_results)
                        last_result = tr
                        if tr.success:
                            coupled_results[study.id] = tr
                            logger.info(f"{tag}  {tr.message}")
                            if is_sweep:
                                acc = owner._sweep_accumulator.setdefault(
                                    study.id, {"sweep_param": sweep_param,
                                               "sweep_values": [], "is_transient": True,
                                               "kind": "transient_thermal",
                                               "save_times_list": [], "snapshots_list": [],
                                               "meshes": []})
                                acc["sweep_values"].append(float(sv))
                                acc["save_times_list"].append(list(tr.save_times))
                                acc["snapshots_list"].append(list(tr.snapshots))
                                # Same per-row mesh tracking as the transient
                                # solid branch above.
                                acc["meshes"].append(mesh_for_step)
                            else:
                                owner._save_transient_result_file(
                                    study.id, tr.save_times, tr.snapshots, 'transient_thermal')
                            if out_dir:
                                owner._write_transient_result(
                                    tr, out_dir, study, sv, sweep_param, 'transient_thermal')
                        else:
                            logger.error(f"{tag}  FAILED: {tr.message}")
                        continue

                    # ── Stationary heat transfer ────────────────────────────
                    elif study.physics == "Heat Transfer":
                        result = run_heat_transfer(
                            mesh_for_step, study, mat_params,
                            gauss=gauss, named_sel_store=named_sel_store,
                            mat_assign_store=mat_assign_store,
                            mat_store=mat_store,
                            elem_settings_store=elem_settings_store,
                            study_store=study_store,
                            coupled_parents=coupled_results)
                    # ── 1D stationary (beam/truss) ──────────────────────────
                    elif is_1d_mesh:
                        result = run_beam_truss(
                            mesh_for_step, study, mat_params,
                            gauss=gauss, named_sel_store=named_sel_store,
                            mat_assign_store=mat_assign_store,
                            mat_store=mat_store,
                            elem_settings_store=elem_settings_store,
                            element_type=element_type)
                    # ── 2D stationary solid ─────────────────────────────────
                    else:
                        result = run_solid_mechanics(
                            mesh_for_step, study, mat_params,
                            gauss=gauss, named_sel_store=named_sel_store,
                            mat_assign_store=mat_assign_store,
                            mat_store=mat_store,
                            elem_settings_store=elem_settings_store,
                            study_store=study_store,
                            coupled_parents=coupled_results)

                    last_result = result
                    if result.success:
                        coupled_results[study.id] = result
                        logger.info(f"{tag}  {result.message}")
                        if is_sweep:
                            acc = owner._sweep_accumulator.setdefault(
                                study.id, {"sweep_param": sweep_param,
                                           "sweep_values": [], "results": [],
                                           "meshes": []})
                            acc["sweep_values"].append(float(sv))
                            acc["results"].append(result)
                            # The mesh actually solved on for this step —
                            # identical to base_mesh unless remesh_on_sweep
                            # regenerated it above. Carried through to
                            # _save_sweep_result_file() so each step's own
                            # element connectivity can be saved alongside
                            # its values, instead of assuming every step
                            # shares one mesh.
                            acc["meshes"].append(mesh_for_step)
                        else:
                            owner._save_result_file(result, study.id)
                            logger.info(f"{tag}  Saved result for study_id={study.id}")
                        if out_dir:
                            owner._write_result(result, out_dir, study, sv, sweep_param)
                    else:
                        logger.error(f"{tag}  FAILED: {result.message}")

            if is_sweep:
                for sid, acc in owner._sweep_accumulator.items():
                    if acc.get("is_transient"):
                        owner._save_transient_sweep_result_file(
                            sid, acc["sweep_param"], acc["sweep_values"],
                            acc["kind"], acc["save_times_list"], acc["snapshots_list"],
                            acc.get("meshes"))
                    else:
                        owner._save_sweep_result_file(sid, acc["sweep_param"],
                                                      acc["sweep_values"], acc["results"],
                                                      acc.get("meshes"))

            self.progress.emit(100, "Solve complete.")
            self.finished.emit(last_result)

        except SolverCancelled:
            logger.warn("Solve cancelled by user.")
            self.progress.emit(0, "Cancelled.")
            self.finished.emit(None)
        except Exception as e:
            logger.error(f"Solver crashed: {e}\n" + traceback.format_exc())
            self.failed.emit(str(e))
        finally:
            # Always restore the swept parameter to its pre-sweep value —
            # a sweep is a temporary evaluation, not a permanent edit.
            if swept_param_obj is not None and orig_expr is not None:
                swept_param_obj.expr = orig_expr


class PlotCancelled(Exception):
    """Local alias of panels_postproc.PlotCancelled, raised internally to
    unwind out of a background plot job once the user has clicked
    'Cancel Plot'. Never surfaces past PlotWorker.run()."""
    pass


class PlotWorker(QObject):
    """Runs one heavy postproc "compute" step (a Contour fill, a Line
    Plot's time/parameter series, or an Animation's per-frame build) on a
    background thread, so a large mesh / high refinement / long transient
    result no longer freezes the GUI while it's being plotted — the same
    idea as SolveWorker above, applied to plotting instead of solving.

    `compute_fn` is a zero-Qt-touching callable(progress_cb, cancel_check)
    built by the caller (see MainWindow._pp_render_one) that returns
    whatever plain-data dict the corresponding Tab's apply_computed()/
    finish_render() expects. PlotWorker itself has no idea what kind of
    plot it's building — all of that lives in compute_fn's closure — it
    just supplies the thread, the progress signal, and cancellation.
    """
    progress = Signal(int, str)   # (0-100, status text)
    finished = Signal(object)     # the compute_fn's return value
    failed   = Signal(str)        # unhandled exception text

    def __init__(self, compute_fn):
        super().__init__()
        self._compute_fn = compute_fn
        self.cancel_event = threading.Event()

    def request_cancel(self):
        self.cancel_event.set()

    def _check_cancel(self):
        if self.cancel_event.is_set():
            raise PlotCancelled()

    def _on_progress(self, pct, text):
        self._check_cancel()
        self.progress.emit(pct, text)

    def run(self):
        try:
            result = self._compute_fn(self._on_progress, self._check_cancel)
            self.progress.emit(100, "Rendering…")
            self.finished.emit(result)
        except (PlotCancelled, _PostprocPlotCancelled):
            logger.warn("Plot cancelled by user.")
            self.finished.emit(None)
        except Exception as e:
            logger.error(f"Plot render crashed: {e}\n" + traceback.format_exc())
            self.failed.emit(str(e))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("COFFEE  ·  Computational Framework for Finite Element Engineers"); self.resize(1680,980); self.setStyleSheet(SS)
        # Wire the changed callback on the existing module-level kernel singleton.
        # We must NOT do kernel=OCCKernel() here — that would replace the object
        # that panels_geometry, canvas etc. already hold a reference to, breaking
        # the geometry refresh.  Instead we go through sys.modules.
        import importlib as _il, sys as _sys
        _kmod = _sys.modules.get('feaapp.kernel') or _il.import_module('feaapp.kernel')
        self._kmod = _kmod
        _kmod.kernel.changed = self._on_geo_changed
        ledger.ledger_changed=self._on_ledger_changed
        self._mesh=None
        self._solver_result = None   # last SolverResult (legacy, for canvas show_result)
        self._current_file: Optional[str] = None   # path of currently open .fea.zip
        # Accumulates parametric sweep results per study before writing the final npz.
        # Format: {study_id: {"sweep_values": [float,...], "results": [SolverResult,...]}}
        self._sweep_accumulator: Dict[int, dict] = {}
        # Temp directory for per-study result files — written on every solve,
        # read back by postproc renderers so they always see the latest run.
        import tempfile
        self._result_tmpdir = tempfile.mkdtemp(prefix="fea_results_")
        # Background solve state — kept alive on self so the QThread/worker
        # aren't garbage-collected mid-run; cleared once the solve finishes.
        self._solve_thread: Optional[QThread] = None
        self._solve_worker: Optional[SolveWorker] = None
        # Background plot state — same lifecycle pattern as the solve
        # thread above, for Contour/Line Plot/Animation renders that are
        # heavy enough to freeze the GUI otherwise (see PlotWorker).
        self._plot_thread: Optional[QThread] = None
        self._plot_worker: Optional[PlotWorker] = None
        # Renders requested while a plot job is already running (e.g.
        # _pp_render_all() looping over several postproc tabs after a
        # solve) are queued by instance id rather than dropped — the most
        # recent cfg for a given tab wins if it's requested twice before
        # its turn comes up.
        self._plot_queue: "OrderedDict[int, dict]" = OrderedDict()
        self._build_ui(); self._build_menubar(); self._wire_signals()
        self._register_console_commands()
        self.canvas.refresh_geometry()
        self.status.showMessage("Ready — use the Geometry tree to create entities")

    def _build_ui(self):
        cw=QWidget(); self.setCentralWidget(cw)
        root=QHBoxLayout(cw); root.setContentsMargins(0,0,0,0); root.setSpacing(0)
        self.tree=TreeNavigator(); root.addWidget(self.tree)

        # Outer vertical splitter: upper content vs console
        right_split=QSplitter(Qt.Vertical)

        # Inner horizontal splitter: options panel | canvas | inspector
        upper_split=QSplitter(Qt.Horizontal)
        upper_split.setHandleWidth(4)

        # Options panel (left column)
        self.stack=QStackedWidget(); self.stack.setObjectName("options_panel")
        self.stack.setMinimumWidth(220); self.stack.setMaximumWidth(500)
        self._panels={}
        PANEL_MAP={
            "params":ParametersPanel,
            "mat_model":MaterialModelingPanel,"mat_assign":MaterialAssignmentPanel,
            "named_sel":NamedSelectionsPanel,
            "meshing":MeshingPanel,"elem_settings":ElementSettingsPanel,"physics":PhysicsPanel,"solve":SolvePanel,"postproc":PostprocPanel,
            "geo_point":PointPanel,"geo_line":LinePanel,"geo_circle":CirclePanel,"geo_ellipse":EllipsePanel,
            "geo_surface":SurfacePanel,"geo_disk":DiskPanel,"geo_rect":RectanglePanel,
            "geo_union":UnionPanel,"geo_intersect":IntersectPanel,"geo_difference":DifferencePanel,"geo_fragment":FragmentPanel,
            "geo_translate":TranslatePanel,"geo_rotate":RotatePanel,"geo_dilate":DilatePanel,
            "geo_rebuild":RebuildPanel,
        }
        for key,cls in PANEL_MAP.items():
            w=_scroll_wrap(cls()); self._panels[key]=w; self.stack.addWidget(w)
        upper_split.addWidget(self.stack)

        # Canvas + postprocessing tabs (center)
        self.canvas_tabs = QTabWidget()
        self.canvas_tabs.setStyleSheet(
            f"QTabWidget::pane{{border:none;background:{C['bg0']};padding:0px;}}"
            f"QTabBar::tab{{background:{C['bg2']};color:{C['text_dim']};padding:5px 16px;"
            f"  border:1px solid {C['border']};border-bottom:none;"
            f"  border-radius:4px 4px 0 0;font-size:10px;}}"
            f"QTabBar::tab:selected{{background:{C['bg3']};color:{C['text_hi']};}}"
            f"QTabBar::tab:hover{{background:{C['bg3']};}}"
        )
        self.canvas=MeshCanvas()
        self.canvas_tabs.addTab(self.canvas, "🗺  Model")
        self._pp_tabs: dict = {}   # inst_id -> (tab_widget, settings_key)
        self.canvas_tabs.currentChanged.connect(self._on_canvas_tab_changed)
        upper_split.addWidget(self.canvas_tabs)

        # Inspector (right column)
        self.inspector=InspectorPanel()
        self.inspector.setMinimumWidth(220); self.inspector.setMaximumWidth(420)
        upper_split.addWidget(self.inspector)

        # Initial size proportions: 300 | stretch | 280
        upper_split.setSizes([300, 9000, 280])
        upper_split.setStretchFactor(0,0)
        upper_split.setStretchFactor(1,1)
        upper_split.setStretchFactor(2,0)

        self.console=ConsoleWidget()
        # Only a floor is enforced here — no ceiling — so the splitter handle
        # can be dragged the console up as far as the window allows (it used
        # to be capped at 260px, which made it impossible to see more than a
        # handful of console lines at once).
        self.console.setMinimumHeight(80)
        upper_split.setMinimumHeight(120)  # keep some canvas visible even
                                            # when the console is dragged tall
        right_split.addWidget(upper_split)
        right_split.addWidget(self.console)
        right_split.setStretchFactor(0,4); right_split.setStretchFactor(1,1)
        root.addWidget(right_split,stretch=1)
        self.status=QStatusBar(); self.setStatusBar(self.status)

        # ── Solve progress indicator (bottom-left corner, à la Ansys) ──────
        # QStatusBar.addWidget (not addPermanentWidget) places widgets on the
        # LEFT side, right next to the transient showMessage() text.
        self._solve_progress = QProgressBar()
        self._solve_progress.setFixedSize(160, 14)
        self._solve_progress.setRange(0, 100)
        self._solve_progress.setTextVisible(True)
        self._solve_progress.setStyleSheet(
            f"QProgressBar{{background:{C['bg2']};border:1px solid {C['border']};"
            f"border-radius:3px;font-size:9px;color:{C['text_dim']};text-align:center;}}"
            f"QProgressBar::chunk{{background:{C['accent']};border-radius:2px;}}")
        self._solve_progress.setVisible(False)
        self.status.addWidget(self._solve_progress)

        self._solve_cancel_btn = QPushButton("✕ Cancel Solve")
        self._solve_cancel_btn.setFixedHeight(18)
        self._solve_cancel_btn.setStyleSheet(
            f"QPushButton{{background:{C['bg3']};border:1px solid {C['red']};"
            f"border-radius:3px;color:{C['red']};font-size:9px;padding:1px 8px;}}"
            f"QPushButton:hover{{background:#2a1515;}}")
        self._solve_cancel_btn.clicked.connect(self._on_cancel_solve_clicked)
        self._solve_cancel_btn.setVisible(False)
        self.status.addWidget(self._solve_cancel_btn)

        # ── Plot progress indicator (bottom-left corner) ────────────────────
        # Same idea as the solve indicator above, for Contour / Line Plot /
        # Animation renders heavy enough to otherwise freeze the GUI while
        # they're being built (large mesh, high refinement, many transient
        # steps, or an animation with many frames).
        self._plot_progress = QProgressBar()
        self._plot_progress.setFixedSize(160, 14)
        self._plot_progress.setRange(0, 100)
        self._plot_progress.setTextVisible(True)
        self._plot_progress.setStyleSheet(
            f"QProgressBar{{background:{C['bg2']};border:1px solid {C['border']};"
            f"border-radius:3px;font-size:9px;color:{C['text_dim']};text-align:center;}}"
            f"QProgressBar::chunk{{background:{C['accent3']};border-radius:2px;}}")
        self._plot_progress.setVisible(False)
        self.status.addWidget(self._plot_progress)

        self._plot_cancel_btn = QPushButton("✕ Cancel Plot")
        self._plot_cancel_btn.setFixedHeight(18)
        self._plot_cancel_btn.setStyleSheet(
            f"QPushButton{{background:{C['bg3']};border:1px solid {C['red']};"
            f"border-radius:3px;color:{C['red']};font-size:9px;padding:1px 8px;}}"
            f"QPushButton:hover{{background:#2a1515;}}")
        self._plot_cancel_btn.clicked.connect(self._on_cancel_plot_clicked)
        self._plot_cancel_btn.setVisible(False)
        self.status.addWidget(self._plot_cancel_btn)

    def _build_menubar(self):
        mb = self.menuBar()
        mb.setStyleSheet(
            f"QMenuBar{{background:{C['bg1']};color:{C['text']};border-bottom:1px solid {C['border']};padding:2px;}}"
            f"QMenuBar::item{{background:transparent;padding:4px 10px;}}"
            f"QMenuBar::item:selected{{background:{C['bg3']};border-radius:4px;}}"
            f"QMenu{{background:{C['bg1']};color:{C['text']};border:1px solid {C['border']};}}"
            f"QMenu::item{{padding:5px 28px 5px 14px;}}"
            f"QMenu::item:selected{{background:{C['bg3']};}}"
            f"QMenu::separator{{height:1px;background:{C['border']};margin:4px 8px;}}"
        )

        # ── File ──────────────────────────────────────────────────────────────
        file_menu = mb.addMenu("File")
        act_new = QAction("New", self); act_new.setShortcut("Ctrl+N")
        act_new.triggered.connect(self._file_new); file_menu.addAction(act_new)
        act_open = QAction("Open…", self); act_open.setShortcut("Ctrl+O")
        act_open.triggered.connect(self._file_open); file_menu.addAction(act_open)
        file_menu.addSeparator()
        act_save = QAction("Save", self); act_save.setShortcut("Ctrl+S")
        act_save.triggered.connect(self._file_save); file_menu.addAction(act_save)
        act_saveas = QAction("Save As…", self); act_saveas.setShortcut("Ctrl+Shift+S")
        act_saveas.triggered.connect(self._file_save_as); file_menu.addAction(act_saveas)
        file_menu.addSeparator()
        act_exit = QAction("Exit", self); act_exit.setShortcut("Ctrl+Q")
        act_exit.triggered.connect(self.close); file_menu.addAction(act_exit)

        # ── Options — preferences only, no I/O ───────────────────────────────
        opt_menu = mb.addMenu("Options")
        act_prefs = QAction("Preferences…", self); act_prefs.setShortcut("Ctrl+,")
        act_prefs.triggered.connect(lambda: OptionsDialog(self).exec())
        opt_menu.addAction(act_prefs)

        # ── Help ──────────────────────────────────────────────────────────────
        help_menu = mb.addMenu("Help")
        act_docs = QAction("Documentation", self)
        act_docs.setShortcut("F2")
        act_docs.setStatusTip("Open the COFFEE documentation (opens at the page for the selected tree item)")
        act_docs.triggered.connect(self._open_documentation)
        help_menu.addAction(act_docs)
        act_cmds = QAction("Command Reference…", self)
        act_cmds.setShortcut("F1")
        act_cmds.triggered.connect(lambda: CommandReferenceDialog(cmd_registry, self).exec())
        help_menu.addAction(act_cmds)
        help_menu.addSeparator()
        act_about = QAction("About", self)
        act_about.triggered.connect(lambda: QMessageBox.information(
            self, "About", "COFFEE - Computational Framework for Finite Element Engineers\nv6 — Built with PySide6, gmsh, matplotlib, scipy"))
        help_menu.addAction(act_about)

    def _open_documentation(self):
        """Help > Documentation (F2): non-modal, single instance, opens at the
        page matching the currently selected navigator item."""
        def _cmd_ref(name=None):
            dlg = CommandReferenceDialog(cmd_registry, self)
            if name:
                dlg._search.setText(name)
            dlg.exec()
        win = getattr(self, "_docs_win", None)
        if win is None:
            win = self._docs_win = DocumentationWindow(cmd_registry, None, open_cmd_ref=_cmd_ref)
        item = self.tree.currentItem()
        key = item.data(0, Qt.UserRole) if item is not None else None
        win.show_page(page_for_tree_key(key, study_store))
        win.show(); win.raise_(); win.activateWindow()

    def _import_geo(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Import Geometry", "",
            "Geometry (*.brep *.step *.stp *.iges *.igs);;All Files (*)")
        if not path: return
        self._cmd_import_geometry(path)

    def _cmd_import_geometry(self, path: str):
        """Console/script equivalent of Rebuild ▸ Import Geometry (no file dialog)."""
        try:
            # Record entities before import so we know what is new
            before_pts  = set(t for _,t in gmsh.model.getEntities(0))
            before_crvs = set(t for _,t in gmsh.model.getEntities(1))
            before_sfs  = set(t for _,t in gmsh.model.getEntities(2))
            gmsh.model.occ.importShapes(path)
            gmsh.model.occ.synchronize()
            # Record new entities in ledger so they appear in the panels
            from .data_model import HistoryEntry
            new_pts  = [t for _,t in gmsh.model.getEntities(0) if t not in before_pts]
            new_crvs = [t for _,t in gmsh.model.getEntities(1) if t not in before_crvs]
            new_sfs  = [t for _,t in gmsh.model.getEntities(2) if t not in before_sfs]
            for t in new_pts:
                try:
                    x,y,z = gmsh.model.getValue(0, t, [])
                    ledger.record(HistoryEntry("point", f"Imported Point {t}",
                        [], [(0,t)], dict(x=round(x,8), y=round(y,8))))
                except: pass
            for t in new_crvs:
                ledger.record(HistoryEntry("line", f"Imported Curve {t}",
                    [], [(1,t)], dict()))
            for t in new_sfs:
                ledger.record(HistoryEntry("surface", f"Imported Surface {t}",
                    [], [(2,t)], dict()))
            kernel._rebuild_tess()
            self.canvas.refresh_geometry()
            msg = f"Imported: {os.path.basename(path)}"
            if new_pts or new_crvs or new_sfs:
                msg += f"  ({len(new_pts)} pts, {len(new_crvs)} surfaces, {len(new_sfs)} surfaces)"
            self.status.showMessage(msg)
            logger.info(msg)
        except Exception as e:
            QMessageBox.critical(self, "Import Failed", str(e))
            logger.error(f"Import failed: {e}")

    def _on_clear_geo(self):
        if not self._confirm_clear_geo():
            return
        self._cmd_clear_all_geometry()

    def _confirm_clear_geo(self) -> bool:
        r = QMessageBox.question(self, "Clear All Geometry",
            "This will remove all geometry entities and clear the ledger.\nContinue?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        return r == QMessageBox.Yes

    def _cmd_clear_all_geometry(self, confirm: bool = True):
        """Console/script equivalent of Rebuild ▸ Clear All Geometry (the
        actually-GUI-reachable clear, distinct from the standalone
        clear_geometry() kernel-only command)."""
        if confirm and not self._confirm_clear_geo():
            return
        kernel.reset()
        self._mesh = None
        self.canvas.refresh_geometry()
        self.status.showMessage("Geometry cleared.")

    def _run_solver(self):
        """Legacy entry point — called from tree action_solve."""
        self._run_solver_cfg({})

    def _run_solver_cfg(self, cfg: dict):
        """Validate and kick off a solve. The actual solving (all studies ×
        all sweep steps) runs on a background QThread via SolveWorker, so a
        long transient run no longer freezes the UI — a progress bar in the
        status bar (bottom-left) tracks it, with a Cancel button, the same
        way Ansys shows solve progress without blocking the interface."""
        if self._mesh is None:
            QMessageBox.warning(self, "No Mesh", "Generate a mesh first.")
            return
        if self._solve_thread is not None:
            QMessageBox.warning(self, "Solve In Progress",
                "A solve is already running. Wait for it to finish or cancel it first.")
            return
        studies = study_store.all()
        if not studies:
            QMessageBox.warning(self, "No Study", "Create a study first.")
            return

        # ── Pre-solve validation ──────────────────────────────────────────────
        ns_with_mat = {a.ns_id for a in mat_assign_store.all()}
        ns_with_esett = {e.ns_id for e in elem_settings_store.all()}

        mat_by_ns: dict = {}
        for a in mat_assign_store.all():
            mat_by_ns.setdefault(a.ns_id, []).append(a.mat_id)
        duplicate_mat = [ns_id for ns_id, mids in mat_by_ns.items() if len(mids) > 1]
        if duplicate_mat:
            names = [ns.name for ns_id in duplicate_mat
                     if (ns := named_sel_store.get(ns_id)) is not None]
            QMessageBox.warning(self, "Duplicate Material Assignments",
                "The following Named Selections have more than one material assigned:\n\n"
                + "\n".join(f"  • {n}" for n in names)
                + "\n\nRemove duplicates before solving.")
            return

        if not ns_with_mat and self._mesh and self._mesh.elements:
            QMessageBox.warning(self, "No Material Assignments",
                "No material has been assigned to any Named Selection.\n"
                "Assign a material under Material → Assignment before solving.")
            return

        # 1D element settings check
        is_1d_mesh = False
        if self._mesh and self._mesh.elements:
            sample = self._mesh.elements[0]
            nn_s = len(sample.node_ids)
            etype_s = str(getattr(sample, 'etype', '')).lower()
            is_1d_mesh = (nn_s in (2, 3) and 'tri' not in etype_s and 'quad' not in etype_s)
            if is_1d_mesh and not ns_with_esett:
                QMessageBox.warning(self, "Missing Element Settings",
                    "No element settings have been defined for any Named Selection.\n\n"
                    "Assign cross-section properties (A, I_z, beam theory) in "
                    "Element Settings before solving.")
                return

        # ── Determine element type (Truss/Beam) from mesh_cfg ────────────────
        element_type = None
        if hasattr(self, '_mesh_cfg') and self._mesh_cfg:
            etype = self._mesh_cfg.get('etype')
            if etype in ('Truss', 'Beam'):
                element_type = etype
        if DEBUG:
            print(f"[DEBUG] element_type = {element_type}")

        study_cfgs = {sc['study_id']: sc for sc in cfg.get('study_cfgs', [])}
        sweep = cfg.get('sweep')
        out_dir = cfg.get('output_dir', '')

        sweep_values = [None]
        sweep_param = None
        if sweep:
            sweep_param = sweep['param']
            sweep_values = sweep['values']
            logger.info(f"Parametric sweep: {sweep_param} over {len(sweep_values)} values "
                        f"— running across all {len(studies)} stud"
                        f"{'y' if len(studies)==1 else 'ies'} (including any coupled ones)")

        self._sweep_accumulator.clear()

        # ── Dispatch to background thread ───────────────────────────────────
        self._solve_thread = QThread(self)
        self._solve_worker = SolveWorker(
            owner=self, studies=studies, study_cfgs=study_cfgs,
            sweep_param=sweep_param, sweep_values=sweep_values,
            out_dir=out_dir, element_type=element_type,
            is_1d_mesh=is_1d_mesh, mesh=self._mesh)
        self._solve_worker.moveToThread(self._solve_thread)

        self._solve_thread.started.connect(self._solve_worker.run)
        self._solve_worker.progress.connect(self._on_solve_progress)
        self._solve_worker.finished.connect(self._on_solve_finished)
        self._solve_worker.failed.connect(self._on_solve_failed)
        # BlockingQueuedConnection: when a mesh-size sweep step needs a
        # re-mesh, the actual gmsh/OCC call happens HERE on the main thread
        # (same thread the rest of the app's geometry/mesh code runs on),
        # not on the solve worker's background thread. The worker's emit()
        # blocks until this slot returns, so the worker sees the finished
        # mesh (or the error) synchronously, as if it had called it directly.
        self._solve_worker.remesh_requested.connect(
            self._on_remesh_requested_blocking, Qt.BlockingQueuedConnection)
        # Tear the thread down once the worker signals completion, in
        # either the success or failure case.
        self._solve_worker.finished.connect(self._solve_thread.quit)
        self._solve_worker.failed.connect(self._solve_thread.quit)
        self._solve_thread.finished.connect(self._cleanup_solve_thread)

        self._set_solve_ui_busy(True)
        self._solve_thread.start()

    def _on_remesh_requested_blocking(self, cfg: dict, holder: dict):
        """Slot for SolveWorker.remesh_requested (Qt.BlockingQueuedConnection).
        Runs on the GUI thread while the solve worker's background thread
        waits — this is deliberately the ONLY place a parametric sweep
        touches gmsh/OCC, so the kernel is never driven from two threads at
        once. Mirrors _on_mesh_req(), minus anything that isn't safe/wanted
        mid-sweep (no cascade-clear confirmation dialogs, no touching
        self._mesh/self._mesh_cfg or repainting the canvas — this mesh is
        scoped to one sweep step, not a replacement for the model's mesh).
        Fills `holder` in place with {'mesh': Mesh} or {'error': str}."""
        # Same re-entrancy guard _on_mesh_req() uses: generate_mesh() calls
        # _sync(), which would otherwise fire _on_geo_changed → QTimer →
        # canvas repaint while we're still inside this blocking slot.
        _saved_changed = kernel.changed
        kernel.changed = None
        try:
            mesh = kernel.generate_mesh(
                msize=cfg['msize'], etype=cfg['etype'], eorder=cfg['eorder'],
                target_dim=cfg['dim'], algo=cfg['algo'],
                local_sizes=cfg.get('local_sizes', []))
            holder['mesh'] = mesh
        except Exception as e:
            logger.error(f"Sweep re-mesh failed: {e}\n" + traceback.format_exc())
            holder['error'] = str(e)
        finally:
            kernel.changed = _saved_changed

    def _set_solve_ui_busy(self, busy: bool):
        """Lock the controls that mutate model state a solve depends on
        (geometry/mesh/studies) while a background solve is running, and
        show/hide the bottom-left progress indicator. The rest of the UI
        (postproc of *previous* results, panning/zooming the canvas, the
        console, etc.) stays fully usable — this is deliberately not a
        blocking modal dialog."""
        self._solve_progress.setVisible(busy)
        self._solve_cancel_btn.setVisible(busy)
        if busy:
            self._solve_progress.setValue(0)
        for key in ("solve", "meshing", "geo_rebuild"):
            panel = self._panels.get(key)
            if panel is not None:
                panel.setEnabled(not busy)
        self.tree.setEnabled(not busy)

    def _on_cancel_solve_clicked(self):
        if self._solve_worker is not None:
            self._solve_worker.request_cancel()
            self._solve_cancel_btn.setEnabled(False)
            self.status.showMessage("Cancelling solve…")

    def _on_solve_progress(self, pct: int, text: str):
        self._solve_progress.setValue(pct)
        self.status.showMessage(text)

    def _on_solve_finished(self, last_result):
        self._solver_result = last_result
        if last_result and last_result.success:
            pp = self._panel_inner('postproc') if 'postproc' in self._panels else None
            if pp and hasattr(pp, 'update_status'):
                pp.update_status(self._mesh, last_result)
            self.status.showMessage("Solve complete.", 5000)
        elif last_result:
            QMessageBox.warning(self, "Solver Failed", last_result.message)
        else:
            self.status.showMessage("Solve cancelled.", 5000)
        self._set_solve_ui_busy(False)

    def _on_solve_failed(self, message: str):
        self._set_solve_ui_busy(False)
        QMessageBox.critical(self, "Solver Error",
            f"The solver raised an unexpected error:\n\n{message}\n\n"
            f"See the console for the full traceback.")

    def _cleanup_solve_thread(self):
        if self._solve_thread is not None:
            self._solve_thread.deleteLater()
        if self._solve_worker is not None:
            self._solve_worker.deleteLater()
        self._solve_thread = None
        self._solve_worker = None
        self._solve_cancel_btn.setEnabled(True)

    # ── Background plotting (Contour / Line Plot / Animation) ──────────────
    # Same QThread pattern as the solve path above, applied to the heavy
    # "compute" half of a postproc render (see _compute_contour_data(),
    # _compute_line_series(), and AnimationTab.build_job() in
    # panels_postproc.py) so a large mesh, high refinement, or a long
    # transient/sweep result no longer freezes the GUI while it's plotted.

    def _start_plot_job(self, inst_id: int, compute_fn, on_done, busy_text: str = "Plotting…"):
        """Kick off compute_fn(progress_cb, cancel_check) on a background
        QThread; on_done(result) is called back on the GUI thread once it
        finishes (result is None if the job was cancelled or produced
        nothing plottable — on_done should handle that gracefully, same as
        the tab's own synchronous render() does)."""
        if self._plot_thread is not None:
            self.status.showMessage(
                "A plot is already being generated — please wait or cancel it.", 4000)
            return
        self._plot_thread = QThread(self)
        self._plot_worker = PlotWorker(compute_fn)
        self._plot_worker.moveToThread(self._plot_thread)
        # Stash this job's context ON THE WORKER rather than capturing it in
        # a connect(lambda: ...). Qt's auto-connection only detects that a
        # signal crossed threads and needs a QueuedConnection when the slot
        # is a genuine bound method of a QObject living in the target
        # thread — a bare lambda has no such identity, so Qt silently falls
        # back to a DIRECT connection and runs the lambda (and everything
        # it calls: showMessage, progress bars, QMessageBox...) on the
        # *worker* thread. That's what produced the "Cannot create children
        # for a parent that is in a different thread" errors. Connecting to
        # real bound methods below (plus an explicit Qt.QueuedConnection,
        # belt-and-braces) keeps every GUI touch on the GUI thread.
        self._plot_worker.inst_id = inst_id
        self._plot_worker.on_done = on_done

        self._plot_thread.started.connect(self._plot_worker.run)
        self._plot_worker.progress.connect(self._on_plot_progress, Qt.QueuedConnection)
        self._plot_worker.finished.connect(self._on_plot_finished, Qt.QueuedConnection)
        self._plot_worker.failed.connect(self._on_plot_failed, Qt.QueuedConnection)
        # QThread.quit()/deleteLater() are explicitly documented as
        # thread-safe/queued-safe regardless of connection type, so these
        # two are fine as-is.
        self._plot_worker.finished.connect(self._plot_thread.quit)
        self._plot_worker.failed.connect(self._plot_thread.quit)
        self._plot_thread.finished.connect(self._cleanup_plot_thread)

        self._set_plot_ui_busy(True, busy_text)
        self._plot_thread.start()

    def _set_plot_ui_busy(self, busy: bool, text: str = "Plotting…"):
        """Show/hide the bottom-left plot-progress indicator. Deliberately
        does NOT lock down the rest of the UI — solving, editing geometry,
        or viewing a different postproc tab while a plot renders in the
        background is fine, since the tab being built holds its own data
        and isn't touched by anything else until finish_render()/
        apply_computed() land on the GUI thread."""
        self._plot_progress.setVisible(busy)
        self._plot_cancel_btn.setVisible(busy)
        if busy:
            self._plot_progress.setValue(0)
            self.status.showMessage(text)

    def _on_cancel_plot_clicked(self):
        if self._plot_worker is not None:
            self._plot_worker.request_cancel()
            self._plot_cancel_btn.setEnabled(False)
            self.status.showMessage("Cancelling plot…")

    def _on_plot_progress(self, pct: int, text: str):
        self._plot_progress.setValue(pct)
        self.status.showMessage(text)

    def _on_plot_finished(self, data):
        # inst_id isn't currently needed here (on_done already closes over
        # everything it needs), but is kept on the worker for symmetry/
        # future use (e.g. per-instance status messages).
        on_done = self._plot_worker.on_done if self._plot_worker is not None else None
        self._set_plot_ui_busy(False)
        if data is None:
            self.status.showMessage("Plot cancelled.", 4000)
            return
        if on_done is None:
            return
        try:
            on_done(data)
        except Exception as e:
            logger.error(f"Applying computed plot data failed: {e}\n" + traceback.format_exc())
            QMessageBox.critical(self, "Plot Error",
                f"Rendering the computed data failed:\n\n{e}\n\n"
                f"See the console for the full traceback.")
            return
        self.status.showMessage("Plot complete.", 3000)

    def _on_plot_failed(self, message: str):
        self._set_plot_ui_busy(False)
        QMessageBox.critical(self, "Plot Error",
            f"Building the plot raised an unexpected error:\n\n{message}\n\n"
            f"See the console for the full traceback.")

    def _cleanup_plot_thread(self):
        if self._plot_thread is not None:
            self._plot_thread.deleteLater()
        if self._plot_worker is not None:
            self._plot_worker.deleteLater()
        self._plot_thread = None
        self._plot_worker = None
        self._plot_cancel_btn.setEnabled(True)
        # Now that _plot_thread is clear, pop and start the next queued
        # render (if any) — see the queueing note in _pp_render_one().
        if self._plot_queue:
            next_inst_id, next_cfg = next(iter(self._plot_queue.items()))
            del self._plot_queue[next_inst_id]
            QTimer.singleShot(0, lambda: self._pp_render_one(next_inst_id, next_cfg))

    def _save_result_file(self, result, study_id: int):
        """Write result arrays to a temp .npz file keyed by study_id.
        Always overwrites so renderers always read the latest run."""
        path = os.path.join(self._result_tmpdir, f"study_{study_id}.npz")
        try:
            import json as _json
            # ── Thermal result ───────────────────────────────────────────
            if getattr(result, 'kind', '') == 'thermal':
                egm = getattr(result, 'elem_gauss_map', {})
                _ze = result.elem_gx * 0
                def _en(attr): return np.array(getattr(result, attr, []) or [], dtype=object)
                _atomic_savez(path,
                    result_kind       = np.array(['thermal']),
                    node_ids          = np.array(result.node_ids),
                    node_coords       = result.node_coords,
                    T                 = result.T,
                    node_gx           = result.node_gx,
                    node_gy           = result.node_gy,
                    node_gmag         = result.node_gmag,
                    node_qx           = result.node_qx,
                    node_qy           = result.node_qy,
                    node_qmag         = result.node_qmag,
                    elem_gx           = result.elem_gx,
                    elem_gy           = result.elem_gy,
                    elem_gmag         = result.elem_gmag,
                    elem_qx           = result.elem_qx,
                    elem_qy           = result.elem_qy,
                    elem_qmag         = result.elem_qmag,
                    elem_nodal_T      = _en('elem_nodal_T'),
                    elem_nodal_gx     = _en('elem_nodal_gx'),
                    elem_nodal_gy     = _en('elem_nodal_gy'),
                    elem_nodal_gmag   = _en('elem_nodal_gmag'),
                    elem_nodal_qx     = _en('elem_nodal_qx'),
                    elem_nodal_qy     = _en('elem_nodal_qy'),
                    elem_nodal_qmag   = _en('elem_nodal_qmag'),
                    elem_gauss_map    = np.array([_json.dumps(
                                            {str(k): v for k, v in egm.items()})]),
                )
                return
            # ── Solid / structural result ────────────────────────────────
            ur = result.ur if (hasattr(result,'ur') and result.ur is not None) else np.zeros(0)
            # elem_nodal_* are ragged (variable-length per element) — store as object arrays
            en_vm  = result.elem_nodal_vmises if result.elem_nodal_vmises else []
            en_sxx = result.elem_nodal_sxx    if result.elem_nodal_sxx    else []
            en_syy = result.elem_nodal_syy    if result.elem_nodal_syy    else []
            en_sxy = result.elem_nodal_sxy    if result.elem_nodal_sxy    else []
            en_exx = getattr(result, 'elem_nodal_exx',    []) or []
            en_eyy = getattr(result, 'elem_nodal_eyy',    []) or []
            en_exy = getattr(result, 'elem_nodal_exy',    []) or []
            en_s1  = getattr(result, 'elem_nodal_s1',     []) or []
            en_s2  = getattr(result, 'elem_nodal_s2',     []) or []
            en_s3  = getattr(result, 'elem_nodal_s3',     []) or []
            en_trc = getattr(result, 'elem_nodal_tresca', []) or []
            egm    = getattr(result, 'elem_gauss_map', {})
            _z_e   = result.elem_vmises * 0   # zero array same shape as elem arrays
            _atomic_savez(path,
                node_ids          = np.array(result.node_ids),
                node_coords       = result.node_coords,
                ux                = result.ux,
                uy                = result.uy,
                ur                = ur,
                reactions         = np.array([_reactions_to_json(result)]),
                u_mag             = result.u_mag,
                node_vmises       = result.node_vmises,
                node_sxx          = result.node_sxx,
                node_syy          = result.node_syy,
                node_sxy          = result.node_sxy,
                node_tresca       = getattr(result, 'node_tresca', result.node_vmises * 0),
                node_s1           = getattr(result, 'node_s1',     result.node_vmises * 0),
                node_s2           = getattr(result, 'node_s2',     result.node_vmises * 0),
                node_s3           = getattr(result, 'node_s3',     result.node_vmises * 0),
                node_exx          = getattr(result, 'node_exx',    result.node_vmises * 0),
                node_eyy          = getattr(result, 'node_eyy',    result.node_vmises * 0),
                node_exy          = getattr(result, 'node_exy',    result.node_vmises * 0),
                elem_vmises       = result.elem_vmises,
                elem_sxx          = _z_e + result.elem_sxx,
                elem_syy          = _z_e + result.elem_syy,
                elem_sxy          = _z_e + result.elem_sxy,
                elem_tresca       = _z_e + getattr(result, 'elem_tresca', _z_e),
                elem_s1           = _z_e + getattr(result, 'elem_s1',     _z_e),
                elem_s2           = _z_e + getattr(result, 'elem_s2',     _z_e),
                elem_s3           = _z_e + getattr(result, 'elem_s3',     _z_e),
                elem_exx          = _z_e + getattr(result, 'elem_exx',    _z_e),
                elem_eyy          = _z_e + getattr(result, 'elem_eyy',    _z_e),
                elem_exy          = _z_e + getattr(result, 'elem_exy',    _z_e),
                elem_nodal_vmises = np.array(en_vm,  dtype=object),
                elem_nodal_sxx    = np.array(en_sxx, dtype=object),
                elem_nodal_syy    = np.array(en_syy, dtype=object),
                elem_nodal_sxy    = np.array(en_sxy, dtype=object),
                elem_nodal_exx    = np.array(en_exx, dtype=object),
                elem_nodal_eyy    = np.array(en_eyy, dtype=object),
                elem_nodal_exy    = np.array(en_exy, dtype=object),
                elem_nodal_s1     = np.array(en_s1,  dtype=object),
                elem_nodal_s2     = np.array(en_s2,  dtype=object),
                elem_nodal_s3     = np.array(en_s3,  dtype=object),
                elem_nodal_tresca = np.array(en_trc, dtype=object),
                elem_gauss_map    = np.array([_json.dumps(
                                        {str(k): v for k, v in egm.items()})]),
            )
        except Exception as e:
            import traceback
            logger.error(f"Failed to save result file for study {study_id}: {e}\n"
                         + traceback.format_exc())

    def _save_transient_result_file(self, study_id: int,
                                     save_times: list,
                                     snapshots: list,
                                     kind: str = 'transient_solid'):
        """Write all transient time-steps into a single .npz keyed by study_id.

        Format:
          transient_times  — (n_steps,) float array
          result_kind      — ['transient_solid'] or ['transient_thermal']
          node_ids         — (N,) int array
          node_coords      — (N,2) float array
          For solid: ux/uy/ur/u_mag/node_vmises/node_sxx/…  each (n_steps, N)
          For thermal: T/node_gx/node_gy/…                   each (n_steps, N)

        The loader detects this format by the presence of 'transient_times'.
        """
        import json as _json
        path = os.path.join(self._result_tmpdir, f"study_{study_id}.npz")
        try:
            if not snapshots:
                logger.warn(f"No transient snapshots to save for study {study_id}")
                return

            n = len(snapshots)

            def _stack(attr, fallback=None):
                arrs = []
                for s in snapshots:
                    v = getattr(s, attr, fallback)
                    if v is None:
                        v = fallback if fallback is not None else np.zeros(0)
                    arrs.append(np.asarray(v, dtype=float))
                max_len = max(a.shape[0] for a in arrs) if arrs else 0
                padded  = [np.pad(a, (0, max_len - a.shape[0])) for a in arrs]
                return np.stack(padded, axis=0)

            s0 = snapshots[0]

            if kind == 'transient_thermal':
                _atomic_savez(path,
                    transient_times = np.array(save_times, dtype=float),
                    result_kind     = np.array([kind]),
                    node_ids        = np.array(s0.node_ids),
                    node_coords     = s0.node_coords,
                    T               = _stack('T'),
                    node_gx         = _stack('node_gx'),
                    node_gy         = _stack('node_gy'),
                    node_gmag       = _stack('node_gmag'),
                    node_qx         = _stack('node_qx', np.zeros(len(s0.node_ids))),
                    node_qy         = _stack('node_qy', np.zeros(len(s0.node_ids))),
                    node_qmag       = _stack('node_qmag', np.zeros(len(s0.node_ids))),
                )
            else:
                _z = np.zeros(len(s0.node_ids))
                _ze = np.zeros(len(s0.elem_vmises))
                # Explicit flag: does this run actually have rotation DOFs
                # (beam, dpn=3) or not (truss / 2-D continuum, dpn=2)?
                # Don't infer this from the 'ur' array contents later — a
                # truss's ur is zero-filled for shape consistency, which is
                # indistinguishable from a beam at rest unless we record the
                # intent explicitly here, at the only point that knows it.
                has_rotation = getattr(s0, 'ur', None) is not None

                def _en_stack(attr):
                    # Stack ragged per-element per-local-node arrays across
                    # time steps — same convention as _save_sweep_result_file
                    # and _save_result_file, so the loader can rebuild
                    # elem_nodal_* exactly. Without this, "No averaging"
                    # contour rendering (which needs elem_nodal_*) has
                    # nothing to read back for a transient result, even
                    # though every snapshot computed it correctly in memory.
                    all_steps = []
                    for s in snapshots:
                        lst = getattr(s, attr, []) or []
                        all_steps.append(np.array(lst, dtype=object))
                    return np.array(all_steps, dtype=object)

                _atomic_savez(path,
                    transient_times  = np.array(save_times, dtype=float),
                    result_kind      = np.array([kind]),
                    has_rotation     = np.array([1 if has_rotation else 0]),
                    node_ids         = np.array(s0.node_ids),
                    node_coords      = s0.node_coords,
                    ux               = _stack('ux'),
                    uy               = _stack('uy'),
                    ur               = _stack('ur', _z),
                    u_mag            = _stack('u_mag'),
                    node_vmises      = _stack('node_vmises'),
                    node_sxx         = _stack('node_sxx'),
                    node_syy         = _stack('node_syy'),
                    node_sxy         = _stack('node_sxy'),
                    node_tresca      = _stack('node_tresca', _z),
                    node_s1          = _stack('node_s1', _z),
                    node_s2          = _stack('node_s2', _z),
                    node_s3          = _stack('node_s3', _z),
                    node_exx         = _stack('node_exx', _z),
                    node_eyy         = _stack('node_eyy', _z),
                    node_exy         = _stack('node_exy', _z),
                    elem_vmises      = _stack('elem_vmises'),
                    elem_sxx         = _stack('elem_sxx', _ze),
                    elem_syy         = _stack('elem_syy', _ze),
                    elem_sxy         = _stack('elem_sxy', _ze),
                    elem_tresca      = _stack('elem_tresca', _ze),
                    elem_s1          = _stack('elem_s1', _ze),
                    elem_s2          = _stack('elem_s2', _ze),
                    elem_s3          = _stack('elem_s3', _ze),
                    elem_exx         = _stack('elem_exx', _ze),
                    elem_eyy         = _stack('elem_eyy', _ze),
                    elem_exy         = _stack('elem_exy', _ze),
                    elem_nodal_vmises = _en_stack('elem_nodal_vmises'),
                    elem_nodal_sxx    = _en_stack('elem_nodal_sxx'),
                    elem_nodal_syy    = _en_stack('elem_nodal_syy'),
                    elem_nodal_sxy    = _en_stack('elem_nodal_sxy'),
                    elem_nodal_exx    = _en_stack('elem_nodal_exx'),
                    elem_nodal_eyy    = _en_stack('elem_nodal_eyy'),
                    elem_nodal_exy    = _en_stack('elem_nodal_exy'),
                    elem_nodal_s1     = _en_stack('elem_nodal_s1'),
                    elem_nodal_s2     = _en_stack('elem_nodal_s2'),
                    elem_nodal_s3     = _en_stack('elem_nodal_s3'),
                    elem_nodal_tresca = _en_stack('elem_nodal_tresca'),
                )
            logger.info(f"Transient result written → {path}  ({n} snapshots)")
        except Exception as e:
            import traceback
            logger.error(f"Failed to save transient result for study {study_id}: {e}\n"
                         + traceback.format_exc())

    def _save_transient_sweep_result_file(self, study_id: int, sweep_param: str,
                                          sweep_values: list, kind: str,
                                          save_times_list: list,
                                          snapshots_list: list,
                                          meshes: Optional[list] = None):
        """Write a parametric sweep of transient runs into one .npz, combining
        the sweep dimension and the time dimension.

        Format:
          sweep_meta        — json {sweep_param, sweep_values}   (marks: sweep)
          transient_times   — (n_sweep, max_steps) float array   (marks: transient)
          result_kind       — ['transient_solid'] or ['transient_thermal']
          node_ids/node_coords/mesh_elems — ragged, one entry per SWEEP ROW
              (mesh is constant across time within one row — a transient run
              doesn't remesh mid-run — so unlike the time axis there's only
              one connectivity per row, not per (row, time) cell)
          For solid: ux/uy/ur/u_mag/node_vmises/…  each ragged (n_sweep,),
              every row itself a (row_steps, N_row) array
          For thermal: T/node_gx/node_gy/…          same ragged shape

        Sweep runs whose own time settings produced fewer steps than the
        longest run are padded, WITHIN their own row, by repeating their
        last available step (and its time value) up to max_steps. Rows are
        never padded/truncated against EACH OTHER in the node dimension —
        a mesh-size sweep genuinely gives different rows a different node
        count, and node i in one row's mesh isn't node i in another's; see
        _save_sweep_result_file()'s docstring for the same principle
        applied to the (simpler) stationary-sweep case.

        Detected on load by the presence of BOTH 'sweep_meta' and
        'transient_times'.
        """
        import json as _json
        path = os.path.join(self._result_tmpdir, f"study_{study_id}.npz")
        try:
            non_empty = [s for s in snapshots_list if s]
            if not non_empty:
                logger.warn(f"No transient sweep snapshots to save for study {study_id}")
                return
            n_sweep   = len(snapshots_list)
            max_steps = max(len(s) for s in snapshots_list)
            if max_steps == 0:
                logger.warn(f"No transient sweep snapshots to save for study {study_id}")
                return
            s0 = non_empty[0][0]

            def _to_ragged(sweep_rows):
                """Force a genuinely 1D (n_sweep,) object array — one entry
                per sweep row, each entry kept exactly as built — instead of
                letting np.array(sweep_rows, dtype=object) guess the shape.
                That guess is safe when rows are 1D (see
                _save_sweep_result_file()'s docstring) but NOT here: each
                row here is itself a 2D (row_steps, N_row) array, and numpy
                raises a hard ValueError (rather than falling back to
                ragged) when rows share row_steps but differ in N_row —
                exactly what a mesh-size sweep produces. np.empty(...,
                dtype=object) + per-index assignment sidesteps numpy's
                shape-inference entirely, so it's correct regardless of
                whether rows happen to agree in shape or not."""
                out = np.empty(len(sweep_rows), dtype=object)
                for i, row in enumerate(sweep_rows):
                    out[i] = row
                return out

            def _stack3(attr, fallback=None):
                """Build one (row_steps, N_row) array per sweep row, padded
                to max_steps within the row, then a RAGGED (dtype=object)
                array over the sweep axis via _to_ragged() — never padded/
                truncated across rows, unlike the old version of this
                function. Reading a single row back (arr[sw_idx]) works the
                same regardless of whether rows agree in shape or not."""
                sweep_rows = []
                for snaps in snapshots_list:
                    steps = []
                    for s in snaps:
                        v = getattr(s, attr, fallback)
                        if v is None:
                            v = fallback if fallback is not None else np.zeros(0)
                        steps.append(np.asarray(v, dtype=float))
                    if not steps:
                        steps = [np.zeros(len(s0.node_ids), dtype=float)]
                    while len(steps) < max_steps:
                        steps.append(steps[-1])
                    sweep_rows.append(np.stack(steps, axis=0))
                return _to_ragged(sweep_rows)

            def _stack_mesh_elems_rows():
                """One JSON-encoded element list per SWEEP ROW (mesh is fixed
                for that row's whole transient run). 'null' for a row whose
                mesh wasn't supplied — reader falls back to whatever mesh it
                would otherwise use, same as before this existed."""
                if not meshes or len(meshes) != n_sweep:
                    return np.array(['null'] * n_sweep)
                out = []
                for m in meshes:
                    if m is None:
                        out.append('null')
                        continue
                    elem_list = [[int(e.id), str(e.etype),
                                  [int(x) for x in e.node_ids], int(getattr(e, 'entity_tag', 0))]
                                 for e in m.elements]
                    out.append(_json.dumps(elem_list))
                return np.array(out)

            def _row_node_ids_coords():
                """Per-sweep-row node_ids/node_coords, taken from that row's
                own first snapshot (falls back to s0 for a row that has no
                snapshots at all, e.g. a failed step)."""
                ids_rows, coords_rows = [], []
                for snaps in snapshots_list:
                    s_ref = snaps[0] if snaps else s0
                    ids_rows.append(np.asarray(s_ref.node_ids))
                    coords_rows.append(np.asarray(s_ref.node_coords))
                return (np.array(ids_rows, dtype=object),
                        np.array(coords_rows, dtype=object))

            node_ids_rows, node_coords_rows = _row_node_ids_coords()
            mesh_elems_rows = _stack_mesh_elems_rows()

            times_rows = []
            for times in save_times_list:
                t = list(times)
                while len(t) < max_steps:
                    t.append(t[-1] if t else 0.0)
                times_rows.append(t)
            times_arr = np.array(times_rows, dtype=float)  # (n_sweep, max_steps)

            meta = _json.dumps({"sweep_param": sweep_param, "sweep_values": sweep_values})

            if kind == 'transient_thermal':
                _atomic_savez(path,
                    sweep_meta      = np.array([meta]),
                    transient_times = times_arr,
                    result_kind     = np.array([kind]),
                    node_ids        = node_ids_rows,
                    node_coords     = node_coords_rows,
                    mesh_elems      = mesh_elems_rows,
                    T               = _stack3('T'),
                    node_gx         = _stack3('node_gx'),
                    node_gy         = _stack3('node_gy'),
                    node_gmag       = _stack3('node_gmag'),
                    node_qx         = _stack3('node_qx', np.zeros(len(s0.node_ids))),
                    node_qy         = _stack3('node_qy', np.zeros(len(s0.node_ids))),
                    node_qmag       = _stack3('node_qmag', np.zeros(len(s0.node_ids))),
                )
            else:
                _z  = np.zeros(len(s0.node_ids))
                _ze = np.zeros(len(s0.elem_vmises))
                has_rotation = getattr(s0, 'ur', None) is not None

                def _en_stack3(attr):
                    # Ragged per-element per-local-node arrays, stacked over
                    # (sweep, time) like the other elem_nodal_* savers, so
                    # "No averaging" contour rendering also works for a
                    # transient result loaded from a parametric sweep.
                    sweep_rows = []
                    for snaps in snapshots_list:
                        steps = []
                        for s in snaps:
                            lst = getattr(s, attr, []) or []
                            steps.append(np.array(lst, dtype=object))
                        if not steps:
                            steps = [np.array([], dtype=object)]
                        while len(steps) < max_steps:
                            steps.append(steps[-1])
                        sweep_rows.append(np.array(steps, dtype=object))
                    # _to_ragged(), not np.array(sweep_rows, dtype=object)
                    # directly: each row here is itself a (max_steps, N_row)
                    # object array, so this hits the exact same numpy
                    # shape-inference trap _stack3() does when N_row differs
                    # across rows (a mesh-size sweep) but max_steps happens
                    # to coincide.
                    return _to_ragged(sweep_rows)

                _atomic_savez(path,
                    sweep_meta      = np.array([meta]),
                    transient_times = times_arr,
                    result_kind     = np.array([kind]),
                    has_rotation    = np.array([1 if has_rotation else 0]),
                    node_ids        = node_ids_rows,
                    node_coords     = node_coords_rows,
                    mesh_elems      = mesh_elems_rows,
                    ux              = _stack3('ux'),
                    uy              = _stack3('uy'),
                    ur              = _stack3('ur', _z),
                    u_mag           = _stack3('u_mag'),
                    node_vmises     = _stack3('node_vmises'),
                    node_sxx        = _stack3('node_sxx'),
                    node_syy        = _stack3('node_syy'),
                    node_sxy        = _stack3('node_sxy'),
                    node_tresca     = _stack3('node_tresca', _z),
                    node_s1         = _stack3('node_s1', _z),
                    node_s2         = _stack3('node_s2', _z),
                    node_s3         = _stack3('node_s3', _z),
                    node_exx        = _stack3('node_exx', _z),
                    node_eyy        = _stack3('node_eyy', _z),
                    node_exy        = _stack3('node_exy', _z),
                    elem_vmises     = _stack3('elem_vmises'),
                    elem_sxx        = _stack3('elem_sxx', _ze),
                    elem_syy        = _stack3('elem_syy', _ze),
                    elem_sxy        = _stack3('elem_sxy', _ze),
                    elem_tresca     = _stack3('elem_tresca', _ze),
                    elem_s1         = _stack3('elem_s1', _ze),
                    elem_s2         = _stack3('elem_s2', _ze),
                    elem_s3         = _stack3('elem_s3', _ze),
                    elem_exx        = _stack3('elem_exx', _ze),
                    elem_eyy        = _stack3('elem_eyy', _ze),
                    elem_exy        = _stack3('elem_exy', _ze),
                    elem_nodal_vmises = _en_stack3('elem_nodal_vmises'),
                    elem_nodal_sxx    = _en_stack3('elem_nodal_sxx'),
                    elem_nodal_syy    = _en_stack3('elem_nodal_syy'),
                    elem_nodal_sxy    = _en_stack3('elem_nodal_sxy'),
                    elem_nodal_exx    = _en_stack3('elem_nodal_exx'),
                    elem_nodal_eyy    = _en_stack3('elem_nodal_eyy'),
                    elem_nodal_exy    = _en_stack3('elem_nodal_exy'),
                    elem_nodal_s1     = _en_stack3('elem_nodal_s1'),
                    elem_nodal_s2     = _en_stack3('elem_nodal_s2'),
                    elem_nodal_s3     = _en_stack3('elem_nodal_s3'),
                    elem_nodal_tresca = _en_stack3('elem_nodal_tresca'),
                )
            logger.info(f"Transient sweep result written → {path}  "
                        f"({n_sweep} sweep steps × up to {max_steps} time steps)")
        except Exception as e:
            import traceback
            logger.error(f"Failed to save transient sweep result for study {study_id}: {e}\n"
                         + traceback.format_exc())

    def _save_sweep_result_file(self, study_id: int, sweep_param: str,
                               sweep_values: list, results: list,
                               meshes: Optional[list] = None):
        """Write all sweep steps for one study into a single .npz file.

        Every per-node/per-element quantity — including node_ids,
        node_coords, and (when `meshes` is supplied) each step's own
        element connectivity — is stored as a RAGGED array: one Python
        object per sweep step, indexed along axis 0 only. This is
        deliberate, not a workaround: a mesh-size sweep genuinely produces
        a different node/element count (and numbering) at each step, so
        step i's values must never be padded/truncated to line up with
        step j's node_ids — that would silently pair a value from one mesh
        with the wrong physical node. Reading a ragged array back at a
        single index (d['ux'][idx]) is exactly the same operation it
        always was for the already-ragged elem_nodal_* fields; nothing
        downstream has to know some sweeps are same-mesh and some aren't.

        `meshes[i]`, when given, is the actual Mesh solved on for step i
        (SolverResult/ThermalResult don't carry element connectivity
        themselves — only node-indexed field data — so the mesh has to be
        passed in separately). Its element list is saved as `mesh_elems`,
        which _load_result_file() uses to reconstruct a full per-step Mesh
        (attached as `result.mesh`) so contour/deformed/animation
        rendering — which needs connectivity, not just values — can use
        the mesh that was actually solved on for that step instead of
        whatever mesh happens to be loaded in the GUI right now."""
        import json as _json
        path = os.path.join(self._result_tmpdir, f"study_{study_id}.npz")
        try:
            if not results:
                return
            is_thermal = getattr(results[0], 'kind', '') == 'thermal'
            n = len(results)

            def _stack(attr, fallback=None):
                arrs = []
                for r in results:
                    v = getattr(r, attr, fallback)
                    if v is None:
                        v = fallback if fallback is not None else np.zeros(0)
                    arrs.append(np.asarray(v, dtype=float))
                # Ragged (dtype=object): each step keeps its OWN length —
                # see the docstring above for why this must never be padded
                # to a shared length across steps.
                return np.array(arrs, dtype=object)

            def _stack_gauss_map(attr='elem_gauss_map'):
                return np.array([_json.dumps(
                    {str(k): v for k, v in (getattr(r, attr, {}) or {}).items()})
                    for r in results])

            def _stack_mesh_elems():
                """One JSON-encoded element list per sweep step: [[id, etype,
                node_ids, entity_tag], ...]. None (as the literal string
                'null') for a step whose mesh wasn't supplied — the reader
                treats that step as having no reconstructable connectivity
                and falls back to the caller-provided mesh, same as before
                this existed."""
                if not meshes or len(meshes) != n:
                    return np.array(['null'] * n)
                out = []
                for m in meshes:
                    if m is None:
                        out.append('null')
                        continue
                    elem_list = [[int(e.id), str(e.etype),
                                  [int(x) for x in e.node_ids], int(getattr(e, 'entity_tag', 0))]
                                 for e in m.elements]
                    out.append(_json.dumps(elem_list))
                return np.array(out)

            node_ids_arr    = np.array([np.asarray(r.node_ids) for r in results], dtype=object)
            node_coords_arr = np.array([np.asarray(r.node_coords) for r in results], dtype=object)
            mesh_elems_arr  = _stack_mesh_elems()

            meta = _json.dumps({"sweep_param": sweep_param,
                                 "sweep_values": sweep_values})
            meta_arr = np.array([meta])

            if is_thermal:
                def _en_stack(attr):
                    # Stack ragged per-element per-node arrays across sweep steps
                    all_steps = []
                    for r in results:
                        lst = getattr(r, attr, []) or []
                        all_steps.append(np.array(lst, dtype=object))
                    return np.array(all_steps, dtype=object)

                _atomic_savez(path,
                    result_kind         = np.array(['thermal']),
                    sweep_meta          = meta_arr,
                    node_ids            = node_ids_arr,
                    node_coords         = node_coords_arr,
                    mesh_elems          = mesh_elems_arr,
                    T                   = _stack('T'),
                    node_gx             = _stack('node_gx'),
                    node_gy             = _stack('node_gy'),
                    node_gmag           = _stack('node_gmag'),
                    node_qx             = _stack('node_qx'),
                    node_qy             = _stack('node_qy'),
                    node_qmag           = _stack('node_qmag'),
                    elem_gx             = _stack('elem_gx'),
                    elem_gy             = _stack('elem_gy'),
                    elem_gmag           = _stack('elem_gmag'),
                    elem_qx             = _stack('elem_qx'),
                    elem_qy             = _stack('elem_qy'),
                    elem_qmag           = _stack('elem_qmag'),
                    elem_nodal_T        = _en_stack('elem_nodal_T'),
                    elem_nodal_gx       = _en_stack('elem_nodal_gx'),
                    elem_nodal_gy       = _en_stack('elem_nodal_gy'),
                    elem_nodal_gmag     = _en_stack('elem_nodal_gmag'),
                    elem_nodal_qx       = _en_stack('elem_nodal_qx'),
                    elem_nodal_qy       = _en_stack('elem_nodal_qy'),
                    elem_nodal_qmag     = _en_stack('elem_nodal_qmag'),
                    elem_gauss_map      = _stack_gauss_map(),
                )
            else:
                ur0 = results[0].ur
                has_ur = ur0 is not None and len(ur0) > 0

                def _en_stack(attr):
                    all_steps = []
                    for r in results:
                        lst = getattr(r, attr, []) or []
                        all_steps.append(np.array(lst, dtype=object))
                    return np.array(all_steps, dtype=object)

                _z = results[0].elem_vmises * 0
                save_kwargs = dict(
                    sweep_meta          = meta_arr,
                    has_rotation        = np.array([1 if has_ur else 0]),
                    node_ids            = node_ids_arr,
                    node_coords         = node_coords_arr,
                    mesh_elems          = mesh_elems_arr,
                    ux                  = _stack('ux'),
                    uy                  = _stack('uy'),
                    ur                  = _stack('ur', fallback=np.zeros(len(results[0].node_ids))),
                    reactions           = np.array([_reactions_to_json(r) for r in results]),
                    u_mag               = _stack('u_mag'),
                    node_vmises         = _stack('node_vmises'),
                    node_sxx            = _stack('node_sxx'),
                    node_syy            = _stack('node_syy'),
                    node_sxy            = _stack('node_sxy'),
                    node_tresca         = _stack('node_tresca', results[0].node_vmises*0),
                    node_s1             = _stack('node_s1',     results[0].node_vmises*0),
                    node_s2             = _stack('node_s2',     results[0].node_vmises*0),
                    node_s3             = _stack('node_s3',     results[0].node_vmises*0),
                    node_exx            = _stack('node_exx',    results[0].node_vmises*0),
                    node_eyy            = _stack('node_eyy',    results[0].node_vmises*0),
                    node_exy            = _stack('node_exy',    results[0].node_vmises*0),
                    elem_vmises         = _stack('elem_vmises'),
                    elem_sxx            = _stack('elem_sxx', _z),
                    elem_syy            = _stack('elem_syy', _z),
                    elem_sxy            = _stack('elem_sxy', _z),
                    elem_tresca         = _stack('elem_tresca', _z),
                    elem_s1             = _stack('elem_s1',   _z),
                    elem_s2             = _stack('elem_s2',   _z),
                    elem_s3             = _stack('elem_s3',   _z),
                    elem_exx            = _stack('elem_exx',  _z),
                    elem_eyy            = _stack('elem_eyy',  _z),
                    elem_exy            = _stack('elem_exy',  _z),
                    elem_nodal_vmises   = _en_stack('elem_nodal_vmises'),
                    elem_nodal_sxx      = _en_stack('elem_nodal_sxx'),
                    elem_nodal_syy      = _en_stack('elem_nodal_syy'),
                    elem_nodal_sxy      = _en_stack('elem_nodal_sxy'),
                    elem_nodal_exx      = _en_stack('elem_nodal_exx'),
                    elem_nodal_eyy      = _en_stack('elem_nodal_eyy'),
                    elem_nodal_exy      = _en_stack('elem_nodal_exy'),
                    elem_nodal_s1       = _en_stack('elem_nodal_s1'),
                    elem_nodal_s2       = _en_stack('elem_nodal_s2'),
                    elem_nodal_s3       = _en_stack('elem_nodal_s3'),
                    elem_nodal_tresca   = _en_stack('elem_nodal_tresca'),
                    elem_gauss_map      = _stack_gauss_map(),
                )
                _atomic_savez(path, **save_kwargs)
            logger.info(f"Sweep result file written: {path}  ({n} steps)")
        except Exception as e:
            import traceback
            logger.error(f"Failed to save sweep result for study {study_id}: {e}\n" + traceback.format_exc())

    def _load_result_file(self, study_id: int, sweep_index: int = -1):
        """Load a previously saved result from disk.

        If the file contains a parametric sweep (sweep_meta key present):
          - sweep_index == -1  → return a SweepResultSet (all steps)
          - sweep_index >= 0   → return the single-step result at that index
        Returns None if not found.
        """
        path = os.path.join(self._result_tmpdir, f"study_{study_id}.npz")
        if not os.path.exists(path):
            return None
        try:
            import json as _json
            # Low-memory lazy reader (see _CachedNpz): no whole-file copy,
            # no lingering file handle, per-step rows read on demand.
            d = _CachedNpz(path)

            # ── Combined sweep + transient file detection ──────────────────
            # Must be checked BEFORE the plain-sweep branch below, since a
            # combined file also carries 'sweep_meta'.
            if "sweep_meta" in d and "transient_times" in d:
                meta = _json.loads(str(d["sweep_meta"][0]))
                sw_param  = meta.get("sweep_param", "")
                sw_values = meta.get("sweep_values", [])
                n_sweep   = len(sw_values)
                times_2d  = d["transient_times"]          # (n_sweep, max_steps)
                max_steps = times_2d.shape[1] if times_2d.ndim == 2 and n_sweep else 0
                tr_kind   = (str(d["result_kind"][0])
                            if "result_kind" in d else "transient_solid")
                is_th_tr  = (tr_kind == "transient_thermal")

                def _reconstruct_mesh_row(sw_idx):
                    """Rebuild the Mesh actually solved on for sweep row
                    sw_idx (constant across that row's time steps), from its
                    own node_ids/node_coords plus its 'mesh_elems' entry —
                    see _save_transient_sweep_result_file(). None for a file
                    saved without 'mesh_elems', or a row whose entry is the
                    literal 'null'; callers fall back to whatever mesh
                    they'd otherwise have used."""
                    if "mesh_elems" not in d or sw_idx >= len(d["mesh_elems"]):
                        return None
                    raw_elems = str(d["mesh_elems"][sw_idx])
                    if raw_elems == 'null':
                        return None
                    try:
                        elem_list = _json.loads(raw_elems)
                        nids_i = d["node_ids"][sw_idx]
                        coords_i = d["node_coords"][sw_idx]
                        m = Mesh()
                        for nid, c in zip(nids_i, coords_i):
                            m.nodes[int(nid)] = MeshNode(int(nid), float(c[0]), float(c[1]))
                        for eid, etype, e_nids, etag in elem_list:
                            m.elements.append(MeshElement(int(eid), etype,
                                              [int(x) for x in e_nids], int(etag)))
                        return m
                    except Exception as e:
                        logger.warn(f"Could not reconstruct mesh for sweep row {sw_idx}: {e}")
                        return None

                def _extract_combined(sw_idx, t_idx):
                    sw_idx = min(max(sw_idx, 0), n_sweep - 1)
                    t_idx  = min(max(t_idx, 0), max_steps - 1)
                    # node_ids/node_coords/mesh are per SWEEP ROW (mesh is
                    # constant across time within one row — see
                    # _save_transient_sweep_result_file()), while every
                    # value field is ragged-over-sweep-then-indexed-by-time:
                    # d[attr][sw_idx][t_idx], not the old d[attr][sw_idx, t_idx]
                    # tuple index, which only worked when axis 0 was a
                    # regular (non-ragged) array.
                    node_ids_row    = np.asarray(d["node_ids"][sw_idx]).tolist()
                    node_coords_row = d["node_coords"][sw_idx]
                    mesh_row        = _reconstruct_mesh_row(sw_idx)
                    if is_th_tr:
                        from .solver import ThermalResult
                        r = ThermalResult(); r.success = True
                        r.node_ids    = node_ids_row
                        r.node_coords = node_coords_row
                        r.mesh        = mesh_row
                        r.T           = d["T"][sw_idx][t_idx]
                        _z = r.T * 0
                        r.node_gx   = d["node_gx"][sw_idx][t_idx]   if "node_gx"   in d else _z
                        r.node_gy   = d["node_gy"][sw_idx][t_idx]   if "node_gy"   in d else _z
                        r.node_gmag = d["node_gmag"][sw_idx][t_idx] if "node_gmag" in d else _z
                        r.node_qx   = d["node_qx"][sw_idx][t_idx]   if "node_qx"   in d else _z
                        r.node_qy   = d["node_qy"][sw_idx][t_idx]   if "node_qy"   in d else _z
                        r.node_qmag = d["node_qmag"][sw_idx][t_idx] if "node_qmag" in d else _z
                        r.elem_gx   = np.zeros(0); r.elem_gy   = np.zeros(0)
                        r.elem_gmag = np.zeros(0); r.elem_qx   = np.zeros(0)
                        r.elem_qy   = np.zeros(0); r.elem_qmag = np.zeros(0)
                        r.elem_gauss_map = {}
                        r.kind = 'thermal'
                        return r
                    else:
                        r = SolverResult(); r.success = True
                        r.node_ids    = node_ids_row
                        r.node_coords = node_coords_row
                        r.mesh        = mesh_row
                        r.ux          = d["ux"][sw_idx][t_idx]; r.uy = d["uy"][sw_idx][t_idx]
                        r.u_mag       = d["u_mag"][sw_idx][t_idx]
                        _z = r.u_mag * 0
                        # 'ur' is ragged-over-sweep now (dtype=object at the
                        # top level), so this no longer checks .ndim == 3 —
                        # that was the old fixed-shape-array signal.
                        if "has_rotation" in d:
                            has_rotation = bool(d["has_rotation"][0])
                        else:
                            has_rotation = "ur" in d
                        r.ur          = (d["ur"][sw_idx][t_idx]
                                        if (has_rotation and "ur" in d)
                                        else None)
                        r.node_vmises = d["node_vmises"][sw_idx][t_idx]
                        r.node_sxx    = d["node_sxx"][sw_idx][t_idx]
                        r.node_syy    = d["node_syy"][sw_idx][t_idx]
                        r.node_sxy    = d["node_sxy"][sw_idx][t_idx]
                        r.node_tresca = d["node_tresca"][sw_idx][t_idx] if "node_tresca" in d else _z
                        r.node_s1     = d["node_s1"][sw_idx][t_idx]     if "node_s1"     in d else _z
                        r.node_s2     = d["node_s2"][sw_idx][t_idx]     if "node_s2"     in d else _z
                        r.node_s3     = d["node_s3"][sw_idx][t_idx]     if "node_s3"     in d else _z
                        # Same fix as _extract_transient(): read the real
                        # strain field back instead of hardcoding zero.
                        r.node_exx    = d["node_exx"][sw_idx][t_idx] if "node_exx" in d else _z
                        r.node_eyy    = d["node_eyy"][sw_idx][t_idx] if "node_eyy" in d else _z
                        r.node_exy    = d["node_exy"][sw_idx][t_idx] if "node_exy" in d else _z
                        r.elem_vmises = (d["elem_vmises"][sw_idx][t_idx]
                                        if "elem_vmises" in d else np.zeros(0))
                        _ze2 = r.elem_vmises * 0
                        r.elem_sxx    = d["elem_sxx"][sw_idx][t_idx] if "elem_sxx" in d else _ze2
                        r.elem_syy    = d["elem_syy"][sw_idx][t_idx] if "elem_syy" in d else _ze2
                        r.elem_sxy    = d["elem_sxy"][sw_idx][t_idx] if "elem_sxy" in d else _ze2
                        r.elem_tresca = d["elem_tresca"][sw_idx][t_idx] if "elem_tresca" in d else _ze2
                        r.elem_s1     = d["elem_s1"][sw_idx][t_idx]     if "elem_s1"     in d else _ze2
                        r.elem_s2     = d["elem_s2"][sw_idx][t_idx]     if "elem_s2"     in d else _ze2
                        r.elem_s3     = d["elem_s3"][sw_idx][t_idx]     if "elem_s3"     in d else _ze2
                        r.elem_exx    = d["elem_exx"][sw_idx][t_idx]    if "elem_exx"    in d else _ze2
                        r.elem_eyy    = d["elem_eyy"][sw_idx][t_idx]    if "elem_eyy"    in d else _ze2
                        r.elem_exy    = d["elem_exy"][sw_idx][t_idx]    if "elem_exy"    in d else _ze2
                        # elem_nodal_* — same fix as _extract_transient(): these
                        # are now saved by _save_transient_sweep_result_file(),
                        # so rebuild the ragged per-element lists from the file
                        # instead of unconditionally overwriting with [None]*ne.
                        _en_default = [None] * len(r.elem_vmises)
                        for _attr in ("elem_nodal_vmises", "elem_nodal_sxx",
                                      "elem_nodal_syy",    "elem_nodal_sxy",
                                      "elem_nodal_exx",    "elem_nodal_eyy",  "elem_nodal_exy",
                                      "elem_nodal_s1",     "elem_nodal_s2",   "elem_nodal_s3",
                                      "elem_nodal_tresca"):
                            if _attr in d:
                                setattr(r, _attr, _LazyElemNodalList(
                                    lambda _a=_attr, _si=sw_idx, _ti=t_idx: d[_a][_si][_ti]))
                            else:
                                setattr(r, _attr, list(_en_default))
                        r.elem_gauss_map = {}
                        return r

                class SweepTransientResultSet:
                    """Container holding all (sweep-step × time-step) results
                    for a parametric sweep of a transient study. Exposes both
                    the SweepResultSet and TransientResultSet interfaces:
                    is_sweep / is_transient are both True."""
                    is_sweep     = True
                    is_transient = True
                    def __init__(self, sweep_param, sweep_values, all_times,
                                extract_fn, n_sweep, kind):
                        self.sweep_param  = sweep_param
                        self.sweep_values = sweep_values
                        self._all_times   = all_times           # (n_sweep, max_steps)
                        self.save_times   = (all_times[0].tolist()
                                             if n_sweep else [])
                        self._extract     = extract_fn
                        self._n_sweep     = n_sweep
                        self.kind         = kind
                        self._cache       = _LRUDict(6)
                        self._cur_sweep   = 0
                    def set_sweep_index(self, idx):
                        self._cur_sweep = min(max(idx, 0), max(self._n_sweep - 1, 0))
                        self.save_times = self._all_times[self._cur_sweep].tolist()
                    def get(self, a, b=None):
                        # get(time_idx) uses the currently selected sweep row
                        # (mirrors TransientResultSet.get); get(sweep_idx, time_idx)
                        # addresses a cell directly.
                        sw_idx, t_idx = (self._cur_sweep, a) if b is None else (a, b)
                        key = (sw_idx, t_idx)
                        if key not in self._cache:
                            self._cache[key] = self._extract(sw_idx, t_idx)
                        return self._cache[key]
                    @property
                    def success(self): return True
                    def __getattr__(self, name):
                        if name in ('sweep_param', 'sweep_values', 'save_times',
                                    '_all_times', '_extract', '_n_sweep', 'kind',
                                    '_cache', '_cur_sweep', 'is_sweep',
                                    'is_transient', 'success'):
                            raise AttributeError(name)
                        return getattr(self.get(0, 0), name)

                result_set = SweepTransientResultSet(
                    sw_param, sw_values, times_2d, _extract_combined, n_sweep, tr_kind)
                if sweep_index >= 0:
                    result_set.set_sweep_index(sweep_index)
                return result_set

            # ── Parametric sweep file detection ───────────────────────────
            if "sweep_meta" in d:
                meta = _json.loads(str(d["sweep_meta"][0]))
                sweep_param  = meta.get("sweep_param", "")
                sweep_values = meta.get("sweep_values", [])
                n_steps      = len(sweep_values)
                is_thermal_sw = ("result_kind" in d and
                                 str(d["result_kind"][0]) == "thermal")

                def _reconstruct_mesh(idx):
                    """Rebuild the Mesh (nodes + element connectivity) that
                    was actually solved on for sweep step `idx`, from this
                    step's own node_ids/node_coords plus its 'mesh_elems'
                    entry (see _save_sweep_result_file). Returns None for a
                    file saved without 'mesh_elems' (older save, or a mesh
                    that legitimately wasn't tracked) or a step whose entry
                    is the literal 'null' — callers fall back to whatever
                    mesh they'd otherwise have used, same as before this
                    existed."""
                    if "mesh_elems" not in d or idx >= len(d["mesh_elems"]):
                        return None
                    raw_elems = str(d["mesh_elems"][idx])
                    if raw_elems == 'null':
                        return None
                    try:
                        elem_list = _json.loads(raw_elems)
                        nids_i = d["node_ids"][idx]
                        coords_i = d["node_coords"][idx]
                        m = Mesh()
                        for nid, c in zip(nids_i, coords_i):
                            m.nodes[int(nid)] = MeshNode(int(nid), float(c[0]), float(c[1]))
                        for eid, etype, e_nids, etag in elem_list:
                            m.elements.append(MeshElement(int(eid), etype,
                                              [int(x) for x in e_nids], int(etag)))
                        return m
                    except Exception as e:
                        logger.warn(f"Could not reconstruct mesh for sweep step {idx}: {e}")
                        return None

                def _extract_step(idx):
                    """Extract one sweep step as a single result object.
                    node_ids/node_coords are this step's OWN arrays (see
                    _save_sweep_result_file — a mesh-size sweep genuinely
                    has a different node set per step), and r.mesh, when
                    reconstructable, is the actual mesh solved on for this
                    step — contour/deformed/animation rendering prefers it
                    over whatever mesh happens to be loaded in the GUI."""
                    from .solver import ThermalResult, SolverResult
                    if is_thermal_sw:
                        r = ThermalResult(); r.success = True
                        r.node_ids    = np.asarray(d["node_ids"][idx]).tolist()
                        r.node_coords = d["node_coords"][idx]
                        r.mesh        = _reconstruct_mesh(idx)
                        r.T           = d["T"][idx]
                        r.node_gx     = d["node_gx"][idx]; r.node_gy  = d["node_gy"][idx]
                        r.node_gmag   = d["node_gmag"][idx]
                        r.node_qx     = d["node_qx"][idx]; r.node_qy  = d["node_qy"][idx]
                        r.node_qmag   = d["node_qmag"][idx]
                        r.elem_gx     = d["elem_gx"][idx]; r.elem_gy  = d["elem_gy"][idx]
                        r.elem_gmag   = d["elem_gmag"][idx]
                        r.elem_qx     = d["elem_qx"][idx]; r.elem_qy  = d["elem_qy"][idx]
                        r.elem_qmag   = d["elem_qmag"][idx]
                        for attr in ("elem_nodal_T", "elem_nodal_gx", "elem_nodal_gy",
                                     "elem_nodal_gmag", "elem_nodal_qx", "elem_nodal_qy",
                                     "elem_nodal_qmag"):
                            if attr in d:
                                setattr(r, attr, _LazyElemNodalList(
                                    lambda _a=attr, _i=idx: d[_a][_i]))
                        if "elem_gauss_map" in d and idx < len(d["elem_gauss_map"]):
                            parsed = _json.loads(str(d["elem_gauss_map"][idx]))
                            r.elem_gauss_map = {int(k): v for k, v in parsed.items()}
                        return r
                    else:
                        r = SolverResult(); r.success = True
                        r.node_ids    = np.asarray(d["node_ids"][idx]).tolist()
                        r.node_coords = d["node_coords"][idx]
                        r.mesh        = _reconstruct_mesh(idx)
                        r.ux          = d["ux"][idx]; r.uy = d["uy"][idx]
                        r.u_mag       = d["u_mag"][idx]
                        r.node_vmises = d["node_vmises"][idx]
                        r.node_sxx    = d["node_sxx"][idx]; r.node_syy = d["node_syy"][idx]
                        r.node_sxy    = d["node_sxy"][idx]
                        r.node_tresca = d["node_tresca"][idx] if "node_tresca" in d else r.node_vmises*0
                        r.node_s1     = d["node_s1"][idx]  if "node_s1"  in d else r.node_vmises*0
                        r.node_s2     = d["node_s2"][idx]  if "node_s2"  in d else r.node_vmises*0
                        r.node_s3     = d["node_s3"][idx]  if "node_s3"  in d else r.node_vmises*0
                        r.node_exx    = d["node_exx"][idx] if "node_exx" in d else r.node_vmises*0
                        r.node_eyy    = d["node_eyy"][idx] if "node_eyy" in d else r.node_vmises*0
                        r.node_exy    = d["node_exy"][idx] if "node_exy" in d else r.node_vmises*0
                        r.elem_vmises = d["elem_vmises"][idx]
                        r.elem_sxx    = d["elem_sxx"][idx]; r.elem_syy = d["elem_syy"][idx]
                        r.elem_sxy    = d["elem_sxy"][idx]
                        r.elem_tresca = d["elem_tresca"][idx] if "elem_tresca" in d else r.elem_vmises*0
                        r.elem_s1     = d["elem_s1"][idx]  if "elem_s1"  in d else r.elem_vmises*0
                        r.elem_s2     = d["elem_s2"][idx]  if "elem_s2"  in d else r.elem_vmises*0
                        r.elem_s3     = d["elem_s3"][idx]  if "elem_s3"  in d else r.elem_vmises*0
                        r.elem_exx    = d["elem_exx"][idx] if "elem_exx" in d else r.elem_vmises*0
                        r.elem_eyy    = d["elem_eyy"][idx] if "elem_eyy" in d else r.elem_vmises*0
                        r.elem_exy    = d["elem_exy"][idx] if "elem_exy" in d else r.elem_vmises*0
                        # 'ur' is a ragged (dtype=object) array now, same as
                        # every other per-node field here — no longer the
                        # old fixed-shape 2D float array, so this no longer
                        # checks .ndim (that was the old-format signal).
                        if "has_rotation" in d:
                            has_rotation = bool(d["has_rotation"][0])
                        else:
                            has_rotation = ("ur" in d and idx < len(d["ur"])
                                            and len(d["ur"][idx]) > 0)
                        if has_rotation and "ur" in d and idx < len(d["ur"]):
                            r.ur = d["ur"][idx]
                        if "reactions" in d and idx < len(d["reactions"]):
                            _reactions_from_json(r, d["reactions"][idx])
                        for attr in ("elem_nodal_vmises", "elem_nodal_sxx",
                                     "elem_nodal_syy",    "elem_nodal_sxy",
                                     "elem_nodal_exx",    "elem_nodal_eyy",  "elem_nodal_exy",
                                     "elem_nodal_s1",     "elem_nodal_s2",   "elem_nodal_s3",
                                     "elem_nodal_tresca"):
                            if attr in d:
                                setattr(r, attr, _LazyElemNodalList(
                                    lambda _a=attr, _i=idx: d[_a][_i]))
                        if "elem_gauss_map" in d and idx < len(d["elem_gauss_map"]):
                            parsed = _json.loads(str(d["elem_gauss_map"][idx]))
                            r.elem_gauss_map = {int(k): v for k, v in parsed.items()}
                        return r

                if sweep_index >= 0:
                    # Caller wants a specific step
                    idx = min(sweep_index, n_steps - 1)
                    return _extract_step(idx)

                # Return a SweepResultSet wrapping all steps
                class SweepResultSet:
                    """Thin container holding all parametric sweep steps."""
                    is_sweep     = True
                    def __init__(self, param, values, extract_fn, n):
                        self.sweep_param  = param
                        self.sweep_values = values
                        self._extract     = extract_fn
                        self._n           = n
                        self._cache       = _LRUDict(6)
                    def get(self, idx: int):
                        if idx not in self._cache:
                            self._cache[idx] = self._extract(idx)
                        return self._cache[idx]
                    @property
                    def success(self): return True
                    # Expose first-step result as default for backward compat
                    def __getattr__(self, name):
                        return getattr(self.get(0), name)

                return SweepResultSet(sweep_param, sweep_values, _extract_step, n_steps)

            # ── Transient result file detection ───────────────────────────
            if "transient_times" in d:
                times_arr  = d["transient_times"]
                n_steps    = len(times_arr)
                save_times = [float(times_arr[i]) for i in range(n_steps)]
                tr_kind    = (str(d["result_kind"][0])
                              if "result_kind" in d else "transient_solid")
                is_th_tr   = (tr_kind == "transient_thermal")

                def _extract_transient(idx):
                    if is_th_tr:
                        from .solver import ThermalResult
                        r = ThermalResult(); r.success = True
                        r.node_ids    = d["node_ids"].tolist()
                        r.node_coords = d["node_coords"]
                        r.T           = d["T"][idx]
                        _z = r.T * 0
                        r.node_gx   = d["node_gx"][idx]   if "node_gx"   in d else _z
                        r.node_gy   = d["node_gy"][idx]   if "node_gy"   in d else _z
                        r.node_gmag = d["node_gmag"][idx] if "node_gmag" in d else _z
                        r.node_qx   = d["node_qx"][idx]   if "node_qx"   in d else _z
                        r.node_qy   = d["node_qy"][idx]   if "node_qy"   in d else _z
                        r.node_qmag = d["node_qmag"][idx] if "node_qmag" in d else _z
                        r.elem_gx   = np.zeros(0); r.elem_gy   = np.zeros(0)
                        r.elem_gmag = np.zeros(0); r.elem_qx   = np.zeros(0)
                        r.elem_qy   = np.zeros(0); r.elem_qmag = np.zeros(0)
                        r.elem_gauss_map = {}
                        r.kind = 'thermal'
                        return r
                    else:
                        r = SolverResult(); r.success = True
                        r.node_ids    = d["node_ids"].tolist()
                        r.node_coords = d["node_coords"]
                        r.ux          = d["ux"][idx]; r.uy = d["uy"][idx]
                        r.u_mag       = d["u_mag"][idx]
                        _z = r.u_mag * 0
                        # Use the explicit has_rotation flag written at save
                        # time. Legacy files (saved before this flag existed)
                        # fall back to the old behaviour of always trusting
                        # the array — they predate the fix and can't be
                        # reliably disambiguated after the fact.
                        if "has_rotation" in d:
                            has_rotation = bool(d["has_rotation"][0])
                        else:
                            has_rotation = ("ur" in d and d["ur"].ndim == 2)
                        r.ur          = d["ur"][idx] if (has_rotation and "ur" in d
                                                          and d["ur"].ndim == 2) else None
                        r.node_vmises = d["node_vmises"][idx]
                        r.node_sxx    = d["node_sxx"][idx]
                        r.node_syy    = d["node_syy"][idx]
                        r.node_sxy    = d["node_sxy"][idx]
                        r.node_tresca = d["node_tresca"][idx] if "node_tresca" in d else _z
                        r.node_s1     = d["node_s1"][idx]     if "node_s1"     in d else _z
                        r.node_s2     = d["node_s2"][idx]     if "node_s2"     in d else _z
                        r.node_s3     = d["node_s3"][idx]     if "node_s3"     in d else _z
                        # Read the real (elastic + thermal-corrected) strain
                        # back from the file instead of hardcoding zero —
                        # this was silently discarding the total-strain field
                        # that _make_solid_snapshot() computed correctly at
                        # solve time, making "no strain" show up alongside a
                        # perfectly correct (thermally-induced) stress.
                        r.node_exx    = d["node_exx"][idx] if "node_exx" in d else _z
                        r.node_eyy    = d["node_eyy"][idx] if "node_eyy" in d else _z
                        r.node_exy    = d["node_exy"][idx] if "node_exy" in d else _z
                        r.elem_vmises = d["elem_vmises"][idx] if "elem_vmises" in d else np.zeros(0)
                        _ze2 = r.elem_vmises * 0
                        r.elem_sxx    = d["elem_sxx"][idx] if "elem_sxx" in d else _ze2
                        r.elem_syy    = d["elem_syy"][idx] if "elem_syy" in d else _ze2
                        r.elem_sxy    = d["elem_sxy"][idx] if "elem_sxy" in d else _ze2
                        r.elem_tresca = d["elem_tresca"][idx] if "elem_tresca" in d else _ze2
                        r.elem_s1     = d["elem_s1"][idx]     if "elem_s1"     in d else _ze2
                        r.elem_s2     = d["elem_s2"][idx]     if "elem_s2"     in d else _ze2
                        r.elem_s3     = d["elem_s3"][idx]     if "elem_s3"     in d else _ze2
                        r.elem_exx    = d["elem_exx"][idx]    if "elem_exx"    in d else _ze2
                        r.elem_eyy    = d["elem_eyy"][idx]    if "elem_eyy"    in d else _ze2
                        r.elem_exy    = d["elem_exy"][idx]    if "elem_exy"    in d else _ze2
                        # elem_nodal_* — per-element per-local-node arrays,
                        # needed for "No averaging" contour rendering. These
                        # are now actually saved (see _save_transient_result_file);
                        # rebuild the ragged Python lists the same way the
                        # sweep-result and single-result loaders do, instead
                        # of unconditionally overwriting them with [None]*ne.
                        _en_default = [None] * len(r.elem_vmises)
                        for _attr in ("elem_nodal_vmises", "elem_nodal_sxx",
                                      "elem_nodal_syy",    "elem_nodal_sxy",
                                      "elem_nodal_exx",    "elem_nodal_eyy",  "elem_nodal_exy",
                                      "elem_nodal_s1",     "elem_nodal_s2",   "elem_nodal_s3",
                                      "elem_nodal_tresca"):
                            if _attr in d:
                                setattr(r, _attr, _LazyElemNodalList(
                                    lambda _a=_attr, _i=idx: d[_a][_i]))
                            else:
                                setattr(r, _attr, list(_en_default))
                        r.elem_gauss_map = {}
                        return r

                if sweep_index >= 0:
                    return _extract_transient(min(sweep_index, n_steps-1))

                class TransientResultSet:
                    """Container holding all transient time steps."""
                    is_sweep    = False
                    is_transient= True
                    def __init__(self, times, extract_fn, n, kind):
                        self.save_times = times; self._extract = extract_fn
                        self._n = n; self.kind = kind; self._cache = _LRUDict(6)
                    def get(self, idx: int):
                        if idx not in self._cache:
                            self._cache[idx] = self._extract(idx)
                        return self._cache[idx]
                    @property
                    def success(self): return True
                    def __getattr__(self, name):
                        if name in ('save_times','_extract','_n','kind','_cache',
                                    'is_sweep','is_transient','success'): raise AttributeError
                        return getattr(self.get(0), name)

                return TransientResultSet(save_times, _extract_transient,
                                          n_steps, tr_kind)

            # ── Single-result file (non-sweep) ────────────────────────────
            # Detect thermal vs structural result
            if "result_kind" in d and str(d["result_kind"][0]) == "thermal":
                from .solver import ThermalResult
                r = ThermalResult()
                r.success     = True
                r.node_ids    = d["node_ids"].tolist()
                r.node_coords = d["node_coords"]
                r.T           = d["T"]
                r.node_gx     = d["node_gx"]; r.node_gy   = d["node_gy"]
                r.node_gmag   = d["node_gmag"]
                r.node_qx     = d["node_qx"]; r.node_qy   = d["node_qy"]
                r.node_qmag   = d["node_qmag"]
                r.elem_gx     = d["elem_gx"]; r.elem_gy   = d["elem_gy"]
                r.elem_gmag   = d["elem_gmag"]
                r.elem_qx     = d["elem_qx"]; r.elem_qy   = d["elem_qy"]
                r.elem_qmag   = d["elem_qmag"]
                for attr in ("elem_nodal_T", "elem_nodal_gx", "elem_nodal_gy",
                             "elem_nodal_gmag", "elem_nodal_qx", "elem_nodal_qy",
                             "elem_nodal_qmag"):
                    if attr in d:
                        setattr(r, attr, _LazyElemNodalList(lambda _a=attr: d[_a]))
                if "elem_gauss_map" in d:
                    raw = d["elem_gauss_map"]
                    if len(raw) > 0:
                        parsed = _json.loads(str(raw[0]))
                        r.elem_gauss_map = {int(k): v for k, v in parsed.items()}
                return r
            # ── Structural result ────────────────────────────────────────
            r = SolverResult()
            r.success      = True
            r.node_ids     = d["node_ids"].tolist()
            r.node_coords  = d["node_coords"]
            r.ux           = d["ux"]
            r.uy           = d["uy"]
            r.u_mag        = d["u_mag"]
            r.node_vmises  = d["node_vmises"]
            r.node_sxx     = d["node_sxx"]
            r.node_syy     = d["node_syy"]
            r.node_sxy     = d["node_sxy"]
            r.node_tresca  = d["node_tresca"]  if "node_tresca" in d else r.node_vmises * 0
            r.node_s1      = d["node_s1"]      if "node_s1"     in d else r.node_vmises * 0
            r.node_s2      = d["node_s2"]      if "node_s2"     in d else r.node_vmises * 0
            r.node_s3      = d["node_s3"]      if "node_s3"     in d else r.node_vmises * 0
            r.node_exx     = d["node_exx"]     if "node_exx"    in d else r.node_vmises * 0
            r.node_eyy     = d["node_eyy"]     if "node_eyy"    in d else r.node_vmises * 0
            r.node_exy     = d["node_exy"]     if "node_exy"    in d else r.node_vmises * 0
            r.elem_vmises  = d["elem_vmises"]
            r.elem_sxx     = d["elem_sxx"]
            r.elem_syy     = d["elem_syy"]
            r.elem_sxy     = d["elem_sxy"]
            r.elem_tresca  = d["elem_tresca"]  if "elem_tresca" in d else r.elem_vmises * 0
            r.elem_s1      = d["elem_s1"]      if "elem_s1"     in d else r.elem_vmises * 0
            r.elem_s2      = d["elem_s2"]      if "elem_s2"     in d else r.elem_vmises * 0
            r.elem_s3      = d["elem_s3"]      if "elem_s3"     in d else r.elem_vmises * 0
            r.elem_exx     = d["elem_exx"]     if "elem_exx"    in d else r.elem_vmises * 0
            r.elem_eyy     = d["elem_eyy"]     if "elem_eyy"    in d else r.elem_vmises * 0
            r.elem_exy     = d["elem_exy"]     if "elem_exy"    in d else r.elem_vmises * 0
            if "ur" in d and len(d["ur"]) > 0:
                r.ur = d["ur"]
            if "reactions" in d and len(d["reactions"]) > 0:
                _reactions_from_json(r, d["reactions"][0])
            # Ragged per-element per-node arrays
            for attr in ("elem_nodal_vmises", "elem_nodal_sxx",
                         "elem_nodal_syy",    "elem_nodal_sxy",
                         "elem_nodal_exx",    "elem_nodal_eyy",  "elem_nodal_exy",
                         "elem_nodal_s1",     "elem_nodal_s2",   "elem_nodal_s3",
                         "elem_nodal_tresca"):
                if attr in d:
                    setattr(r, attr, _LazyElemNodalList(lambda _a=attr: d[_a]))
            # Per-element integration scheme map
            if "elem_gauss_map" in d:
                raw = d["elem_gauss_map"]
                if len(raw) > 0:
                    parsed = _json.loads(str(raw[0]))
                    r.elem_gauss_map = {int(k): v for k, v in parsed.items()}
            return r
        except Exception as e:
            import traceback
            logger.error(f"Failed to load result file for study {study_id}: {e}\n"
                         + traceback.format_exc())
            return None

    def _write_result(self, result, out_dir, study, sweep_val, sweep_param):
        import numpy as np
        tag = f"study{study.id}"
        if sweep_val is not None and sweep_param:
            tag += f"_{sweep_param}_{sweep_val:.6g}"
        path = os.path.join(out_dir, f"result_{tag}.npy")
        try:
            if getattr(result, 'kind', '') == 'thermal':
                data = {
                    'node_ids': result.node_ids, 'node_coords': result.node_coords,
                    'T': result.T,
                    'node_gx': result.node_gx, 'node_gy': result.node_gy,
                    'node_gmag': result.node_gmag,
                    'node_qx': result.node_qx, 'node_qy': result.node_qy,
                    'node_qmag': result.node_qmag,
                }
            else:
                data = {
                    'node_ids': result.node_ids, 'node_coords': result.node_coords,
                    'ux': result.ux, 'uy': result.uy, 'u_mag': result.u_mag,
                    'node_vmises': result.node_vmises,
                    'node_sxx': result.node_sxx, 'node_syy': result.node_syy,
                    'node_sxy': result.node_sxy, 'elem_vmises': result.elem_vmises,
                }
            np.save(path, data)
            logger.info(f"Result written: {path}")
        except Exception as e:
            logger.error(f"Failed to write result: {e}")

    def _write_transient_result(self, tr, out_dir, study, sweep_val, sweep_param,
                                kind: str = 'transient_solid'):
        """Export a transient run's full time series to a single .npy for the
        solution-output directory. Mirrors _write_result() but stacks over
        all saved time steps rather than just the last one."""
        import numpy as np
        tag = f"study{study.id}"
        if sweep_val is not None and sweep_param:
            tag += f"_{sweep_param}_{sweep_val:.6g}"
        path = os.path.join(out_dir, f"result_{tag}_transient.npy")
        try:
            if not tr.snapshots:
                return
            if kind == 'transient_thermal':
                data = {
                    'save_times': tr.save_times,
                    'node_ids': tr.snapshots[0].node_ids,
                    'node_coords': tr.snapshots[0].node_coords,
                    'T':      np.stack([s.T for s in tr.snapshots]),
                    'node_gx':np.stack([s.node_gx for s in tr.snapshots]),
                    'node_gy':np.stack([s.node_gy for s in tr.snapshots]),
                }
            else:
                data = {
                    'save_times': tr.save_times,
                    'node_ids': tr.snapshots[0].node_ids,
                    'node_coords': tr.snapshots[0].node_coords,
                    'ux':          np.stack([s.ux for s in tr.snapshots]),
                    'uy':          np.stack([s.uy for s in tr.snapshots]),
                    'u_mag':       np.stack([s.u_mag for s in tr.snapshots]),
                    'node_vmises': np.stack([s.node_vmises for s in tr.snapshots]),
                }
            np.save(path, data)
            logger.info(f"Transient result written: {path}")
        except Exception as e:
            logger.error(f"Failed to write transient result: {e}")

    def _show_result(self, quantity):
        if not hasattr(self, "_solver_result") or self._solver_result is None:
            QMessageBox.warning(self, "No Result", "Run the solver first."); return
        if not self._solver_result.success:
            QMessageBox.warning(self, "No Result", "Last solve failed."); return
        from .settings import app_settings
        cmap = app_settings.get("result_colormap", "jet")
        scale = app_settings.get("deform_scale", 1.0)
        # Show on the Model (canvas) tab
        self.canvas_tabs.setCurrentIndex(0)
        self.canvas.show_result(self._mesh, self._solver_result, quantity, cmap, scale)
        try: self.inspector.view_mode_changed.disconnect(self.canvas.set_view_mode)
        except: pass
        self.inspector._set_view("mesh")
        self.inspector.view_mode_changed.connect(self.canvas.set_view_mode)

    def _show_raw_mesh(self):
        if self._mesh: self.canvas.show_mesh(self._mesh)


    # ── File action handlers ───────────────────────────────────────────────────

    def _file_new(self):
        if not self._confirm_discard(): return
        self._clear_all_state()
        # _clear_all_state() wipes the backend stores + gmsh model but never
        # touches the canvas widget itself — it only clears the current
        # *selection* (self.canvas._clear_sel(redraw=False)), not the
        # previously-drawn geometry/mesh artists still sitting on the axes.
        # _do_open() avoids this by explicitly calling refresh_geometry()
        # (or show_mesh()) right after its own _clear_all_state() call; New
        # Project needs the same treatment or the old model stays visible
        # until something else happens to trigger a redraw.
        self.canvas.mesh = None
        self.canvas.refresh_geometry()
        self.inspector._set_view("geometry")
        self._current_file = None
        self._update_title()
        self.status.showMessage("New model created.")

    def _file_open(self):
        if not self._confirm_discard(): return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open FEA Model", "",
            f"FEA Model (*{MODEL_FILE_EXT});;All Files (*)")
        if not path: return
        self._do_open(path)

    def _do_open(self, path: str):
        self.status.showMessage(f"Loading {os.path.basename(path)}...")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        QApplication.processEvents()
        self._clear_all_state()
        # Silence the geo-changed callback during load so gmsh calls inside
        # _load_model_zip don't trigger canvas repaints / _rebuild_tess mid-load.
        _saved_changed = kernel.changed
        kernel.changed = None
        try:
            loaded_model = _load_model_zip(path, skip_tess=True,
                                           result_tmpdir=self._result_tmpdir)
        except Exception as e:
            kernel.changed = _saved_changed
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Open Failed", f"Could not open model:\n{e}")
            logger.error(traceback.format_exc()); return

        # Restore callback and wire to this window
        kernel.changed = self._on_geo_changed
        self._kmod.kernel.changed = self._on_geo_changed
        self._on_ledger_changed()
        self._on_params_changed()
        self._on_named_sel_changed()
        for s in study_store.all():
            self._on_study_changed("add", s)

        # Now safe: rebuild tess
        try:
            kernel._rebuild_tess()
        except Exception:
            pass

        # The mesh comes back in one of three ways:
        #  1. mesh_state.npz present → _load_model_zip() already restored the
        #     EXACT mesh (node numbering/element order identical to the one the
        #     saved results were computed on). Never re-mesh in that case.
        #  2. only mesh_cfg present (older files) → regenerate below. That is
        #     NOT guaranteed to reproduce the old numbering (BAMG differs on
        #     every call), so saved results are checked against it afterwards.
        #  3. legacy .msh blob → already imported by _load_model_zip().
        loaded_mesh = loaded_model.mesh
        if loaded_model.mesh_cfg:
            # Needed by Element Settings and by the next Save, regardless of
            # whether the mesh was restored or regenerated.
            self._mesh_cfg = loaded_model.mesh_cfg
        if loaded_model.mesh_cfg and loaded_mesh is None:
            cfg = loaded_model.mesh_cfg
            # Params (params.json) are already loaded by this point, so
            # re-evaluate any msize_expr/size_expr/radius_expr against them
            # rather than trusting the baked numbers in the file — those
            # could be stale if the file was hand-edited or came from a
            # slightly different param set. Files saved before mesh size was
            # parametric (no '*_expr' keys) use their stored numbers as-is;
            # if an expression IS present but cannot be evaluated, that is an
            # error — the mesh is NOT rebuilt (no silent fallback to old values).
            resolved = resolve_mesh_cfg(cfg)
            self._mesh_cfg = cfg
            if resolved is None:
                logger.error("Could not re-evaluate the saved mesh-size expression "
                             "(parameter missing or invalid) — mesh NOT rebuilt. "
                             "Fix the parameter and regenerate the mesh.")
            else:
                try:
                    _saved_changed2 = kernel.changed
                    kernel.changed = None
                    loaded_mesh = kernel.generate_mesh(
                        msize=resolved["msize"],
                        etype=resolved["etype"],
                        eorder=resolved["eorder"],
                        target_dim=resolved["dim"],
                        algo=resolved["algo"],
                        local_sizes=resolved["local_sizes"])
                    kernel.changed = _saved_changed2
                    self._warn_if_results_mismatch(loaded_model, loaded_mesh)
                except Exception as e:
                    kernel.changed = _saved_changed2 if '_saved_changed2' in dir() else self._on_geo_changed
                    logger.error(f"Mesh rebuild failed (saved mesh configuration incomplete "
                                 f"or invalid): {e}")

        if loaded_mesh:
            self._mesh = loaded_mesh
            self.canvas.show_mesh(loaded_mesh)
            self.inspector.update_stats(loaded_mesh)
            self.inspector._set_view("mesh")
            self._notify_elem_settings()
        else:
            self.canvas.refresh_geometry()
            self._notify_elem_settings()   # clears elem_settings (mesh=None)

        # Mark loaded results as valid (they were written to result_tmpdir)
        for sid in loaded_model.result_files:
            logger.info(f"  Result available for study {sid}")

        # Restore postprocessing instances
        for inst in loaded_model.pp_instances:
            if "postproc" in self._panels:
                pp_panel = self._panels["postproc"].widget()
                if hasattr(pp_panel, "_restore_instance"):
                    pp_panel._restore_instance(inst)

        QApplication.restoreOverrideCursor()
        self._current_file = path
        self._update_title()
        self.status.showMessage(f"Opened: {os.path.basename(path)}")

    def _warn_if_results_mismatch(self, loaded_model, mesh):
        """Files saved before the mesh was stored in the archive have to
        re-mesh on open, and a re-mesh can number its nodes differently from
        the mesh the saved results were computed on. Every deformed shape /
        contour then lands on the wrong nodes ("scrambled" plots). Detect that
        by comparing each result's saved node coordinates with the mesh's, and
        say so instead of silently drawing garbage."""
        import io as _io
        bad = []
        for sid, blob in loaded_model.result_files.items():
            try:
                with np.load(_io.BytesIO(blob), allow_pickle=True) as d:
                    if "node_ids" not in d or "node_coords" not in d:
                        continue
                    nids, xy = d["node_ids"], d["node_coords"]
                    if nids.dtype == object or xy.dtype == object:
                        continue          # sweep / transient: per-step arrays, own mesh
                    if nids.ndim != 1 or xy.ndim != 2 or xy.shape[0] != nids.shape[0]:
                        continue
                    ok = all(int(n) in mesh.nodes for n in nids)
                    if ok:
                        cur = np.array([mesh.nodes[int(n)].coords for n in nids])
                        ok = np.allclose(cur, xy[:, :2], rtol=0.0, atol=1e-9)
                    if not ok:
                        bad.append(sid)
            except Exception:
                continue
        if bad:
            ids = ", ".join(str(b) for b in bad)
            logger.warn(
                f"Results of stud{'y' if len(bad)==1 else 'ies'} {ids} were computed on a "
                f"mesh whose node numbering differs from the re-generated mesh (this file "
                f"predates exact mesh storage). Plots of those results would be scrambled — "
                f"run Solve again and re-save to fix the file permanently.")
            self.status.showMessage(
                "Stored results do not match the re-generated mesh — re-run Solve and save.", 15000)

    def _file_save(self):
        if self._current_file:
            self._do_save(self._current_file)
        else:
            self._file_save_as()

    def _file_save_as(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save FEA Model", "",
            f"FEA Model (*{MODEL_FILE_EXT});;All Files (*)")
        if not path: return
        if not path.endswith(MODEL_FILE_EXT):
            path += MODEL_FILE_EXT
        self._do_save(path)

    def _do_save(self, path: str):
        # Show a non-blocking progress cursor; the heavy work is gmsh.write()
        # which is synchronous but typically fast (<1s for normal meshes).
        # The main freeze source was the OLD code calling gmsh.write() twice
        # (once for BREP, once for mesh) AND _rebuild_tess() before the mesh
        # was saved. Now we cache .msh bytes at generation time so gmsh.write()
        # is skipped entirely on save.
        self.status.showMessage(f"Saving {os.path.basename(path)}…")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        QApplication.processEvents()
        try:
            # Collect pp_cfgs: last-used settings per instance
            pp_cfgs = {}
            for iid, info in self._pp_tabs.items():
                skey = info["skey"]
                if skey in self._panels:
                    inner = self._panels[skey].widget()
                    if hasattr(inner, "get_cfg"):
                        pp_cfgs[iid] = inner.get_cfg()
            pp_instances = []
            if "postproc" in self._panels:
                pp_panel = self._panels["postproc"].widget()
                if hasattr(pp_panel, "_instances"):
                    pp_instances = list(pp_panel._instances)
            _save_model_zip(path, mesh=self._mesh,
                            result_tmpdir=self._result_tmpdir,
                            pp_instances=pp_instances,
                            pp_cfgs=pp_cfgs,
                            mesh_cfg=getattr(self, "_mesh_cfg", None))
        except Exception as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Save Failed", f"Could not save model:\n{e}")
            logger.error(traceback.format_exc()); return
        QApplication.restoreOverrideCursor()
        self._current_file = path
        self._update_title()
        self.status.showMessage(f"Saved: {os.path.basename(path)}")

    def _export_geo_brep(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export Geometry", "", "BREP (*.brep);;All Files (*)")
        if not path: return
        self._cmd_export_geometry(path)

    def _cmd_export_geometry(self, path: str):
        """Console/script equivalent of Rebuild ▸ Export Geometry (no file dialog)."""
        try:
            gmsh.write(path)
            self.status.showMessage(f"Geometry exported: {path}")
            logger.info(f"Geometry exported: {path}")
        except Exception as e:
            QMessageBox.critical(self, "Export Failed", str(e))
            logger.error(f"Export failed: {e}")

    def _export_mesh_msh(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export Mesh", "", "Gmsh MSH (*.msh);;All Files (*)")
        if not path: return
        try:
            gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
            gmsh.write(path); self.status.showMessage(f"Mesh exported: {path}")
        except Exception as e:
            QMessageBox.critical(self, "Export Failed", str(e))

    def _export_mesh_vtk(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export Mesh", "", "VTK (*.vtk);;All Files (*)")
        if not path: return
        try:
            gmsh.write(path); self.status.showMessage(f"Mesh exported: {path}")
        except Exception as e:
            QMessageBox.critical(self, "Export Failed", str(e))

    def _update_title(self):
        base = "COFFEE  ·  Computational Framework for Finite Element Engineers"
        if self._current_file:
            base = f"{os.path.basename(self._current_file)} — {base}"
        self.setWindowTitle(base)

    def _confirm_discard(self) -> bool:
        """Ask user to confirm discarding current work. Returns True to proceed."""
        if not ledger.all() and not param_store.all():
            return True   # nothing to lose
        r = QMessageBox.question(
            self, "Unsaved Changes",
            "Any unsaved changes will be lost. Continue?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        return r == QMessageBox.Yes

    def _clear_all_state(self):
        """Reset all global stores and the gmsh model to a clean state."""
        # Remove all postprocessing instance tabs and settings panels
        for inst_id in list(self._pp_tabs.keys()):
            self._on_pp_instance_removed(inst_id)
        self._pp_tabs.clear()
        from .panels_postproc import PostprocPanel as _PP
        _PP._counter = 0
        # Clear the PostprocPanel table rows (instances list + QTableWidget)
        if 'postproc' in self._panels:
            _pp_w = self._panel_inner('postproc')
            if hasattr(_pp_w, 'clear_all'):
                _pp_w.clear_all()
        # Remove all dynamic study panels from stack + tree first
        for s in list(study_store.all()):
            key = s.tree_key
            self.tree.remove_study_item(s)
            if key in self._panels:
                w = self._panels.pop(key)
                self.stack.removeWidget(w); w.deleteLater()
        # Clear all global stores
        ledger.clear()
        param_store._params.clear()
        named_sel_store.clear(); NamedSelection._counter = 0
        mat_store._models.clear()
        mat_assign_store._assigns.clear()
        MaterialModel._counter = 0
        MaterialAssignment._counter = 0
        study_store._studies.clear(); Study._counter = 0
        elem_settings_store.clear()   # also resets ElemSettingsEntry._counter
        self._mesh = None
        self._mesh_cfg = None
        self._solver_result = None
        self._notify_elem_settings()   # reset to "no mesh" state
        # Delete any temp result files so stale results can't be shown after reset
        import glob
        for f in glob.glob(os.path.join(self._result_tmpdir, "study_*.npz")):
            try: os.remove(f)
            except OSError: pass
        # Reset gmsh in-place
        self._kmod.kernel.reset_inplace()
        self._kmod.kernel.changed = self._on_geo_changed
        self.canvas._clear_sel(redraw=False)
        # ── Refresh panel UIs to reflect the now-empty stores ─────────────
        # Parameters panel — rebuild table from (now empty) param_store
        if 'params' in self._panels:
            try: self._panel_inner('params')._refresh()
            except Exception: pass
        # Element Settings panel — rebuild table + NS combo
        if 'elem_settings' in self._panels:
            try:
                ep = self._panel_inner('elem_settings')
                ep._refresh_table()
                ep.refresh_ns()
            except Exception: pass
        # Meshing panel — clear local mesh size overrides
        if 'meshing' in self._panels:
            try:
                mp = self._panel_inner('meshing')
                mp._local_sizes.clear()
                mp._local_table.setRowCount(0)
            except Exception: pass
        # Physics / Studies panel — empty studies table
        if 'physics' in self._panels:
            try: self._panel_inner('physics').refresh()
            except Exception: pass
        # Material Modeling panel
        if 'mat_model' in self._panels:
            try: self._panel_inner('mat_model').refresh()
            except Exception: pass
        # Material Assignment panel
        if 'mat_assign' in self._panels:
            try: self._panel_inner('mat_assign').refresh()
            except Exception: pass
        # Named Selections panel
        if 'named_sel' in self._panels:
            try: self._panel_inner('named_sel').refresh()
            except Exception: pass
        # Inspector — clear hover info, selection table, and mesh stats
        try:
            self.inspector.update_info('')
            self.inspector.update_selection([])
            self.inspector.stats.setText('No mesh loaded.')
        except Exception: pass
        # Canvas — redraw as empty geometry view (mesh is gone)
        try:
            self.canvas.mesh = None
            self.canvas.view_mode = 'geometry'
            self.canvas.refresh_geometry()
        except Exception: pass


    def _wire_signals(self):
        self.tree.item_selected.connect(self._on_tree_select)
        # SolvePanel
        _sp = self._panel_inner('solve')
        if hasattr(_sp, 'solve_requested'):
            _sp.solve_requested.connect(self._run_solver_cfg)
        # Live settings feedback
        app_settings.changed.connect(self._on_settings_changed)
        # Postprocessing panel drives canvas contour display
        _pp = self._panel_inner('postproc')
        _pp.instance_added.connect(self._on_pp_instance_added)
        _pp.instance_removed.connect(self._on_pp_instance_removed)
        _pp.instance_selected.connect(self._on_pp_instance_selected)
        insp=self.inspector
        insp.view_mode_changed.connect(self.canvas.set_view_mode)
        insp.hover_mode_changed.connect(self.canvas.set_hover_mode)
        insp.clear_sel_signal.connect(self.canvas._clear_sel)
        self.canvas.info_signal.connect(insp.update_info)
        self.canvas.status_signal.connect(self.status.showMessage)
        self.canvas.selection_signal.connect(insp.update_selection)
        self.canvas.selection_signal.connect(self._on_canvas_sel)
        for key,wrap in self._panels.items():
            inner=wrap.widget()
            if hasattr(inner,'link_inspector'):
                inner.link_inspector(self.inspector)
            if hasattr(inner,'entity_table') and inner.entity_table:
                inner.entity_table.delete_requested.connect(self._on_delete_uids)
                inner.entity_table.selection_changed.connect(self._on_table_sel_changed)
        self._panel_inner("meshing").mesh_requested.connect(self._on_mesh_req)
        self._panel_inner("meshing").export_msh_requested.connect(self._export_mesh_msh)
        self._panel_inner("meshing").export_vtk_requested.connect(self._export_mesh_vtk)
        self._panel_inner("meshing").clear_mesh_requested.connect(self._on_clear_mesh_req)
        self._panel_inner("geo_rebuild").export_brep_requested.connect(self._export_geo_brep)
        self._panel_inner("geo_rebuild").import_geo_requested.connect(self._import_geo)
        self._panel_inner("geo_rebuild").clear_geo_requested.connect(self._on_clear_geo)
        ns_panel=self._panel_inner("named_sel")
        ns_panel.create_from_inspector.connect(self._on_create_named_sel_from_inspector)
        rebuild_panel=self._panel_inner("geo_rebuild")
        rebuild_panel.rebuild_requested.connect(self._on_rebuild_geo)
        mat_model_panel=self._panel_inner("mat_model")
        mat_model_panel.models_changed.connect(self._panel_inner("mat_assign").refresh)
        param_store.changed_cb = self._on_params_changed
        named_sel_store.changed_cb = self._on_named_sel_changed
        self._panel_inner("meshing").local_size_requested.connect(self._on_local_mesh_size)
        # Node visibility toggle
        insp.nodes_visible_changed.connect(self.canvas.set_nodes_visible)
        # Study store changes → dynamic tree items + panel creation
        study_store.changed_cb = self._on_study_changed
        # Initialise ElemSettings to "no mesh" state on startup
        self._notify_elem_settings()

    def _on_hover_mode_changed(self, mode):
        """Inspector geometry select mode changed — no canvas pick state to clean up."""
        pass  # InspectorApplyField doesn't interfere with canvas selection

    def _panel_inner(self,key): return self._panels[key].widget()
    def _all_geo_panels(self):
        for key in self._panels:
            if key.startswith("geo_"): yield self._panels[key].widget()

    def _on_tree_select(self,key):
        if key == "action_solve":
            # Switch to the Solve panel in the left stack
            if 'solve' in self._panels:
                # SolvePanel.refresh() rebuilds the study rows AND the sweep
                # "Parameter:" combo box from the live param_store. It's only
                # ever called once from SolvePanel.__init__() otherwise, so
                # without this call here, any parameter created (or renamed/
                # removed) after app startup would never show up in the sweep
                # selector even though it exists in the model.
                self._panel_inner('solve').refresh()
                self.stack.setCurrentWidget(self._panels['solve'])
            return
        if key == "action_postproc":
            if 'postproc' in self._panels:
                self.stack.setCurrentWidget(self._panels['postproc'])
            return
        if key and key.startswith("pp_"):
            # Must be checked BEFORE the generic self._panels membership
            # check below: a postproc instance's settings panel is itself
            # registered under this same "pp_<id>" key in self._panels, so
            # that generic branch would silently swallow it — switching the
            # left panel but never calling _on_pp_instance_selected, which
            # is what actually jumps the canvas tab (and keeps the table
            # selection in sync). That's what made a tree click switch the
            # settings panel but not the model viewer.
            try:
                inst_id = int(key.split("_")[1])
                self._on_pp_instance_selected(inst_id)
                return
            except (IndexError, ValueError):
                pass
        if key and key.startswith("study_"):
            # Handles both the study's own node ("study_3" -> Applied/overview)
            # and its sub-branches ("study_3__bc" -> Boundary Conditions section).
            # This must be checked BEFORE the generic self._panels membership
            # check below, since the bare study key IS itself a key in
            # self._panels — falling into that generic branch would just
            # switch the stack page without resetting which section is shown,
            # leaving whatever sub-branch was last selected still visible.
            base, _, section = key.partition("__")
            panel = self._panels.get(base)
            if panel is not None:
                self.stack.setCurrentWidget(panel)
                inner = getattr(panel, "widget", lambda: None)()  # _scroll_wrap → QScrollArea
                target = inner if inner is not None else panel
                if hasattr(target, "show_section"):
                    target.show_section(section or None)
        elif key in self._panels:
            self.stack.setCurrentWidget(self._panels[key])

    def _show_postproc_menu(self):
        from PySide6.QtWidgets import QMenu
        from PySide6.QtGui import QCursor
        bg1=C['bg1']; text=C['text']; border=C['border']; bg3=C['bg3']
        menu = QMenu(self)
        menu.setStyleSheet(
            f"QMenu{{background:{bg1};color:{text};border:1px solid {border};}}"
            f"QMenu::item{{padding:5px 28px 5px 14px;}}"
            f"QMenu::item:selected{{background:{bg3};}}"
            f"QMenu::separator{{height:1px;background:{border};margin:4px 8px;}}")
        for label, qty in [("Displacement Magnitude","u_mag"),("Displacement Ux","ux"),
                            ("Displacement Uy","uy"),("von Mises Stress","vmises")]:
            a = QAction(label, self)
            a.triggered.connect(lambda _=None, q=qty: self._show_result(q))
            menu.addAction(a)
        menu.addSeparator()
        a_raw = QAction("Show Mesh (no results)", self)
        a_raw.triggered.connect(self._show_raw_mesh); menu.addAction(a_raw)
        menu.exec(QCursor.pos())

    def _on_geo_changed(self):
        # Schedule the geometry refresh after the current event (button click, etc.)
        # finishes. QTimer.singleShot(0) posts the callback as the very next event,
        # which avoids re-entrancy issues and guarantees the Qt paint event fires.
        QTimer.singleShot(0, self._do_geo_refresh)

    def _do_geo_refresh(self):
        """Refresh geometry canvas — always called via QTimer.singleShot(0)."""
        # Temporarily disconnect the view_mode_changed → set_view_mode signal so
        # _set_view("geometry") doesn't trigger an extra set_view_mode("geometry")
        # call (which itself calls refresh_geometry), causing a double paint.
        try: self.inspector.view_mode_changed.disconnect(self.canvas.set_view_mode)
        except: pass
        if self.canvas.view_mode != "geometry":
            self.inspector._set_view("geometry")
        self.inspector.view_mode_changed.connect(self.canvas.set_view_mode)
        self.canvas.refresh_geometry()

    def _on_ledger_changed(self):
        for p in self._all_geo_panels():
            if hasattr(p,'refresh'): p.refresh()
        for key in ('named_sel','mat_assign','mat_model'):
            if key in self._panels:
                p=self._panel_inner(key)
                if hasattr(p,'refresh'): p.refresh()

    def _on_canvas_sel(self,sel):
        dimtags=[]
        for kind,tag in sel:
            if kind=="point": dimtags.append((0,tag))
            elif kind=="curve": dimtags.append((1,tag))
            elif kind=="surface": dimtags.append((2,tag))
        for p in self._all_geo_panels():
            if hasattr(p,'select_by_dimtags'): p.select_by_dimtags(dimtags)

    def _on_table_sel_changed(self,uids):
        dimtags=[]
        for uid in uids:
            e=ledger.entry_by_uid(uid)
            if e: dimtags.extend(e.outputs)
        if dimtags and self.canvas.view_mode=="geometry":
            self.canvas.select_geo_entities(dimtags)

    def _on_rebuild_geo(self):
        """Rebuild all geometry from ledger using current parameter values."""
        remaining=sorted(ledger.all(), key=lambda x: x.uid)
        if not remaining:
            logger.warn("Ledger is empty — nothing to rebuild."); return
        logger.info("Rebuilding geometry from ledger with current parameters…")
        self.status.showMessage("Rebuilding geometry…"); QApplication.processEvents()
        kernel.rebuild_from_ledger(remaining)
        named_sel_store.apply_to_gmsh()
        # rebuild_from_ledger mutates existing entries' .outputs in place
        # (re-associating derived boundary points/edges, invalidating
        # consumed entries, etc.) without ever calling ledger.record(), so
        # ledger_changed never fires on its own — the Points/Lines/Surfaces/
        # Named Selections tables would keep showing whatever they last
        # rendered, which is BEFORE this rebuild's corrections. That's what
        # caused the table, canvas, and Named Selections to each show a
        # different number for the same entity: canvas refreshes below
        # with the corrected state, tables didn't refresh again at all.
        self._on_ledger_changed()
        self.canvas._clear_sel(redraw=False)
        self.canvas.refresh_geometry()
        self._mesh=None
        self.status.showMessage("Geometry rebuild complete.")

    def _on_params_changed(self, value_change=False, renamed_from=None, deleted_name=None):
        """Called when param_store changes.
        • deleted_name / renamed_from → cascade-delete geometry entries that
          reference that parameter name in their stored expressions.
        • value_change → live rebuild of all geometry (no deletion).
        • plain call (add new param) → refresh table only.
        """
        # Refresh params panel table
        if 'params' in self._panels:
            p=self._panel_inner('params')
            if value_change and hasattr(p,'_refresh_si_column'):
                p._refresh_si_column()   # fast path: only update the SI value column
            elif hasattr(p,'_refresh'):
                p._refresh()             # full rebuild (add/delete/rename)

        if deleted_name or renamed_from:
            # Find and cascade-delete ledger entries that used this param name
            bad_name = deleted_name or renamed_from
            uids_to_kill=[]
            for e in ledger.all():
                # Check if any stored param string value references the param name
                uses = self._ledger_entry_uses_param(e, bad_name)
                if uses: uids_to_kill.append(e.uid)
            if uids_to_kill:
                # Expand with transitive dependents
                all_del=set(uids_to_kill)
                for uid in list(uids_to_kill): all_del.update(ledger.dependents_of(uid))
                ledger.remove_entries(all_del)
                logger.warn(f"Cascade-deleted {len(all_del)} geometry entries that used param '{bad_name}'")
            # Also remove from material model expressions
            for m in mat_store.all():
                for key,(expr,unit) in list(m.props.items()):
                    if expr and bad_name in expr.split():
                        m.set_prop(key,"",unit)
            # Rebuild remaining geometry
            remaining=sorted(ledger.all(), key=lambda x: x.uid)
            if remaining:
                kernel.rebuild_from_ledger(remaining)
            else:
                # Empty — just wipe gmsh
                try:
                    ents=gmsh.model.getEntities()
                    if ents: gmsh.model.occ.remove(ents,recursive=True)
                    gmsh.model.occ.synchronize()
                except: pass
            named_sel_store.apply_to_gmsh()
            # See _on_rebuild_geo: rebuild_from_ledger mutates .outputs in
            # place without firing ledger_changed, so tables need an
            # explicit refresh or they keep showing pre-rebuild data.
            self._on_ledger_changed()
            self.canvas._clear_sel(redraw=False)
            self.canvas.refresh_geometry()

        elif value_change:
            # Value/unit changed → live rebuild of existing geometry with new param values
            remaining=sorted(ledger.all(), key=lambda x: x.uid)
            if remaining:
                kernel.rebuild_from_ledger(remaining)
                self.canvas._clear_sel(redraw=False)
                self.canvas.refresh_geometry()
            # rebuild_from_ledger replays without calling ledger.record(), so
            # ledger_changed is never fired — manually refresh all geo panel tables
            # so entity labels (which now show live param expressions) update.
            self._on_ledger_changed()
            # Mesh is always invalidated by a geometry rebuild — clear backend + canvas
            if self._mesh is not None:
                self._mesh = None
                self._solver_result = None
                self.canvas.mesh = None
                self.canvas.view_mode = 'geometry'
                if not remaining:
                    self.canvas.refresh_geometry()
                logger.info("Mesh cleared — geometry changed by parameter update.")
            logger.info("Geometry updated to reflect parameter change.")

    def _ledger_entry_uses_param(self, e, param_name: str) -> bool:
        """Return True if ledger entry e references param_name in any stored expression."""
        p=e.params
        # Check all string-valued params for the param name
        for v in p.values():
            if isinstance(v, str) and param_name in re.split(r'\W+', v):
                return True
        # Also check '_exprs' dict if present (raw input expressions we store)
        exprs=p.get('_exprs',{})
        for v in exprs.values():
            if isinstance(v, str) and param_name in re.split(r'\W+', v):
                return True
        return False

    def _on_named_sel_changed(self):
        """Called when named_sel_store changes — refresh mat_assign combos and study panels."""
        if 'mat_assign' in self._panels:
            p=self._panel_inner('mat_assign')
            if hasattr(p,'refresh'): p.refresh()
        if 'named_sel' in self._panels:
            p=self._panel_inner('named_sel')
            if hasattr(p,'refresh'): p.refresh()
        if 'elem_settings' in self._panels:
            p=self._panel_inner('elem_settings')
            if hasattr(p,'refresh_ns'): p.refresh_ns()   # rebuilds filtered NS combo
        # Refresh NS dropdowns in all study panels
        for s in study_store.all():
            key = s.tree_key
            if key in self._panels:
                p = self._panel_inner(key)
                if hasattr(p, 'refresh_ns'): p.refresh_ns()

    def _on_create_named_sel_from_inspector(self, name, dim):
        """Create a Named Selection from whatever the Inspector currently has selected."""
        sel=self.inspector.get_selection()
        # Filter to matching dim: dim=0 → points, dim=1 → curves, dim=2 → surfaces
        dim_kind={0:"point",1:"curve",2:"surface"}
        kind_wanted=dim_kind.get(dim)
        tags=[tag for kind,tag in sel if kind==kind_wanted]
        if not tags:
            logger.warn(f"No {kind_wanted}s selected in Inspector. Switch Inspector to {kind_wanted.capitalize()} mode and select entities first.")
            return
        # Convert the raw (live, mutable) gmsh tags the Inspector reports into
        # stable ledger UIDs before storing — this is what lets the named
        # selection survive gmsh renumbering its tags after some later,
        # unrelated geometry deletion elsewhere in the model.
        uids = [u for t in tags if (u := ledger.uid_of_tag(dim, t)) is not None]
        if not uids:
            logger.warn(f"Could not resolve selected {kind_wanted}s to model entities.")
            return
        from .commands import create_named_selection as _create_ns
        ns_id = _create_ns(name, dim, uids)
        if ns_id is None:
            return
        self._panel_inner('named_sel').refresh()
        self._panel_inner('mat_assign').refresh()

    def _on_delete_uids(self, uids):
        if not uids: return
        # Gather all transitive dependents
        all_del = set(uids)
        for uid in list(uids):
            all_del.update(ledger.dependents_of(uid))

        # Remove the selected entries from the ledger first
        ledger.remove_entries(all_del)   # fires ledger_changed → panel refresh
        logger.info(f"Deleted UIDs {sorted(all_del)}")

        # Rebuild the entire gmsh model from the remaining ledger entries.
        # This is the canonical, reliable approach: the gmsh state is always
        # derived from what the ledger says should be there — no fragile
        # BREP snapshot/restore needed.
        remaining = sorted(ledger.all(), key=lambda x: x.uid)
        kernel.rebuild_from_ledger(remaining)

        # Re-derive every named selection's live tags from its stable entity
        # UIDs now that the rebuild may have renumbered gmsh's tags —
        # otherwise BCs/loads on existing named selections can silently end
        # up pointing at the wrong (or no) geometry until something else
        # happens to call apply_to_gmsh() again.
        named_sel_store.apply_to_gmsh()

        # rebuild_from_ledger mutates existing entries' .outputs in place
        # (re-associating derived boundary points/edges, invalidating
        # consumed entries, etc.) without ever calling ledger.record(), so
        # the ledger_changed signal fired above by remove_entries() reflects
        # the PRE-rebuild state — Points/Lines/Surfaces/Named Selections
        # tables were left showing stale data until something else forced a
        # refresh, while the canvas below always showed the corrected
        # (post-rebuild) state. That mismatch is what made the table,
        # canvas, and Named Selections each show a different number for the
        # same entity. Refresh again now that the rebuild is done.
        self._on_ledger_changed()

        self.canvas._clear_sel(redraw=False)
        self.canvas.refresh_geometry()

    def _on_study_changed(self, action: str, study):
        """Called by study_store when a study is added, removed, or reordered."""
        if action == "add" and study is not None:
            # Create a StudyPanel for this study and register it
            key = study.tree_key
            sp = _scroll_wrap(StudyPanel(study))
            self._panels[key] = sp
            self.stack.addWidget(sp)
            # Link inspector to any InspectorApplyFields in the new panel
            inner = sp.widget()
            if hasattr(inner, 'link_inspector'):
                inner.link_inspector(self.inspector)
            # Refresh NS combos in case named selections already exist
            if hasattr(inner, 'refresh_ns'):
                inner.refresh_ns()
            # Add tree item under Physics, with sub-branches for each section
            self.tree.add_study_item(study, sections=getattr(inner, 'sections_for_tree', []))
            # Refresh the PhysicsPanel study table
            self._panel_inner("physics").refresh()
            _solvep = self._panel_inner('solve')
            if hasattr(_solvep,'refresh'): _solvep.refresh()
            logger.info(f"Study {study.order} added: {study.physics} / {study.time_type}")

        elif action == "remove" and study is not None:
            key = study.tree_key
            # Remove tree item
            self.tree.remove_study_item(study)
            # Remove panel from stack and panels dict
            if key in self._panels:
                w = self._panels.pop(key)
                self.stack.removeWidget(w)
                w.deleteLater()
            # Refresh the PhysicsPanel study table
            self._panel_inner("physics").refresh()
            _solvep = self._panel_inner('solve')
            if hasattr(_solvep,'refresh'): _solvep.refresh()
            logger.info(f"Study {study.id} removed.")

        elif action == "reorder":
            # Update all study tree item labels
            for s in study_store.all():
                self.tree.update_study_item(s)
            self._panel_inner("physics").refresh()
            # Reordering can change which studies are valid coupling parents
            # (valid_coupling_parents depends on .order) — refresh the Solve
            # panel's coupling editors so stale parent lists don't linger.
            _solvep = self._panel_inner('solve')
            if hasattr(_solvep,'refresh'): _solvep.refresh()

    def _on_local_mesh_size(self, entry: dict):
        """Apply a local mesh size field to selected entities immediately."""
        # Stored and will be applied at mesh generation time — log confirmation.
        # entry['uids'] (stable model UIDs), not the old 'tags' key this used
        # to (incorrectly) reference. size_expr, when present, shows this is
        # parametric rather than a bare literal.
        size_disp = entry.get('size_expr') or f"{entry['size']:.4g}"
        logger.info(f"Local size {size_disp} registered for dim={entry['dim']} "
                    f"entities={entry.get('uids', [])}")

    def _sync_elem_settings_to_mesh(self):
        """Keep stored 1D Element Settings (beam theory, element order) in step
        with the current mesh config.

        The Meshing panel is the single authoritative source of the 1D element
        type, but Element Settings entries used to snapshot 'theory' only when
        the user pressed Apply. Switching the mesh from Euler-Bernoulli to
        Timoshenko (or vice versa) and re-meshing therefore left the stored
        entries stale, and the solver — which reads the stored value — silently
        ran the old theory. Re-syncing on every mesh change (generate / load)
        removes that failure mode, and also repairs models that were saved
        with a stale value, since mesh_cfg.json holds the authoritative one."""
        cfg = getattr(self, '_mesh_cfg', None)
        if getattr(self, '_mesh', None) is None or not cfg:
            return
        if int(cfg.get('dim', 0) or 0) != 1:
            return
        etype = cfg.get('etype')
        theory = cfg.get('theory') or ('Euler-Bernoulli' if etype == 'Beam' else None)
        for entry in elem_settings_store.all():
            if entry.dim != 1:
                continue
            f = entry.fields
            # A family change (Truss <-> Beam) is handled by the cascade-clear
            # in _on_mesh_req; never overwrite across families here.
            if f.get('elem_type') and etype and f['elem_type'] != etype:
                continue
            changed = []
            for key, val in (('eorder', cfg.get('eorder')), ('theory', theory)):
                if val is not None and f.get(key) != val:
                    changed.append(f"{key}: {f.get(key)} \u2192 {val}")
                    f[key] = val
            if changed:
                logger.info(f"Element Settings #{entry.id} updated to match mesh "
                            f"({'; '.join(changed)}).")

    def _notify_elem_settings(self):
        """Push the current actual mesh (and its cfg) into mesh-dependent panels:
        ElemSettings (element property assignment) and Physics (study creation,
        which is only allowed once a mesh exists and is restricted to physics
        types the mesh's element type supports).
        Called after every operation that can change the mesh: generate, load, clear."""
        self._sync_elem_settings_to_mesh()
        if 'elem_settings' in self._panels:
            ep = self._panel_inner('elem_settings')
            if hasattr(ep, 'on_mesh_changed'):
                ep.on_mesh_changed(self._mesh, getattr(self, '_mesh_cfg', None))
        if 'physics' in self._panels:
            pp = self._panel_inner('physics')
            if hasattr(pp, 'on_mesh_changed'):
                pp.on_mesh_changed(self._mesh, getattr(self, '_mesh_cfg', None))
        self._sync_postproc_element_family()

    def _sync_postproc_element_family(self):
        """Tell the postprocessing pickers what kind of elements the current
        mesh has, then re-populate every existing Line/Contour/Animation/
        Table settings widget. Beam meshes offer displacement + rotation Rz
        only — stress and strain are undefined for beams and must not be
        selectable (nor silently shown as zero)."""
        from .panels_postproc import set_active_element_family
        cat = (self._mesh_category(getattr(self, '_mesh_cfg', None))
               if getattr(self, '_mesh', None) is not None else None)
        set_active_element_family({'beam': 'beam', 'truss': 'truss',
                                   'plane': 'solid'}.get(cat))
        for key, wrapped in list(self._panels.items()):
            if not str(key).startswith('pp_'):
                continue
            try:
                w = wrapped.widget()
                if hasattr(w, '_populate_qty'):
                    w._populate_qty()
                    if hasattr(w, '_on_qty_changed'):
                        w._on_qty_changed()
                if hasattr(w, '_rebuild_column_list'):
                    w._rebuild_column_list()
            except Exception as e:
                logger.warn(f"Could not refresh postproc quantity list: {e}")

    # ── Mesh-type-change / clear-mesh cascade ───────────────────────────────

    @staticmethod
    def _mesh_category(cfg) -> Optional[str]:
        """Collapse a mesh cfg down to one of three coarse families whose
        change invalidates existing Element Settings: 'truss', 'beam', or
        'plane' (Triangle/Quadrilateral are both 'plane' — either is a
        continuum 2D element as far as Element Settings are concerned)."""
        if not cfg:
            return None
        if cfg.get('dim') == 1:
            return 'truss' if cfg.get('etype') == 'Truss' else 'beam'
        return 'plane'

    def _warn_and_cascade_clear(self, reason: str) -> bool:
        """If Element Settings or Studies currently exist, ask the user to
        confirm before wiping them. Returns True if it's OK to proceed
        (either nothing depended on the mesh, or the user confirmed),
        False if the user cancelled."""
        n_es = len(elem_settings_store.all())
        n_st = len(study_store.all())
        if n_es == 0 and n_st == 0:
            return True
        parts = []
        if n_es: parts.append(f"{n_es} Element Setting{'s' if n_es != 1 else ''}")
        if n_st: parts.append(f"{n_st} Stud{'ies' if n_st != 1 else 'y'}")
        msg = (f"{reason}\n\nThis will delete {' and '.join(parts)} that "
               f"depend on the current mesh. This cannot be undone.\n\n"
               f"Continue?")
        reply = QMessageBox.warning(
            self, "This will delete dependent data", msg,
            QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel)
        if reply != QMessageBox.Yes:
            return False
        elem_settings_store.clear()
        for s in list(study_store.all()):
            study_store.remove(s.id)
        logger.warn(f"Cleared {n_es} element setting(s) and {n_st} "
                    f"stud{'ies' if n_st != 1 else 'y'} — mesh type changed.")
        return True

    def _on_clear_mesh_req(self):
        """Handle the Meshing panel's 'Clear Mesh' button."""
        if getattr(self, '_mesh', None) is None:
            logger.info("No mesh to clear.")
            return
        if not self._warn_and_cascade_clear("Clearing the mesh."):
            return
        kernel.clear_mesh()
        self._mesh = None
        self._mesh_cfg = None
        self._notify_elem_settings()
        _solvep = self._panel_inner('solve')
        if hasattr(_solvep, 'refresh'): _solvep.refresh()
        self.status.showMessage("Mesh cleared.", 3000)

    def _on_mesh_req(self, cfg):
        old_cat = self._mesh_category(getattr(self, '_mesh_cfg', None))
        new_cat = self._mesh_category(cfg)
        if old_cat is not None and new_cat != old_cat:
            if not self._warn_and_cascade_clear(
                    f"Changing mesh type from {old_cat} to {new_cat}."):
                self.status.showMessage("Meshing cancelled.", 3000)
                return
        logger.info(f"Meshing {cfg['etype']} order={cfg['eorder']} size={cfg['msize']}")
        self.status.showMessage("Generating mesh..."); QApplication.processEvents()
        # Silence the geo-changed callback during meshing — generate_mesh calls
        # _sync() which would fire _on_geo_changed → QTimer → canvas repaint,
        # causing re-entrancy and an endless refresh loop.
        _saved_changed = kernel.changed
        kernel.changed = None
        try:
            mesh = kernel.generate_mesh(
                msize=cfg['msize'], etype=cfg['etype'], eorder=cfg['eorder'],
                target_dim=cfg['dim'], algo=cfg['algo'],
                local_sizes=cfg.get('local_sizes', []))
        except Exception as e:
            kernel.changed = _saved_changed
            logger.error(traceback.format_exc()); self.status.showMessage(f"Meshing failed: {e}"); return
        finally:
            kernel.changed = _saved_changed
        self._mesh = mesh; self._mesh_cfg = cfg
        # Cache .msh bytes now so save doesn't need to call gmsh.write() again
        try:
            import tempfile as _tf, os as _os
            with _tf.NamedTemporaryFile(suffix='.msh', delete=False) as _f:
                _p = _f.name
            gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
            gmsh.write(_p)
            with open(_p, 'rb') as _f: mesh._msh_bytes = _f.read()
            _os.unlink(_p)
        except Exception:
            mesh._msh_bytes = None
        self.canvas.show_mesh(mesh); self.inspector.update_stats(mesh)
        self.inspector._set_view("mesh")
        self.status.showMessage(
            f"Mesh ready  {len(mesh.nodes)} nodes  {len(mesh.elements)} elements")
        self._notify_elem_settings()

    # ── Console command registration ────────────────────────────────────────
    #
    # Every action reachable from a GUI button should also be reachable from
    # the console under a short, stable name — see commands.py for the full
    # design note. Pure, stateless actions (Geometry, Parameters) are
    # implemented as real functions in commands.py. Actions that are
    # inherently tied to this window's live state (mesh generation cascades,
    # file I/O, solve) are registered here by BINDING the existing handler
    # methods, so calling e.g. `generate_mesh(msize=0.05)` from the console
    # runs through the identical validation/confirmation/cascade-clear logic
    # as clicking the button — there is no second implementation to drift
    # out of sync.
    def _register_console_commands(self):
        R = cmd_registry
        # Mesh — thin wrappers that build the same cfg dict the Meshing
        # panel builds, then hand it to the SAME handler the panel's
        # "Generate Mesh" button uses (cascade-clear warning included).
        R.register("generate_mesh", "Meshing",
            "Generate a mesh: generate_mesh(dim=2, family='Triangle', eorder=2, "
            "algo='Frontal-Delaunay', msize=0.1, local_sizes=None). Same "
            "cascade-clear confirmation as the Meshing panel's Generate button "
            "if this changes the mesh family (truss/beam/plane) and Element "
            "Settings or Studies already depend on the old mesh.")(self._cmd_generate_mesh)
        R.register_bound(self, "_on_clear_mesh_req", "clear_mesh", "Meshing",
            "Clear the current mesh (same confirmation as the Meshing panel's Clear Mesh button).")
        # Geometry rebuild / import / export / full clear (Rebuild Geometry panel)
        R.register_bound(self, "_on_rebuild_geo", "rebuild_geometry", "Geometry",
            "Replay the geometry ledger with current parameter values, same as "
            "Rebuild Geometry's Rebuild Now button. Clears the mesh.")
        R.register("import_geometry", "Geometry",
            "import_geometry(path) — import a .brep/.step/.iges file (no file dialog), "
            "same as Rebuild Geometry's Import button.")(self._cmd_import_geometry)
        R.register("export_geometry", "Geometry",
            "export_geometry(path) — export current geometry to .brep (no file dialog), "
            "same as Rebuild Geometry's Export button.")(self._cmd_export_geometry)
        R.register("clear_all_geometry", "Geometry",
            "Remove every geometry entity, operation, and the mesh — same "
            "confirmation as Rebuild Geometry's Clear All Geometry button "
            "(pass confirm=False to skip it). Distinct from clear_geometry(), "
            "which only resets the kernel without the confirmation/mesh/canvas "
            "bookkeeping this window-level version does.")(self._cmd_clear_all_geometry)
        # File I/O
        R.register("new_model", "File",
            "Start a new, empty model. Prompts to confirm discarding unsaved "
            "work, same as File ▸ New (pass confirm=False to skip the prompt).")(self._cmd_new_model)
        R.register_bound(self, "_do_open", "open_model", "File",
            "open_model(path) — load a .fea.zip model from disk (no file dialog).")
        R.register("save_model", "File",
            "save_model(path=None) — save to `path`, or to the currently open "
            "file if path is omitted (same as File ▸ Save).")(self._cmd_save_model)
        R.register("save_model_as", "File",
            "save_model_as(path) — save to `path`, appending the .fea.zip "
            "extension if missing (same as File ▸ Save As).")(self._cmd_save_model_as)
        # Solve — routes to the Solve panel's own button handler so the
        # exact same per-study validation (e.g. "solver not yet implemented"
        # checks) runs, whether triggered by click or by script.
        R.register("solve", "Solve",
            "solve(sweep_param=None, sweep_values=None, output_dir='') — run "
            "the solver for all configured studies, same as the Solve "
            "panel's ⚡ Solve button (F5). Same 'not yet implemented' / "
            "'missing time settings' checks. For a parametric sweep, pass "
            "sweep_param='paramName' and sweep_values=[...] (equivalent to "
            "the panel's range(start, step, stop) sweep).")(self._cmd_solve)
        # Physics — study creation needs the live mesh (to validate which
        # physics types are allowed), so it's registered here rather than
        # as a pure commands.py function.
        R.register("create_study", "Physics",
            "create_study(physics, time_type) — physics: 'Solid Mechanics'|"
            "'Heat Transfer'; time_type: 'Stationary'|'Transient'|"
            "'Eigenfrequency'|'Linear Buckling' (solid only). Same mesh-type "
            "compatibility check as the Studies panel's Add Study button. "
            "Returns the new study's id.")(self._cmd_create_study)
        # Postprocessing — every action needs the live PostprocPanel/canvas
        # tabs, so these are all bound wrappers.
        R.register("create_postproc", "Postproc",
            "create_postproc(kind) — kind: 'contour'|'deformed'|'line'|"
            "'animation'|'table'. Same as Postprocessing ▸ + <kind>. "
            "Returns the new instance's id.")(self._cmd_create_postproc)
        R.register("remove_postproc", "Postproc",
            "remove_postproc(inst_id) — delete a postproc instance, same as "
            "selecting its row and clicking Remove.")(self._cmd_remove_postproc)
        R.register("list_postproc", "Postproc",
            "list_postproc() — [{'id','kind','name'}, ...] for every "
            "postproc instance.")(self._cmd_list_postproc)
        R.register("get_postproc_config", "Postproc",
            "get_postproc_config(inst_id) — current settings dict for an "
            "instance (same shape configure_postproc() accepts) — use this "
            "to see which keys a given kind supports.")(self._cmd_get_postproc_config)
        R.register("configure_postproc", "Postproc",
            "configure_postproc(inst_id, **cfg) — set an instance's "
            "settings and render it, same as filling in its settings panel "
            "and clicking Apply/Build. Unset keys keep their current value "
            "— call get_postproc_config(inst_id) first to see what's "
            "available for that instance's kind (e.g. contour: study_id, "
            "quantity, component, cmap, nodal_avg, fix_range, range_min, "
            "range_max; line: study_id, x_mode, vertices/points, color; "
            "animation: study_id, plot_type, anim_axis='time'|'parameter'|'ramp' "
            "(ramp = gradual initial→final change, works for stationary results; "
            "ramp_frames=N, ramp_return=True for load→unload), quantity, ...; table: "
            "study_id, columns, sweep_indices, time_indices).")(self._cmd_configure_postproc)
        R.register("use_auto_range", "Postproc",
            "use_auto_range(inst_id) — pull the last-rendered contour's "
            "actual data min/max into its range settings, same as 'Use "
            "Current Data Range'. Render (configure_postproc) at least once "
            "first.")(self._cmd_use_auto_range)
        R.register("export_table", "Postproc",
            "export_table(inst_id, path) — export a Table instance's "
            "currently-rendered rows to CSV/TSV/TXT (delimiter from the "
            "extension), same as its Save Table button minus the file "
            "dialog.")(self._cmd_export_table)
        R.register("export_animation", "Postproc",
            "export_animation(inst_id, path, fmt='mp4') — export a built "
            "Animation instance to MP4 (needs ffmpeg on PATH) or GIF, same "
            "as its Export button minus the file dialog. Call "
            "configure_postproc(inst_id, ...) first to build it.")(self._cmd_export_animation)
        # Help
        R.register("help", "Help", "help() lists every command; help('name') "
                   "shows one command's signature and description.")(console_help)
    def _cmd_generate_mesh(self, dim: int = 2, family: str = "Triangle",
                            eorder: int = 2, algo: str = "Frontal-Delaunay",
                            msize=0.1, local_sizes: Optional[list] = None,
                            theory: Optional[str] = None):
        """Console/script equivalent of the Meshing panel's Generate button.
        msize (and each local_sizes entry's 'size'/'radius') may be a plain
        number or a length-category parameter name/expression string, same
        as typing it into the Meshing panel's fields — e.g.
        generate_mesh(msize="h_mesh") ties the mesh to that parameter, so a
        later sweep() over h_mesh will re-mesh at every step."""
        from .app_globals import eval_param_checked
        msize_expr = str(msize)
        msize_val = eval_param_checked(msize_expr, "length")
        if msize_val is None:
            return
        norm_local = []
        for ls in (local_sizes or []):
            entry = dict(ls)
            if 'size' not in entry or 'radius' not in entry:
                logger.error("Local mesh size entry is missing 'size' or 'radius'.")
                return
            size_expr = str(entry['size'])
            size_val = eval_param_checked(size_expr, "length")
            if size_val is None:
                return
            radius_expr = str(entry['radius'])
            radius_val = eval_param_checked(radius_expr, "length")
            if radius_val is None:
                return
            entry['size'] = size_val; entry['size_expr'] = size_expr
            entry['radius'] = radius_val; entry['radius_expr'] = radius_expr
            norm_local.append(entry)
        cfg = dict(dim=int(dim), etype=family, eorder=int(eorder), algo=algo,
                   gauss="Enhanced", msize=msize_val, msize_expr=msize_expr,
                   local_sizes=norm_local)
        if int(dim) == 1:
            cfg["theory"] = theory or "Euler-Bernoulli"
        self._on_mesh_req(cfg)

    def _cmd_new_model(self, confirm: bool = True):
        """Console/script equivalent of File ▸ New."""
        if confirm and not self._confirm_discard():
            return
        self._clear_all_state()
        self._current_file = None
        self._update_title()
        self.status.showMessage("New model created.")

    def _cmd_save_model(self, path: Optional[str] = None):
        """Console/script equivalent of File ▸ Save."""
        target = path or self._current_file
        if not target:
            logger.warn("No file path given and no file is currently open — use save_model_as(path).")
            return
        self._do_save(target)

    def _cmd_save_model_as(self, path: str):
        """Console/script equivalent of File ▸ Save As."""
        if not path.endswith(MODEL_FILE_EXT):
            path += MODEL_FILE_EXT
        self._do_save(path)

    def _cmd_solve(self, sweep_param: Optional[str] = None,
                   sweep_values: Optional[list] = None, output_dir: str = ""):
        """Console/script equivalent of the Solve panel's ⚡ Solve button —
        same 'not yet implemented' and 'missing time settings' pre-checks,
        computed directly from study_store (no live Solve panel needed).
        For a parametric sweep, pass sweep_param='paramName' and
        sweep_values=[...]."""
        from .panels_solve import _solver_options_for, _StudySolverRow
        studies = study_store.all()
        if not studies:
            logger.warn("Create a study first.")
            return
        for s in studies:
            solver_type = _solver_options_for(s)[0]
            if "Not yet implemented" in solver_type:
                logger.warn(
                    f"The solver for '{s.label}' is not yet implemented. Currently "
                    f"available: Stationary Solid, Stationary Heat Transfer, "
                    f"Transient Solid (Newmark-β), Transient Heat Transfer (Crank-Nicolson).")
                return
        for s in studies:
            if s.time_type == "Transient" and _StudySolverRow._get_time_settings(s) is None:
                logger.warn(f"Study '{s.label}' is transient but has no time settings "
                           f"— call set_time_settings({s.id}, ...) first.")
                return
        sweep_cfg = None
        if sweep_param is not None:
            if not sweep_values:
                logger.warn("sweep_values required when sweep_param is given.")
                return
            sweep_cfg = dict(param=sweep_param, values=list(sweep_values))
        study_cfgs = [dict(study_id=s.id, solver_type=_solver_options_for(s)[0]) for s in studies]
        self._run_solver_cfg(dict(study_cfgs=study_cfgs, sweep=sweep_cfg, output_dir=output_dir))

    def _cmd_create_study(self, physics: str, time_type: str):
        """Console/script equivalent of the Studies panel's Add Study
        button — same mesh-type compatibility check."""
        from .panels_elem_settings import _infer_mesh_type
        from .panels_physics import _allowed_physics_for
        mt = _infer_mesh_type(self._mesh, getattr(self, "_mesh_cfg", None))
        if mt is None:
            logger.warn("A study can only be created once a mesh exists. "
                         "Generate a mesh first.")
            return None
        allowed = _allowed_physics_for(mt)
        if physics not in allowed:
            logger.warn(f"'{physics}' is not available for the current mesh "
                        f"({mt['label']}). Available: {', '.join(allowed)}.")
            return None
        s = Study(len(study_store.all()) + 1, physics, time_type)
        study_store.add(s)
        logger.info(f"Created {s.label}")
        return s.id

    # ── Postprocessing console commands ─────────────────────────────────
    def _cmd_create_postproc(self, kind: str):
        """Console/script equivalent of Postprocessing ▸ + <kind>."""
        valid = ("contour", "deformed", "line", "animation", "table")
        if kind not in valid:
            logger.warn(f"Unknown postproc kind '{kind}'. Expected one of {valid}.")
            return None
        pp = self._panel_inner("postproc")
        if pp is None:
            logger.warn("Postprocessing panel not available.")
            return None
        return pp._add(kind)

    def _cmd_remove_postproc(self, inst_id: int):
        """Console/script equivalent of selecting a postproc row and
        clicking Remove."""
        pp = self._panel_inner("postproc")
        if pp is None:
            return False
        return pp.remove_by_id(int(inst_id))

    def _cmd_list_postproc(self):
        """[{'id','kind','name'}, ...] for every postproc instance."""
        pp = self._panel_inner("postproc")
        return pp.all_instances() if pp is not None else []

    def _pp_settings_widget(self, inst_id: int):
        skey = f"pp_{int(inst_id)}"
        wrapped = self._panels.get(skey)
        if wrapped is None:
            logger.warn(f"No such postproc instance: #{inst_id}")
            return None
        return wrapped.widget()

    def _cmd_get_postproc_config(self, inst_id: int):
        """Current settings dict for a postproc instance — see
        configure_postproc()'s docstring for the accepted keys."""
        w = self._pp_settings_widget(inst_id)
        return w.get_cfg() if w is not None else None

    def _cmd_configure_postproc(self, inst_id: int, **cfg):
        """Console/script equivalent of filling in a postproc instance's
        settings panel and clicking Apply/Build Animation. Merges `cfg`
        into the instance's CURRENT settings (via get_cfg()/set_cfg(), the
        same round-trip used to save/restore a model), so unset keys keep
        their current value — a partial update like
        configure_postproc(1, cmap='viridis') works without needing to
        repeat every other field."""
        w = self._pp_settings_widget(inst_id)
        if w is None:
            return None
        merged = w.get_cfg()
        merged.update(cfg)
        w.set_cfg(merged)
        w._emit()  # same as clicking Apply/Build Animation — renders via _on_pp_apply
        return w.get_cfg()

    def _cmd_use_auto_range(self, inst_id: int):
        """Console/script equivalent of a contour's 'Use Current Data
        Range' button."""
        self._on_pp_use_auto_range(int(inst_id))

    def _cmd_export_table(self, inst_id: int, path: str):
        """Console/script equivalent of a Table instance's Save Table
        button (no file dialog)."""
        info = self._pp_tabs.get(int(inst_id))
        if info is None or info["kind"] != "table":
            logger.warn(f"#{inst_id} is not a Table postproc instance.")
            return
        info["tab"]._save_table(path)

    def _cmd_export_animation(self, inst_id: int, path: str, fmt: str = "mp4"):
        """Console/script equivalent of an Animation instance's Export
        button (no file dialog). Build it first with configure_postproc()."""
        info = self._pp_tabs.get(int(inst_id))
        if info is None or info["kind"] != "animation":
            logger.warn(f"#{inst_id} is not an Animation postproc instance.")
            return
        if fmt not in ("mp4", "gif"):
            logger.warn("fmt must be 'mp4' or 'gif'.")
            return
        info["tab"]._export(fmt, path)

    def _console_ns(self):
        ns = dict(kernel=kernel,canvas=self.canvas,mesh=self._mesh,ledger=ledger,
                    named_sel_store=named_sel_store,param_store=param_store,
                    mat_store=mat_store,mat_assign_store=mat_assign_store,
                    study_store=study_store,
                    np=np,logger=logger,C=C,gmsh=gmsh,GMSH_ALGO_2D=GMSH_ALGO_2D,
                    math=math,pi=math.pi)
        # Every registered command (Geometry, Parameters, Meshing, File,
        # Solve, Help, ...) becomes directly callable from the console under
        # its short name, e.g. add_disk(0,0,1,1) or help().
        ns.update(cmd_registry.namespace())
        return ns

    def _on_settings_changed(self):
        """React to app_settings.changed signal — apply live changes to UI."""
        # Update meshing panel defaults
        mp = self._panel_inner('meshing')
        if hasattr(mp, 'msize'):
            # msize is now a ParamInput (setText, not the spinbox's setValue)
            # — only overwrite it if it's still a bare literal; leave a
            # parametric expression (e.g. "h_mesh") alone so changing the
            # app-wide default doesn't clobber a param reference the user
            # has already set up here.
            try:
                current = float(mp.msize.text)
                is_literal = True
            except ValueError:
                is_literal = False
            if is_literal:
                mp.msize.setText(str(app_settings.get('default_mesh_size', 0.1)))
        if hasattr(mp, 'eorder'):
            mp.eorder.setValue(app_settings.get('default_elem_order', 2))
        # Re-render all postproc contour tabs with updated colormap/scale
        if hasattr(self, '_solver_result') and self._solver_result and self._solver_result.success:
            self._pp_render_all()
        self.status.showMessage("Settings applied.")

    # ── Postprocessing instance management ────────────────────────────────────

    def _on_pp_instance_added(self, inst_id: int, kind: str, name: str):
        """Create a canvas tab + left-stack settings panel for a new postproc instance."""
        from .app_globals import _scroll_wrap

        # Create the centre display tab
        if kind == "contour":
            tab_w   = ContourTab()
            sett_w  = ContourSettings(name)
        elif kind == "deformed":
            tab_w   = DeformedShapeTab()
            sett_w  = DeformedShapeSettings(name)
        elif kind == "line":
            tab_w   = LinePlotTab()
            sett_w  = LinePlotSettings(name)
        elif kind == "animation":
            tab_w   = AnimationTab()
            sett_w  = AnimationSettings(name)
        else:
            tab_w   = ResultTableTab()
            sett_w  = TableSettings(name)

        icons = {"contour": "📊", "deformed": "🔀", "line": "📈",
                 "animation": "🎬", "table": "📋"}
        tab_idx = self.canvas_tabs.addTab(tab_w, f"{icons.get(kind,'📊')}  {name}")
        self.canvas_tabs.setCurrentIndex(tab_idx)

        # Register settings panel in the left stack — do NOT switch to it here;
        # the left panel stays on the Postprocessing manager so the user can keep
        # adding/removing instances without losing context. The canvas tab switches
        # so the new plot is immediately visible.
        skey = f"pp_{inst_id}"
        wrapped = _scroll_wrap(sett_w)
        self._panels[skey] = wrapped
        self.stack.addWidget(wrapped)
        # Stay on postproc manager panel in the left stack
        if "postproc" in self._panels:
            self.stack.setCurrentWidget(self._panels["postproc"])

        # Add tree item under Postprocessing (mirrors how studies appear under Physics)
        self.tree.add_pp_item(inst_id, skey, f"{icons.get(kind,'📊')}  {name}")

        # Wire Apply button → render
        sett_w.apply_requested.connect(
            lambda cfg, iid=inst_id: self._on_pp_apply(iid, cfg))
        # Wire "Use Current Data Range" (contour only) → picker, no typing needed
        if hasattr(sett_w, 'use_auto_range_requested'):
            sett_w.use_auto_range_requested.connect(
                lambda iid=inst_id: self._on_pp_use_auto_range(iid))
        # Line Plot settings can pull point/vertex coordinates straight from
        # the Inspector's current mesh-node selection.
        if hasattr(sett_w, 'link_inspector'):
            sett_w.link_inspector(self.inspector)
        if hasattr(sett_w, 'link_mesh_provider'):
            sett_w.link_mesh_provider(lambda: self._mesh)

        self._pp_tabs[inst_id] = {"tab": tab_w, "kind": kind,
                                   "skey": skey, "tab_idx": tab_idx}

        # Wire node-visibility toggle to this tab too — previously this only
        # drove the main mesh viewer (self.canvas.set_nodes_visible), so the
        # "Nodes: Visible/Hidden" button silently had no effect on Contour /
        # Deformed-Shape plots even though those tabs already implement
        # set_nodes_visible(). Sync it to the button's CURRENT state right
        # away so a tab opened after the button was toggled starts correct
        # too, not just tabs opened before the next toggle.
        if hasattr(tab_w, 'set_nodes_visible'):
            self.inspector.nodes_visible_changed.connect(tab_w.set_nodes_visible)
            tab_w.set_nodes_visible(self.inspector._show_nodes_btn.isChecked())

        # If this instance was restored from a saved file, apply saved cfg
        # AND re-render immediately, so re-opening a model brings back the
        # actual graph/table — not just an empty tab waiting for Apply.
        if "postproc" in self._panels:
            pp_panel = self._panels["postproc"].widget()
            restore_cfgs = getattr(pp_panel, "_restore_cfgs", {})
            if inst_id in restore_cfgs:
                saved_cfg = restore_cfgs.pop(inst_id)
                if saved_cfg:
                    self._apply_saved_cfg_to_widget(sett_w, saved_cfg)
                    if self._mesh is not None:
                        self._pp_render_one(inst_id, saved_cfg)

        # Connect plot signals to inspector (hover info, selection)
        if hasattr(tab_w, 'info_signal'):
            tab_w.info_signal.connect(self.inspector.update_info)
        if hasattr(tab_w, 'status_signal'):
            tab_w.status_signal.connect(self.status.showMessage)
        if hasattr(tab_w, 'selection_signal'):
            tab_w.selection_signal.connect(self.inspector.update_selection)
        # Connect inspector hover-mode changes to this tab
        if hasattr(tab_w, 'set_hover_mode'):
            self.inspector.hover_mode_changed.connect(tab_w.set_hover_mode)
        # Connect Gauss-point toggle button (inspector) → this tab
        if hasattr(tab_w, 'set_gauss_visible'):
            self.inspector.gauss_visible_changed.connect(tab_w.set_gauss_visible)
            # Sync initial state (button may already be toggled on)
            tab_w.set_gauss_visible(self.inspector._show_gauss_btn.isChecked())

        # Do NOT auto-render — the user must click Apply in the settings panel.
        # This avoids expensive renders for figures that haven't been configured yet.

    def _on_pp_instance_removed(self, inst_id: int):
        """Remove the canvas tab and settings panel for a deleted postproc instance."""
        info = self._pp_tabs.pop(inst_id, None)
        if info is None:
            return
        # Remove canvas tab
        for i in range(self.canvas_tabs.count()):
            if self.canvas_tabs.widget(i) is info["tab"]:
                self.canvas_tabs.removeTab(i)
                break
        # Remove left-stack settings panel
        skey = info["skey"]
        if skey in self._panels:
            w = self._panels.pop(skey)
            self.stack.removeWidget(w)
            w.deleteLater()
        # Remove tree item
        self.tree.remove_pp_item(inst_id)
        # Return focus to postproc manager
        if "postproc" in self._panels:
            self.stack.setCurrentWidget(self._panels["postproc"])

    def _on_canvas_tab_changed(self, index: int):
        """Clicking a Contour/Deformed/etc. tab directly in the model viewer
        should behave the same as clicking its row in the Postprocessing
        panel's table: sync the tree selection and switch the left settings
        panel. Tabs that aren't tied to a postproc instance (e.g. the base
        'Model' tab) are left alone."""
        w = self.canvas_tabs.widget(index)
        for inst_id, info in self._pp_tabs.items():
            if info["tab"] is w:
                self._on_pp_instance_selected(inst_id)
                return

    def _on_pp_instance_selected(self, inst_id: int):
        """Switch left stack and canvas tab to the selected postproc instance.
        Called from any of three directions — a table row click in the
        Postprocessing panel, a tree-navigator click on the instance's own
        node, or clicking its tab in the model viewer — and keeps the other
        two in sync so tree, table, canvas tab, and settings panel always
        agree on which instance is "current"."""
        info = self._pp_tabs.get(inst_id)
        if info is None:
            return
        # Switch canvas tab
        for i in range(self.canvas_tabs.count()):
            if self.canvas_tabs.widget(i) is info["tab"]:
                self.canvas_tabs.setCurrentIndex(i)
                break
        # Switch left stack to settings panel
        skey = info["skey"]
        if skey in self._panels:
            self.stack.setCurrentWidget(self._panels[skey])
        # Switch inspector to mesh mode so hover/select controls are visible
        self.inspector._set_view("mesh")
        # Keep the tree navigator's selection and the Postprocessing panel's
        # table selection in sync with whichever one wasn't the trigger.
        self.tree.select_pp_item(inst_id)
        if "postproc" in self._panels:
            self._panels["postproc"].widget().select_instance(inst_id)

    def _apply_saved_cfg_to_widget(self, widget, cfg: dict):
        """Apply a saved config dict to a settings widget's controls — the
        counterpart to widget.get_cfg(), used when restoring a postproc
        instance from a saved model. Each settings widget class owns a
        set_cfg() that knows its own fields; this falls back to the older
        generic field-by-field restore only for a widget that doesn't
        (kept for forward/backward compatibility)."""
        try:
            if hasattr(widget, "set_cfg"):
                widget.set_cfg(cfg)
                return
            # Fallback: best-effort generic restore
            if hasattr(widget, "_refresh_studies"):
                widget._refresh_studies()
            if hasattr(widget, "_study"):
                sid = cfg.get("study_id")
                if sid is not None:
                    for i in range(widget._study.count()):
                        if widget._study.itemData(i) == sid:
                            widget._study.setCurrentIndex(i); break
            if hasattr(widget, "_qty"):
                from .panels_postproc import QTY_KEYS
                qty = cfg.get("quantity", "vmises")
                if qty in QTY_KEYS:
                    widget._qty.setCurrentIndex(QTY_KEYS.index(qty))
            if hasattr(widget, "_cmap"):
                idx = widget._cmap.findText(cfg.get("cmap", "jet"))
                if idx >= 0: widget._cmap.setCurrentIndex(idx)
            if hasattr(widget, "_avg"):
                widget._avg.setCurrentIndex(0 if cfg.get("nodal_avg", True) else 1)
            if hasattr(widget, "_scale"):
                widget._scale.setValue(float(cfg.get("deform_scale", 1.0)))
            if hasattr(widget, "_undef"):
                widget._undef.setCurrentIndex(0 if cfg.get("show_undeformed", True) else 1)
            if hasattr(widget, "_ref"):
                ref = str(cfg.get("refinement", 10))
                idx = widget._ref.findText(ref)
                if idx >= 0: widget._ref.setCurrentIndex(idx)
        except Exception as e:
            logger.warn(f"Could not restore settings widget: {e}")

    def _on_pp_apply(self, inst_id: int, cfg: dict):
        """Settings panel Apply clicked — re-render that instance's tab."""
        self._pp_render_one(inst_id, cfg)

    def _on_pp_use_auto_range(self, inst_id: int):
        """'Use Current Data Range' clicked — pull the last-rendered tab's
        actual min/max and drop them straight into the Min/Max spinboxes,
        so the user picks a range from real data instead of typing guesses."""
        info = self._pp_tabs.get(inst_id)
        if info is None:
            return
        tab_w = info["tab"]
        skey = info["skey"]
        if not hasattr(tab_w, 'get_last_auto_range'):
            return
        rng = tab_w.get_last_auto_range()
        if rng is None:
            self.status.showMessage(
                "Click Apply once first so there's a data range to use.", 4000)
            return
        if skey in self._panels:
            sett_w = self._panels[skey].widget()
            if hasattr(sett_w, 'apply_auto_range'):
                sett_w.apply_auto_range(*rng)
                self.status.showMessage(
                    f"Colourbar range set to data min/max "
                    f"({rng[0]:.4g} … {rng[1]:.4g}). Click Apply to use it.", 4000)

    def _pp_render_one(self, inst_id: int, cfg: dict):
        """Render one postproc tab — always loads the result fresh from the
        temp file written at solve time, so re-runs are always reflected."""
        info = self._pp_tabs.get(inst_id)
        if info is None or self._mesh is None:
            return

        # A heavy (contour/line/animation) render is already in flight —
        # queue this one instead of dropping it (matters for
        # _pp_render_all() re-rendering several tabs after a solve). The
        # queued cfg is applied by re-entering this method once the
        # current job's on_done callback has run.
        if self._plot_thread is not None:
            self._plot_queue[inst_id] = cfg
            return

        study_id    = cfg.get("study_id")
        sweep_index = cfg.get("sweep_index", -1)   # -1 = not a sweep / show first

        # Load from temp file (always the latest run for this study)
        raw = self._load_result_file(study_id) if study_id is not None else None

        # Fallback only if no study-specific file exists yet
        if raw is None and study_id is None:
            raw = self._solver_result
        if raw is None or not raw.success:
            self.status.showMessage(
                "No result for selected study — run the solver first.")
            return

        # Push sweep/transient metadata into the settings widget for the dropdowns,
        # then extract the requested step.
        is_sweep_result     = getattr(raw, 'is_sweep',    False)
        is_transient_result = getattr(raw, 'is_transient',False)
        skey = info.get("skey", "")

        # For a combined sweep+transient result, select the sweep row first so
        # save_times (pushed below) reflects that row's own time axis.
        idx_sweep = None
        if is_sweep_result:
            idx_sweep = sweep_index if sweep_index >= 0 else 0
            idx_sweep = min(idx_sweep, len(raw.sweep_values) - 1) if raw.sweep_values else 0
            if is_transient_result and hasattr(raw, 'set_sweep_index'):
                raw.set_sweep_index(idx_sweep)

        # Resolve the transient time-step index up front (used both to sync
        # the Time combo below and to extract the result further down).
        idx_time = None
        if is_transient_result:
            time_index = cfg.get("time_index", -1)
            idx_time = time_index if time_index >= 0 else 0
            idx_time = min(idx_time, len(raw.save_times) - 1) if raw.save_times else 0

        if skey in self._panels:
            settings_widget = self._panels[skey].widget()
            if hasattr(settings_widget, 'update_sweep_values'):
                if is_sweep_result:
                    settings_widget.update_sweep_values(
                        raw.sweep_param, raw.sweep_values)
                    # Sync the combo to the sweep step this cfg actually
                    # requested (update_sweep_values() only preserves
                    # whatever the combo happened to show before — on a
                    # freshly-restored panel that's index 0, which would
                    # otherwise silently disagree with the rendered step).
                    combo = getattr(settings_widget, '_sweep_combo', None)
                    if combo is not None:
                        for i in range(combo.count()):
                            if combo.itemData(i) == idx_sweep:
                                combo.blockSignals(True)
                                combo.setCurrentIndex(i)
                                combo.blockSignals(False)
                                break
                else:
                    settings_widget.update_sweep_values(None, [])
            if hasattr(settings_widget, 'update_time_values'):
                if is_transient_result:
                    settings_widget.update_time_values(raw.save_times)
                    combo = getattr(settings_widget, '_time_combo', None)
                    if combo is not None:
                        for i in range(combo.count()):
                            if combo.itemData(i) == idx_time:
                                combo.blockSignals(True)
                                combo.setCurrentIndex(i)
                                combo.blockSignals(False)
                                break
                else:
                    settings_widget.update_time_values([])

        if is_sweep_result and is_transient_result:
            r = raw.get(idx_sweep, idx_time)
        elif is_sweep_result:
            r = raw.get(idx_sweep)
        elif is_transient_result:
            r = raw.get(min(idx_time, raw._n - 1))
        else:
            r = raw

        tab = info["tab"]; kind = info["kind"]
        # Prefer the mesh this specific result was actually solved on (set
        # by _extract_step()/_extract_combined() when the saved file has
        # per-step connectivity — see _save_sweep_result_file()) over
        # self._mesh, the single mesh currently loaded in the GUI. For a
        # mesh-size sweep those are NOT the same thing once a step other
        # than the base one has been re-meshed: pairing a step's values
        # with the wrong connectivity would silently mislabel/misdraw
        # contours, deformed shapes, and interpolated line samples.
        m = getattr(r, 'mesh', None) or self._mesh
        if kind == "contour":
            from .settings import app_settings
            quantity    = cfg.get("quantity", "vmises")
            cmap        = cfg.get("cmap", app_settings.get("result_colormap", "jet"))
            refinement  = cfg.get("refinement", 10)
            nodal_avg   = cfg.get("nodal_avg", True)
            unit        = cfg.get("unit")
            vmin        = cfg.get("vmin"); vmax = cfg.get("vmax")
            cbar_format = cfg.get("cbar_format", "Scientific")
            title       = cfg.get("title")

            def _compute(pc, cc, m=m, r=r, quantity=quantity, cmap=cmap,
                        refinement=refinement, nodal_avg=nodal_avg, unit=unit,
                        vmin=vmin, vmax=vmax):
                return _compute_contour_data(m, r, quantity, cmap, refinement,
                                             nodal_avg, unit, vmin, vmax,
                                             progress_callback=pc, cancel_check=cc)

            def _done(data, tab=tab, m=m, r=r, quantity=quantity, cmap=cmap,
                      nodal_avg=nodal_avg, vmin=vmin, vmax=vmax,
                      cbar_format=cbar_format, title=title):
                tab.apply_computed(m, r, quantity, cmap, nodal_avg, vmin, vmax,
                                   cbar_format, title, data)

            self._start_plot_job(inst_id, _compute, _done, busy_text="Rendering contour…")

        elif kind == "deformed":
            tab.render(m, r,
                       cfg.get("deform_scale", 1.0),
                       cfg.get("show_undeformed", True),
                       cfg.get("refinement", 10))

        elif kind == "line":
            def _compute(pc, cc, m=m, r=r, cfg=cfg, raw=raw,
                        idx_sweep=idx_sweep, idx_time=idx_time):
                return _compute_line_series(m, r, cfg, raw, idx_sweep, idx_time,
                                            progress_callback=pc, cancel_check=cc)

            def _done(result, tab=tab, m=m, r=r, cfg=cfg):
                series, xlabel = result
                tab.apply_computed(m, r, series, xlabel, cfg)

            self._start_plot_job(inst_id, _compute, _done, busy_text="Plotting series…")

        elif kind == "animation":
            # Animation needs every step along its chosen axis, not just the
            # single resolved snapshot `r` — it re-walks `raw` itself (see
            # _resolve_animation_frames in panels_postproc.py). Frame-building
            # is done per-frame on the background thread with its own
            # progress ("Building frame i/N"), same as the transient solver.
            steps = tab.begin_render(m, r, cfg, raw=raw, idx_sweep=idx_sweep, idx_time=idx_time)
            if steps is None:
                return  # tab already shows its own "nothing to animate" message
            job = tab.build_job(m, steps, cfg)

            def _compute(pc, cc, job=job):
                return job(pc, cc)

            def _done(computed, tab=tab, cfg=cfg):
                tab.finish_render(computed, cfg)

            self._start_plot_job(inst_id, _compute, _done, busy_text="Building animation…")

        else:
            tab.render(m, r, cfg, raw=raw, idx_sweep=idx_sweep, idx_time=idx_time)


    def _pp_render_all(self):
        """Re-render every postproc tab (called after a new solve)."""
        for inst_id, info in self._pp_tabs.items():
            skey = info["skey"]
            if skey in self._panels:
                inner = self._panels[skey].widget()
                if hasattr(inner, "get_cfg"):
                    self._pp_render_one(inst_id, inner.get_cfg())

    def closeEvent(self, event):
        kernel.finalize()
        # Clean up temp result files
        import glob, shutil
        try: shutil.rmtree(self._result_tmpdir, ignore_errors=True)
        except Exception: pass
        super().closeEvent(event)
        # Force the Python process to exit — without this, background threads
        # (gmsh, matplotlib) keep the process alive after the Qt window closes.
        QApplication.quit()
        import os as _os; _os._exit(0)


if __name__=="__main__":
    app=QApplication(sys.argv); app.setStyle("Fusion")