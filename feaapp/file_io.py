"""
file_io.py — Model serialisation/deserialisation (.fea.zip archive format).

Format v2.0:
  manifest.json     – version, created
  params.json       – parameter store
  ledger.json       – geometry history (used to rebuild geometry + mesh)
  named_sel.json    – named selections
  materials.json    – material models + assignments
  studies.json      – study definitions (BCs, loads, ICs)
  elem_settings.json– element settings per named selection
  mesh_cfg.json     – mesh generation config (etype, eorder, msize, etc.)
  mesh_state.npz    – the EXACT mesh the results were computed on (gmsh nodes/
                      elements per entity + the app's node numbering). Restored
                      verbatim on open; mesh_cfg is only a fallback because
                      regenerating a mesh does not reproduce its numbering.
  results/          – per-study result arrays (study_{id}.npz)
  postproc.json     – postprocessing instances (kind, name, cfg)
"""
import os, io, json, zipfile, tempfile, datetime
import numpy as np
from typing import Optional, List
import gmsh
from .data_model import (logger, param_store, ledger, named_sel_store,
    mat_store, mat_assign_store, study_store, elem_settings_store,
    Parameter, HistoryEntry, NamedSelection, MaterialModel,
    MaterialAssignment, Study, ElemSettingsEntry)
from .kernel import (kernel, _import_mesh, Mesh,
                     snapshot_mesh_state, restore_mesh_state)

MODEL_FILE_EXT = ".fea.zip"
MODEL_FORMAT_VERSION = "2.0"


def _jsonify_params(p: dict) -> dict:
    out = {}
    for k, v in p.items():
        if k == "_exprs":
            out["_exprs"] = dict(v)
        elif isinstance(v, (int, float, str, bool, type(None))):
            out[k] = v
        elif isinstance(v, list):
            out[k] = v
        else:
            out[k] = str(v)
    return out


def _serialize_model(mesh=None, result_tmpdir: str = "",
                     pp_instances=None, pp_cfgs=None,
                     mesh_cfg=None) -> dict:
    files = {}

    manifest = {
        "version": MODEL_FORMAT_VERSION,
        "created": datetime.datetime.now().isoformat(),
        "app": "COFFEE - Computational Framework for Finite Element Engineers",
    }
    files["manifest.json"] = json.dumps(manifest, indent=2).encode()

    params_data = [{"name": p.name, "expr": p.expr, "unit": p.unit}
                   for p in param_store.all()]
    files["params.json"] = json.dumps(params_data, indent=2).encode()

    ledger_data = []
    for e in sorted(ledger.all(), key=lambda x: x.uid):
        ledger_data.append({
            "uid": e.uid, "kind": e.kind, "label": e.label,
            "input_uids": list(e.input_uids),
            "outputs": [[d, t] for d, t in e.outputs],
            "params": _jsonify_params(e.params),
        })
    files["ledger.json"] = json.dumps(ledger_data, indent=2).encode()

    ns_data = [{"id": ns.id, "name": ns.name, "dim": ns.dim, "tags": ns.tags,
                "entity_uids": ns.entity_uids}
               for ns in named_sel_store.all()]
    files["named_sel.json"] = json.dumps(ns_data, indent=2).encode()

    mat_models = [{"id": m.id, "name": m.name,
                   "props": {k: list(v) for k, v in m.props.items()}}
                  for m in mat_store.all()]
    mat_assigns = [{"ns_id": a.ns_id, "mat_id": a.mat_id}
                   for a in mat_assign_store.all()]
    files["materials.json"] = json.dumps(
        {"models": mat_models, "assignments": mat_assigns}, indent=2).encode()

    studies_data = [{"id": s.id, "order": s.order, "physics": s.physics,
                     "time_type": s.time_type, "bcs": s.bcs,
                     "ics": s.ics, "loads": s.loads}
                    for s in study_store.all()]
    files["studies.json"] = json.dumps(studies_data, indent=2).encode()

    es_data = []
    for entry in elem_settings_store.all():
        es_data.append({"id": entry.id, "ns_id": entry.ns_id,
                        "dim": entry.dim, "fields": entry.fields})
    files["elem_settings.json"] = json.dumps(es_data, indent=2).encode()

    if mesh_cfg:
        files["mesh_cfg.json"] = json.dumps(mesh_cfg, indent=2).encode()

    # Persist the actual mesh. Result arrays are indexed by this mesh's node
    # numbering / element order; re-meshing from mesh_cfg on open cannot
    # guarantee the same numbering (BAMG is even non-deterministic run to run),
    # which scrambles every saved deformed shape and contour.
    if mesh is not None:
        state = snapshot_mesh_state(mesh)
        if state is not None:
            buf = io.BytesIO()
            np.savez_compressed(buf, **state)
            files["mesh_state.npz"] = buf.getvalue()

    if result_tmpdir and os.path.isdir(result_tmpdir):
        for fname in os.listdir(result_tmpdir):
            if fname.endswith(".npz"):
                fpath = os.path.join(result_tmpdir, fname)
                try:
                    with open(fpath, "rb") as f:
                        files[f"results/{fname}"] = f.read()
                except Exception as e:
                    logger.warn(f"Could not include result {fname}: {e}")

    if pp_instances:
        pp_data = []
        for inst in pp_instances:
            iid = inst["id"]
            pp_data.append({"id": iid, "kind": inst["kind"],
                            "name": inst["name"],
                            "cfg": (pp_cfgs or {}).get(iid, {})})
        files["postproc.json"] = json.dumps(pp_data, indent=2).encode()

    return files


def _save_model_zip(path: str, mesh=None, result_tmpdir: str = "",
                    pp_instances=None, pp_cfgs=None, mesh_cfg=None):
    files = _serialize_model(mesh=mesh, result_tmpdir=result_tmpdir,
                              pp_instances=pp_instances, pp_cfgs=pp_cfgs,
                              mesh_cfg=mesh_cfg)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    logger.info(f"Model saved \u2192 {path}")


class LoadedModel:
    def __init__(self):
        self.mesh = None
        self.mesh_restored = False   # True if self.mesh came from mesh_state.npz
        self.mesh_cfg = None
        self.result_files: dict = {}
        self.pp_instances: list = []


def _load_model_zip(path: str, skip_tess: bool = False,
                    result_tmpdir: str = "") -> LoadedModel:
    result = LoadedModel()

    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()

        if "manifest.json" in names:
            mf = json.loads(zf.read("manifest.json"))
            ver = mf.get("version", "?")
            if ver not in (MODEL_FORMAT_VERSION, "1.0"):
                logger.warn(f"Model file version {ver} — loading anyway")

        ledger._entries.clear(); HistoryEntry._counter = 0
        named_sel_store._items.clear(); NamedSelection._counter = 0
        mat_store._models.clear(); MaterialModel._counter = 0
        mat_assign_store._assigns.clear(); MaterialAssignment._counter = 0
        study_store._studies.clear(); Study._counter = 0
        elem_settings_store._entries.clear(); ElemSettingsEntry._counter = 0

        if "params.json" in names:
            params_data = json.loads(zf.read("params.json"))
            param_store._params.clear()
            for pd in params_data:
                param_store._params.append(
                    Parameter(pd["name"], pd["expr"], pd.get("unit", "")))

        if "ledger.json" in names:
            ledger_data = json.loads(zf.read("ledger.json"))
            HistoryEntry._counter = 0
            for ed in ledger_data:
                e = HistoryEntry(
                    ed["kind"], ed["label"],
                    [], [(d, t) for d, t in ed.get("outputs", [])],
                    ed.get("params", {}),
                    input_uids=ed.get("input_uids", []),
                )
                e.uid = ed["uid"]
                HistoryEntry._counter = max(HistoryEntry._counter, e.uid)
                ledger._entries.append(e)

        # Rebuild geometry from ledger
        try:
            kernel.rebuild_from_ledger(ledger.all())
        except Exception as e:
            logger.warn(f"Geometry rebuild from ledger failed: {e}")
            if "geometry.brep" in names:
                try:
                    brep_data = zf.read("geometry.brep")
                    with tempfile.NamedTemporaryFile(suffix=".brep", delete=False) as tf:
                        tf.write(brep_data); brep_path = tf.name
                    gmsh.model.remove()
                    gmsh.model.add("cad")
                    gmsh.model.occ.importShapes(brep_path)
                    gmsh.model.occ.synchronize()
                    os.unlink(brep_path)
                except Exception as e2:
                    logger.warn(f"BREP fallback also failed: {e2}")

        if not skip_tess:
            try:
                kernel._rebuild_tess()
            except Exception:
                pass

        if "named_sel.json" in names:
            ns_data = json.loads(zf.read("named_sel.json"))
            for nd in ns_data:
                # entity_uids may be absent in files saved before UID-based
                # named-selection references existed; NamedSelection() falls
                # back to the legacy raw-tag behaviour in that case.
                ns = NamedSelection(nd["name"], nd["dim"], nd["tags"],
                                     entity_uids=nd.get("entity_uids"))
                ns.id = nd["id"]
                NamedSelection._counter = max(NamedSelection._counter, ns.id)
                named_sel_store._items.append(ns)
            named_sel_store.apply_to_gmsh()

        # Put the saved mesh back exactly as it was (needs the geometry rebuilt
        # above, so entities can be matched by UID). If this succeeds the caller
        # must NOT re-mesh: result.mesh is already the mesh the saved results
        # belong to. On failure result.mesh stays None → caller regenerates.
        if "mesh_state.npz" in names:
            try:
                with np.load(io.BytesIO(zf.read("mesh_state.npz"))) as _S:
                    restored = restore_mesh_state(_S)
                if restored is not None:
                    result.mesh = restored
                    result.mesh_restored = True
            except Exception as e:
                logger.warn(f"Saved mesh could not be read ({e}) — will regenerate.")

        if "materials.json" in names:
            mat_data = json.loads(zf.read("materials.json"))
            for md in mat_data.get("models", []):
                m = MaterialModel(md["name"])
                m.id = md["id"]
                MaterialModel._counter = max(MaterialModel._counter, m.id)
                for k, v in md.get("props", {}).items():
                    m.props[k] = tuple(v)
                mat_store._models.append(m)
            for ad in mat_data.get("assignments", []):
                mat_assign_store._assigns.append(
                    MaterialAssignment(ad["ns_id"], ad["mat_id"]))

        if "studies.json" in names:
            stud_data = json.loads(zf.read("studies.json"))
            for sd in stud_data:
                s = Study(sd["order"], sd["physics"], sd["time_type"])
                s.id = sd["id"]
                Study._counter = max(Study._counter, s.id)
                s.bcs = sd.get("bcs", [])
                s.ics = sd.get("ics", [])
                s.loads = sd.get("loads", [])
                study_store._studies.append(s)
            study_store._studies.sort(key=lambda x: x.order)

        if "elem_settings.json" in names:
            es_data = json.loads(zf.read("elem_settings.json"))
            for ed in es_data:
                entry = ElemSettingsEntry(ed["ns_id"], ed["dim"],
                                          ed.get("fields", {}))
                entry.id = ed["id"]
                ElemSettingsEntry._counter = max(ElemSettingsEntry._counter,
                                                 entry.id)
                elem_settings_store._entries.append(entry)

        if "mesh_cfg.json" in names:
            result.mesh_cfg = json.loads(zf.read("mesh_cfg.json"))

        # Legacy v1.0: direct .msh blob (no mesh_cfg)
        if not result.mesh_cfg and "mesh.msh" in names:
            try:
                msh_data = zf.read("mesh.msh")
                with tempfile.NamedTemporaryFile(suffix=".msh", delete=False) as tf:
                    tf.write(msh_data); msh_path = tf.name
                gmsh.merge(msh_path)
                result.mesh = _import_mesh(2)
                os.unlink(msh_path)
            except Exception as e:
                logger.warn(f"Mesh import failed: {e}")

        for name in names:
            if name.startswith("results/") and name.endswith(".npz"):
                fname = os.path.basename(name)
                try:
                    sid = int(fname.replace("study_", "").replace(".npz", ""))
                except ValueError:
                    continue
                npz_bytes = zf.read(name)
                result.result_files[sid] = npz_bytes
                if result_tmpdir:
                    out_path = os.path.join(result_tmpdir, fname)
                    try:
                        with open(out_path, "wb") as f:
                            f.write(npz_bytes)
                    except Exception as e:
                        logger.warn(f"Could not write result {fname}: {e}")

        if "postproc.json" in names:
            result.pp_instances = json.loads(zf.read("postproc.json"))

    logger.info(f"Model loaded \u2190 {path}")
    return result