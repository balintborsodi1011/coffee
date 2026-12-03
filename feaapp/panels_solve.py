"""
panels_solve.py — Solve panel.

Solver method display per study type. 1D element integration is configured in
Element Settings (not here). Transient Newmark-β / Crank-Nicolson time-domain,
integration, damping, and mass-formulation parameters are configured HERE
(they used to live in a "Time Settings" tab on the Physics → Study panel;
that tab has been removed and its fields migrated to this panel).
"""
import os
from typing import Optional, List

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel, QPushButton,
    QComboBox, QGroupBox, QLineEdit, QFileDialog, QCheckBox,
    QSizePolicy, QMessageBox,
)
from PySide6.QtCore import Qt, Signal

from .app_globals import C, _section, _lbl, _scroll_wrap, ParamInput, style_btn
from .data_model import logger, study_store, param_store
from .panels_physics import _UnitEdit
from . import commands as _cmd


# ── Time settings editor (Newmark-β for Solid, Crank-Nicolson for Heat) ────

class _TimeSettingsEditor(QWidget):
    """Editable time-domain / integration settings for a single transient
    study. Writes back into study.ics as a 'time_settings' entry — the same
    storage format the old Physics-panel Time Settings tab used, so nothing
    downstream (solver, Applied summary) needs to change."""
    def __init__(self, study):
        super().__init__()
        self._study = study
        lay = QVBoxLayout(self); lay.setContentsMargins(0,4,0,0); lay.setSpacing(8)
        is_solid = (study.physics == "Solid Mechanics")

        # Time domain
        tg = _section("TIME DOMAIN")
        tf = QFormLayout(); tf.setSpacing(6)
        self._t0   = _UnitEdit("time","s","0")
        self._tend = _UnitEdit("time","s","1" if is_solid else "100")
        self._dt   = _UnitEdit("time","s","0.01" if is_solid else "1")
        self._save = _UnitEdit("time","s","0.1" if is_solid else "10")
        tf.addRow(_lbl("t_start:", True), self._t0)
        tf.addRow(_lbl("t_end:",   True), self._tend)
        tf.addRow(_lbl("Δt (time step):", True), self._dt)
        tf.addRow(_lbl("Save every:",     True), self._save)
        tg.layout().addLayout(tf); lay.addWidget(tg)

        if is_solid:
            ng = _section("NEWMARK-β PARAMETERS")
            nn = QLabel(
                "β = 0.25, γ = 0.5 → average-acceleration (unconditionally stable, 2nd order).\n"
                "β = 0.0, γ = 0.5 → central difference (conditionally stable, explicit).\n"
                "Non-default values are for advanced use; the defaults are recommended.")
            nn.setStyleSheet(f"color:{C['text_dim']};font-size:11px;"); nn.setWordWrap(True)
            ng.layout().addWidget(nn)
            nf = QFormLayout(); nf.setSpacing(6)
            self._nm_beta  = ParamInput("0.25 or param")
            self._nm_gamma = ParamInput("0.5 or param")
            nf.addRow(_lbl("β:", True), self._nm_beta)
            nf.addRow(_lbl("γ:", True), self._nm_gamma)
            ng.layout().addLayout(nf); lay.addWidget(ng)

            dg = _section("RAYLEIGH DAMPING  (optional)")
            dn = QLabel("C = α·M + β·K.  Set both to 0 for undamped analysis.\n"
                        "Accepts numbers or parameter expressions.")
            dn.setStyleSheet(f"color:{C['text_dim']};font-size:11px;"); dn.setWordWrap(True)
            dg.layout().addWidget(dn)
            df = QFormLayout(); df.setSpacing(6)
            self._ray_alpha = ParamInput("0.0 or param")
            self._ray_beta  = ParamInput("0.0 or param")
            df.addRow(_lbl("α (mass-proportional):",       True), self._ray_alpha)
            df.addRow(_lbl("β_R (stiffness-proportional):", True), self._ray_beta)
            dg.layout().addLayout(df); lay.addWidget(dg)

            mg = _section("MASS FORMULATION")
            mf = QFormLayout(); mf.setSpacing(6)
            self._mass_form = QComboBox()
            self._mass_form.addItems(["Consistent", "Lumped (HRZ)"])
            mf.addRow(_lbl("Mass matrix:", True), self._mass_form)
            mn = QLabel(
                "Consistent: higher accuracy.  Lumped (HRZ): diagonal, faster\n"
                "time integration; required for quadratic T6/Q8 elements.")
            mn.setStyleSheet(f"color:{C['text_dim']};font-size:11px;"); mn.setWordWrap(True)
            mg.layout().addWidget(mn); mg.layout().addLayout(mf); lay.addWidget(mg)
        else:
            ig = _section("TIME INTEGRATION")
            note = QLabel(
                "Crank-Nicolson (θ = 0.5): 2nd-order accurate, unconditionally stable.\n"
                "Backward Euler (θ = 1.0): 1st-order, more damping — useful for stiff systems.\n"
                "θ = 0.5 is recommended for most transient thermal analyses.")
            note.setStyleSheet(f"color:{C['text_dim']};font-size:11px;"); note.setWordWrap(True)
            ig.layout().addWidget(note)
            inf = QFormLayout(); inf.setSpacing(6)
            self._theta = ParamInput("0.5 or param")
            inf.addRow(_lbl("θ (generalised trapezoidal):", True), self._theta)
            ig.layout().addLayout(inf); lay.addWidget(ig)

        btn = QPushButton("＋  Apply Time Settings"); style_btn(btn, "btn_add")
        btn.clicked.connect(self._save_settings)
        lay.addWidget(btn)

        self._status_lbl = QLabel("")
        self._status_lbl.setWordWrap(True)
        self._status_lbl.setStyleSheet("font-size:11px;padding:2px 0;")
        lay.addWidget(self._status_lbl)

        # Wire every field's change signal to a "dirty" indicator, so it's
        # obvious that typing here does NOT take effect on its own — only
        # clicking Apply saves it to the study (and the "Applied" view in
        # Physics → Study). Wired AFTER _load_existing() so populating the
        # fields from saved data doesn't itself flag them as unsaved.
        self._load_existing()
        watch = [self._t0, self._tend, self._dt, self._save]
        if is_solid:
            watch += [self._nm_beta, self._nm_gamma, self._ray_alpha, self._ray_beta]
            self._mass_form.currentIndexChanged.connect(self._mark_dirty)
        else:
            watch += [self._theta]
        for w in watch:
            w._edit.textChanged.connect(self._mark_dirty)
            if hasattr(w, "_unit"):
                w._unit.currentIndexChanged.connect(self._mark_dirty)

    def _mark_dirty(self, *_):
        self._status_lbl.setText("●  Unsaved changes — click Apply Time Settings to save.")
        self._status_lbl.setStyleSheet(f"font-size:11px;padding:2px 0;color:{C['accent2']};")

    def _get_ts(self):
        for ic in getattr(self._study, 'ics', []):
            if ic.get('kind') == 'time_settings':
                return ic
        return None

    def _load_existing(self):
        ts = self._get_ts()
        if not ts:
            self._status_lbl.setText("⚠  Not yet applied — fill in the fields above and click Apply Time Settings.")
            self._status_lbl.setStyleSheet(f"font-size:11px;padding:2px 0;color:{C['text_dim']};")
            return
        self._t0.setText(str(ts.get('t_start','0')));     self._t0.setUnit(ts.get('t_start_unit','s'))
        self._tend.setText(str(ts.get('t_end','1')));      self._tend.setUnit(ts.get('t_end_unit','s'))
        self._dt.setText(str(ts.get('dt','0.01')));         self._dt.setUnit(ts.get('dt_unit','s'))
        self._save.setText(str(ts.get('save_every','0.1'))); self._save.setUnit(ts.get('save_unit','s'))
        if self._study.physics == "Solid Mechanics":
            self._nm_beta.setText(str(ts.get('newmark_beta','0.25')))
            self._nm_gamma.setText(str(ts.get('newmark_gamma','0.5')))
            self._ray_alpha.setText(str(ts.get('rayleigh_alpha','0')))
            self._ray_beta.setText(str(ts.get('rayleigh_beta','0')))
            idx = self._mass_form.findText(ts.get('mass_form','Consistent'))
            if idx >= 0: self._mass_form.setCurrentIndex(idx)
        else:
            self._theta.setText(str(ts.get('theta','0.5')))
        self._status_lbl.setText("✓  Applied — these are the settings currently used by the solver.")
        self._status_lbl.setStyleSheet(f"font-size:11px;padding:2px 0;color:{C['accent3']};")

    def _save_settings(self):
        is_solid = (self._study.physics == "Solid Mechanics")
        kwargs = dict(
            t_start=self._t0.text(), t_start_unit=self._t0.unit(),
            t_end=self._tend.text(), t_end_unit=self._tend.unit(),
            dt=self._dt.text(), dt_unit=self._dt.unit(),
            save_every=self._save.text(), save_unit=self._save.unit(),
        )
        if is_solid:
            kwargs.update(
                newmark_beta=self._nm_beta.text,
                newmark_gamma=self._nm_gamma.text,
                rayleigh_alpha=self._ray_alpha.text,
                rayleigh_beta=self._ray_beta.text,
                mass_form=self._mass_form.currentText(),
            )
        else:
            kwargs.update(theta=self._theta.text)
        _cmd.set_time_settings(self._study.id, **kwargs)
        self._status_lbl.setText("✓  Applied — these are the settings currently used by the solver.")
        self._status_lbl.setStyleSheet(f"font-size:11px;padding:2px 0;color:{C['accent3']};")


# ── Cross-study coupling editor (thermal_strain / thermoelastic) ───────────
# Lives here (not in the Physics panel) so both stationary and transient
# studies configure it from one place. Writes into study.loads using the
# exact same dict shape the solver already expects — nothing downstream
# (solver.py, Physics → Study → Applied summary) needs to change.

class _CouplingEditor(QWidget):
    """A single study's cross-study coupling link:
      • Solid Mechanics study → 'thermal_strain' load, source = Heat Transfer
        study above it (stationary or transient parent both work — ΔT is a
        field value, not a rate).
      • Heat Transfer study   → 'thermoelastic' load, source = Solid
        Mechanics study above it. This is a strain-RATE term, so the source
        study's time_type must match this study's: a Transient Heat study
        needs a Transient Solid parent (an actual rate); a Stationary Heat
        study only accepts a Stationary Solid parent, since a stationary
        analysis has no time axis to evaluate a rate on — that pairing is
        accepted for consistency but always contributes zero heat, which
        the solver explains in the log at solve time.
    """
    def __init__(self, study):
        super().__init__()
        self._study = study
        self._is_solid = (study.physics == "Solid Mechanics")
        self._kind = "thermal_strain" if self._is_solid else "thermoelastic"
        self._parent_physics = "Heat Transfer" if self._is_solid else "Solid Mechanics"

        lay = QVBoxLayout(self); lay.setContentsMargins(0,4,0,0); lay.setSpacing(6)

        if self._is_solid:
            note_txt = (
                "Drives thermal expansion/contraction from another study's solved "
                "temperature field: ε = α·(T − T_ref). The source study must sit "
                "ABOVE this one in the study list — stationary or transient Heat "
                "Transfer both work. Re-checked every solve, so reordering or "
                "deleting the source study safely disables this instead of using "
                "stale data.")
        elif study.time_type == "Transient":
            note_txt = (
                "Reversible heating/cooling from another study's volumetric strain "
                "RATE: Q = −T0·α·(E/(1−2ν))·d(εxx+εyy)/dt. The source study must sit "
                "ABOVE this one and must be a TRANSIENT Solid Mechanics study (a "
                "strain rate needs a time history). 2D continuum elements only.")
        else:
            note_txt = (
                "Reversible heating/cooling from another study's volumetric strain "
                "RATE: Q = −T0·α·(E/(1−2ν))·d(εxx+εyy)/dt. This is a strain-RATE term, "
                "so it is exactly zero in a stationary (steady-state) analysis — a "
                "stationary study has no time axis to measure a rate against. The "
                "source study must be a STATIONARY Solid Mechanics study above this "
                "one; the link is accepted for consistency, but never adds a heat "
                "source term. Use a Transient Heat Transfer study if you need the "
                "actual thermoelastic heat generation.")

        note = QLabel(note_txt)
        note.setStyleSheet(f"color:{C['text_dim']};font-size:11px;"); note.setWordWrap(True)
        lay.addWidget(note)

        self._status = QLabel(); self._status.setWordWrap(True)
        self._status.setStyleSheet("font-size:10px;")
        lay.addWidget(self._status)

        f = QFormLayout(); f.setSpacing(5)
        self._parent_combo = QComboBox()
        f.addRow(_lbl("Source study:", True), self._parent_combo)
        self._t0 = _UnitEdit("temperature", "K", "293.15 or param")
        self._t0.setText("293.15")
        f.addRow(_lbl("Reference temp. T_ref:" if self._is_solid else "Reference temp. T0:", True),
                 self._t0)
        lay.addLayout(f)

        row = QHBoxLayout()
        btn_set = QPushButton("＋  Set / Update Coupling"); style_btn(btn_set, "btn_add")
        btn_set.clicked.connect(self._set_coupling)
        btn_clr = QPushButton("✕  Remove Coupling"); style_btn(btn_clr, "btn_del")
        btn_clr.clicked.connect(self._clear_coupling)
        row.addWidget(btn_set); row.addWidget(btn_clr)
        lay.addLayout(row)

        self._refresh()

    def _valid_parents(self) -> List:
        parents = study_store.valid_coupling_parents(self._study, self._parent_physics)
        if not self._is_solid:
            parents = [s for s in parents if s.time_type == self._study.time_type]
        return parents

    def _refresh(self):
        self._parent_combo.blockSignals(True); self._parent_combo.clear()
        for s in self._valid_parents():
            self._parent_combo.addItem(s.label, userData=s.id)
        self._parent_combo.blockSignals(False)

        existing = next((ld for ld in self._study.loads if ld.get('kind') == self._kind), None)
        if existing is None:
            self._status.setText("No coupling active.")
            self._status.setStyleSheet(f"color:{C['text_dim']};font-size:11px;")
            return

        pid = existing.get('parent_study_id')
        parent = study_store.by_id(pid)
        valid = study_store.is_coupling_parent_valid(self._study, pid, self._parent_physics)
        if not self._is_solid:
            valid = valid and parent is not None and parent.time_type == self._study.time_type

        idx = self._parent_combo.findData(pid)
        if idx >= 0: self._parent_combo.setCurrentIndex(idx)
        t0_key = 'T_ref_expr' if self._is_solid else 'T0_expr'
        self._t0.setText(existing.get(t0_key, '293.15'))

        if valid:
            label = "temperature" if self._is_solid else "strain history"
            self._status.setText(f"✓ Active — pulling {label} from '{parent.label}'.")
            self._status.setStyleSheet(f"color:{C['accent3']};font-size:10px;")
        else:
            self._status.setText(
                "⚠ Coupling is set but the source study is no longer valid (deleted, "
                "wrong physics/time type, or no longer above this study). It will be "
                "ignored until fixed — set it again once the source study is available.")
            self._status.setStyleSheet(f"color:{C['red']};font-size:10px;")

    def _set_coupling(self):
        pid = self._parent_combo.currentData()
        if pid is None:
            QMessageBox.warning(
                self, "No Source Study",
                f"No eligible {self._parent_physics} study is above this one "
                f"in the study list" +
                ("." if self._is_solid else f" with matching time type ({self._study.time_type})."))
            return
        _cmd.set_coupling(self._study.id, pid, T0=self._t0.text(), T0_unit=self._t0.unit())
        self._refresh()

    def _clear_coupling(self):
        _cmd.clear_coupling(self._study.id)
        self._refresh()


# ── Solver methods per (physics, time_type) ────────────────────────────────
_SOLVER_OPTIONS = {
    ("Solid Mechanics", "Stationary"):      ["Sparse Direct (SuperLU)"],
    ("Solid Mechanics", "Transient"):       ["Newmark-β  (params below, in this panel)"],
    ("Solid Mechanics", "Eigenfrequency"):  ["⚠ Not yet implemented"],
    ("Solid Mechanics", "Linear Buckling"): ["⚠ Not yet implemented"],
    ("Heat Transfer",   "Stationary"):      ["Sparse Direct (SuperLU)"],
    ("Heat Transfer",   "Transient"):       ["Crank-Nicolson / generalised-θ  "
                                             "(params below, in this panel)"],
}

# Combos that are read-only info (not user-selectable solver choice)
_DISABLED_COMBOS = {
    ("Solid Mechanics", "Transient"),
    ("Solid Mechanics", "Eigenfrequency"),
    ("Solid Mechanics", "Linear Buckling"),
    ("Heat Transfer",   "Transient"),
}


def _solver_options_for(study) -> List[str]:
    key = (study.physics, study.time_type)
    return _SOLVER_OPTIONS.get(key, ["Sparse Direct (SuperLU)"])


def _is_transient(study) -> bool:
    return study.time_type == "Transient"


# ── Per-study row widget ───────────────────────────────────────────────────

class _StudySolverRow(QWidget):
    def __init__(self, study):
        super().__init__()
        self._study = study
        lay = QVBoxLayout(self); lay.setContentsMargins(8,6,8,6); lay.setSpacing(4)

        title = QLabel(study.label)
        title.setStyleSheet(f"color:{C['text_hi']};font-weight:bold;font-size:11px;")
        sub = QLabel(f"{study.physics}  ·  {study.time_type}")
        sub.setStyleSheet(f"color:{C['text_dim']};font-size:11px;")
        lay.addWidget(title); lay.addWidget(sub)

        f = QFormLayout(); f.setSpacing(4); f.setContentsMargins(0,2,0,0)
        key = (study.physics, study.time_type)

        # Solver method display
        self.solver_combo = QComboBox()
        self.solver_combo.addItems(_solver_options_for(study))
        if key in _DISABLED_COMBOS:
            self.solver_combo.setEnabled(False)
            self.solver_combo.setStyleSheet(
                f"QComboBox{{color:{C['text_dim']};background:{C['bg2']};"
                f"border:1px solid {C['border']};border-radius:4px;padding:3px 6px;}}")
        f.addRow(_lbl("Solver:", True), self.solver_combo)


        # Time settings — fully editable here (migrated from the old Physics
        # panel "Time Settings" tab).
        if _is_transient(study):
            lay.addLayout(f)
            tg = _section("TIME SETTINGS")
            self.time_editor = _TimeSettingsEditor(study)
            tg.layout().addWidget(self.time_editor)
            lay.addWidget(tg)
        else:
            self.time_editor = None
            lay.addLayout(f)

        # Cross-study coupling (thermal_strain / thermoelastic) — migrated
        # from the Physics panel so it's available for stationary AND
        # transient studies of the relevant physics, from one place.
        self.coupling_editor = None
        if study.physics in ("Solid Mechanics", "Heat Transfer"):
            cg = _section("COUPLING")
            self.coupling_editor = _CouplingEditor(study)
            cg.layout().addWidget(self.coupling_editor)
            lay.addWidget(cg)

        self.setStyleSheet(
            f"QWidget{{background:{C['bg2']};border:1px solid {C['border']};"
            f"border-radius:4px;}}")

    @staticmethod
    def _get_time_settings(study):
        for ic in getattr(study, 'ics', []):
            if ic.get('kind') == 'time_settings':
                return ic
        return None

    def get_cfg(self) -> dict:
        return dict(
            study_id    = self._study.id,
            solver_type = self.solver_combo.currentText(),
        )


# ══════════════════════════════════════════════════════════════════════════════
class SolvePanel(QWidget):
    solve_requested = Signal(dict)

    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self); lay.setContentsMargins(10,10,10,10); lay.setSpacing(10)

        hdr = QLabel("⚡  Solve")
        hdr.setStyleSheet(f"color:{C['text_hi']};font-weight:bold;font-size:13px;")
        lay.addWidget(hdr)

        # ── Per-study solver settings ──────────────────────────────────────
        sg = _section("STUDY SOLVER SETTINGS")
        self._study_rows_lay = QVBoxLayout(); self._study_rows_lay.setSpacing(6)
        self._study_row_widgets: List[_StudySolverRow] = []
        sg.layout().addLayout(self._study_rows_lay)
        self._no_studies_lbl = QLabel("No studies defined yet.\nCreate studies under Physics.")
        self._no_studies_lbl.setStyleSheet(f"color:{C['text_dim']};font-size:11px;")
        self._no_studies_lbl.setWordWrap(True)
        sg.layout().addWidget(self._no_studies_lbl)
        lay.addWidget(sg)

        # ── Parametric sweep ───────────────────────────────────────────────
        pg = _section("PARAMETRIC SWEEP")
        self._sweep_enable = QCheckBox("Enable parametric sweep")
        self._sweep_enable.setStyleSheet(f"color:{C['text']};")
        self._sweep_enable.toggled.connect(self._on_sweep_toggled)
        pg.layout().addWidget(self._sweep_enable)

        self._sweep_w = QWidget()
        sw = QFormLayout(self._sweep_w); sw.setContentsMargins(0,4,0,0); sw.setSpacing(6)
        self._sweep_param = QComboBox()
        sw.addRow(_lbl("Parameter:", True), self._sweep_param)
        self._sweep_range = QLineEdit()
        self._sweep_range.setPlaceholderText("range(start, step, stop)  e.g. range(0.1, 0.1, 1.0)")
        sw.addRow(_lbl("Range:", True), self._sweep_range)
        self._sweep_preview = QLabel("")
        self._sweep_preview.setStyleSheet(f"color:{C['text_dim']};font-size:11px;")
        self._sweep_preview.setWordWrap(True)
        sw.addRow("", self._sweep_preview)
        self._sweep_range.textChanged.connect(self._update_sweep_preview)
        pg.layout().addWidget(self._sweep_w)
        lay.addWidget(pg)
        self._sweep_w.setEnabled(False)

        # ── Output settings ────────────────────────────────────────────────
        og = _section("OUTPUT")
        of = QFormLayout(); of.setSpacing(6)
        dir_row = QHBoxLayout()
        self._out_dir = QLineEdit(); self._out_dir.setPlaceholderText("(project directory)")
        self._out_dir.setReadOnly(True)
        btn_dir = QPushButton("…"); btn_dir.setFixedWidth(28)
        btn_dir.clicked.connect(self._pick_dir)
        dir_row.addWidget(self._out_dir); dir_row.addWidget(btn_dir)
        of.addRow(_lbl("Solution dir:", True), dir_row)
        og.layout().addLayout(of)
        lay.addWidget(og)

        # ── Solve button ───────────────────────────────────────────────────
        self._btn_solve = QPushButton("⚡  Solve")
        self._btn_solve.setObjectName("btn_run")
        self._btn_solve.setStyleSheet(
            f"QPushButton#btn_run{{background:#152235;border:1.5px solid {C['accent']};"
            f"color:{C['accent']};font-weight:bold;font-size:13px;padding:8px;}}"
            f"QPushButton#btn_run:hover{{background:#1e3050;}}")
        self._btn_solve.setShortcut("F5")
        self._btn_solve.setToolTip("Run solver (F5)")
        self._btn_solve.clicked.connect(self._on_solve)
        lay.addWidget(self._btn_solve)
        lay.addStretch()
        self.refresh()

    # ── Refresh ────────────────────────────────────────────────────────────

    def refresh(self):
        for w in self._study_row_widgets:
            self._study_rows_lay.removeWidget(w); w.deleteLater()
        self._study_row_widgets.clear()

        studies = study_store.all()
        self._no_studies_lbl.setVisible(len(studies) == 0)
        for s in studies:
            row = _StudySolverRow(s)
            self._study_rows_lay.addWidget(row)
            self._study_row_widgets.append(row)

        _prev_sweep_param = self._sweep_param.currentText()
        self._sweep_param.blockSignals(True); self._sweep_param.clear()
        for p in param_store.all(): self._sweep_param.addItem(p.name)
        # Keep whatever the user had selected, if it's still a valid parameter
        # (e.g. wasn't renamed/deleted) — refresh() now runs every time the
        # Solve panel is shown, so without this the sweep selection would
        # silently reset to the first parameter each time.
        if _prev_sweep_param:
            idx = self._sweep_param.findText(_prev_sweep_param)
            if idx >= 0:
                self._sweep_param.setCurrentIndex(idx)
        self._sweep_param.blockSignals(False)

    # ── Sweep helpers ──────────────────────────────────────────────────────

    def _on_sweep_toggled(self, enabled):
        self._sweep_w.setEnabled(enabled)
        if enabled: self._update_sweep_preview(self._sweep_range.text())

    def _parse_sweep_range(self, txt: str):
        import re
        m = re.match(r'^range\s*\(\s*([^,]+),\s*([^,]+),\s*([^)]+)\)', txt.strip())
        if not m: return None
        try:
            start=float(m.group(1)); step=float(m.group(2)); stop=float(m.group(3))
            if step<=0: return None
            vals=[]; v=start
            while v<=stop+step*1e-9: vals.append(round(v,10)); v+=step
            return vals
        except: return None

    def _update_sweep_preview(self, txt):
        vals = self._parse_sweep_range(txt)
        if vals is None:
            self._sweep_preview.setText("⚠ Use: range(start, step, stop)")
        else:
            shown=vals[:6]; suffix=f" … ({len(vals)} values)" if len(vals)>6 else f" ({len(vals)} values)"
            self._sweep_preview.setText("→ "+", ".join(f"{v:.6g}" for v in shown)+suffix)

    # ── Directory picker ───────────────────────────────────────────────────

    def _pick_dir(self):
        d = QFileDialog.getExistingDirectory(
            self, "Select solution output directory",
            self._out_dir.text() or os.path.expanduser("~"))
        if d: self._out_dir.setText(d)

    def get_output_dir(self) -> str:
        return self._out_dir.text().strip()

    # ── Solve ──────────────────────────────────────────────────────────────

    def _on_solve(self):
        study_cfgs = [row.get_cfg() for row in self._study_row_widgets]

        # Check for not-implemented
        for cfg in study_cfgs:
            if "Not yet implemented" in cfg.get("solver_type",""):
                s = next((s for s in study_store.all()
                          if s.id==cfg["study_id"]), None)
                label = s.label if s else f"study {cfg['study_id']}"
                QMessageBox.warning(
                    self, "Not Implemented",
                    f"The solver for '{label}' is not yet implemented.\n"
                    f"Currently available: Stationary Solid, Stationary Heat Transfer,\n"
                    f"Transient Solid (Newmark-β), Transient Heat Transfer (Crank-Nicolson).")
                return

        # Check transient studies have time settings configured
        for cfg in study_cfgs:
            s = next((s for s in study_store.all() if s.id==cfg["study_id"]), None)
            if s and s.time_type=="Transient":
                ts = _StudySolverRow._get_time_settings(s)
                if ts is None:
                    QMessageBox.warning(
                        self, "Missing Time Settings",
                        f"Study '{s.label}' is transient but has no time settings.\n"
                        f"Scroll down to '{s.label}' → Time Settings in this panel and click Apply.")
                    return

        sweep_cfg = None
        if self._sweep_enable.isChecked():
            param = self._sweep_param.currentText()
            vals  = self._parse_sweep_range(self._sweep_range.text())
            if not param:
                QMessageBox.warning(self,"Sweep Error","Select a parameter for the sweep."); return
            if vals is None:
                QMessageBox.warning(self,"Sweep Error",
                    "Invalid range syntax. Use: range(start, step, stop)"); return
            sweep_cfg = dict(param=param, values=vals)

        # Delegate to MainWindow's _cmd_solve — the same function the
        # console's solve() calls — so the button and a script can never
        # diverge in validation. (The QMessageBox checks above stay here so
        # GUI users still get a blocking dialog rather than a console-only
        # warning; _cmd_solve repeats the same checks for console callers.)
        self.window()._cmd_solve(
            sweep_param=sweep_cfg["param"] if sweep_cfg else None,
            sweep_values=sweep_cfg["values"] if sweep_cfg else None,
            output_dir=self.get_output_dir())