"""fea/settings.py — Application settings store and Options dialog."""
import json, os
from typing import Any, Dict
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QTabWidget, QWidget,
    QLabel, QComboBox, QSpinBox, QDoubleSpinBox, QCheckBox,
    QPushButton, QFormLayout, QGroupBox, QSlider, QColorDialog,
    QDialogButtonBox, QSizePolicy,
)
from PySide6.QtCore import Qt, Signal, QObject
from PySide6.QtGui import QFont, QFontDatabase
from .app_globals import C
from .data_model import UNIT_CATEGORIES


# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULTS: Dict[str, Any] = {
    # Appearance
    "theme":              "Dark",
    "font_size":          12,
    "font_family":        "Segoe UI",
    "canvas_bg":          "#0d0d14",
    "accent_color":       "#3d8ef0",
    # Startup
    "startup_unit":       "m",
    "startup_unit_force": "N",
    "startup_unit_pressure": "Pa",
    "default_planar_state": "Plane Stress",
    "default_gauss":      "Enhanced",
    "default_mesh_size":  0.1,
    "default_elem_order": 2,
    # Solver
    "solver_method":      "Auto (sparse LU)",
    "sparse_backend":     "scipy",
    # Display
    "show_node_ids":      False,
    "show_elem_ids":      False,
    "result_colormap":    "jet",
    "deform_scale":       1.0,
    "auto_fit_on_mesh":   True,
    "auto_fit_on_result": True,
}


class AppSettings(QObject):
    """Persistent application settings with signal on change."""
    changed = Signal()

    def __init__(self, path: str = ""):
        super().__init__()
        self._data: Dict[str, Any] = dict(DEFAULTS)
        self._path = path or os.path.join(os.path.expanduser("~"), ".fea_settings.json")
        self.load()

    def get(self, key: str, default=None):
        return self._data.get(key, default if default is not None else DEFAULTS.get(key))

    def set(self, key: str, value):
        if self._data.get(key) != value:
            self._data[key] = value
            if not self.signalsBlocked():
                self.changed.emit()

    def set_many(self, items: dict):
        """Set multiple keys and emit changed exactly once."""
        changed = False
        self.blockSignals(True)
        for k, v in items.items():
            if self._data.get(k) != v:
                self._data[k] = v; changed = True
        self.blockSignals(False)
        if changed:
            self.changed.emit()

    def load(self):
        try:
            with open(self._path, "r", encoding="utf-8") as f:
                saved = json.load(f)
                self._data.update({k: v for k, v in saved.items() if k in DEFAULTS})
        except Exception:
            pass

    def save(self):
        try:
            with open(self._path, "w", encoding="utf-8") as f:
                json.dump(self._data, f, indent=2)
        except Exception as e:
            print(f"[Settings] Could not save: {e}")


# Global singleton
app_settings = AppSettings()


def _apply_appearance_from_settings():
    """Apply font, theme and accent colour to the live QApplication.

    This is a module-level function so it can be called from both the
    OptionsDialog and MainWindow._on_settings_changed without creating
    circular imports.  The stylesheet application is intentionally kept
    lightweight: we emit a small *override* sheet appended after the base SS
    rather than re-generating or replacing the full SS string, which would
    force Qt to re-style every widget and cause a noticeable freeze.
    """
    from PySide6.QtWidgets import QApplication
    from PySide6.QtGui import QFont
    app = QApplication.instance()
    if app is None:
        return

    theme  = app_settings.get("theme", "Dark")
    size   = int(app_settings.get("font_size", 12))
    family = app_settings.get("font_family", "Segoe UI")
    accent = app_settings.get("accent_color", "#3d8ef0")

    # Apply font immediately — this is fast and doesn't trigger a full repaint.
    app.setFont(QFont(family, size))

    # Build theme palette overrides.
    if theme == "Light (beta)":
        bg0, bg1, bg2, bg3 = "#f5f5f5", "#ebebeb", "#e0e0e0", "#d5d5d5"
        border_col = "#c0c0c0"
        border_btn = "#8a8aa8"
        text_col, text_dim_col, text_hi_col = "#1a1a2e", "#3a3a56", "#000000"
        console_bg = "#ffffff"
    elif theme == "Dark Blue":
        bg0, bg1, bg2, bg3 = "#07111f", "#0d1a2e", "#132240", "#1a2e55"
        border_col = "#1e3050"
        border_btn = "#3a5a90"
        text_col, text_dim_col, text_hi_col = "#c8d8f0", "#d9e6fa", "#e8f0ff"
        console_bg = "#07111f"
    else:  # Dark (default)
        bg0, bg1, bg2, bg3 = "#0d0d14", "#13131f", "#1a1a2e", "#22223a"
        border_col = "#2a2a45"
        border_btn = "#4a4a75"
        text_col, text_dim_col, text_hi_col = "#cdd3e0", "#e6e9f6", "#eef2ff"
        console_bg = "#0d0d14"

    # Small targeted override sheet — only touches what the user can change.
    # This avoids re-parsing the entire SS and keeps Qt's repaint minimal.
    # IMPORTANT: this must stay in sync with the QPushButton rules in
    # app_globals.SS — any objectName styled there (btn_add/btn_del/btn_run/
    # btn_bool/btn_xform/mode_active_*) needs an equivalent rule here too,
    # otherwise applying an Options change silently downgrades those buttons
    # back to the bare, low-contrast generic QPushButton look.
    override_ss = f"""
* {{ font-family: "{family}"; font-size: {size}px; color: {text_col}; }}
QMainWindow, QWidget {{ background: {bg0}; }}
QTreeWidget {{ background: {bg1}; border-right: 1px solid {border_col}; }}
QTreeWidget::item:selected {{ background: {accent}; color: {text_hi_col}; }}
QTreeWidget::item:hover:!selected {{ background: {bg3}; }}
QWidget#options_panel, QWidget#inspector_panel {{ background: {bg1}; border-right: 1px solid {border_col}; }}
QGroupBox {{ background: {bg2}; border: 1px solid {border_col}; color: {text_dim_col}; font-size: {size-1}px; }}
QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox, QTextEdit {{
    background: {bg3}; border: 1px solid {border_col}; color: {text_col}; }}
QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus {{
    border: 1px solid {accent}; }}
QComboBox QAbstractItemView {{ background: {bg2}; border: 1px solid {border_col};
    selection-background-color: {accent}; }}
QPushButton {{ background: {bg3}; border: 1.5px solid {border_btn}; border-radius: 6px; padding: 8px 14px; font-weight: 600; color: {text_col}; }}
QPushButton:hover {{ background: {bg2}; border-color: {accent}; }}
QPushButton:pressed {{ background: {bg0}; }}
QPushButton#btn_add {{ background: #152a1a; border: 1.5px solid #3dbf7a; color: #3dbf7a; }}
QPushButton#btn_add:hover {{ background: #1e3a24; }}
QPushButton#btn_del {{ background: #2a1515; border: 1.5px solid #d9534f; color: #d9534f; }}
QPushButton#btn_del:hover {{ background: #3a1f1f; }}
QPushButton#btn_run {{ background: #152235; border: 1.5px solid {accent}; color: {accent}; font-weight: bold; }}
QPushButton#btn_run:hover {{ background: #1e3050; }}
QPushButton#btn_bool {{ background: #2a1535; border: 1.5px solid #8855cc; color: #cc88ff; font-weight: bold; }}
QPushButton#btn_bool:hover {{ background: #3a1f50; }}
QPushButton#btn_xform {{ background: #152a1a; border: 1.5px solid #3dbf7a; color: #3dbf7a; font-weight: bold; }}
QPushButton#btn_xform:hover {{ background: #1e3a24; }}
QPushButton#view_active {{ background: #152235; border: 1.5px solid {accent}; color: {accent}; font-weight: bold; }}
QPushButton#mode_active_node {{ background: #0e2040; border: 1.5px solid {accent}; color: #88ccff; }}
QPushButton#mode_active_elem {{ background: #2e1a08; border: 1.5px solid #e07840; color: #ffcc88; }}
QPushButton#mode_active_pt {{ background: #0e2040; border: 1.5px solid {accent}; color: #88ccff; }}
QPushButton#mode_active_ln {{ background: #152a1a; border: 1.5px solid #3dbf7a; color: #88ffaa; }}
QPushButton#mode_active_sf {{ background: #1a1a08; border: 1.5px solid #ffdd00; color: #ffeeaa; }}
QTableWidget {{ background: {bg2}; gridline-color: {border_col}; alternate-background-color: {bg3}; }}
QHeaderView::section {{ background: {bg0}; color: {text_dim_col}; border-bottom: 1px solid {border_col}; font-size: {size-1}px; }}
QWidget#console_widget {{ background: {bg0}; border-top: 1px solid {border_col}; }}
QTextEdit#console_out {{ background: {console_bg}; }}
QLineEdit#console_in {{ background: {console_bg}; border-top: 1px solid {border_col}; color: {text_hi_col}; }}
QSplitter::handle {{ background: {border_col}; }}
QStatusBar {{ background: {bg1}; border-top: 1px solid {border_col}; }}
QToolBar {{ background: {bg1}; border-bottom: 1px solid {border_col}; }}
"""
    app.setStyleSheet(override_ss)


# ── Options dialog ────────────────────────────────────────────────────────────

def _grp(title: str) -> QGroupBox:
    g = QGroupBox(title); g.setLayout(QFormLayout())
    g.layout().setSpacing(8); g.layout().setContentsMargins(10,16,10,10)
    return g

def _lbl(t: str) -> QLabel:
    l = QLabel(t); l.setStyleSheet(f"color:{C['text']};")
    return l


class OptionsDialog(QDialog):
    """Full-featured options/settings dialog."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Options")
        self.resize(520, 580)
        self.setStyleSheet(f"""
            QDialog {{ background:{C['bg1']}; }}
            QTabWidget::pane {{ border:1px solid {C['border']}; background:{C['bg1']}; }}
            QTabBar::tab {{ background:{C['bg2']}; color:{C['text_dim']}; padding:7px 18px;
                border:1px solid {C['border']}; border-bottom:none; border-radius:4px 4px 0 0; }}
            QTabBar::tab:selected {{ background:{C['bg3']}; color:{C['text_hi']}; }}
            QGroupBox {{ background:{C['bg2']}; border:1px solid {C['border']}; border-radius:6px;
                margin-top:14px; padding-top:6px; color:{C['text_dim']}; font-size:11px; font-weight:bold; }}
            QGroupBox::title {{ subcontrol-origin:margin; left:10px; padding:0 6px; }}
            QLabel {{ color:{C['text']}; }}
            QComboBox,QSpinBox,QDoubleSpinBox,QCheckBox {{
                background:{C['bg3']}; border:1px solid {C['border']}; border-radius:4px;
                padding:4px 7px; color:{C['text']}; }}
            QPushButton {{ background:{C['bg3']}; border:1px solid {C['border']}; border-radius:5px;
                padding:5px 14px; color:{C['text']}; }}
            QPushButton:hover {{ border-color:{C['accent']}; }}
        """)

        self._widgets: Dict[str, Any] = {}
        tabs = QTabWidget()

        tabs.addTab(self._tab_appearance(), "Appearance")
        tabs.addTab(self._tab_startup(),    "Startup / Units")
        tabs.addTab(self._tab_solver(),     "Solver")
        tabs.addTab(self._tab_display(),    "Display")

        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel |
                              QDialogButtonBox.RestoreDefaults)
        bb.accepted.connect(self._apply_and_accept)
        bb.rejected.connect(self.reject)
        bb.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self._restore_defaults)

        lay = QVBoxLayout(self)
        lay.addWidget(tabs)
        lay.addWidget(bb)

    # ── Tabs ──────────────────────────────────────────────────────────────────

    def _tab_appearance(self) -> QWidget:
        w = QWidget(); lay = QVBoxLayout(w); lay.setAlignment(Qt.AlignTop)

        g = _grp("THEME & FONT")
        theme_cb = QComboBox(); theme_cb.addItems(["Dark", "Dark Blue", "Light (beta)"])
        theme_cb.setCurrentText(app_settings.get("theme"))
        self._widgets["theme"] = theme_cb
        g.layout().addRow(_lbl("Theme:"), theme_cb)

        font_sp = QSpinBox(); font_sp.setRange(8, 20); font_sp.setValue(app_settings.get("font_size"))
        self._widgets["font_size"] = font_sp
        g.layout().addRow(_lbl("Font size (px):"), font_sp)

        font_cb = QComboBox()
        for fam in ["Segoe UI", "SF Pro Display", "Arial", "Roboto", "Liberation Sans"]:
            font_cb.addItem(fam)
        font_cb.setCurrentText(app_settings.get("font_family"))
        self._widgets["font_family"] = font_cb
        g.layout().addRow(_lbl("Font family:"), font_cb)

        lay.addWidget(g)

        g2 = _grp("COLOURS")
        accent_btn = QPushButton(f"  Accent colour: {app_settings.get('accent_color')}")
        accent_btn.setStyleSheet(f"background:{app_settings.get('accent_color')};color:white;")
        accent_btn.clicked.connect(lambda: self._pick_color("accent_color", accent_btn))
        self._widgets["accent_color_btn"] = accent_btn
        g2.layout().addRow(_lbl("Accent:"), accent_btn)
        lay.addWidget(g2)
        lay.addStretch()
        return w

    def _tab_startup(self) -> QWidget:
        w = QWidget(); lay = QVBoxLayout(w); lay.setAlignment(Qt.AlignTop)

        g = _grp("DEFAULT UNITS")
        length_cb = QComboBox()
        length_cb.addItems(list(UNIT_CATEGORIES["length"].keys()))
        length_cb.setCurrentText(app_settings.get("startup_unit"))
        self._widgets["startup_unit"] = length_cb
        g.layout().addRow(_lbl("Default length unit:"), length_cb)

        force_cb = QComboBox()
        force_cb.addItems(list(UNIT_CATEGORIES.get("force", {"N":1}).keys()))
        force_cb.setCurrentText(app_settings.get("startup_unit_force"))
        self._widgets["startup_unit_force"] = force_cb
        g.layout().addRow(_lbl("Default force unit:"), force_cb)

        pres_cb = QComboBox()
        pres_cb.addItems(list(UNIT_CATEGORIES["pressure"].keys()))
        pres_cb.setCurrentText(app_settings.get("startup_unit_pressure"))
        self._widgets["startup_unit_pressure"] = pres_cb
        g.layout().addRow(_lbl("Default pressure unit:"), pres_cb)
        lay.addWidget(g)

        g2 = _grp("FEM DEFAULTS")
        ps_cb = QComboBox(); ps_cb.addItems(["Plane Stress", "Plane Strain"])
        ps_cb.setCurrentText(app_settings.get("default_planar_state"))
        self._widgets["default_planar_state"] = ps_cb
        g2.layout().addRow(_lbl("Default planar state:"), ps_cb)

        gauss_cb = QComboBox(); gauss_cb.addItems(["Enhanced", "Reduced"])
        gauss_cb.setCurrentText(app_settings.get("default_gauss"))
        self._widgets["default_gauss"] = gauss_cb
        g2.layout().addRow(_lbl("Default Gauss scheme:"), gauss_cb)

        ms_sp = QDoubleSpinBox(); ms_sp.setRange(1e-6, 1e3); ms_sp.setDecimals(4)
        ms_sp.setValue(app_settings.get("default_mesh_size"))
        self._widgets["default_mesh_size"] = ms_sp
        g2.layout().addRow(_lbl("Default mesh size:"), ms_sp)

        eo_sp = QSpinBox(); eo_sp.setRange(1, 3); eo_sp.setValue(app_settings.get("default_elem_order"))
        self._widgets["default_elem_order"] = eo_sp
        g2.layout().addRow(_lbl("Default element order:"), eo_sp)
        lay.addWidget(g2)
        lay.addStretch()
        return w

    def _tab_solver(self) -> QWidget:
        w = QWidget(); lay = QVBoxLayout(w); lay.setAlignment(Qt.AlignTop)

        g = _grp("SPARSE SOLVER")
        meth_cb = QComboBox()
        meth_cb.addItems(["Auto (sparse LU)", "spsolve (direct)", "MINRES (iterative)", "LGMRES (iterative)"])
        meth_cb.setCurrentText(app_settings.get("solver_method"))
        self._widgets["solver_method"] = meth_cb
        g.layout().addRow(_lbl("Solver method:"), meth_cb)

        back_cb = QComboBox(); back_cb.addItems(["scipy", "pypardiso (if installed)"])
        back_cb.setCurrentText(app_settings.get("sparse_backend"))
        self._widgets["sparse_backend"] = back_cb
        g.layout().addRow(_lbl("Backend:"), back_cb)
        lay.addWidget(g)
        lay.addStretch()
        return w

    def _tab_display(self) -> QWidget:
        w = QWidget(); lay = QVBoxLayout(w); lay.setAlignment(Qt.AlignTop)

        g = _grp("MESH DISPLAY")
        cb_nid = QCheckBox(); cb_nid.setChecked(app_settings.get("show_node_ids"))
        self._widgets["show_node_ids"] = cb_nid
        g.layout().addRow(_lbl("Show node IDs:"), cb_nid)

        cb_eid = QCheckBox(); cb_eid.setChecked(app_settings.get("show_elem_ids"))
        self._widgets["show_elem_ids"] = cb_eid
        g.layout().addRow(_lbl("Show element IDs:"), cb_eid)
        lay.addWidget(g)

        g2 = _grp("RESULTS")
        cmap_cb = QComboBox()
        cmap_cb.addItems(["jet", "viridis", "plasma", "inferno", "RdBu_r", "coolwarm", "turbo"])
        cmap_cb.setCurrentText(app_settings.get("result_colormap"))
        self._widgets["result_colormap"] = cmap_cb
        g2.layout().addRow(_lbl("Colormap:"), cmap_cb)

        def_sp = QDoubleSpinBox(); def_sp.setRange(0.0, 1e6); def_sp.setDecimals(2)
        def_sp.setValue(app_settings.get("deform_scale")); def_sp.setSingleStep(0.5)
        self._widgets["deform_scale"] = def_sp
        g2.layout().addRow(_lbl("Deformation scale:"), def_sp)

        cb_afm = QCheckBox(); cb_afm.setChecked(app_settings.get("auto_fit_on_mesh"))
        self._widgets["auto_fit_on_mesh"] = cb_afm
        g2.layout().addRow(_lbl("Auto-fit view on mesh:"), cb_afm)

        cb_afr = QCheckBox(); cb_afr.setChecked(app_settings.get("auto_fit_on_result"))
        self._widgets["auto_fit_on_result"] = cb_afr
        g2.layout().addRow(_lbl("Auto-fit view on result:"), cb_afr)
        lay.addWidget(g2)
        lay.addStretch()
        return w

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _pick_color(self, key: str, btn: QPushButton):
        from PySide6.QtWidgets import QColorDialog
        col = QColorDialog.getColor(parent=self)
        if col.isValid():
            hex_col = col.name()
            app_settings.set(key, hex_col)
            btn.setText(f"  Accent colour: {hex_col}")
            btn.setStyleSheet(f"background:{hex_col};color:white;")

    def _apply_and_accept(self):
        mapping = {
            "theme": (QComboBox, "currentText"),
            "font_size": (QSpinBox, "value"),
            "font_family": (QComboBox, "currentText"),
            "startup_unit": (QComboBox, "currentText"),
            "startup_unit_force": (QComboBox, "currentText"),
            "startup_unit_pressure": (QComboBox, "currentText"),
            "default_planar_state": (QComboBox, "currentText"),
            "default_gauss": (QComboBox, "currentText"),
            "default_mesh_size": (QDoubleSpinBox, "value"),
            "default_elem_order": (QSpinBox, "value"),
            "solver_method": (QComboBox, "currentText"),
            "sparse_backend": (QComboBox, "currentText"),
            "show_node_ids": (QCheckBox, "isChecked"),
            "show_elem_ids": (QCheckBox, "isChecked"),
            "result_colormap": (QComboBox, "currentText"),
            "deform_scale": (QDoubleSpinBox, "value"),
            "auto_fit_on_mesh": (QCheckBox, "isChecked"),
            "auto_fit_on_result": (QCheckBox, "isChecked"),
        }
        new_vals = {}
        for key, (cls, method) in mapping.items():
            w = self._widgets.get(key)
            if w is not None:
                new_vals[key] = getattr(w, method)()

        # Block the changed signal so that set_many does NOT trigger
        # _on_settings_changed → setStyleSheet while the dialog is still open.
        # Applying a stylesheet synchronously during a button click forces Qt to
        # re-style every widget before the dialog closes, causing a visible freeze.
        app_settings.blockSignals(True)
        app_settings.set_many(new_vals)
        app_settings.blockSignals(False)
        app_settings.save()

        # Close the dialog first, then apply appearance on the next event loop tick.
        # The dialog is gone by the time setStyleSheet runs, so no freeze occurs.
        self.accept()
        from PySide6.QtCore import QTimer
        QTimer.singleShot(0, _apply_appearance_from_settings)

    def _apply_appearance(self):
        """Delegate to module-level function (also callable from MainWindow)."""
        _apply_appearance_from_settings()

    def _restore_defaults(self):
        from PySide6.QtWidgets import QMessageBox
        r = QMessageBox.question(self, "Restore Defaults",
            "Reset all settings to defaults?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if r == QMessageBox.Yes:
            app_settings.blockSignals(True)
            app_settings.set_many(dict(DEFAULTS))
            app_settings.blockSignals(False)
            app_settings.save()
            self.reject()
            from PySide6.QtCore import QTimer
            QTimer.singleShot(0, _apply_appearance_from_settings)