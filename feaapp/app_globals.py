"""
app_globals.py — Colour palette, stylesheet, unit registry, shared UI helpers.
"""



import math, re
from typing import Optional, List, Dict, Tuple

# PySide6 imports needed by UI helpers
from PySide6.QtWidgets import (
    QWidget, QLabel, QGroupBox, QVBoxLayout, QHBoxLayout,
    QLineEdit, QDoubleSpinBox, QSpinBox, QScrollArea,
)
from PySide6.QtCore import Qt

#  COLOUR PALETTE
# ──────────────────────────────────────────────────────────────────────────────
C = dict(
    bg0="#0d0d14", bg1="#13131f", bg2="#1a1a2e", bg3="#22223a",
    border="#2a2a45", accent="#3d8ef0", accent2="#e07840", accent3="#3dbf7a",
    text="#cdd3e0", text_dim="#e6e9f6", text_hi="#eef2ff", red="#d9534f",
    border_btn="#4a4a75",
    node_c="#5eaeff", elem_c="#2a4a7f", elem_e="#4477bb", hi_c="#ff8822",
    sel_c="#ffdd00", geo_surf="#6ab0d4", geo_line="#3d8ef0", geo_pt="#5eaeff",
)

SS = f"""
* {{ font-family:"Segoe UI","SF Pro Display",sans-serif; font-size:12px; color:{C['text']}; }}
QMainWindow,QWidget {{ background:{C['bg0']}; }}
QTreeWidget {{ background:{C['bg1']}; border:none; border-right:1px solid {C['border']}; outline:none; }}
QTreeWidget::item {{ padding:5px 6px; border-radius:4px; }}
QTreeWidget::item:selected {{ background:{C['accent']}; color:{C['text_hi']}; }}
QTreeWidget::item:hover:!selected {{ background:{C['bg3']}; }}
QWidget#options_panel,QWidget#inspector_panel {{ background:{C['bg1']}; border-right:1px solid {C['border']}; }}
QGroupBox {{ background:{C['bg2']}; border:1px solid {C['border']}; border-radius:6px;
    margin-top:14px; padding-top:6px; font-size:11px; font-weight:bold;
    letter-spacing:1.5px; color:{C['text_dim']}; }}
QGroupBox::title {{ subcontrol-origin:margin; left:10px; padding:0 6px; top:1px; }}
QLineEdit,QComboBox,QDoubleSpinBox,QSpinBox,QTextEdit {{
    background:{C['bg3']}; border:1px solid {C['border']}; border-radius:4px; padding:4px 7px; color:{C['text']}; }}
QLineEdit:focus,QComboBox:focus,QDoubleSpinBox:focus,QSpinBox:focus {{ border:1px solid {C['accent']}; }}
QComboBox::drop-down {{ border:none; width:18px; }}
QComboBox QAbstractItemView {{ background:{C['bg2']}; border:1px solid {C['border']}; selection-background-color:{C['accent']}; }}
QPushButton {{ background:{C['bg3']}; border:1.5px solid {C['border_btn']}; border-radius:6px; padding:8px 14px; font-weight:600; color:{C['text']}; }}
QPushButton:hover {{ background:{C['bg2']}; border-color:{C['accent']}; }}
QPushButton:pressed {{ background:{C['bg0']}; }}
QPushButton#btn_add {{ background:#152a1a; border:1.5px solid {C['accent3']}; color:{C['accent3']}; }}
QPushButton#btn_add:hover {{ background:#1e3a24; }}
QPushButton#btn_del {{ background:#2a1515; border:1.5px solid {C['red']}; color:{C['red']}; }}
QPushButton#btn_del:hover {{ background:#3a1f1f; }}
QPushButton#btn_run {{ background:#152235; border:1.5px solid {C['accent']}; color:{C['accent']}; font-weight:bold; }}
QPushButton#btn_run:hover {{ background:#1e3050; }}
QPushButton#btn_bool {{ background:#2a1535; border:1.5px solid #8855cc; color:#cc88ff; font-weight:bold; }}
QPushButton#btn_bool:hover {{ background:#3a1f50; }}
QPushButton#btn_xform {{ background:#152a1a; border:1.5px solid {C['accent3']}; color:{C['accent3']}; font-weight:bold; }}
QPushButton#btn_xform:hover {{ background:#1e3a24; }}
QPushButton#mode_active_node {{ background:#0e2040; border:1.5px solid {C['accent']};  color:#88ccff; }}
QPushButton#mode_active_elem {{ background:#2e1a08; border:1.5px solid {C['accent2']}; color:#ffcc88; }}
QPushButton#mode_active_pt   {{ background:#0e2040; border:1.5px solid {C['accent']};  color:#88ccff; }}
QPushButton#mode_active_ln   {{ background:#152a1a; border:1.5px solid {C['accent3']}; color:#88ffaa; }}
QPushButton#mode_active_sf   {{ background:#1a1a08; border:1.5px solid {C['sel_c']};   color:#ffeeaa; }}
QPushButton#view_active      {{ background:#152235; border:1.5px solid {C['accent']};  color:{C['accent']}; font-weight:bold; }}
QTableWidget {{ background:{C['bg2']}; gridline-color:{C['border']}; border:none; alternate-background-color:{C['bg3']}; }}
QTableWidget::item {{ padding:3px 6px; }}
QTableWidget::item:selected {{ background:{C['accent']}44; color:{C['text_hi']}; }}
QHeaderView::section {{ background:{C['bg0']}; color:{C['text_dim']}; border:none;
    border-bottom:1px solid {C['border']}; padding:4px 8px; font-size:11px; letter-spacing:1px; }}
QWidget#console_widget {{ background:{C['bg0']}; border-top:1px solid {C['border']}; }}
QTextEdit#console_out {{ background:{C['bg0']}; border:none;
    font-family:"Cascadia Code","Consolas",monospace; font-size:11px; color:#9acd9a; }}
QLineEdit#console_in {{ background:{C['bg0']}; border:none; border-top:1px solid {C['border']};
    font-family:"Cascadia Code","Consolas",monospace; font-size:11px; color:{C['text_hi']}; padding:5px 10px; }}
QSplitter::handle {{ background:{C['border']}; }}
QSplitter::handle:horizontal {{ width:1px; }}
QSplitter::handle:vertical   {{ height:1px; }}
QStatusBar {{ background:{C['bg1']}; border-top:1px solid {C['border']}; font-size:10px; }}
QStatusBar::item {{ border:none; }}
QToolBar {{ background:{C['bg1']}; border-bottom:1px solid {C['border']}; spacing:4px; padding:2px 4px; }}
"""

# ──────────────────────────────────────────────────────────────────────────────
#  UI HELPERS
# ──────────────────────────────────────────────────────────────────────────────
def _section(title):
    gb=QGroupBox(title); gb.setLayout(QVBoxLayout())
    gb.layout().setSpacing(6); gb.layout().setContentsMargins(8,14,8,8); return gb

def _lbl(text,dim=False):
    l=QLabel(text); l.setWordWrap(True)
    l.setStyleSheet(f"color:{C['text_dim'] if dim else C['text']};font-size:{'11' if dim else '12'}px;")
    return l

def _scroll_wrap(w):
    sa=QScrollArea(); sa.setWidgetResizable(True); sa.setWidget(w)
    # NOTE: this selector is deliberately scoped to "QScrollArea" itself, not
    # left unqualified. An earlier version used a bare "background:transparent;
    # border:none;" string, which — because Qt Style Sheets cascade unqualified
    # declarations down through the whole subtree — was silently resetting the
    # background/border of every descendant widget placed inside a wrapped
    # panel (including plain QPushButtons), unless that widget re-asserted its
    # own style locally. That's what was making treeview-panel buttons look
    # like flat text with no visible outline.
    sa.setStyleSheet("QScrollArea{background:transparent;border:none;}")
    return sa

def _dspin(lo=-1e9,hi=1e9,val=0.0,step=0.1,dec=4):
    s=QDoubleSpinBox(); s.setRange(lo,hi); s.setValue(val); s.setSingleStep(step); s.setDecimals(dec); return s

def _ispin(lo=0,hi=9999,val=1):
    s=QSpinBox(); s.setRange(lo,hi); s.setValue(val); return s

def _eval_param_silent(expr: str) -> Optional[float]:
    """Evaluate expr WITHOUT emitting any warning — for live keystroke validation only.
    Warnings are suppressed because this fires on every character typed."""
    from .data_model import param_store
    expr = expr.strip()
    if not expr: return None
    try: return float(expr)
    except ValueError: pass
    return param_store.eval_expr(expr)  # None on failure, silent


def _eval_param(expr: str, unit_cat: Optional[str]=None) -> Optional[float]:
    """Evaluate `expr` which can be a float literal or a parameter name/expression.
    All parameters are already stored in SI — unit_cat is accepted for compatibility
    but no longer used for validation (avoids spurious category-mismatch errors).
    Returns SI value on success, None on failure (logs a warning).
    Call only on deliberate user actions (e.g. Apply button), NOT during typing."""
    from .data_model import logger, param_store  # lazy import avoids circular dep
    expr=expr.strip()
    if not expr: return None
    try:
        return float(expr)
    except ValueError:
        pass
    val=param_store.eval_expr(expr)
    if val is None:
        logger.warn(f"Cannot evaluate '{expr}' — check parameter names.")
        return None
    return val

def eval_param_checked(text: str, unit_cat: Optional[str]) -> Optional[float]:
    """Evaluate a coordinate/parameter expression exactly the way the GUI's
    ParamInput fields do: accepts a float literal or a parameter name/
    expression, and — when unit_cat is given — rejects (returns None, and
    logs a warning) any expression that references a parameter of the wrong
    unit category.

    This is the SINGLE implementation used by both ParamInput widgets
    (ParamInput.value_checked) and by console/scripted commands
    (commands.py). Keeping it in one place guarantees a value typed into a
    GUI field and the same value passed to a console command are validated
    identically — same acceptances, same rejections, same warning text."""
    txt = text.strip()
    if not txt:
        return None
    if unit_cat is not None:
        from .data_model import param_store as _ps, UNIT_LOOKUP as _UL, logger as _lg
        for pname in _ps.names():
            if re.search(r'\b' + re.escape(pname) + r'\b', txt):
                p = _ps.by_name(pname)
                if p:
                    pcat = _UL.get(p.unit, ('dimensionless', 1.0))[0]
                    if pcat not in ('dimensionless', unit_cat):
                        _lg.warn(
                            f"Parameter '{pname}' has unit category [{pcat}], "
                            f"but this field only accepts [{unit_cat}]."
                        )
                        return None
    return _eval_param(txt, unit_cat)


class ParamInput(QWidget):
    """A QLineEdit that accepts raw floats or parameter names/expressions.
    Shows green border when a known parameter is entered, red on error.
    When unit_cat is set, only parameters of that category are accepted (border turns red otherwise).
    Live border-colour feedback is SILENT — warnings only fire on Apply."""
    def __init__(self, placeholder="0.0 or param", unit_cat=None,
                 lo=None, hi=None):
        super().__init__()
        self._unit_cat=unit_cat; self._lo=lo; self._hi=hi
        lay=QHBoxLayout(self); lay.setContentsMargins(0,0,0,0); lay.setSpacing(2)
        self._edit=QLineEdit(); self._edit.setPlaceholderText(placeholder)
        self._edit.textChanged.connect(self._validate)
        lay.addWidget(self._edit)
    @property
    def text(self): return self._edit.text()
    def setText(self,t): self._edit.setText(t)
    def value(self):
        return _eval_param(self._edit.text(), self._unit_cat)
    def value_checked(self):
        """Like value() but also enforces unit_cat: warns and returns None if
        the expression references a param of the wrong category.
        Delegates to eval_param_checked() — the same function console/scripted
        commands use — so GUI and console validation can never drift apart."""
        return eval_param_checked(self._edit.text(), self._unit_cat)
    def _validate(self):
        from .data_model import param_store, UNIT_LOOKUP  # lazy import
        import re as _re
        txt=self._edit.text().strip()
        if not txt: self._edit.setStyleSheet(""); return
        v=_eval_param_silent(txt)
        if v is None:
            self._edit.setStyleSheet(f"border:1px solid {C['red']};")
            return
        # Category mismatch check for known param names
        if self._unit_cat is not None:
            for pname in param_store.names():
                if _re.search(r'\b' + _re.escape(pname) + r'\b', txt):
                    p = param_store.by_name(pname)
                    if p:
                        pcat = UNIT_LOOKUP.get(p.unit, ('dimensionless', 1.0))[0]
                        if pcat not in ('dimensionless', self._unit_cat):
                            self._edit.setStyleSheet(f"border:1px solid {C['red']};")
                            return
        if txt in param_store.names():
            self._edit.setStyleSheet(f"border:1px solid {C['accent3']};")
        else:
            self._edit.setStyleSheet("")


# ──────────────────────────────────────────────────────────────────────────────
#  LOGGER
# ──────────────────────────────────────────────────────────────────────────────
def style_btn(btn, kind: str, compact: bool = False):
    """Style an action button by role ('btn_add'/'btn_del'/'btn_run'/'btn_bool'/
    'btn_xform', or None/'' for the plain default look).

    This sets BOTH the objectName (kept for compatibility/theming) AND an
    explicit LOCAL stylesheet on the button itself. Relying on objectName
    selectors in the shared app-level stylesheet alone was found to be
    unreliable for buttons deep inside the tree-view content panels — they'd
    silently render with no visible border/background. Setting the style
    directly on the widget, the same way the Solve button already did,
    sidesteps that entirely and is now the standard way to style a button
    anywhere in the app.

    Pass compact=True for small, fixed-width icon-only buttons (e.g. a "✕"
    remove button placed in a table cell via setFixedWidth(28)). The regular
    8px/14px padding used for full-size action buttons inflates such a
    button's size hint well past its fixed width, which — when it sits in a
    table cell whose column auto-sizes to fit its contents — was blowing out
    the whole table (and therefore the panel) far wider than intended."""
    specs = {
        "btn_add":   ("#152a1a", C['accent3'], C['accent3'], "#1e3a24", "600"),
        "btn_del":   ("#2a1515", C['red'],     C['red'],     "#3a1f1f", "600"),
        "btn_run":   ("#152235", C['accent'],  C['accent'],  "#1e3050", "bold"),
        "btn_bool":  ("#2a1535", "#8855cc",    "#cc88ff",    "#3a1f50", "bold"),
        "btn_xform": ("#152a1a", C['accent3'], C['accent3'], "#1e3a24", "bold"),
    }
    if kind:
        btn.setObjectName(kind)
    bg, border_c, text_c, hover_bg, weight = specs.get(
        kind, (C['bg3'], C['border_btn'], C['text'], C['bg2'], "600"))
    padding = "2px" if compact else "8px 14px"
    radius = "4px" if compact else "6px"
    btn.setStyleSheet(
        f"QPushButton{{background:{bg};border:1.5px solid {border_c};"
        f"border-radius:{radius};padding:{padding};font-weight:{weight};color:{text_c};}}"
        f"QPushButton:hover{{background:{hover_bg};}}"
        f"QPushButton:pressed{{background:{C['bg0']};}}"
    )
    return btn


DEBUG = False