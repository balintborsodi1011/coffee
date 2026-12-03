"""
commands_dialog.py — Help ▸ Command Reference.

Renders every command in the CommandRegistry as a typeset reference manual
(section per category, each entry set like a function reference: bold
signature line, hanging-indent description — the LaTeX \\begin{description}
look) inside a QTextBrowser, with a live search box. The document is
generated straight from the registry, so it can never drift out of sync
with what's actually scriptable — add a command, it appears here for free.
"""
import html
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLineEdit, QTextBrowser, QLabel,
    QPushButton,
)
from PySide6.QtCore import Qt
from .app_globals import C


class CommandReferenceDialog(QDialog):
    def __init__(self, registry, parent=None):
        super().__init__(parent)
        self._registry = registry
        self.setWindowTitle("Command Reference")
        self.resize(760, 640)
        self.setStyleSheet(f"QDialog{{background:{C['bg0']};}}")

        lay = QVBoxLayout(self); lay.setContentsMargins(14, 14, 14, 14); lay.setSpacing(8)

        hdr = QLabel("Console Command Reference")
        hdr.setStyleSheet(f"color:{C['text_hi']};font-size:16px;font-weight:bold;")
        lay.addWidget(hdr)
        sub = QLabel("Every action below is callable from the bottom Console with the same "
                      "validation and permissions as its GUI counterpart. Type help('name') "
                      "in the console for this same text.")
        sub.setWordWrap(True)
        sub.setStyleSheet(f"color:{C['text_dim']};font-size:11px;")
        lay.addWidget(sub)

        search_row = QHBoxLayout()
        self._search = QLineEdit()
        self._search.setPlaceholderText("Filter commands…  (name, category, or description)")
        self._search.textChanged.connect(self._render)
        search_row.addWidget(self._search)
        lay.addLayout(search_row)

        self._view = QTextBrowser()
        self._view.setOpenExternalLinks(False)
        self._view.setStyleSheet(
            f"QTextBrowser{{background:{C['bg1']};border:1px solid {C['border']};"
            f"border-radius:6px;padding:10px;}}"
        )
        lay.addWidget(self._view, stretch=1)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        lay.addLayout(btn_row)

        self._render()

    def _render(self):
        query = self._search.text().strip().lower()
        cats = self._registry.by_category()

        css = f"""
        <style>
          body {{ font-family: "Georgia","Cambria",serif; color:{C['text']}; font-size:13px; }}
          h2.cat {{ font-family:"Segoe UI",sans-serif; color:{C['accent']}; font-size:13px;
                     letter-spacing:2px; text-transform:uppercase; font-weight:bold;
                     border-bottom:1px solid {C['border']}; padding-bottom:3px; margin-top:22px; }}
          div.entry {{ margin:10px 0 10px 4px; }}
          div.sig {{ font-family:"Cascadia Code","Consolas",monospace; font-size:12.5px;
                      color:{C['accent3']}; font-weight:bold; }}
          span.pname {{ color:{C['text_hi']}; }}
          span.tag {{ font-family:"Segoe UI",sans-serif; font-size:9.5px; color:{C['accent2']};
                       border:1px solid {C['accent2']}; border-radius:3px; padding:0 4px; margin-left:8px; }}
          div.desc {{ margin:3px 0 0 14px; color:{C['text_dim']}; font-size:12px; }}
          p.empty {{ color:{C['text_dim']}; font-style:italic; }}
        </style>
        """
        parts = [css]
        shown = 0
        for cat, cmds in cats.items():
            cat_rows = []
            for c in cmds:
                haystack = f"{c.name} {c.category} {c.help}".lower()
                if query and query not in haystack:
                    continue
                sig = html.escape(c.signature)
                tag = "<span class='tag'>GUI-bound</span>" if c.bound else ""
                cat_rows.append(
                    f"<div class='entry'>"
                    f"<div class='sig'><span class='pname'>{html.escape(c.name)}</span>{sig}{tag}</div>"
                    f"<div class='desc'>{html.escape(c.help) or '&mdash;'}</div>"
                    f"</div>"
                )
            if cat_rows:
                shown += len(cat_rows)
                parts.append(f"<h2 class='cat'>§ {html.escape(cat)}</h2>")
                parts.extend(cat_rows)
        if shown == 0:
            parts.append("<p class='empty'>No commands match your search.</p>")
        self._view.setHtml("\n".join(parts))
