"""
viewer.py — the Documentation window (Help ▸ Documentation, F2).

Left: search box + contents tree (the current page expands into its own
headings). Right: page view with find-in-page. Non-modal, so the manual can
stay open next to the model. Search results replace the tree while a query is
typed; Enter opens the best hit; the matched words are highlighted in the page.
"""
from __future__ import annotations
import re
from typing import List, Optional

from PySide6.QtCore import Qt, QUrl, QSize, QTimer
from PySide6.QtGui import QImage, QKeySequence, QShortcut, QTextCursor, QTextCharFormat, QColor, QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLineEdit, QTextBrowser, QTreeWidget,
                               QTreeWidgetItem, QPushButton, QLabel, QStackedWidget, QListWidget,
                               QListWidgetItem, QSplitter, QTextEdit)

from ..app_globals import C
from . import markup, figures
from .model import PAGES, SearchIndex, variants, norm

DIM = "#8f98b0"


class _Browser(QTextBrowser):
    """QTextBrowser that serves the equation / figure images.

    The images are rendered at markup.mathrender.RENDER_SCALE x the logical
    resolution. They are resampled HERE, once, with a smooth filter to exactly
    (logical size x device-pixel ratio) and tagged with that ratio, so Qt draws
    them 1:1 on the screen. (Letting QTextDocument shrink the image itself uses
    nearest-neighbour sampling, which erased thin strokes such as "=".)
    """
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._img_cache = {}

    def loadResource(self, rtype, url):
        if url.scheme() == "img":
            key = url.path() or url.toString()[4:]
            data = markup.IMAGES.get(key)
            if data:
                dpr = max(1.0, float(self.devicePixelRatioF()))
                ck = (key, dpr)
                img = self._img_cache.get(ck)
                if img is None:
                    img = QImage.fromData(data)
                    lw, lh = markup.logical_size(data)
                    img = img.scaled(round(lw * dpr), round(lh * dpr),
                                     Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
                    img.setDevicePixelRatio(dpr)
                    self._img_cache[ck] = img
                return img
        return super().loadResource(rtype, url)


class DocumentationWindow(QWidget):
    def __init__(self, cmd_registry=None, parent=None, open_cmd_ref=None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("COFFEE Documentation")
        self.resize(1180, 780)
        self._registry = cmd_registry
        self._open_cmd_ref = open_cmd_ref
        self._index = SearchIndex(PAGES)
        self._hist: List[tuple] = []
        self._pos = -1
        self._cur: Optional[str] = None
        self._comp = None
        self._terms: List[str] = []
        self._tree_items = {}
        self._head_items: List[QTreeWidgetItem] = []
        self.setStyleSheet(
            f"QWidget{{background:{C['bg0']};}}"
            f"QTreeWidget,QListWidget{{background:{C['bg1']};border:none;border-right:1px solid {C['border']};outline:none;}}"
            f"QTreeWidget::item{{padding:3px 4px;}}"
            f"QTreeWidget::item:selected,QListWidget::item:selected{{background:{C['accent']};color:{C['text_hi']};}}"
            f"QListWidget::item{{padding:5px 6px;border-bottom:1px solid {C['border']};}}")

        root = QVBoxLayout(self); root.setContentsMargins(0, 0, 0, 0); root.setSpacing(0)
        bar = QHBoxLayout(); bar.setContentsMargins(8, 6, 8, 6); bar.setSpacing(6)
        self._b_back = self._btn("◀", "Back (Alt+←)", self.back)
        self._b_fwd = self._btn("▶", "Forward (Alt+→)", self.forward)
        self._btn("⌂", "Home", lambda: self.show_page("home"))
        self._crumb = QLabel(""); self._crumb.setStyleSheet(f"color:{DIM};font-size:11px;")
        bar.addWidget(self._b_back); bar.addWidget(self._b_fwd); bar.addWidget(self._tb_home())
        bar.addSpacing(8); bar.addWidget(self._crumb, 1)
        self._find = QLineEdit(); self._find.setPlaceholderText("Find in page (Ctrl+F)"); self._find.setFixedWidth(190)
        self._find.returnPressed.connect(lambda: self._find_next(False))
        self._find.textChanged.connect(lambda _: self._find_next(True))
        bar.addWidget(self._find)
        if cmd_registry is not None:
            b = QPushButton("Command Reference (F1)"); b.clicked.connect(self._cmd_ref); bar.addWidget(b)
        root.addLayout(bar)

        split = QSplitter(); split.setHandleWidth(1)
        left = QWidget(); ll = QVBoxLayout(left); ll.setContentsMargins(8, 0, 0, 8); ll.setSpacing(6)
        self._search = QLineEdit(); self._search.setPlaceholderText("Search documentation (Ctrl+K)")
        self._search.setClearButtonEnabled(True)
        self._search.textChanged.connect(self._on_search)
        self._search.returnPressed.connect(self._open_first_hit)
        ll.addWidget(self._search)
        self._stack = QStackedWidget()
        self._tree = QTreeWidget(); self._tree.setHeaderHidden(True); self._tree.setIndentation(14)
        self._tree.itemClicked.connect(self._on_tree_click)
        self._results = QListWidget(); self._results.itemClicked.connect(self._on_result_click)
        self._stack.addWidget(self._tree); self._stack.addWidget(self._results)
        ll.addWidget(self._stack, 1)
        left.setMinimumWidth(240); left.setMaximumWidth(380)
        split.addWidget(left)

        self._view = _Browser()
        self._view.setOpenLinks(False)
        self._view.anchorClicked.connect(self._on_link)
        self._view.document().setDocumentMargin(26)
        self._view.setStyleSheet(f"QTextBrowser{{background:{C['bg1']};border:none;color:{C['text']};"
                                 f"font-family:'Segoe UI','SF Pro Text',sans-serif;font-size:13px;}}")
        split.addWidget(self._view)
        split.setStretchFactor(1, 1); split.setSizes([290, 890])
        root.addWidget(split, 1)

        self._build_tree()
        for seq, fn in (("Ctrl+K", lambda: (self._search.setFocus(), self._search.selectAll())),
                        ("Ctrl+F", lambda: (self._find.setFocus(), self._find.selectAll())),
                        ("Alt+Left", self.back), ("Alt+Right", self.forward),
                        ("Esc", self._escape), ("F2", self.close)):
            QShortcut(QKeySequence(seq), self, activated=fn)
        self.show_page("home")

    # ── small helpers ────────────────────────────────────────────────────
    def _btn(self, text, tip, fn):
        b = QPushButton(text); b.setToolTip(tip); b.setFixedWidth(34); b.clicked.connect(fn)
        b.setStyleSheet("padding:4px 6px;")
        if text == "⌂":
            self._home_btn = b
        return b

    def _tb_home(self):
        return self._home_btn

    def _cmd_ref(self, name=None):
        if self._open_cmd_ref:
            self._open_cmd_ref(name)

    def _escape(self):
        if self._search.text():
            self._search.clear()
        else:
            self._find.clear()

    # ── contents tree ────────────────────────────────────────────────────
    def _build_tree(self):
        self._tree.clear()
        folders = {}
        for p in PAGES.values():
            parent = self._tree.invisibleRootItem()
            path = ""
            if p.section:
                for part in p.section.split("/"):
                    path += "/" + part
                    if path not in folders:
                        it = QTreeWidgetItem([part]); f = it.font(0); f.setBold(True); it.setFont(0, f)
                        it.setData(0, Qt.UserRole, None)
                        parent.addChild(it); folders[path] = it
                    parent = folders[path]
            it = QTreeWidgetItem([p.title]); it.setData(0, Qt.UserRole, p.id)
            parent.addChild(it); self._tree_items[p.id] = it
        for k, it in folders.items():
            if k.count("/") == 1:
                it.setExpanded(False)

    def _on_tree_click(self, item, _col):
        pid = item.data(0, Qt.UserRole)
        if pid is None:
            item.setExpanded(not item.isExpanded())
        elif pid.startswith("#"):
            self._view.scrollToAnchor(pid[1:])
        else:
            self.show_page(pid)

    def _sync_tree(self, pid):
        for it in self._head_items:
            if it.parent():
                it.parent().removeChild(it)
        self._head_items = []
        it = self._tree_items.get(pid)
        if not it:
            return
        for lvl, text, anc in self._comp.headings:
            if lvl != 2:
                continue
            ch = QTreeWidgetItem([text]); ch.setData(0, Qt.UserRole, "#" + anc)
            ch.setForeground(0, QColor(DIM))
            it.addChild(ch); self._head_items.append(ch)
        p = it.parent()
        while p:
            p.setExpanded(True); p = p.parent()
        it.setExpanded(True)
        self._tree.blockSignals(True); self._tree.setCurrentItem(it); self._tree.blockSignals(False)
        self._tree.scrollToItem(it)

    # ── search ───────────────────────────────────────────────────────────
    def _on_search(self, text):
        text = text.strip()
        if not text:
            self._stack.setCurrentWidget(self._tree); self._terms = []
            return
        hits = self._index.search(text)
        self._results.clear()
        self._stack.setCurrentWidget(self._results)
        self._hits = hits
        if not hits:
            it = QListWidgetItem("No results. Try fewer or different words (e.g. 'stiffness', 'bc', 'sigma')."); it.setFlags(Qt.NoItemFlags)
            self._results.addItem(it); return
        for h in hits:
            it = QListWidgetItem(); it.setData(Qt.UserRole, h.page.id)
            lab = QLabel(f"<div style='font-size:13px;color:{C['text_hi']};'><b>{h.page.title}</b></div>"
                         f"<div style='font-size:10px;color:{C['accent']};'>{h.page.section.replace('/', ' ▸ ')}</div>"
                         f"<div style='font-size:11px;color:{DIM};'>{h.snippet}</div>")
            lab.setWordWrap(True); lab.setStyleSheet("background:transparent;")
            lab.setTextFormat(Qt.RichText)
            it.setSizeHint(QSize(260, 78))
            self._results.addItem(it); self._results.setItemWidget(it, lab)

    def _open_first_hit(self):
        if self._results.count() and self._stack.currentWidget() is self._results:
            it = self._results.item(0)
            if it.data(Qt.UserRole):
                self._on_result_click(it)

    def _on_result_click(self, item):
        pid = item.data(Qt.UserRole)
        if pid:
            self.show_page(pid, terms=norm(self._search.text()).split())

    # ── navigation ───────────────────────────────────────────────────────
    def show_page(self, ref: str, terms=None, _hist=True):
        pid, _, anchor = ref.partition("#")
        if pid not in PAGES:
            return
        if _hist:
            self._hist = self._hist[:self._pos + 1] + [(pid, anchor)]
            self._pos = len(self._hist) - 1
        p = PAGES[pid]
        if self._cur != pid or self._comp is None:
            self._comp = markup.compile_page(p, C, registry=PAGES, figures=figures)
            css = (f"<style>body{{color:{C['text']};}} a{{text-decoration:none;}} "
                   f"code{{font-size:12px;}} li{{line-height:135%;}}</style>")
            head = (f"<h1 style='color:{C['text_hi']};font-size:26px;margin:2px 0 2px 0;'>{p.title}</h1>"
                    f"<p style='color:{DIM};margin:0 0 6px 0;font-size:13px;'>{p.summary}</p>"
                    if pid != "home" else "")
            self._view.setHtml(css + head + self._comp.html)
            self._cur = pid
            self._sync_tree(pid)
        self._crumb.setText(" ▸ ".join(([*p.section.split("/")] if p.section else []) + [p.title]))
        self._terms = terms or []
        self._highlight()
        if anchor:
            self._view.scrollToAnchor(anchor)
        elif self._cur == pid:
            self._view.verticalScrollBar().setValue(0)
        self._b_back.setEnabled(self._pos > 0); self._b_fwd.setEnabled(self._pos < len(self._hist) - 1)

    def back(self):
        if self._pos > 0:
            self._pos -= 1; self.show_page("#".join(self._hist[self._pos]).rstrip("#"), _hist=False)

    def forward(self):
        if self._pos < len(self._hist) - 1:
            self._pos += 1; self.show_page("#".join(self._hist[self._pos]).rstrip("#"), _hist=False)

    def _on_link(self, url: QUrl):
        s = url.toString()
        if s.startswith("doc:"):
            self.show_page(s[4:])
        elif s.startswith("cmd:"):
            self._cmd_ref(s[4:])
        elif s.startswith("copy:"):
            try:
                QGuiApplication.clipboard().setText(self._comp.codes[int(s[5:])])
            except (ValueError, IndexError):
                pass
        elif s.startswith("#"):
            self._view.scrollToAnchor(s[1:])
        elif s.startswith("http"):
            QDesktopServices.openUrl(url)

    # ── highlighting / find ──────────────────────────────────────────────
    def _highlight(self):
        sels = []
        fmt = QTextCharFormat(); fmt.setBackground(QColor("#6b5a10")); fmt.setForeground(QColor("#fff2b0"))
        doc = self._view.document()
        for t in self._terms:
            for v in variants(t):
                cur = doc.find(v)
                while not cur.isNull() and len(sels) < 300:
                    s = QTextEdit.ExtraSelection(); s.cursor = cur; s.format = fmt; sels.append(s)
                    cur = doc.find(v, cur)
        self._view.setExtraSelections(sels)

    def _find_next(self, from_start):
        t = self._find.text()
        if from_start:
            self._view.moveCursor(QTextCursor.Start)
        if t and not self._view.find(t):
            self._view.moveCursor(QTextCursor.Start); self._view.find(t)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_F2:
            self.close()
        else:
            super().keyPressEvent(e)
