"""
markup.py — the tiny page markup language -> Qt rich-text HTML.

Block syntax (one construct per line / fenced block)
    ## Heading          ### Sub-heading
    - bullet            1. numbered           ---  (rule)
    | a | b |           pipe table, first row = header, 2nd row = |---|---|
    $$ latex $$ #id     display equation (auto-numbered, `#id` -> {eq:id})
    ^ caption           caption line directly after an equation / table
    :::matrix <lhs>     rows on separate lines, cells split by &   (closed by :::)
    :::note|tip|warn|plain|impl [title]     call-out box
    :::facts            "At a glance" box, lines `Label | value`
    :::code             code block with a Copy link
    :::figure name | caption

Inline syntax
    **bold**  *italic*  `code`  $math$  {{F5}}  [[page-id|label]]
    [[page-id#anchor|label]]  [[cmd:add_rectangle]]  {eq:id}

Inline `$math$` becomes real text (Unicode + <sub>/<sup>) so it stays
selectable and searchable; only display equations/matrices become images.
"""
from __future__ import annotations
import hashlib
import html
import re
from typing import Dict, List, Tuple

from . import mathrender

MATH_FONT = "'Cambria Math','STIX Two Math','Latin Modern Math','Times New Roman',serif"
MATH_PX = 15          # inline math is set slightly larger than the 13 px body text
                      # (serif math glyphs have a smaller x-height than the UI font)

# ═════════════════════════ inline TeX -> Unicode/HTML ═══════════════════════
GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ϵ", "varepsilon": "ε",
    "zeta": "ζ", "eta": "η", "theta": "θ", "vartheta": "ϑ", "kappa": "κ", "lambda": "λ",
    "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ",
    "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω", "Gamma": "Γ",
    "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π", "Sigma": "Σ",
    "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω"}
SYMS = {
    "cdot": "·", "times": "×", "partial": "∂", "nabla": "∇", "leq": "≤", "le": "≤",
    "geq": "≥", "ge": "≥", "approx": "≈", "neq": "≠", "infty": "∞", "pm": "±", "to": "→",
    "rightarrow": "→", "leftarrow": "←", "in": "∈", "sum": "∑", "int": "∫", "oint": "∮",
    "circ": "°", "dots": "…", "ldots": "…", "cdots": "⋯", "ll": "≪", "gg": "≫", "perp": "⊥",
    "cup": "∪", "cap": "∩", "setminus": "∖", "emptyset": "∅", "langle": "⟨", "rangle": "⟩",
    "Rightarrow": "⇒", "sim": "∼", "propto": "∝", "equiv": "≡", "otimes": "⊗", "forall": "∀",
    "quad": "\u2003", "qquad": "\u2003\u2003", ",": "\u2009", ";": "\u2005", "!": "", " ": " ",
    "{": "{", "}": "}", "lvert": "|", "rvert": "|", "lVert": "‖", "rVert": "‖", "ell": "ℓ",
    "max": "max", "min": "min", "ln": "ln", "sin": "sin", "cos": "cos", "exp": "exp",
    "log": "log", "det": "det", "left": "", "right": "", "mathrm": "", "%": "%", "&": "&amp;"}
ACCENT = {"hat": "\u0302", "bar": "\u0304", "dot": "\u0307", "ddot": "\u0308",
          "tilde": "\u0303", "vec": "\u20d7"}
_CMD = re.compile(r"\\([A-Za-z]+|.)")


def _group(s: str, i: int) -> Tuple[str, int]:
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    return s[i + 1:], len(s)


def _arg(s: str, i: int) -> Tuple[str, int]:
    while i < len(s) and s[i] == " ":
        i += 1
    if i >= len(s):
        return "", i
    if s[i] == "{":
        return _group(s, i)
    if s[i] == "\\":
        m = _CMD.match(s, i)
        return m.group(0), m.end()
    return s[i], i + 1


def tex2html(s: str, ital: bool = True) -> str:
    out: List[str] = []
    i = 0
    while i < len(s):
        c = s[i]
        if c == "\\":
            m = _CMD.match(s, i)
            name = m.group(1)
            i = m.end()
            if name in GREEK:
                g_ = GREEK[name]
                out.append(f"<i>{g_}</i>" if (ital and g_.islower()) else g_)
            elif name in ACCENT:
                a, i = _arg(s, i)
                out.append(tex2html(a, ital) + ACCENT[name])
            elif name in ("mathbf", "boldsymbol", "bm"):
                a, i = _arg(s, i)
                out.append("<b>" + tex2html(a, False) + "</b>")
            elif name in ("mathrm", "text", "operatorname", "mathsf", "mathit", "textrm"):
                a, i = _arg(s, i)
                out.append(tex2html(a, False))
            elif name in ("frac", "tfrac", "dfrac"):
                a, i = _arg(s, i)
                b, i = _arg(s, i)
                ha_, hb_ = tex2html(a, ital), tex2html(b, ital)
                simple = lambda h: bool(re.fullmatch(r"[\w.·]+", re.sub(r"<[^>]+>", "", h)))
                out.append((ha_ if simple(ha_) else f"({ha_})") + "/" + (hb_ if simple(hb_) else f"({hb_})"))
            elif name == "sqrt":
                a, i = _arg(s, i)
                out.append("√(" + tex2html(a, ital) + ")")
            elif name in SYMS:
                out.append(SYMS[name])
            else:
                out.append(html.escape(name))
        elif c in "_^":
            a, i = _arg(s, i + 1)
            tag = "sub" if c == "_" else "sup"
            out.append(f"<{tag}>{tex2html(a, ital)}</{tag}>")
        elif c == "{":
            g, i = _group(s, i)
            out.append(tex2html(g, ital))
        elif c == "~":
            out.append("&nbsp;")
            i += 1
        else:
            # Latin letters are variables (italic); digits, "=", "+", brackets stay upright.
            out.append(f"<i>{c}</i>" if (c.isascii() and c.isalpha() and ital) else html.escape(c))
            i += 1
    return "".join(out)


def tex2plain(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", tex2html(s)))


# ═════════════════════════ resources (equation / figure images) ═════════════
# key -> png bytes.  The viewer's loadResource() serves these to QTextBrowser.
IMAGES: Dict[str, bytes] = {}
ERRORS: List[str] = []      # equations that failed to render (for tests / debugging)


def _key(*parts) -> str:
    return hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:16]


def _png_size(png: bytes) -> Tuple[int, int]:
    import struct
    return struct.unpack(">II", png[16:24])


def logical_size(png: bytes, scale: float = None) -> Tuple[int, int]:
    """Size of a rendered image in logical (96-dpi) pixels."""
    scale = scale or mathrender.RENDER_SCALE
    w, h = _png_size(png)
    return max(1, round(w / scale)), max(1, round(h / scale))


def _img_tag(key: str, png: bytes, extra: str = "") -> str:
    # The viewer resamples the image to exactly this size times the screen's
    # device-pixel ratio, so Qt never rescales it a second time (nearest-
    # neighbour rescaling is what made thin strokes such as "=" vanish).
    w, h = logical_size(png)
    return f'<img src="img:{key}" width="{w}" height="{h}" {extra}>'


# ═════════════════════════ compilation ═════════════════════════════════════
CALLOUTS = {   # kind -> (default title, colour key)
    "note": ("Note", "accent"), "tip": ("Tip", "accent3"), "warn": ("Watch out", "accent2"),
    "plain": ("In plain words", "accent3"), "impl": ("In COFFEE", "#a78bfa"),
}


class Compiled:
    def __init__(self):
        self.html = ""
        self.headings: List[Tuple[int, str, str]] = []   # (level, text, anchor)
        self.codes: List[str] = []


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", re.sub(r"<[^>]+>", "", text).lower()).strip("-") or "s"


def _starts_block(ln: str) -> bool:
    return bool(re.match(r"(#{2,3} |- |\d+\. |\||\$\$|:::|---$|\^ )", ln))


def compile_page(page, colors: Dict[str, str], eq_numbers_first: bool = True,
                 registry=None, figures=None) -> Compiled:
    """Markup -> HTML.  `colors` is the app palette (`C`)."""
    col = colors
    txt, dim, hi = col["text"], col.get("text_mid", "#8f98b0"), col["text_hi"]
    out = Compiled()
    lines = page.body.split("\n")

    # pass 1: equation numbers for {eq:id} references
    eq_no: Dict[str, int] = {}
    n = 0
    for k, ln in enumerate(lines):
        if ln.startswith("$$") or ln.startswith(":::matrix"):
            n += 1
            j = k
            if ln.startswith("$$"):
                while not lines[j].rstrip().split(" #")[0].endswith("$$") and j + 1 < len(lines):
                    j += 1
                m = re.search(r" #([\w-]+)\s*$", lines[j])
            else:
                m = re.search(r" #([\w-]+)\s*$", ln)
            if m:
                eq_no[m.group(1)] = n

    def inline(s: str) -> str:
        toks: List[str] = []

        def stash(h: str) -> str:
            toks.append(h)
            return f"\x00{len(toks) - 1}\x00"

        s = re.sub(r"`([^`]+)`", lambda m: stash(
            f'<code style="font-family:Consolas,\'Cascadia Code\',monospace;'
            f'color:{col["accent3"]};">{html.escape(m.group(1))}</code>'), s)
        s = re.sub(r"\$([^$]+)\$", lambda m: stash(
            f'<span style="font-family:{MATH_FONT};font-size:{MATH_PX}px;">'
            f'{tex2html(m.group(1))}</span>'), s)
        s = re.sub(r"\{\{([^}]+)\}\}", lambda m: stash(
            f'<span style="font-family:Consolas,monospace;color:{hi};'
            f'background-color:{col["bg3"]};">&nbsp;{html.escape(m.group(1))}&nbsp;</span>'), s)
        s = re.sub(r"\{eq:([\w-]+)\}", lambda m: stash(f"({eq_no.get(m.group(1), '?')})"), s)

        def link(m):
            tgt, _, label = m.group(1).partition("|")
            if tgt.startswith("cmd:"):
                label = label or tgt[4:] + "()"
                return stash(f'<a href="cmd:{tgt[4:]}" style="color:{col["accent3"]};'
                             f'font-family:Consolas,monospace;">{html.escape(label)}</a>')
            pid = tgt.split("#")[0]
            if registry is not None and pid not in registry:
                label = label or tgt
                return stash(f'<span style="color:{col["red"]};">{html.escape(label)}</span>')
            label = label or (registry[pid].title if registry is not None else tgt)
            return stash(f'<a href="doc:{tgt}" style="color:{col["accent"]};">'
                         f'{html.escape(label)}</a>')

        s = re.sub(r"\[\[([^\]]+)\]\]", link, s)
        s = html.escape(s, quote=False)
        s = re.sub(r"\*\*(.+?)\*\*", rf'<b style="color:{hi};">\1</b>', s)
        s = re.sub(r"(?<![\w*])\*(\S[^*]*?)\*(?![\w*])", r"<i>\1</i>", s)
        return re.sub(r"\x00(\d+)\x00", lambda m: toks[int(m.group(1))], s)

    body: List[str] = []
    anchors: Dict[str, int] = {}
    eqn = 0
    i = 0

    def table(rows: List[str], caption: str = "") -> str:
        cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
        sep = len(cells) > 1 and all(re.fullmatch(r":?-{2,}:?", c) or not c for c in cells[1])
        head, data = (cells[0], cells[2:]) if sep else (None, cells)
        h = [f'<table width="100%" cellspacing="0" cellpadding="5" '
             f'style="margin:6px 0 2px 0;border-collapse:collapse;">']
        if head:
            h.append("<tr>" + "".join(
                f'<td bgcolor="{col["bg3"]}" style="border-bottom:1px solid {col["border_btn"]};">'
                f'<b style="color:{hi};">{inline(c)}</b></td>' for c in head) + "</tr>")
        for ri, r in enumerate(data):
            bg = col["bg1"] if ri % 2 == 0 else col["bg2"]
            h.append("<tr>" + "".join(
                f'<td bgcolor="{bg}" style="border-bottom:1px solid {col["border"]};">'
                f'{inline(c)}</td>' for c in r) + "</tr>")
        h.append("</table>")
        if caption:
            h.append(f'<p style="margin:2px 0 10px 2px;font-size:11px;color:{dim};">'
                     f'{inline(caption)}</p>')
        return "".join(h)

    def callout(kind: str, title: str, text_lines: List[str]) -> str:
        dt, ck = CALLOUTS[kind]
        c = col.get(ck, ck)
        title = title or dt
        paras, cur = [], []
        for ln in text_lines + [""]:
            if ln.strip():
                cur.append(("• " + inline(ln[2:])) if ln.startswith("- ") else inline(ln))
            elif cur:
                paras.append("<br>".join(cur))
                cur = []
        return (f'<table width="100%" cellspacing="0" cellpadding="0" style="margin:8px 0;"><tr>'
                f'<td width="4" bgcolor="{c}"></td>'
                f'<td bgcolor="{col["bg2"]}" style="padding:7px 12px;">'
                f'<b style="color:{c};">{html.escape(title)}</b><br>'
                f'{"<br><br>".join(paras)}</td></tr></table>')

    def eq_block(img_html: str, label: str, caption: str) -> str:
        nonlocal eqn
        eqn += 1
        h = (f'<table width="100%" cellspacing="0" cellpadding="2" style="margin:8px 0 0 0;">'
             f'<tr><td width="94%" align="center">{img_html}</td>'
             f'<td width="6%" align="right" style="color:{dim};">({eqn})</td></tr></table>')
        if caption:
            h += (f'<p align="center" style="margin:0 0 8px 0;font-size:11px;'
                  f'color:{dim};">{inline(caption)}</p>')
        return h

    def take_caption() -> str:
        nonlocal i
        if i + 1 < len(lines) and lines[i + 1].startswith("^ "):
            i += 1
            return lines[i][2:].strip()
        return ""

    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln.strip():
            i += 1
            continue
        m = re.match(r"(#{2,3}) (.+)", ln)
        if m:
            lvl, text = len(m.group(1)), m.group(2).strip()
            a = slug(text)
            anchors[a] = anchors.get(a, 0) + 1
            if anchors[a] > 1:
                a += f"-{anchors[a]}"
            out.headings.append((lvl, re.sub(r"\$([^$]+)\$", lambda mm: tex2plain(mm.group(1)),
                                             text.replace("**", "").replace("`", "")), a))
            if lvl == 2:
                body.append(f'<a name="{a}"></a><h2 style="color:{hi};font-size:19px;'
                            f'margin:26px 0 6px 0;">{inline(text)}</h2>'
                            f'<hr style="background-color:{col["border"]};">')
            else:
                body.append(f'<a name="{a}"></a><h3 style="color:{col["accent"]};'
                            f'font-size:14px;margin:16px 0 4px 0;">{inline(text)}</h3>')
            i += 1
        elif ln.strip() == "---":
            body.append(f'<hr style="background-color:{col["border"]};">')
            i += 1
        elif ln.startswith("$$"):
            buf = [ln[2:]]
            while not buf[-1].rstrip().split(" #")[0].endswith("$$") and i + 1 < len(lines):
                i += 1
                buf.append(lines[i])
            raw = " ".join(b.strip() for b in buf)
            raw = re.sub(r"\s+#[\w-]+\s*$", "", raw)
            tex = raw.rsplit("$$", 1)[0].strip()
            cap = take_caption()
            k = _key("eq", tex, hi)
            if k not in IMAGES:
                try:
                    IMAGES[k] = mathrender.render_equation(tex, txt)
                except Exception as exc:                       # never break a page
                    ERRORS.append(f"{page.id}: {tex[:60]} :: {str(exc)[:80]}")
                    IMAGES[k] = b""
            body.append(eq_block(_img_tag(k, IMAGES[k]) if IMAGES[k] else
                                 f'<code>{html.escape(tex)}</code>', "", cap))
            i += 1
        elif ln.startswith(":::"):
            head = ln[3:].strip().split(None, 1)
            kind, rest = (head[0] if head else ""), (head[1] if len(head) > 1 else "")
            blk = []
            i += 1
            while i < len(lines) and lines[i].rstrip() != ":::":
                blk.append(lines[i].rstrip())
                i += 1
            i += 1
            if kind == "matrix":
                lhs = re.sub(r"\s+#[\w-]+\s*$", "", rest)
                rows = [[c.strip() for c in r.rstrip("\\ ").split("&")] for r in blk if r.strip()]
                k = _key("mx", lhs, rows, txt)
                if k not in IMAGES:
                    try:
                        IMAGES[k] = mathrender.render_matrix(lhs, rows, txt)
                    except Exception as exc:
                        ERRORS.append(f"{page.id}: matrix {lhs[:40]} :: {str(exc)[:80]}")
                        IMAGES[k] = b""
                cap = ""
                if i < len(lines) and lines[i].startswith("^ "):
                    cap = lines[i][2:].strip()
                    i += 1
                body.append(eq_block(_img_tag(k, IMAGES[k]) if IMAGES[k] else
                                     f"<code>[matrix {html.escape(lhs)}]</code>", "", cap))
            elif kind in CALLOUTS:
                body.append(callout(kind, rest, blk))
            elif kind == "facts":
                rows = [[c.strip() for c in r.split("|", 1)] for r in blk if "|" in r]
                h = [f'<table width="100%" cellspacing="0" cellpadding="0" style="margin:6px 0 10px 0;">'
                     f'<tr><td width="4" bgcolor="{col["accent"]}"></td><td bgcolor="{col["bg2"]}">'
                     f'<table width="100%" cellspacing="0" cellpadding="4">']
                for a_, b_ in rows:
                    h.append(f'<tr><td width="22%" style="padding-left:10px;color:{dim};">{inline(a_)}</td>'
                             f'<td>{inline(b_)}</td></tr>')
                h.append("</table></td></tr></table>")
                body.append("".join(h))
            elif kind == "code":
                out.codes.append("\n".join(blk))
                idx = len(out.codes) - 1
                body.append(
                    f'<table width="100%" cellspacing="0" cellpadding="0" style="margin:8px 0;">'
                    f'<tr><td bgcolor="{col["bg0"]}" style="padding:8px 12px;">'
                    f'<pre style="margin:0;font-family:Consolas,\'Cascadia Code\',monospace;'
                    f'font-size:12px;color:{col["accent3"]};">{html.escape(chr(10).join(blk))}</pre>'
                    f'</td><td bgcolor="{col["bg0"]}" width="46" valign="top" align="right" '
                    f'style="padding:6px 10px;"><a href="copy:{idx}" style="color:{dim};'
                    f'font-size:11px;">Copy</a></td></tr></table>')
            elif kind == "figure":
                name, _, cap = rest.partition("|")
                name = name.strip()
                k = _key("fig", name, txt)
                if k not in IMAGES and figures is not None:
                    IMAGES[k] = figures.render(name, colors)
                img = _img_tag(k, IMAGES[k]) if k in IMAGES else f"[missing figure {name}]"
                body.append(f'<p align="center" style="margin:10px 0 0 0;">{img}</p>')
                if cap.strip():
                    body.append(f'<p align="center" style="margin:2px 0 10px 0;font-size:11px;'
                                f'color:{dim};">{inline(cap.strip())}</p>')
        elif ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i])
                i += 1
            cap = ""
            if i < len(lines) and lines[i].startswith("^ "):
                cap = lines[i][2:].strip()
                i += 1
            body.append(table(rows, cap))
        elif re.match(r"(- |\d+\. )", ln):
            ordered = bool(re.match(r"\d+\. ", ln))
            items = []
            while i < len(lines) and re.match(r"(- |\d+\. |  \S)", lines[i]):
                l2 = lines[i].rstrip()
                if l2.startswith("  "):
                    items[-1] += " " + l2.strip()
                else:
                    items.append(re.sub(r"^(- |\d+\. )", "", l2))
                i += 1
            tag = "ol" if ordered else "ul"
            body.append(f'<{tag} style="margin:4px 0 8px 0;">' + "".join(
                f'<li style="margin-bottom:3px;">{inline(t)}</li>' for t in items) + f"</{tag}>")
        else:
            para = []
            while i < len(lines) and lines[i].strip() and not _starts_block(lines[i]):
                para.append(lines[i].strip())
                i += 1
            body.append(f'<p style="margin:5px 0 7px 0;line-height:140%;">{inline(" ".join(para))}</p>')
    out.html = "\n".join(body)
    return out
