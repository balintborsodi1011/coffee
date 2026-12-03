"""
mathrender.py — LaTeX-style display equations and matrices -> transparent PNG.

Uses matplotlib's built-in mathtext (already a dependency of COFFEE), so the
documentation needs no LaTeX installation and no extra packages. Rendering is
done with a private Figure + Agg canvas and a local rc_context, so it never
touches the global matplotlib state used by the postprocessing plots.

mathtext is a LaTeX *subset*: no \\begin{...} environments, no \\text{} — that
is why matrices have their own renderer below and prose inside formulas uses
\\mathrm{...}.
"""
from __future__ import annotations
import io
from typing import List, Tuple

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.lines import Line2D

RENDER_SCALE = 3                 # rendered pixels per logical (96-dpi) pixel; the viewer
DPI = 96 * RENDER_SCALE          # resamples smoothly to the screen's device-pixel ratio
EQ_SIZE = 17.0                   # display-equation font size [pt]  (body text is 13 px ~ 9.75 pt)
MX_SIZE = 16.0                   # matrix font size [pt]
# STIX strokes stay clearly visible when the image is shown at screen resolution
# (Computer Modern's hairlines made "=" collapse into "-" after downscaling).
_RC = {"mathtext.fontset": "stix", "font.family": "serif"}


import re as _re


def sanitize(tex: str) -> str:
    """Map common LaTeX that mathtext lacks onto what it supports."""
    tex = tex.replace("\\Big(", "\\left(").replace("\\Big)", "\\right)")
    tex = _re.sub(r"\\[Bb]ig+[lr]?\s*\|", "|", tex)
    tex = _re.sub(r"\\[Bb]ig+[lr]?(?![A-Za-z])", "", tex)
    tex = tex.replace("\\tfrac", "\\frac")
    tex = _re.sub(r"\\boldsymbol\{([^{}]*)\}", r"\\mathbf{\1}", tex)
    return tex


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, transparent=True)
    return buf.getvalue()


def render_equation(tex: str, color: str, size: float = EQ_SIZE) -> bytes:
    """One-line display equation, cropped tightly."""
    with rc_context(_RC):
        fig = Figure(dpi=DPI)
        FigureCanvasAgg(fig)
        fig.patch.set_alpha(0)
        fig.text(0, 0, f"${sanitize(tex)}$", fontsize=size, color=color)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=DPI, transparent=True,
                    bbox_inches="tight", pad_inches=0.05)
        return buf.getvalue()


def render_matrix(lhs: str, rows: List[List[str]], color: str,
                  size: float = MX_SIZE) -> bytes:
    """`lhs = [ matrix ]` with square brackets, columns centred."""
    with rc_context(_RC):
        fig = Figure(dpi=DPI)
        canvas = FigureCanvasAgg(fig)
        rend = canvas.get_renderer()

        def meas(tex):
            t = fig.text(0, 0, f"${sanitize(tex)}$" if tex.strip() else "$\\ $", fontsize=size)
            bb = t.get_window_extent(rend)
            t.remove()
            return bb.width, bb.height

        nr, nc = len(rows), max(len(r) for r in rows)
        rows = [r + [""] * (nc - len(r)) for r in rows]
        sizes = [[meas(c) for c in r] for r in rows]
        colw = [max(sizes[i][j][0] for i in range(nr)) for j in range(nc)]
        rowh = max(h for r in sizes for _, h in r)
        gx, gy = 1.1 * size * DPI / 72, 0.45 * size * DPI / 72
        pad = 0.35 * size * DPI / 72                       # bracket clearance
        mw = sum(colw) + gx * (nc - 1) + 2 * pad
        mh = nr * rowh + gy * (nr - 1) + 2 * pad * 0.6
        lw = meas(lhs)[0] + 0.8 * size * DPI / 72 if lhs else 0
        W, H = lw + mw + 6, mh + 6
        fig.set_size_inches(W / DPI, H / DPI)
        fig.patch.set_alpha(0)

        def fx(px): return px / W
        def fy(py): return py / H

        if lhs:
            fig.text(fx(2), fy(H / 2), f"${sanitize(lhs)}$", fontsize=size, color=color,
                     ha="left", va="center")
        x0 = 2 + lw
        bx = 0.28 * size * DPI / 72
        for (xa, sgn) in ((x0, 1), (x0 + mw, -1)):
            fig.add_artist(Line2D([fx(xa + sgn * bx), fx(xa), fx(xa), fx(xa + sgn * bx)],
                                  [fy(3), fy(3), fy(H - 3), fy(H - 3)],
                                  transform=fig.transFigure, color=color, lw=1.1))
        y = H - 3 - pad * 0.6 - rowh / 2
        for i, r in enumerate(rows):
            x = x0 + pad
            for j, c in enumerate(r):
                if c.strip():
                    fig.text(fx(x + colw[j] / 2), fy(y), f"${sanitize(c)}$", fontsize=size,
                             color=color, ha="center", va="center")
                x += colw[j] + gx
            y -= rowh + gy
        return _png(fig)
