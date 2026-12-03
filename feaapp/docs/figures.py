"""figures.py — small schematic figures for the documentation (matplotlib, themed)."""
from __future__ import annotations
import io
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Rectangle, FancyArrowPatch, Polygon, FancyBboxPatch

from .mathrender import DPI   # same render scale as the equations (see markup.logical_size)
D = "#8f98b0"


def _fig(w, h, colors):
    f = Figure(figsize=(w, h), dpi=DPI)
    FigureCanvasAgg(f)
    f.patch.set_alpha(0)
    return f


def _style(ax, colors):
    ax.set_aspect("equal"); ax.axis("off")


def _png(f):
    b = io.BytesIO()
    f.savefig(b, format="png", dpi=DPI, transparent=True)
    return b.getvalue()


def workflow(c):
    f = _fig(7.2, 1.5, c); ax = f.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(0, 100); ax.set_ylim(0, 20)
    steps = ["Parameters", "Geometry", "Named\nselections", "Material", "Meshing",
             "Element\nsettings", "Physics", "Solve", "Post-\nprocessing"]
    cols = [c["accent"]] * 3 + [c["accent3"]] * 1 + [c["accent"]] * 2 + [c["accent2"]] * 2 + [c["accent3"]]
    w = 9.6
    for k, s in enumerate(steps):
        x = 0.6 + k * 11.0
        ax.add_patch(FancyBboxPatch((x, 5), w, 10, boxstyle="round,pad=0.2,rounding_size=1",
                                    fc=c["bg2"], ec=cols[k], lw=1.4))
        ax.text(x + w / 2, 10, s, ha="center", va="center", color=c["text_hi"], fontsize=7.6)
        ax.text(x + w / 2, 2.2, str(k + 1), ha="center", color=D, fontsize=7)
        if k < len(steps) - 1:
            ax.annotate("", (x + 11.0 - 0.2, 10), (x + w + 0.2, 10),
                        arrowprops=dict(arrowstyle="->", color=D, lw=1))
    return _png(f)


def elements(c):
    f = _fig(7.2, 2.1, c)
    ax = f.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 4.6); ax.set_ylim(-0.2, 1.45)
    ax.set_aspect("equal")
    def draw(ox, pts, edges, title, gp=None):
        for a, b in edges:
            ax.plot([pts[a][0] + ox, pts[b][0] + ox], [pts[a][1], pts[b][1]], color=c["accent"], lw=1.4)
        for k, (x, y) in enumerate(pts):
            ax.plot(x + ox, y, "o", color=c["accent3"] if len(pts) > 4 and k >= (3 if len(pts) == 6 else 4) else c["accent2"], ms=4.5)
            ax.text(x + ox + 0.05, y + 0.05, str(k + 1), color=c["text_hi"], fontsize=6.5)
        ax.text(ox + 0.45, -0.17, title, color=c["text"], fontsize=7, ha="center")
        if gp is not None:
            ax.plot([p[0] + ox for p in gp], [p[1] for p in gp], "x", color=D, ms=4)
    T3 = [(0, 0), (.9, 0), (0, .9)]
    draw(0.0, T3, [(0, 1), (1, 2), (2, 0)], "T3", [(1/3*.9, 1/3*.9)])
    T6 = T3 + [(.45, 0), (.45, .45), (0, .45)]
    draw(1.15, T6, [(0, 1), (1, 2), (2, 0)], "T6")
    Q4 = [(0, 0), (.9, 0), (.9, .9), (0, .9)]
    draw(2.3, Q4, [(0, 1), (1, 2), (2, 3), (3, 0)], "Q4", [(.45 + s * .26, .45 + t * .26) for s in (-1, 1) for t in (-1, 1)])
    Q8 = Q4 + [(.45, 0), (.9, .45), (.45, .9), (0, .45)]
    draw(3.45, Q8, [(0, 1), (1, 2), (2, 3), (3, 0)], "Q8")
    return _png(f)


def bc_types(c):
    f = _fig(6.4, 2.4, c); ax = f.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(0, 10); ax.set_ylim(0, 4); ax.set_aspect("equal")
    ax.add_patch(Polygon([(2.2, .6), (7.6, .6), (7.6, 3.3), (2.2, 3.3)], fc=c["bg2"], ec=D, lw=1.2))
    ax.text(4.9, 2.0, "domain Ω\nk ∇²T + Q̇ = 0", ha="center", va="center", color=c["text_hi"], fontsize=8)
    ax.plot([2.2, 2.2], [.6, 3.3], color=c["red"], lw=3)
    ax.text(1.95, 2.0, "Γ$_T$\nT = T̄", color=c["red"], fontsize=7.5, ha="right", va="center")
    for y in np.linspace(.9, 3.0, 5):
        ax.annotate("", (7.6, y), (8.5, y), arrowprops=dict(arrowstyle="->", color=c["accent2"], lw=1.2))
    ax.text(9.7, 2.0, "Γ$_c$\n−k∂T/∂n = h(T−T$_\\infty$)", color=c["accent2"], fontsize=7, ha="right", va="bottom")
    for x in np.linspace(3, 7, 5):
        ax.annotate("", (x, .6), (x, -.0), arrowprops=dict(arrowstyle="<-", color=c["accent3"], lw=1.2))
    ax.text(4.9, 3.55, "top edge: Γ$_q$  −k∂T/∂n = q̄ (heat in)", color=c["accent3"], fontsize=7, ha="center")
    return _png(f)


def beam_dofs(c):
    f = _fig(6.0, 1.8, c); ax = f.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(0, 10); ax.set_ylim(0, 3); ax.set_aspect("equal")
    ax.plot([2, 8], [1.4, 1.4], color=c["accent"], lw=3)
    for x, n in ((2, 1), (8, 2)):
        ax.plot(x, 1.4, "o", color=c["accent2"], ms=6)
        ax.annotate("", (x + .9, 1.4), (x, 1.4), arrowprops=dict(arrowstyle="->", color=c["accent3"], lw=1.3))
        ax.annotate("", (x, 2.4), (x, 1.4), arrowprops=dict(arrowstyle="->", color=c["accent3"], lw=1.3))
        ax.text(x + 1.0, 1.15, f"u$_{n}$", color=c["text_hi"], fontsize=8)
        ax.text(x + .12, 2.45, f"v$_{n}$", color=c["text_hi"], fontsize=8)
        ax.text(x - .15, .55, f"θ$_{n}$  (rotation)", color=c["text"], fontsize=7, ha="center")
    ax.text(5, .55, "L, EA, EI", color=D, fontsize=7.5, ha="center")
    return _png(f)


def size_field(c):
    f = _fig(6.2, 2.1, c); ax = f.add_axes([0.1, 0.22, 0.86, 0.7])
    x = np.linspace(0, 1, 200); hl, hg, r = .05, .20, .4
    h = np.where(x < r, hl + x / r * (hg - hl), hg)
    ax.plot(x, h, color=c["accent"], lw=2)
    ax.set_facecolor("none")
    for s in ax.spines.values(): s.set_color(D)
    ax.tick_params(colors=D, labelsize=7)
    ax.set_xlabel("distance d from refined entity [m]", color=c["text"], fontsize=7.5)
    ax.set_ylabel("h(d) [m]", color=c["text"], fontsize=7.5)
    ax.set_yticks([hl, hg]); ax.set_yticklabels(["h$_\\ell$", "h$_g$"]); ax.set_xticks([0, r]); ax.set_xticklabels(["0", "r"])
    ax.axhline(hg, color=c["border_btn"], lw=.8, ls="--")
    return _png(f)


def segments(c):
    f = _fig(6.6, 2.0, c); ax = f.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(0, 12); ax.set_ylim(0, 4); ax.set_aspect("equal")
    xs = [1, 3.5, 6, 8.5, 11]
    ax.plot(xs, [1.5] * 5, color=c["accent"], lw=2)
    for k, x in enumerate(xs):
        ax.plot(x, 1.5, "o", color=c["accent2"], ms=5)
        w = 0.5 if k in (0, 4) else 1.0
        ax.annotate("", (x, 1.65), (x, 1.65 + 1.2 * w), arrowprops=dict(arrowstyle="<-", color=c["accent3"], lw=1.4))
        ax.text(x, .8, f"node {k + 1}", color=c["text"], fontsize=6.5, ha="center")
        ax.text(x, 3.3, f"{w:g}·q̄tL/2", color=c["text_hi"], fontsize=6.5, ha="center")
    for a, b in zip(xs[:-1], xs[1:]):
        ax.text((a + b) / 2, 1.65, "segment", color=D, fontsize=6, ha="center", va="bottom")
    return _png(f)


FIGS = dict(workflow=workflow, elements=elements, bc_types=bc_types, beam_dofs=beam_dofs,
            size_field=size_field, segments=segments)


def render(name: str, colors) -> bytes:
    return FIGS[name](colors)
