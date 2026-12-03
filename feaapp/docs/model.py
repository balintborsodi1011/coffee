"""
model.py — page registry, text normalisation and full-text search.

A documentation page is a `Page` (id, title, section path, keywords, markup
body). Pages are declared with `P(...)` in the modules of `docs/content/`.
Nothing here depends on Qt, so the search engine can be unit-tested headless.
"""
from __future__ import annotations
import html
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# ── page registry ────────────────────────────────────────────────────────────

@dataclass
class Page:
    id: str
    title: str
    section: str                 # "Modeling/Geometry"  ("/" separated)
    kw: str = ""                 # extra search words (synonyms, symbols)
    summary: str = ""            # one line, shown in search results
    body: str = ""               # markup (see markup.py)
    order: int = 0
    _plain: Optional[str] = field(default=None, repr=False)

PAGES: Dict[str, Page] = {}


def P(id: str, title: str, section: str, kw: str = "", summary: str = "",
      body: str = "") -> Page:
    if id in PAGES:
        raise ValueError(f"duplicate documentation page id: {id}")
    p = Page(id, title, section, kw, summary, body.strip("\n"), order=len(PAGES))
    PAGES[id] = p
    return p


# ── Greek / accent normalisation (so "sigma" finds σ and vice versa) ────────

GREEK_NAMES = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "ϵ": "epsilon",
    "ζ": "zeta", "η": "eta", "θ": "theta", "ϑ": "theta", "κ": "kappa", "λ": "lambda",
    "μ": "mu", "ν": "nu", "ξ": "xi", "π": "pi", "ρ": "rho", "σ": "sigma", "τ": "tau",
    "φ": "phi", "χ": "chi", "ψ": "psi", "ω": "omega", "Γ": "gamma", "Δ": "delta",
    "Θ": "theta", "Λ": "lambda", "Ξ": "xi", "Π": "pi", "Σ": "sigma", "Φ": "phi",
    "Ψ": "psi", "Ω": "omega", "∂": "partial ", "∇": "nabla ", "·": " ", "×": " x ",
    "−": "-", "–": "-", "—": "-", "▸": " ", "→": " ", "≤": "<=", "≥": ">=",
}
_NAME_TO_CHAR: Dict[str, List[str]] = {}
for _c, _n in GREEK_NAMES.items():
    _NAME_TO_CHAR.setdefault(_n.strip(), []).append(_c)

_COMBINING = re.compile(r"[\u0300-\u036f\u20d7]")
_SUBSUP = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹ᵀ", "01234567890123456789T")


def norm(s: str) -> str:
    s = _COMBINING.sub("", s).translate(_SUBSUP)
    s = "".join(GREEK_NAMES.get(ch, ch) for ch in s)
    return re.sub(r"\s+", " ", s.lower()).strip()


def variants(term: str) -> List[str]:
    """Spellings of a normalised term that can occur in the original text."""
    out = [term]
    out += [c.lower() for c in _NAME_TO_CHAR.get(term, [])]
    return out


SYNONYMS = {
    "bc": ["boundary condition", "dirichlet", "neumann"],
    "bcs": ["boundary condition"],
    "fem": ["finite element"], "fea": ["finite element"],
    "dof": ["degree of freedom", "degrees of freedom"], "dofs": ["degrees of freedom"],
    "young": ["young's modulus", "modulus"], "poisson": ["poisson's ratio"],
    "e": ["young's modulus"], "nu": ["poisson's ratio"],
    "stiffness": ["k matrix", "stiffness matrix"], "mass": ["mass matrix"],
    "temperature": ["thermal"], "thermal": ["heat", "temperature"],
    "heat": ["thermal", "conduction"], "static": ["stationary"], "dynamic": ["transient"],
    "mesh": ["meshing", "elements"], "stress": ["von mises", "sigma"],
    "von": ["von mises"], "mises": ["von mises"], "gauss": ["quadrature", "integration"],
    "hourglass": ["reduced integration"], "locking": ["shear locking", "reduced"],
    "cn": ["crank-nicolson"], "crank": ["crank-nicolson"],
    "convection": ["robin", "film coefficient"], "flux": ["heat flux"],
    "hole": ["difference", "boolean"], "cut": ["difference", "boolean"],
    "load": ["force", "traction", "pressure"], "pressure": ["distributed load"],
    "support": ["displacement bc", "fixed"], "fixed": ["displacement bc"],
    "damping": ["rayleigh"], "sweep": ["parametric"], "csv": ["table", "export"],
    "gif": ["animation"], "mp4": ["animation"], "save": ["file", "fea.zip"],
    "error": ["troubleshooting", "message"], "crash": ["troubleshooting"],
    "singular": ["mechanism", "conditioning"], "unit": ["units"],
    "shortcut": ["keyboard"], "key": ["keyboard"],
}

# ── plain-text extraction (search index) ────────────────────────────────────

def plain_inline(s: str) -> str:
    from .markup import tex2plain
    s = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", s)
    s = re.sub(r"\$([^$]+)\$", lambda m: tex2plain(m.group(1)), s)
    s = re.sub(r"\{\{([^}]*)\}\}", r"\1", s)
    s = re.sub(r"\{eq:[^}]*\}", "", s)
    s = s.replace("**", "").replace("`", "")
    s = re.sub(r"(?<!\w)\*(\S[^*]*?)\*(?!\w)", r"\1", s)
    return s


def page_plain(p: Page) -> str:
    """Searchable text of the body (lazy, cached)."""
    if p._plain is not None:
        return p._plain
    from .markup import tex2plain
    out: List[str] = []
    lines = p.body.split("\n")
    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        if ln.startswith("$$"):
            buf = [ln[2:]]
            while not buf[-1].rstrip().split(" #")[0].endswith("$$") and i + 1 < len(lines):
                i += 1; buf.append(lines[i])
            tex = " ".join(buf).split(" #")[0].replace("$$", "")
            out.append(tex2plain(tex))
        elif ln.startswith(":::"):
            rest = ln[3:].strip().split(None, 1)
            if len(rest) == 2:
                out.append(plain_inline(rest[1]) if rest[0] != "matrix" else tex2plain(rest[1]))
        elif ln.startswith("|") and set(ln.replace("|", "").strip()) <= set("-: "):
            pass
        elif ln.startswith("|"):
            out.append(" ; ".join(plain_inline(c.strip()) for c in ln.strip("|").split("|")))
        else:
            ln = re.sub(r"^(#+ |- |\d+\. |\^ )", "", ln)
            if ln != "---":
                out.append(plain_inline(ln))
        i += 1
    p._plain = re.sub(r"[ \t]+", " ", "\n".join(out))
    return p._plain


def headings_of(p: Page) -> List[str]:
    return [m.group(2).strip() for m in re.finditer(r"^(##|###) (.+)$", p.body, re.M)]


# ── search ───────────────────────────────────────────────────────────────────

@dataclass
class Hit:
    page: Page
    score: float
    snippet: str          # HTML, with <b> around matches
    terms: List[str]


class SearchIndex:
    def __init__(self, pages: Dict[str, Page]):
        self.rows = []
        for p in pages.values():
            body = page_plain(p)
            self.rows.append(dict(
                page=p, body=body,
                t=norm(p.title), k=norm(p.kw), h=norm(" ; ".join(headings_of(p))),
                s=norm(p.summary), b=norm(body), sec=norm(p.section.replace("/", " "))))

    @staticmethod
    def _word_hit(field_text: str, term: str) -> int:
        if not field_text:
            return 0
        if re.search(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])", field_text):
            return 2                      # whole word
        if re.search(r"(?<![a-z0-9])" + re.escape(term), field_text):
            return 1                      # word prefix
        return 0

    def _term_score(self, r, term: str) -> float:
        alts = [term] + SYNONYMS.get(term, [])
        best = 0.0
        for k, alt in enumerate(alts):
            a = norm(alt)
            w = 1.0 if k == 0 else 0.45
            sc = 0.0
            for fld, wt in (("t", 40), ("k", 22), ("h", 14), ("s", 7), ("sec", 4)):
                sc += wt * self._word_hit(r[fld], a) / 2.0 * (1 if self._word_hit(r[fld], a) else 0)
            n = r["b"].count(a)
            if n:
                sc += min(n, 6) * 1.6
            best = max(best, sc * w)
        return best

    def search(self, query: str, limit: int = 40) -> List[Hit]:
        q = norm(query)
        terms = [t for t in re.split(r"[\s,;]+", q) if t]
        if not terms:
            return []
        hits: List[Hit] = []
        for mode in ("and", "or"):
            for r in self.rows:
                scores = [self._term_score(r, t) for t in terms]
                if mode == "and" and not all(s > 0 for s in scores):
                    continue
                if mode == "or" and not any(s > 0 for s in scores):
                    continue
                tot = sum(scores) * (1.0 if mode == "and" else 0.5)
                # a title that contains the *whole* query is the best answer
                if q and q in r["t"]:
                    tot += 60
                hits.append(Hit(r["page"], tot, self._snippet(r, terms), terms))
            if hits:
                break
        hits.sort(key=lambda h: (-h.score, h.page.order))
        return hits[:limit]

    @staticmethod
    def _snippet(r, terms: List[str]) -> str:
        text = r["body"].replace("\n", " ")
        low = text.lower()
        pos = -1
        for t in terms:
            for v in variants(t):
                j = low.find(v)
                if j >= 0 and (pos < 0 or j < pos):
                    pos = j
        if pos < 0:
            return html.escape(r["page"].summary)
        a = max(0, pos - 55)
        b = min(len(text), pos + 95)
        frag = text[a:b]
        out = html.escape(frag)
        for t in terms:
            for v in variants(t):
                out = re.sub("(" + re.escape(html.escape(v)) + ")", r"<b>\1</b>", out,
                             flags=re.I)
        return ("… " if a > 0 else "") + out + (" …" if b < len(text) else "")
