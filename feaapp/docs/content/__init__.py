"""Documentation content. Importing this package registers every page (order = import order)."""
from . import c_start, c_model, c_physics, c_post, c_script, c_ref  # noqa: F401


def _build_index():
    """Alphabetical index generated from page titles and ## headings."""
    import re
    from ..model import PAGES, headings_of
    from ..markup import slug
    entries = []
    for p in PAGES.values():
        if p.id == "index":
            continue
        entries.append((p.title, f"[[{p.id}]]"))
        seen = {}
        for h in re.findall(r"^## (.+)$", p.body, re.M):
            a = slug(h); seen[a] = seen.get(a, 0) + 1
            if seen[a] > 1:
                a += f"-{seen[a]}"
            plain = re.sub(r"[`*$]", "", h)
            entries.append((plain, f"[[{p.id}#{a}|{plain}]] — {p.title}"))
    entries.sort(key=lambda e: e[0].lower())
    out, cur = [], None
    for name, link in entries:
        L = name[0].upper() if name[0].isalpha() else "#"
        if L != cur:
            cur = L
            out.append(f"\n## {L}\n")
        out.append(f"- {link}")
    PAGES["index"].body = "\n".join(out)


_build_index()
