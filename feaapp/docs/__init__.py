"""COFFEE documentation (Help ▸ Documentation, F2)."""
from .model import PAGES
from . import content  # noqa: F401  (registers all pages)
from .viewer import DocumentationWindow

_TREE_KEY_TO_PAGE = {
    "params": "parameters", "geo_point": "geo-point", "geo_line": "geo-line", "geo_circle": "geo-circle",
    "geo_ellipse": "geo-ellipse", "geo_surface": "geo-surface", "geo_disk": "geo-disk",
    "geo_rect": "geo-rectangle", "geo_union": "geo-boolean", "geo_intersect": "geo-boolean",
    "geo_difference": "geo-boolean", "geo_fragment": "geo-boolean", "geo_translate": "geo-transform",
    "geo_rotate": "geo-transform", "geo_dilate": "geo-transform", "geo_rebuild": "geo-rebuild",
    "named_sel": "named-selections", "mat_model": "mat-model", "mat_assign": "mat-assign",
    "meshing": "meshing", "elem_settings": "elem-settings", "physics": "studies",
    "action_solve": "solve", "action_postproc": "post-overview",
}
_STUDY_PAGE = {("Solid Mechanics", "Stationary"): "solid-stationary",
               ("Solid Mechanics", "Transient"): "solid-transient",
               ("Heat Transfer", "Stationary"): "heat-stationary",
               ("Heat Transfer", "Transient"): "heat-transient"}


def page_for_tree_key(key, study_store=None):
    """Documentation page id for a navigator tree key (None -> home)."""
    if not key:
        return "home"
    if key.startswith("study_") and study_store is not None:
        try:
            sid = int(key.split("_")[1])
            for s in study_store.all():
                if s.id == sid:
                    return _STUDY_PAGE.get((s.physics, s.time_type), "studies")
        except (ValueError, IndexError):
            pass
        return "studies"
    if key.startswith("pp_"):
        return "post-overview"
    return _TREE_KEY_TO_PAGE.get(key, "home")
