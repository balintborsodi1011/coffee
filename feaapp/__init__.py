"""feaapp — COFFEE (Computational Framework for Finite Element Engineers) package."""

__version__ = "1.0.1"

from .app_globals import C, SS
from .data_model import (logger, param_store, ledger, named_sel_store,
                          mat_store, mat_assign_store, study_store,
                          UNIT_CATEGORIES)
from .kernel import kernel
from .settings import app_settings