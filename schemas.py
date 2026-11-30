"""Compatibility shim. Shared types live in module_A_tooling/schemas.py (DESIGN.md Section 3);
paper types live in module_B_literature_kg/interface.py. Both are re-exported here so
`from schemas import X` keeps working. Do not define types in this file.
"""
from module_A_tooling.schemas import *  # noqa: F401,F403
from module_B_literature_kg.interface import Conflict, KBHandle, PaperMeta, PaperReview  # noqa: F401
