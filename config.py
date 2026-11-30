"""Compatibility shim. Every setting lives in module_A_tooling/config.py (DESIGN.md Section 2).

`from config import NAME` keeps working; edit the values in module_A_tooling/config.py only.
"""
from module_A_tooling.config import *  # noqa: F401,F403
