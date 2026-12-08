"""Compatibility imports for the original LOCK-GP package path."""

import sys
from importlib import import_module

from ..supervised.lock_gp import LOCKGP, LOCKGPTokenizer

__all__ = ["LOCKGP", "LOCKGPTokenizer"]

for name in ("blosum50", "exact_gp", "lock_kernel", "predictor", "tokenizer", "utils"):
    module = import_module(f"..supervised.lock_gp.{name}", __package__)
    globals()[name] = module
    sys.modules[f"{__name__}.{name}"] = module
