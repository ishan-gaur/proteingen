"""Exact LOCK Gaussian process and ProteinGen predictive model."""

from .predictor import LOCKGP
from .tokenizer import LOCKGPTokenizer

__all__ = ["LOCKGP", "LOCKGPTokenizer"]
