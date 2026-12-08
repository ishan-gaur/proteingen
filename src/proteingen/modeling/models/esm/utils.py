from __future__ import annotations

import re
from functools import cache
from importlib.metadata import version
from typing import Any

import torch


@cache
def esm_version_tuple() -> tuple[int, int, int]:
    """Return the installed ``esm`` package version as ``(major, minor, patch)``."""
    version_text = version("esm")
    match = re.match(r"^(\d+)\.(\d+)\.(\d+)", version_text)
    assert match is not None, f"Could not parse esm version: {version_text}"
    major, minor, patch = match.groups()
    return int(major), int(minor), int(patch)


def transformer_stack_post_norm(transformer_output: Any) -> torch.Tensor:
    """Extract post-norm embeddings from ESM transformer stack output.

    ``esm==3.2.x`` returns ``(post_norm, pre_norm, hidden_states)``.
    Biohub ``esm>=3.3.0`` returns ``(post_norm, pre_norm, hidden_states, attentions)``.
    """
    if esm_version_tuple() >= (3, 3, 0):
        x_SPD, _, _, _ = transformer_output  # x_SPD [S, P, D] - post-norm embeddings
    else:
        x_SPD, _, _ = transformer_output  # x_SPD [S, P, D] - post-norm embeddings
    return x_SPD
