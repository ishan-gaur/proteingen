from typing import Sequence

import torch
from torch import nn


class OneHotFeatureProjection(nn.Module):
    """Frozen projection from full-sequence OHE to selected flat OHE features.

    The selected features are specified as parallel ``feature_positions`` and
    ``feature_token_ids`` arrays. Output feature ``f`` is
    ``ohe_seq[:, feature_positions[f], feature_token_ids[f]]``.

    This is useful when a predictive model should only operate on a subset of
    positions and token states, while still accepting full-sequence OHE inputs
    from the standard ``PredictiveModel`` pipeline.

    Tensor Dimension Labels:
        S: batch (sample) index
        P: position in sequence
        T: token dimension (one-hot / vocab size)
        F: selected flattened feature index
    """

    def __init__(
        self,
        sequence_length: int,
        vocab_size: int,
        feature_positions: torch.Tensor | Sequence[int],
        feature_token_ids: torch.Tensor | Sequence[int],
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.sequence_length = int(sequence_length)
        self.vocab_size = int(vocab_size)
        if self.sequence_length <= 0:
            raise ValueError("sequence_length must be positive.")
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive.")

        positions = torch.as_tensor(feature_positions, dtype=torch.long)
        token_ids = torch.as_tensor(feature_token_ids, dtype=torch.long)
        if positions.ndim != 1 or token_ids.ndim != 1:
            raise ValueError("feature_positions and feature_token_ids must be 1D.")
        if positions.numel() != token_ids.numel():
            raise ValueError(
                "feature_positions and feature_token_ids must have the same length."
            )
        if positions.numel() == 0:
            raise ValueError("At least one selected feature is required.")
        if positions.min() < 0 or positions.max() >= self.sequence_length:
            raise ValueError("feature_positions contains an out-of-range position.")
        if token_ids.min() < 0 or token_ids.max() >= self.vocab_size:
            raise ValueError("feature_token_ids contains an out-of-range token id.")

        flat_indices = positions * self.vocab_size + token_ids
        if flat_indices.unique().numel() != flat_indices.numel():
            raise ValueError("Selected position/token features must be unique.")
        projection = torch.zeros(
            self.sequence_length * self.vocab_size,
            positions.numel(),
            dtype=dtype,
        )
        projection[flat_indices, torch.arange(positions.numel())] = 1.0

        self.register_buffer("feature_positions", positions)
        self.register_buffer("feature_token_ids", token_ids)
        self.register_buffer("projection", projection)

    @classmethod
    def from_positions(
        cls,
        sequence_length: int,
        vocab_size: int,
        positions: torch.Tensor | Sequence[int],
        token_ids: torch.Tensor | Sequence[int] | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> "OneHotFeatureProjection":
        """Build a position-major projection over all requested token states.

        If ``token_ids`` is ``None``, every token id ``0..vocab_size-1`` is
        selected for each position. Output order is position-major: all token
        states for the first position, then all states for the second, etc.
        """
        positions_tensor = torch.as_tensor(positions, dtype=torch.long)
        if positions_tensor.ndim != 1:
            raise ValueError("positions must be 1D.")
        if token_ids is None:
            token_ids_tensor = torch.arange(vocab_size, dtype=torch.long)
        else:
            token_ids_tensor = torch.as_tensor(token_ids, dtype=torch.long)
            if token_ids_tensor.ndim != 1:
                raise ValueError("token_ids must be 1D.")

        feature_positions = positions_tensor.repeat_interleave(token_ids_tensor.numel())
        feature_token_ids = token_ids_tensor.repeat(positions_tensor.numel())
        return cls(
            sequence_length=sequence_length,
            vocab_size=vocab_size,
            feature_positions=feature_positions,
            feature_token_ids=feature_token_ids,
            dtype=dtype,
        )

    @property
    def n_features(self) -> int:
        return int(self.projection.shape[1])

    def forward(self, ohe_seq_SPT: torch.FloatTensor) -> torch.FloatTensor:
        if ohe_seq_SPT.ndim != 3:
            raise ValueError(
                f"Expected OHE input with shape (S, P, T), got {tuple(ohe_seq_SPT.shape)}."
            )
        if ohe_seq_SPT.shape[1:] != (self.sequence_length, self.vocab_size):
            raise ValueError(
                "Expected OHE input trailing shape "
                f"{(self.sequence_length, self.vocab_size)}, "
                f"got {tuple(ohe_seq_SPT.shape[1:])}."
            )

        x_SPxT = ohe_seq_SPT.reshape(ohe_seq_SPT.size(0), -1)
        projection = self.projection.to(
            device=ohe_seq_SPT.device,
            dtype=ohe_seq_SPT.dtype,
        )
        return x_SPxT @ projection
