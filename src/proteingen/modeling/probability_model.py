"""Base class for models that produce log probability distributions."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import PreTrainedTokenizerBase
from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Optional, Any, Dict, TypedDict


class ProbabilityModel(nn.Module, ABC):
    """Base class for models that produce log probability distributions.

    Subclasses implement:
    1. ``preprocess_observations`` to turn conditioning variables input set
    through, e.g. set_condition into collated input tensors that match the
    forward function kwargs
    2. ``forward`` to return logits based on the conditioning information
    3. ``format_raw_to_logits``` to convert the forward output into something
    that can be safely softmaxxed in ``get_log_probs()``. ``format_raw_to_logits``
    typically includes output masking, coarse-graining classes, turning ensemble
    predictions into probabilities, etc.

    The default ``get_log_probs`` applies ``log_softmax`` along the last
    dimension, which is appropriate for class-valued models. Models with
    other output types (real-valued, ensemble, etc.) should override it.

    Checkpointing:
        Subclasses that support save/load implement ``_save_args()`` returning
        a JSON-serializable dict of constructor kwargs. The base class provides
        ``save(path)`` and ``from_checkpoint(path)`` that serialize/deserialize
        the constructor args and rebuild the object. Subclasses add their own
        state (weights, adapters, etc.) on top by overriding save/from_checkpoint
        and calling super().
    """

    ConditioningInputType: TypedDict
    RawOutputType: TypedDict

    def __init__(self, tokenizer: PreTrainedTokenizerBase):
        super().__init__()
        self.tokenizer = tokenizer
        self.temp = 1.0
        self.observations: Optional[ProbabilityModel.ConditioningInputType] = None

    @property
    def device(self):
        for tensor in self.parameters():
            return tensor.device
        for tensor in self.buffers():
            return tensor.device
        return torch.device("cpu")

    def preprocess_observations(
        self, observations: ProbabilityModel.ConditioningInputType
    ) -> Dict[str, Any]:
        """Transform raw observations into cached form.

        Called once when ``set_condition_()`` or ``conditioned_on()`` is
        invoked. Override for expensive operations (e.g. encoding structure)
        that should not be repeated every forward pass.

        Default: pass through.
        """
        return observations

    def collate_observations(
        self, x_B: torch.Tensor, observations: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Collate observations for input to the forward function.

        Default: tile each observation tensor to match batch size.
        Override when you need custom collation (e.g. only expanding
        certain keys, or handling non-tensor observations).
        """
        batch_size = x_B.size(0)
        return {
            k: v.unsqueeze(0).expand(batch_size, *v.shape)
            if isinstance(v, torch.Tensor) and v.dim() > 0
            else v
            for k, v in observations.items()
        }

    def set_condition_(self, observations: Dict[str, Any]):
        """Preprocess and cache observations in-place."""
        self.observations = self.preprocess_observations(observations)

    def set_condition(self, observations: Dict[str, Any]):
        """Preprocess and cache observations, returning self for chaining."""
        self.set_condition_(observations)
        return self

    @contextmanager
    def conditioned_on(self, observations: Dict[str, Any]):
        """Context manager that temporarily sets observations, reverting on exit."""
        pre_context_obs = self.observations
        try:
            yield self.set_condition(observations)
        finally:
            self.observations = pre_context_obs

    @abstractmethod
    def forward(self, x_B: torch.Tensor, **kwargs) -> Any:
        """Return logits from batched input."""

    @abstractmethod
    def format_raw_to_logits(
        self, raw_forward_output: Any, x_B: torch.Tensor, **kwargs
    ) -> torch.FloatTensor:
        """Convert raw forward output to logits suitable for log_softmax.

        Examples: output masking (generative models), coarse-graining classes,
        turning ensemble predictions into per-class logits, etc.
        """
        ...

    def set_temp_(self, temp: float):
        self.temp = temp

    def set_temp(self, temp: float):
        self.set_temp_(temp)
        return self

    @contextmanager
    def with_temp(self, temp: float):
        """Context manager to temporarily change the temperature."""
        pre_context_temp = self.temp
        try:
            yield self.set_temp(temp)
        finally:
            self.temp = pre_context_temp

    def get_log_probs(self, x_B: torch.Tensor, **kwargs) -> torch.Tensor:
        """Return log_softmax(logits / temp) for the batched input to forward."""
        # Collate observations against the same input that forward will receive.
        assert self.temp > 0, f"Temperature must be positive, got {self.temp}"
        if self.observations is not None:
            kwargs = self.collate_observations(x_B, self.observations) | kwargs
        raw_output = self.forward(x_B, **kwargs)
        logits = self.format_raw_to_logits(
            raw_output, x_B, **kwargs
        )  # [..., C] logits for the output classes
        return F.log_softmax(logits / self.temp, dim=-1)

    # ── Checkpointing ────────────────────────────────────────────────────

    def _save_args(self) -> dict:
        """Return constructor kwargs as a JSON-serializable dict.

        Override in subclasses that support checkpointing. The dict must
        contain everything needed to reconstruct the object via ``cls(**args)``.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement _save_args() for checkpointing"
        )

    def save(self, path: str | Path) -> None:
        """Save model to a directory. Writes config.json with constructor args.

        Subclasses override to add their own state (weights, adapters, etc.)
        and should call ``super().save(path)`` first.
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "config.json", "w") as f:
            json.dump(self._save_args(), f, indent=2)

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> "ProbabilityModel":
        """Load model from a directory. Reads config.json and calls ``cls(**args)``.

        Subclasses override to load additional state (weights, adapters, etc.)
        and should call ``super().from_checkpoint(path)`` to get the base object.
        """
        path = Path(path)
        with open(path / "config.json") as f:
            config = json.load(f)
        return cls(**config)


class SimplexValuedProbabilityModel(ProbabilityModel):
    """Probability model that takes one-hot encoded sequences (simplex-valued) as input

    S: sequences, P: positions, T: input tokens, K: native forward features.
    A named alphabet can be reordered or omit tokens with zero mass.
    """

    def token_ohe_basis(self) -> torch.FloatTensor:
        """Return token-id → OHE feature matrix (T, K).

        Default is identity: each token id maps to its one-hot basis vector.
        Override when token ids should map to a reduced OHE space (e.g. an
        explicit mask token represented as an all-zero feature vector).
        """
        vocab_size = self.tokenizer.vocab_size
        return torch.eye(vocab_size, dtype=torch.float32)

    def tokens_to_ohe(self, seq_SP: torch.LongTensor) -> torch.FloatTensor:
        """Map token IDs to model OHE features using ``token_ohe_basis``."""
        basis_TK = self.token_ohe_basis().to(
            seq_SP.device
        )  # [T, K] native token features
        return basis_TK[seq_SP.long()]

    def get_log_probs(
        self,
        inputs: str | list[str] | torch.Tensor,
        *,
        token_to_column: dict[str, int] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Return log probabilities given strings, native IDs, or per-position token distributions.

        For distributions, token_to_column maps each token name to its column
        in the input tensor. Omit it when columns follow the native vocabulary.
        """
        if isinstance(inputs, (str, list)): # input is a list of strings
            sequences = [inputs] if isinstance(inputs, str) else inputs
            inputs = self.tokenizer(sequences, padding=True, return_tensors="pt")[
                "input_ids"
            ].to(self.device)  # [S, P] native token IDs
        if inputs.ndim == 2 and inputs.dtype == torch.long: # input is a tensor of tokenized inputs
            if token_to_column is not None:
                raise ValueError("Token IDs already use the model's tokenizer")
            return super().get_log_probs(self.tokens_to_ohe(inputs), **kwargs)

        # Finally, the input is an OHE matrix (from a potentially different basis)
        # Validate the input distribution before projecting it into model features.
        token_probs = inputs
        if token_to_column is None:
            token_to_column = self.tokenizer.vocab
        if token_probs.ndim != 3:
            raise ValueError(
                "Expected token probabilities shaped [batch, position, token]"
            )
        named_columns = sorted(token_to_column.values())
        expected_columns = list(range(token_probs.shape[-1]))
        if not named_columns or named_columns != expected_columns:
            raise ValueError(
                "token_to_column must name every input column exactly once"
            )
        mass = token_probs.sum(-1)  # [S, P] probability mass per position
        if (token_probs < 0).any() or not torch.allclose(
            mass, torch.ones_like(mass), atol=1e-6
        ):
            raise ValueError("Token probabilities must be nonnegative and sum to one")

        vocabulary = self.tokenizer.vocab
        unknown = token_to_column.keys() - vocabulary.keys()
        if unknown:
            raise ValueError(f"Unsupported input tokens: {sorted(unknown)}")

        # construct a matrix to permute (or select a subset and permute) the OHE of
        # the input into the expected basis for the model
        tokens = sorted(token_to_column, key=token_to_column.__getitem__)
        native_ids = torch.tensor(
            [vocabulary[token] for token in tokens], device=token_probs.device
        )  # [T] native token ID for each incoming probability column
        basis = self.tokens_to_ohe(native_ids)  # [T, K] features in source order
        features = token_probs.to(basis.dtype) @ basis  # [S, P, K] expected features
        return super().get_log_probs(features, **kwargs)
