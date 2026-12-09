import torch
from collections.abc import Mapping
from typing import Any, overload
from abc import ABC, abstractmethod
from contextlib import contextmanager
from .generative_modeling import GenerativeModel
from .probability_model import ProbabilityModel, SimplexValuedProbabilityModel
from transformers import PreTrainedTokenizerBase


class PredictiveModel(ProbabilityModel, ABC):
    """Base class for predictive models used in guidance.

    Predictive models answer: "what is log p(target_event | sequence)?"

    The target event is set via ``set_target_()`` or the ``with_target()`` context
    manager. ``forward()`` returns raw predictions (class logits, regression
    values, etc.). ``format_raw_to_logits()`` converts those to binary logits
    ``(B, 2)``: ``[false_logit, true_logit]``. The inherited
    ``ProbabilityModel.get_log_probs`` applies temperature-scaled log_softmax,
    and this class's override takes ``[:, 1]`` to return the scalar
    log p(target=True | x).

    Pipeline::

        get_log_probs(features) — receives the same features as forward
            ↓
        forward(ohe_seq) → raw output (class logits, regression value, ...)
            ↓
        format_raw_to_logits(raw) → (B, 2) binary logits [false, true]
            ↓
        ProbabilityModel.get_log_probs: log_softmax(logits / temp) → (B, 2)
            ↓
        PredictiveModel.get_log_probs: [:, 1] → (B,) log p(target | x)

    For TAG guidance, use ``grad_log_prob(seq_SP)`` which runs the pipeline,
    backprops, and returns gradients w.r.t. the model's OHE feature space.
    """

    # Hard-input predictors use the same token encoding for predict() and TAG.
    token_ohe_basis = SimplexValuedProbabilityModel.token_ohe_basis
    tokens_to_ohe = SimplexValuedProbabilityModel.tokens_to_ohe

    def __init__(self, tokenizer: PreTrainedTokenizerBase):
        super().__init__(tokenizer=tokenizer)
        self.target = None

    def set_target_(self, target):
        """Set the target event in-place."""
        self.target = target

    def set_target(self, target):
        """Set the target event, returning self for chaining."""
        self.set_target_(target)
        return self

    @contextmanager
    def with_target(self, target_spec):
        """Context manager: temporarily set target, revert on exit."""
        old = self.target
        self.set_target_(target_spec)
        try:
            yield self
        finally:
            self.target = old

    def forward(self, ohe_seq_SPT: torch.FloatTensor, **kwargs) -> Any:
        """Forward pass to produce raw predictions. To be implemented by subclasses. Must take OHE as input.
        OHE dimension is defined by ``tokens_to_ohe`` / ``token_ohe_basis``."""
        ...

    # TODO[pi] The relationship between target and format_raw_to_logits is not
    # obvious from the interface. A user subclassing OneHotMLP has to just *know*
    # that self.target exists, what type it should be, and that they need to use
    # it inside format_raw_to_logits. The binary logit functions help but still
    # require the user to pass self.target manually. Consider ways to make this
    # more discoverable — e.g. requiring subclasses to declare expected target
    # type, or having format_raw_to_logits receive target as an explicit argument
    # instead of reading it off self.
    @abstractmethod
    def format_raw_to_logits(
        self, raw_output: Any, seq_SPT: torch.FloatTensor, **kwargs
    ) -> torch.FloatTensor:
        """Convert raw predictions → binary logits (B, 2): [false_logit, true_logit].

        Uses ``self.target`` to determine what event is being evaluated.
        The parent's ``get_log_probs`` applies ``log_softmax(logits / temp)``
        on top.
        """
        ...

    def get_log_probs(self, features: torch.Tensor, **kwargs) -> torch.Tensor:
        """Return log p(target event | input) for each sequence."""
        assert self.target is not None, "Target not set. Call set_target_() or use with_target()."
        log_probs_B2 = super().get_log_probs(
            features, **kwargs
        )  # [S, 2] log probabilities of the false and true outcomes
        assert log_probs_B2.shape[1] == 2, (
            f"Expected binary logits (B, 2) from format_raw_to_logits, got shape {log_probs_B2.shape}"
        )
        return log_probs_B2[:, 1]  # (B,)

    def predict(self, seq_SP: torch.LongTensor) -> Any:
        """Get raw model predictions from token IDs.

        Creates OHE and calls forward — returns whatever forward returns
        (scalar predictions, class logits, etc.) without binary logit
        conversion. For example, a regression loss uses these predictions directly.
        """
        ohe = self.tokens_to_ohe(seq_SP).float()
        return self.forward(ohe)

    def grad_log_prob(self, seq_SP: torch.LongTensor) -> torch.FloatTensor:
        """Return gradient of log p(target | x) w.r.t. model OHE features.

        """
        with torch.enable_grad():
            features = self.tokens_to_ohe(seq_SP).detach().requires_grad_()  # [S, P, K]
            assert self.target is not None, (
                "Target not set. Call set_target_() or use with_target()."
            )
            target_log_prob = super().get_log_probs(features)[
                :, 1
            ]  # [S] target log probabilities
            return torch.autograd.grad(target_log_prob.sum(), features)[0]


class SimplexValuedPredictiveModel(SimplexValuedProbabilityModel, PredictiveModel):
    """Predictive model whose forward accepts expected token features."""


def predictor_input_from_token_ids(
    predictor: PredictiveModel,
    token_ids: torch.Tensor,
    source_vocabulary: dict[str, int],
) -> torch.Tensor:
    """Encode discrete sampler IDs for a predictor on the same sequence positions."""
    vocabulary = predictor.tokenizer.vocab
    if vocabulary != source_vocabulary:
        # Translate only observed IDs. Tokenizers can have different special tokens.
        source_tokens = {
            token_id: token for token, token_id in source_vocabulary.items()
        }
        used_ids, positions = torch.unique(
            token_ids, return_inverse=True
        )  # [U], [S, P] used source IDs
        tokens = [source_tokens[token_id] for token_id in used_ids.tolist()]
        unknown = set(tokens) - vocabulary.keys()
        if unknown:
            raise ValueError(f"Unsupported input tokens: {sorted(unknown)}")
        translated_ids = torch.tensor(
            [vocabulary[token] for token in tokens], device=token_ids.device
        )  # [U]
        token_ids = translated_ids[positions]  # [S, P] predictor tokenizer IDs
    if isinstance(predictor, SimplexValuedPredictiveModel):
        return token_ids
    return predictor.tokens_to_ohe(token_ids)


class IndependentTargets(PredictiveModel):
    """Joint event for named predictors on aligned sequence positions.

    A target dictionary selects the events to include and their thresholds.
    Each predictor receives the named token probabilities and applies its own encoding.
    Ordinary token IDs use the first predictor's tokenizer.
    S: sequences, P: aligned positions, T: tokens, K: predictor features.
    """

    @overload
    def __new__(
        cls, predictors: Mapping[str, SimplexValuedPredictiveModel]
    ) -> "_SimplexValuedIndependentTargets": ...

    @overload
    def __new__(
        cls, predictors: Mapping[str, PredictiveModel]
    ) -> "IndependentTargets": ...

    def __new__(
        cls, predictors: Mapping[str, PredictiveModel] | None = None
    ) -> "IndependentTargets":
        if (
            cls is IndependentTargets
            and predictors
            and all(
                isinstance(predictor, SimplexValuedPredictiveModel)
                for predictor in predictors.values()
            )
        ):
            return super().__new__(_SimplexValuedIndependentTargets)
        return super().__new__(cls)

    def __init__(self, predictors: Mapping[str, PredictiveModel]) -> None:
        if not predictors:
            raise ValueError("Supply at least one predictor")
        tokenizer = next(iter(predictors.values())).tokenizer
        super().__init__(tokenizer)
        self.predictors = torch.nn.ModuleDict(predictors)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return the joint target-event log probability given a sequence in the first child's vocabulary."""
        if inputs.ndim == 2 and inputs.dtype == torch.long:
            token_ids = inputs  # [S, P] native token IDs
        else:
            is_binary = ((inputs == 0) | (inputs == 1)).all()
            if inputs.ndim != 3 or not is_binary or not (inputs.sum(-1) == 1).all():
                raise ValueError(
                    "Expected native IDs or one-hot rows for a discrete joint predictor"
                )
            token_ids = inputs.long().argmax(-1)  # [S, P] native token IDs

        event_log_probs = []
        for name, target in self.target.items():
            predictor = self.predictors[name]
            features = predictor_input_from_token_ids(
                predictor, token_ids, self.tokenizer.vocab
            )
            with predictor.with_target(target):
                event_log_probs.append(predictor.get_log_probs(features))
        return torch.stack(event_log_probs).sum(0)

    def format_raw_to_logits(
        self, log_joint: torch.Tensor, seq_SPT: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        return torch.stack([torch.log(-torch.expm1(log_joint)), log_joint], dim=-1)


class _SimplexValuedIndependentTargets(IndependentTargets, SimplexValuedPredictiveModel):
    """An independent joint event whose children all accept soft inputs."""

    def get_log_probs(
        self,
        inputs: str | list[str] | torch.Tensor,
        *,
        token_to_column: dict[str, int] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if token_to_column is None:
            return super().get_log_probs(inputs, **kwargs)
        # The children own the conversion. Preserve source columns through forward.
        return PredictiveModel.get_log_probs(
            self, inputs, token_to_column=token_to_column, **kwargs
        )

    def forward(
        self, token_probs: torch.Tensor, token_to_column: dict[str, int] | None = None
    ) -> torch.Tensor:
        columns = self.tokenizer.vocab if token_to_column is None else token_to_column
        event_log_probs = []
        for name, target in self.target.items():
            predictor = self.predictors[name]
            with predictor.with_target(target):
                event_log_probs.append(
                    predictor.get_log_probs(token_probs, token_to_column=columns)
                )
        return torch.stack(event_log_probs).sum(0)


class MeanFieldEstimator(PredictiveModel):
    """Evaluate an OHE predictor at the expected features of masked residues.

    Generator and predictor must represent residues at the same positions.
    Token IDs and predictor feature dimensions may differ. Tokens outside
    the residue alphabet are treated as masked, including DEG candidates.
    S: sequences, P: positions, T: generator tokens, A: residues, K: features.
    """

    def __init__(
        self,
        generator: GenerativeModel,
        predictor: SimplexValuedPredictiveModel,
        *,
        marginal_temperature: float,
        residues: str = "ACDEFGHIKLMNPQRSTVWY",
    ) -> None:
        if not isinstance(predictor, SimplexValuedPredictiveModel):
            raise ValueError("MeanFieldEstimator requires a soft-input predictor")
        super().__init__(generator.tokenizer)
        self.generator = generator
        self.predictor = predictor
        self.marginal_temperature = marginal_temperature
        self.token_to_column = {aa: i for i, aa in enumerate(residues)}
        self.register_buffer(
            "residue_ids",
            torch.tensor([generator.tokenizer.vocab[aa] for aa in residues]),
        )
        self.register_buffer(
            "output_ids",
            torch.tensor([generator.output_token_to_column[aa] for aa in residues]),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        ohe = (
            self.tokens_to_ohe(inputs) if inputs.ndim == 2 else inputs
        )  # [S, P, T] generator features
        residues = ohe.index_select(-1, self.residue_ids)  # [S, P, A] observed residues
        masked = residues.sum(-1) == 0  # [S, P] unspecified positions
        if masked.any():
            if ((ohe != 0) & (ohe != 1)).any():
                raise ValueError(
                    "Estimating masked residues requires a discrete generator context"
                )
            tokens = ohe.argmax(-1).masked_fill(
                masked, self.tokenizer.mask_token_id
            )  # [S, P] valid generator token IDs
            with self.generator.with_temp(self.marginal_temperature):
                log_probs = self.generator.get_log_probs(
                    tokens
                )  # [S, P, T] generator log probabilities
            marginals = log_probs.index_select(-1, self.output_ids).softmax(
                -1
            )  # [S, P, A] conditional on a residue
            residues = torch.where(
                masked.unsqueeze(-1), marginals.to(residues), residues
            )  # [S, P, A] residue distributions
        with self.predictor.with_target(self.target):
            return self.predictor.get_log_probs(
                residues, token_to_column=self.token_to_column
            )

    def format_raw_to_logits(
        self, log_event: torch.Tensor, seq_SPT: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        return torch.stack([torch.log(-torch.expm1(log_event)), log_event], dim=-1)


# ── Binary logit conversion functions ────────────────────────────────────────
#
# Use these in your format_raw_to_logits implementation to convert raw model
# output into the (B, 2) binary logits [false_logit, true_logit] that the
# PredictiveModel pipeline expects.


def categorical_binary_logits(
    logits_BC: torch.FloatTensor, target_class: int
) -> torch.FloatTensor:
    """Multi-class logits (B, C) → binary logits (B, 2) for a target class.

    true_logit = logits[:, target_class]
    false_logit = logsumexp(logits for non-target classes)
    """
    target_logit_B = logits_BC[:, target_class]
    C = logits_BC.shape[-1]
    mask = torch.ones(C, dtype=torch.bool, device=logits_BC.device)
    mask[target_class] = False
    false_logit_B = torch.logsumexp(logits_BC[:, mask], dim=-1)
    return torch.stack([false_logit_B, target_logit_B], dim=-1)  # (B, 2)


def binary_logits(logit_B: torch.FloatTensor, target: bool = True) -> torch.FloatTensor:
    """Single logit → binary logits (B, 2) via sigmoid(x) = softmax([0, x])[1].

    If target is False, swaps the logits so [:, 1] gives P(negative).
    """
    logit_B = logit_B.reshape(-1)
    zero_B = torch.zeros_like(logit_B)
    if target:
        return torch.stack([zero_B, logit_B], dim=-1)  # (B, 2)
    else:
        return torch.stack([logit_B, zero_B], dim=-1)  # (B, 2)


def point_estimate_binary_logits(
    pred_B: torch.FloatTensor, threshold: float, k: float = 100.0
) -> torch.FloatTensor:
    """Scalar prediction → binary logits (B, 2) via steep sigmoid.

    sigmoid(k * (pred - threshold)) approximates a step function.
    Gradients unstable through the threshold though — use DEG, not TAG.
    """
    pred_B = pred_B.reshape(-1)
    logit_B = k * (pred_B - threshold)
    zero_B = torch.zeros_like(logit_B)
    return torch.stack([zero_B, logit_B], dim=-1)  # (B, 2)


def gaussian_binary_logits(
    mu_B: torch.FloatTensor, log_var_B: torch.FloatTensor, threshold: float
) -> torch.FloatTensor:
    """Gaussian (mean, log_var) → binary logits (B, 2) via CDF log-odds.

    P(Y > threshold) = Phi((mu - threshold) / sigma).
    If you want P(Y < threshold) for your application, just swap the order of the logits in your
    format_raw_to_logits implementation.
    Differentiable through both mean and variance — works with TAG.
    """
    sigma_B = (log_var_B / 2).exp()
    z_B = (threshold - mu_B) / sigma_B
    log_p_above = torch.special.log_ndtr(-z_B)
    log_p_below = torch.special.log_ndtr(z_B)
    return torch.stack([log_p_below, log_p_above], dim=-1)  # (B, 2)


# Preserve the historical predictor imports.
from .models.supervised import (  # noqa: E402
    LinearProbe as LinearProbe,
    OneHotMLP as OneHotMLP,
    PairwiseLinearModel as PairwiseLinearModel,
    pca_embed_init as pca_embed_init,
    EmbeddingMLP as EmbeddingMLP,
    OneHotFeatureProjection as OneHotFeatureProjection,
)
