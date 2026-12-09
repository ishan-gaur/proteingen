"""Particle guidance for any tensor-valued proposal and sequence log likelihood."""

from collections.abc import Callable
from typing import TypedDict

import torch


class ParticleSample(TypedDict):
    samples: torch.Tensor  # [B, ...] - one selected sample per input
    particles: torch.Tensor  # [B, K, ...] - final proposals before resampling
    log_weights: torch.Tensor  # [B, K] - normalized final importance weights
    indices: torch.Tensor  # [B] - selected particle within each input group


def bayes_reweight(
    log_likelihood: torch.Tensor, log_weights: torch.Tensor | None = None
) -> torch.Tensor:
    """Return normalized log weights along the last (particle) dimension.

    Computes w' ∝ w × likelihood. Likelihoods may be unnormalized: an additive
    log constant shared by a particle group cancels. Zero likelihood (-inf) is
    allowed, but each group must have at least one particle with positive mass.
    NaN and +inf are invalid. Computation stays in log space until resampling.
    """
    if log_likelihood.ndim == 0 or log_likelihood.shape[-1] == 0:
        raise ValueError("Expected a nonempty particle dimension")
    if log_weights is not None and log_weights.shape != log_likelihood.shape:
        raise ValueError("Weights and likelihoods must have the same shape")
    posterior = log_likelihood.double().log_softmax(
        -1
    )  # [..., K] - remove common offset
    if log_weights is not None:
        posterior = posterior + log_weights.double().log_softmax(
            -1
        )  # [..., K] - Bayes update
    normalized = posterior.log_softmax(
        -1
    )  # [..., K] - subtract max before normalization
    if torch.isnan(normalized).any():
        raise ValueError("Each particle group needs finite, nonzero total mass")
    return normalized


@torch.no_grad()
def sample_particles(
    propose: Callable[[torch.Tensor], torch.Tensor],
    log_likelihood: Callable[[torch.Tensor], torch.Tensor],
    initial: torch.Tensor,
    *,
    n_particles: int,
    n_steps: int = 1,
) -> ParticleSample:
    """Propagate and Bayes-resample independent particle groups for each input.

    B: inputs, K: particles per input, S=B*K: flattened proposal batch.
    ``propose`` takes [S, ...] states and samples a prior transition, preserving
    shape and device. It can wrap any generative model/sampler. ``log_likelihood``
    returns [S] log scores, e.g. predictor.get_log_probs (with compatible tokens).

    With n_steps=1, propose completes each input and only completed sequences
    need a predictor. With multiple steps, the predictor must also score partial
    states. Bootstrap resampling uses L(new)/L(old), targeting the proposal path
    distribution times the CURRENT likelihood, rather than a product of all
    intermediate likelihoods. The first update uses L(new); inputs are fixed.
    Intermediate scores must retain support for desired final paths. Include
    any history required by transitions/scoring in the tensor state.

    Proposals define the prior: using an already-guided proposal changes that
    prior. To target a different prior, the supplied score must include its
    prior/proposal density ratio. This sampler cannot infer that correction.
    Finite-particle resampling approximates the posterior; it is not exact.
    Uses PyTorch's RNG (torch.manual_seed controls reproducibility).
    """
    if n_particles < 1 or n_steps < 1 or initial.ndim < 2 or len(initial) == 0:
        raise ValueError("Need a nonempty state batch and positive particles/steps")
    batch = len(initial)
    particles = initial.repeat_interleave(n_particles, dim=0)  # [S, ...] - prior states
    previous = torch.zeros(
        batch, n_particles, device=initial.device, dtype=torch.float64
    )  # [B, K] - previous log likelihood
    rows = torch.arange(batch, device=initial.device)  # [B] - independent groups
    for step in range(n_steps):
        proposed = propose(particles)  # [S, ...] - new prior states
        if proposed.shape != particles.shape or proposed.device != initial.device:
            raise ValueError("Proposal must preserve state shape and device")
        scores = log_likelihood(proposed)  # [S] - new log likelihood
        if scores.shape != (batch * n_particles,) or scores.device != initial.device:
            raise ValueError(
                "Log likelihood must return one score per state on its device"
            )
        scores = (
            scores.double().reshape(batch, n_particles).log_softmax(-1)
        )  # [B, K] - remove group constants before taking likelihood ratios
        weights = bayes_reweight(scores - previous)  # [B, K] - incremental log weights
        grouped = proposed.reshape(
            batch, n_particles, *initial.shape[1:]
        )  # [B, K, ...]
        count = 1 if step == n_steps - 1 else n_particles
        ancestors = torch.multinomial(
            weights.exp(), count, replacement=True
        )  # [B, count] - resampling within groups
        selected = grouped[
            rows[:, None], ancestors
        ]  # [B, count, ...] - resampled states
        if step < n_steps - 1:
            particles = selected.flatten(0, 1)  # [S, ...] - next particle population
            previous = scores.gather(
                1, ancestors
            )  # [B, K] - carry likelihood with ancestry
    return {
        "samples": selected[:, 0],
        "particles": grouped,
        "log_weights": weights,
        "indices": ancestors[:, 0],
    }
