"""Exact LOCK-GP with ProteinGen prediction and guidance interfaces."""

from pathlib import Path

import gpytorch
import torch
from botorch.fit import fit_gpytorch_mll

from ..one_hot_feature_projection import OneHotFeatureProjection
from ....predictive_modeling import (
    SimplexValuedPredictiveModel,
    gaussian_binary_logits,
)
from .exact_gp import ExactGPModel
from .lock_kernel import build_lock_kernel
from .tokenizer import LOCKGPTokenizer


class LOCKGP(SimplexValuedPredictiveModel):
    """GP over selected positions of aligned sequences, scoring P(y > threshold).

    S: sequences, P: full sequence positions, A: alphabet, D: selected OHE features.
    Targets are standardized for fitting; predictions use the original units.
    """

    def __init__(self, sequence_length: int, positions: list[int]) -> None:
        super().__init__(tokenizer=LOCKGPTokenizer())
        self.include_observation_noise = True
        self.positions = positions
        self.features = OneHotFeatureProjection.from_positions(
            sequence_length, self.tokenizer.vocab_size, positions
        )
        self.gp = ExactGPModel(
            None, None, build_lock_kernel(len(positions), self.tokenizer.alphabet)
        ).double()
        self.register_buffer("target_mean", torch.tensor(0.0, dtype=torch.float64))
        self.register_buffer("target_std", torch.tensor(1.0, dtype=torch.float64))

    def fit(
        self, input_ids: torch.Tensor, labels: torch.Tensor, maxiter: int = 2000
    ) -> "LOCKGP":
        """Fit the exact marginal likelihood from a clean ProteinDataset batch."""
        x_SD = self.features(self.tokens_to_ohe(input_ids)).to(
            self.target_mean
        )  # [S, D] - GP inputs
        y_S = labels.to(self.target_mean)  # [S] - observed labels
        self.target_mean.copy_(y_S.mean())
        self.target_std.copy_(y_S.std())
        if not torch.isfinite(self.target_std) or self.target_std <= 0:
            raise ValueError(
                "Training labels must have positive sample standard deviation"
            )
        y_S = (y_S - self.target_mean) / self.target_std  # [S] - standardized labels
        self.gp.set_train_data(x_SD, y_S, strict=False)
        self.train()
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.gp.likelihood, self.gp)
        with gpytorch.settings.max_cholesky_size(10000):
            fit_gpytorch_mll(
                mll,
                optimizer_kwargs={
                    "options": {"maxiter": maxiter, "ftol": 1e-10, "gtol": 1e-6}
                },
            )
        self.eval()
        return self

    def forward(
        self, ohe_SPA: torch.Tensor, *, include_observation_noise: bool | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return posterior mean and log variance in the training labels' units.

        Include observation noise to predict a new measurement. Exclude it
        to predict the underlying sequence property. By default use the
        inference setting selected when loading the model (True for new models).
        """
        if include_observation_noise is None:
            include_observation_noise = self.include_observation_noise
        if self.gp.train_inputs is None:
            raise RuntimeError("Fit or load the GP before prediction")
        x_SD = self.features(ohe_SPA).to(
            self.target_mean
        )  # [S, D] - selected position features
        with (
            gpytorch.settings.max_cholesky_size(10000),
            gpytorch.settings.fast_pred_var(False),
        ):
            posterior = self.gp(x_SD)
            if include_observation_noise:
                posterior = self.gp.likelihood(posterior)
            mean_S = posterior.mean * self.target_std + self.target_mean  # [S]
            variance_S = posterior.variance * self.target_std.square()  # [S]
        return mean_S, variance_S.log()

    def format_raw_to_logits(
        self,
        raw_output: tuple[torch.Tensor, torch.Tensor],
        seq_SPA: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        mean_S, log_variance_S = raw_output  # [S] - original target units
        return gaussian_binary_logits(mean_S, log_variance_S, self.target)

    def _save_args(self) -> dict:
        return {
            "sequence_length": self.features.sequence_length,
            "positions": self.positions,
        }

    def save(self, path: str | Path) -> None:
        super().save(path)
        torch.save(
            {
                "inputs": self.gp.train_inputs[0],
                "targets": self.gp.train_targets,
                "state_dict": self.state_dict(),
            },
            Path(path) / "model.pt",
        )

    @classmethod
    def from_checkpoint(
        cls, path: str | Path, *, include_observation_noise: bool = True
    ) -> "LOCKGP":
        model = super().from_checkpoint(path)
        model.include_observation_noise = include_observation_noise
        checkpoint = torch.load(
            Path(path) / "model.pt", map_location="cpu", weights_only=True
        )
        model.gp.set_train_data(
            checkpoint["inputs"], checkpoint["targets"], strict=False
        )
        model.load_state_dict(checkpoint["state_dict"])
        return model.eval()
