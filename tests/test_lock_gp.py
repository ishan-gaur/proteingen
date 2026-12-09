"""LOCK-GP reference parity and ProteinGen integration checks."""

# Optional dependencies must be checked before importing the model.
# ruff: noqa: E402

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

gpytorch = pytest.importorskip("gpytorch")
pytest.importorskip("botorch")

from proteingen.data import ProteinDataset, fully_unmasked, no_noise
from proteingen.modeling import LOCKGP
from proteingen.modeling.models.lock_gp.blosum50 import get_blosum50_matrix
from proteingen.modeling.models.lock_gp.lock_kernel import build_lock_kernel


WT = "DPNEAVREFAKEIDVSFVKIEEVIGAGEFGEVYKGRLKLPGKREIYVAIKTLKAGYSEKQRRD"
POSITIONS = [5, 6, 7, 8]


def variants() -> list[str]:
    sequences = [WT]
    for i in range(5, 10):
        other = next(aa for aa in "ACDEFGHIKLMNPQRSTVWY" if aa != WT[i])
        sequences.append(WT[:i] + other + WT[i + 1 :])
    return sequences


def test_reference_kernel_matches_explicit_formula() -> None:
    alphabet, log_c = get_blosum50_matrix()
    index = {aa: i for i, aa in enumerate(alphabet)}
    tokens = torch.tensor([[index[seq[i]] for i in POSITIONS] for seq in variants()])
    x = torch.nn.functional.one_hot(tokens, len(alphabet)).double().flatten(1)
    kernel = build_lock_kernel(len(POSITIONS), alphabet).double()
    term1, term2 = kernel.kernels
    product, additive1 = term1.base_kernel.kernels
    additive2 = term2.base_kernel
    alpha = product.log_global_exponent.exp() * product.log_local_exponents.exp()
    beta1 = additive1.log_global_exponent.exp()
    beta2 = additive2.log_global_exponent.exp()
    explicit = torch.zeros(len(x), len(x), dtype=torch.float64)
    for a in range(len(x)):
        for b in range(len(x)):
            log_scores = log_c[tokens[a], tokens[b]]
            explicit[a, b] = (
                term1.outputscale
                * (alpha * log_scores).sum().exp()
                * (beta1 * log_scores).exp().sum()
                + term2.outputscale * (beta2 * log_scores).exp().sum()
            )
    assert torch.allclose(kernel(x).to_dense(), explicit, atol=1e-12)
    assert log_c.diag().abs().max() == 0


def test_dataset_fit_predict_gradient_and_checkpoint(tmp_path: Path) -> None:
    torch.manual_seed(2)
    sequences = variants()
    targets = torch.tensor([0.2, 0.7, 0.4, 0.5, 0.6, 0.8], dtype=torch.float64)
    predictor = LOCKGP(len(WT), POSITIONS)
    dataset = ProteinDataset(sequences, labels=targets)
    batch = next(
        iter(
            DataLoader(
                dataset,
                batch_size=len(dataset),
                collate_fn=dataset.collator(predictor, no_noise, fully_unmasked),
            )
        )
    )
    assert torch.equal(batch.input_ids, batch.target_ids)
    predictor.fit(batch.input_ids, batch.labels, maxiter=5)

    candidate_ids = predictor.tokenizer(sequences[:2], return_tensors="pt")["input_ids"]
    with torch.no_grad():
        mean, log_variance = predictor.predict(candidate_ids)
        assert mean.shape == log_variance.shape == (2,)
        assert torch.isfinite(mean).all() and torch.isfinite(log_variance).all()
        with predictor.with_target(0.5):
            log_p = predictor.get_log_probs(candidate_ids)
            assert (log_p <= 0).all()
            with predictor.with_target(0.7):
                assert (predictor.get_log_probs(candidate_ids) < log_p).all()
            assert predictor.target == 0.5
        assert predictor.target is None

    # Independent exact-GP posterior from the reference covariance and
    # Cholesky solve, using the same real kinase sequences.
    gp = predictor.gp
    x_fit = gp.train_inputs[0]
    x_test = predictor.features(predictor.tokens_to_ohe(candidate_ids)).double()
    with torch.no_grad(), gpytorch.settings.max_cholesky_size(10000):
        k = gp.covar_module(x_fit).to_dense()
        cross = gp.covar_module(x_test, x_fit).to_dense()
        covariance = k + gp.likelihood.noise * torch.eye(
            len(x_fit), dtype=torch.float64
        )
        residual = gp.train_targets - gp.mean_module.constant
        weights = torch.cholesky_solve(
            residual[:, None], torch.linalg.cholesky(covariance)
        )
        manual = gp.mean_module.constant + (cross @ weights).squeeze(-1)
        manual = manual * predictor.target_std + predictor.target_mean
        solved = torch.linalg.solve(covariance, cross.T)
        variance = gp.covar_module(x_test).to_dense().diag() - (cross * solved.T).sum(
            -1
        )
        variance = (variance + gp.likelihood.noise) * predictor.target_std.square()
    assert torch.allclose(mean, manual, atol=1e-8)
    assert torch.allclose(log_variance.exp(), variance, atol=1e-8)

    # GPyTorch posterior must also agree in single-sequence batches.
    single_mean, single_log_variance = predictor.predict(candidate_ids[:1])
    assert torch.allclose(single_mean, mean[:1])
    assert torch.allclose(single_log_variance, log_variance[:1])

    with predictor.with_target(0.5):
        gradient = predictor.grad_log_prob(candidate_ids)
        assert gradient.shape == (2, len(WT), 21)
        assert torch.isfinite(gradient).all()
        assert gradient[:, POSITIONS].abs().sum() > 0
        unused = [i for i in range(len(WT)) if i not in POSITIONS]
        assert gradient[:, unused].abs().max() == 0
        assert torch.allclose(predictor.grad_log_prob(candidate_ids), gradient)

        predictor.save(tmp_path)
    restored = LOCKGP.from_checkpoint(tmp_path)
    assert restored.target is None
    with torch.no_grad():
        restored_mean, restored_log_variance = restored.predict(candidate_ids)
    assert torch.allclose(restored_mean, mean)
    assert torch.allclose(restored_log_variance, log_variance)

    latent_model = LOCKGP.from_checkpoint(tmp_path, include_observation_noise=False)
    with torch.no_grad():
        latent_mean, latent_log_variance = latent_model.predict(candidate_ids)
    torch.testing.assert_close(latent_mean, mean)
    expected_noise = predictor.gp.likelihood.noise * predictor.target_std.square()
    torch.testing.assert_close(
        log_variance.exp() - latent_log_variance.exp(), expected_noise.expand_as(mean)
    )
