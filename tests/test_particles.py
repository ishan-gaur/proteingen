"""Analytic posterior checks for model-independent particle guidance."""

import pytest
import torch
from proteingen.sampling import bayes_reweight, sample_particles


def test_bayes_update_and_unknown_normalizer():
    likelihood = torch.tensor([[0.1, 0.9]], dtype=torch.float64).log()
    prior = torch.tensor([[0.8, 0.2]], dtype=torch.float64).log()
    expected = torch.tensor([[0.08 / 0.26, 0.18 / 0.26]], dtype=torch.float64)
    torch.testing.assert_close(bayes_reweight(likelihood, prior).exp(), expected)
    torch.testing.assert_close(
        bayes_reweight(likelihood - 10000, prior).exp(), expected
    )


@pytest.mark.parametrize(
    "values", [[-torch.inf, -torch.inf], [0.0, torch.nan], [0.0, torch.inf]]
)
def test_invalid_mass(values):
    with pytest.raises(ValueError, match="mass"):
        bayes_reweight(torch.tensor(values))


def test_zero_mass_and_groups_stay_separate():
    initial = torch.tensor([[1, 0], [2, 0]])

    def propose(x):
        x[:, 1] = torch.arange(len(x)) % 3
        return x

    result = sample_particles(
        propose,
        lambda x: torch.where(x[:, 1] == 2, 0.0, -torch.inf),
        initial,
        n_particles=3,
    )
    assert result["samples"].tolist() == [[1, 2], [2, 2]]
    assert initial.tolist() == [[1, 0], [2, 0]]
    assert result["indices"].tolist() == [2, 2]


def test_terminal_reweighting_matches_bayes_posterior():
    torch.manual_seed(41)
    # Prior P(x=1)=0.25; likelihoods [0.2, 0.8]; posterior P(x=1)=4/7.
    result = sample_particles(
        lambda x: torch.bernoulli(torch.full_like(x, 0.25)),
        lambda x: torch.where(x[:, 0] == 1, 0.8, 0.2).log(),
        torch.zeros(3000, 1),
        n_particles=128,
    )
    assert abs(result["samples"].mean().item() - 4 / 7) < 0.035


def test_repeated_identity_steps_do_not_multiply_evidence():
    torch.manual_seed(42)
    calls = 0

    def propose(x):
        nonlocal calls
        if calls == 0:
            x[:, 0] = torch.arange(len(x)) % 2
        calls += 1
        return x

    result = sample_particles(
        propose,
        lambda x: torch.where(x[:, 0] == 1, 0.8, 0.2).log(),
        torch.zeros(3000, 1),
        n_particles=64,
        n_steps=3,
    )
    # Correct is 0.8, not 0.8**3 / (0.8**3 + 0.2**3) = 0.985.
    assert abs(result["samples"].mean().item() - 0.8) < 0.03
    torch.testing.assert_close(
        result["log_weights"].exp(), torch.full((3000, 64), 1 / 64, dtype=torch.float64)
    )
