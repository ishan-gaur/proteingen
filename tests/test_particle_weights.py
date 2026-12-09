"""Unknown likelihood normalizers must cancel even at extreme log scales."""

import pytest
import torch
from proteingen.sampling import bayes_reweight, sample_particles


@pytest.mark.parametrize("offset", [-1e20, 1e20])
def test_large_common_log_likelihood_offset(offset):
    scores = torch.full((2, 3), offset, dtype=torch.float64)
    actual = bayes_reweight(scores)
    expected = torch.full_like(scores, 1 / 3).log()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual.exp().sum(-1), torch.ones(2, dtype=torch.float64))


@pytest.mark.parametrize("offset", [-1e20, 1e20])
def test_large_offset_does_not_erase_the_other_factor(offset):
    prior = torch.tensor([[0.8, 0.2]], dtype=torch.float64).log()
    constant = torch.full_like(prior, offset)
    torch.testing.assert_close(bayes_reweight(constant, prior), prior)
    torch.testing.assert_close(bayes_reweight(prior, constant), prior)


@pytest.mark.parametrize("offset", [-1e20, 1e20])
def test_sequential_update_cancels_large_likelihood_normalizer(offset):
    torch.manual_seed(23)
    step = 0

    def propose(x):
        nonlocal step
        if step == 0:
            x[:, 0] = torch.arange(len(x)) % 2
        step += 1
        return x

    def score(x):
        if step == 1:
            return torch.where(x[:, 0] == 1, 0.8, 0.2).log()
        return torch.full((len(x),), offset, dtype=torch.float64)

    result = sample_particles(
        propose, score, torch.zeros(3000, 1), n_particles=128, n_steps=2
    )
    # A flat final likelihood removes the first step's preference for x=1.
    assert abs(result["samples"].mean().item() - 0.5) < 0.035
