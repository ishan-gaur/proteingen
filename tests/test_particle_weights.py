"""Unknown likelihood normalizers must cancel even at extreme log scales."""

import pytest
import torch
from proteingen.sampling import update_log_weights


@pytest.mark.parametrize("offset", [-1e20, 1e20])
def test_large_common_log_likelihood_offset(offset):
    scores = torch.full((2, 3), offset, dtype=torch.float64)
    actual = update_log_weights(scores)
    expected = torch.full_like(scores, 1 / 3).log()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual.exp().sum(-1), torch.ones(2, dtype=torch.float64))


@pytest.mark.parametrize("offset", [-1e20, 1e20])
def test_large_offset_does_not_erase_the_other_factor(offset):
    prior = torch.tensor([[0.8, 0.2]], dtype=torch.float64).log()
    constant = torch.full_like(prior, offset)
    torch.testing.assert_close(update_log_weights(constant, prior), prior)
    torch.testing.assert_close(update_log_weights(prior, constant), prior)
