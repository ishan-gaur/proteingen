"""Analytic posterior checks for model-independent particle guidance."""

import pytest
import torch
from proteingen.sampling import update_log_weights, sample_reweighted_particles, sample_particles
from proteingen.modeling import PredictiveModel
from test_sampling import DeterministicModel, MockTokenizer


class LastTokenEvent(PredictiveModel):
    def forward(self, tokens):
        return self.target[tokens[:, -1]]

    def format_raw_to_logits(self, probability, inputs):
        return torch.stack((torch.log1p(-probability), probability.log()), dim=-1)


def test_bayes_update_and_unknown_normalizer():
    likelihood = torch.tensor([[0.1, 0.9]], dtype=torch.float64).log()
    prior = torch.tensor([[0.8, 0.2]], dtype=torch.float64).log()
    expected = torch.tensor([[0.08 / 0.26, 0.18 / 0.26]], dtype=torch.float64)
    torch.testing.assert_close(update_log_weights(likelihood, prior).exp(), expected)
    torch.testing.assert_close(
        update_log_weights(likelihood - 10000, prior).exp(), expected
    )


@pytest.mark.parametrize(
    "values", [[-torch.inf, -torch.inf], [0.0, torch.nan], [0.0, torch.inf]]
)
def test_invalid_mass(values):
    with pytest.raises(ValueError, match="mass"):
        update_log_weights(torch.tensor(values))


def test_zero_mass_and_groups_stay_separate():
    particles = torch.tensor([[[1, 0], [1, 1], [1, 2]], [[2, 0], [2, 1], [2, 2]]])
    predictor = LastTokenEvent(MockTokenizer()).set_target(torch.tensor([0., 0., 1.]))
    result = sample_reweighted_particles(predictor, particles)
    assert result["samples"].tolist() == [[1, 2], [2, 2]]
    assert result["indices"].tolist() == [2, 2]


def test_sample_particles_preserves_prefixes_and_group_order():
    model = DeterministicModel()
    mask = model.tokenizer.mask_token_id
    initial = torch.tensor([[2, mask, mask], [1, 3, mask], [3, 2, 1]])
    particles = sample_particles(model, initial, n_particles=3)
    expected = torch.tensor([[2, 0, 0], [1, 3, 0], [3, 2, 1]])
    torch.testing.assert_close(particles, expected[:, None].expand(-1, 3, -1))
    assert initial[0, 1] == mask


def test_terminal_reweighting_matches_bayes_posterior():
    torch.manual_seed(41)
    particles = torch.bernoulli(torch.full((3000, 128, 1), 0.25)).long()
    predictor = LastTokenEvent(MockTokenizer()).set_target(torch.tensor([0.2, 0.8]))
    result = sample_reweighted_particles(predictor, particles)
    assert abs(result["samples"].float().mean().item() - 4 / 7) < 0.035
