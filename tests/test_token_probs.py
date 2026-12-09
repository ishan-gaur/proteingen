"""Log probabilities for aligned sequences across alphabets and predictor feature bases."""

from types import SimpleNamespace

import pytest
import torch

from proteingen.modeling import (
    IndependentTargets,
    PredictiveModel,
    SimplexValuedPredictiveModel,
    SimplexValuedProbabilityModel,
    ProbabilityModel,
)


class LinearEvent(SimplexValuedPredictiveModel):
    def __init__(self, vocab, basis):
        super().__init__(SimpleNamespace(vocab=vocab, vocab_size=len(vocab)))
        self.register_buffer("basis", torch.tensor(basis, dtype=torch.float))

    def token_ohe_basis(self):
        return self.basis

    def forward(self, features, bias=0):
        return features.sum((1, 2)) + bias

    def format_raw_to_logits(self, feature_sum, features, **kwargs):
        return torch.stack((torch.zeros_like(feature_sum), feature_sum - self.target), -1)


def test_joint_forwards_named_inputs_and_preserves_gradients():
    first = LinearEvent({"A": 0, "R": 1}, [[1], [3]])
    second = LinearEvent({"R": 0, "X": 1, "A": 2}, [[2, 3], [0, 0], [1, 1]])
    joint = IndependentTargets({"first": first, "second": second})
    with (
        joint.with_target({"first": 1, "second": 2}),
        second.conditioned_on({"bias": 1}),
        second.with_temp(2),
    ):
        probs = torch.tensor([[[0.25, 0.75]]], requires_grad=True)  # R, A
        actual = joint.get_log_probs(probs, token_to_column={"A": 1, "R": 0})
        expected = torch.nn.functional.logsigmoid(torch.tensor([0.5, 0.875])).sum()
        torch.testing.assert_close(actual.squeeze(), expected)
        actual.sum().backward()
        assert torch.isfinite(probs.grad).all()
        assert probs.grad.abs().sum() > 0
        one_hot = torch.tensor([[[0, 1]]])  # A
        torch.testing.assert_close(
            joint.get_log_probs(one_hot, token_to_column={"R": 0, "A": 1}),
            joint.get_log_probs(torch.tensor([[0]])),
        )
    assert first.target is None and second.target is None


class DiscreteModel(ProbabilityModel):
    def forward(self, ids):
        return torch.nn.functional.one_hot(ids, num_classes=3).float()

    def format_raw_to_logits(self, raw, ids):
        return raw


def test_native_input_log_probs_equal_log_softmax_of_logits():
    model = DiscreteModel(SimpleNamespace(vocab={"A": 2, "R": 0, "X": 1}))
    ids = torch.tensor([[2]])
    torch.testing.assert_close(
        model.get_log_probs(ids), model.forward(ids).log_softmax(-1)
    )
    with pytest.raises(TypeError, match="token_to_column"):
        model.get_log_probs(ids, token_to_column={"A": 0})


@pytest.mark.parametrize(
    ("values", "columns", "message"),
    [
        ([0.4, 0.4], {"R": 0, "A": 1}, "sum to one"),
        ([-0.1, 1.1], {"R": 0, "A": 1}, "nonnegative"),
        ([1.0, 0.0], {"A": 1, "R": 1}, "every input column"),
        ([1.0, 0.0], {"A": 0, "X": 1}, "Unsupported input tokens"),
    ],
)
def test_invalid_token_probabilities(values, columns, message):
    model = LinearEvent({"A": 0, "R": 1}, [[1], [2]]).set_target(1)
    with pytest.raises(ValueError, match=message):
        model.get_log_probs(torch.tensor([[values]]), token_to_column=columns)


def test_soft_input_dispatch_preserves_conditioning_and_feature_basis():
    from proteingen.modeling import MPNNTokenizer

    tokenizer = MPNNTokenizer(include_mask_token=True)
    model = LinearEvent(tokenizer.vocab, [[i] for i in range(tokenizer.vocab_size)])
    model.tokenizer = tokenizer
    sequences = ["RA", "AR"]
    ids = tokenizer(sequences, return_tensors="pt")["input_ids"]
    probabilities = torch.tensor([[[1, 0], [0, 1]], [[0, 1], [1, 0]]]).float()
    with model.with_target(1), model.conditioned_on({"bias": 0.5}):
        expected = model.get_log_probs(ids)
        torch.testing.assert_close(model.get_log_probs(sequences), expected)
        torch.testing.assert_close(model.get_log_probs("RA"), expected[:1])
        torch.testing.assert_close(
            model.get_log_probs(probabilities, token_to_column={"R": 0, "A": 1}),
            expected,
        )


class DiscreteEvent(PredictiveModel):
    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        assert token_ids.dtype == torch.long and token_ids.ndim == 2
        return token_ids.sum(-1).float()

    format_raw_to_logits = LinearEvent.format_raw_to_logits


def test_mean_field_requires_every_child_to_support_mixtures():
    from proteingen.modeling import MarginalImputationPredictor

    soft = LinearEvent({"A": 0, "R": 1}, [[1], [2]])

    mixed = IndependentTargets({"soft": soft, "hard": DiscreteEvent(soft.tokenizer)})
    assert isinstance(IndependentTargets({"soft": soft}), SimplexValuedPredictiveModel)
    assert isinstance(soft, SimplexValuedProbabilityModel)
    assert not isinstance(mixed, SimplexValuedProbabilityModel)
    with pytest.raises(ValueError, match="soft-input predictor"):
        MarginalImputationPredictor(DiscreteModel(soft.tokenizer), mixed, marginal_temperature=1)
    with mixed.with_target({"soft": 1, "hard": 1}):
        assert mixed.get_log_probs(torch.tensor([[0, 1]])).shape == (1,)


def test_tag_rejects_id_only_predictor():
    from proteingen.modeling import TAG, GenerativeModel, PassThroughLogitFormatter

    tokenizer = SimpleNamespace(vocab={"A": 0}, vocab_size=1)
    generator = GenerativeModel(torch.nn.Identity(), tokenizer, PassThroughLogitFormatter())
    predictor = DiscreteEvent(tokenizer)
    assert not hasattr(predictor, "grad_log_prob")
    with pytest.raises(ValueError, match="TAG requires a SimplexValuedPredictiveModel"):
        TAG(generator, predictor)


@pytest.mark.parametrize("accepts_mixtures", [False, True])
def test_deg_candidate_log_probs_use_the_predictor_vocabulary(accepts_mixtures):
    from proteingen.modeling import DEG, GenerativeModel, PassThroughLogitFormatter

    class UniformGenerator(torch.nn.Module):
        def forward(self, input_ids):
            return torch.zeros(*input_ids.shape, 2)

    generator_tokenizer = SimpleNamespace(
        vocab={"A": 0, "R": 1}, vocab_size=2, mask_token_id=1
    )
    generator = GenerativeModel(
        UniformGenerator(), generator_tokenizer, PassThroughLogitFormatter()
    )
    predictor = LinearEvent({"A": 1, "R": 0}, [[3], [1]])
    if not accepts_mixtures:
        predictor = DiscreteEvent(predictor.tokenizer)
    guided = DEG(generator, predictor)
    context = torch.tensor([[1]])
    with predictor.with_target(1), guided.at_position([0]):
        actual = guided.forward(context)
        expected = generator.get_log_probs(context) + predictor.get_log_probs(
            torch.tensor([[1], [0]])
        )
        torch.testing.assert_close(actual, expected)


def test_joint_routes_a_named_alphabet_only_to_selected_children():
    first = LinearEvent({"A": 0}, [[1]])
    second = LinearEvent({"R": 0, "X": 1}, [[2], [4]])
    joint = IndependentTargets({"first": first, "second": second})
    probabilities = torch.tensor([[[0.25, 0.75]]])
    columns = {"X": 0, "R": 1}
    with joint.with_target({"second": 1}), second.with_target(1):
        expected = second.get_log_probs(probabilities, token_to_column=columns)
        torch.testing.assert_close(
            joint(probabilities, token_to_column=columns), expected
        )
        torch.testing.assert_close(
            joint.get_log_probs(probabilities, token_to_column=columns), expected
        )


def test_target_event_log_probs_use_forward_features_directly():
    from proteingen.modeling import PredictiveModel

    class FeatureEvent(PredictiveModel):
        forward = LinearEvent.forward
        format_raw_to_logits = LinearEvent.format_raw_to_logits

    model = FeatureEvent(SimpleNamespace()).set_target(1)
    features = torch.tensor([[[2.5], [-1.0]]])
    expected = torch.nn.functional.logsigmoid(model(features) - model.target)
    torch.testing.assert_close(model.get_log_probs(features), expected)
