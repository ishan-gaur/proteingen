"""Tests for frozen OHE feature projection used by predictive models."""

import pytest
import torch
from torch.nn import functional as F

from proteingen.modeling import OneHotFeatureProjection


def make_ohe(token_ids: torch.LongTensor, vocab_size: int) -> torch.FloatTensor:
    return F.one_hot(token_ids, num_classes=vocab_size).float()


def test_explicit_position_token_projection_values():
    x_SP = torch.tensor(
        [
            [1, 2, 0],
            [3, 0, 3],
        ]
    )
    ohe = make_ohe(x_SP, vocab_size=4)
    projection = OneHotFeatureProjection(
        sequence_length=3,
        vocab_size=4,
        feature_positions=[0, 2, 2],
        feature_token_ids=[1, 0, 3],
    )

    out = projection(ohe)

    expected = torch.tensor(
        [
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    assert projection.n_features == 3
    assert torch.equal(out, expected)


def test_from_positions_uses_position_major_order():
    x_SP = torch.tensor([[3, 0, 1]])
    ohe = make_ohe(x_SP, vocab_size=4)
    projection = OneHotFeatureProjection.from_positions(
        sequence_length=3,
        vocab_size=4,
        positions=[2, 0],
        token_ids=[1, 3],
    )

    out = projection(ohe)

    expected = torch.tensor([[1.0, 0.0, 0.0, 1.0]])
    assert projection.feature_positions.tolist() == [2, 2, 0, 0]
    assert projection.feature_token_ids.tolist() == [1, 3, 1, 3]
    assert torch.equal(out, expected)


def test_projection_is_non_trainable_but_differentiable_to_ohe():
    ohe = make_ohe(torch.tensor([[1, 2, 0]]), vocab_size=4)
    ohe.requires_grad_(True)
    projection = OneHotFeatureProjection.from_positions(
        sequence_length=3,
        vocab_size=4,
        positions=[0, 2],
        token_ids=[0, 1, 2],
    )

    projection(ohe).sum().backward()

    assert list(projection.parameters()) == []
    assert not projection.projection.requires_grad
    assert ohe.grad is not None
    assert ohe.grad[0, 0].tolist() == [1.0, 1.0, 1.0, 0.0]
    assert ohe.grad[0, 1].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert ohe.grad[0, 2].tolist() == [1.0, 1.0, 1.0, 0.0]


def test_forward_preserves_input_dtype():
    ohe = make_ohe(torch.tensor([[1, 2, 0]]), vocab_size=4).double()
    projection = OneHotFeatureProjection.from_positions(
        sequence_length=3,
        vocab_size=4,
        positions=[0, 2],
    )

    assert projection(ohe).dtype == torch.float64


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_projection_moves_to_cuda():
    ohe = make_ohe(torch.tensor([[1, 2, 0]]), vocab_size=4).cuda()
    projection = OneHotFeatureProjection.from_positions(
        sequence_length=3,
        vocab_size=4,
        positions=[0, 2],
    ).cuda()

    out = projection(ohe)

    assert out.device.type == "cuda"


def test_rejects_duplicate_features():
    with pytest.raises(ValueError, match="unique"):
        OneHotFeatureProjection(
            sequence_length=3,
            vocab_size=4,
            feature_positions=[0, 0],
            feature_token_ids=[1, 1],
        )


def test_rejects_wrong_input_shape():
    projection = OneHotFeatureProjection.from_positions(
        sequence_length=3,
        vocab_size=4,
        positions=[0, 2],
    )

    with pytest.raises(ValueError, match="trailing shape"):
        projection(torch.zeros(2, 4, 4))
