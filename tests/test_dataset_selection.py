"""Dataset selection must keep labels and conditioning data aligned."""

import pytest
import torch
from proteingen.data import ProteinDataset


@pytest.mark.parametrize(
    "indices,expected",
    [([2, 0, 2], [2, 0, 2]), ([], []), (torch.tensor([False, True, True]), [1, 2])],
)
def test_select_preserves_all_fields(indices, expected):
    dataset = ProteinDataset(
        sequences=["AA", "AC", "AD"],
        observations={
            "structure": [object(), object(), object()],
            "temperature": [1.0, 2.0, 3.0],
        },
        labels=torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
    )
    selected = dataset.select(indices)
    assert isinstance(selected, ProteinDataset)
    assert selected.sequences == [dataset.sequences[i] for i in expected]
    for key in dataset.observations:
        assert selected.observations[key] == [
            dataset.observations[key][i] for i in expected
        ]
    torch.testing.assert_close(selected.labels, dataset.labels[expected])
    assert len(dataset) == 3


def test_select_without_labels_or_observations():
    selected = ProteinDataset(["AA", "AC"]).select([1])
    assert selected.sequences == ["AC"]
    assert selected.labels is None
    assert selected.observations == {}
