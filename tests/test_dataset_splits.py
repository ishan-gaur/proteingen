"""Random splits preserve data and obey complement/disjointness constraints."""

import pytest
import torch
from proteingen.data import ProteinDataset


@pytest.fixture
def dataset():
    return ProteinDataset(
        [f"sequence_{i}" for i in range(538)],
        observations={"row": list(range(538))},
        labels=torch.arange(538).float(),
    )


def memberships(splits):
    return [test.observations["row"] for _, _, test in splits]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_splits": 10},
        {"test_size": 0.1},
        {"train_size": 0.9},
        {"n_splits": 10, "train_size": 0.9, "test_size": 0.1},
    ],
)
def test_tenfold_covers_every_row_with_aligned_data(dataset, kwargs):
    splits = dataset.split(**kwargs, seed=19)
    assert len(splits) == 10
    assert sorted(len(test) for _, _, test in splits) == [53] * 2 + [54] * 8
    all_rows = set(range(len(dataset)))
    seen = []
    for train, val, test in splits:
        assert val is None
        training, testing = (
            set(train.observations["row"]),
            set(test.observations["row"]),
        )
        assert not training & testing
        assert training | testing == all_rows
        seen.extend(testing)
        for part in (train, test):
            rows = part.observations["row"]
            assert isinstance(part, ProteinDataset)
            assert part.sequences == [dataset.sequences[i] for i in rows]
            torch.testing.assert_close(part.labels, dataset.labels[rows])
    assert sorted(seen) == list(range(len(dataset)))


@pytest.mark.parametrize(
    "kwargs,n_splits,test_size",
    [
        ({"test_size": 20}, 26, 20),
        ({"train_size": 518}, 26, 20),
        ({"n_splits": 15, "train_size": 518, "test_size": 20}, 15, 20),
    ],
)
def test_exact_counts_can_leave_rows_always_in_training(
    dataset, kwargs, n_splits, test_size
):
    splits = dataset.split(**kwargs, seed=2)
    assert len(splits) == n_splits
    assert all(len(test) == test_size for _, _, test in splits)
    heldout = [row for rows in memberships(splits) for row in rows]
    assert len(set(heldout)) == n_splits * test_size
    assert all(len(train) == len(dataset) - test_size for train, _, _ in splits)


@pytest.mark.parametrize("disjoint", [True, False])
def test_seeding_is_local_repeatable_and_fresh_by_default(dataset, disjoint):
    kwargs = {"n_splits": 15, "test_size": 20, "disjoint": disjoint}
    state = torch.random.get_rng_state()
    first = memberships(dataset.split(**kwargs, seed=19))
    assert first == memberships(dataset.split(**kwargs, seed=19))
    assert first != memberships(dataset.split(**kwargs, seed=20))
    assert memberships(dataset.split(**kwargs)) != memberships(dataset.split(**kwargs))
    assert torch.equal(state, torch.random.get_rng_state())


def test_independent_holdouts_can_overlap_without_leaking_into_training(dataset):
    splits = dataset.split(n_splits=30, test_size=20, disjoint=False, seed=19)
    heldout = []
    for train, val, test in splits:
        assert len(test) == len(set(test.sequences)) == 20
        assert len(train) == 518
        assert not set(train.sequences) & set(test.sequences)
        heldout.extend(test.sequences)
    assert len(set(heldout)) < len(heldout)


def test_fractional_independent_holdouts_and_unlabeled_datasets():
    splits = ProteinDataset([str(i) for i in range(103)]).split(
        n_splits=3, train_size=0.8, test_size=0.2, disjoint=False
    )
    assert all((len(train), len(test)) == (82, 21) for train, val, test in splits)
    assert all(train.labels is test.labels is None for train, val, test in splits)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"n_splits": 0},
        {"n_splits": 1},
        {"n_splits": 2.5},
        {"n_splits": True},
        {"n_splits": 539},
        {"test_size": 0},
        {"test_size": 538},
        {"test_size": -2},
        {"test_size": float("nan")},
        {"test_size": float("inf")},
        {"test_size": 1.0},
        {"test_size": True},
        {"test_size": 0.0001},
        {"n_splits": 10, "test_size": 54},
        {"n_splits": 6, "test_size": 0.2},
        {"n_splits": 10, "train_size": 0.8, "test_size": 0.1},
        {"n_splits": 3, "train_size": 500, "test_size": 20},
        {"n_splits": 15, "disjoint": False},
        {"test_size": 20, "disjoint": False},
    ],
)
def test_impossible_or_underspecified_requests_fail(dataset, kwargs):
    with pytest.raises(ValueError):
        dataset.split(**kwargs)


def test_empty_dataset_fails():
    with pytest.raises(ValueError):
        ProteinDataset([]).split(n_splits=10)


@pytest.mark.parametrize("disjoint", [True, False])
@pytest.mark.parametrize(
    "sizes",
    [
        {"val_size": 0.1, "test_size": 0.2},
        {"train_size": 0.7, "val_size": 0.1, "test_size": 0.2},
        {"train_size": 0.7, "val_size": 0.1},
        {"train_size": 0.7, "val_size": -1, "test_size": 0.2},
    ],
)
def test_validation_fractions_partition_full_dataset(dataset, disjoint, sizes):
    kwargs = dict(n_splits=5, disjoint=disjoint, seed=19, **sizes)
    splits = dataset.split(**kwargs)
    repeated = dataset.split(**kwargs)
    state = torch.random.get_rng_state()
    for (train, val, test), repeat in zip(splits, repeated, strict=True):
        parts = [set(part.observations["row"]) for part in (train, val, test)]
        assert not parts[0] & parts[1]
        assert not parts[0] & parts[2]
        assert not parts[1] & parts[2]
        assert set.union(*parts) == set(range(538))
        assert len(val) == 54  # 10% of 538, not 10% of the non-test rows.
        assert len(test) in (107, 108)
        for part, again in zip((train, val, test), repeat, strict=True):
            assert part.sequences == again.sequences
            rows = part.observations["row"]
            assert part.sequences == [dataset.sequences[i] for i in rows]
            torch.testing.assert_close(part.labels, dataset.labels[rows])
    dataset.split(**kwargs)
    assert torch.equal(state, torch.random.get_rng_state())
    if disjoint:
        assert sorted(row for rows in memberships(splits) for row in rows) == list(
            range(538)
        )


@pytest.mark.parametrize(
    "sizes",
    [
        {"train_size": 480, "val_size": 38, "test_size": 20},
        {"val_size": 38, "test_size": 20},
        {"train_size": 480, "val_size": -1, "test_size": 20},
    ],
)
def test_explicit_counts_with_validation(dataset, sizes):
    splits = dataset.split(n_splits=15, **sizes)
    assert all(
        (len(train), len(val), len(test)) == (480, 38, 20)
        for train, val, test in splits
    )


def test_fold_count_and_validation_size_infer_test(dataset):
    splits = dataset.split(n_splits=10, val_size=0.1)
    assert all(len(val) == 54 for _, val, _ in splits)
    assert sorted(len(test) for _, _, test in splits) == [53] * 2 + [54] * 8


@pytest.mark.parametrize(
    "sizes",
    [
        {"train_size": 500, "val_size": 38, "test_size": 20},
        {"train_size": 0.8, "val_size": 0.2, "test_size": 0.2},
        {"val_size": 0.9, "test_size": 0.2},
        {"val_size": 0.0001, "test_size": 0.2},
        {"val_size": -1, "test_size": 20},
        {"train_size": 530, "val_size": -1, "test_size": 20},
        {"val_size": -2, "test_size": 20},
        {"val_size": float("nan"), "test_size": 20},
    ],
)
def test_impossible_or_ambiguous_validation_sizes_fail(dataset, sizes):
    with pytest.raises(ValueError):
        dataset.split(n_splits=1, **sizes)


def test_training_count_stays_exact_when_fractional_test_folds_vary(dataset):
    splits = dataset.split(n_splits=5, train_size=377, val_size=0.1)
    assert all(len(train) == 377 for train, _, _ in splits)
    assert all(len(val) in (53, 54) for _, val, _ in splits)
