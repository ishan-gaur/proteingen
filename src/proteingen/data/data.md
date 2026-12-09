# Data — Design Notes

ProteinDataset, noise functions, time samplers, and FASTA utilities for training.

## Dependencies

- None within proteingen (standalone utilities)

## Used By

- Tests: `test_guidance_data.py`
- Examples: `examples/finetune_esm3/` (ESM3 LoRA fine-tuning)
- Training workflows for both generative (MLM) and predictive models

## Key Types

- `NoiseFn = Callable[[LongTensor, float], LongTensor]` — `(input_ids, t) -> noised_ids`
- `TimeSampler = Callable[[], float]` — `() -> t ∈ [0, 1]`

## Noise Functions

- `get_mask_noise_fn(tokenizer)` — factory returning a `NoiseFn` that masks non-special positions with prob `(1-t)`. Uses `tokenizer.all_special_ids` to avoid masking CLS/EOS/PAD.
- `no_noise` — identity function, returns input unchanged.

## Time Samplers

- `uniform_time()` — `t ~ Uniform(0, 1)`
- `fully_unmasked()` — always returns `t=1` (no masking)

## ProteinDataset

`ProteinDataset(Dataset)` — holds raw sequences, observations, and labels. All model-specific transforms happen in the collator.

### Constructor

```python
ProteinDataset(sequences, observations=None, labels=None)
```

- `observations` — `{name: list}` of per-sample conditioning data (structures, etc.)
- `labels` — optional `Tensor` of targets

### `select(indices)`

Returns a `ProteinDataset` containing the selected rows, preserving sequences,
labels, and all observations together. Accepts integer indices or a boolean
mask; preserves order and duplicates. The returned dataset still has `collator`.
Observation objects are shared, not deep-copied.

### `split(*, n_splits=None, train_size=-1, val_size=0, test_size=-1, disjoint=True, seed=None)`

Returns a list of `(train, val, test)` tuples of **ProteinDataset** objects,
preserving labels and observations. `val` is `None` when `val_size=0` (the default).
Test sets are sampled first, then each non-test dataset is split again with
`n_splits=1` to obtain training and validation. All three sets are disjoint within
each split. `disjoint=True` additionally prevents test sets from overlapping
across splits; training and validation sets can overlap across splits.

```python
folds = dataset.split(n_splits=10)  # Shuffled 10-fold CV; every row tested once.
folds = dataset.split(test_size=0.2)  # Five disjoint folds, about 20% each.
holdouts = dataset.split(n_splits=15, test_size=20, disjoint=False)
with_validation = dataset.split(train_size=0.7, val_size=0.1, test_size=0.2)
for train, val, test in folds:
    collate = train.collator(model, no_noise, fully_unmasked)
```

- Integers specify counts; floats in `(0, 1)` specify fractions (`0.2` = 20%).
- All fractions refer to the **full** dataset: 0.7/0.1/0.2 means 70/10/20.
- `-1` infers the remainder. Explicit sizes must sum to the full dataset size
  before rounding. `val_size=-1` requires explicit train and test sizes.
- Validation sizes round to the nearest row, except when an explicit integer
  training count requires validation to absorb a fractional test fold's rounding.
  Training contains all rows outside validation and test. Requested nonzero
  validation must leave both training and validation nonempty.
- With `disjoint=True`, either fold count or a size suffices. Fold count alone
  covers all rows; a size alone creates as many test sets as fit. Giving both may
  leave some rows always in training, but the test sets must fit without overlap.
- Fractional sizes round cumulative boundaries, allowing a one-row difference
  between folds. Thus 538 rows form eight 54-row and two 53-row test folds.
  Integer counts are exact. Empty train/test sets and impossible inputs raise
  `ValueError`.
- `disjoint=False` requires a fold count and at least one size. Test sets are
  independently sampled, without replacement within each set; their sizes are
  rounded to the nearest integer.
- `seed=None` draws fresh assignments; an integer repeats them for the same row
  order. Neither mode changes the global torch RNG.

Splitting is by **row**, not by sequence identity or homology. For stratified or
grouped policies, use an external splitter and `select(indices)`; kinase-specific
activity balancing stays in kinase-design.

### `collator(model, noise_fn, time_sampler, rename_obs_keys=None)`

Returns a `collate_fn` for DataLoader that:
1. Tokenizes sequences via `model.tokenizer` (with padding)
2. Applies noise: samples `t` per sequence, calls `noise_fn(input_ids[i], t)`
3. Renames and preprocesses observations via `model.preprocess_observations`
4. Stacks labels

`rename_obs_keys` maps `{model_kwarg: dataset_key}` — use when dataset observation names differ from model forward kwargs.

Returns dicts with: `input_ids`, `target_ids`, `observations`, `labels`

### Design: observations vs conditioning

The dataset stores "observations" (model-ready kwarg names). The collator optionally renames keys via `rename_obs_keys={model_kwarg: dataset_key}` so two models with different forward signatures can use the same dataset.

`preprocess_observations` is called per-batch in the collator (batched — values are lists). No upfront preprocessing step.

## FASTA Utilities

- `read_fasta(path)` — returns `[(header, sequence), ...]`
- `aligned_sequences_to_raw(aligned)` — strips gap chars (`-`, `.`) from MSA sequences
