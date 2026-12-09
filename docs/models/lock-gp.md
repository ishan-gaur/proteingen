# LOCK-GP

`LOCKGP` wraps the reference [LOCK-GP](https://github.com/generatebio/lock_gp)
exact Gaussian process. It predicts a measured property from aligned protein
sequences and provides `P(y > threshold)` for guidance.

Install its dependencies with `uv sync --extra gp`.

```python
import torch
from torch.utils.data import DataLoader
from proteingen.data import ProteinDataset, fully_unmasked, no_noise
from proteingen.modeling import LOCKGP

model = LOCKGP(len(sequences[0]), positions=design_positions_0based)
dataset = ProteinDataset(sequences, labels=torch.tensor(activity, dtype=torch.float64))
loader = DataLoader(
    dataset, batch_size=len(dataset),
    collate_fn=dataset.collator(model, no_noise, fully_unmasked),
)
batch = next(iter(loader))
model.fit(batch.input_ids, batch.labels)
mean, log_variance = model.predict(batch.input_ids)
with model.with_target(0.5):
    log_p_success = model.get_log_probs(batch.input_ids)
model.save("outputs/activity_gp")
model = LOCKGP.from_checkpoint("outputs/activity_gp")
```

`fit` accepts token IDs and labels from a clean `ProteinDataset` batch. It
standardizes labels by their mean and sample standard deviation, then fits the
exact marginal likelihood with SciPy L-BFGS-B (`maxiter=2000`). Predictions and
the threshold use the original target units. Variance includes observation noise.
Use `with model.with_target(value):` to set the guidance threshold temporarily.
Fitting and raw predictions require no target; checkpoints do not store it.

Sequences must be aligned and equal-length, using the 20 standard amino acids
or gap (`-`). `positions` contains zero-based indices in those full sequences;
include every position that may change during design. Other positions are ignored.
The existing `OneHotFeatureProjection` selects these features. No conditioning
observations are required.

`SimplexValuedPredictiveModel` supplies `predict`, `get_log_probs`, and `grad_log_prob`.
The wrapper uses the existing `gaussian_binary_logits` for TAG and DEG guidance
on complete sequences. Explicit mask tokens require a separate approximation.

The reference kernel and priors are preserved from upstream commit
`df384fe24c26ebc3ac4a8aab49809d66104f7e8e` (Apache-2.0).
