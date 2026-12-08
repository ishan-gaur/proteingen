# LOCK-GP

## Dependencies

The optional `gp` extra provides GPyTorch and BoTorch. The upstream kernel,
BLOSUM50 table, exact GP and helpers are preserved with relative import changes;
see `PROVENANCE.md` and `LICENSE`.

## Integration

`LOCKGP` subclasses `PredictiveModel`. Its constructor builds the raw
exact GP with the requested positions. `fit(input_ids, labels)` standardizes
labels and optimizes the exact marginal likelihood with BoTorch's SciPy fitter.
`OneHotFeatureProjection` selects and flattens positions. `forward(ohe)` evaluates
the posterior and returns the mean
and log variance in original units, including observation noise.
`format_raw_to_logits` calls the existing `gaussian_binary_logits`, using the
threshold set by the inherited `with_target` context manager. Fitting and raw
predictions need no target, and the threshold is not saved in checkpoints.

Tokenization belongs to `LOCKGPTokenizer` and the `ProteinDataset` collator.
The tokenizer follows the reference 21-symbol amino-acid/gap ordering, without
BOS/EOS tokens. The inherited OHE conversion, prediction and guidance methods
need no overrides. There are no conditioning observations.

Checkpointing extends `ProbabilityModel.save` / `from_checkpoint`: constructor
arguments go in `config.json`; GP training data and module state go in `model.pt`.

## Constraints

Use aligned, equal-length sequences and scalar labels with nonzero variance.
Selected positions must cover the intended design sites. TAG gradients work
through the continuous OHE kernel; DEG evaluates complete candidate sequences.
Explicit mask tokens need a separately validated approximation.

## Consumers

`kinase-design/scripts/train_lock_gp.py` fits activity and expression models.
`tests/test_lock_gp.py` checks reference kernel and posterior calculations,
ProteinDataset fitting, repeated guidance gradients, batching and checkpointing.
