# sampling

Sampling algorithms that generate sequences from `GenerativeModel` instances (including guided TAG/DEG models). Because TAG and DEG are `GenerativeModel` subclasses, all samplers work transparently with both guided and unguided models.

## Samplers

### `sample`

The main unified sampler. Unmasks positions `n_parallel` at a time, either in random order (default) or in an explicit order.

```python
sample(model, x_SP, n_parallel=1, in_order=None) -> SamplingTrajectory
```

- Accepts `x_SP` as token IDs or a list of strings (auto-tokenizes)
- `in_order`: optional `list[LongTensor]` — one per sequence, giving positions to unmask in order. If None, a random permutation of masked positions is sampled.
- Returns a `SamplingTrajectory` dict with `sequences` (strings), `step_log_probs`, `step_positions`, and `step_tokens`.
- If the model is DEG, automatically passes position info via `model.at_position()` before computing log probs

**Sharp edge**: orders are padded to uniform length across sequences with position 0 (BOS/CLS). At padding steps, all sequences are sampled at their designated positions — including padding. If the model's logit formatter is correctly configured, special-token positions predict only themselves, making the padding a no-op. If logits are NOT properly formatted, the token at position 0 may be mutated.

### `sample_ctmc_linear_interpolation`

Euler integration for flow-matching / linear interpolation:

```python
sample_ctmc_linear_interpolation(model, x_SP, n_steps, return_string=True)
```

Each step: `X_1 = ((steps_left - 1) / steps_left) * X_0 + (1 / steps_left) * exp(log_probs)`, then sample from the interpolated distribution.

### `sample_flow_matching_legacy`

Legacy flow-matching sampler with `dt` and `x1_temp` parameters. Kept for reproducing results from the original stability guidance demo.

### `sample_particles`

`sample_particles(model, x_SP, n_particles=K)` repeats each input K times
and runs ancestral sampling on the expanded batch. It accepts strings or token IDs
and supports the ancestral sampler’s decoding order, parallelism, and preview options. It returns completed token
IDs with shape `[batch, particle, position]`. To draw one completion per input,
pass the predictor and particles to `sample_reweighted_particles`.

```python
from proteingen.sampling import sample_particles, sample_reweighted_particles

particles = sample_particles(generator, initial, n_particles=10)
with predictor.with_target(threshold):
    result = sample_reweighted_particles(predictor, particles, source_vocabulary=generator.tokenizer.vocab)
selected_tokens = result["samples"]
```

The optional source vocabulary translates particle IDs into the predictor's vocabulary.
The result includes the particles, normalized log weights, and selected indices.
Other sampling methods can pass their own grouped particles to the same
resampling function.

`update_log_weights(log_factors, log_weights=None)` multiplies current
weights by nonnegative incremental factors and normalizes within each group.
Factors may exceed one. A common scale cancels, and zero mass is represented
by negative infinity in log space. The predictor-based resampler uses target
event probabilities as its factors.

## Helpers

- `tensor_to_string(x_SP, tokenizer)` — batch decode, strips special tokens (`<mask>`, `<cls>`, `<eos>`)
- `build_legacy_predictor_log_prob` — builds a legacy-compatible predictor log-prob callable

## Gotchas

- **DEG + `n_parallel > 1`**: not yet implemented — raises `NotImplementedError`.
- **In-place mutation**: `any_order_ancestral_step` modifies `x_SP` in-place. `sample` clones first.
- **Device handling**: `sample` and `sample_ctmc_linear_interpolation` move input to `model.device`.

---

## API Reference

::: proteingen.sampling
