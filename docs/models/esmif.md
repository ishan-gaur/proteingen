# ESM-IF1

ESM-IF1 predicts protein sequences from backbone coordinates in chain-major, N-to-C order. The default constructor downloads the original checkpoint into the PyTorch Hub cache. Pass a local checkpoint path to work offline.

```python
from proteingen.data import load_pdb
from proteingen.modeling.models import esmif as ifmodel
from proteingen.sampling import sample

structure = load_pdb("example.pdb")
model = ifmodel.ESMIF1().eval()
with model.conditioned_on({"structure": structure}):
    design = sample(model, ["<mask>" * len(structure.sequence)], in_order="left_to_right")
```

The tokenizer exposes one position per residue. The wrapper inserts the decoder start token and ten padding positions between successive chains internally. Use a full left-to-right order with `compute_decoding_log_prob_trajectory` for the native autoregressive scoring protocol. At masked positions, `get_log_probs` normalizes over the twenty canonical amino acids. Calling `forward` returns the full pretrained vocabulary logits.
