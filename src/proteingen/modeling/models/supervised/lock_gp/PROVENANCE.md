# LOCK-GP reference implementation

`blosum50.py`, `exact_gp.py`, `lock_kernel.py`, and `utils.py` were copied from
[generatebio/lock_gp](https://github.com/generatebio/lock_gp) at commit
`df384fe24c26ebc3ac4a8aab49809d66104f7e8e` (Apache-2.0). Only the two
imports in `lock_kernel.py` were changed to package-relative imports.
`predictor.py` and `tokenizer.py` provide the ProteinGen integration. The upstream license is in `LICENSE`.
