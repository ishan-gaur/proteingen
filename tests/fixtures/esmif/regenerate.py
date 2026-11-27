"""Run in upstream fair-esm's environment: python regenerate.py CHECKPOINT OUTPUT.

Reference revision 2b369911bb5b4b0dda914521b9475cad1656b2ac. For newer PyTorch
versions, allow the published checkpoint's argparse.Namespace during loading.
Upstream fair-esm imports Biotite's legacy filter_backbone name.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import esm
from esm.inverse_folding.util import CoordBatchConverter


@torch.inference_mode()
def main(checkpoint: Path, output: Path) -> None:
    with torch.serialization.safe_globals([argparse.Namespace]):
        model, alphabet = esm.pretrained.load_model_and_alphabet_local(checkpoint)
    model.eval()
    rng = np.random.default_rng(814)
    xyz = rng.normal(size=(7, 3, 3)).astype(np.float32)
    xyz += 2 * np.arange(7, dtype=np.float32)[:, None, None]
    seq = "AYCGWQL"
    cases = []
    for chains in ("AAAAAAA", "AAABBBB"):
        coords = []
        prefix = [alphabet.get_idx("<cath>")]
        positions = []
        for i, (chain, aa) in enumerate(zip(chains, seq, strict=True)):
            if i and chain != chains[i - 1]:
                coords.extend([np.full((3, 3), np.nan)] * 10)
                prefix.extend([alphabet.padding_idx] * 10)
            positions.append(len(coords))
            coords.append(xyz[i])
            prefix.append(alphabet.get_idx(aa))
        converter = CoordBatchConverter(alphabet)
        padded, confidence, _, _, mask = converter(
            [(np.asarray(coords, np.float32), None, None)]
        )
        logits, _ = model(padded, mask, confidence, torch.tensor([prefix[:-1]]))
        cases.append({"chains": chains, "logits": logits[0].T[positions].tolist()})
    fixture = {
        "sequence": seq,
        "xyz": xyz.tolist(),
        "alphabet": alphabet.all_toks,
        "cases": cases,
    }
    output.write_text(json.dumps(fixture, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.checkpoint, args.output)
