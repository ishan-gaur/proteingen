"""ESM-IF1 parity against upstream fair-esm's released checkpoint."""

import json
import os
from pathlib import Path

import biotite.structure as bts
import numpy as np
import pytest
import torch
from torch.nn import functional as F

from proteingen.data import PDBStructure
from proteingen.eval import compute_decoding_log_prob_trajectory
from proteingen.modeling.models.esmif import ESMIF1
from proteingen.modeling.models.esmif.esmif import CHECKPOINT

REFERENCE = json.loads(
    (Path(__file__).parent / "fixtures/esmif/upstream.json").read_text()
)


@pytest.fixture(scope="module")
def model():
    return ESMIF1(os.environ.get("ESMIF1_CHECKPOINT", CHECKPOINT)).eval()


def structure(chains: str) -> PDBStructure:
    xyz = np.array(REFERENCE["xyz"], np.float32)
    seq = REFERENCE["sequence"]
    atoms = bts.AtomArray(len(seq) * 3)
    atoms.coord = xyz.reshape(-1, 3)
    atoms.chain_id = np.repeat(list(chains), 3)
    atoms.res_id = np.repeat(np.arange(len(seq)) + 1, 3)
    atoms.atom_name = np.tile(["N", "CA", "C"], len(seq))
    atoms.res_name = np.repeat(["ALA", "TYR", "CYS", "GLY", "TRP", "GLN", "LEU"], 3)
    return PDBStructure(atoms, np.array(list(chains)), seq)


@pytest.mark.parametrize("reference", REFERENCE["cases"], ids=["monomer", "two_chains"])
def test_upstream_logits_and_trajectory(model, reference):
    target = structure(reference["chains"])
    seq = target.sequence
    ids = model.tokenizer(seq, return_tensors="pt").input_ids  # [1,P]
    expected = torch.tensor(reference["logits"])  # [P,T] fair-esm raw logits
    assert (
        model.tokenizer.convert_ids_to_tokens(range(model.OUTPUT_DIM))
        == REFERENCE["alphabet"]
    )
    with model.conditioned_on({"structure": target}), torch.no_grad():
        torch.testing.assert_close(model(ids)[0], expected, atol=3e-5, rtol=1e-5)
        one_hot = F.one_hot(ids, model.OUTPUT_DIM).float()  # [1,P,T]
        soft_logits = model.embedding_to_outputs(
            model.differentiable_embedding(one_hot)
        )
        torch.testing.assert_close(soft_logits[0], expected, atol=3e-5, rtol=1e-5)
        trajectory = compute_decoding_log_prob_trajectory(
            [seq], model, [torch.arange(len(seq))], batch_size=3
        )
    canonical = model.tokenizer.convert_tokens_to_ids(list("ACDEFGHIKLMNPQRSTVWY"))
    native_lp = expected.gather(1, ids.T).flatten() - expected[:, canonical].logsumexp(
        -1
    )
    torch.testing.assert_close(
        trajectory["decoded_position_log_probs"][0], native_lp, atol=3e-5, rtol=1e-5
    )


def test_soft_input_gradient_is_causal(model):
    target = structure("AAABBBB")
    ids = model.tokenizer(target.sequence, return_tensors="pt").input_ids  # [1,P]
    soft = F.one_hot(ids, model.OUTPUT_DIM).float().requires_grad_()  # [1,P,T]
    with model.conditioned_on({"structure": target}):
        logits = model.embedding_to_outputs(model.differentiable_embedding(soft))
        (grad,) = torch.autograd.grad(logits[0, 4, ids[0, 4]], soft)  # [1,P,T]
    assert torch.isfinite(grad).all() and grad[:, :4].abs().sum() > 0
    assert torch.count_nonzero(grad[:, 4:]) == 0


def test_sample_through_public_interface(model):
    from proteingen.sampling import sample

    with model.conditioned_on({"structure": structure("AAABBBB")}), torch.no_grad():
        result = sample(
            model, ["<mask>" * 7], in_order="left_to_right", live_preview=False
        )
    (sequence,) = result["sequences"]
    assert len(sequence) == 7 and set(sequence) <= set("ACDEFGHIKLMNPQRSTVWY")


def test_load_pdb_and_condition_on_both_chains(model, tmp_path):
    from biotite.structure.io.pdb import PDBFile
    from proteingen.data import load_pdb

    target = structure("AAABBBB")
    pdb = PDBFile()
    target.atom_array.element = np.tile(["N", "C", "C"], 7)
    pdb.set_structure(target.atom_array)
    path = tmp_path / "two_chains.pdb"
    pdb.write(path)
    loaded = load_pdb(str(path))
    assert loaded.sequence == target.sequence
    with torch.no_grad(), model.conditioned_on({"structure": loaded}):
        logits = model(model.tokenizer(loaded.sequence, return_tensors="pt").input_ids)
    assert logits.shape == (1, len(target.sequence), model.OUTPUT_DIM)
