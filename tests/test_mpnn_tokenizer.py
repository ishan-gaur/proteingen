import importlib.util
import torch
from pathlib import Path
from transformers import PreTrainedTokenizerBase


def _load_mpnn_tokenizer_class():
    path = (
        Path(__file__).parents[1]
        / "src"
        / "proteingen"
        / "modeling"
        / "models"
        / "mpnn"
        / "tokenizer.py"
    )
    spec = importlib.util.spec_from_file_location("mpnn_tokenizer", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MPNNTokenizer


MPNNTokenizer = _load_mpnn_tokenizer_class()


def test_mpnn_tokenizer_is_hf_tokenizer():
    tokenizer = MPNNTokenizer(include_mask_token=True)

    assert isinstance(tokenizer, PreTrainedTokenizerBase)
    assert tokenizer.vocab_size == 22
    assert tokenizer.vocab["A"] == 0
    assert tokenizer.vocab["X"] == 20
    assert tokenizer.unk_token_id == 20
    assert tokenizer.pad_token_id == 20
    assert tokenizer.mask_token_id == 21
    assert tokenizer.vocab["<mask>"] == 21


def test_mpnn_tokenizer_encodes_and_decodes_legacy_ids():
    tokenizer = MPNNTokenizer(include_mask_token=True)

    encoded = tokenizer.encode("ACDX")
    assert encoded == [0, 4, 3, 20]
    assert tokenizer.decode(encoded) == "ACDX"
    assert tokenizer.decode(torch.tensor(encoded)) == "ACDX"


def test_mpnn_tokenizer_batches_with_padding():
    tokenizer = MPNNTokenizer(include_mask_token=True)

    batch = tokenizer(["AA", "AAAA"], padding=True, return_tensors="pt")

    assert batch["input_ids"].tolist() == [
        [0, 0, tokenizer.pad_token_id, tokenizer.pad_token_id],
        [0, 0, 0, 0],
    ]
    assert batch["attention_mask"].tolist() == [
        [1, 1, 0, 0],
        [1, 1, 1, 1],
    ]


def test_mpnn_tokenizer_preserves_literal_mask_token():
    tokenizer = MPNNTokenizer(include_mask_token=True)

    encoded = tokenizer.encode("A<mask>C")

    assert encoded == [0, tokenizer.mask_token_id, 4]
    assert tokenizer.decode(encoded) == "A<mask>C"
