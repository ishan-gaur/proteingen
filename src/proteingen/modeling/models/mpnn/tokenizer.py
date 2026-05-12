import json
import os
from typing import Any

from atomworks.constants import DICT_THREE_TO_ONE, UNKNOWN_AA
from mpnn.transforms.feature_aggregation.token_encodings import (
    MPNN_TOKEN_ENCODING,
)
from transformers import PreTrainedTokenizer


class MPNNTokenizer(PreTrainedTokenizer):
    """Tokenizer using ProteinMPNN's amino acid vocabulary.

    Maps single-letter amino acid sequences to/from PMPNN token indices.
    Default vocabulary: 20 standard amino acids + UNK (X), indexed 0-20.
    Optionally appends a ``<mask>`` token as an extra ID for guidance setups
    that need explicit mask semantics at the tokenizer level.

    Follows HuggingFace tokenizer conventions:
        - encode(sequence) -> list[int]
        - decode(token_ids) -> str
        - __call__(sequences) -> dict with 'input_ids' tensor
        - vocab_size property
    """

    model_input_names = ["input_ids", "attention_mask"]

    def __init__(
        self,
        include_mask_token: bool = False,
        mask_token: str = "<mask>",
        **kwargs: Any,
    ):

        three_to_idx = MPNN_TOKEN_ENCODING.token_to_idx

        # Build one-letter <-> index mappings
        self._one_to_idx: dict[str, int] = {}
        self._idx_to_one: dict[int, str] = {}
        for three_letter, idx in three_to_idx.items():
            one_letter = DICT_THREE_TO_ONE.get(
                str(three_letter), DICT_THREE_TO_ONE[UNKNOWN_AA]
            )
            self._one_to_idx[one_letter] = int(idx)
            self._idx_to_one[int(idx)] = one_letter

        self._vocab_size = len(three_to_idx)

        if include_mask_token:
            if mask_token in self._one_to_idx:
                raise ValueError(
                    f"mask_token {mask_token!r} already exists in PMPNN vocabulary"
                )
            self._one_to_idx[mask_token] = self._vocab_size
            self._idx_to_one[self._vocab_size] = mask_token
            self._vocab_size += 1

        kwargs.setdefault("unk_token", "X")
        kwargs.setdefault("pad_token", "X")
        if include_mask_token:
            kwargs.setdefault("mask_token", mask_token)

        super().__init__(**kwargs)

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def vocab(self) -> dict[str, int]:
        """Token-to-index mapping, compatible with HF tokenizer interface."""
        return self.get_vocab()

    def get_vocab(self) -> dict[str, int]:
        return dict(self._one_to_idx)

    def _tokenize(self, text: str) -> list[str]:
        """Split a protein string into one-letter AA tokens.

        If this tokenizer has a mask token, preserve literal ``<mask>`` spans as
        single tokens instead of splitting them into characters.
        """
        tokens: list[str] = []
        mask = self.mask_token
        i = 0
        while i < len(text):
            if mask is not None and text.startswith(mask, i):
                tokens.append(mask)
                i += len(mask)
            else:
                tokens.append(text[i])
                i += 1
        return tokens

    def _convert_token_to_id(self, token: str) -> int:
        return self._one_to_idx.get(token, self.unk_token_id)

    def _convert_id_to_token(self, index: int) -> str:
        return self._idx_to_one.get(int(index), self.unk_token)

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        return "".join(tokens)

    def build_inputs_with_special_tokens(
        self, token_ids_0: list[int], token_ids_1: list[int] | None = None
    ) -> list[int]:
        if token_ids_1 is None:
            return list(token_ids_0)
        return list(token_ids_0) + list(token_ids_1)

    def save_vocabulary(
        self, save_directory: str, filename_prefix: str | None = None
    ) -> tuple[str]:
        filename = (
            "vocab.json" if filename_prefix is None else f"{filename_prefix}-vocab.json"
        )
        path = os.path.join(save_directory, filename)
        with open(path, "w") as f:
            json.dump(self.get_vocab(), f, indent=2, sort_keys=True)
            f.write("\n")
        return (path,)

    def __call__(self, *args: Any, **kwargs: Any):
        """Tokenize inputs, returning PyTorch tensors by default for legacy callers."""
        kwargs.setdefault("return_tensors", "pt")
        return super().__call__(*args, **kwargs)
