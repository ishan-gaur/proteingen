"""Character tokenizer in the reference LOCK-GP alphabet order."""

from pathlib import Path

from transformers import PreTrainedTokenizer

from .blosum50 import get_blosum50_matrix


class LOCKGPTokenizer(PreTrainedTokenizer):
    """One token per residue in the reference 20-amino-acid-plus-gap alphabet."""

    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, **kwargs):
        alphabet, _ = get_blosum50_matrix()
        self.alphabet = tuple(alphabet)
        self._vocab = {aa: i for i, aa in enumerate(alphabet)}
        super().__init__(unk_token="-", pad_token="-", **kwargs)

    @property
    def vocab_size(self) -> int:
        return len(self.alphabet)

    @property
    def vocab(self) -> dict[str, int]:
        return self.get_vocab()

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def _tokenize(self, text: str) -> list[str]:
        return list(text)

    def _convert_token_to_id(self, token: str) -> int:
        if token not in self._vocab:
            raise ValueError(f"Unsupported LOCK-GP residue: {token!r}")
        return self._vocab[token]

    def _convert_id_to_token(self, index: int) -> str:
        return self.alphabet[int(index)]

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        return "".join(tokens)

    def build_inputs_with_special_tokens(
        self, token_ids_0: list[int], token_ids_1: list[int] | None = None
    ) -> list[int]:
        return token_ids_0 if token_ids_1 is None else token_ids_0 + token_ids_1

    def save_vocabulary(self, save_directory: str, filename_prefix: str | None = None):
        import json

        name = (
            "vocab.json" if filename_prefix is None else f"{filename_prefix}-vocab.json"
        )
        path = Path(save_directory) / name
        path.write_text(json.dumps(self.get_vocab(), indent=2) + "\n")
        return (str(path),)
