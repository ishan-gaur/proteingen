"""Dataset and noise utilities for training generative and predictive protein models."""

import math
import random
from itertools import pairwise
from typing import Any, Callable, Optional, List, Dict, Optional
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset

from transformers import PreTrainedTokenizerBase
from proteingen.modeling.probability_model import ProbabilityModel


# ── Noise functions ──────────────────────────────────────────────────────────

# (input_ids_1D, t) -> noised_input_ids_1D
NoiseFn = Callable[[torch.LongTensor, float], torch.LongTensor]


def get_mask_noise_fn(tokenizer: PreTrainedTokenizerBase) -> NoiseFn:
    """
    At t=1 nothing is masked; at t=0 everything maskable is masked.
    Uses ``tokenizer.all_special_ids`` to determine which positions to leave alone
    (CLS, EOS, PAD, MASK, etc.).
    """
    mask_id = tokenizer.vocab["<mask>"]
    special = torch.tensor(tokenizer.all_special_ids)

    def noise(input_ids: torch.LongTensor, t: float) -> torch.LongTensor:
        maskable = ~torch.isin(input_ids, special)
        to_mask = maskable & (torch.rand(input_ids.shape) > t)
        out = input_ids.clone()
        out[to_mask] = mask_id
        return out

    return noise


def get_uniform_noise_fn(tokenizer: PreTrainedTokenizerBase) -> NoiseFn:
    """Mutate non-special positions independently to a uniformly sampled non-special token.

    At t=1 nothing is mutated; at t=0 everything mutatable is resampled.
    Uses ``tokenizer.all_special_ids`` to determine which positions to leave alone
    (CLS, EOS, PAD, MASK, etc.).
    """
    special = torch.tensor(tokenizer.all_special_ids)

    # prepare a vector with uniform probs for each token to be used later for
    # sampling mutations
    uniform_probs = torch.arange(tokenizer.vocab_size).float()
    special_toks = torch.isin(uniform_probs, special)
    uniform_probs[special_toks] = 0.0
    uniform_probs[~special_toks] = 1.0
    uniform_probs /= uniform_probs.sum()

    def noise(input_ids: torch.LongTensor, t: float) -> torch.LongTensor:
        mutatable = ~torch.isin(input_ids, special)
        to_resample = mutatable & (torch.rand(input_ids.shape) > t)
        out = input_ids.clone()
        n_resample = to_resample.sum()
        if n_resample == 0:
            return out
        out[to_resample] = torch.multinomial(
            uniform_probs, to_resample.sum(), replacement=True
        )
        return out

    return noise


def no_noise(input_ids: torch.LongTensor, t: float) -> torch.LongTensor:
    """Identity noise function — returns input unchanged."""
    return input_ids


# ── Time Samplers ──────────────────────────────────────────────────────────

# () -> float in [0, 1]
TimeSampler = Callable[[], float]


def fully_unmasked() -> float:
    """Time sampler that always returns t=1 (no masking)."""
    return 1.0


def uniform_time() -> float:
    """Time sampler that returns t ~ Uniform(0, 1)."""
    return random.random()


# ── Dataset ──────────────────────────────────────────────────────────────────

@dataclass
class ProteinDatasetBatch:
    input_ids: torch.tensor
    times: torch.tensor
    target_ids: Optional[torch.tensor]
    observations: Optional[Dict[str, torch.tensor]]
    labels: Optional[torch.tensor]

    def to(self, device: Optional[torch.device], dtype: Optional[torch.dtype]):
        if device is not None:
            self.input_ids = self.input_ids.to(device)
            self.times = self.times.to(device)
            self.target_ids = self.target_ids.to(device) if self.target_ids is not None else None
            self.observations = {k: v.to(device) for k, v in self.observations.items()} if self.observations is not None else None
            self.labels = self.labels.to(device) if self.labels is not None else None
        if dtype is not None:
            # input/target_ids should always be longs so we leave them be
            self.times = self.times.to(dtype)
            self.observations = {k: v.to(dtype) for k, v in self.observations.items()} if self.observations is not None else None
            self.labels = self.labels.to(dtype) if self.labels is not None else None
        return self


class ProteinDataset(Dataset):
    """Raw protein data: sequences, observations (conditioning variables), and labels.

    Stores raw data only — all model-specific transforms (tokenization,
    observation preprocessing, noising, padding) happen in the collator
    returned by :meth:`collator`.

    Args:
        sequences: Amino acid strings.
        observations: Dict mapping names to per-sample lists (e.g. structures,
            temperatures). Each value must be indexable with the same length
            as ``sequences``.
        labels: Per-sample targets. Shape ``(N,)`` or ``(N, n_targets)``.
    """

    def __init__(
        self,
        sequences: list[str],
        observations: Optional[dict[str, list[Any]]] = None,
        labels: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.sequences = sequences
        self.observations = observations or {}
        self.labels = labels

        n = len(sequences)
        for key, vals in self.observations.items():
            if len(vals) != n:
                raise ValueError(
                    f"Observation '{key}' has {len(vals)} items, expected {n}"
                )
        if self.labels is not None and len(self.labels) != n:
            raise ValueError(f"Labels has {len(self.labels)} items, expected {n}")

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {"sequence": self.sequences[idx]}
        if self.observations:
            item["observations"] = {k: v[idx] for k, v in self.observations.items()}
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item

    def select(self, indices: list[int] | torch.Tensor) -> "ProteinDataset":
        """Select rows, preserving labels and every observation alongside sequences.

        Accepts one-dimensional integer indices or a boolean mask. Row order and
        duplicates are preserved. Observation objects are shared, not deep-copied.
        The result retains the dataset API, including ``collator``.
        """
        rows = torch.arange(len(self))[indices].tolist()  # [N_selected] - row indices
        return ProteinDataset(
            sequences=[self.sequences[i] for i in rows],
            observations={
                key: [values[i] for i in rows]
                for key, values in self.observations.items()
            },
            labels=None if self.labels is None else self.labels[rows],
        )

    def split(
        self,
        *,
        n_splits: int | None = None,
        train_size: int | float = -1,  # noqa: PYI041 - counts and fractions differ
        val_size: int | float = 0,  # noqa: PYI041 - counts and fractions differ
        test_size: int | float = -1,  # noqa: PYI041 - counts and fractions differ
        disjoint: bool = True,
        seed: int | None = None,
    ) -> list[tuple["ProteinDataset", "ProteinDataset | None", "ProteinDataset"]]:
        """Draw train/val/test datasets; val is None when val_size=0 (default).

        Sizes are integer counts or fractions of the full dataset. -1 infers
        the remainder; val_size=-1 requires explicit train and test sizes.
        Explicit sizes must sum to the dataset size before rounding.

        With disjoint=True, n_splits alone partitions all rows into test folds;
        a test size alone creates as many disjoint test sets as fit. Supplying
        both may leave rows never tested, but test sets must fit without overlap.
        With disjoint=False, provide n_splits and a size to draw independent
        holdouts. Train/val/test are always disjoint within each split.

        Validation is a second, single split of each non-test dataset. Fractions
        round to the nearest row; training takes the remainder. Explicit integer
        training counts are preserved, with validation absorbing rounding instead.
        Validation sets may overlap across folds. All fields are preserved.

        seed=None draws fresh assignments; an integer repeats them for the same
        row order, without changing the global torch RNG. Splitting is by row,
        without grouping duplicate sequences.
        """
        n = len(self)

        def _split_size(size: float, *, allow_zero: bool = False) -> float | None:
            """Resolve a row count, a fraction, or -1 (infer later)."""
            if type(size) is int and size == -1:
                return None
            if allow_zero and type(size) in (int, float) and size == 0:
                return 0
            if type(size) is int and 0 < size < n:
                return size
            if type(size) is float and 0 < size < 1:
                return size * n
            raise ValueError(
                "Sizes must be counts, fractions in (0, 1), or -1; validation may be 0"
            )

        n_train = _split_size(train_size)
        n_val = _split_size(val_size, allow_zero=True)
        n_test = _split_size(test_size)
        if n_val is None:
            if n_train is None or n_test is None:
                raise ValueError("Inferring val_size requires train_size and test_size")
            n_val = n - n_train - n_test
        if n_val < 0:
            raise ValueError("Validation does not fit alongside training and test")
        combined_size = None if n_train is None else n_train + n_val
        outer = self._split_train_test(
            n_splits=n_splits,
            n_train=combined_size,
            n_test=n_test,
            disjoint=disjoint,
            seed=seed,
        )
        splits = []
        for i, (train, test) in enumerate(outer):
            val = None
            if n_val:
                exact_train = type(train_size) is int and train_size > 0
                train, val = train._split_train_test(
                    n_splits=1,
                    n_train=n_train if exact_train else None,
                    n_test=None if exact_train else round(n_val),
                    seed=None if seed is None else seed + i + 1,
                )[0]
            splits.append((train, val, test))
        return splits

    def _split_train_test(
        self,
        *,
        n_splits: int | None = None,
        n_train: float | None = None,
        n_test: float | None = None,
        disjoint: bool = True,
        seed: int | None = None,
    ) -> list[tuple["ProteinDataset", "ProteinDataset"]]:
        """Draw two-way splits from resolved counts, training on the test complement."""
        n = len(self)
        if n_splits is not None and (type(n_splits) is not int or n_splits < 1):
            raise ValueError("n_splits must be a positive integer")
        if (
            n_train is not None
            and n_test is not None
            and not math.isclose(n_train + n_test, n)
        ):
            raise ValueError("train_size and test_size must cover the dataset")
        if n_test is None and n_train is not None:
            n_test = n - n_train
        if n_test is None:
            if n_splits is None or not disjoint:
                raise ValueError("Provide a size, or n_splits with disjoint=True")
            n_test = n / n_splits
        if n_test <= 0:
            raise ValueError("Splitting requires nonempty training and test sets")
        if n_splits is None:
            if not disjoint:
                raise ValueError("Independent holdouts require n_splits")
            ratio = n / n_test
            n_splits = (
                round(ratio) if math.isclose(ratio, round(ratio)) else math.floor(ratio)
            )
        if disjoint:
            if n_splits * n_test > n and not math.isclose(n_splits * n_test, n):
                raise ValueError("Disjoint test sets do not fit in the dataset")
            boundaries = [round(i * n_test) for i in range(n_splits + 1)]
            counts = [end - start for start, end in pairwise(boundaries)]
        else:
            counts = [round(n_test)] * n_splits
        if not counts or min(counts) < 1 or max(counts) >= n:
            raise ValueError("Splitting requires nonempty training and test sets")

        generator = torch.Generator()
        if seed is None:
            generator.seed()
        else:
            generator.manual_seed(seed)
        if disjoint:
            order = torch.randperm(n, generator=generator)  # [N] - shuffled row indices
        splits = []
        offset = 0
        for count in counts:
            if disjoint:
                rows = order[offset : offset + count]  # [N_test] - disjoint test rows
                offset += count
            else:
                rows = torch.randperm(n, generator=generator)[
                    :count
                ]  # [N_test] - independent test rows
            test = torch.zeros(n, dtype=torch.bool)  # [N] - test membership
            test[rows] = True
            splits.append((self.select(~test), self.select(test)))
        return splits

    def collator(
        self,
        model: ProbabilityModel,
        noise_fn: NoiseFn,
        time_sampler: TimeSampler,
        rename_obs_keys: Optional[dict[str, str]] = None,
    ) -> Callable[[list[dict[str, Any]]], ProteinDatasetBatch]:
        """Build a collate_fn that tokenizes, noises, and preprocesses per batch.

        Args:
            model: Provides ``.tokenizer`` and ``.preprocess_observations`` (batched).
            noise_fn: ``(input_ids_1D, t) -> noised_input_ids_1D``. Use
                :func:`get_mask_noise_fn` for MLM training or :func:`no_noise`
                for clean inputs.
            time_sampler: ``() -> float`` in ``[0, 1]``. Use :func:`uniform_time`
                or :func:`fully_unmasked`.
            rename_obs_keys: ``{model_kwarg: dataset_key}`` for renaming
                observation keys. If ``None``, dataset keys are passed through
                as model kwargs.

        Returns:
            A collate_fn producing a ProteinDatasetBatch with:
                - ``input_ids``:    ``(B, L)`` — tokenized, optionally noised
                - ``times``:        ``(B,)`` — sampled noise times
                - ``target_ids``:   ``(B, L)`` — tokenized original sequences
                - ``observations``: dict ready for ``model.forward(**obs)``
                - ``labels``:       ``(B, ...)`` or ``None``
        """
        tokenizer = model.tokenizer

        def collate_fn(items: list[dict[str, Any]]) -> ProteinDatasetBatch:
            sequences = [item["sequence"] for item in items]

            # Tokenize + pad to longest in batch
            encoded = tokenizer(sequences, padding=True, return_tensors="pt")
            target_ids = encoded["input_ids"].clone()
            input_ids = encoded["input_ids"]

            # Noise each sequence independently
            times = []
            for i in range(input_ids.size(0)):
                t = time_sampler()
                times.append(t)
                input_ids[i] = noise_fn(input_ids[i], t)
            times = torch.tensor(times)

            # Preprocess observations (batched)
            observations: dict[str, Any] = {}
            if "observations" in items[0]:
                if rename_obs_keys is not None:
                    # {model_kwarg: dataset_key} → {model_kwarg: [values...]}
                    batched = {
                        model_key: [item["observations"][dataset_key] for item in items]
                        for model_key, dataset_key in rename_obs_keys.items()
                    }
                else:
                    # Pass through dataset keys as-is
                    batched = {
                        key: [item["observations"][key] for item in items]
                        for key in items[0]["observations"]
                    }
                observations = model.preprocess_observations(batched)

            # Labels
            labels = None
            if "labels" in items[0]:
                labels = torch.stack([item["labels"] for item in items])

            return ProteinDatasetBatch(
                input_ids=input_ids,
                times=times,
                target_ids=target_ids,
                observations=observations,
                labels=labels,
            )

        return collate_fn


# ── FASTA utilities ──────────────────────────────────────────────────────────


def read_fasta(path: str) -> list[tuple[str, str]]:
    """Read a FASTA file, returning (header, sequence) pairs.

    Concatenates multi-line sequences. Does not modify sequences
    (gaps, lowercase, etc. are preserved).
    """
    entries: list[tuple[str, str]] = []
    header = ""
    seq_parts: list[str] = []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if header or seq_parts:
                    entries.append((header, "".join(seq_parts)))
                header = line[1:]
                seq_parts = []
            else:
                seq_parts.append(line)
    if header or seq_parts:
        entries.append((header, "".join(seq_parts)))
    return entries


def aligned_sequences_to_raw(aligned_sequences: list[str]) -> list[str]:
    """Strip gap characters from aligned sequences to get raw AA strings.

    Removes ``-`` and ``.`` characters used in MSA formats.
    """
    return [seq.replace("-", "").replace(".", "") for seq in aligned_sequences]
