"""ESM-IF1 structure-conditioned autoregressive sequence model."""

from argparse import Namespace
from pathlib import Path
from typing import TypedDict

import biotite.structure as bts
import numpy as np
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from torch import Tensor, nn
from torch.nn import functional as F
from transformers import PreTrainedTokenizerFast

from proteingen.data import PDBStructure
from ...generative_modeling import (
    GenerativeModelWithEmbedding,
    MaskedModelLogitFormatter,
)
from ._fair_esm.gvp_transformer_encoder import GVPTransformerEncoder
from ._fair_esm.transformer_decoder import TransformerDecoder

CHECKPOINT = "esm_if1_gvp4_t16_142M_UR50"


class ESMIF1Conditioning(TypedDict):
    structure: PDBStructure


def _tokenizer() -> PreTrainedTokenizerFast:
    # The released checkpoint's invariant-GVP alphabet, including alignment filler.
    tokens = [
        "<null_0>",
        "<pad>",
        "<eos>",
        "<unk>",
        *"LAGVSERTIDPKQNFYMHWCXBUZO.-",
        "<null_1>",
        "<mask>",
        "<cath>",
        "<af2>",
    ]
    backend = Tokenizer(
        models.WordLevel({t: i for i, t in enumerate(tokens)}, unk_token="<unk>")
    )
    backend.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    backend.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        mask_token="<mask>",
        unk_token="<unk>",
        additional_special_tokens=["<cath>", "<af2>", "<eos>"],
    )


def _load_weights(checkpoint: str, tokenizer: PreTrainedTokenizerFast) -> nn.Module:
    with torch.serialization.safe_globals([Namespace]):
        if checkpoint == CHECKPOINT:
            payload = torch.hub.load_state_dict_from_url(
                f"https://dl.fbaipublicfiles.com/fair-esm/models/{CHECKPOINT}.pt",
                map_location="cpu",
                weights_only=True,
            )
        else:
            payload = torch.load(
                Path(checkpoint), map_location="cpu", weights_only=True, mmap=True
            )
    args = payload["args"]
    network = nn.Module()

    def embedding(width: int) -> nn.Embedding:
        return nn.Embedding(len(tokenizer), width, padding_idx=tokenizer.pad_token_id)

    network.encoder = GVPTransformerEncoder(
        args, tokenizer, embedding(args.encoder_embed_dim)
    )
    network.decoder = TransformerDecoder(
        args, tokenizer, embedding(args.decoder_embed_dim)
    )
    # Upstream's published checkpoint predates the public module names.
    replacements = {
        "W_v": "embed_graph.embed_node",
        "W_e": "embed_graph.embed_edge",
        "embed_scores.0": "embed_confidence",
        "embed_score.": "embed_graph.embed_confidence.",
        "seq_logits_projection.": "",
        "embed_ingraham_features": "embed_dihedrals",
        "embed_gvp_in_local_frame.0": "embed_gvp_output",
        "embed_features_in_local_frame.0": "embed_gvp_input_features",
    }
    state = {}
    for key, value in payload["model"].items():
        if "version" in key:
            continue
        for old, new in replacements.items():
            key = key.replace(old, new)
        state[key] = value
    network.load_state_dict(state, strict=True)
    return network


class ESMIF1(GenerativeModelWithEmbedding):
    """S: batch, P: residues, L: decoder slots including spacers, D: width, T: vocabulary."""

    def __init__(self, checkpoint: str = CHECKPOINT):
        tokenizer = _tokenizer()
        network = _load_weights(checkpoint, tokenizer)
        super().__init__(network, tokenizer, MaskedModelLogitFormatter(tokenizer))
        self.EMB_DIM = network.decoder.embed_dim
        self.OUTPUT_DIM = len(tokenizer)
        self._checkpoint = checkpoint

    def _save_args(self) -> dict:
        return {"checkpoint": self._checkpoint}

    def preprocess_observations(
        self, observations: ESMIF1Conditioning
    ) -> dict[str, Tensor]:
        structure = observations["structure"]
        atoms = structure.atom_array
        atoms = atoms[bts.filter_amino_acids(atoms)]
        starts = bts.get_residue_starts(atoms, add_exclusive_stop=True)
        if len(starts) < 2:
            raise ValueError("ESM-IF1 requires a protein backbone")
        # Extract N, CA, C without reading any residue identity into the encoder.
        coords = np.full((len(starts) - 1, 3, 3), np.inf, dtype=np.float32)
        for i, (a, b) in enumerate(zip(starts[:-1], starts[1:])):
            residue = atoms[a:b]
            for j, name in enumerate(("N", "CA", "C")):
                matches = residue.coord[residue.atom_name == name]
                if len(matches) > 1:
                    raise ValueError(f"Multiple {name} atoms at residue {i}")
                if len(matches):
                    coords[i, j] = matches[0]
        coords[~np.isfinite(coords).all(axis=(1, 2))] = np.inf
        chains = atoms.chain_id[starts[:-1]]
        breaks = np.r_[False, chains[1:] != chains[:-1]]
        slots = np.arange(len(chains)) + 10 * np.cumsum(breaks)
        index = torch.as_tensor(
            slots, device=self.device
        )  # [P] residue -> decoder slot
        xyz = torch.full(
            (int(slots[-1]) + 3, 3, 3), torch.nan, device=self.device
        )  # [L+2,3,3]
        xyz[[0, -1]] = torch.inf  # Legacy encoder boundary coordinates.
        xyz[index + 1] = torch.as_tensor(coords, device=self.device)
        pad = xyz[:, 0, 0].isnan()  # [L+2] chain-break slots
        confidence = (
            xyz.isfinite().all(dim=-1).all(dim=-1).float() - pad.float()
        )  # [L+2]
        enc = self.model.encoder(xyz[None], pad[None], confidence[None])
        return {"features": enc["encoder_out"][0][:, 0], "padding": pad, "slots": index}

    def _features(
        self,
        ids: Tensor,
        soft_embeddings: Tensor | None,
        features: Tensor,
        padding: Tensor,
        slots: Tensor,
    ) -> Tensor:
        # All batch rows condition on the same structure. Base collation tiles the cache.
        positions = slots[0]  # [P] unbatched residue -> slot map
        if ids.shape[1] != len(positions):
            raise ValueError(
                "Sequence length must equal the number of protein residues"
            )
        decoder = self.model.decoder
        tokens = ids.new_full(
            (len(ids), features.shape[1] - 2), self.tokenizer.pad_token_id
        )  # [S,L]
        tokens[:, positions] = ids
        previous = F.pad(
            tokens[:, :-1], (1, 0), value=self.tokenizer.convert_tokens_to_ids("<cath>")
        )  # [S,L]
        embeddings = None
        if soft_embeddings is not None:
            embeddings = decoder.embed_tokens(
                previous
            )  # [S,L,D] start and spacer embeddings
            # Shift in decoder-slot space, including the input before a chain break.
            embeddings[:, positions[:-1] + 1] = soft_embeddings[:, :-1]
        encoder_out = {
            "encoder_out": [features.transpose(0, 1)],
            "encoder_padding_mask": [padding],
        }
        hidden, _ = decoder.extract_features(
            previous, encoder_out, token_embeddings=embeddings
        )  # [S,L,D]
        return hidden[:, positions]  # [S,P,D]

    def forward(self, seq_SP: Tensor, **kwargs) -> Tensor:
        if not kwargs:
            kwargs = self._conditioning(seq_SP)
        return self.embedding_to_outputs(self._features(seq_SP, None, **kwargs))

    def _conditioning(self, seq: Tensor) -> dict[str, Tensor]:
        if self.observations is None:
            raise ValueError(
                "ESM-IF1 requires a structure via conditioned_on or set_condition_"
            )
        return self.collate_observations(seq, self.observations)

    def differentiable_embedding(self, ohe_seq_SPT: Tensor) -> Tensor:
        ids = ohe_seq_SPT.argmax(-1)  # [S,P] positional and padding metadata
        weight = self.model.decoder.embed_tokens.weight  # [T,D]
        embeddings = ohe_seq_SPT.to(weight.dtype) @ weight  # [S,P,D]
        return self._features(ids, embeddings, **self._conditioning(ids))

    def embedding_to_outputs(self, embedding_SPD: Tensor) -> Tensor:
        return self.model.decoder.output_layer(
            embedding_SPD
        )  # [S,P,T] unformatted logits
