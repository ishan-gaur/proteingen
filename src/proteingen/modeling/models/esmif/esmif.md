# ESM-IF1 implementation

Conditioning caches the GVP structure encoder output, its padding mask, and the residue-to-decoder index map. ProteinGen expands these tensors over batches of reveal states. Both input paths use the same causal Transformer layers and final vocabulary projection. For soft inputs the decoder accepts token embeddings before scaling and positional encoding. Fixed start and chain-break slots use their pretrained embeddings.

The private `_fair_esm` package contains the MIT-licensed inference layers from [fair-esm revision 2b36991](https://github.com/facebookresearch/esm/tree/2b369911bb5b4b0dda914521b9475cad1656b2ac). Imports are relative so the legacy layers coexist with modern `esm`. The encoder uses ProteinGen's tokenizer IDs. The decoder accepts embedded tokens for the differentiable path. Checkpoint key translation follows upstream's loader. PyTorch Geometric supplies the graph message-passing implementation.

The monomer and two-chain parity tests compare raw logits and progressive teacher-forced scores to recorded outputs from that revision and the released 142M checkpoint. Set `ESMIF1_CHECKPOINT` to the local checkpoint when running the tests. The fixture records coordinates, residue identities and the upstream vocabulary.
