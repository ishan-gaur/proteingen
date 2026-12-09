from abc import ABC

import torch
from torch import nn

from ...predictive_modeling import SimplexValuedPredictiveModel


class OneHotMLP(SimplexValuedPredictiveModel, ABC):
    """MLP operating on one-hot encoded sequences.

    Receives OHE input from SimplexValuedPredictiveModel.get_log_probs, flattens across
    all positions, and passes through an MLP. Subclasses implement
    format_raw_to_logits to convert the MLP output to binary logits.

    Tensor Dimension Labels:
        S: batch (sample) index
        P: position in sequence
        T: token dimension (one-hot / vocab size)
        O: output dimension
    """

    def __init__(
        self,
        tokenizer,
        sequence_length: int,
        model_dim: int,
        n_layers: int,
        output_dim: int,
        dropout: float = 0.0,
    ):
        super().__init__(tokenizer)
        self.vocab_size = tokenizer.vocab_size
        self.sequence_length = sequence_length
        self.model_dim = model_dim
        self.n_layers = n_layers
        self.output_dim = output_dim
        self.dropout = dropout

        layers: list[nn.Module] = [
            nn.Linear(self.sequence_length * self.vocab_size, self.model_dim)
        ]
        for _ in range(n_layers - 1):
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            layers.append(nn.Linear(self.model_dim, self.model_dim))
        layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(self.model_dim, self.output_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, ohe_seq_SPT: torch.FloatTensor) -> torch.FloatTensor:
        x_SPxT = ohe_seq_SPT.reshape(ohe_seq_SPT.size(0), -1)
        return self.layers(x_SPxT)
