"""Modeling API: probabilistic models, guidance, and model wrappers."""

from .probability_model import ProbabilityModel, SimplexValuedProbabilityModel
from .generative_modeling import (
    GenerativeModel,
    GenerativeModelWithEmbedding,
    TransitionFunc,
    LogitFormatter,
    PassThroughLogitFormatter,
    MaskedModelLogitFormatter,
)
from .predictive_modeling import (
    SimplexValuedPredictiveModel,
    IndependentTargets,
    MarginalImputationPredictor,
    PredictiveModel,
    categorical_binary_logits,
    binary_logits,
    point_estimate_binary_logits,
    gaussian_binary_logits,
    LinearProbe,
    OneHotMLP,
    OneHotFeatureProjection,
    EmbeddingMLP,
    PairwiseLinearModel,
    pca_embed_init,
)
from .guide import (
    PreparedGuidanceInput,
    GuidanceProjection,
    LinearGuidanceProjection,
    TAG,
    DEG,
)
from .models import (
    ESMC,
    ESM3,
    ESM3IF,
    ESMForgeAPI,
    DPLM2,
    DPLM2Tokenizer,
    MPNNTokenizer,
)

__all__ = [
    "ProbabilityModel",
    "SimplexValuedProbabilityModel",
    "SimplexValuedPredictiveModel",
    "GenerativeModel",
    "GenerativeModelWithEmbedding",
    "TransitionFunc",
    "LogitFormatter",
    "PassThroughLogitFormatter",
    "MaskedModelLogitFormatter",
    "MPNNTokenizer",
    "IndependentTargets",
    "MarginalImputationPredictor",
    "PredictiveModel",
    "categorical_binary_logits",
    "binary_logits",
    "point_estimate_binary_logits",
    "gaussian_binary_logits",
    "LinearProbe",
    "OneHotMLP",
    "OneHotFeatureProjection",
    "EmbeddingMLP",
    "PairwiseLinearModel",
    "pca_embed_init",
    "PreparedGuidanceInput",
    "GuidanceProjection",
    "LinearGuidanceProjection",
    "TAG",
    "DEG",
    "ESMC",
    "ESM3",
    "ESM3IF",
    "ESMForgeAPI",
    "DPLM2",
    "DPLM2Tokenizer",
]

try:
    from .models import LOCKGP as LOCKGP, LOCKGPTokenizer as LOCKGPTokenizer

    __all__.extend(["LOCKGP", "LOCKGPTokenizer"])
except ImportError:
    pass

try:
    from .models import ProGen3

    __all__.append("ProGen3")
except ImportError:
    pass

try:
    from .models import ProteinMPNN

    __all__.append("ProteinMPNN")
except ImportError:
    pass

try:
    from .models import PreTrainedStabilityPredictor

    __all__.append("PreTrainedStabilityPredictor")
except ImportError:
    pass
