import torch

from proteingen.modeling.models.esm import utils as esm_utils


def test_transformer_stack_post_norm_unpacks_esm_3_2(monkeypatch):
    esm_utils.esm_version_tuple.cache_clear()
    monkeypatch.setattr(esm_utils, "version", lambda _: "3.2.3")

    post_norm_SPD = torch.randn(2, 5, 7)  # post_norm_SPD [S, P, D]
    pre_norm_SPD = torch.randn(2, 5, 7)  # pre_norm_SPD [S, P, D]
    hidden_states = [torch.randn(2, 5, 7)]  # hidden_states list[[S, P, D]]

    out_SPD = esm_utils.transformer_stack_post_norm(
        (post_norm_SPD, pre_norm_SPD, hidden_states)
    )  # out_SPD [S, P, D]

    assert out_SPD is post_norm_SPD
    esm_utils.esm_version_tuple.cache_clear()


def test_transformer_stack_post_norm_unpacks_biohub_esm(monkeypatch):
    esm_utils.esm_version_tuple.cache_clear()
    monkeypatch.setattr(esm_utils, "version", lambda _: "3.3.0")

    post_norm_SPD = torch.randn(2, 5, 7)  # post_norm_SPD [S, P, D]
    pre_norm_SPD = torch.randn(2, 5, 7)  # pre_norm_SPD [S, P, D]
    hidden_states = (torch.randn(2, 5, 7),)  # hidden_states tuple[[S, P, D]]
    attentions = None

    out_SPD = esm_utils.transformer_stack_post_norm(
        (post_norm_SPD, pre_norm_SPD, hidden_states, attentions)
    )  # out_SPD [S, P, D]

    assert out_SPD is post_norm_SPD
    esm_utils.esm_version_tuple.cache_clear()
