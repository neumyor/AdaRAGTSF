from __future__ import annotations

from exp.exp_basic import MODEL_REGISTRY
from exp.exp_long_term_forecasting import RETRIEVAL_MODELS


def test_model_registry_separates_backbones_from_retrieval_augmented_adapter() -> None:
    assert {"PhaseFormer", "PatchTST", "SegRNN", "TSMixer"}.issubset(MODEL_REGISTRY)
    assert "RetrievalAugmentedForecaster" in MODEL_REGISTRY

    assert "ConcatRetrievalRA" not in MODEL_REGISTRY
    assert "ConcatRA" not in MODEL_REGISTRY
    assert "ConcatGateRA" not in MODEL_REGISTRY


def test_only_official_retrieval_augmented_entry_uses_custom_retrieval_signature() -> None:
    assert RETRIEVAL_MODELS == {"RetrievalAugmentedForecaster"}
