from __future__ import annotations

import shutil
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

from retrieval.causal_retrieval_builder import CausalRetrievalBuilder
from retrieval_aug.forecaster import Model as RetrievalAugmentedForecaster
from tests.test_lancedb_retrieval import TinyDataset


def test_tensor_exact_precompute_matches_backend_for_multichannel_flat_l2() -> None:
    seq_len = 16
    pred_len = 8
    channels = 8
    datasets = (
        TinyDataset(48, seq_len, pred_len, channels, offset=0),
        TinyDataset(12, seq_len, pred_len, channels, offset=100),
        TinyDataset(12, seq_len, pred_len, channels, offset=200),
    )
    base_cfg = {
        "seq_len": seq_len,
        "pred_len": pred_len,
        "channels": channels,
        "topk": 1,
        "kb_stride": 1,
        "retrieval_backend": "faiss",
        "retrieval_backend_params": {
            "index": "flat",
            "strict_history_only": False,
            "strict_timestamp_filter": True,
        },
        "cache_payload": "minimal",
        "embedding_model": {"type": "tail_focus", "keep_steps": 4},
        "retrieval_query_batch_size": 16,
    }

    roots = []
    try:
        outputs = {}
        for engine in ("backend", "tensor_exact"):
            root = tempfile.mkdtemp(prefix=f"raflib_multichannel_{engine}_")
            roots.append(root)
            cfg = dict(base_cfg)
            cfg.update(
                {
                    "signature": f"multichannel_{engine}",
                    "cache_dir": root,
                    "precompute_engine": engine,
                    "tensor_exact_channel_batch_size": 4,
                }
            )
            builder = CausalRetrievalBuilder(cfg, model=None)
            builder.build_if_needed(*datasets)
            outputs[engine] = builder.retrieval_dict["test"]["nn_time_idx"].copy()

        assert np.array_equal(outputs["backend"], outputs["tensor_exact"])
    finally:
        for root in roots:
            shutil.rmtree(root)


def test_retrieval_augmented_forecaster_vectorized_forward_smoke() -> None:
    root = tempfile.mkdtemp(prefix="raflib_vectorized_forward_")
    try:
        cfg = SimpleNamespace(
            task_name="long_term_forecast",
            seq_len=16,
            pred_len=8,
            label_len=8,
            enc_in=4,
            hidden_dim=16,
            kb_stride=1,
            max_encode_batch=128,
            retrieval_cache_payload="minimal",
            retrieval_aug_method="context_concat",
            fusion_layout="in_context",
            concat_norm_mode="local_revin",
            backbone_model_class="PhaseFormer",
            backbone_init_params={
                "enc_in": 4,
                "latent_dim": 16,
                "phase_layers": 1,
                "phase_encoder_hidden": 8,
                "predictor_hidden": 8,
                "phase_num_routers": 2,
                "phase_attn_heads": 2,
                "period_len": 4,
                "phase_attn_dropout": 0.0,
                "phase_attn_use_relpos": True,
                "phase_attn_window": None,
                "phase_attention_dim": None,
                "phase_use_pos_embed": True,
                "phase_pos_dropout": 0.0,
                "phase_encoder_use_mlp": False,
                "phase_encoder_dropout": 0.0,
                "predictor_use_mlp": False,
                "predictor_dropout": 0.0,
                "use_revin": False,
                "revin_affine": False,
                "revin_eps": 1.0e-5,
            },
            embedding_model={"type": "tail_focus", "keep_steps": 4},
            retrieval_backend="faiss",
            retrieval_backend_params={
                "index": "flat",
                "strict_history_only": False,
                "strict_timestamp_filter": True,
            },
            retrieval_query_batch_size=16,
            precompute_engine="tensor_exact",
            tensor_exact_channel_batch_size=4,
            normalize_embeddings=False,
            normalize_eps=1.0e-6,
            retrieval_cache_dir=root,
            difficulty_mode="original",
            difficulty_results_dir="",
            difficulty_file_suffix="error_difficulty",
            difficulty_dataset_label="tiny",
        )
        model = RetrievalAugmentedForecaster(cfg).float()
        train = TinyDataset(24, 16, 8, 4, offset=0)
        valid = TinyDataset(8, 16, 8, 4, offset=100)
        test = TinyDataset(8, 16, 8, 4, offset=200)
        model.prepare_dataset(train, valid, test)

        _, seq_x, *_ = train[5]
        y_hat, nbr_hist, nbr_fut = model(
            torch.as_tensor(seq_x, dtype=torch.float32).unsqueeze(0),
            torch.as_tensor([5], dtype=torch.long),
            mode="train",
            return_neighbors=True,
        )
        assert tuple(y_hat.shape) == (1, 8, 4)
        assert tuple(nbr_hist.shape) == (1, 16, 4)
        assert tuple(nbr_fut.shape) == (1, 8, 4)

        nn_idx = model.retrieval_dict["train"]["nn_time_idx"][:, 5, 0]
        train_values = model.kb_dict["train"]["values"]
        train_futures = model.kb_dict["train"]["futures"]
        for channel, neighbor_index in enumerate(nn_idx):
            if neighbor_index < 0:
                expected_hist = torch.as_tensor(seq_x[:, channel], dtype=torch.float32)
                expected_fut = torch.zeros(8, dtype=torch.float32)
            else:
                expected_hist = train_values[int(neighbor_index), :, channel]
                expected_fut = train_futures[int(neighbor_index), :, channel]
            assert torch.allclose(nbr_hist[0, :, channel].cpu(), expected_hist)
            assert torch.allclose(nbr_fut[0, :, channel].cpu(), expected_fut)
    finally:
        shutil.rmtree(root)
