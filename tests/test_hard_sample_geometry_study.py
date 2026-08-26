from types import SimpleNamespace

import numpy as np
import torch

from tools.run_hard_sample_geometry_study import (
    forward_with_representation,
    hard_jaccard,
    partial_spearman,
    sample_standardized_mae,
    scale_floor_from_train,
    temporal_masks,
    top_percent_mask,
    universal_data_properties,
)
from models import SegRNN, TSMixer


def test_temporal_masks_keep_embargo_and_do_not_overlap():
    masks = temporal_masks(1000, 0.5, 120)
    assert masks["development"].sum() == 440
    assert masks["confirmation"].sum() == 440
    assert not np.any(masks["development"] & masks["confirmation"])


def test_universal_properties_are_finite_and_history_only():
    histories = np.arange(3 * 48 * 4, dtype=np.float32).reshape(3, 48, 4)
    floor = np.ones(4, dtype=np.float32) * 0.1
    properties = universal_data_properties(histories, pred_len=12, scale_floor=floor, seasonal_lag=12)
    assert "trend_strength" in properties
    assert "channel_effective_rank" in properties
    assert all(value.shape == (3,) for value in properties.values())
    assert all(np.all(np.isfinite(value)) for value in properties.values())


def test_sample_error_is_mae_in_standardized_dataset_space():
    target = np.zeros((2, 2, 1), dtype=np.float32)
    prediction = np.ones_like(target)
    errors = sample_standardized_mae(prediction, target)
    np.testing.assert_allclose(errors, [1.0, 1.0])


def test_scale_floor_has_dataset_level_safeguard_for_constant_channel():
    histories = np.zeros((5, 4, 5), dtype=np.float32)
    histories[:, :, 1:] = np.arange(4, dtype=np.float32)[None, :, None]
    floor = scale_floor_from_train(histories, quantile=0.20)
    assert floor[0] > 0.1
    assert floor[1] >= floor[0]


def test_partial_spearman_removes_shared_monotonic_scale_effect():
    scale = np.linspace(0.0, 1.0, 200, dtype=np.float32)
    values = scale * 3.0
    errors = scale * 7.0
    controlled = partial_spearman(values, errors, scale[:, None])
    assert abs(controlled) < 1.0e-5


def test_top_mask_and_jaccard_are_well_defined():
    values = np.arange(10, dtype=np.float32)
    segment = np.ones(10, dtype=bool)
    left = top_percent_mask(values, segment, 20.0)
    right = top_percent_mask(values[::-1], segment, 20.0)
    assert left.sum() == 2
    assert right.sum() == 2
    assert hard_jaccard(left, left) == 1.0
    assert hard_jaccard(left, right) == 0.0


def test_tsmixer_representation_path_matches_forward():
    args = SimpleNamespace(
        task_name="long_term_forecast", seq_len=12, pred_len=4, enc_in=3, d_model=8, dropout=0.0, e_layers=1
    )
    model = TSMixer.Model(args).eval()
    histories = torch.randn(2, 12, 3)
    expected = model(histories, None, None, None)
    prediction, representation = forward_with_representation("TSMixer", model, histories, pool_bins=4)
    torch.testing.assert_close(prediction, expected)
    assert representation.shape == (2, 12)


def test_segrnn_representation_path_matches_forward():
    args = SimpleNamespace(
        task_name="long_term_forecast",
        seq_len=12,
        pred_len=4,
        enc_in=3,
        d_model=8,
        dropout=0.0,
        seg_len=4,
    )
    model = SegRNN.Model(args).eval()
    histories = torch.randn(2, 12, 3)
    expected = model(histories, None, None, None)
    prediction, representation = forward_with_representation("SegRNN", model, histories, pool_bins=4)
    torch.testing.assert_close(prediction, expected)
    assert representation.shape == (2, 24)
