import numpy as np

from tools.run_hard_memory_inference_rag import (
    contiguous_block_masks,
    correctable_hard_mask,
    dual_memory_forecast,
    empirical_percentile,
    reliability_alpha,
    reliability_from_calibration,
    safe_residual_blend,
)


def test_correctable_memory_is_strict_subset_of_oof_hard_rows():
    base_error = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    rag_error = np.asarray([0.0, 0.0, 0.0, 3.5, 5.1], dtype=np.float32)

    hard, correctable = correctable_hard_mask(
        base_error, rag_error, hard_percent=40.0, minimum_gain_percent=1.0
    )

    np.testing.assert_array_equal(hard, [False, False, False, True, True])
    np.testing.assert_array_equal(correctable, [False, False, False, True, False])
    assert np.all(~correctable | hard)


def test_reliability_uses_only_fixed_calibration_distribution():
    calibration = {
        "distance": np.asarray([1.0, 2.0, 3.0, 4.0]),
        "dispersion": np.asarray([1.0, 2.0, 3.0, 4.0]),
    }
    reliability = reliability_from_calibration(
        np.asarray([0.5, 4.5]), np.asarray([0.5, 4.5]), calibration
    )

    np.testing.assert_allclose(reliability, [1.0, 0.0])
    np.testing.assert_allclose(reliability_alpha(reliability, 0.5, 0.1), [0.1, 0.0])
    np.testing.assert_allclose(
        empirical_percentile(calibration["distance"], np.asarray([0.5, 2.0, 5.0])),
        [0.0, 0.5, 1.0],
    )


def test_safe_residual_blend_preserves_base_when_alpha_is_zero_and_clips():
    base = np.asarray([[[10.0]], [[10.0]]], dtype=np.float32)
    retrieved = np.asarray([[[100.0]], [[100.0]]], dtype=np.float32)
    scale = np.asarray([[2.0], [2.0]], dtype=np.float32)

    result = safe_residual_blend(
        base,
        retrieved,
        np.asarray([0.0, 0.1], dtype=np.float32),
        scale,
        clip_scale=1.0,
    )

    np.testing.assert_array_equal(result[0], base[0])
    np.testing.assert_allclose(result[1], 10.2)


def test_dual_memory_weights_forecasts_by_single_query_reliability():
    general = np.asarray([[[0.0]], [[0.0]]], dtype=np.float32)
    correctable = np.asarray([[[10.0]], [[10.0]]], dtype=np.float32)
    forecast, reliability = dual_memory_forecast(
        general,
        correctable,
        np.asarray([1.0, 0.0]),
        np.asarray([0.0, 1.0]),
    )

    np.testing.assert_allclose(forecast[:, 0, 0], [0.0, 10.0])
    np.testing.assert_allclose(reliability, [1.0, 1.0])


def test_contiguous_blocks_cover_each_query_exactly_once():
    blocks = contiguous_block_masks(10, 3)
    stacked = np.stack(list(blocks.values()), axis=0)

    np.testing.assert_array_equal(stacked.sum(axis=0), np.ones(10))
    assert [int(mask.sum()) for mask in blocks.values()] == [4, 3, 3]
