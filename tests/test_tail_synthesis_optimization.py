from __future__ import annotations

import numpy as np

from tools.run_tail_synthesis_optimization import _temporal_masks, _top_mask


def test_temporal_development_and_confirmation_have_explicit_gap():
    masks = _temporal_masks(count=1000, development_fraction=0.5, gap=200)

    development_rows = np.flatnonzero(masks["development"])
    confirmation_rows = np.flatnonzero(masks["confirmation"])
    assert development_rows[-1] == 399
    assert confirmation_rows[0] == 600
    assert not np.any(masks["development"] & masks["confirmation"])
    assert np.count_nonzero(~masks["development"] & ~masks["confirmation"]) == 200


def test_top_mask_ranks_only_inside_requested_time_segment():
    score = np.arange(10, dtype=np.float32)
    segment = np.asarray([True, True, True, True, True, False, False, False, False, False])

    selected = _top_mask(score, segment, percent=40.0)

    assert selected.tolist() == [False, False, False, True, True, False, False, False, False, False]
