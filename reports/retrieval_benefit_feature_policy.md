# Retrieval-Benefit Feature Policy Report

This report tests the two planned improvements under a validation-only policy:

1. Retrieval neighbor quality features.
2. Counterfactual retrieval utility / prediction-delta direction features.

The objective is not generic hard-sample detection. The objective is selecting
samples where retrieval augmentation brings larger realized MAE benefit.

## New Feature Module

The new module is registered as `retrieval_benefit` and added to the final
policy candidate set.

Implementation:

- `tools/augment_scores_with_auxiliary_features.py`
- `tools/learn_hardness_selectors.py`
- `tools/evaluate_auxiliary_feature_ablation.py`
- `tools/calibrate_feature_group_policy.py`

Generated features are prefixed with `rb_`.

### Neighbor Quality Features

A training-only neighbor bank is built from the training split. For each
validation/test query, the script retrieves approximate top-k training windows
using z-scored, evenly sampled history windows. This avoids using validation or
test labels.

Features:

- `rb_neighbor_hist_mae_min`
- `rb_neighbor_hist_mae_mean`
- `rb_neighbor_hist_mae_std`
- `rb_neighbor_fut_std_mean`
- `rb_neighbor_fut_range_mean`

Interpretation:

- History distance estimates whether the query has a close training analogue.
- Future variance/range estimates whether retrieved futures are consistent.

### Counterfactual Retrieval Utility Features

These features use baseline/retrieval predictions and the retrieved training
future mean. They do not use validation/test ground truth.

Features:

- `rb_neighbor_future_to_base_mae`
- `rb_neighbor_future_to_retrieval_mae`
- `rb_delta_to_neighbor_alignment`
- `rb_delta_neighbor_gap_mae`
- `rb_delta_highfreq_ratio`
- `rb_delta_trend_alignment`

Interpretation:

- If retrieval moves the prediction toward the neighbor future mean, the move
  is more plausible.
- If retrieval adds high-frequency changes or moves away from neighbor futures,
  it may be harmful.

Important limitation: this is an approximate neighbor bank, not necessarily the
exact internal retrieval top-k used by the model. It is still deployable because
it uses only the training corpus and predictions.

## Policy Variants Added

Two variants were added to the validation-only policy candidate set:

| Variant | Feature groups |
|---|---|
| `benefit_neighbors` | `prediction_delta + retrieval_benefit` |
| `benefit_full` | `prediction_delta + timestamp + position + regime + retrieval_benefit` |

The policy is selected only on the validation selection segment, then refit on
the full validation split and evaluated once on test.

Generated artifacts:

- `outputs/reports/benefit_policy_weather.json`
- `outputs/reports/benefit_policy_etth1.json`
- `outputs/reports/benefit_policy_ettm1.json`

## Comparison to Previous Validation-Only Policy

Positive delta means the new retrieval-benefit features reduced the gap to the
oracle bucket.

### Weather

| Target | Top % | Old gap | New gap | Gap reduction | New policy MAE imp. | Oracle MAE imp. | Chosen variant |
|---|---:|---:|---:|---:|---:|---:|---|
| true_error | 10 | 0.191 | 0.191 | 0.000 | 4.259 | 4.450 | `structural_only` |
| true_error | 20 | 0.275 | 3.333 | -3.058 | 7.884 | 4.550 | `benefit_full` |
| true_error | 30 | 0.864 | 0.864 | 0.000 | 5.808 | 4.944 | `final_full` |
| true_error | 50 | 0.786 | 0.786 | 0.000 | 3.535 | 4.321 | `plus_timestamp` |
| gain | 10 | 15.299 | 15.299 | 0.000 | 4.338 | 19.637 | `structural_only` |
| gain | 20 | 12.197 | 9.139 | 3.058 | 7.884 | 17.023 | `benefit_full` |
| gain | 30 | 8.765 | 8.765 | 0.000 | 6.135 | 14.901 | `plus_position` |
| gain | 50 | 5.435 | 5.435 | 0.000 | 6.025 | 11.460 | `final_full` |
| error_gain | 10 | 13.055 | 13.055 | 0.000 | 4.338 | 17.393 | `structural_only` |
| error_gain | 20 | 10.644 | 7.586 | 3.058 | 7.884 | 15.470 | `benefit_full` |
| error_gain | 30 | 7.801 | 7.801 | 0.000 | 6.135 | 13.936 | `plus_position` |
| error_gain | 50 | 5.279 | 5.279 | 0.000 | 6.025 | 11.303 | `final_full` |

Weather interpretation:

- Retrieval-benefit features help top20 gain/error-gain substantially.
- The same top20 selection overshoots the true-error oracle gain; this is not a
  failure for retrieval-benefit selection, but it shows that true-error and gain
  targets are different.
- Narrow top10 and broad top50 did not improve.

### ETTh1

| Target | Top % | Old gap | New gap | Gap reduction | New policy MAE imp. | Oracle MAE imp. | Chosen variant |
|---|---:|---:|---:|---:|---:|---:|---|
| true_error | 10 | 3.736 | 3.736 | 0.000 | 5.316 | 9.052 | `final_no_regime` |
| true_error | 20 | 2.166 | 2.166 | 0.000 | 7.030 | 9.197 | `plus_regime` |
| true_error | 30 | 2.148 | 2.148 | 0.000 | 6.553 | 8.700 | `structural_only` |
| true_error | 50 | 0.362 | 0.362 | 0.000 | 7.667 | 8.029 | `plus_regime` |
| gain | 10 | 11.539 | 11.539 | 0.000 | 8.406 | 19.945 | `benefit_full` |
| gain | 20 | 9.929 | 9.929 | 0.000 | 7.633 | 17.562 | `benefit_full` |
| gain | 30 | 8.417 | 8.417 | 0.000 | 7.380 | 15.797 | `benefit_full` |
| gain | 50 | 5.870 | 5.870 | 0.000 | 7.063 | 12.933 | `benefit_full` |
| error_gain | 10 | 10.097 | 10.097 | 0.000 | 8.406 | 18.504 | `benefit_full` |
| error_gain | 20 | 8.926 | 8.926 | 0.000 | 7.633 | 16.559 | `benefit_full` |
| error_gain | 30 | 7.780 | 7.780 | 0.000 | 7.380 | 15.160 | `benefit_full` |
| error_gain | 50 | 5.636 | 5.636 | 0.000 | 7.063 | 12.698 | `benefit_full` |

ETTh1 interpretation:

- Validation selection often picked `benefit_full` for gain targets, but the
  actual chosen selector was still `raw_local_risk`; therefore the new features
  did not change the test ranking.
- The new features are not sufficient for ETTh1 gain-oracle alignment.

### ETTm1

| Target | Top % | Old gap | New gap | Gap reduction | New policy MAE imp. | Oracle MAE imp. | Chosen variant |
|---|---:|---:|---:|---:|---:|---:|---|
| true_error | 10 | 2.127 | 2.022 | 0.105 | 1.391 | 3.413 | `benefit_neighbors` |
| true_error | 20 | 2.355 | 1.208 | 1.146 | 1.269 | 2.478 | `benefit_neighbors` |
| true_error | 30 | 1.716 | 1.507 | 0.209 | 0.138 | 1.644 | `benefit_neighbors` |
| true_error | 50 | 0.957 | 0.957 | 0.000 | -0.280 | 0.677 | `final_full` |
| gain | 10 | 15.325 | 15.219 | 0.105 | 1.391 | 16.610 | `benefit_neighbors` |
| gain | 20 | 13.140 | 11.994 | 1.146 | 1.269 | 13.263 | `benefit_neighbors` |
| gain | 30 | 11.070 | 10.861 | 0.209 | 0.138 | 10.998 | `benefit_neighbors` |
| gain | 50 | 7.799 | 7.799 | 0.000 | -0.280 | 7.519 | `final_full` |
| error_gain | 10 | 12.848 | 12.742 | 0.105 | 1.391 | 14.133 | `benefit_neighbors` |
| error_gain | 20 | 11.842 | 10.696 | 1.146 | 1.269 | 11.965 | `benefit_neighbors` |
| error_gain | 30 | 10.536 | 10.327 | 0.209 | 0.138 | 10.464 | `benefit_neighbors` |
| error_gain | 50 | 6.992 | 6.992 | 0.000 | -0.280 | 6.712 | `final_full` |

ETTm1 interpretation:

- `benefit_neighbors` improves top10/top20/top30 under all three targets.
- The largest gain is top20, reducing gain-oracle gap by 1.146 percentage
  points.
- Even after improvement, the absolute gap to gain oracle remains large, so the
  selector is still far from solving retrieval-benefit selection.

## Feature Diagnostics

Spearman correlations between `rb_*` features and realized test gain are weak to
moderate:

| Dataset | Strongest `rb_*` gain signals |
|---|---|
| Weather | `rb_delta_trend_alignment` 0.076, `rb_delta_to_neighbor_alignment` -0.070 |
| ETTh1 | `rb_delta_to_neighbor_alignment` 0.192, `rb_delta_highfreq_ratio` 0.084 |
| ETTm1 | `rb_delta_highfreq_ratio` 0.159, `rb_neighbor_future_to_base_mae` -0.140 |

Interpretation:

- The new features contain some retrieval-benefit signal, especially direction
  alignment on ETTh1 and high-frequency delta behavior on ETTm1.
- The signal is weak, so linear/logistic selectors can only extract limited
  benefit.
- Feature usefulness is non-monotonic: the validation-only policy can select
  them for some buckets but not others.

## Overall Conclusion

The new retrieval-benefit features are useful but not sufficient.

Supported findings:

- Adding approximate neighbor quality and counterfactual direction features can
  improve validation-only retrieval-gain selection on specific buckets.
- The clearest improvements are:
  - Weather top20 gain/error-gain.
  - ETTm1 top10/top20/top30.
- The method remains robustly negative in the sense that it does not falsely
  show universal gains; ETTh1 receives no actual improvement.

Remaining limitations:

- The neighbor bank is approximate and may not match the model's exact internal
  retrieval mechanism.
- The features mostly use top-k future mean/dispersion, not exact top-k
  retrieval weights or distances.
- Current selectors are still simple ridge/logistic/blend models; they are not
  optimized for top-k gain ranking.
- The gap to `oracle_gain` and `oracle_error_gain` remains large.

Updated claim:

```text
Retrieval-specific neighbor quality and counterfactual direction features move
the selector in the right direction for some datasets/buckets, but a stronger
ranking objective and exact retrieval-neighbor features are still required for
reliable retrieval-benefit selection.
```

## Recommended Next Step

The next iteration should combine this feature module with a ranking objective:

```text
learn S(x) to rank validation samples by oracle_gain or oracle_error_gain,
using pairwise/listwise ranking loss rather than regression/blending.
```

This targets the current failure mode directly: the feature signal exists, but
the selector is not optimized for top-k retrieval-benefit ranking.
