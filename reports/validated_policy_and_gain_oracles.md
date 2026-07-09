# Validation-Only Policy and Gain-Oracle Report

This report addresses two audit issues in the earlier analysis:

1. The previous ablation tables reported the best selector on the test set.
   That is useful for feature potential analysis, but it is not an unbiased
   deployable policy.
2. The previous oracle was mainly `oracle_true_error`, which selects high
   baseline-error samples. That is not the same as selecting samples with the
   largest retrieval benefit.

New implementation:

- `tools/calibrate_feature_group_policy.py`
- `tools/compare_retrieval_gain_by_hardness.py` now exposes:
  - `oracle_true_error`
  - `oracle_gain = baseline_mae - retrieval_mae`
  - `oracle_error_gain = baseline_mae * max(oracle_gain, 0)`

## Protocol

For each dataset:

1. Load the validation score file and aligned baseline/retrieval validation
   predictions.
2. Split validation chronologically into:
   - policy-train segment
   - policy-selection segment
3. For each final feature variant and selector:
   - train selector on policy-train
   - score policy-selection
   - choose the variant/selector with smallest retrieval-gain gap to the chosen
     calibration oracle bucket
4. Refit the selected variant/selector on the full validation split.
5. Evaluate once on test.

This avoids using test labels or test oracle scores to choose the deployed
selector.

Generated artifacts:

- `outputs/reports/validated_policy_weather.json`
- `outputs/reports/validated_policy_etth1.json`
- `outputs/reports/validated_policy_ettm1.json`
- `outputs/reports/validated_policy_weather.npz`
- `outputs/reports/validated_policy_etth1.npz`
- `outputs/reports/validated_policy_ettm1.npz`

## Test Results: True-Error Oracle

This is closest to the original hard-sample framing: compare the selected bucket
to buckets selected by high baseline prediction error.

| Dataset | Top % | Policy MAE imp. | Oracle MAE imp. | Gap | Oracle recall |
|---|---:|---:|---:|---:|---:|
| Weather | 10 | 4.259 | 4.450 | 0.191 | 0.197 |
| Weather | 20 | 4.826 | 4.550 | 0.275 | 0.327 |
| Weather | 30 | 5.808 | 4.944 | 0.864 | 0.490 |
| Weather | 50 | 3.535 | 4.321 | 0.786 | 0.617 |
| ETTh1 | 10 | 5.316 | 9.052 | 3.736 | 0.367 |
| ETTh1 | 20 | 7.030 | 9.197 | 2.166 | 0.353 |
| ETTh1 | 30 | 6.553 | 8.700 | 2.148 | 0.462 |
| ETTh1 | 50 | 7.667 | 8.029 | 0.362 | 0.684 |
| ETTm1 | 10 | 1.285 | 3.413 | 2.127 | 0.300 |
| ETTm1 | 20 | 0.123 | 2.478 | 2.355 | 0.433 |
| ETTm1 | 30 | -0.071 | 1.644 | 1.716 | 0.517 |
| ETTm1 | 50 | -0.280 | 0.677 | 0.957 | 0.717 |

Interpretation:

- The earlier test-best ablation was optimistic.
- Weather still has usable alignment with true-error hard buckets.
- ETTh1 and ETTm1 are materially worse under validation-only policy selection,
  especially for narrow buckets.
- Broad buckets have better oracle recall, but that is expected because the
  bucket is larger.

## Test Results: Retrieval-Gain Oracle

This oracle directly selects samples with largest realized retrieval gain:

```text
oracle_gain = baseline_mae - retrieval_mae
```

| Dataset | Top % | Policy MAE imp. | Oracle MAE imp. | Gap | Oracle recall |
|---|---:|---:|---:|---:|---:|
| Weather | 10 | 4.338 | 19.637 | 15.299 | 0.150 |
| Weather | 20 | 4.826 | 17.023 | 12.197 | 0.282 |
| Weather | 30 | 6.135 | 14.901 | 8.765 | 0.413 |
| Weather | 50 | 6.025 | 11.460 | 5.435 | 0.655 |
| ETTh1 | 10 | 8.406 | 19.945 | 11.539 | 0.224 |
| ETTh1 | 20 | 7.633 | 17.562 | 9.929 | 0.315 |
| ETTh1 | 30 | 7.380 | 15.797 | 8.417 | 0.388 |
| ETTh1 | 50 | 7.063 | 12.933 | 5.870 | 0.573 |
| ETTm1 | 10 | 1.285 | 16.610 | 15.325 | 0.210 |
| ETTm1 | 20 | 0.123 | 13.263 | 13.140 | 0.327 |
| ETTm1 | 30 | -0.071 | 10.998 | 11.070 | 0.374 |
| ETTm1 | 50 | -0.280 | 7.519 | 7.799 | 0.523 |

Interpretation:

- The current method does not solve direct retrieval-gain oracle selection.
- It can find buckets where retrieval helps more than average in some cases,
  but it misses many of the highest realized-gain samples.
- This exposes a gap between "hard samples" and "retrieval-benefit samples".

## Test Results: Error-Gain Oracle

This oracle selects samples that are both high-error and positively improved by
retrieval:

```text
oracle_error_gain = baseline_mae * max(baseline_mae - retrieval_mae, 0)
```

| Dataset | Top % | Policy MAE imp. | Oracle MAE imp. | Gap | Oracle recall |
|---|---:|---:|---:|---:|---:|
| Weather | 10 | 4.338 | 17.393 | 13.055 | 0.197 |
| Weather | 20 | 4.826 | 15.470 | 10.644 | 0.308 |
| Weather | 30 | 6.135 | 13.936 | 7.801 | 0.412 |
| Weather | 50 | 6.025 | 11.303 | 5.279 | 0.659 |
| ETTh1 | 10 | 8.406 | 18.504 | 10.097 | 0.224 |
| ETTh1 | 20 | 7.633 | 16.559 | 8.926 | 0.334 |
| ETTh1 | 30 | 7.380 | 15.160 | 7.780 | 0.420 |
| ETTh1 | 50 | 7.063 | 12.698 | 5.636 | 0.586 |
| ETTm1 | 10 | 1.285 | 14.133 | 12.848 | 0.257 |
| ETTm1 | 20 | 0.123 | 11.965 | 11.842 | 0.358 |
| ETTm1 | 30 | -0.071 | 10.464 | 10.536 | 0.401 |
| ETTm1 | 50 | -0.280 | 6.712 | 6.992 | 0.522 |

Interpretation:

- Adding the high-error condition reduces the oracle target slightly compared
  with pure gain, but the policy gap remains large.
- The current feature set is better at predicting hard/error-like regions than
  at predicting where retrieval will create the largest realized improvement.

## Updated Scientific Conclusion

The method has a narrower, defensible contribution:

```text
It is a model- and retrieval-aware hard-bucket analysis framework that can find
some regions where retrieval helps more than average, and it identifies which
auxiliary signals are useful for different datasets.
```

It is not yet a strong retrieval-benefit selector:

```text
It does not reliably approximate oracle_gain or oracle_error_gain buckets under
validation-only policy selection.
```

This changes the strength of the claim:

- Supported: TS-Hardness plus auxiliary signals is useful for diagnostic
  analysis and can improve true-error hard-bucket alignment on some datasets.
- Not supported yet: the method can accurately identify the samples with the
  largest retrieval gains.

## Next Required Fixes

1. Train selectors directly against retrieval-gain ranking objectives, not only
   ridge/logistic proxies.
2. Use multiple chronological calibration folds instead of one half-split.
3. Add features describing retrieval neighbor quality on validation, not only
   test, by rerunning retrieval evaluation with validation-neighbor capture.
4. Report both true-error oracle and gain oracle in all future tables.
5. Run multi-seed and cross-model validation before making paper-level claims.
