# Train/Validation-Only Policy Correction

This report corrects the policy-selection protocol.

Earlier reports used a stricter-than-test but still narrower setting:

```text
validation split -> chronological train/select split
test -> evaluation only
```

The intended setting is:

```text
train split      -> train candidate selectors
validation split -> select feature variant and selector
train+validation -> refit the chosen selector
test split       -> evaluate once
```

No test labels, test errors, or test gains are used for training or policy
selection.

Implementation:

- `tools/calibrate_feature_group_policy.py`
- mode: `policy_mode = train_select`
- added CLI args:
  - `--policy-train-score-file`
  - `--policy-select-score-file`

Generated artifacts:

- `outputs/reports/ts_hardness_{dataset}_tsmixer_96_24_train*.{json,npz}`
- `outputs/reports/train_val_policy_weather.json`
- `outputs/reports/train_val_policy_etth1.json`
- `outputs/reports/train_val_policy_ettm1.json`

Important caveat:

The train score files currently use model train predictions and train losses.
They are not out-of-fold losses. This is acceptable for an engineering check,
but a paper-grade version should replace them with OOF train losses.

## Results: True-Error Oracle

| Dataset | Top % | Policy MAE imp. | Oracle MAE imp. | Gap | Recall | Selected |
|---|---:|---:|---:|---:|---:|---|
| Weather | 10 | 5.065 | 4.450 | 0.615 | 0.247 | `benefit_neighbors / fast_benefit_blend` |
| Weather | 20 | 5.133 | 4.550 | 0.583 | 0.253 | `final_no_regime / fast_gain_ridge` |
| Weather | 30 | 4.749 | 4.944 | 0.195 | 0.494 | `plus_timestamp / fast_error_gain_product` |
| Weather | 50 | 4.492 | 4.321 | 0.172 | 0.643 | `plus_position / fast_final_blend` |
| ETTh1 | 10 | 5.927 | 9.052 | 3.125 | 0.325 | `benefit_full / fast_error_ridge` |
| ETTh1 | 20 | 6.219 | 9.197 | 2.978 | 0.357 | `plus_regime / fast_error_ridge` |
| ETTh1 | 30 | 7.066 | 8.700 | 1.634 | 0.452 | `plus_regime / fast_error_ridge` |
| ETTh1 | 50 | 7.267 | 8.029 | 0.763 | 0.700 | `plus_timestamp / fast_error_gain_product` |
| ETTm1 | 10 | -0.317 | 3.413 | 3.730 | 0.217 | `benefit_full / fast_positive_gain` |
| ETTm1 | 20 | 0.065 | 2.478 | 2.413 | 0.375 | `benefit_neighbors / fast_positive_gain` |
| ETTm1 | 30 | -0.715 | 1.644 | 2.359 | 0.448 | `benefit_full / fast_positive_gain` |
| ETTm1 | 50 | -0.302 | 0.677 | 0.979 | 0.720 | `plus_regime / fast_error_ridge` |

## Results: Gain Oracle

| Dataset | Top % | Policy MAE imp. | Oracle MAE imp. | Gap | Recall | Selected |
|---|---:|---:|---:|---:|---:|---|
| Weather | 10 | 6.756 | 19.637 | 12.880 | 0.167 | `benefit_full / fast_positive_gain` |
| Weather | 20 | 6.091 | 17.023 | 10.932 | 0.348 | `benefit_full / fast_benefit_blend` |
| Weather | 30 | 4.973 | 14.901 | 9.927 | 0.374 | `benefit_full / fast_positive_gain` |
| Weather | 50 | 4.724 | 11.460 | 6.736 | 0.611 | `final_no_regime / fast_final_blend` |
| ETTh1 | 10 | 6.951 | 19.945 | 12.995 | 0.217 | `benefit_neighbors / fast_final_blend` |
| ETTh1 | 20 | 7.115 | 17.562 | 10.447 | 0.355 | `final_full / fast_gain_ridge` |
| ETTh1 | 30 | 7.556 | 15.797 | 8.241 | 0.448 | `final_full / fast_gain_ridge` |
| ETTh1 | 50 | 7.382 | 12.933 | 5.550 | 0.596 | `final_full / fast_gain_ridge` |
| ETTm1 | 10 | -0.317 | 16.610 | 16.927 | 0.113 | `benefit_full / fast_positive_gain` |
| ETTm1 | 20 | 0.065 | 13.263 | 13.198 | 0.257 | `benefit_neighbors / fast_positive_gain` |
| ETTm1 | 30 | -0.715 | 10.998 | 11.713 | 0.327 | `benefit_full / fast_positive_gain` |
| ETTm1 | 50 | -0.302 | 7.519 | 7.821 | 0.527 | `plus_regime / fast_error_ridge` |

## Results: Error-Gain Oracle

| Dataset | Top % | Policy MAE imp. | Oracle MAE imp. | Gap | Recall | Selected |
|---|---:|---:|---:|---:|---:|---|
| Weather | 10 | 6.756 | 17.393 | 10.636 | 0.143 | `benefit_full / fast_positive_gain` |
| Weather | 20 | 6.091 | 15.470 | 9.379 | 0.337 | `benefit_full / fast_benefit_blend` |
| Weather | 30 | 4.973 | 13.936 | 8.963 | 0.359 | `benefit_full / fast_positive_gain` |
| Weather | 50 | 4.724 | 11.303 | 6.579 | 0.619 | `final_no_regime / fast_final_blend` |
| ETTh1 | 10 | 6.951 | 18.504 | 11.553 | 0.231 | `benefit_neighbors / fast_final_blend` |
| ETTh1 | 20 | 7.115 | 16.559 | 9.445 | 0.374 | `final_full / fast_gain_ridge` |
| ETTh1 | 30 | 7.556 | 15.160 | 7.604 | 0.471 | `final_full / fast_gain_ridge` |
| ETTh1 | 50 | 7.382 | 12.698 | 5.316 | 0.613 | `final_full / fast_gain_ridge` |
| ETTm1 | 10 | -0.317 | 14.133 | 14.450 | 0.157 | `benefit_full / fast_positive_gain` |
| ETTm1 | 20 | 0.065 | 11.965 | 11.900 | 0.292 | `benefit_neighbors / fast_positive_gain` |
| ETTm1 | 30 | -0.715 | 10.464 | 11.179 | 0.343 | `benefit_full / fast_positive_gain` |
| ETTm1 | 50 | -0.302 | 6.712 | 7.014 | 0.530 | `plus_regime / fast_error_ridge` |

## Analysis

The corrected train/validation protocol changes the conclusions.

### Weather

Weather remains the strongest dataset. Under gain/error-gain targets:

- top10 improves over the previous validation-split policy.
- top20/top30/top50 are weaker than the previous split-policy result, but still
  identify buckets with positive retrieval benefit.
- `benefit_full` is selected for narrow and medium gain targets, suggesting the
  retrieval-benefit features are useful when selected using validation.

### ETTh1

ETTh1 is mixed:

- true-error top10/top30 improve relative to the earlier validation-split
  policy.
- gain/error-gain top30/top50 slightly improve.
- gain/error-gain top10/top20 worsen.

The selected selectors are no longer always fixed `raw_local_risk`; learned
selectors such as `fast_gain_ridge` are selected for gain targets.

### ETTm1

ETTm1 deteriorates substantially:

- selected buckets often have near-zero or negative retrieval improvement.
- `fast_positive_gain` selected from train/validation does not transfer to test.

This is the clearest evidence that train split gain labels are not stable
enough for ETTm1 under the current feature/model design. It may also reflect
optimistic train losses and non-stationarity between train/validation/test.

## Corrected Conclusion

With the intended train+validation-only protocol:

```text
The method can select retrieval-beneficial buckets on Weather and some ETTh1
broad/medium buckets, but it is not reliable on ETTm1.
```

The earlier validation-split result should not be treated as the primary result.
The primary result should be this train/select protocol, because it matches the
intended no-test-training setup.

## Remaining Problems

1. Train losses are not out-of-fold; train labels can be optimistic.
2. The train-to-validation-to-test gain relationship is unstable, especially on
   ETTm1.
3. Current selectors are still regression/classification proxies, not ranking
   models optimized for top-k retrieval benefit.
4. Approximate neighbor features are not exact internal retrieval neighbors.

## Next Step

The next rigorous version should:

1. Generate OOF train losses and OOF train retrieval gains.
2. Use train blocks for ranking-model training and validation blocks for policy
   selection.
3. Optimize directly for `oracle_gain` or `oracle_error_gain` ranking.
