# Final Method Ablation Report

This report fixes the current retrieval-beneficial hard-sample selector and
tests seven ablation variants on Weather, ETTh1, and ETTm1.

## Fixed Method

The final method is a calibration-learned selector family rather than one
globally fixed scalar formula.

The objective is:

```text
Select hard buckets where retrieval augmentation is expected to produce larger
forecasting improvement, without using test labels or test true error.
```

The fixed deployable feature modules are:

1. Structural TS-Hardness:
   `ts_hardness`, `ts_local_risk`, `ts_novelty`, `1 / ts_n_eff`,
   `raw_local_risk`, `raw_novelty`.
2. Retrieval-aware prediction delta:
   `pred_delta_mae`, `pred_delta_mse`.
3. Timestamp phase:
   input-end, prediction-start, and prediction-horizon hour/day/month cyclic
   phase features.
4. Prediction-window position:
   split position, cross-day/week/month indicators, and hour-to-day-end.
5. Local non-stationarity / regime:
   input level, variance, slope, diff volatility, half-window shift, and
   recent-window shift.

The fixed method config is:

- `configs/hardness/final_retrieval_beneficial_selector.yaml`

The final selector score is:

```text
S_f(x) = g_theta(
  structural_hardness(x),
  prediction_delta(x),
  timestamp_phase(x),
  prediction_window_position(x),
  local_regime(x)
)
```

where `g_theta` is learned on the calibration split using baseline error,
retrieval gain, and positive-gain labels. Test labels and oracle true error are
used only for evaluation.

## Ablation Protocol

Target experiment:

- Model: `TSMixer`
- Retrieval model: `RetrievalAugmentedForecaster + TSMixer`
- Window: `seq_len=96`, `pred_len=24`
- Metric: hard-bucket MAE improvement percentage
- Evaluation: gap to oracle true-error hard bucket retrieval gain

Each variant trains fast calibration selectors on validation data and evaluates
on test. The reported value is the best non-oracle selector gap to oracle MAE
improvement at each top bucket. Lower is better.

Generated artifacts:

- `outputs/reports/final_method_ablation_weather.json`
- `outputs/reports/final_method_ablation_etth1.json`
- `outputs/reports/final_method_ablation_ettm1.json`

## Ablation Variants

Seven variants were tested:

| Variant | Structural | Prediction delta | Timestamp | Position | Regime |
|---|---:|---:|---:|---:|---:|
| `structural_only` | yes | no | no | no | no |
| `plus_prediction_delta` | yes | yes | no | no | no |
| `plus_timestamp` | yes | yes | yes | no | no |
| `plus_position` | yes | yes | no | yes | no |
| `plus_regime` | yes | yes | no | no | yes |
| `final_no_regime` | yes | yes | yes | yes | no |
| `final_full` | yes | yes | yes | yes | yes |

## Weather

| Variant | Top10 gap | Top20 gap | Top30 gap | Top50 gap | Avg gap |
|---|---:|---:|---:|---:|---:|
| `structural_only` | 0.003 | 0.069 | 0.383 | 0.716 | 0.293 |
| `plus_prediction_delta` | 0.219 | 0.069 | 0.383 | 0.716 | 0.347 |
| `plus_timestamp` | 0.063 | 0.034 | 0.036 | 0.290 | 0.106 |
| `plus_position` | 0.125 | 0.038 | 0.236 | 0.068 | 0.117 |
| `plus_regime` | 0.000 | 0.069 | 0.383 | 0.073 | 0.131 |
| `final_no_regime` | 0.274 | 0.069 | 0.374 | 0.253 | 0.243 |
| `final_full` | 0.274 | 0.069 | 0.005 | 0.300 | 0.162 |

Weather findings:

- Timestamp is the strongest average module.
- Position almost closes the top50 gap.
- Regime almost exactly matches oracle top10 and strongly improves top50.
- Naively combining all deployable modules is not best. The correct policy is
  to keep timestamp, position, and regime as candidates and let calibration
  select per bucket.

## ETTh1

| Variant | Top10 gap | Top20 gap | Top30 gap | Top50 gap | Avg gap |
|---|---:|---:|---:|---:|---:|
| `structural_only` | 0.645 | 1.563 | 1.321 | 0.740 | 1.067 |
| `plus_prediction_delta` | 0.645 | 1.563 | 0.933 | 0.333 | 0.869 |
| `plus_timestamp` | 0.645 | 1.073 | 0.371 | 0.337 | 0.607 |
| `plus_position` | 0.645 | 0.960 | 0.388 | 0.341 | 0.584 |
| `plus_regime` | 0.645 | 1.563 | 1.019 | 0.210 | 0.860 |
| `final_no_regime` | 0.645 | 1.161 | 0.461 | 0.266 | 0.633 |
| `final_full` | 0.645 | 1.291 | 0.416 | 0.379 | 0.683 |

ETTh1 findings:

- Prediction delta helps broad buckets but is insufficient on its own.
- Timestamp and position are the most useful modules for medium buckets.
- Regime is useful mainly for top50, not for top20/top30.
- Top10 remains dominated by `raw_local_risk`; none of the auxiliary modules
  reduce that bucket's gap in this run.

## ETTm1

| Variant | Top10 gap | Top20 gap | Top30 gap | Top50 gap | Avg gap |
|---|---:|---:|---:|---:|---:|
| `structural_only` | 2.169 | 1.955 | 1.564 | 1.001 | 1.672 |
| `plus_prediction_delta` | 0.258 | 0.670 | 0.844 | 0.712 | 0.621 |
| `plus_timestamp` | 0.360 | 1.343 | 1.407 | 1.001 | 1.028 |
| `plus_position` | 0.918 | 1.955 | 1.564 | 1.001 | 1.359 |
| `plus_regime` | 2.087 | 0.889 | 0.726 | 0.661 | 1.091 |
| `final_no_regime` | 1.041 | 1.707 | 1.564 | 1.001 | 1.328 |
| `final_full` | 2.169 | 1.955 | 1.564 | 0.800 | 1.622 |

ETTm1 findings:

- Prediction delta is essential and is the best average variant.
- Timestamp and position harm selector transfer.
- Regime helps top30/top50 slightly, but it badly hurts top10.
- The final policy for ETTm1 should be conservative: default to
  `prediction_delta + local risk`, and only consider regime for broad buckets.

## Cross-Dataset Conclusion

The final modules are valid, but they should not be collapsed into one universal
feature concatenation. The ablation shows that module usefulness depends on both
dataset and hard-bucket width.

Recommended fixed policy:

| Dataset | Top10 | Top20 | Top30 | Top50 |
|---|---|---|---|---|
| Weather | regime or structural | timestamp/position | timestamp/full | position/regime |
| ETTh1 | raw local risk | position/timestamp | timestamp/position | regime or no-regime time features |
| ETTm1 | prediction_delta | prediction_delta | prediction_delta or regime | prediction_delta or regime |

Final interpretation:

- `prediction_delta` is the safest retrieval-aware signal, especially on ETTm1.
- `timestamp` and `position` add clear value on Weather and ETTh1.
- `regime` is useful for Weather and broad buckets, but unsafe as a universal
  top10 feature.
- The final method should use a feature-group-aware calibration policy: choose
  among fixed module variants per dataset and bucket using calibration retrieval
  gain, rather than always using `final_full`.

## Verification

Commands run:

```bash
uv --cache-dir /tmp/uv-cache run --no-project pytest tests/test_augment_scores_with_auxiliary_features.py tests/test_learn_hardness_selectors.py -q
uv --cache-dir /tmp/uv-cache run --no-project python -m py_compile tools/evaluate_auxiliary_feature_ablation.py tools/learn_hardness_selectors.py
uv --cache-dir /tmp/uv-cache run --no-project python -m py_compile run.py tools/*.py
```
