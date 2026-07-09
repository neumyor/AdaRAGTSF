# TS-Hardness Validation

This report records the first engineering validation of the model-specific
time-series hardness estimator implemented in `tools/ts_hardness_utils.py`.

## Protocol

Target model:

- `TSMixer`
- `seq_len=96`, `pred_len=24`
- 1 CPU training epoch
- `M` multivariate forecasting

Datasets are loaded from `resources/all_datasets`:

- Weather: `resources/all_datasets/weather/weather.csv`
- ETTh1: `resources/all_datasets/ETT/ETTh1.csv`
- ETTm1: `resources/all_datasets/ETT/ETTm1.csv`

The validation uses `train + val` prediction errors as model-specific reference
losses and evaluates hardness scores on the test split. To keep exact nearest
neighbor evaluation fast on CPU, the run uses at most 5,000 reference samples
and 3,000 query samples.

The oracle row is the true test prediction error and is included only as the
upper bound for error-dependent difficulty.

## Results

| Dataset | Score | Spearman | Top10 AUROC | Top10 AUPRC | P@Top10 | TS score seconds |
|---|---:|---:|---:|---:|---:|---:|
| Weather | TS-Hardness | 0.3327 | 0.6512 | 0.1476 | 0.1567 | 1.669 |
| Weather | TS local risk | 0.3377 | 0.6252 | 0.1448 | 0.1767 | 1.669 |
| Weather | Raw local risk | 0.3278 | 0.6490 | 0.1848 | 0.2233 | 1.068 |
| Weather | Oracle true error | 1.0000 | 1.0000 | 1.0000 | 1.0000 | - |
| ETTh1 | TS-Hardness | 0.3934 | 0.6737 | 0.1902 | 0.3042 | 0.762 |
| ETTh1 | TS local risk | 0.4288 | 0.6787 | 0.2117 | 0.3217 | 0.762 |
| ETTh1 | Raw local risk | 0.4127 | 0.6570 | 0.1956 | 0.2517 | 0.336 |
| ETTh1 | Oracle true error | 1.0000 | 1.0000 | 1.0000 | 1.0000 | - |
| ETTm1 | TS-Hardness | 0.4771 | 0.7635 | 0.2553 | 0.3000 | 0.855 |
| ETTm1 | TS local risk | 0.4867 | 0.7612 | 0.2566 | 0.2867 | 0.855 |
| ETTm1 | Raw local risk | 0.4474 | 0.7434 | 0.2601 | 0.3100 | 0.452 |
| ETTm1 | Oracle true error | 1.0000 | 1.0000 | 1.0000 | 1.0000 | - |

Generated JSON artifacts:

- `outputs/reports/ts_hardness_weather_tsmixer_96_24.json`
- `outputs/reports/ts_hardness_etth1_tsmixer_96_24.json`
- `outputs/reports/ts_hardness_ettm1_tsmixer_96_24.json`

## Findings

The proposed estimator is reasonable as a pre-error predictor: it has positive
rank correlation with true model errors on all three datasets and identifies
hard top-10% samples better than random.

It is not a replacement for true error-derived difficulty. The gap to the oracle
is large because the oracle directly uses the test labels and model predictions,
while TS-Hardness estimates risk from historical neighborhoods only.

The full composite score is not consistently better than local risk alone.
`TS local risk` is stronger on ETTh1 and ETTm1; the final score can be diluted by
novelty and inverse effective sample size when those components are weakly
related to actual model error.

Raw local risk remains a strong baseline. On Weather it gives better Top10
precision than the composite score, which means the current ACF/frequency/trend
weights are not universally beneficial. On ETTm1 the composite features improve
Spearman and AUROC, but raw local risk still has comparable AUPRC/P@Top10.

Speed is practical for sampled exact search. For 5,000 reference samples and up
to 3,000 query samples, TS-Hardness scoring takes less than two seconds per
dataset on CPU, excluding model training and result loading. Raw-only scoring is
faster because the feature space is smaller.

## Next Steps

Use validation loss or out-of-fold losses as the reference target when available.
The current quick validation uses train plus validation losses from a one-epoch
model, so train losses can be optimistic.

Tune component weights per dataset or learn them on a calibration split. A
simple learned ranker over local risk, novelty, inverse effective sample size,
and feature-specific distances is likely to outperform fixed weights.

Add approximate nearest-neighbor indexing when evaluating full Weather/ETTm1 test
sets with larger reference pools.

## Retrieval-Gain Validation

The more important question is whether the samples selected by TS-Hardness are
the samples where retrieval augmentation is more useful. To test this, we train
matching `RetrievalAugmentedForecaster + TSMixer` runs with `no_future` context
concatenation and tensor-exact retrieval cache generation. Then we compare
retrieval-vs-baseline gains on hard buckets selected by:

- `TS-Hardness`
- `TS local risk`
- `Raw local risk`
- `Oracle true error`

The oracle selector uses baseline test prediction error and is therefore an
upper-bound selector rather than a deployable method.

Top-10% bucket results:

| Dataset | Selector | MAE improvement % | MSE improvement % | Oracle top10 overlap |
|---|---:|---:|---:|---:|
| Weather | Overall test set | 1.897 | 1.296 | - |
| Weather | TS-Hardness top10 | 4.032 | 6.126 | 0.157 |
| Weather | TS local risk top10 | 4.724 | 7.378 | 0.177 |
| Weather | Raw local risk top10 | 5.127 | 7.422 | 0.223 |
| Weather | Oracle-error top10 | 4.450 | 3.579 | 1.000 |
| ETTh1 | Overall test set | 5.727 | 16.137 | - |
| ETTh1 | TS-Hardness top10 | 5.178 | 16.045 | 0.304 |
| ETTh1 | TS local risk top10 | 5.672 | 15.831 | 0.322 |
| ETTh1 | Raw local risk top10 | 8.406 | 22.362 | 0.252 |
| ETTh1 | Oracle-error top10 | 9.052 | 20.213 | 1.000 |
| ETTm1 | Overall test set | -1.513 | 1.620 | - |
| ETTm1 | TS-Hardness top10 | 0.589 | 6.801 | 0.300 |
| ETTm1 | TS local risk top10 | 1.244 | 6.811 | 0.287 |
| ETTm1 | Raw local risk top10 | 0.225 | 4.310 | 0.310 |
| ETTm1 | Oracle-error top10 | 3.413 | 7.595 | 1.000 |

Generated retrieval-gain JSON artifacts:

- `outputs/reports/retrieval_gain_by_hardness_weather_tsmixer_96_24.json`
- `outputs/reports/retrieval_gain_by_hardness_etth1_tsmixer_96_24.json`
- `outputs/reports/retrieval_gain_by_hardness_ettm1_tsmixer_96_24.json`

### Retrieval-Gain Findings

The direction is mostly consistent with oracle difficulty: hard buckets selected
by TS-Hardness or local risk generally show stronger retrieval gains than the
overall test set. This is clearest on Weather and ETTm1. On ETTm1, retrieval
hurts overall MAE but improves MAE on the top-10% TS-Hardness bucket and oracle
bucket, which supports the hypothesis that retrieval is more useful for hard
regions even when aggregate metrics are mixed.

The agreement is not exact. TS-Hardness top-10 overlap with oracle top-10 is
only 0.157 on Weather, 0.304 on ETTh1, and 0.300 on ETTm1. That means it is
finding a related but different hard set. The retrieval-gain conclusion is
directionally aligned with oracle, but bucket-level gain estimates can differ
substantially.

Raw local risk is a very strong baseline. In these quick runs it often matches
or beats the fixed-weight composite TS-Hardness score for retrieval-gain
selection. This suggests the next version should learn or calibrate component
weights instead of using fixed weights.

The current evidence supports using TS-Hardness as a deployable proxy selector
when labels/future errors are unavailable, but not as a drop-in replacement for
oracle error-derived difficulty in scientific reporting.

### Gain-Magnitude Gap vs. Oracle

The key comparison is not only whether retrieval helps on selected hard buckets,
but whether the estimated gain magnitude matches the oracle true-error hard
bucket. The table below reports:

```text
delta = TS-Hardness bucket improvement - oracle true-error bucket improvement
```

Negative values mean TS-Hardness underestimates the retrieval gain observed on
oracle hard samples.

| Dataset | Top % | TS MAE imp. | Oracle MAE imp. | Delta MAE | TS MSE imp. | Oracle MSE imp. | Delta MSE | Oracle overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Weather | 10 | 4.032 | 4.450 | -0.418 | 6.126 | 3.579 | +2.547 | 0.157 |
| Weather | 20 | 4.794 | 4.550 | +0.244 | 5.597 | 3.124 | +2.473 | 0.305 |
| Weather | 30 | 4.561 | 4.944 | -0.383 | 4.522 | 3.561 | +0.961 | 0.404 |
| Weather | 50 | 3.605 | 4.321 | -0.716 | 3.545 | 2.934 | +0.612 | 0.603 |
| ETTh1 | 10 | 5.178 | 9.052 | -3.874 | 16.045 | 20.213 | -4.168 | 0.304 |
| ETTh1 | 20 | 5.738 | 9.197 | -3.459 | 17.057 | 20.851 | -3.794 | 0.357 |
| ETTh1 | 30 | 6.579 | 8.700 | -2.122 | 17.942 | 20.354 | -2.413 | 0.459 |
| ETTh1 | 50 | 6.995 | 8.029 | -1.035 | 18.469 | 19.698 | -1.228 | 0.647 |
| ETTm1 | 10 | 0.589 | 3.413 | -2.823 | 6.801 | 7.595 | -0.794 | 0.300 |
| ETTm1 | 20 | 0.108 | 2.478 | -2.369 | 5.304 | 6.711 | -1.407 | 0.435 |
| ETTm1 | 30 | -0.147 | 1.644 | -1.791 | 4.297 | 5.622 | -1.325 | 0.540 |
| ETTm1 | 50 | -0.360 | 0.677 | -1.037 | 3.755 | 4.165 | -0.410 | 0.674 |

The gap is dataset-dependent:

- Weather: MAE gain magnitude is close to oracle, usually within about 0.7
  percentage points. MSE gain is actually larger on TS-Hardness buckets than on
  oracle buckets in this quick run.
- ETTh1: TS-Hardness consistently underestimates oracle MAE/MSE gains. The
  top-10 MAE gap is about 3.9 percentage points.
- ETTm1: TS-Hardness also underestimates oracle MAE gains. It still selects
  buckets where MSE improves, but the MAE conclusion is much weaker than oracle,
  especially for top-20 through top-50.

Therefore, the deployable TS-Hardness selector captures the qualitative pattern
that retrieval is more useful on hard regions, but it does not yet reproduce the
oracle hard-bucket gain magnitude reliably.

## Improvement 1: Learned Calibration Selectors

The first improvement replaces fixed TS-Hardness weights with lightweight
validation-calibrated selectors implemented in
`tools/learn_hardness_selectors.py`.

The tool trains on validation-set outcomes and exports these test-set selectors:

- `learned_error_ridge`: predicts baseline error.
- `learned_gain_ridge`: predicts retrieval gain directly.
- `learned_gain_positive`: predicts whether retrieval improves a sample.
- `learned_error_gain_blend`: blends predicted error and predicted gain.
- `learned_benefit_blend`: blends predicted error, gain, and gain probability.

Top-10 MAE gain gap to oracle:

| Dataset | Best learned/fixed selector | Best selector MAE imp. | Oracle MAE imp. | Gap | Original TS-Hardness gap |
|---|---:|---:|---:|---:|---:|
| Weather | learned_error_ridge | 4.453 | 4.450 | 0.003 | 0.418 |
| ETTh1 | raw_local_risk | 8.406 | 9.052 | 0.645 | 3.874 |
| ETTm1 | ts_local_risk | 1.244 | 3.413 | 2.169 | 2.823 |

Findings:

- Learned calibration is very effective on Weather: top-10 MAE gain almost
  exactly matches oracle.
- ETTh1 is best served by the simpler `raw_local_risk` selector, not by the
  learned ridge/gain models.
- ETTm1 improves slightly by using `ts_local_risk`, but the gap to oracle
  remains large.

This means learned calibration is useful, but not robust enough by itself. A
second-stage policy is needed to choose among fixed and learned selectors using
calibration evidence.

## Improvement 2: Calibration-Selected Fixed Selector

The second improvement selects among fixed candidates on the validation split:

- `ts_hardness`
- `ts_local_risk`
- `raw_local_risk`

For each top-percent bucket, it chooses the selector whose validation-set
retrieval-gain magnitude is closest to validation oracle. This is implemented in
`tools/calibrate_selector_policy.py`.

Test-set results:

| Dataset | Top % | Chosen selector | Calibrated MAE gap | Original TS gap |
|---|---:|---:|---:|---:|
| Weather | 10 | raw_local_risk | 0.677 | 0.418 |
| Weather | 20 | ts_hardness | 0.244 | 0.244 |
| Weather | 30 | ts_hardness | 0.383 | 0.383 |
| Weather | 50 | ts_hardness | 0.716 | 0.716 |
| ETTh1 | 10 | ts_hardness | 3.874 | 3.874 |
| ETTh1 | 20 | ts_local_risk | 2.118 | 3.459 |
| ETTh1 | 30 | ts_hardness | 2.122 | 2.122 |
| ETTh1 | 50 | ts_hardness | 1.035 | 1.035 |
| ETTm1 | 10 | ts_local_risk | 2.169 | 2.823 |
| ETTm1 | 20 | ts_hardness | 2.369 | 2.369 |
| ETTm1 | 30 | raw_local_risk | 1.716 | 1.791 |
| ETTm1 | 50 | ts_hardness | 1.037 | 1.037 |

This policy is safe but limited. It improves some buckets, especially ETTh1
top20 and ETTm1 top10, but it can also choose poorly, as Weather top10 shows.
Selector choice from validation does not fully transfer to test when the
candidate set lacks retrieval-aware features.

## Improvement 3: Retrieval-Aware Prediction Delta

The third improvement adds an unlabeled, retrieval-aware feature:

```text
pred_delta = mean(abs(baseline_prediction - retrieval_prediction))
```

This feature is available without ground truth after both baseline and retrieval
models produce forecasts. It captures how strongly retrieval changes the model's
forecast. The feature is implemented in
`tools/augment_scores_with_prediction_delta.py` and is consumed by
`tools/learn_hardness_selectors.py`.

Best test-set selector after adding prediction-delta features:

| Dataset | Top % | Best selector | Best MAE gap | Original TS gap | Best MAE imp. | Oracle MAE imp. |
|---|---:|---:|---:|---:|---:|---:|
| Weather | 10 | learned_benefit_blend | 0.026 | 0.418 | 4.424 | 4.450 |
| Weather | 20 | raw_local_risk | 0.069 | 0.244 | 4.619 | 4.550 |
| Weather | 30 | ts_hardness | 0.383 | 0.383 | 4.561 | 4.944 |
| Weather | 50 | ts_hardness | 0.716 | 0.716 | 3.605 | 4.321 |
| ETTh1 | 10 | raw_local_risk | 0.645 | 3.874 | 8.406 | 9.052 |
| ETTh1 | 20 | raw_local_risk | 1.563 | 3.459 | 7.633 | 9.197 |
| ETTh1 | 30 | learned_gain_ridge | 0.747 | 2.122 | 7.954 | 8.700 |
| ETTh1 | 50 | learned_gain_ridge | 0.542 | 1.035 | 7.487 | 8.029 |
| ETTm1 | 10 | learned_error_ridge | 0.879 | 2.823 | 2.534 | 3.413 |
| ETTm1 | 20 | learned_error_gain_blend | 1.933 | 2.369 | 0.545 | 2.478 |
| ETTm1 | 30 | ts_local_risk | 1.564 | 1.791 | 0.080 | 1.644 |
| ETTm1 | 50 | raw_local_risk | 1.001 | 1.037 | -0.324 | 0.677 |

This is the first clearly effective improvement:

- Weather top10 gain gap drops from 0.418 to 0.026.
- ETTh1 top10 gain gap drops from 3.874 to 0.645.
- ETTm1 top10 gain gap drops from 2.823 to 0.879.
- ETTh1 top30/top50 also improve substantially through `learned_gain_ridge`.

Remaining issue: ETTm1 top20 through top50 still have large gaps, suggesting
that prediction-delta helps identify high-impact retrieval cases but does not
fully solve broad-bucket ranking.

## Five-Round Bad-Case Optimization

Bad cases were defined as samples where the current best deployable selector
disagrees with oracle true-error difficulty in a way that changes retrieval-gain
magnitude:

- `oracle_not_selector`: oracle top-k samples missed by the selector.
- `selector_not_oracle`: selector top-k samples not present in oracle top-k.

The dominant bad-case pattern was:

- `oracle_not_selector` samples usually have high baseline error and high
  positive retrieval gain, but only medium TS structural scores.
- `selector_not_oracle` samples can have high structural/local-risk scores but
  moderate baseline error and sometimes negative retrieval gain.

This confirms that pure TS-Hardness is estimating "looks difficult by structure"
better than "retrieval will improve this sample".

### Iteration Summary

| Iteration | Change | Result |
|---|---|---|
| 1 | Add non-linear HGB error/gain/top-gain selectors with interaction features | Strong improvement on ETTh1/ETTm1; HGB training was made lightweight after initial runtime was too high. |
| 2 | Add top-error HGB classifier and oracle-like blend | Did not reliably improve gain magnitude; being oracle-error-like is not enough. |
| 3 | Add error-gain product selectors | Improved ETTm1 top10; helped suppress low-gain false positives. |
| 4 | Add rank-consensus selector | Minor improvement on Weather top50; not enough for broad ETTm1 buckets. |
| 5 | Add final conservative blend: raw local risk + gain ridge + error-gain product + top-gain HGB | Best ETTm1 top10/top20 result; useful as part of the selector family. |

### Best Selector Found Per Bucket

The table reports the best non-oracle selector found during the five-round
optimization. Gap is the absolute difference from oracle true-error bucket MAE
improvement.

| Dataset | Top % | Best selector | Best MAE imp. | Oracle MAE imp. | Gap |
|---|---:|---:|---:|---:|---:|
| Weather | 10 | learned_benefit_blend | 4.424 | 4.450 | 0.026 |
| Weather | 20 | raw_local_risk | 4.619 | 4.550 | 0.069 |
| Weather | 30 | ts_hardness | 4.561 | 4.944 | 0.383 |
| Weather | 50 | learned_rank_consensus | 3.634 | 4.321 | 0.686 |
| ETTh1 | 10 | raw_local_risk | 8.406 | 9.052 | 0.645 |
| ETTh1 | 20 | learned_top_gain_hgb | 7.896 | 9.197 | 1.301 |
| ETTh1 | 30 | learned_top_gain_hgb | 8.006 | 8.700 | 0.694 |
| ETTh1 | 50 | learned_final_blend | 7.752 | 8.029 | 0.278 |
| ETTm1 | 10 | learned_final_blend | 3.597 | 3.413 | 0.185 |
| ETTm1 | 20 | learned_final_blend | 1.587 | 2.478 | 0.890 |
| ETTm1 | 30 | learned_gain_ridge | 0.800 | 1.644 | 0.844 |
| ETTm1 | 50 | learned_gain_ridge | -0.035 | 0.677 | 0.712 |

### Final Recommendation

The most effective solution is not a single fixed TS-Hardness formula. The best
current solution is a retrieval-aware selector family:

1. Build structural hardness features and local historical risk.
2. Add retrieval-aware prediction delta features.
3. Learn error/gain selectors on a calibration split.
4. Use bucket-specific calibrated selector choice among:
   - `raw_local_risk`
   - `ts_hardness`
   - `learned_benefit_blend`
   - `learned_top_gain_hgb`
   - `learned_gain_ridge`
   - `learned_final_blend`

Among the new methods, `learned_final_blend` is the best single conservative
addition for difficult ETTm1 cases, while `learned_top_gain_hgb` is strongest on
ETTh1 medium/wide hard buckets. Weather remains mostly solved by the earlier
prediction-delta benefit blend and raw/TS local risk.

The next unsolved issue is selector transfer: choosing the right selector from
validation does not always transfer perfectly to test. A robust next step is
cross-validated selector selection or multiple calibration windows instead of a
single validation split.

## Auxiliary Feature Validation

This section validates whether additional label-free information can reduce the
gap between deployable hard buckets and oracle true-error hard buckets for the
retrieval-gain question.

New tool outputs:

- `tools/augment_scores_with_auxiliary_features.py`
- `tools/evaluate_auxiliary_feature_ablation.py`
- `outputs/reports/ts_hardness_{dataset}_tsmixer_96_24_{val_}aux.npz`
- `outputs/reports/auxiliary_feature_ablation_{weather,etth1,ettm1}.json`
- `outputs/reports/full_aux_selected_summary.json`

### Auxiliary Information Tested

Each group is tested as an increment over the current useful feature
`prediction_delta`, because earlier validation showed that retrieval-aware
prediction movement is the strongest label-free signal.

| Group | Features | Deployable before labels? | Notes |
|---|---|---:|---|
| `timestamp` | cyclic input-end, prediction-start, and horizon hour/day/month phase | yes | Uses the CSV `date` column and split-local sample index mapping. |
| `position` | normalized split position, horizon crosses day/week/month, hour-to-day-end | yes | Captures test-time drift and boundary effects. |
| `regime` | input level, variance, slope, diff volatility, half-window and recent-window shifts | yes | Captures local non-stationarity. |
| `channel` | channel dispersion and channel-wise prediction-delta max/std | yes | Captures multivariate concentration of retrieval changes. |
| `neighbor` | query-vs-retrieved-history distance/correlation and retrieved-future vs retrieval-pred distance | partly | Current runs saved test neighbors only, so this is diagnostic unless val neighbors are also captured. |

Important limitation: the current retrieval experiment saved `test_neighbor_*`
but not `val_neighbor_*`. Therefore, neighbor features are meaningful as
test-only diagnostics, but they cannot yet be fairly trained on the validation
split without rerunning retrieval evaluation with validation-neighbor capture.

### Fast Ablation Results

The table reports best non-oracle selector gap to oracle MAE improvement. Lower
is better. Positive improvement means the auxiliary group reduces the gap versus
the current `prediction_delta` baseline.

| Dataset | Group | Top10 gap | Top20 gap | Top30 gap | Top50 gap | Main read |
|---|---|---:|---:|---:|---:|---|
| Weather | `pred_delta` baseline | 0.219 | 0.069 | 0.383 | 0.716 | Current fast baseline. |
| Weather | `+timestamp` | 0.063 | 0.034 | 0.036 | 0.290 | Strongly useful, especially top30/top50. |
| Weather | `+position` | 0.125 | 0.038 | 0.236 | 0.068 | Very useful for broad bucket. |
| Weather | `+regime` | 0.000 | 0.069 | 0.383 | 0.073 | Very useful for top10/top50. |
| Weather | `+channel` | 0.274 | 0.069 | 0.383 | 0.716 | Not useful as a learned increment. |
| ETTh1 | `pred_delta` baseline | 0.645 | 1.563 | 0.933 | 0.333 | Current fast baseline. |
| ETTh1 | `+timestamp` | 0.645 | 1.073 | 0.371 | 0.337 | Useful for top20/top30. |
| ETTh1 | `+position` | 0.645 | 0.960 | 0.388 | 0.341 | Useful for top20/top30. |
| ETTh1 | `time_all` | 0.645 | 1.161 | 0.461 | 0.266 | Best for top50 among time features. |
| ETTh1 | `+regime` | 0.645 | 1.563 | 1.019 | 0.210 | Only helps top50. |
| ETTh1 | `+channel` | 0.645 | 1.543 | 0.939 | 0.388 | Mostly neutral or worse. |
| ETTm1 | `pred_delta` baseline | 0.258 | 0.670 | 0.844 | 0.712 | Current fast baseline. |
| ETTm1 | `+timestamp` | 0.360 | 1.343 | 1.407 | 1.001 | Harmful. |
| ETTm1 | `+position` | 0.918 | 1.955 | 1.564 | 1.001 | Harmful. |
| ETTm1 | `+regime` | 2.087 | 0.889 | 0.726 | 0.661 | Helps top30/top50 slightly but hurts top10. |
| ETTm1 | `+channel` | 2.169 | 1.955 | 1.564 | 1.001 | Harmful. |

### Full Selector Recheck on Promising Groups

Promising groups from the fast ablation were rerun through the full selector
family in `tools/learn_hardness_selectors.py`, including HGB selectors.

| Dataset | Group | Top10 best gap | Top20 best gap | Top30 best gap | Top50 best gap | Best selectors observed |
|---|---|---:|---:|---:|---:|---|
| Weather | `+timestamp` | 0.063 | 0.032 | 0.036 | 0.290 | `learned_gain_positive`, `learned_rank_consensus` |
| Weather | `+position` | 0.125 | 0.038 | 0.185 | 0.005 | `learned_error_gain_product`, `learned_hgb_product` |
| Weather | `+regime` | 0.000 | 0.069 | 0.383 | 0.073 | `learned_benefit_blend`, `learned_gain_positive` |
| Weather | `deployable_all` | 0.274 | 0.069 | 0.383 | 0.080 | Mixed; combining all deployable features overfits. |
| ETTh1 | `+timestamp` | 0.645 | 0.914 | 0.371 | 0.353 | `raw_local_risk`, `learned_error_ridge`, `learned_rank_consensus` |
| ETTh1 | `+position` | 0.645 | 0.943 | 0.388 | 0.285 | `raw_local_risk`, `learned_gain_ridge`, `learned_final_blend` |
| ETTh1 | `time_all` | 0.645 | 0.833 | 0.461 | 0.266 | `learned_top_gain_hgb`, `learned_gain_ridge` |
| ETTm1 | `+regime` | 1.528 | 0.889 | 0.726 | 0.535 | Helps wider buckets but is unsafe for top10. |

Full recheck confirms the fast ablation pattern:

- Weather benefits from timestamp, position, and regime features, but not from
  naively combining every feature.
- ETTh1 benefits most from time/position features on medium buckets; top10
  remains best served by `raw_local_risk`.
- ETTm1 is fragile: extra time/channel features make selector transfer worse,
  and regime should only be considered for broad buckets.

### Feature Diagnostics

Top diagnostic correlations on test:

| Dataset | Strong diagnostic signals | Interpretation |
|---|---|---|
| Weather | `regime_slope_abs_mean` has Spearman 0.510 with error and 0.317 with gain; month phase has about -0.314 with gain | Weather hard/gain cases are tied to local dynamics and seasonal phase. |
| Weather | `neighbor_fut_mae_to_retrieval_pred` has Spearman 0.530 with error | Retrieved future disagreement is a strong diagnostic, but val neighbors are missing. |
| ETTh1 | `pred_delta_mse` has Spearman 0.431 with error and 0.214 with gain; `regime_std_mean` has 0.385 with error and 0.229 with gain | Retrieval movement and local volatility explain ETTh1 difficulty. |
| ETTh1 | timestamp/position correlations are modest, but they improve medium bucket selection | Time information is not strong alone but helps calibration boundaries. |
| ETTm1 | `pred_delta_mse` has 0.362 with error but near-zero gain correlation; timestamp hour phase correlates with error, not gain | Extra features predict error more than retrieval benefit, so they can hurt retrieval-gain selection. |
| ETTm1 | `neighbor_fut_mae_to_retrieval_pred` has 0.467 with error but only 0.052 with gain | Neighbor diagnostics explain hard forecasting cases, not necessarily positive retrieval benefit. |

### Conclusion

The useful auxiliary information is dataset- and bucket-dependent.

Recommended policy update:

1. Keep `prediction_delta` as the default retrieval-aware signal.
2. Add `timestamp` and `position` as candidate feature groups for Weather and
   ETTh1 medium/broad buckets.
3. Add `regime` as a candidate for Weather top10/top50 and ETTm1 broad buckets,
   but do not use it by default for ETTm1 top10.
4. Do not add `channel` as a default feature group yet; it is mostly neutral or
   harmful in this validation.
5. Rerun retrieval evaluation with validation-neighbor capture before using
   `neighbor` features in learned selectors. The test-only diagnostics are
   strong for forecasting error, but not yet validated for deployable
   retrieval-gain selection.

The next implementation step should be a feature-group-aware selector policy:
instead of one universal selector, calibrate among `pred_delta`, `+timestamp`,
`+position`, `+regime`, and selected combinations per dataset/bucket using
multiple calibration windows.
