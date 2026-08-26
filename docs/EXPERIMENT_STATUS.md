# Experiment Status

> **Research direction notice:** the active question is how to use
> model-conditioned transition gaps for query-specific inference-time RAG.
> The current protocol and
> results are maintained in
> [`MODEL_CONDITIONED_DATA_GAP_LOG.md`](MODEL_CONDITIONED_DATA_GAP_LOG.md).
> This page remains a legacy evidence map and is not a synthesis result table.

Current decision (2026-08-25): static training-time CDRAG remains no-go, but the
query-conditioned inference-time direction passed its POC. Time-RAG with alpha
`0.1`, selected only on ETTh1 validation development, improved frozen ETTm2
risk-target/overall MAE by `4.343%/0.970%` for TSMixer and `1.155%/0.253%` for
SegRNN, beating Base, latent-only RAG, and model-consensus RAG in both models.
No model parameters were updated and test was not constructed or read. The
current gate is a label-free batch/transductive inference GO; a fixed-threshold
streaming confirmation is still required before final test evaluation.

This page summarizes the current evidence map for the hard-sample retrieval
study. Raw historical logs are not committed; regenerate comparable artifacts
under `outputs/` when updating these conclusions. Positive percentages mean
retrieval improves over the matching backbone.

## Status Labels

- `strong`: overall MAE/MSE are both positive and hard buckets are broadly
  positive.
- `hard-positive`: hard buckets improve, but overall metrics or some buckets are
  mixed.
- `mixed`: some useful signal exists, but the setting is not a clean win.
- `negative`: retrieval is worse or clearly unstable under the current setting.

## Current Map

| Dataset | Backbone | Status | Current Reading |
|---|---|---|---|
| traffic | PatchTST | strong | `r2_v8` gives positive overall and top10-50 hard-bucket MAE/MSE. |
| traffic | SegRNN | strong | Aggregate summary shows positive overall and hard-bucket gains. |
| traffic | TSMixer | hard-positive | Top10-30 are positive; broader top40/top50 MSE becomes weak/negative. |
| traffic | PhaseFormer | hard-positive | Hard buckets improve, but overall MAE is slightly negative. |
| etth1 | TSMixer | strong | Overall and hard buckets are broadly positive. |
| etth1 | PatchTST | mixed | Overall is positive, but hard-bucket MSE remains negative in current best table. |
| etth1 | PhaseFormer | hard-positive | Hard buckets improve; overall is slightly negative. |
| etth1 | SegRNN | mixed | Top10-30 improve; wider buckets and overall become weak/negative. |
| weather | TSMixer | hard-positive | Top10-30 improve strongly; overall is negative. |
| weather | SegRNN | mixed | MSE improves on hard buckets, but MAE and overall are weak. |
| weather | PatchTST | negative | Current selected aggregate is negative overall and in hard buckets. |
| electricity | PhaseFormer | hard-positive | MSE improves strongly; MAE weakens beyond top30 and overall is negative. |
| electricity | TSMixer | mixed | Overall slightly positive, but top10/top20 are not consistently positive. |
| electricity | PatchTST | mixed | Hard-bucket MSE improves, but MAE and overall are negative. |
| electricity | SegRNN | negative | Retrieval is clearly worse in current summaries. |

## Selected Findings

- ETTh1/PatchTST established the main design lesson: hard gate was unstable;
  soft gate + no-future + small learning rate was the first overall positive
  direction.
- Traffic/PatchTST reached a cleaner hard-sample success with
  `traffic_patchtst_r2_v8_nf_original_lr5e4_ep30_cos_localrev`.
- Hard-loss weighting on top of the ETTh1/PatchTST best setting was effectively
  flat; improvements were near zero and should not be treated as a new win.
- Weather and electricity need more careful interpretation because hard-bucket
  gains often trade off against overall regressions.

## Next Cleanup Targets

1. Add source artifact paths for every row in this status table.
2. Split future summaries by criterion: strict top10-30 success vs. exploratory
   top10-50 evidence.
3. Regenerate comparisons when changing retrieval backend settings. Current
   retrieval experiments should use `causal_retrieval_builder.py` with the
   documented backend settings.
