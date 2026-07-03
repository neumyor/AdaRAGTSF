# Research Workflow

This project studies retrieval augmentation on hard samples. The unit of evidence
is a comparable pair:

```text
backbone baseline  vs.  RetrievalAugmentedForecaster with the same backbone
```

The pair must share dataset, split, horizon, selected channels, random seed policy
where practical, and difficulty definition.

## Core Question

Retrieval augmentation is useful only if it improves difficult forecasting cases
without hiding a large regression in the full test set. The standard report must
therefore include:

- Overall MAE and MSE
- Hard-bucket MAE/MSE for top10, top20, top30, top40, and top50 difficulty samples
- The exact baseline result directory
- The exact retrieval result directory
- The difficulty file used to define hard samples
- The retrieval signature or cache identity

## Canonical Pipeline

1. **Backbone baseline**

   Train or locate the plain backbone result. This is the reference for both
   difficulty generation and improvement percentages.

   ```bash
   python3 run.py --config configs/baselines/weather_phaseformer_192_96.yaml
   ```

2. **Difficulty generation**

   Generate difficulty from baseline prediction errors. The primary format is a
   NumPy array with sample index and normalized difficulty value.

   ```bash
   python3 tools/generate_difficulty.py \
     --config configs/baselines/weather_phaseformer_192_96.yaml \
     --checkpoint <baseline-checkpoint>
   ```

3. **Retrieval-augmented training**

   Train `RetrievalAugmentedForecaster` with the same backbone family and a documented
   retrieval signature.

   ```bash
   python3 run.py --config configs/retrieval_aug/weather_phaseformer_context_concat_192_96.yaml
   ```

4. **Hard-bucket analysis**

   Compare retrieval predictions with baseline predictions using the difficulty
   file from step 2.

   ```bash
   python3 tools/hard_sample_topk_percent_analysis.py \
     --baseline-results <baseline-results-dir> \
     --retrieval-results <retrieval-results-dir> \
     --difficulty-file <difficulty-file.npy> \
     --output outputs/reports/<dataset>_hard_samples.json
   ```

5. **Summary update**

   Save generated JSON/CSV artifacts under `outputs/`, then update a committed
   report or notes file only when the result changes the research conclusion.

   - the candidate config
   - the metric table
   - whether the setting passed the chosen criterion
   - the next action

## Default Decision Criteria

Use the strict criterion when selecting a setting:

- top10/top20/top30 MAE improvement must be positive
- top10/top20/top30 MSE improvement must be positive

Use the broader criterion for research summaries:

- report top10 through top50
- report overall MAE/MSE
- mark cases where hard-bucket gains trade off against overall regressions

## Retrieval Setting Taxonomy

Use short tags consistently:

- `nf`: no future information is included in the retrieval input
- `ic`: includes current/history context according to the config
- `ha`: hard-aware variant
- `hard`: hard-gate retrieval weighting
- `soft<N>`: soft gate with hidden dimension `N`
- `tXX`: hard threshold encoded as percent-like shorthand
- `lsXX`: low scale encoded as percent-like shorthand
- `lr...`: learning rate
- `ep...`: training epochs
- `cos` or `cosine`: cosine learning-rate schedule

## Known Current Findings

- Hard-gate variants have often been unstable and should not be the default next
  direction unless a specific dataset justifies them.
- Soft-gate + no-future + smaller learning rate is the strongest ETTh1/PatchTST
  direction so far.
- Some datasets show hard-bucket gains while losing overall performance; those
  should be reported as mixed, not success.
- Retrieval backend settings are part of the scientific protocol. Current
  retrieval experiments should use the canonical causal retrieval builder, and
  comparisons must be regenerated when backend settings change.
