# Tools Guide

The `tools/` directory supports the research workflow:

```text
baseline results -> difficulty file -> retrieval results -> hard-bucket analysis -> summary
```

Prefer adding reusable helpers to `*_utils.py` and keeping command-line scripts
thin. One-off experiment scripts should still write machine-readable JSON/CSV so
they can be summarized later.

## Workflow Tools

- `generate_difficulty.py`: builds error-based difficulty files from a baseline.
- `hard_sample_topk_percent_analysis.py`: compares backbone vs retrieval on
  top-percent hard-sample buckets.
- `compare_sample_improvement.py`: sample-level improvement comparisons.
- `compare_experiment_difficulty.py`: difficulty/improvement relationship checks.
- `eval_embedding_models.py`: retrieval embedding comparisons.
- `evaluate_ts_hardness.py`: estimates model-specific time-series hardness from
  structural neighbors and compares it with observed prediction-error difficulty.
- `compare_retrieval_gain_by_hardness.py`: compares baseline vs retrieval
  improvements on hard buckets selected by TS-Hardness, local risk, raw local
  risk, and oracle prediction-error difficulty.
- `learn_hardness_selectors.py`: trains validation-calibrated error/gain
  selectors and exports learned test-set hardness scores.
- `calibrate_selector_policy.py`: chooses a selector per top-percent bucket
  using validation retrieval-gain calibration.
- `calibrate_feature_group_policy.py`: chooses the feature-group variant and
  selector from a chronological validation train/select split, then evaluates
  test once for true-error, gain, and error-gain oracle targets.
- `augment_scores_with_prediction_delta.py`: appends baseline-vs-retrieval
  prediction-delta features for retrieval-aware selector learning.
- `augment_scores_with_auxiliary_features.py`: appends timestamp, prediction
  window-position, local-regime, channel, and retrieval-neighbor diagnostic
  features to TS-Hardness score files. It also appends `rb_*`
  retrieval-benefit features based on approximate training-neighbor quality and
  retrieval prediction-delta direction.
- `evaluate_auxiliary_feature_ablation.py`: runs fast final/exploratory
  feature-group ablations for retrieval-beneficial hard-bucket selection.

## Helper Modules

- `data_io_utils.py`: load result bundles, args, checkpoints, and NumPy arrays.
- `error_metrics_utils.py`: MAE/MSE/RMSE and error deltas.
- `difficulty_utils.py`: difficulty normalization and index alignment.
- `ranking_utils.py`: top-k and percentile ranking helpers.
- `summary_utils.py`: JSON/CSV/table output helpers.
- `plotting_utils.py`: plots for analysis artifacts.
- `retrieval_loader_utils.py`: rebuild datasets and retrieval builders from
  saved configs.
- `experiment_loader.py`: locate and load experiment artifacts.
- `ts_hardness_utils.py`: raw/ACF/frequency/trend/statistical features, local
  risk estimation, novelty/effective-support scoring, and hard-sample metrics.

The API reference below is kept for the modules that are commonly imported by
analysis scripts.

# Tools Module Reference

Centralized documentation for the reusable helper packages under `tools/`. Each section describes a functional group, the module path, and every public API with parameter details.

## Data I/O Helpers (`tools/data_io_utils.py`)

### `resolve_path(path_like)`
Converts any string or `Path` into a resolved `Path` object.
- **Parameters**: `path_like`: path-like object to convert.

### `load_numpy(path_like, allow_pickle=False)`
Loads a NumPy array with existence checks.
- **Parameters**: `path_like`: file path; `allow_pickle`: pass-through to `np.load` for object arrays.

### `load_prediction_bundle(result_dir, split)`
Loads `{split}_pred.npy`, `true.npy`, `indices.npy` and returns them as a tuple.
- **Parameters**: `result_dir`: directory containing result bundles; `split`: dataset split name.

### `locate_args_file(exp_dir, extra_candidates=None)`
Finds the first config file (`args.json`/`config.json`/YAML) in an experiment directory.
- **Parameters**: `exp_dir`: experiment directory; `extra_candidates`: optional filename overrides.

### `load_args_dict(exp_dir)`
Loads experiment arguments as a dictionary (supports JSON & YAML).
- **Parameters**: `exp_dir`: experiment directory.

### `load_checkpoint(checkpoint_path, map_location='cpu')`
Wraps `torch.load` with a friendlier error when the checkpoint is missing.
- **Parameters**: `checkpoint_path`: file path; `map_location`: device string or `torch.device`.

## Error Metric Utilities (`tools/error_metrics_utils.py`)

### `compute_sample_errors(pred, true, metric='mae', axis=None)`
Computes per-sample errors using MAE/MSE/RMSE.
- **Parameters**: `pred`, `true`: arrays with identical shapes; `metric`: `'mae' | 'mse' | 'rmse'`; `axis`: reduction axis (default flattens all but batch).

### `reduce_errors(errors, reduction='mean')`
Aggregates error vectors into scalar statistics.
- **Parameters**: `errors`: numeric array; `reduction`: `'mean' | 'median' | 'sum' | 'none'`.

### `compare_models(primary_errors, baseline_errors)`
Returns element-wise `baseline - primary` deltas.
- **Parameters**: `primary_errors`, `baseline_errors`: aligned sequences of error values.

## Plotting Utilities (`tools/plotting_utils.py`)

### `plot_scatter_with_fit(x, y, title, xlabel, ylabel, save_path, annotate_corr=True)`
Creates a scatter chart with optional linear fit and Pearson annotation.
- **Parameters**: `x`, `y`: numeric arrays; `title`, `xlabel`, `ylabel`: text labels; `save_path`: output file; `annotate_corr`: include correlation text.

### `plot_multiseries_panels(panels, suptitle, save_path, time_axis=None)`
Plots stacked line panels for dictionaries like `{label: series}`.
- **Parameters**: `panels`: list of dicts; `suptitle`: figure title; `save_path`: output path; `time_axis`: optional shared x-axis values.

### `plot_histograms(data_dict, bins, title, save_path)`
Draws overlapping histograms for multiple sequences.
- **Parameters**: `data_dict`: map label→values; `bins`: histogram bins; `title`: plot title; `save_path`: output path.

## Retrieval & Loader Utilities (`tools/retrieval_loader_utils.py`)

### `namespace_from_dict(config)`
Converts a dict to an argparse-like namespace, asserting required dataset keys exist.
- **Parameters**: `config`: dictionary containing dataset config values.

### `build_dataloader_from_args(args_dict, split='test')`
Rebuilds `(dataset, dataloader)` using `data_provider` from saved args.
- **Parameters**: `args_dict`: dataset argument dictionary; `split`: `'train'|'val'|'test'`.

### `build_retrieval_builder(builder_config, model)`
Instantiates the canonical causal retrieval builder from config + model.
- **Parameters**: `builder_config`: config dict; `model`: encoder module.

### `ensure_built(builder, datasets)`
Calls `build_if_needed` on the provided builder with `(train, val, test)` datasets.
- **Parameters**: `builder`: retrieval builder instance; `datasets`: tuple of datasets.

## Summary Output Utilities (`tools/summary_utils.py`)

### `ensure_dir(path_like)`
Creates a directory (parents included) and returns the resolved `Path`.
- **Parameters**: `path_like`: directory path.

### `write_json(data, save_path, indent=2)`
Writes a mapping to JSON with UTF-8 encoding.
- **Parameters**: `data`: mapping; `save_path`: output file; `indent`: indentation spaces.

### `write_table(rows, save_path)`
Persists tabular data (list of dicts or pandas DataFrame) as CSV.
- **Parameters**: `rows`: iterable of row mappings or DataFrame; `save_path`: output CSV.

## Ranking Utilities (`tools/ranking_utils.py`)

### `rank_indices(values, descending=False)`
Returns indices sorting the data ascending/descending.
- **Parameters**: `values`: numeric sequence; `descending`: sort order toggle.

### `topk_indices(values, k, largest=False)`
Fast top-k selection for smallest or largest values.
- **Parameters**: `values`: numeric sequence; `k`: number of items; `largest`: select largest when True.

### `bucketize_by_percentile(values, percentiles)`
Assigns percentile buckets and returns `(bins, edges)`.
- **Parameters**: `values`: numeric sequence; `percentiles`: iterable of percentile edges.

## Difficulty Utilities (`tools/difficulty_utils.py`)

### `normalize_scores(scores, eps=1e-8)`
Min–max normalizes scores to `[0, 1]` with epsilon guard.
- **Parameters**: `scores`: numeric sequence; `eps`: stability constant.

### `align_indices_and_scores(indices_with_scores)`
Splits `(N,2)` arrays into index and score vectors.
- **Parameters**: `indices_with_scores`: array shaped `(N, 2)`.

## Embedding Utilities (`tools/embedding_utils.py`)

### `run_reducer(features, reducer='tsne', **kwargs)`
Projects features to 2-D using t-SNE or UMAP.
- **Parameters**: `features`: array shaped `(N, D)`; `reducer`: `'tsne'|'umap'`; `**kwargs`: forwarded reducer params.

## Gate Sweep Utilities (`tools/gate_sweep_utils.py`)

### `sweep_thresholds(thresholds, evaluate_fn, save_path=None)`
Runs `evaluate_fn(threshold)` for each threshold and optionally logs JSON results.
- **Parameters**: `thresholds`: iterable of floats; `evaluate_fn`: callable returning metric dict; `save_path`: optional JSON output path.

## Difficulty & Neighbor Analytics Helpers (`tools/error_metrics_utils.py`, `tools/difficulty_utils.py`)
Use these together for scripts that need to compute error/difficulty correlations.

## Retrieval Embedding Evaluation (`tools/eval_embedding_models.py`)
Benchmark retrieval embeddings such as full sequence, tail focus, step subset, or PACF. The script rebuilds retrieval caches, averages neighbor futures, and reports MAE/MSE metrics per split so different embeddings can be compared horizontally.

---

These modules can be imported directly from `tools`. Example:

```python
from tools.data_io_utils import load_prediction_bundle
from tools.plotting_utils import plot_scatter_with_fit
``` 

Keep this README updated as additional helper modules are added.
