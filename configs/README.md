# Config Guide

Tracked configs are representative protocols, not experiment sweep archives.
Temporary sweeps belong under `outputs/` or another ignored run directory.

## Layout

```text
configs/
├── baselines/
│   └── <dataset>_<backbone>_<seq>_<pred>.yaml
└── retrieval_aug/
    └── <dataset>_<backbone>_<method>_<seq>_<pred>.yaml
```

Examples:

- `configs/baselines/weather_phaseformer_192_96.yaml`
- `configs/retrieval_aug/weather_phaseformer_context_concat_192_96.yaml`
- `configs/retrieval_aug/weather_patchtst_context_concat_192_96.yaml`

## Model Separation

Baseline configs use a backbone directly:

```yaml
model:
  name: PhaseFormer
  params:
    enc_in: 21
```

Retrieval-augmented configs use a single adapter model and declare the backbone
inside `model.backbone`:

```yaml
model:
  name: RetrievalAugmentedForecaster
  backbone:
    model_class: PhaseFormer
    params:
      enc_in: 21
  retrieval_aug:
    retrieval_aug_method: context_concat
    fusion_layout: in_context
    retrieval_backend: faiss
    retrieval_backend_params:
      index: flat
  gate:
    difficulty_mode: original
```

Retrieval configs should keep training caches compact unless an analysis tool
explicitly needs full split tensors:

```yaml
retrieval:
  retrieval_cache_payload: minimal  # use analysis only for neighbor inspection tools
```

The causal builder is backend-open. Current supported `retrieval_backend` values:

- `faiss`
- `lancedb`

Backend-specific options go under `retrieval_backend_params`. Offline neighbor
cache generation is controlled separately by top-level retrieval settings:

```yaml
retrieval:
  precompute_engine: auto  # auto | backend | tensor_exact
  tensor_exact_channel_batch_size: 16
```

`auto` uses vectorized exact Top-K for flat L2 retrieval, which is the default
path for high-channel datasets such as Traffic. Set `precompute_engine: backend`
when an experiment must exercise the selected vector backend during cache
generation. LanceDB supports `batch_search: exact` for fast offline cache
generation and `batch_search: lancedb` for per-query LanceDB search semantics.
The single-query LanceDB path uses a real `timestamp < query_timestamp`
predicate.
For LanceDB offline cache builds, prefer `defer_table_writes: true` and a larger
top-level `retrieval_query_batch_size` such as 1024 when memory allows.

This keeps the combinatorics explicit: the same retrieval augmentation method can
wrap different backbones, and the same backbone can be evaluated with or without
retrieval augmentation.

## YAML Sections

`run.py` flattens these top-level sections:

- `experiment`
- `logging`
- `checkpoint`
- `data`
- `window`
- `training`
- `device`
- `retrieval`
- `augmentation`
- `model`
- `args`

Inside `model`, `run.py` understands:

- `model.name`
- `model.params`
- `model.backbone.model_class`
- `model.backbone.params`
- `model.retrieval_aug`
- `model.fusion`
- `model.gate`

## Comparability Checklist

Before comparing baseline and retrieval-augmented runs, verify:

- same dataset and split
- same `seq_len`, `label_len`, `pred_len`
- same selected channels
- compatible backbone hyperparameters
- same difficulty file when difficulty gating is enabled
- same causal retrieval backend settings and embedding model when comparing retrieval variants
- same metric calculation script
