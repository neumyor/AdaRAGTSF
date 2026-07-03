# Retrieval Augmentation Design

The project has one official retrieval-augmented forecasting entry point:

```text
RetrievalAugmentedForecaster
```

It is an adapter, not a backbone. It composes:

1. a forecasting backbone
2. a retrieval builder/backend
3. a retrieval embedding model
4. a fusion method
5. an optional difficulty gate

## Why One Adapter

Retrieval augmentation and backbone forecasting are independent axes:

- the same backbone can run with no retrieval, context concatenation, or a future
  retrieval method
- the same retrieval method can wrap `PhaseFormer`, `PatchTST`, `SegRNN`, or
  `TSMixer`

Creating a new model class for every combination causes name drift and repeated
logic. The adapter keeps the combinatorics in config rather than in Python class
names.

## Current Method

The current implemented method is:

```text
retrieval_aug_method: context_concat
```

It retrieves neighbor history/future windows and builds a longer context sequence
for the chosen backbone.

All official retrieval-augmented runs use the timestamp-causal retrieval builder
(`retrieval_builder_v3.py`) with `FaissRetrievalV4`. The causal invariant is:

```text
corpus_timestamp < query_timestamp
```

This is enforced inside the retrieval backend with timestamp metadata, not by
ad hoc split-name assumptions. Older non timestamp-causal builders are not part
of the supported experiment path.

Supported fusion layouts:

- `in_context`: `[neighbor_history, neighbor_future, current_history]`
- `standard_rag`: `[current_history, neighbor_history, neighbor_future]`
- `history_align`: `[neighbor_history, current_history, neighbor_future]`
- `no_future`: `[neighbor_history, current_history]`

Supported gate modes:

- `original`: no difficulty gate
- `difficulty-hard-gate`: thresholded difficulty gate
- `difficulty-soft-gate`: learned difficulty gate

## Package Boundaries

- `models/` contains backbones only.
- `retrieval_aug/` contains retrieval-augmented adapters and fusion methods.
- `retrieval/` contains retrieval builders and search backends.
- `tools/` contains analysis workflows and metric utilities.

## Adding a New Retrieval Method

Do not add `MyNewRA.py` under `models/`.

Instead:

1. add method-specific code under `retrieval_aug/`
2. expose it through `RetrievalAugmentedForecaster`
3. add a config field under `model.retrieval_aug`
4. add tests for method selection and shape behavior
5. document the method in this file

Only add a second adapter class if the forward contract is fundamentally
different from forecasting with a retrieved context.
