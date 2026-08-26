# Project Structure

The repository keeps historical experiment paths stable. Instead of moving old
outputs, new work should follow these ownership rules.

## Source Code

- `run.py`: only the YAML/CLI entry point and experiment orchestration setup.
- `exp/`: training loops, evaluation loops, and experiment-level behavior.
- `models/`: forecasting backbones only.
- `retrieval_aug/`: retrieval-augmented adapters, fusion strategies, and gates.
- `retrieval/`: retrieval builders, embedding model factory, and retrieval
  backends.
- `data_provider/`: dataset construction and hard/easy sample subset wrappers.
- `tools/`: reusable analysis modules and command-line analysis tools.
  - `tail_synthesis_utils.py`: causal retrieval, history-only detector features,
    aligned interpolation, and retrieved state-transition graft primitives.
  - `run_tail_synthesis_experiment.py`: main E1 B0–B6 experiment.
  - `run_tail_synthesis_optimization.py`: validation-only E1D–E1F detector and
    synthesis mechanism screen; deliberately does not construct test data.
  - `run_joint_hard_rag_augmentation_poc.py`: no-removal model × data region
    discovery and full-data targeted-RAG augmentation controls.
  - `run_hard_sample_geometry_study.py`: cross-model/cross-dataset data and
    latent-manifold characterization of hard samples.
  - `run_model_conditioned_transition_rag.py`: train-only latent transition
    atlas, causal transition synthesis, coverage diagnostics, and four-group
    cross-dataset/cross-model augmentation POC.
  - `run_time_aware_transition_backtest.py`: train-internal rolling backtest of
    calendar/recency reranking, single-model uncertainty risk, and
    model-consensus donor selection without validation/test access.
  - `run_consensus_donor_rag_poc.py`: sequential high-risk donor, synthesis
    coverage, and equal-budget downstream gates for model-consensus RAG.
  - `run_inference_time_consensus_rag_poc.py`: frozen-model query-conditioned
    retrieval predictions, risk gating, and development alpha selection.
  - `run_inference_time_time_rag_frozen.py`: frozen cross-dataset/model
    confirmation of the selected inference-time Time-RAG method.

## Research Artifacts

- `configs/`: tracked representative experiment inputs.
- `scripts/`: small parameterized launchers.
- `docs/MODEL_CONDITIONED_DATA_GAP_LOG.md`: current source of truth for the
  corrected model × data hard-region protocol, results, and decisions. Its old
  random-hole sections are explicitly archived as off-mainline diagnostics.
- `docs/RAG_AUGMENTATION_RESEARCH_SUMMARY.md`: readable research narrative for
  why static training-time RAG augmentation failed frozen validation and why
  query-conditioned inference-time RAG passed the current POC.
- `docs/rag_augmentation_report/`: self-contained Chinese report, Matplotlib
  figures, source metrics, and figure-generation script for offline download.
- `docs/RETRIEVAL_AUGMENTED_TAIL_SYNTHESIS_LOG.md`: historical E0–E1F tail
  synthesis protocol and evidence.
- `reports/`: human-readable experiment reports.
- `outputs/`: ignored generated predictions, checkpoints, difficulty files, and
  analysis JSON/CSV.

## Where New Work Goes

Add a new backbone config:

```text
configs/baselines/<dataset>_<backbone>_<seq>_<pred>.yaml
```

Add a retrieval config:

```text
configs/retrieval_aug/<dataset>_<backbone>_<method>_<seq>_<pred>.yaml
```

Add a new analysis launcher only when it is reusable:

```text
scripts/<verb>_<object>.sh
```

Add an analysis helper:

```text
tools/<verb>_<object>.py
```

## Refactoring Rules

- Do not commit large sweep config families.
- Do not commit one-off runner scripts.
- Keep reusable code in `tools/*_utils.py` or a clearly named analysis module.
- Keep final experiment narratives in `reports/`.
- Update the active synthesis log before copying conclusions into reports.
- If a result is selected as "best", record both the selected config and the
  source artifact paths in the report.

## Current Technical Debt

- Retrieval V2 and V4 answer different engineering questions. Scientific
  comparisons should state which retrieval backend produced the result.
