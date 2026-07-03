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

## Research Artifacts

- `configs/`: tracked representative experiment inputs.
- `scripts/`: small parameterized launchers.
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
- If a result is selected as "best", record both the selected config and the
  source artifact paths in the report.

## Current Technical Debt

- Retrieval V2 and V4 answer different engineering questions. Scientific
  comparisons should state which retrieval backend produced the result.
