# Agent Maintenance Rules

This repository studies retrieval augmentation on hard samples in time-series
forecasting. Future coding agents must keep the repository small, reproducible,
and focused on that research question.

## Environment Management

- Use `uv` for local environments.
- Preferred setup:

  ```bash
  uv venv
  uv pip install -r requirements.txt
  ```

- Preferred commands:

  ```bash
  uv run python -m pytest
  uv run python3 -m py_compile run.py tools/*.py
  ```

- Do not commit virtual environments, downloaded wheels, local package caches, or
  generated notebooks.
- Do not introduce a second dependency manager unless the repository is migrated
  deliberately. If a `pyproject.toml` is added later, keep `uv` as the supported
  frontend and document the migration in `README.md`.

## Project Scope

The core research question is:

```text
When does retrieval augmentation help hard samples in time-series forecasting?
```

Every feature, config, script, and report should support one of these steps:

1. Train or load a backbone baseline.
2. Generate baseline-derived difficulty scores.
3. Train/evaluate a retrieval-augmented counterpart.
4. Compare overall metrics and hard-sample buckets.
5. Record stable conclusions in docs or reports.

## Directory Contracts

- `run.py`: YAML-driven experiment entry point only.
- `models/`: forecasting backbones only.
- `retrieval_aug/`: retrieval-augmented forecasting adapters and fusion methods.
- `retrieval/`: retrieval builders, embedding factories, retrieval backends.
- `data_provider/`: dataset and hard/easy subset loading.
- `tools/`: reusable analysis and data-processing CLIs/helpers.
- `scripts/`: small parameterized wrappers around stable tools.
- `configs/`: representative configs only, not large sweep grids.
- `docs/`: workflow and maintenance documentation.
- `reports/`: durable human-written conclusions.
- `outputs/`: local generated predictions, checkpoints, difficulty files, JSON,
  CSV, plots, and runner logs. This directory is ignored and must not be
  committed.

Hard constraints:

- Do not commit `logs/`, `outputs/`, `cache/`, checkpoints, `.npy`, `.npz`,
  `.pth`, `.pt`, `.pyc`, or `__pycache__/`.
- Do not reintroduce large sweep directories such as
  `configs/hard_sample_tuning/` or `configs/etth1_patchtst_tuning/`.
- Do not place retrieval-augmented adapters under `models/`; keep them under
  `retrieval_aug/` and register a single stable entry point in `exp/exp_basic.py`.
- Do not add numbered retrieval builders. `retrieval/causal_retrieval_builder.py`
  is the stable builder; add new vector search implementations as registered
  backends selected by `retrieval_backend`.
- Backend tests must exercise the real backend when feasible. Do not replace
  LanceDB/FAISS behavior with mocks for causal filtering tests.
- Do not add one-off runner scripts like `run_dataset_model_iter17.sh`.
- Do not add project-specific historical names that are unrelated to the current
  research question.
- Keep generated experiment artifacts outside git. Promote only conclusions and
  reusable code into the repository.

## Config Rules

- Configs should default to ignored output locations, normally `./outputs/runs`
  and `./outputs/difficulty/...`.
- Retrieval-augmented training configs should use `retrieval_cache_payload:
  minimal`; use `analysis` only for tools that need
  full split tensors or neighbor inspection.
- Add only representative configs that document a reusable protocol.
- Temporary sweep configs belong outside git, under `outputs/` or a private run
  directory.
- Before comparing two configs, verify dataset, split, horizon, selected
  channels, backbone, difficulty file, retrieval backend, and metric script.

## Testing Rules

- Add tests with every behavior change when practical.
- Prefer fast CPU tests that do not require GPU, FAISS, large datasets, or model
  training.
- Keep unit tests under `tests/`.
- Run at minimum:

  ```bash
  uv run pytest
  git diff --check
  ```

- If dependencies are not installed in the current environment, state that
  clearly and still run syntax checks that are available.

## Git Rules

- Inspect `git status --short` before editing and before finishing.
- Preserve user changes. Do not revert files you did not intentionally modify
  unless explicitly asked.
- Do not use destructive git commands such as `git reset --hard` or
  `git checkout -- <path>` without explicit user approval.
- Keep commits focused. Separate cleanup, feature work, and experiment-result
  updates.
- Do not commit generated outputs or local environment files.

## Commit Message Rules

Use this format:

```text
<type>(<scope>): <imperative summary>
```

Allowed types:

- `feat`: new user-facing or research capability
- `fix`: bug fix
- `refactor`: code restructuring without intended behavior change
- `docs`: documentation only
- `test`: tests only
- `chore`: repository maintenance
- `config`: representative config changes
- `report`: durable research conclusion

Examples:

```text
docs(project): define hard-sample retrieval workflow
test(analysis): cover top-percent hard-sample comparison
refactor(retrieval): isolate vector backend selection
chore(repo): remove generated experiment artifacts
```

## Review Checklist

Before handing off:

- `git status --short` contains only intentional source, config, docs, test, or
  deletion changes.
- No generated artifact files are present in the working tree.
- Tests or available syntax checks have been run.
- Documentation still points to existing files and ignored output directories.
- The research workflow remains understandable from `README.md`.
