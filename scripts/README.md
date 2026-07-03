# Script Guide

Scripts are thin, parameterized wrappers around stable Python tools. They should
not encode one-off sweep histories or local result directories.

## Available Scripts

- `run_hard_sample_report.sh`
  - Compares a backbone result directory against a retrieval result directory on
    top-percent hard-sample buckets.

## Policy

- Put reusable analysis logic in `tools/`.
- Keep scripts small enough to audit in one screen.
- Do not commit runner logs or generated reports.
- Do not add iteration scripts such as `run_dataset_model_iter17.sh`; put those
  commands in an external experiment notebook or a private run log.
- Prefer `python3` and set `PYTHONPATH` to the repository root when importing
  project modules.

## Example

```bash
scripts/run_hard_sample_report.sh \
  weather \
  outputs/baseline_weather/results \
  outputs/retrieval_weather/results \
  outputs/difficulty/weather_test_error_difficulty.npy \
  outputs/reports/weather_hard_samples.json \
  10 20 30 40 50
```
