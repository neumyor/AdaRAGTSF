#!/usr/bin/env python3
"""Extract deterministic sample-level evidence from the frozen RAG artifacts.

This script is repository-aware: it reads the original frozen NPZ predictions
and ETT validation histories, then writes a compact self-contained bundle that
the report plotting script can use without the rest of the repository.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


REPORT_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = REPORT_ROOT.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_provider.data_factory import data_provider
from tools.run_hard_sample_geometry_study import _data_args
from tools.run_time_aware_transition_backtest import window_forecast_timestamps
from tools.tail_synthesis_utils import collect_windows


CONFIG_PATH = PROJECT_ROOT / "configs" / "analysis" / "inference_time_time_rag_frozen.yaml"
OUTPUT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "inference_time_consensus_rag"
    / "ITRAG-TIME-FROZEN-V1"
    / "66113564ae49"
    / "combinations"
)
DATA_DIR = REPORT_ROOT / "data"
ALPHA = 0.1
METHOD_KEYS = ("latent", "time", "consensus")
METHOD_NAMES = ("Latent-RAG", "Time-RAG", "Consensus-RAG")
COMBINATIONS = (
    ("ETTh1", "TSMixer"),
    ("ETTm2", "TSMixer"),
    ("ETTm2", "SegRNN"),
)


def sample_mae(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.mean(np.abs(prediction - target), axis=(1, 2))


def select_nearest_median(indices: np.ndarray, values: np.ndarray) -> int:
    if indices.size == 0:
        raise RuntimeError("Sample selection candidate set is empty")
    median = float(np.median(values[indices]))
    return int(indices[np.argmin(np.abs(values[indices] - median))])


def load_combination(dataset: str, model: str) -> dict[str, np.ndarray]:
    path = OUTPUT_ROOT / dataset / model / "retrieval_predictions.npz"
    with np.load(path, allow_pickle=False) as bundle:
        data = {key: np.asarray(bundle[key]) for key in bundle.files}

    base_error = sample_mae(data["base"], data["target"])
    gains = []
    finals = {}
    for key in METHOD_KEYS:
        final = data["base"] + ALPHA * (data[key] - data["base"])
        finals[key] = final.astype(np.float32)
        method_error = sample_mae(final, data["target"])
        gains.append(100.0 * (base_error - method_error) / np.maximum(base_error, 1e-8))
    data["base_error"] = base_error.astype(np.float32)
    data["gains"] = np.column_stack(gains).astype(np.float32)
    data["winner"] = np.argmax(data["gains"], axis=1).astype(np.int64)
    for key, final in finals.items():
        data[f"{key}_final"] = final
    return data


def choose_cases(bundles: dict[tuple[str, str], dict[str, np.ndarray]]) -> list[dict[str, object]]:
    tsm = bundles[("ETTm2", "TSMixer")]
    seg = bundles[("ETTm2", "SegRNN")]
    etth1 = bundles[("ETTh1", "TSMixer")]

    mask = tsm["confirmation_target"].astype(bool)
    candidates = np.flatnonzero(mask & (tsm["winner"] == 1))
    case_a = select_nearest_median(candidates, tsm["gains"][:, 1])

    mask = seg["confirmation_target"].astype(bool)
    candidates = np.flatnonzero(mask & (seg["winner"] == 1))
    case_b = select_nearest_median(candidates, seg["gains"][:, 1])

    mask = etth1["confirmation_target"].astype(bool)
    candidates = np.flatnonzero(mask & (etth1["winner"] == 0))
    case_c = select_nearest_median(candidates, etth1["gains"][:, 0])

    mask = tsm["confirmation_target"].astype(bool)
    candidates = np.flatnonzero(mask & (tsm["gains"][:, 1] < 0.0))
    case_d = select_nearest_median(candidates, tsm["gains"][:, 1])

    return [
        {
            "code": "A",
            "dataset": "ETTm2",
            "model": "TSMixer",
            "index": case_a,
            "rule": "Time-RAG 为三种检索中最好；在该子集内取 Time 改善中位样本",
        },
        {
            "code": "B",
            "dataset": "ETTm2",
            "model": "SegRNN",
            "index": case_b,
            "rule": "Time-RAG 为三种检索中最好；在该子集内取 Time 改善中位样本",
        },
        {
            "code": "C",
            "dataset": "ETTh1",
            "model": "TSMixer",
            "index": case_c,
            "rule": "Latent-RAG 为三种检索中最好；在该子集内取 Latent 改善中位样本",
        },
        {
            "code": "D",
            "dataset": "ETTm2",
            "model": "TSMixer",
            "index": case_d,
            "rule": "Time-RAG 使 MAE 退化；在全部 Time 退化样本中取中位样本",
        },
    ]


def inverse(dataset, values: np.ndarray) -> np.ndarray:
    shape = values.shape
    restored = dataset.inverse_transform(values.reshape(-1, shape[-1])).reshape(shape)
    return np.asarray(restored, dtype=np.float32)


def main() -> None:
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    bundles = {combo: load_combination(*combo) for combo in COMBINATIONS}
    cases = choose_cases(bundles)

    datasets = {}
    timestamps = {}
    channels = {}
    for dataset_name in sorted({str(case["dataset"]) for case in cases}):
        args = _data_args(config["datasets"][dataset_name], config)
        validation_data, _ = data_provider(args, flag="val")
        x, y, starts = collect_windows(validation_data)
        datasets[dataset_name] = (validation_data, x, y)
        timestamps[dataset_name] = window_forecast_timestamps(
            config["datasets"][dataset_name], starts, int(config["window"]["seq_len"])
        )
        source = PROJECT_ROOT / config["datasets"][dataset_name]["root_path"] / config["datasets"][dataset_name]["data_path"]
        channels[dataset_name] = tuple(pd.read_csv(source, nrows=0).columns[1:])

    histories_raw = []
    targets_raw = []
    bases_raw = []
    latent_raw = []
    time_raw = []
    consensus_raw = []
    targets_standardized = []
    bases_standardized = []
    latent_standardized = []
    time_standardized = []
    consensus_standardized = []
    risks = []
    base_maes = []
    method_maes = []
    method_gains = []
    forecast_starts = []
    step_hours = []

    for case in cases:
        dataset_name = str(case["dataset"])
        model_name = str(case["model"])
        index = int(case["index"])
        dataset, x, y = datasets[dataset_name]
        bundle = bundles[(dataset_name, model_name)]
        if not bundle["confirmation_target"][index]:
            raise AssertionError(f"Selected case {case['code']} is not a confirmation target")
        if not np.allclose(y[index], bundle["target"][index], atol=1e-6):
            raise AssertionError(f"Target mismatch for case {case['code']}")

        predictions = [
            bundle["base"][index],
            bundle["latent_final"][index],
            bundle["time_final"][index],
            bundle["consensus_final"][index],
        ]
        target = bundle["target"][index]
        maes = [float(np.mean(np.abs(prediction - target))) for prediction in predictions]

        histories_raw.append(inverse(dataset, x[index]))
        targets_raw.append(inverse(dataset, target))
        bases_raw.append(inverse(dataset, predictions[0]))
        latent_raw.append(inverse(dataset, predictions[1]))
        time_raw.append(inverse(dataset, predictions[2]))
        consensus_raw.append(inverse(dataset, predictions[3]))
        targets_standardized.append(target.astype(np.float32))
        bases_standardized.append(predictions[0].astype(np.float32))
        latent_standardized.append(predictions[1].astype(np.float32))
        time_standardized.append(predictions[2].astype(np.float32))
        consensus_standardized.append(predictions[3].astype(np.float32))
        risks.append(float(bundle["risk"][index]))
        base_maes.append(maes[0])
        method_maes.append(maes[1:])
        method_gains.append(bundle["gains"][index])
        forecast_starts.append(timestamps[dataset_name][index].isoformat())
        step_hours.append(1.0 if dataset_name == "ETTh1" else 0.25)

    combination_labels = np.asarray(
        ["ETTh1 × TSMixer", "ETTm2 × TSMixer", "ETTm2 × SegRNN"], dtype="U32"
    )
    distribution_keys = [
        ("ETTh1", "TSMixer"),
        ("ETTm2", "TSMixer"),
        ("ETTm2", "SegRNN"),
    ]
    winner_fraction = []
    positive_fraction = []
    distribution_payload = {}
    for position, combo in enumerate(distribution_keys):
        bundle = bundles[combo]
        mask = bundle["confirmation_target"].astype(bool)
        winners = bundle["winner"][mask]
        winner_fraction.append([(winners == method).mean() for method in range(3)])
        time_gain = bundle["gains"][mask, 1].astype(np.float32)
        positive_fraction.append(float(np.mean(time_gain > 0)))
        distribution_payload[f"time_gain_{position}"] = time_gain

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        DATA_DIR / "selected_sample_evidence.npz",
        case_codes=np.asarray([case["code"] for case in cases], dtype="U2"),
        datasets=np.asarray([case["dataset"] for case in cases], dtype="U16"),
        models=np.asarray([case["model"] for case in cases], dtype="U16"),
        query_indices=np.asarray([case["index"] for case in cases], dtype=np.int64),
        selection_rules=np.asarray([case["rule"] for case in cases], dtype="U96"),
        forecast_starts=np.asarray(forecast_starts, dtype="U32"),
        channel_names=np.asarray(channels["ETTm2"], dtype="U16"),
        step_hours=np.asarray(step_hours, dtype=np.float32),
        risk=np.asarray(risks, dtype=np.float32),
        base_mae=np.asarray(base_maes, dtype=np.float32),
        method_mae=np.asarray(method_maes, dtype=np.float32),
        method_gain_pct=np.asarray(method_gains, dtype=np.float32),
        histories_raw=np.stack(histories_raw),
        targets_raw=np.stack(targets_raw),
        bases_raw=np.stack(bases_raw),
        latent_raw=np.stack(latent_raw),
        time_raw=np.stack(time_raw),
        consensus_raw=np.stack(consensus_raw),
        targets_standardized=np.stack(targets_standardized),
        bases_standardized=np.stack(bases_standardized),
        latent_standardized=np.stack(latent_standardized),
        time_standardized=np.stack(time_standardized),
        consensus_standardized=np.stack(consensus_standardized),
        combination_labels=combination_labels,
        winner_fraction=np.asarray(winner_fraction, dtype=np.float32),
        time_positive_fraction=np.asarray(positive_fraction, dtype=np.float32),
        **distribution_payload,
    )

    csv_path = DATA_DIR / "selected_samples.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "案例",
                "数据集",
                "模型",
                "validation局部索引",
                "预测起点",
                "风险分数",
                "Base MAE",
                "Latent-RAG改善(%)",
                "Time-RAG改善(%)",
                "Consensus-RAG改善(%)",
                "选择规则",
            ]
        )
        for position, case in enumerate(cases):
            writer.writerow(
                [
                    case["code"],
                    case["dataset"],
                    case["model"],
                    case["index"],
                    forecast_starts[position],
                    f"{risks[position]:.6f}",
                    f"{base_maes[position]:.6f}",
                    *(f"{value:.6f}" for value in method_gains[position]),
                    case["rule"],
                ]
            )
    print(f"样本证据: {DATA_DIR / 'selected_sample_evidence.npz'}")
    print(f"样本清单: {csv_path}")


if __name__ == "__main__":
    main()
