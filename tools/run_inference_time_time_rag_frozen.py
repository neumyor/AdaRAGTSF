#!/usr/bin/env python3
"""Frozen confirmation for Time-RAG selected on ETTh1 development."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Mapping

import matplotlib.pyplot as plt
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.run_inference_time_consensus_rag_poc import (
    METHODS,
    _json_ready,
    _project_path,
    blended_prediction,
    prepare_combination,
    relative_improvement,
    segment_metrics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run frozen Time-RAG confirmation")
    parser.add_argument("--config", required=True, type=Path)
    return parser.parse_args()


def load_config(path: Path) -> tuple[Dict[str, Any], str]:
    raw = path.expanduser().resolve().read_bytes()
    config = yaml.safe_load(raw)
    if not isinstance(config, dict):
        raise ValueError("Config must be a mapping")
    return config, hashlib.sha256(raw).hexdigest()[:12]


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_ready(dict(payload)), ensure_ascii=False, indent=2) + "\n")


def validate_source(config: Mapping[str, Any]) -> Dict[str, Any]:
    source_path = _project_path(config["experiment"]["source_development"])
    source = json.loads(source_path.read_text())
    alpha = float(config["experiment"]["fixed_alpha"])
    if float(source["selected_alphas"]["Time-RAG"]) != alpha:
        raise ValueError("Frozen alpha does not match the development selection")
    development = source["development_gate"]["metrics"]
    if development["Time-RAG"]["target_mae"] >= development["Base"]["target_mae"]:
        raise ValueError("Source development did not support Time-RAG")
    if development["Time-RAG"]["target_mae"] >= development["Query-Consensus-RAG"]["target_mae"]:
        raise ValueError("Time-RAG was not the selected simpler development method")
    return {
        "path": str(source_path),
        "selected_alpha": alpha,
        "base_target_mae": development["Base"]["target_mae"],
        "time_target_mae": development["Time-RAG"]["target_mae"],
        "time_improvement_vs_base_pct": relative_improvement(
            development["Base"]["target_mae"], development["Time-RAG"]["target_mae"]
        ),
    }


def evaluate(context: Mapping[str, Any], config: Mapping[str, Any]) -> Dict[str, Any]:
    alpha = float(config["experiment"]["fixed_alpha"])
    methods: Dict[str, Any] = {
        "Base": segment_metrics(
            context["base_prediction"],
            context["validation_y"],
            context["masks"]["confirmation"],
            context["target_masks"]["confirmation"],
        )
    }
    for method in METHODS:
        prediction = blended_prediction(
            context["base_prediction"],
            context["retrieved"][method],
            context["target_masks"]["confirmation"],
            alpha,
        )
        methods[method] = segment_metrics(
            prediction,
            context["validation_y"],
            context["masks"]["confirmation"],
            context["target_masks"]["confirmation"],
        )
    primary = methods["Time-RAG"]
    comparisons = {
        "target_improvement_vs_base_pct": relative_improvement(
            methods["Base"]["target_mae"], primary["target_mae"]
        ),
        "overall_improvement_vs_base_pct": relative_improvement(
            methods["Base"]["overall_mae"], primary["overall_mae"]
        ),
        "target_advantage_vs_latent_pct": relative_improvement(
            methods["Latent-RAG"]["target_mae"], primary["target_mae"]
        ),
        "target_advantage_vs_consensus_pct": relative_improvement(
            methods["Query-Consensus-RAG"]["target_mae"], primary["target_mae"]
        ),
    }
    discovery = context["discovery"]["confirmation"]
    gates = config["gates"]
    checks = {
        "risk_error_lift": discovery["error_lift"] >= float(gates["risk_error_lift_min"]),
        "risk_hard_enrichment": discovery["hard_enrichment"]
        >= float(gates["risk_hard_enrichment_min"]),
        "target_vs_base": comparisons["target_improvement_vs_base_pct"]
        >= float(gates["target_mae_improvement_vs_base_min_pct"]),
        "overall_vs_base": comparisons["overall_improvement_vs_base_pct"]
        >= float(gates["overall_mae_improvement_vs_base_min_pct"]),
        "target_vs_latent": comparisons["target_advantage_vs_latent_pct"]
        > float(gates["target_advantage_vs_latent_min_pct"]),
        "target_vs_consensus": comparisons["target_advantage_vs_consensus_pct"]
        > float(gates["target_advantage_vs_consensus_min_pct"]),
    }
    result = {
        "dataset": context["dataset"],
        "model": context["model"],
        "role": context["role"],
        "alpha": alpha,
        "methods": methods,
        "comparisons": comparisons,
        "discovery": context["discovery"],
        "gate": {
            "checks": checks,
            "passed_checks": int(sum(checks.values())),
            "required_checks": int(len(checks)),
            "passed": bool(all(checks.values())),
        },
        "parameter_updates": 0,
        "validation_labels_used_for_retrieval": False,
        "test_accessed": False,
    }
    write_json(context["combo_dir"] / "time_rag_frozen_results.json", result)
    return result


def plot_results(combinations: Mapping[str, Mapping[str, Any]], output_dir: Path) -> None:
    labels = list(combinations)
    target = [
        combinations[key]["comparisons"]["target_improvement_vs_base_pct"]
        for key in labels
    ]
    overall = [
        combinations[key]["comparisons"]["overall_improvement_vs_base_pct"]
        for key in labels
    ]
    figure, axis = plt.subplots(figsize=(8.8, 4.7), constrained_layout=True)
    positions = list(range(len(labels)))
    width = 0.36
    axis.bar([x - width / 2 for x in positions], target, width, label="risk-target MAE")
    axis.bar([x + width / 2 for x in positions], overall, width, label="overall MAE")
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.axhline(0.2, color="#d55e00", linestyle="--", linewidth=0.8, label="target gate")
    axis.set_xticks(positions, [key.replace("::", "\n") for key in labels])
    axis.set_ylabel("Time-RAG improvement vs Base (%)")
    axis.set_title("Frozen inference-time Time-RAG confirmation")
    axis.legend(fontsize=8)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    figure.savefig(output_dir / "figures" / "time_rag_frozen_summary.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    cli = parse_args()
    config, config_hash = load_config(cli.config)
    torch.set_num_threads(int(config["training"].get("torch_num_threads", 4)))
    output_dir = (
        _project_path(config["output"]["root"])
        / str(config["experiment"]["id"])
        / config_hash
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "resolved_config.json", config)
    source = validate_source(config)
    combinations: Dict[str, Any] = {}
    for item in config["combinations"]:
        print(f"Preparing {item['dataset']}::{item['model']}", flush=True)
        context = prepare_combination(item, config, output_dir)
        key = f"{context['dataset']}::{context['model']}"
        combinations[key] = evaluate(context, config)
    frozen = [
        key for key, result in combinations.items() if str(result["role"]).startswith("frozen_")
    ]
    passed = [key for key in frozen if combinations[key]["gate"]["passed"]]
    project_passed = bool(frozen and len(passed) == len(frozen))
    summary = {
        "experiment_id": config["experiment"]["id"],
        "config_hash": config_hash,
        "source_development": source,
        "protocol": {
            "primary_method": "Time-RAG",
            "fixed_alpha": config["experiment"]["fixed_alpha"],
            "parameter_updates": 0,
            "validation_labels_used_for_retrieval": False,
            "test_accessed": False,
        },
        "combinations": combinations,
        "project_gate": {
            "frozen_combinations": frozen,
            "passed_combinations": passed,
            "required_passes": int(len(frozen)),
            "passed": project_passed,
            "status": "GO" if project_passed else "NO-GO",
        },
    }
    plot_results(combinations, output_dir)
    write_json(output_dir / "summary.json", summary)
    print(f"\nSummary: {output_dir / 'summary.json'}", flush=True)
    print(f"Project gate: {summary['project_gate']['status']}", flush=True)


if __name__ == "__main__":
    main()
