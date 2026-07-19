from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_required_agent_and_workflow_docs_exist() -> None:
    required = [
        "AGENT.md",
        "README.md",
        "docs/RESEARCH_WORKFLOW.md",
        "docs/PROJECT_STRUCTURE.md",
        "configs/README.md",
        "scripts/README.md",
        "retrieval_aug/forecaster.py",
    ]

    for rel_path in required:
        assert (PROJECT_ROOT / rel_path).is_file(), rel_path


def test_ignored_output_directories_are_documented() -> None:
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")

    for pattern in ["outputs/", "logs/", "cache/", "__pycache__/"]:
        assert pattern in gitignore


def test_removed_experiment_sweep_directories_do_not_exist() -> None:
    forbidden_dirs = [
        "configs/hard_sample_tuning",
        "configs/etth1_patchtst_tuning",
        "logs/hard_sample_analysis",
    ]

    for rel_path in forbidden_dirs:
        assert not (PROJECT_ROOT / rel_path).exists(), rel_path


def test_retrieval_augmented_adapters_are_not_backbone_models() -> None:
    forbidden_model_files = [
        "models/ConcatRA.py",
        "models/ConcatGateRA.py",
        "models/ConcatRetrievalRA.py",
    ]

    for rel_path in forbidden_model_files:
        assert not (PROJECT_ROOT / rel_path).exists(), rel_path


def test_legacy_retrieval_builders_are_removed() -> None:
    forbidden_builder_files = [
        "retrieval/retrieval_builder.py",
        "retrieval/retrieval_builder_v2.py",
        "retrieval/retrieval_builder_v3.py",
        "retrieval/process/faiss_retrieval_v2.py",
        "retrieval/process/faiss_retrieval_v3.py",
        "retrieval/process/faiss_retrieval_v4.py",
    ]

    for rel_path in forbidden_builder_files:
        assert not (PROJECT_ROOT / rel_path).exists(), rel_path


def test_removed_selector_policy_tools_do_not_exist() -> None:
    forbidden_selector_tools = [
        "tools/calibrate_feature_group_policy.py",
        "tools/calibrate_selector_policy.py",
        "tools/evaluate_auxiliary_feature_ablation.py",
        "tests/test_calibrate_feature_group_policy.py",
        "tests/test_calibrate_selector_policy.py",
    ]

    for rel_path in forbidden_selector_tools:
        assert not (PROJECT_ROOT / rel_path).exists(), rel_path
