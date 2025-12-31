"""Demo script: RetrievalBuilder v2 over weather data with configurable embeddings."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = os.getcwd()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
print(PROJECT_ROOT)

import matplotlib.pyplot as plt
from easydict import EasyDict as edict

from data_provider.data_factory import data_provider
from retrieval.retrieval_builder_v2 import RetrievalBuilder

# Output directory for plots
output_dir = os.path.join(PROJECT_ROOT, "logs", "retrieval_analysis")
os.makedirs(output_dir, exist_ok=True)


DEFAULT_NOTEBOOK_ARGS: Dict[str, Any] = {
    "signature": "weather_identity_demo",
    "cache_dir": os.path.join(PROJECT_ROOT, "cache", "retrieval"),
    "topk": 5,
    "kb_stride": 4,
    "batch_size": 16,
    "num_workers": 4,
    "sample_idx": 0,
    "channel_idx": 0,
    "inspect_topk": 3,
    "model_type": "full_sequence",
    "tail_steps": 32,
    "subset_steps": "",
    "plot_dir": os.path.join(PROJECT_ROOT, "analysis_plots_weather", "retrieval_demo"),
}


def build_weather_args(batch_size: int, num_workers: int) -> edict:
    """Construct the EasyDict config consumed by data_provider for weather data."""

    return edict(
        {
            "data": "custom",
            "root_path": os.path.join(PROJECT_ROOT, "data", "weather"),
            "data_path": "weather.csv",
            "features": "M",
            "target": "OT",
            "freq": "h",
            "batch_size": batch_size,
            "augmentation_ratio": 0.0,
            "num_workers": num_workers,
            "log_root": os.path.join(PROJECT_ROOT, "logs", "PhaseFormerRun"),
            "inverse": False,
            "enc_in": 21,
            "dec_in": 21,
            "c_out": 21,
            "seq_len": 192,
            "label_len": 48,
            "pred_len": 96,
        }
    )


def build_builder_config(signature: str,
                         cache_dir: str,
                         topk: int,
                         kb_stride: int,
                         data_args: edict,
                         embedding_model_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Translate CLI flags + dataset metadata into RetrievalBuilder kwargs."""

    return {
        "seq_len": int(data_args.seq_len),
        "pred_len": int(data_args.pred_len),
        "channels": int(data_args.enc_in),
        "signature": signature,
        "cache_dir": cache_dir,
        "topk": int(topk),
        "kb_stride": int(kb_stride),
        "retrieval_target": "values",
        "normalize_embeddings": False,
        "embedding_model": embedding_model_cfg,
    }


def load_datasets(data_args: edict):
    """Instantiate train/val/test datasets using the shared data provider."""

    train_set, _ = data_provider(data_args, "train")
    val_set, _ = data_provider(data_args, "val")
    test_set, _ = data_provider(data_args, "test")
    return train_set, val_set, test_set


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RetrievalBuilder v2 weather demo")
    parser.add_argument("--signature", default="weather_identity_demo", help="Cache signature identifier")
    parser.add_argument("--cache-dir", default="./cache/retrieval", help="Directory to persist retrieval caches")
    parser.add_argument("--topk", type=int, default=5, help="Number of neighbors to retrieve")
    parser.add_argument("--kb-stride", type=int, default=4, help="Stride used to subsample the train corpus")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for loading weather data")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader worker count")
    parser.add_argument("--sample-idx", type=int, default=0, help="Test sample index to inspect after building")
    parser.add_argument("--channel-idx", type=int, default=0, help="Channel index to inspect after building")
    parser.add_argument("--inspect-topk", type=int, default=3, help="Neighbor count for inspection output")
    parser.add_argument(
        "--model-type",
        choices=["full_sequence", "tail_focus", "step_subset"],
        default="full_sequence",
        help="Embedding strategy to use for retrieval",
    )
    parser.add_argument(
        "--tail-steps",
        type=int,
        default=32,
        help="Number of trailing steps to keep when model-type=tail_focus",
    )
    parser.add_argument(
        "--subset-steps",
        default="",
        help="Comma-separated timestep indices for model-type=step_subset",
    )
    parser.add_argument(
        "--plot-dir",
        default=os.path.join(PROJECT_ROOT, "analysis_plots_weather", "retrieval_demo"),
        help="Directory to store visualization outputs",
    )
    return parser.parse_args()


def parse_subset_steps(raw: str) -> List[int]:
    if not raw:
        return []
    tokens = [tok.strip() for tok in raw.split(',') if tok.strip()]
    return [int(tok) for tok in tokens]


def load_args_from_edict(config: Optional[Dict[str, Any]]) -> edict:
    """Load run parameters from an EasyDict (or plain dict) for notebook usage."""

    args_dict = dict(DEFAULT_NOTEBOOK_ARGS)
    if config is not None:
        for key, value in config.items():
            args_dict[key] = value

    args = edict(args_dict)

    int_fields = [
        "topk",
        "kb_stride",
        "batch_size",
        "num_workers",
        "sample_idx",
        "channel_idx",
        "inspect_topk",
        "tail_steps",
    ]
    for field in int_fields:
        args[field] = int(args[field])

    subset_field = args.subset_steps
    if isinstance(subset_field, str):
        args.subset_steps = parse_subset_steps(subset_field)
    elif isinstance(subset_field, (list, tuple)):
        args.subset_steps = [int(idx) for idx in subset_field]
    else:
        args.subset_steps = []

    return args


def visualize_sample(bundle: Dict[str, Any], output_dir: str) -> Path:
    """Plot history/future for the inspected sample plus its neighbors."""

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sample = bundle['sample']
    history = sample['history_channel'].numpy()
    future = sample['future_channel'].numpy()
    seq_len = history.shape[0]
    pred_len = future.shape[0]
    neighbors = bundle['neighbors']

    fig, ax = plt.subplots(figsize=(10, 4))
    x_hist = list(range(seq_len))
    x_fut = list(range(seq_len, seq_len + pred_len))
    ax.plot(x_hist, history, label='Sample history', color='#4C72B0', linewidth=2)
    ax.plot(x_fut, future, label='Sample future', color='#DD8452', linewidth=2)
    for neighbor in neighbors:
        n_hist = neighbor['history_channel'].numpy()
        n_fut = neighbor['future_channel'].numpy()
        ax.plot(x_hist, n_hist, color='#B0B0B0', linewidth=1, alpha=0.4)
        ax.plot(x_fut, n_fut, color='#B0B0B0', linewidth=1, alpha=0.4)
    ax.axvline(seq_len - 0.5, color='black', linestyle='--', linewidth=1, alpha=0.6)
    ax.set_title(
        f"Sample {bundle['sample_idx']} ch {bundle['channel_idx']} | neighbors={len(neighbors)} | sig={bundle['signature']}"
    )
    ax.set_xlabel('Time step')
    ax.set_ylabel('Value')
    ax.legend(loc='upper left')
    fig.tight_layout()

    out_path = out_dir / f"sample_{bundle['sample_idx']}_ch{bundle['channel_idx']}.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def get_retrieval_builder(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Run the retrieval demo either from CLI defaults or a notebook-supplied config."""

    if config is None:
        parsed_cli = parse_args()
        args = load_args_from_edict(edict(vars(parsed_cli)))
    else:
        args = load_args_from_edict(config)

    data_args = build_weather_args(batch_size=args.batch_size, num_workers=args.num_workers)

    print("Loading weather datasets...")
    train_set, val_set, test_set = load_datasets(data_args)

    model_config: Dict[str, Any] = {"type": args.model_type}
    if args.model_type == 'tail_focus':
        model_config['keep_steps'] = args.tail_steps
    if args.model_type == 'step_subset':
        if not args.subset_steps:
            raise ValueError("step_subset model_type requires subset_steps input")
        model_config['indices'] = args.subset_steps

    builder_config = build_builder_config(
        signature=args.signature,
        cache_dir=args.cache_dir,
        topk=args.topk,
        kb_stride=args.kb_stride,
        data_args=data_args,
        embedding_model_cfg=model_config,
    )

    print("Building retrieval caches (this may reuse existing artifacts)...")
    builder = RetrievalBuilder(builder_config, model=None)
    builder.build_if_needed(train_set, val_set, test_set)

    return builder, train_set, val_set, test_set

nb_args = edict({
    "signature": "weather_nb_demo",
    "model_type": "tail_focus",
    "tail_steps": 32,
})
builder, train_set, val_set, test_set = get_retrieval_builder(nb_args)

import numpy as np
import torch

def compute_neighbor_variances(builder: RetrievalBuilder,
                               test_dataset: Any,
                               channel_idx: int = 0,
                               topk: Optional[int] = None) -> Dict[int, float]:
    """Map each test sample to the variance of its top-k neighbor histories."""

    if not getattr(builder, '_prepared', False):  # pylint: disable=protected-access
        raise RuntimeError('Builder must be built before computing neighbor variances.')

    dataset_len = len(test_dataset)
    k = builder.topk if topk is None else int(topk)
    variances: Dict[int, float] = {}

    for sample_idx in range(dataset_len):
        bundle = builder.get_sample_with_neighbors(
            split='test',
            sample_idx=sample_idx,
            channel_idx=channel_idx,
            topk=k,
        )
        neighbor_histories: List[np.ndarray] = []
        for neighbor in bundle['neighbors']:
            hist_tensor = neighbor['history']
            if isinstance(hist_tensor, torch.Tensor):
                hist_np = hist_tensor.flatten().detach().cpu().numpy()
            else:
                hist_np = np.asarray(hist_tensor, dtype=np.float32).reshape(-1)
            neighbor_histories.append(hist_np)

        if neighbor_histories:
            stacked = np.stack(neighbor_histories, axis=0)
            variances[sample_idx] = float(np.var(stacked, axis=0).mean())
        else:
            variances[sample_idx] = float('nan')

    return variances

variance = compute_neighbor_variances(builder, test_set, channel_idx=0, topk=5)

# python tools/generate_difficulty.py   --results-dir logs/PhaseFormer/long_term_forecast_20-02-46_PhaseFormer_custom_NewPhaseFormer_Weather_192-96_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_0/results   --dataset Weather   --output-dir logs/difficulty   --metric mse
# python tools/generate_difficulty.py   --results-dir logs/PhaseFormer/long_term_forecast_09-28-20_PhaseFormer_custom_NewPhaseFormerRevIN_Weather_192-96_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_0/results   --dataset Weather   --output-dir logs/difficulty   --metric mse

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

difficulty_path = Path("/home/wangjing/RAFLib/logs/difficulty/Weather_test_phaseformer_difficulty.npy")
if not difficulty_path.exists():
    raise FileNotFoundError(f"Missing difficulty file: {difficulty_path}")

difficulty_pairs = np.load(difficulty_path)
difficulty_lookup = {int(idx): float(score) for idx, score in difficulty_pairs}

common_indices = sorted(set(variance.keys()) & set(difficulty_lookup.keys()))
if not common_indices:
    raise RuntimeError("No overlapping samples between variance and difficulty data.")

aligned_variance = np.array([variance[idx] for idx in common_indices], dtype=np.float32)
aligned_difficulty = np.array([difficulty_lookup[idx] for idx in common_indices], dtype=np.float32)

valid_mask = np.isfinite(aligned_variance) & np.isfinite(aligned_difficulty)
aligned_variance = aligned_variance[valid_mask]
aligned_difficulty = aligned_difficulty[valid_mask]
if aligned_variance.size == 0:
    raise RuntimeError("Variance/difficulty arrays only contain NaNs after filtering.")

corr = float(np.corrcoef(aligned_difficulty, aligned_variance)[0, 1]) if aligned_variance.size > 1 else float("nan")
print(f"Aligned samples: {aligned_variance.size} | Pearson r = {corr:.4f}")

fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(aligned_difficulty, aligned_variance, s=12, color="#4C72B0", alpha=0.7)
ax.set_xlabel("Normalized difficulty (test)")
ax.set_ylabel("Neighbor variance")
ax.set_title("Neighbor variance vs. difficulty")
ax.grid(True, linestyle="--", alpha=0.3)
plt.savefig(os.path.join(output_dir, "neighbor_variance_vs_difficulty.png"))
plt.close(fig)

import numpy as np

if 'aligned_variance' not in globals() or 'aligned_difficulty' not in globals():
    raise RuntimeError("Run the previous cell to populate aligned variance/difficulty arrays.")

low_variance_threshold = float(np.percentile(aligned_variance, 25))
high_difficulty_threshold = float(np.percentile(aligned_difficulty, 75))

mask = (aligned_variance <= low_variance_threshold) & (aligned_difficulty >= high_difficulty_threshold)
count = int(mask.sum())
ratio = float(count) / float(aligned_variance.size)

print(f"Low-variance threshold: {low_variance_threshold:.6f}")
print(f"High-difficulty threshold: {high_difficulty_threshold:.3f}")
print(f"Samples with low variance & high difficulty: {count} / {aligned_variance.size} ({ratio:.2%})")

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Iterable, Tuple

if 'mask' not in globals() or 'valid_mask' not in globals() or 'common_indices' not in globals():
    raise RuntimeError("Please run the alignment and quadrant selection cells first.")

aligned_indices = np.array(common_indices, dtype=int)[valid_mask]
selected_indices = aligned_indices[mask]
if selected_indices.size == 0:
    raise RuntimeError("No samples satisfy the low-variance/high-difficulty criteria.")

channel_src = globals().get('nb_args', edict({}))
channel_idx = int(getattr(channel_src, 'channel_idx', 0))
max_lag = 40
sample_cache: Dict[int, Dict[str, np.ndarray]] = {}

def fetch_history_future(sample_idx: int, channel: int) -> Tuple[np.ndarray, np.ndarray]:
    bundle = builder.get_sample_with_neighbors(
        split='test', sample_idx=int(sample_idx), channel_idx=channel, topk=1)
    sample = bundle['sample']
    history = sample['history_channel'].numpy().astype(np.float32)
    future = sample['future_channel'].numpy().astype(np.float32)
    return history, future

def autocorr(series: np.ndarray, limit: int) -> np.ndarray:
    centered = series - series.mean()
    denom = np.dot(centered, centered) + 1e-8
    ac_vals = [1.0]
    for lag in range(1, limit + 1):
        if lag >= centered.size:
            ac_vals.append(0.0)
        else:
            ac_vals.append(float(np.dot(centered[:-lag], centered[lag:]) / denom))
    return np.array(ac_vals, dtype=np.float32)

def freq_spectrum(series: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    centered = series - series.mean()
    spectrum = np.abs(np.fft.rfft(centered))
    freqs = np.fft.rfftfreq(series.shape[0], d=1.0)
    return freqs.astype(np.float32), spectrum.astype(np.float32)

def ks_statistic(history: np.ndarray, future: np.ndarray) -> float:
    concat = np.concatenate([history, future])
    order = np.argsort(concat)
    labels = np.concatenate([np.zeros(history.size, dtype=int), np.ones(future.size, dtype=int)])[order]
    cdf_hist = np.cumsum(labels == 0) / history.size
    cdf_future = np.cumsum(labels == 1) / future.size
    ks_vals = np.abs(cdf_hist - cdf_future)
    return float(np.max(ks_vals))

def symmetric_gaussian_kl(history: np.ndarray, future: np.ndarray) -> Tuple[float, float, float, float, float]:
    mu_h = float(np.mean(history))
    sigma_h = float(np.std(history) + 1e-6)
    mu_f = float(np.mean(future))
    sigma_f = float(np.std(future) + 1e-6)

    def kl(m1: float, s1: float, m2: float, s2: float) -> float:
        return np.log(s2 / s1) + (s1 ** 2 + (m1 - m2) ** 2) / (2 * s2 ** 2) - 0.5

    kl_value = 0.5 * (kl(mu_h, sigma_h, mu_f, sigma_f) + kl(mu_f, sigma_f, mu_h, sigma_h))
    return kl_value, mu_h, mu_f, sigma_h, sigma_f

def ensure_sample_entry(sample_idx: int) -> Dict[str, np.ndarray]:
    entry = sample_cache.get(sample_idx)
    if entry is not None:
        return entry
    history, future = fetch_history_future(sample_idx, channel_idx)
    freqs, spec = freq_spectrum(history)
    ks_gap = np.array([ks_statistic(history, future)], dtype=np.float32)
    kl_gap, mu_h, mu_f, sigma_h, sigma_f = symmetric_gaussian_kl(history, future)
    entry = {
        'acf': autocorr(history, max_lag),
        'spectrum': spec,
        'freqs': freqs,
        'ks_gap': ks_gap,
        'kl_gap': np.array([kl_gap], dtype=np.float32),
        'mu_h': mu_h,
        'mu_f': mu_f,
        'sigma_h': sigma_h,
        'sigma_f': sigma_f,
    }
    sample_cache[sample_idx] = entry
    return entry

def aggregate_stats(indices: Iterable[int]) -> Dict[str, np.ndarray]:
    acfs, specs, ks_scores, kl_scores = [], [], [], []
    freqs_ref = None
    for idx in indices:
        entry = ensure_sample_entry(int(idx))
        acfs.append(entry['acf'])
        specs.append(entry['spectrum'])
        ks_scores.append(entry['ks_gap'])
        kl_scores.append(entry['kl_gap'])
        if freqs_ref is None:
            freqs_ref = entry['freqs']
    return {
        'acf': np.mean(np.stack(acfs), axis=0),
        'spectrum': np.mean(np.stack(specs), axis=0),
        'freqs': freqs_ref,
        'ks_gap': float(np.mean(np.concatenate(ks_scores))),
        'kl_gap': float(np.mean(np.concatenate(kl_scores))),
    }

all_indices = np.arange(len(test_set))
subset_stats = aggregate_stats(selected_indices)
global_stats = aggregate_stats(all_indices)

lags = np.arange(max_lag + 1)
freqs = global_stats['freqs']
cutoff = min(60, freqs.size)

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].plot(lags, global_stats['acf'], label='All samples', color='#9ecae1')
axes[0].plot(lags, subset_stats['acf'], label='Low-var / High-diff', color='#de2d26')
axes[0].set_title('Average ACF (history)')
axes[0].set_xlabel('Lag')
axes[0].set_ylabel('Correlation')
axes[0].grid(True, linestyle='--', alpha=0.3)
axes[0].legend()

axes[1].plot(freqs[:cutoff], global_stats['spectrum'][:cutoff], label='All samples', color='#9ecae1')
axes[1].plot(freqs[:cutoff], subset_stats['spectrum'][:cutoff], label='Low-var / High-diff', color='#de2d26')
axes[1].set_title('Mean frequency spectrum (history)')
axes[1].set_xlabel('Frequency (a.u.)')
axes[1].set_ylabel('|FFT|')
axes[1].grid(True, linestyle='--', alpha=0.3)
axes[1].legend()

fig.suptitle('Shared properties of low-variance / high-difficulty samples')
fig.tight_layout(rect=(0, 0, 1, 0.95))
plt.savefig(os.path.join(output_dir, "shared_properties_acf_spectrum.png"))
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].bar(['All', 'Low-var / High-diff'],
             [global_stats['ks_gap'], subset_stats['ks_gap']],
             color=['#9ecae1', '#de2d26'])
axes[0].set_title('History vs. future gap (KS)')
axes[0].set_ylabel('KS distance')
axes[0].grid(True, axis='y', linestyle='--', alpha=0.3)

axes[1].bar(['All', 'Low-var / High-diff'],
             [global_stats['kl_gap'], subset_stats['kl_gap']],
             color=['#9ecae1', '#de2d26'])
axes[1].set_title('History vs. future gap (Sym KL)')
axes[1].set_ylabel('KL divergence')
axes[1].grid(True, axis='y', linestyle='--', alpha=0.3)

fig.tight_layout()
plt.savefig(os.path.join(output_dir, "history_future_gaps_ks_kl.png"))
plt.close(fig)

import numpy as np
import matplotlib.pyplot as plt

required_symbols = ['selected_indices', 'all_indices', 'ensure_sample_entry']
missing = [sym for sym in required_symbols if sym not in globals()]
if missing:
    raise RuntimeError(f"Missing prerequisites for Gaussian term analysis: {missing}")

def collect_gaussian_terms(indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean_terms, var_terms = [], []
    for idx in indices:
        entry = ensure_sample_entry(int(idx))
        mean_terms.append((entry['mu_h'] - entry['mu_f']) ** 2)
        var_terms.append(entry['sigma_h'] / (entry['sigma_f'] + 1e-6))
    return np.array(mean_terms, dtype=np.float32), np.array(var_terms, dtype=np.float32)

subset_mean_shift, subset_var_ratio = collect_gaussian_terms(selected_indices)
global_mean_shift, global_var_ratio = collect_gaussian_terms(all_indices)

def summarize(name: str, mean_data: np.ndarray, var_data: np.ndarray) -> None:
    print(
        f"{name} mean-shift avg={mean_data.mean():.4f} ± {mean_data.std():.4f} | "
        f"variance-ratio avg={var_data.mean():.3f} ± {var_data.std():.3f}",
    )

summarize('All samples   ', global_mean_shift, global_var_ratio)
summarize('Low-var/High-d', subset_mean_shift, subset_var_ratio)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].bar(['All', 'Low-var / High-diff'],
             [global_mean_shift.mean(), subset_mean_shift.mean()],
             color=['#9ecae1', '#de2d26'])
axes[0].set_title('Mean offset term $(\\mu_h - \\mu_f)^2$')
axes[0].set_ylabel('Average squared offset')
axes[0].grid(True, axis='y', linestyle='--', alpha=0.3)

axes[1].bar(['All', 'Low-var / High-diff'],
             [global_var_ratio.mean(), subset_var_ratio.mean()],
             color=['#9ecae1', '#de2d26'])
axes[1].axhline(1.0, color='#525252', linestyle='--', linewidth=1, alpha=0.6)
axes[1].set_title('Variance ratio term $\\sigma_h / \\sigma_f$')
axes[1].set_ylabel('Average ratio')
axes[1].grid(True, axis='y', linestyle='--', alpha=0.3)

fig.suptitle('Symmetric Gaussian KL decomposition by cohort')
fig.tight_layout(rect=(0, 0, 1, 0.94))
plt.savefig(os.path.join(output_dir, "gaussian_kl_decomposition.png"))
plt.close(fig)

import numpy as np
import matplotlib.pyplot as plt

required_symbols = ['aligned_indices', 'difficulty_lookup', 'ensure_sample_entry']
missing = [sym for sym in required_symbols if sym not in globals()]
if missing:
    raise RuntimeError(f"Missing prerequisites for loss-vs-KL scatter: {missing}")

loss_vals, kl_vals = [], []
for idx in aligned_indices:
    entry = ensure_sample_entry(int(idx))
    kl_val = float(entry['kl_gap'][0])
    loss_val = float(difficulty_lookup[int(idx)])
    if np.isfinite(kl_val) and np.isfinite(loss_val):
        kl_vals.append(kl_val)
        loss_vals.append(loss_val)

if not loss_vals:
    raise RuntimeError("No valid loss/KL pairs were collected.")

loss_arr = np.array(loss_vals, dtype=np.float32)
kl_arr = np.array(kl_vals, dtype=np.float32)
corr = float(np.corrcoef(loss_arr, kl_arr)[0, 1]) if loss_arr.size > 1 else float('nan')
fit = np.polyfit(loss_arr, kl_arr, deg=1) if loss_arr.size > 1 else None

plt.figure(figsize=(6, 4))
plt.scatter(loss_arr, kl_arr, s=12, alpha=0.6, color='#de2d26', label='Samples')
if fit is not None:
    x_span = np.linspace(loss_arr.min(), loss_arr.max(), 200)
    plt.plot(x_span, fit[0] * x_span + fit[1], color='#525252', linestyle='--', label='Linear fit')
plt.xlabel('Loss (difficulty score)')
plt.ylabel('Symmetric KL divergence')
plt.title(f'Loss vs. KL divergence | Pearson r = {corr:.3f}')
plt.grid(True, linestyle='--', alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "loss_vs_kl_divergence.png"))
plt.close()

print(f"Collected {loss_arr.size} samples | Pearson r = {corr:.3f}")
if fit is not None:
    print(f"Linear fit: KL ≈ {fit[0]:.4f} * Loss + {fit[1]:.4f}")

# 可视化KL divergence和方差的关系
import numpy as np
import matplotlib.pyplot as plt

required_symbols = ['aligned_indices', 'ensure_sample_entry', 'variance']
missing = [sym for sym in required_symbols if sym not in globals()]
if missing:
    raise RuntimeError(f"缺少变量: {missing}，请先运行前置单元格。")

kl_vals, var_vals = [], []
for idx in aligned_indices:
    entry = ensure_sample_entry(int(idx))
    kl_val = float(entry['kl_gap'][0])
    var_val = float(variance[int(idx)])
    if np.isfinite(kl_val) and np.isfinite(var_val):
        kl_vals.append(kl_val)
        var_vals.append(var_val)

if not kl_vals:
    raise RuntimeError("No valid KL/variance pairs were collected.")

kl_arr = np.array(kl_vals, dtype=np.float32)
var_arr = np.array(var_vals, dtype=np.float32)
corr = float(np.corrcoef(kl_arr, var_arr)[0, 1]) if kl_arr.size > 1 else float('nan')
fit = np.polyfit(kl_arr, var_arr, deg=1) if kl_arr.size > 1 else None

plt.figure(figsize=(6, 4))
plt.scatter(kl_arr, var_arr, s=12, alpha=0.6, color='#377eb8', label='Samples')
if fit is not None:
    x_span = np.linspace(kl_arr.min(), kl_arr.max(), 200)
    plt.plot(x_span, fit[0] * x_span + fit[1], color='#525252', linestyle='--', label='Linear fit')
plt.xlabel('Symmetric KL divergence')
plt.ylabel('Neighbor variance')
plt.title(f'KL divergence vs. Variance | Pearson r = {corr:.3f}')
plt.grid(True, linestyle='--', alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "kl_divergence_vs_variance.png"))
plt.close()

print(f"Collected {kl_arr.size} samples | Pearson r = {corr:.3f}")
if fit is not None:
    print(f"Linear fit: Variance ≈ {fit[0]:.4f} * KL + {fit[1]:.4f}")

import numpy as np
import matplotlib.pyplot as plt

required_symbols = ['selected_indices', 'all_indices', 'channel_idx', 'fetch_history_future']
missing = [sym for sym in required_symbols if sym not in globals()]
if missing:
    raise RuntimeError(f"Missing prerequisites, rerun previous cells to define: {missing}")

window = 64
stride = 16

def compute_local_hurst(series: np.ndarray, window_len: int, hop: int) -> np.ndarray:
    """Estimate local Hurst exponent via log(R/S)/log(window) over sliding windows."""
    if series.size < window_len:
        return np.empty(0, dtype=np.float32)
    values = []
    for start in range(0, series.size - window_len + 1, hop):
        segment = series[start : start + window_len]
        std = float(np.std(segment))
        if std < 1e-6:
            continue
        demeaned = segment - np.mean(segment)
        cum = np.cumsum(demeaned)
        R = float(np.max(cum) - np.min(cum))
        if R <= 0:
            continue
        hurst = np.log(R / std) / np.log(window_len)
        values.append(hurst)
    return np.array(values, dtype=np.float32)

def aggregate_hurst(indices: np.ndarray) -> np.ndarray:
    all_vals = []
    for idx in indices:
        history, _ = fetch_history_future(int(idx), channel_idx)
        local_vals = compute_local_hurst(history, window, stride)
        if local_vals.size:
            all_vals.append(local_vals)
    if not all_vals:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(all_vals)

subset_hurst = aggregate_hurst(selected_indices)
global_hurst = aggregate_hurst(all_indices)
if subset_hurst.size == 0 or global_hurst.size == 0:
    raise RuntimeError("Unable to compute local Hurst exponents (insufficient windowed segments).")

print(f"Subset mean H: {subset_hurst.mean():.3f} ± {subset_hurst.std():.3f}")
print(f"Global mean H: {global_hurst.mean():.3f} ± {global_hurst.std():.3f}")

bins = np.linspace(0.2, 1.2, 25)
plt.figure(figsize=(7, 4))
plt.hist(global_hurst, bins=bins, alpha=0.6, label='All samples', color='#9ecae1', density=True)
plt.hist(subset_hurst, bins=bins, alpha=0.7, label='Low-var / High-diff', color='#de2d26', density=True)
plt.axvline(global_hurst.mean(), color='#6baed6', linestyle='--', linewidth=1)
plt.axvline(subset_hurst.mean(), color='#a50f15', linestyle='--', linewidth=1)
plt.xlabel('Local Hurst exponent (history)')
plt.ylabel('Density')
plt.title('Local Hurst exponent comparison')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "hurst_exponent_comparison.png"))
plt.close()

import numpy as np
from collections import Counter

# ==== 支持任意阶SAX量化参数 ====
word_length = 12  # PAA分段数
alphabet = ['a', 'b', 'c', 'd', 'e']  # 默认5阶
breakpoints = np.array([-0.84, -0.25, 0.25, 0.84])  # 默认5阶
def set_sax_params(num_bins: int):
    """设置SAX量化参数: num_bins为字母表/分段数，自动生成alphabet和breakpoints."""
    import scipy.stats as stats
    global alphabet, breakpoints
    alphabet = [chr(ord('a') + i) for i in range(num_bins)]
    breakpoints = stats.norm.ppf(np.linspace(0, 1, num_bins + 1)[1:-1])

set_sax_params(6)  # 8阶SAX

required_symbols = ['selected_indices', 'all_indices', 'channel_idx', 'fetch_history_future']
missing = [sym for sym in required_symbols if sym not in globals()]
if missing:
    raise RuntimeError(f"Missing prerequisites, rerun previous cells to define: {missing}")

def zscore(series: np.ndarray) -> np.ndarray:
    std = float(np.std(series)) + 1e-6
    return (series - float(np.mean(series))) / std

def paa(series: np.ndarray, segments: int) -> np.ndarray:
    if series.size < segments:
        return np.resize(series, segments)
    window = series.size / segments
    out = []
    for i in range(segments):
        start = int(round(i * window))
        end = int(round((i + 1) * window))
        if end <= start:
            end = start + 1
        chunk = series[start:end]
        out.append(np.mean(chunk))
    return np.array(out, dtype=np.float32)

def quantize(values: np.ndarray) -> str:
    symbols = []
    for val in values:
        idx = np.searchsorted(breakpoints, val, side='right')
        symbols.append(alphabet[idx])
    return '-'.join(symbols)

# 修改：拼接history和future后再做SAX
def build_sax_words(indices: np.ndarray) -> Counter:
    bag = Counter()
    for idx in indices:
        history, future = fetch_history_future(int(idx), channel_idx)
        series = np.concatenate([history, future])
        normed = zscore(series)
        coarse = paa(normed, word_length)
        word = quantize(coarse)
        bag[word] += 1
    return bag

subset_words = build_sax_words(selected_indices)
global_words = build_sax_words(all_indices)

top_k = 10
subset_top = subset_words.most_common(top_k)
global_top = global_words.most_common(top_k)

print("Top SAX words in low-variance / high-difficulty cohort:")
for word, count in subset_top:
    global_count = global_words[word]
    lift = (count / (subset_words.total() + 1e-6)) / ((global_count / (global_words.total() + 1e-6)) + 1e-6)
    print(f"  {word}: {count} occurrences | lift {lift:.2f}")

print("\nTop SAX words in full test set:")
for word, count in global_top:
    print(f"  {word}: {count} occurrences")

if 'subset_words' not in globals() or 'global_words' not in globals():
    raise RuntimeError("Run the SAX cell first to build word histograms.")

def top_set(counter: Counter, limit: int) -> set:
    return {word for word, _ in counter.most_common(limit)}

subset_total = subset_words.total() or 1
global_total = global_words.total() or 1
subset_freq = {word: count / subset_total for word, count in subset_words.items()}
global_freq = {word: count / global_total for word, count in global_words.items()}

top_n = 50
subset_top_words = top_set(subset_words, top_n)
global_top_words = top_set(global_words, top_n)
shared = subset_top_words & global_top_words
subset_unique = sorted(subset_top_words - global_top_words)
global_unique = sorted(global_top_words - subset_top_words)

def describe(words):
    rows = []
    for word in words:
        freq_bad = subset_freq.get(word, 0.0)
        freq_all = global_freq.get(word, 0.0)
        lift = (freq_bad + 1e-6) / (freq_all + 1e-6)
        rows.append((word, freq_bad, freq_all, lift))
    rows.sort(key=lambda row: row[3], reverse=True)
    return rows

shared_rows = describe(shared)
subset_unique_rows = describe(subset_unique)
global_unique_rows = describe(global_unique)

unique_mass = sum(subset_words[word] for word in subset_unique)
unique_ratio = unique_mass / subset_total

print(f"Top-{top_n} overlap size: {len(shared)} / {top_n}")
print(f"Distinct motif mass (low-var/high-diff): {unique_ratio:.2%} of top-{top_n} counts")
if shared_rows:
    print("Shared motifs (sorted by lift):")
    for word, freq_bad, freq_all, lift in shared_rows[:10]:
        count_bad = subset_words[word]
        count_all = global_words[word]
        print(
            f"  {word}: count_bad={count_bad}, count_all={count_all}, "
            f"freq_bad={freq_bad:.4f}, freq_all={freq_all:.4f}, lift={lift:.2f}",
        )
else:
    print("No shared motifs among top patterns.")

shared_count_bad = sum(subset_words[word] for word in shared)
shared_count_all = sum(global_words[word] for word in shared)
print(
    f"Shared motif coverage — difficult cohort: {shared_count_bad} samples ({shared_count_bad / subset_total:.2%}), "
    f"full set: {shared_count_all} samples ({shared_count_all / global_total:.2%})",
)

if subset_unique_rows:
    print("\nMotifs distinctive to low-variance / high-difficulty cohort:")
    for word, freq_bad, _, lift in subset_unique_rows[:10]:
        count_bad = subset_words[word]
        print(
            f"  {word}: count_bad={count_bad}, freq_bad={freq_bad:.4f}, lift={lift:.2f}",
        )
else:
    print("\nNo distinctive motifs found for difficult cohort (within top-N words).")

subset_unique_count = sum(subset_words[word] for word in subset_unique)
print(
    f"Distinct difficult-cohort motifs cover {subset_unique_count} samples ({subset_unique_count / subset_total:.2%}).",
)

if global_unique_rows:
    print("\nMotifs distinctive to full test distribution:")
    for word, _, freq_all, lift in global_unique_rows[:10]:
        count_all = global_words[word]
        print(
            f"  {word}: count_all={count_all}, freq_all={freq_all:.4f}, lift={lift:.2f}",
        )
else:
    print("\nNo global-only motifs detected within top-N words.")

global_unique_count = sum(global_words[word] for word in global_unique)
print(
    f"Distinct full-set motifs cover {global_unique_count} samples ({global_unique_count / global_total:.2%}).",
)

jaccard = len(shared) / len(subset_top_words | global_top_words)
print(f"\nJaccard similarity between top-{top_n} vocabularies: {jaccard:.3f}")

# 统计并可视化“在坏样本上比例提升更高的 motif”（出现次数≥5）
import numpy as np
import matplotlib.pyplot as plt

required_symbols = ['subset_words', 'global_words', 'alphabet', 'breakpoints']
missing = [sym for sym in required_symbols if sym not in globals()]
if missing:
    raise RuntimeError(f"缺少变量: {missing}，请先运行前置单元格。")

subset_total = subset_words.total() or 1
global_total = global_words.total() or 1
subset_freq = {word: count / subset_total for word, count in subset_words.items()}
global_freq = {word: count / global_total for word, count in global_words.items()}

motif_lift = []
for word in subset_words:
    count = subset_words[word]
    if count < 5:
        continue  # 跳过低频motif
    freq_bad = subset_freq.get(word, 0.0)
    freq_all = global_freq.get(word, 1e-8)  # 防止除零
    if freq_bad > freq_all:
        lift = freq_bad / freq_all
        motif_lift.append((word, freq_bad, freq_all, lift, count))

motif_lift.sort(key=lambda x: x[3], reverse=True)  # 按提升幅度排序

top_n = 10  # 可调整
top_motifs = motif_lift[:top_n]

def word_profile(word: str) -> np.ndarray:
    letter_bounds = [-np.inf] + list(breakpoints) + [np.inf]
    map_vals = {}
    for letter, low, high in zip(alphabet, letter_bounds[:-1], letter_bounds[1:]):
        if np.isinf(low):
            low = -4.0
        if np.isinf(high):
            high = 4.0
        map_vals[letter] = 0.5 * (low + high)
    return np.array([map_vals[ch] for ch in word.split('-')], dtype=np.float32)

print(f"Top {top_n} motif（坏样本提升最大，且出现次数≥5）:")
for word, freq_bad, freq_all, lift, count in top_motifs:
    print(f"  {word}: 坏样本频率={freq_bad:.4f}, 全体频率={freq_all:.4f}, 提升={lift:.2f}, 坏样本计数={count}")

if top_motifs:
    fig, axes = plt.subplots(len(top_motifs), 1, figsize=(7, 2.2 * len(top_motifs)), sharex=True)
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])
    x = np.arange(len(top_motifs[0][0].split('-')))
    for ax, (word, freq_bad, freq_all, lift, count) in zip(axes, top_motifs):
        profile = word_profile(word)
        ax.step(x, profile, where='mid', color='#de2d26')
        ax.scatter(x, profile, color='#de2d26', s=15)
        # 分段着色：前8段为历史，后4段为未来
        ax.axvspan(-0.5, 7.5, color='#9ecae1', alpha=0.18, label='History' if ax==axes[0] else None)
        ax.axvspan(7.5, 11.5, color='#fdcc8a', alpha=0.18, label='Future' if ax==axes[0] else None)
        ax.set_ylabel('Value')
        ax.set_title(f"{word} | freq={freq_bad:.3f}, lift={lift:.1f}, count={count}")
        ax.grid(True, linestyle='--', alpha=0.3)
    axes[-1].set_xlabel('PAA segment index')
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        axes[0].legend(loc='upper left')
    fig.suptitle('Most show-up-more SAX motif (times≥5)')
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    plt.savefig(os.path.join(output_dir, "sax_motifs_profiles.png"))
    plt.close(fig)
else:
    print("无可视化motif。")

# ========== Additional deep-dive analyses on difficult cohort ==========

# 1) Localized Hurst at the history tail and history+future combined
if 'selected_indices' in globals() and 'all_indices' in globals():
    tail_window = 64
    combo_window = 128

    def hurst_rs(series: np.ndarray) -> float:
        if series.size < 8:
            return float('nan')
        centered = series - series.mean()
        if np.allclose(centered.std(), 0.0):
            return float('nan')
        cum = np.cumsum(centered)
        R = float(np.max(cum) - np.min(cum))
        S = float(np.std(series) + 1e-8)
        return float(np.log(R / S) / np.log(series.size)) if R > 0 else float('nan')

    def collect_hurst(indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        tail_vals, combo_vals = [], []
        for idx in indices:
            h, f = fetch_history_future(int(idx), channel_idx)
            tail = h[-tail_window:]
            combo = np.concatenate([h[-combo_window:], f]) if h.size + f.size >= combo_window else np.concatenate([h, f])
            tail_vals.append(hurst_rs(tail))
            combo_vals.append(hurst_rs(combo))
        return np.array(tail_vals, dtype=np.float32), np.array(combo_vals, dtype=np.float32)

    tail_bad, combo_bad = collect_hurst(selected_indices)
    tail_all, combo_all = collect_hurst(all_indices)

    def plot_hurst_pair(values_all: np.ndarray, values_bad: np.ndarray, title: str, fname: str) -> None:
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = [
            (np.nanmean(values_all), 'All'),
            (np.nanmean(values_bad), 'Low-var / High-diff'),
        ]
        ax.bar([b[1] for b in bars], [b[0] for b in bars], color=['#9ecae1', '#de2d26'])
        ax.set_ylabel('Hurst R/S estimate')
        ax.set_title(title)
        ax.grid(True, axis='y', linestyle='--', alpha=0.3)
        fig.tight_layout()
        plt.savefig(os.path.join(output_dir, fname))
        plt.close(fig)

    plot_hurst_pair(tail_all, tail_bad, 'Tail-window Hurst (history)', 'tail_hurst_comparison.png')
    plot_hurst_pair(combo_all, combo_bad, 'History+future Hurst', 'combo_hurst_comparison.png')

# 2) Turning-point diagnostics at the history/future boundary (multi-point fit)
if 'selected_indices' in globals() and 'all_indices' in globals():
    hist_k = 8
    fut_k = 4

    def slope_stats(indices: np.ndarray) -> Tuple[float, float, float]:
        sign_mismatch, abs_gap, level_gap = [], [], []
        for idx in indices:
            h, f = fetch_history_future(int(idx), channel_idx)
            if h.size < hist_k or f.size < fut_k:
                continue
            xh = np.arange(hist_k)
            xf = np.arange(fut_k)
            coef_h = np.polyfit(xh, h[-hist_k:], deg=1)
            coef_f = np.polyfit(xf, f[:fut_k], deg=1)
            slope_h, intercept_h = float(coef_h[0]), float(coef_h[1])
            slope_f, intercept_f = float(coef_f[0]), float(coef_f[1])
            abs_gap.append(abs(slope_f - slope_h))
            sign_mismatch.append(1.0 if np.sign(slope_h) != np.sign(slope_f) else 0.0)
            level_gap.append(abs(intercept_f - intercept_h))
        return (
            float(np.mean(sign_mismatch)) if sign_mismatch else float('nan'),
            float(np.mean(abs_gap)) if abs_gap else float('nan'),
            float(np.mean(level_gap)) if level_gap else float('nan'),
        )

    mismatch_all, gap_all, level_all = slope_stats(all_indices)
    mismatch_bad, gap_bad, level_bad = slope_stats(selected_indices)

    fig, ax = plt.subplots(1, 3, figsize=(11, 4))
    ax[0].bar(['All', 'Low-var / High-diff'], [mismatch_all, mismatch_bad], color=['#9ecae1', '#de2d26'])
    ax[0].set_title('Boundary slope sign mismatch')
    ax[0].set_ylabel('Mismatch rate')
    ax[0].grid(True, axis='y', linestyle='--', alpha=0.3)

    ax[1].bar(['All', 'Low-var / High-diff'], [gap_all, gap_bad], color=['#9ecae1', '#de2d26'])
    ax[1].set_title('Boundary slope gap')
    ax[1].set_ylabel('|slope_future - slope_history|')
    ax[1].grid(True, axis='y', linestyle='--', alpha=0.3)

    ax[2].bar(['All', 'Low-var / High-diff'], [level_all, level_bad], color=['#9ecae1', '#de2d26'])
    ax[2].set_title('Boundary level gap')
    ax[2].set_ylabel('|intercept_future - intercept_history|')
    ax[2].grid(True, axis='y', linestyle='--', alpha=0.3)

    fig.tight_layout()
    plt.savefig(os.path.join(output_dir, 'boundary_slope_gap.png'))
    plt.close(fig)

# 3) Two gap metrics: (a) history-aligned KL (location/scale kept), (b) z-score-invariant KS
if 'aligned_indices' in globals():
    def kl_aligned_to_history(indices: np.ndarray) -> float:
        vals = []
        for idx in indices:
            h, f = fetch_history_future(int(idx), channel_idx)
            std_h = float(np.std(h) + 1e-6)
            h_norm = (h - float(np.mean(h))) / std_h
            f_norm = (f - float(np.mean(h))) / std_h  # align future to history stats
            kl_val, _, _, _, _ = symmetric_gaussian_kl(h_norm, f_norm)
            vals.append(kl_val)
        return float(np.mean(vals)) if vals else float('nan')

    def ks_zscore_invariant(indices: np.ndarray) -> float:
        vals = []
        for idx in indices:
            h, f = fetch_history_future(int(idx), channel_idx)
            h_z = (h - float(np.mean(h))) / (float(np.std(h)) + 1e-6)
            f_z = (f - float(np.mean(f))) / (float(np.std(f)) + 1e-6)
            concat = np.concatenate([h_z, f_z])
            order = np.argsort(concat)
            labels = np.concatenate([np.zeros(h_z.size, dtype=int), np.ones(f_z.size, dtype=int)])[order]
            cdf_h = np.cumsum(labels == 0) / h_z.size
            cdf_f = np.cumsum(labels == 1) / f_z.size
            vals.append(float(np.max(np.abs(cdf_h - cdf_f))))
        return float(np.mean(vals)) if vals else float('nan')

    kl_all = kl_aligned_to_history(all_indices)
    kl_bad = kl_aligned_to_history(selected_indices)
    ks_all = ks_zscore_invariant(all_indices)
    ks_bad = ks_zscore_invariant(selected_indices)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(['All', 'Low-var / High-diff'], [kl_all, kl_bad], color=['#9ecae1', '#de2d26'])
    axes[0].axhline(0.0, color='#525252', linestyle='--', linewidth=1, alpha=0.6)
    axes[0].set_ylabel('Sym KL (history-aligned)')
    axes[0].set_title('History-aligned KL')
    axes[0].grid(True, axis='y', linestyle='--', alpha=0.3)

    axes[1].bar(['All', 'Low-var / High-diff'], [ks_all, ks_bad], color=['#9ecae1', '#de2d26'])
    axes[1].set_ylabel('Mean KS on per-sequence z-score')
    axes[1].set_title('Shape gap (shift/scale invariant)')
    axes[1].grid(True, axis='y', linestyle='--', alpha=0.3)

    fig.tight_layout()
    plt.savefig(os.path.join(output_dir, 'normalized_gap_metrics.png'))
    plt.close(fig)

# 4) Localized FFT energy near the boundary (trend vs mid/high frequency)
if 'selected_indices' in globals() and 'all_indices' in globals():
    win_hist = 96
    win_fut = 32
    band_edges = [0.0, 0.02, 0.08, 0.5]

    def band_energy(indices: np.ndarray) -> np.ndarray:
        energies = []
        for idx in indices:
            h, f = fetch_history_future(int(idx), channel_idx)
            seg = np.concatenate([h[-win_hist:], f[:win_fut]])
            if seg.size < 16:
                continue
            seg = seg - seg.mean()
            spec = np.abs(np.fft.rfft(seg))
            freqs = np.fft.rfftfreq(seg.size, d=1.0)
            band_vals = []
            for lo, hi in zip(band_edges[:-1], band_edges[1:]):
                mask = (freqs >= lo) & (freqs < hi)
                band_vals.append(float(spec[mask].mean() if np.any(mask) else 0.0))
            energies.append(band_vals)
        return np.array(energies, dtype=np.float32) if energies else np.zeros((0, len(band_edges) - 1), dtype=np.float32)

    bands_all = band_energy(all_indices)
    bands_bad = band_energy(selected_indices)
    band_labels = ['low(0-0.02)', 'mid(0.02-0.08)', 'high(0.08-0.5)']

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(band_labels))
    ax.bar(x - 0.15, bands_all.mean(axis=0), width=0.3, label='All', color='#9ecae1')
    ax.bar(x + 0.15, bands_bad.mean(axis=0), width=0.3, label='Low-var / High-diff', color='#de2d26')
    ax.set_xticks(x)
    ax.set_xticklabels(band_labels, rotation=15)
    ax.set_ylabel('Mean |FFT|')
    ax.set_title('Boundary-window frequency energy')
    ax.grid(True, axis='y', linestyle='--', alpha=0.3)
    ax.legend()
    fig.tight_layout()
    plt.savefig(os.path.join(output_dir, 'boundary_fft_energy.png'))
    plt.close(fig)

# 5) Short SAX n-gram motifs crossing the history/future boundary
if 'subset_words' in globals() and 'global_words' in globals():
    boundary_idx = 8  # history spans first 8 segments in the 12-length word

    def extract_ngrams(word: str, n: int) -> List[str]:
        parts = word.split('-')
        grams = []
        for i in range(max(0, boundary_idx - n + 1), min(boundary_idx + 1, len(parts) - n + 1)):
            grams.append('-'.join(parts[i:i + n]))
        return grams

    def ngram_counter(counter: Counter, n: int) -> Counter:
        bag = Counter()
        for word, count in counter.items():
            grams = extract_ngrams(word, n)
            for g in grams:
                bag[g] += count
        return bag

    def top_lift(bad_ctr: Counter, all_ctr: Counter, top_k: int = 10) -> List[Tuple[str, float, float, float, int]]:
        bad_total = bad_ctr.total() or 1
        all_total = all_ctr.total() or 1
        rows = []
        for gram, c_bad in bad_ctr.items():
            if c_bad < 3:
                continue
            freq_bad = c_bad / bad_total
            c_all = all_ctr.get(gram, 0)
            freq_all = c_all / all_total if c_all else 1e-6
            lift = freq_bad / (freq_all + 1e-6)
            rows.append((gram, freq_bad, freq_all, lift, c_bad))
        rows.sort(key=lambda r: r[3], reverse=True)
        return rows[:top_k]

    for n in (2, 3):
        bad_ng = ngram_counter(subset_words, n)
        all_ng = ngram_counter(global_words, n)
        top_rows = top_lift(bad_ng, all_ng, top_k=10)
        print(f"\nTop boundary-crossing {n}-grams (by lift, count>=3):")
        for gram, fb, fa, lift, cnt in top_rows:
            print(f"  {gram}: freq_bad={fb:.4f}, freq_all={fa:.4f}, lift={lift:.2f}, count_bad={cnt}")



