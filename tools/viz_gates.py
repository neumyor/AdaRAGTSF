import os
import argparse
import json
from PIL.Image import logger
import torch
import numpy as np
import matplotlib.pyplot as plt
import random
from tqdm import tqdm

# Ensure project root is on sys.path so that `exp`, `models`, etc. can be imported
import sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from types import SimpleNamespace

from data_provider.data_factory import data_provider
from models import FutureFusionRA



def _load_checkpoint(exp_dir: str, device: torch.device):
    ckpt_path = os.path.join(exp_dir, 'checkpoints', 'checkpoint.pth')
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"checkpoint.pth not found in {os.path.join(exp_dir, 'checkpoints')}")
    obj = torch.load(ckpt_path, map_location=device)
    if isinstance(obj, dict) and 'state_dict' in obj:
        state_dict = obj['state_dict']
        init_args = obj.get('init_args', {})
    else:
        state_dict = obj
        init_args = {}
    return state_dict, init_args


def _build_args_from_meta(meta: dict, overrides: dict) -> SimpleNamespace:
    base = dict(meta or {})
    base.update(overrides or {})
    return SimpleNamespace(**base)


def _ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def _get_device(gpu: int | None) -> torch.device:
    if torch.cuda.is_available():
        if gpu is None:
            return torch.device('cuda:0')
        return torch.device(f'cuda:{gpu}')
    return torch.device('cpu')


@torch.no_grad()
def _encode(model: FutureFusionRA.Model, x: torch.Tensor) -> torch.Tensor:
    return model.encode(x)


def compute_gates_for_batch(model: FutureFusionRA.Model,
                            x_batch: torch.Tensor,
                            index_batch: torch.Tensor,
                            split: str) -> tuple[torch.Tensor, np.ndarray]:
    device = x_batch.device
    B, L, C = x_batch.shape
    K = int(model.topk)
    H = int(model.hidden_dim)
    nn_store = model.retrieval_dict[split]['nn_time_idx']

    idx_b_np = index_batch.detach().cpu().numpy().astype(np.int64)
    nn_idx_all = np.stack([nn_store[c, idx_b_np, :] for c in range(C)], axis=0)
    nn_idx_t = torch.from_numpy(nn_idx_all.astype(np.int64))
    valid_mask = (nn_idx_t >= 0)
    nn_idx_clamped = nn_idx_t.clamp(min=0)

    sample_idx_flat = nn_idx_clamped.reshape(-1)
    total_rows = sample_idx_flat.shape[0]

    # Train corpus tensors
    train_vals = model.kb_dict['train']['values']
    train_fut = model.kb_dict['train']['futures']
    train_tfs = model.kb_dict['train']['corpus_time_summaries']

    # Current encodings and baseline prediction stats
    H_cur_all = _encode(model, x_batch)  # (B,C,H)
    y_cur = model.decode(H_cur_all)      # (B,pred_len,C), decode is no_grad in model
    eps = 1e-6
    y_cur_mean = y_cur.mean(dim=1, keepdim=True)
    y_cur_std = y_cur.std(dim=1, unbiased=False, keepdim=True).clamp(min=eps)
    cur_mean_cb11 = y_cur_mean.permute(2, 0, 1).unsqueeze(2)
    cur_std_cb11 = y_cur_std.permute(2, 0, 1).unsqueeze(2)

    # 内存友好：仅取对应通道的邻居未来，避免 (rows, P, C) 巨型张量
    c_idx_flat_cpu = torch.arange(C, dtype=torch.long).repeat_interleave(B * K)
    y_nbr_flat = train_fut[sample_idx_flat, :, c_idx_flat_cpu].to(device)  # (rows, P)
    y_nbr_all = y_nbr_flat.view(C, B, K, -1)  # (C,B,K,P)

    # z-score then re-scale to current stats (keeps parity with model)
    nbr_mean = y_nbr_all.mean(dim=3, keepdim=True)
    nbr_std = y_nbr_all.std(dim=3, unbiased=False, keepdim=True).clamp(min=eps)
    y_nbr_norm = (y_nbr_all - nbr_mean) / nbr_std
    y_nbr_rescaled = y_nbr_norm * cur_std_cb11 + cur_mean_cb11

    # 邻居编码（一次性 BK×L×C 统一编码，避免逐通道零填充与多次前向）
    BK = int(B * K)
    # 使用已 clamp 的索引，避免 -1 参与 index_select 导致越界
    nn_idx_bkc = nn_idx_clamped.permute(1, 2, 0).contiguous()  # (B,K,C)
    nn_idx_bk_c = nn_idx_bkc.view(BK, C)                 # (B*K, C)
    X_bk_lc = torch.zeros((BK, train_vals.shape[1], C), dtype=train_vals.dtype, device=device)
    for c in range(C):
        sel_idx = nn_idx_bk_c[:, c]
        X_bk_lc[:, :, c] = train_vals.index_select(0, sel_idx).select(dim=2, index=c).to(device)
    H_nbr_bk_c_h = _encode(model, X_bk_lc)               # (B*K, C, H)
    h_nbr_all = H_nbr_bk_c_h.view(B, K, C, H).permute(2, 0, 1, 3).contiguous()  # (C,B,K,H)

    # Current encodings expanded
    h_cur_cbH = H_cur_all.permute(1, 0, 2)
    h_cur_all = h_cur_cbH.unsqueeze(2).expand(-1, -1, K, -1)

    # Time features
    cur_tfs = model.kb_dict[split]['time_summaries'].index_select(0, index_batch.detach().cpu()).to(device)
    cur_tfs_all = cur_tfs.unsqueeze(0).unsqueeze(2).expand(C, -1, K, -1)
    nbr_tfs_flat = train_tfs.index_select(0, sample_idx_flat).to(device)
    nbr_tfs_all = nbr_tfs_flat.view(C, B, K, -1)

    # Gate logits and softmax over K
    gate_in = torch.cat([h_cur_all, h_nbr_all, cur_tfs_all, nbr_tfs_all], dim=3)
    gate_in_flat = gate_in.view(-1, gate_in.shape[3])
    if model.gate_mlp is None:
        raise RuntimeError('gate_mlp is not initialized; call prepare_dataset first.')
    model.gate_mlp = model.gate_mlp.to(device)
    gate_logits_flat = model.gate_mlp(gate_in_flat).squeeze(-1)
    gate_logits = gate_logits_flat.view(C, B, K)

    mask_bool = valid_mask.to(device)
    very_neg = torch.finfo(gate_logits.dtype).min
    gate_logits = torch.where(mask_bool, gate_logits, torch.full_like(gate_logits, fill_value=very_neg))
    # Apply same temperature as model for consistency
    tau = getattr(model, 'gate_tau', 1.0)
    tau = tau if tau > 0 else 1.0
    gate_weights = torch.softmax(gate_logits / tau, dim=2)  # (C,B,K)

    return gate_weights, nn_idx_all


@torch.no_grad()
def compute_global_test_stats(model: FutureFusionRA.Model, test_data, device: torch.device) -> dict:
    """
    Compute global MSE statistics on the TEST split:
      Raw scale:
        - mean MSE(decode vs true), mean MSE(retrieval vs true)
        - proportion of samples where retrieval MSE < decode MSE
      Shape space (two variants):
        1) true-normalized: use y_true per-sample per-channel mean/std to z-score all curves
        2) decode-normalized: use y_base per-sample per-channel mean/std to z-score all curves
      Returns a dict with summary stats.
    """
    pred_len = int(getattr(model, 'pred_len', 0))
    if pred_len <= 0:
        # Fallback: infer from test_data[0]
        _, _, seq_y0, _, _ = test_data[0]
        pred_len = int(np.asarray(seq_y0, dtype=np.float32).shape[0])

    total = len(test_data)
    # Raw scale accumulators
    mse_decode_sum = 0.0
    mse_retr_sum = 0.0
    better = 0

    # Shape space accumulators: individual-normalized
    mse_dec_shape_ind_sum = 0.0
    mse_ret_shape_ind_sum = 0.0
    better_shape_ind = 0

    # Shape space accumulators: decode-normalized
    mse_dec_shape_dec_sum = 0.0
    mse_ret_shape_dec_sum = 0.0
    better_shape_dec = 0

    eps = 1e-6

    for i in tqdm(range(total), desc='Computing global test stats'):
        _, seq_x, seq_y, _, _ = test_data[i]
        x_np = np.asarray(seq_x, dtype=np.float32)
        y_np = np.asarray(seq_y, dtype=np.float32)
        y_true_np = y_np[-pred_len:, :]

        x_t = torch.as_tensor(x_np, dtype=torch.float32, device=device).unsqueeze(0)  # (1,L,C)
        y_true_t = torch.as_tensor(y_true_np, dtype=torch.float32, device=device).unsqueeze(0)  # (1,P,C)
        idx_t = torch.as_tensor([i], dtype=torch.long, device=device)

        # Baseline decode
        h_cur = model.encode(x_t)
        y_base = model.decode(h_cur)  # (1,P,C)

        # Retrieval-augmented prediction (use TEST mode regardless of current split)
        y_aug = model.forecast(x_t, idx_t, mode='test')  # (1,P,C)

        # MSE across pred_len and channels (raw scale)
        mse_base = torch.mean((y_base - y_true_t) ** 2).item()
        mse_aug = torch.mean((y_aug - y_true_t) ** 2).item()

        mse_decode_sum += mse_base
        mse_retr_sum += mse_aug
        if mse_aug < mse_base:
            better += 1

        # Shape-space (1): individual normalization (each curve by its own stats)
        y_true_mu = y_true_t.mean(dim=1, keepdim=True)
        y_true_sd = y_true_t.std(dim=1, unbiased=False, keepdim=True).clamp(min=eps)
        y_base_mu = y_base.mean(dim=1, keepdim=True)
        y_base_sd = y_base.std(dim=1, unbiased=False, keepdim=True).clamp(min=eps)
        y_aug_mu = y_aug.mean(dim=1, keepdim=True)
        y_aug_sd = y_aug.std(dim=1, unbiased=False, keepdim=True).clamp(min=eps)
        y_true_n_ind = (y_true_t - y_true_mu) / y_true_sd
        y_base_n_ind = (y_base - y_base_mu) / y_base_sd
        y_aug_n_ind = (y_aug - y_aug_mu) / y_aug_sd
        mse_base_shape_ind = torch.mean((y_base_n_ind - y_true_n_ind) ** 2).item()
        mse_aug_shape_ind = torch.mean((y_aug_n_ind - y_true_n_ind) ** 2).item()
        mse_dec_shape_ind_sum += mse_base_shape_ind
        mse_ret_shape_ind_sum += mse_aug_shape_ind
        if mse_aug_shape_ind < mse_base_shape_ind:
            better_shape_ind += 1

        # Shape-space (2): normalize by decode(y_base) stats (per sample, per channel)
        y_base_mu = y_base.mean(dim=1, keepdim=True)
        y_base_sd = y_base.std(dim=1, unbiased=False, keepdim=True).clamp(min=eps)
        y_true_n_dec = (y_true_t - y_base_mu) / y_base_sd
        y_base_n_dec = (y_base - y_base_mu) / y_base_sd
        y_aug_n_dec = (y_aug - y_base_mu) / y_base_sd
        mse_base_shape_dec = torch.mean((y_base_n_dec - y_true_n_dec) ** 2).item()
        mse_aug_shape_dec = torch.mean((y_aug_n_dec - y_true_n_dec) ** 2).item()
        mse_dec_shape_dec_sum += mse_base_shape_dec
        mse_ret_shape_dec_sum += mse_aug_shape_dec
        if mse_aug_shape_dec < mse_base_shape_dec:
            better_shape_dec += 1

    mean_mse_decode = mse_decode_sum / max(1, total)
    mean_mse_retrieval = mse_retr_sum / max(1, total)
    improvement_rate = (better / max(1, total))

    return {
        'total_samples': int(total),
        # Raw scale
        'mean_mse_decode': float(mean_mse_decode),
        'mean_mse_retrieval': float(mean_mse_retrieval),
        'better_count': int(better),
        'improvement_rate': float(improvement_rate),
        # Shape space - individual-normalized
        'mean_mse_decode_shape_individual': float(mse_dec_shape_ind_sum / max(1, total)),
        'mean_mse_retrieval_shape_individual': float(mse_ret_shape_ind_sum / max(1, total)),
        'better_count_shape_individual': int(better_shape_ind),
        'improvement_rate_shape_individual': float(better_shape_ind / max(1, total)),
        # Shape space - decode-normalized
        'mean_mse_decode_shape_decode': float(mmean_mse_dec_shape_dec := (mse_dec_shape_dec_sum / max(1, total))),
        'mean_mse_retrieval_shape_decode': float(mmean_mse_ret_shape_dec := (mse_ret_shape_dec_sum / max(1, total))),
        'better_count_shape_decode': int(better_shape_dec),
        'improvement_rate_shape_decode': float(better_shape_dec / max(1, total)),
    }


def plot_sample(exp_dir: str,
                model: FutureFusionRA.Model,
                dataset,
                sample_index: int,
                split: str,
                channel: int,
                out_dir: str):
    device = next(model.parameters()).device
    _, seq_x, seq_y, seq_x_mark, seq_y_mark = dataset[sample_index]
    x = torch.as_tensor(np.asarray(seq_x, dtype=np.float32)).unsqueeze(0).to(device)
    idx = torch.as_tensor([sample_index], dtype=torch.long, device=device)

    gates, nn_idx_all = compute_gates_for_batch(model, x, idx, split)
    K = gates.shape[2]
    gates_c = gates[channel, 0, :].detach().cpu().numpy()
    nn_idx_c = nn_idx_all[channel, 0, :]

    # Collect neighbor histories and futures (actual values) for selected channel
    train_vals = model.kb_dict['train']['values']   # (N_corpus, L, C)
    train_fut = model.kb_dict['train']['futures']   # (N_corpus, pred_len, C)
    pred_len = train_fut.shape[1]

    nbr_hist_list = []
    nbr_fut_list = []
    for k in range(K):
        idx_k = int(nn_idx_c[k])
        if idx_k < 0:
            nbr_hist_list.append(None)
            nbr_fut_list.append(None)
        else:
            hist_k = train_vals[idx_k, :, channel].numpy()
            fut_k = train_fut[idx_k, :, channel].numpy()
            nbr_hist_list.append(hist_k)
            nbr_fut_list.append(fut_k)

    # Current sample history and ground-truth future
    seq_x_np = np.asarray(seq_x, dtype=np.float32)
    x_true = seq_x_np[:, channel]
    seq_y_np = np.asarray(seq_y, dtype=np.float32)
    y_true = seq_y_np[-pred_len:, channel]

    # Normalize each series by its own mean/std to emphasize shape (per-series z-score)
    eps = 1e-6
    def _zscore(arr: np.ndarray) -> np.ndarray:
        m = float(np.mean(arr))
        sd = float(np.std(arr))
        return (arr - m) / (sd + eps)

    x_true_n = _zscore(x_true)
    y_true_n = _zscore(y_true)
    nbr_hist_list_n = [None if s is None else _zscore(s) for s in nbr_hist_list]
    nbr_fut_list_n = [None if s is None else _zscore(s) for s in nbr_fut_list]

    _ensure_dir(out_dir)

    # Compute per-neighbor MSE to current sample (normalized space)
    K = len(nbr_hist_list_n)
    hist_mse = np.full(K, np.nan, dtype=np.float32)
    fut_mse = np.full(K, np.nan, dtype=np.float32)
    for k in range(K):
        if nbr_hist_list_n[k] is not None and nbr_hist_list_n[k].shape == x_true_n.shape:
            d = x_true_n - nbr_hist_list_n[k]
            hist_mse[k] = float(np.mean(d * d))
        if nbr_fut_list_n[k] is not None and nbr_fut_list_n[k].shape == y_true_n.shape:
            d = y_true_n - nbr_fut_list_n[k]
            fut_mse[k] = float(np.mean(d * d))

    # Determine top-3 neighbors by gate weight (among valid ones)
    order = np.argsort(-gates_c)
    top3 = []
    for k in order:
        if k < 0 or k >= K:
            continue
        if nbr_hist_list[k] is None and nbr_fut_list[k] is None:
            continue
        top3.append(int(k))
        if len(top3) == 3:
            break
    top3_set = set(top3)

    fig, axes = plt.subplots(3, 1, figsize=(10, 11), constrained_layout=True)

    # Subplot 1: History
    ax_hist = axes[0]
    t_hist = np.arange(x_true_n.shape[0])
    ax_hist.plot(t_hist, x_true_n, label='current_history (norm)', color='black', linewidth=2)
    for k in range(K):
        if nbr_hist_list_n[k] is None:
            continue
        alpha = 1.0 if k in top3_set else 0.12
        h_mse_str = 'nan' if not np.isfinite(hist_mse[k]) else f'{hist_mse[k]:.3f}'
        ax_hist.plot(
            t_hist,
            nbr_hist_list_n[k],
            label=f'nbr{k} w={gates_c[k]:.3f} hMSE={h_mse_str}',
            alpha=alpha,
        )
    ax_hist.set_title(f'{split} sample {sample_index}, channel {channel} (History)')
    ax_hist.set_xlabel('t')
    ax_hist.set_ylabel('value')
    ax_hist.legend(fontsize=8, ncol=2)

    # Subplot 2: Future
    ax_fut = axes[1]
    t_fut = np.arange(pred_len)
    ax_fut.plot(t_fut, y_true_n, label='current_true_future (norm)', color='black', linewidth=2)
    for k in range(K):
        if nbr_fut_list_n[k] is None:
            continue
        alpha = 1.0 if k in top3_set else 0.12
        f_mse_str = 'nan' if not np.isfinite(fut_mse[k]) else f'{fut_mse[k]:.3f}'
        ax_fut.plot(
            t_fut,
            nbr_fut_list_n[k],
            label=f'nbr{k} w={gates_c[k]:.3f} fMSE={f_mse_str}',
            alpha=alpha,
        )
    ax_fut.set_title(f'{split} sample {sample_index}, channel {channel} (Future)\nexp: {os.path.basename(exp_dir)}')
    ax_fut.set_xlabel('t')
    ax_fut.set_ylabel('value')
    ax_fut.legend(fontsize=8, ncol=2)

    # Subplot 3: Predictions (baseline decode vs retrieval-augmented vs true)
    with torch.no_grad():
        H_cur = model.encode(x)  # (1,C,H)
        y_base = model.decode(H_cur)  # (1,P,C)
        y_aug = model.forecast(x, idx, split)  # (1,P,C)
    # Extract channel and convert to numpy
    y_base_c = y_base[0, :, channel].detach().cpu().numpy()
    y_aug_c = y_aug[0, :, channel].detach().cpu().numpy()
    # Normalize each curve individually for shape comparison
    y_base_n = _zscore(y_base_c)
    y_aug_n = _zscore(y_aug_c)
    # MSEs w.r.t. true future (normalized)
    mse_true = 0.0
    mse_base = float(np.mean((y_true_n - y_base_n) ** 2))
    mse_aug = float(np.mean((y_true_n - y_aug_n) ** 2))

    ax_pred = axes[2]
    t_pred = np.arange(pred_len)
    ax_pred.plot(t_pred, y_true_n, label=f'true_future (norm) MSE={mse_true:.3f}', color='black', linewidth=2)
    ax_pred.plot(t_pred, y_base_n, label=f'decode_pred (norm) MSE={mse_base:.3f}')
    ax_pred.plot(t_pred, y_aug_n, label=f'retrieval_pred (norm) MSE={mse_aug:.3f}')
    ax_pred.set_title('Predictions: true vs decode vs retrieval-augmented (normalized)')
    ax_pred.set_xlabel('t')
    ax_pred.set_ylabel('value')
    ax_pred.legend(fontsize=8, ncol=2)

    out_path = os.path.join(out_dir, f'sample_{split}_{sample_index}_c{channel}.png')
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Visualize neighbor futures and gates for FutureFusionRA')
    parser.add_argument('--exp_dir', type=str, required=True,
                        help='Path to the experiment directory that contains checkpoints/checkpoint.pth')
    parser.add_argument('--split', type=str, default='test', choices=['train', 'valid', 'test'],
                        help='Dataset split to visualize')
    parser.add_argument('--samples', type=int, default=5, help='Number of samples to visualize')
    parser.add_argument('--start_index', type=int, default=0, help='Starting dataset index')
    parser.add_argument('--channel', type=int, default=0, help='Channel index to visualize')
    parser.add_argument('--gpu', type=int, default=None, help='GPU id; default auto or CPU if unavailable')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    args = parser.parse_args()

    # Fix random seeds for reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    try:
        import torch.backends.cudnn as cudnn
        cudnn.deterministic = True
        cudnn.benchmark = False
    except Exception:
        pass

    device = _get_device(args.gpu)
    state_dict, meta = _load_checkpoint(args.exp_dir, device)

    overrides = {
        'is_training': 0,
        'model': 'FutureFusionRA',
        'task_name': 'long_term_forecast',
        'use_gpu': torch.cuda.is_available(),
    }
    cfg = _build_args_from_meta(meta, overrides)

    # Build datasets using the saved config
    train_data, _ = data_provider(cfg, flag='train')
    vali_data, _ = data_provider(cfg, flag='val')
    test_data, _ = data_provider(cfg, flag='test')
    split_to_ds = {'train': train_data, 'valid': vali_data, 'test': test_data}
    ds = split_to_ds[args.split]

    # Build model and prepare retrieval dataset
    model = FutureFusionRA.Model(cfg).to(device).float()
    model.prepare_dataset(train_data, vali_data, test_data)
    model.load_state_dict(state_dict)
    model.eval()

    model.gate_tau = 1.0
    model.alpha = 1.0

    logger.info(f'gate_tau: {model.gate_tau}, alpha: {model.alpha}')


    out_dir = os.path.join(args.exp_dir, 'viz', 'gates')
    _ensure_dir(out_dir)

    # Visualize randomly sampled indices
    total_samples = len(ds)
    num_to_sample = min(args.samples, total_samples)
    sampled_indices = random.sample(range(total_samples), num_to_sample)
    
    for idx in sampled_indices:
        plot_sample(args.exp_dir, model, ds, idx, args.split, args.channel, out_dir)
        print(f'saved: {os.path.join(out_dir, f"sample_{args.split}_{idx}_c{args.channel}.png")}')

    # Global TEST statistics (always evaluate on full test set)
    stats = compute_global_test_stats(model, test_data, device)
    stats_path = os.path.join(out_dir, 'global_test_stats.json')
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(
        f"[Global Stats][test] total={stats['total_samples']}, "
        f"mean_mse_decode={stats['mean_mse_decode']:.6f}, "
        f"mean_mse_retrieval={stats['mean_mse_retrieval']:.6f}, "
        f"improvement_rate={stats['improvement_rate']*100:.2f}% ({stats['better_count']}/{stats['total_samples']})"
    )
    print(
        f"[Shape|individual] mean_mse_decode={stats['mean_mse_decode_shape_individual']:.6f}, "
        f"mean_mse_retrieval={stats['mean_mse_retrieval_shape_individual']:.6f}, "
        f"improvement_rate={stats['improvement_rate_shape_individual']*100:.2f}% "
        f"({stats['better_count_shape_individual']}/{stats['total_samples']})"
    )
    print(
        f"[Shape|decode-norm] mean_mse_decode={stats['mean_mse_decode_shape_decode']:.6f}, "
        f"mean_mse_retrieval={stats['mean_mse_retrieval_shape_decode']:.6f}, "
        f"improvement_rate={stats['improvement_rate_shape_decode']*100:.2f}% "
        f"({stats['better_count_shape_decode']}/{stats['total_samples']})"
    )


if __name__ == '__main__':
    main()


