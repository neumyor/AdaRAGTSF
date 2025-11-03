import os
import json
import argparse
import random
from typing import Tuple, List

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE
import pandas as pd

# Ensure project root is on sys.path so that `exp`, `models`, etc. can be imported
import sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast


def _resolve_device(args: argparse.Namespace) -> None:
    """
    Resolve args.device consistent with run.py behavior (single-GPU selection).
    """
    use_cuda = torch.cuda.is_available()
    args.use_gpu = True if use_cuda else False
    if args.use_gpu and use_cuda:
        if args.gpu is None:
            # fall back to 0 if not provided
            args.gpu = 0
        args.device = f'cuda:{args.gpu}'
        print(f"CUDA available: True, selected device: {args.device}")
    else:
        args.device = 'cpu'
        print("CUDA available: False or disabled, selected device: cpu")


def _build_args() -> argparse.Namespace:
    """
    Minimal parser to reconstruct the model and datasets similarly to run.py,
    sufficient for LatentMeanRA visualization.
    """
    p = argparse.ArgumentParser(description='LatentMeanRA Visualization')

    # Basic
    p.add_argument('--task_name', type=str, default='long_term_forecast')
    p.add_argument('--model', type=str, default='LatentMeanRA')
    p.add_argument('--model_id', type=str, default='viz_lmra')

    # Data
    p.add_argument('--data', type=str, required=True)
    p.add_argument('--root_path', type=str, required=True)
    p.add_argument('--data_path', type=str, required=True)
    p.add_argument('--features', type=str, default='M')
    p.add_argument('--target', type=str, default='OT')
    p.add_argument('--freq', type=str, default='h')
    p.add_argument('--embed', type=str, default='timeF')

    # Window
    p.add_argument('--seq_len', type=int, required=True)
    p.add_argument('--label_len', type=int, required=True)
    p.add_argument('--pred_len', type=int, required=True)

    # Channels
    p.add_argument('--enc_in', type=int, required=True)
    p.add_argument('--dec_in', type=int, required=True)
    p.add_argument('--c_out', type=int, required=True)

    # LatentMeanRA specific
    p.add_argument('--hidden_dim', type=int, required=True)
    p.add_argument('--topk', type=int, default=20)
    p.add_argument('--alpha', type=float, default=0.5)
    p.add_argument('--ckpt_path', type=str, required=True)

    # Device
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--use_gpu', type=bool, default=True)
    p.add_argument('--use_multi_gpu', action='store_true', default=False)
    p.add_argument('--devices', type=str, default='0,1,2,3')

    # Logging
    p.add_argument('--log_root', type=str, default='./logs')
    p.add_argument('--log_dir', type=str, default='')

    # Viz options
    p.add_argument('--viz_split', type=str, default='test', choices=['train','valid','test'])
    p.add_argument('--tsne_max_points', type=int, default=2000)
    p.add_argument('--samples', type=int, default=10)
    p.add_argument('--random_seed', type=int, default=0)

    # Data loader & evaluation compatibility (align with run.py expectations)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--num_workers', type=int, default=10)
    p.add_argument('--inverse', action='store_true', default=False)
    p.add_argument('--use_amp', action='store_true', default=False)
    p.add_argument('--des', type=str, default='viz')
    p.add_argument('--seed', type=int, default=0)

    # Data augmentation flags (align with run.py to satisfy data_loader expectations)
    p.add_argument('--augmentation_ratio', type=int, default=0)
    p.add_argument('--jitter', action='store_true', default=False)
    p.add_argument('--scaling', action='store_true', default=False)
    p.add_argument('--permutation', action='store_true', default=False)
    p.add_argument('--randompermutation', action='store_true', default=False)
    p.add_argument('--magwarp', action='store_true', default=False)
    p.add_argument('--timewarp', action='store_true', default=False)
    p.add_argument('--windowslice', action='store_true', default=False)
    p.add_argument('--windowwarp', action='store_true', default=False)
    p.add_argument('--rotation', action='store_true', default=False)
    p.add_argument('--spawner', action='store_true', default=False)
    p.add_argument('--dtwwarp', action='store_true', default=False)
    p.add_argument('--shapedtwwarp', action='store_true', default=False)
    p.add_argument('--wdba', action='store_true', default=False)
    p.add_argument('--discdtw', action='store_true', default=False)
    p.add_argument('--discsdtw', action='store_true', default=False)
    p.add_argument('--extra_tag', type=str, default='')

    args = p.parse_args()
    _resolve_device(args)
    return args


def _ensure_dir(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def _get_backend(exp: Exp_Long_Term_Forecast):
    model = exp.model
    return model.module if hasattr(model, 'module') else model


def _get_split_dates(args, split: str) -> pd.Series:
    """
    Reconstruct datetime index for a split by following Dataset_Custom slicing.
    Only supports args.data == 'custom' (current workflow). Returns a pd.Series
    of pandas.Timestamp with length equal to split length.
    """
    if getattr(args, 'data', None) != 'custom':
        return pd.Series([], dtype='datetime64[ns]')
    csv_path = os.path.join(args.root_path, args.data_path)
    df_raw = pd.read_csv(csv_path)
    df_raw['date'] = pd.to_datetime(df_raw['date'])
    num_train = int(len(df_raw) * 0.7)
    num_test = int(len(df_raw) * 0.2)
    num_vali = len(df_raw) - num_train - num_test
    border1s = [0, num_train - args.seq_len, len(df_raw) - num_test - args.seq_len]
    border2s = [num_train, num_train + num_vali, len(df_raw)]
    type_map = {'train': 0, 'val': 1, 'valid': 1, 'test': 2}
    set_type = type_map[split]
    border1 = border1s[set_type]
    border2 = border2s[set_type]
    ser = df_raw['date'].iloc[border1:border2].reset_index(drop=True)
    return ser


def _compute_time_order_values_from_dates(dates: pd.Series) -> np.ndarray:
    N = len(dates)
    if N <= 1:
        return np.zeros(N, dtype=np.float32)
    ranks = np.arange(N, dtype=np.float32)
    return (ranks - ranks.min()) / (ranks.max() - ranks.min())


@torch.no_grad()
def compute_channel_embeddings(backend, split: str, channel: int = 0, batch: int = 4096) -> np.ndarray:
    """
    Compute embeddings for all windows in a split for a given channel using backend.encode.
    values: (N, L, C) -> encode -> (N, C, H) -> take channel -> (N, H)
    """
    vals = backend.kb_dict[split]['values']  # CPU tensor (N, L, C)
    N, L, C = vals.shape
    device = torch.device(next(backend.parameters()).device)
    # hidden_dim is required to preallocate
    H = int(getattr(backend, 'hidden_dim'))
    E = np.zeros((N, H), dtype=np.float32)
    for s in range(0, N, batch):
        e = min(N, s + batch)
        x = vals[s:e].to(device)
        h = backend.encode(x)  # (b, C, H)
        E[s:e, :] = h[:, channel, :].detach().cpu().numpy().astype(np.float32)
    return E


def fit_tsne(E_train_c0: np.ndarray, max_points: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Downsample E_train_c0 to at most max_points by random choice, then fit TSNE and return
    (Z_sub, idx_sub).
    """
    N = E_train_c0.shape[0]
    rng = np.random.RandomState(seed)
    if N > max_points:
        idx = rng.choice(N, size=max_points, replace=False)
    else:
        idx = np.arange(N)
    X = E_train_c0[idx]
    # Perplexity must be < n_samples; adapt for robustness
    perpl = max(5, min(30, max(5, len(X) - 1)))
    tsne = TSNE(n_components=2, perplexity=perpl, learning_rate='auto', init='pca', random_state=seed)
    Z = tsne.fit_transform(X)
    return Z, idx


def plot_tsne_base(Z_sub: np.ndarray, colors_sub: np.ndarray, out_png: str, title: str) -> None:
    plt.figure(figsize=(7, 6))
    sc = plt.scatter(Z_sub[:, 0], Z_sub[:, 1], s=5, c=colors_sub, cmap='viridis', alpha=0.8, edgecolors='none')
    cbar = plt.colorbar(sc)
    cbar.set_label('Chronological order (normalized)')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


def fit_tsne_with_neighbors(
    E_train_c0: np.ndarray,
    base_idx_sub: np.ndarray,
    neighbor_ids_valid: np.ndarray,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fit TSNE on the union of the downsampled subset and current sample's valid neighbor ids.
    Returns (Z_union, union_idx) where union_idx are original train indices.
    """
    if neighbor_ids_valid is None or len(neighbor_ids_valid) == 0:
        union_idx = base_idx_sub
    else:
        union_idx = np.unique(np.concatenate([base_idx_sub.astype(np.int64), neighbor_ids_valid.astype(np.int64)]))
    X = E_train_c0[union_idx]
    perpl = max(5, min(30, max(5, len(X) - 1)))
    tsne = TSNE(n_components=2, perplexity=perpl, learning_rate='auto', init='pca', random_state=seed)
    Z = tsne.fit_transform(X)
    return Z, union_idx


@torch.no_grad()
def visualize_sample(
    backend,
    mode: str,
    sample_idx: int,
    E_train_c0: np.ndarray,
    Z_train_sub: np.ndarray,
    idx_train_sub: np.ndarray,
    out_png: str,
    out_json: str,
    max_neighbors_plot: int = 6,
    *,
    args,
    split_dates_map: dict,
    split_ds_map: dict,
):
    device = torch.device(next(backend.parameters()).device)
    alpha = float(getattr(backend, 'alpha', 0.5))
    try:
        print(f"[Viz] visualize_sample start | mode={mode} sample_idx={int(sample_idx)} device={device}")
    except Exception:
        pass

    # Query embedding (channel 0)
    xq = backend.kb_dict[mode]['values'][sample_idx:sample_idx+1]  # (1, L, C)
    h_cur = backend.encode(xq.to(device))[:, 0, :].detach().cpu().numpy()[0]  # (H,)

    # Neighbor indices for channel 0
    nn_store = backend.retrieval_dict[mode]['nn_time_idx']  # (C, N_split, K)
    nbr_ids = nn_store[0, sample_idx, :].astype(int)
    valid_mask = nbr_ids >= 0
    nbr_ids_valid = nbr_ids[valid_mask]

    # Encode neighbors to compute mean (if any)
    if len(nbr_ids_valid) > 0:
        vals_tr = backend.kb_dict['train']['values'][nbr_ids_valid]  # (K', L, C)
        Hn = backend.encode(vals_tr.to(device))[:, 0, :].detach().cpu().numpy()  # (K', H)
        h_nbr_mean = Hn.mean(axis=0)
        h_in = alpha * h_nbr_mean + (1.0 - alpha) * h_cur
    else:
        Hn = np.zeros((0, h_cur.shape[0]), dtype=np.float32)
        h_nbr_mean = None
        h_in = h_cur.copy()

    # Per-sample TSNE: fit on union of base subset and current sample's neighbors
    Z_union, idx_union = fit_tsne_with_neighbors(
        E_train_c0=E_train_c0,
        base_idx_sub=idx_train_sub,
        neighbor_ids_valid=nbr_ids_valid,
        seed=args.random_seed,
    )

    # Map query/fused to TSNE plane by nearest neighbor in union set (approx)
    E_union = E_train_c0[idx_union]
    def _nn_xy_union(vec: np.ndarray) -> np.ndarray:
        d2 = ((E_union - vec) ** 2).sum(axis=1)
        j = int(np.argmin(d2))
        return Z_union[j]

    q_xy = _nn_xy_union(h_cur)
    f_xy = _nn_xy_union(h_in)

    # Determine neighbor positions in the union set (exact)
    id_to_pos_union = {int(i): pos for pos, i in enumerate(idx_union.tolist())}
    in_union = [i for i in nbr_ids_valid.tolist() if i in id_to_pos_union]
    nbr_xy_exact = None
    if len(in_union) > 0:
        pos_list = [id_to_pos_union[i] for i in in_union]
        nbr_xy_exact = Z_union[np.array(pos_list, dtype=int)]

    # Plot: TSNE; input windows; future windows; pred vs truth
    fig = plt.figure(figsize=(10, 12))
    gs = fig.add_gridspec(4, 1, height_ratios=[3, 2, 2, 2])

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.scatter(Z_union[:, 0], Z_union[:, 1], s=5, c='lightgray', alpha=0.5, edgecolors='none', label='Train (c0)')
    if nbr_xy_exact is not None and len(nbr_xy_exact) > 0:
        ax0.scatter(nbr_xy_exact[:, 0], nbr_xy_exact[:, 1], s=18, c='#1f77b4', alpha=0.9, label='Neighbors (in TSNE subset)')
    ax0.scatter([q_xy[0]], [q_xy[1]], s=40, c='red', marker='*', label='Query (approx)')
    ax0.scatter([f_xy[0]], [f_xy[1]], s=40, c='green', marker='D', label='Fused (approx)', alpha=0.5)
    ax0.set_title(f'TSNE (train c0, union) with sample {mode}[{sample_idx}] overlays')
    ax0.legend(loc='best', fontsize=8)

    # Bottom: raw sequences (query + up to max_neighbors_plot neighbors), z-score normalized per-series
    ax1 = fig.add_subplot(gs[1, 0])
    xq_raw = backend.kb_dict[mode]['values'][sample_idx, :, 0].detach().cpu().numpy()
    xq_mean = float(np.mean(xq_raw))
    xq_std = float(np.std(xq_raw) + 1e-8)
    ax1.plot((xq_raw - xq_mean) / xq_std, color='red', linewidth=1.5, label=f'Query {mode}[{sample_idx}]')
    # up to max_neighbors_plot
    plot_ids = nbr_ids_valid[:max_neighbors_plot]
    colors = plt.cm.tab10(np.linspace(0, 1, max(1, len(plot_ids))))
    # Prepare train dates for legend enrichment
    dates_train = split_dates_map.get('train')
    # If corpus is downsampled, we need a mapping from corpus id -> original window id
    kb_train = backend.kb_dict.get('train', {})
    _corpus_idx = kb_train.get('corpus_indices', None)
    _corpus_idx = np.asarray(_corpus_idx, dtype=np.int64) if _corpus_idx is not None else None
    for k, nid in enumerate(plot_ids.tolist()):
        ts = backend.kb_dict['train']['values'][int(nid), :, 0].detach().cpu().numpy()
        ts_mean = float(np.mean(ts))
        ts_std = float(np.std(ts) + 1e-8)
        # Build human-readable neighbor time (start of input window)
        if dates_train is not None and len(dates_train) > 0:
            # Map corpus index to original index if applicable
            if _corpus_idx is not None and 0 <= int(nid) < len(_corpus_idx):
                nstart = int(_corpus_idx[int(nid)])
            else:
                nstart = int(nid)
            nend = int(nstart + args.seq_len - 1)
            if 0 <= nstart < len(dates_train):
                nstart_dt = dates_train.iloc[nstart]
                nstart_str = nstart_dt.strftime('%Y-%m-%d %H:%M')
            else:
                nstart_str = str(nstart)
            if 0 <= nend < len(dates_train):
                nend_dt = dates_train.iloc[nend]
                nend_str = nend_dt.strftime('%Y-%m-%d %H:%M')
            else:
                nend_str = str(nend)
            legend_label = f'Nbr train[{int(nid)}] {nstart_str} ~ {nend_str}'
        else:
            legend_label = f'Nbr train[{int(nid)}]'
        ax1.plot((ts - ts_mean) / ts_std, color=colors[k], linewidth=1.0, alpha=0.9, label=legend_label)
    # Human-readable time window in subtitle
    try:
        # Derive human-readable time range from original dates (aligned with dataset slicing)
        dates = split_dates_map.get(mode)
        if dates is not None and len(dates) > 0:
            start_idx = int(sample_idx)
            end_idx = int(sample_idx + args.seq_len + args.pred_len - 1)
            start_idx = max(0, min(start_idx, len(dates) - 1))
            end_idx = max(0, min(end_idx, len(dates) - 1))
            q_str = f"Q: {dates.iloc[start_idx].strftime('%Y-%m-%d %H:%M')} ~ {dates.iloc[end_idx].strftime('%Y-%m-%d %H:%M')}"
        else:
            q_str = None
    except Exception:
        q_str = None
    if q_str:
        ax1.set_title(f'Raw sequences (channel 0, z-score) | {q_str}')
    else:
        ax1.set_title('Raw sequences (channel 0, z-score)')
    ax1.legend(loc='best', fontsize=7, ncol=2)
    ax1.grid(True, alpha=0.2)

    # Bottom: future windows (last pred_len), z-score normalized per-series
    ax2 = fig.add_subplot(gs[2, 0])
    # Query future
    ds_mode = split_ds_map.get(mode)
    if ds_mode is not None:
        _, _, seq_y_q, _, _ = ds_mode[int(sample_idx)]
        seq_y_q = np.asarray(seq_y_q)
        fut_q = seq_y_q[-int(args.pred_len):, 0]
        fq_mean = float(np.mean(fut_q))
        fq_std = float(np.std(fut_q) + 1e-8)
        ax2.plot((fut_q - fq_mean) / fq_std, color='red', linewidth=1.5, label=f'Future Q {mode}[{int(sample_idx)}]')

    # Neighbor futures
    plot_ids = nbr_ids_valid[:max_neighbors_plot]
    colors_f = plt.cm.tab10(np.linspace(0, 1, max(1, len(plot_ids))))
    dates_train = split_dates_map.get('train')
    kb_train = backend.kb_dict.get('train', {})
    _corpus_idx = kb_train.get('corpus_indices', None)
    _corpus_idx = np.asarray(_corpus_idx, dtype=np.int64) if _corpus_idx is not None else None
    ds_train = split_ds_map.get('train')
    for k, nid in enumerate(plot_ids.tolist()):
        # Map corpus id to original train index
        if _corpus_idx is not None and 0 <= int(nid) < len(_corpus_idx):
            nstart = int(_corpus_idx[int(nid)])
        else:
            nstart = int(nid)
        try:
            if ds_train is not None:
                _, _, seq_y_n, _, _ = ds_train[nstart]
                seq_y_n = np.asarray(seq_y_n)
                fut_n = seq_y_n[-int(args.pred_len):, 0]
                fn_mean = float(np.mean(fut_n))
                fn_std = float(np.std(fut_n) + 1e-8)
                # Legend with future human-readable time
                if dates_train is not None and len(dates_train) > 0:
                    fs = int(nstart + args.seq_len)
                    fe = int(nstart + args.seq_len + args.pred_len - 1)
                    if 0 <= fs < len(dates_train):
                        fs_dt = dates_train.iloc[fs]
                        fs_str = fs_dt.strftime('%Y-%m-%d %H:%M')
                    else:
                        fs_str = str(fs)
                    if 0 <= fe < len(dates_train):
                        fe_dt = dates_train.iloc[fe]
                        fe_str = fe_dt.strftime('%Y-%m-%d %H:%M')
                    else:
                        fe_str = str(fe)
                    legend_label_f = f'NbrF train[{int(nid)}] {fs_str} ~ {fe_str}'
                else:
                    legend_label_f = f'NbrF train[{int(nid)}]'
                ax2.plot((fut_n - fn_mean) / fn_std, color=colors_f[k], linewidth=1.0, alpha=0.9, label=legend_label_f)
        except Exception as e:
            try:
                print(f"[Viz] future(neighbor idx={int(nid)}) extraction failed: {e}")
            except Exception:
                pass
            continue
    # Subtitle for query future time range
    dates = split_dates_map.get(mode)
    if dates is not None and len(dates) > 0:
        fs = int(sample_idx + args.seq_len)
        fe = int(sample_idx + args.seq_len + args.pred_len - 1)
        fs = max(0, min(fs, len(dates) - 1))
        fe = max(0, min(fe, len(dates) - 1))
        f_str = f"Future: {dates.iloc[fs].strftime('%Y-%m-%d %H:%M')} ~ {dates.iloc[fe].strftime('%Y-%m-%d %H:%M')}"
    else:
        f_str = None
    if f_str:
        ax2.set_title(f'Future windows (channel 0, z-score) | {f_str}')
    else:
        ax2.set_title('Future windows (channel 0, z-score)')
    ax2.legend(loc='best', fontsize=7, ncol=2)
    ax2.grid(True, alpha=0.2)

    # Fourth row: fused prediction vs ground truth future (channel 0)
    ax3 = fig.add_subplot(gs[3, 0])
    fut_q = None
    fq_mean = 0.0
    fq_std = 1.0
    ds_mode = split_ds_map.get(mode)
    if ds_mode is not None:
        _, _, seq_y_q, _, _ = ds_mode[int(sample_idx)]
        seq_y_q = np.asarray(seq_y_q)
        fut_q = seq_y_q[-int(args.pred_len):, 0]
        fq_mean = float(np.mean(fut_q))
        fq_std = float(np.std(fut_q) + 1e-8)
        ax3.plot((fut_q - fq_mean) / fq_std, color='black', linewidth=1.5, label='Truth (future)')
        
    # Compute prediction by calling model's forecast to match retrieval-fusion behavior
    y_hat_np = None
    xq_tensor = backend.kb_dict[mode]['values'][sample_idx:sample_idx+1].to(device).float()  # (1, L, C)
    try:
        idx_tensor = torch.tensor([int(sample_idx)], dtype=torch.long, device=device)
        if hasattr(backend, 'forecast') and callable(getattr(backend, 'forecast')):
            y_hat = backend.forecast(xq_tensor, idx_tensor, mode)  # (1, pred_len, C)
        else:
            # Fallback to forward with retrieval-model signature
            y_hat = backend(xq_tensor, idx_tensor, mode=mode)
        y_hat_np = y_hat.detach().cpu().numpy()[0, :, 0]
        try:
            print(f"[Viz] forecast success | y_hat shape={tuple(y_hat.shape)}")
        except Exception:
            pass
    except Exception as e:
        try:
            print(f"[Viz][WARN] forecast failed: {e}")
        except Exception:
            pass

    if y_hat_np is not None and len(y_hat_np) > 0:
        if fut_q is not None:
            ax3.plot((y_hat_np - fq_mean) / fq_std, color='red', linewidth=1.4, label='Pred (fused)')
            err = (y_hat_np - fut_q)
            ax3.plot(err / (fq_std if fq_std != 0.0 else 1.0), color='orange', linewidth=1.0, alpha=0.9, label='Error (pred - truth)')
        else:
            yp_mean = float(np.mean(y_hat_np))
            yp_std = float(np.std(y_hat_np) + 1e-8)
            ax3.plot((y_hat_np - yp_mean) / yp_std, color='red', linewidth=1.4, label='Pred (fused)')
    # Title with future time range
    try:
        dates = split_dates_map.get(mode)
        if dates is not None and len(dates) > 0:
            fs = int(sample_idx + args.seq_len)
            fe = int(sample_idx + args.seq_len + args.pred_len - 1)
            fs = max(0, min(fs, len(dates) - 1))
            fe = max(0, min(fe, len(dates) - 1))
            pt_str = f"{dates.iloc[fs].strftime('%Y-%m-%d %H:%M')} ~ {dates.iloc[fe].strftime('%Y-%m-%d %H:%M')}"
        else:
            pt_str = None
    except Exception:
        pt_str = None
    if pt_str:
        ax3.set_title(f'Pred vs Truth (channel 0, z-score by truth) | {pt_str}')
    else:
        ax3.set_title('Pred vs Truth (channel 0, z-score by truth)')
    ax3.legend(loc='best', fontsize=7, ncol=2)
    ax3.grid(True, alpha=0.2)

    plt.tight_layout()
    _ensure_dir(os.path.dirname(out_png))
    plt.savefig(out_png, dpi=150)
    plt.close(fig)

    # Save metadata for auditing
    # Augment JSON metadata with human-readable dates
    meta = {
        'mode': mode,
        'sample_idx': int(sample_idx),
        'alpha': alpha,
        'neighbors_all': [int(x) for x in nbr_ids.tolist()],
        'neighbors_valid': [int(x) for x in nbr_ids_valid.tolist()],
        'query_time_pair': tuple(map(list, backend._split_time_pairs[mode][sample_idx])),
        'neighbor_time_pairs': [tuple(map(list, backend._split_time_pairs['train'][int(i)])) for i in nbr_ids_valid.tolist()],
        'tsne_subset_size': int(Z_train_sub.shape[0]),
    }
    # Add formatted datetime strings if available
    try:
        dates = split_dates_map.get(mode)
        if dates is not None and len(dates) > 0:
            qs = int(sample_idx)
            qe = int(sample_idx + args.seq_len + args.pred_len - 1)
            qs = max(0, min(qs, len(dates) - 1))
            qe = max(0, min(qe, len(dates) - 1))
            meta['query_time_human'] = [dates.iloc[qs].strftime('%Y-%m-%d %H:%M'), dates.iloc[qe].strftime('%Y-%m-%d %H:%M')]
        train_dates = split_dates_map.get('train')
        if train_dates is not None and len(train_dates) > 0:
            nbr_human = []
            for i in nbr_ids_valid.tolist():
                # Map corpus index to original index if applicable
                if _corpus_idx is not None and 0 <= int(i) < len(_corpus_idx):
                    ns = int(_corpus_idx[int(i)])
                else:
                    ns = int(i)
                ne = int(ns + args.seq_len - 1)
                if 0 <= ns < len(train_dates):
                    s_str = train_dates.iloc[ns].strftime('%Y-%m-%d %H:%M')
                else:
                    s_str = str(ns)
                if 0 <= ne < len(train_dates):
                    e_str = train_dates.iloc[ne].strftime('%Y-%m-%d %H:%M')
                else:
                    e_str = str(ne)
                nbr_human.append([s_str, e_str])
            meta['neighbor_times_human'] = nbr_human
    except Exception:
        pass
    _ensure_dir(os.path.dirname(out_json))
    with open(out_json, 'w') as f:
        json.dump(meta, f, indent=2)


def main():
    args = _build_args()

    # Build experiment to initialize model and datasets, including LatentMeanRA.prepare_dataset
    exp = Exp_Long_Term_Forecast(args)
    backend = _get_backend(exp)
    # Datasets for fetching future windows per split
    split_ds_map = {
        'train': getattr(exp, 'train_data', None),
        'valid': getattr(exp, 'vali_data', None),
        'val': getattr(exp, 'vali_data', None),
        'test': getattr(exp, 'test_data', None),
    }

    # Compute train embeddings for channel 0
    print('[Viz] Computing train embeddings (channel 0)...')
    E_train_c0 = compute_channel_embeddings(backend, split='train', channel=0, batch=4096)
    # Reconstruct original dates for splits
    dates_train = _get_split_dates(args, 'train')
    dates_valid = _get_split_dates(args, 'valid')
    dates_test = _get_split_dates(args, 'test')
    split_dates_map = {'train': dates_train, 'valid': dates_valid, 'test': dates_test, 'val': dates_valid}
    # Compute normalized chronological values for coloring using real dates
    time_vals_train = _compute_time_order_values_from_dates(dates_train)

    # TSNE on random subset of size <= tsne_max_points
    print(f'[Viz] Running TSNE on {args.tsne_max_points} downsampled points...')
    Z_sub, idx_sub = fit_tsne(E_train_c0, max_points=args.tsne_max_points, seed=args.random_seed)
    # Map corpus indices back to original window indices for coloring if train KB is downsampled
    kb_train = backend.kb_dict.get('train', {})
    _corpus_idx = kb_train.get('corpus_indices', None)
    if _corpus_idx is not None and len(_corpus_idx) > 0:
        _corpus_idx = np.asarray(_corpus_idx, dtype=np.int64)
        colors_sub = time_vals_train[_corpus_idx[idx_sub]]
    else:
        colors_sub = time_vals_train[idx_sub]

    # Save base TSNE plot
    viz_root = args.log_dir if getattr(args, 'log_dir', '') else os.path.join(args.log_root, args.model_id)
    out_dir_tsne = os.path.join(viz_root, 'viz', 'tsne')
    _ensure_dir(out_dir_tsne)
    out_tsne_png = os.path.join(out_dir_tsne, 'tsne_train_c0.png')
    plot_tsne_base(Z_sub, colors_sub, out_tsne_png, title='Train embeddings (c0) – TSNE colored by time (downsampled)')
    print(f'[Viz] TSNE base saved to: {out_tsne_png}')

    # Sample N examples from the selected split
    mode = args.viz_split
    N_split = backend.kb_dict[mode]['values'].shape[0]
    rng = np.random.RandomState(args.random_seed)
    sample_count = min(args.samples, N_split)
    sample_indices = rng.choice(N_split, size=sample_count, replace=False)

    out_dir_samples = os.path.join(viz_root, 'viz', 'samples')
    _ensure_dir(out_dir_samples)

    print(f'[Viz] Visualizing {sample_count} samples from split={mode}...')
    for si in sample_indices.tolist():
        out_png = os.path.join(out_dir_samples, f'sample_{mode}_{int(si)}.png')
        out_json = os.path.join(out_dir_samples, f'sample_{mode}_{int(si)}.json')
        visualize_sample(
            backend=backend,
            mode=mode,
            sample_idx=int(si),
            E_train_c0=E_train_c0,
            Z_train_sub=Z_sub,
            idx_train_sub=idx_sub,
            out_png=out_png,
            out_json=out_json,
            max_neighbors_plot=6,
            args=args,
            split_dates_map=split_dates_map,
            split_ds_map=split_ds_map,
        )
        print(f'[Viz] Saved: {out_png}')

    print('[Viz] Done.')


if __name__ == '__main__':
    main()


