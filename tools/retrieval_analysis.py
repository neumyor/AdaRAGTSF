#!/usr/bin/env python3
"""
Lightweight retrieval analysis script for RAFLib.

Features:
- Shares data and retrieval CLI flags with run.py
- Loads datasets via data_provider.data_factory.data_provider
- Dynamically loads specified model as encoder
- Builds RetrievalBuilder and (optionally) FAISS indices
- Analyzes precomputed top-k neighbors: compares input and future shapes after z-score, computes MSEs, reports retrieval effectiveness

Usage (example):
  python tools/retrieval_analysis.py --data ETTh1 --root_path ./data/ETT/ --data_path ETTh1.csv --model FutureFusionRA --seq_len 96 --pred_len 96 --enc_in 7 --retrieval_cache_dir ./cache/retrieval --topk 5

"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

import sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Project imports (assumes executed from repo root)
from data_provider.data_factory import data_provider
from retrieval.retrieval_builder import RetrievalBuilder
from utils.tools import load_model_from_checkpoint

# fix the random seed for reproducibility
torch.manual_seed(0)
np.random.seed(0)
import random
random.seed(0)


def zscore_np(x: np.ndarray, axis: int = -1, eps: float = 1e-6) -> np.ndarray:
    mu = x.mean(axis=axis, keepdims=True)
    sd = x.std(axis=axis, keepdims=True)
    sd = np.clip(sd, eps, None)
    return ((x - mu) / sd).astype(np.float32)


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(((a - b) ** 2).mean())


def parse_args():
    parser = argparse.ArgumentParser(description='Retrieval analysis for RAFLib')
    # Minimal dataset/model args (subset from run.py)
    parser.add_argument('--data', type=str, required=True)
    parser.add_argument('--root_path', type=str, default='./data/ETT/')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--seq_len', type=int, default=96)
    parser.add_argument('--pred_len', type=int, default=96)
    parser.add_argument('--enc_in', type=int, default=7)
    parser.add_argument('--hidden_dim', type=int, default=128, help='backbone hidden dimension (H)')
    parser.add_argument('--ckpt_path', type=str, default='', help='path to backbone checkpoint (preferred)')
    parser.add_argument('--channel_limit', type=int, default=-1, help='If >0, limit number of input channels loaded from dataset')

    # Retrieval options
    parser.add_argument('--topk', type=int, default=5)
    parser.add_argument('--kb_stride', type=int, default=4)
    parser.add_argument('--retrieval_cache_dir', type=str, default='./cache/retrieval')
    parser.add_argument('--normalize_embeddings', action='store_true')

    # runtime
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--no_build', action='store_true', help='If set, skip building FAISS indices and use cached artifacts')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--viz_root', type=str, default='logs/retrieval_seq_len_analysis',
                        help='root directory to store visualization outputs organized by seq_len and split')
    return parser.parse_args()


def load_model_module(ckpt_path, seq_len: int | None = None, hidden_dim: int | None = None) -> Any:
    """
    Load a model from checkpoint. If ckpt_path is falsy (None or empty string),
    return an Identity encoder module that uses the raw input sequence as the
    embedding. The IdentityEncoder returns the input tensor unchanged (expected
    shape: (batch, C, L)) so the resulting embedding dim H == L.

    We check that the provided hidden_dim (if any) matches seq_len / input L to
    avoid silent shape mismatches when downstream code expects a specific
    embedding size.
    """
    # If no checkpoint provided, return an identity encoder module
    if not ckpt_path or ckpt_path.strip() == '':
        class IdentityEncoder(nn.Module):
            def __init__(self, seq_len: int | None, hidden_dim: int | None):
                super().__init__()
                # store expectations for later checks
                self.seq_len = int(seq_len) if seq_len is not None else None
                self.hidden_dim = int(hidden_dim) if hidden_dim is not None else None

            def encode(self, x: torch.Tensor) -> torch.Tensor:
                # Expect input x shape: (batch, C, L)
                if not isinstance(x, torch.Tensor):
                    x = torch.as_tensor(x)
                L = x.shape[-1]
                # If hidden_dim is provided, ensure it matches the temporal length
                if self.hidden_dim is not None and self.hidden_dim != L:
                    raise ValueError(
                        f'IdentityEncoder expected hidden_dim == seq_len (embedding dim), '
                        f'but hidden_dim={self.hidden_dim} and input length L={L}. '
                        'Set hidden_dim==seq_len when using identity encoder or provide a checkpoint.'
                    )
                # Return input as embedding: shape (batch, C, H) where H == L
                return x.float()
        print('No checkpoint path provided, using IdentityEncoder as model.')
        return IdentityEncoder(seq_len, hidden_dim)

    # otherwise load from checkpoint (existing behavior)
    model_loaded, meta = load_model_from_checkpoint(ckpt_path, device=torch.device('cpu'))
    return model_loaded
        

def build_rb_config_from_args(args) -> Dict[str, Any]:
    rb_config = {
        'seq_len': int(args.seq_len),
        'pred_len': int(args.pred_len),
        'channels': int(args.enc_in),
        'hidden_dim': int(getattr(args, 'hidden_dim', 128)),
        'topk': int(args.topk),
        'kb_stride': int(args.kb_stride),
        'retriever_index_params': {'index': 'flat'},
        'normalize_embeddings': bool(args.normalize_embeddings),
        'normalize_eps': float(getattr(args, 'normalize_eps', 1e-6)),
        'max_encode_batch': int(getattr(args, 'max_encode_batch', 2048)),
        'device': torch.device(args.device),
        'cache_dir': str(args.retrieval_cache_dir),
    }
    # Default retrieval backend: flat index
    return rb_config


def analyze_topk(rb: RetrievalBuilder, split: str = 'valid', top_k: int = 5, verbose: bool = False,
                viz_root: str = 'logs/retrieval_seq_len_analysis') -> Dict[str, Any]:
    kb = rb.kb_dict
    retr = rb.retrieval_dict
    assert kb is not None and retr is not None, 'RetrievalBuilder must be prepared with kb_dict and retrieval_dict'

    # Values and futures for the split
    split_vals: torch.Tensor = kb[split]['values']  # (N_split, L, C)
    split_futs: torch.Tensor = kb[split]['futures']  # (N_split, P, C)
    train_vals: torch.Tensor = kb['train']['values']  # (N_corpus, L, C)
    train_futs: torch.Tensor = kb['train']['futures']  # (N_corpus, P, C)

    nn_idx = retr[split]['nn_time_idx']  # (C, N_split, K)
    C = int(nn_idx.shape[0])
    N = int(nn_idx.shape[1])
    K = int(nn_idx.shape[2])

    # Move tensors to CPU numpy for analysis
    split_vals_np = split_vals.cpu().numpy()  # (N,L,C)
    split_futs_np = split_futs.cpu().numpy()  # (N,P,C)
    train_vals_np = train_vals.cpu().numpy()
    train_futs_np = train_futs.cpu().numpy()

    # Results accumulation (per-sample per-channel and aggregated stats)
    per_sample_input_mse = np.zeros((N, C), dtype=np.float32)
    per_sample_future_mse = np.zeros((N, C), dtype=np.float32)
    best_future_mse = np.zeros((N, C), dtype=np.float32)

    # Additional requested statistics (aggregated per-sample across channels)
    history_mse_all = np.full((N,), np.nan, dtype=np.float32)
    history_mae_all = np.full((N,), np.nan, dtype=np.float32)
    history_mse_top3 = np.full((N,), np.nan, dtype=np.float32)
    history_mae_top3 = np.full((N,), np.nan, dtype=np.float32)

    future_mse_all = np.full((N,), np.nan, dtype=np.float32)
    future_mae_all = np.full((N,), np.nan, dtype=np.float32)
    future_mse_top3 = np.full((N,), np.nan, dtype=np.float32)
    future_mae_top3 = np.full((N,), np.nan, dtype=np.float32)

    # Global baseline: MSE to mean future of train corpus (after zscore normalization per sequence)
    train_futs_z = zscore_np(train_futs_np, axis=1)  # (N_corpus, P, C)
    global_mean_fut = train_futs_z.mean(axis=0)  # (P, C)

    baseline_mse = np.zeros((N, C), dtype=np.float32)

    for i in range(N):
        for c in range(C):
            q_input = split_vals_np[i, :, c]  # (L,)
            q_fut = split_futs_np[i, :, c]  # (P,)

            # neighbors indices (may contain -1)
            nbr_idx = nn_idx[c, i, :]
            nbr_idx = nbr_idx[nbr_idx >= 0]
            if nbr_idx.size == 0:
                per_sample_input_mse[i, c] = np.nan
                per_sample_future_mse[i, c] = np.nan
                best_future_mse[i, c] = np.nan
                baseline_mse[i, c] = np.nan
                continue

            nbr_inputs = train_vals_np[nbr_idx, :, c]  # (k, L)
            nbr_futs = train_futs_np[nbr_idx, :, c]  # (k, P)

            # zscore per-sequence
            q_input_z = zscore_np(q_input, axis=0)
            nbr_inputs_z = zscore_np(nbr_inputs, axis=1)
            # compare query to each neighbor, take mean over K
            mse_inputs = np.mean(np.square(nbr_inputs_z - q_input_z), axis=(1,))  # (k,)
            per_sample_input_mse[i, c] = float(mse_inputs.mean())

            # futures
            q_fut_z = zscore_np(q_fut, axis=0)
            nbr_futs_z = zscore_np(nbr_futs, axis=1)
            mse_futs = np.mean(np.square(nbr_futs_z - q_fut_z), axis=(1,))  # (k,)
            per_sample_future_mse[i, c] = float(mse_futs.mean())
            best_future_mse[i, c] = float(mse_futs.min())

            # baseline: compare q_fut to global_mean_fut for this channel
            gm = global_mean_fut[:, c]
            baseline_mse[i, c] = float(np.mean((zscore_np(q_fut, axis=0) - gm) ** 2))

        # Aggregate history/future errors across channels for sample i
        hist_mse_per_channel = []
        hist_mae_per_channel = []
        hist_mse_top3_ch = []
        hist_mae_top3_ch = []

        fut_mse_per_channel = []
        fut_mae_per_channel = []
        fut_mse_top3_ch = []
        fut_mae_top3_ch = []

        for c in range(C):
            q_input = split_vals_np[i, :, c]
            q_fut = split_futs_np[i, :, c]
            nbr_idx = nn_idx[c, i, :]
            nbr_idx = nbr_idx[nbr_idx >= 0]
            if nbr_idx.size == 0:
                continue

            nbr_inputs = train_vals_np[nbr_idx, :, c]  # (k, L)
            nbr_futs = train_futs_np[nbr_idx, :, c]  # (k, P)

            q_input_z = zscore_np(q_input, axis=0)
            nbr_inputs_z = zscore_np(nbr_inputs, axis=1)
            mse_inputs = np.mean((nbr_inputs_z - q_input_z) ** 2, axis=1)  # (k,)
            mae_inputs = np.mean(np.abs(nbr_inputs_z - q_input_z), axis=1)
            hist_mse_per_channel.append(mse_inputs.mean())
            hist_mae_per_channel.append(mae_inputs.mean())

            topk_k = min(3, mse_inputs.size)
            if topk_k > 0:
                idx_top = np.argsort(mse_inputs)[:topk_k]
                hist_mse_top3_ch.append(mse_inputs[idx_top].mean())
                hist_mae_top3_ch.append(mae_inputs[idx_top].mean())

            q_fut_z = zscore_np(q_fut, axis=0)
            nbr_futs_z = zscore_np(nbr_futs, axis=1)
            mse_futs = np.mean((nbr_futs_z - q_fut_z) ** 2, axis=1)
            mae_futs = np.mean(np.abs(nbr_futs_z - q_fut_z), axis=1)
            fut_mse_per_channel.append(mse_futs.mean())
            fut_mae_per_channel.append(mae_futs.mean())
            if topk_k > 0:
                fut_mse_top3_ch.append(mse_futs[idx_top].mean())
                fut_mae_top3_ch.append(mae_futs[idx_top].mean())

        if len(hist_mse_per_channel) > 0:
            history_mse_all[i] = float(np.mean(hist_mse_per_channel))
            history_mae_all[i] = float(np.mean(hist_mae_per_channel))
        if len(hist_mse_top3_ch) > 0:
            history_mse_top3[i] = float(np.mean(hist_mse_top3_ch))
            history_mae_top3[i] = float(np.mean(hist_mae_top3_ch))
        if len(fut_mse_per_channel) > 0:
            future_mse_all[i] = float(np.mean(fut_mse_per_channel))
            future_mae_all[i] = float(np.mean(fut_mae_per_channel))
        if len(fut_mse_top3_ch) > 0:
            future_mse_top3[i] = float(np.mean(fut_mse_top3_ch))
            future_mae_top3[i] = float(np.mean(fut_mae_top3_ch))

    # Retrieval effectiveness: proportion where best neighbor future mse < baseline
    valid_mask = ~np.isnan(best_future_mse)
    better_than_baseline = (best_future_mse < baseline_mse)
    prop_better = np.sum(better_than_baseline & valid_mask) / max(1, np.sum(valid_mask))

    # Correlation: which sample-level input stats correlate with improvement
    input_mean = split_vals_np.mean(axis=1)  # (N,C)
    input_std = split_vals_np.std(axis=1)  # (N,C)
    last_delta = split_vals_np[:, -1, :] - split_vals_np[:, -2, :]

    # For each channel, compute average stats for good vs bad samples
    channel_reports = {}
    for c in range(C):
        mask_valid = ~np.isnan(per_sample_future_mse[:, c])
        if mask_valid.sum() == 0:
            continue
        good = better_than_baseline[:, c] & mask_valid
        bad = (~better_than_baseline[:, c]) & mask_valid
        def safe_mean(x):
            return float(x[mask_valid].mean()) if mask_valid.sum() > 0 else float('nan')
        report = {
            'prop_better': float(np.sum(good) / max(1, np.sum(mask_valid))),
            'input_mean_good': float(input_mean[good, c].mean()) if np.sum(good) > 0 else float('nan'),
            'input_mean_bad': float(input_mean[bad, c].mean()) if np.sum(bad) > 0 else float('nan'),
            'input_std_good': float(input_std[good, c].mean()) if np.sum(good) > 0 else float('nan'),
            'input_std_bad': float(input_std[bad, c].mean()) if np.sum(bad) > 0 else float('nan'),
            'last_delta_good': float(last_delta[good, c].mean()) if np.sum(good) > 0 else float('nan'),
            'last_delta_bad': float(last_delta[bad, c].mean()) if np.sum(bad) > 0 else float('nan'),
            'count_good': int(np.sum(good)),
            'count_bad': int(np.sum(bad)),
        }
        channel_reports[f'channel_{c}'] = report

    # --- Now compute selection for A/B/C/D categories based on aggregated history/future MSE (all neighbors)
    hist_valid_mask = ~np.isnan(history_mse_all)
    fut_valid_mask = ~np.isnan(future_mse_all)
    valid_both = hist_valid_mask & fut_valid_mask
    hist_vals = history_mse_all[valid_both]
    fut_vals = future_mse_all[valid_both]

    if hist_vals.size > 0 and fut_vals.size > 0:
        h80 = float(np.percentile(hist_vals, 80))
        h20 = float(np.percentile(hist_vals, 20))
        f80 = float(np.percentile(fut_vals, 80))
        f20 = float(np.percentile(fut_vals, 20))
    else:
        h80 = h20 = f80 = f20 = float('nan')

    idx_all = np.arange(N)
    # define categories
    A_idx = idx_all[(history_mse_all > h80) & (future_mse_all < f20) & valid_both]
    B_idx = idx_all[(history_mse_all > h80) & (future_mse_all > f80) & valid_both]
    C_idx = idx_all[(history_mse_all < h20) & (future_mse_all < f20) & valid_both]
    D_idx = idx_all[(history_mse_all < h20) & (future_mse_all > f80) & valid_both]

    # cap number of examples per category
    max_examples = 5
    A_sel = list(A_idx[:max_examples])
    B_sel = list(B_idx[:max_examples])
    C_sel = list(C_idx[:max_examples])
    D_sel = list(D_idx[:max_examples])

    # Save visualizations under viz_root/seq_len_<seq_len>/<split>/
    seq_len = int(rb.config.get('seq_len', getattr(rb, 'seq_len', 0)))
    out_dir = os.path.join(viz_root, f'seq_len_{seq_len}', split)
    os.makedirs(out_dir, exist_ok=True)

    def plot_sample(i, kind_label):
        # plot mean-over-channels history and future for query and top-3 neighbors
        # use z-scored sequences along the time axis (axis=0 for shape (L,C))
        q_hist = zscore_np(split_vals_np[i], axis=0).mean(axis=1)  # (L,)
        q_fut = zscore_np(split_futs_np[i], axis=0).mean(axis=1)  # (P,)
        # neighbors (top-3 by history mse)
        neigh_idx = []
        for c in range(C):
            nbr_idx = nn_idx[c, i, :]
            nbr_idx = nbr_idx[nbr_idx >= 0]
            if nbr_idx.size > 0:
                # compute history mse for ranking
                nbr_inputs = train_vals_np[nbr_idx, :, c]
                q_input_z = zscore_np(split_vals_np[i, :, c], axis=0)
                nbr_inputs_z = zscore_np(nbr_inputs, axis=1)
                mse_inputs = np.mean((nbr_inputs_z - q_input_z) ** 2, axis=1)
                sorted_idx = np.argsort(mse_inputs)
                for k in sorted_idx[:3]:
                    neigh_idx.append(nbr_idx[int(k)])
        neigh_idx = list(dict.fromkeys(neigh_idx))[:3]

        # Compute encoded embedding for the query (will be plotted in a 3rd subplot)
        enc_mean = None
        enc_per_channel = None
        # build a tensor for the single query: (L, C) -> (1, C, L)
        x = torch.as_tensor(split_vals_np[int(i)], dtype=torch.float32)
        x_q = x.permute(1, 0).unsqueeze(0).contiguous()
        # move to model device if possible
        model = getattr(rb, 'model', None)
        if model is not None:
            # Follow RetrievalBuilder convention: prefer model.device, then rb.device
            target_dev = getattr(model, 'device', None)
            if target_dev is None:
                target_dev = getattr(rb, 'device', rb.config.get('device', torch.device('cpu')))
            # move input to target device
            x_q = x_q.to(target_dev)
            model = model.to(target_dev)
            with torch.no_grad():
                Q_out = model.encode(x_q)
            if isinstance(Q_out, torch.Tensor):
                Q_np = Q_out.detach().cpu().numpy().astype(np.float32)
            else:
                Q_np = np.asarray(Q_out, dtype=np.float32)
            # Q_np expected shape: (1, C, H)
            if Q_np.ndim == 3:
                enc_per_channel = Q_np[0]  # (C, H)
                # apply same normalization convention as RetrievalBuilder: z-score across embedding dim
                if getattr(rb, 'normalize_embeddings', False):
                    enc_per_channel = zscore_np(enc_per_channel, axis=1, eps=getattr(rb, 'normalize_eps', 1e-6))
                enc_mean = enc_per_channel.mean(axis=0)

        plt.figure(figsize=(12, 4))
        plt.subplot(1, 3, 1)
        plt.plot(q_hist, label='query_hist_z', color='black', linewidth=2)
        for j, nid in enumerate(neigh_idx):
            neigh_hist = zscore_np(train_vals_np[nid], axis=0).mean(axis=1)
            plt.plot(neigh_hist, label=f'nbr{j+1}_hist_z', linestyle='--')
        hist_mse_val = history_mse_all[i] if not np.isnan(history_mse_all[i]) else float('nan')
        plt.title(f'sample_{i} {kind_label} history (mse:{hist_mse_val:.6f})')
        plt.legend()

        plt.subplot(1, 3, 2)
        plt.plot(q_fut, label='query_fut_z', color='black', linewidth=2)
        for j, nid in enumerate(neigh_idx):
            neigh_fut = zscore_np(train_futs_np[nid], axis=0).mean(axis=1)
            plt.plot(neigh_fut, label=f'nbr{j+1}_fut_z', linestyle='--')
        fut_mse_val = future_mse_all[i] if not np.isnan(future_mse_all[i]) else float('nan')
        plt.title(f'sample_{i} {kind_label} future (mse:{fut_mse_val:.6f})')
        plt.legend()

        # 3rd subplot: encoded embedding values (x-axis: embedding dimension, y-axis: value)
        plt.subplot(1, 3, 3)
        if enc_mean is not None:
            plt.plot(enc_mean, label='query_enc_mean', color='purple', linewidth=2)
            # if number of channels is small, overlay per-channel embeddings lightly
            try:
                C_local = enc_per_channel.shape[0]
            except Exception:
                C_local = 0
            if C_local > 0 and C_local <= 8:
                for ch in range(C_local):
                    plt.plot(enc_per_channel[ch], linestyle='--', alpha=0.4, label=f'chan{ch}_enc')
            plt.title(f'sample_{i} {kind_label} encoded (mean over channels)')
            plt.legend(fontsize='small')
        else:
            plt.text(0.5, 0.5, 'encode unavailable', horizontalalignment='center', verticalalignment='center')
            plt.title(f'sample_{i} {kind_label} encoded')

        out_path = os.path.join(out_dir, f'sample_{i}_{kind_label}.png')
        plt.tight_layout()
        plt.savefig(out_path)
        plt.close()
        return out_path

    sample_plots = {'A': [], 'B': [], 'C': [], 'D': []}
    for i in A_sel:
        sample_plots['A'].append(plot_sample(int(i), 'A'))
    for i in B_sel:
        sample_plots['B'].append(plot_sample(int(i), 'B'))
    for i in C_sel:
        sample_plots['C'].append(plot_sample(int(i), 'C'))
    for i in D_sel:
        sample_plots['D'].append(plot_sample(int(i), 'D'))

    # t-SNE on history embeddings (z-scored history flattened)
    hist_z = zscore_np(split_vals_np, axis=1)  # (N,L,C)
    features = hist_z.reshape((N, -1))
    # optionally reduce dimension with PCA for speed
    dim = features.shape[1]
    if dim > 50:
        pca = PCA(n_components=min(50, dim-1))
        features_reduced = pca.fit_transform(features)
    else:
        features_reduced = features

    tsne = TSNE(n_components=2, perplexity=min(30, max(5, N-1)), random_state=0)
    try:
        emb2 = tsne.fit_transform(features_reduced)
        # prepare colors/labels
        labels = np.full((N,), 'other', dtype=object)
        labels[A_sel] = 'A'
        labels[B_sel] = 'B'
        labels[C_sel] = 'C'
        labels[D_sel] = 'D'
        unique = ['A', 'B', 'C', 'D', 'other']
        colors = {'A': 'red', 'B': 'orange', 'C': 'green', 'D': 'blue', 'other': 'gray'}

        plt.figure(figsize=(8, 6))
        for u in unique:
            mask = labels == u
            if mask.sum() == 0:
                continue
            plt.scatter(emb2[mask, 0], emb2[mask, 1], c=colors[u], label=u, s=8, alpha=0.7)
        plt.legend()
        plt.title(f't-SNE of history sequences ({split})')
        tsne_path = os.path.join(out_dir, 'tsne_history.png')
        plt.savefig(tsne_path)
        plt.close()
    except Exception as e:
        tsne_path = ''
        if verbose:
            print('t-SNE failed:', e)

    summary = {
        'per_sample_input_mse_mean': float(np.nanmean(per_sample_input_mse)),
        'per_sample_future_mse_mean': float(np.nanmean(per_sample_future_mse)),
        'prop_better_than_baseline': float(prop_better),
        'channel_reports': channel_reports,
        'N': int(N),
        'C': int(C),
        'K': int(K),
        'history_mse_all_mean': float(np.nanmean(history_mse_all)),
        'future_mse_all_mean': float(np.nanmean(future_mse_all)),
        'history_mse_top3_mean': float(np.nanmean(history_mse_top3)),
        'future_mse_top3_mean': float(np.nanmean(future_mse_top3)),
        'plots': sample_plots,
        'tsne_path': tsne_path,
    }
    # if verbose:
    #     print('Analysis summary for split=', split)
    #     print(json.dumps(summary, indent=2))
    return summary


def main():
    args = parse_args()
    # Prepare a lightweight args object for model/data loaders: some model ctors expect additional attributes
    # We attach attributes used commonly.
    args.label_len = getattr(args, 'label_len', 0)
    args.features = getattr(args, 'features', 'M')
    args.target = getattr(args, 'target', 'OT')
    args.freq = getattr(args, 'freq', 'h')
    args.augmentation_ratio = getattr(args, 'augmentation_ratio', 0.0)
    args.num_workers = getattr(args, 'num_workers', 4)
    args.enc_in = int(args.enc_in)
    args.pred_len = int(args.pred_len)
    args.channel_limit = int(getattr(args, 'channel_limit', -1))

    # Load datasets using data_provider
    print('Loading datasets...')
    train_data, train_loader = data_provider(args, 'train')
    valid_data, valid_loader = data_provider(args, 'val')
    test_data, test_loader = data_provider(args, 'test')
    print('Datasets loaded:', len(train_data), len(valid_data), len(test_data))

    # Load model/encoder module
    print(f"Loading encoder from checkpoint '{args.ckpt_path}'...")
    # pass seq_len and hidden_dim so IdentityEncoder can validate shapes when used
    model = load_model_module(args.ckpt_path, seq_len=getattr(args, 'seq_len', None),
                              hidden_dim=getattr(args, 'hidden_dim', None))
    model.eval()

    # Build RetrievalBuilder config and instance
    rb_cfg = build_rb_config_from_args(args)
    rb_cfg['retriever_index_params'] = {'index': 'flat'}
    rb_cfg['cache_dir'] = os.path.join('./cache', 'fusion_'+args.data_path.replace('.csv', ''))

    rb = RetrievalBuilder(rb_cfg, model=model)

    print('Building retrieval KB and indices (this may take time)...')
    rb.build_if_needed(train_data, valid_data, test_data)
    print('Build complete')

    # Run analysis for valid and test splits and store visualizations under viz_root/seq_len_{seq_len}/{split}
    results = {}
    for split in ('valid', 'test'):
        try:
            results[split] = analyze_topk(rb, split=split, top_k=args.topk, verbose=args.verbose,
                                          viz_root=args.viz_root)
        except Exception as e:
            print(f'Analysis for split {split} failed:', e)
    
    # save the results as JSON under viz_root/seq_len_{seq_len}/report.json (and optionally to args.save_report)
    seq_len = int(rb.config.get('seq_len', getattr(rb, 'seq_len', args.seq_len)))
    base_out = os.path.join(args.viz_root, f'seq_len_{seq_len}')
    os.makedirs(base_out, exist_ok=True)
    default_report_path = os.path.join(base_out, 'report.json')
    for split in results:
        # save per-split JSON under the split folder
        split_dir = os.path.join(base_out, split)
        os.makedirs(split_dir, exist_ok=True)
        split_report = os.path.join(split_dir, 'report.json')
        with open(split_report, 'w') as f:
            json.dump(results[split], f, indent=2)
        print(f'Saved report for split {split} to', split_report)


if __name__ == '__main__':
    main()
