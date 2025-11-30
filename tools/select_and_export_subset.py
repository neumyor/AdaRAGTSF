#!/usr/bin/env python3
"""
Select and export dataset samples to .npz files using the existing data loading logic.

Usage (example):
  python tools/select_and_export_subset.py --data ETTh1 --root_path ./data/ETT/ --data_path ETTh1.csv \
      --seq_len 96 --pred_len 96 --enc_in 7 --split test --selection_mode by_index --selection 0 1 2

This module exposes `export_subset(args, split, selection_mode, selection, signature, out_root)`
which mirrors the repository's `data_provider.data_provider` loading behaviour and
exports individual samples as .npz files. Filenames are "<pred_start_timestamp>_<index>.npz".

Behavior per user request:
- timestamp used: the first timestamp of the prediction window (seq_y's first element),
  exposed as original CSV date string (year-month-day hour:minute:second where available).
- selection_mode supported: 'by_index' and 'by_timestamp'
- file format: .npz containing arrays and metadata
- if a requested timestamp is not found, we raise an error and stop.
"""
from __future__ import annotations

import argparse
import os
import json
from typing import Any, List, Sequence

import numpy as np

import sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data_provider.data_factory import data_provider


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _format_timestamp_for_filename(ts_str: str) -> str:
    # try to create a filesystem-safe compact timestamp like 20250102_153000
    # Accept common separators in input and replace non-alnum with _
    safe = ''.join(c if c.isalnum() else '_' for c in ts_str)
    # collapse consecutive _
    while '__' in safe:
        safe = safe.replace('__', '_')
    return safe.strip('_')


def export_subset(args: Any,
                  split: str = 'test',
                  selection_mode: str = 'by_index',
                  selection: Sequence[Any] | None = None,
                  signature: str | None = None,
                  out_root: str = './tmp_subset_export') -> List[str]:
    """
    Load the dataset using data_provider and export selected samples as .npz files.

    Returns list of written file paths.
    """
    assert split in ('train', 'val', 'test')
    assert selection_mode in ('by_index', 'by_timestamp')

    # load dataset
    ds, _ = data_provider(args, split if split != 'val' else 'val')

    # Build signature
    if signature is None:
        signature = f"{getattr(args, 'data', 'data')}_{getattr(args, 'seq_len', 'S')}_{getattr(args, 'pred_len', 'P')}"

    out_dir = os.path.join(out_root, signature)
    _ensure_dir(out_dir)

    written_files: List[str] = []

    # helper to get original date string array for the split from the CSV bounds
    # The Dataset implementations stored self.data_stamp as processed features; to get raw
    # date strings we rely on the dataset having an attribute `data_stamp` derived from df_raw
    # but also we may reconstruct the raw date strings by reading the CSV and slicing using
    # the same border logic. Simpler: try to access ds.data_stamp_dates if present, else
    # attempt to read raw file and slice using dataset seq_len logic.

    # Try to get raw timestamps array matching ds.data_x rows
    raw_dates = None
    if hasattr(ds, 'raw_dates') and ds.raw_dates is not None:
        raw_dates = ds.raw_dates
    else:
        # attempt to open CSV and read the 'date' column, then slice according to dataset borders
        import pandas as pd
        csv_path = os.path.join(getattr(args, 'root_path', '.'), getattr(args, 'data_path', ''))
        df = pd.read_csv(csv_path)
        # Try to compute the border offsets similarly to dataset __read_data__ implementations
        # We'll infer border1 and border2 by comparing lengths: ds.data_x corresponds to df[border1:border2]
        total_len = len(df)
        nrows = ds.data_x.shape[0]
        # Find a contiguous slice of length nrows inside df; datasets use precomputed borders for train/val/test
        # Common construction: train/val/test partitions are contiguous; we'll try to match by scanning possible starts.
        found = False
        for start in range(0, max(1, total_len - nrows + 1), max(1, (total_len - nrows)//10 + 1)):
            end = start + nrows
            # coarse check using date parsing success
            try:
                _ = pd.to_datetime(df['date'].iloc[start:end])
                raw_dates = df['date'].iloc[start:end].astype(str).tolist()
                found = True
                break
            except Exception:
                continue
        if not found:
            # fallback: take first nrows
            raw_dates = df['date'].iloc[:nrows].astype(str).tolist()

    # Now handle selection
    indices_to_export: List[int] = []
    if selection_mode == 'by_index':
        if selection is None:
            raise ValueError('selection must be provided for by_index')
        # allow selection to be list of ints, or a single int
        if isinstance(selection, int):
            indices_to_export = [int(selection)]
        else:
            indices_to_export = [int(x) for x in selection]
    else:  # by_timestamp
        if selection is None:
            raise ValueError('selection must be provided for by_timestamp')
        # selection is list of timestamp strings; find indices where raw_dates match exactly
        ts_map = {d: i for i, d in enumerate(raw_dates)}
        for ts in selection:
            if ts in ts_map:
                indices_to_export.append(int(ts_map[ts]))
            else:
                # try simplified canonicalization: compare only up to minute precision
                found = False
                for d, i in ts_map.items():
                    if d.startswith(ts) or ts.startswith(d):
                        indices_to_export.append(int(i))
                        found = True
                        break
                if not found:
                    raise ValueError(f"Timestamp '{ts}' not found in split '{split}' (stopping)")

    # Validate indices
    n_ds = len(ds)
    for idx in indices_to_export:
        if idx < 0 or idx >= n_ds:
            raise IndexError(f'selected index {idx} out of range for split {split} with length {n_ds}')

    # Export each selected sample
    for idx in indices_to_export:
        # dataset __getitem__ returns: index, seq_x, seq_y, seq_x_mark, seq_y_mark
        got = ds[idx]
        if not isinstance(got, (list, tuple)) or len(got) < 5:
            raise RuntimeError(f'Unexpected dataset __getitem__ output shape for index {idx}: {type(got)}')
        sample_index, seq_x, seq_y, seq_x_mark, seq_y_mark = got

        # Determine timestamp to use: first timestamp of seq_y (prediction start)
        # seq_y_mark may be processed features; try to get raw_dates using sample_index and seq_len
        # In data_loader, seq_x starts at s_begin=index and seq_len = ds.seq_len. The pred start is r_begin = s_end - label_len
        s_begin = int(sample_index)
        s_end = s_begin + int(getattr(ds, 'seq_len', getattr(args, 'seq_len', 0)))
        label_len = int(getattr(ds, 'label_len', getattr(args, 'label_len', 0)))
        r_begin = s_end - label_len

        # r_begin corresponds to seq_y_mark[0]
        try:
            pred_start_raw = raw_dates[r_begin]
        except Exception:
            # fallback: try to extract from seq_y_mark if it's date-like
            pred_start_raw = None
            try:
                if isinstance(seq_y_mark, (list, tuple)):
                    pred_start_raw = str(seq_y_mark[0])
                else:
                    pred_start_raw = str(seq_y_mark[0])
            except Exception:
                pred_start_raw = f'idx{sample_index}'

        ts_for_name = _format_timestamp_for_filename(pred_start_raw)
        fname = f"{ts_for_name}_{sample_index}.npz"
        out_path = os.path.join(out_dir, fname)

        # avoid overwriting: if exists, append suffix
        base_out_path = out_path
        suffix = 1
        while os.path.exists(out_path):
            out_path = base_out_path.replace('.npz', f'_{suffix}.npz')
            suffix += 1

        # Prepare data to save
        save_dict = {
            'index': int(sample_index),
            'seq_x': np.asarray(seq_x),
            'seq_y': np.asarray(seq_y),
            'seq_x_mark': np.asarray(seq_x_mark),
            'seq_y_mark': np.asarray(seq_y_mark),
            'pred_start_raw': np.asarray(pred_start_raw, dtype=object),
        }
        # Save as npz
        np.savez_compressed(out_path, **save_dict)
        written_files.append(out_path)

    return written_files


def parse_args_and_run():
    parser = argparse.ArgumentParser(description='Select and export dataset subset as .npz files')
    parser.add_argument('--data', type=str, required=True)
    parser.add_argument('--root_path', type=str, default='./data/ETT/')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--seq_len', type=int, default=96)
    parser.add_argument('--label_len', type=int, default=0)
    parser.add_argument('--pred_len', type=int, default=96)
    parser.add_argument('--enc_in', type=int, default=7)
    parser.add_argument('--channel_limit', type=int, default=-1)
    parser.add_argument('--split', type=str, default='test')
    parser.add_argument('--selection_mode', type=str, default='by_index', choices=['by_index', 'by_timestamp'])
    parser.add_argument('--selection', nargs='+', required=True,
                        help='Indices (ints) for by_index or timestamp strings for by_timestamp')
    parser.add_argument('--signature', type=str, default=None)
    parser.add_argument('--out_root', type=str, default='./tmp_subset_export')

    args = parser.parse_args()
    # minor normalization: convert selection tokens to ints when mode is by_index
    sel = args.selection
    if args.selection_mode == 'by_index':
        sel = [int(x) for x in sel]

    written = export_subset(args, split=args.split, selection_mode=args.selection_mode,
                             selection=sel, signature=args.signature, out_root=args.out_root)
    print('Wrote', len(written), 'files to', os.path.join(args.out_root, args.signature or f"{args.data}_{args.seq_len}_{args.pred_len}"))


if __name__ == '__main__':
    parse_args_and_run()
