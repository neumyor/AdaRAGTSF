from __future__ import annotations

from typing import Iterable, Tuple
import numpy as np

from contracts.vectorizer import IVectorizer


class PeriodicVectorizer(IVectorizer):
    """
    Shape-based time-series vectorizer using multi-period decomposition.

    Mirrors RAFT RetrievalTool.decompose_mg logic in numpy and flattens per-period
    components into a single vector per window.
    """

    def __init__(self, seq_len: int, channels: int, periods: Tuple[int, ...] = (16, 8, 4)) -> None:
        self.seq_len = seq_len
        self.channels = channels
        self.periods = tuple(sorted(periods, reverse=True))

    @property
    def dim(self) -> int:
        return len(self.periods) * self.seq_len * self.channels

    def fit(self, data) -> "PeriodicVectorizer":
        # No learning; keep for interface compatibility
        return self

    def encode(self, items: Iterable[np.ndarray]) -> np.ndarray:
        vectors = [self.encode_one(x) for x in items]
        return np.stack(vectors, axis=0) if len(vectors) > 0 else np.zeros((0, self.dim), dtype=np.float32)

    def encode_one(self, item: np.ndarray) -> np.ndarray:
        """
        item: (S, C) array; if S!=seq_len, center-crop or pad zeros to seq_len.
        Returns (dim,) float32 vector.
        """
        assert item.ndim == 2 and item.shape[1] == self.channels
        S = item.shape[0]
        if S != self.seq_len:
            if S > self.seq_len:
                start = (S - self.seq_len) // 2
                item = item[start:start + self.seq_len]
            else:
                pad = self.seq_len - S
                pre = pad // 2
                post = pad - pre
                item = np.pad(item, ((pre, post), (0, 0)), mode='constant', constant_values=0.0)
        mg = []
        # Multi-period decomposition (group-mean then repeat; subtract last-step offset)
        for g in self.periods:
            # reshape into (num_groups, g, C), mean over group axis
            num_groups = self.seq_len // g
            x = item[: num_groups * g]
            x = x.reshape(num_groups, g, self.channels).mean(axis=1)
            # expand back to length S by repeating each mean g times
            cur = np.repeat(x, repeats=g, axis=0)
            # if S not divisible by g, pad by repeating last rows
            if cur.shape[0] < self.seq_len:
                pad = np.repeat(cur[-1:, :], repeats=(self.seq_len - cur.shape[0]), axis=0)
                cur = np.concatenate([cur, pad], axis=0)
            # remove offset (last step)
            cur = cur - cur[-1:, :]
            mg.append(cur)
        mg = np.stack(mg, axis=0)  # (G, S, C)
        return mg.reshape(-1).astype(np.float32)


