"""Dimensionality reduction helpers (t-SNE/UMAP) shared by visualization scripts."""
from __future__ import annotations

from typing import Literal, Tuple

import numpy as np

try:
    from sklearn.manifold import TSNE
except ImportError:  # pragma: no cover - only triggered if sklearn missing
    TSNE = None  # type: ignore

try:
    import umap  # type: ignore
except ImportError:  # pragma: no cover
    umap = None

ReducerName = Literal['tsne', 'umap']

__all__ = ['run_reducer']


def run_reducer(features: np.ndarray, reducer: ReducerName = 'tsne', **kwargs) -> Tuple[np.ndarray, ReducerName]:
    """Project features to 2-D using the requested reducer."""
    feats = np.asarray(features, dtype=np.float32)
    if feats.ndim != 2:
        feats = feats.reshape(feats.shape[0], -1)
    reducer = reducer.lower()
    if reducer == 'tsne':
        if TSNE is None:
            raise RuntimeError('scikit-learn is required for t-SNE projections.')
        tsne = TSNE(n_components=2, init='pca', random_state=kwargs.pop('random_state', 0), **kwargs)
        emb = tsne.fit_transform(feats)
        return emb, 'tsne'
    if reducer == 'umap':
        if umap is None:
            raise RuntimeError('umap-learn is required for UMAP projections.')
        reducer_obj = umap.UMAP(n_components=2, random_state=kwargs.pop('random_state', 0), **kwargs)
        emb = reducer_obj.fit_transform(feats)
        return emb, 'umap'
    raise ValueError("Reducer must be 'tsne' or 'umap'.")
