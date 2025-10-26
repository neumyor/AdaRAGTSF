from __future__ import annotations

import numpy as np

from features.vectorizers.periodic_vectorizer import PeriodicVectorizer
from retrieval.process import MemoryRetrieval
from core.pipeline import RetrievalPipeline


def main() -> None:
    # Fake data: T time steps, window size S, channels C
    T, S, C = 200, 48, 2
    data = np.random.randn(T, C).astype(np.float32)

    # Create sliding windows and next-24 targets (not used by pipeline itself)
    windows = [data[i : i + S] for i in range(T - S - 24)]

    vec = PeriodicVectorizer(seq_len=S, channels=C, periods=(16, 8, 4))
    # Use unified MemoryRetrieval; set engine='torch' to demo GPU usage if available
    rt = MemoryRetrieval(metric='cosine', engine='torch')
    pipe = RetrievalPipeline(vec, rt)
    pipe.build(windows)

    # Query with first window
    result = pipe.query(windows[0], top_k=5)
    print("Top-5:")
    for r in result:
        print(r)


if __name__ == "__main__":
    main()


