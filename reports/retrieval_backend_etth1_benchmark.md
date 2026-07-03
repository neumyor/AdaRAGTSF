# Retrieval Backend Benchmark On ETTh1

Date: 2026-07-03

This benchmark compares the two supported causal vector retrieval backends through
the real `CausalRetrievalBuilder` path on the real ETTh1 dataset.

## Setup

- Dataset: `data/ETT/ETTh1.csv`
- Split lengths from `Dataset_ETT_hour`: train 8449, valid 2785, test 2785
- Forecast setup: `seq_len=96`, `pred_len=96`, `features=S`, `target=OT`
- Retrieval setup: `topk=5`, `kb_stride=1`, `cache_payload=minimal`
- Embedding: `tail_focus`, `keep_steps=24`
- FAISS params: `index=flat`, `strict_timestamp_filter=true`,
  `strict_history_only=false`, `faiss_omp_threads=1`
- LanceDB params: `metric=l2`, `strict_timestamp_filter=true`, `oversample=4`

## Results

| Backend | Build total | Cache size | Reload | Train causal check | Train non-empty | Valid non-empty | Test non-empty |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `faiss` | 3.4921 s | 6.629 MB | 0.0033 s | pass | 98.3785% | 100.0000% | 100.0000% |
| `lancedb` | 78.8575 s | 8.398 MB | 0.0044 s | pass | 99.9882% | 100.0000% | 100.0000% |

Neighbor overlap:

| Split | Top-1 match when both non-empty | Mean top-k Jaccard |
| --- | ---: | ---: |
| train | 100.0000% | 85.2517% |
| valid | 100.0000% | 100.0000% |
| test | 99.9641% | 100.0000% |

## Interpretation

`faiss` is the better default backend for the current offline cache-building
workflow. It is about 22.6x faster on this ETTh1 setup and writes less local
storage.

`lancedb` is still useful because it applies the timestamp predicate inside the
backend query (`timestamp < query_timestamp`) before returning neighbors. That
gives slightly better train-time coverage under the current parameters. Its
current implementation is much slower because `retrieve_batch` delegates to
per-query LanceDB searches, while the FAISS backend has a vectorized batch search
path.

The current recommendation is:

- use `faiss` for routine ETTh1 experiments and large offline cache generation
- use `lancedb` when validating backend-level causal filtering semantics or when
  future work needs LanceDB persistence/query capabilities
- optimize LanceDB batch querying before using it as the default backend
