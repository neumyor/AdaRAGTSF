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
- LanceDB params: `metric=l2`, `strict_timestamp_filter=true`, `oversample=4`,
  `batch_search=exact`, `defer_table_writes=true`

## Results

| Backend | Build total | Cache size | Reload | Train causal check | Train non-empty | Valid non-empty | Test non-empty |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `faiss` | 3.7491 s | 6.628 MB | n/a | pass | 98.3785% | 100.0000% | 100.0000% |
| `lancedb` optimized exact batch, query batch 1024 | 3.1828 s | 7.412 MB | n/a | pass | 99.9882% | 100.0000% | 100.0000% |
| `lancedb` optimized exact batch, query batch 256 | 3.9823 s | 7.412 MB | n/a | pass | 99.9882% | 100.0000% | 100.0000% |
| `lancedb` exact batch before deferred writes | 6.3750 s | 8.398 MB | 0.0027 s | pass | 99.9882% | 100.0000% | 100.0000% |
| `lancedb` per-query baseline | 78.8575 s | 8.398 MB | 0.0044 s | pass | 99.9882% | 100.0000% | 100.0000% |

Neighbor overlap:

| Split | Top-1 match when both non-empty | Mean top-k Jaccard |
| --- | ---: | ---: |
| train | 99.9759% | 85.2438% |
| valid | 100.0000% | 99.9880% |
| test | 99.9641% | 99.9641% |

## Interpretation

`faiss` remains the more mature default backend and writes less local storage.
With LanceDB deferred writes and a larger exact-search query batch, `lancedb`
can be competitive on this ETTh1 setup and was slightly faster than the measured
FAISS flat baseline in this run.

`lancedb` is still useful because it applies the timestamp predicate inside the
single-query backend path (`timestamp < query_timestamp`) before returning
neighbors. Its batch path now defaults to exact vectorized search over the
LanceDB-backed corpus with the same causal timestamp mask. This keeps the
retrieval contract correct while avoiding per-query LanceDB search overhead.

The optimized path reduces LanceDB build time from 78.8575 s to 3.1828 s on this
setup, a 24.8x speedup.

LanceDB query batch scan with the optimized exact path:

| `retrieval_query_batch_size` | Build total |
| ---: | ---: |
| 128 | 5.9373 s |
| 256 | 4.2225 s |
| 512 | 3.7244 s |
| 1024 | 3.1828 s |
| 2048 | 3.1730 s |
| 4096 | 3.1854 s |

The current recommendation is:

- use `faiss` as the conservative default for routine experiments
- use `lancedb` when validating backend-level causal filtering semantics or when
  future work needs LanceDB persistence/query capabilities
- keep `lancedb.batch_search=exact`, `defer_table_writes=true`, and
  `retrieval_query_batch_size=1024` for LanceDB offline cache generation unless
  memory constraints require a smaller batch
