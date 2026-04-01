# ETTh1 PatchTST Hard-sample Loss Weighting Summary (v10 vs v15/v16/v17)

Baseline (v10) Test MAE/MSE: **0.423077 / 0.406217**

## Overall Test Metrics vs v10

| Run | Test MAE | Test MSE | ΔMAE (run-v10) | ΔMSE (run-v10) | Overall MAE Improve% vs v10 | Overall MSE Improve% vs v10 |
|---|---:|---:|---:|---:|---:|---:|
| v10_soft64_nf_lr1e4_cos30 (baseline) | 0.423077 | 0.406217 | +0.000000 | +0.000000 | +0.000% | +0.000% |
| v15_soft64_nf_lr1e4_cos30_hardw_linear_a0.5 | 0.423975 | 0.407438 | +0.000897 | +0.001221 | -0.212% | -0.301% |
| v16_soft64_nf_lr1e4_cos30_hardw_linear_a1.0 | 0.424794 | 0.408561 | +0.001717 | +0.002344 | -0.406% | -0.577% |
| v17_soft64_nf_lr1e4_cos30_hardw_threshold_t0.3_hi1.5_lo1.0 | 0.424160 | 0.407952 | +0.001082 | +0.001735 | -0.256% | -0.427% |

## v15_soft64_nf_lr1e4_cos30_hardw_linear_a0.5 : Top10~50 Hard Subset (vs v10)

| TopK Hard % | MAE Improve% | MSE Improve% |
|---:|---:|---:|
| 10% | -0.051% | -0.045% |
| 20% | -0.101% | -0.093% |
| 30% | -0.134% | -0.145% |
| 40% | -0.151% | -0.181% |
| 50% | -0.169% | -0.219% |
| HardAvg(10~50) | -0.121% | -0.136% |

## v16_soft64_nf_lr1e4_cos30_hardw_linear_a1.0 : Top10~50 Hard Subset (vs v10)

| TopK Hard % | MAE Improve% | MSE Improve% |
|---:|---:|---:|
| 10% | -0.101% | -0.096% |
| 20% | -0.195% | -0.186% |
| 30% | -0.258% | -0.283% |
| 40% | -0.289% | -0.351% |
| 50% | -0.323% | -0.423% |
| HardAvg(10~50) | -0.233% | -0.268% |

## v17_soft64_nf_lr1e4_cos30_hardw_threshold_t0.3_hi1.5_lo1.0 : Top10~50 Hard Subset (vs v10)

| TopK Hard % | MAE Improve% | MSE Improve% |
|---:|---:|---:|
| 10% | -0.049% | -0.184% |
| 20% | -0.103% | -0.226% |
| 30% | -0.169% | -0.296% |
| 40% | -0.196% | -0.335% |
| 50% | -0.221% | -0.382% |
| HardAvg(10~50) | -0.148% | -0.285% |

## Conclusion

- hard MSE 是否转正（相对 v10）: **否**。v15/v16/v17 在 top10~50 的 MSE Improve% 全部为负。
- 最接近转正方案: **v15_soft64_nf_lr1e4_cos30_hardw_linear_a0.5**，HardAvg MSE Improve = **-0.136%**（仍为负）。
- 下一步建议: 先保持 gate 结构不变，仅尝试更温和重加权（如 linear alpha=0.1/0.2/0.3，或 threshold hi<=1.2 且 low<1.0 做 easy-downweight），并加入 warmup（前5~10 epoch 关闭 weighting）以降低早期训练偏置。
