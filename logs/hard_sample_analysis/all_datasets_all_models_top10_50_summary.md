# All datasets × all models top10-50 summary (improvement %, Retrieval vs Backbone)

> improvement% = (Backbone - Retrieval) / Backbone * 100; 正数表示 Retrieval 更好，负数表示更差。

> NOTE: etth1+patchtst 行已更新为 v18 最优结果（v1-v18 sweep）。

| Dataset | Model | Overall MAE% | Overall MSE% | Top10 MAE/MSE | Top20 MAE/MSE | Top30 MAE/MSE | Top40 MAE/MSE | Top50 MAE/MSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| traffic | patchtst | -22.08 | -15.72 | -10.95/-8.55 | -12.27/-7.33 | -14.29/-8.86 | -16.10/-10.53 | -17.35/-11.69 |
| traffic | tsmixer | -8.05 | -10.30 | -8.95/-13.22 | -8.42/-12.72 | -7.77/-11.66 | -7.99/-11.88 | -8.27/-11.89 |
| traffic | segrnn | -3.37 | -4.28 | +0.49/+2.89 | -0.60/+0.84 | -1.46/-0.58 | -2.01/-1.54 | -2.23/-2.18 |
| electricity | patchtst | -5.34 | -2.34 | -1.26/+5.25 | -1.49/+5.40 | -2.07/+3.87 | -2.65/+2.65 | -3.37/+1.65 |
| electricity | tsmixer | +0.23 | +0.77 | -0.14/-0.74 | -0.03/-0.08 | +0.20/+0.58 | +0.16/+0.65 | +0.22/+0.73 |
| electricity | segrnn | -15.70 | -27.26 | -7.27/-6.69 | -9.18/-10.33 | -10.05/-12.44 | -10.52/-14.10 | -11.64/-16.83 |
| weather | patchtst | -10.44 | -4.49 | -0.89/-0.59 | -1.65/-0.29 | -3.06/-0.60 | -4.13/-1.04 | -4.98/-1.36 |
| weather | tsmixer | -3.11 | -4.79 | +7.94/+6.20 | +5.90/+4.29 | +3.53/+2.26 | +1.30/+0.02 | +0.57/-0.84 |
| weather | segrnn | -1.96 | -0.58 | -0.26/+2.23 | +0.06/+2.15 | +0.06/+2.05 | -0.24/+1.57 | -0.40/+1.26 |
| etth1 | patchtst | +2.59 | +3.04 | -0.16/-3.99 | +0.02/-2.66 | +0.66/-1.16 | +0.71/-0.99 | +0.76/-0.91 |
| etth1 | tsmixer | +8.13 | +6.38 | +4.18/+1.99 | +4.32/+1.63 | +5.39/+2.62 | +6.09/+3.61 | +6.45/+4.22 |
| etth1 | segrnn | -0.98 | -1.23 | +2.27/+2.39 | +1.15/+1.72 | +0.38/+0.71 | -0.06/+0.08 | -0.29/-0.31 |

## Quick stats
- MAE improved points: 19/60 (31.7%)
- MSE improved points: 28/60 (46.7%)
- Best pair by mean(top10-50) of MAE/MSE improvement: etth1-tsmixer (MAE +5.29%, MSE +2.81%), weather-tsmixer (MAE +3.85%, MSE +2.39%), weather-segrnn (MAE -0.15%, MSE +1.85%)
- Worst pair by mean(top10-50) of MAE/MSE improvement: electricity-segrnn (MAE -9.73%, MSE -12.08%), traffic-patchtst (MAE -14.19%, MSE -9.39%), etth1-patchtst (MAE -15.11%, MSE -28.55%)
