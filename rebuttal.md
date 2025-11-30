We sincerely appreciate your thoughtful and detailed comments. Thank you for your careful reading and recognition of our work.

> W1: Evidence for claim justification

Thank you for the suggestion. GIFT-Eval is indeed a widely recognized benchmark. We have included comparison results with several foundation models reported in GIFT-Eval **in the Appendix A.3.5**, to illustrate the performance of PhaseFormer relative to these foundation models. Does this fully address your concern?

Regarding the question of whether large foundation models consistently outperform specialized models on classical forecasting datasets, **evidence from GIFT-Eval offers relevant insight**, as shown in the provided results on MSE[mean]. Although the forecasting settings differ slightly from ours, the datasets involved overlap with those used in our evaluation. Notably, PatchTST outperforms Moirai_base and even surpasses Moirai-2 (a strong foundation model in GIFT-Eval) in most settings, suggesting that specialized architectures can indeed remain highly competitive.

| Dataset / Horizon              | PatchTST        | Moirai_base                  | Moirai2                     |
|--------------------------------|------------------|------------------------------|------------------------------|
| electricity / 15T / medium     | 293000           | 27,700,000.0 (+9354%)        | 283338.0 (-3.30%)            |
| electricity / H / medium       | 6,210,000.00     | 6,930,000.0 (+11.60%)        | 6,361,778.5 (+2.44%)         |
| ett1 / 15T / medium            | 9.57             | 17.2 (+79.70%)               | 10.66578 (+11.45%)           |
| ett1 / H / medium              | 144              | 154.0 (+6.94%)               | 167.32999 (+16.20%)          |
| ett2 / 15T / medium            | 12.1             | 17.2 (+42.15%)               | 12.76219 (+5.47%)            |
| ett2 / H / medium              | 322              | 214.0 (-33.54%)              | 253.32736 (-21.30%)          |
| jena_weather / 10T / medium    | 1890             | 2530.0 (+33.86%)             | 1942.815 (+2.79%)            |
| jena_weather / H / medium      | 1620             | 1710.0 (+5.56%)              | 1340.64026 (-17.25%)         |

**Additional findings in related works further support this observation.** For example, Table 1 of [1] reports PatchTST significantly outperforming GPT4TS and Time-LLM, and Table 4 of [2] shows PatchTST achieving better performance than Tiny Time Mixers on datasets such as Traffic and Electricity. Moreover, Table 10 in [3] demonstrates that Timer, despite being a state-of-the-art pretrained model, does not surpass PatchTST on Weather or iTransformer on ECL.

Overall, we believe that whether specialized models (e.g., PatchTST, iTransformer) or foundation models perform better remains an open question requiring further study. Current evidence does not indicate that foundation models are consistently or significantly superior across classical forecasting benchmarks.

[1] Bian, Yuxuan, et al. "Multi-patch prediction: Adapting llms for time series representation learning." arXiv preprint arXiv:2402.04852 (2024).

[2] Ekambaram, Vijay, et al. "Tiny time mixers (ttms): Fast pre-trained models for enhanced zero/few-shot forecasting of multivariate time series." Advances in Neural Information Processing Systems 37 (2024): 74147-74181.

[3] Liu, Yong, et al. "Timer: generative pre-trained transformers are large time series models." Proceedings of the 41st International Conference on Machine Learning. 2024.

> W2: Practical relevance of Theorem 1 to forecasting tasks?

Thank you for the insightful suggestion. 

In our view, **the set $S$ models linear influences applied to the sequence**. Such effects commonly arise in practice due to sensor delays, jitters, or even preprocessing procedures such as smoothing. 

The tokenization-induced subspace stability quantifies whether the model preserves consistent representations of key periodic or trend structures under these perturbations. **The distances between tokenization-induced subspaces characterize the degree of change under such transformations** (smaller changes indicate more stable tokenization features).

Phase tokenization is nearly invariant under these transformations, **thereby providing an inductive bias that is crucial for real-world forecasting tasks**. This enables the model to generalize robustly across frequencies, sensors, and domains.

We have incorporated this explanation **in the Appendix A.7** in the revised version to better convey the theoretical foundations of PhaseFormer to readers.

> W3: Hyperparameters tuning

Regarding the grid-search procedure, we follow the standard practice that all hyperparameter tuning is conducted **strictly on the validation set**, with the test set kept completely unseen. Thank you for pointing this out, we will clarify this more explicitly in the revised manuscript.

With respect to the additional hyperparameter settings, Appendix A.2 already specifies that the intrinsic model dimension is selected from the range {8, 16, 32, 64, 128}. 

In the next revision, **we have further clarified the search ranges for the remaining hyperparameters in the Appendix A.2**, including the number of layers {1, 2, 3} and the number of attention heads {1, 4, 8}.

In addition, we provide below several results on the Weather dataset under the 720-96 setting. When varying a particular hyperparameter, all other parameters are kept consistent with the recommended configuration.

| Latent Dimension | 8 (selected) | 16      | 32      | 64      | 128     |
|------------------|--------------|---------|---------|---------|---------|
| Validation MSE   | 0.38680      | 0.38723 | 0.38832 | 0.38733 | 0.38710 |

| Number of Layers | 1        | 2        | 3 (selected) |
|------------------|----------|----------|---------------|
| Validation MSE   | 0.39038  | 0.38858  | 0.38680       |

| Attention Heads  | 1 (selected) | 4        | 8        |
|------------------|--------------|----------|----------|
| Validation MSE   | 0.38680      | 0.38710  | 0.39026  |



