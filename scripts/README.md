# Scripts README

This directory contains various shell scripts for training, testing, analyzing, and visualizing models in the RAFLib project. Below is a detailed description of each script, including its purpose, key parameters, datasets used, and outputs.

## 1. PhaseFormer_valid_dataset.sh
- **Purpose**: Trains the PhaseFormer model on the Weather dataset for dataset validation.
- **Key Functionality**: Executes a single training run to validate the dataset setup.
- **Dataset**: Weather (custom, weather.csv)
- **Model**: PhaseFormer
- **Key Parameters**: seq_len=720, pred_len=96, latent_dim=128, phase_layers=3, train_epochs=10
- **Output**: Training logs and checkpoints in `./logs/`

## 2. run_analysis.sh
- **Purpose**: Performs retrieval analysis on multiple datasets using different retrieval targets and model types.
- **Key Functionality**: Runs `analyze_retrieval.py` for Weather, Traffic, and ETTm1 datasets, generating visualizations and reports for futures/values retrieval with identity, power_spectrum, and phaseformer models.
- **Datasets**: Weather (custom), Traffic (custom), ETTm1
- **Models**: Identity, Power Spectrum, PhaseFormer
- **Key Parameters**: seq_len=96, pred_len=96, topk=5, retrieval_target=futures/values, model_type=identity/power_spectrum/phaseformer
- **Output**: Analysis visualizations and reports in `./logs/analysis_*`

## 3. run_comparison.sh
- **Purpose**: Compares the performance of ConcatRetrievalRA and PhaseFormer models on the ETTm1 dataset.
- **Key Functionality**: Uses `compare_checkpoints.py` to load checkpoints and generate a comparison summary.
- **Dataset**: ETTm1
- **Models**: ConcatRetrievalRA, PhaseFormer
- **Key Parameters**: seq_len=96, pred_len=96, topk=1, kb_stride=12, latent_dim=8
- **Output**: Comparison report in `./test_results/compare_summary.json`

## 4. run_concat_retrieval_ra_ettm1.sh
- **Purpose**: Trains ConcatRetrievalRA model on ETTm1 dataset with varying sequence lengths and normalization modes.
- **Key Functionality**: Loops over seq_len (192, 336) and norm_modes (local_revin) to train the model.
- **Dataset**: ETTm1
- **Model**: ConcatRetrievalRA
- **Key Parameters**: seq_len=192/336, pred_len=96, topk=1, kb_stride=12, latent_dim=8, concat_norm_mode=local_revin
- **Output**: Training logs and checkpoints in `./logs/`

## 5. run_concat_retrieval_ra_traffic.sh
- **Purpose**: Trains ConcatRetrievalRA model on Traffic dataset with specific parameters.
- **Key Functionality**: Executes training for seq_len=192 and norm_mode=local_revin; includes commented PhaseFormer training commands.
- **Dataset**: Traffic (custom)
- **Model**: ConcatRetrievalRA (and PhaseFormer in comments)
- **Key Parameters**: seq_len=192, pred_len=96, channel_limit=30, topk=1, kb_stride=4, latent_dim=8, concat_norm_mode=local_revin
- **Output**: Training logs and checkpoints in `./logs/`

## 6. run_concatra_grid.sh
- **Purpose**: Performs grid search for ConcatRetrievalRA hyperparameters on Traffic dataset.
- **Key Functionality**: Tests combinations of phase_layers (1,2,3) and latent_dims (8,16,32) with fixed seq_len=192.
- **Dataset**: Traffic (custom)
- **Model**: ConcatRetrievalRA
- **Key Parameters**: seq_len=192, pred_len=96, channel_limit=30, topk=1, kb_stride=6, concat_norm_mode=local_revin, train_epochs=20
- **Output**: Training logs for each hyperparameter combination in `./logs/`

## 7. run_ConcatRetrievalRA_concat_schema.sh
- **Purpose**: Tests ConcatRetrievalRA model with different concatenation schemes on Traffic dataset.
- **Key Functionality**: Loops over concat_scheme (in_context, standard_rag, history_align, no_future) for testing.
- **Dataset**: Traffic (custom)
- **Model**: ConcatRetrievalRA
- **Key Parameters**: seq_len=192, pred_len=96, channel_limit=30, topk=1, kb_stride=6, latent_dim=8, concat_norm_mode=local_revin
- **Output**: Test results and logs in `./logs/`

## 8. run_inspect_retrieval_kb_stride.sh
- **Purpose**: Inspects retrieval builder performance with varying kb_stride values on Traffic dataset.
- **Key Functionality**: Uses `inspect_retrieval_builder.py` to analyze kb_stride (2,4,8,12) and generate visualizations.
- **Dataset**: Traffic (custom)
- **Key Parameters**: seq_len=192, pred_len=96, channel_limit=1, topk=1, num_samples=5, seed=2024
- **Output**: Inspection visualizations in `./test_results/retrieval_debug_traffic_kb*/`

## 9. run_retrieval_analysis_192_96.sh
- **Purpose**: Runs retrieval analysis on Weather and Traffic datasets for seq_len=192, pred_len=96.
- **Key Functionality**: Executes `retrieval_analysis.py` for TimeBase model, with options for normalized/non-normalized embeddings (some commented).
- **Datasets**: Weather (custom), Traffic (custom)
- **Model**: TimeBase
- **Key Parameters**: seq_len=192, pred_len=96, topk=10, kb_stride=4, hidden_dim=192
- **Output**: Analysis reports and visualizations in `./logs/weather_retrieval_192_96/` and `./logs/traffic_retrieval_192_96/`

## 10. run_retrieval_analysis_traffic.sh
- **Purpose**: Trains TimeBase and runs retrieval analysis on Traffic dataset for seq_len=720.
- **Key Functionality**: Trains model and analyzes retrieval with normalize_embeddings.
- **Dataset**: Traffic (custom)
- **Model**: TimeBase
- **Key Parameters**: seq_len=720, pred_len=96, topk=10, kb_stride=4, hidden_dim=24, train_epochs=8
- **Output**: Training logs, checkpoints, and analysis reports in `./logs/`

## 11. run_retrieval_analysis_weather_raw.sh
- **Purpose**: Runs retrieval analysis on raw Weather sequences without checkpoints.
- **Key Functionality**: Analyzes different seq_len (96,192,336,720) using identity encoder with normalize_embeddings.
- **Dataset**: Weather (custom, raw sequences)
- **Key Parameters**: seq_len=96/192/336/720, pred_len=96, topk=10, kb_stride=4, normalize_embeddings
- **Output**: Analysis reports in `./logs/weather_raw_retrieval_seq_len_analysis/`

## 12. run_retrieval_analysis_weather.sh
- **Purpose**: Trains TimeBase and runs retrieval analysis on Weather dataset for multiple seq_len.
- **Key Functionality**: Trains model for seq_len (96,192,336,720) and analyzes with normalize_embeddings.
- **Dataset**: Weather (custom)
- **Model**: TimeBase
- **Key Parameters**: seq_len=96/192/336/720, pred_len=96, topk=10, kb_stride=4, hidden_dim=24, train_epochs=5
- **Output**: Training logs, checkpoints, and analysis reports in `./logs/weather_retrieval_seq_len_analysis/`

## 13. run_retrieval_experiments_channel10.sh
- **Purpose**: Runs two groups of retrieval experiments on Weather, Weather_raw, and Traffic datasets with channel_limit=10.
- **Key Functionality**: Group 1 uses checkpoints without normalization; Group 2 uses identity encoder with normalization.
- **Datasets**: Weather (custom), Weather_raw (custom), Traffic (custom)
- **Key Parameters**: seq_len=192, pred_len=96, topk=10, kb_stride=4, channel_limit=10
- **Output**: Experiment visualizations in `./logs/weather_group1/`, `./logs/weather_group2/`, etc.

## 14. test_models_traffic_192_96.sh
- **Purpose**: Tests multiple models (PatchMLP, xLSTMMixer, CycleNet, etc.) on Traffic dataset.
- **Key Functionality**: Runs training/testing for each model with detailed hyperparameters.
- **Dataset**: Traffic (custom)
- **Models**: PatchMLP, xLSTMMixer, CycleNet, and others
- **Key Parameters**: seq_len=192, pred_len=96, enc_in=862, train_epochs=5, batch_size=32
- **Output**: Training logs and results in `./logs/`

## 15. train_phaseformer.sh
- **Purpose**: Trains PhaseFormer model on Traffic, ETTm1, and Weather datasets.
- **Key Functionality**: Executes separate training runs for each dataset with tailored parameters.
- **Datasets**: Traffic (custom), ETTm1, Weather (custom)
- **Model**: PhaseFormer
- **Key Parameters**: seq_len=96, pred_len=96, latent_dim=8, phase_layers=2, train_epochs=10
- **Output**: Training logs and checkpoints in `./logs/`

## 16. visualization.sh
- **Purpose**: Generates visualizations for model embeddings and sample comparisons.
- **Key Functionality**: Uses `viz_lmra.py` for t-SNE visualizations and `visualize_sample_comparison.py` for comparing model predictions.
- **Datasets**: Traffic (custom), Weather (custom)
- **Models**: TimeBase, PhaseFormer, FutureFusionRA, LatentMeanRA
- **Key Parameters**: seq_len=192, pred_len=96, topk=20, tsne_max_points=2000, num_samples=10
- **Output**: Visualizations in `./logs/lmra_*` and `./test_results/traffic_sample_visuals/`