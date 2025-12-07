# RAFLib Tools README

This directory contains various analysis and visualization scripts for the RAFLib project, which focuses on retrieval-augmented forecasting models. Each script is designed to analyze, compare, or visualize different aspects of retrieval mechanisms in time series forecasting.

## Scripts Overview

### 1. analyze_rag_mechanism.py
**Purpose**: Quantifies how retrieval quality drives RAG (Retrieval-Augmented Generation) forecasting gains. Computes retrieval errors, RAG errors, performance gains, and performs correlation analysis, stratified gain analysis, and quadrant attribution.

**Usage**:
```bash
python analyze_rag_mechanism.py --rag_results_dir <rag_dir> --baseline_results_dir <baseline_dir> --output_dir <output_dir> [options]
```

**Key Arguments**:
- `--rag_results_dir`: Directory with RAG model numpy outputs (required)
- `--baseline_results_dir`: Directory with baseline model numpy outputs (required)
- `--output_dir`: Directory to store figures and stats (default: ./test_results/rag_analysis)
- `--distance_metric`: Per-sample distance metric (mae, mse, rmse; default: mae)
- `--num_bins`: Number of quantile bins for stratified analysis (default: 5)
- `--enable_quadrant_viz`: Enable visualization of representative samples per quadrant
- `--samples_per_quadrant`: Number of samples to visualize per quadrant (default: 3)
- `--plot_channel`: Channel index for visualization (-1 for last channel; default: -1)

**Output**: Scatter plots, box plots, CDF comparisons, quadrant visualizations, and summary JSON/CSV files.

**Dependencies**: matplotlib, seaborn, scipy, numpy, pandas

### 2. analyze_retrieval.py
**Purpose**: Analyzes top-k retrieval results using different encoding models (Identity, PowerSpectrum, PhaseFormer). Visualizes query vs. neighbor histories and futures, residuals, and power spectra.

**Usage**:
```bash
python analyze_retrieval.py --data <dataset> --root_path <data_root> --data_path <data_file> --seq_len <seq_len> --pred_len <pred_len> --enc_in <enc_in> --model_type <model_type> [options]
```

**Key Arguments**:
- `--data`: Dataset type (e.g., ETTh1)
- `--root_path`: Root path of data file
- `--data_path`: Data file name
- `--seq_len`: Input sequence length
- `--pred_len`: Prediction sequence length
- `--enc_in`: Number of input channels
- `--model_type`: Encoding model type (identity, power_spectrum, phaseformer)
- `--phaseformer_ckpt`: Path to PhaseFormer checkpoint (if using phaseformer)
- `--topk`: Number of top neighbors (default: 5)
- `--viz_root`: Visualization root directory

**Output**: PNG plots for each sample showing histories, futures, residuals, and power spectra.

**Dependencies**: torch, numpy, matplotlib, data_provider

### 3. analyze_weather_retrieval.py
**Purpose**: Analyzes the impact of embedding normalization on retrieval metrics in weather data. Compares normalized vs. non-normalized embeddings across various metrics.

**Usage**:
```bash
python analyze_weather_retrieval.py
```

**Key Arguments**: None (hardcoded paths in script)

**Output**: Analysis summary, distribution plots, and comparison plots saved to logs/weather_retrieval_192_96/

**Dependencies**: json, numpy, matplotlib, pandas

### 4. check_retrieval_analysis.py
**Purpose**: Compares retrieval analysis reports across different seq_len folders. Aggregates metrics and generates plots showing metrics vs. seq_len.

**Usage**:
```bash
python check_retrieval_analysis.py --viz_root <viz_root> [options]
```

**Key Arguments**:
- `--viz_root`: Root directory containing seq_len_* folders (default: logs/traffic_retrieval_seq_len_analysis)
- `--metrics`: List of metrics to compare (default: predefined list)
- `--out`: Optional path to save combined JSON summary

**Output**: PNG plots for each metric vs. seq_len, combined grid plot, and summary JSON/CSV.

**Dependencies**: json, matplotlib, numpy

### 5. compare_checkpoints.py
**Purpose**: Evaluates and compares two checkpoints (retrieval-augmented vs. PhaseFormer) on sample-wise errors.

**Usage**:
```bash
python compare_checkpoints.py --concat_ckpt <concat_ckpt> --phase_ckpt <phase_ckpt> [options]
```

**Key Arguments**:
- `--concat_ckpt`: Checkpoint path for retrieval-augmented model (required)
- `--phase_ckpt`: Checkpoint path for PhaseFormer model (required)
- `--concat_model`: Model name for retrieval checkpoint (default: ConcatRetrievalRA)
- `--phase_model`: Model name for PhaseFormer checkpoint (default: PhaseFormer)
- `--report_path`: Path to save JSON summary (default: ./test_results/compare_summary.json)
- `--topk_samples`: Number of top samples to list where PhaseFormer beats retrieval (default: 10)

**Output**: JSON report with comparison statistics and top sample lists.

**Dependencies**: torch, numpy, argparse, Exp_Long_Term_Forecast

### 6. compare_retrieval_groups.py
**Purpose**: Compares retrieval metrics between two experiment groups (e.g., with/without normalization) for Weather and Traffic datasets.

**Usage**:
```bash
python compare_retrieval_groups.py [options]
```

**Key Arguments**:
- `--weather-group1`: Viz root for Weather group1 (default: ./logs/weather_group1)
- `--weather-group2`: Viz root for Weather group2 (default: ./logs/weather_group2)
- `--traffic-group1`: Viz root for Traffic group1
- `--traffic-group2`: Viz root for Traffic group2
- `--dataset`: Additional datasets to compare
- `--splits`: Splits to compare (default: valid test)
- `--metrics`: Metrics to display (default: predefined list)

**Output**: Console output with metric comparisons per dataset and split.

**Dependencies**: json, os

### 7. inspect_retrieval_builder.py
**Purpose**: Visualizes and debugs RetrievalBuilder by inspecting neighbor samples, dataset alignment, and retrieval quality.

**Usage**:
```bash
python inspect_retrieval_builder.py --data <dataset> --root_path <data_root> --data_path <data_file> --seq_len <seq_len> --pred_len <pred_len> --enc_in <enc_in> [options]
```

**Key Arguments**:
- `--inspect_split`: Split to inspect (train, valid, test; default: test)
- `--num_samples`: Number of samples to visualize (default: 8)
- `--plot_channels`: Channels to visualize (default: [-1])
- `--neighbor_rank`: Rank of neighbor to visualize (0 for top-1; default: 0)
- `--output_dir`: Output directory for figures (default: ./logs/retrieval_debug)
- `--history_start_time`: Timestamp to filter samples (ISO format)
- `--history_start_tuple`: Direct time tuple for filtering

**Output**: PNG figures for each sample showing histories, futures, residuals, and metadata JSON.

**Dependencies**: torch, numpy, matplotlib, data_provider, RetrievalBuilder

### 8. retrieval_analysis.py
**Purpose**: Lightweight retrieval analysis script that builds RetrievalBuilder, analyzes top-k neighbors, and reports retrieval effectiveness.

**Usage**:
```bash
python retrieval_analysis.py --data <dataset> --root_path <data_root> --data_path <data_file> --seq_len <seq_len> --pred_len <pred_len> --enc_in <enc_in> --ckpt_path <ckpt_path> [options]
```

**Key Arguments**:
- `--data`: Dataset type
- `--root_path`: Data root path
- `--data_path`: Data file
- `--seq_len`: Sequence length
- `--pred_len`: Prediction length
- `--enc_in`: Input channels
- `--ckpt_path`: Path to backbone checkpoint (optional, uses Identity if not provided)
- `--topk`: Top-k neighbors (default: 5)
- `--viz_root`: Visualization root (default: logs/retrieval_seq_len_analysis)
- `--normalize_embeddings`: Whether to normalize embeddings

**Output**: PNG visualizations for samples, summary JSON with metrics.

**Dependencies**: torch, numpy, matplotlib, data_provider, RetrievalBuilder

### 9. select_and_export_subset.py
**Purpose**: Selects and exports dataset samples to .npz files using existing data loading logic.

**Usage**:
```bash
python select_and_export_subset.py --data <dataset> --root_path <data_root> --data_path <data_file> --seq_len <seq_len> --pred_len <pred_len> --enc_in <enc_in> --split <split> --selection_mode <mode> --selection <indices_or_timestamps> [options]
```

**Key Arguments**:
- `--data`: Dataset type
- `--root_path`: Data root
- `--data_path`: Data file
- `--seq_len`: Sequence length
- `--pred_len`: Prediction length
- `--enc_in`: Input channels
- `--split`: Dataset split (test, train, val)
- `--selection_mode`: by_index or by_timestamp
- `--selection`: List of indices or timestamps
- `--out_root`: Output root directory (default: ./tmp_subset_export)

**Output**: .npz files containing sample data and metadata.

**Dependencies**: numpy, pandas, data_provider

### 10. visualize_concat_retrieval_ra.py
**Purpose**: Visualizes ConcatRetrievalRA diagnostics on test split, showing predictions, neighbors, and residuals.

**Usage**:
```bash
python visualize_concat_retrieval_ra.py --checkpoint <ckpt_path> [options]
```

**Key Arguments**:
- `--checkpoint`: Path to ConcatRetrievalRA checkpoint (required)
- `--output-dir`: Output directory (default: ./logs/concat_ra_viz)
- `--split`: Dataset split (default: test)
- `--sample-indices`: Explicit sample indices
- `--num-samples`: Number of samples to draw (default: 1)
- `--channel`: Channel to visualize (default: 0)
- `--device`: Device (auto, cpu, cuda:0; default: auto)

**Output**: PNG figures for each sample showing histories, futures, predictions, and residuals.

**Dependencies**: torch, numpy, matplotlib, ConcatRetrievalRA

### 11. visualize_concat_retrieval.py
**Purpose**: Visualizes ConcatRetrievalRA predictions and retrieved neighbors.

**Usage**:
```bash
python visualize_concat_retrieval.py --checkpoint <ckpt_path> [options]
```

**Key Arguments**: Similar to visualize_concat_retrieval_ra.py

**Output**: PNG figures with input history, neighbor history, future trajectories, and residuals.

**Dependencies**: torch, numpy, matplotlib, ConcatRetrievalRA

### 12. visualize_neighbor_comparison.py
**Purpose**: Detailed visualization of input samples vs. retrieved neighbors for retrieval-augmented models.

**Usage**:
```bash
python visualize_neighbor_comparison.py --retrieval_results_dir <results_dir> --output_dir <output_dir> [options]
```

**Key Arguments**:
- `--retrieval_results_dir`: Directory with retrieval model numpy outputs (required)
- `--output_dir`: Output directory (default: ./test_results/neighbor_visuals)
- `--num_samples`: Number of samples to visualize (default: 10)
- `--plot_channel`: Channel to visualize (-1 for last; default: -1)

**Output**: Detailed PNG figures for each sample.

**Dependencies**: numpy, matplotlib, data_provider

### 13. visualize_sample_comparison.py
**Purpose**: Visualizes sample-level comparisons between retrieval model (A) and baseline model (B).

**Usage**:
```bash
python visualize_sample_comparison.py --concat_results_dir <concat_dir> --phase_results_dir <phase_dir> --output_dir <output_dir> [options]
```

**Key Arguments**:
- `--concat_results_dir`: Retrieval model results (required)
- `--phase_results_dir`: Baseline model results (required)
- `--output_dir`: Output directory (default: ./test_results/sample_visuals)
- `--model_a_label`: Label for retrieval model (default: ModelA)
- `--model_b_label`: Label for baseline model (default: ModelB)
- `--num_samples`: Number of samples (default: 10)
- `--plot_channel`: Channel to visualize (-1 for last; default: -1)

**Output**: PNG figures with three panels: history comparison, future trajectories, residuals.

**Dependencies**: numpy, matplotlib, data_provider

### 14. viz_gates.py
**Purpose**: Visualizes neighbor futures and gating for FutureFusionRA.

**Usage**:
```bash
python viz_gates.py --exp_dir <exp_dir> --split <split> --samples <num> [options]
```

**Key Arguments**:
- `--exp_dir`: Experiment directory with checkpoints (required)
- `--split`: Dataset split (default: test)
- `--samples`: Number of samples (default: 5)
- `--channel`: Channel to visualize (default: 0)
- `--gpu`: GPU id (default: None)
- `--seed`: Random seed (default: 42)

**Output**: PNG figures showing TSNE, histories, futures, predictions, and gate weights.

**Dependencies**: torch, numpy, matplotlib, FutureFusionRA, sklearn

### 15. viz_lmra.py
**Purpose**: Visualizes LatentMeanRA retrieval mechanism using t-SNE and sample plots.

**Usage**:
```bash
python viz_lmra.py --data <dataset> --root_path <data_root> --data_path <data_file> --seq_len <seq_len> --pred_len <pred_len> --enc_in <enc_in> --ckpt_path <ckpt_path> [options]
```

**Key Arguments**:
- `--data`: Dataset type (required)
- `--root_path`: Data root (required)
- `--data_path`: Data file (required)
- `--seq_len`: Sequence length (required)
- `--pred_len`: Prediction length (required)
- `--enc_in`: Input channels (required)
- `--ckpt_path`: Checkpoint path (required)
- `--viz_split`: Split to visualize (default: test)
- `--samples`: Number of samples (default: 10)
- `--tsne_max_points`: Max points for t-SNE (default: 2000)
- `--random_seed`: Random seed (default: 0)

**Output**: t-SNE plots and detailed sample visualizations with embeddings, sequences, and predictions.

**Dependencies**: torch, numpy, matplotlib, sklearn, Exp_Long_Term_Forecast

## General Notes
- All scripts assume the RAFLib project structure and dependencies are installed.
- Many scripts require specific data formats and checkpoint paths.
- Outputs are typically saved as PNG images and JSON/CSV summaries.
- For GPU usage, ensure CUDA is available and specify `--gpu` where applicable.
- Scripts may require large memory for large datasets or high-dimensional embeddings.