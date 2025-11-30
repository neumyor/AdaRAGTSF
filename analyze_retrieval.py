import os
import torch
import torch.nn as nn
import numpy as np
from data_provider.data_factory import data_provider
from retrieval.retrieval_builder import RetrievalBuilder
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import random

class IdentityModel(nn.Module):
    """
    Identity model for raw sequence retrieval.
    The encode method directly returns the input as embeddings.
    Assumes input shape (B, C, L) and outputs (B, C, L) as embeddings.
    """
    def __init__(self, channels: int, seq_len: int):
        super().__init__()
        self.channels = channels
        self.seq_len = seq_len

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        # For identity, return x directly as (B, C, L)
        return x

class PowerSpectrumModel(nn.Module):
    """
    Power spectrum model for sequence retrieval.
    The encode method computes the power spectrum of the input sequences.
    Assumes input shape (B, C, L) and outputs (B, C, L) as power spectrum embeddings.
    """
    def __init__(self, channels: int, seq_len: int):
        super().__init__()
        self.channels = channels
        self.seq_len = seq_len

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        B, C, L = x.shape
        psd = torch.zeros(B, C, L, dtype=x.dtype, device=x.device)
        for b in range(B):
            for c in range(C):
                seq = x[b, c, :]  # (L,)
                fft = torch.fft.fft(seq)
                psd[b, c, :] = torch.abs(fft)**2
        return psd

class PhaseFormerModel(nn.Module):
    """
    PhaseFormer model loaded from checkpoint for sequence retrieval.
    The encode method uses the loaded PhaseFormer model's encode.
    """
    def __init__(self, ckpt_path: str, channels: int):
        super().__init__()
        # Load checkpoint
        ckpt = torch.load(ckpt_path, map_location='cpu')
        model_name = ckpt['model_name']
        init_args = ckpt['init_args']
        state_dict = ckpt['state_dict']
        # Override enc_in with the provided channels
        init_args['enc_in'] = channels
        # Create PhaseFormer with init_args
        from models.PhaseFormer import Model as PhaseFormer
        configs = argparse.Namespace(**init_args)
        self.phaseformer = PhaseFormer(configs)
        self.phaseformer.load_state_dict(state_dict)
        self.phaseformer.eval()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        return self.phaseformer.encode(x)

def analyze_topk(rb, split='test', top_k=20, viz_root='./logs/future_analysis', retrieval_target='futures', verbose=True):
    """
    Analyze top-k retrieval results and visualize 5 randomly selected samples.
    For each sample, plot 4 subplots:
    1. Query history vs top-k history sequences
    2. Query future vs top-k future sequences  
    3. Residual: query history - mean of top-k history
    4. Residual: query future - mean of top-k future
    """
    def zscore_np(x, axis=0, eps=1e-6):
        mu = x.mean(axis=axis, keepdims=True)
        sd = x.std(axis=axis, keepdims=True)
        sd = np.clip(sd, eps, None)
        y = (x - mu) / sd
        return y.astype(np.float32, copy=False)

    kb = rb.kb_dict
    retr = rb.retrieval_dict
    assert kb is not None and retr is not None, 'RetrievalBuilder must be prepared'

    # Get data
    split_vals = kb[split]['values'].cpu().numpy()  # (N, seq_len, C)
    split_futs = kb[split]['futures'].cpu().numpy()  # (N, pred_len, C)
    train_vals = kb['train']['values'].cpu().numpy()  # (N_train, seq_len, C)
    train_futs = kb['train']['futures'].cpu().numpy()  # (N_train, pred_len, C)
    
    nn_idx = retr[split]['nn_time_idx']  # (C, N, K)
    C, N, K = nn_idx.shape
    K = min(K, top_k)  # Use up to top_k

    # Set random seed and select 5 samples
    random.seed(2024)
    selected_indices = random.sample(range(N), min(5, N))

    # Create output directory
    os.makedirs(viz_root, exist_ok=True)

    for sample_idx in selected_indices:
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle(f'Sample {sample_idx} - Top-{K} Retrieval Analysis (Target: {retrieval_target})', fontsize=16)

        # For each channel, collect top-k neighbors
        hist_neighbors_list = []
        fut_neighbors_list = []
        
        for c in range(C):
            nbr_idx = nn_idx[c, sample_idx, :K]
            nbr_idx = nbr_idx[nbr_idx >= 0]  # Remove invalid indices
            if len(nbr_idx) > 0:
                hist_neighbors_list.extend(train_vals[nbr_idx, :, c])  # List of (seq_len,) arrays
                fut_neighbors_list.extend(train_futs[nbr_idx, :, c])   # List of (pred_len,) arrays

        if not hist_neighbors_list:
            continue  # Skip if no valid neighbors

        # Query sequences (average across channels)
        query_hist = np.mean(split_vals[sample_idx], axis=1)  # (seq_len,)
        query_fut = np.mean(split_futs[sample_idx], axis=1)   # (pred_len,)

        # Apply z-score normalization to all sequences
        query_hist = zscore_np(query_hist)
        query_fut = zscore_np(query_fut)
        hist_neighbors_list = [zscore_np(arr) for arr in hist_neighbors_list]
        fut_neighbors_list = [zscore_np(arr) for arr in fut_neighbors_list]

        # Compute mean for residuals
        hist_neighbors_mean = np.mean(hist_neighbors_list, axis=0)  # (seq_len,)
        fut_neighbors_mean = np.mean(fut_neighbors_list, axis=0)   # (pred_len,)

        # Subplot 1: History sequences
        axes[0,0].plot(query_hist, label='Query History', color='blue', linewidth=2)
        for i, hist_nbr in enumerate(hist_neighbors_list[:K]):  # Plot up to K neighbors
            axes[0,0].plot(hist_nbr, label=f'Top-{i+1} History', linestyle='--', alpha=0.7)
        axes[0,0].set_title('History Sequences')
        axes[0,0].legend()
        axes[0,0].grid(True)

        # Subplot 2: Future sequences
        axes[1,0].plot(query_fut, label='Query Future', color='blue', linewidth=2)
        for i, fut_nbr in enumerate(fut_neighbors_list[:K]):  # Plot up to K neighbors
            axes[1,0].plot(fut_nbr, label=f'Top-{i+1} Future', linestyle='--', alpha=0.7)
        axes[1,0].set_title('Future Sequences')
        axes[1,0].legend()
        axes[1,0].grid(True)

        # Subplot 3: History residual
        hist_residual = query_hist - hist_neighbors_mean
        mse_hist = np.mean(hist_residual ** 2)
        axes[0,1].plot(hist_residual, color='green', linewidth=2, label=f'History Residual (MSE: {mse_hist:.4f})')
        axes[0,1].axhline(y=0, color='black', linestyle='-', alpha=0.5)
        axes[0,1].set_title('History Residual (Query - Top-K Mean)')
        axes[0,1].legend()
        axes[0,1].grid(True)

        # Subplot 4: Future residual
        fut_residual = query_fut - fut_neighbors_mean
        mse_fut = np.mean(fut_residual ** 2)
        axes[1,1].plot(fut_residual, color='green', linewidth=2, label=f'Future Residual (MSE: {mse_fut:.4f})')
        axes[1,1].axhline(y=0, color='black', linestyle='-', alpha=0.5)
        axes[1,1].set_title('Future Residual (Query - Top-K Mean)')
        axes[1,1].legend()
        axes[1,1].grid(True)

        # Subplot 5: Power spectrum of history residual
        hist_psd = np.abs(np.fft.fft(hist_residual))**2
        hist_freq = np.fft.fftfreq(len(hist_residual))
        axes[0,2].plot(hist_freq[:len(hist_freq)//2], hist_psd[:len(hist_psd)//2], color='red', linewidth=2)
        axes[0,2].set_title('History Residual Power Spectrum')
        axes[0,2].set_xlabel('Frequency')
        axes[0,2].set_ylabel('Power')
        axes[0,2].grid(True)

        # Subplot 6: Power spectrum of future residual
        fut_psd = np.abs(np.fft.fft(fut_residual))**2
        fut_freq = np.fft.fftfreq(len(fut_residual))
        axes[1,2].plot(fut_freq[:len(fut_freq)//2], fut_psd[:len(fut_psd)//2], color='red', linewidth=2)
        axes[1,2].set_title('Future Residual Power Spectrum')
        axes[1,2].set_xlabel('Frequency')
        axes[1,2].set_ylabel('Power')
        axes[1,2].grid(True)

        plt.tight_layout()
        save_path = os.path.join(viz_root, f'sample_{sample_idx}_analysis.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        if verbose:
            print(f"Saved visualization for sample {sample_idx} to {save_path}")

    summary = {
        'selected_samples': selected_indices,
        'total_samples': N,
        'channels': C,
        'top_k': K,
        'viz_root': viz_root
    }
    
    if verbose:
        print(f"Analysis complete. Visualized {len(selected_indices)} samples.")
    
    return summary

def main():
    parser = argparse.ArgumentParser(description='Build RetrievalBuilder for any dataset with future sequence retrieval')
    # Dataset parameters - now configurable for any dataset
    parser.add_argument('--data', type=str, default='custom', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./data/weather/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='weather.csv', help='data file')
    parser.add_argument('--features', type=str, default='M', help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h', help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--seq_len', type=int, default=192, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--channels', type=str, default=None, help='channels: int or list of ints (e.g., 21 or [0,1,2])')
    parser.add_argument('--dec_in', type=int, default=21, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=21, help='output size')
    parser.add_argument('--hidden_dim', type=int, default=96, help='hidden dimension for embeddings (set to pred_len for identity)')
    parser.add_argument('--topk', type=int, default=5, help='top k neighbors')
    parser.add_argument('--cache_dir', type=str, default='./cache/retrieval_future', help='cache directory for retrieval')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size')
    parser.add_argument('--num_workers', type=int, default=4, help='num workers for data loading')
    parser.add_argument('--embed', type=str, default='timeF', help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--augmentation_ratio', type=int, default=0, help='augmentation ratio')
    parser.add_argument('--retrieval_target', type=str, default='futures', choices=['values', 'futures'], help='Retrieval target: values for history sequences, futures for future sequences')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--viz_root', type=str, default='./logs/future_analysis', help='visualization root directory')
    parser.add_argument('--model_type', type=str, default='identity', choices=['identity', 'power_spectrum', 'phaseformer'], help='model type for encoding sequences')
    parser.add_argument('--phaseformer_ckpt', type=str, default='', help='path to trained PhaseFormer checkpoint')

    args = parser.parse_args()

    # Parse channels
    try:
        # Try to parse as list
        channels = eval(args.channels)
        if isinstance(channels, list):
            channels = [int(c) for c in channels]
        else:
            channels = int(channels)
    except:
        channels = int(args.channels)


    # Set device
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

    # Load datasets
    print("Loading datasets...")
    train_data, train_loader = data_provider(args, 'train')
    vali_data, vali_loader = data_provider(args, 'val')
    test_data, test_loader = data_provider(args, 'test')

    # Create model
    model_channels = channels if isinstance(channels, int) else len(channels)
    if args.model_type == 'identity':
        model = IdentityModel(channels=model_channels, seq_len=args.pred_len)
        hidden_dim = args.pred_len
    elif args.model_type == 'power_spectrum':
        model = PowerSpectrumModel(channels=model_channels, seq_len=args.pred_len)
        hidden_dim = args.pred_len
    elif args.model_type == 'phaseformer':
        model = PhaseFormerModel(args.phaseformer_ckpt, model_channels)
        hidden_dim = model.phaseformer.period_len * model.phaseformer.latent_dim
    else:
        raise ValueError(f"Unknown model_type: {args.model_type}")
    model.to(device)

    # Configure RetrievalBuilder for future retrieval
    rb_config = {
        'seq_len': args.seq_len,
        'pred_len': args.pred_len,
        'channels': channels,
        'hidden_dim': hidden_dim,
        'retrieval_target': args.retrieval_target,  # User-selectable: retrieve on values or futures
        'topk': args.topk,
        'cache_dir': args.cache_dir,
        'device': device,
        'additional_signature': f"model_{args.model_type}",
    }

    # Create and build RetrievalBuilder
    print("Building RetrievalBuilder...")
    rb = RetrievalBuilder(rb_config, model)
    rb.build_if_needed(train_data, vali_data, test_data)

    # Perform retrieval analysis
    print("Running retrieval analysis...")
    result = analyze_topk(rb, split='test', top_k=args.topk, viz_root=args.viz_root, retrieval_target=args.retrieval_target, verbose=True)

    print("Analysis complete. Results saved to:", args.viz_root)
    print("Summary:", result)

if __name__ == '__main__':
    main()