"""
RAFT模型训练和测试的主入口脚本

该脚本提供了RAFT模型的完整训练和测试流程，支持：
- 命令行参数配置
- 随机种子设置以确保实验可重复性
- 模型训练和测试的完整流程
- 多次实验运行支持

使用方法：
    python run.py --data ETTh1 --seq_len 96 --pred_len 96

主要参数：
    --data: 数据集名称
    --seq_len: 输入序列长度
    --pred_len: 预测序列长度
    --n_period: 周期数量
    --topk: Top-K检索数量
"""

import argparse
from argparse import BooleanOptionalAction
import os
import torch
from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from utils.print_args import print_args
import random
import numpy as np

if __name__ == '__main__':
    # 设置随机种子以确保实验的可重复性
    fix_seed = 0
    random.seed(fix_seed)
    np.random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description='RAFT: Retrieval-Augmented Forecasting of Time-series')

    # ============================
    # Basic experiment config
    # ============================
    parser.add_argument('--task_name', type=str, default='long_term_forecast',
                        help='task name, we currently support only long_term_forecast, options:[long_term_forecast]')
    parser.add_argument('--is_training', type=int, default=1, help='status')
    parser.add_argument('--model_id', type=str, default='temp', help='model id')
    parser.add_argument('--model', type=str, default='RAFT',
                        help='model name, options: [RAFT, Baseline, BaselineNR, PhaseFormer, PhaseFormerRA, TimeRAF]')

    # ============================
    # Data paths and dataset config
    # ============================
    parser.add_argument('--data', type=str, required=True, default='ETTh1', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./data/ETT/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--log_root', type=str, default='./logs', help='root directory for experiment logs and checkpoints')
    parser.add_argument('--log_dir', type=str, default='', help='explicit experiment directory under which log.txt and checkpoints/ reside')

    # ============================
    # Forecasting window config
    # ============================
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)

    # ============================
    # Task-specific (imputation / anomaly)
    # ============================
    parser.add_argument('--mask_rate', type=float, default=0.25, help='mask ratio')

    # anomaly detection task
    parser.add_argument('--anomaly_ratio', type=float, default=0.25, help='prior anomaly ratio (%)')

    # ============================
    # Model architecture (common transformer-like params; not all models use all)
    # ============================
    parser.add_argument('--expand', type=int, default=2, help='expansion factor for Mamba')
    parser.add_argument('--d_conv', type=int, default=4, help='conv kernel size for Mamba')
    parser.add_argument('--top_k', type=int, default=5, help='for TimesBlock')
    parser.add_argument('--num_kernels', type=int, default=6, help='for Inception')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=16, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=2, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=32, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--channel_independence', type=int, default=1,
                        help='0: channel dependence 1: channel independence for FreTS model')
    parser.add_argument('--decomp_method', type=str, default='moving_avg',
                        help='method of series decompsition, only support moving_avg or dft_decomp')
    parser.add_argument('--use_norm', type=int, default=1, help='whether to use normalize; True 1 False 0')
    parser.add_argument('--down_sampling_layers', type=int, default=0, help='num of down sampling layers')
    parser.add_argument('--down_sampling_window', type=int, default=1, help='down sampling window size')
    parser.add_argument('--down_sampling_method', type=str, default=None,
                        help='down sampling method, only support avg, max, conv')
    parser.add_argument('--seg_len', type=int, default=48,
                        help='the length of segmen-wise iteration of SegRNN')
    parser.add_argument(
        '--output_attention', action='store_true',
        help='whether to output attention in ecoder'
    )
    parser.add_argument(
        '--n_period', type=int, default=3,
        help='Number of Periods'
    )
    parser.add_argument(
        '--topm', type=int, default=20,
        help='Number of Retrievals (legacy)'
    )
    # For TimeRAF and other components that expect `topk` explicitly
    parser.add_argument(
        '--topk', type=int, default=20,
        help='Top-K for retrieval (used by TimeRAF)'
    )

    # ============================
    # Retrieval backend options (shared by RAFT/PhaseFormerRA/TimeRAF etc.)
    # ============================
    parser.add_argument('--retrieval_backend', type=str, default='default',
                        help='retrieval backend: [default|faiss|mse|cosine|torch]')
    parser.add_argument('--normalize_embeddings', type=bool, default=False, help='whether retrieval on normalized vectors')
    parser.add_argument('--faiss_index', type=str, default='ivf_flat',
                        help='faiss index type: [flat|ivf_flat|ivf_pq]')
    parser.add_argument('--faiss_metric', type=str, default='l2',
                        help='faiss metric: [l2|ip] (ip with normalized vectors equals cosine)')
    parser.add_argument('--faiss_nlist', type=int, default=4096, help='faiss IVF nlist')
    parser.add_argument('--faiss_nprobe', type=int, default=16, help='faiss IVF nprobe at query time')
    parser.add_argument('--faiss_pq_m', type=int, default=64, help='faiss PQ m (subquantizers)')
    parser.add_argument('--faiss_pq_bits', type=int, default=8, help='faiss PQ bits per code')
    parser.add_argument('--retrieval_cache_dir', type=str, default='./cache/retrieval',
                        help='directory to store retrieval caches and indices')

    # Candidate weighting options
    parser.add_argument('--candidate_weight_tau', type=float, default=0.1,
                        help='Temperature τ for candidate softmax weighting at model-level (e.g., RAFT)')

    # ============================
    # BaselineNR normalization options
    # ============================
    parser.add_argument('--norm_eps', type=float, default=1e-6, help='epsilon for normalization std clamp')
    parser.add_argument('--norm_per_channel', type=int, default=1, help='1: per-channel zscore, 0: overall')

    # ============================
    # PhaseFormerRA options
    # ============================
    parser.add_argument('--phaseformer_ckpt', type=str, default='/home/niuyiming/RAFT/checkpoints/long_term_forecast_temp_PhaseFormer_ETTh1_ftM_sl96_ll48_pl96_dm512_nh8_el2_dl1_df2048_expand2_dc4_fc1_ebtimeF_dtTrue_test_0/checkpoint.pth', help='path to trained PhaseFormer checkpoint')
    parser.add_argument('--freeze_phaseformer', type=int, default=1, help='freeze PhaseFormer weights in PhaseFormerRA')

    # ============================
    # SimpleRA / SimpleLinear compatibility
    # ============================
    parser.add_argument('--simplelinear_ckpt', type=str, default='', help='path to a trained SimpleLinear checkpoint to initialize SimpleRA encoder/decoder')

    # ============================
    # TimeRAF options
    # ============================
    parser.add_argument('--grad_to_reranker', type=int, default=1, help='1: main loss updates reranker via alpha; 0: block')
    parser.add_argument('--rho', type=float, default=0.2,
                        help='Candidate augmentation probability for TimeRAF (0.0 disables)')
    parser.add_argument('--tau_m', type=float, default=1.0,
                        help='Teacher softmax temperature for TimeRAF rerank KL')
    parser.add_argument('--tau_s', type=float, default=1.0,
                        help='Reranker softmax temperature for TimeRAF scores')
    parser.add_argument('--lambda_rerank', type=float, default=0.5,
                        help='Weight of rerank KL auxiliary loss in TimeRAF')
    parser.add_argument('--share_towers', action=BooleanOptionalAction, default=True,
                        help='Share twin-tower MLP weights in TimeRAF reranker (default: True)')
    parser.add_argument('--tower_dropout', type=float, default=0.0,
                        help='Dropout rate for TimeRAF reranker towers')
    # For fusion_hidden, choose a robust default that matches TimeRAF internal min/max heuristic for our config.
    # For Weather defaults (period_len≈24, enc_in=21, latent_dim=4), flat_dim≈2016, fusion_hidden≈1024.
    parser.add_argument('--fusion_hidden', type=int, default=1024,
                        help='Hidden size of TimeRAF fusion MLP (set explicitly to avoid None)')
    parser.add_argument('--fusion_dropout', type=float, default=0.0,
                        help='Dropout rate for TimeRAF fusion MLP')

    # ============================
    # PhaseFormer hyperparameters (shared by PhaseFormer/PhaseFormerRA/TimeRAF)
    # ============================
    parser.add_argument('--latent_dim', type=int, default=128, help='PhaseFormer latent dimension D')
    parser.add_argument('--phase_layers', type=int, default=1, help='Number of cross-phase routing layers')
    parser.add_argument('--phase_encoder_hidden', type=int, default=16, help='Hidden size of phase encoder MLP')
    parser.add_argument('--predictor_hidden', type=int, default=32, help='Hidden size of phase predictor MLP')
    parser.add_argument('--phase_num_routers', type=int, default=4, help='Number of routers used in routing attention')
    parser.add_argument('--phase_attn_heads', type=int, default=4, help='Number of attention heads in routing attention')

    # FutureFusionRA options
    parser.add_argument('--alpha', type=float, default=0.5,
                        help='fusion weight: neighbors vs backbone prediction')
    parser.add_argument('--gate_tau', type=float, default=1.0,
                        help='temperature for gate supervision softmax over K')
    parser.add_argument('--gate_loss_weight', type=float, default=0.5,
                        help='weight for gate supervision auxiliary loss')
    parser.add_argument('--kb_stride', type=int, default=4,
                        help='stride for downsampling train corpus used for retrieval')
    parser.add_argument('--gate_hidden_dim', type=int, default=128,
                        help='hidden size of gate MLP')
    parser.add_argument('--max_encode_batch', type=int, default=2048,
                        help='max batch size per encode pass to limit peak memory')

    # ============================
    # Optimization / training loop
    # ============================
    parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=10, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='MSE', help='loss function')
    parser.add_argument('--lradj', type=str, default='none', help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # ============================
    # GPU / device selection
    # ============================
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=None, help='gpu id to use; overrides auto if provided')
    parser.add_argument('--gpu_auto', action=BooleanOptionalAction, default=True,
                        help='auto-pick least busy GPU; use --no-gpu_auto to disable')
    parser.add_argument('--strict_physical_device', action=BooleanOptionalAction, default=False,
                        help='verify selected physical GPU ordinal is valid; use --no-strict_physical_device to disable')
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

    # ============================
    # TimeBase / LatentMeanRA specific
    # ============================
    parser.add_argument('--period_len', type=int, default=24, help='TimeBase period length (P)')
    parser.add_argument('--basis_num', type=int, default=8, help='TimeBase basis count (B), H=P*B')
    parser.add_argument('--hidden_dim', type=int, default=192, help='LatentMeanRA backbone hidden dim H (must equal P*B)')
    parser.add_argument('--ckpt_path', type=str, default='', help='Path to backbone checkpoint for LatentMeanRA')

    # ============================
    # De-stationary projector params and evaluation options
    # ============================
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')

    # metrics (dtw)
    parser.add_argument('--use_dtw', type=bool, default=False, 
                        help='the controller of using dtw metric (dtw is time consuming, not suggested unless necessary)')
    
    # ============================
    # Data augmentation
    # ============================
    parser.add_argument('--augmentation_ratio', type=int, default=0, help="How many times to augment")
    parser.add_argument('--seed', type=int, default=0, help="Randomization seed")
    parser.add_argument('--jitter', default=False, action="store_true", help="Jitter preset augmentation")
    parser.add_argument('--scaling', default=False, action="store_true", help="Scaling preset augmentation")
    parser.add_argument('--permutation', default=False, action="store_true", help="Equal Length Permutation preset augmentation")
    parser.add_argument('--randompermutation', default=False, action="store_true", help="Random Length Permutation preset augmentation")
    parser.add_argument('--magwarp', default=False, action="store_true", help="Magnitude warp preset augmentation")
    parser.add_argument('--timewarp', default=False, action="store_true", help="Time warp preset augmentation")
    parser.add_argument('--windowslice', default=False, action="store_true", help="Window slice preset augmentation")
    parser.add_argument('--windowwarp', default=False, action="store_true", help="Window warp preset augmentation")
    parser.add_argument('--rotation', default=False, action="store_true", help="Rotation preset augmentation")
    parser.add_argument('--spawner', default=False, action="store_true", help="SPAWNER preset augmentation")
    parser.add_argument('--dtwwarp', default=False, action="store_true", help="DTW warp preset augmentation")
    parser.add_argument('--shapedtwwarp', default=False, action="store_true", help="Shape DTW warp preset augmentation")
    parser.add_argument('--wdba', default=False, action="store_true", help="Weighted DBA preset augmentation")
    parser.add_argument('--discdtw', default=False, action="store_true", help="Discrimitive DTW warp preset augmentation")
    parser.add_argument('--discsdtw', default=False, action="store_true", help="Discrimitive shapeDTW warp preset augmentation")
    parser.add_argument('--extra_tag', type=str, default="", help="Anything extra")

    args = parser.parse_args()
    # Unify top-K: prefer topk; keep topm for legacy scripts
    try:
        if hasattr(args, 'topk') and hasattr(args, 'topm'):
            # If both provided, argparse cannot tell which user set; prefer topk value
            # Ensure downstream configs always see topk
            setattr(args, 'topk', args.topk if args.topk is not None else args.topm)
            # Keep topm equal to topk for any legacy references
            setattr(args, 'topm', args.topk)
    except Exception:
        pass
    # args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False
    args.use_gpu = True if torch.cuda.is_available() else False

    # Centralized GPU selection
    def _auto_pick_gpu(default: int = 0) -> int:
        try:
            import subprocess, json
            query = subprocess.check_output([
                'nvidia-smi',
                '--query-gpu=index,memory.used,memory.total,utilization.gpu',
                '--format=csv,noheader,nounits'
            ], stderr=subprocess.DEVNULL).decode().strip().split('\n')
            stats = []
            for line in query:
                parts = [p.strip() for p in line.split(',')]
                if len(parts) < 4:
                    continue
                idx, mem_used, mem_total, util = int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
                load = 0.7 * (mem_used / max(mem_total, 1.0)) + 0.3 * (util / 100.0)
                stats.append((load, idx))
            if not stats:
                return default
            stats.sort(key=lambda x: x[0])
            return stats[0][1]
        except Exception:
            return default

    # Centralized and authoritative device selection (single place)
    if args.use_gpu and torch.cuda.is_available():
        # Resolve gpu id
        if args.gpu is None:
            if getattr(args, 'gpu_auto', False):
                args.gpu = _auto_pick_gpu(0)
            else:
                env_gpu = os.environ.get('GPU_ID')
                if env_gpu is not None and env_gpu.strip() != '':
                    try:
                        args.gpu = int(env_gpu)
                    except Exception:
                        raise SystemExit(f"Invalid GPU_ID env var: {env_gpu}")
                else:
                    raise SystemExit("--no-gpu_auto provided but no --gpu given (and GPU_ID env not set)")
        # Build the final device string (physical index), and attach to args
        if getattr(args, 'use_multi_gpu', False):
            primary = str(args.devices).split(',')[0]
            args.device = f'cuda:{primary}'
        else:
            args.device = f'cuda:{args.gpu}'
        print(f"CUDA available: True, selected device: {args.device}")
    else:
        args.device = 'cpu'
        print("CUDA available: False or disabled, selected device: cpu")

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        if args.gpu is None:
            args.gpu = args.device_ids[0]

    print('Args in experiment:')
    print_args(args)

    if args.task_name == 'long_term_forecast':
        Exp = Exp_Long_Term_Forecast
    else:
        # We support only long term forecasting.
        assert(0)

    if args.is_training:
        for ii in range(args.itr):
            # setting record of experiments
            exp = Exp(args)  # set experiments
            setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_{}_{}'.format(
                args.task_name,
                args.model_id,
                args.model,
                args.data,
                args.features,
                args.seq_len,
                args.label_len,
                args.pred_len,
                args.d_model,
                args.n_heads,
                args.e_layers,
                args.d_layers,
                args.d_ff,
                args.expand,
                args.d_conv,
                args.factor,
                args.embed,
                args.distil,
                args.des, ii)

            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting)
            torch.cuda.empty_cache()
    else:
        ii = 0
        setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_{}_{}'.format(
            args.task_name,
            args.model_id,
            args.model,
            args.data,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.d_model,
            args.n_heads,
            args.e_layers,
            args.d_layers,
            args.d_ff,
            args.expand,
            args.d_conv,
            args.factor,
            args.embed,
            args.distil,
            args.des, ii)

        exp = Exp(args)  # set experiments
        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=0)
        torch.cuda.empty_cache()
