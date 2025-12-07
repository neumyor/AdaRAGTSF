def print_args(args):
    def _fmt(value):
        if isinstance(value, (list, tuple)):
            return '[' + ', '.join(map(str, value)) + ']'
        if isinstance(value, bool):
            return 'True' if value else 'False'
        if value in (None, ''):
            return '-'
        return str(value)

    def _get(name):
        return _fmt(getattr(args, name, '-'))

    def _print_section(title, rows):
        print("\033[1m" + title + "\033[0m")
        for left_label, left_key, right_label, right_key in rows:
            line = f'  {left_label:<20}{_get(left_key):<20}'
            if right_label:
                line += f'{right_label:<20}{_get(right_key):<20}'
            print(line)
        print()

    _print_section('Basic Config', [
        ('Task Name:', 'task_name', 'Is Training:', 'is_training'),
        ('Model ID:', 'model_id', 'Model:', 'model'),
    ])

    _print_section('Data Loader', [
        ('Data:', 'data', 'Root Path:', 'root_path'),
        ('Data Path:', 'data_path', 'Features:', 'features'),
        ('Target:', 'target', 'Freq:', 'freq'),
        ('Log Root:', 'log_root', 'Log Dir:', 'log_dir'),
    ])

    if getattr(args, 'task_name', '') in ['long_term_forecast', 'short_term_forecast']:
        _print_section('Forecasting Window', [
            ('Seq Len:', 'seq_len', 'Label Len:', 'label_len'),
            ('Pred Len:', 'pred_len', 'Seasonal Patterns:', 'seasonal_patterns'),
            ('Inverse:', 'inverse', '', ''),
        ])

    if getattr(args, 'task_name', '') == 'imputation':
        _print_section('Imputation Task', [
            ('Mask Rate:', 'mask_rate', '', ''),
        ])

    if getattr(args, 'task_name', '') == 'anomaly_detection':
        _print_section('Anomaly Detection Task', [
            ('Anomaly Ratio:', 'anomaly_ratio', '', ''),
        ])

    _print_section('Model Architecture', [
        ('Expand:', 'expand', 'Conv Kernel:', 'd_conv'),
        ('Num Kernels:', 'num_kernels', 'Factor:', 'factor'),
        ('Enc In:', 'enc_in', 'Dec In:', 'dec_in'),
        ('C Out:', 'c_out', 'd model:', 'd_model'),
        ('n heads:', 'n_heads', 'e layers:', 'e_layers'),
        ('d layers:', 'd_layers', 'd FF:', 'd_ff'),
        ('Dropout:', 'dropout', 'Embed:', 'embed'),
        ('Activation:', 'activation', 'Use Norm:', 'use_norm'),
    ])

    _print_section('Retrieval Backend', [
        ('Top K:', 'topk', 'Backend:', 'retrieval_backend'),
        ('Normalize Emb:', 'normalize_embeddings', 'Concat Norm Mode:', 'concat_norm_mode'),
        ('Faiss Index:', 'faiss_index', 'Faiss Metric:', 'faiss_metric'),
        ('Faiss nlist:', 'faiss_nlist', 'Faiss nprobe:', 'faiss_nprobe'),
        ('Faiss PQ m:', 'faiss_pq_m', 'Faiss PQ bits:', 'faiss_pq_bits'),
        ('Cache Dir:', 'retrieval_cache_dir', '', ''),
    ])

    _print_section('Candidate Weighting', [
        ('Candidate Tau:', 'candidate_weight_tau', '', ''),
    ])

    _print_section('Optimization', [
        ('Num Workers:', 'num_workers', 'Itr:', 'itr'),
        ('Train Epochs:', 'train_epochs', 'Batch Size:', 'batch_size'),
        ('Patience:', 'patience', 'Learning Rate:', 'learning_rate'),
        ('Description:', 'des', 'Loss:', 'loss'),
        ('Lradj:', 'lradj', 'Use AMP:', 'use_amp'),
        ('Init Checkpoint:', 'init_checkpoint', 'Eval Checkpoint:', 'eval_checkpoint'),
    ])

    _print_section('GPU / Device', [
        ('Use GPU:', 'use_gpu', 'GPU Id:', 'gpu'),
        ('GPU Auto:', 'gpu_auto', 'Strict Physical:', 'strict_physical_device'),
        ('Multi GPU:', 'use_multi_gpu', 'Devices:', 'devices'),
        ('Selected Device:', 'device', '', ''),
    ])

    aug_rows = [
        ('Aug Ratio:', 'augmentation_ratio', 'Seed:', 'seed'),
        ('Extra Tag:', 'extra_tag', '', ''),
    ]
    _print_section('Data Augmentation', aug_rows)

    aug_flags = [
        'jitter', 'scaling', 'permutation', 'randompermutation', 'magwarp', 'timewarp',
        'windowslice', 'windowwarp', 'rotation', 'spawner', 'dtwwarp', 'shapedtwwarp',
        'wdba', 'discdtw', 'discsdtw'
    ]
    enabled = [name for name in aug_flags if getattr(args, name, False)]
    print("\033[1m" + "Augmentation Presets" + "\033[0m")
    print(f'  Enabled: {", ".join(enabled) if enabled else "None"}')
    print()

    _print_section('PatchMLP Options', [
        ('Patch Lens:', 'patch_len', 'Decomp Kernel:', 'decomp_kernel'),
        ('Use RevIN:', 'use_revin', 'RevIN Affine:', 'revin_affine'),
        ('RevIN Eps:', 'revin_eps', '', ''),
    ])

    _print_section('CycleNet Options', [
        ('Cycle:', 'cycle', 'Model Type:', 'model_type'),
    ])

    _print_section('BaselineNR Options', [
        ('Norm Eps:', 'norm_eps', 'Norm Per Channel:', 'norm_per_channel'),
    ])

    _print_section('PhaseFormerRA', [
        ('Checkpoint:', 'phaseformer_ckpt', 'Freeze:', 'freeze_phaseformer'),
    ])

    _print_section('PhaseFormer Hyper', [
        ('Latent Dim:', 'latent_dim', 'Phase Layers:', 'phase_layers'),
        ('Phase Enc Hidden:', 'phase_encoder_hidden', 'Predictor Hidden:', 'predictor_hidden'),
        ('Phase Routers:', 'phase_num_routers', 'Phase Heads:', 'phase_attn_heads'),
        ('Period Len:', 'period_len', '', ''),
    ])

    _print_section('SimpleRA', [
        ('SimpleLinear Ckpt:', 'simplelinear_ckpt', '', ''),
    ])

    _print_section('TimeRAF', [
        ('Grad -> Reranker:', 'grad_to_reranker', 'Rho:', 'rho'),
        ('Tau Teacher:', 'tau_m', 'Tau Student:', 'tau_s'),
        ('Lambda Rerank:', 'lambda_rerank', 'Share Towers:', 'share_towers'),
        ('Tower Dropout:', 'tower_dropout', 'Fusion Hidden:', 'fusion_hidden'),
        ('Fusion Dropout:', 'fusion_dropout', '', ''),
    ])

    _print_section('FutureFusionRA', [
        ('Alpha:', 'alpha', 'Gate Tau:', 'gate_tau'),
        ('Gate Loss Wt:', 'gate_loss_weight', 'KB Stride:', 'kb_stride'),
        ('Gate Hidden:', 'gate_hidden_dim', 'Max Encode Batch:', 'max_encode_batch'),
    ])
