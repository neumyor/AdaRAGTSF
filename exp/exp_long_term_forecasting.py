from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import numpy as np
import copy
from utils.dtw_metric import dtw,accelerated_dtw
from utils.augmentation import run_augmentation,run_augmentation_single
import logging
import sys
from types import SimpleNamespace

logger = logging.getLogger(__name__)
# Models that use retrieval/memory precomputation and custom forward signature
RETRIEVAL_MODELS = {
    "RAFT",
    "Baseline",
    "BaselineNR",
    "PhaseFormerRA",
    "TimeRAF",
    "SimpleRA",
    "LatentMeanRA",
    "FutureFusionRA",
    "ConcatRetrievalRA",
    "ConcatRA",
    "ConcatGateRA",
    "CycleNet",
    "PosEmbRA",
}

warnings.filterwarnings('ignore')


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast, self).__init__(args)

    def _init_logger(self, log_path: str):
        """Initialize file logger to the given path (idempotent)."""
        global logger
        if not log_path:
            return
        # Ensure parent directory exists
        try:
            parent = os.path.dirname(log_path)
            if parent and not os.path.exists(parent):
                os.makedirs(parent, exist_ok=True)
        except Exception:
            pass
        logger.setLevel(logging.INFO)
        # Remove existing FileHandlers to avoid duplicate writes
        for h in list(logger.handlers):
            if isinstance(h, logging.FileHandler):
                logger.removeHandler(h)
                try:
                    h.close()
                except Exception:
                    pass
        fh = logging.FileHandler(log_path)
        fmt = logging.Formatter(fmt='%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    # --- Tee stdout/stderr to both console and a log file ---
    class _Tee:
        def __init__(self, fp, orig):
            self.fp = fp
            self.orig = orig
        def write(self, data):
            try:
                self.fp.write(data)
            except Exception:
                pass
            try:
                self.orig.write(data)
            except Exception:
                pass
        def flush(self):
            try:
                self.fp.flush()
            except Exception:
                pass
            try:
                self.orig.flush()
            except Exception:
                pass

    def _open_tee(self, log_path: str):
        if not log_path:
            return
        parent = os.path.dirname(log_path)
        if parent and not os.path.exists(parent):
            os.makedirs(parent, exist_ok=True)
        self._log_fp = open(log_path, 'a')
        self._orig_stdout = sys.stdout
        self._orig_stderr = sys.stderr
        sys.stdout = self._Tee(self._log_fp, self._orig_stdout)
        sys.stderr = self._Tee(self._log_fp, self._orig_stderr)

    def _close_tee(self):
        try:
            if hasattr(self, '_log_fp') and self._log_fp:
                sys.stdout = getattr(self, '_orig_stdout', sys.__stdout__)
                sys.stderr = getattr(self, '_orig_stderr', sys.__stderr__)
                self._log_fp.close()
                self._log_fp = None
        except Exception:
            pass

    def _resolve_checkpoint_path(self) -> str:
        """Return normalized checkpoint path when init/eval checkpoints are requested."""
        init_ckpt = (getattr(self.args, 'init_checkpoint', '') or '').strip()
        if init_ckpt:
            resolved = os.path.abspath(os.path.expanduser(init_ckpt))
        elif getattr(self.args, 'is_training', 1) == 0:
            eval_ckpt = (getattr(self.args, 'eval_checkpoint', '') or '').strip()
            resolved = os.path.abspath(os.path.expanduser(eval_ckpt)) if eval_ckpt else ''
        else:
            resolved = ''

        if not resolved:
            return ''
        if not os.path.isfile(resolved):
            raise FileNotFoundError(f"Checkpoint file not found: {resolved}")

        # Persist normalized path for downstream consumers
        setattr(self.args, 'init_checkpoint', resolved)
        return resolved

    def _build_model_from_checkpoint(self, ckpt_path: str) -> nn.Module:
        try:
            checkpoint_obj = torch.load(ckpt_path, map_location='cpu')
        except Exception as exc:
            raise RuntimeError(f"Failed to load checkpoint '{ckpt_path}': {exc}") from exc

        state_dict = (
            checkpoint_obj.get('state_dict')
            if isinstance(checkpoint_obj, dict) and 'state_dict' in checkpoint_obj
            else checkpoint_obj
        )

        meta_model = checkpoint_obj.get('model_name') if isinstance(checkpoint_obj, dict) else None
        init_args = checkpoint_obj.get('init_args') if isinstance(checkpoint_obj, dict) else None

        target_model = meta_model or self.args.model
        if target_model not in self.model_dict:
            raise KeyError(f"Unknown model '{target_model}' from checkpoint; available: {list(self.model_dict.keys())}")

        if init_args:
            model_args = SimpleNamespace(**init_args)
        else:
            model_args = self.args

        model_cls = self.model_dict[target_model]
        model = model_cls.Model(model_args).float()

        try:
            model.load_state_dict(state_dict)
        except Exception as exc:
            raise RuntimeError(
                f"Checkpoint weights from '{ckpt_path}' are incompatible with model '{target_model}'"
            ) from exc

        info_msg = f"Loaded checkpoint weights from {ckpt_path}"
        if meta_model and meta_model != self.args.model:
            info_msg += f" (ckpt model={meta_model}, cli model={self.args.model})"
        print(info_msg)

        self.ckpt_meta = {
            'model_name': meta_model,
            'init_args': init_args,
        } if meta_model and init_args else None

        return model

    def _build_model(self):
        ckpt_path = self._resolve_checkpoint_path()
        if ckpt_path:
            model = self._build_model_from_checkpoint(ckpt_path)
        else:
            model = self.model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)

        # Instantiate datasets/loaders ONCE and reuse for training/validation/testing
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        # Store for reuse to avoid subtle length drifts between multiple instantiations
        self.train_data, self.train_loader = train_data, train_loader
        self.vali_data, self.vali_loader = vali_data, vali_loader
        self.test_data, self.test_loader = test_data, test_loader

        # Conditionally prepare retrieval datasets if the model supports it
        backend = model.module if isinstance(model, nn.DataParallel) else model
        if hasattr(backend, 'prepare_dataset') and callable(getattr(backend, 'prepare_dataset')):
            backend.prepare_dataset(self.train_data, self.vali_data, self.test_data)

        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        loss_name = str(getattr(self.args, 'loss', 'MSE')).strip().upper()
        if loss_name in {'MAE', 'L1'}:
            criterion = nn.L1Loss()
        elif loss_name in {'MSE', 'L2'}:
            criterion = nn.MSELoss()
        else:
            raise ValueError(f"Unsupported loss '{loss_name}'. Use MSE or MAE.")
        return criterion

    def _resolve_train_difficulty(self, index: torch.Tensor) -> torch.Tensor:
        backend = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        lookup = getattr(backend, 'sample_difficulty', None)
        if isinstance(lookup, dict):
            train_lookup = lookup.get('train')
            if train_lookup is not None:
                idx_cpu = index.detach().to('cpu', dtype=torch.long)
                values = train_lookup[idx_cpu]
                return values.to(device=self.device, dtype=torch.float32)
        return torch.zeros(index.shape[0], device=self.device, dtype=torch.float32)

    def _compute_train_loss(self, outputs: torch.Tensor, batch_y: torch.Tensor, index: torch.Tensor, epoch: int | None = None) -> torch.Tensor:
        loss_name = str(getattr(self.args, 'loss', 'MSE')).strip().upper()
        mode = str(getattr(self.args, 'loss_weighting_mode', 'none') or 'none').strip().lower()
        warmup_epochs = int(getattr(self.args, 'loss_weight_warmup_epochs', 0) or 0)
        if epoch is not None and epoch < warmup_epochs:
            mode = 'none'
        if mode == 'none':
            if loss_name in {'MAE', 'L1'}:
                return torch.mean(torch.abs(outputs - batch_y))
            return torch.mean((outputs - batch_y) ** 2)

        difficulty = self._resolve_train_difficulty(index)
        if loss_name in {'MAE', 'L1'}:
            per_sample = torch.mean(torch.abs(outputs - batch_y), dim=(1, 2))
        else:
            per_sample = torch.mean((outputs - batch_y) ** 2, dim=(1, 2))

        if mode == 'linear':
            alpha = float(getattr(self.args, 'loss_weight_alpha', 0.0))
            weights = 1.0 + alpha * difficulty
        elif mode == 'threshold':
            thr = float(getattr(self.args, 'loss_weight_threshold', 0.5))
            hi = float(getattr(self.args, 'loss_weight_high', 1.5))
            lo = float(getattr(self.args, 'loss_weight_low', 1.0))
            weights = torch.where(difficulty >= thr, torch.full_like(difficulty, hi), torch.full_like(difficulty, lo))
        else:
            raise ValueError(f"Unsupported loss_weighting_mode '{mode}'.")

        weighted = per_sample * weights
        return weighted.mean()

    def vali(self, data, loader, criterion, mode='valid'):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (index, batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.model in RETRIEVAL_MODELS:
                    outputs = self.model(batch_x, index, mode=mode)
                else:
                    if self.args.use_amp:
                        with torch.cuda.amp.autocast():
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                        
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach().cpu()
                true = batch_y.detach().cpu()

                loss = criterion(pred, true)

                total_loss.append(loss)
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        # Reuse datasets/loaders created in _build_model to ensure index alignment with cached retrievals
        train_data = getattr(self, 'train_data', None)
        train_loader = getattr(self, 'train_loader', None)
        vali_data = getattr(self, 'vali_data', None)
        vali_loader = getattr(self, 'vali_loader', None)
        test_data = getattr(self, 'test_data', None)
        test_loader = getattr(self, 'test_loader', None)

        # Fallback (should not happen in normal flow) – keep old behavior if not present
        if train_data is None or train_loader is None:
            train_data, train_loader = self._get_data(flag='train')
        if vali_data is None or vali_loader is None:
            vali_data, vali_loader = self._get_data(flag='val')
        if test_data is None or test_loader is None:
            test_data, test_loader = self._get_data(flag='test')

        # Determine experiment directory (log_root/log_dir + setting) and checkpoints path
        exp_dir = self.args.log_dir if getattr(self.args, 'log_dir', '') else os.path.join(self.args.log_root, setting)
        if not os.path.exists(exp_dir):
            os.makedirs(exp_dir, exist_ok=True)
        ckpt_dir = os.path.join(exp_dir, 'checkpoints')
        if not os.path.exists(ckpt_dir):
            os.makedirs(ckpt_dir, exist_ok=True)

        # Setup logger and tee to file (EXP_DIR/log.txt)
        log_path = os.path.join(exp_dir, 'log.txt')
        self._init_logger(log_path)
        self._open_tee(log_path)

        time_now = time.time()

        train_steps = len(train_loader)
#         early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        # If model signals not to train (e.g., all params frozen), skip training
        backend = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        if hasattr(backend, 'should_train') and not getattr(backend, 'should_train'):
            print('Model parameters are all frozen. Skipping training and running test directly.')
            return self.test(setting)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        best_valid_loss = float('inf')
        best_model = None
            
        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            for i, (index, batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder
                aux_loss = 0.0  # default for models without auxiliary losses
                if self.args.model in RETRIEVAL_MODELS:
                    # Prefer passing y_true if the model supports it
                    try:
                        outputs = self.model(batch_x, index, mode='train', y_true=batch_y)
                    except TypeError:
                        outputs = self.model(batch_x, index, mode='train')
                    # Allow models like TimeRAF to return (y_hat, aux_loss)
                    if isinstance(outputs, (list, tuple)) and len(outputs) == 2:
                        outputs, aux_loss = outputs
                    else:
                        aux_loss = 0.0
                else:
                    if self.args.use_amp:
                        with torch.cuda.amp.autocast():
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                loss = self._compute_train_loss(outputs, batch_y, index, epoch=epoch)
                # Add auxiliary rerank loss if provided
                if isinstance(aux_loss, torch.Tensor):
                    loss = loss + aux_loss
                elif isinstance(aux_loss, (float, int)) and aux_loss != 0.0:
                    loss = loss + torch.tensor(aux_loss, device=self.device, dtype=loss.dtype)
                train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion, mode='valid')
            test_loss = self.vali(test_data, test_loader, criterion, mode='test')

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))

            adjust_learning_rate(model_optim, epoch + 1, self.args)
            
            if vali_loss < best_valid_loss:
                print(f'Validation loss improved ({best_valid_loss:.7f} --> {vali_loss:.7f}).  Saving model ...')
                best_model = copy.deepcopy(self.model)
                best_valid_loss = vali_loss
                
        best_model_path = os.path.join(ckpt_dir, 'checkpoint.pth')
        # Save checkpoint with metadata: model type and initialization args
        def _serialize_value(v):
            import numpy as _np
            import torch as _torch
            if isinstance(v, (int, float, str, bool)) or v is None:
                return v
            if isinstance(v, (list, tuple)):
                return [ _serialize_value(x) for x in v ]
            if isinstance(v, dict):
                return { k: _serialize_value(val) for k, val in v.items() }
            if isinstance(v, (_np.integer, _np.floating)):
                return v.item()
            if isinstance(v, _torch.device):
                return str(v)
            # Fallback to string for unsupported types
            return str(v)

        try:
            args_dict = { k: _serialize_value(v) for k, v in vars(self.args).items() }
        except Exception:
            # Very defensive: if vars(self.args) fails, fall back to empty
            args_dict = {}

        torch.save({
            'model_name': self.args.model,
            'init_args': args_dict,
            'state_dict': (best_model.module.state_dict() if isinstance(best_model, nn.DataParallel) else best_model.state_dict()),
        }, best_model_path)
        # Note: we keep best_model in-memory for returning

        # Close tee
        self._close_tee()

#         return self.model
        return best_model

    def test(self, setting, test=1):
        # Prefer using the cached test/validation dataset/loader from _build_model; fallback if absent
        test_data = getattr(self, 'test_data', None)
        test_loader = getattr(self, 'test_loader', None)
        if test_data is None or test_loader is None:
            test_data, test_loader = self._get_data(flag='test')
        vali_data = getattr(self, 'vali_data', None)
        vali_loader = getattr(self, 'vali_loader', None)
        if vali_data is None or vali_loader is None:
            vali_data, vali_loader = self._get_data(flag='val')
        train_data = getattr(self, 'train_data', None)
        train_loader = getattr(self, 'train_loader', None)
        if train_data is None or train_loader is None:
            train_data, train_loader = self._get_data(flag='train')
        # Always determine EXP_DIR and setup logger for test
        exp_dir = self.args.log_dir if getattr(self.args, 'log_dir', '') else os.path.join(self.args.log_root, setting)
        if not os.path.exists(exp_dir):
            os.makedirs(exp_dir, exist_ok=True)
        ckpt_dir = os.path.join(exp_dir, 'checkpoints')
        log_path = os.path.join(exp_dir, 'log.txt')
        self._init_logger(log_path)
        self._open_tee(log_path)
        if test:
            load_dir = ckpt_dir
            print('loading model from', load_dir)
            loaded_obj = torch.load(os.path.join(load_dir, 'checkpoint.pth'), map_location=self.device)
            if isinstance(loaded_obj, dict) and 'state_dict' in loaded_obj:
                state_dict = loaded_obj['state_dict']
            else:
                # Backward compatibility with older checkpoints that saved raw state_dict
                state_dict = loaded_obj
            self.model.load_state_dict(state_dict)


        def _collect_predictions(
            data_obj,
            data_loader,
            mode,
            save_visuals=False,
            visual_dir=None,
            log_shapes=False,
            capture_neighbors=False,
        ):
            preds, trues, inputs = [], [], []
            neighbor_hists, neighbor_futs = [], []
            collected_indices = []
            self.model.eval()
            with torch.no_grad():
                for i, (index, batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(data_loader):
                    batch_x = batch_x.float().to(self.device)
                    batch_y = batch_y.float().to(self.device)

                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)

                    dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                    dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                    if self.args.model in RETRIEVAL_MODELS:
                        if capture_neighbors:
                            model_out = self.model(
                                batch_x,
                                index,
                                mode=mode,
                                return_neighbors=True,
                            )
                            nbr_hist = None
                            nbr_fut = None
                            if isinstance(model_out, (tuple, list)):
                                outputs = model_out[0]
                                if len(model_out) > 1:
                                    nbr_hist = model_out[1]
                                if len(model_out) > 2:
                                    nbr_fut = model_out[2]
                            else:
                                outputs = model_out

                            if nbr_hist is not None:
                                neighbor_hists.append(nbr_hist.detach().cpu().numpy())
                            if nbr_fut is not None:
                                neighbor_futs.append(nbr_fut.detach().cpu().numpy())
                        else:
                            outputs = self.model(batch_x, index, mode=mode)
                    else:
                        if self.args.use_amp:
                            with torch.cuda.amp.autocast():
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, :]
                    batch_y = batch_y[:, -self.args.pred_len:, :].to(self.device)
                    outputs = outputs.detach().cpu().numpy()
                    batch_y = batch_y.detach().cpu().numpy()
                    input_x = batch_x.detach().cpu().numpy()
                    if data_obj.scale and self.args.inverse:
                        shape = outputs.shape
                        outputs = data_obj.inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                        batch_y = data_obj.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)
                        input_shape = input_x.shape
                        input_x = data_obj.inverse_transform(input_x.reshape(input_shape[0] * input_shape[1], -1)).reshape(input_shape)

                    outputs = outputs[:, :, f_dim:]
                    batch_y = batch_y[:, :, f_dim:]
                    input_x = input_x[:, :, f_dim:]

                    preds.append(outputs)
                    trues.append(batch_y)
                    inputs.append(input_x)

                    # Keep track of dataset indices for downstream analysis/debugging
                    if index is not None:
                        if torch.is_tensor(index):
                            collected_indices.append(index.detach().cpu().numpy())
                        else:
                            collected_indices.append(np.asarray(index))

                    if save_visuals and visual_dir and i % 20 == 0:
                        input_data = batch_x.detach().cpu().numpy()
                        if data_obj.scale and self.args.inverse:
                            shape = input_data.shape
                            input_data = data_obj.inverse_transform(input_data.reshape(shape[0] * shape[1], -1)).reshape(shape)
                        gt = np.concatenate((input_data[0, :, -1], batch_y[0, :, -1]), axis=0)
                        pd = np.concatenate((input_data[0, :, -1], outputs[0, :, -1]), axis=0)
                        visual(gt, pd, os.path.join(visual_dir, f'{mode}_{i}.pdf'))

            preds = np.concatenate(preds, axis=0)
            trues = np.concatenate(trues, axis=0)
            inputs = np.concatenate(inputs, axis=0)
            if log_shapes:
                print(f'{mode} shape:', preds.shape, trues.shape, inputs.shape)
            preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
            trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
            inputs = inputs.reshape(-1, inputs.shape[-2], inputs.shape[-1])
            if log_shapes:
                print(f'{mode} shape:', preds.shape, trues.shape, inputs.shape)
            if capture_neighbors and neighbor_hists and neighbor_futs:
                neighbor_hists = np.concatenate(neighbor_hists, axis=0)
                neighbor_futs = np.concatenate(neighbor_futs, axis=0)
            else:
                neighbor_hists = None
                neighbor_futs = None
            if collected_indices:
                indices = np.concatenate(collected_indices, axis=0)
            else:
                indices = np.array([], dtype=np.int64)
            return preds, trues, inputs, neighbor_hists, neighbor_futs, indices

        # result save
        folder_path = os.path.join(exp_dir, 'results') + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        test_preds, test_trues, test_inputs, test_neighbor_hist, test_neighbor_fut, test_indices = _collect_predictions(
            test_data,
            test_loader,
            mode='test',
            save_visuals=False,
            visual_dir=folder_path,
            log_shapes=True,
            capture_neighbors=(self.args.model in RETRIEVAL_MODELS),
        )
        vali_preds, vali_trues, vali_inputs, _, _, vali_indices = _collect_predictions(
            vali_data,
            vali_loader,
            mode='valid',
            save_visuals=False,
            visual_dir=None,
            log_shapes=False,
            capture_neighbors=False,
        )
        train_preds, train_trues, train_inputs, _, _, train_indices = _collect_predictions(
            train_data,
            train_loader,
            mode='train',
            save_visuals=False,
            visual_dir=None,
            log_shapes=False,
            capture_neighbors=False,
        )
        
        # dtw calculation
        if self.args.use_dtw:
            dtw_list = []
            manhattan_distance = lambda x, y: np.abs(x - y)
            for i in range(test_preds.shape[0]):
                x = test_preds[i].reshape(-1,1)
                y = test_trues[i].reshape(-1,1)
                if i % 100 == 0:
                    print("calculating dtw iter:", i)
                d, _, _, _ = accelerated_dtw(x, y, dist=manhattan_distance)
                dtw_list.append(d)
            dtw = np.array(dtw_list).mean()
        else:
            dtw = -999

        test_mae, test_mse, test_rmse, test_mape, test_mspe = metric(test_preds, test_trues)
        val_mae, val_mse, val_rmse, val_mape, val_mspe = metric(vali_preds, vali_trues)
        train_mae, train_mse, train_rmse, train_mape, train_mspe = metric(train_preds, train_trues)
        print('Train -> mse:{}, mae:{}'.format(train_mse, train_mae))
        print('Validation -> mse:{}, mae:{}'.format(val_mse, val_mae))
        print('Test -> mse:{}, mae:{}, dtw:{}'.format(test_mse, test_mae, dtw))
        f = open("result_long_term_forecast.txt", 'a')
        f.write(setting + "  \n")
        f.write('test_mse:{}, test_mae:{}, dtw:{} | train_mse:{}, train_mae:{} | val_mse:{}, val_mae:{}'.format(test_mse, test_mae, dtw, train_mse, train_mae, val_mse, val_mae))
        f.write('\n')
        f.write('\n')
        f.close()

        np.save(folder_path + 'test_metrics.npy', np.array([test_mae, test_mse, test_rmse, test_mape, test_mspe]))
        np.save(folder_path + 'test_pred.npy', test_preds)
        np.save(folder_path + 'test_true.npy', test_trues)
        # np.save(folder_path + 'test_input.npy', test_inputs)
        np.save(folder_path + 'test_indices.npy', test_indices)
        if test_neighbor_hist is not None and test_neighbor_fut is not None:
            np.save(os.path.join(folder_path, 'test_neighbor_hist.npy'), test_neighbor_hist)
            np.save(os.path.join(folder_path, 'test_neighbor_fut.npy'), test_neighbor_fut)

        np.save(os.path.join(folder_path, 'val_metrics.npy'), np.array([val_mae, val_mse, val_rmse, val_mape, val_mspe]))
        np.save(os.path.join(folder_path, 'val_pred.npy'), vali_preds)
        np.save(os.path.join(folder_path, 'val_true.npy'), vali_trues)
        # np.save(os.path.join(folder_path, 'val_input.npy'), vali_inputs)
        np.save(os.path.join(folder_path, 'val_indices.npy'), vali_indices)

        np.save(os.path.join(folder_path, 'train_metrics.npy'), np.array([train_mae, train_mse, train_rmse, train_mape, train_mspe]))
        np.save(os.path.join(folder_path, 'train_pred.npy'), train_preds)
        np.save(os.path.join(folder_path, 'train_true.npy'), train_trues)
        # np.save(os.path.join(folder_path, 'train_input.npy'), train_inputs)
        np.save(os.path.join(folder_path, 'train_indices.npy'), train_indices)


        logger.info(
            f"Dataset: {self.args.data}, Model: {self.args.model}, Seq_len: {self.args.seq_len}, Pred_len: {self.args.pred_len}, "
            f"Test MSE: {test_mse:.4f}, Test MAE: {test_mae:.4f}, Train MSE: {train_mse:.4f}, Train MAE: {train_mae:.4f}, Val MSE: {val_mse:.4f}, Val MAE: {val_mae:.4f}"
        )

        # Close tee
        self._close_tee()
            
        return
