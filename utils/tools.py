import os

import numpy as np
import torch
import matplotlib.pyplot as plt
import pandas as pd
import math
from types import SimpleNamespace

# Import model modules to reconstruct models from checkpoints
from models import RAFT
from models import Baseline
from models import BaselineNR
from models import PhaseFormer
from models import SimpleLinear
from models import PhaseFormerRA
from models import TimeRAF
from models import SimpleRA
from models import FITS
from models import TimeBase
from models import Timba

plt.switch_backend('agg')


def adjust_learning_rate(optimizer, epoch, args):
    # lr = args.learning_rate * (0.2 ** (epoch // 2))
    if args.lradj == 'type1':
        lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch - 1) // 1))}
    elif args.lradj == 'type2':
        lr_adjust = {
            2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6,
            10: 5e-7, 15: 1e-7, 20: 5e-8
        }
    elif args.lradj == "cosine":
        lr_adjust = {epoch: args.learning_rate /2 * (1 + math.cos(epoch / args.train_epochs * math.pi))}
    elif args.lradj == "none":
        lr_adjust = {epoch: args.learning_rate}
    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        print('Updating learning rate to {}'.format(lr))


class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta

    def __call__(self, val_loss, model, path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), path + '/' + 'checkpoint.pth')
        self.val_loss_min = val_loss


class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


class StandardScaler():
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return (data * self.std) + self.mean


def visual(true, preds=None, name='./pic/test.pdf'):
    """
    Results visualization
    """
    plt.figure()
    plt.plot(true, label='GroundTruth', linewidth=2)
    if preds is not None:
        plt.plot(preds, label='Prediction', linewidth=2)
    plt.legend()
    plt.savefig(name, bbox_inches='tight')


def adjustment(gt, pred):
    anomaly_state = False
    for i in range(len(gt)):
        if gt[i] == 1 and pred[i] == 1 and not anomaly_state:
            anomaly_state = True
            for j in range(i, 0, -1):
                if gt[j] == 0:
                    break
                else:
                    if pred[j] == 0:
                        pred[j] = 1
            for j in range(i, len(gt)):
                if gt[j] == 0:
                    break
                else:
                    if pred[j] == 0:
                        pred[j] = 1
        elif gt[i] == 0:
            anomaly_state = False
        if anomaly_state:
            pred[i] = 1
    return gt, pred


def cal_accuracy(y_pred, y_true):
    return np.mean(y_pred == y_true)


def load_model_from_checkpoint(ckpt_path, device=None, strict=True, override_args=None):
    """
    Load a fully-initialized model instance from a checkpoint that contains
    both weights and model initialization metadata.

    Args:
        ckpt_path (str): Absolute or relative path to checkpoint file.
        device (Optional[Union[str, torch.device]]): Device to move the model to. Defaults to CPU.
        strict (bool): Whether to enforce that the keys in state_dict match the model. Defaults True.
        override_args (Optional[dict]): Optional dict to override/augment saved init args.

    Returns:
        model (torch.nn.Module): The constructed model with weights loaded and moved to device.
        meta (dict): Metadata loaded from checkpoint (includes 'model_name' and 'init_args' when available).
    """
    map_location = device if device is not None else 'cpu'
    ckpt_obj = torch.load(ckpt_path, map_location=map_location)

    # Backward compatibility: raw state_dict or rich checkpoint
    if isinstance(ckpt_obj, dict) and 'state_dict' in ckpt_obj:
        state_dict = ckpt_obj['state_dict']
        model_name = ckpt_obj.get('model_name')
        init_args = ckpt_obj.get('init_args') or {}
        meta = {k: ckpt_obj.get(k) for k in ['model_name', 'init_args']}
    else:
        state_dict = ckpt_obj
        model_name = None
        init_args = {}
        meta = {}

    # Allow caller to supply/override args
    if override_args:
        init_args = {**init_args, **override_args}
        if 'model' in override_args and not model_name:
            model_name = override_args['model']

    if not model_name:
        raise ValueError("Checkpoint does not contain 'model_name'. Provide override_args={'model': ...} to specify.")

    # Registry mirrors Exp_Basic.model_dict
    model_registry = {
        'RAFT': RAFT,
        'Baseline': Baseline,
        'BaselineNR': BaselineNR,
        'PhaseFormer': PhaseFormer,
        'PhaseFormerRA': PhaseFormerRA,
        'TimeRAF': TimeRAF,
        'SimpleLinear': SimpleLinear,
        'SimpleRA': SimpleRA,
        'FITS': FITS,
        'TimeBase': TimeBase,
        'Simba': Simba,
    }

    if model_name not in model_registry:
        raise KeyError(f"Unknown model_name '{model_name}' in checkpoint. Available: {list(model_registry.keys())}")

    # Build args namespace from saved init args
    args_ns = SimpleNamespace(**init_args)

    # Construct model and load weights
    model_mod = model_registry[model_name]
    model = model_mod.Model(args_ns).float()

    # Move to device if provided
    if device is not None:
        model = model.to(device)

    model.load_state_dict(state_dict, strict=strict)
    return model, meta