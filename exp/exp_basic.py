import os
import torch
from models import PhaseFormer
from models import FITS
from models import CycleNet
from models import ConcatRetrievalRA
from models import ConcatRA
from models import ConcatGateRA
from models import xLSTMMixer
from models import PosEmbRA
from models import DLinear
from models import PatchTST


class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.model_dict = {
            'PhaseFormer': PhaseFormer,
            'FITS': FITS,
            'CycleNet': CycleNet,
            'ConcatRetrievalRA': ConcatRetrievalRA,
            'ConcatRA': ConcatRA,
            'ConcatGateRA': ConcatGateRA,
            'xLSTMMixer': xLSTMMixer,
            'PosEmbRA': PosEmbRA,
            'DLinear': DLinear,
            'PatchTST': PatchTST,
        }

        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        raise NotImplementedError
        return None

    def _acquire_device(self):
        if self.args.use_gpu and torch.cuda.is_available():
            # Device is fully resolved in run.py and provided via args.device
            device_str = getattr(self.args, 'device', None)
            if not device_str:
                # Fallback for legacy callers
                primary = self.args.devices.split(',')[0] if getattr(self.args, 'use_multi_gpu', False) else self.args.gpu
                device_str = f'cuda:{primary}'
            device = torch.device(device_str)
            print(f'Use GPU: {device_str}')
            return device
        print('Use CPU')
        return torch.device('cpu')

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass
