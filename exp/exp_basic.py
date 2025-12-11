import os
import torch
from models import RAFT
from models import Baseline
from models import BaselineNR
from models import PhaseFormer
from models import SimpleLinear
from models import PhaseFormerRA
from models import TimeRAF
from models import SimpleRA
from models import FITS
from models import LatentMeanRA
from models import FutureFusionRA
from models import TimeBase
from models import PatchMLP
from models import CycleNet
from models import ConcatRetrievalRA
from models import ConcatGateRA
from models import Titans
from models import Timba


class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.model_dict = {
            'RAFT': RAFT,
            'Baseline': Baseline,
            'BaselineNR': BaselineNR,
            'PhaseFormer': PhaseFormer,
            'PhaseFormerRA': PhaseFormerRA,
            'TimeRAF': TimeRAF,
            'SimpleLinear': SimpleLinear,
            'SimpleRA': SimpleRA,
            'FITS': FITS,
            'LatentMeanRA': LatentMeanRA,
            'FutureFusionRA': FutureFusionRA,
            'TimeBase': TimeBase,
            'PatchMLP': PatchMLP,
            'CycleNet': CycleNet,
            'ConcatRetrievalRA': ConcatRetrievalRA,
            'ConcatGateRA': ConcatGateRA,
            'Titans': Titans,
            'Timba': Timba,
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
