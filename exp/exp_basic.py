import os
import torch
from models import PhaseFormer
from models import ConcatRetrievalRA
from models import ConcatRA
from models import ConcatGateRA
from models import PatchTST
from models import SegRNN
from models import TSMixer


MODEL_REGISTRY = {
    'PhaseFormer': PhaseFormer,
    'ConcatRetrievalRA': ConcatRetrievalRA,
    'ConcatRA': ConcatRA,
    'ConcatGateRA': ConcatGateRA,
    'PatchTST': PatchTST,
    'SegRNN': SegRNN,
    'TSMixer': TSMixer,
}


class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.model_dict = MODEL_REGISTRY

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
