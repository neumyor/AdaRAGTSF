import os
import torch
from models import RAFT
from models import Baseline
from models import BaselineNR
from models import PhaseFormer
from models import PhaseFormerRA
from models import TimeRAF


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
        }

        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        raise NotImplementedError
        return None

    def _acquire_device(self):
        if self.args.use_gpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(
                self.args.gpu) if not self.args.use_multi_gpu else self.args.devices
            device = torch.device('cuda:{}'.format(self.args.gpu))
            print('Use GPU: cuda:{}'.format(self.args.gpu))
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass
