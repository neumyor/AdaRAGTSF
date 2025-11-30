import torch
import torch.nn as nn


"""
Example arguments:

model_type='mlp'
seq_len=720

python -u run.py \
    --is_training 1 \
    --root_path $root_path_name \
    --data_path $data_path_name \
    --model_id $model_id_name'_'$seq_len'_'$pred_len \
    --model $model_name \
    --data $data_name \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in 862 \
    --cycle 168 \
    --model_type $model_type \
    --train_epochs 30 \
    --patience 5 \
    --itr 1 --batch_size 64 --learning_rate 0.0005 --random_seed $random_seed
"""


class RevIN(nn.Module):
    """Minimal reversible instance normalization copied from `models.SimpleLinear`."""

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = False):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(1, 1, num_features))
            self.bias = nn.Parameter(torch.zeros(1, 1, num_features))

    def normalize(self, x):  # x: (B, L, C)
        mu = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        sigma = (var + self.eps).sqrt()
        xn = (x - mu) / sigma
        if self.affine:
            xn = xn * self.weight + self.bias
        return xn, (mu, sigma)

    def denormalize(self, y, stats):  # y: (B, L', C)
        mu, sigma = stats
        return y * sigma + mu


class RecurrentCycle(torch.nn.Module):
    # Thanks for the contribution of wayhoww.
    # The new implementation uses index arithmetic with modulo to directly gather cyclic data in a single operation,
    # while the original implementation manually rolls and repeats the data through looping.
    # It achieves a significant speed improvement (2x ~ 3x acceleration).
    # See https://github.com/ACAT-SCUT/CycleNet/pull/4 for more details.
    def __init__(self, cycle_len, channel_size):
        super(RecurrentCycle, self).__init__()
        self.cycle_len = cycle_len
        self.channel_size = channel_size
        self.data = torch.nn.Parameter(torch.zeros(cycle_len, channel_size), requires_grad=True)

    def forward(self, index, length):
        gather_index = (index.view(-1, 1) + torch.arange(length, device=index.device).view(1, -1)) % self.cycle_len    
        return self.data[gather_index]


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()

        self.task_name = getattr(configs, 'task_name', 'long_term_forecast')
        self.seq_len = int(getattr(configs, 'seq_len'))
        self.pred_len = int(getattr(configs, 'pred_len'))
        self.enc_in = int(getattr(configs, 'enc_in'))
        self.c_out = int(getattr(configs, 'c_out', self.enc_in))
        self.cycle_len = int(getattr(configs, 'cycle', 168))
        self.model_type = getattr(configs, 'model_type', 'mlp')
        self.d_model = int(getattr(configs, 'd_model', 64))

        self.use_revin = bool(getattr(configs, 'use_revin', True))
        self.revin_affine = bool(getattr(configs, 'revin_affine', False))
        self.revin_eps = float(getattr(configs, 'revin_eps', 1e-5))
        if self.use_revin:
            self.revin = RevIN(num_features=self.enc_in, eps=self.revin_eps, affine=self.revin_affine)

        self.cycleQueue = RecurrentCycle(cycle_len=self.cycle_len, channel_size=self.enc_in)

        assert self.model_type in ['linear', 'mlp']
        if self.model_type == 'linear':
            self.model = nn.Linear(self.seq_len, self.pred_len)
        else:
            self.model = nn.Sequential(
                nn.Linear(self.seq_len, self.d_model),
                nn.ReLU(),
                nn.Linear(self.d_model, self.pred_len),
            )

    def forward(self, x_enc, index, mode='train', y_true=None, *args, **kwargs):
        """Forward signature matches other retrieval-style components."""
        assert x_enc.dim() == 3, 'x_enc must be (B, seq_len, C)'
        x = x_enc.float()

        if self.use_revin:
            x, stats = self.revin.normalize(x)
        else:
            stats = None

        cycle_index = (index % self.cycle_len).to(x.device)
        x = x - self.cycleQueue(cycle_index, self.seq_len)

        y = self.model(x.permute(0, 2, 1)).permute(0, 2, 1)
        y = y + self.cycleQueue((cycle_index + self.seq_len) % self.cycle_len, self.pred_len)

        if self.use_revin and stats is not None:
            y = self.revin.denormalize(y, stats)

        if self.c_out != self.enc_in:
            if self.c_out < self.enc_in:
                y = y[:, :, : self.c_out]
            else:
                pad = torch.zeros((y.shape[0], self.pred_len, self.c_out - self.enc_in), dtype=y.dtype, device=y.device)
                y = torch.cat([y, pad], dim=2)

        return y