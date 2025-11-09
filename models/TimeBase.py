import torch
import torch.nn as nn
import torch.nn.functional as F
import torch
from models.contract import EncoderDecoderModule



def cal_orthogonal_loss(matrix):
    gram_matrix = torch.matmul(matrix.transpose(-2, -1), matrix) 
    one_diag = torch.diagonal(gram_matrix, dim1=-2, dim2=-1)
    two_diag = torch.diag_embed(one_diag)  
    off_diagonal = gram_matrix - two_diag  
    loss = torch.norm(off_diagonal, dim=(-2, -1)) 
    return loss.mean()

class Model(EncoderDecoderModule):
    def __init__(self, configs):
        super(Model, self).__init__()
        # Core shapes (align with project convention)
        self.seq_len = int(getattr(configs, 'seq_len'))
        self.pred_len = int(getattr(configs, 'pred_len'))
        self.enc_in = int(getattr(configs, 'enc_in'))
        self.c_out = int(getattr(configs, 'c_out', self.enc_in))

        # Misc
        self.task_name = getattr(configs, 'task_name', 'long_term_forecast')
        self.individual = bool(getattr(configs, 'individual', False))

        # Model-specific options
        self.use_period_norm = bool(getattr(configs, 'use_period_norm', True))
        self.use_orthogonal = bool(getattr(configs, 'use_orthogonal', False))
        self.period_len = int(getattr(configs, 'period_len'))
        self.basis_num = int(getattr(configs, 'basis_num'))

        # Internals
        self.pad_seq_len = 0
        self.seg_num_x = self.seq_len // self.period_len
        self.seg_num_y = self.pred_len // self.period_len
        if self.seq_len > self.seg_num_x * self.period_len:
            self.pad_seq_len = (self.seg_num_x + 1) * self.period_len - self.seq_len
            self.seg_num_x += 1
        if self.pred_len > self.seg_num_y * self.period_len:
            self.seg_num_y += 1

        # Linear basis transforms
        if self.individual:
            self.ts2basis = nn.ModuleList()
            self.basis2ts = nn.ModuleList()
            for _ in range(self.enc_in):
                self.ts2basis.append(nn.Linear(self.seg_num_x, self.basis_num))
                self.basis2ts.append(nn.Linear(self.basis_num, self.seg_num_y))
        else:
            self.ts2basis = nn.Linear(self.seg_num_x, self.basis_num)
            self.basis2ts = nn.Linear(self.basis_num, self.seg_num_y)

        # Placeholder for optional auxiliary loss (not returned)
        self.last_orthogonal_loss = None
        # Cached context for encode/decode split
        self._cached_norm_stats = None
        self._cached_b = None
        self._cached_c = None

    def _normalize_input(self, x, b, c):
        """
        input: x (bc, p, n)
        output: x_normalized, norm_stats (dict)
        """
        if self.use_period_norm:
            period_mean = torch.mean(x, dim=-1, keepdim=True)
            x = x - period_mean
            return x, {'period_mean': period_mean}
        else:
            x = x.reshape(b, c, -1)
            mean = torch.mean(x, dim=-1, keepdim=True)
            x = x - mean
            x = x.reshape(-1, self.period_len, self.seg_num_x)
            return x, {'mean': mean}

    def _denormalize_output(self, x, norm_stats, b, c):
        """
        input: x (bc, p, n)
        output: x_denorm
        """
        if self.use_period_norm:
            x = x + norm_stats['period_mean']
        else:
            x = x.reshape(b, c, -1)
            x = x + norm_stats['mean']
            x = x.reshape(-1, self.period_len, self.seg_num_y)
        return x

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        '''
        x_enc: [B, T, C]
        return: [B, L_pred, C_out]
        '''
        # Adapt to backbone.encode expected input (B, C, L)
        encoded = self.encode(x_enc.permute(0, 2, 1), x_mark_enc=x_mark_enc, x_dec=x_dec, x_mark_dec=x_mark_dec)
        y_hat = self.decode(encoded)
        return y_hat

    def encode(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None) -> torch.Tensor:
        '''
        Encode input sequence into basis coefficients tensor.
        Input: x_enc with shape [B, C, L]
        Returns: torch.Tensor with shape [B, C, period_len*basis_num]
        '''
        b, c, t = x_enc.shape
        batch_size = b
        self._cached_b = b
        self._cached_c = c

        x = x_enc  # (b, c, t)

        if self.pad_seq_len > 0:
            pad_start = (self.seg_num_x - 1) * self.period_len
            x = torch.cat([x, x[:, :, pad_start - self.pad_seq_len:pad_start]], dim=-1)

        x = x.reshape(batch_size, self.enc_in, self.seg_num_x, self.period_len)
        x = x.permute(0, 1, 3, 2).reshape(-1, self.period_len, self.seg_num_x)

        x, norm_stats = self._normalize_input(x, b, c)
        self._cached_norm_stats = norm_stats

        if self.individual:
            x_reshaped = x.reshape(b, c, self.period_len, self.seg_num_x)
            x_basis = torch.zeros([b, c, self.period_len, self.basis_num], dtype=x.dtype, device=x.device)
            for i in range(self.enc_in):
                x_basis[:, i, :, :] = self.ts2basis[i](x_reshaped[:, i, :, :])
            x_basis_bc = x_basis.reshape(-1, self.period_len, self.basis_num)
        else:
            x_basis_bc = self.ts2basis(x)

        if self.use_orthogonal:
            self.last_orthogonal_loss = cal_orthogonal_loss(x_basis_bc)
        else:
            self.last_orthogonal_loss = None

        # Flatten basis dims into H
        x_basis_4d = x_basis_bc.reshape(b, c, self.period_len, self.basis_num)
        h = x_basis_4d.reshape(b, c, self.period_len * self.basis_num)
        return h

    def decode(self, encoded) -> torch.Tensor:
        '''
        Decode basis coefficients tensor.
        Input: encoded with shape [B, C, period_len*basis_num]
        Returns: torch.Tensor with shape [B, L_pred, C_out]
        '''
        b = self._cached_b
        c = self._cached_c
        norm_stats = self._cached_norm_stats

        # Restore basis tensor (bc, P, basis)
        x_basis = encoded.reshape(b, c, self.period_len, self.basis_num)
        x_basis_bc = x_basis.reshape(-1, self.period_len, self.basis_num)

        if self.individual:
            x_pred = torch.zeros([b, c, self.period_len, self.seg_num_y], dtype=encoded.dtype, device=encoded.device)
            for i in range(self.enc_in):
                x_pred[:, i, :, :] = self.basis2ts[i](x_basis[:, i, :, :])
            x = x_pred.reshape(-1, self.period_len, self.seg_num_y)
        else:
            x = self.basis2ts(x_basis_bc)

        x = self._denormalize_output(x, norm_stats, b, c)

        x = x.reshape(b, self.enc_in, self.period_len, self.seg_num_y).permute(0, 1, 3, 2)
        x = x.reshape(b, self.enc_in, -1).permute(0, 2, 1)

        y_hat = x[:, :self.pred_len, :]

        if self.c_out != y_hat.size(2):
            if self.c_out < y_hat.size(2):
                y_hat = y_hat[:, :, : self.c_out]
            else:
                pad = torch.zeros((y_hat.size(0), y_hat.size(1), self.c_out - y_hat.size(2)),
                                  dtype=y_hat.dtype, device=y_hat.device)
                y_hat = torch.cat([y_hat, pad], dim=2)

        return y_hat