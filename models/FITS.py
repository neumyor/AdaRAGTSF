import torch
import torch.nn as nn


class RevIN(nn.Module):
    """
    Reversible Instance Normalization over time (per-sample, per-variable).

    Normalizes inputs along the temporal axis for each sample and variable.
    Input is shaped (B, L, C). The stored statistics allow exact de-normalization
    at the output stage so predictions can be mapped back to the original scale.
    """

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = False):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(1, 1, num_features))
            self.bias = nn.Parameter(torch.zeros(1, 1, num_features))

    def normalize(self, x):  # x: (B, L, C)
        mu = x.mean(dim=1, keepdim=True)  # (B,1,C)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        sigma = (var + self.eps).sqrt()
        xn = (x - mu) / sigma
        if self.affine:
            xn = xn * self.weight + self.bias
        return xn, (mu, sigma)

    def denormalize(self, y, stats):  # y: (B, L', C)
        mu, sigma = stats
        return y * sigma + mu


class Model(nn.Module):

    # FITS: Frequency Interpolation Time Series Forecasting

    def __init__(self, configs):
        super(Model, self).__init__()
        # Core shapes
        self.seq_len = int(getattr(configs, 'seq_len'))
        self.pred_len = int(getattr(configs, 'pred_len'))
        self.enc_in = int(getattr(configs, 'enc_in'))
        self.c_out = int(getattr(configs, 'c_out', self.enc_in))

        # Optional RevIN (align with SimpleLinear)
        self.use_revin = bool(getattr(configs, 'use_revin', True))
        self.revin_affine = bool(getattr(configs, 'revin_affine', False))
        self.revin_eps = float(getattr(configs, 'revin_eps', 1e-5))
        if self.use_revin:
            self.revin = RevIN(num_features=self.enc_in, eps=self.revin_eps, affine=self.revin_affine)

        # Misc
        self.task_name = getattr(configs, 'task_name', 'long_term_forecast')
        self.individual = bool(getattr(configs, 'individual', False))
        self.channels = self.enc_in

        # Frequency settings
        nyquist = self.seq_len // 2 + 1
        default_cut = max(1, self.seq_len // 24)
        cut = int(getattr(configs, 'cut_freq', default_cut))
        cut = max(1, min(cut, nyquist))
        self.dominance_freq = cut  # LPF cutoff in rfft bins
        self.length_ratio = (self.seq_len + self.pred_len)/self.seq_len

        if self.individual:
            self.freq_upsampler = nn.ModuleList()
            for i in range(self.channels):
                self.freq_upsampler.append(nn.Linear(self.dominance_freq, int(self.dominance_freq*self.length_ratio)).to(torch.cfloat))

        else:
            self.freq_upsampler = nn.Linear(self.dominance_freq, int(self.dominance_freq*self.length_ratio)).to(torch.cfloat) # complex layer for frequency upcampling]
        # configs.pred_len=configs.seq_len+configs.pred_len
        # #self.Dlinear=DLinear.Model(configs)
        # configs.pred_len=self.pred_len


    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, *args, **kwargs):
        # 1) Optional RevIN normalize
        if self.use_revin:
            x_in, stats = self.revin.normalize(x_enc.float())
        else:
            x_in, stats = x_enc.float(), None

        # 2) FFT low-pass and frequency upsample
        low_specx = torch.fft.rfft(x_in, dim=1)
        low_specx[:,self.dominance_freq:]=0 # LPF
        low_specx = low_specx[:,0:self.dominance_freq,:] # LPF
        if self.individual:
            low_specxy_ = torch.zeros([low_specx.size(0),int(self.dominance_freq*self.length_ratio),low_specx.size(2)],dtype=low_specx.dtype).to(low_specx.device)
            for i in range(self.channels):
                low_specxy_[:,:,i]=self.freq_upsampler[i](low_specx[:,:,i])
        else:
            low_specxy_ = self.freq_upsampler(low_specx.permute(0,2,1)).permute(0,2,1)
        # 3) Zero-pad spectrum to target length and invert
        low_specxy = torch.zeros([low_specxy_.size(0),int((self.seq_len+self.pred_len)/2+1),low_specxy_.size(2)],dtype=low_specxy_.dtype).to(low_specxy_.device)
        low_specxy[:,0:low_specxy_.size(1),:]=low_specxy_ # zero padding
        low_xy=torch.fft.irfft(low_specxy, dim=1)
        # 4) Energy compensation for the length change
        y_full_norm = low_xy * self.length_ratio

        # 5) Optional RevIN reverse
        if self.use_revin and stats is not None:
            y_full = self.revin.denormalize(y_full_norm, stats)
        else:
            y_full = y_full_norm

        # 6) Return only the prediction horizon and align c_out
        y_hat = y_full[:, -self.pred_len:, :]

        if self.c_out != y_hat.size(2):
            if self.c_out < y_hat.size(2):
                y_hat = y_hat[:, :, : self.c_out]
            else:
                pad = torch.zeros((y_hat.size(0), self.pred_len, self.c_out - y_hat.size(2)), dtype=y_hat.dtype, device=y_hat.device)
                y_hat = torch.cat([y_hat, pad], dim=2)

        return y_hat
