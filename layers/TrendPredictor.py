import torch.nn as nn
import torch
from einops import rearrange

class PolynomialTrend(nn.Module):
    def __init__(self, p_in, p_out, degree=2):
        super().__init__()
        self.p_in = p_in
        self.p_out = p_out
        self.degree = degree
        
        # 1. 这种方法不需要训练 weights，而是学习如何提取系数
        # 或者更简单的：仅使用一个 Linear 层学习系数
        self.poly_r = nn.Linear(p_in, degree + 1)
        
        # 2. 预计算未来的时间基底 T_future: [1, t, t^2, ...]
        # 假设时间步长为 1，未来是 p_in+1 到 p_in+p_out
        t_out = torch.arange(p_in, p_in + p_out, dtype=torch.float32)
        T_mat = torch.stack([t_out ** i for i in range(degree + 1)], dim=0) # (degree+1, p_out)
        self.register_buffer('T_mat', T_mat)

    def forward(self, x):
        # x: (B, C, L, P_in)
        # 1. 从输入历史中回归出多项式系数 coeffs: (B, C, L, degree+1)
        coeffs = self.poly_r(x) 
        
        # 2. 用系数重建未来: coeffs * T_mat
        # (B, C, L, degree+1) @ (degree+1, P_out) -> (B, C, L, P_out)
        y_trend = torch.matmul(coeffs, self.T_mat)
        return y_trend
    
class MovingAvgTrend(nn.Module):
    def __init__(self, p_in, p_out, kernel_size=3):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)
        # 输入经过平滑后的长度会变，根据 padding 策略调整
        # 这里简单处理：先做 Linear 映射
        self.projector = nn.Linear(p_in, p_out)

    def forward(self, x):
        # x: (B, C, L, P_in)
        B, C, L, P = x.shape
        x_flat = x.view(B * C * L, 1, P)
        
        # 1. 前端平滑：去除高频噪声，只看大轮廓
        # padding 以保持维度或处理边界
        pad_front = x_flat[:, :, 0:1].repeat(1, 1, (self.kernel_size - 1) // 2)
        pad_back = x_flat[:, :, -1:].repeat(1, 1, (self.kernel_size - 1) // 2)
        x_padded = torch.cat([pad_front, x_flat, pad_back], dim=-1)
        
        x_smooth = self.avg(x_padded).view(B, C, L, -1) # 回到 (B, C, L, P)
        
        # 2. 映射
        return self.projector(x_smooth)
    
class DeltaTrend(nn.Module):
    def __init__(self, p_in, p_out):
        super().__init__()
        self.delta_projector = nn.Linear(p_in, p_out)
        # 初始化为接近 0，开始时退化为 Last Value Repeat
        nn.init.zeros_(self.delta_projector.weight)
        nn.init.zeros_(self.delta_projector.bias)

    def forward(self, x):
        # x: (B, C, L, P_in)
        
        # 1. 获取锚点：最后一个历史值
        x_last = x[..., -1:] # (B, C, L, 1)
        
        # 2. 预测增量 Delta
        # 输入可以是原始 x，也可以是 x - x_last (差分)
        # 这里使用 x - x_last 作为输入，让线性层只看“形状”不看“截距”
        x_diff = x - x_last
        delta = self.delta_projector(x_diff) # (B, C, L, P_out)
        
        # 3. 恢复
        return x_last + delta
    
