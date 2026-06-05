import pandas as pd
import torch
import torch.nn as nn
import math

class RevIN(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        """
        可逆实例归一化 (Reversible Instance Normalization) 层
        
        Args:
            num_features: 时间序列的通道数 (feature / variable 的数量)
            eps: 用于数值稳定性的小常数，防止除以零
            affine: 是否使用可学习的仿射参数 γ 和 β
        """
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        
        # 定义可学习的仿射参数（每个通道独立）
        if self.affine:
            self._init_params()
    
    def _init_params(self):
        """初始化可学习参数 γ=1, β=0"""
        self.gamma = nn.Parameter(torch.ones(self.num_features, 1))
        self.beta  = nn.Parameter(torch.zeros(self.num_features, 1))
    
    def forward(self, x, mode: str):
        """
        RevIN 的核心逻辑

        Args:
            x: 输入张量，形状为 [Batch Size, Sequence Length, num_features]
            mode: 'norm' 表示训练/推理时的归一化阶段，
                       'denorm' 表示预测后恢复原始分布阶段
        Returns:
            归一化或反归一化后的张量，形状与输入相同
        """
        if mode == 'norm':
            self._get_statistics(x)   # 计算并存储当前批次的均值和标准差
            x = self._normalize(x)    # 执行标准化
            if self.affine:
                x = self._affine_transform(x)  # 执行可学习的仿射变换
            return x
        
        elif mode == 'denorm':
            if self.affine:
                x = self._inverse_affine_transform(x)
            x = self._denormalize(x)
            return x
        
        else:
            raise NotImplementedError(f"Unknown mode: {mode}")
    
    def _get_statistics(self, x):
        """计算每个样本、每个通道的均值和标准差"""
        # 在序列长度维度上计算均值，保持维度以便广播，结果形状: [B, 1, C]
        self.mean = x.mean(dim=1, keepdim=True).detach()
        self.std  = x.std(dim=1, keepdim=True, unbiased=False).detach()
        self.std = self.std + self.eps
    
    def _normalize(self, x):
        """标准化操作"""
        return (x - self.mean) / self.std
    
    def _denormalize(self, x):
        """反标准化操作，恢复为原始尺度和偏移"""
        return x * self.std + self.mean
    
    def _affine_transform(self, x):
        """仿射变换: γ * x + β"""
        # gamma和beta的形状是 [C, 1]
        # x的形状是 [B, L, C]
        # 相乘时需要确保维度对齐
        return self.gamma.transpose(0, 1) * x + self.beta.transpose(0, 1)
    
    def _inverse_affine_transform(self, x):
        """逆仿射变换: (x - β) / γ"""
        return (x - self.beta.transpose(0, 1)) / self.gamma.transpose(0, 1)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class PatchTST(nn.Module):
    def __init__(self, configs, dropout=0.1, use_revin=True):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.patch_len = configs.patch
        self.stride = configs.stride
        self.d_model = configs.d_model
        self.use_revin = use_revin

        self.patch_num = int((self.seq_len - self.patch_len) / self.stride + 1)
        
        self.W_P = nn.Linear(self.patch_len, self.d_model)
        self.dropout = nn.Dropout(dropout)
        self.pos_encoder = PositionalEncoding(self.d_model, max_len=self.patch_num+2, dropout=dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, nhead=configs.n_heads,
            dim_feedforward=self.d_model * 4, dropout=dropout,
            batch_first=True, activation='gelu'
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=configs.e_layers)
        
        # 简化预测头：全局平均池化 + 线性层
        self.head = nn.Linear(self.d_model, self.pred_len)
        
        if self.use_revin:
            self.revin = RevIN(num_features=configs.enc_in)  # enc_in = 通道数
        
    def forward(self, x):
        # x: [B, C, L]
        B, C, L = x.shape
        
        if self.use_revin:
            x = x.transpose(1, 2)            # [B, L, C]
            x = self.revin(x, 'norm')
            x = x.transpose(1, 2)            # 转回 [B, C, L] 以便后续处理
        
        x = x.reshape(B*C, L)                # [B*C, L]
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)  # [B*C, patch_num, patch_len]
        x = self.W_P(x)                      # [B*C, patch_num, d_model]
        x = self.dropout(x)
        x = self.pos_encoder(x)
        x = self.encoder(x)                  # [B*C, patch_num, d_model]
        
        x = x.mean(dim=1)                    # [B*C, d_model]
        out = self.head(x)                   # [B*C, pred_len]
        out = out.reshape(B, C, self.pred_len)
        
        if self.use_revin:
            out = out.transpose(1, 2)        # [B, pred_len, C]
            out = self.revin(out, 'denorm')
            out = out.transpose(1, 2)        # 转回 [B, C, pred_len]
        
        return out

if __name__ == '__main__':
    model = PatchTST(seq_len=96, pred_len=720, patch_len=16, stride=8, d_model=64, n_heads=4, e_layers=2)
    print(model)

    # (batch_size, num_channels, seq_len)
    input_data = torch.randn(32, 100, 96)
    target = torch.randn(32, 100, 720)
    output = model(input_data)
    print(output.shape)