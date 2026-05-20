import torch
import torch.nn as nn
import math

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
    def __init__(self, configs, dropout=0.1):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.patch_len = configs.patch
        self.stride = configs.stride
        self.d_model = configs.d_model

        # 计算 patch 数量
        self.patch_num = int((self.seq_len - self.patch_len) / self.stride + 1)
        if self.patch_num < 1:
            raise ValueError("seq_len too short for given patch_len and stride")

        # 输入投影：将每个 patch 映射到 d_model
        self.W_P = nn.Linear(self.patch_len, self.d_model)
        self.dropout = nn.Dropout(dropout)

        # 位置编码
        self.pos_encoder = PositionalEncoding(self.d_model, max_len=self.patch_num + 2, dropout=dropout)

        # Transformer 编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, nhead=configs.n_heads, dim_feedforward=self.d_model * 4,
            dropout=dropout, batch_first=True, activation='gelu'
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=configs.e_layers)

        # 增强型预测头（两层 MLP）
        self.projection = nn.Sequential(
            nn.Linear(self.d_model * self.patch_num, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, self.pred_len)
        )

    def forward(self, x):
        # x: [B, C, seq_len]  ->  C 为通道数（100）
        B, C, L = x.shape
        assert L == self.seq_len

        # 1. Patching: 对每个通道独立分块
        # 使用 unfold: [B*C, patch_num, patch_len]
        x = x.reshape(B * C, L)  # [B*C, L]
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)  # [B*C, patch_num, patch_len]
        # 2. 线性投影
        x = self.W_P(x)  # [B*C, patch_num, d_model]
        x = self.dropout(x)
        # 3. 位置编码
        x = self.pos_encoder(x)  # [B*C, patch_num, d_model]
        # 4. Transformer
        x = self.encoder(x)  # [B*C, patch_num, d_model]
        # 5. 展平 + 预测
        x = x.reshape(B * C, -1)  # [B*C, d_model * patch_num]
        out = self.projection(x)  # [B*C, pred_len]
        out = out.reshape(B, C, self.pred_len)  # [B, C, pred_len]
        return out

if __name__ == '__main__':
    model = PatchTST(seq_len=96, pred_len=720, patch_len=16, stride=8, d_model=64, n_heads=4, e_layers=2)
    print(model)

    # (batch_size, num_channels, seq_len)
    input_data = torch.randn(32, 100, 96)
    target = torch.randn(32, 100, 720)
    output = model(input_data)
    print(output.shape)