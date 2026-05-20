import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, src):
        src2 = self.norm1(src)
        src2 = self.self_attn(src2, src2, src2, need_weights=False)[0]
        src = src + self.dropout1(src2)
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)
        return src


class PatchTST(nn.Module):
    def __init__(
        self,
        seq_len: int,           # 输入序列长度
        pred_len: int,          # 预测序列长度
        patch_len: int = 32,    # 每个patch的长度
        stride: int = 16,       # patch滑动的步长
        d_model: int = 512,     # Transformer模型隐藏层维度
        n_heads: int = 16,      # 注意力头的数量
        e_layers: int = 3,      # Transformer编码器层数
        dropout: float = 0.1,
        individual: bool = False,
        device: torch.device = torch.device('cuda:0')
    ):
        super().__init__()

        self.seq_len = seq_len
        self.pred_len = pred_len
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model
        self.individual = individual
        self.device = device

        # 1. 计算patch数量
        self.patch_num = int((seq_len - patch_len) / stride + 1)
        if self.patch_num < 1:
            raise ValueError(f"序列长度({seq_len})过小，无法生成patch。请调整patch_len或stride。")

        # 2. 可选的padding层，确保最后几个时间点也能被patch覆盖
        self.padding_patch_layer = nn.ReplicationPad1d((0, stride))
        self.patch_num += 1

        # 3. 通道独立层：每个独立通道共享的线性投影层
        self.W_P = nn.Linear(patch_len, d_model)
        self.dropout = nn.Dropout(dropout)

        # 4. 位置编码
        self.position_encoding = PositionalEncoding(d_model, max_len=self.patch_num + 2, dropout=dropout)

        # 5. Transformer编码器
        self.encoder = nn.ModuleList([
            TransformerEncoderLayer(d_model, n_heads, dim_feedforward=d_model * 4, dropout=dropout)
            for _ in range(e_layers)
        ])

        # 6. 预测头
        head_nf = d_model * self.patch_num
        if self.individual:
            self.projection = nn.ModuleList([
                nn.Linear(head_nf, pred_len) for _ in range(self.patch_num)
            ])
        else:
            self.projection = nn.Linear(head_nf, pred_len)

        # 目标设备
        self.to(device)

    def forward(self, x):
        """
        Args:
            x: 输入张量, shape: [batch_size, channel, seq_len]
        Returns:
            预测结果, shape: [batch_size, channel, pred_len]
        """
        B, C, _ = x.shape

        # --- 步骤1: Padding (可选) ---
        x = self.padding_patch_layer(x)

        # --- 步骤2: Patching & Transposing ---
        # 使用unfold进行高效分块: [B, C, patch_num, patch_len]
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        x = x.permute(0, 1, 2, 3).contiguous()

        # --- 步骤3: 通道独立与线性投影 ---
        # reshape为 [B*C, patch_num, patch_len]
        x = x.reshape(B * C, self.patch_num, self.patch_len)
        # 线性投影: [B*C, patch_num, d_model]
        x = self.W_P(x)
        x = self.dropout(x)

        # --- 步骤4: 位置编码 ---
        x = self.position_encoding(x)

        # --- 步骤5: Transformer编码 ---
        for layer in self.encoder:
            x = layer(x)

        # --- 步骤6: 特征展平与预测 ---
        x = x.reshape(B * C, -1)  # [B*C, d_model * patch_num]
        
        if self.individual:
            # 个体预测头
            output = torch.stack([self.projection[i](x[:, i * self.d_model:(i + 1) * self.d_model]) 
                                 for i in range(self.patch_num)], dim=1).reshape(B * C, -1)
        else:
            # 共享预测头
            output = self.projection(x)
        
        # --- 步骤7: 恢复批次与通道维度 ---
        output = output.reshape(B, C, self.pred_len)
        return output
    
if __name__ == '__main__':
    class Configs:
        seq_len = 20000
        pred_len = 720
        patch_len = 32
        stride = 16
        d_model = 512
        n_heads = 16
        e_layers = 3
        dropout = 0.1
        individual = False
        enc_in = 100

    configs = Configs()
    model = PatchTST(
        seq_len=configs.seq_len,
        pred_len=configs.pred_len,
        patch_len=configs.patch_len,
        stride=configs.stride,
        d_model=configs.d_model,
        n_heads=configs.n_heads,
        e_layers=configs.e_layers,
        dropout=configs.dropout,
        individual=configs.individual,
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    )
    print(model)