import torch
import torch.nn as nn
import numpy as np
import os
import math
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

class Mymodel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, batch_first=True, dropout=0.2):
        super(Mymodel, self).__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, 
                            num_layers=num_layers, batch_first=batch_first, dropout=dropout)
        self.relu = nn.ReLU()
        self.fc = nn.Linear(hidden_size, input_size)
        
    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.relu(out)
        out = self.fc(out[:, -1, :])
        return out

class moving_avg(nn.Module):
    """
    Moving average block to highlight the trend of time series
    """
    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # padding on the both ends of time series
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x


class series_decomp(nn.Module):
    """
    Series decomposition block
    """
    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean

class DLinear(nn.Module):
    """
    DLinear
    """
    def __init__(self, configs):
        super(DLinear, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

        kernel_size = configs.kernel_size
        self.decompsition = series_decomp(kernel_size)
        self.input_norm = nn.BatchNorm1d(configs.enc_in)
        self.individual = configs.individual
        self.channels = configs.enc_in

        if self.individual:
            self.Linear_Seasonal = nn.ModuleList()
            self.Linear_Trend = nn.ModuleList()
            for i in range(self.channels):
                self.Linear_Seasonal.append(nn.Linear(self.seq_len,self.pred_len))
                self.Linear_Seasonal[i].weight = nn.Parameter((1/self.seq_len)*torch.ones([self.pred_len,self.seq_len]))
                self.Linear_Trend.append(nn.Linear(self.seq_len,self.pred_len))
                self.Linear_Trend[i].weight = nn.Parameter((1/self.seq_len)*torch.ones([self.pred_len,self.seq_len]))
        else:
            self.Linear_Seasonal = nn.Linear(self.seq_len,self.pred_len)
            self.Linear_Trend = nn.Linear(self.seq_len,self.pred_len)
            self.Linear_Seasonal.weight = nn.Parameter((1/self.seq_len)*torch.ones([self.pred_len,self.seq_len]))
            self.Linear_Trend.weight = nn.Parameter((1/self.seq_len)*torch.ones([self.pred_len,self.seq_len]))

    def forward(self, x):   
        x = x.permute(0, 2, 1)
        x = self.input_norm(x)
        x = x.permute(0, 2, 1)
        seasonal_init, trend_init = self.decompsition(x)
        seasonal_init, trend_init = seasonal_init.permute(0,2,1), trend_init.permute(0,2,1)
        if self.individual:
            seasonal_output = torch.zeros([seasonal_init.size(0),seasonal_init.size(1),self.pred_len],dtype=seasonal_init.dtype).to(seasonal_init.device)
            trend_output = torch.zeros([trend_init.size(0),trend_init.size(1),self.pred_len],dtype=trend_init.dtype).to(trend_init.device)
            for i in range(self.channels):
                seasonal_output[:,i,:] = self.Linear_Seasonal[i](seasonal_init[:,i,:])
                trend_output[:,i,:] = self.Linear_Trend[i](trend_init[:,i,:])
        else:
            seasonal_output = self.Linear_Seasonal(seasonal_init)
            trend_output = self.Linear_Trend(trend_init)

        x = seasonal_output + trend_output
        return x.permute(0,2,1)

def predict_future(model, hist_data, predict_steps, device='cpu'):
    model.eval()
    current_seq = hist_data.clone().to(device)
    predictions = []
    
    with torch.no_grad():
        for _ in range(predict_steps):
            next_step = model(current_seq)
            predictions.append(next_step.unsqueeze(1)) 
            
            current_seq = torch.cat([current_seq[:, 1:, :], next_step.unsqueeze(1)], dim=1)
            
    return torch.cat(predictions, dim=1)

def Dlinear_predict(model, hist_data, device='cpu'):
    model.eval()
    with torch.no_grad():
        predictions = model(hist_data.to(device))
    return predictions

def PatchTST_predict(model, hist_data, device='cpu'):
    model.eval()
    with torch.no_grad():
        hist_data = hist_data.permute(0, 2, 1)
        predictions = model(hist_data.to(device))
        predictions = predictions.permute(0, 2, 1)
        
    return predictions

