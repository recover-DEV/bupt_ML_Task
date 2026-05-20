import torch
import torch.nn as nn
import numpy as np
import os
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

