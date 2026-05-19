import torch
import torch.nn as nn
import numpy as np
import os

# 1. 定义与训练时结构完全一致的模型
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

# 2. 递归自回归预测函数
def predict_future(model, hist_data, predict_steps, device='cpu'):
    """
    给定历史时间步，以自回归方式滚动预测未来指定步长的数据
    """
    model.eval()
    # 将初始数据拷贝过去：(batch_size, seq_len, features)
    current_seq = hist_data.clone().to(device)
    predictions = []
    
    with torch.no_grad():
        for _ in range(predict_steps):
            # 将目前拥有的序列喂入模型，预测下一个步长 (batch_size, features)
            next_step = model(current_seq)
            predictions.append(next_step.unsqueeze(1)) # (batch_size, 1, features)
            
            # 【滑动窗口】保持序列长度不变。丢弃最老的时间步，拼接新预测的时间步
            # 这样保证每次输入模型的视野长度是一致的
            current_seq = torch.cat([current_seq[:, 1:, :], next_step.unsqueeze(1)], dim=1)
            
    # 将所有未来步长组合成一个大 Tensor，形状为 (batch_size, predict_steps, features)
    return torch.cat(predictions, dim=1).npy()

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # --- 步骤 1: 准备数据 ---
    # 根据你的目录文件结构，读取输入的 hist_96.npy 历史数据
    hist_file = "hist_96.npy"
    if not os.path.exists(hist_file):
        print(f"Error: 找不到 {hist_file}。请确保运行终端的当前目录为 test_demo。")
        exit()
        
    hist_data_np = np.load(hist_file)
    batch_size, seq_len, input_size = hist_data_np.shape
    print(f"载入历史数据成功: 形状 {hist_data_np.shape} (Batch={batch_size}, 历史步长={seq_len}, 特征数={input_size})")

    # --- 步骤 2: 准备模型并加载权重 ---
    # 定义模型，注意这里的 hidden_size=128 和 num_layers=2 必须和你之前 train/test.ipynb 里用的配置保持完全一致
    model = Mymodel(input_size=input_size, hidden_size=128, num_layers=2).to(device)
    
    # 刚才模型保存在了 ../train/model.pth 里
    weight_path = "../train/model.pth"
    if os.path.exists(weight_path):
        model.load_state_dict(torch.load(weight_path, map_location=device))
        print("模型权重加载成功！")
    else:
        print(f"警告：找不到模型权重 {weight_path}，将采用随机初始化作为示范。")

    # --- 步骤 3: 循环预测不同的步长 ---
    horizons = [96, 192, 336, 720]
    hist_tensor = torch.tensor(hist_data_np, dtype=torch.float32)
    
    print("-" * 30)
    for h in horizons:
        print(f"开始预测未来 {h} 个时间步...")
        
        # 预测
        pred_tensor = predict_future(model, hist_tensor, predict_steps=h, device=device)
        pred_np = pred_tensor.cpu().numpy()
        
        # 保存：文件名如 pred_96.npy
        save_path = f"pred_{h}.npy"
        np.save(save_path, pred_np)
        print(f"  -> 生成完毕! 已保存至 {save_path} ，形状为 {pred_np.shape}")
