# 赛道一：ModelNet40 三维点云分类

基于 **PointNet++**（Qi et al., NeurIPS 2017）实现的三维点云分类系统，在 ModelNet40 数据集上完成 40 类物体的分类任务。

## 目录

- [任务说明](#任务说明)
- [方法概述](#方法概述)
- [项目结构](#项目结构)
- [环境配置](#环境配置)
- [数据集](#数据集)
- [快速开始](#快速开始)
- [详细用法](#详细用法)
- [模型架构](#模型架构)
- [训练策略](#训练策略)
- [实验结果](#实验结果)
- [提交格式](#提交格式)
- [参考文献](#参考文献)

---

## 任务说明

**输入**：ModelNet40 三维点云，每个点包含 6 维信息：`x, y, z, nx, ny, nz`（坐标 + 法向量）

**输出**：该点云所属的类别名称（共 40 类）

**评分标准**：

| 指标 | 基础分（30分） | 加分（10分） |
|------|--------------|------------|
| Test Instance Accuracy | ≥ 90% | ≥ 92% |
| Class Accuracy | ≥ 85% | ≥ 90% |

---

## 方法概述

采用 **PointNet++（SSG/MSG 变体）** 作为分类骨干网络，该网络通过层次化的局部特征学习解决了 PointNet 无法捕获局部结构的问题。

核心思路：

1. **点云预处理**：随机采样 1024 个点，零均值归一化至单位球
2. **层次化特征提取**：通过多级 Set Abstraction（SA）层逐步聚合从细到粗的局部特征
3. **全局分类**：最终全局特征经 3 层全连接网络输出 40 类概率
4. **数据增强**：训练时随机 Y 轴旋转、随机抖动、随机缩放，提升泛化能力

---

## 项目结构

```
task1/
├── dataset.py          # 数据集加载器（采样、增强、归一化）
├── model.py            # PointNet++ 模型（SSG + MSG 两种变体）
├── train.py            # 训练脚本（支持本地小批量验证和远程完整训练）
├── test.py             # 推理脚本（生成 predictions.csv）
├── view.py             # 点云可视化工具
├── checkpoints/        # 模型权重 & 训练日志（训练后自动生成）
│   ├── best_model_*.pth
│   └── train_log_*.csv
├── predictions.csv     # 推理输出（提交文件）
└── modelnet40_normal_resampled/    # 数据集（本地存放）
    ├── airplane/
    ├── chair/
    ├── ...（共 40 个类别目录）
    ├── filelist.txt
    ├── modelnet40_train.txt
    └── modelnet40_shape_names.txt
```

---

## 环境配置

使用 conda 环境 `ML_task2`，主要依赖：

```
Python   3.12
PyTorch  2.7.1+cu118
NumPy    2.4.6
```

激活环境：

```bash
conda activate ML_task2
```

无需安装额外的 CUDA 扩展，所有操作（FPS、Ball Query 等）均通过纯 PyTorch 向量化实现，可直接在 GPU 上运行。

---

## 数据集

**ModelNet40**（`modelnet40_normal_resampled` 格式）

- **40 类**三维物体：airplane, bathtub, bed, bench, bookshelf, bottle, bowl, car, chair, cone, cup, curtain, desk, door, dresser, flower_pot, glass_box, guitar, keyboard, lamp, laptop, mantel, monitor, night_stand, person, piano, plant, radio, range_hood, sink, sofa, stairs, stool, table, tent, toilet, tv_stand, vase, wardrobe, xbox
- **训练集**：9,843 个样本（由 `modelnet40_train.txt` 索引）
- **测试集**：2,468 个样本（`filelist.txt` 中不在训练集的条目）
- **每个样本**：约 10,000 行，每行 `x,y,z,nx,ny,nz`（逗号分隔）

数据集目录放置于 `task1/modelnet40_normal_resampled/`（已加入 `.gitignore`，不随代码提交）。

---

## 快速开始

### 1. 本地小批量验证（代码正确性测试）

在本地 GPU 上用 5 个类别（~20 轮）快速验证代码是否正确运行：

```bash
cd task1
python -u train.py --mini
```

验证通过的判断标准：Loss 持续下降，5 类验证集准确率在 10 轮内超过 95%。

### 2. 远程完整训练（推荐方案）

将 `task1/` 目录上传到 GPU 服务器后执行：

```bash
# 方案 A：SSG + 法向量（推荐，精度约 91.9%）
python -u train.py \
  --model ssg \
  --use_normals \
  --epoch 200 \
  --batch_size 24 \
  --lr 0.001 \
  --num_workers 4 \
  --full_train

# 方案 B：MSG + 法向量（精度更高约 +1%，训练更慢）
python -u train.py \
  --model msg \
  --use_normals \
  --epoch 200 \
  --batch_size 16 \
  --lr 0.001 \
  --num_workers 4 \
  --full_train
```

### 3. 生成预测结果

训练完成后，对测试集推理并生成 CSV：

```bash
python test.py \
  --checkpoint checkpoints/best_model_ssg_normals.pth \
  --split test \
  --tta 5 \
  --output predictions.csv
```

---

## 详细用法

### train.py 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--mini` | False | 小批量验证模式（5 类，epoch=20，batch=8） |
| `--model` | `ssg` | 模型变体：`ssg`（单尺度）或 `msg`（多尺度） |
| `--use_normals` | False | 使用法向量作为额外输入特征（推荐开启） |
| `--epoch` | 200 | 训练轮数 |
| `--batch_size` | 24 | 批次大小 |
| `--lr` | 0.001 | Adam 初始学习率 |
| `--weight_decay` | 1e-4 | L2 正则化系数 |
| `--label_smoothing` | 0.2 | 标签平滑系数（0 = 标准 CrossEntropy） |
| `--npoint` | 1024 | 每个点云随机采样的点数 |
| `--full_train` | False | 使用 100% 训练数据（远程服务器推荐） |
| `--num_workers` | 4 | 数据加载进程数（Windows 建议 0） |
| `--seed` | 42 | 随机种子 |
| `--checkpoint_dir` | `./checkpoints` | 权重和日志保存目录 |

### test.py 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--checkpoint` | 必填 | 模型权重文件路径（`.pth`） |
| `--split` | `test` | 推理数据集：`test`（官方）/ `val`（本地验证） |
| `--tta` | 1 | TTA 次数（≥2 时开启测试时增强投票，推荐 5） |
| `--batch_size` | 32 | 推理批次大小 |
| `--output` | `predictions.csv` | 输出 CSV 路径 |

### 数据集 split 说明

| split 名称 | 内容 | 适用场景 |
|-----------|------|---------|
| `train` | 训练样本前 80%（按类排序） | 本地训练（有验证集监控） |
| `val` | 训练样本后 20% | 本地验证 |
| `train_full` | 全部 9,843 训练样本 | 远程最终训练（`--full_train`） |
| `test` | 官方 2,468 测试样本（需完整数据集） | 远程推理提交 |

---

## 模型架构

基于论文 Appendix B.1 中的官方架构实现。

### SSG（Single Scale Grouping）分类网络

```
输入 (B, N, 3 或 6)
  │
  ▼
SA1: FPS(1024→512) + Ball(r=0.2, K=32) + MLP[64, 64, 128]
  │   输出 (B, 512, 128)
  ▼
SA2: FPS(512→128) + Ball(r=0.4, K=64) + MLP[128, 128, 256]
  │   输出 (B, 128, 256)
  ▼
SA3: Global Pooling + MLP[256, 512, 1024]
  │   输出 (B, 1024)
  ▼
FC(1024→512, BN, ReLU, Dropout=0.5)
FC(512→256, BN, ReLU, Dropout=0.5)
FC(256→40)
  │
  ▼
Logits (B, 40)
```

**可训练参数量**：约 **1.46M**（仅坐标输入），约 **1.47M**（含法向量）

### MSG（Multi-Scale Grouping）分类网络

MSG 在每个 SA 层同时使用多个半径进行局部特征提取，对非均匀采样密度更鲁棒，精度比 SSG 高约 1%：

```
SA1-MSG: FPS(1024→512) + 3 尺度 Ball(r=0.1/0.2/0.4) → 拼接 64+128+128=320 维
SA2-MSG: FPS(512→128)  + 3 尺度 Ball(r=0.2/0.4/0.8) → 拼接 128+256+256=640 维
SA3:     Global Pooling → 1024 维
FC: 1024 → 512 → 256 → 40
```

### 核心组件

| 组件 | 功能 | 实现位置 |
|------|------|---------|
| `farthest_point_sample` | 最远点采样（FPS），均匀覆盖点云 | `model.py` |
| `query_ball_point` | 球形邻域查询，找局部邻居点 | `model.py` |
| `index_points` | 按索引取点/特征，通用 gather 操作 | `model.py` |
| `sample_and_group` | 整合 FPS + Ball Query + 局部坐标转换 | `model.py` |
| `SharedMLP` | 共享 MLP（Conv2d + BN + ReLU） | `model.py` |
| `PointNetSetAbstractionSSG` | 单尺度 SA 层 | `model.py` |
| `PointNetSetAbstractionMSG` | 多尺度 SA 层 | `model.py` |
| `LabelSmoothingCrossEntropy` | 标签平滑损失函数 | `model.py` |

---

## 训练策略

### 数据预处理

每个样本的处理流程：

```
原始点云（~10000 点）
  → 随机采样 1024 点（训练时无放回，测试时相同）
  → 零均值归一化（减去质心）
  → 单位球缩放（除以最大距离）
  → [训练时] 数据增强
```

### 数据增强（训练时）

| 增强方式 | 参数 | 目的 |
|---------|------|------|
| 随机绕 Y 轴旋转 | 角度 ∈ [0, 2π) | 模拟不同朝向 |
| 随机抖动（高斯噪声） | σ=0.01，clip=0.05 | 提升对噪声的鲁棒性 |
| 随机均匀缩放 | scale ∈ [0.8, 1.25] | 模拟不同尺寸 |

### 优化器与调度

- **优化器**：Adam（lr=0.001，weight_decay=1e-4）
- **学习率调度**：Cosine Annealing LR（T_max=200，eta_min=1e-5）
- **损失函数**：Label Smoothing Cross Entropy（smoothing=0.2）
- **内存缓存**：首轮将全部点云文件预加载到 RAM，后续轮次直接从内存读取（大幅减少 IO 开销）

---

## 实验结果

### 本地小批量验证（5 类，20 轮，RTX 4050 Laptop GPU）

> 用于验证代码正确性，非最终性能

| Epoch | Val Instance Acc | Val Class Acc | 备注 |
|-------|-----------------|---------------|------|
| 1     | 89.03%          | 80.48%        | 首轮 |
| 2     | 92.52%          | 92.89%        | |
| 5     | 97.51%          | 94.78%        | |
| 11    | 98.00%          | 95.47%        | |
| 17    | **98.50%**      | **97.33%**    | 最佳 |

5 类问题在 2 轮后即超过 92%，验证了模型架构的有效性。

### 预期完整训练性能（40 类，远程 GPU）

| 模型配置 | 预期 Instance Acc | 预期 Class Acc | 参考来源 |
|---------|------------------|---------------|---------|
| SSG，仅坐标 | ~90.7% | ~87% | 论文原始结果 |
| SSG + 法向量 | ~91.9% | ~89% | 论文原始结果 |
| MSG + 法向量 | ~92.5%+ | ~90%+ | 论文原始结果 |

---

## 提交格式

`predictions.csv` 的每行格式：

```
{sample_id},{predicted_class}
```

示例：

```
airplane_0627,airplane
bathtub_0107,bathtub
chair_0891,chair
```

生成命令：

```bash
python test.py \
  --checkpoint checkpoints/best_model_ssg_normals.pth \
  --split test \
  --tta 5 \
  --output predictions.csv
```

`--tta 5` 表示对每个样本进行 5 次随机采样并投票，可比单次推理提升约 0.5~1% 的准确率。

---

## 参考文献

```
Charles R. Qi, Li Yi, Hao Su, Leonidas J. Guibas.
PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space.
NeurIPS 2017. arXiv:1706.02413
```
