"""
model.py — PointNet++ 三维点云分类网络

基于论文：PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space
         Qi et al., NeurIPS 2017  (arXiv:1706.02413)

本文件实现两种分类网络变体：
  - PointNet2ClsSSG：Single Scale Grouping（单尺度分组），简洁高效
  - PointNet2ClsMSG：Multi-Scale Grouping（多尺度分组），精度更高

核心数据流（SSG 分类）：
  输入 (B, N, 3) ──SA1──► (B, 512, 128) ──SA2──► (B, 128, 256)
                 ──SA3(global)──► (B, 1, 1024) ──FC──► (B, 40)

其中每个 SA 层 = Farthest Point Sampling + Ball Query Grouping + mini-PointNet
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ===========================================================================
# 第一部分：基础几何操作
# ===========================================================================

def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """最远点采样（Farthest Point Sampling, FPS）。

    从点云中迭代地选取与已选点集距离最远的点，确保采样点均匀覆盖整个点云。
    相比随机采样，FPS 在稀疏区域和密集区域都能提供更均匀的覆盖。

    算法步骤：
      1. 随机选一个起始点作为第一个采样点
      2. 计算所有点到已选点集的最小距离
      3. 选距离最大的点加入采样集
      4. 重复 2-3 直到选够 npoint 个点

    Args:
        xyz   : 输入点云坐标，形状 (B, N, 3)，B=batch size, N=点数。
        npoint: 需要采样的点数。

    Returns:
        采样点的索引，形状 (B, npoint)，数值范围 [0, N)。
    """
    B, N, _ = xyz.shape
    device = xyz.device

    # 存储每轮选出的采样点索引
    centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)

    # 每个点到当前采样集的最小距离，初始化为无穷大
    distance = torch.ones(B, N, device=device) * 1e10

    # 随机选取第一个采样点的索引（每个 batch 独立随机）
    farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)

    # 辅助索引，用于 gather 操作
    batch_indices = torch.arange(B, dtype=torch.long, device=device)

    for i in range(npoint):
        # 记录当前选出的最远点
        centroids[:, i] = farthest

        # 取出当前最远点的坐标，形状 (B, 3) → (B, 1, 3)
        centroid_xyz = xyz[batch_indices, farthest, :].unsqueeze(1)  # (B, 1, 3)

        # 计算所有点到当前最远点的平方距离，形状 (B, N)
        dist = ((xyz - centroid_xyz) ** 2).sum(dim=-1)

        # 更新最小距离：取每个点到所有已选点的最小距离
        distance = torch.minimum(distance, dist)

        # 下一个最远点 = 当前最小距离最大的点
        farthest = distance.argmax(dim=-1)  # (B,)

    return centroids  # (B, npoint)


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """根据索引从点云中取出对应的点特征。

    这是一个通用的 gather 辅助函数，支持多维索引（用于 Ball Query 结果）。

    Args:
        points: 点特征张量，形状 (B, N, C)。
        idx   : 索引张量，形状 (B, ...) 任意维度。

    Returns:
        采集到的特征，形状 (B, ..., C)，与 idx 的前缀维度一致。

    示例：
        idx.shape = (B, S)    → 返回 (B, S, C)    （FPS 采样后取坐标）
        idx.shape = (B, S, K) → 返回 (B, S, K, C) （Ball Query 后取邻居特征）
    """
    B = points.shape[0]
    device = points.device

    # 构造 batch 维度的广播索引
    view_shape = [B] + [1] * (idx.dim() - 1)   # e.g. [B, 1, 1]
    repeat_shape = [1] + list(idx.shape[1:])    # e.g. [1, S, K]
    batch_indices = (
        torch.arange(B, dtype=torch.long, device=device)
        .view(*view_shape)
        .repeat(*repeat_shape)
    )  # 形状与 idx 一致

    return points[batch_indices, idx, :]  # (B, ..., C)


def query_ball_point(
    radius: float,
    nsample: int,
    xyz: torch.Tensor,
    new_xyz: torch.Tensor,
) -> torch.Tensor:
    """球形邻域查询（Ball Query）。

    对每个查询点（centroid），在原始点云中找到半径 radius 范围内的点。
    若邻域内点数超过 nsample，随机取 nsample 个；若不足，重复填充第一个点。

    相比 kNN，球形查询保证了固定的局部区域尺度，使局部特征在空间中更具一致性，
    适合点云的局部模式识别（论文第 3.2 节）。

    Args:
        radius  : 球形邻域半径。
        nsample : 每个邻域最多采样的点数（上限 K）。
        xyz     : 原始点云坐标，形状 (B, N, 3)。
        new_xyz : 查询点（centroids）坐标，形状 (B, S, 3)。

    Returns:
        每个 centroid 的邻域点索引，形状 (B, S, nsample)。
        索引指向原始点云 xyz 中的点。
    """
    B, N, _ = xyz.shape
    _, S, _ = new_xyz.shape
    device = xyz.device

    # 计算每个 centroid 到所有点的平方距离，形状 (B, S, N)
    # 利用广播：(B,S,1,3) - (B,1,N,3) → (B,S,N,3) → sum → (B,S,N)
    sq_dists = (
        (new_xyz.unsqueeze(2) - xyz.unsqueeze(1)) ** 2
    ).sum(dim=-1)  # (B, S, N)

    # 初始化结果为 0（用第一个点填充不在球内的位置）
    group_idx = torch.arange(N, dtype=torch.long, device=device) \
                    .view(1, 1, N).expand(B, S, N)  # (B, S, N)

    # 将距离超出半径平方的点的索引设为 N（超出范围的标记）
    group_idx = group_idx.clone()
    group_idx[sq_dists > radius ** 2] = N

    # 按距离排序（近邻优先），取前 nsample 个；超出范围的（=N）排在末尾
    group_idx = group_idx.sort(dim=-1)[0][:, :, :nsample]  # (B, S, nsample)

    # 处理邻域内点数不足 nsample 的情况：重复第一个邻居来填充
    # 若第一列仍是 N，说明连一个邻居都找不到，此时填充 centroid 自身（第一列）
    group_first = group_idx[:, :, 0:1].expand_as(group_idx)  # (B, S, nsample)
    # 用有效的第一个邻居替换越界（=N）的位置
    mask = group_idx >= N
    group_idx[mask] = group_first[mask]

    return group_idx  # (B, S, nsample)


def sample_and_group(
    npoint: int,
    radius: float,
    nsample: int,
    xyz: torch.Tensor,
    features: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """将 FPS 采样与 Ball Query 分组合并，并计算局部坐标。

    这是 Set Abstraction 层的预处理步骤，完成：
      1. FPS 采样得到 npoint 个 centroids
      2. Ball Query 找每个 centroid 的 nsample 个邻居
      3. 将邻居坐标转为相对于 centroid 的局部坐标系
      4. 拼接局部坐标与点特征（若有）

    Args:
        npoint  : 采样点数（centroids 数量）。
        radius  : Ball Query 的半径。
        nsample : 每个 centroid 的邻居数量。
        xyz     : 当前层点坐标，形状 (B, N, 3)。
        features: 当前层点特征，形状 (B, N, C_in)，可为 None（第一层无额外特征）。

    Returns:
        new_xyz        : centroid 坐标，形状 (B, npoint, 3)。
        new_features   : 分组后的局部特征，形状 (B, npoint, nsample, C_in + 3)。
                         每行包含：局部坐标（3维）+ 原始点特征（C_in维）。
        grouped_xyz    : 邻居的绝对坐标，形状 (B, npoint, nsample, 3)（调试用）。
        fps_idx        : FPS 采样索引，形状 (B, npoint)（调试用）。
    """
    B, N, C = xyz.shape

    # ---------- Step 1: FPS 采样 centroids ----------
    fps_idx = farthest_point_sample(xyz, npoint)  # (B, npoint)
    new_xyz = index_points(xyz, fps_idx)           # (B, npoint, 3)

    # ---------- Step 2: Ball Query 分组 ----------
    group_idx = query_ball_point(radius, nsample, xyz, new_xyz)  # (B, npoint, nsample)
    grouped_xyz = index_points(xyz, group_idx)                    # (B, npoint, nsample, 3)

    # ---------- Step 3: 转为局部坐标系 ----------
    # 减去 centroid 坐标，使每个局部区域以 centroid 为原点
    # 论文第 3.2 节："coordinates of points are translated to a local frame relative to centroid"
    grouped_xyz_local = grouped_xyz - new_xyz.unsqueeze(2)  # (B, npoint, nsample, 3)

    # ---------- Step 4: 拼接点特征 ----------
    if features is not None:
        grouped_features = index_points(features, group_idx)   # (B, npoint, nsample, C_in)
        # 将局部坐标拼接到点特征前面
        new_features = torch.cat([grouped_xyz_local, grouped_features], dim=-1)
    else:
        # 第一层：只有坐标，无额外特征
        new_features = grouped_xyz_local  # (B, npoint, nsample, 3)

    return new_xyz, new_features, grouped_xyz, fps_idx


def sample_and_group_all(
    xyz: torch.Tensor,
    features: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """全局集合抽象：将整个点云视为一个单一的局部区域（第三个 SA 层使用）。

    当 npoint=1 时，我们把所有点都归属于一个"超级 centroid"（原点），
    从而将点云聚合为一个全局特征向量。

    Args:
        xyz     : 点坐标，形状 (B, N, 3)。
        features: 点特征，形状 (B, N, C_in)，可为 None。

    Returns:
        new_xyz    : 全零 centroid，形状 (B, 1, 3)。
        new_features: 所有点特征拼接后，形状 (B, 1, N, C_in + 3)。
    """
    B, N, C = xyz.shape
    device = xyz.device

    # 全局 centroid 设为原点（因为点云已归一化到零均值）
    new_xyz = torch.zeros(B, 1, C, device=device)  # (B, 1, 3)

    # 将所有点的坐标拼接到特征前面
    grouped_xyz = xyz.unsqueeze(1)  # (B, 1, N, 3)
    if features is not None:
        grouped_features = features.unsqueeze(1)  # (B, 1, N, C_in)
        new_features = torch.cat([grouped_xyz, grouped_features], dim=-1)
    else:
        new_features = grouped_xyz  # (B, 1, N, 3)

    return new_xyz, new_features  # (B,1,3), (B,1,N,C+3)


# ===========================================================================
# 第二部分：网络模块
# ===========================================================================

class SharedMLP(nn.Sequential):
    """共享 MLP（Shared MLP），等价于对每个点独立应用的全连接层。

    在点云中，"共享 MLP" 是通过 1D 卷积实现的：
      - 将点云特征从 (B, C_in, N) 变换为 (B, C_out, N)
      - 每个点的变换权重相同（共享），故名"共享 MLP"
      - 等价于 Conv1d(kernel_size=1) + BatchNorm + ReLU

    Args:
        in_channels : 输入特征维度。
        mlp_channels: 隐藏层和输出层的通道数列表。
    """

    def __init__(self, in_channels: int, mlp_channels: list[int]) -> None:
        layers: list[nn.Module] = []
        c_in = in_channels
        for c_out in mlp_channels:
            layers.append(nn.Conv2d(c_in, c_out, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm2d(c_out))
            layers.append(nn.ReLU(inplace=True))
            c_in = c_out
        super().__init__(*layers)


class PointNetSetAbstractionSSG(nn.Module):
    """Set Abstraction 层 — Single Scale Grouping（SSG）版本。

    这是 PointNet++ 的核心构建块，实现论文第 3.2 节的层次化特征学习：
      1. Sampling: FPS 采样 npoint 个 centroid
      2. Grouping: Ball Query 找每个 centroid 的 nsample 个邻居
      3. PointNet: 对每个局部区域运行 mini-PointNet（共享 MLP + MaxPool）

    输入  → SA → 输出（特征维度提升，点数减少）

    Args:
        npoint    : 输出点数（centroids 数量）。
        radius    : Ball Query 半径。
        nsample   : 每个局部区域的最大点数。
        in_channel: 输入点特征维度（不含坐标）。
        mlp       : MLP 各层的输出通道数列表。
        group_all : 若为 True，则做全局聚合（npoint=1，处理最后一个 SA 层）。
    """

    def __init__(
        self,
        npoint: int | None,
        radius: float | None,
        nsample: int | None,
        in_channel: int,
        mlp: list[int],
        group_all: bool = False,
    ) -> None:
        super().__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        self.group_all = group_all
        # 第一层 MLP 的输入是局部坐标（3维）+ 点特征（in_channel 维）
        self.mlp_convs = SharedMLP(in_channel + 3, mlp)
        self.out_channels = mlp[-1]

    def forward(
        self,
        xyz: torch.Tensor,
        features: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """前向传播。

        Args:
            xyz     : 当前层点坐标，形状 (B, N, 3)。
            features: 当前层点特征，形状 (B, N, C_in)，第一层可为 None。

        Returns:
            new_xyz    : 采样后的 centroid 坐标，形状 (B, npoint, 3)。
            new_features: 每个 centroid 的聚合特征，形状 (B, npoint, C_out)。
        """
        # ---------- 分组：得到每个 centroid 的局部区域特征 ----------
        if self.group_all:
            # 全局聚合（最后一个 SA 层）
            new_xyz, grouped_features = sample_and_group_all(xyz, features)
            # grouped_features: (B, 1, N, C_in + 3)
        else:
            # 局部分组
            new_xyz, grouped_features, _, _ = sample_and_group(
                self.npoint, self.radius, self.nsample, xyz, features
            )
            # grouped_features: (B, npoint, nsample, C_in + 3)

        # ---------- 调整维度以适配 Conv2d ----------
        # Conv2d 期望输入 (B, C, H, W)
        # 这里：H = npoint（区域数），W = nsample（每区域点数）
        x = grouped_features.permute(0, 3, 1, 2)  # (B, C_in+3, npoint, nsample)

        # ---------- 共享 MLP ----------
        x = self.mlp_convs(x)  # (B, C_out, npoint, nsample)

        # ---------- 最大池化：聚合每个局部区域 ----------
        # 对 nsample 维度取最大值，得到每个 centroid 的代表特征
        x = x.max(dim=-1)[0]  # (B, C_out, npoint)

        # 转回 (B, npoint, C_out) 以保持接口统一
        new_features = x.permute(0, 2, 1)  # (B, npoint, C_out)

        return new_xyz, new_features


class PointNetSetAbstractionMSG(nn.Module):
    """Set Abstraction 层 — Multi-Scale Grouping（MSG）版本。

    MSG 同时在多个半径尺度上进行 Ball Query 和特征提取，
    然后拼接不同尺度的特征。这使网络能够同时捕获细节和全局结构，
    对非均匀采样密度更具鲁棒性（论文第 3.3 节）。

    Args:
        npoint       : 输出 centroid 数量。
        radius_list  : 各尺度的 Ball Query 半径列表。
        nsample_list : 各尺度对应的邻居数量上限列表。
        in_channel   : 输入点特征维度（不含坐标）。
        mlp_list     : 各尺度对应的 MLP 通道数列表，每个元素是一个列表。
    """

    def __init__(
        self,
        npoint: int,
        radius_list: list[float],
        nsample_list: list[int],
        in_channel: int,
        mlp_list: list[list[int]],
    ) -> None:
        super().__init__()
        self.npoint = npoint
        self.radius_list = radius_list
        self.nsample_list = nsample_list

        # 为每个尺度创建独立的共享 MLP
        self.conv_blocks = nn.ModuleList()
        for mlp in mlp_list:
            self.conv_blocks.append(SharedMLP(in_channel + 3, mlp))

        # 输出维度 = 所有尺度的最后一层通道数之和
        self.out_channels = sum(mlp[-1] for mlp in mlp_list)

    def forward(
        self,
        xyz: torch.Tensor,
        features: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """前向传播：对每个尺度独立提取特征，然后拼接。

        Args:
            xyz     : 当前层点坐标，形状 (B, N, 3)。
            features: 当前层点特征，形状 (B, N, C_in)，可为 None。

        Returns:
            new_xyz    : centroid 坐标，形状 (B, npoint, 3)。
            new_features: 多尺度拼接特征，形状 (B, npoint, sum(C_out_i))。
        """
        B, N, _ = xyz.shape

        # 所有尺度共用同一组 FPS centroids（节省计算）
        fps_idx = farthest_point_sample(xyz, self.npoint)  # (B, npoint)
        new_xyz = index_points(xyz, fps_idx)               # (B, npoint, 3)

        # 收集各尺度的特征
        scale_features: list[torch.Tensor] = []
        for radius, nsample, conv_block in zip(
            self.radius_list, self.nsample_list, self.conv_blocks
        ):
            # Ball Query 分组
            group_idx = query_ball_point(radius, nsample, xyz, new_xyz)
            grouped_xyz = index_points(xyz, group_idx)               # (B, npoint, nsample, 3)
            grouped_xyz_local = grouped_xyz - new_xyz.unsqueeze(2)   # 转局部坐标

            if features is not None:
                grouped_feats = index_points(features, group_idx)    # (B, npoint, nsample, C_in)
                grouped_input = torch.cat([grouped_xyz_local, grouped_feats], dim=-1)
            else:
                grouped_input = grouped_xyz_local  # (B, npoint, nsample, 3)

            # 共享 MLP + 最大池化
            x = grouped_input.permute(0, 3, 1, 2)  # (B, C_in+3, npoint, nsample)
            x = conv_block(x)                       # (B, C_out_i, npoint, nsample)
            x = x.max(dim=-1)[0]                    # (B, C_out_i, npoint)
            scale_features.append(x)

        # 拼接所有尺度的特征
        new_features = torch.cat(scale_features, dim=1)  # (B, sum(C_out_i), npoint)
        new_features = new_features.permute(0, 2, 1)     # (B, npoint, sum(C_out_i))

        return new_xyz, new_features


# ===========================================================================
# 第三部分：完整分类网络
# ===========================================================================

class PointNet2ClsSSG(nn.Module):
    """PointNet++ 分类网络 — Single Scale Grouping 版本。

    网络架构（来自论文 Appendix B.1）：
      SA(512, r=0.2, [64,64,128])
      → SA(128, r=0.4, [128,128,256])
      → SA(global, [256,512,1024])
      → FC(512, dp=0.5)
      → FC(256, dp=0.5)
      → FC(num_classes)

    输入：点云 (B, N, in_channel)，其中 in_channel=3（仅坐标）或 6（含法向量）。
    输出：类别 logits (B, num_classes)。

    Args:
        num_classes: 分类类别数（ModelNet40 为 40）。
        in_channel : 输入特征维度，3 或 6（含法向量）。
    """

    def __init__(self, num_classes: int = 40, in_channel: int = 3) -> None:
        super().__init__()

        # 第一层 SA：输入坐标 xyz，无额外特征（in_channel - 3 为额外特征维度）
        # 注意：SA 层的 in_channel 参数指除 xyz 之外的特征维度
        extra_channel = in_channel - 3  # 0（仅坐标）或 3（含法向量）

        # SA 层 1：512 个 centroids，半径 0.2，每邻域 32 个点
        # MLP: (extra+3) → 64 → 64 → 128
        self.sa1 = PointNetSetAbstractionSSG(
            npoint=512, radius=0.2, nsample=32,
            in_channel=extra_channel,
            mlp=[64, 64, 128]
        )

        # SA 层 2：128 个 centroids，半径 0.4，每邻域 64 个点
        # 输入特征维度 = SA1 输出 128 维
        # MLP: (128+3) → 128 → 128 → 256
        self.sa2 = PointNetSetAbstractionSSG(
            npoint=128, radius=0.4, nsample=64,
            in_channel=128,    # SA1 输出 128 维
            mlp=[128, 128, 256]
        )

        # SA 层 3（全局聚合）：npoint=1，将整个点云聚合为单个特征向量
        # 输入特征维度 = SA2 输出 256 维
        # MLP: (256+3) → 256 → 512 → 1024
        self.sa3 = PointNetSetAbstractionSSG(
            npoint=None, radius=None, nsample=None,
            in_channel=256,    # SA2 输出 256 维
            mlp=[256, 512, 1024],
            group_all=True
        )

        # 全连接分类头
        self.fc1 = nn.Linear(1024, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.drop1 = nn.Dropout(p=0.5)

        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.drop2 = nn.Dropout(p=0.5)

        self.fc3 = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x: 输入点云，形状 (B, N, in_channel)。
               in_channel=3 时为 xyz；in_channel=6 时为 xyz+法向量。

        Returns:
            logits: 类别 logit，形状 (B, num_classes)。未经 Softmax，
                    配合 CrossEntropyLoss 直接使用。
        """
        B, N, _ = x.shape

        # 分离坐标和额外特征
        xyz = x[:, :, :3]          # (B, N, 3)
        if x.shape[2] > 3:
            features = x[:, :, 3:]  # (B, N, 3) 法向量
        else:
            features = None

        # ---------- 3 个 Set Abstraction 层 ----------
        xyz, features = self.sa1(xyz, features)   # (B, 512, 3), (B, 512, 128)
        xyz, features = self.sa2(xyz, features)   # (B, 128, 3), (B, 128, 256)
        xyz, features = self.sa3(xyz, features)   # (B, 1, 3),   (B, 1, 1024)

        # 压缩 npoint=1 维度，得到全局特征向量
        x = features.squeeze(1)  # (B, 1024)

        # ---------- 全连接分类头（含 BN 和 Dropout） ----------
        x = self.drop1(F.relu(self.bn1(self.fc1(x))))  # (B, 512)
        x = self.drop2(F.relu(self.bn2(self.fc2(x))))  # (B, 256)
        x = self.fc3(x)                                # (B, num_classes)

        return x


class PointNet2ClsMSG(nn.Module):
    """PointNet++ 分类网络 — Multi-Scale Grouping 版本（精度更高）。

    网络架构（来自论文 Appendix B.1）：
      SA(512, [r=0.1,0.2,0.4], [[32,32,64],[64,64,128],[64,96,128]])
      → SA(128, [r=0.2,0.4,0.8], [[64,64,128],[128,128,256],[128,128,256]])
      → SA(global, [256,512,1024])
      → FC(512, dp=0.5) → FC(256, dp=0.5) → FC(num_classes)

    与 SSG 的区别：每个 SA 层使用 3 种不同半径同时提取特征，
    最终拼接得到更丰富的多尺度表示。

    Args:
        num_classes: 类别数（默认 40）。
        in_channel : 输入特征维度，3 或 6。
    """

    def __init__(self, num_classes: int = 40, in_channel: int = 3) -> None:
        super().__init__()
        extra_channel = in_channel - 3

        # MSG SA 层 1：3 个尺度的特征输出维度分别为 64, 128, 128，拼接后 320
        self.sa1 = PointNetSetAbstractionMSG(
            npoint=512,
            radius_list=[0.1, 0.2, 0.4],
            nsample_list=[16, 32, 128],
            in_channel=extra_channel,
            mlp_list=[[32, 32, 64], [64, 64, 128], [64, 96, 128]]
        )
        # SA1 输出 64+128+128 = 320 维

        # MSG SA 层 2：3 个尺度拼接后 128+256+256 = 640
        self.sa2 = PointNetSetAbstractionMSG(
            npoint=128,
            radius_list=[0.2, 0.4, 0.8],
            nsample_list=[32, 64, 128],
            in_channel=self.sa1.out_channels,   # 320
            mlp_list=[[64, 64, 128], [128, 128, 256], [128, 128, 256]]
        )
        # SA2 输出 128+256+256 = 640 维

        # 全局 SA 层 3
        self.sa3 = PointNetSetAbstractionSSG(
            npoint=None, radius=None, nsample=None,
            in_channel=self.sa2.out_channels,   # 640
            mlp=[256, 512, 1024],
            group_all=True
        )

        self.fc1 = nn.Linear(1024, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.drop1 = nn.Dropout(p=0.5)

        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.drop2 = nn.Dropout(p=0.5)

        self.fc3 = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播，接口与 PointNet2ClsSSG 完全一致。"""
        xyz = x[:, :, :3]
        features = x[:, :, 3:] if x.shape[2] > 3 else None

        xyz, features = self.sa1(xyz, features)
        xyz, features = self.sa2(xyz, features)
        xyz, features = self.sa3(xyz, features)

        x = features.squeeze(1)  # (B, 1024)

        x = self.drop1(F.relu(self.bn1(self.fc1(x))))
        x = self.drop2(F.relu(self.bn2(self.fc2(x))))
        x = self.fc3(x)

        return x


# ===========================================================================
# 第四部分：损失函数
# ===========================================================================

class LabelSmoothingCrossEntropy(nn.Module):
    """标签平滑交叉熵损失（Label Smoothing Cross Entropy）。

    通过将标签从 one-hot 软化为均匀分布与 one-hot 的线性插值，
    减少过拟合，提升泛化能力。常用于分类任务的训练技巧。

    Args:
        smoothing: 平滑系数 ε（论文中常用 0.1~0.2）。
    """

    def __init__(self, smoothing: float = 0.2) -> None:
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred  : 模型输出 logit，形状 (B, C)。
            target: 真实类别索引，形状 (B,)。

        Returns:
            标量损失值。
        """
        C = pred.size(1)
        log_prob = F.log_softmax(pred, dim=-1)

        # 构造平滑后的目标分布
        # 正确类别的概率 = 1 - ε + ε/C，其余类别 = ε/C
        with torch.no_grad():
            smooth_target = torch.full_like(log_prob, self.smoothing / C)
            smooth_target.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing + self.smoothing / C)

        return -(smooth_target * log_prob).sum(dim=-1).mean()
