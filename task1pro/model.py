"""
model.py — PointRWKV 三维点云分类模型

基于论文: "PointRWKV: Efficient RWKV-Like Model for Hierarchical Point Cloud Learning"
         arXiv:2405.15214v2

架构概述：
  输入点云经多尺度 FPS+kNN 分组和 MiniPointNet 嵌入后生成 token 序列。
  每个 PRWKV Block 包含两条并行分支：
    - IFM（集成特征调制）：BQE + 双向 WKV 元素级扫描 + 通道混合 FFN
    - LGM（局部图融合）：kNN 图 + 图稳定器机制（3 次迭代 GNN）
  最终通过全局池化 + MLP 分类头输出类别预测。

从头训练（无 ShapeNet 预训练）在 ModelNet40 上预期约 94.7% OA（论文 Table A1）。
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ===========================================================================
# 通用辅助：标签平滑损失
# ===========================================================================

class LabelSmoothingCrossEntropy(nn.Module):
    """标签平滑交叉熵损失，防止模型过度自信。

    Args:
        smoothing: 平滑系数，论文推荐 0.2。
    """

    def __init__(self, smoothing: float = 0.2) -> None:
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        num_classes = pred.size(-1)
        log_prob = F.log_softmax(pred, dim=-1)
        nll = -log_prob.gather(dim=-1, index=target.unsqueeze(1)).squeeze(1)
        smooth_loss = -log_prob.mean(dim=-1)
        return ((1.0 - self.smoothing) * nll + self.smoothing * smooth_loss).mean()


# ===========================================================================
# 几何采样与分组
# ===========================================================================

def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """最远点采样（FPS），返回 npoint 个中心点的索引。

    每次从剩余点中选取距离已选集合最远的点，确保采样点均匀覆盖点云表面。

    Args:
        xyz   : (B, N, 3) 点云坐标。
        npoint: 采样数量 G。

    Returns:
        centroids: (B, G) 中心点在原始点集中的索引。
    """
    B, N, _ = xyz.shape
    device = xyz.device
    centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
    distance  = torch.full((B, N), 1e10, device=device)
    farthest  = torch.randint(0, N, (B,), dtype=torch.long, device=device)
    batch_idx = torch.arange(B, dtype=torch.long, device=device)

    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_idx, farthest].unsqueeze(1)        # (B, 1, 3)
        dist = ((xyz - centroid) ** 2).sum(dim=-1)               # (B, N)
        distance = torch.minimum(distance, dist)
        farthest = distance.argmax(dim=-1)

    return centroids


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """按索引从点云中提取子集。

    Args:
        points: (B, N, C) 点特征。
        idx   : (B, ...) 任意形状的索引张量。

    Returns:
        (B, ..., C) 对应索引处的特征。
    """
    B = points.shape[0]
    device = points.device
    idx_flat  = idx.reshape(B, -1)
    batch_idx = torch.arange(B, device=device).unsqueeze(1).expand_as(idx_flat)
    res = points[batch_idx, idx_flat]
    return res.reshape(*idx.shape, points.shape[-1])


def knn_group(
    xyz: torch.Tensor,
    new_xyz: torch.Tensor,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """对每个中心点找 k 个最近邻，返回相对坐标 patch 和邻居索引。

    Args:
        xyz    : (B, N, 3) 全部点坐标。
        new_xyz: (B, G, 3) 中心点坐标。
        k      : 每组邻居数。

    Returns:
        grouped_xyz: (B, G, k, 3) 以中心为原点的相对坐标。
        group_idx  : (B, G, k) 邻居在原始点集中的索引。
    """
    sq_dist = (
        (new_xyz ** 2).sum(-1, keepdim=True)
        + (xyz ** 2).sum(-1, keepdim=True).transpose(1, 2)
        - 2 * torch.bmm(new_xyz, xyz.transpose(1, 2))
    ).clamp(min=0.0)

    _, group_idx = sq_dist.topk(k, dim=-1, largest=False)     # (B, G, k)
    grouped_xyz  = index_points(xyz, group_idx)                # (B, G, k, 3)
    grouped_xyz -= new_xyz.unsqueeze(2)                        # 转为相对坐标
    return grouped_xyz, group_idx


# ===========================================================================
# MiniPointNet：局部 patch 嵌入
# ===========================================================================

class MiniPointNet(nn.Module):
    """对每个局部 patch 做特征提取（共享 MLP + max-pool），等同于论文 patch embedding。

    Args:
        in_ch    : 输入通道（3=xyz，6=xyz+法向量）。
        embed_dim: 输出 token 维度。
    """

    def __init__(self, in_ch: int = 3, embed_dim: int = 384) -> None:
        super().__init__()
        mid = max(64, embed_dim // 4)
        # 共享 MLP，用 Conv1d 实现（比 Linear + reshape 更高效）
        self.conv1 = nn.Conv1d(in_ch, mid, 1)
        self.bn1   = nn.BatchNorm1d(mid)
        self.conv2 = nn.Conv1d(mid, mid * 2, 1)
        self.bn2   = nn.BatchNorm1d(mid * 2)
        self.conv3 = nn.Conv1d(mid * 2, embed_dim, 1)
        self.bn3   = nn.BatchNorm1d(embed_dim)

    def forward(self, grouped_xyz: torch.Tensor) -> torch.Tensor:
        """
        Args:
            grouped_xyz: (B, G, k, in_ch)

        Returns:
            tokens: (B, G, embed_dim)
        """
        B, G, k, C = grouped_xyz.shape
        # 展开为 (B*G, in_ch, k) 后用 Conv1d
        x = grouped_xyz.reshape(B * G, k, C).permute(0, 2, 1)   # (B*G, in_ch, k)
        x = F.gelu(self.bn1(self.conv1(x)))
        x = F.gelu(self.bn2(self.conv2(x)))
        x = F.gelu(self.bn3(self.conv3(x)))                      # (B*G, embed_dim, k)
        x, _ = x.max(dim=-1)                                     # max-pool: (B*G, embed_dim)
        return x.reshape(B, G, -1)                               # (B, G, embed_dim)


# ===========================================================================
# BQE：双向二次展开（Bidirectional Quadratic Expansion）
# ===========================================================================

class BQE(nn.Module):
    """双向二次展开，实现论文公式 (2)。

    通过将左右相邻 token 的特征切片混合到当前 token，
    使每个 token 感知邻近上下文，扩大感受野。

    BQE(X) = X + (1 - μ) ⊙ X*
    其中 X* = Concat(X_left[:C/4], X_right[C/4:C/2],
                      X_left[C/2:3C/4], X_right[3C/4:])

    Args:
        dim: 通道数 C（需能被 4 整除）。
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        assert dim % 4 == 0, "BQE 要求 dim 能被 4 整除"
        # μ 初始为 1，使初始状态等同于恒等变换，逐渐学习混合比例
        self.mu = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, C)

        Returns:
            (B, T, C)，感知邻居上下文后的 token。
        """
        Q = x.shape[-1] // 4
        x_prev = torch.cat([x[:, :1], x[:, :-1]], dim=1)    # 左邻（向前移位）
        x_next = torch.cat([x[:, 1:], x[:, -1:]], dim=1)    # 右邻（向后移位）

        x_star = torch.cat([
            x_prev[..., :Q],
            x_next[..., Q:2*Q],
            x_prev[..., 2*Q:3*Q],
            x_next[..., 3*Q:],
        ], dim=-1)
        return x + (1.0 - self.mu) * x_star


# ===========================================================================
# BiWKV：双向 WKV 注意力（向量化元素级扫描，高效纯 PyTorch 实现）
# ===========================================================================

class BiWKV(nn.Module):
    """双向 WKV 注意力，基于 RWKV 改编，适配点云 token 序列。

    核心思路（逐通道独立计算，O(T) 状态 + 向量化 O(T²) 扫描）：
      wkv_fwd[t] = Σ_{i≤t} w^{t-i} * k[i] * v[i]
      wkv_bwd[t] = Σ_{i≥t} w^{i-t} * k[i] * v[i]
      output[t]  = r[t] * (wkv_fwd[t] + wkv_bwd[t]) + u * k[t] * v[t]

    其中 w（时间衰减）为逐通道可学习参数，u 为当前 token 的 boost。

    Args:
        dim      : 通道数 C。
        num_heads: 多头数（影响 LayerNorm 分组，此处仍逐通道计算）。
    """

    def __init__(self, dim: int, num_heads: int = 6) -> None:
        super().__init__()
        self.dim = dim

        # 逐通道时间衰减参数（论文公式 3 的简化版）
        # time_decay 存储 log(-log(w))，w = exp(-exp(time_decay)) ∈ (0, 1)
        self.time_decay = nn.Parameter(torch.ones(dim))

        # 当前 token boost（论文中的 u）
        self.u = nn.Parameter(torch.zeros(dim))

        # 时间移位混合（RWKV 风格 token-shift，减少对位置顺序的敏感性）
        self.mu_r = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_k = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_v = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_g = nn.Parameter(torch.ones(dim) * 0.5)

        # R/K/V/G/O 线性投影
        self.proj_r = nn.Linear(dim, dim, bias=False)
        self.proj_k = nn.Linear(dim, dim, bias=False)
        self.proj_v = nn.Linear(dim, dim, bias=False)
        self.proj_g = nn.Linear(dim, dim, bias=False)
        self.proj_o = nn.Linear(dim, dim, bias=False)
        self.ln_out  = nn.LayerNorm(dim)

    def _time_shift_mix(
        self,
        x: torch.Tensor,
        x_prev: torch.Tensor,
        mu: torch.Tensor,
    ) -> torch.Tensor:
        """将当前 token 与前一 token 按比例 μ 混合（RWKV token-shift）。"""
        return x * mu + x_prev * (1.0 - mu)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, C)，BQE 处理后的 token 序列。

        Returns:
            out: (B, T, C)
        """
        B, T, C = x.shape

        # 前一时间步 token（边界复制第一个）
        x_prev = torch.cat([x[:, :1], x[:, :-1]], dim=1)   # (B, T, C)

        # 带时间移位混合的 R/K/V/G 投影
        r = self.proj_r(self._time_shift_mix(x, x_prev, self.mu_r))
        k = self.proj_k(self._time_shift_mix(x, x_prev, self.mu_k))
        v = self.proj_v(self._time_shift_mix(x, x_prev, self.mu_v))
        g = self.proj_g(self._time_shift_mix(x, x_prev, self.mu_g))

        # 时间衰减：w[c] = exp(-exp(time_decay[c]))，值域 (0, 1)
        w = torch.exp(-torch.exp(self.time_decay)).clamp(1e-6, 1 - 1e-6)   # (C,)

        # ---------- 向量化双向 WKV 扫描 ----------
        # 构建衰减矩阵 D (T, T)：D[t, i] = w^|t-i|
        # 前向：D_fwd[t, i] = w^(t-i) if t>=i else 0
        # 后向：D_bwd[t, i] = w^(i-t) if t<=i else 0
        t_idx = torch.arange(T, device=x.device, dtype=x.dtype)
        i_idx = torch.arange(T, device=x.device, dtype=x.dtype)
        diff  = t_idx.unsqueeze(1) - i_idx.unsqueeze(0)    # (T, T)

        # 对每个通道 c：D_fwd[t,i,c] = w[c]^(t-i) if t>=i, else 0
        # 使用广播：diff (T,T) + log(w) (C,) → exponent (T, T, C)
        log_w = torch.log(w)                                # (C,)
        fwd_mask = (diff >= 0).float()                      # (T, T)
        bwd_mask = (diff <= 0).float()

        # (T, T, C)：每个 (t, i, c) 处的衰减权重
        D_fwd = torch.exp(diff.clamp(min=0).unsqueeze(-1) * log_w.unsqueeze(0).unsqueeze(0)) * fwd_mask.unsqueeze(-1)
        D_bwd = torch.exp((-diff).clamp(min=0).unsqueeze(-1) * log_w.unsqueeze(0).unsqueeze(0)) * bwd_mask.unsqueeze(-1)

        # kv = k ⊙ v, shape (B, T, C)
        kv = k * v

        # wkv_fwd[b, t, c] = Σ_i D_fwd[t, i, c] * kv[b, i, c]
        # = einsum('tic,bic->btc', D_fwd, kv)
        wkv_fwd = torch.einsum('tic,bic->btc', D_fwd, kv)  # (B, T, C)
        wkv_bwd = torch.einsum('tic,bic->btc', D_bwd, kv)  # (B, T, C)

        # 当前 token boost：u * k[t] * v[t]（不参与累积，单独计算）
        boost = torch.exp(self.u) * kv                      # (B, T, C)

        # 合并：r ⊙ (fwd + bwd) + boost
        wkv = r * (wkv_fwd + wkv_bwd) + boost              # (B, T, C)

        # 门控输出：SiLU(G) ⊙ LayerNorm(wkv)
        out = F.silu(g) * self.ln_out(wkv)
        return self.proj_o(out)


# ===========================================================================
# IFM：集成特征调制（Integrative Feature Modulation）
# ===========================================================================

class SpatialMixing(nn.Module):
    """IFM 的空间混合分支：LayerNorm + BQE + BiWKV 双向注意力。

    Args:
        dim      : 通道数。
        num_heads: 多头数。
    """

    def __init__(self, dim: int, num_heads: int = 6) -> None:
        super().__init__()
        self.ln  = nn.LayerNorm(dim)
        self.bqe = BQE(dim)
        self.wkv = BiWKV(dim, num_heads)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入/输出均为 (B, T, C)，包含残差连接。"""
        return x + self.wkv(self.bqe(self.ln(x)))


class ChannelMixing(nn.Module):
    """IFM 的通道混合分支：LayerNorm + BQE + 门控 FFN（公式 7）。

    OC = (σ(R) ⊙ SquaredReLU(K·W_V^C)) · W_O^C

    Args:
        dim    : 通道数。
        ff_mult: FFN 中间维度倍数（默认 2，减少参数量）。
    """

    def __init__(self, dim: int, ff_mult: int = 2) -> None:
        super().__init__()
        hidden = dim * ff_mult
        self.ln     = nn.LayerNorm(dim)
        self.bqe    = BQE(dim)
        self.proj_r = nn.Linear(dim, dim, bias=False)
        self.proj_k = nn.Linear(dim, hidden, bias=False)
        self.proj_v = nn.Linear(hidden, dim, bias=False)
        self.proj_o = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入/输出均为 (B, T, C)，包含残差连接。"""
        res = x
        x = self.bqe(self.ln(x))
        r = torch.sigmoid(self.proj_r(x))
        sq_relu = F.relu(self.proj_k(x)) ** 2     # SquaredReLU
        out = r * self.proj_v(sq_relu)
        return self.proj_o(out) + res


# ===========================================================================
# LGM：局部图融合（Local Graph-based Merging）+ 图稳定器
# ===========================================================================

class LGM(nn.Module):
    """局部图融合模块，通过 kNN 图 + 图稳定器捕获局部几何特征。

    每次迭代：
      Δx = h(v_i)                          ← 用当前节点特征预测坐标偏移（图稳定器）
      edge_feat = f(x_j - x_i + Δx, v_j)  ← 利用偏移后的相对坐标计算边特征
      v_i = g(aggr(edge_feat), v_i)        ← 聚合边特征更新节点（含残差）

    Args:
        dim      : 节点特征维度。
        k        : 局部邻域近邻数。
        num_iters: 图迭代次数（论文推荐 3）。
    """

    def __init__(self, dim: int, k: int = 16, num_iters: int = 3) -> None:
        super().__init__()
        self.k = k
        self.num_iters = num_iters

        # 图稳定器：预测 3D 坐标偏移 Δx
        self.offset_net = nn.Sequential(
            nn.Linear(dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, 3),
        )

        # 边特征网络：(相对坐标 3 + 邻居特征 dim) → dim
        self.edge_net = nn.Sequential(
            nn.Linear(3 + dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

        # 节点更新网络：聚合特征 dim + 当前节点 dim → dim
        self.update_net = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, xyz: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            xyz: (B, G, 3) 节点坐标。
            x  : (B, G, dim) 节点特征。

        Returns:
            (B, G, dim) 经图迭代后的节点特征。
        """
        B, G, _ = xyz.shape
        k = min(self.k, G - 1)

        # 构建 kNN 图（仅建图一次）
        sq_dist = (
            (xyz ** 2).sum(-1, keepdim=True)
            + (xyz ** 2).sum(-1, keepdim=True).transpose(1, 2)
            - 2 * torch.bmm(xyz, xyz.transpose(1, 2))
        ).clamp(0)
        _, knn_idx = sq_dist.topk(k + 1, dim=-1, largest=False)
        knn_idx = knn_idx[:, :, 1:]          # (B, G, k)，排除自身

        nbr_xyz = index_points(xyz, knn_idx) # (B, G, k, 3)
        nbr_x   = index_points(x, knn_idx)  # (B, G, k, dim)

        for _ in range(self.num_iters):
            # 1. 图稳定器：预测坐标偏移
            delta_x = self.offset_net(x).unsqueeze(2)           # (B, G, 1, 3)

            # 2. 边特征：(偏移后相对坐标, 邻居特征)
            rel_coord  = nbr_xyz - xyz.unsqueeze(2) + delta_x   # (B, G, k, 3)
            edge_input = torch.cat([rel_coord, nbr_x], dim=-1)  # (B, G, k, 3+dim)
            edge_feat  = self.edge_net(
                edge_input.reshape(B * G * k, -1)
            ).reshape(B, G, k, -1)                              # (B, G, k, dim)

            # 3. 聚合 + 残差更新
            agg, _ = edge_feat.max(dim=2)                       # (B, G, dim)
            x = x + self.update_net(
                torch.cat([agg, x], dim=-1).reshape(B * G, -1)
            ).reshape(B, G, -1)

            # 更新邻居特征用于下一轮迭代
            nbr_x = index_points(x, knn_idx)

        return x


# ===========================================================================
# PRWKV Block：IFM + LGM 并行双分支
# ===========================================================================

class PRWKVBlock(nn.Module):
    """PointRWKV 的核心 Block，IFM 和 LGM 两路并行处理后拼接融合。

    Args:
        dim      : token 维度（输入/输出一致）。
        num_heads: BiWKV 注意力头数。
        lgm_k    : LGM 局部图 k 近邻数。
        num_iters: LGM 图迭代次数。
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 6,
        lgm_k: int = 16,
        num_iters: int = 3,
    ) -> None:
        super().__init__()
        self.spatial_mixing = SpatialMixing(dim, num_heads)
        self.channel_mixing = ChannelMixing(dim)
        self.lgm = LGM(dim, k=lgm_k, num_iters=num_iters)
        self.fusion = nn.Linear(dim * 2, dim, bias=False)
        self.ln_out = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, xyz: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x  : (B, G, dim) token 特征。
            xyz: (B, G, 3)   中心点坐标（用于 LGM 图构建）。

        Returns:
            out: (B, G, dim)
        """
        # IFM 分支：先空间混合，再通道混合
        x_ifm = self.channel_mixing(self.spatial_mixing(x))

        # LGM 分支：局部图融合
        x_lgm = self.lgm(xyz, x)

        # 拼接融合，投影回 dim
        return self.ln_out(self.fusion(torch.cat([x_ifm, x_lgm], dim=-1)))


# ===========================================================================
# 多尺度 Patch Embedding
# ===========================================================================

class MultiScalePatchEmbedding(nn.Module):
    """多尺度 FPS + kNN + MiniPointNet，生成层次 token 序列。

    在 M 个尺度上分别做 FPS 采样和 kNN 分组，再通过独立的 MiniPointNet 嵌入，
    将各尺度 token 拼接后加上中心点位置编码返回。

    Args:
        in_ch    : 输入特征通道（3 或 6）。
        embed_dim: 每个 token 的特征维度。
        npoints  : 各尺度的 FPS 采样数列表，如 [128, 64, 32]。
        ks       : 各尺度的 kNN 邻居数列表，如 [32, 16, 8]。
    """

    def __init__(
        self,
        in_ch: int = 3,
        embed_dim: int = 384,
        npoints: list[int] | None = None,
        ks: list[int] | None = None,
    ) -> None:
        super().__init__()
        if npoints is None:
            npoints = [128, 64, 32]
        if ks is None:
            ks = [32, 16, 8]

        assert len(npoints) == len(ks), "npoints 和 ks 长度需一致"
        self.npoints = npoints
        self.ks = ks

        # 各尺度独立的 MiniPointNet
        self.embeds = nn.ModuleList([
            MiniPointNet(in_ch, embed_dim) for _ in npoints
        ])
        # 位置编码：3D 坐标 → embed_dim
        self.pos_enc = nn.Linear(3, embed_dim, bias=False)

    def forward(self, xyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            xyz: (B, N, in_ch)，前 3 列为 xyz 坐标（后续列为可选法向量）。

        Returns:
            tokens : (B, T_total, embed_dim)，T_total = Σ npoints[i]。
            centers: (B, T_total, 3) 各 token 对应的中心点坐标（用于 LGM）。
        """
        pts_xyz = xyz[:, :, :3]   # 仅用 xyz 进行 FPS/kNN 计算

        all_tokens:  list[torch.Tensor] = []
        all_centers: list[torch.Tensor] = []

        for embed, npt, k in zip(self.embeds, self.npoints, self.ks):
            # FPS 采样中心点
            fps_idx    = farthest_point_sample(pts_xyz, npt)       # (B, npt)
            center_xyz = index_points(pts_xyz, fps_idx)             # (B, npt, 3)

            # kNN 分组（相对坐标）
            grouped_xyz, knn_idx = knn_group(pts_xyz, center_xyz, k)  # (B, npt, k, 3)

            if xyz.shape[-1] > 3:
                # 若有法向量，也取对应邻居的法向量
                normals     = index_points(xyz[:, :, 3:], knn_idx)    # (B, npt, k, C-3)
                patch_feats = torch.cat([grouped_xyz, normals], dim=-1)
            else:
                patch_feats = grouped_xyz                             # (B, npt, k, 3)

            # MiniPointNet 嵌入 + 位置编码
            tokens = embed(patch_feats) + self.pos_enc(center_xyz)   # (B, npt, embed_dim)

            all_tokens.append(tokens)
            all_centers.append(center_xyz)

        tokens_cat  = torch.cat(all_tokens,  dim=1)   # (B, T_total, embed_dim)
        centers_cat = torch.cat(all_centers, dim=1)   # (B, T_total, 3)
        return tokens_cat, centers_cat


# ===========================================================================
# PointRWKV 分类模型
# ===========================================================================

class PointRWKV(nn.Module):
    """PointRWKV 点云分类模型（从头训练版本）。

    论文：PointRWKV: Efficient RWKV-Like Model for Hierarchical Point Cloud Learning
    从头训练在 ModelNet40 上预期 OA ≈ 94.7%（论文 Table A1）。

    Args:
        num_classes: 分类类别数（ModelNet40 = 40）。
        embed_dim  : ⚙️ token 特征维度（默认 384，更大=更强但更慢）。
        depth      : ⚙️ PRWKV Block 层数（默认 12，mini 模式建议 4）。
        num_heads  : ⚙️ 注意力头数（embed_dim 需整除 num_heads）。
        in_ch      : 输入通道（3=xyz，6=xyz+法向量）。
        npoints    : ⚙️ 各尺度 FPS 采样数，如 [128, 64, 32]。
        ks         : ⚙️ 各尺度 kNN 邻居数，如 [32, 16, 8]。
        lgm_k      : ⚙️ LGM 局部图 k 近邻数（默认 16）。
        lgm_iters  : ⚙️ LGM 图迭代次数（默认 3）。
        drop_rate  : ⚙️ 分类头 Dropout 比率（默认 0.5）。
    """

    def __init__(
        self,
        num_classes: int = 40,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        in_ch: int = 3,
        npoints: list[int] | None = None,
        ks: list[int] | None = None,
        lgm_k: int = 16,
        lgm_iters: int = 3,
        drop_rate: float = 0.5,
    ) -> None:
        super().__init__()

        if npoints is None:
            npoints = [128, 64, 32]
        if ks is None:
            ks = [32, 16, 8]

        self.embed_dim = embed_dim

        # 多尺度 Patch Embedding
        self.patch_embed = MultiScalePatchEmbedding(
            in_ch=in_ch, embed_dim=embed_dim,
            npoints=npoints, ks=ks,
        )

        # 堆叠 PRWKV Blocks
        self.blocks = nn.ModuleList([
            PRWKVBlock(
                dim=embed_dim,
                num_heads=num_heads,
                lgm_k=lgm_k,
                num_iters=lgm_iters,
            )
            for _ in range(depth)
        ])

        self.ln_final = nn.LayerNorm(embed_dim)

        # 分类头：全局 max+avg 池化 → MLP
        self.cls_head = nn.Sequential(
            nn.Linear(embed_dim * 2, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(drop_rate / 2),
            nn.Linear(256, num_classes),
        )

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        """
        Args:
            xyz: (B, N, in_ch)

        Returns:
            logits: (B, num_classes)
        """
        # 1. 多尺度 Patch Embedding
        tokens, centers = self.patch_embed(xyz)   # (B, T, C), (B, T, 3)

        # 2. 逐 Block 编码
        for block in self.blocks:
            tokens = block(tokens, centers)

        tokens = self.ln_final(tokens)

        # 3. 全局池化：max + avg 拼接
        feat = torch.cat([tokens.max(1).values, tokens.mean(1)], dim=-1)  # (B, 2C)

        # 4. 分类头
        return self.cls_head(feat)


# ===========================================================================
# 快速自检
# ===========================================================================

if __name__ == "__main__":
    print("=== PointRWKV 模型快速自检 ===")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    # mini 模式：depth=4，小 embed_dim，少 token
    model_mini = PointRWKV(
        num_classes=5,
        embed_dim=128,
        depth=4,
        num_heads=4,
        in_ch=3,
        npoints=[64, 32, 16],
        ks=[16, 8, 4],
        lgm_k=8,
        lgm_iters=2,
    ).to(device)
    mini_params = sum(p.numel() for p in model_mini.parameters())
    print(f"Mini 模型参数量: {mini_params / 1e6:.2f} M")

    dummy = torch.randn(2, 1024, 3, device=device)
    with torch.no_grad():
        out = model_mini(dummy)
    print(f"输入形状: {dummy.shape} → 输出形状: {out.shape}  (期望 [2, 5])")
    assert out.shape == (2, 5), f"输出形状错误: {out.shape}"

    # 全量模型参数估计
    model_full = PointRWKV(num_classes=40, embed_dim=384, depth=12, num_heads=6)
    full_params = sum(p.numel() for p in model_full.parameters())
    print(f"全量模型参数量: {full_params / 1e6:.2f} M")
    print("=== 自检通过 ===")
