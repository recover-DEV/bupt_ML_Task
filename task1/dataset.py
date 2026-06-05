"""
dataset.py — ModelNet40 点云数据集加载器

ModelNet40 数据集包含 40 类三维物体，每个样本以点云形式存储（.txt 文件）。
每行格式：x,y,z,nx,ny,nz（三维坐标 + 法向量）。

数据集划分：
  将 modelnet40_train.txt 中的全部 9843 个训练样本，
  按类别分层随机拆分为：
    - train：约 7874 个（80%）
    - test ：约 1969 个（20%）
  train 和 test 之间无任何交集。

用法示例：
    from dataset import ModelNet40Dataset
    train_ds = ModelNet40Dataset(root="modelnet40_normal_resampled", split="train")
    test_ds  = ModelNet40Dataset(root="modelnet40_normal_resampled", split="test")
"""

from __future__ import annotations


import os
import numpy as np
import torch
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# 数据增强辅助函数
# ---------------------------------------------------------------------------

def random_rotate_y(points: np.ndarray) -> np.ndarray:
    """沿 Y 轴随机旋转点云（论文 B.3 中的 ModelNet40 数据增强策略）。

    旋转角度从 [0, 2π) 均匀采样，仅影响 XZ 平面坐标。
    如果点特征包含法向量，法向量也同样旋转。

    Args:
        points: 形状 (N, C)，前 3 列为 xyz，第 4-6 列（若有）为法向量 nxnynz。

    Returns:
        旋转后的点云，形状不变。
    """
    angle = np.random.uniform(0, 2 * np.pi)
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    # 绕 Y 轴旋转矩阵：X→X*cos+Z*sin, Y 不变, Z→-X*sin+Z*cos
    R = np.array([
        [ cos_a, 0, sin_a],
        [     0, 1,     0],
        [-sin_a, 0, cos_a],
    ], dtype=np.float32)

    points[:, :3] = points[:, :3] @ R.T
    if points.shape[1] >= 6:
        points[:, 3:6] = points[:, 3:6] @ R.T
    return points


def random_jitter(points: np.ndarray, sigma: float = 0.005, clip: float = 0.02) -> np.ndarray:
    """对每个点的坐标添加高斯抖动，增强模型对噪声的鲁棒性。

    Args:
        points: 形状 (N, C)，前 3 列为坐标。
        sigma: 高斯噪声标准差（论文推荐 0.01）。
        clip:  噪声截断幅值（论文推荐 0.02）。

    Returns:
        加噪后的点云，形状不变。
    """
    noise = np.clip(
        sigma * np.random.randn(points.shape[0], 3).astype(np.float32),
        -clip, clip
    )
    points[:, :3] += noise
    return points


def random_scale(points: np.ndarray, lo: float = 0.8, hi: float = 1.25) -> np.ndarray:
    """对点云整体进行均匀随机缩放，模拟不同尺度的物体。

    Args:
        points: 形状 (N, C)，前 3 列为坐标。
        lo, hi: 缩放比例的下限和上限。

    Returns:
        缩放后的点云，形状不变。
    """
    scale = np.random.uniform(lo, hi)
    points[:, :3] *= scale
    return points

def translate_pointcloud(pointcloud: np.ndarray) -> np.ndarray:
    points = pointcloud.copy()
    # 生成随机缩放系和平移量
    xyz1 = np.random.uniform(low=2./3., high=3./2., size=[3])
    xyz2 = np.random.uniform(low=-0.2, high=0.2, size=[3])
    
    # 1. 仅对前三列（XYZ坐标）进行拉伸和平移
    points[:, :3] = np.add(np.multiply(points[:, :3], xyz1), xyz2)
    
    # 2. 如果包含法向量（第 4-6 列），需要根据缩放重新计算它的方向
    if points.shape[1] >= 6:
        # 非等比例缩放时，法向量需乘以缩放矩阵的逆转置（即除以 xyz1）
        points[:, 3:6] = points[:, 3:6] / xyz1
        
        # 将变化后的法向量重新归一化为单位长度
        norms = np.linalg.norm(points[:, 3:6], axis=1, keepdims=True)
        # 加上微小值防止除以 0
        points[:, 3:6] = points[:, 3:6] / np.clip(norms, a_min=1e-8, a_max=None)
        
    return points.astype('float32')


def normalize_point_cloud(points: np.ndarray) -> np.ndarray:
    """将点云归一化到零均值、单位球内（论文要求：zero mean + unit ball）。

    Args:
        points: 形状 (N, C)，前 3 列为 xyz 坐标。

    Returns:
        归一化后的点云，形状不变。
    """
    centroid = points[:, :3].mean(axis=0)
    points[:, :3] -= centroid
    max_dist = np.sqrt((points[:, :3] ** 2).sum(axis=1)).max()
    if max_dist > 1e-6:
        points[:, :3] /= max_dist
    return points


# ---------------------------------------------------------------------------
# 数据集类
# ---------------------------------------------------------------------------
class ModelNet40Dataset(Dataset):
    """
    ModelNet40 三维点云分类数据集。

    Args:
        root        : modelnet40_normal_resampled 目录路径
        split       : "train" 或 "test"，分别对应官方 train/test txt 文件
        npoint      : 随机采样点数（论文默认 1024）
        use_normals : True → 输入 6 维（xyz+法向量），False → 3 维（仅 xyz）
        augment     : 是否开启数据增强（split="train" 时默认开启）
        cache       : 是否预加载所有文件到内存（首轮慢，后续极快）
    """

    def __init__(self, root, split="train", npoint=1024, use_normals=True,
                 augment=None, cache=True):
        super().__init__()
        self.root        = root
        self.split       = split
        self.npoint      = npoint
        self.use_normals = use_normals
        self.cache       = cache
        self.augment     = (split == "train") if augment is None else augment
        self._cache      = {}

        # 加载类别名称
        with open(os.path.join(root, "modelnet40_shape_names.txt")) as f:
            all_classes = [l.strip() for l in f if l.strip()]
        self.class_names = all_classes
        self.class2idx   = {name: i for i, name in enumerate(all_classes)}

        # 根据 split 选择对应的官方 txt 文件
        txt_file = "modelnet40_train.txt" if split == "train" else "modelnet40_test.txt"
        with open(os.path.join(root, txt_file)) as f:
            sample_ids = [l.strip() for l in f if l.strip()]

        # 按类别名长度倒序排列，防止短类名误匹配（如 "desk" 匹配到 "night_stand"）
        sorted_classes = sorted(all_classes, key=len, reverse=True)

        self.samples = []
        for sid in sample_ids:
            class_name = None
            for cn in sorted_classes:
                if sid.startswith(cn + "_"):
                    class_name = cn
                    break
            if class_name is None:
                continue
            rel_path = f"{class_name}/{sid}.txt"
            abs_path = os.path.join(root, rel_path).replace("/", os.sep)
            if not os.path.isfile(abs_path):
                continue
            self.samples.append((rel_path, self.class2idx[class_name]))

        print(
            f"[Dataset] split={split} ({txt_file}), samples={len(self.samples)}, "
            f"npoint={npoint}, use_normals={use_normals}, augment={self.augment}"
        )

        # 内存预加载（显著加速第 2 轮以后的训练）
        if self.cache and len(self.samples) > 0:
            print(f"预加载 {len(self.samples)} 个点云到内存...", flush=True)
            for i, (rel_path, _) in enumerate(self.samples):
                fpath = os.path.join(self.root, rel_path).replace("/", os.sep)
                self._cache[i] = np.loadtxt(fpath, delimiter=",", dtype=np.float32)
                if (i + 1) % 500 == 0 or (i + 1) == len(self.samples):
                    print(f"  {i+1}/{len(self.samples)}", flush=True)
            print("预加载完成。", flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        返回 (points_tensor, label)。
        处理流程：读取 → 随机采样 → 归一化 → 增强（训练时）→ 转 Tensor
        """
        rel_path, label = self.samples[idx]
        if idx in self._cache:
            data = self._cache[idx].copy()
        else:
            fpath = os.path.join(self.root, rel_path).replace("/", os.sep)
            data = np.loadtxt(fpath, delimiter=",", dtype=np.float32)
        N = data.shape[0]
        choice = np.random.choice(N, self.npoint, replace=(N < self.npoint))
        points = data[choice].copy()
        if self.augment:
            # points = random_rotate_y(points)
            points = translate_pointcloud(points)
            # points = random_jitter(points)
        # points = normalize_point_cloud(points)
        feat = points[:, :6] if self.use_normals else points[:, :3]
        return torch.from_numpy(feat), label
