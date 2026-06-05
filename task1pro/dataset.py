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


def random_jitter(points: np.ndarray, sigma: float = 0.01, clip: float = 0.05) -> np.ndarray:
    """对每个点的坐标添加高斯抖动，增强模型对噪声的鲁棒性。

    Args:
        points: 形状 (N, C)，前 3 列为坐标。
        sigma: 高斯噪声标准差（论文推荐 0.01）。
        clip:  噪声截断幅值（论文推荐 0.05）。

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
    """ModelNet40 三维点云分类数据集。

    将 modelnet40_train.txt 中的全部 9843 个样本，
    按类别分层随机划分为训练集（80%）和测试集（20%），两者无任何交集。

    Args:
        root        : modelnet40_normal_resampled 文件夹的路径。
        split       : "train"（约 7874 个）或 "test"（约 1969 个）。
        npoint      : 每个样本随机采样的点数（论文默认 1024）。
        use_normals : 若为 True，将法向量（nx,ny,nz）拼接到坐标后面，输入维度 6。
        augment     : 是否开启数据增强（split="train" 时默认开启，否则关闭）。
        cache       : 是否将所有文件预加载到内存（首轮慢，后续轮次极快）。
        split_ratio : 训练集比例，默认 0.8（即 80% 训练、20% 测试）。
        split_seed  : 分层划分的随机种子，固定后每次划分结果相同，保证可复现。
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        npoint: int = 1024,
        use_normals: bool = False,
        augment: bool | None = None,
        cache: bool = True,
        split_ratio: float = 0.8,
        split_seed: int = 42,
        mini_classes: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.root        = root
        self.split       = split
        self.npoint      = npoint
        self.use_normals = use_normals
        self.cache       = cache
        # 训练集默认开启增强，测试集默认关闭
        self.augment     = (split == "train") if augment is None else augment
        self._cache: dict[int, np.ndarray] = {}

        # ---------- 加载类别名称 ----------
        shape_names_file = os.path.join(root, "modelnet40_shape_names.txt")
        with open(shape_names_file) as f:
            all_classes = [line.strip() for line in f if line.strip()]

        # mini_classes：仅保留指定子集（用于本地快速调试，Kaggle 训练时不传此参数）
        if mini_classes is not None:
            self.class_names = [c for c in all_classes if c in set(mini_classes)]
        else:
            self.class_names = all_classes                              # 40 个类别，字母序
        self.class2idx = {name: i for i, name in enumerate(self.class_names)}

        # ---------- 从 modelnet40_train.txt 加载全部样本 ----------
        train_txt = os.path.join(root, "modelnet40_train.txt")
        with open(train_txt) as f:
            sample_ids = [line.strip() for line in f if line.strip()]
        # sample_ids 形如 ["airplane_0001", "airplane_0002", ..., "xbox_0071"]

        # 根据已知类别名匹配每个 sample_id 所属类别
        # 先按名称长度倒序排列，防止短类名误匹配（如 "lamp" 匹配到 "lamp_shade"）
        sorted_classes = sorted(all_classes, key=len, reverse=True)
        mini_set       = set(mini_classes) if mini_classes is not None else None

        all_samples: list[tuple[str, int]] = []
        for sid in sample_ids:
            class_name = None
            for cn in sorted_classes:
                if sid.startswith(cn + "_"):
                    class_name = cn
                    break
            if class_name is None:
                continue

            # mini_classes 过滤：跳过不在子集中的类别
            if mini_set is not None and class_name not in mini_set:
                continue

            rel_path = f"{class_name}/{sid}.txt"
            abs_path = os.path.join(root, rel_path).replace("/", os.sep)
            if not os.path.isfile(abs_path):
                continue

            all_samples.append((rel_path, self.class2idx[class_name]))

        # ---------- 分层随机划分 ----------
        # train 和 test 共用相同的 split_seed，保证：
        #   1. 两次调用结果互补（合并后 = 全部样本）
        #   2. 无任何交集
        self.samples = self._stratified_split(
            all_samples,
            ratio      = split_ratio,
            seed       = split_seed,
            take_train = (split == "train"),
        )

        print(
            f"[ModelNet40Dataset] split={split}, "
            f"classes={len(self.class_names)}, "
            f"samples={len(self.samples)}, "
            f"npoint={npoint}, use_normals={use_normals}, augment={self.augment}"
        )

        # ---------- 内存预加载（大幅加速第 2 轮以后的训练） ----------
        if self.cache and len(self.samples) > 0:
            print(f"[ModelNet40Dataset] 预加载 {len(self.samples)} 个点云文件到内存...", flush=True)
            for i, (rel_path, _) in enumerate(self.samples):
                abs_path = os.path.join(self.root, rel_path).replace("/", os.sep)
                self._cache[i] = np.loadtxt(abs_path, delimiter=",", dtype=np.float32)
                if (i + 1) % 200 == 0 or (i + 1) == len(self.samples):
                    print(f"  已加载 {i+1}/{len(self.samples)}", flush=True)
            print("[ModelNet40Dataset] 预加载完成。", flush=True)

    # ------------------------------------------------------------------
    @staticmethod
    def _stratified_split(
        samples: list[tuple[str, int]],
        ratio: float,
        seed: int,
        take_train: bool,
    ) -> list[tuple[str, int]]:
        """分层随机划分：对每类独立打乱后按比例切分，保证各类均有代表。

        使用固定的 seed 保证可复现：同一 seed 下 take_train=True 和 take_train=False
        的结果互补，合并后恰好覆盖全部样本且无任何交集。

        Args:
            samples   : 全部样本列表 [(rel_path, label), ...]。
            ratio     : 训练集比例（如 0.8 = 80%）。
            seed      : 随机种子。
            take_train: True = 返回训练部分，False = 返回测试部分。

        Returns:
            划分后的样本子集。
        """
        by_class: dict[int, list[tuple[str, int]]] = {}
        for item in samples:
            by_class.setdefault(item[1], []).append(item)

        rng    = np.random.RandomState(seed)
        result = []
        for label in sorted(by_class):           # 类别顺序固定，确保可复现
            items = sorted(by_class[label], key=lambda x: x[0])  # 先排序消除输入差异
            items = list(items)
            rng.shuffle(items)                    # 用固定 seed 打乱
            n_train = max(1, int(len(items) * ratio))

            if take_train:
                result.extend(items[:n_train])
            else:
                result.extend(items[n_train:])

        return result

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        """读取一个点云样本，返回 (points_tensor, label)。

        数据流程：
          1. 从内存缓存或磁盘读取原始点云（约 10000 行）
          2. 随机采样 npoint 个点
          3. 归一化（零均值 + 单位球）
          4. 训练时数据增强（旋转 + 抖动 + 缩放）
          5. 选择 xyz 或 xyz+法向量，转为 float32 Tensor
        """
        rel_path, label = self.samples[idx]

        # 1. 读取点云（优先从内存缓存获取）
        if idx in self._cache:
            data = self._cache[idx].copy()  # 用副本防止增强操作污染缓存
        else:
            file_path = os.path.join(self.root, rel_path).replace("/", os.sep)
            data = np.loadtxt(file_path, delimiter=",", dtype=np.float32)

        # 2. 随机采样 npoint 个点
        total_pts = data.shape[0]
        choice    = np.random.choice(total_pts, self.npoint, replace=(total_pts < self.npoint))
        points    = data[choice]  # (npoint, 6)

        # 3. 归一化
        points = normalize_point_cloud(points)

        # 4. 数据增强（仅训练时）
        if self.augment:
            points = random_rotate_y(points)
            points = random_jitter(points)
            points = random_scale(points)

        # 5. 选择输入特征并转为 Tensor
        feat = points[:, :6] if self.use_normals else points[:, :3]
        return torch.from_numpy(feat.copy()), label
