"""
predict_tta.py — PointMLP ModelNet40 测试集预测脚本（TTA 软投票版）

运行流程：
  1. 从 modelnet40_test.txt 读取所有测试样本文件名
  2. 根据文件名前缀解析类别目录，加载原始点云（每个文件约 10000 点）
  3. 加载 checkpoint_best.pth 中保存的模型权重
  4. TTA 推理：重复进行 N_VOTES 次随机采样（每次随机采 1024 个点，无任何数据增强），
     累加每次的 softmax 概率，最终对平均概率取 argmax 作为预测类别（软投票）
  5. 将预测结果写入 CSV 文件，格式：文件名,预测类别

用法：
  python predict_tta.py

依赖：torch, numpy, tqdm（可选）
"""

from __future__ import annotations

import os
import sys
import csv
import collections

import numpy as np
import torch
import torch.nn.functional as F

# ============================================================
# 参数配置（按需修改）
# ============================================================
DATA_ROOT       = "./modelnet40_normal_resampled"   # 数据集根目录
CHECKPOINT_PATH = "./checkpoint_best.pth"           # 模型权重文件路径
OUTPUT_CSV      = "./predictions.csv"               # 输出 CSV 路径

NPOINT    = 1024   # 每次采样点数（须与训练时保持一致）
N_VOTES   = 10     # TTA 投票轮数（越多越稳定，推荐 10~20）
BATCH_SIZE = 32    # 每次前向传播的样本数
NUM_WORKERS = 0    # DataLoader 工作进程数（Windows 下建议 0）

# ============================================================
# 尝试导入 tqdm 进度条（不影响功能）
# ============================================================
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    # 若未安装 tqdm，使用简单的替代迭代器
    def tqdm(iterable, desc="", **kwargs):
        return iterable


# ============================================================
# 1. 加载模型架构
# ============================================================
from pointmlp import Model  # 与训练时完全一致的模型定义


def build_model() -> Model:
    """按照训练时完全相同的超参数构建 PointMLP 模型。

    超参数来源：pointmlp_train.ipynb Cell 3，保持严格一致以确保权重能正确加载。
    """
    net = Model(
        points=1024,
        class_num=40,
        embed_dim=64,
        in_channels=3,       # use_normals=False → 仅 xyz 3 通道
        groups=1,
        res_expansion=1.0,
        activation="relu",
        bias=False,
        use_xyz=False,
        normalize="anchor",
        dim_expansion=[2, 2, 2, 2],
        pre_blocks=[2, 2, 2, 2],
        pos_blocks=[2, 2, 2, 2],
        k_neighbors=[24, 24, 24, 24],
        reducers=[2, 2, 2, 2],
    )
    return net


# ============================================================
# 2. 加载 Checkpoint 权重
# ============================================================
def load_checkpoint(net: Model, path: str, device: torch.device) -> None:
    """从训练保存的 checkpoint 字典中提取并加载模型权重。

    兼容以下两种保存格式：
      - 训练字典：包含 'model_state_dict'、'epoch'、'best_acc' 等键
      - 纯 state_dict：直接保存的 OrderedDict

    同时自动处理 DataParallel 保存时产生的 'module.' 前缀。
    """
    assert os.path.isfile(path), f"[错误] Checkpoint 文件不存在: {path}"
    print(f"[加载权重] 正在读取: {path}")

    ckpt = torch.load(path, map_location="cpu", weights_only=False)

    # 判断 checkpoint 格式并提取 state_dict
    if isinstance(ckpt, (dict, collections.OrderedDict)) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
        epoch    = ckpt.get("epoch", "未知")
        best_acc = ckpt.get("best_acc", None)
        print(f"  格式       : 训练字典")
        print(f"  训练轮次   : epoch {epoch}")
        if best_acc is not None:
            print(f"  最佳验证精度: {best_acc:.3f}%")
    elif isinstance(ckpt, (dict, collections.OrderedDict)):
        # 纯 state_dict（每个 value 都是 Tensor）
        first_val = next(iter(ckpt.values()))
        if isinstance(first_val, torch.Tensor):
            state_dict = ckpt
            print("  格式: 纯 state_dict")
        else:
            raise ValueError(
                f"[错误] 无法识别 checkpoint 格式，顶层键: {list(ckpt.keys())}"
            )
    else:
        raise TypeError(f"[错误] 未知 checkpoint 类型: {type(ckpt)}")

    # 去除 DataParallel 保存时自动添加的 'module.' 前缀
    if any(k.startswith("module.") for k in state_dict.keys()):
        print("  检测到 DataParallel 前缀 'module.'，自动去除")
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}

    net.load_state_dict(state_dict)
    net.to(device)
    net.eval()
    print("[加载权重] 完成 ✓\n")


# ============================================================
# 3. 原始点云数据集（只加载，不采样不增强）
# ============================================================
class RawTestDataset(torch.utils.data.Dataset):
    """加载 ModelNet40 测试集原始点云，不做任何采样和数据增强。

    每个样本返回全量点云（约 10000 点），TTA 推理时再随机采样 NPOINT 点。
    同时记录每个样本的文件名（去掉 .txt 后缀的 ID），用于输出 CSV。

    Args:
        root  : modelnet40_normal_resampled 目录路径
        cache : 是否将所有点云预加载到内存（加速推理，内存约 2~3 GB）
    """

    def __init__(self, root: str, cache: bool = True):
        # 加载 40 个类别名称
        shape_names_path = os.path.join(root, "modelnet40_shape_names.txt")
        with open(shape_names_path, "r") as f:
            class_names = [line.strip() for line in f if line.strip()]
        self.class_names = class_names
        self.class2idx   = {name: i for i, name in enumerate(class_names)}

        # 按名称长度降序排列，防止短名称误匹配（例如 "desk" 误匹配 "night_stand"）
        sorted_classes = sorted(class_names, key=len, reverse=True)

        # 读取测试集文件名列表
        test_txt_path = os.path.join(root, "modelnet40_test.txt")
        with open(test_txt_path, "r") as f:
            sample_ids = [line.strip() for line in f if line.strip()]

        # 解析每个样本的类别名称和文件路径
        self.samples: list[tuple[str, str, int]] = []  # (file_id, abs_path, label_idx)
        skipped = 0
        for sid in sample_ids:
            class_name = None
            for cn in sorted_classes:
                if sid.startswith(cn + "_"):
                    class_name = cn
                    break
            if class_name is None:
                print(f"  [警告] 无法解析类别: {sid}，跳过")
                skipped += 1
                continue

            abs_path = os.path.join(root, class_name, sid + ".txt")
            abs_path = abs_path.replace("/", os.sep)
            if not os.path.isfile(abs_path):
                print(f"  [警告] 文件不存在: {abs_path}，跳过")
                skipped += 1
                continue

            self.samples.append((sid, abs_path, self.class2idx[class_name]))

        print(
            f"[数据集] 测试样本总数: {len(self.samples)}"
            + (f"（跳过 {skipped} 个）" if skipped > 0 else "")
        )

        # 预加载所有点云到内存（首次耗时约 1~2 分钟，后续推理极快）
        self._cache: dict[int, np.ndarray] = {}
        if cache:
            print(f"[预加载] 正在将 {len(self.samples)} 个点云加载到内存，请稍候...")
            for i, (sid, path, _) in enumerate(self.samples):
                self._cache[i] = np.loadtxt(path, delimiter=",", dtype=np.float32)
                if (i + 1) % 500 == 0 or (i + 1) == len(self.samples):
                    print(f"  进度: {i + 1}/{len(self.samples)}", flush=True)
            print("[预加载] 完成 ✓\n")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        """返回 (file_id, raw_points, label_idx)，其中 raw_points 形状 (N, 6)。"""
        sid, path, label = self.samples[idx]
        if idx in self._cache:
            # 从缓存取只读引用，采样时再 copy，避免污染缓存
            data = self._cache[idx]
        else:
            data = np.loadtxt(path, delimiter=",", dtype=np.float32)
        return sid, data, label


# ============================================================
# 4. TTA 推理（多次随机采样 + 软投票）
# ============================================================
def _tta_collate(batch):
    """自定义 collate，将 (sid, raw_points, label) 元组列表合并为批次。

    由于各点云点数可能略有差异，raw_points 以 list 形式返回而非 stack。
    """
    sids   = [item[0] for item in batch]
    points = [item[1] for item in batch]   # list of (N_i, 6) ndarray
    labels = torch.tensor([item[2] for item in batch], dtype=torch.long)
    return sids, points, labels


def _random_sample(points_list: list[np.ndarray], npoint: int) -> torch.Tensor:
    """从每个点云中随机采样 npoint 个点（无放回或有放回均支持）。

    Args:
        points_list : list of (N_i, 6) ndarray
        npoint      : 每次采样的点数

    Returns:
        Tensor of shape (B, 3, npoint)，仅取 xyz 3 通道（use_normals=False）
    """
    sampled = []
    for pts in points_list:
        N = pts.shape[0]
        # 当点数不足时允许重复采样（replace=True）
        replace = N < npoint
        idx = np.random.choice(N, npoint, replace=replace)
        # 只取前 3 列（xyz），与训练时 use_normals=False 保持一致
        sampled.append(pts[idx, :3])                  # (npoint, 3)

    # 堆叠为 (B, npoint, 3)，再转为 (B, 3, npoint)
    batch_pts = np.stack(sampled, axis=0).astype(np.float32)  # (B, npoint, 3)
    batch_pts = batch_pts.transpose(0, 2, 1)                   # (B, 3, npoint)
    return torch.from_numpy(np.ascontiguousarray(batch_pts))


def predict_tta(
    net: Model,
    dataset: RawTestDataset,
    device: torch.device,
    npoint: int = 1024,
    n_votes: int = 10,
    batch_size: int = 32,
    num_workers: int = 0,
) -> tuple[list[str], list[str]]:
    """TTA 推理：对测试集执行 n_votes 轮随机采样并进行软投票预测。

    策略说明：
      - 每轮随机从原始点云中采样 npoint 个点（不做任何增强）
      - 对采样结果执行前向传播，得到 40 类 logit
      - 对 logit 取 softmax 后累加（软投票）
      - n_votes 轮结束后，对平均概率取 argmax 作为最终预测类别

    Args:
        net        : 已加载权重的 PointMLP 模型（eval 模式）
        dataset    : RawTestDataset 实例
        device     : 推理设备（cuda / cpu）
        npoint     : 每次采样点数
        n_votes    : TTA 投票轮数
        batch_size : 每次前向传播的样本数
        num_workers: DataLoader 工作进程数

    Returns:
        file_ids   : 文件名列表（与测试 txt 顺序对应）
        pred_names : 预测类别名称列表
    """
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,              # 保持原始顺序，与文件名对应
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=_tta_collate,
    )

    n_samples = len(dataset)
    n_classes = 40

    # 累加各样本的 softmax 概率，形状 (n_samples, 40)
    prob_sum  = torch.zeros(n_samples, n_classes, dtype=torch.float32)
    # 记录文件名，按 DataLoader 顺序填入
    all_sids: list[str] = [""] * n_samples

    print(f"[TTA 推理] 设备: {device}  投票轮数: {n_votes}  每批: {batch_size}")
    print(f"[TTA 推理] 开始推理，共 {n_votes} 轮 × {len(loader)} 个 batch...\n")

    net.eval()
    with torch.inference_mode():
        for vote_idx in range(n_votes):
            offset = 0
            vote_desc = f"Vote {vote_idx + 1:>2}/{n_votes}"

            # 选择最后一轮才显示完整进度条（避免刷屏）
            show_bar = (vote_idx == n_votes - 1) and HAS_TQDM

            batch_iter = tqdm(loader, desc=vote_desc) if show_bar else loader

            for batch_sids, points_list, labels in batch_iter:
                b = len(batch_sids)

                # 随机采样 npoint 个点，得到 (B, 3, npoint)
                x = _random_sample(points_list, npoint).to(device, non_blocking=True)

                # 前向传播（支持混合精度推理）
                if device.type == "cuda":
                    with torch.amp.autocast(device_type="cuda"):
                        logits = net(x)      # (B, 40)
                else:
                    logits = net(x)          # (B, 40)

                # softmax → 累加到 prob_sum
                prob_sum[offset:offset + b] += F.softmax(logits, dim=1).cpu()

                # 仅在第一轮记录文件名（所有轮顺序相同）
                if vote_idx == 0:
                    for j, sid in enumerate(batch_sids):
                        all_sids[offset + j] = sid

                offset += b

            # 每轮结束后打印简要进度（未使用 tqdm 时）
            if not show_bar:
                print(f"  {vote_desc} 完成", flush=True)

    print(f"\n[TTA 推理] {n_votes} 轮推理完成，开始统计投票结果...")

    # 软投票：取平均概率的 argmax
    avg_prob   = prob_sum / n_votes          # (n_samples, 40)
    pred_idxs  = avg_prob.argmax(dim=1).numpy()  # (n_samples,)

    # 将数字标签转换为类别名称
    pred_names = [dataset.class_names[idx] for idx in pred_idxs]

    return all_sids, pred_names


# ============================================================
# 5. 保存预测结果到 CSV
# ============================================================
def save_predictions_csv(
    file_ids: list[str],
    pred_names: list[str],
    output_path: str,
) -> None:
    """将预测结果写入 CSV 文件。

    CSV 格式：
      第一列：测试数据文件名（与 modelnet40_test.txt 中的条目一致）
      第二列：预测类别名称
      分隔符：英文逗号，无表头

    Args:
        file_ids    : 文件名列表
        pred_names  : 对应的预测类别名称列表
        output_path : 输出文件路径
    """
    assert len(file_ids) == len(pred_names), "文件名与预测结果数量不匹配"

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for fid, cls in zip(file_ids, pred_names):
            writer.writerow([fid, cls])

    print(f"[输出] 预测结果已保存到: {output_path}（共 {len(file_ids)} 条记录）")


# ============================================================
# 主流程
# ============================================================
def main():
    print("=" * 60)
    print(" PointMLP ModelNet40 预测脚本（TTA 软投票）")
    print("=" * 60)
    print(f"  数据集路径   : {DATA_ROOT}")
    print(f"  权重文件     : {CHECKPOINT_PATH}")
    print(f"  输出 CSV     : {OUTPUT_CSV}")
    print(f"  采样点数     : {NPOINT}")
    print(f"  TTA 投票轮数 : {N_VOTES}")
    print(f"  批大小       : {BATCH_SIZE}")
    print("=" * 60 + "\n")

    # —— 1. 检测推理设备 ——
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[设备] 使用: {device}")
    if device.type == "cuda":
        print(f"  GPU 型号: {torch.cuda.get_device_name(0)}")
        # 开启 cuDNN benchmark，加速固定输入形状的卷积
        torch.backends.cudnn.benchmark = True
    print()

    # —— 2. 构建模型并加载权重 ——
    print("[模型] 正在构建 PointMLP...")
    net = build_model()
    load_checkpoint(net, CHECKPOINT_PATH, device)

    # —— 3. 加载测试集 ——
    print("[数据集] 正在加载测试集...")
    test_dataset = RawTestDataset(root=DATA_ROOT, cache=True)

    # —— 4. TTA 推理 ——
    file_ids, pred_names = predict_tta(
        net=net,
        dataset=test_dataset,
        device=device,
        npoint=NPOINT,
        n_votes=N_VOTES,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
    )

    # —— 5. 统计并打印预测类别分布 ——
    print("\n[统计] 各类别预测数量：")
    counter = collections.Counter(pred_names)
    for cls_name in test_dataset.class_names:
        count = counter.get(cls_name, 0)
        print(f"  {cls_name:<20s}: {count:>4d}")
    print(f"  {'合计':<20s}: {sum(counter.values()):>4d}\n")

    # —— 6. 保存 CSV ——
    save_predictions_csv(file_ids, pred_names, OUTPUT_CSV)

    print("\n[完成] 预测流程全部结束 ✓")


if __name__ == "__main__":
    main()
