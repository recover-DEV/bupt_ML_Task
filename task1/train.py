"""
train.py — PointNet++ ModelNet40 分类训练脚本

======================================================================
快速使用（本地小批量验证，仅 5 类，验证代码是否正确）：
  python -u train.py --mini

使用法向量的小批量验证：
  python -u train.py --mini --use_normals
======================================================================

======================================================================
完整训练命令（推荐在远程 GPU 服务器上运行）：

  [方案 A] SSG + 法向量（论文结果 91.9%，推荐基础方案）：
    python -u train.py \\
      --model ssg \\
      --use_normals \\
      --epoch 200 \\
      --batch_size 24 \\
      --lr 0.001 \\
      --num_workers 4

  [方案 B] MSG + 法向量（精度更高，约 +1%，更慢）：
    python -u train.py \\
      --model msg \\
      --use_normals \\
      --epoch 200 \\
      --batch_size 16 \\
      --lr 0.001 \\
      --num_workers 4
======================================================================

======================================================================
训练完成后，生成预测 CSV：
  python test.py \\
    --checkpoint checkpoints/best_model_ssg_normals.pth \\
    --split test \\
    --tta 5 \\
    --output predictions.csv
======================================================================

训练结果输出：
  - 最佳模型：checkpoints/best_model_{suffix}.pth
  - 训练日志：checkpoints/train_log_{suffix}.csv（可用 Excel/pandas 查看）

目标精度（远程完整训练）：
  - Instance Accuracy ≥ 90%（基础分）
  - Instance Accuracy ≥ 92%（加分，使用法向量+MSG或多轮训练可达到）
  - Class Accuracy ≥ 85%（基础分）/ ≥ 90%（加分）
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import ModelNet40Dataset
from model import LabelSmoothingCrossEntropy, PointNet2ClsMSG, PointNet2ClsSSG


# ===========================================================================
# 命令行参数
# ===========================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PointNet++ ModelNet40 分类训练",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # 数据相关
    parser.add_argument(
        "--data_root", type=str,
        default=os.path.join(os.path.dirname(__file__), "modelnet40_normal_resampled"),
        help="modelnet40_normal_resampled 文件夹路径",
    )
    parser.add_argument(
        "--npoint", type=int, default=1024,
        help="每个点云随机采样的点数（论文默认 1024）",
    )
    parser.add_argument(
        "--use_normals", action="store_true",
        help="是否使用法向量作为额外输入特征（可将 acc 提升约 1%%）",
    )

    # 模型相关
    parser.add_argument(
        "--model", type=str, default="ssg", choices=["ssg", "msg"],
        help="PointNet++ 变体：ssg=单尺度分组，msg=多尺度分组（精度更高但更慢）",
    )
    parser.add_argument(
        "--num_classes", type=int, default=40,
        help="分类类别数（ModelNet40 为 40，mini 模式自动调整）",
    )

    # 训练超参数
    parser.add_argument("--epoch", type=int, default=200, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=24, help="批次大小")
    parser.add_argument("--lr", type=float, default=0.001, help="初始学习率（Adam）")
    parser.add_argument(
        "--weight_decay", type=float, default=1e-4,
        help="Adam 优化器权重衰减（L2 正则）",
    )
    parser.add_argument(
        "--label_smoothing", type=float, default=0.2,
        help="标签平滑系数（0.0 = 标准 CrossEntropy，0.2 = 20%% 平滑）",
    )

    # 小批量验证模式
    parser.add_argument(
        "--mini", action="store_true",
        help="小批量验证模式：仅使用前 5 类，epoch=20，batch_size=8，快速验证代码正确性",
    )
    parser.add_argument(
        "--mini_classes", type=str, nargs="+",
        default=["airplane", "bathtub", "bed", "bench", "bookshelf"],
        help="mini 模式下使用的类别列表",
    )
    parser.add_argument(
        "--split_ratio", type=float, default=0.8,
        help="训练集比例，剩余作为测试集（默认 0.8 = 80%% 训练、20%% 测试）",
    )

    # 其他
    parser.add_argument(
        "--num_workers", type=int, default=4,
        help="DataLoader 的工作进程数（Windows 建议 0，Linux 推荐 4）",
    )
    parser.add_argument(
        "--checkpoint_dir", type=str,
        default=os.path.join(os.path.dirname(__file__), "checkpoints"),
        help="模型权重和日志的保存目录",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="随机种子，确保实验可复现",
    )

    return parser.parse_args()


# ===========================================================================
# 工具函数
# ===========================================================================

def set_seed(seed: int) -> None:
    """固定所有随机种子，确保实验可复现。"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_accuracy(
    preds: list[int],
    labels: list[int],
    num_classes: int,
) -> float:
    """计算 per-class accuracy（每类准确率的平均值）。

    ModelNet40 各类样本数量不均衡，per-class accuracy 能更公平地衡量性能，
    避免大类别主导评估结果。

    Args:
        preds      : 预测类别列表。
        labels     : 真实类别列表。
        num_classes: 总类别数。

    Returns:
        所有类别准确率的平均值（macro average accuracy）。
    """
    correct_per_class = np.zeros(num_classes)
    total_per_class = np.zeros(num_classes)

    for pred, label in zip(preds, labels):
        total_per_class[label] += 1
        if pred == label:
            correct_per_class[label] += 1

    # 只对有样本的类别计算准确率（避免除零）
    valid = total_per_class > 0
    class_acc = np.where(valid, correct_per_class / np.maximum(total_per_class, 1), 0.0)
    return float(class_acc[valid].mean())


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_instance_acc: float,
    best_class_acc: float,
    path: str,
    args: argparse.Namespace,
) -> None:
    """保存模型权重及训练状态。"""
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_instance_acc": best_instance_acc,
        "best_class_acc": best_class_acc,
        "args": vars(args),
    }, path)


# ===========================================================================
# 训练与验证循环
# ===========================================================================

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """执行一轮训练。

    Returns:
        (平均损失, Instance Accuracy)
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for points, labels in loader:
        # points: (B, N, C)，labels: (B,)
        points = points.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        # 前向传播
        logits = model(points)           # (B, num_classes)
        loss = criterion(logits, labels)

        # 反向传播
        loss.backward()
        optimizer.step()

        # 统计
        total_loss += loss.item() * points.size(0)
        pred = logits.argmax(dim=-1)     # (B,)
        correct += (pred == labels).sum().item()
        total += points.size(0)

    avg_loss = total_loss / total
    instance_acc = correct / total
    return avg_loss, instance_acc


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
) -> tuple[float, float, float]:
    """在验证集/测试集上评估模型。

    Returns:
        (平均损失, Instance Accuracy, Class Accuracy)
    """
    model.eval()
    total_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []

    for points, labels in loader:
        points = points.to(device)
        labels = labels.to(device)

        logits = model(points)
        loss = criterion(logits, labels)

        total_loss += loss.item() * points.size(0)
        pred = logits.argmax(dim=-1).cpu().numpy().tolist()
        all_preds.extend(pred)
        all_labels.extend(labels.cpu().numpy().tolist())

    avg_loss = total_loss / len(all_labels)
    instance_acc = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
    class_acc = compute_class_accuracy(all_preds, all_labels, num_classes)

    return avg_loss, instance_acc, class_acc


# ===========================================================================
# 主函数
# ===========================================================================

def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    # ---------- 处理 mini 模式参数覆盖 ----------
    if args.mini:
        print("=" * 60)
        print("[MINI MODE] 小批量验证模式：仅使用 5 类，快速验证代码正确性")
        print(f"[MINI MODE] 类别：{args.mini_classes}")
        print("=" * 60)
        args.epoch = 20
        args.batch_size = 8
        args.num_classes = len(args.mini_classes)
        # mini 模式下减少 num_workers 防止 Windows 多进程卡死
        args.num_workers = 0
    else:
        print("=" * 60)
        print(f"[FULL MODE] 完整训练模式：全 40 类，{args.model.upper()}，"
              f"use_normals={args.use_normals}")
        print("=" * 60)
        args.num_classes = 40  # 确保全量模式是 40 类

    # ---------- 设备 ----------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备：{device}")
    if device.type == "cuda":
        print(f"GPU：{torch.cuda.get_device_name(0)}")

    # ---------- 创建 checkpoint 目录 ----------
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    # mini 模式和完整模式分开保存，避免覆盖
    suffix = "mini" if args.mini else f"{args.model}_{'normals' if args.use_normals else 'xyz'}"
    best_model_path = os.path.join(args.checkpoint_dir, f"best_model_{suffix}.pth")
    log_path = os.path.join(args.checkpoint_dir, f"train_log_{suffix}.csv")

    # ---------- 数据集 ----------
    mini_classes = args.mini_classes if args.mini else None
    in_channel = 6 if args.use_normals else 3

    print("\n加载数据集...")
    # 数据集内部对 modelnet40_train.txt 的全部样本做分层随机 80/20 划分
    # split_ratio 和 seed=42 固定，train 与 test 之间无任何交集
    print(f"训练集 split='train'（{args.split_ratio*100:.0f}%%），"
          f"测试集 split='test'（{(1-args.split_ratio)*100:.0f}%%）")

    train_dataset = ModelNet40Dataset(
        root=args.data_root, split="train",
        npoint=args.npoint, use_normals=args.use_normals,
        mini_classes=mini_classes, cache=True,
        split_ratio=args.split_ratio,
    )
    val_dataset = ModelNet40Dataset(
        root=args.data_root, split="test",
        npoint=args.npoint, use_normals=args.use_normals,
        augment=False, mini_classes=mini_classes, cache=True,
        split_ratio=args.split_ratio,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,          # 丢弃最后不完整的 batch，保证 BN 稳定
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    print(f"\n训练集大小：{len(train_dataset)}，验证集大小：{len(val_dataset)}")
    print(f"每轮训练步数：{len(train_loader)}，验证步数：{len(val_loader)}")

    # ---------- 模型 ----------
    print(f"\n构建模型：PointNet2Cls{args.model.upper()}，输入维度={in_channel}")
    if args.model == "ssg":
        model = PointNet2ClsSSG(num_classes=args.num_classes, in_channel=in_channel)
    else:
        model = PointNet2ClsMSG(num_classes=args.num_classes, in_channel=in_channel)
    model = model.to(device)

    # 打印参数量
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"可训练参数量：{total_params:,}")

    # ---------- 损失函数 ----------
    if args.label_smoothing > 0:
        criterion = LabelSmoothingCrossEntropy(smoothing=args.label_smoothing)
        print(f"损失函数：LabelSmoothingCrossEntropy(smoothing={args.label_smoothing})")
    else:
        criterion = nn.CrossEntropyLoss()
        print("损失函数：CrossEntropyLoss")

    # ---------- 优化器 ----------
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # 余弦退火学习率调度：从 lr 平滑降至 lr/100，在整个训练周期内完成一个周期
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epoch,
        eta_min=args.lr / 100,
    )
    print(f"优化器：Adam(lr={args.lr}, weight_decay={args.weight_decay})")
    print(f"学习率调度：CosineAnnealingLR(T_max={args.epoch}, eta_min={args.lr/100:.6f})")

    # ---------- 训练日志 ----------
    log_file = open(log_path, "w", newline="", encoding="utf-8")
    log_writer = csv.writer(log_file)
    log_writer.writerow([
        "epoch", "lr",
        "train_loss", "train_instance_acc",
        "val_loss", "val_instance_acc", "val_class_acc",
        "elapsed_sec",
    ])

    # ---------- 主训练循环 ----------
    best_instance_acc = 0.0
    best_class_acc = 0.0
    start_time = time.time()

    print(f"\n开始训练，共 {args.epoch} 轮...")
    print("-" * 80)

    for epoch in range(1, args.epoch + 1):
        epoch_start = time.time()
        current_lr = optimizer.param_groups[0]["lr"]

        # 训练
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        # 验证
        val_loss, val_instance_acc, val_class_acc = evaluate(
            model, val_loader, criterion, device, args.num_classes
        )

        # 学习率更新（每轮结束后）
        scheduler.step()

        epoch_sec = time.time() - epoch_start

        # 打印日志
        print(
            f"Epoch [{epoch:3d}/{args.epoch}] "
            f"lr={current_lr:.6f} | "
            f"Train Loss={train_loss:.4f} Acc={train_acc:.4f} | "
            f"Val Loss={val_loss:.4f} InstAcc={val_instance_acc:.4f} ClassAcc={val_class_acc:.4f} | "
            f"{epoch_sec:.1f}s"
        )

        # 写入 CSV 日志
        log_writer.writerow([
            epoch, f"{current_lr:.6f}",
            f"{train_loss:.4f}", f"{train_acc:.4f}",
            f"{val_loss:.4f}", f"{val_instance_acc:.4f}", f"{val_class_acc:.4f}",
            f"{epoch_sec:.1f}",
        ])
        log_file.flush()

        # 保存最佳模型（以 Instance Accuracy 为主要指标）
        if val_instance_acc > best_instance_acc:
            best_instance_acc = val_instance_acc
            best_class_acc = val_class_acc
            save_checkpoint(model, optimizer, epoch, best_instance_acc, best_class_acc,
                            best_model_path, args)
            print(f"  *** 保存最佳模型 → {best_model_path}")
            print(f"  *** 最佳 Instance Acc: {best_instance_acc:.4f}, "
                  f"Class Acc: {best_class_acc:.4f}")

    # ---------- 训练结束 ----------
    log_file.close()
    total_sec = time.time() - start_time
    print("=" * 80)
    print(f"训练完成！总耗时：{total_sec/3600:.2f} 小时")
    print(f"最佳 Instance Accuracy：{best_instance_acc:.4f} ({best_instance_acc*100:.2f}%)")
    print(f"最佳 Class Accuracy：   {best_class_acc:.4f} ({best_class_acc*100:.2f}%)")
    print(f"最佳模型已保存至：{best_model_path}")
    print(f"训练日志已保存至：{log_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
