"""
train.py — PointRWKV ModelNet40 分类训练脚本

======================================================================
快速使用（本地小批量验证，仅 5 类，4 blocks，10 epoch）：
  python -u train.py --mini

带法向量的本地验证：
  python -u train.py --mini --use_normals
======================================================================

======================================================================
完整训练命令（推荐在远程 GPU 服务器上运行）：

  python -u train.py \\
    --epoch 300 \\
    --batch_size 32 \\
    --lr 1e-3 \\
    --embed_dim 384 \\
    --depth 12 \\
    --num_heads 6 \\
    --num_workers 4

  使用法向量（可能提升约 0.5%）：
  python -u train.py \\
    --use_normals \\
    --epoch 300 \\
    --batch_size 32 \\
    --lr 1e-3
======================================================================

训练完成后，生成预测 CSV：
  python test.py \\
    --checkpoint checkpoints/best_model.pth \\
    --output predictions.csv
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
from model import LabelSmoothingCrossEntropy, PointRWKV


# ===========================================================================
# 命令行参数
# ===========================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PointRWKV ModelNet40 分类训练",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ---------- 数据相关 ----------
    parser.add_argument(
        "--data_root", type=str,
        default=os.path.join(os.path.dirname(__file__), "modelnet40_normal_resampled"),
        help="modelnet40_normal_resampled 文件夹路径",
    )
    parser.add_argument(
        "--npoint", type=int, default=1024,
        help="每个样本随机采样的点数",
    )
    parser.add_argument(
        "--use_normals", action="store_true",
        help="是否将法向量（nx,ny,nz）作为额外输入特征",
    )
    parser.add_argument(
        "--split_ratio", type=float, default=0.8,
        help="训练集比例（默认 0.8 = 80%训练/20%测试，分层随机划分）",
    )

    # ---------- 本地快速验证模式 ----------
    parser.add_argument(
        "--mini", action="store_true",
        help="启用 mini 模式：仅使用 5 个类别 + 4 blocks + 10 epoch，快速验证代码正确性",
    )
    parser.add_argument(
        "--mini_classes", nargs="+",
        default=["airplane", "bathtub", "bed", "bench", "bookshelf"],
        help="mini 模式使用的类别列表",
    )

    # ---------- 模型超参数（可调参数） ----------
    # ⚙️ embed_dim: token 特征维度，越大模型越强但越慢
    parser.add_argument("--embed_dim", type=int, default=384, help="⚙️ token 嵌入维度")
    # ⚙️ depth: PRWKV Block 数量
    parser.add_argument("--depth", type=int, default=12, help="⚙️ PRWKV Block 层数")
    # ⚙️ num_heads: 多头注意力头数（embed_dim 需整除 num_heads）
    parser.add_argument("--num_heads", type=int, default=6, help="⚙️ 多头注意力头数")
    # ⚙️ lgm_k: LGM 局部图 k 近邻数
    parser.add_argument("--lgm_k", type=int, default=16, help="⚙️ LGM 局部图 k 近邻数")
    # ⚙️ lgm_iters: LGM 图稳定器迭代次数
    parser.add_argument("--lgm_iters", type=int, default=3, help="⚙️ LGM 图迭代次数")
    # ⚙️ npoints: 多尺度 FPS 采样数
    parser.add_argument(
        "--npoints", nargs=3, type=int, default=[128, 64, 32],
        help="⚙️ 三个尺度的 FPS 采样数",
    )
    # ⚙️ ks: 多尺度 kNN 邻居数
    parser.add_argument(
        "--ks", nargs=3, type=int, default=[32, 16, 8],
        help="⚙️ 三个尺度的 kNN 邻居数",
    )

    # ---------- 训练超参数（可调参数） ----------
    # ⚙️ epoch: 训练总轮数
    parser.add_argument("--epoch", type=int, default=300, help="⚙️ 训练总轮数")
    # ⚙️ batch_size: 每个 GPU 的 mini-batch 大小
    parser.add_argument("--batch_size", type=int, default=32, help="⚙️ 批次大小")
    # ⚙️ lr: 初始学习率
    parser.add_argument("--lr", type=float, default=1e-3, help="⚙️ 初始学习率（AdamW）")
    # ⚙️ weight_decay: AdamW 权重衰减
    parser.add_argument("--weight_decay", type=float, default=5e-2, help="⚙️ AdamW 权重衰减")
    # ⚙️ warmup: 学习率 warmup 轮数
    parser.add_argument("--warmup", type=int, default=10, help="⚙️ LR warmup 轮数")
    # ⚙️ label_smoothing: 标签平滑系数
    parser.add_argument("--label_smoothing", type=float, default=0.2, help="⚙️ 标签平滑系数")
    parser.add_argument("--drop_rate", type=float, default=0.5, help="⚙️ 分类头 Dropout 比率")

    # ---------- 系统参数 ----------
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader 工作进程数")
    parser.add_argument(
        "--save_dir", type=str, default="checkpoints",
        help="模型权重和日志保存目录",
    )

    return parser.parse_args()


# ===========================================================================
# 学习率 Warmup 调度器
# ===========================================================================

class WarmupCosineScheduler:
    """先线性 warmup 后 CosineAnnealing 的学习率调度器。

    Args:
        optimizer   : PyTorch 优化器。
        warmup_epochs: warmup 阶段持续轮数。
        total_epochs : 总训练轮数。
        base_lr     : 目标学习率（warmup 结束后的峰值 LR）。
        min_lr      : CosineAnnealing 的最低 LR（默认 1e-6）。
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int,
        total_epochs: int,
        base_lr: float,
        min_lr: float = 1e-6,
    ) -> None:
        self.optimizer    = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs  = total_epochs
        self.base_lr      = base_lr
        self.min_lr       = min_lr

    def step(self, epoch: int) -> float:
        """根据当前 epoch 更新学习率，返回当前 LR。"""
        if epoch < self.warmup_epochs:
            # 线性 warmup：从 min_lr 线性增加到 base_lr
            lr = self.min_lr + (self.base_lr - self.min_lr) * epoch / max(1, self.warmup_epochs)
        else:
            # CosineAnnealing
            progress = (epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + np.cos(np.pi * progress))

        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        return lr


# ===========================================================================
# 单轮训练与评估函数
# ===========================================================================

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """训练一个 epoch，返回 (平均损失, 实例准确率)。"""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for points, labels in loader:
        points = points.to(device, non_blocking=True)   # (B, N, C)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(points)                           # (B, num_classes)
        loss = criterion(logits, labels)
        loss.backward()

        # 梯度裁剪，防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        with torch.no_grad():
            pred = logits.argmax(dim=-1)
            total_correct += (pred == labels).sum().item()
            total_loss    += loss.item() * labels.size(0)
            total_samples += labels.size(0)

    avg_loss = total_loss / max(1, total_samples)
    accuracy = total_correct / max(1, total_samples)
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
) -> tuple[float, float, float]:
    """在验证集上评估，返回 (平均损失, 实例准确率, 类别平均准确率)。"""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    per_class_correct = torch.zeros(num_classes)
    per_class_total   = torch.zeros(num_classes)

    for points, labels in loader:
        points = points.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(points)
        loss   = criterion(logits, labels)
        pred   = logits.argmax(dim=-1)

        total_loss    += loss.item() * labels.size(0)
        total_samples += labels.size(0)
        total_correct += (pred == labels).sum().item()

        labels_cpu = labels.cpu()
        pred_cpu   = pred.cpu()
        for c in range(num_classes):
            mask = (labels_cpu == c)
            per_class_total[c]   += mask.sum().item()
            per_class_correct[c] += (pred_cpu[mask] == labels_cpu[mask]).sum().item()

    avg_loss  = total_loss / max(1, total_samples)
    inst_acc  = total_correct / max(1, total_samples)
    # 类别平均准确率（仅统计出现过的类别）
    valid_mask = per_class_total > 0
    class_acc  = (per_class_correct[valid_mask] / per_class_total[valid_mask]).mean().item()
    return avg_loss, inst_acc, class_acc


# ===========================================================================
# 主训练流程
# ===========================================================================

def main() -> None:
    args = parse_args()

    # ---------- Mini 模式覆盖超参数 ----------
    if args.mini:
        print("[Mini 模式] 使用 5 个类别 + 4 blocks + 10 epoch 快速验证")
        args.epoch      = 10
        args.depth      = 4
        args.embed_dim  = 128
        args.num_heads  = 4
        args.npoints    = [64, 32, 16]
        args.ks         = [16, 8, 4]
        args.lgm_k      = 8
        args.lgm_iters  = 2
        args.batch_size = 8
        args.warmup     = 2
        mini_classes    = args.mini_classes
    else:
        mini_classes = None

    # ---------- 设备 ----------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    # ---------- 数据集 ----------
    in_ch = 6 if args.use_normals else 3

    train_dataset = ModelNet40Dataset(
        root=args.data_root,
        split="train",
        npoint=args.npoint,
        use_normals=args.use_normals,
        mini_classes=mini_classes,
        cache=True,
        split_ratio=args.split_ratio,
    )
    val_dataset = ModelNet40Dataset(
        root=args.data_root,
        split="test",
        npoint=args.npoint,
        use_normals=args.use_normals,
        augment=False,
        mini_classes=mini_classes,
        cache=True,
        split_ratio=args.split_ratio,
    )

    num_classes = len(train_dataset.class_names)
    print(f"类别数: {num_classes}, 训练: {len(train_dataset)}, 验证: {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # ---------- 模型 ----------
    model = PointRWKV(
        num_classes=num_classes,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        in_ch=in_ch,
        npoints=args.npoints,
        ks=args.ks,
        lgm_k=args.lgm_k,
        lgm_iters=args.lgm_iters,
        drop_rate=args.drop_rate,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型参数量: {total_params / 1e6:.2f} M")

    # ---------- 损失函数、优化器、调度器 ----------
    criterion = LabelSmoothingCrossEntropy(smoothing=args.label_smoothing)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = WarmupCosineScheduler(
        optimizer=optimizer,
        warmup_epochs=args.warmup,
        total_epochs=args.epoch,
        base_lr=args.lr,
    )

    # ---------- 保存目录 ----------
    os.makedirs(args.save_dir, exist_ok=True)
    suffix = f"pointrwkv{'_normals' if args.use_normals else ''}{'_mini' if args.mini else ''}"
    best_path = os.path.join(args.save_dir, f"best_model_{suffix}.pth")
    log_path  = os.path.join(args.save_dir, f"train_log_{suffix}.csv")

    # ---------- 训练日志（CSV） ----------
    log_file = open(log_path, "w", newline="", encoding="utf-8")
    log_writer = csv.writer(log_file)
    log_writer.writerow(["epoch", "lr", "train_loss", "train_acc",
                         "val_loss", "val_inst_acc", "val_class_acc", "elapsed_s"])

    # ---------- 训练主循环 ----------
    best_inst_acc = 0.0
    print(f"\n{'='*70}")
    print(f"开始训练: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"总轮数: {args.epoch}, 批大小: {args.batch_size}, 初始 LR: {args.lr}")
    print(f"模型: embed_dim={args.embed_dim}, depth={args.depth}, heads={args.num_heads}")
    print(f"{'='*70}")

    for epoch in range(1, args.epoch + 1):
        epoch_start = time.time()

        # 更新学习率（warmup + cosine）
        current_lr = scheduler.step(epoch - 1)   # epoch 从 1 开始，scheduler 从 0 开始

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_inst_acc, val_class_acc = evaluate(
            model, val_loader, criterion, device, num_classes
        )

        elapsed = time.time() - epoch_start

        # 保存最佳模型
        if val_inst_acc > best_inst_acc:
            best_inst_acc = val_inst_acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_inst_acc": val_inst_acc,
                    "val_class_acc": val_class_acc,
                    "args": vars(args),
                },
                best_path,
            )
            print(
                f"  [新最佳] epoch={epoch} -> {best_path} "
                f"(InstAcc={val_inst_acc:.4f}, ClassAcc={val_class_acc:.4f})"
            )

        # 每 10 轮保存一次定期检查点（mini 模式下每 2 轮）
        save_interval = 2 if args.mini else 10
        if epoch % save_interval == 0:
            ckpt_path = os.path.join(args.save_dir, f"{suffix}_epoch{epoch:03d}.pth")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "args": vars(args),
                },
                ckpt_path,
            )
            print(f"  [定期保存] -> {ckpt_path}")

        # 打印训练日志
        print(
            f"[{epoch:>3d}/{args.epoch}] lr={current_lr:.5f} | "
            f"Train Loss={train_loss:.4f} Acc={train_acc:.4f} | "
            f"Val Loss={val_loss:.4f} InstAcc={val_inst_acc:.4f} ClassAcc={val_class_acc:.4f} | "
            f"{elapsed:.1f}s",
            flush=True,
        )

        # 写入 CSV 日志
        log_writer.writerow([
            epoch, f"{current_lr:.6f}",
            f"{train_loss:.6f}", f"{train_acc:.6f}",
            f"{val_loss:.6f}", f"{val_inst_acc:.6f}", f"{val_class_acc:.6f}",
            f"{elapsed:.1f}",
        ])
        log_file.flush()

    log_file.close()

    print(f"\n{'='*70}")
    print(f"训练完成！最佳 InstAcc = {best_inst_acc:.4f}")
    print(f"最佳权重已保存至: {best_path}")
    print(f"训练日志已保存至: {log_path}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
