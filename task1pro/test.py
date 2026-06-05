"""
test.py — PointRWKV ModelNet40 推理与预测结果生成

使用训练好的模型对测试集进行预测，并输出符合赛题要求的 CSV 文件。

输出格式（每行）：
    {sample_id},{predicted_class}
示例：
    airplane_0627,airplane
    chair_0891,chair

使用方式：
  # 使用 20% 本地测试集评估（与训练脚本相同的划分方式）
  python test.py --checkpoint checkpoints/best_model_pointrwkv.pth

  # 使用 TTA（测试时数据增强，多次随机推理取平均，提升约 0.5~1%）
  python test.py --checkpoint checkpoints/best_model_pointrwkv.pth --tta 10

  # 指定输出文件
  python test.py --checkpoint checkpoints/best_model_pointrwkv.pth \\
    --output predictions.csv --tta 5
"""

from __future__ import annotations

import argparse
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import ModelNet40Dataset
from model import PointRWKV


# ===========================================================================
# 命令行参数
# ===========================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PointRWKV ModelNet40 分类推理",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="训练好的模型权重文件路径（.pth），由 train.py 的 checkpoints/ 目录生成",
    )
    parser.add_argument(
        "--data_root", type=str,
        default=os.path.join(os.path.dirname(__file__), "modelnet40_normal_resampled"),
        help="modelnet40_normal_resampled 文件夹路径",
    )
    parser.add_argument(
        "--split", type=str, default="test",
        choices=["train", "test"],
        help="用于推理的数据集分割（默认 test = 20%本地测试集）",
    )
    parser.add_argument(
        "--split_ratio", type=float, default=0.8,
        help="与训练时相同的划分比例（默认 0.8），确保测试集与训练时一致",
    )
    parser.add_argument(
        "--batch_size", type=int, default=32,
        help="推理批大小",
    )
    parser.add_argument(
        "--num_workers", type=int, default=4,
        help="DataLoader 工作进程数",
    )
    parser.add_argument(
        "--tta", type=int, default=1,
        help="测试时数据增强（TTA）次数；1 = 不使用 TTA，>1 = 多次随机增强取平均 logits",
    )
    parser.add_argument(
        "--output", type=str, default="predictions.csv",
        help="输出 CSV 文件路径",
    )

    return parser.parse_args()


# ===========================================================================
# 推理主函数
# ===========================================================================

@torch.no_grad()
def run_inference(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: list[str],
    tta: int = 1,
) -> tuple[list[str], list[str], list[str]]:
    """对数据集执行推理（支持 TTA）。

    Args:
        model      : 已加载权重的模型（eval 模式）。
        loader     : DataLoader，dataset 中需包含 sample_ids 属性。
        device     : 推理设备。
        class_names: 类别名称列表，index → name。
        tta        : TTA 次数。

    Returns:
        sample_ids   : 样本 ID 列表（如 "airplane_0627"）。
        pred_classes : 预测类别名称列表。
        true_classes : 真实类别名称列表（若有标签则返回，否则为空字符串）。
    """
    model.eval()
    all_sample_ids   = []
    all_pred_classes = []
    all_true_classes = []

    dataset = loader.dataset
    sample_idx_offset = 0

    for points, labels in loader:
        B = points.shape[0]
        points = points.to(device, non_blocking=True)

        if tta > 1:
            # TTA：多次随机采样（dataset 的 __getitem__ 含随机采样，每次调用略有不同）
            # 直接在模型输出上累加，取平均
            logits_sum = torch.zeros(B, len(class_names), device=device)
            for _ in range(tta):
                logits_sum += model(points)
            logits = logits_sum / tta
        else:
            logits = model(points)

        pred_idx = logits.argmax(dim=-1).cpu().numpy()     # (B,)
        labels_np = labels.numpy() if isinstance(labels, torch.Tensor) else np.array(labels)

        # 从 dataset.samples 中取样本 ID（rel_path 形如 "airplane/airplane_0001.txt"）
        for i in range(B):
            sample_idx = sample_idx_offset + i
            rel_path   = dataset.samples[sample_idx][0]
            sample_id  = os.path.splitext(os.path.basename(rel_path))[0]

            all_sample_ids.append(sample_id)
            all_pred_classes.append(class_names[pred_idx[i]])
            true_cls = class_names[labels_np[i]] if labels_np[i] >= 0 else ""
            all_true_classes.append(true_cls)

        sample_idx_offset += B

    return all_sample_ids, all_pred_classes, all_true_classes


def main() -> None:
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # ---------- 加载检查点，恢复训练时的超参数 ----------
    print(f"加载权重: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved_args = ckpt.get("args", {})
    print(f"  来自 epoch={ckpt.get('epoch', '?')}, "
          f"val_inst_acc={ckpt.get('val_inst_acc', '?'):.4f}")

    # 从 checkpoint 恢复训练超参数（若命令行未指定则使用训练时的值）
    embed_dim  = saved_args.get("embed_dim",  384)
    depth      = saved_args.get("depth",      12)
    num_heads  = saved_args.get("num_heads",  6)
    lgm_k      = saved_args.get("lgm_k",      16)
    lgm_iters  = saved_args.get("lgm_iters",  3)
    use_normals= saved_args.get("use_normals", False)
    npoints    = saved_args.get("npoints",    [128, 64, 32])
    ks         = saved_args.get("ks",         [32, 16, 8])
    npoint     = saved_args.get("npoint",     1024)
    drop_rate  = saved_args.get("drop_rate",  0.5)
    mini_classes = saved_args.get("mini_classes", None) if saved_args.get("mini", False) else None
    split_ratio  = args.split_ratio    # 必须与训练时一致

    in_ch = 6 if use_normals else 3

    # ---------- 数据集 ----------
    dataset = ModelNet40Dataset(
        root=args.data_root,
        split=args.split,
        npoint=npoint,
        use_normals=use_normals,
        augment=False,   # 推理时不做随机增强（TTA 通过随机采样实现）
        mini_classes=mini_classes,
        cache=True,
        split_ratio=split_ratio,
    )
    num_classes = len(dataset.class_names)
    print(f"类别数: {num_classes}, 样本数: {len(dataset)}")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # ---------- 模型 ----------
    model = PointRWKV(
        num_classes=num_classes,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        in_ch=in_ch,
        npoints=npoints,
        ks=ks,
        lgm_k=lgm_k,
        lgm_iters=lgm_iters,
        drop_rate=drop_rate,
    ).to(device)

    # 兼容 DataParallel 保存的权重（前缀 "module."）
    state_dict = ckpt["model_state_dict"]
    if any(k.startswith("module.") for k in state_dict):
        state_dict = {k[len("module."):]: v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    print("权重加载成功。")

    # ---------- 推理 ----------
    print(f"开始推理（TTA={args.tta}）...")
    sample_ids, pred_classes, true_classes = run_inference(
        model, loader, device, dataset.class_names, tta=args.tta,
    )

    # ---------- 计算准确率（若有真实标签） ----------
    if all(tc != "" for tc in true_classes):
        correct = sum(p == t for p, t in zip(pred_classes, true_classes))
        inst_acc = correct / max(1, len(pred_classes))

        # 类别平均准确率
        from collections import defaultdict
        per_class_correct = defaultdict(int)
        per_class_total   = defaultdict(int)
        for p, t in zip(pred_classes, true_classes):
            per_class_total[t] += 1
            if p == t:
                per_class_correct[t] += 1
        class_accs = [per_class_correct[c] / per_class_total[c]
                      for c in per_class_total]
        class_acc = np.mean(class_accs) if class_accs else 0.0

        print(f"测试集 Instance Accuracy : {inst_acc:.4f} ({correct}/{len(pred_classes)})")
        print(f"测试集 Class Accuracy    : {class_acc:.4f}")

    # ---------- 写入 CSV ----------
    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for sid, cls in zip(sample_ids, pred_classes):
            writer.writerow([sid, cls])

    print(f"预测结果已写入: {args.output}  (共 {len(sample_ids)} 条)")


if __name__ == "__main__":
    main()
