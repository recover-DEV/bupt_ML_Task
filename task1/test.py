"""
test.py — PointNet++ ModelNet40 推理与预测结果生成

使用训练好的模型对测试集进行预测，并输出符合赛题要求的 CSV 文件。

输出格式（每行）：
    {sample_id},{predicted_class}
示例：
    airplane_0627,airplane
    chair_0891,chair

使用方式：
  # 使用官方测试集（远程服务器，有完整数据）
  python test.py --checkpoint checkpoints/best_model_ssg_normals.pth

  # 使用本地验证集作为测试（本地环境，无官方测试集文件）
  python test.py --checkpoint checkpoints/best_model_mini.pth --split val

  # 使用 TTA（测试时数据增强，多次随机推理取多数投票，提升约 0.5-1%）
  python test.py --checkpoint checkpoints/best_model_ssg_normals.pth --tta 10

评估结果（若测试集有真实标签，自动计算并打印）：
  - Test Instance Accuracy：实例准确率
  - Test Class Accuracy：类别平均准确率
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
from model import PointNet2ClsMSG, PointNet2ClsSSG


# ===========================================================================
# 命令行参数
# ===========================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PointNet++ ModelNet40 分类推理",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # 模型与权重
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="训练好的模型权重文件路径（.pth），由 train.py 的 checkpoints/ 目录生成",
    )

    # 数据
    parser.add_argument(
        "--data_root", type=str,
        default=os.path.join(os.path.dirname(__file__), "modelnet40_normal_resampled"),
        help="modelnet40_normal_resampled 文件夹路径",
    )
    parser.add_argument(
        "--split", type=str, default="test", choices=["test", "val", "train"],
        help="要推理的数据集划分：test=官方测试集，val=本地验证集（调试用）",
    )
    parser.add_argument(
        "--npoint", type=int, default=1024,
        help="每个点云采样点数（需与训练时一致）",
    )

    # 推理配置
    parser.add_argument(
        "--batch_size", type=int, default=32,
        help="推理批次大小（测试时可以更大）",
    )
    parser.add_argument(
        "--tta", type=int, default=1,
        help="TTA（Test Time Augmentation）次数：≥2 时对同一点云做多次随机变换并投票，"
             "可小幅提升精度；1 = 不使用 TTA",
    )
    parser.add_argument(
        "--num_workers", type=int, default=0,
        help="DataLoader 工作进程数（Windows 建议 0）",
    )

    # 输出
    parser.add_argument(
        "--output", type=str, default="predictions.csv",
        help="预测结果 CSV 文件的保存路径",
    )

    return parser.parse_args()


# ===========================================================================
# 推理函数
# ===========================================================================

@torch.no_grad()
def predict_with_tta(
    model: torch.nn.Module,
    dataset: ModelNet40Dataset,
    batch_size: int,
    device: torch.device,
    tta_times: int,
) -> tuple[list[int], list[int]]:
    """使用 TTA（测试时数据增强）进行集成推理。

    TTA 原理：
      对同一个点云做 tta_times 次随机变换（旋转/抖动/缩放），
      对每次推理的 softmax 概率求平均后取最大类别。
      这相当于对多个随机视角做集成，可提升约 0.5-1% 的准确率。

    Args:
        model    : 训练好的模型（eval 状态）。
        dataset  : 数据集对象（需要能控制是否做增强）。
        batch_size: 批次大小。
        device   : GPU/CPU 设备。
        tta_times: 随机变换次数（1 = 标准推理，不做 TTA）。

    Returns:
        (all_preds, all_labels)：预测类别索引和真实类别索引（若无真实标签则为原始索引）。
    """
    model.eval()

    # 先收集所有样本的真实标签（推理完后用于计算准确率）
    all_labels = [label for _, label in dataset.samples]
    n_samples = len(dataset)

    # 存储每次 TTA 推理的 logit（累加后平均）
    # 形状 (n_samples, num_classes)
    logit_sum = None

    for t in range(tta_times):
        # 控制是否做数据增强：TTA 时开启，单次推理时关闭
        dataset.augment = (tta_times > 1)

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,   # 保持顺序与 all_labels 对应
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )

        all_logits: list[torch.Tensor] = []
        for points, _ in loader:
            points = points.to(device)
            logits = model(points)   # (B, num_classes)
            all_logits.append(logits.cpu())

        # 拼接本次 TTA 的所有 logit
        run_logits = torch.cat(all_logits, dim=0)  # (n_samples, num_classes)

        if logit_sum is None:
            logit_sum = run_logits
        else:
            logit_sum = logit_sum + run_logits

        if tta_times > 1:
            print(f"  TTA {t+1}/{tta_times} 完成", flush=True)

    # 平均 logit，取 argmax 作为最终预测
    avg_logits = logit_sum / tta_times
    all_preds = avg_logits.argmax(dim=-1).tolist()

    return all_preds, all_labels


# ===========================================================================
# 评估函数
# ===========================================================================

def compute_accuracies(
    preds: list[int],
    labels: list[int],
    num_classes: int,
) -> tuple[float, float]:
    """计算 Instance Accuracy 和 Class Accuracy。

    Args:
        preds      : 预测类别列表。
        labels     : 真实类别列表。
        num_classes: 总类别数。

    Returns:
        (instance_acc, class_acc)
    """
    correct = sum(p == l for p, l in zip(preds, labels))
    instance_acc = correct / len(labels)

    correct_per_class = np.zeros(num_classes)
    total_per_class = np.zeros(num_classes)
    for pred, label in zip(preds, labels):
        total_per_class[label] += 1
        if pred == label:
            correct_per_class[label] += 1

    valid = total_per_class > 0
    class_accs = np.where(valid, correct_per_class / np.maximum(total_per_class, 1), 0.0)
    class_acc = float(class_accs[valid].mean())

    return instance_acc, class_acc


# ===========================================================================
# 主函数
# ===========================================================================

def main() -> None:
    args = parse_args()

    # ---------- 设备 ----------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备：{device}")

    # ---------- 加载 checkpoint，恢复训练配置 ----------
    print(f"\n加载模型权重：{args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device)

    # 从 checkpoint 中读取训练配置（确保模型结构一致）
    saved_args = ckpt.get("args", {})
    model_type    = saved_args.get("model", "ssg")
    use_normals   = saved_args.get("use_normals", False)
    npoint        = saved_args.get("npoint", args.npoint)
    # mini 模式下类别数可能不是 40，但全量训练时是 40
    num_classes   = saved_args.get("num_classes", 40)
    mini_classes  = saved_args.get("mini_classes", None)

    print(f"模型类型：{model_type.upper()}，使用法向量：{use_normals}")
    print(f"训练类别数：{num_classes}，采样点数：{npoint}")

    in_channel = 6 if use_normals else 3

    # ---------- 构建模型 ----------
    if model_type == "ssg":
        model = PointNet2ClsSSG(num_classes=num_classes, in_channel=in_channel)
    else:
        model = PointNet2ClsMSG(num_classes=num_classes, in_channel=in_channel)

    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

    best_inst = ckpt.get("best_instance_acc", 0)
    best_cls  = ckpt.get("best_class_acc", 0)
    print(f"已训练轮数：{ckpt.get('epoch', '?')}，"
          f"训练时最佳 InstAcc={best_inst:.4f}，ClassAcc={best_cls:.4f}")

    # ---------- 加载数据集 ----------
    print(f"\n加载 {args.split} 集...")

    # mini 模式判断：以 checkpoint 中的 "mini" 标志为准
    # （mini_classes 在完整训练时也有默认值，不能作为判断依据）
    is_mini = saved_args.get("mini", False)
    mc = mini_classes if is_mini else None

    dataset = ModelNet40Dataset(
        root=args.data_root,
        split=args.split,
        npoint=npoint,
        use_normals=use_normals,
        augment=False,    # 推理时不做数据增强（TTA 时在 predict 函数中控制）
        mini_classes=mc,
        cache=True,
    )

    print(f"测试样本数：{len(dataset)}")

    if len(dataset) == 0:
        print("[警告] 数据集为空，请检查数据路径或 split 参数。")
        return

    # ---------- 推理 ----------
    print(f"\n开始推理（TTA={args.tta}次）...")
    all_preds, all_labels = predict_with_tta(
        model, dataset, args.batch_size, device, args.tta
    )

    # ---------- 计算准确率 ----------
    instance_acc, class_acc = compute_accuracies(all_preds, all_labels, num_classes)
    print(f"\n{'='*50}")
    print(f"Test Instance Accuracy: {instance_acc:.4f} ({instance_acc*100:.2f}%)")
    print(f"Test Class Accuracy:    {class_acc:.4f} ({class_acc*100:.2f}%)")
    print(f"{'='*50}")

    # ---------- 生成预测 CSV ----------
    # 获取类别名称列表（全局 40 类的名称）
    shape_names_file = os.path.join(args.data_root, "modelnet40_shape_names.txt")
    with open(shape_names_file) as f:
        all_class_names = [line.strip() for line in f if line.strip()]

    # 若是 mini 模式，类别索引是在全局 40 类中的位置
    # 若是完整模式，类别索引即 0~39
    output_path = args.output
    print(f"\n写入预测结果到：{output_path}")

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for (rel_path, _), pred_idx in zip(dataset.samples, all_preds):
            # 样本 ID：文件名去掉 .txt 后缀，如 "airplane_0627"
            sample_id = os.path.splitext(os.path.basename(rel_path))[0]

            # 预测类别名称
            # mini 模式：pred_idx 是 0-based 本地 idx（对应 dataset.class_names[pred_idx]）
            # 完整模式：pred_idx 是全局 0~39，对应 all_class_names[pred_idx]
            if is_mini and mc is not None:
                # dataset.class_names 保持了 mini_classes 在 all_classes 中的顺序
                # pred_idx 即 dataset.class2idx 中的值，对应 dataset.class_names[pred_idx]
                local_class_names = [c for c in all_class_names if c in set(mc)]
                pred_class = (
                    local_class_names[pred_idx]
                    if pred_idx < len(local_class_names) else "unknown"
                )
            else:
                pred_class = all_class_names[pred_idx] if pred_idx < len(all_class_names) else "unknown"

            writer.writerow([sample_id, pred_class])

    print(f"预测结果已保存（共 {len(dataset)} 条记录）。")
    print("\n示例输出（前 5 行）：")
    with open(output_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 5:
                break
            print(f"  {line.strip()}")


if __name__ == "__main__":
    main()
