"""
analyze_predictions.py — 分析 predict_tta.py 生成的预测 CSV 结果

CSV 格式（无表头）：
  第一列：测试样本文件名（如 airplane_0627），据此解析真实类别
  第二列：模型预测的类别名称

统计逻辑仿照 test_tta.ipynb：
  - OA   ：整体准确率（accuracy_score）
  - mAcc ：各类别召回率的平均值（balanced_accuracy_score）
  - 逐类分类报告（classification_report：precision / recall / f1 / support）

用法：
  python analyze_predictions.py
  python analyze_predictions.py --csv ./predictions.csv --data-root ./modelnet40_normal_resampled
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import Counter, defaultdict

import numpy as np
import sklearn.metrics as metrics
from sklearn.metrics import classification_report


# ============================================================
# 默认路径配置
# ============================================================
DEFAULT_CSV_PATH  = "./predictions.csv"
DEFAULT_DATA_ROOT = "./modelnet40_normal_resampled"
DEFAULT_REPORT_PATH = "./prediction_report.txt"


# ============================================================
# 1. 加载类别名称
# ============================================================
def load_class_names(data_root: str) -> list[str]:
    """从 modelnet40_shape_names.txt 读取 40 个类别名称（顺序与训练一致）。"""
    shape_names_path = os.path.join(data_root, "modelnet40_shape_names.txt")
    assert os.path.isfile(shape_names_path), f"类别文件不存在: {shape_names_path}"

    with open(shape_names_path, "r", encoding="utf-8") as f:
        class_names = [line.strip() for line in f if line.strip()]

    assert len(class_names) == 40, f"类别数量应为 40，实际为 {len(class_names)}"
    return class_names


# ============================================================
# 2. 从样本文件名解析真实类别
# ============================================================
def parse_true_label(sample_id: str, class_names: list[str]) -> str | None:
    """根据样本 ID 前缀解析真实类别名称。

    规则与 dataset.py / test_tta.ipynb 一致：
    按类别名长度降序匹配，避免短名称误匹配（如 desk 匹配到 night_stand）。
    样本 ID 格式示例：airplane_0627、night_stand_0123
    """
    sorted_classes = sorted(class_names, key=len, reverse=True)
    for class_name in sorted_classes:
        if sample_id.startswith(class_name + "_"):
            return class_name
    return None


# ============================================================
# 3. 读取预测 CSV
# ============================================================
def load_predictions_csv(
    csv_path: str,
    class_names: list[str],
) -> tuple[list[str], list[str], list[str], list[dict]]:
    """读取预测 CSV 并构造真实标签与预测标签。

    Returns:
        sample_ids   : 样本文件名列表
        true_names   : 真实类别名称列表
        pred_names   : 预测类别名称列表
        records      : 每条记录的详细信息（用于错误分析）
    """
    assert os.path.isfile(csv_path), f"CSV 文件不存在: {csv_path}"

    sample_ids: list[str] = []
    true_names: list[str] = []
    pred_names: list[str] = []
    records: list[dict] = []

    invalid_rows = 0
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for row_idx, row in enumerate(reader, start=1):
            # 跳过空行
            if not row or all(not cell.strip() for cell in row):
                continue

            if len(row) < 2:
                print(f"  [警告] 第 {row_idx} 行列数不足，已跳过: {row}")
                invalid_rows += 1
                continue

            sample_id = row[0].strip()
            pred_name = row[1].strip()

            true_name = parse_true_label(sample_id, class_names)
            if true_name is None:
                print(f"  [警告] 第 {row_idx} 行无法解析真实类别，已跳过: {sample_id}")
                invalid_rows += 1
                continue

            if pred_name not in class_names:
                print(f"  [警告] 第 {row_idx} 行预测类别不在 40 类中: {pred_name}（样本: {sample_id}）")

            sample_ids.append(sample_id)
            true_names.append(true_name)
            pred_names.append(pred_name)
            records.append({
                "sample_id": sample_id,
                "true_name": true_name,
                "pred_name": pred_name,
                "correct": true_name == pred_name,
            })

    print(f"[读取 CSV] 文件: {csv_path}")
    print(f"  有效记录: {len(records)}")
    if invalid_rows > 0:
        print(f"  跳过记录: {invalid_rows}")

    assert len(records) > 0, "CSV 中没有可用的预测记录"
    return sample_ids, true_names, pred_names, records


# ============================================================
# 4. 计算评估指标（仿照 test_tta.ipynb）
# ============================================================
def compute_metrics(
    true_names: list[str],
    pred_names: list[str],
    class_names: list[str],
) -> dict:
    """计算 OA、mAcc 及逐类指标，逻辑与 test_tta.ipynb 中 test_tta() 返回值一致。"""
    class2idx = {name: i for i, name in enumerate(class_names)}

    y_true = np.array([class2idx[name] for name in true_names], dtype=np.int64)
    y_pred = np.array([class2idx.get(name, -1) for name in pred_names], dtype=np.int64)

    # 若预测类别不在 40 类中，记为必然错误（映射到不存在的 -1 会在 metric 中报错）
    # 这里将未知预测统一映射到一个虚拟类索引，或直接过滤
    unknown_mask = y_pred < 0
    if unknown_mask.any():
        unknown_count = int(unknown_mask.sum())
        print(f"  [警告] 存在 {unknown_count} 条未知预测类别，这些样本计为错误")

    oa   = 100.0 * metrics.accuracy_score(y_true, y_pred)
    macc = 100.0 * metrics.balanced_accuracy_score(y_true, y_pred)

    # sklearn classification_report 返回字符串和字典
    report_str = classification_report(
        y_true, y_pred,
        target_names=class_names,
        digits=3,
        zero_division=0,
    )
    report_dict = classification_report(
        y_true, y_pred,
        target_names=class_names,
        digits=3,
        zero_division=0,
        output_dict=True,
    )

    return {
        "oa": oa,
        "macc": macc,
        "y_true": y_true,
        "y_pred": y_pred,
        "report_str": report_str,
        "report_dict": report_dict,
        "num_correct": int((y_true == y_pred).sum()),
        "num_total": len(y_true),
    }


# ============================================================
# 5. 错误样本分析
# ============================================================
def analyze_misclassified(records: list[dict], top_k: int = 20) -> list[dict]:
    """筛选预测错误的样本，并按 (真实类别, 预测类别) 统计混淆情况。"""
    wrong = [r for r in records if not r["correct"]]
    return wrong[:top_k]


def summarize_confusion(records: list[dict]) -> list[tuple[str, str, int]]:
    """统计最常见的错误预测模式：真实类别 -> 预测类别。"""
    confusion_counter: Counter = Counter()
    for r in records:
        if not r["correct"]:
            confusion_counter[(r["true_name"], r["pred_name"])] += 1

    return confusion_counter.most_common()


# ============================================================
# 6. 打印与保存报告
# ============================================================
def print_summary(metrics_result: dict, csv_path: str) -> None:
    """打印总体指标汇总表，格式参考 test_tta.ipynb Cell 9。"""
    print()
    print("=" * 60)
    print(f"{'预测结果评估':<30} {'OA':>9} {'mAcc':>9}")
    print("-" * 60)
    print(
        f"{'CSV 预测结果':<30} "
        f"{metrics_result['oa']:>8.3f}% "
        f"{metrics_result['macc']:>8.3f}%"
    )
    print("=" * 60)
    print(
        f"\n正确数: {metrics_result['num_correct']} / {metrics_result['num_total']} "
        f"（准确率 {metrics_result['oa']:.3f}%）"
    )
    print(f"数据来源: {csv_path}\n")


def print_per_class_report(metrics_result: dict) -> None:
    """打印逐类分类报告，格式参考 test_tta.ipynb Cell 10。"""
    print(f"逐类分类报告（OA = {metrics_result['oa']:.3f}%）\n")
    print(metrics_result["report_str"])


def print_misclassified_analysis(
    records: list[dict],
    confusion_pairs: list[tuple[tuple[str, str], int]],
    show_samples: int = 15,
    show_confusion: int = 15,
) -> None:
    """打印错误样本与常见混淆模式。"""
    wrong_records = [r for r in records if not r["correct"]]
    print(f"[错误分析] 预测错误样本数: {len(wrong_records)} / {len(records)}")

    if not wrong_records:
        print("  全部预测正确，无错误样本。\n")
        return

    print(f"\n最常见混淆模式（Top {show_confusion}）：")
    print(f"  {'真实类别':<16} {'预测类别':<16} {'次数':>6}")
    print("  " + "-" * 42)
    for (true_name, pred_name), count in confusion_pairs[:show_confusion]:
        print(f"  {true_name:<16} {pred_name:<16} {count:>6}")

    print(f"\n部分错误样本（最多展示 {show_samples} 条）：")
    print(f"  {'样本文件名':<22} {'真实类别':<14} {'预测类别':<14}")
    print("  " + "-" * 54)
    for r in analyze_misclassified(records, top_k=show_samples):
        print(
            f"  {r['sample_id']:<22} {r['true_name']:<14} {r['pred_name']:<14}"
        )
    print()


def save_report(
    report_path: str,
    csv_path: str,
    metrics_result: dict,
    records: list[dict],
    confusion_pairs: list[tuple[tuple[str, str], int]],
) -> None:
    """将完整统计结果保存到文本文件。"""
    wrong_count = sum(1 for r in records if not r["correct"])

    lines = [
        "PointMLP ModelNet40 预测结果分析报告",
        "=" * 60,
        f"报告文件: {report_path}",
        f"预测 CSV: {csv_path}",
        "",
        "总体指标",
        "-" * 60,
        f"OA   : {metrics_result['oa']:.3f}%",
        f"mAcc : {metrics_result['macc']:.3f}%",
        f"正确数: {metrics_result['num_correct']} / {metrics_result['num_total']}",
        f"错误数: {wrong_count}",
        "",
        "逐类分类报告",
        "-" * 60,
        metrics_result["report_str"],
        "",
        "最常见混淆模式",
        "-" * 60,
    ]

    if confusion_pairs:
        for (true_name, pred_name), count in confusion_pairs:
            lines.append(f"{true_name} -> {pred_name}: {count}")
    else:
        lines.append("无错误预测")

    lines.extend([
        "",
        "全部错误样本",
        "-" * 60,
    ])
    for r in records:
        if not r["correct"]:
            lines.append(f"{r['sample_id']}, {r['true_name']}, {r['pred_name']}")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"[输出] 详细报告已保存到: {report_path}")


# ============================================================
# 主流程
# ============================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="分析 predict_tta.py 生成的预测 CSV 结果"
    )
    parser.add_argument(
        "--csv", default=DEFAULT_CSV_PATH,
        help=f"预测结果 CSV 路径（默认: {DEFAULT_CSV_PATH}）"
    )
    parser.add_argument(
        "--data-root", default=DEFAULT_DATA_ROOT,
        help=f"ModelNet40 数据集根目录（默认: {DEFAULT_DATA_ROOT}）"
    )
    parser.add_argument(
        "--report", default=DEFAULT_REPORT_PATH,
        help=f"统计报告输出路径（默认: {DEFAULT_REPORT_PATH}）"
    )
    parser.add_argument(
        "--no-save", action="store_true",
        help="不保存文本报告，仅在终端打印"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 60)
    print(" PointMLP 预测结果分析脚本")
    print("=" * 60)
    print(f"  预测 CSV   : {args.csv}")
    print(f"  数据集路径 : {args.data_root}")
    print(f"  报告输出   : {args.report}")
    print("=" * 60 + "\n")

    # —— 1. 加载类别名称 ——
    class_names = load_class_names(args.data_root)
    print(f"[类别] 共加载 {len(class_names)} 个类别\n")

    # —— 2. 读取 CSV 预测结果 ——
    sample_ids, true_names, pred_names, records = load_predictions_csv(
        args.csv, class_names
    )
    print()

    # —— 3. 计算 OA / mAcc / 逐类报告 ——
    print("[统计] 正在计算评估指标...")
    metrics_result = compute_metrics(true_names, pred_names, class_names)

    # —— 4. 错误分析 ——
    confusion_pairs = summarize_confusion(records)

    # —— 5. 打印结果（仿照 test_tta.ipynb 的输出风格）——
    print_summary(metrics_result, args.csv)
    print_per_class_report(metrics_result)
    print_misclassified_analysis(records, confusion_pairs)

    # —— 6. 可选：保存完整报告 ——
    if not args.no_save:
        save_report(
            args.report, args.csv, metrics_result, records, confusion_pairs
        )

    print("[完成] 分析流程全部结束 ✓")


if __name__ == "__main__":
    main()
