"""
analyze_report.py — 对比 stander.csv 与 predictions.csv，生成分类评估报告

数据来源：
  - 真实标签：stander.csv   第一列（样本 ID，如 airplane_0627，类别从前缀解析）
  - 预测标签：predictions.csv 第二列（类别名称字符串，如 airplane）
  - 两份文件行数相同，按行一一对应

统计指标（仿照 analyze_predictions.py / test_tta.ipynb）：
  - OA   ：整体准确率（accuracy_score）
  - mAcc ：各类别召回率的平均值（balanced_accuracy_score）
  - 逐类分类报告（precision / recall / f1 / support）
  - 最常见混淆模式 & 部分错误样本列表

用法：
  python analyze_report.py
  python analyze_report.py --stander ./stander.csv --pred ./predictions.csv
  python analyze_report.py --no-save

依赖：numpy, scikit-learn
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import Counter

import numpy as np
import sklearn.metrics as metrics
from sklearn.metrics import classification_report


# ============================================================
# 默认路径配置
# ============================================================
DEFAULT_STANDER_PATH = "./stander.csv"
DEFAULT_PRED_PATH    = "./predictions.csv"
DEFAULT_CLASS_NAMES_PATH = "./modelnet40_csv_test_package/class_names.txt"
DEFAULT_REPORT_PATH  = "./prediction_report.txt"


# ============================================================
# 1. 加载类别名称
# ============================================================
def load_class_names(path: str) -> list[str]:
    """从 class_names.txt 读取 40 个有序类别名称。"""
    assert os.path.isfile(path), f"类别文件不存在: {path}"
    with open(path, "r", encoding="utf-8") as f:
        names = [line.strip() for line in f if line.strip()]
    assert len(names) == 40, f"类别数量应为 40，实际为 {len(names)}"
    return names


# ============================================================
# 2. 从样本文件名解析真实类别（与 analyze_predictions.py 逻辑完全一致）
# ============================================================
def parse_true_label(sample_id: str, class_names: list[str]) -> str | None:
    """根据样本 ID 前缀解析真实类别名称。

    按类别名长度降序匹配，避免短名称误匹配（如 "desk" 误匹配 "night_stand"）。
    示例：airplane_0627 → airplane，night_stand_0123 → night_stand
    """
    sorted_classes = sorted(class_names, key=len, reverse=True)
    for class_name in sorted_classes:
        if sample_id.startswith(class_name + "_"):
            return class_name
    return None


# ============================================================
# 3. 读取两份 CSV 并对齐
# ============================================================
def load_data(
    stander_path: str,
    pred_path: str,
    class_names: list[str],
) -> tuple[list[str], list[str], list[dict]]:
    """逐行读取 stander.csv 与 predictions.csv，构造真实/预测标签对。

    Args:
        stander_path : stander.csv 路径（第一列为样本 ID，真实类别由前缀解析）
        pred_path    : predictions.csv 路径（第二列为预测类别名称）
        class_names  : 40 类有序名称列表

    Returns:
        true_names : 真实类别名称列表
        pred_names : 预测类别名称列表
        records    : 每行详情（用于错误分析）
    """
    assert os.path.isfile(stander_path), f"stander.csv 不存在: {stander_path}"
    assert os.path.isfile(pred_path),    f"predictions.csv 不存在: {pred_path}"

    def read_csv_rows(path: str) -> list[list[str]]:
        rows = []
        with open(path, "r", encoding="utf-8", newline="") as f:
            for row in csv.reader(f):
                if row and any(cell.strip() for cell in row):
                    rows.append([cell.strip() for cell in row])
        return rows

    stander_rows = read_csv_rows(stander_path)
    pred_rows    = read_csv_rows(pred_path)

    assert len(stander_rows) == len(pred_rows), (
        f"行数不匹配：stander.csv={len(stander_rows)}，predictions.csv={len(pred_rows)}"
    )

    true_names: list[str] = []
    pred_names: list[str] = []
    records: list[dict]   = []
    skipped = 0

    for i, (s_row, p_row) in enumerate(zip(stander_rows, pred_rows), start=1):
        # stander.csv 第一列：样本 ID
        if not s_row:
            print(f"  [警告] stander.csv 第 {i} 行为空，跳过")
            skipped += 1
            continue
        sample_id = s_row[0]

        # predictions.csv 第二列：预测类别
        if len(p_row) < 2:
            print(f"  [警告] predictions.csv 第 {i} 行列数不足，跳过: {p_row}")
            skipped += 1
            continue
        pred_name = p_row[1]

        # 从样本 ID 前缀解析真实类别
        true_name = parse_true_label(sample_id, class_names)
        if true_name is None:
            print(f"  [警告] 第 {i} 行无法解析真实类别，跳过: {sample_id}")
            skipped += 1
            continue

        if pred_name not in class_names:
            print(f"  [警告] 第 {i} 行预测类别不在 40 类中: {pred_name}（样本: {sample_id}）")

        true_names.append(true_name)
        pred_names.append(pred_name)
        records.append({
            "sample_id": sample_id,
            "true_name": true_name,
            "pred_name": pred_name,
            "correct":   true_name == pred_name,
        })

    print(f"[读取数据] stander.csv  : {stander_path}")
    print(f"[读取数据] predictions  : {pred_path}")
    print(f"  有效记录: {len(records)}" + (f"，跳过: {skipped}" if skipped else ""))
    assert records, "没有可用的有效记录"
    return true_names, pred_names, records


# ============================================================
# 4. 计算评估指标
# ============================================================
def compute_metrics(
    true_names: list[str],
    pred_names: list[str],
    class_names: list[str],
) -> dict:
    """计算 OA、mAcc 及逐类报告，与 analyze_predictions.py 逻辑完全一致。"""
    class2idx = {name: i for i, name in enumerate(class_names)}

    y_true = np.array([class2idx[name] for name in true_names], dtype=np.int64)
    y_pred = np.array([class2idx.get(name, -1) for name in pred_names], dtype=np.int64)

    unknown_mask = y_pred < 0
    if unknown_mask.any():
        print(f"  [警告] 存在 {int(unknown_mask.sum())} 条未知预测类别，这些样本计为错误")

    oa   = 100.0 * metrics.accuracy_score(y_true, y_pred)
    macc = 100.0 * metrics.balanced_accuracy_score(y_true, y_pred)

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
        "oa":          oa,
        "macc":        macc,
        "y_true":      y_true,
        "y_pred":      y_pred,
        "report_str":  report_str,
        "report_dict": report_dict,
        "num_correct": int((y_true == y_pred).sum()),
        "num_total":   len(y_true),
    }


# ============================================================
# 5. 错误分析辅助
# ============================================================
def summarize_confusion(records: list[dict]) -> list[tuple[tuple[str, str], int]]:
    """统计最常见的错误预测模式：真实类别 -> 预测类别。"""
    counter: Counter = Counter()
    for r in records:
        if not r["correct"]:
            counter[(r["true_name"], r["pred_name"])] += 1
    return counter.most_common()


def top_wrong(records: list[dict], k: int = 20) -> list[dict]:
    return [r for r in records if not r["correct"]][:k]


# ============================================================
# 6. 打印报告
# ============================================================
def print_summary(result: dict, stander_path: str, pred_path: str) -> None:
    print()
    print("=" * 60)
    print(f"{'预测结果评估':<30} {'OA':>9} {'mAcc':>9}")
    print("-" * 60)
    print(
        f"{'CSV 预测结果':<30} "
        f"{result['oa']:>8.3f}% "
        f"{result['macc']:>8.3f}%"
    )
    print("=" * 60)
    print(
        f"\n正确数: {result['num_correct']} / {result['num_total']} "
        f"（准确率 {result['oa']:.3f}%）"
    )
    print(f"真实标签来源: {stander_path}")
    print(f"预测结果来源: {pred_path}\n")


def print_per_class(result: dict) -> None:
    print(f"逐类分类报告（OA = {result['oa']:.3f}%）\n")
    print(result["report_str"])


def print_misclassified(
    records: list[dict],
    confusion_pairs: list[tuple[tuple[str, str], int]],
    show_samples: int = 15,
    show_confusion: int = 15,
) -> None:
    wrong = [r for r in records if not r["correct"]]
    print(f"[错误分析] 预测错误样本数: {len(wrong)} / {len(records)}")

    if not wrong:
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
    for r in top_wrong(records, k=show_samples):
        print(f"  {r['sample_id']:<22} {r['true_name']:<14} {r['pred_name']:<14}")
    print()


# ============================================================
# 7. 保存完整报告
# ============================================================
def save_report(
    report_path: str,
    stander_path: str,
    pred_path: str,
    result: dict,
    records: list[dict],
    confusion_pairs: list[tuple[tuple[str, str], int]],
) -> None:
    wrong_count = sum(1 for r in records if not r["correct"])

    lines = [
        "PointMLP ModelNet40 预测结果分析报告",
        "=" * 60,
        f"报告文件    : {report_path}",
        f"真实标签来源: {stander_path}",
        f"预测结果来源: {pred_path}",
        "",
        "总体指标",
        "-" * 60,
        f"OA   : {result['oa']:.3f}%",
        f"mAcc : {result['macc']:.3f}%",
        f"正确数: {result['num_correct']} / {result['num_total']}",
        f"错误数: {wrong_count}",
        "",
        "逐类分类报告",
        "-" * 60,
        result["report_str"],
        "",
        "最常见混淆模式",
        "-" * 60,
    ]

    if confusion_pairs:
        for (true_name, pred_name), count in confusion_pairs:
            lines.append(f"{true_name} -> {pred_name}: {count}")
    else:
        lines.append("无错误预测")

    lines += ["", "全部错误样本", "-" * 60]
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
        description="对比 stander.csv（真实标签）与 predictions.csv（预测结果），生成分类评估报告"
    )
    parser.add_argument(
        "--stander", default=DEFAULT_STANDER_PATH,
        help=f"真实标签 CSV 路径，第一列为样本 ID（默认: {DEFAULT_STANDER_PATH}）"
    )
    parser.add_argument(
        "--pred", default=DEFAULT_PRED_PATH,
        help=f"预测结果 CSV 路径，第二列为预测类别（默认: {DEFAULT_PRED_PATH}）"
    )
    parser.add_argument(
        "--class-names", default=DEFAULT_CLASS_NAMES_PATH,
        help=f"类别名称文件路径（默认: {DEFAULT_CLASS_NAMES_PATH}）"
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
    print(" PointMLP 预测结果分析脚本（stander vs predictions）")
    print("=" * 60)
    print(f"  真实标签 CSV : {args.stander}")
    print(f"  预测结果 CSV : {args.pred}")
    print(f"  类别名称文件 : {args.class_names}")
    print(f"  报告输出     : {args.report}")
    print("=" * 60 + "\n")

    # —— 1. 加载类别名称 ——
    class_names = load_class_names(args.class_names)
    print(f"[类别] 共加载 {len(class_names)} 个类别\n")

    # —— 2. 读取并对齐两份 CSV ——
    true_names, pred_names, records = load_data(
        args.stander, args.pred, class_names
    )
    print()

    # —— 3. 计算 OA / mAcc / 逐类报告 ——
    print("[统计] 正在计算评估指标...")
    result = compute_metrics(true_names, pred_names, class_names)

    # —— 4. 错误分析 ——
    confusion_pairs = summarize_confusion(records)

    # —— 5. 打印结果 ——
    print_summary(result, args.stander, args.pred)
    print_per_class(result)
    print_misclassified(records, confusion_pairs)

    # —— 6. 可选：保存完整报告 ——
    if not args.no_save:
        save_report(
            args.report, args.stander, args.pred,
            result, records, confusion_pairs
        )

    print("[完成] 分析流程全部结束 ✓")


if __name__ == "__main__":
    main()
