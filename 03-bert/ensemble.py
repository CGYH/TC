# -*- coding: utf-8 -*-
"""把多个模型的测试集预测投票集成。

背景
----
单个模型的结果有随机性：同一个配置换种子重跑，macro-F1 会差 0.5～1 个点。
所以"某个模型比另一个高 0.3 点"很可能只是种子运气，不是真实差距。

集成能同时干两件事：
1. **提高成绩**：多个模型的错误不完全重合，投票能纠掉一部分。
2. **验证稳定性**：如果三个 seed 的集成明显高于单个，说明单个成绩里含相当多噪声。

输入
----
若干 `*_pred_test.jsonl`，每行 `{"i": 序号, "true": 真标签, "pred": 预测标签}`。
要求所有文件的 `i` 与 `true` 完全一致（同一份测试集），否则直接报错——
按行号硬凑会把不同样本的预测混在一起。

用法
----
    python ensemble.py result/bert_roberta-large_rdrop_pred_test.jsonl \
                        result/bert_roberta-large_rdrop_s2026_pred_test.jsonl \
                        result/bert_roberta-large_rdrop_s7_pred_test.jsonl \
                        --name roberta-large_rdrop_seed3
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

# 本文件在阶段子目录里，config.py 在上一级；把项目根加进搜索路径才能 import.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config
from collections import Counter

import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

NUM_LABELS = 119
BUCKET_EDGES = [1, 10, 30, 100, 300, 10 ** 9]


def load_prediction(path):
    """读一份预测文件，返回 (序号列表, 真标签数组, 预测数组)。"""
    indices, truths, preds = [], [], []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            indices.append(int(row["i"]))
            truths.append(int(row["true"]))
            preds.append(int(row["pred"]))
    return indices, np.array(truths), np.array(preds)


def compute_metrics(y_true, y_pred):
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class_f1": [float(v) for v in f1_score(
            y_true, y_pred, average=None,
            labels=list(range(NUM_LABELS)), zero_division=0)],
    }


def bucket_report(per_class_f1, train_counts):
    report = {}
    for low, high in zip(BUCKET_EDGES[:-1], BUCKET_EDGES[1:]):
        members = [c for c in range(len(per_class_f1))
                   if low <= train_counts.get(c, 0) < high]
        if not members:
            continue
        values = [per_class_f1[c] for c in members]
        key = f"{low}-{high}" if high < 10 ** 9 else f"{low}+"
        report[key] = {
            "n_classes": len(members),
            "mean_f1": float(np.mean(values)),
            "zero_f1_classes": int(sum(1 for v in values if v == 0)),
        }
    return report


def majority_vote(prediction_matrix):
    """对每个样本，取所有模型预测里的众数。

    平票时用 `Counter.most_common` 的稳定顺序取第一个——因为输入顺序固定
    （成员按命令行给出），所以结果可复现，不会每次跑出不同答案。
    """
    voted = []
    for row in prediction_matrix:
        counts = Counter(int(v) for v in row)
        voted.append(counts.most_common(1)[0][0])
    return np.array(voted)


def split_val_macro_f1(member_path):
    """从成员文件名推出它对应的 metrics json，读出它的 val macro-F1。

    没有这个文件就返回 None——加权投票需要它，缺失时退回等权。
    """
    directory = os.path.dirname(member_path)
    base = os.path.basename(member_path).replace("_pred_test.jsonl", ".json")
    metrics_path = os.path.join(directory, base)
    if not os.path.exists(metrics_path):
        return None
    with open(metrics_path, encoding="utf-8") as handle:
        record = json.load(handle)
    return float(record.get("val", {}).get("macro_f1", 0.0)) or None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("members", nargs="+", help="若干 *_pred_test.jsonl")
    parser.add_argument("--name", required=True, help="输出文件名后缀")
    parser.add_argument("--weighted", action="store_true",
                        help="按成员 val macro-F1 加权投票，默认等权")
    args = parser.parse_args()

    if len(args.members) < 2:
        raise SystemExit("至少要两个成员才有集成的意义")

    # ---------- 读并对齐 ----------
    loaded = []
    for path in args.members:
        indices, truths, preds = load_prediction(path)
        loaded.append((path, indices, truths, preds))
        print(f"  {os.path.basename(path):55s} {len(indices)} 条")

    reference_indices = loaded[0][1]
    reference_truths = loaded[0][2]
    for path, indices, truths, _ in loaded[1:]:
        if indices != reference_indices:
            raise SystemExit(f"序号不一致，拒绝集成: {path}")
        if not np.array_equal(truths, reference_truths):
            raise SystemExit(f"真标签不一致，说明不是同一份测试集: {path}")

    print(f"\n全部 {len(reference_indices)} 条，序号与真标签一致，可以投票")

    # ---------- 成员单独成绩 ----------
    member_rows = []
    for path, _, truths, preds in loaded:
        metrics = compute_metrics(truths, preds)
        member_rows.append({
            "file": os.path.basename(path),
            "macro_f1": metrics["macro_f1"],
            "accuracy": metrics["accuracy"],
        })
        print(f"  单独  {os.path.basename(path):55s} macro-F1 {metrics['macro_f1']:.4f}  "
              f"acc {metrics['accuracy']:.4f}")

    # ---------- 投票 ----------
    prediction_matrix = np.stack([preds for _, _, _, preds in loaded], axis=1)

    if args.weighted:
        weights = [split_val_macro_f1(p) for p, _, _, _ in loaded]
        if any(w is None for w in weights):
            print("\n[warn] 有成员缺少 metrics json，退回等权投票")
            ensemble_pred = majority_vote(prediction_matrix)
        else:
            total = sum(weights)
            weighted = []
            for row in prediction_matrix:
                score = Counter()
                for value, weight in zip(row, weights):
                    score[int(value)] += weight
                weighted.append(score.most_common(1)[0][0])
            ensemble_pred = np.array(weighted)
            print(f"\n按 val macro-F1 加权投票，权重 {[round(w, 4) for w in weights]}")
    else:
        ensemble_pred = majority_vote(prediction_matrix)
        print("\n等权多数投票")

    metrics_ensemble = compute_metrics(reference_truths, ensemble_pred)
    best_single = max(m["macro_f1"] for m in member_rows)
    print(f"\n集成  macro-F1 {metrics_ensemble['macro_f1']:.4f}  "
          f"acc {metrics_ensemble['accuracy']:.4f}")
    print(f"最好单个 macro-F1 {best_single:.4f}  "
          f"→ 集成 {(metrics_ensemble['macro_f1'] - best_single) * 100:+.2f} 点")

    # ---------- 分桶 ----------
    config = Config()
    train_path = config.train_datapath
    train_counts = {}
    with open(train_path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                label = int(json.loads(line)["label"])
                train_counts[label] = train_counts.get(label, 0) + 1
    buckets = bucket_report(metrics_ensemble["per_class_f1"], train_counts)

    # ---------- 落盘 ----------
    # 输出到本阶段的 result/，不再自己拼 "results" 目录
    config.bert_result_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "name": args.name,
        "members": member_rows,
        "weighted": args.weighted,
        "ensemble": {key: value for key, value in metrics_ensemble.items()
                     if key != "per_class_f1"},
        "best_single_macro_f1": best_single,
        "gain_over_best_single": round(metrics_ensemble["macro_f1"] - best_single, 4),
        "test_buckets": buckets,
        "num_samples": len(reference_indices),
    }
    out_path = config.bert_result_dir / f"ensemble_{args.name}.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=1)
    print(f"\n已保存 {out_path}")


if __name__ == "__main__":
    main()
