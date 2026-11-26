# -*- coding: utf-8 -*-
"""数据切分：从官方 train/dev 切出本项目的 train/val/test。

为什么不用官方 test：
    CLUE 的 test.jsonl 没有标签（全是 -1），答案在官方服务器上。
    本项目不打榜，所以拿不到答案，test 用不了。

切分方案：
    train 90%  -> 训练
    train 10%  -> 验证（只用于早停，不参与报分）
    官方 dev    -> 测试（报分用）

为什么测试集用官方 dev 而不是从 train 里切：
    dev 里 119 个类全都有样本，是唯一能完整覆盖 119 类的数据。
    如果从 train 里切 20% 当 test，那些只有 1-3 条样本的类会切不出来。

不用 sklearn 的 train_test_split(stratify=...)：
    它有 1 条样本的类会直接报错（没法分到两边）。
    这里手写分层，样本数 <2 的类整类留在训练集。
"""
import json
import random
from collections import defaultdict

import sys
from pathlib import Path

# 本文件在阶段子目录里，config.py 在上一级；把项目根加进搜索路径才能 import。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config

config = Config()
random.seed(config.seed)


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_jsonl(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def split_train_val(rows, val_ratio=0.10):
    """按类别分层，从训练集里切出验证集。

    每个类内部打乱后按比例切；样本数 <2 的类整类留在训练集
    （只有 1 条样本，切走就训练不了了）。
    """
    groups = defaultdict(list)
    for r in rows:
        groups[r["label"]].append(r)

    train, val = [], []
    too_small = []
    for label, items in groups.items():
        random.shuffle(items)
        n = len(items)
        if n < 2:
            train.extend(items)
            too_small.append(label)
            continue
        n_val = max(1, round(n * val_ratio))
        n_val = min(n_val, n - 1)          # 至少给训练集留 1 条
        val.extend(items[:n_val])
        train.extend(items[n_val:])

    return train, val, too_small


if __name__ == '__main__':
    # ---------- 1. 读官方数据 ----------
    train_all = load_jsonl(config.raw_dir / "train.jsonl")
    dev_all = load_jsonl(config.raw_dir / "dev.jsonl")

    labels = set(r["label"] for r in train_all)
    print(f"官方 train {len(train_all)} 条 / {len(labels)} 类")
    print(f"官方 dev   {len(dev_all)} 条 / {len(set(r['label'] for r in dev_all))} 类")

    # ---------- 2. 切分 ----------
    train, val, too_small = split_train_val(train_all, config.val_ratio)
    test = dev_all          # 官方 dev 整体当测试集

    # ---------- 3. 落盘 ----------
    save_jsonl(train, config.split_dir / "train.jsonl")
    save_jsonl(val, config.split_dir / "val.jsonl")
    save_jsonl(test, config.split_dir / "test.jsonl")

    # ---------- 4. 体检 ----------
    def stat(rows, name):
        c = defaultdict(int)
        for r in rows:
            c[r["label"]] += 1
        sizes = sorted(c.values())
        missing = sorted(set(range(config.num_labels)) - set(c))
        print(f"  {name:<6} {len(rows):>6} 条  类别 {len(c):>3}/119  "
              f"每类 最少{min(sizes):>2} 中位{sizes[len(sizes)//2]:>4} 最多{max(sizes):>5}  "
              f"缺失 {len(missing)} 个类")
        return missing

    print("\n=== 切分结果 ===")
    stat(train, "train")
    m_val = stat(val, "val")
    m_test = stat(test, "test")

    if too_small:
        print(f"\n样本 <2 条、整类留在训练集的类: {too_small}")
    if m_val:
        print(f"验证集缺失的类（样本太少切不出来）: {m_val}")
    if m_test:
        print(f"⚠️ 测试集缺失的类: {m_test}")
    else:
        print("\n测试集覆盖全部 119 类 ✓")

    # ---------- 5. 存统计 ----------
    stats = {
        "num_labels": config.num_labels,
        "seed": config.seed,
        "val_ratio": config.val_ratio,
        "sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "test_missing_labels": m_test,
        "val_missing_labels": m_val,
        "note": "test 来自官方 dev 全量；val 从官方 train 切 10%；官方 test 无标签未使用",
    }
    with open(config.split_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)

    print(f"\n已写入 {config.split_dir}")
