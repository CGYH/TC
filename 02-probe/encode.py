# -*- coding: utf-8 -*-
"""把文本编码成向量，存成 .npy，供后续各种分类器反复使用。

这一步是整个流程里唯一耗算力的环节（要让每条文本穿过 12-22 层 Transformer），
所以只做一次，结果落盘。

用哪个模型的哪一层：
    取最后一层的第一个 token（[CLS]）的向量。
    [CLS] 是 BERT 专门用来"代表整句"的位置，预训练时被训练成句级语义的汇总。
    这也是 TMF 的 03-bert/bert_model.py 里推荐的做法（last_hidden_state[:, 0]）。

用法：
    python encode.py macbert      # 编码 MacBERT
    python encode.py zhinao       # 编码 Zhinao
"""
import json
import sys
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from pathlib import Path

# 本文件在阶段子目录里，config.py 在上一级；把项目根加进搜索路径才能 import。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config

config = Config()

# 有 GPU 就用 GPU：编码是纯前向，4090 比 CPU 快两个数量级
# （CPU 实测 3 条/秒，GPU 上能到几百条/秒，14732 条从 82 分钟降到 1 分钟）
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type != "cuda":
    # 只有跑 CPU 时才需要限制线程，否则整台机器点什么都卡
    torch.set_num_threads(config.num_threads)


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


@torch.no_grad()
def encode_split(model, tokenizer, rows, max_length, batch_size):
    """把一个 split 的所有文本编码成 (N, hidden) 的矩阵。

    @torch.no_grad()：只做前向，不记录梯度。
        省内存（不用存中间激活的反向图），也更快。
        这一步不需要训练，所以必须加上。
    """
    feats = []
    total = len(rows)
    t0 = time.time()

    for start in range(0, total, batch_size):
        batch = rows[start:start + batch_size]
        texts = [r["sentence"] for r in batch]

        # padding=True：一个 batch 里短句补到和最长的一样长
        # truncation=True：超过 max_length 的截断
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        # 输入张量必须和模型在同一设备上，否则会报 Expected all tensors to be on the same device
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        out = model(**enc)
        # last_hidden_state 形状是 (batch, 序列长度, 隐藏维度)
        # 取 [:, 0, :] 就是每个样本第一个 token（[CLS]）的向量
        cls = out.last_hidden_state[:, 0, :].cpu().numpy()
        feats.append(cls)

        done = min(start + batch_size, total)
        if done % (batch_size * 20) == 0 or done == total:
            speed = done / max(1e-6, time.time() - t0)
            eta = (total - done) / max(1e-6, speed)
            print(f"    {done}/{total}  {speed:.0f} 条/秒  剩余约 {eta:.0f}s", flush=True)

    return np.vstack(feats)


def main(tag):
    """tag 是简称（macbert / zhinao），用来找模型目录和命名输出文件。"""
    model_dir = config.pretrained_dir / [k for k, v in config.encoders.items() if v == tag][0]

    print(f"=== 编码 {tag} ===")
    print(f"模型目录: {model_dir}")

    t_start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModel.from_pretrained(model_dir).to(DEVICE)
    model.eval()
    n_param = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"模型加载完成: {n_param:.0f}M 参数, 词表 {len(tokenizer)}  设备 {DEVICE}")

    # GPU 上 batch 可以开大：显存够，而且大 batch 能把 GPU 吃满
    batch_size = config.encode_batch_size * 4 if DEVICE.type == "cuda" else config.encode_batch_size
    print(f"截断长度: {config.max_length} token   batch: {batch_size}")

    config.feature_dir.mkdir(parents=True, exist_ok=True)

    splits = [
        ("train", config.train_datapath),
        ("val", config.val_datapath),
        ("test", config.test_datapath),
    ]
    for split, path in splits:
        rows = load_jsonl(path)
        print(f"\n  [{split}] {len(rows)} 条")
        X = encode_split(model, tokenizer, rows, config.max_length, batch_size)
        out_path = config.feature_dir / f"{tag}_{split}.npy"
        np.save(out_path, X)
        print(f"  [{split}] 完成  shape={X.shape}  "
              f"均值={X.mean():.4f}  标准差={X.std():.4f}  -> {out_path.name}",
              flush=True)

    print(f"\n总耗时 {time.time() - t_start:.0f}s")
    print("完成。向量已存到", config.feature_dir)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("用法: python encode.py macbert|zhinao")
        sys.exit(1)
    main(sys.argv[1])
