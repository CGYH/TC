# -*- coding: utf-8 -*-
"""BERT 系列全参数微调。

和 svm_train.py 是同一把尺子：同样的数据切分、同样的 macro-F1 口径、
同样的长尾分桶报告，所以两个数字可以直接比。

为什么不用 transformers 的 Trainer：
    1. 长尾需要按类别加权的损失函数，Trainer 不直接支持，要绕一大圈；
    2. Trainer 每个 epoch 会存完整 checkpoint（含优化器状态），体积是权重的 3 倍，
       而云端磁盘和下载时间都宝贵；
    3. 训练循环本身不到 40 行，自己写反而好读、好改、不受版本 API 变动影响。

用法（云端）：
    python bert_train_and_eval.py macbert
    python bert_train_and_eval.py macbert-large --epochs 3
    python bert_train_and_eval.py zhinao --batch 16
    python bert_train_and_eval.py roberta-large --no-class-weight   # 长尾消融

输出：
    results/bert_{tag}.json          指标 + 配置 + 耗时 + 显存
    results/bert_{tag}_pred_test.jsonl  测试集逐条预测
    models/cls_{tag}/                最佳权重（只存权重，不存优化器状态）
"""
import argparse
import contextlib
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score)
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import sys
from pathlib import Path

# 本文件在阶段子目录里，config.py 在上一级；把项目根加进搜索路径才能 import。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config

# 长尾分桶的边界，和 results/svm_error_analysis.md 里的完全一致，
# 这样"SVM 在 <10 的类上 0.3071"和"BERT 在 <10 的类上多少"可以直接并排看。
BUCKET_EDGES = [1, 10, 30, 100, 300, 10 ** 9]


def amp_ctx(device):
    """混合精度上下文。GPU 上用 bf16，CPU 上什么也不做。

    为什么要单独包一层：验证脚本逻辑时会在 CPU 上跑小样本（--device cpu），
    但正式训练必须走 GPU 的 bf16。把差异收在这一个函数里，主循环里不用到处写 if。
    """
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


class FGM:
    """Fast Gradient Method 对抗训练。

    思想：在词向量上沿梯度方向推一小步，造出一个"让模型最容易分错"的输入，
    再让模型在这个位置上重新学一次。等于告诉它"别只记住这几条样本，
    附近的点也得能分对"。

    代价：每个 step 多一次前向 + 反向，训练时间约 +30%。

    只扰动 embedding 层，不动其他参数——因为输入空间的扰动才对应
    "同义改写、错别字"这类真实风险，扰高层权重没有对应的现实意义。
    """

    def __init__(self, model, eps=1.0):
        self.model = model
        self.eps = eps
        self.backup = {}

    def attack(self):
        for name, param in self.model.named_parameters():
            # 三种架构的 embedding 命名不同（bert.embeddings / modernbert 的 tok_embeddings），
            # 用 'embed' 统一匹配
            if param.requires_grad and "embed" in name and param.grad is not None:
                self.backup[name] = param.data.clone()
                norm = torch.norm(param.grad)
                if norm != 0 and not torch.isnan(norm):
                    param.data.add_(self.eps * param.grad / norm)

    def restore(self):
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.data = self.backup[name]
        self.backup = {}


def load_jsonl(path):
    """读 train/val/test.jsonl。每行一个 {"sentence": ..., "label": ...}。"""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class TextDataset(Dataset):
    """一次性把全部文本 tokenize 好存内存里。

    为什么不放在 __getitem__ 里逐条 tokenize：
        tokenizer 是 CPU 上的纯 Python/Rust 计算，逐条调用会变成训练瓶颈
        （GPU 等 CPU 喂数据）。一次性批量 tokenize 快一个数量级。
    内存代价：1.1 万条 × 256 token × 8 字节 ≈ 22 MB，可以忽略。
    """

    def __init__(self, rows, tokenizer, max_length):
        self.encodings = tokenizer(
            [r["sentence"] for r in rows],
            truncation=True,
            max_length=max_length,
            # 这里故意不加 padding：同一 batch 内补到最长即可，
            # 提前全补到 256 会让短句也白算一遍 Transformer 层。
        )
        self.labels = [int(r["label"]) for r in rows]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.encodings["input_ids"][idx], dtype=torch.long),
            torch.tensor(self.encodings["attention_mask"][idx], dtype=torch.long),
            self.labels[idx],
        )


def make_collate(pad_token_id):
    """自己写 collate，不用 DataCollatorWithPadding。

    collate 的活就是把一个 batch 里长短不一的序列补到同长。
    pad_sequence 干这件事，签名在 torch 各版本里稳定，比依赖 transformers 的实现安全。
    """

    def collate(batch):
        ids = [b[0] for b in batch]
        masks = [b[1] for b in batch]
        labels = torch.tensor([b[2] for b in batch], dtype=torch.long)
        ids = nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=pad_token_id)
        masks = nn.utils.rnn.pad_sequence(masks, batch_first=True, padding_value=0)
        return ids, masks, labels

    return collate


def compute_class_weights(rows, num_labels):
    """按样本数反比给权重：样本越少，单条样本的一次错误罚得越重。

    这就是 SVM 里 class_weight="balanced" 的同一个思想，做到同一套比较口径上。
    样本数为 0 的类用 1 兜底，否则会除零。
    """
    counts = np.zeros(num_labels, dtype=np.float64)
    for r in rows:
        counts[int(r["label"])] += 1
    counts = np.maximum(counts, 1.0)
    weights = len(rows) / (num_labels * counts)
    return torch.tensor(weights, dtype=torch.float32)


def compute_metrics(y_true, y_pred, num_labels):
    """指标口径和 svm_train.py 完全一致，保证两个模型可比。"""
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    per_class_f1 = f1_score(
        y_true, y_pred, average=None,
        labels=list(range(num_labels)), zero_division=0,
    )
    return {
        "macro_f1": float(macro_f1),
        "accuracy": float(acc),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "per_class_f1": [float(x) for x in per_class_f1],
    }


def bucket_report(per_class_f1, train_counts):
    """把 119 个类按"训练样本有多少"分桶，看分数是均匀下降还是某一段塌了。

    macro-F1 一个数字看不出问题在哪。分桶之后才能回答
    "涨的这点是不是全来自头部类、尾部类到底有没有改善"，
    也才能和 SVM 的分桶结果逐行对比。
    """
    report = {}
    for lo, hi in zip(BUCKET_EDGES[:-1], BUCKET_EDGES[1:]):
        idxs = [c for c in range(len(per_class_f1))
                if lo <= train_counts.get(c, 0) < hi]
        if not idxs:
            continue
        vals = [per_class_f1[c] for c in idxs]
        key = f"{lo}-{hi}" if hi < 10 ** 9 else f"{lo}+"
        report[key] = {
            "n_classes": len(idxs),
            "mean_f1": float(np.mean(vals)),
            "zero_f1_classes": int(sum(1 for v in vals if v == 0)),
        }
    return report


@torch.no_grad()
def evaluate(model, loader, device, num_labels):
    """跑一遍验证/测试集，返回指标和逐条预测。"""
    model.eval()
    all_pred, all_true = [], []
    for ids, masks, labels in loader:
        ids, masks = ids.to(device, non_blocking=True), masks.to(device, non_blocking=True)
        with amp_ctx(device):
            logits = model(input_ids=ids, attention_mask=masks).logits
        all_pred.append(logits.float().argmax(dim=-1).cpu().numpy())
        all_true.append(labels.numpy())
    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)
    return compute_metrics(y_true, y_pred, num_labels), y_true, y_pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tag", help="encoder 简称，见 config.encoders")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--no-class-weight", action="store_true",
                        help="关掉长尾加权，做消融用")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                        help="cpu 只用于无卡时自测脚本逻辑，正式训练必须 cuda")
    parser.add_argument("--smoke", type=int, default=0,
                        help="自测模式：只取前 N 条样本、1 epoch、短序列，快速验证整条链路")
    # ---------- 教师优化相关的开关 ----------
    parser.add_argument("--seed", type=int, default=None,
                        help="覆盖 config.seed，用于多 seed 集成实验")
    parser.add_argument("--suffix", default="",
                        help="输出文件名后缀，比如 _fgm，避免多实验互相覆盖")
    parser.add_argument("--fgm", action="store_true",
                        help="FGM 对抗训练：在词向量上加梯度方向的扰动，多一次前向")
    parser.add_argument("--fgm-eps", type=float, default=1.0)
    parser.add_argument("--rdrop", action="store_true",
                        help="R-Drop：同一 batch 前向两次，用 KL 拉近两个输出分布")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="R-Drop 的 KL 项权重")
    parser.add_argument("--label-smoothing", type=float, default=0.0,
                        help="标签平滑系数，常用 0.1；0 表示关闭")
    args = parser.parse_args()

    config = Config()

    # ---------- 0. 环境检查 ----------
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "没有检测到可用 GPU。微调必须在 GPU 上跑——\n"
            "  1) 确认实例已开卡（不是无卡模式）；\n"
            "  2) 跑 python -c \"import torch;print(torch.cuda.is_available())\" 看是否 True；\n"
            "  3) 如果是 False，多半是 torch 的 CUDA 版本和驱动不匹配。\n"
            "只是想验证脚本逻辑的话加 --device cpu --smoke 200。"
        )

    device = torch.device(args.device)
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        print(f"GPU: {gpu_name}  {gpu_mem:.0f} GB  torch {torch.__version__}  cuda {torch.version.cuda}")
    else:
        gpu_name = "cpu"
        print(f"[自测模式] 在 CPU 上跑，torch {torch.__version__}")

    # ---------- 1. 解析参数 ----------
    if args.tag not in config.encoders.values():
        raise SystemExit(f"未知 tag: {args.tag}\n可选: {list(config.encoders.values())}")

    model_dir_name = [k for k, v in config.encoders.items() if v == args.tag][0]
    model_dir = config.pretrained_dir / model_dir_name
    if not model_dir.exists():
        repo = config.encoder_repos[model_dir_name]
        raise SystemExit(
            f"模型目录不存在: {model_dir}\n"
            f"先在云端下载: HF_ENDPOINT=https://hf-mirror.com "
            f"hf download {repo} --local-dir {model_dir}"
        )

    epochs = args.epochs or config.bert_epochs
    batch_size = args.batch or config.bert_batch_size
    lr = args.lr or config.bert_lr
    max_length = args.max_length or config.max_length
    use_class_weight = config.bert_use_class_weight and not args.no_class_weight

    # ---------- 2. 随机种子 ----------
    # 全参数微调每个 batch 都有随机性，不固定种子两次跑会差零点几个点，
    # 那样就分不清是参数起作用还是噪声。
    seed = args.seed if args.seed is not None else config.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # ---------- 3. 数据 ----------
    rows_train = load_jsonl(config.train_datapath)
    rows_val = load_jsonl(config.val_datapath)
    rows_test = load_jsonl(config.test_datapath)
    print(f"训练 {len(rows_train)} / 验证 {len(rows_val)} / 测试 {len(rows_test)}")

    if args.smoke:
        # 自测模式：砍到几百条、1 轮、短序列，只为验证"读数据→tokenize→前向→
        # 反向→评估→存盘"这条链路不断，不追求任何指标。CPU 上几分钟能跑完。
        #
        # 必须先打乱再截断：train.jsonl 是按 label 排序的，直接取前 N 条只会拿到
        # 一两个类（实测前 200 条全是 label 95 和 11），分桶表会退化成两行，
        # 指标也就完全失真——那种数字看着像结论，其实什么也不是。
        n = args.smoke
        rng = random.Random(config.seed)
        rows_train = rng.sample(rows_train, min(n, len(rows_train)))
        rows_val = rng.sample(rows_val, min(max(16, n // 2), len(rows_val)))
        rows_test = rng.sample(rows_test, min(max(16, n // 2), len(rows_test)))
        epochs = 1
        max_length = min(max_length, 64)
        print(f"[自测] 随机抽样为 训练 {len(rows_train)} / 验证 {len(rows_val)} / "
              f"测试 {len(rows_test)}，1 epoch，max_len {max_length}")

    print(f"加载 tokenizer 和模型: {model_dir_name}")
    t_load = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, num_labels=config.num_labels,
    ).to(device)
    n_param = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"加载完成 {time.time() - t_load:.1f}s  参数 {n_param:.0f}M")

    collate = make_collate(tokenizer.pad_token_id)
    ds_train = TextDataset(rows_train, tokenizer, max_length)
    ds_val = TextDataset(rows_val, tokenizer, max_length)
    ds_test = TextDataset(rows_test, tokenizer, max_length)

    # 训练集打乱；验证/测试不打乱，保证每次评估顺序一致
    num_workers = 0 if args.smoke else 2
    pin = device.type == "cuda"
    loader_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True,
                              collate_fn=collate, num_workers=num_workers,
                              pin_memory=pin, drop_last=False)
    loader_val = DataLoader(ds_val, batch_size=batch_size * 2, shuffle=False,
                            collate_fn=collate, num_workers=num_workers,
                            pin_memory=pin)
    loader_test = DataLoader(ds_test, batch_size=batch_size * 2, shuffle=False,
                             collate_fn=collate, num_workers=num_workers,
                             pin_memory=pin)

    # ---------- 4. 损失函数 ----------
    # label_smoothing：把目标从 1.0 软化成 1-ε，逼模型不要对单一样本过度自信。
    # 长尾场景下它能缓和"头部类被过度拟合"，代价是收敛稍慢。
    ls = args.label_smoothing
    if use_class_weight:
        weights = compute_class_weights(rows_train, config.num_labels).to(device)
        loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=ls)
        print(f"长尾加权: 开（权重范围 {weights.min():.2f} ~ {weights.max():.2f}）")
    else:
        loss_fn = nn.CrossEntropyLoss(label_smoothing=ls)
        print("长尾加权: 关")
    print(f"label_smoothing: {ls}   FGM: {'开 eps=' + str(args.fgm_eps) if args.fgm else '关'}   "
          f"R-Drop: {'开 alpha=' + str(args.alpha) if args.rdrop else '关'}   seed: {seed}")

    fgm = FGM(model, args.fgm_eps) if args.fgm else None

    # ---------- 5. 优化器与学习率调度 ----------
    # 只对需要梯度的参数建优化器，省一点显存和开销
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr, weight_decay=config.bert_weight_decay,
    )
    steps_per_epoch = len(loader_train) // config.bert_grad_accum
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(total_steps * config.bert_warmup_ratio))

    def lr_lambda(step):
        """线性升温 + 线性衰减。自己写，不依赖 transformers 的 scheduler。"""
        if step < warmup_steps:
            return step / warmup_steps
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    print(f"\n开始训练: {epochs} epoch, batch {batch_size}, lr {lr}, "
          f"max_len {max_length}, {steps_per_epoch} 步/epoch, 预热 {warmup_steps} 步")

    # ---------- 6. 训练循环 ----------
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    best_f1 = -1.0
    best_epoch = 0
    bad_epochs = 0
    history = []
    t_train = time.time()
    sfx = args.suffix
    best_dir = config.finetuned_dir / (
        f"cls_{args.tag}_smoke" if args.smoke else f"cls_{args.tag}{sfx}"
    )

    for epoch in range(1, epochs + 1):
        model.train()
        t_epoch = time.time()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for step, (ids, masks, labels) in enumerate(loader_train, start=1):
            ids = ids.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # bf16 混合精度：前向和反向用 bf16，主权重仍是 fp32。
            # 40 系卡原生支持 bf16，不需要 GradScaler（bf16 动态范围够大不会下溢）。
            # 这里必须走 amp_ctx 而不是硬写 autocast("cuda")：
            # 在 CPU 上 torch 会发 "CUDA is not available, Disabling autocast" 警告。
            if args.rdrop:
                # R-Drop：同一个 batch 前向两次，dropout 掩码不同，得到两个分布。
                # 除了各自的交叉熵，再加一项「两个分布别差太远」的对称 KL 惩罚。
                # 效果相当于给模型加正则，抑制它对单条样本的过拟合。
                with amp_ctx(device):
                    logits1 = model(input_ids=ids, attention_mask=masks).logits
                    logits2 = model(input_ids=ids, attention_mask=masks).logits
                    ce = (loss_fn(logits1, labels) + loss_fn(logits2, labels)) / 2
                    kl = (F.kl_div(F.log_softmax(logits1, -1), F.softmax(logits2, -1),
                                   reduction="batchmean")
                          + F.kl_div(F.log_softmax(logits2, -1), F.softmax(logits1, -1),
                                     reduction="batchmean")) / 2
                    loss = (ce + args.alpha * kl) / config.bert_grad_accum
                loss.backward()
            else:
                with amp_ctx(device):
                    logits = model(input_ids=ids, attention_mask=masks).logits
                    loss = loss_fn(logits, labels)
                    loss = loss / config.bert_grad_accum
                loss.backward()

            if fgm is not None:
                # 在同一 batch 上追加一次对抗前向：先沿梯度方向扰动词向量，
                # 再让模型在扰动后的输入上重新学一遍，然后还原
                fgm.attack()
                with amp_ctx(device):
                    logits_adv = model(input_ids=ids, attention_mask=masks).logits
                    loss_adv = loss_fn(logits_adv, labels) / config.bert_grad_accum
                loss_adv.backward()
                fgm.restore()

            if step % config.bert_grad_accum == 0:
                # 梯度裁剪：防止个别 batch 梯度爆炸把前面的训练毁掉
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            running_loss += loss.item() * config.bert_grad_accum

            if step % 50 == 0 or step == len(loader_train):
                done = epoch - 1 + step / len(loader_train)
                elapsed = time.time() - t_train
                eta = elapsed / done * (epochs - done)
                print(f"  epoch {epoch} step {step}/{len(loader_train)}  "
                      f"loss {running_loss / step:.4f}  "
                      f"已用 {elapsed / 60:.1f}min  剩余约 {eta / 60:.1f}min",
                      flush=True)

        # 每个 epoch 结束在验证集上测一次
        metrics_val, _, _ = evaluate(model, loader_val, device, config.num_labels)
        dt = time.time() - t_epoch
        print(f"[epoch {epoch}] val macro-F1={metrics_val['macro_f1']:.4f}  "
              f"acc={metrics_val['accuracy']:.4f}  用时 {dt:.0f}s", flush=True)

        history.append({
            "epoch": epoch,
            "train_loss": running_loss / len(loader_train),
            **{f"val_{k}": v for k, v in metrics_val.items() if k != "per_class_f1"},
        })

        # 早停：只用 macro-F1 判断，不看 accuracy。
        # 长尾场景下 accuracy 会被头部大类刷高，用它早停等于鼓励模型忽略尾部。
        if metrics_val["macro_f1"] > best_f1:
            best_f1 = metrics_val["macro_f1"]
            best_epoch = epoch
            bad_epochs = 0
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            print(f"  -> 新的最佳，权重存到 {best_dir}")
        else:
            bad_epochs += 1
            print(f"  -> 没超过最佳 {best_f1:.4f}，连续 {bad_epochs} 轮无改善")
            if bad_epochs >= config.bert_patience:
                print(f"  连续 {config.bert_patience} 轮无改善，提前停止")
                break

    train_seconds = time.time() - t_train
    peak_mem = (torch.cuda.max_memory_allocated() / 1024 ** 3
                if device.type == "cuda" else 0.0)

    # ---------- 7. 用最佳权重做最终评估 ----------
    print(f"\n训练结束，总耗时 {train_seconds / 60:.1f} 分钟，"
          f"显存峰值 {peak_mem:.1f} GB，最佳 epoch {best_epoch}（val macro-F1 {best_f1:.4f}）")

    model = AutoModelForSequenceClassification.from_pretrained(
        best_dir, num_labels=config.num_labels,
    ).to(device)

    metrics_val, _, _ = evaluate(model, loader_val, device, config.num_labels)
    metrics_test, y_true, y_pred = evaluate(model, loader_test, device, config.num_labels)
    print(f"[val ] macro-F1={metrics_val['macro_f1']:.4f}  acc={metrics_val['accuracy']:.4f}")
    print(f"[test] macro-F1={metrics_test['macro_f1']:.4f}  acc={metrics_test['accuracy']:.4f}")

    # ---------- 8. 长尾分桶 ----------
    train_counts = {}
    for r in rows_train:
        c = int(r["label"])
        train_counts[c] = train_counts.get(c, 0) + 1

    buckets = bucket_report(metrics_test["per_class_f1"], train_counts)
    print("\n测试集按训练样本数分桶：")
    print(f"  {'桶':<10}{'类数':<8}{'平均F1':<10}{'F1=0 的类'}")
    for key, v in buckets.items():
        print(f"  {key:<10}{v['n_classes']:<8}{v['mean_f1']:<10.4f}{v['zero_f1_classes']}")

    worst = sorted(train_counts.items(), key=lambda kv: kv[1])[:10]
    print("\n样本最少的 10 个类：")
    print(f"  {'类别':<8}{'训练样本':<10}{'F1'}")
    for label, cnt in worst:
        print(f"  {label:<8}{cnt:<10}{metrics_test['per_class_f1'][label]:.4f}")

    # ---------- 9. 落盘 ----------
    config.bert_result_dir.mkdir(parents=True, exist_ok=True)

    record = {
        "model": model_dir_name,
        "tag": args.tag,
        "repo": config.encoder_repos[model_dir_name],
        "seed": config.seed,
        "params_m": round(n_param, 1),
        "config": {
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "max_length": max_length,
            "class_weight": use_class_weight,
            "weight_decay": config.bert_weight_decay,
            "warmup_ratio": config.bert_warmup_ratio,
            "seed": seed,
            "fgm": args.fgm,
            "fgm_eps": args.fgm_eps if args.fgm else None,
            "rdrop": args.rdrop,
            "rdrop_alpha": args.alpha if args.rdrop else None,
            "label_smoothing": ls,
        },
        "train_size": len(rows_train),
        "val_size": len(rows_val),
        "test_size": len(rows_test),
        "best_epoch": best_epoch,
        "stopped_early": bad_epochs >= config.bert_patience,
        "train_minutes": round(train_seconds / 60, 1),
        "peak_gpu_mem_gb": round(peak_mem, 2),
        "gpu": gpu_name,
        "history": history,
        "val": {k: v for k, v in metrics_val.items() if k != "per_class_f1"},
        "test": metrics_test,
        "test_buckets": buckets,
        "train_per_class_count": {str(k): int(v) for k, v in sorted(train_counts.items())},
    }
    metrics_path = config.bert_result_dir / f"bert_{args.tag}{sfx}.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1)

    pred_path = config.bert_result_dir / f"bert_{args.tag}{sfx}_pred_test.jsonl"
    with open(pred_path, "w", encoding="utf-8") as f:
        for i, (t, p) in enumerate(zip(y_true, y_pred)):
            f.write(json.dumps({"i": i, "true": int(t), "pred": int(p)},
                               ensure_ascii=False) + "\n")

    print(f"\n已保存：{metrics_path.name} / {pred_path.name} / 权重 {best_dir.name}/")


if __name__ == '__main__':
    main()
