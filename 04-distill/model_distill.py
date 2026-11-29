# -*- coding: utf-8 -*-
"""知识蒸馏：roberta-large 教师 → BiLSTM 轻量学生。

设计要点
--------
1. **复用教师的分词器**。学生不自己维护词表，直接用 BERT 的 21128 词表，
   这样同一条文本在教师和学生眼里是同一个 id 序列，蒸馏才好对齐。

2. **先算教师的软标签，再训学生**。教师只前向一遍，把 14732×119 的 logits
   存下来（约 7 MB），之后学生训练全程读缓存——省掉每步跑教师的时间。

3. **软标签比硬标签信息多**。硬标签只说"这条是外卖"，软标签还说
   "这条 82% 像外卖、12% 像团购"——后者的类别间关系是学生真正要学的。

4. **温度 T 的作用**：把教师的分布"软化"。T 越大，小概率类被抬得越高，
   类别间关系越明显。T=1 时软标签趋近 one-hot，蒸馏就退化成直接学硬标签。

5. **量化对比**：训练完分别测 fp32 / fp16 / int8 的权重体积和推理耗时，
   给出"精度换内存"的实际账。

用法
----
    python model_distill.py --teacher roberta-large --epochs 10
    python model_distill.py --teacher roberta-large --epochs 10 --suffix _t4 --temperature 4
"""
import argparse
import json
import os
import random
import time

import sys
from pathlib import Path

# 本文件在阶段子目录里，config.py 在上一级；把项目根加进搜索路径才能 import。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

# ---------------------------------------------------------------------------
# 数据和模型
# ---------------------------------------------------------------------------


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class TextDataset(Dataset):
    """把文本 tokenize 成 id 序列，和教师用的是同一个分词器。"""

    def __init__(self, rows, tokenizer, max_length):
        self.enc = tokenizer(
            [r["sentence"] for r in rows],
            truncation=True,
            max_length=max_length,
        )
        self.labels = [int(r["label"]) for r in rows]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        # 第四个返回值是**样本在原始列表里的下标**。必须带上它：
        # 学生训练要打乱顺序，而教师软标签是按原顺序算出来的，
        # 只有拿到真实下标才能把 batch 和软标签对上，否则等于随机配对。
        return (
            torch.tensor(self.enc["input_ids"][i], dtype=torch.long),
            torch.tensor(self.enc["attention_mask"][i], dtype=torch.long),
            self.labels[i],
            i,
        )


def make_collate(pad_id):
    def collate(batch):
        ids = [b[0] for b in batch]
        masks = [b[1] for b in batch]
        labels = torch.tensor([b[2] for b in batch], dtype=torch.long)
        idx = torch.tensor([b[3] for b in batch], dtype=torch.long)
        ids = nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=pad_id)
        masks = nn.utils.rnn.pad_sequence(masks, batch_first=True, padding_value=0)
        return ids, masks, labels, idx

    return collate


class BiLSTMClassifier(nn.Module):
    """轻量学生：词嵌入 → 双向 LSTM → 注意力池化 → 线性分类。

    为什么用 BiLSTM 而不是小 Transformer：
        LSTM 的参数量主要花在"记忆门"上，对短文本够用，而且没有注意力矩阵的
        O(L²) 开销，序列长度 256 时推理更快、显存更省。
    """

    def __init__(self, vocab_size, num_labels, embed_dim=256, hidden=512,
                 num_layers=2, dropout=0.3, pad_id=0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.lstm = nn.LSTM(
            embed_dim, hidden, num_layers=num_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn = nn.Linear(hidden * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden * 2, num_labels)

    def forward(self, input_ids, attention_mask):
        x = self.embed(input_ids)
        out, _ = self.lstm(x)                       # (B, L, 2H)

        # 注意力池化：让模型自己决定哪些位置对分类重要，
        # 比直接取最后一个隐状态更稳（LSTM 末尾会漂移）
        scores = self.attn(out).squeeze(-1)         # (B, L)
        # 用当前 dtype 能表示的最小值，而不是写死 -1e9：
        # fp16 的上限只有 65504，-1e9 转 Half 会溢出报错。
        neg_inf = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(attention_mask == 0, neg_inf)
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)
        pooled = (out * weights).sum(dim=1)         # (B, 2H)

        return self.classifier(self.dropout(pooled))


# ---------------------------------------------------------------------------
# 教师软标签
# ---------------------------------------------------------------------------


@torch.no_grad()
def teacher_logits(teacher, loader, device):
    """教师前向一遍，收集全部 logits。学生训练时直接读这份缓存。

    这个 loader 必须是 shuffle=False 的，这样返回的 logits 第 i 行
    就是训练集第 i 条的软标签，和 Dataset 的原始下标一一对应。
    """
    teacher.eval()
    outs = []
    for ids, masks, _, _ in loader:
        ids, masks = ids.to(device), masks.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = teacher(input_ids=ids, attention_mask=masks).logits
        outs.append(logits.float().cpu())
    return torch.cat(outs, dim=0)


# ---------------------------------------------------------------------------
# 评估
# ---------------------------------------------------------------------------


def compute_metrics(y_true, y_pred, num_labels):
    from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                                 recall_score)
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class_f1": [float(x) for x in f1_score(
            y_true, y_pred, average=None,
            labels=list(range(num_labels)), zero_division=0)],
    }


BUCKET_EDGES = [1, 10, 30, 100, 300, 10 ** 9]


def bucket_report(per_class_f1, train_counts):
    out = {}
    for lo, hi in zip(BUCKET_EDGES[:-1], BUCKET_EDGES[1:]):
        idxs = [c for c in range(len(per_class_f1)) if lo <= train_counts.get(c, 0) < hi]
        if not idxs:
            continue
        vals = [per_class_f1[c] for c in idxs]
        key = f"{lo}-{hi}" if hi < 10 ** 9 else f"{lo}+"
        out[key] = {"n_classes": len(idxs), "mean_f1": float(np.mean(vals)),
                    "zero_f1_classes": int(sum(1 for v in vals if v == 0))}
    return out


@torch.no_grad()
def evaluate(model, loader, device, num_labels):
    model.eval()
    preds, trues = [], []
    for ids, masks, labels, _ in loader:
        ids, masks = ids.to(device), masks.to(device)
        logits = model(input_ids=ids, attention_mask=masks)
        preds.append(logits.argmax(-1).cpu().numpy())
        trues.append(labels.numpy())
    y_pred, y_true = np.concatenate(preds), np.concatenate(trues)
    return compute_metrics(y_true, y_pred, num_labels), y_true, y_pred


# ---------------------------------------------------------------------------
# 量化对比
# ---------------------------------------------------------------------------


def measure_quantized(model, loader, device, num_labels):
    """测三种精度下的权重体积和推理耗时。

    fp16：权重减半，几乎所有 GPU 都支持
    int8：权重量化到 1 字节，需要 torch.ao 的动态量化，只支持 CPU
    这三档给出的是"精度换内存"的实际账，不是理论值。
    """
    results = {}

    # fp32 基准
    t_fp32 = time.time()
    metrics_fp32, _, _ = evaluate(model, loader, device, num_labels)
    results["fp32"] = {
        "macro_f1": metrics_fp32["macro_f1"], "accuracy": metrics_fp32["accuracy"],
        "weight_mb": sum(p.numel() * p.element_size() for p in model.parameters()) / 1024 ** 2,
        "infer_sec": time.time() - t_fp32,
    }

    # fp16
    try:
        model_fp16 = type(model)(**model._init_kwargs).to(device).half()
        model_fp16.load_state_dict({k: v.half() for k, v in model.state_dict().items()})
        model_fp16.eval()
        t_fp16 = time.time()
        preds_fp16, trues_fp16 = [], []
        with torch.no_grad():
            for ids, masks, labels, _ in loader:
                ids, masks = ids.to(device), masks.to(device)
                logits_fp16 = model_fp16(input_ids=ids, attention_mask=masks)
                preds_fp16.append(logits_fp16.float().argmax(-1).cpu().numpy())
                trues_fp16.append(labels.numpy())
        metrics_fp16 = compute_metrics(np.concatenate(trues_fp16), np.concatenate(preds_fp16), num_labels)
        results["fp16"] = {
            "macro_f1": metrics_fp16["macro_f1"], "accuracy": metrics_fp16["accuracy"],
            "weight_mb": sum(p.numel() * p.element_size() for p in model_fp16.parameters()) / 1024 ** 2,
            "infer_sec": time.time() - t_fp16,
        }
    except Exception as exc:                      # fp16 某档跑不通不该毁掉整份结果
        results["fp16"] = {"error": f"{type(exc).__name__}: {exc}"}

    # int8 动态量化（只支持 CPU）
    try:
        model_int8 = torch.ao.quantization.quantize_dynamic(
            model.cpu().eval(), {nn.LSTM, nn.Linear}, dtype=torch.qint8,
        )
        t_int8 = time.time()
        preds_int8, trues_int8 = [], []
        with torch.no_grad():
            for ids, masks, labels, _ in loader:
                logits_int8 = model_int8(input_ids=ids, attention_mask=masks)
                preds_int8.append(logits_int8.argmax(-1).numpy())
                trues_int8.append(labels.numpy())
        metrics_int8 = compute_metrics(np.concatenate(trues_int8),
                                       np.concatenate(preds_int8), num_labels)
        # 量化后按实际序列化体积算，而不是按参数个数
        import io
        buffer_int8 = io.BytesIO()
        torch.save(model_int8.state_dict(), buffer_int8)
        results["int8"] = {
            "macro_f1": metrics_int8["macro_f1"], "accuracy": metrics_int8["accuracy"],
            "weight_mb": buffer_int8.tell() / 1024 ** 2,
            "infer_sec": time.time() - t_int8,
        }
    except Exception as exc:
        results["int8"] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}

    return results


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="roberta-large")
    ap.add_argument("--teacher-suffix", default="_e10_fgm",
                    help="教师的权重目录后缀，指向 models/cls_{teacher}{suffix}/")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3,
                    help="学生从头训练，lr 比微调大两个量级")
    ap.add_argument("--temperature", type=float, default=4.0)
    ap.add_argument("--alpha", type=float, default=0.3,
                    help="硬标签损失的权重，剩下的给软标签")
    ap.add_argument("--embed-dim", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--suffix", default="_20m")
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--num-labels", type=int, default=119)
    ap.add_argument("--no-distill", action="store_true",
                    help="不加载教师、不用软标签，只训学生（纯交叉熵）。"
                         "用来回答「掉分是蒸馏造成还是学生容量造成」这个归因问题。")
    args = ap.parse_args()

    from transformers import AutoModelForSequenceClassification

    # 路径全部来自根目录的 config.py，这里不再自己拼。
    config = Config()
    config.distill_result_dir.mkdir(parents=True, exist_ok=True)
    config.student_dir.mkdir(parents=True, exist_ok=True)
    DATA = config.split_dir
    MODELS = config.finetuned_dir
    RESULTS = config.bert_result_dir

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    print(f"设备 {device}  教师 {args.teacher}{args.teacher_suffix}  学生 BiLSTM")
    if args.no_distill:
        print("模式 纯交叉熵对照（不蒸馏，无软标签）")
    else:
        print(f"模式 蒸馏  温度 T={args.temperature}  alpha(硬标签权重)={args.alpha}")

    # ---------- 数据 ----------
    rows_train = load_jsonl(os.path.join(DATA, "train.jsonl"))
    rows_val = load_jsonl(os.path.join(DATA, "val.jsonl"))
    rows_test = load_jsonl(os.path.join(DATA, "test.jsonl"))
    print(f"训练 {len(rows_train)} / 验证 {len(rows_val)} / 测试 {len(rows_test)}")

    teacher_dir = os.path.join(MODELS, f"cls_{args.teacher}{args.teacher_suffix}")
    if not os.path.exists(teacher_dir):
        raise SystemExit(f"教师权重不存在: {teacher_dir}\n可用的: {os.listdir(MODELS)}")

    tokenizer = AutoTokenizer.from_pretrained(teacher_dir)
    pad_id = tokenizer.pad_token_id or 0

    collate = make_collate(pad_id)
    ds_train = TextDataset(rows_train, tokenizer, args.max_length)
    ds_val = TextDataset(rows_val, tokenizer, args.max_length)
    ds_test = TextDataset(rows_test, tokenizer, args.max_length)
    ld_train_teacher = DataLoader(ds_train, batch_size=64, shuffle=False,
                                  collate_fn=collate, num_workers=2, pin_memory=True)
    ld_val = DataLoader(ds_val, batch_size=64, shuffle=False, collate_fn=collate, num_workers=2)
    ld_test = DataLoader(ds_test, batch_size=64, shuffle=False, collate_fn=collate, num_workers=2)

    # ---------- 教师软标签 ----------
    # 对照实验的忠实度取决于「两组唯一的差别是不是软标签」。
    # 所以 --no-distill 只跳过「加载教师 + 前向算软标签」，
    # tokenizer 仍然从教师目录取，保证 token 化与蒸馏组完全一致。
    logits_teacher_all = None
    if args.no_distill:
        print("\n[1] --no-distill：跳过教师，只训学生（纯交叉熵）")
    else:
        print("\n[1] 计算教师软标签...")
        t0 = time.time()
        teacher = AutoModelForSequenceClassification.from_pretrained(
            teacher_dir, num_labels=args.num_labels).to(device).eval()
        logits_teacher_all = teacher_logits(teacher, ld_train_teacher, device)
        print(f"    soft labels {tuple(logits_teacher_all.shape)}  耗时 {time.time()-t0:.0f}s")
        del teacher
        torch.cuda.empty_cache()

    # ---------- 学生 ----------
    print("\n[2] 构建学生模型...")
    model = BiLSTMClassifier(
        vocab_size=len(tokenizer), num_labels=args.num_labels,
        embed_dim=args.embed_dim, hidden=args.hidden,
        num_layers=args.layers, pad_id=pad_id,
    ).to(device)
    # 记下构造参数，量化对比时要重建同结构模型
    model._init_kwargs = dict(
        vocab_size=len(tokenizer), num_labels=args.num_labels,
        embed_dim=args.embed_dim, hidden=args.hidden,
        num_layers=args.layers, pad_id=pad_id,
    )
    n_param = sum(p.numel() for p in model.parameters())
    emb_param = model.embed.weight.numel()
    teacher_param = json.load(open(
        os.path.join(RESULTS, f"bert_{args.teacher}{args.teacher_suffix}.json"),
        encoding="utf-8"))["params_m"] * 1e6 \
        if os.path.exists(os.path.join(RESULTS, f"bert_{args.teacher}{args.teacher_suffix}.json")) else 326e6
    print(f"    学生 {n_param/1e6:.1f}M 参数（其中 embedding {emb_param/1e6:.1f}M）")
    print(f"    压缩比 教师 {teacher_param/1e6:.0f}M → 学生 {n_param/1e6:.1f}M = {teacher_param/n_param:.1f}×")

    # 学生训练时和软标签一一对应：ds_train 顺序 = teacher_logits 顺序
    ld_student = DataLoader(ds_train, batch_size=args.batch, shuffle=True,
                            collate_fn=collate, num_workers=2, pin_memory=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(ld_student) * args.epochs
    warmup = max(1, int(total_steps * 0.1))

    def lr_lambda(step):
        if step < warmup:
            return step / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    loss_ce = nn.CrossEntropyLoss()

    # ---------- 训练 ----------
    print(f"\n[3] 训练 {args.epochs} epoch...")
    best_f1, best_state, bad = -1.0, None, 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        t_ep = time.time()
        run_loss = 0.0

        for step, (ids, masks, labels, idx) in enumerate(ld_student):
            ids, masks, labels = ids.to(device), masks.to(device), labels.to(device)

            logits = model(input_ids=ids, attention_mask=masks)

            # 硬标签：教它"答对"
            loss_hard = loss_ce(logits, labels)

            if args.no_distill:
                loss = loss_hard
            else:
                # 用真实下标取软标签：batch 被打乱了，只有 idx 能找回对应行
                logits_teacher_batch = logits_teacher_all[idx].to(device)
                # 软标签：教它"像教师那样思考"，T² 用来补偿温度造成的梯度缩放
                loss_soft = F.kl_div(
                    F.log_softmax(logits / args.temperature, dim=-1),
                    F.softmax(logits_teacher_batch / args.temperature, dim=-1),
                    reduction="batchmean",
                ) * (args.temperature ** 2)
                loss = args.alpha * loss_hard + (1 - args.alpha) * loss_soft

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            run_loss += loss.item()

            if step % 50 == 0 or step == len(ld_student) - 1:
                print(f"  epoch {epoch} step {step+1}/{len(ld_student)}  loss {run_loss/(step+1):.4f}",
                      flush=True)

        metrics_val, _, _ = evaluate(model, ld_val, device, args.num_labels)
        print(f"[epoch {epoch}] val macro-F1={metrics_val['macro_f1']:.4f}  "
              f"acc={metrics_val['accuracy']:.4f}  {time.time()-t_ep:.0f}s", flush=True)
        history.append({"epoch": epoch, "val_macro_f1": metrics_val["macro_f1"],
                        "val_accuracy": metrics_val["accuracy"]})

        if metrics_val["macro_f1"] > best_f1:
            best_f1 = metrics_val["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
            print("  -> 新的最佳")
        else:
            bad += 1
            if bad >= 2:
                print("  连续 2 轮无改善，早停")
                break

    if best_state:
        model.load_state_dict(best_state)

    # ---------- 评估 ----------
    print("\n[4] 最终评估...")
    metrics_test, y_true, y_pred = evaluate(model, ld_test, device, args.num_labels)
    print(f"[test] macro-F1={metrics_test['macro_f1']:.4f}  acc={metrics_test['accuracy']:.4f}")

    train_counts = {}
    for row in rows_train:
        label_id = int(row["label"])
        train_counts[label_id] = train_counts.get(label_id, 0) + 1
    buckets = bucket_report(metrics_test["per_class_f1"], train_counts)

    # 先落盘权重和测试集预测：量化那一步就算失败，训练成果也不会白跑
    student_path = os.path.join(config.student_dir, f"student_{args.teacher}{args.suffix}.pt")
    torch.save(model.state_dict(), student_path)
    out_pred = os.path.join(config.distill_result_dir, f"distill_{args.teacher}{args.suffix}_pred_test.jsonl")
    with open(out_pred, "w", encoding="utf-8") as f:
        for i, (t, p) in enumerate(zip(y_true, y_pred)):
            f.write(json.dumps({"i": i, "true": int(t), "pred": int(p)}) + "\n")

    # ---------- 量化对比 ----------
    print("\n[5] 量化对比（fp32 / fp16 / int8）...")
    quant_report = measure_quantized(model, ld_test, device, args.num_labels)
    for precision, entry in quant_report.items():
        if "error" in entry:
            print(f"  {precision:5s}  失败 {entry['error']}")
        else:
            print(f"  {precision:5s}  weight {entry['weight_mb']:7.1f} MB   "
                  f"macro-F1 {entry['macro_f1']:.4f}   acc {entry['accuracy']:.4f}   "
                  f"infer {entry['infer_sec']:.1f}s")

    # ---------- 落盘 ----------
    record = {
        "teacher": args.teacher,
        "teacher_suffix": args.teacher_suffix,
        "teacher_params_m": round(teacher_param / 1e6, 1),
        "student": {
            "arch": "BiLSTM",
            "params_m": round(n_param / 1e6, 2),
            "embed_dim": args.embed_dim,
            "hidden": args.hidden,
            "layers": args.layers,
            "embedding_params_m": round(emb_param / 1e6, 2),
        },
        "compression_ratio": round(teacher_param / n_param, 1),
        "distill": {"temperature": args.temperature, "alpha": args.alpha,
                    "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
                    "seed": args.seed, "no_distill": args.no_distill},
        "test": metrics_test,
        "test_buckets": buckets,
        "history": history,
        "quantization": quant_report,
        "train_size": len(rows_train),
        "val_size": len(rows_val),
        "test_size": len(rows_test),
    }
    out_json = os.path.join(config.distill_result_dir, f"distill_{args.teacher}{args.suffix}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1)

    out_pred = os.path.join(config.distill_result_dir, f"distill_{args.teacher}{args.suffix}_pred_test.jsonl")
    with open(out_pred, "w", encoding="utf-8") as f:
        for i, (t, p) in enumerate(zip(y_true, y_pred)):
            f.write(json.dumps({"i": i, "true": int(t), "pred": int(p)}) + "\n")

    print(f"\n已保存 {out_json}")
    print(f"         {out_pred}")
    print(f"         {student_path}")


if __name__ == "__main__":
    main()
