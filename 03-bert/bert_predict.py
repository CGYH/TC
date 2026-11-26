# -*- coding: utf-8 -*-
"""BERT 预测：加载微调好的权重对新文本分类，不涉及训练。

为什么和 bert_train_and_eval.py 分开
------------------------------------
训练一次要十分钟（还要 GPU），预测一次几百毫秒。分开之后：
    - 想试一条文本，不用等模型从头加载整套训练依赖；
    - 训练脚本不必为了"顺手预测一次"而背上一堆命令行参数。

三种用法
--------
    # 1. 单条文本（默认用最近一次训练的 macbert）
    python bert_predict.py --text "可以订外卖，也能买菜，骑手半小时送达"

    # 2. 指定某个微调产物
    python bert_predict.py --tag roberta-large --suffix _rdrop --text "..."

    # 3. 在测试集上复算指标，确认权重和结果 json 对得上
    python bert_predict.py --tag roberta-large --suffix _rdrop --eval-test

权重目录约定：save_model/cls_{tag}{suffix}/
"""
import argparse
import json
import sys
from pathlib import Path

# 本文件在阶段子目录里，config.py 在上一级；把项目根加进搜索路径才能 import。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import Config

config = Config()


def resolve_model_dir(tag, suffix):
    """拼出权重目录并确认它真的存在。"""
    model_dir = config.finetuned_dir / f"cls_{tag}{suffix}"
    if not model_dir.exists():
        available = [p.name for p in config.finetuned_dir.glob("cls_*")]
        raise SystemExit(
            f"权重不存在: {model_dir}\n可用: {available or '（空，先跑 bert_train_and_eval.py）'}"
        )
    return model_dir


def load_model(model_dir, device):
    """读回微调后的模型和配套分词器。

    分词器从权重目录里读，不从预训练目录读——微调时 tokenizer 是和权重一起存下来的，
    两者必须配套，混用会导致 id 对不上。
    """
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir), num_labels=config.num_labels,
    ).to(device).eval()
    return model, tokenizer


def predict_texts(model, tokenizer, texts, device, max_length):
    """一批文本 -> (预测标签数组, 每一类的分数矩阵)。"""
    preds = []
    scores = []
    with torch.no_grad():
        for start in range(0, len(texts), config.encode_batch_size):
            batch = texts[start:start + config.encode_batch_size]
            encoded = tokenizer(
                batch, truncation=True, max_length=max_length,
                padding=True, return_tensors="pt",
            ).to(device)
            logits = model(**encoded).logits
            preds.extend(logits.argmax(dim=-1).cpu().tolist())
            scores.extend(logits.cpu().tolist())
    return preds, scores


def load_class_names():
    """读 119 类中文名；文件里是字符串键，统一转 int。"""
    path = config.data_dir / "class_names.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as fh:
        return {int(key): value for key, value in json.load(fh).items()}


def run_single_text(model, tokenizer, text, topk, device, max_length):
    """单条文本：打印最可能的 topk 个类。"""
    preds, scores = predict_texts(model, tokenizer, [text], device, max_length)
    row = scores[0]
    order = sorted(range(len(row)), key=lambda i: row[i], reverse=True)[:topk]
    names = load_class_names()

    print(f"文本: {text[:60]}{'...' if len(text) > 60 else ''}")
    label = preds[0]
    print(f"预测: {label}" + (f"  {names[label]}" if names else ""))
    print(f"最像的 {topk} 个类：")
    for candidate in order:
        name = names[candidate] if names else ""
        print(f"  #{candidate:<4d} {name:<12s} 分数 {row[candidate]:+.4f}")


def run_eval_test(model, tokenizer, device, max_length):
    """在测试集上复算 macro-F1 / acc，用于确认权重与 json 记录一致。"""
    from sklearn.metrics import accuracy_score, f1_score

    rows = []
    with open(config.test_datapath, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    texts = [row["sentence"] for row in rows]
    labels = [int(row["label"]) for row in rows]
    preds, _ = predict_texts(model, tokenizer, texts, device, max_length)

    macro_f1 = f1_score(labels, preds, average="macro",
                        labels=list(range(config.num_labels)), zero_division=0)
    acc = accuracy_score(labels, preds)
    print(f"测试集 {len(rows)} 条   macro-F1 {macro_f1:.4f}   acc {acc:.4f}")
    return macro_f1, acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BERT 预测（不训练）")
    parser.add_argument("--tag", default="macbert",
                        help="encoder 简称，见 config.encoders，默认 macbert")
    parser.add_argument("--suffix", default="",
                        help="训练时给的后缀，如 _rdrop / _ls / _s2026；基线不填")
    parser.add_argument("--text", help="单条文本；不给就只做 --eval-test")
    parser.add_argument("--topk", type=int, default=5, help="打印前几类，默认 5")
    parser.add_argument("--eval-test", action="store_true", help="在测试集上复算指标")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = resolve_model_dir(args.tag, args.suffix)
    print(f"设备 {device}   权重 {model_dir.name}")
    model, tokenizer = load_model(model_dir, device)

    if args.text:
        run_single_text(model, tokenizer, args.text, args.topk, device, config.max_length)
    if args.eval_test:
        run_eval_test(model, tokenizer, device, config.max_length)
    if not args.text and not args.eval_test:
        parser.print_help()
