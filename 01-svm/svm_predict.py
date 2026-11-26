# -*- coding: utf-8 -*-
"""SVM 预测：加载训练好的模型对新文本分类，不涉及训练。

为什么和 svm_train.py 分开
--------------------------
训练只跑一次（几分钟），预测要被反复调用（毫秒级）。混在一个脚本里，
每次想预测都得把 TF-IDF 重新 fit 一遍、把模型重训一遍，纯浪费。

三种用法
--------
    # 1. 单条文本，看最可能的几个类
    python svm_predict.py --text "可以订外卖，也能买菜，骑手半小时送达"

    # 2. 批量：读 jsonl（每行一个 {"sentence": ...}），写 jsonl
    python svm_predict.py --input some.jsonl --output pred.jsonl

    # 3. 不带参数：在测试集上复算一遍指标，确认模型和缓存对得上
    python svm_predict.py

模型和 TF-IDF 词表都是训练时存下来的 pkl，这里只读不写。
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

# 本文件在阶段子目录里，config.py 在上一级；把项目根加进搜索路径才能 import。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from config import Config
from data_preprocessing import tokenize

config = Config()


def load_models():
    """读回训练好的两个 pkl：分类器和 TF-IDF 词表。

    TF-IDF 必须和模型配套使用——换一个词表，特征维度就对不上，预测毫无意义。
    """
    if not config.svm_model_path.exists() or not config.tfidf_model_path.exists():
        raise SystemExit(
            f"模型不存在，先跑 svm_train.py\n"
            f"  期望: {config.svm_model_path}\n"
            f"        {config.tfidf_model_path}"
        )
    with open(config.svm_model_path, "rb") as fh:
        model = pickle.load(fh)
    with open(config.tfidf_model_path, "rb") as fh:
        tfidf = pickle.load(fh)
    return model, tfidf


def load_class_names():
    """读 119 类的中文名，用来把 label 数字翻译成人看得懂的词。

    文件里是 {"0": "外卖", "1": ...} 这种字符串键（JSON 的键只能是字符串），
    这里统一转成 int 键，避免拿 numpy 的整数去查表时 KeyError。
    """
    path = config.data_dir / "class_names.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as fh:
        return {int(key): value for key, value in json.load(fh).items()}


def predict_texts(model, tfidf, texts):
    """给一批原始文本，返回每一类的分数矩阵。

    LinearSVC 没有 predict_proba，但有 decision_function：
    每个类一个分数，分数越高越像这一类。我们不把它解释成概率，
    只用来排序（"最像的前三个"）。
    """
    words = [tokenize(text) for text in texts]
    x = tfidf.transform(words)
    return model.decision_function(x), model.predict(x)


def run_single_text(text, topk):
    """单条文本：打印最可能的 topk 个类。"""
    model, tfidf = load_models()
    scores, pred = predict_texts(model, tfidf, [text])
    row = scores[0]
    order = row.argsort()[::-1][:topk]
    names = load_class_names()

    print(f"文本: {text[:60]}{'...' if len(text) > 60 else ''}")
    print(f"预测: {pred[0]}" + (f"  {names[pred[0]]}" if names else ""))
    print("最像的 %d 个类：" % topk)
    for label in order:
        name = names[label] if names else ""
        print("  #%-3d %-12s 分数 %+.4f" % (label, name, row[label]))


def run_batch(input_path, output_path):
    """批量：jsonl 进，jsonl 出。"""
    model, tfidf = load_models()
    rows = []
    with open(input_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    texts = [row.get("sentence") or row.get("text", "") for row in rows]
    _, pred = predict_texts(model, tfidf, texts)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        for index, (row, label) in enumerate(zip(rows, pred)):
            record = {"i": index, "pred": int(label)}
            if "label" in row:
                record["true"] = int(row["label"])
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"已写 {len(rows)} 条 -> {output_path}")


def run_test_set():
    """在测试集上复算指标，用来确认模型、词表、缓存三者一致。"""
    if not config.process_test_datapath.exists():
        raise SystemExit(f"测试集缓存不存在，先跑 data_preprocessing.py：{config.process_test_datapath}")
    model, tfidf = load_models()
    df_test = pd.read_csv(config.process_test_datapath)
    pred = model.predict(tfidf.transform(df_test["words"]))

    macro_f1 = f1_score(df_test["label"], pred, average="macro",
                        labels=list(range(config.num_labels)), zero_division=0)
    acc = accuracy_score(df_test["label"], pred)
    print(f"测试集 {len(df_test)} 条   macro-F1 {macro_f1:.4f}   acc {acc:.4f}")
    return macro_f1, acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SVM 预测（不训练）")
    parser.add_argument("--text", help="单条文本")
    parser.add_argument("--topk", type=int, default=5, help="单条时打印前几类，默认 5")
    parser.add_argument("--input", type=Path, help="批量输入 jsonl")
    parser.add_argument("--output", type=Path, help="批量输出 jsonl")
    args = parser.parse_args()

    if args.text:
        run_single_text(args.text, args.topk)
    elif args.input:
        if not args.output:
            raise SystemExit("--input 需要配 --output")
        run_batch(args.input, args.output)
    else:
        run_test_set()
