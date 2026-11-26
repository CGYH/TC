# -*- coding: utf-8 -*-
"""TF-IDF + LinearSVC 基线。

这是整个项目的地板：如果 BERT 连这个都打不过，说明有问题。
跑一次只要十几秒，所以任何实验开始前都该先有这个数字。

为什么是 LinearSVC 而不是随机森林：
    TF-IDF 输出的是"高维稀疏"向量（词表几万维，一句话只有几十个非零）。
    线性模型天生适合这种数据——维度越高越容易线性可分；
    决策树每次只挑一个特征问阈值，在这种稀疏空间里效率低、还容易过拟合。
    文本分类的经典结论就是：线性 SVM / 逻辑回归 > 树模型。

用法：
    python data_preprocessing.py   # 先生成 csv
    python svm_train.py            # 再训练
"""
import json
import pickle
import random

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score)
from sklearn.svm import LinearSVC

import sys
from pathlib import Path

# 本文件在阶段子目录里，config.py 在上一级；把项目根加进搜索路径才能 import。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config

config = Config()

# 固定随机种子：LinearSVC 内部有随机初始化，不设的话两次结果会有细微差别。
random.seed(config.seed)
np.random.seed(config.seed)


def load_stopwords(path):
    """读停用词。文件不存在就返回空列表，不至于直接崩。"""
    if path.exists():
        return open(path, encoding="utf-8").read().split()
    print(f"[warn] 停用词文件不存在：{path}")
    return []


def evaluate(y_true, y_pred, name):
    """算指标并打印。

    这里把指标计算写在本文件内，不抽公共模块——这样这个脚本单独拷到别处也能跑。

    macro 平均：先算每一类的 F1，再对 98 个类取平均。
        长尾数据上必须用 macro：如果用 micro（等价于 accuracy），
        头部那几个大类会主导分数，尾部类全错也看不出来。
    """
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_true, y_pred, average="macro", zero_division=0)

    # average=None：返回每一类各自的 F1，用来做长尾分析
    per_class_f1 = f1_score(
        y_true, y_pred, average=None,
        labels=list(range(config.num_labels)), zero_division=0,
    )

    print(f"[{name}] macro-F1={macro_f1:.4f}  acc={acc:.4f}  "
          f"P={precision:.4f}  R={recall:.4f}")

    return {
        "macro_f1": float(macro_f1),
        "accuracy": float(acc),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "per_class_f1": [float(x) for x in per_class_f1],
    }


def show_worst_classes(per_class_f1, train_counts, topn=10):
    """按训练集样本数从小到大排，看尾部类到底有多差。

    这一步很重要：macro-F1 一个数字看不出问题在哪，
    按"样本数"排序看 F1，才能说明"是数据少导致学不好"，而不是模型不行。
    """
    pairs = sorted(train_counts.items(), key=lambda kv: kv[1])[:topn]
    print(f"\n样本最少的 {topn} 个类的 F1：")
    print(f"  {'类别':<6}{'训练样本':<10}{'F1'}")
    for label, cnt in pairs:
        print(f"  {label:<6}{cnt:<10}{per_class_f1[label]:.4f}")


if __name__ == '__main__':
    # ---------- 1. 读预处理好的 csv ----------
    df_train = pd.read_csv(config.process_train_datapath)
    df_val = pd.read_csv(config.process_val_datapath)
    df_test = pd.read_csv(config.process_test_datapath)
    print(f"训练 {len(df_train)} 条 / 验证 {len(df_val)} 条 / 测试 {len(df_test)} 条")

    # ---------- 2. TF-IDF 特征 ----------
    # 注意：fit 只在训练集上做，验证集和测试集只 transform。
    # 如果对全量数据 fit，等于把测试集的词频信息泄漏给了特征工程，分数会虚高。
    stop_words = load_stopwords(config.stopwords_datapath)
    tfidf = TfidfVectorizer(
        stop_words=stop_words,
        ngram_range=config.tfidf_ngram_range,
        min_df=config.tfidf_min_df,
        max_features=config.tfidf_max_features,
    )
    x_train = tfidf.fit_transform(df_train["words"])
    x_val = tfidf.transform(df_val["words"])
    x_test = tfidf.transform(df_test["words"])
    print(f"TF-IDF 词表大小 {len(tfidf.vocabulary_)} 维")

    # ---------- 3. 训练 ----------
    model = LinearSVC(
        C=config.svm_C,
        class_weight=config.svm_class_weight,   # 长尾必需
        max_iter=config.svm_max_iter,
        random_state=config.seed,
    )
    model.fit(x_train, df_train["label"])

    # ---------- 4. 评估 ----------
    # val 用来"看"，test 用来"报"。两个都算，但结论以 test 为准。
    metrics_val = evaluate(df_val["label"], model.predict(x_val), "val")
    metrics_test = evaluate(df_test["label"], model.predict(x_test), "test")

    # 训练集样本数（画长尾分析用）
    train_counts = df_train["label"].value_counts().to_dict()
    show_worst_classes(metrics_test["per_class_f1"], train_counts)

    # ---------- 5. 保存 ----------
    config.svm_model_dir.mkdir(parents=True, exist_ok=True)
    config.svm_result_dir.mkdir(parents=True, exist_ok=True)

    with open(config.svm_model_path, mode="wb") as f:
        pickle.dump(model, f)
    with open(config.tfidf_model_path, mode="wb") as f:
        pickle.dump(tfidf, f)

    metrics = {
        "model": "TF-IDF + LinearSVC",
        "seed": config.seed,
        "tfidf_vocab_size": len(tfidf.vocabulary_),
        "train_size": len(df_train),
        "val": metrics_val,
        "test": metrics_test,
        "train_per_class_count": {str(k): int(v) for k, v in sorted(train_counts.items())},
    }
    with open(config.svm_metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=1)

    # 保存测试集逐条预测，后面做错例分析、和 BERT 对比都用得上
    pred_test = model.predict(x_test)
    with open(config.svm_pred_path, "w", encoding="utf-8") as f:
        for i, (true, pred) in enumerate(zip(df_test["label"], pred_test)):
            f.write(json.dumps(
                {"i": i, "true": int(true), "pred": int(pred)},
                ensure_ascii=False) + "\n")

    print(f"\n已保存：{config.svm_metrics_path.name} / {config.svm_model_path.name} "
          f"/ {config.svm_pred_path.name}")
