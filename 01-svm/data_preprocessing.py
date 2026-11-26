# -*- coding: utf-8 -*-
"""数据预处理：把 jsonl 里的一句话分词成一个个的词，缓存成 csv。

输入：data/iflytek_98/{train,val,test}.jsonl   字段 label / sentence
输出：data/svm_cache/process_{split}.csv      字段 label / text / words

为什么单独一个文件、并且把结果存成 csv：
    结巴分词 1.4 万条要几十秒，如果每次训练都重分一遍，调参时很磨人。
    分一次存下来，后面 svm_train.py 和 svm_predict.py 都复用同一个 tokenize()。

为什么每条只留前 max_words 个词：
    app 描述 P50 是 249 字符，全量分词会让 TF-IDF 词表膨胀到十几万维，
    既慢又稀疏。关键功能词基本都在前半段，截断到 30 个词损失很小。
"""
import json

import jieba
import pandas as pd

import sys
from pathlib import Path

# 本文件在阶段子目录里，config.py 在上一级；把项目根加进搜索路径才能 import。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config

config = Config()


def tokenize(text):
    """把一句话切成用空格连接的词串。TF-IDF 要的是字符串，不是词列表。

    训练（批量缓存）和预测（单条或小批）用的是同一个函数，
    保证两边分词方式完全一致——分词不一致会让预测结果莫名变差。
    """
    return " ".join(jieba.lcut(text)[:config.max_words])


def preprocessing(datapath, savepath, split_name):
    """读一个 jsonl，分词，存成 csv。

    :param datapath:  输入的 jsonl 路径（Path）
    :param savepath:  输出的 csv 路径（Path）
    :param split_name: 'train' / 'val' / 'test'，只用来打印
    """
    # 1- 读取 jsonl
    rows = []
    with open(datapath, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    # 2- 转成 DataFrame，只留 label 和文本两列
    df = pd.DataFrame(rows)[["label", "sentence"]].rename(columns={"sentence": "text"})

    # 3- 分词：逐个句子过 tokenize（截断长度由 config.max_words 决定）
    df["words"] = df["text"].apply(tokenize)

    # 4- 存 csv
    savepath.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(savepath, sep=",", header=True, index=False, encoding="utf-8")

    print(f"{split_name}: {len(df)} 条 -> {savepath.name}")
    return df


if __name__ == '__main__':
    # 三个集合一起处理。
    # 写成 (名字, 输入, 输出) 的列表，加新集合只要加一行。
    tasks = [
        ("train", config.train_datapath, config.process_train_datapath),
        ("val", config.val_datapath, config.process_val_datapath),
        ("test", config.test_datapath, config.process_test_datapath),
    ]
    for split_name, datapath, savepath in tasks:
        preprocessing(datapath, savepath, split_name)
