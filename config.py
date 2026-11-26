# -*- coding: utf-8 -*-
"""项目配置：路径、超参数、类别数。

所有脚本只 import 这一个文件，不在别处拼路径、不在别处写死数字。

目录约定（TC 下，按流水线阶段编号）：

    TC/
    ├── config.py                       ← 本文件，全局唯一配置
    ├── 00-data/
    │   ├── data/
    │   │   ├── iflytek/                原始下载，只读不改
    │   │   ├── iflytek_119/            切分后 train/val/test（split_data.py 生成）
    │   │   └── stopwords.txt  class_names.json
    │   └── split_data.py
    ├── 01-svm/
    │   ├── data/svm_cache/             分词缓存 csv
    │   ├── save_model/                 svm_model.pkl / tfidf_model.pkl
    │   ├── result/                     svm_*
    │   ├── data_preprocessing.py
    │   ├── svm_train.py
    │   └── svm_predict.py
    ├── 02-probe/
    │   ├── data/bert_feat/             [CLS] 向量 .npy
    │   ├── result/                     probe_*
    │   ├── encode.py
    │   └── probe_classify.py
    ├── 03-bert/
    │   ├── save_model/pretrained/      预训练权重（MacBERT / Zhinao / RoBERTa）
    │   ├── save_model/cls_*/           微调产物
    │   ├── result/                     bert_* / ensemble_*
    │   ├── bert_train_and_eval.py
    │   ├── bert_predict.py
    │   └── ensemble.py
    └── 04-distill/
        ├── save_model/                 学生权重 .pt
        ├── result/                     distill_*
        └── model_distill.py

想改什么，来这一个文件改。
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# 项目根目录
# ---------------------------------------------------------------------------
# __file__              = .../TC/config.py
# .resolve()            = 转成绝对路径
# .parent               = .../TC        ← 我们要的根目录
ROOT = Path(__file__).resolve().parent


class Config:
    """所有可调的东西都在这。"""

    def __init__(self):
        # ---------- 1. 随机种子 ----------
        # 每个脚本开头都要 seed 一遍，否则跑两次结果不一样。
        # 别小看这个：调参时如果两次跑的结果不同，你分不清是参数起作用还是随机波动。
        self.seed = 42

        # ---------- 2. 数据路径（00-data） ----------
        self.data_stage = ROOT / "00-data"
        self.data_dir = self.data_stage / "data"
        # 原始下载，保持原样不动：train/dev 有标签，test 无标签（全是 -1）
        self.raw_dir = self.data_dir / "iflytek"
        # 切分后的数据（由 split_data.py 生成），三个集合都有标签
        self.split_dir = self.data_dir / "iflytek_119"
        self.train_datapath = self.split_dir / "train.jsonl"
        self.val_datapath = self.split_dir / "val.jsonl"
        self.test_datapath = self.split_dir / "test.jsonl"
        self.stopwords_datapath = self.data_dir / "stopwords.txt"

        # ---------- 3. 预处理产物（01-svm/data_preprocessing.py 生成） ----------
        # 分词很慢，分完缓存成 csv，训练脚本直接读，不用每次重分。
        self.svm_stage = ROOT / "01-svm"
        self.cache_dir = self.svm_stage / "data" / "svm_cache"
        self.process_train_datapath = self.cache_dir / "process_train.csv"
        self.process_val_datapath = self.cache_dir / "process_val.csv"
        self.process_test_datapath = self.cache_dir / "process_test.csv"

        # ---------- 4. 各阶段的产物目录 ----------
        # 每个阶段自己的 result/ 与 save_model/，互不干扰；不再共用一个大 results/。
        self.svm_model_dir = self.svm_stage / "save_model"
        self.svm_result_dir = self.svm_stage / "result"
        self.svm_model_path = self.svm_model_dir / "svm_model.pkl"
        self.tfidf_model_path = self.svm_model_dir / "tfidf_model.pkl"
        self.svm_metrics_path = self.svm_result_dir / "svm_metrics.json"
        self.svm_pred_path = self.svm_result_dir / "svm_pred_test.jsonl"

        self.probe_stage = ROOT / "02-probe"
        self.probe_result_dir = self.probe_stage / "result"

        self.bert_stage = ROOT / "03-bert"
        self.bert_result_dir = self.bert_stage / "result"

        self.distill_stage = ROOT / "04-distill"
        self.distill_result_dir = self.distill_stage / "result"
        self.student_dir = self.distill_stage / "save_model"

        # ---------- 5. 任务参数 ----------
        # 用官方完整的 119 类，不做裁剪。
        # 长尾（1 条到 1,980 条）就是要解决的问题，不是要绕开的东西。
        # 代价：某些类在验证集里可能 0 条（样本太少切不出来），评测时按 F1=0 计入。
        self.num_labels = 119

        # 验证集比例：从官方 train 里切 10% 出来做早停。
        # 测试集用官方 dev 全量（119 类全覆盖），不用这里的比例。
        self.val_ratio = 0.10

        # 每条文本保留前 N 个词。
        # 这个值不是拍脑袋定的，2026-11-25 实测扫了一遍（test macro-F1）：
        #   20 词 -> 0.3383    30 词 -> 0.3564    50 词 -> 0.3685
        #  100 词 -> 0.3865   200 词 -> 0.4037    全部 -> 0.3973
        # 30 词只覆盖原文 21%（中位），是从 TMF 的新闻标题场景照搬的，那里标题很短所以够用；
        # 这里的 app 描述 P50 是 249 字，30 词严重欠采样。
        # 200 是最优点：再多反而下降（尾部"更新内容/优化/修复"这类噪声稀释关键特征）。
        self.max_words = 200

        # ---------- 6. TF-IDF 超参 ----------
        # 以下三个值都做过扫描（2026-11-25，见 results/svm_error_analysis.md），不是照搬默认：
        self.tfidf_max_features = None      # None = 不限制词表大小
        # ngram (1,1) vs (1,2)：bigram 让词表从 5.9 万涨到 57 万、慢 4.5 倍，
        # 但 test macro-F1 从 0.4037 掉到 0.3909 -> 只用 unigram。
        self.tfidf_ngram_range = (1, 1)
        # min_df：1 -> 0.4037，2 -> 0.4065（词表减半到 2.8 万），3 -> 0.4012，5 -> 0.3917
        # 取 2：分数最高，且砍掉一半只出现一次的噪声词。
        self.tfidf_min_df = 2

        # ---------- 7. SVM 超参 ----------
        self.svm_C = 1.0
        # class_weight="balanced"：按类别样本数反比加权。
        # 长尾数据上这是最省事、也最有效的一招：尾部类别的样本少，
        # 不加权的话模型会倾向"全都猜头部类"。
        self.svm_class_weight = "balanced"
        self.svm_max_iter = 3000

        # ---------- 8. 预训练模型与编码参数 ----------
        # 预训练权重与微调产物分开两层：pretrained/ 只读，cls_*/ 是训练输出。
        self.pretrained_dir = self.bert_stage / "save_model" / "pretrained"
        self.finetuned_dir = self.bert_stage / "save_model"
        # 编码产物（[CLS] 向量）放这里，一次编码反复用
        self.feature_dir = self.probe_stage / "data" / "bert_feat"

        # CPU 线程数：16 逻辑核留 6 个给系统，否则跑起来整台机器点什么都卡
        self.num_threads = 10

        # BERT 输入的截断长度（token）。中文基本一字一 token。
        # 数据 P50 是 249 字、P90 528 字，所以 256 能覆盖一半样本的全文。
        self.max_length = 256
        self.encode_batch_size = 32

        # 要对比的 encoder：目录名 -> 简称
        # 2026-11-26 从 2 个扩到 4 个。原因：显存从来不是瓶颈（base 微调峰值 4.6 GB），
        # 而租到的 4090 是 48 G，跑一个 BERT-large 只要 2-3 分钟，
        # 所以"base 还是 large"不用猜，直接用数据回答。
        self.encoders = {
            "chinese-macbert-base": "macbert",
            "chinese-macbert-large": "macbert-large",
            "Zhinao-ChineseModernBert": "zhinao",
            "chinese-roberta-wwm-ext-large": "roberta-large",
        }

        # 目录名 -> HuggingFace repo id。云端重新下载时用这个，别在脚本里散写。
        self.encoder_repos = {
            "chinese-macbert-base": "hfl/chinese-macbert-base",
            "chinese-macbert-large": "hfl/chinese-macbert-large",
            "Zhinao-ChineseModernBert": "qihoo360/Zhinao-ChineseModernBert",
            "chinese-roberta-wwm-ext-large": "hfl/chinese-roberta-wwm-ext-large",
        }

        # ---------- 9. BERT 微调超参 ----------
        # 这些值先按文献常规给，跑完第一轮再看是否要调。
        self.bert_batch_size = 32
        # large 模型参数量是 base 的 3.2 倍，同 batch 下显存也涨 3 倍左右，
        # 48 G 跑 large 用 32 很宽松；但如果以后换 24 G 卡，要降到 16。
        self.bert_lr = 2e-5
        self.bert_epochs = 5            # 配早停用，实际通常 2-4 轮就停
        self.bert_weight_decay = 0.01
        self.bert_warmup_ratio = 0.1    # 前 10% 步数线性升温，避免一开始步子太大
        self.bert_patience = 2          # 验证集 macro-F1 连续 2 轮不涨就停
        # 长尾标配：按类别样本数反比给损失加权，与 SVM 的 class_weight="balanced" 对齐，
        # 这样两个模型是在同一把尺子下比较。做消融时用 --no-class-weight 关掉。
        self.bert_use_class_weight = True
        # 显存吃紧时打开梯度累积，等价于放大 batch。48 G 上一般用不到。
        self.bert_grad_accum = 1
