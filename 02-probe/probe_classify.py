# -*- coding: utf-8 -*-
"""在冻结的 BERT 向量上，用四种方式做分类，比较效果。

四种方式（encoder 全部不动，只换"怎么用这些向量"）：
    1. 线性探针  学 119 套权重，靠"每类关心什么特征"来判
    2. kNN       不学，直接找最像的 k 条训练样本投票
    3. 原型法    每类算一个平均向量，判给最近的那个
    4. 混合      头部类用线性探针，尾部类用原型法

为什么要做这一组：
    冻结 encoder 之后，效果好坏只取决于"向量本身有多好"和"分类策略多合适"。
    这组数字能回答两个问题：
      - 预训练向量本身够不够用？（对比 TF-IDF 的 0.4065）
      - 提升是来自向量质量，还是来自分类策略？

用法：
    python probe_classify.py macbert
    python probe_classify.py zhinao
"""
import json
import sys
import time

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier

from pathlib import Path

# 本文件在阶段子目录里，config.py 在上一级；把项目根加进搜索路径才能 import。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config

config = Config()


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def load_split(tag, split):
    """读向量和标签。标签从原始 jsonl 读，保证顺序和编码时一致。"""
    X = np.load(config.feature_dir / f"{tag}_{split}.npy")
    path = {"train": config.train_datapath,
            "val": config.val_datapath,
            "test": config.test_datapath}[split]
    y = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                y.append(json.loads(line)["label"])
    assert len(X) == len(y), f"{split} 向量数 {len(X)} 和标签数 {len(y)} 对不上"
    return X, np.array(y)


def l2_normalize(X):
    """把每个向量缩放到长度 1。

    余弦相似度只看"方向"不看"长度"，归一化之后点积就等于余弦相似度。
    原型法和 kNN 都靠"距离/相似度"，所以必须先归一化。
    """
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def evaluate(y_true, y_pred, name, train_counts):
    """算指标 + 分桶，返回 dict。"""
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    per_class = f1_score(y_true, y_pred, average=None,
                         labels=list(range(config.num_labels)), zero_division=0)

    buckets = {}
    for lo, hi, label in [(1, 10, "<10"), (10, 30, "10-30"), (30, 100, "30-100"),
                          (100, 300, "100-300"), (300, 10**9, ">300")]:
        idx = [c for c in range(config.num_labels)
               if lo <= train_counts.get(c, 0) < hi]
        if idx:
            buckets[label] = {
                "n_class": len(idx),
                "avg_f1": float(np.mean([per_class[c] for c in idx])),
            }

    print(f"  {name:<12} macro-F1={macro_f1:.4f}  acc={acc:.4f}   "
          f"分桶: " + "  ".join(f"{k}={v['avg_f1']:.3f}" for k, v in buckets.items()))

    return {
        "name": name,
        "macro_f1": float(macro_f1),
        "accuracy": float(acc),
        "per_class_f1": [float(x) for x in per_class],
        "buckets": buckets,
    }


def main(tag):
    t_all = time.time()
    print(f"=== 在 {tag} 的冻结向量上做分类 ===")
    Xtr, ytr = load_split(tag, "train")
    Xva, yva = load_split(tag, "val")
    Xte, yte = load_split(tag, "test")
    print(f"train {Xtr.shape}  val {Xva.shape}  test {Xte.shape}")

    train_counts = {int(c): int((ytr == c).sum()) for c in np.unique(ytr)}
    results = []

    # ------------------------------------------------------------------
    # 1. 线性探针：学 119 套权重
    # ------------------------------------------------------------------
    print("\n[1] 线性探针（LogisticRegression）")
    t0 = time.time()
    clf = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")
    clf.fit(Xtr, ytr)
    print(f"    训练耗时 {time.time()-t0:.0f}s")
    pred_lr = clf.predict(Xte)
    results.append(evaluate(yte, pred_lr, "linear", train_counts))

    # ------------------------------------------------------------------
    # 2. kNN：降维到 50 维再找邻居
    # ------------------------------------------------------------------
    print("\n[2] kNN（PCA 降到 50 维）")
    t0 = time.time()
    pca = PCA(n_components=50, random_state=config.seed)
    Ztr = pca.fit_transform(l2_normalize(Xtr))
    Zte = pca.transform(l2_normalize(Xte))
    print(f"    PCA 耗时 {time.time()-t0:.0f}s，"
          f"保留方差 {pca.explained_variance_ratio_.sum()*100:.1f}%")
    for k in (5, 15, 25):
        t0 = time.time()
        knn = KNeighborsClassifier(n_neighbors=k, metric="cosine", n_jobs=-1)
        knn.fit(Ztr, ytr)
        pred = knn.predict(Zte)
        results.append(evaluate(yte, pred, f"knn-{k}", train_counts))
        print(f"        (k={k} 耗时 {time.time()-t0:.0f}s)")

    # ------------------------------------------------------------------
    # 3. 原型法：每类一个平均向量
    # ------------------------------------------------------------------
    print("\n[3] 原型法（每类均值 + 余弦相似度）")
    t0 = time.time()
    classes = np.unique(ytr)
    Xtr_n = l2_normalize(Xtr)
    Xte_n = l2_normalize(Xte)
    protos = np.stack([Xtr_n[ytr == c].mean(axis=0) for c in classes])
    protos = l2_normalize(protos)
    sims = Xte_n @ protos.T                       # (n_test, n_class)
    pred_proto = classes[sims.argmax(axis=1)]
    print(f"    耗时 {time.time()-t0:.0f}s")
    results.append(evaluate(yte, pred_proto, "prototype", train_counts))

    # ------------------------------------------------------------------
    # 4. 混合：头部类信线性探针，尾部类信原型法
    # ------------------------------------------------------------------
    # 规则：如果原型法判成"尾部类"（训练样本 < 30 条），就采用原型法的判断；
    #      否则采用线性探针的判断。
    # 道理：线性探针的权重被头部类主导，对尾部类不可靠；
    #      原型法不学权重，尾部类也能给一个"大致方向"。
    print("\n[4] 混合策略（头部=线性探针 / 尾部=原型法，阈值 30 条）")
    head = {c for c in classes if train_counts.get(int(c), 0) >= 30}
    pred_mix = np.array([
        pred_proto[i] if int(pred_proto[i]) not in head else pred_lr[i]
        for i in range(len(yte))
    ])
    print(f"    头部类 {len(head)} 个，尾部类 {len(classes)-len(head)} 个")
    results.append(evaluate(yte, pred_mix, "hybrid", train_counts))

    # ------------------------------------------------------------------
    # 保存
    # ------------------------------------------------------------------
    out = {
        "encoder": tag,
        "feature_dim": int(Xtr.shape[1]),
        "sizes": {"train": len(ytr), "val": len(yva), "test": len(yte)},
        "results": results,
        "train_counts": train_counts,
        "elapsed_sec": round(time.time() - t_all),
    }
    path = config.probe_result_dir / f"probe_{tag}.json"
    config.probe_result_dir.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n总耗时 {time.time()-t_all:.0f}s  已保存 {path.name}")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("用法: python probe_classify.py macbert|zhinao")
        sys.exit(1)
    main(sys.argv[1])
