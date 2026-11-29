# 文本分类项目索引

> 这个文件回答一个问题：**哪个文件跟哪一步是一伙的。**
> 目录按流水线阶段编号，一个阶段一个文件夹，每个阶段自带 `data/`、`save_model/`、`result/`。
> 格式参照教学项目的阶段划分习惯，加规则来自 Cookiecutter Data Science（数据分层、代码与产物分离）。

## 一、流水线（按执行顺序）

```
        原始数据 00-data/data/iflytek/
        train 12133 / dev 2599（官方 test 无标签）
                     │
                     │ 00-data/split_data.py
                     ▼
        00-data/data/iflytek_119/
        train 10919 / val 1214 / test 2599（dev 顶替 test）
                     │
       ┌─────────────┼──────────────────┐
       │             │                  │
  阶段1 SVM      阶段2 探针          阶段3 微调
       ▼             ▼                  ▼
  01-svm/        02-probe/          03-bert/
  data_pre-      encode.py          bert_train_and_eval.py
  processing.py  probe_classify.py  bert_predict.py
  svm_train.py                     ensemble.py
  svm_predict.py
       │             │                  │
       ▼             ▼                  ▼
  result/svm_*  result/probe_*    result/bert_*  ensemble_*
                                        │
                                        │ 阶段4 蒸馏（教师取自阶段3）
                                        ▼
                                   04-distill/
                                   model_distill.py
                                        │
                                        ▼
                                   result/distill_*
```

## 二、代码文件（10 个 .py）

| 文件 | 阶段 | 干什么 | 产出到哪 |
|---|---|---|---|
| `config.py` | 全部 | 唯一的配置入口：路径、超参、类别数 | — |
| `00-data/split_data.py` | 0 | 原始 train 切 90/10，dev 当 test | `00-data/data/iflytek_119/` |
| `01-svm/data_preprocessing.py` | 1 | jieba 分词 + 截断，缓存成 csv；对外提供 `tokenize()` | `01-svm/data/svm_cache/` |
| `01-svm/svm_train.py` | 1 | TF-IDF + LinearSVC 基线，训练并存模型 | `01-svm/save_model/`、`01-svm/result/` |
| `01-svm/svm_predict.py` | 1 | 加载 pkl 做预测（单条 / 批量 / 测试集复算） | 无（只读模型） |
| `02-probe/encode.py` | 2 | 冻结 BERT，导出 [CLS] 向量 | `02-probe/data/bert_feat/` |
| `02-probe/probe_classify.py` | 2 | 在冻结向量上跑六种分类器 | `02-probe/result/` |
| `03-bert/bert_train_and_eval.py` | 3 | 全参数微调（FGM / R-Drop / 标签平滑 / 多 seed） | `03-bert/save_model/cls_*`、`03-bert/result/` |
| `03-bert/bert_predict.py` | 3 | 加载微调权重做预测（单条 / 测试集复算） | 无（只读权重） |
| `03-bert/ensemble.py` | 3 | 多个模型的预测投票集成 | `03-bert/result/` |
| `04-distill/model_distill.py` | 4 | 教师 → BiLSTM 学生蒸馏 + 量化对比；`--no-distill` 走纯交叉熵对照（不加载教师） | `04-distill/save_model/`、`04-distill/result/` |

> 训练与预测分开：训练跑一次，预测要被反复调用。混在一起每次预测都得重新走一遍训练依赖。

## 三、目录职责

| 目录 | 放什么 | 能不能删 |
|---|---|---|
| `00-data/data/iflytek/` | 官方原始数据，**只读** | 不能 |
| `00-data/data/iflytek_119/` | 切分后的三份 jsonl + stats.json | 删了跑 `split_data.py` 重建 |
| `00-data/data/class_names.json` | 119 类中文名 | **不能删**，编号要和官方对齐 |
| `01-svm/data/svm_cache/` | 分词缓存 csv | 删了跑 `data_preprocessing.py` 重建（约 40 秒） |
| `01-svm/save_model/` | `svm_model.pkl` / `tfidf_model.pkl` | 删了重训（约 2 分钟） |
| `02-probe/data/bert_feat/` | [CLS] 向量 .npy | 删了跑 `encode.py` 重建（CPU 约 2 分钟） |
| `03-bert/save_model/pretrained/` | 预训练权重（1.7 GB） | 删了重新下载 |
| `03-bert/save_model/cls_*/` | 微调产物 | 删了重训（每个 4–11 分钟） |
| `04-distill/save_model/` | 学生权重 .pt | 删了重蒸馏 |

**预训练与微调分两层**：`pretrained/` 只读，`cls_*/` 是训练输出。别混。

## 四、结果文件命名

每个阶段的 `result/` 里，**看前缀就知道是哪种实验**：

| 前缀 | 阶段 | 举例 | 内容 |
|---|---|---|---|
| `svm_` | 1 | `svm_metrics.json` | 指标 |
| | | `svm_pred_test.jsonl` | 测试集逐条预测 |
| | | `svm_error_analysis.md` | 错例分析 |
| `probe_` | 2 | `probe_macbert.json` | 六种探针在某个 encoder 冻结向量上的成绩 |
| `bert_` | 3 | `bert_roberta-large_rdrop.json` | 一次微调的完整记录 |
| | | `bert_*_pred_test.jsonl` | 对应那次微调的逐条预测 |
| `ensemble_` | 3 | `ensemble_roberta-large_seed3.json` | 多模型投票结果 |
| `distill_` | 4 | `distill_roberta-large_rdrop_t4.json` | 蒸馏学生 + 量化对比 |

**`bert_` 的后缀对应训练开关**：

| 后缀 | 含义 |
|---|---|
| （无） | 基线 |
| `_l512` | 序列长度 512 |
| `_noweight` | 关掉 class_weight |
| `_fgm` | FGM 对抗训练 |
| `_rdrop` | R-Drop 正则 |
| `_ls` | 标签平滑 |
| `_s2026` / `_s7` | 换随机种子 |
| `_rdrop_s2026` | R-Drop + 换种子 |

## 五、文档

| 文件 | 用途 |
|---|---|
| `SUMMARY.md` | **全部实验结果的汇总**：主表、正则化消融、种子方差、集成、蒸馏、探针 |
| `RUNBOOK_GPU.md` | 开卡后按什么顺序敲命令、出问题怎么办 |
| [`../PLAN.md`](../PLAN.md) | 计划书（上一级目录）：为什么不做 TMF、约束条件、七周排期。**部分内容已过时**，以 `SUMMARY.md` 的实际结果为准 |

## 六、一条规则（以后新增文件照这个放）

- **代码**放进对应阶段的文件夹，不建多层包（项目小，过度分层反而难找）
- **一个阶段一个文件夹**，编号即执行顺序；只有被两个以上阶段共用的东西（`config.py`）才留在顶层
- **结果**一律进该阶段的 `result/`，文件名用 `阶段_对象_开关.扩展名`
- **中间产物**进该阶段的 `data/`，预处理缓存不进版本库
- **一次性的临时脚本**不进项目，放 `_tmp/`
