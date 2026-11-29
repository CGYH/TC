# 开卡后执行清单

> 目的：开卡那一刻起按小时计费（4090 48G ¥3.02/时），所以每一步都写死，
> 不要现场商量。照着敲，20 分钟内跑完 4 个模型，约 ¥1。
>
> 最后更新：2026-11-26

---

## 0. 先认清这台机器的事实

| 项 | 值 | 备注 |
|---|---|---|
| Python | `/usr/local/miniconda3/envs/py312/bin/python` (3.12.11) | **必须用这个**，系统 `python3` 没装 pip |
| torch | 2.13.0+cu132 | 绑 CUDA 13.2，需要较新驱动 |
| transformers | 5.16.1 | 已刻意对齐到本地版本 |
| 项目根 | `/root/tc` | |
| 预训练权重 | `/root/tc/03-bert/save_model/pretrained/` | |
| 磁盘 | 50 GB（`/` 和 `/root` 同一分区） | 无独立数据盘 |

**版本对齐是刻意的**：本地是 `transformers 5.16.1` / `sklearn 1.9.0` / `safetensors 0.8.0`，
云端必须一致，否则拉回来的权重和 pkl 可能加载不了。**不要随手 `pip install -U`。**

---

## 1. 开卡后第一件事：验 GPU（30 秒）

```bash
cd /root/tc
P=/usr/local/miniconda3/envs/py312/bin/python
$P -c "import torch; print('cuda:', torch.cuda.is_available()); print('ver:', torch.version.cuda); print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
free -g
nproc
df -h / | tail -1
```

### 判断分三种情况

**情况 A：`cuda: True`，内存 ≥ 16 GB** → 直接跳到第 2 步。

**情况 B：`cuda: False`** → torch 的 CUDA 13.2 和驱动不匹配。执行：

```bash
# 先看驱动撑到哪个 CUDA
nvidia-smi | head -4

# 驱动只到 12.x 的话，换成 cu124 的 torch（约 2.5 GB，5-10 分钟）
$P -m pip install --force-reinstall torch==2.13.0 --index-url https://download.pytorch.org/whl/cu124
$P -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

注意：换 torch 后**不要**顺带升级 transformers，那会破坏版本对齐。

**情况 C：内存还是 4 GB** → 2 核 4 G 跑不动 BERT 微调（模型 + 梯度 + AdamW 状态就要 1.6 GB，
再加 dataloader 会爆）。要么在控制台把实例规格调到 16 核 / 64 G（需先关机 → 升降配 → 再开机），
要么临时降 batch：

```bash
$P 03-bert/bert_train_and_eval.py macbert --batch 8
```

但 `--batch 8` 会让训练慢很多，能调规格就别将就。

---

## 2. 正式跑：4 个模型，按这个顺序

```bash
cd /root/tc
P=/usr/local/miniconda3/envs/py312/bin/python
```

### ① MacBERT-base（基线，3–5 分钟）

```bash
$P 03-bert/bert_train_and_eval.py macbert
```

**先跑它是有意的**：参数量最小、最快，用它确认「数据 → tokenizer → GPU → 存盘」整条通路没问题。
如果这个都跑不通，后面三个不用试。

预期（2026-11-26 实测）：val macro-F1 最佳约 0.456，test macro-F1 0.4207 / acc 0.5344（SVM 基线 0.4065）。
**别指望到 0.6**——CLUE 官榜上 BERT-base 也就 0.60，本项目 test 用的是 dev 顶替且长尾没过滤。

### ② Zhinao（原策略，5–8 分钟）

```bash
$P 03-bert/bert_train_and_eval.py zhinao
```

227M 参数（embedding 占一半），显存峰值约 6.6 GB @ batch 8，48 G 上 batch 32 没问题。

### ③ MacBERT-large（回答「large 值不值」，5–8 分钟）

```bash
$P 03-bert/bert_train_and_eval.py macbert-large
```

### ④ RoBERTa-wwm-ext-large（排除「只是 MacBERT 不适合放大」）

```bash
$P 03-bert/bert_train_and_eval.py roberta-large
```

**①②③④ 合计约 20 分钟，¥1。**

---

## 2.5 一次只跑一个（2026-11-26 实测）

**并行不加速。** 同样的 roberta-large 10 轮：

| 并发的任务数 | 每个任务每轮 | 有效吞吐 |
|---:|---:|---:|
| 1 个 | 62 秒 | 62 秒 |
| 2 个 | 248 秒 | 124 秒 |
| 3 个 | 377 秒 | 125 秒 |

**两个进程时 GPU 就饱和了，第三个纯拖累。** 判断能不能再塞一个，看的是**单跑时的 GPU 利用率（约 60–70%）**，不是看显存还剩多少——显存够和算力够是两件事。

实际用过的队列顺序（24 项、约 4.4 小时）：

```
2 模型 × 4 开关（基线 / R-Drop / FGM / 标签平滑）
  → roberta-large 补两个种子
  → 三种子投票集成
  → 蒸馏
```

并发还惹过事：FGM 在两个任务并行时显存冲到 48 GB 被 OOM 打断。**串行跑不会出这个问题。**

---

## 2.6 蒸馏 vs 不蒸馏对照（2026-11-28 新增，2–4 分钟）

**为什么做**：SUMMARY 第 10 节「蒸馏到 15M BiLSTM 后 macro-F1 掉 10.5 点」现在**无法归因**——
不知道是「蒸馏的信息损失」还是「学生容量不够」。跑一次同结构但不蒸馏的对照才能定性。

```bash
cd /root/tc
P=/usr/local/miniconda3/envs/py312/bin/python

# 纯交叉熵：不加载教师、不算软标签，其余（结构/数据/超参/lr/epoch）全部沿用蒸馏那次
$P 04-distill/model_distill.py --teacher roberta-large --teacher-suffix _rdrop \
   --no-distill --epochs 10 --batch 64 --lr 1e-3 --suffix _nodistill
```

省掉教师前向（原本约 1 分钟），所以比蒸馏快。

**怎么读结果**：

| 对照的 macro-F1 | 结论 |
|---|---|
| ≈ 0.348（与蒸馏持平） | 掉分是 **BiLSTM 容量**造成的，与蒸馏无关；「蒸馏破坏长尾」**不成立** |
| 明显低于 0.348 | 蒸馏其实**救了**长尾，之前的方向判断反了 |
| 明显高于 0.348 | 蒸馏**确实**拖累长尾，结论成立 |

三个结果对应三种完全不同的报告写法，所以这一跑必须做。

---

## 3. 看结果

每个模型跑完会在 `03-bert/result/` 和 `03-bert/save_model/` 下生成：

- `bert_{tag}.json` —— 全部指标、超参、耗时、显存峰值、长尾分桶
- `bert_{tag}_pred_test.jsonl` —— 测试集逐条预测（错例分析用）
- `03-bert/save_model/cls_{tag}/` —— 最佳权重（只存权重 + tokenizer，不含优化器状态）

快速横向对比：

```bash
$P - <<'PY'
import json, glob
rows = []
for f in sorted(glob.glob("03-bert/result/bert_*.json")):
    d = json.load(open(f))
    rows.append((d["tag"], d["params_m"], d["test"]["macro_f1"], d["test"]["accuracy"],
                 d["best_epoch"], d["train_minutes"], d["peak_gpu_mem_gb"]))
rows.sort(key=lambda r: -r[2])
print(f"{'tag':16s}{'参数M':>8s}{'macroF1':>10s}{'acc':>8s}{'epoch':>7s}{'分钟':>7s}{'显存G':>7s}")
for r in rows:
    print(f"{r[0]:16s}{r[1]:>8.0f}{r[2]:>10.4f}{r[3]:>8.4f}{r[4]:>7d}{r[5]:>7.1f}{r[6]:>7.1f}")
print()
print("SVM 基线  macro-F1 0.4065  acc 0.5475")
PY
```

---

## 4. 拉回本地（关机前必须做完）

**产物清单与体积**（预估）：

| 路径 | 内容 | 体积 |
|---|---|---|
| `*/result/*.json` | 指标，最关键 | 几 KB |
| `*/result/*_pred_test.jsonl` | 逐条预测 | 每个约 50 KB |
| `03-bert/save_model/cls_macbert/` | 权重 | 约 400 MB |

```powershell
# 在本地 Windows PowerShell 执行，不是实例里
python C:\code\word\_tmp\rdown.py
```

`rdown.py` 会把各阶段的 `result/*.json` 和 `*_pred_test.jsonl` 按前缀分到本地对应的
`01-svm/result/`、`02-probe/result/`、`03-bert/result/`、`04-distill/result/`。

权重**只拉 MacBERT 那一份**就够本地演示用（`03-bert/save_model/cls_macbert/`）。
两个 large 和 Zhinao 的权重拉回来本地 CPU 也跑不动，它们要的是数字，不是文件。

---

## 5. 关机前的检查

- [ ] 需要的结果已经拉到本地（`python _tmp\rdown.py`，会打印「下载完成 N 个文件」）
- [ ] 没在跑任何后台任务（`ps aux | grep python`）
- [ ] 记下实际耗时和费用

**关于关机与数据（2026-11-26 更正）**：

- **关机 ≠ 释放**。`StopCompShareInstance` 之后实例状态变 `Stopped`，**按秒计费停止**，数据保留 7 天（API 返回的 `ReleaseTime` = `StopTime` + 604800 秒）。
- **释放** 才会永久删除数据。两者不是一回事，别把释放当关机用。
- 之前的文档写「没有关机保留这一说」是错的，已更正。

---

## 6. 坑位备忘

| 坑 | 表现 | 处理 |
|---|---|---|
| 系统 python 没 pip | `No module named pip` | 用 `/usr/local/miniconda3/envs/py312/bin/python` |
| 版本漂移 | 拉回来的权重加载失败 | 不要 `pip install -U`，先比对版本表 |
| 磁盘只有 50 G | `No space left on device` | 别存 Trainer checkpoint，脚本已只存权重 |
| 无卡模式内存 4 G | 训练 OOM | 开卡后先 `free -g` 确认规格 |
| 实例释放 | 数据永久消失 | 拉完再释放，别把释放当关机 |
| `--smoke` 产出的权重 | `save_model/cls_*_smoke/` | 那是垃圾，可以删 |
