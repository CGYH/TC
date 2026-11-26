# class_names.json 来源说明

## 结论

`class_names.json` 是 **CLUE 官方分发包里自带的标签表**，不是社区整理、也不是根据样本推断的。
官方直接给出了 119 条 `label → label_des` 记录，我们只是原样转成 JSON 字典，未做任何人工改写。

## 主来源（官方定义）

- URL：<https://storage.googleapis.com/cluebenchmark/tasks/iflytek_public.zip>
  （CLUE 官方 iflytek 任务数据包，即 cluebenchmarks.com 上 IFLYTEK 任务的下载入口）
- 包内文件：`labels.json`（4979 字节）
- `labels.json` SHA256：`33EDD942FF7476C6B13415D327A9715ABB69988B39C0BD7AE829ADA6240AF3E9`
- 整包 SHA256：`C59B961B29F1D0BAD0C5E01AA62E4A61A80E9CFB980CE89B06C000851FBB3B06`
- 文件格式：每行一个 JSON 对象，共 119 行，0–118 连续无缺：

  ```json
  {"label": "0", "label_des": "打车"}
  {"label": "1", "label_des": "地图导航"}
  ...
  {"label": "118", "label_des": "其他"}
  ```

## 获取方式

1. `curl -L -o iflytek_public.zip https://storage.googleapis.com/cluebenchmark/tasks/iflytek_public.zip`
2. 解压得到 `train.json` / `dev.json` / `test.json` / `labels.json`
3. 读 `labels.json`，把每行 `{"label","label_des"}` 转成 `{"0":"打车", ...}` 写进 `class_names.json`
   （生成脚本按 0–118 顺序重建字典，键必须齐 119 个，缺一个就断言失败）

原始文件已原样留档在 `data/clue_iflytek_labels_raw.jsonl`（JSON Lines，官方 `labels.json` 的逐字节拷贝，仅供复核，代码不读它）。

## 交叉验证（三个独立角度，全部一致）

1. **官方原始数据自证**：`iflytek_public.zip` 里的 `train.json`（12133 行）与 `dev.json`（2599 行）
   每行都带 `label_des` 字段；把每行 `label → label_des` 与 `labels.json` 对撞，
   **12133 + 2599 行零处不一致**，且 train/dev 各自覆盖全部 119 个标签。
2. **第三方镜像**：HuggingFace 上的 `wyp/clue-iflytek`（<https://hf-mirror.com/datasets/wyp/clue-iflytek>）
   里的 `dev_2599.json` 同样带 `label_des`；由它独立推导出的 119 类映射与官方 `labels.json`
   **逐条完全相同**（119/119，0 差异）。
3. **文档描述**：ChineseGLUE 的 README 与 CLUE 官方任务说明都写着
   `"打车":0,"地图导航":1,"免费WIFI":2,"租车":3,…,"女性":115,"经营":116,"收款":117,"其他":118`，
   与本表在 8 个锚点上完全吻合（0/1/2/3/115/116/117/118）。

## 与本地数据是否同源（索引对齐）

本项目 `data/iflytek/train.jsonl`（12133 行）、`data/iflytek/dev.jsonl`（2599 行）
与官方 `train.json` / `dev.json` **逐行、按顺序完全一致**（label 与 sentence 两列全同）。
因此本地标签 0–118 的编号空间就是官方编号空间，`class_names.json` 的索引可以直接用。

## 没走通 / 不能用的方向（避免以后重复踩）

- **HuggingFace `clue/clue` 的 iflytek 配置**：其 `ClassLabel` 的 `names` 字段就是字符串
  `["0","1",...,"118"]`，**没有中文类别名**（本机 HF 缓存
  `~/.cache/huggingface/datasets/clue___clue/iflytek/.../dataset_info.json` 也是这样）。
  也就是说按「HF 的 ClassLabel names 最可能有答案」这条思路找下去是死路：HF 版本已经把
  `label_des` 列丢掉了，只剩下数字标签。相关提交：<https://huggingface.co/datasets/clue/clue>
- **`XiangPan/iflytek`**：仓库实际为空（只有 `.gitattributes`），无数据。
- **裸 GitHub raw**：本机直连 `raw.githubusercontent.com` 失败（连接被重置），需走
  `https://gh-proxy.com/raw.githubusercontent.com/...` 之类代理。

## 可信度评估

- **等级：官方定义（最高）**。来源是 CLUE 官方数据包内随数据一起下发的标签文件，与数据同源同版本。
- **无推断成分**：没有一个类名是"看样本猜的"。
- **不存在多源冲突**：找到的多个来源数值完全一致，无需取舍。

## 已知瑕疵（按官方原样保留，未修改）

官方表本身有若干用词/拼写不统一，属于原始数据遗留，为保持与标签定义一致，一律未改：

- `"90": "体育咨讯"` —— 疑为「体育资讯」的错别字，官方原文如此。
- `"63": "综合预定"` —— 通常写作「综合预订」。
- `"61": "语言(非英语)"` —— 半角括号，与其它条目风格不一致。
- `"2": "免费WIFI"` —— 大写 WIFI。
- 部分类名如 `"116": "经营"`、`"70": "工具"`、`"118": "其他"` 语义偏宽，做错误分析时建议配合样本看。

## 无法验证的部分

- `labels.json` 本身没有版本号、发布时间或签名字段；只能确认它和当前 `iflytek_public.zip`
  里 `train.json`/`dev.json` 的 `label_des` 完全自洽，且与第三方镜像一致。
- 官方包未说明 119 个标签的排序依据（大致按 出行→游戏→社交→内容→教育→旅游→生活服务→金融→影像→电商 的语义簇聚在一起，但这是观察，不是官方声明）。
