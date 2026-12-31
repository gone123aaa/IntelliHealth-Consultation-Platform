# rag-eval：独立 RAG 检索召回率评测

基于**标准 Chunk ID** 的检索层评测工具：读取黄金测试集，调用任意 RAG 的检索接口，
计算 Recall@K / Precision@K / MRR / NDCG@K，输出 Markdown 报告与逐题原始结果。

- 核心代码**只用 Python 标准库**，不依赖 LangChain / Milvus / 任何 RAG 框架；
- 评测对象通过**适配器**接入，换项目不改评测代码；
- 评测只做「问题 → top-k 命中」，不调用大模型生成，结果稳定可回归。

> 三条原则（来自测评方法）：没有标准答案和标准相关 Chunk 就测不准召回率；要同时看
> Recall@1/3/5/10 区分「找不到」和「排得靠后」；每次优化后用同一份测试集复测。

## 目录结构

```
rag-eval/
├── pyproject.toml
├── rag_eval/
│   ├── cli.py           # 命令行：evaluate / validate / catalog / info
│   ├── dataset.py       # 黄金集读取与校验
│   ├── metrics.py       # Recall@K / Precision@K / MRR / NDCG@K
│   ├── runner.py        # 逐题执行、汇总、分组统计
│   ├── report.py        # report.md / detail.json / raw_hits.json
│   ├── models.py        # Hit / GoldenItem / GoldenSet / QuestionResult
│   └── adapters/
│       ├── base.py      # 适配器基类与命中字段归一化
│       ├── jsonl.py     # 录制回放（任何 RAG 先把结果导出即可测）
│       ├── http.py      # 通用 HTTP JSON 接口
│       ├── callable.py  # python:模块:函数
│       └── xinglin.py   # 本仓库（大健康项目）文献检索适配器
├── examples/            # 示例黄金集与回放文件
└── tests/               # 离线单测
```

## 快速开始

```bash
cd rag-eval

# 离线单测（不需要任何外部服务）
python -m unittest discover -s tests -v

# 用示例回放文件跑一遍
python -m rag_eval evaluate \
  --set examples/golden.sample.json \
  --adapter jsonl:examples/hits.sample.jsonl \
  --ks 1,3,5 --out ../var/rag_eval/sample
```

产出在 `--out` 目录：`report.md`（汇总与失败案例）、`detail.json`（逐题指标）、
`raw_hits.json`（逐题完整命中，含文本，可当作下次的 jsonl 回放输入）。

## 黄金测试集格式

```json
{
  "dataset_version": "v1",
  "note": "说明",
  "corpus_fingerprint": {
    "collection": "xinglin_chunks",
    "chunk_count": 791,
    "created_at": "2026-12-04T14:46:42",
    "chunk_size": 500,
    "chunk_overlap": 80
  },
  "items": [
    {
      "id": "q001",
      "question": "问题原文",
      "relevant_chunk_ids": ["0f8c7aa0-001-000"],
      "answerable": true,
      "category": "简单事实",
      "topic": "主题",
      "reference": "参考答案（可选）"
    },
    {
      "id": "q099",
      "question": "知识库外的问题",
      "relevant_chunk_ids": [],
      "answerable": false,
      "category": "无答案"
    }
  ]
}
```

规则（`validate` 会检查）：

- `id` 唯一，`question` 非空；
- `answerable=true` 必须有至少一个 `relevant_chunk_ids`；`answerable=false` 必须为空；
- 省略 `answerable` 时按 `relevant_chunk_ids` 是否为空推断；
- **无答案题不进 Recall 分母**，单独统计「仍有命中」的比例（阈值误召回率）；
- `corpus_fingerprint` 记录标注时的语料版本；重建索引或改了切块参数后要重新核对标注。

## 指标口径

| 指标 | 含义 |
| --- | --- |
| Recall@K | 前 K 个命中覆盖了多少标准相关块；默认报**宏平均**（每题等权），附微平均 |
| Precision@K | 前 K 个命中里相关块占比（分母固定为 K） |
| MRR | 第一个相关块排名的倒数均值 |
| NDCG@K | 二值相关性，按 1/log2(rank+1) 折损 |
| 无答案题命中率 | 知识库外题目仍返回命中的比例；只对带阈值过滤的适配器有意义 |
| 诊断信息 | 每题的 `ranks`（标准块实际排第几）、`missing_ids`、`raw_hits.json` |

适配器报错的题目记为「检索返回空」并计 0 分，同时计入 `errors`，不会被静默忽略。

## 接入其他 RAG（四种方式）

适配器只需要回答一件事：**给定问题，返回按排名排列的 top_k 命中**，每条命中至少带
`chunk_id`（与黄金集同一套 ID 体系），可选 `score / text / source / page / title`。
字段别名见 `adapters/base.py`（`id`、`content`、`similarity`、`file`、`page_no` 等也能自动识别）。

### 1. 录制回放（推荐先用这个）

先把目标 RAG 对每个问题的检索结果导出为 JSONL：

```json
{"id": "q001", "question": "问题", "hits": [{"chunk_id": "c1", "score": 0.82, "text": "..."}]}
```

```bash
python -m rag_eval evaluate --set golden.json --adapter jsonl:hits.jsonl
```

### 2. HTTP 接口

```bash
python -m rag_eval evaluate --set golden.json \
  --adapter https://rag.example.com/retrieve \
  --header "Authorization: Bearer xxx" --timeout 30
```

请求体为 `{"id", "question", "query", "top_k"}`；响应可以是 `{"hits": [...]}` 数组、
直接数组，或外壳键为 `results / chunks / documents / items / data`。

### 3. Python 函数

```bash
python -m rag_eval evaluate --set golden.json --adapter python:my_rag.retrieval:search
```

函数签名支持 `search(question=..., top_k=...)`、`search(query=..., top_k=...)` 或
`search(question, top_k)`，返回值同上述命中格式。

### 4. 写一个专用适配器

继承 `rag_eval.adapters.base.RetrieverAdapter`，实现 `retrieve(item, top_k, variant)`；
需要导出块目录供标注时再实现 `catalog()`，需要记录配置快照时实现 `describe()`。
参考 `adapters/xinglin.py`。

## 本项目适配器：xinglin

不复制检索逻辑，直接按主项目 `.env` 构造同一套 `BgeM3Embedder + MilvusVectorStore +
Bm25Index + HybridRetriever`。请用主项目的 Python 环境运行，并在主项目目录内（或设置
`XINGLIN_PROJECT_ROOT`）。

| 变体 | 含义 |
| --- | --- |
| `online` | 线上真实路径：dense 单路 + 相似度阈值（默认 0.55）+ 截断，参数同主项目 |
| `raw` | dense 原始排序：阈值置 0，看排序上限，用来区分「找不到」与「被阈值拦掉」 |
| `bm25` | 关键词路（线上仅向量兜底时使用），仅作诊断参照 |

```bash
# 从主项目根目录进入 rag-eval
cd rag-eval

# 导出块目录，供人工标注 relevant_chunk_ids
python -m rag_eval catalog --adapter xinglin --out ../var/rag_eval/chunk_catalog.md

# 校验数据集
python -m rag_eval validate --set ../data/eval/rag_recall_golden.json

# 线上视图 + 原始视图一起跑
python -m rag_eval evaluate --set ../data/eval/rag_recall_golden.json \
  --adapter xinglin --variant online,raw --ks 1,3,5,6,10 \
  --out ../var/rag_eval/xinglin --verbose
```

注意：Milvus Lite 是本地文件数据库，跑 `xinglin` 适配器前请先停掉正在运行的后端服务，
否则索引文件可能被占用。

## 命令行参数

```
evaluate --set <黄金集> --adapter <描述符> [--variant ...] [--ks 1,3,5,10] [--top-k N]
         [--out DIR] [--max-failures N] [--verbose]
         [--min-score F] [--recall-top-k N] [--final-top-k N] [--timeout S] [--header K:V]
validate --set <黄金集>
catalog  --adapter <描述符> [--out FILE] [--format md|json]
info     --adapter <描述符>
```

- `--ks` 默认 `1,3,5,10`；`--top-k` 默认 `max(ks)`，不能小于 `max(ks)`；
- `--variant` 可用逗号分隔多个，输出写到 `<out>/<variant>/`；
- `--min-score` 可覆盖线上阈值做敏感性分析（例如 `0.45` / `0.65`）；
- `--baseline <文件>` 评测后与基线快照对比并做回归门禁；`--max-drop` 调整容差（默认 0.02 = 2pp）；
- `--save-baseline <文件>` 把本次结果保存为基线快照（升级黄金集或有意识改指标后重建）。

## 基线快照与回归门禁

基线 JSON 记录各变体的指标快照（见 `data/eval/rag_baseline.json`）。门禁规则：

- Recall / Precision / NDCG / MRR / micro Recall 类指标**下降**超过容差判失败；
- 无答案题命中率、无答案平均条数、errors **上升**超过容差判失败；
- 数据集 `dataset_version` 与基线不一致判失败（先重建基线）；
- 运行了基线里没有的变体也判失败。

```bash
# 回归门禁（退出码：0 通过 / 1 失败 / 2 参数或文件错误）
python -m rag_eval evaluate --set ../data/eval/rag_recall_golden.json \
  --adapter xinglin --variant online --ks 1,3,5,6,10 \
  --baseline ../data/eval/rag_baseline.json --max-drop 0.02

# 重建基线（如升级黄金集版本后）
python -m rag_eval evaluate --set ../data/eval/rag_recall_golden.json \
  --adapter xinglin --variant online,raw,bm25 --ks 1,3,5,6,10 \
  --out ../var/rag_eval/xinglin --save-baseline ../data/eval/rag_baseline.json
```

CI（`.github/workflows/test.yml`）只跑离线单测 `python -m unittest discover -s tests -v`；
完整 `xinglin` 评测依赖本地 Milvus / BGE-M3 数据和 `.env`，需本地或带数据的流水线执行。
