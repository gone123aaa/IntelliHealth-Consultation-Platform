# RAG 检索召回率评测

> 版本：v1.4（v1.3 + 扩充 21 题至 100 题）· 2026-12-31（含混合检索上线记录，见 §5.5）
> 评测工具：[`rag-eval/`](../rag-eval/README.md)（独立工程，核心只用 Python 标准库）
> 黄金集：`data/eval/rag_recall_golden.json`

## 1. 定位

三层评测体系的第一层——**只测检索，不测生成**：

| 层次 | 测什么 | 本仓库现状 |
|---|---|---|
| 第一层 Retriever | 该找的 Chunk 有没有被找出来、排第几 | **本文**（`rag-eval`） |
| 第二层 Context | 召回的上下文是否覆盖答案所需事实（LLM Judge） | 待做 |
| 第三层 答案 | 四模式回答质量、证据类型、引用 | 已有 `scripts/eval_modes.py` |

评测直接复用主项目的 `BgeM3Embedder + MilvusVectorStore + Bm25Index + HybridRetriever`，参数来自 `.env`，
与 `/v1/chat` 的 rag 链路同一套构造逻辑。

## 2. 独立评测工具 `rag-eval/`

核心只依赖 Python 标准库；任意 RAG 通过适配器接入：

- `jsonl:<文件>`：先把目标系统的检索结果录制下来回放；
- `http(s)://...`：通用 HTTP JSON 接口（请求体含 `id / question / query / top_k`）；
- `python:模块:函数`：直接调用 Python 函数；
- `xinglin`：本仓库专用适配器，支持 `online`（线上阈值路径）/ `raw`（阈值置 0 的原始排序）/ `bm25`（关键词兜底参照）。

详细用法见 [`rag-eval/README.md`](../rag-eval/README.md)。

```bash
cd rag-eval

# 离线单测（27 个，不需要外部服务）
python -m unittest discover -s tests -v

# 校验黄金集
python -m rag_eval validate --set ../data/eval/rag_recall_golden.json

# 导出块目录（供标注）
python -m rag_eval catalog --adapter xinglin --out ../var/rag_eval/chunk_catalog.md

# 跑评测（需先停掉后端，避免 Milvus Lite 文件被占用）
python -m rag_eval evaluate --set ../data/eval/rag_recall_golden.json \
  --adapter xinglin --variant online,raw,bm25 --ks 1,3,5,6,10 \
  --out ../var/rag_eval/xinglin
```

## 3. 黄金集 `data/eval/rag_recall_golden.json`

- 版本：`v1.4`（v1.1 已完成第二遍全文复核 79/79 通过；v1.2 修 q056 相关块；v1.3 修 q007 题型；v1.4 扩充 21 题至 100 题，新增 21 题已第二遍复核 21/21 通过）
- 题量：**100 题** = 90 道可答 + 10 道知识库外（无答案）
- 语料指纹：`xinglin_chunks`，791 块，`created_at 2026-12-04T14:46:42`，500 字/块、重叠 80、1024 维
- 覆盖 23 个文献主题（每主题 2–7 题）+ 知识库外

| 题型 | 题数 | 说明 |
|---|---:|---|
| 简单事实 | 56 | 单点事实/结论 |
| 多条件 | 22 | 需要两处以上共同支撑，或问「分别/各」 |
| 语义改写 | 5 | 口语化改写，不用原文措辞 |
| 关键词 | 3 | 关键词式问法 |
| 跨块 | 1 | 答案跨相邻 Chunk |
| 模糊口语 | 3 | 真实用户式含糊表达 |
| 无答案 | 10 | 知识库没有依据，不进 Recall 分母 |

**标注规则**（写在数据集 `note` 里）：

1. `relevant_chunk_ids` 标「承载答案的最小充分片段」；问结论/概述只标最小充分块（通常是摘要结果块）；
2. 问具体结果/数字时，问题必须带只在目标块出现的细节（指标名、剂量、分组时长等），避免与摘要块混淆；
3. 摘要/正文/结论多处重复时只标最小充分的一处；80 字重叠切块导致的重复，标包含完整答案的前一块；
4. 答案需要多处共同支撑时才标多个；无答案题 `answerable=false`、`relevant_chunk_ids=[]`；
5. 语料重建（切块/清洗/模型变化）后必须核对标注是否仍指向正确块，并更新 `corpus_fingerprint`。

**修订记录**：

| 版本 | 日期 | 内容 |
|---|---|---|
| v1.0-draft | 2026-12-31 | 初始 80 题（70 可答 + 10 无答案） |
| v1.1-draft | 2026-12-31 | 抽检 37/80 题（13 道失败题全查 + 14 道随机通过题 + 全部无答案题），批量修订 8 道失败题、删除重复题 q018，79 题；修订后剩余 5 道失败题均为抽检确认的真实漏召回 |
| v1.1 | 2026-12-31 | 第二遍全文复核（另一模型实例）：逐题读相关块原文核对参考答案，10 道无答案题做全语料关键词核验；79/79 通过，无需再改标注；复核记录见 `var/rag_eval/review_sheet.csv` |
| v1.2 | 2026-12-31 | Context Recall 评测发现 q056 相关块 `f2d55a88-004-003` 以「两者」回指、药物名在前一块，改为 `f2d55a88-004-002`（含 IL-17 中和抗体与 Ixekizumab 名称及 Collagen-I 结果）；其余题目不变 |
| v1.3 | 2026-12-31 | 抽查留档备注：q007 题型由「关键词」改为「简单事实」（完整问句，非关键词式问法），仅影响分组统计；整体指标与基线不变 |
| v1.4 | 2026-12-31 | 扩充 21 题（q081–q101，共 100 题），覆盖此前未出题的 9 篇文献；跳过两份内容重复的 NRP-1 文献；新增 21 题已由另一模型实例第二遍复核（21/21 通过） |

## 4. 指标口径

- **Recall@K**（宏平均为主，附微平均）：前 K 个命中覆盖了多少标准相关块；
- **Precision@K**（分母固定 K）、**MRR**、**NDCG@K**（二值相关性）；
- **诊断**：`detail.json` 里有逐题 `ranks` / `missing_ids`，`raw_hits.json` 保留逐题原始命中；
- **无答案题**：单独统计「仍有命中（被阈值放行）的比例」和平均命中条数；
- 适配器报错计为返回空并计入 `errors`。

## 5. 基线结果（2026-12-31，黄金集 v1.4）

配置（现行）：`min_score=0.60`、`recall_top_k=20`、`final_top_k=6`、`lexical_rerank=True`（过线候选按
RRF(dense 排名 + BM25 排名) 重排，不引入新候选，见 §5.5）；K = 1/3/5/6/10。

### 5.1 总体（v1.4，90 道可答题）

| 指标 | online（现行：0.60 + 重排） | raw（dense 原始排序） | bm25（对照） | dense-only@0.55（79 题旧） |
|---|---:|---:|---:|---:|
| Recall@1 | 48.9% | 48.3% | 51.7% | 50.0% |
| Recall@3 | 80.0% | 75.0% | 80.6% | 71.7% |
| Recall@5 | 90.0% | 83.9% | 91.7% | 81.9% |
| Recall@6（线上实际条数） | 92.8% | 85.0% | 92.8% | 83.3% |
| Recall@10 | 94.4% | 95.6% | 96.7% | 95.7% |
| NDCG@10 | 74.3% | 73.5% | 76.5% | 73.7% |
| MRR | 0.690 | 0.681 | 0.710 | 0.690 |
| 无答案题误召回率（10 题） | 20.0%（均 0.2 条） | 100% | 80.0% | 50.0%（均 4.8 条） |

现行 online 对比旧 dense-only@0.60（79 题目径，同阈值）：Recall@3 68.8%→78.3%（+9.5 pp）、Recall@5 79.0%→88.4%（+9.4 pp）、
Recall@6 80.4%→90.6%（+10.2 pp）、NDCG@10 71.4%→72.6、MRR 0.668→0.678，无答案题误召回保持 20% 不变。
`raw` 变体固定为 dense 原始排序（`lexical_rerank=False`），不受重排影响。

### 5.2 按题型（现行 online）

| 题型 | 题数 | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|---:|---:|---:|
| 简单事实 | 56 | 50.9% | 79.5% | 90.2% | 93.8% | 0.676 |
| 多条件 | 22 | 54.5% | 86.4% | 90.9% | 95.5% | 0.803 |
| 语义改写 | 5 | 30.0% | 70.0% | 90.0% | 100.0% | 0.617 |
| 关键词 | 3 | 66.7% | 100.0% | 100.0% | 100.0% | 0.778 |
| 模糊口语 | 3 | 0.0% | 66.7% | 100.0% | 100.0% | 0.361 |
| 跨块 | 1 | 0.0% | 0.0% | 0.0% | 50.0% | 0.111 |

模糊口语 Recall@3 从 0% 提到 66.7%、Recall@5 从 33.3% 提到 100%；跨块题仍是薄弱点。
当前未满分的 7 题：q011、q034、q035、q046、q051、q057、q058。

### 5.3 阈值扫描（现行重排 + 不同阈值）

| min_score | Recall@1 | Recall@3 | Recall@5 | Recall@6 | Recall@10 | 无答案题误召回率 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.45 | 50.0% | 82.2% | 92.2% | 95.0% | 98.3% | 100.0% |
| 0.55 | 50.0% | 82.2% | 92.2% | 95.0% | 97.2% | 50.0% |
| **0.60（现行）** | 48.9% | 80.0% | 90.0% | 92.8% | 94.4% | 20.0% |
| 0.65 | 44.4% | 73.3% | 81.7% | 84.4% | 85.6% | 0.0% |

**决定（2026-12-31）**：线上阈值设为 **0.60**（管理接口 `PATCH /v1/admin/config` 写入 `app_setting`
覆盖值并立即生效，`.env` 同步 `RETRIEVAL_MIN_SCORE = "0.60"` 作为默认）。0.55 可多拿 2.8pp Recall@10，
但无答案题误召回从 20% 回到 50%。

### 5.4 历史对比（dense-only@0.55 时代，已归档）

| 指标 | v1.0-draft（70 题） | v1.1-draft（69 题） | 变化 |
|---|---:|---:|---:|
| Recall@1 | 45.0% | 50.0% | +5.0 pp |
| Recall@3 | 65.7% | 71.7% | +6.0 pp |
| Recall@5 | 72.9% | 81.9% | +9.0 pp |
| Recall@6 | 74.3% | 83.3% | +9.0 pp |
| Recall@10 | 86.4% | 95.7% | +9.3 pp |
| NDCG@10 | 66.9% | 73.7% | +6.8 pp |
| MRR | 0.632 | 0.690 | +0.058 |
| 未完全召回题数 | 13 | 5 | −8 |

旧版报告归档：`var/rag_eval/xinglin_v1.0/`（v1.0 修订前）、`var/rag_eval/xinglin_v1.1_dense/`（v1.1 dense-only）、
`var/rag_eval/xinglin_v1.1/`（v1.1 重排基线）。

### 5.5 混合检索对照实验与上线（2026-12-31）

脚本：`rag-eval/experiments/hybrid_ab.py`（在 rag-eval 目录跑 `python -m experiments.hybrid_ab`），
结果：`var/rag_eval/hybrid_ab.md`。候选池 dense top20 × bm25 top20，输出 top10，RRF k=60：

| 方案 | Recall@3 | Recall@6 | Recall@10 | NDCG@10 | 无答案命中率 |
|---|---:|---:|---:|---:|---:|
| dense@0.55 | 75.0% | 85.0% | 95.6% | 73.5% | 50% |
| dense@0.60（旧线上） | 72.8% | 82.8% | 93.3% | 71.7% | 20% |
| bm25 | 80.6% | 92.8% | 96.7% | 76.5% | 80% |
| rrf（无阈值） | 82.2% | 95.0% | 98.3% | 76.6% | 100% |
| rrf_gated@0.55 | 82.2% | 95.0% | 97.2% | 76.3% | 50% |
| **rrf_gated@0.60（采用）** | **80.0%** | **92.8%** | **94.4%** | **74.3%** | **20%** |

结论：无阈值 RRF 召回最高但无答案题 10/10 都被塞入片段，不可用；**rrf_gated@0.60** 保持 dense 阈值把关
（候选集与旧线上相同），BM25 只对过线候选重排，无答案题行为完全不变，排序指标明显提升。
**已落到线上**：`HybridRetriever` 新增 `lexical_rerank`（默认开，配置 `RETRIEVAL_LEXICAL_RERANK`），
`raw` 评测变体显式关闭；BM25 重排时若不可用则静默保持 dense 原顺序，不标记降级。
单测见 `tests/test_retriever.py`（重排、阈值门控、关闭开关、BM25 故障回退）。

### 5.6 查询改写对照实验（2026-12-31，未上线）

脚本：`rag-eval/experiments/query_rewrite_ab.py`（DeepSeek `deepseek-flash`，temperature=0，改写缓存
`var/rag_eval/query_rewrites.json`），报告：`var/rag_eval/query_rewrite_ab.md`。
检索使用现行线上配置（0.60 + 过线重排，取 top10）：

| 方案 | Recall@1 | Recall@3 | Recall@6 | Recall@10 | NDCG@10 | MRR | 无答案命中率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原始问句 | 48.9% | 80.0% | 92.8% | 94.4% | 74.3% | 0.690 | 20.0% |
| 查询改写 | 46.1% | 80.0% | 91.1% | 93.3% | 72.2% | 0.664 | 30.0% |

分题型：语义改写 Recall@3 70%→90%、跨块 Recall@6 0%→50%、多条件 Recall@10 95.5%→97.7%；
但简单事实 Recall@3 79.5%→77.7%，模糊口语无变化（已 66.7%/100%），无答案题命中率升到 30%。
**结论：不建议全量启用查询改写**（整体 R@1/MRR/误召回变差，收益集中在 n=5/1 的小样本题型）；
如后续要做，可考虑只对明显口语化/低置信的问题按需改写。

**按需改写实验（2026-12-31，未上线）**：脚本 `rag-eval/experiments/query_rewrite_conditional.py`，
让 LLM 先判断 need_rewrite（仅口语化/模糊才改，清晰问题原样），100 题中触发 13 题。结果：

| 方案 | Recall@1 | Recall@3 | Recall@6 | Recall@10 | NDCG@10 | MRR | 无答案命中率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原始问句 | 48.9% | 80.0% | 92.8% | 94.4% | 74.3% | 0.690 | 20.0% |
| 按需改写 | 50.0% | 77.8% | 92.8% | 94.4% | 74.3% | 0.691 | 20.0% |

分题型：语义改写 R@1 30%→50% 但 R@3 70%→50%；模糊口语 R@3 66.7%→33.3%（R@6 不变）；
其余题型不变。**结论：按需改写同样无明显收益，不采用，线上维持原句检索。**
报告：`var/rag_eval/query_rewrite_conditional.md`，缓存 `query_rewrites_conditional.json`。

### 5.7 第二层评测：Context Recall（LLM Judge，2026-12-31）

脚本：`rag-eval/experiments/context_recall.py`；报告：`var/rag_eval/context_recall.md` +
`context_recall_detail.json`（缓存 `context_recall_cache.json`）。方法：对 90 道可答题，取现行线上
top-6 上下文（与喂给大模型的条数一致），让裁判模型把参考答案拆成原子事实、逐条判断能否被上下文直接支持
（同义改写算支持、常识推断不算），`Context Recall = 被支持事实数 / 事实总数`。

**总体：Context Recall 宏平均 94.3%**（全量覆盖 82 题、部分覆盖 5 题、零覆盖 3 题、判分失败 0）。

| 题型 | 题数 | Context Recall | 全量覆盖 |
|---|---:|---:|---:|
| 关键词 | 3 | 100.0% | 3/3 |
| 模糊口语 | 3 | 100.0% | 3/3 |
| 多条件 | 22 | 95.3% | 20/22 |
| 语义改写 | 5 | 93.3% | 4/5 |
| 简单事实 | 56 | 94.2% | 52/56 |
| 跨块 | 1 | 50.0% | 0/1 |

未完全覆盖 8 题：q046 0%、q057 0%、q058 0%（无上下文）、q056 33.3%、q011 50%、q035 62.5%、
q039 66.7%、q051 75%。解读：
- 与第一层 chunk Recall@6（90.6%）基本对齐，q046/q057/q058/q011/q035/q051 与漏召回题一致；
- q039 的 chunk 在 top10 内但不在 top6，第二层正确地反映了「排在第 6 名之外 = 模型看不到」；
- **q056 暴露标注问题**：相关块 `004-003` 用「两者」回指，药物名在 `004-002`——已在 v1.2 把 q056 相关块
  改为 `f2d55a88-004-002`；但现行检索 top-6 仍未召回该块，Context Recall 仍为 33.3%，属检索待优化项。

### 5.8 邻块扩展（small-to-big）实验与上线（2026-12-31）

脚本：`rag-eval/experiments/context_recall.py --expand-neighbors`；报告：`var/rag_eval/context_recall_neighbors.md`
+ `context_recall_neighbors_detail.json`。做法：每个 top-6 命中块附带同一文献阅读序前后各一块（去重），再让裁判按同一口径判 Context Recall。

| 指标 | 现行 top-6 | top-6 + 邻块扩展 |
|---|---:|---:|
| Context Recall（宏平均） | 94.3% | **96.3%（+2.0pp）** |
| 全量覆盖题数 | 82/90 | **86/90** |
| 部分覆盖 / 零覆盖 | 5 / 3 | 1 / 3 |

修复：q011 50%→100%、q035 62.5%→100%、q039 66.7%→100%、q051 75%→100%、q056 33.3%→66.7%；
剩余 q046/q057/q058 零覆盖（召回 top-6 里没有相关块），q056 邻块扩展后 66.7%。

**已落到线上 rag 提示词**：`config.retrieval_expand_neighbors`（默认开）→ `Bm25Index.neighbors()` 按阅读序找前后邻块
→ `RagAnswerService` 为每个命中收集邻块（跳过已是命中的块、去重、查询失败静默忽略）→ `build_context` 在命中块下方附
`↳ 相邻段落（第X页）：…`（邻块各截 200 字，不新增引用编号，证据卡片与引用映射不变）；事实护栏的核对上下文同步纳入邻块。
单测：`tests/test_bm25_index.py`（邻块顺序）、`tests/test_rag_service.py`（提示词含邻块、护栏上下文含邻块、去重、失败忽略）；
端到端冒烟 `eval_modes rag --limit 2` 降级率 0%。
注意：Context Recall 实验按完整块文本评测，线上 `build_context` 每块截断 300 字（邻块 200 字），实际线上上下文更短。

## 6. 发现与待办

1. 现行线上剩余 7 题未满分：q011（跨块）、q034、q035、q046、q051、q057、q058；其中 q046/q058 在 0.55 下可召回，
   属 0.60 阈值的代价。薄弱题型：跨块与模糊口语的 Recall@1。
2. 黄金集 v1.4：原有 79 题经两遍复核（v1.1 79/79 通过，v1.2 修 q056，v1.3 修 q007 题型）；新增 21 题（q081–q101）已完成第二遍复核（21/21 通过；q095 存在 OCR「铅→铂」字面问题，参考答案按原文并标注 note）；8 题抽查留档见 `var/rag_eval/spot_check_v1.2.*`。
3. 查询改写实验（§5.6）未达预期，不建议全量启用；Context Recall（§5.7）已跑通，可作为第二层常规评测。
4. v1.2 后 bm25 对照组在 q056 上不再满分（top10 未含 `004-002`），其余指标不变。
5. 邻块扩展已在 rag 提示词上线（§5.8），Context Recall 宏平均 94.3%→96.3%（v1.4 口径）；检索层基线（Recall@K）不受影响。
6. 下一步可选：人工抽查 10% 后合并分支；后续可把截断口径同步进 Context Recall 实验脚本；
   查询改写（全量与按需）两轮均无明显收益，暂不再投入，模糊口语/跨块优化可转向块边界与重排方向。

## 8. CI 与回归门禁（2026-12-31）

- **GitHub Actions**（`.github/workflows/test.yml`）：backend job 新增「运行 rag-eval 离线单测」步骤
  （`cd rag-eval && python -m unittest discover -s tests -v`，当前 36 个用例，纯标准库）。
- **基线快照**：`data/eval/rag_baseline.json`（黄金集 v1.4，含 `online` / `raw` / `bm25` 三个变体的指标）。
- **回归门禁**：`rag-eval evaluate ... --baseline ../data/eval/rag_baseline.json [--max-drop 0.02]`：
  - Recall / Precision / NDCG / MRR / micro Recall 类指标下降超过容差（默认 2pp）判失败；
  - 无答案题命中率、无答案平均条数、errors 上升超过容差判失败；
  - 数据集 `dataset_version` 不一致或运行了基线中没有的变体判失败；
  - 退出码 0 通过 / 1 失败 / 2 参数或文件错误。
- **本地验证**：用现行配置跑 `online` 对基线全部 OK（退出码 0）；用 `--min-score 0.65` 模拟退化时
  18 项 FAIL、退出码 1，门禁生效。`--save-baseline` 可在升级数据集或有意识改指标后重建快照。
- **Context Recall 基线**：`data/eval/rag_context_baseline.json`（黄金集 v1.4，`expand_neighbors=true`、`top_k=6`；
  Context Recall 96.3%、全量覆盖 86/90、按题型明细一并留存）。
- **Context Recall 门禁**（需要 LLM，本地执行）：在 `rag-eval/` 下运行
  `python -m experiments.context_recall --expand-neighbors --baseline ../data/eval/rag_context_baseline.json [--max-drop 0.02]`；
  比较 `overall.context_recall`，退化超过容差、数据集版本 / `expand_neighbors` / `top_k` 不一致时退出码 1；
  `--save-baseline ../data/eval/rag_context_baseline.json` 重建快照。
  本地验证：现行配置对基线 `96.3% → 96.3%` 通过（退出码 0）；`--max-drop -1` 模拟退化时退出码 1。
- 说明：完整 `xinglin` 评测依赖本地 Milvus / BGE-M3 / `.env`，CI 只跑离线单测；Context Recall
  门禁依赖 LLM 调用，同样不进 CI。

## 7. 产出文件

| 路径 | 内容 |
|---|---|
| `data/eval/rag_recall_golden.json` | 黄金集 v1.4（100 题） |
| `data/eval/rag_baseline.json` | v1.4 基线快照（online/raw/bm25，回归门禁用） |
| `data/eval/rag_context_baseline.json` | v1.4 Context Recall 基线（邻块扩展、top_k=6，第二层门禁用） |
| `var/rag_eval/chunk_catalog.md` | 791 块目录（标注用） |
| `var/rag_eval/xinglin/{online,raw,bm25}/` | 现行基线报告（0.60 + 重排；`report.md` / `detail.json` / `raw_hits.json`） |
| `var/rag_eval/xinglin/sweep_{0.45,0.55,0.60,0.65}/` | 现行重排下的阈值扫描报告 |
| `var/rag_eval/hybrid_ab.md` | 混合检索离线对照实验报告 |
| `var/rag_eval/query_rewrite_ab.md` · `query_rewrites.json` | 查询改写（全量）对照实验报告与改写缓存 |
| `var/rag_eval/query_rewrite_conditional.md` · `query_rewrites_conditional.json` | 查询改写（按需）对照实验报告与改写缓存 |
| `var/rag_eval/context_recall.md` · `context_recall_detail.json` | 第二层 Context Recall 报告与逐题事实明细 |
| `var/rag_eval/context_recall_neighbors.md` · `context_recall_neighbors_detail.json` | 邻块扩展（small-to-big）Context Recall 对照报告 |
| `var/rag_eval/xinglin_v1.0/` · `xinglin_v1.1_dense/` · `xinglin_v1.1/` | v1.0 / v1.1 归档（对比用） |
| `var/rag_eval/review_sheet.csv` · `review_sheet.md` | 复核清单（79 题，含相关块全文；结论已填：全部通过，附 14 条备注） |
