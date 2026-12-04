# RAG 全流程：从文档清洗到带引用的回答

> 状态：**已实施**（离线入库 2026-12-01，在线链路 2026-12-03 改过一次）。
> 本文只描述 `rag` 这一条路，不涉及图谱、融合、工具。
> **与 `docs/07` §4.1 冲突时以本文为准**：那里的「dense + BM25 双路 → RRF 融合」已经不在线上了，
> 现在正常路径只走向量单路，BM25 只在向量路故障时兜底（§3.2 说明原因）。

| 项 | 值 |
| --- | --- |
| 文档编号 | 09 |
| 版本 | v1.0（按 2026-12-04 的代码与 manifest 实测重写） |
| 涉及后端 | `infrastructure/{ingest,pdf_loader,embeddings,milvus_store,bm25_index}.py`、`domain/rag/`、`application/{rag_service,reindex}.py` |
| 涉及前端 | 控制台的「文献」模式、答案里的 `[n]` 引用与「依据」折叠块 |
| 不动的东西 | 语料文件、图谱数据、`hybrid` / `agent` 的编排 |

---

## 0. 先看结论

| 事实 | 值 | 来源 |
| --- | --- | --- |
| 语料 | 25 篇 PDF（26 篇里 1 篇整篇编码损坏被跳过），200 页 | `var/ingest_manifest.json` |
| 切块 | **791 块**（500 字/块，重叠 80，按句边界） | 同上 |
| 向量 | BGE-M3 本地，1024 维，COSINE | `config.py`、`embeddings.py` |
| 一次全量重建 | **908.4 秒（约 15 分钟）** | manifest `report.elapsed_s` |
| 在线召回 | 向量 top-20 → 阈值 0.55 → 取 6 | `retriever.py` |
| 生成 | temperature=0.2，≤900 字，必须带 `[n]` | `prompt.py`、`rag_service.py` |
| 依据核对 | 第二次模型调用（FactGuardrail），失败不阻断 | `fact_guardrail.py` |

---

## 1. 一张图

```
离线（重建时跑一次）                                   在线（每次提问）

data/大健康资料文档/*.pdf                              question
   │ list_pdfs()                                        │ qa_service.answer(mode=rag)
   ▼                                                    ▼
pdf_loader.load_pdf()      pymupdf 逐页取文本        RagExecutor.run()
   │ (页码, 文本)，空页丢弃                            │
   ▼                                                    ▼
chunker.build_chunks()     RagAnswerService.answer()
   │ 句子聚合 500/80                                   │
   ▼                                                    ▼
BgeM3Embedder.embed_documents()                     HybridRetriever.retrieve()
   │ 1024 维，normalize                                │ embed_query → Milvus.search(20)
   ▼                                                    │ → 0.55 过滤 → 取 6
MilvusVectorStore.upsert()                             │ （BM25 只在向量路抛错时兜底）
   │ xinglin_chunks                                   ▼
   ▼                                                build_user_prompt()
Bm25Index.build()                                      │ [1]（来源，第x页）正文…
   │ jieba + BM25Okapi                                 ▼
   ▼                                                LLM.complete(temperature=0.2)
var/bm25_index.json                                    │ 失败 → 原文摘录
var/ingest_manifest.json                               ▼
                                                    sanitize_citations() → [n] 清洗
                                                       ▼
                                                    FactGuardrail.check() → notes
                                                       ▼
                                                    Answer(text, evidence, timings)
```

---

## 2. 离线：从 PDF 到索引

### 2.1 语料

- 目录：`data/大健康资料文档`（`settings.data_dir`），**递归**扫 `*.pdf`（`list_pdfs`，按路径排序）。
- 当前 26 篇、205 页，主题集中在高血压、糖尿病、肥胖与代谢、围术期与麻醉，其中相当一部分是**英文期刊论文的中文标题**与基础研究（机制类），不是面向患者的科普。
- 其中 1 篇（「尿酸与肾素-血管紧张素系统…」）**整篇 5 页编码损坏**，清洗后无剩余页，重建时被整篇跳过——所以最终入库是 25 篇、200 页。
- 语料里有一对近似重复：`…血浆可溶性NRP-1与SOD浓度的变化_NormalPdf (1).pdf` 与不带 `(1)` 的那份，**两份都进了库**（没有去重）。

### 2.2 文档清洗：只有 5 条规则，而且都是「宁可少删」

清洗模块是 `domain/rag/cleaning.py`，在抽块之后、切块之前跑。逐页抽块由
`pdf_loader.load_pdf_blocks()` 完成（`get_text("blocks")`，保留 bbox）。

| 规则 | 判定 | 参数 |
| --- | --- | --- |
| 乱码页 | 整页汉字占比 < 0.2% 且页内 ≥200 字 → 整页丢弃 | `GARBLED_CJK_SHARE` |
| 页眉页脚 | 同一文档里**跨页重复**的行（去数字、去空白后比对），出现在 ≥30% 页且 ≥3 页 | `HEAD_SHARE` / `HEAD_MIN_PAGES` |
| 页眉整块 | 块内过半行是页眉页脚 → 整块丢弃（标题页的刊头常与正文挤在同一块） | `HEAD_BLOCK_SHARE` |
| 参考文献 | 命中 `参考文献 / References` 标题块，且位于全文后 50% → 从该块起整段剥离 | `REF_TAIL_SHARE` |
| 断行合并 | 英文行尾 `-` + 下一行小写字母 → 合并 | — |

几个刻意的取舍：

- **乱码页的判据是「没有汉字」，不是「可疑字符多」**。实测那篇坏掉的 PDF 抽出来
  汉字占比 0.000，而正常页最低 0.003，中间有清晰空隙；反过来，「标点被映射成
  `!"#`」的页汉字照样可读（`!"#$ 糖尿病是冠心病的独立危险因素`），这种页只损失
  标点，丢整页反而是损失更大的错。
- **页眉靠「跨页重复」识别，不靠「前 N 行」**：本语料的刊头有时独立成块、有时与
  标题挤在一起，按位置切会误伤正文。
- **参考文献只切「后 50% 且命中标题块」**：正文里也有「参考文献」小节标题，
  在前半部分时不能切。实测切点前是结论段、切点后第一块正是 `参考文献`。
- **不做双栏重排**。95/205 页是双栏，但 PyMuPDF 默认按内容流输出，本语料的内容流
  本身就是「先左栏、后右栏」，实测交错块为 0。真正制造交错的是 `sort=True`
  （按 y 排序把两栏同一视觉行并成一行），所以代码里明确不用它，并有一条测试钉住。

### 2.2.1 清洗实测（dry-run，`var/clean_dryrun.py`）

| 项 | 数值 |
| --- | --- |
| 页数 | 205 |
| 丢弃的乱码页 | 5（整篇「尿酸与肾素-血管紧张素系统…」编码损坏） |
| 删掉的重复行 | 217 |
| 切掉的参考文献块 | 2972 |
| 合并的断行 | 63 |
| 块数 | 1132 → **791** |

块数下降主要来自参考文献剥离与「重叠改为完整尾句」——重叠不再按字符重复，
相邻块不再共享半句话。

### 2.2.2 已知没做的事

- 页眉页脚只处理「跨页重复」的行，单页独有的广告位、脚注不处理。
- 图表标题、公式、作者单位原样保留。
- 全角/半角、繁简、术语归一不做（`normalize_text` 只用于缓存 key 与实体匹配）。
- 扫描版 PDF 抽不到文本会被整篇跳过（本次 1 篇：编码损坏，5 页全被规则丢掉）。
- 有一篇文献的标点被字体映射成了 `!"#`（汉字可读），没有修复——修它要猜标点，
  猜错比留噪声更糟。

### 2.3 切片

`ChunkingConfig(size=500, overlap=80, min_chars=80)`，两个值来自 `settings.chunk_size` / `chunk_overlap`。

| 规则 | 实现 |
| --- | --- |
| 切分单位 | 句子（按行 + 句末标点切），句子不拆开 |
| 单块上限 | 500 字，**软上限**：再加一句就超才落块；单句本身超 500 时会溢出 |
| 重叠 | 落块后取上一块**完整尾句**（累计 ≤80 字）作为下一块开头；一句都放不下时不重叠 |
| 碎片 | 短于 80 字的块直接丢弃（小标题、表格单元会这样消失） |
| 跨页 | **不合并**：`build_chunks` 逐页循环，一块不会横跨两页 |
| 块 ID | `sha1(来源文件名)[:8]-页码3位-序号3位`，如 `3f2a1b9c-007-002` |

实测分布（1277 块）：最短 83 字、中位 482、最长 500、平均 447.7 字。重叠文本在索引里是真实重复的，两条命中可能来自同一段。

跨页不合并是个有意的取舍：页码要准（引用要能翻回去），代价是跨页的句子会被切开。

### 2.4 向量化

- 模型：本地 `models/bge-m3`，`SentenceTransformer(..., trust_remote_code=True)`，**CPU**（`embedding_device="cpu"`）。
- 维度：1024（`embedding_dim`），`normalize_embeddings=True` → 向量已归一化，配合 COSINE 度量。
- 批大小有两层：`ingest(batch_size=32)` 控制「一批写一次 Milvus」，`embedder` 内部按 `settings.embedding_batch_size=8` 编码。
- 懒加载：模型在首次编码时才加载；`warmup()` 的注释记「CPU 上实测 12–22 秒」，`var/server.out.log` 里有一次 **23.0 秒**的实测。启动预热会把它挪出请求路径。
- 模型目录约 4.6 GB。
- 无缓存、无增量：每次都重算全部 1277 块，这也是 31 分钟耗时的主因。

### 2.5 写 Milvus Lite

| 项 | 值 |
| --- | --- |
| 后端 | Milvus Lite（本地文件，无独立服务），路径 `var/milvus_corpus.db`（`MILVUS_PATH`） |
| 集合 | `xinglin_chunks`（`.env` 覆盖；代码默认 `medical_chunks`） |
| 索引 | `AUTOINDEX`，度量 `COSINE` |
| 字段 | `id`(VARCHAR, 主键=块 ID)、`vector`(FLOAT_VECTOR 1024)、`text`、`source`、`page`(INT64)、`title` |
| 写入 | `upsert`，主键是块 ID → **同 ID 重复写入是覆盖**，所以重跑不会翻倍 |

`text` 字段上限 65535 字符、`source`/`title` 512 字符，超长截断（切片本身 500 字，实际碰不到）。

### 2.6 BM25 稀疏索引

| 项 | 值 |
| --- | --- |
| 分词 | jieba `lcut`（默认词典，无自定义），过滤单字、纯标点、25 个停用词（含「患者」「治疗」这类在医疗语料里几乎无区分度的词） |
| 参数 | `BM25Okapi(corpus)` **用库默认**：k1=1.5、b=0.75，没有针对语料调参 |
| 规模 | 1277 文档 / 112,429 词项 / 均 88 词，索引文件 2.42 MB |
| 持久化 | `var/bm25_index.json`，先写 `.tmp` 再 `replace` 原子替换 |
| 加载 | 懒加载；`reload()` 强制重读（重建后不重载会一直用旧索引） |
| 检索 | 分数 > 0 才保留，取 top-k |

BM25 建了、维护了，但**在线正常路径不用它**（见 §3.2）。

### 2.7 重建与运维

**两个入口**：

```powershell
# 1) 命令行（进程内同步跑，打印 JSON 报告）
python -m contexts.medical_qa.cli ingest --reset

# 2) 管理端（后台线程，立刻 202）
POST /v1/admin/reindex
GET  /v1/admin/reindex      # 查进度
```

- **全量**：`reset=True` 固定传死，没有增量；`ingest` 先 `store.reset()` 删集合再重建。
- **防重**：进程内状态 + `threading.Lock`；跨进程用 `var/reindex.lock`（`O_CREAT|O_EXCL` 写 pid，残留锁按 `psutil.pid_exists` 或 mtime > 2 小时判断）。已在跑时第二次调用返回 `already_running`。
- **进度**：按批回调 `(已处理, 总数)`，状态接口可轮询。
- **产物**：`var/ingest_manifest.json`，记录时间、模型、维度、集合、切块参数、文件清单与统计报告——**本文所有数字都来自它**。
- **成功后**：`bm25.reload()` + `qa.clear_cache()`（`container.py:234-243`）；钩子异常只记 warning。
- **失败后**：`ok=false` 带异常类名，写管理员可见的异常日志（`AppStore.record_error(code="reindex_failed")`）；**不回滚已写入的向量，也不更新 manifest**——`last_build` 仍显示上一次成功的记录。
- **启动预热不建索引**：`lifespan` 只加载既有产物（实体目录、embedding、检索器），缺产物时 warning 跳过，不会自动 ingest。

⚠️ **重建窗口内会检索到空集合**：`reset()` 先删集合，然后要跑 31 分钟。这段时间在线 `rag` 请求命中空/半建集合，召回为 0，用户看到的是「现有资料中没有找到」。演示或评审前不要触发重建。

---

## 3. 在线：从问题到带引用的答案

### 3.1 入口

```
POST /v1/chat {mode:"rag"}
  └─ qa_service.answer()          有上文时先用改写后的问句（resolved）
      └─ RagExecutor.run()        只做包装：补 mode / timings / notes
          └─ RagAnswerService.answer(question, history)
```

`rag` 模式**不做实体链接、不做意图分类、不碰 Neo4j**——召回结果完全由检索决定，不受分类器误判影响。这是它与 `auto` 的主要差别。

但不是完全不设防：安全护栏的正则拦截（越权、越界请求）与寒暄识别仍在前面，手写 Cypher 也会被直接挡掉。另外**检索用的是原始问句**：`normalize_text`（NFKC + 压空白 + 去句尾标点）只用于缓存 key 和实体匹配，不参与检索——所以「高血压？」和「高血压」在向量上略有差别。

### 3.2 检索：向量单路 + 阈值，BM25 只兜底

```python
HybridRetriever(recall_top_k=20, final_top_k=6, min_score=0.55)

vector = embedder.embed_query(question)      # 1024 维
dense  = vector.search(vector, 20)           # COSINE 相似度
kept   = [hit for hit in dense if hit.dense_score >= 0.55]
return kept[:6]
```

**为什么不是双路融合**：RRF 的分数是「排名倒数之和」，只说明谁靠前，不说明有多相关，**没法设阈值**。而这条链路最重要的事是「不相关就别说有资料」，所以只能用能解释成语义相似度的 dense 分数。`rrf_fuse()` 还留在 `retriever.py` 里，但只给离线对比实验用，在线不调用。

**BM25 什么时候用**：`embed_query` 或 `vector.search` 抛 `DomainError`（模型缺失、Milvus 打不开、集合损坏）时，整条路切到 BM25，返回 `failed=("dense",)`，上层据此写 `notes` 并置 `degraded=true`。**检索质量问题不会触发兜底**——分数不够就是没有资料，不会拿关键词结果凑数。

### 3.3 阈值

`retrieval_min_score=0.55`，是**在 1277 块这个语料上实测出来的绝对分**，换语料或换模型必须重测（这一点写在 `retriever.py` 的模块注释里）。管理页可热改（`apply_overrides(min_score=...)`）。

### 3.4 提示词

系统提示词 `RAG_SYSTEM`（`prompt.py:19`）六条硬要求：

1. 中文口语，3–6 句，总长 ≤300 字；
2. 每个关键结论后标 `[编号]`，编号必须来自参考资料；
3. 资料没覆盖的内容直接说「现有资料未提及」，**绝不编造**；
4. 大健康口径（健康问题、调理建议、膳食参考），**不下诊断、不开处方**；
5. 涉及用药只做信息整理，并提示「具体请遵医嘱」；
6. 只输出正文，不要 Markdown。

用户提示词由 `build_user_prompt` 拼三段：

```
【对话上文】            ← 只有多轮时才有，来自 transcript()
【参考资料】
[1]（来源标题，第x页）正文…        ← 每条截 300 字，超出加「…」
[2]（…）
【问题】<resolved 问句>

请给出回答：
```

编号就是 `hits` 的顺序，也就是相似度降序——**`[1]` 是语义最相关的那一块**。

### 3.5 生成

`llm.complete(RAG_SYSTEM, user_prompt, temperature=0.2)`，其余参数走适配器默认：`max_tokens=512`、`timeout_s=60`、失败重试 2 次。**没有请求级预算**——最坏情况是 2×60 秒×3 次。

后处理 `_clean()`：去首尾反引号、去「根据参考资料」前缀、去外层括号、截断到 900 字。

`llm is None` 或 `available=False` 或调用抛异常 → `_extractive()`：取第一条命中的前 220 字，加 `[1]` 前缀，`status=degraded`，notes 写「回答生成组件不可用，以上为资料原文摘录」。

### 3.6 引用与证据

`sanitize_citations(text, len(hits))`：

- 正则 `\[(\d+)(?:[-–—~～](\d+))?\]`，支持 `[3]` 与 `[3-5]`；
- 倒置区间自动纠正（`[5-3]` → 3..5）；
- 跨度 > 20（`MAX_RANGE_SPAN`）视为无效；
- 编号不在 `1..len(hits)` 内视为无效，从正文里剔除，并记一条 notes「已移除 N 处无效的文献引用标注」。

证据条数不是固定的 3 条，而是 `max(evidence_limit=3, 正文里引用到的最大编号)`，再夹到命中数——**引用到第几条，就至少给到第几条**。反过来说，模型只引了 `[1]` 也照样返回 3 条依据，另外两条用户没引用过。每条证据的 `detail` 形如 `[3] 第12页`，前端点 `[3]` 就能滚到对应条目（只到证据卡片，不打开 PDF）。

⚠️ `[n]` 绑定的是**当次召回的 hits 顺序**，不是 `chunk_id`。重建语料后，历史消息里的 `[3]` 和新库的第 3 条已经不是同一块了。

### 3.7 事实护栏

`_apply_checks()` 里，引用清洗之后跑 `FactGuardrail.check(answer, context)`：

- 第二次模型调用，输入是「生成的答案 + 召回的原文」，要求按 JSON 返回 `{grounded, unsupported, reason}`；
- 判定不通过时，`report.note` 追加到 notes（用户能看见「有结论缺依据」）；
- **护栏本身失败不影响问答**：异常被吞掉，notes 写「本次未能完成回答依据核对，请谨慎参考」——所以不能对外声称「回答已通过可靠性确认」。

### 3.8 失败时用户看到什么

| 情况 | status | 用户看到 |
| --- | --- | --- |
| 向量路挂、BM25 正常 | `ok`（`degraded=true`） | 正常答案 + notes「向量检索不可用，已降级为关键词检索」 |
| 两路都挂 | `error` | 「资料检索暂时不可用，无法为您查找依据，请稍后再试。」 |
| 召回为空（或全被阈值刷掉） | `insufficient` | 「现有资料中没有找到与该问题直接相关的内容…」 |
| LLM 不可用 / 生成失败 | `degraded` | 首条命中前 220 字的原文摘录 |
| 引用越界 | — | 标注被删掉，正文其余部分照常返回 |

注意「检索服务挂了」和「资料里没有」是两句不同的话，这条是硬要求（需求 12.2）——不能说服务故障是「没有资料」。

### 3.9 耗时

`timings` 四个键：

| 键 | 含义 |
| --- | --- |
| `retrieve` | 问题向量化 + Milvus 检索 + 阈值过滤 |
| `generate` | 第一次模型调用（写答案） |
| `guard` | 第二次模型调用（护栏核查，见 `fact_guardrail.py`） |
| `compose` | 其余：`generate + guard` + 引用清洗；`retrieve + compose` 就是整条链路 |

`compose` 仍是「除检索外的全部」，保留这个名字是为了不破坏既有调用方；要拆开看就看 `generate` 与 `guard`。命中缓存时 `timings` 为空。

**重建后实测（2026-12-04，服务进程内，同一句问法连问 3 次）**：

| `retrieve` | `generate` | `guard` | `compose` |
| --- | --- | --- | --- |
| 256 ms | 5083 ms | 8389 ms | 13473 ms |
| 193 ms | 3896 ms | 10616 ms | 14513 ms |
| 201 ms | 1628 ms | 7867 ms | 9495 ms |

三题合计 `generate` 10.6 s、`guard` 26.9 s——**护栏那次调用占 `compose` 的七成**。这不是进程问题：同一分钟在本进程直连模型，同样的提示词只要 1.2–3.4 s；护栏慢是因为它吃的是 6 块全文（约 3000 字），而本地 A/B 显示护栏耗时随上下文长度近似线性增长（1948 字 → 3.5–7.1 s，916 字 → 2.5–3.1 s）。

`var/eval/detail.json`（2026-12-02，20 题）的历史数字，供对比：

| 阶段 | 热态 | 冷启动 |
| --- | --- | --- |
| `retrieve` | 156–601 ms（多数 160–330） | 首题 **18035 ms**（加载 BGE-M3） |
| `compose` | 1876–12300 ms（多数 2–5 s） | — |
| 整体 | P50 **3234 ms**，P95 **5143 ms** | — |

重建后的同批评测：P50 **7854 ms**、P95 **16813 ms**。差值基本等于「护栏每次都跑」新增的那次调用（评审时选项 b 是抽样跑，最终取了 a：每次都跑）。BGE-M3 加载在 `var/server.out.log` 里有一次 23.0 秒的记录，启动预热会把它挪出请求路径（首问 `retrieve` 1836 ms → 335 ms）。

**要让 P50 回到 4 s 左右，只有两个旋钮，都有代价**：

- 缩减喂给护栏的上下文（如前 3 块、每块截 300 字）：本地实测 3.5–7.1 s → 2.5–3.1 s。代价是只被第 4–6 块支撑的陈述会被判「未核实」，误报变多。
- 把 rag 的 `final_topk` 从 6 降到 4：生成与护栏同时变便宜，代价是证据条数变少。

同批评测里：证据命中率 45%（全题口径）、引用有效率 100%、降级率 0%。

### 3.10 缓存

- key：`"{mode}::{normalize_text(resolved)}"`，用**改写后**的问句，模式参与 key。
- 只在**没有对话上文**时读写；只有 `status=ok` 的结果才写。TTL 600 秒，容量 512（LRU + 惰性过期）。
- Web 端从第二轮起 history 非空 → 实际几乎不再命中缓存，单飞保护也只在无上文时生效。
- 命中时响应里 `timings={}`、`cached=true`（契约要求缓存命中不返回阶段耗时）。

---

## 4. 与你可能读到的旧描述不一致的地方

| 旧说法（`docs/02` 25 行、`docs/04` 245–262 行、`docs/07` §4.1） | 现在 |
| --- | --- |
| dense 与 BM25 **并行**，各 top-20 | BM25 不参与正常路径，只在向量路故障时整条切换 |
| RRF(k=60) 融合成 top-6 | 在线不做融合；`rrf_fuse` 只留作离线实验 |
| 「依据检查(bigram)」 | 换成 `FactGuardrail` 的第二次模型调用（2026-12） |
| 两路失败时「无法区分失败与空召回，暂落 insufficient」 | 已区分：两路都挂 → `error`，空召回 → `insufficient` |

---

## 5. 已知的粗糙处

**影响答案质量的**

1. ~~没有清洗~~ → **已补**（§2.2）：乱码页、页眉页脚、参考文献、断行四项已处理；
   还剩下的噪声是图表标题、作者单位与单页独有内容。
2. **语料与问法不匹配**：26 篇里大量是基础研究（机制、动物实验），用户多半问「怎么调理 / 吃什么」。余弦能过 0.55，但答案往往答不到点子上——黄金集证据命中率只有 **45%**（这个数字的口径问题见 §4）。
3. **没有 rerank**：top-20 按余弦分直接截 6，没有交叉编码器重排。这是提升精度最直接的一步。
4. **没有检索侧的查询改写**：单轮 `rag` 完全依赖原句，没有 HyDE、同义词、子问题拆解；多轮改写只为消解指代，不是为检索。
5. **阈值是绝对分**：0.55 换模型就得重测；BM25 兜底路径没有阈值，弱相关也会被引用。
6. ~~重叠导致重复~~ → **已改**：重叠改成完整尾句后，相邻块不再共享半句；但同一页的不同块仍可能讲同一件事。
7. **52 组文本完全重复**（含 `(1).pdf` 副本），语料层面没有去重。
8. **跨页不合并**，跨页句被硬断，半句可能因为 `<80` 字被丢掉；有一篇文献的标点被字体映射成 `!"#`，未修复。

**影响可解释性的**

9. `[n]` 绑定当次 hits 顺序而不是 `chunk_id`，重建后历史引用失配；前端只能滚到证据卡片，打不开 PDF。
10. `page` 缺失时取 0，正文会出现「第0页」。
11. 证据固定至少 3 条，模型只引 `[1]` 时另外两条是用户没引用过的。
12. 最终截断 `text[:1020]` 可能把追加的 notes 切在半句。
13. 护栏只写 notes，**不改 status/degraded**：前端仍显示「正常」，用户要读到小字才知道「有内容未核实」；护栏自身抛错时也只是放行 + 一句说明。

**运维层面的**

14. **重建窗口 31 分钟内检索为空**（§2.7 的 ⚠️）。
15. **没有增量索引**：改一篇 PDF 要全量重建；`ingest` 不带 `--reset` 只 upsert，删掉的文件的旧向量不会清。
16. **CLI 重建不会刷新服务进程的 BM25**：只有 `/v1/admin/reindex` 的成功钩子会 `reload()`。
17. **重建失败不回滚**：已写入的向量留在库里，manifest 仍是上次成功的记录。
18. **缓存从第二轮起失效**：history 非空就不读不写，跨会话也不共享。

---

## 6. 怎么跑

```powershell
# 1) 命令行全量重建（同步跑，打印 JSON 报告，约 31 分钟）
python -m contexts.medical_qa.cli ingest --reset

# 2) 管理端异步重建（立刻 202）
curl -X POST http://127.0.0.1:8000/v1/admin/reindex -b cookies.txt
# 进度
curl http://127.0.0.1:8000/v1/admin/reindex -b cookies.txt

# 问答
curl -X POST http://127.0.0.1:8000/v1/chat -b cookies.txt `
  -H "Content-Type: application/json" `
  -d '{"mode":"rag","question":"高血压的发病机制是什么"}'
```

命令行排查用 `scripts/ask.py`：自己读 `.env` 里的 `AUTH_USERS` 登录，用 UTF-8 发请求，并把 `retrieve / generate / guard / compose` 四段耗时打出来。

```powershell
python scripts\ask.py "高血压怎么预防" --mode rag
python scripts\ask.py "熬夜对血压有影响吗" --mode hybrid --show-evidence
```

**别用 PowerShell 的 `Invoke-WebRequest` 拼中文 body**：2026-12-04 就是这么把问句打成了 `?????`，检索自然全空，看起来像「rag 模式坏了」，实际是客户端把问题弄坏了（`var/app.db` 里 06:48–06:53 那批 `qa_record` 就是现场）。

---

## 7. 验收与测试

- `tests/test_rag_service.py`：无召回、检索故障、生成失败、引用清洗、护栏降级。
- `tests/test_retriever.py`：阈值过滤、向量路故障转 BM25、两路全挂、RRF（离线）。
- `tests/test_chunker.py`：切块大小、重叠、碎片丢弃、块 ID 稳定性。
- `tests/test_bm25_index.py`：分词、停用词、持久化与 reload。
- 全量：`pytest -q -m "not integration"`，当前 `586 passed`。
