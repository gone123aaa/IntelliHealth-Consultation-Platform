# 双路与 Agent 全流程

> 状态：**已实施**。
> 本文写 `hybrid`（双路召回）与 `agent`（工具调用）两条链路各自的完整流程。
>
> **`docs/07_四模式设计.md` 已于 2026-12-04 删除**：那份文档写的是设计意图，其中「`hybrid` 从未出现过」
> 「NL2Cypher 线上不可达」「`hybrid` 不启用 NL2Cypher」「两段都空 → insufficient」等说法与代码不符，
> 还有自相矛盾之处。实现以本文与 [docs/09_RAG全流程.md](09_RAG全流程.md) 为准。
>
> 文献检索本身（切块、阈值 0.55、BGE-M3、Milvus）见 09，本文不重复；这里只写**两条线怎么把
> 图谱与文献拼成一个答案**。

| 项 | 值 |
| --- | --- |
| 文档编号 | 10 |
| 涉及后端 | `application/executor/{hybrid,agent,graph}_executor.py`、`application/{agent,tools,graph_recall}.py`、`domain/strategy/{plan,fusion}.py` |
| 涉及前端 | 控制台的「双路」「Agent」两个标签页、证据按 `stage` 分段、`agent_trace` 折叠块 |
| 共用件 | `GraphRecall` 一份实例被 graph / hybrid / agent 三处共用（`container.py:137`） |

---

## 0. 先看结论

| | 双路 `hybrid` | Agent `agent` |
| --- | --- | --- |
| 入口 | `HybridExecutor.run()`（`hybrid_executor.py:112`） | `AgentExecutor.run()`（`agent_executor.py:155`）→ 兜底 `MultiHopAgent.answer()` |
| 图谱 | `GraphExecutor.collect()`，**不摘要**，走同一个 `GraphRecall` | 交给模型当工具用：`graph_template` / `nl2cypher` |
| 文献 | 检索一次，query = 原问题 + 事实里的实体词 | 交给模型当工具用：`doc_search` |
| 生成 | **一次**模型调用，事实与文献分区喂进去 | **多轮**工具调用循环，最多 5 轮 / 6 次工具 / 24 秒（最后一轮不给工具，只写正文） |
| 证据 | 图谱在前、文献在后，两段各带 `stage` | 按工具调用顺序累加去重，最多 6 条 |
| 失败语义 | 图谱挂 → 只用文献；都挂 → `error` | 模型不可用/超时 → 退固定 DAG；都空 → `insufficient` |
| 实测 P50（2026-12-02） | 5116 ms | 3454 ms（平均 2.6 次工具调用） |

**两条线共用同一批实例**：`GraphRecall`、`HybridRetriever`、`LazyEntityLinker`、`IntentClassifier`、`DeepSeekLLM`。
`graph` 与 `hybrid` 甚至是两个 `GraphExecutor` 实例，差别只有「带不带 llm」和「是否允许 NL2Cypher」
（`container.py:147-157`）。所以改召回逻辑一处改动三条线一起生效，这是有意的。

---

## 1. 双路召回：图谱事实 + 文献

### 1.1 一条链路

```
question：用户问句（mode=hybrid）
   │ qa_service.answer() → RagExecutor/HybridExecutor.run()
   ▼
GraphExecutor.collect()：复用图谱召回，但不做摘要
   │ 产出 GraphSegment(text=事实文本, evidence=图谱证据, timings={link,graph,verify})
   ▼
facts = segment.text（仅当 status=OK，否则空串）
   │ 图谱挂了 → notes「知识图谱不可用，已仅使用文献回答」
   │ 没命中实体 → notes「未从图谱命中相关实体，已仅使用文献回答」
   ▼
entity_terms(facts, 证据标题)：从事实里抽实体词
   │ 正则取「：」后的顿号列表，去重、>12 字丢弃、最多 12 个
   ▼
build_followup_query(原问题, terms)：原问题 + 不在原问题里的词
   │ 形如「高血压有哪些并发症 心力衰竭 心绞痛」
   ▼
HybridRetriever.retrieve(query)：阈值 0.55、取 6 块（与 rag 完全同一套检索）
   │ 向量路挂了退回 BM25，并在 notes 里说明
   ▼
两段都空？ ──是──→ 「图谱与文献都没有找到…」status=insufficient
   │否                （两路检索都挂且图谱段失败时，才是 error）
   ▼
_compose()：一次模型调用，把事实和文献分区喂进去
   │ 提示词四段：【对话上文】→【图谱事实】→【文献摘录】→【问题】
   │ 文献行形如「[1] 正文…」，编号从 1 连续
   ▼
sanitize_citations()：删掉越界的 [n]（只对文献编号）
   ▼
FactGuardrail.check()：核查「有依据吗」
   │ 被拦 → 有图谱事实就只回事实（degraded），没有就整段不予展示（insufficient）
   │ 两种情况下都不再列文献证据——那批文献支撑的答案已经被打回了
   ▼
Answer：证据 = 图谱证据 + 文献证据，route=hybrid 或 rag
```

一句话：**双路不是两次检索，而是「先查图谱拿事实，再用事实里的词去补文献，最后让模型一次性综合」**。
图谱段只负责取事实，不摘要（`graph_executor.py:170`），省一次模型调用。

### 1.2 检索 query 为什么要扩展

原问题问「高血压有什么并发症」，文献里讲并发症的那块可能通篇没出现「并发症」三个字，而是写「心力衰竭」
「左心室肥厚」。所以先让图谱把实体列出来，再把这些词追加到检索 query 上。

- 只追加**原问题里没有**的词，原问题永远是 query 的前半段（`fusion.py:92-95`）；
- 词来自两处：证据标题（主体实体名）+ 事实文本里「：」后面按「、」拆的列表（`fusion.py:68-75`）；
- 每个词去标点、长度 >12 丢弃、去重、上限 `MAX_TERMS=12`（`fusion.py:35`、`:62-66`）；
- 事实为空时就退回原问题检索——所以「图谱没命中」不会把文献那条路也废掉。

### 1.3 生成的提示词

`FUSION_SYSTEM`（`fusion.py:22-32`）七条要求，核心是：**事实优先，文献只补细节，文献不得推翻事实，引用只标文献编号**。

user 部分是四段拼接（`fusion.py:118-119`）：

```
【对话上文】只在多轮时出现，最近 3 轮，格式「用户：…/助手：…」
【图谱事实】facts 或「（无）」
【文献摘录】[1] … [2] … 或「（无）」
【问题】原问题
```

调用参数 `temperature=0.2`，模型不可用或调用失败 → `_extractive()`：事实 + 文献前 2 条（各 240 字）。

### 1.4 引用与证据

| 规则 | 位置 |
| --- | --- |
| 编号**只对应文献**，图谱事实不带编号 | `fusion.py:28` |
| 文献行 `[{i}] {chunk.text[:240]}`，i 从 1 到命中数 | `hybrid_executor.py:250-253` |
| 越界/`[0]`/跨度 >20 的标注从正文删除并计数 | `citation.py:84-116` |
| 文献证据条数 = `min(max(3, 正文最大引用号), 命中数)` | `hybrid_executor.py:214` |
| 证据顺序：图谱证据在前（仅 facts 非空时），文献追加在后 | `hybrid_executor.py:171`、`:215` |
| 前端按 `kind` 把 evidence 分成 `stage=graph` / `stage=rag` 两栏 | `interfaces/api.py:490` |

### 1.5 route 与 status 的真值表

| 图谱段 | 文献 | route | status | 正文 |
| --- | --- | --- | --- | --- |
| OK 且 facts 非空 | 有 | `hybrid` | `ok` / `degraded` | 模型综合 |
| OK 且 facts 非空 | 无（被阈值刷光） | `hybrid` | `degraded` | 只有事实 + note「未检索到相关文献，仅使用图谱事实」 |
| 空/失败 | 有 | `rag` | `ok` / `degraded` | 文献综合（等于退化成单路） |
| 两段都空 | — | `rag` | `insufficient` | 「图谱与文献都没有找到…」 |
| 图谱段 failed **且** 文献两路都挂 | — | `rag` | `error` | 「知识图谱与资料检索暂时都不可用…」 |
| 护栏拦截（有 facts） | 有 | `rag` | `degraded` | 只回图谱事实（不列文献证据） |
| 护栏拦截（无 facts） | 有 | `rag` | `insufficient` | 只回一句「已不予展示」（不列证据） |

⚠️ 注意两个反直觉点：

- `route=hybrid` **只在「图谱段 OK 且有事实」时出现**，其余所有情况（包括被护栏拦）都写 `rag`。
  所以「route 是 rag」不代表「双路没跑」。
- 「图谱有、文献空」是 `degraded` 而不是 `ok`——因为 `degraded` 里含 `not used_llm`，这条分支模型压根没参与。

### 1.6 失败时用户看到什么

| 情况 | status | 用户看到 |
| --- | --- | --- |
| 图谱段失败 | 不变 | 答案只来自文献 + note「知识图谱不可用，已仅使用文献回答」 |
| 图谱没命中实体 | 不变 | 同上，note 换成「未从图谱命中相关实体…」 |
| 文献检索被阈值刷光 | `degraded` | 只有图谱事实 |
| 向量路挂、BM25 正常 | 不变 | 文献来自关键词检索 + note 说明降级 |
| 两段都空 | `insufficient` | 「图谱与文献都没有找到与该问题直接相关的内容。」 |
| 两段全挂 | `error` | 「知识图谱与资料检索暂时都不可用，请稍后再试。」 |
| 护栏拦截 | `degraded` / `insufficient` | 见 §1.5 |

---

## 2. Agent：让模型自己决定查什么

### 2.1 两条路径

`agent` 模式**不是一个实现，而是两条**，走哪条由「模型能不能用」和「这次调用的预算」决定：

| 路径 | 入口 | 什么时候走 |
| --- | --- | --- |
| **A. 工具调用循环** | `AgentExecutor.run()`（`agent_executor.py:155`） | 默认；`llm` 存在且可用 |
| **B. 固定 DAG 兜底** | `DagFallback.run()` → `MultiHopAgent.answer()`（`agent_executor.py:85`） | ①启动时模型不可用；②循环中模型调用抛错且剩余预算 > 1 秒 |
| **C. 无回退错误** | `_fallback_answer()`（`agent_executor.py:343`） | 走了 B 但容器没配兜底（实际装配里不会发生） |

路径 A 是「真 agent」——模型自己选工具、自己看结果、自己决定还要不要继续。
路径 B 是「假 agent」——按意图规则跑固定跳序，结果是确定的。**两条路径的答案质量不同**，写在这里是为了
不让人误以为「选 agent 就等于大模型自主规划」。

### 2.2 路径 A：工具调用循环

```
question + 最近 3 轮上文
   │ 组装成 OpenAI 兼容的 messages（历史最多 6 条）
   ▼
for step in range(5)：                 ← agent_max_steps，默认 5
   │ 剩余预算 ≤1 秒？ → 记 note，跳出
   ▼
工具定义 = [] if 最后一轮 else specs()   ← 收尾轮：不给工具，逼模型写正文
   ▼
llm.complete_with_tools(SYSTEM, messages, 工具定义, timeout_s=剩余预算)
   │ 工具定义来自 ToolBox.specs()（4 个）
   ▼
这一轮没要求调工具？
   ├─ 是 → 采用模型正文，结束
   ├─ 收尾轮却仍返回调用 → 不执行，直接收尾（执行就又没正文了）
   └─ 否 → 逐个执行（超过 6 次的部分不执行，只回填一句「已达工具调用上限」）
              │ 每次调用记 trace：工具名/参数/耗时/是否成功/失败原因
              │ 证据按顺序累加，最后按 (kind,title) 去重截断到 6 条
              ▼
           把 assistant.tool_calls + tool 结果追加进 messages，进入下一轮
   ▼
正文为空？ → 用「最后一次查到的图谱事实 + 本次没查全」作答；
            有证据但没事实 → 「检索到 N 条资料，但没能整理成回答」；没证据 → insufficient
   ▼
Answer：route=agent，timings={"agent": 整轮毫秒}，trace 进 meta.agent_trace
```

### 2.3 模型能用哪三个工具

| 工具名 | 一句话作用 | 底层 | 位置 |
| --- | --- | --- | --- |
| `graph_template` | 按预定义关系查一跳图谱（症状/病因/用药……） | `GraphRecall.template()` → `graph.execute(build_query())` | `tools.py:259` |
| `nl2cypher` | 现生成只读 Cypher 再执行，**强制锚定校验** | `GraphRecall.natural(verify_anchor=True)` | `tools.py:294` |
| `doc_search` | 文献向量检索，返回带页码摘录 | `HybridRetriever.search()` + 工具自己的门槛 0.66（见 §2.5） | `tools.py:325` |

约束（都是刻意的）：

- 工具名或参数不合法 → 返回文本错误，**不抛异常**，让模型自己改正重试；
- `nl2cypher` 必须给出 `entity`，否则拒绝——锚定校验需要基准实体；
- 生成式结果没锚定到该实体 → 结果丢弃，`trace` 里记 `note="unanchored"`，
  对外 `meta.gate="result_not_anchored"`（2026-12-04 修：此前比对的是另一个字符串，这个字段永远是空的）。

### 2.4 预算从哪来

| 参数 | 默认 | 配置项 | 说明 |
| --- | --- | --- | --- |
| 最大轮数 | 5（4 轮查 + 1 轮写） | `agent_max_steps` | 可热改 |
| 最大工具调用 | 6 | `agent_max_tool_calls` | **不可热改** |
| 总超时 | 24 s | `agent_timeout_s` | 可热改；剩余预算透传给每次模型调用 |
| 单次调用最短预留 | 1 s | 常量 `MIN_CALL_SECONDS` | 剩余不足 1 秒就不再发起调用 |

⚠️ `SYSTEM` 里的「最多调用 6 次工具」与配置的 6 一致（2026-12-04 已对齐，早前写的是 4）。

### 2.5 2026-12-04 晚修：为什么会答成「根据检索到的信息：A_NormalPdf、B_NormalPdf」

一次真实复现（agent 模式，11.6 s）：

```
Brenneman综合征有什么并发症？要吃什么药？
→ 根据检索到的信息：Brenneman综合征、肠道菌群和中晚期肝癌TACE联合靶免治疗预后相关性_NormalPdf、
  菌群-肠-脑轴在酒精性脑损伤中的研究进展_NormalPdf、围术期肌钙蛋白管理…_NormalPdf。
→ 已达步数上限，基于已获取的信息作答 / 模型未给出正文，已用检索结果摘要代替
```

拆开是三个独立缺陷叠在一起：

| # | 缺陷 | 修法 |
| --- | --- | --- |
| 1 | `max_steps=4` 全被用来查（这题两个子问题至少要 4 次工具），没有一轮留给正文 | 默认 5 轮，**最后一轮不给工具**；超时 20 → 24 s |
| 2 | 正文为空时的兜底是 `f"根据检索到的信息：{'、'.join(titles)}"` —— 把文件名当答案 | 改用**最后一次成功的图谱工具结果**（`已查到：…`）+ 一句「本次没能在预算内查全」；只有文献证据时说明「检索到 N 条资料」 |
| 3 | `_NormalPdf` 是下载器后缀（26 篇里 23 篇带），`pdf_title()` 直接拿文件名当标题 | `document_title()` 统一清洗，四处证据构造共用；前端原有那层保留做双保险 |

还有一个不是缺陷但会加剧问题的配置：`doc_search` 与 rag 共用 0.55 阈值，而工具里的 query 是模型
自己造的短句（「某病 治疗 用药」），泛词让三篇不相关文献过了线。实测把阈值临时调到 0.68，那三篇
全部消失、答案变成「文献检索也未找到相关片段」。所以工具侧单独设 `DOC_MIN_SCORE = 0.66`，
只挡向量路（BM25 兜底分数量纲不同），不动 rag 的全局 0.55。

修完复测（同一句、连跑三次）：

```
第 1 次：status=ok 9968ms degraded=False；工具 4 次；证据 1 条（graph）
         Brenneman综合征（肠系膜淋巴结炎）在知识图谱中可查到的并发症为肠梗阻……
         关于用药，图谱中没有该病对应的药品关系数据，文献检索也未召回相关片段……
第 2/3 次：命中缓存（43 ms / 31 ms），返回同一答案
```

顺带暴露一个数据问题（没修，记在这里）：图谱里 `Brenneman综合征` 与 `肠系膜淋巴结炎` 是两个节点，
症状/并发症关系挂在后者上，模型第一次查 `Brenneman综合征`、第二次查别名，得到的并发症一个是
「腹膜后淋巴结炎」、一个是「肠梗阻」。同名异节点该合并，属于数据侧的事。

### 2.6 路径 B：固定 DAG

```
START
  ▼
graph_facts：按意图规则跑跳序（plan_hops），必要时补「药品 → 厂商」一跳
  │ 最多 4 跳（MAX_GRAPH_STEPS），按 (intent,entity) 去重
  ▼
retrieve：文献检索一次，取 6 条（没有检索器时跳过这个节点）
  ▼
compose：一次模型调用把事实与文献拼成正文
  │ 模型不可用/失败 → 片段拼接，status=degraded
  ▼
END
```

节点与边：`agent.py:138-149`。这条路的 `Answer.timings` **只有一个 `agent` 键**（`agent_executor.py:240`），
没有 `graph`/`retrieve` 分段——工具级耗时只在 `trace` 里。

### 2.7 失败语义

| 情况 | 结果 |
| --- | --- |
| 启动时模型不可用 | 转路径 B，note「模型不可用，已回退到固定多跳编排」 |
| 剩余预算 ≤1 s | 停止调用，note「已达时间上限，基于已获取的信息作答」，用已有信息答 |
| 模型调用抛错且预算耗尽 | note「模型调用超时，基于已获取的信息作答」 |
| 模型调用抛错但预算还有 | 转路径 B，note「工具调用不可用，已回退到固定多跳编排」 |
| 跑满 5 轮 | note「已达步数上限，基于已获取的信息作答」 |
| 超过 6 次工具调用 | 不执行，回填一句提示，note `budget_exhausted` |
| 正文为空但有图谱事实 | 用「已查到：…本次没能在预算内查完全部子问题」代替，note 说明 |
| 正文为空、只有文献证据 | 「检索到 N 条资料，但没能在预算内整理成回答，请点开依据自行核对」，note 说明 |
| 正文为空且无证据 | `insufficient`「未能从图谱或文献中获取有效信息，请换一种问法。」 |
| 有工具调用失败 | note「有 N 次工具调用失败」，但仍返回已有内容 |
| 图谱和文献都空（路径 B） | `insufficient`「现有资料中没有找到…」（2026-12-04 修：此前报 `ok`） |
| 护栏拦截（路径 B） | 有事实 → 只回事实；无事实 → `insufficient` 一句说明 |

`degraded` 只在三种情况置真：**退回固定编排**、**预算/步数耗尽**、**正文空用摘要代替**。
单次工具调用失败**不算**——还有别的工具可用，`trace` 里也看得见，标成降级会淹没真正要紧的信号。
（2026-12-04 之前 agent 从不置 `degraded`，评测里「降级率」对 agent 恒为 0，是个假数据。）

### 2.8 2026-12-04 夜修：药品 / 厂家题不该去翻文献

一次实测（agent，5005 ms）：`graph_template(DISEASE_DRUG)` → **`doc_search`（返回空）** →
`DRUG_PRODUCER ×4`，正文结尾多了一句「文献检索未返回相关资料，以上仅为图谱内容」。

关键不是那句话本身，而是**同一句话两次的结果不一样**：

| 记录 | 工具序列 | 耗时 | 正文结尾 |
| --- | --- | --- | --- |
| id=1156 | 5 次，无 `doc_search` | 5171 ms | 「以药品说明书和批准文号为准。」 |
| id=1170 | **6 次**（`DRUG` → `doc_search` 空 → `PRODUCER×4`） | 5005 ms | 「文献检索未返回…」 |

那次空检索吃掉了 6 次预算里的 1 次——药单再多一个，4 次厂家查询就挤不下，答案会**少一个厂家**。

**那句话不是代码拼的**：全仓与 git 历史都搜不到「文献检索未返回 / 仅为图谱内容」，
是模型把工具返回的「没有检索到相关文献。」（`tools.py:386`）转述进了正文。

三层修法：

| 层 | 改了什么 |
| --- | --- |
| 提示词 | `SYSTEM` 规则 2 补一句「该吃什么药 / 用什么药 / 哪个厂家生产是 `DISEASE_DRUG` / `DRUG_PRODUCER` 的结构化关系，不要为它们检索文献」；回答要求补「只写结论，不叙述检索过程」 |
| 工具文案 | 实体不在册、查询校验失败时原来写「或改用 doc_search 查文献」，把翻文献写成第一顺位；改成「先换标准名或常见叫法重试 `graph_template`，仍不行再 `nl2cypher`，最后才 `doc_search`」 |
| 组合兜底 | `_drop_retrieval_narration()`：问句里没有「依据 / 证据 / 为什么 / 指南」这类线索时，剥掉检索叙述；问了依据就原样保留（那时「没查到」是答案的一部分）；剥完为空返回原文，不给空答案 |

**没做的那一层**：没有按问题把 `doc_search` 从工具清单里裁掉（`agent_executor.py` 的 `specs()` 出口）。
先把提示词与文案改到位；若三次复测仍有一次去翻文献，再上这层硬路由。

复测（每次重启服务绕开缓存，三次独立样本）：

| # | 工具序列 | 耗时 | 正文含「文献检索未返回」 |
| --- | --- | --- | --- |
| 1 | `graph_template ×5` | 5.76 s | 否 |
| 2 | `graph_template ×5` | 6.44 s | 否 |
| 3 | `graph_template ×5` | 6.66 s | 否 |

### 2.9 口语症状的三跳缺口：路是通的，门进不去

「鼻子还会流血眼睛发涩怎么回事？应该吃什么药」实测（agent 三次：11.5 / 26.1 / 20.0 s）：

| 环节 | 实测 | 后果 |
| --- | --- | --- |
| 实体链接 | **0 命中**（词表 33,037 条） | 词表里是 `鼻出血` / `流鼻血` / `鼻衄`、`眼干` / `两眼干涩`，没有「鼻子 / 流血 / 眼睛 / 发涩」；`dict/entity_aliases.json` 只有 20 条别名，鼻、眼一条都没有 |
| 意图 | `OPEN_QUESTION` 0.3，规则 0 命中 | 22 条规则都要求主体实体；两个诉求（怎么回事、吃什么药）一起丢 |
| 门槛 | `no_anchor` | 模板路没有主体可查 |
| BM25 | 5 条命中，最高 4.56 | 前三是《检验医学课程体系重构》《乳腺肿瘤》《菌群-肠-脑轴》——**全是噪声**。有召回 ≠ 答得出，这条是活例子 |

但它**不是没有路径**：`鼻出血` 连 110 个病、`眼干` 连 14 个，交集 1 个（`小儿干燥综合征`），
经 `recommand_drug` 有 6 个药——症状 A → 病 ← 症状 B、病 → 药，正好三跳，在 5 步预算以内。

三次实测的差异只在**路径**：一次自己把「鼻子流血」认成 `鼻出血`、把「眼涩」展开成 nl2cypher 问句，
落到小儿干燥综合征 + 用药（11.5 s / 5 次工具）；另两次（26.1 / 20.0 s）各跑了两趟 `doc_search`，
最后给的是「鼻出血的常见因素」这类泛答，没落到交集。

所以定性是：**agent 能自己猜出标准名（3 次都用了 `鼻出血`），不稳定的是路径选择，不是叫法**。
因此不补别名表（补了也治不了路径抖动），也不做演示题（1/3 命中，现场会翻车）——记成能力边界。

---

### 2.10 2026-12-05：多候选病的忌口、以及"别替图谱做判断"

**现象一**：`呼吸困难、腹泻、脸色苍白…我饮食要注意不能吃什么`。模型先用三个症状各查一次
`SYMPTOM_DISEASE`，三症状交集是 `腺病毒肺炎 / 腺病毒性肺炎 / 心包炎`；然后它**只给第一个**
候选查了 `DISEASE_NO_EAT`——而这个病在图谱里没有忌口数据，于是正文退回"清淡饮食"这类通用建议。
实际上 `心包炎` 有忌口（赤小豆、腐竹、白扁豆、杏仁），只是没被查到。

**改法**：`SYSTEM` 加规则 10——问忌口而候选病不止一个时，对每个候选各查一次（预算内，按可能性排序），
某个病没有数据就说该病没有，不要用通用建议顶替；`graph_template` 的空结果文案补半句
「如果是多个候选病，可换下一个候选再查」，避免模型在空结果上停住。

**复测**（同一句，agent）：

```
graph_template(SYMPTOM_DISEASE) ×3  →  graph_template(DISEASE_NO_EAT) ×3
工具 6 次 / 5.7 s
饮食方面：卡氏肺囊虫肺炎建议少食赤砂糖、啤酒、麦芽糖、白砂糖；老年肺炎建议少食白扁豆、
海虾、海蟹、海螺；腺病毒肺炎暂无相关忌口数据。
```

代价：这一步正好用满 6 次工具预算（3 个症状 + 3 个候选）。4 个症状以上的问句会挤不下——
这是当前预算下的硬边界，写在 `docs/10` §2.4 里。

**现象二**：模型会替图谱"挑数据"。`鼻出血 + 眼涩 + 吃什么药` 那次，图谱里 `鼻出血` 连到的疾病
包含 `新生儿肝炎综合征 → 阿德福韦酯片/拉米夫定胶囊` 这类明显无关的用药关系（甲方数据自带），
模型有时会静默跳过。

**定下的口径**：**图谱查到的内容不要自己判断不给**。`SYSTEM` 回答要求补一条——图谱工具返回的内容
如实写进正文，即使看起来关联不强也不要删；确实关联有限时，保留数据并在结尾加一句说明。
数据本身的噪声按"已知粗糙处"记录（`docs/08`），不在查询侧做语义过滤（哪些药"相关"是医学判断）。

**顺带**：模型偶尔把分句标点和句号叠成「…遵医嘱，。」，在最终拼装处做一次尾标点收敛
（`_tidy_answer`，只动末尾，不改句子）。

**验证**：`638 passed`；两条问题在 agent 模式各跑一次，工具轨迹与正文见上。

## 3. 两条线共用什么

| 实例 | 创建 | 谁在用 |
| --- | --- | --- |
| `GraphRecall` | `container.py:137` | graph 执行器、hybrid 图谱段、agent 的 `graph_template`/`nl2cypher` |
| `HybridRetriever` | `container.py:111` | rag、hybrid 文献段、agent 的 `doc_search`、`MultiHopAgent` |
| `LazyEntityLinker` / `IntentClassifier` | `container.py:101`、`:122` | recall、agent 兜底、`QAService` |
| `DeepSeekLLM` | `container.py:105` | 全部（hybrid 的图谱段显式传 `llm=None`，不摘要） |

所以：改 `gate_mode`、改阈值、改别名表，**四条线一起变**；热改入口在 `container.py:209-212`。

---

## 4. 耗时

数据来自 `var/eval_after2/report.md`（**2026-12-04 19:43，20 题、四种模式**，护栏拦截、agent 的 degraded、
列表截断、翻页、删 `drug_producer` 都已生效）：

| 模式 | 证据命中率（全题） | 承诺范围 | 有效回答率 | 降级率 | 拦截数 | P50 | P95 | 平均工具调用 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `rag` | 45% | 100%（9 题） | 85% | 5% | 1 | 7669 ms | 19333 ms | — |
| `graph` | 55% | 100%（11 题） | 90% | 0% | 0 | 2520 ms | 7677 ms | — |
| `hybrid` | 85% | 85%（20 题） | 95% | **30%** | 3 | 10466 ms | 22695 ms | — |
| `agent` | 100% | 100%（20 题） | 100% | 15% | 0 | 4712 ms | **7574 ms** | 2.8 |

四点解读：

- **agent 的 P95 从 20184 ms 降到 7574 ms**：工具预算从写死的 4 次改成与配置一致的 6 次、
  列表上限按意图放宽、生成式查询不再被「用户说的数量」卡住，模型少绕了弯路。
- **hybrid 的降级率 30% 是这次才出现的真数字**：其中 3 条是被护栏拦下（g15/g17/g20，
  「文献部分有 N 处内容无法在资料中核实」），另 2 条是图谱没命中只能走单路。
- **hybrid 的证据命中率从 100% 掉到 85%**：g15「肥胖会导致高血压吗」被拦后不给文献证据，
  口径上就不算命中——这是拦截的代价，不是检索退化。
- **rag 的 P95 19333 ms 被一条冷启动污染**：g01 的 `retrieve` 花掉 43662 ms（进程内首次加载 BGE-M3），
  其余 19 题的 `retrieve` 都在 150–400 ms。评测脚本没有预热，看 P50 更可靠。

---

## 5. 已知粗糙处

按发现顺序，都是**现在的真实行为**，不是 bug 清单的残余：

1. 药品→厂商这条关系没有专用工具：模型要用 `graph_template(intent=DRUG_PRODUCER)` 自己拼意图名，
   实测会退化（见 §5.1）。这是「工具更少」换来的代价，不是缺陷遗漏。
2. `MAX_DOCS = 4` 定义在 `agent.py:61` 但**全文件没被引用**；DAG 的文献条数实际由 `settings.final_topk`（6）决定。
3. 预算耗尽时那几次工具调用**不进 trace**，但 `call_id` 是用 `len(trace)` 拼的，跨轮可能重号（`agent_executor.py:285-290`）。
4. 同一句兜底说明有两种措辞：「本次**未能**完成回答依据核对」与「本次**未**完成回答依据核对」，
   分别来自执行器与护栏（`hybrid_executor.py:278` vs `fact_guardrail.py:71`）。
5. 文献摘录三套截断：hybrid 240 字、hybrid 降级留前 2 条、DAG 降级留前 3 条再截 120 字、`doc_search` 180 字。
6. `GraphExecutor` 的 `limit`/`max_hops`/`max_retry`/`gate_mode` 在传入现成 `recall` 时**全部不生效**
   （只用于自建召回的分支，`graph_executor.py:105-119`），而容器两处都传了现成实例。
7. 工具 schema 的默认值描述与实际不符：`graph_template.limit` 写「默认 20」，实际 30（`settings.graph_topk`）；
   `doc_search.top_k` 写「默认 4」，DAG 那条路却用 6。
8. `timings` 键集不稳定：hybrid 的 `retrieve` 无条件写入（含 0），`compose` 只在 >0 时写入；
   早失败时可能只剩 `retrieve` 一个键。
9. `hybrid_executor.py` 的 `INSUFFICIENT_TEXT` 与 `graph_recall.py:73` 的同名常量**文案不同**，hybrid 没有复用后者。
10. `graph_recall.py:592-601` 的 `page_saved` 里有一段参数恢复代码被写了两次，后一次直接覆盖前一次。

### 5.1 2026-12-04 删 `drug_producer` 的 A/B 记录

动机：它与 `graph_template(intent=DRUG_PRODUCER)` 是同一条查询（`DRUG_PRODUCER` 本来就在意图枚举里），
留着会让模型在两个工具之间反复试。

做法：先跑 8 题多跳抽查（`scripts/agent_multihop.py`）作为基线，再删掉工具跑同一批。

| | m01「感冒吃什么药？这些药分别属于哪个厂家生产的？」 | m02「阿莫西林胶囊能治哪些病，是哪个厂家生产的」 |
| --- | --- | --- |
| 四个工具（基线） | 5.6 s，`graph_template → drug_producer ×3`，3 组真实厂家 | 3.6 s，说「未查到厂家」 |
| 三个工具（删掉后） | **16.1 s**，`graph_template → nl2cypher → nl2cypher(失败) → graph_template ×3`，两次预算耗尽，答案退化成「根据检索到的信息：感冒、感冒灵颗粒…」 | 2.3 s，列出约 20 家厂商 |
| 四个工具（恢复后） | 4.9 s，`graph_template → drug_producer ×5`，5 组真实厂家 | 2.5 s，列出约 20 家厂商 |

**结论：明知 m01 会退化，仍然按产品决定删掉**（厂商关系写进 `SYSTEM` 第 3 条，改为
`graph_template(intent=DRUG_PRODUCER)`）。理由是「工具越少，模型越不容易在两个入口之间反复试」
比单题的最优表现更重要；如果后续验收要求 m01 恢复到 5 组厂家，按上表第三行恢复即可
（`tools.py` 的 `TOOL_SPECS` 加回一项、`call()` 加一个分支）。



---

## 6. 怎么跑 / 怎么测

```powershell
# 单句排查（自动登录，打印四段耗时）
python scripts\ask.py "高血压吃什么药，哪个厂家生产" --mode hybrid
python scripts\ask.py "头痛可能是哪些疾病" --mode agent --show-evidence

# 整套评测（要先停服：Milvus Lite 单进程锁）
python scripts\eval_modes.py --modes hybrid agent

# 多跳工具链抽查（服务开着即可）：问题 → 工具链 → 答案摘要
python scripts\agent_multihop.py
python scripts\agent_multihop.py --mode hybrid --out var/multihop_hybrid.md

# 并发口径（服务开着即可；会真调模型，一轮约 30 秒）
python scripts\load_probe.py --mode rag --levels 1,4 --rounds 4 --out var\load_probe.json
```

> **并发探针的两个坑**：①每次请求会给题面加带时间戳的后缀——缓存键含原句，不加后缀第二次起
> 直接命中缓存，量到的是缓存（实测 141 ms，4 次全命中）；②脚本会统计 `cached`，**必须全为 false，
> 否则这组数不能当 QPS 口径**。
>
> 2026-12-04 实测（`rag` 档，各 4 次、预热后计时）：并发 1 → 0.14 req/s，P50 5485 ms；
> 并发 4 → 0.28 req/s，P50 7826 / P95 14111 ms。**并发翻 4 倍吞吐只翻 1 倍**——瓶颈是每请求两次
> 模型调用（单次 5–7 s 全在等 API），不在本机线程：加线程不解决问题，只能减调用次数或多实例。

测试对应关系：

| 文件 | 覆盖 |
| --- | --- |
| `tests/test_hybrid_executor.py` | 两段证据、route 真值表、检索 query 扩展、护栏拦截后只回事实 |
| `tests/test_agent_executor.py` | 工具循环、预算、trace、`gate`、回退条件 |
| `tests/test_agent.py` | DAG 跳序、证据合并、两段全空 → `insufficient` |
| `tests/test_tools.py` | 三个工具的入参、错误处理、实体不在册、未锚定结果 |
| `tests/test_graph_executor.py` | 图谱段（hybrid 的输入）的召回与摘要 |

---

## 7. 列表、顺序与文案的统一规则

这几条是 2026-12-04 定的，跨 hybrid / agent 都适用：

| 规则 | 为什么 |
| --- | --- |
| 名称列表先**去重**再截断，顺序保持首次出现 | 生成式 Cypher 常不带 `DISTINCT`，实测「穿心莲片」连出 5 次，30 条里有效信息不到 10 条 |
| 展示上限**按意图类型**：关系型 30 条、属性型 12 条 | 「有哪些」（症状/药品/忌口/检查）用户真的会逐条看；病因/预防这类整段文本另有 700 字上限 |
| 列表**顺序无语义** | 模板查询是 `RETURN DISTINCT name`（无 `ORDER BY`），顺序来自图谱存储；`Drug` 只有 `name` 一个属性，没有频次/常见度，任何排序都是假承诺 |
| 「什么都没检索到」时追一句**资料范围** | 用户得知道为什么没有：本平台是中文医学期刊文献（临床研究／指南解读／基础实验），不含药品说明书、中药方剂与药典 |
| 实体不在册单独回执 | 「图谱里没有「黄连」」和「有这个实体但没有这条关系」该采取的动作完全不同：换名称 vs 换意图 |

## 8. 翻页（「再显示 N 个」）

- **词表**（`application/followup.py`）：`再列|再给|再来|再多|再显示|再展示|再看|继续列|接着列|都列|全部列|列 N 个|显示 N 个`，
  以及整句只有「还有吗 / 更多吗」的弱匹配。整句超过 20 字不算翻页（那是新问题）。
- **三种模式都认**（graph / hybrid / agent）。2026-12-04 之前只有 graph 会认：hybrid 里「再显示5种药」
  被当成新问题，改写问句后走生成式查询，模型把 5 当成 `LIMIT`，只取 5 条还回答「无法再列出」。
- **上一轮语句必须落库**：graph / hybrid 把 `RecallResult.cypher` 带进 `Answer.cypher`，
  agent 把工具返回的 `cypher` 带上（`ToolOutcome.cypher`）。没有语句就不翻页，退回正常链路。
- **翻页由系统执行、不经模型**：hybrid 走图谱段的 `page_saved`，agent 直接在工具循环之前调用并返回图谱原句。
  实测第二轮图谱段 8 ms（对比重新生成的 3.4 s）。
- **offset 语义**：`上一页 SKIP + 上一页 LIMIT`。已经翻到底时回答「已经列到 N 条，没有更多了」——
  这是正确行为：第一轮把 21 种全列完了，再要 5 种本来就没有。

---

## 9. 附录：多跳抽查结果（2026-12-04）

`scripts/agent_multihop.py` 打 `http://127.0.0.1:8000`，8 题，`mode=agent`：

| # | 类型 | 工具链 | 耗时 | 结果 |
| --- | --- | --- | --- | --- |
| m01 | 图谱内多跳 | `graph_template → graph_template(DRUG_PRODUCER) ×N` | — | 部分厂家（比四工具版少，见 §5.1） |
| m02 | 图谱内多跳 | `graph_template → graph_template(DRUG_PRODUCER)` | — | 适应症 + 厂商 |
| m03 | 跨工具 | `doc_search → graph_template` | — | 两路都没有，如实说没有 |
| m04 | 跨工具 | `graph_template → doc_search` | — | 忌口来自图谱，理由来自文献 |
| m05 | 纯生成式 | `doc_search → nl2cypher` | — | 生成式未锚定时退回文献 |
| m06 | 失败回退 | `doc_search(空) → graph_template(空) → nl2cypher` | — | 实体不在册时如实说没有，并说明资料范围 |
| m07 | 无数据比较 | `doc_search → graph_template` | — | 说「无法比较」，不编一个“副作用最小” |
| m08 | 两跳 | `graph_template → graph_template(DRUG_PRODUCER) ×N` | — | 第二跳依赖模型是否想起该意图 |

报告落在 `var/agent_multihop.md`；同一脚本换 `--mode hybrid` 可以看双路的工具链为空、只有 `route`。

全文的关键数字与行为都带 `文件:行号`；行号对不上时以代码为准。
