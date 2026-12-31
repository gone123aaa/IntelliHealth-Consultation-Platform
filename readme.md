# 大健康 AI 智能问述平台

> 面向健康咨询场景的「有据可依」问答系统：同一句问题，可以只查文献、只查知识图谱，或两路融合；
> 每条结论都能点回文献页码或图谱关系，答不了的时候会明说，而不是编一段。

Python 3.13 · FastAPI · LangChain · Neo4j · Milvus Lite · BGE-M3 · React 18 · TypeScript

![首页](screenshots/landing-hero-v6.png)

## 这是什么

健康咨询里最难的不是给建议，是建议被追问时还站得住。这个平台把三类东西接在一起：

- **知识图谱**（Neo4j）：疾病、症状、药品、检查、饮食之间的结构关系，用来回答「是什么」；
- **医学文献**（Milvus + BM25）：PDF 切片后的语义检索与关键词检索，用来回答「为什么」「依据在哪」；
- **边界护栏**：检索全挂、依据不足、越权请求各有明确状态，不允许把服务故障说成「没有资料」。

答案正文带 `[1] [2]` 引用标记，答案下方可展开对应证据；管理端还能看到每次提问的问题与回答原文，用来发现「答不了」的问题。

## 四种回答模式

| 模式 | 数据源 | 适合问什么 | P50 耗时（20 题，2026-12-04） |
| --- | --- | --- | --- |
| `rag` 文献 | 仅 PDF 切片检索 | 指南怎么说、有什么机制、依据在哪 | 7.7 s |
| `graph` 图谱 | 仅知识图谱（生成式 Cypher 优先，失败或查空才回模板） | 某病有哪些症状、某药治什么、两者什么关系 | 模板 ~40 ms；生成式 2–11 s；两路都空时明确拒答 |
| `hybrid` 双路 | 图谱 + 文献两段式融合 | 不确定该走哪一路时选它，最稳也最慢 | 10.5 s |
| `agent` 工具 | 模型自主调用 3 个工具（图谱模板 / NL2Cypher / 文献检索）；药品→厂商用图谱模板的 `DRUG_PRODUCER` 意图 | 一句话里有两三件事、需要串起来查 | 4.7 s |

> **图谱召回是「生成优先 + 事后校验」**：模型先按问题生成 Cypher，结果必须能沿一跳连回问题里的实体
> （锚定探针）才采信；连不回就标「未锚定，仅供参考」，而不是当成事实。资格判定（`graph_recall_gate`，
> 0 关 / 1 影子 / 2 开）只用于解释与兜底文案，不决定是否生成；生成和模板都查空、且判定不允许时，
> 才返回「能力边界」而不是一段不相关的图谱事实。设计与灰度数据见
> [`docs/08_图谱召回设计.md`](docs/08_图谱召回设计.md)。

> `agent` 是唯一有**过程可视化**的模式：答案下方会列出每次工具调用（工具名、参数、耗时、是否成功）。
> 列表为空表示这次回答来自确定性回退链路，不是模型自己查的——界面会明说这一点。

## 界面

| 控制台 | 管理页 |
| --- | --- |
| ![控制台](screenshots/console-v7.png) | ![管理页](screenshots/admin-v5.png) |

| 登录 | 被护栏拒绝时 |
| --- | --- |
| ![登录](screenshots/login-v7.png) | ![拒绝](screenshots/console-reject.png) |

工具模式下，答案下方会列出每一次工具调用：用了哪个工具、参数是什么、花了多久、成功与否。

![工具调用轨迹](screenshots/console-agent-trace.png)

## 能力清单

- **18 类固定问答**：疾病-症状 / 症状-疾病 / 病因 / 预防 / 治疗周期 / 治疗方式 / 治愈 / 易感人群 / 描述 / 并发症 / 忌吃 / 宜吃 / 食品-疾病 / 疾病-药品 / 药品-疾病 / 疾病-检查 / 检查-疾病。
- **开放式 RAG**：BGE-M3 向量召回，**带相似度阈值**（低于 0.60 的片段直接丢弃，默认值，可在管理页调）；
  过线候选再用 BM25 排名做 RRF 重排（不引入新候选）；命中后由 LLM 生成并标注引用，引用编号越界会被清洗。
  拼提示词时每个命中块附带阅读序前后邻块（small-to-big，`RETRIEVAL_EXPAND_NEIGHBORS`，默认开）。
  BM25 索引仍负责向量路故障时兜底。
- **可靠性护栏**：两路检索全挂 → `status=error`（不是「没有资料」）；单路降级 → `degraded=true` 并在 `meta.notes` 说明；处方/疗效类问题自动追加就诊指引。
- **多轮会话**：会话存服务端，一个会话里四种模式各一条线程；追问时先改写问句（「它有什么副作用」→
  「高血压有什么副作用」）再检索，生成时附最近 3 轮上文；界面显示「理解成：…」，左栏可新建 / 重命名 / 删除。
- **两级权限**：咨询人员（只用问答）与系统管理员（只用运维界面），HttpOnly + SameSite Cookie 会话，管理员调问答接口返回 403。
- **运维能力**：健康浅检（产物在不在）与深度检测（真连库、加载索引、编码一次、调一次模型）；文献上传只进暂存区，入库由运维脚本执行；问答记录与异常日志分表。
- **前端**：桌面优先（< 1100 px 显示门槛页），四种模式各自持有独立会话，参考问题常驻，答案下方的依据与正文引用联动；工具模式额外展示工具调用轨迹。

## 架构

```
contexts/medical_qa/
├── interfaces/        FastAPI 路由、Pydantic 契约、会话鉴权、依赖装配（container）
├── application/       问答用例、四种执行器（含工具调用）、重建用例、确定性多跳编排（回退用）
├── domain/            实体与关系模型、意图分类、Cypher 模板与校验、切片与检索、护栏文案
└── infrastructure/    Neo4j / Milvus Lite / BM25 / BGE-M3 / DeepSeek / SQLite / 配置
```

依赖方向固定为 `interfaces → application → domain ← infrastructure`，**domain 不 import 任何 SDK**，外部实现通过 `domain/ports.py` 注入。

一次 `/v1/chat` 的路径：

```
Cookie 会话校验 → QAService（模式解析 + 缓存 + 单飞）
    → RagExecutor / GraphExecutor / HybridExecutor
        → HybridRetriever（dense 阈值 + BM25 过线重排 + BM25 故障兜底）｜ Neo4j Cypher（生成式优先 + 只读校验 + 锚定校验，模板兜底）
    → 依据检查与引用清洗 → 统一的 Answer（status / evidence / meta）
→ 写一条问答记录（失败不影响回答）→ ChatResponse
```

## 快速开始

### 0. 前置

- Python 3.11+（本项目在 3.13 上跑测试）
- Node.js 20+（本项目在 24 上构建）
- Neo4j 5.x（本地或容器）
- 约 2 GB 磁盘给 BGE-M3 模型

### 1. 装依赖

```bash
python -m venv .venv
. .venv/Scripts/activate        # Windows；macOS/Linux 用 source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 配置

```bash
cp .env.example .env
```

至少要改四个值：`DEEPSEEK_API_KEY`、`NEO4J_PASSWORD`、`AUTH_USERS`、`AUTH_JWT_SECRET`。
完整说明见 [`.env.example`](.env.example)。

### 3. 准备数据（不随仓库分发）

| 内容 | 放哪里 | 用途 |
| --- | --- | --- |
| 文献 PDF | `data/大健康资料文档/` | 向量化与 BM25 的语料 |
| BGE-M3 模型 | `models/bge-m3/` | 本地嵌入，默认 CPU |
| 图谱种子 | `data/medical.json` | 写入 Neo4j 的实体与关系 |

```bash
# 建立向量索引与 BM25 索引（首次约 30 分钟 / 1277 块，取决于机器）
python -m contexts.medical_qa.cli ingest --reset

# 写入图谱种子（可选，已有图谱数据可跳过）
python -m contexts.medical_qa.infrastructure.demo_03_build_graph
```

### 4. 启动

```bash
# 后端（默认 http://127.0.0.1:8000，接口文档 /docs）
python main.py

# 前端（另开一个终端，默认 http://localhost:5173）
cd frontend
npm install
npm run dev
```

前端通过 Vite 代理把 `/v1`、`/health` 转给 `127.0.0.1:8000`，所以从 5173 打开即可，不要直接开 8000。

### 5. 登录

账号来自 `.env` 的 `AUTH_USERS`，格式 `名字:口令:角色`，角色只有 `user`（咨询人员）和 `admin`（系统管理员）。
登录页底部有一块「演示账号（点击填入）」，**那是写死在前端代码里的文案**，请改成你自己的账号，或直接删掉那一段。

## 目录结构

```
.
├── main.py                    ASGI 入口：加载配置、暴露 app
├── contexts/medical_qa/       DDD 四层实现（见上）
├── frontend/                  React 18 + Vite + TypeScript
│   ├── src/routes/            Landing / Login / Console / Admin
│   ├── src/lib/               接口封装、会话、类型、示例问题、历史
│   ├── public/media/          视频与图片（Mixkit / Pexels，见 ASSETS.md）
│   └── src/assets/fonts/      Noto Sans SC 分片（OFL）
├── tests/                     pytest：单元 + 契约 + 集成
├── scripts/                   评测、字体抓取、素材处理、命令行提问
├── .github/workflows/         CI：离线测试 + 前端构建
├── dict/                      实体别名词表
├── docs/                      设计与契约文档
└── screenshots/               界面截图
```

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/v1/chat` | 问答；`mode` 取 `auto`/`rag`/`graph`/`hybrid`/`agent`，可带 `conversation_id` |
| POST · GET · PATCH · DELETE | `/v1/conversations` | 会话：新建 / 列表 / 详情 / 重命名 / 删除 |
| POST | `/v1/auth/login` · `/v1/auth/logout` · `GET /v1/auth/me` | 会话鉴权 |
| GET | `/health` | 依赖健康检查（浅检） |
| GET | `/v1/admin/health` · `POST /v1/admin/health/deep` | 运维视图 / 真实调用检测 |
| GET · PATCH | `/v1/admin/config` | 运行配置（`agent_timeout_s` / `agent_max_steps` / `hybrid_doc_top_k` / `retrieval_min_score` 可在线改） |
| GET · POST · DELETE | `/v1/admin/documents` | 文献暂存区：列表 / 上传 / 删除（不自动入库） |
| GET · PATCH · DELETE | `/v1/admin/records` | 问答记录（筛选 / 标记 / 清空） |
| GET | `/v1/admin/errors` | 异常日志（含请求号，保留 500 条） |

`/v1/chat` 的业务失败走 HTTP 200 + `status`：**200 不等于问答成功**。完整契约与错误码见
[`docs/06_API契约文档（草案）.md`](docs/06_API契约文档（草案）.md)。

响应头统一带 `X-Request-Id`，异常日志里的同名字段可以直接对上。

## 测试

```bash
# 后端：638 passed（停掉本地服务跑，避免 Milvus Lite 文件被占用）
python -m pytest -q

# 只跑离线用例（CI 用的就是这一条，不需要 Neo4j / Milvus / LLM）
python -m pytest -q -m "not integration"

# 前端
cd frontend && npx tsc --noEmit && npm run build
```

集成测试（真实 Neo4j / Milvus / LLM）默认带 `integration` 标记，需要先准备好数据与服务。
GitHub Actions 只跑离线用例与前端构建（`.github/workflows/test.yml`）。

评测：

```bash
# 50 题四模式评测（30 图谱 / 10 开放式 / 10 库外），LLM 判分
python -m scripts.eval_modes --modes rag,graph,hybrid,agent --set data/eval/golden_50.json
# 省 token 的快速回归
python -m scripts.eval_modes --modes graph --no-judge --limit 10
```

## 设计取舍

- **JWT 自己实现 HS256**：标准库 `hmac`/`hashlib` 足够，少一个依赖；代价是密钥轮换、刷新、吊销都没做，只适合内网演示。
- **SQLite 直接用 `sqlite3`，不引 ORM**：两张表、无迁移需求，少一层抽象更划算。
- **问答记录保存问题与回答原文**：这是「发现答不了的问题」的前提，但健康问题属于敏感个人信息。当前兜底是仅管理员可见、本地落盘、最多 500 条、可一键清空；**对外部署前必须补隐私告知与保留期限**。
- **不引前端组件库**：全站手写 CSS + 设计令牌，包体首屏 JS 约 62 KB gzip。
- **文献召回：dense 阈值把关 + 过线候选 BM25 RRF 重排，不做无阈值双路融合**：RRF 分数是排名倒数之和，
  不表示相关性，设不了阈值；而「把无关片段塞给模型」比「少召回几条」危害更大，所以候选集必须经过 dense
  绝对分阈值。2026-12-31 依黄金集 v1.1 实验（`rag-eval/experiments/hybrid_ab.py`），阈值 0.60 不变，
  只对过线候选做 BM25 RRF 重排，Recall@6 80.4%→90.6%、无答案题误召回不变；BM25 同时负责向量路故障时兜底。
  阈值 0.60 是在本项目语料上实测的，不是通用常数，换语料要重测（见 `docs/13_RAG召回率评测.md`）。
  可用 `RETRIEVAL_LEXICAL_RERANK=false` 关闭重排。
- **工具模式回退是静默的**：模型调用失败会退回确定性多跳编排，答案仍可用，但工具轨迹为空。
  界面已明确提示「本次没有工具调用记录」，但结果质量会有落差。

## 已知问题

- **图谱模式不再「有实体就硬答」，但仍会拒掉一些本可答的问题。** 生成式优先、模板兜底，生成结果还要过锚定校验；
  只有生成和模板都查空、且资格判定认为不在图谱能力范围内时，才返回「能力边界」文案。此前那种「只要链接到任意
  候选就输出『根据知识图谱：…』」的行为已消失。**这条边界被量了出来**：控制台 24 条参考问题里，图谱只走得通 15 条，
  走不通的多是「X 有什么功效」「A 和 B 能一起吃吗」这类口语问法（见 `docs/08` §13.10）。
- **agent 模式的门槛比 graph 模式松**：它不做资格判定（意图与实体由模型给出），只对生成结果做锚定校验。
  也就是说 agent 仍然会尝试生成式查询，`meta.gate=result_not_anchored` 就是被丢弃的那类。
- **问答记录与异常日志没有保留期**，只有条数上限（各 500 条），也没有导出功能。
- **会话是长期健康对话，同样没有保留期**：只能手动删除，没有「30 天后自动清理」。
  会话仅本人可见（管理员看不到别人的对话），但落库本身就该配一条保留策略。
- **图谱是疾病域，不是「亚健康 + 保健品」域**。现有图谱有疾病 / 症状 / 药品 / 检查 / 科室 / 厂商，
  **没有保健品、中药材、禁忌人群、药物交互这些实体**。因此像「黄连有什么功效」这类问题只有文献一条路，
  agent 模式也不会去查图谱。这是数据边界（已决定不动数据），不是代码缺陷。
- **演示账号提示写死在前端**（`frontend/src/routes/Login.tsx`），改 `.env` 密码后页面上的提示会与实际不一致。

## 文档

| 文件 | 内容 |
| --- | --- |
| [`docs/02_技术设计.md`](docs/02_技术设计.md) | 分层、图谱映射、检索、契约 |
| [`docs/04_项目逻辑梳理.md`](docs/04_项目逻辑梳理.md) | 调用链、逐定义功能表、数据流、风险 |
| [`docs/05_前端设计方案.md`](docs/05_前端设计方案.md) | 设计令牌、页面结构、控制台契约、改版记录 |
| [`docs/06_API契约文档（草案）.md`](docs/06_API契约文档（草案）.md) | 接口矩阵、错误码、变更记录 |
| [`docs/09_RAG全流程.md`](docs/09_RAG全流程.md) | rag 一条链路：清洗、切块、索引、阈值、生成、引用、护栏 |
| [`docs/10_双路与Agent全流程.md`](docs/10_双路与Agent全流程.md) | 双路召回与 Agent 的执行图、route/status 真值表、降级矩阵 |
| [`docs/08_图谱召回设计.md`](docs/08_图谱召回设计.md) | 图谱召回链路、资格门槛、灰度数据与分阶段记录 |
| [`contexts/medical_qa/docs/文件索引.md`](contexts/medical_qa/docs/文件索引.md) | 逐文件说明（改代码先看这里） |

## 素材与许可

- 首屏视频来自 [Mixkit](https://mixkit.co/license/)，服务磁贴静帧来自 [Pexels](https://www.pexels.com/license/)：均可商用、无需署名；
  逐文件的作者、来源与处理方式见 [`frontend/ASSETS.md`](frontend/ASSETS.md)。
- 字体为 Noto Sans SC / Noto Serif SC（SIL Open Font License 1.1），按 `unicode-range` 分片。
- 仓库不含文献 PDF、模型权重与客户提供的需求文档；这些内容需自行准备，不在开源范围内。
