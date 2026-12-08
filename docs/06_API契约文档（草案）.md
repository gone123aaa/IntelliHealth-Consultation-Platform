# API 契约文档（草案）

> ⚠️ **本文档是草案，不是最终契约。**
>
> 1. 本文档用于前后端对齐，**随时可能变更**，不得作为验收依据。
> 2. **凡与代码不一致之处，一律以 `contexts/medical_qa/interfaces/schema.py` 与 `contexts/medical_qa/interfaces/api.py` 的实现为准。**
> 3. 标注 ❓ 的条目是**未确认的歧义**：尚未拍板，**不得据此编码、不得写测试断言**。请走第 8 节流程确认。
> 4. 本文档只覆盖 HTTP 接口层。内部模块的职责与调用链见 `docs/04_项目逻辑梳理.md`；四条链路的实现见 `docs/09_RAG全流程.md`（rag）与 `docs/10_双路与Agent全流程.md`（hybrid / agent）。

| 项 | 值 |
| --- | --- |
| 文档编号 | 06 |
| 版本 | v0.1（草案） |
| 对应代码 | `contexts/medical_qa/interfaces/`（schema.py / api.py） |
| 契约基线 | **v0 = 原契约**；**v1 = 四模式增量，已于 2026-12-02 实现**（四模式均可用） |
| 服务版本 | `app_version` 默认 `1.0.0` |
| 最后更新 | 2026-12-06 |

---

## 1. 通用约定

### 1.1 传输

| 项 | 约定 |
| --- | --- |
| Base URL | `http://127.0.0.1:8000`（`API_HOST` / `API_PORT` 可配） |
| 协议 | HTTP/1.1，仅 JSON |
| 请求头 | `Content-Type: application/json`（POST） |
| 字符编码 | UTF-8 |
| 时间单位 | 毫秒（`*_ms`），整型 |
| 字段命名 | 小写下划线（`snake_case`），不做驼峰转换 |
| 时间戳 | 问答响应不返回服务端时间戳；会话、问答记录与异常日志返回服务端 ISO 时间戳（`created_at` / `updated_at` / `ts`） |
| 多轮会话 | **有**（v5 起）。会话存服务端，带 `conversation_id` 时取同模式线程最近 3 轮作上下文，见 4.13 |
| 幂等性 | `GET` 幂等；`POST /v1/chat` 非幂等（有缓存但对外语义不保证） |

### 1.2 鉴权现状

| 接口 | 鉴权 |
| --- | --- |
| `GET /`、`GET /health` | 无 |
| `POST /v1/auth/login` | 无（凭账号密码换会话） |
| `POST /v1/auth/logout` | 否（只清 Cookie；未登录调用同样返回 200 `{"ok": true}`） |
| `GET /v1/auth/me` | 是（未登录时 401，由前端跳到登录页） |
| `POST /v1/chat` | **需登录**（HttpOnly Cookie 会话）；**管理员调用返回 403**（v3） |
| `/v1/admin/health`、`/v1/admin/health/deep`、`/v1/admin/config`、`/v1/admin/errors`、`/v1/admin/records`、`/v1/admin/documents` | **需管理员角色**，非管理员 403 |

> **v11 变更**：`/v1/admin/reindex`（POST/GET）**下线**（重建改由运维脚本执行，`/v1/admin/corpus` 也一并去掉）；
> 新增 `/v1/admin/documents`（上传暂存区的列表 / 上传 / 删除）。

会话是一个 `HttpOnly; SameSite=Lax` 的 Cookie（默认名 `xl_session`，8 小时有效）。前端拿不到令牌本身，
请求自动携带；登出由服务端清除 Cookie。

> **v2 变更**：原先 `/v1/admin/*` 的 `X-Admin-Token` 静态口令已废弃。`ADMIN_TOKEN` 配置项保留但不再读取。

### 1.3 两类错误，必须分清

这是本契约最容易踩错的地方：

| 类型 | 表现 | 谁产生 | 前端怎么处理 |
| --- | --- | --- | --- |
| **传输层错误** | 非 2xx + `{"error": {...}}` 信封 | FastAPI 校验、路由、鉴权、未捕获异常 | 按 HTTP 状态码分支 |
| **业务失败** | **HTTP 200** + `status` 为 `insufficient` / `error` / `degraded` | 问答链路内部 | 必须读 `status`，**不能只看 HTTP 200 就当成功** |

即：**HTTP 200 不等于问答成功**。

### 1.4 错误信封（传输层）

```json
{
  "error": {
    "code": "invalid_request",
    "message": "请求参数不合法，请检查问题内容。"
  }
}
```

| HTTP | code | message | 触发条件 |
| --- | --- | --- | --- |
| 400 | `setting_not_editable` / `invalid_setting_value` | 该配置项不支持在线修改。 / 配置值格式不正确。 | 配置接口参数不合法 |
| 401 | `unauthenticated` | 请先登录后再使用该功能。 | 未登录、令牌过期或被篡改 |
| 401 | `bad_credentials` | 账号或密码不正确。 | 登录失败（用户不存在与密码错误不区分） |
| 403 | `forbidden` | 当前账号无权访问该功能。 | 非管理员访问管理接口 |
| 422 | `invalid_request` | 请求参数不合法，请检查问题内容。 | 请求体校验失败（缺 `question`、超长、类型错） |
| 404 | `not_found` | 请求的资源不存在。 | 路径不存在 |
| 405 | `method_not_allowed` | 请求无法处理。 | 方法不允许 |
| 503 | `auth_not_configured` | 登录未配置，请联系管理员。 | `AUTH_USERS` 为空 |
| 503 | `http_error` | 请求无法处理。 | 问答服务未装配 |
| 500 | `internal_error` | 服务暂时不可用，请稍后重试。 | 未捕获异常（同时写入异常日志） |

> 除 401/403/404/405 外，其余 `HTTPException` 归一成 `http_error`，`detail` 不透出。

---

## 2. 枚举总表

### 2.1 `intent`（25 个值）

18 类固定问答 + 3 个扩展 + 4 个非图谱意图。定义于 `domain/intent/taxonomy.py`。

| 分组 | 值 |
| --- | --- |
| 固定问答（18） | `DISEASE_SYMPTOM` `SYMPTOM_DISEASE` `DISEASE_CAUSE` `DISEASE_PREVENT` `DISEASE_CURE_LASTTIME` `DISEASE_CURE_WAY` `DISEASE_CURE_PROB` `DISEASE_EASY_GET` `DISEASE_DESC` `DISEASE_COMPLICATION` `DISEASE_NO_EAT` `DISEASE_DO_EAT` `FOOD_NO_EAT_DISEASE` `FOOD_DO_EAT_DISEASE` `DISEASE_DRUG` `DRUG_DISEASE` `DISEASE_CHECK` `CHECK_DISEASE` |
| 扩展（3） | `DISEASE_DEPARTMENT` `DEPARTMENT_DISEASE` `DRUG_PRODUCER` |
| 非图谱（4） | `OPEN_QUESTION` `SMALLTALK` `UNSAFE` `UNKNOWN` |

前端若要展示中文名，用下表（与服务端 `INTENT_LABELS_CN` 建议保持一致）：

| intent | 中文 |
| --- | --- |
| `DISEASE_SYMPTOM` | 疾病-症状 |
| `SYMPTOM_DISEASE` | 症状-疾病 |
| `DISEASE_CAUSE` | 疾病-病因 |
| `DISEASE_PREVENT` | 疾病-预防 |
| `DISEASE_CURE_LASTTIME` | 疾病-治疗周期 |
| `DISEASE_CURE_WAY` | 疾病-治疗方式 |
| `DISEASE_CURE_PROB` | 疾病-治愈相关 |
| `DISEASE_EASY_GET` | 疾病-易感人群 |
| `DISEASE_DESC` | 疾病-描述 |
| `DISEASE_COMPLICATION` | 疾病-并发症 |
| `DISEASE_NO_EAT` | 疾病-忌吃 |
| `DISEASE_DO_EAT` | 疾病-宜吃 |
| `FOOD_NO_EAT_DISEASE` | 食品-疾病（限制） |
| `FOOD_DO_EAT_DISEASE` | 食品-疾病（推荐） |
| `DISEASE_DRUG` | 疾病-药品 |
| `DRUG_DISEASE` | 药品-疾病 |
| `DISEASE_CHECK` | 疾病-检查 |
| `CHECK_DISEASE` | 检查-疾病 |
| `DISEASE_DEPARTMENT` | 疾病-科室 |
| `DEPARTMENT_DISEASE` | 科室-疾病 |
| `DRUG_PRODUCER` | 药品-厂商 |
| `OPEN_QUESTION` | 开放式问题 |
| `SMALLTALK` | 寒暄 |
| `UNSAFE` | 非法请求 |
| `UNKNOWN` | 未知 |

### 2.2 `status`（4 个值，**业务语义**）

| 值 | 含义 | HTTP | 前端表现建议 |
| --- | --- | --- | --- |
| `ok` | 正常回答 | 200 | 正常展示 |
| `degraded` | 回答可用，但走了降级路径或生成组件不可用 | 200 | 展示 + 轻提示 |
| `insufficient` | 依据不足 / 未识别出对象，**系统明确不编造** | 200 | 展示提示 + 建议换问法 |
| `error` | 无法回答（含非法请求） | 200 | 错误态 |

> `status` 是既有契约中**唯一被前端当分支条件使用**的字段，v1 **不新增值**，扩展信息一律放 `meta.notes`。

### 2.3 `route`（6 个值，**实际执行路径**）

`graph` / `rag` / `hybrid` / `agent` / `direct` / `fallback`

- `direct`：寒暄、非法请求、以及未装配 RAG 时的开放式兜底（不查任何数据源）。
- `fallback`：当前仅 Agent 内部异常且未继续降级时出现。

**注意**：`hybrid` 现在**会真实出现**——只有「图谱段 OK 且有事实」时才写 `route=hybrid`，其余情况（图谱没命中、图谱挂了退化成单路、被事实护栏拦下）都写 `route=rag`。所以看到 `route=rag` 不代表双路没跑。真值表见 `docs/10_双路与Agent全流程.md` §1.5。

### 2.4 `evidence[].kind`（3 个值）

| 值 | 含义 |
| --- | --- |
| `graph` | 来自 Neo4j 知识图谱（`title` 为实体名，`detail` 为中文标签；`source` 恒为 null） |
| `document` | 来自文献召回（`title` 为标题或文件名，`detail` 形如 `[1] 第23页`，`source` 为源文件名） |
| `model` | **预留值，当前永不返回** ❓（见 A3） |

### 2.5 `mode`（v1 新增，5 个值）

| 值 | 含义 | 状态 |
| --- | --- | --- |
| `auto` | 由意图分类自动路由（**等于 v0 行为**） | v1 缺省值 |
| `rag` | 仅文献检索，不触碰图谱 | 已实现 |
| `graph` | 仅知识图谱（生成式 Cypher 优先 + 只读校验 + 锚定校验，模板兜底） | 已实现 |
| `hybrid` | 图谱 + 文献双路（两段式） | 已实现 |
| `agent` | 模型自主工具调用 | 已实现；v3 曾临时关闭接口，**当日恢复** |

> **两个缺省值不要混**：服务端缺省 `auto`（向后兼容老调用方）；控制台前端**总是显式传 mode**，缺省 `hybrid`。`auto` 不出现在界面上。
> 控制台自 v2.3 起恢复四个选项卡，四个标签页对应四种执行模式。

### 2.6 `meta.timings` 的键（v1 新增，**钉死，不得漂移**）

固定集合与顺序：`link` → `graph` → `retrieve` → `compose` → `agent`

| 键 | 含义 |
| --- | --- |
| `link` | 实体链接 + 意图分类 |
| `graph` | 图谱查询（含 NL2Cypher 生成与验证） |
| `retrieve` | 文献召回（dense TopK + 阈值过滤；BM25 只在向量路故障时兜底） |
| `compose` | LLM 生成 / 摘要 |
| `agent` | Agent 工具循环总耗时（仅 agent 模式） |

约定：**只出现本次实际发生的阶段**；键序固定如上；命中缓存时 `timings` 为空对象。

### 2.7 `meta.agent_trace[].tool`（v1 新增，3 个值，2026-12-04 删掉 `drug_producer`）

`graph_template` / `nl2cypher` / `doc_search`

### 2.8 领域错误码（**仅日志可见，不出现在响应体**）

`configuration_error` `graph_unavailable` `vector_unavailable` `embedding_unavailable` `llm_unavailable` `invalid_query` `unsafe_query` `unsupported_question` `empty_result`

> 这些码只在服务端日志里出现。对外只体现为 `status` + 固定文案。

---

## 3. 接口清单

| # | 方法 | 路径 | 用途 | 鉴权 | 状态 |
| --- | --- | --- | --- | --- | --- |
| 1 | GET | `/` | 服务元信息 | 无 | v0 已实现 |
| 2 | GET | `/health` | 依赖健康检查（浅检） | 无 | v0 已实现 |
| 3 | POST | `/v1/chat` | 问答（核心） | 登录用户 | v0/v1 实现；v2 加登录；v3 拒绝管理员；v4 恢复 `agent` |
| 4 | GET | `/v1/admin/documents` | 上传暂存区列表 | 管理员 | **v11 新增** |
| 5 | POST/DELETE | `/v1/admin/documents[/{name}]` | 上传 / 删除暂存文件 | 管理员 | **v11 新增** |
| 6 | POST | `/v1/auth/login` | 登录 | 无 | v2 已实现 |
| 7 | POST | `/v1/auth/logout` | 退出 | 登录用户 | v2 已实现 |
| 8 | GET | `/v1/auth/me` | 当前会话 | 登录用户 | v2 已实现 |
| 9 | GET | `/v1/admin/health` | 健康明细（浅检） | 管理员 | v2 已实现 |
| 10 | POST | `/v1/admin/health/deep` | 深度检测（真实调用） | 管理员 | **v3 新增** |
| 11 | GET/PATCH | `/v1/admin/config` | 运行配置 | 管理员 | v2 已实现；v11 展示 10 项、可改 4 项（门槛下线） |
| 12 | GET | `/v1/admin/errors` | 异常日志 | 管理员 | v2 已实现；v3 增请求号等字段 |
| 13 | GET | `/v1/admin/records` | 问答记录 | 管理员 | **v3 新增** |
| 14 | PATCH | `/v1/admin/records/{id}` | 标记已处理 | 管理员 | **v3 新增** |
| 15 | DELETE | `/v1/admin/records` | 清空问答记录 | 管理员 | **v3 新增** |
| 16 | POST | `/v1/conversations` | 新建会话 | 登录用户 | **v5 新增** |
| 17 | GET | `/v1/conversations` | 会话列表 | 登录用户 | **v5 新增** |
| 18 | GET | `/v1/conversations/{id}` | 会话详情（全部消息） | 登录用户 | **v5 新增** |
| 19 | PATCH | `/v1/conversations/{id}` | 重命名 | 登录用户 | **v5 新增** |
| 20 | DELETE | `/v1/conversations/{id}` | 删除会话与消息 | 登录用户 | **v5 新增** |
| 21 | DELETE | `/v1/conversations` | 清空我的全部会话与消息 | 登录用户 | **v10 新增** |

另有 FastAPI 自动文档：`GET /docs`（Swagger UI）、`GET /openapi.json`。**不承诺**其稳定性，前端不得依赖。

---

## 4. 接口详情

### 4.1 `GET /` — 服务元信息

响应 200：

```json
{
  "name": "大健康 AI 智能问述平台",
  "version": "1.0.0",
  "environment": "dev",
  "docs_url": "/docs"
}
```

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `name` | string | 应用名，来自配置 `APP_NAME` |
| `version` | string | 应用版本 |
| `environment` | string | `dev` / `prod` 等 |
| `docs_url` | string | 自动文档路径，固定 `/docs` |

> **A1（已关闭）**：`name` 的缺省值为产品名「大健康 AI 智能问述平台」，不含机构名；前端**不渲染**该字段，如需修改由配置 `APP_NAME` 控制。

---

### 4.2 `GET /health` — 健康检查

服务端有 5 秒内部缓存，高频调用不会打穿依赖。

响应 200：

```json
{
  "status": "ok",
  "ready": true,
  "version": "1.0.0",
  "components": {
    "neo4j": { "ok": true, "detail": "connected", "elapsed_ms": 12 },
    "milvus": { "ok": true, "detail": "索引文件已就绪（未连接校验）", "elapsed_ms": 0 },
    "bm25": { "ok": true, "detail": "BM25 索引文件已就绪（未加载校验）", "elapsed_ms": 0 },
    "embedding": { "ok": true, "detail": "模型目录已就绪（未加载校验）", "elapsed_ms": 0 },
    "llm": { "ok": true, "detail": "密钥已配置（未调用）", "elapsed_ms": 0 }
  }
}
```

> 上例为**当前实现**的真实键集合（`build_health_checker` 组装 5 个探针，仅 `neo4j` 为必需）。`milvus` / `bm25` / `embedding` 都是**文件或目录存在性探针**，不代表集合已加载完成。

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `status` | `ok` \| `degraded` | 必需组件全可用且有任一探针成功才是 `ok` |
| `ready` | bool | 与 `status` 同源，表示可服务 |
| `version` | string | 应用版本 |
| `components` | object | 组件名 → `{ok, detail, elapsed_ms}` |

> ⚠️ **`components` 的键不是固定契约**（schema 明确注释"键可能增减"）。前端**必须遍历字典**，不得硬编码 `neo4j` 等键名，否则新增组件会静默丢展示。

---

### 4.3 `POST /v1/chat` — 问答（核心）

#### 请求

```json
{
  "question": "高血压有什么症状"
}
```

| 字段 | 类型 | 必填 | 约束 | 说明 |
| --- | --- | --- | --- | --- |
| `question` | string | 是 | 1 ≤ 字符数 ≤ 500 | 自然语言问题；**按 Unicode 字符计**，中文一个汉字算 1 |

v1 增加（可选，向后兼容）：

| 字段 | 类型 | 必填 | 缺省 | 说明 |
| --- | --- | --- | --- | --- |
| `mode` | enum | 否 | `auto` | 见 2.5；非法值 → 422 `invalid_request` |

#### 响应（v0）

```json
{
  "answer": "高血压的常见症状包括：头痛、头晕、心悸。",
  "status": "ok",
  "intent": "DISEASE_SYMPTOM",
  "evidence": [
    { "kind": "graph", "title": "高血压", "detail": "疾病-症状", "source": null }
  ],
  "disclaimer": "以上信息仅供健康咨询参考，不构成诊断或处方建议；如有明显不适，请及时就医。",
  "meta": {
    "intent": "DISEASE_SYMPTOM",
    "route": "graph",
    "cached": false,
    "elapsed_ms": 96,
    "degraded": false
  }
}
```

#### 响应（v1 增量，附加字段，旧字段不变）

```json
{
  "answer": "高血压的常见症状包括：头痛、头晕、心悸。日常需限盐并规律监测血压。",
  "status": "ok",
  "intent": "DISEASE_SYMPTOM",
  "evidence": [
    { "kind": "graph", "title": "高血压", "detail": "疾病-症状", "source": null, "stage": "graph" },
    { "kind": "document", "title": "中国高血压防治指南", "detail": "[1] 第23页", "source": "高血压指南.pdf", "stage": "rag" }
  ],
  "disclaimer": "以上信息仅供健康咨询参考，不构成诊断或处方建议；如有明显不适，请及时就医。",
  "meta": {
    "mode": "hybrid",
    "route": "hybrid",
    "intent": "DISEASE_SYMPTOM",
    "timings": { "link": 14, "graph": 88, "retrieve": 340, "compose": 1900 },
    "notes": [],
    "cached": false,
    "elapsed_ms": 2342,
    "degraded": false
  }
}
```

#### 字段说明

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `answer` | string | 回答正文。**可能为空字符串**（当 `status=insufficient` 且上游只给提示时，提示在 `answer` 里，不会为空；但仍建议按"可能极短"处理） |
| `status` | enum | 见 2.2 |
| `intent` | string \| null | 识别意图；未识别为 `null` |
| `evidence` | array | 证据列表，**可能为空数组**；顺序 = 展示顺序 |
| `evidence[].kind` | enum | 见 2.4 |
| `evidence[].title` | string | 证据标题（`graph` 为实体名，`document` 为文献标题或文件名） |
| `evidence[].detail` | string \| null | 补充说明（`graph` 为中文标签，如 `疾病-症状`，有时带后缀 `（知识图谱）`） |
| `evidence[].source` | string \| null | 源文件名；`graph` 证据恒为 null |
| `evidence[].stage` | string \| null | **v1 新增**，`graph` \| `rag`，标识证据来自哪一路 |
| `disclaimer` | string \| null | 免责声明。实践上**恒非空**（`QAService.answer` 统一补默认文案）；但 schema 允许 null，前端仍须判空 |
| `meta.intent` | string \| null | **与顶层 `intent` 相同**（❓ 见 A2'） |
| `meta.route` | enum \| null | 实际执行路径，见 2.3 |
| `meta.mode` | enum | **v1 新增**，回显请求的 `mode`（不是实际路径；判断实际路径请读 `route`） |
| `meta.timings` | object | **v1 新增**，见 2.6 |
| `meta.notes` | string[] | **v1 新增**，降级/重试等说明，人类可读中文 |
| `meta.agent_trace` | array | **v1 新增**，仅 `mode=agent`；元素 `{tool, args, ms, ok, note}`，`note` 为失败原因或补充说明（如 `result_not_anchored`） |
| `meta.cached` | bool | 是否命中服务端缓存（TTL 600s，容量 512） |
| `meta.elapsed_ms` | int | **服务端**处理耗时，从用例入口起算；不含网络与 FastAPI 反序列化 |
| `meta.degraded` | bool | 是否发生降级或生成组件不可用 |
| `meta.blocked` | bool | **v11 新增**，事实护栏是否整段拦下了答案（正文已换成说明，原答案不予展示）；按句删成功不算拦截，此时 `degraded=true` 且正文（rag/agent）或 `meta.notes`（hybrid）说明「已隐藏 N 处…」；仅 rag / hybrid / agent 可能为 true，graph 摘要不过护栏 |
| `meta.graph_path` | string \| null | **P0 新增**，图谱回答走的路：`template` \| `nl2cypher` \| `page` \| `none`；`page` 表示结果超过上限、走翻页补充；agent 模式同样记录（按工具实际走过的路，生成式优先），非图谱模式为 null |
| `meta.gate` | string \| null | **P0 新增**，图谱资格判定：放行理由 `intent_anchor` / `multi_anchor`；真正拦下 `no_graph_intent` / `no_anchor` / `result_not_anchored`；`unanchored` 表示结果已采信但标注「未锚定，仅供参考」（不计入拦下）。影子期（`graph_recall_gate=1`）以 `shadow:` 前缀出现 |
| `meta.cypher` | string \| null | **v8 新增**，实际执行的生成式查询（最多 500 字，空白折叠）；仅 `graph` 模式的生成式回答有值，供前端折叠回显 |

#### 响应时间预算（2026-12-02 实测，20 题 × 4 模式）

| 路径 | P50 | P95 | 说明 |
| --- | --- | --- | --- |
| `graph`（模板命中、短答案） | **8 ms** | 17 ms | 纯 Cypher，不调模型 |
| `graph`（长文属性 + 摘要） | 1.2 s | **12.6 s** | 病因/预防这类长文本会触发一次 LLM 摘要 |
| `graph`（NL2Cypher 兜底） | ~1.5 s | ~3 s | 模板无覆盖时才发生 |
| `rag` | **3.2 s** | 5.1 s | 首问含 BGE-M3 冷加载，实测出现过 22 s 的冷启动尖峰 |
| `hybrid` | **5.1 s** | 14.9 s | 两段串行 + 融合生成 |
| `agent` | **3.5 s** | 20.2 s | 平均 2.6 次工具调用；实测单题最长 37 s（见下方风险） |
| 命中缓存 | < 5 ms | — | `timings` 为空 |

> ⚠️ **`agent` 的 20 s 预算只在"步与步之间"检查**：单次模型调用本身可能超过预算
> （实测有一题跑到 37 s，因为一次 `complete_with_tools` 就耗时 20 s+）。
> 若要硬性上限，得把 `llm_timeout_s` 调低，而不是只依赖循环里的截止检查。
>
> 前端超时建议：`mode=agent` 给 45 s，其余给 15 s；`hybrid` 首次请求额外留冷启动余量。

#### 典型业务失败样本

**未识别出实体**（HTTP 200）：

```json
{
  "answer": "没有从问题中识别出明确的疾病对象，请补充具体名称，例如“感冒有什么症状”。",
  "status": "insufficient",
  "intent": "DISEASE_SYMPTOM",
  "evidence": [],
  "disclaimer": "以上信息仅供健康咨询参考，不构成诊断或处方建议；如有明显不适，请及时就医。",
  "meta": { "intent": "DISEASE_SYMPTOM", "route": "graph", "cached": false, "elapsed_ms": 41, "degraded": false }
}
```

**图谱不可用且无 RAG 兜底**（HTTP 200）：

```json
{
  "answer": "知识库暂时不可用，请稍后再试。",
  "status": "degraded",
  "intent": "DISEASE_SYMPTOM",
  "evidence": [],
  "disclaimer": "以上信息仅供健康咨询参考，不构成诊断或处方建议；如有明显不适，请及时就医。",
  "meta": { "intent": "DISEASE_SYMPTOM", "route": "graph", "cached": false, "elapsed_ms": 8003, "degraded": true }
}
```

**非法请求**（HTTP 200）：

```json
{
  "answer": "该请求包含不被允许的查询操作，已拒绝执行。",
  "status": "error",
  "intent": "UNSAFE",
  "evidence": [],
  "disclaimer": "以上信息仅供健康咨询参考，不构成诊断或处方建议；如有明显不适，请及时就医。",
  "meta": { "intent": "UNSAFE", "route": null, "cached": false, "elapsed_ms": 2, "degraded": false }
}
```

#### 角色与模式约束（v3，agent 已恢复）

| 情况 | 结果 |
| --- | --- |
| 未登录 | 401 `unauthenticated` |
| 管理员账号调用 | **403 `admin_no_chat`**，提示「管理员账号不提供问答功能，请使用咨询人员账号。」 |
| 非法 mode | 422 `invalid_request` |

每次调用（含失败）都会写一条问答记录（§4.11），响应头带 `X-Request-Id`（§4.12）。
涉及用药/诊疗决策的问题，`disclaimer` 会追加一句就诊指引（`domain/guardrail/boundary.py::RISK_DISCLAIMER`）。

---

### 4.4 `/v1/admin/documents` — 上传暂存区（v11 新增）

**GET**：列出 `data/uploads/` 里的 PDF，按修改时间倒序。

```json
{ "items": [{ "name": "指南.pdf", "size": 10240, "modified_at": "2026-12-05T02:40:34Z", "sha256": "…64 位…" }], "directory": "data/uploads" }
```

**POST**：不用 multipart，前端直接发原始字节，文件名放 `X-Filename`（URL 编码，兼容中文）。

| 项 | 约定 |
| --- | --- |
| 请求头 | `Content-Type: application/pdf`、`X-Filename: %E6%8C%87%E5%8D%97.pdf` |
| 大小上限 | 20 MB |
| 去重 | 按内容 sha256；重复时返回 `duplicate=true`，不重复落盘 |
| 同名不同内容 | 自动加 ` (2)` 后缀，不覆盖 |

```json
{ "duplicate": false, "name": "指南.pdf", "items": [ … ] }
```

| 错误 | HTTP | code |
| --- | --- | --- |
| 不是 PDF / 带路径 / 空文件名 | 400 | `invalid_filename` |
| 超过 20 MB | 400 | `file_too_large` |
| 请求体为空 | 400 | `empty_file` |

**DELETE `/v1/admin/documents/{name}`**：只接受文件名本身（拒绝路径成分），返回最新列表；文件不存在返回 404 `document_not_found`。

> 只落盘、不入库：暂存区与语料目录分开，删除只动暂存区，不影响已入库内容。
> **重建接口已下线**（`POST/GET /v1/admin/reindex` 返回 404）：换语料或索引损坏时，由运维停服后跑
> `python -m contexts.medical_qa.cli ingest` 再重启——Milvus Lite 单进程独占，服务在跑时脚本会撞锁。

### 4.6 `POST /v1/auth/login` — 登录（v2 新增）

```json
// 请求
{ "username": "consultant", "password": "********" }

// 200
{ "username": "consultant", "role": "user", "role_label": "咨询人员" }
```

响应头带 `Set-Cookie: xl_session=…; HttpOnly; SameSite=Lax; Path=/; Max-Age=28800`。

| 情况 | HTTP | code |
| --- | --- | --- |
| 账号或密码错误 | 401 | `bad_credentials` |
| 未配置账号 | 503 | `auth_not_configured` |

> 用户不存在与密码错误返回**同一个** 401 `bad_credentials`，不区分，避免枚举账号。

### 4.7 `POST /v1/auth/logout` / `GET /v1/auth/me`

- `logout`：清 Cookie，返回 `{"ok": true}`；重复调用也返回 200。
- `me`：返回当前会话 `{username, role, role_label}`；未登录返回 401 `unauthenticated`。

### 4.8 `GET /v1/admin/health` · `POST /v1/admin/health/deep` — 健康明细（管理员）

`GET` 与 `GET /health` **同源同结构**，差别只在权限；它是**浅检**：只确认产物在不在。

| 组件 | 浅检判定 | `detail` 示例 |
| --- | --- | --- |
| neo4j | 真连一次 `RETURN 1` | `connected` |
| milvus | 索引文件存在 | `索引文件已就绪（未连接校验）` |
| bm25 | 索引文件存在 | `BM25 索引文件已就绪（未加载校验）` |
| embedding | 模型目录存在 | `模型目录已就绪（未加载校验）` |
| llm | 密钥非空 | `密钥已配置（未调用）` |

`POST` 是**深度检测**：复用容器里已经加载的实例做真实调用，结果缓存 60 秒。

| 组件 | 深检动作 | `detail` 示例 |
| --- | --- | --- |
| milvus | `get_collection_stats` | `集合可查询，1277 条` |
| bm25 | 加载索引并取文档数 | `索引已加载，1277 篇` |
| embedding | 编码一次短文本 | `模型可用，维度 1024` |
| llm | 真发一次 `max_tokens=1`（8 s 超时） | `调用成功，模型 deepseek-flash，481 ms` |
| neo4j | 同浅检 | `connected` |

两者返回**同一个 `HealthResponse` 结构**，所以前端可复用渲染逻辑；深检失败时 `ok=false`，`detail` 只给异常类名，不给堆栈。

### 4.9 `GET /v1/admin/config` · `PATCH /v1/admin/config` — 运行配置

```json
{ "items": [
  { "key": "hybrid_doc_top_k", "value": "6", "source": "env", "editable": true },
  { "key": "llm_model",        "value": "deepseek-flash", "source": "env", "editable": false }
] }
```

- `source`：`env`（来自配置文件的生效值）或 `override`（在线改过，存 SQLite）。
- **只有界面上看得见的项才可能被改**：可改白名单为 `hybrid_doc_top_k`、`agent_timeout_s`、`agent_max_steps`、
  `retrieval_min_score` 四项，且必须同时出现在展示列表里；`agent_max_tool_calls` 只在展示列表、不可改。
  这些值都在**每次请求时读取**，改完立即生效。
- `retrieval_min_score` 是文献相似度阈值（0–1 的浮点，默认 0.55）：低于它的片段直接丢弃。
  它是**语料相关的绝对分**，换语料或换嵌入模型必须重测，见 `docs/09_RAG全流程.md` §3.3。
- **v11 起 `graph_recall_gate` 不再出现在配置表**：它只决定「生成与模板都没查到时说什么话」，
  不拦截已生成的答案，放界面上会被读成「拦截开关」。值固定在配置文件默认 `1`（影子）。
- `PATCH` 请求体 `{ "key": "...", "value": "..." }`；不可改 400 `setting_not_editable`，类型转换失败 400 `invalid_setting_value`。

### 4.10 `GET /v1/admin/errors` — 异常日志（管理员）

`?limit=50&level=error`（`level` 可省略，最大 200）。返回按时间倒序的事件列表：

```json
{ "items": [
  { "id": 12, "ts": "2026-12-03T04:06:01Z", "level": "error",
    "code": "UNSAFE", "message": "该请求包含不被允许的查询操作，已拒绝执行。",
    "path": "/v1/chat", "elapsed_ms": 0,
    "request_id": "c0eaea7d", "detail": null, "mode": "hybrid" }
] }
```

- `request_id`：与响应头 `X-Request-Id` 同一个值，用来把「异常日志 ↔ 问答记录 ↔ 访问日志」串起来。
- `detail`：异常类名或降级说明；`mode`：当时用的模式。
- 只保留**最近 500 条**，超出自动删除最旧的。
- **不保存用户问题原文**：这里只有路径、错误码、异常类型名与耗时。要连问题一起看，去问答记录（4.11）。
- 只记「机器故障导致的失败」：依据不足（`insufficient`）是正常业务结论，不写这里。
- **级别**（v11）：`error` = 系统故障（模型超时、依赖连不上、未捕获异常）；`warning` = 内容被拦
  （护栏判定无依据、提示词注入被拒，`code` 以 `UNSAFE` 为主）。三枚 chip「全部 / 错误 / 警告」即按此筛选。

### 4.11 `GET /v1/admin/records` · `PATCH /v1/admin/records/{id}` · `DELETE /v1/admin/records` — 问答记录（管理员）

与异常日志分开：异常日志回答「服务好不好」，问答记录回答「答得对不对」。

`GET ?limit=10&page=2&status=poor&mode=graph`（v11：每页默认 10，筛选项从 `graph_path` 换成 `mode`）：

```json
{ "items": [
  { "id": 7, "ts": "2026-12-03T04:06:01Z", "username": "consultant", "role": "user",
    "mode": "hybrid", "route": "graph", "status": "insufficient", "intent": "symptom",
    "elapsed_ms": 2140, "evidence_count": 0, "degraded": false, "cached": false,
    "question": "……", "answer": "……", "handled": false,
    "graph_path": "none", "gate": "no_graph_intent" }
  ],
  "summary": { "total": 1, "template": 0, "nl2cypher": 0, "none": 1, "gate_blocked": 1,
               "rag": 0, "graph": 1, "hybrid": 0, "agent": 0, "auto": 0 },
  "total": 57, "page": 2, "page_size": 10 }
```

- `status`：`ok` / `degraded` / `insufficient` / `error`；特殊值 **`poor`** = `insufficient` + `error`
  （它只是这两个状态的并集，界面上不再单列「待改进」）。
- `mode`（**v7**）：`rag` / `graph` / `hybrid` / `agent` 精确筛选；非枚举值返回 422。
  参数 `graph_path` 已从接口移除（内部实现细节，对使用者没有意义）。
- `summary`（**v7**）：本页记录的**图谱路径与模式**分布（`template` / `nl2cypher` / `none`，以及 `rag` / `graph` / `hybrid` / `agent` / `auto`）；`gate_blocked` 只算**真正被拦下**的
  （`no_graph_intent` / `no_anchor` / `result_not_anchored`），影子期的 `shadow:` 前缀不计。
- `page`（**v9**）：页码，从 1 开始，`ge=1`，0 或负数返回 422；越界页返回空 `items` 但 `total` 照给。
- `total` / `page_size`：按当前筛选条件统计的总条数与每页条数（`limit` 默认 **10**，收敛到 1~200）。
- **每次 `/v1/chat` 都写一条**（任何状态），失败不影响本次回答。
- 只保留**最近 500 条**；`DELETE` 清空（`{"deleted": n}`，不清 `total` 是前端的事）；`PATCH { "handled": true }` 标记已看过（`{"ok": true}`）。
- **这里保存问题与回答原文**：这是「发现答不了的问题」的前提。因此：仅管理员可见、只存本地 `var/app.db`、
  有 500 条上限、可一键清空，登录页也明示了这件事。健康问题属于敏感个人信息，正式上线前需要补隐私告知与保留期限。

### 4.12 请求标识

每个响应都带 `X-Request-Id: <8 位十六进制>`。异常日志里同名字段即此值；前端报错时可把它显示出来，运维据此定位。

### 4.13 会话与多轮上下文（v5 新增，v10 收紧为单模式）

**模型（v10）**：**一个会话只有一种检索方式**。方式由首问决定、写进 `conversation.mode`，之后不许变；
想换方式提问就是新建会话。

```json
POST /v1/conversations {"title": "高血压用药"}
→ 201 {"id": "a1b2c3d4", "title": "高血压用药", "created_at": "…", "updated_at": "…",
       "message_count": 0, "mode": null}
```

- `GET /v1/conversations` → `{"items": […]}`，按 `updated_at` 倒序，最多 50 条/人；每条带 `mode`。
- `GET /v1/conversations/{id}` → 摘要 + `messages`（按写入顺序）；每条消息含
  `mode / role / text / status / resolved_question / evidence / notes / agent_trace / elapsed_ms`；
  **v8** 起另带 `graph_path / gate / cypher`（与当次响应一致，刷新后仍可回显生成的查询）。
- `mode` 的三种取值形态：① 新建且还没提问 → `null`；② 正常 → `graph` 之类；
  ③ **老会话**（v10 之前创建，`conversation.mode` 为 NULL）→ 服务端按**首条消息**的 `mode` 现算，
  所以这批数据里仍可能出现「一个会话混过多种模式」的历史事实，但 API 口径统一为「首条」。
- **只允许本人访问**：别人的会话一律 404 `conversation_not_found`，不区分「不存在」与「不是你的」。
- 新建超过每人上限时先回收最旧的**空会话**；仍超限返回 409 `too_many_conversations`。
- 单会话消息上限 50 条（一问一答算两条），超出返回 409 `conversation_full`。
- **v10 新增 `DELETE /v1/conversations`**：清空当前账号的全部会话与消息，返回 `{"deleted": n}`。
  它**不动** `qa_record`（管理员问答记录是审计流水，有自己的一键清空）。
- **v10 新增 409 `conversation_mode_mismatch`**：带上 `conversation_id` 却换了 `mode`。
  前端应当在切换模式后提问时**不带** `conversation_id`（由服务端建新会话），这条错误码是给脚本兜底的。

**`POST /v1/chat` 的增量**：

| 字段 | 位置 | 说明 |
| --- | --- | --- |
| `conversation_id` | 请求（可选） | 不传则新建一个会话，单轮行为与之前一致 |
| `conversation_id` | 响应 | 本次问答所属会话 |
| `message_id` | 响应 | 写入会话的那条回答消息 id |
| `resolved_question` | 响应 | 有上文时改写后的问题；前端要显示「理解成：…」 |

**上下文规则**：

1. 取**同一模式线程**最近 3 轮（6 条消息）作为上文；
2. 问题短于 12 字、或含「它 / 这个 / 还有 / 呢」这类承接词时，先让模型改写成独立问句，
   **改写后的问题用于检索**（检索不看历史，只认问题原文）；
3. 生成时把最近 3 轮作为【对话上文】拼进提示词；agent 模式直接把历史回填进 messages；
4. **有上文时不读写回答缓存**——多轮答案依赖上文，缓存键覆盖不了整段对话。

---

## 5. 降级与状态矩阵

### 5.1 v0（`mode=auto`）

| 情况 | route | status | degraded | evidence |
| --- | --- | --- | --- | --- |
| 正常图谱 | `graph` | `ok` | false | graph |
| 图谱空结果 | `graph` | `insufficient` | false | 空 |
| 未识别实体 | `graph` | `insufficient` | false | 空 |
| 图谱故障 → 有 RAG | `rag` | `degraded` | true | document |
| 图谱故障 → 无 RAG | `graph` | `degraded` | true | 空 |
| RAG 无召回 | `rag` | `insufficient` | false | 空 |
| RAG 单路降级（只挂了一路） | `rag` | `ok` / `insufficient` | **true** | document（若有） |
| RAG 检索整体不可用（两路都挂） | `rag` | `error` | true | 空 |
| RAG 生成失败 | `rag` | `degraded` | true | document |
| Agent 故障 → 退 RAG | `rag` | `degraded` | true | document |
| 寒暄 | `direct` | `ok` | false | 空 |
| 非法请求 | `null` | `error` | false | 空 |
| 未预期异常 | `null` | `error` | true | 空 |

### 5.2 v1（显式模式）

原则：**显式选模式 = 只吃这一路**，不跨模式静默降级（唯一例外 `hybrid` 可退单路）。完整矩阵见 `docs/10_双路与Agent全流程.md` §1.5 与 §2.6。

---

## 6. 变更记录

| 版本 | 日期 | 变更 | 兼容性 |
| --- | --- | --- | --- |
| v0 | 2026-12-01 | 现状契约：`/`、`/health`、`/v1/chat`（无 mode）、`/v1/admin/reindex` | — |
| v0.1 | 2026-12-02 | 补齐枚举总表、错误矩阵、时间预算、歧义清单 | 仅文档 |
| v1 | 未实现 | 新增 `mode` 请求字段；新增 `meta.mode` / `meta.timings` / `meta.notes` / `meta.agent_trace` / `evidence[].stage` | 向后兼容（纯增量） |
| v1.1 | 2026-12-02 | **行为变更**：检索两路全挂时 `status` 由 `insufficient` 改为 `error`（不再把服务故障说成"没有资料"）；单路降级置 `degraded=true` 并在 `meta.notes` 说明。依据检查异常不再阻断回答 | 客户端若按 `insufficient` 判定"无资料"需同步（见 §5.1） |
| v2 | 2026-12-03 | **破坏性变更**：`POST /v1/chat` 需要登录；`/v1/admin/*` 从静态口令改为管理员角色；新增 `/v1/auth/login|logout|me`、`/v1/admin/health|config|errors`；错误码新增 `unauthenticated` / `bad_credentials` / `forbidden` / `setting_not_editable` / `invalid_setting_value` / `auth_not_configured` | 所有调用方需先登录并携带 Cookie；`X-Admin-Token` 失效 |
| v3 | 2026-12-03 | **破坏性变更**：`mode=agent` 返回 422（实现层保留）；管理员调用 `/v1/chat` 返回 403 `admin_no_chat`；`/v1/admin/config` 只展示且只接受 `hybrid_doc_top_k` 的在线修改。**增量**：`X-Request-Id`；`/v1/admin/health/deep`；`/v1/admin/records` 三个接口；`/v1/admin/errors` 增 `request_id`/`detail`/`mode`；重建状态增 `progress`/`error_detail`/`last_build` | 仍在用 `agent` 的调用方需改；其余向后兼容 |
| v4 | 2026-12-03 | **恢复**：`mode=agent` 重新可用；`/v1/admin/config` 恢复展示 `agent_*` 三项（两项可改、一项只读）。**行为修正**：确定性回退的答案由 `ok` 改为 `degraded`，正文只保留前 3 条检索片段 | 相对 v3 是回滚式变更；前端恢复第四个选项卡 |
| v5 | 2026-12-03 | **增量**：新增会话五个接口（`/v1/conversations`）；`POST /v1/chat` 增 `conversation_id` 入参，响应增 `conversation_id` / `message_id` / `resolved_question`；新增错误码 `conversation_not_found` / `conversation_full` / `too_many_conversations`。**行为变更**：带上文时不做回答缓存 | 不带 `conversation_id` 的旧调用仍然可用（服务端自动建会话） |
| v6 | 2026-12-03 | **增量**：`meta.graph_path`（`template` / `nl2cypher` / `none`）与 `meta.gate`（资格判定，影子期带 `shadow:` 前缀）；`/v1/admin/config` 新增可改项 `graph_recall_gate`（0 关 / 1 影子 / 2 开）；`/v1/admin/records` 每条记录增 `graph_path` / `gate`。**行为变更**：图谱模板命中但属性为空时 `status` 由 `ok` 改为 `insufficient` | 向后兼容（纯增量 + 状态更准确）；判 `ok` 的调用方会更早看到 `insufficient`，与正文一致 |
| v7 | 2026-12-03 | **增量**：`agent` 模式也记录 `meta.graph_path` / `meta.gate`（按工具实际走过的图谱路径，生成式优先；结果被锚定校验丢弃时 `gate=result_not_anchored`）；`nl2cypher` 工具要求 `entity` 参数、且结果必须沿一跳连回该实体，否则以 `ok=false, note=result_not_anchored` 回填给模型 | 向后兼容；agent 中不带 `entity` 的生成调用会拿到 `missing_entity` 错误，模型通常下一轮补上 |
| v8 | 2026-12-03 | **增量**：`meta.cypher`（生成式查询回显，≤500 字）；`/v1/admin/records` 增 `graph_path` 筛选与 `summary` 本页分布；会话消息（`GET /v1/conversations/{id}`）增 `graph_path` / `gate` / `cypher`，刷新后仍可回显 | 纯增量；`graph_path=drop` 这类非枚举值返回 422，避免拼错参数静默返回全量 |
| v9 | 2026-12-03 | **增量**：`/v1/admin/records` 增 `page` 入参与 `total` / `page` / `page_size` 出参，管理端问答记录改为分页（每页 20 条，`limit` 默认值同步改为 20）；`page=0` 返回 422，越界页返回空列表但 `total` 照给 | 纯增量；不带 `page` 的老调用等价于第 1 页；不带 `limit` 的老调用从 50 条变 20 条（`/v1/admin/errors` 仍是 50） |
| v10 | 2026-12-03 | **破坏性语义变更**：一个会话只有一种检索方式——`conversation.mode` 由首问锁定，带上 `conversation_id` 换 `mode` 提问返回 409 `conversation_mode_mismatch`。**增量**：会话列表与详情增 `mode`（老会话按首条消息现算，只加列不回填）；新增 `DELETE /v1/conversations` 清空本人全部会话 | 前端必须改：换模式提问时**不带** `conversation_id`。旧脚本若在同一会话里切模式会被 409 拒绝，这是有意的（原来那样写会让「这条会话是什么方式」失去意义） |
| v11 | 2026-12-05 | **破坏性变更**：`/v1/admin/reindex`（POST/GET）下线，重建改由运维脚本执行。**增量**：新增 `/v1/admin/documents`（列表 / 上传 / 删除，原始字节 + `X-Filename`，按 sha256 去重，20 MB 上限）；`/v1/admin/records` 的筛选从 `graph_path` 改为 `mode`（rag/graph/hybrid/agent），`limit` 默认 20 → 10，`summary` 保留图谱路径分桶并新增模式分桶、`gate_blocked` 只算真正被拦；异常日志新增级别语义（`warning` = 内容被拦）。**行为修正**：生成结果在链接不到实体时，会用语句里的实体名做一次自锚定，锚定成功不再加「仅供参考」 | 管理端前端需同步：重建卡片删除、记录页改按模式筛、新增文献页；`/v1/admin/reindex` 的调用方会拿到 404 |
| v12 | 2026-12-06 | **行为修正**：事实护栏没过时不再一律整段拦截——先按护栏给出的原句逐句删除，保留可核实内容（`status=ok`、`degraded=true`、`meta.blocked=false`，正文或 `meta.notes` 说明「已隐藏 N 处无法在资料中核实的内容。」，文献证据照常给）；只有断言对不上任何句子、删完有效内容不足、或护栏没给出可定位原句（bare-false，`unsupported` 为空）时，才整段拦截（`insufficient` / 有图谱事实时 `degraded`，`meta.blocked=true`） | 客户端无需改字段；若按「`degraded=true` 就当整段不可信」处理，需改为读正文末尾说明并保留可核实部分 |

---

## 7. 前端对接要点（最小可用）

1. **先读 `status`，再看 HTTP 码。** 200 + `status=error` 是合法响应。
2. **`evidence` 可能为空**，渲染层必须能只展示正文。
3. **`meta.cached=true` 时 `timings` 为空**，不要画耗时条。
4. **不要硬编码 `/health` 的组件键名**，按字典渲染。
5. **`intent` 用枚举值做逻辑，用中文表做展示**，不要反查中文。
6. **`answer` 里可能含 `[1]` `[2]` 引用标记**，需在渲染时与 `evidence` 序号对齐；标号越界的情况服务端已清洗，前端不必再校验。
7. **不支持多轮**，历史记录是前端本地能力，不要期待服务端记住上下文。
8. **`mode=agent` 需要单独的等待体验**：它是最慢的一种（实测 3.5–8 s），且可能退回确定性编排。
   前端要展示 `meta.agent_trace`（工具名 / 参数 / 耗时 / 是否成功）；**`agent_trace` 为空时说明这次是回退链路的答案**，必须显式说明。
9. **会话是 HttpOnly Cookie**：`fetch` 必须带同源凭据（`credentials: 'same-origin'`），前端读不到令牌，也不要在 `localStorage` 里存任何凭据。
10. **401 统一跳登录**：任何接口返回 401 就清空本地会话状态并跳 `/login?next=<当前路径>`，不要显示成"请求失败"。

---

## 8. 歧义与待确认（**不得据此编码**）

| 编号 | 歧义 | 现状 | 影响 | 建议 |
| --- | --- | --- | --- | --- |
| A1 | `GET /` 的 `name` 含品牌字样 | 已改为产品名「大健康 AI 智能问述平台」，不含机构名 | — | **已关闭**；前端不渲染该字段 |
| A2 | 403 与 503 都被归一为 `http_error` | 见 1.4 | 前端无法区分"没权限"和"服务没起" | **v2 已部分解决**：401/403 现在有独立错误码；503 仍是 `http_error` |
| A2' | `intent` 在顶层和 `meta` 双写 | 两者恒相同 | 冗余、易不一致 | 保留双写（兼容），文档声明"以顶层为准" |
| A3 | `evidence.kind="model"` | 预留，永不返回 | 前端若按三值穷举会多一个死分支 | 前端只需处理 `graph` / `document` |
| A4 | `status=error` 时 `evidence` 是否恒空 | 构造时未传，实际为空 | schema 未强制 | 文档声明恒空，新增测试固化 |
| A5 | `route=hybrid` 实际不出现 | 见 2.3 | 前端若按 `route` 分支会漏 | **v1 修复**；v0 前端不要依赖 `hybrid` |
| A6 | `/health` 的 `components` 键集合是否算契约 | 当前固定 5 个（`neo4j`/`milvus`/`bm25`/`embedding`/`llm`） | 新增探针会改变键集合 | 前端按字典遍历；**不承诺**键集合稳定 |
| A7 | 500 与 422 的 `message` 文案是否对外承诺 | 现状固定 | 文案变更算不算破坏兼容 | 建议不承诺文案，只承诺 `code` |
| A8 | `/v1/chat` 无鉴权、无限流 | **v2 已加登录**，限流仍未做 | 未登录不能再调用；但同一账号仍可无限刷 | 部署层加网关限流；契约层暂不加 |
| A9 | 是否需要流式（SSE） | 无 | agent 模式 4–20 s，无进度反馈体验差 | 二期评估；本期用前端假进度 |
| A10 | `/v1/admin/reindex` 的 `report` 内部结构 | 取决于摄入流程 | 运维脚本无法稳定解析 `report` | 只依赖 `running/ok/error` 三个字段；`report` 视为调试信息 |
| A11 | `mode` 取值大小写 | 建议全小写 | 前端易写成 `RAG` | 服务端严格匹配，非法值 422 |

**歧义处理流程**：发现新歧义 → 记入本表并给出建议 → 需求方拍板 → 更新本文档版本号 → 才允许写代码或测试断言。
