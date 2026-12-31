"""集中配置。

职责：
- 从环境变量与项目根 .env 读取全部运行配置。
- 提供路径解析与少量派生属性（是否配置 LLM、向量库路径等）。

主要定义：
- 常量：PROJECT_ROOT。
- 类：Settings。
- 函数：get_settings（带缓存的单例）、reset_settings_cache。
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """集中配置。所有外部依赖地址、阈值都从这里读取，领域层不感知。

    环境变量名不区分大小写，例如 DEEPSEEK_API_KEY 对应 deepseek_api_key。
    """

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    # --- 应用 ---
    app_name: str = "大健康 AI 智能问述平台"
    app_version: str = "1.0.0"
    environment: str = "dev"
    log_level: str = "INFO"
    api_host: str = "127.0.0.1"
    api_port: int = 8000

    # --- LLM（OpenAI 兼容协议）---
    deepseek_api_key: SecretStr = SecretStr("")
    deepseek_api_base: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-flash"
    llm_timeout_s: float = 60.0
    llm_max_retries: int = 2
    llm_max_tokens: int = 512
    llm_temperature: float = 0.1
    # rag 生成温度。护栏判定用 0、生成用 0.2 时，同一句会「这次被拦、下次放行」；
    # 2026-12-05 的 A/B（14 题各跑一遍）两边都是 14/14、零拦截，看不出差异，
    # 但 0 至少让「同一句两次」可复现，所以默认取 0。
    rag_temperature: float = 0.0

    # --- Neo4j 知识图谱 ---
    neo4j_uri: str = "neo4j://127.0.0.1:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr = SecretStr("")
    neo4j_database: str = "test"
    neo4j_timeout_s: float = 8.0

    # --- 向量库（Milvus Lite，文件模式）---
    # 环境变量名刻意用 MILVUS_PATH 而不是 MILVUS_URI：
    # pymilvus 在 import 时会 load_dotenv() 并读取自己的全局配置 MILVUS_URI，
    # 若我们占用该键且填的是本地相对路径，`import pymilvus` 会直接抛
    # ConnectionConfigException，整条向量路不可用。
    milvus_uri: str = Field(default="var/milvus_corpus.db", validation_alias="MILVUS_PATH")
    milvus_collection: str = "medical_chunks"
    milvus_metric: str = "COSINE"

    # --- 嵌入模型（BGE-M3，本地目录）---
    embedding_model_path: str = "models/bge-m3"
    embedding_dim: int = 1024
    embedding_device: str = "cpu"
    embedding_batch_size: int = 8

    # --- 语料与切分 ---
    data_dir: str = "data/大健康资料文档"
    # 管理端上传的 PDF 先落这里：与语料目录分开，不会被入库脚本自动扫到
    upload_dir: str = "data/uploads"
    dict_dir: str = "dict"
    bm25_index_path: str = "var/bm25_index.json"
    chunk_size: int = 500
    chunk_overlap: int = 80

    # --- 检索 ---
    # 取数上限：正向关系最大 28 条（并发症 28、药品 23），30 让它们一次列全；
    # 反向（症状/食物/药品/检查 → 疾病）最高 1001，靠截断探测报总数
    graph_topk: int = 30
    vector_topk: int = 20
    rrf_k: int = 60
    final_topk: int = 6
    # 相似度阈值：低于它的文献片段直接丢弃。绝对值随语料与模型变化，换语料要重测。
    # 当前 0.55 是在 1277 块语料上实测（库内最低 0.485、库外最高 0.534）得到的起点。
    retrieval_min_score: float = 0.55
    # 过线重排：dense 阈值过滤后的候选再用 BM25 排名做 RRF 重排（不引入新候选）。
    # 2026-12-31 黄金集 v1.1 对照实验：Recall@6 80.4%→90.6%，无声答案题行为不变。
    retrieval_lexical_rerank: bool = True
    # small-to-big 上下文扩展：rag 提示词里为每个命中块附带阅读序前后邻块（不新增引用编号）。
    # 2026-12-31 黄金集 v1.2 实验：Context Recall 92.6%→95.2%，全量覆盖 61→65/69。
    retrieval_expand_neighbors: bool = True

    # --- 会话 ---
    conversation_max_messages: int = 50   # 单会话消息上限（一问一答算两条）
    conversation_max_per_user: int = 50   # 每人会话数上限

    # --- 四模式策略 ---
    graph_nl2cypher: bool = True          # graph 模式是否允许 NL2Cypher 兜底
    graph_recall_gate: int = 1            # 图谱资格门槛：0 关 / 1 影子（只记录不拦）/ 2 开
    graph_schema_ttl_s: int = 300         # 图谱结构白名单缓存秒数
    nl2cypher_max_retry: int = 1          # 生成失败后的重试次数（不得超过 1）
    # 单次生成调用的超时：生成现在排在模板前面，60s 的默认预算会把整条链路拖死。
    # 实测生成 p50 2.2s、p90 10.9s，8s 覆盖大多数，超时即降级到模板。
    nl2cypher_timeout_s: float = 8.0
    hybrid_nl2cypher: bool = True         # hybrid 的图谱段是否也用 NL2Cypher
    hybrid_doc_top_k: int = 6             # hybrid 文献段条数
    auto_strategy: str = "v0"             # auto 的路由表版本：v0 现状 / v1 新表
    agent_max_steps: int = 5              # agent 的模型轮数上限（最后一轮不给工具，只写正文）
    agent_max_tool_calls: int = 10        # agent 的工具调用总次数上限（2026-12-05 由 6 上调：
                                          # 多症状→多候选→逐个查忌口，6 次不够用）
    agent_timeout_s: float = 24.0         # agent 总超时秒数

    # --- 缓存与并发 ---
    cache_ttl_s: int = 600
    cache_maxsize: int = 512
    request_singleflight: bool = True

    # --- 健康检查 ---
    health_timeout_s: float = 2.0

    # --- 运维接口鉴权（未配置则接口关闭）---
    admin_token: SecretStr = SecretStr("")

    # --- 登录与权限 ---
    # 账号写在 AUTH_USERS，格式 `用户名:密码:角色`，多个用逗号分隔；角色为 user / admin。
    # 例：AUTH_USERS="consultant:xxx:user,admin:yyy:admin"
    auth_users: SecretStr = SecretStr("")
    auth_jwt_secret: SecretStr = SecretStr("")
    auth_token_ttl_s: int = 8 * 3600
    auth_cookie_name: str = "xl_session"
    auth_cookie_secure: bool = False    # 本地 http 演示为 False；上 https 后必须置 True

    # --- 应用数据（异常日志、配置覆盖）---
    app_db_path: str = "var/app.db"

    @property
    def app_db(self) -> Path:
        """返回应用 SQLite 文件路径。

        Returns:
            应用库绝对路径。
        """
        return self.resolve(self.app_db_path)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def project_root(self) -> Path:
        """返回项目根目录。

        Returns:
            项目根路径（PROJECT_ROOT）。
        """
        return PROJECT_ROOT

    def resolve(self, value: str) -> Path:
        """把配置里的相对路径解析为绝对路径。

        Args:
            value: 原始路径字符串，可能是相对或绝对路径。

        Returns:
            绝对路径；相对路径以项目根为基准。
        """
        path = Path(value)
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def embedding_path(self) -> Path:
        """返回 BGE-M3 模型目录。

        Returns:
            模型绝对路径。
        """
        return self.resolve(self.embedding_model_path)

    @property
    def data_path(self) -> Path:
        """返回待向量化语料目录。

        Returns:
            语料目录绝对路径。
        """
        return self.resolve(self.data_dir)

    @property
    def upload_path(self) -> Path:
        """返回管理端上传暂存目录。

        Returns:
            上传目录绝对路径；默认 `data/uploads`。
        """
        return self.resolve(self.upload_dir)

    @property
    def milvus_path(self) -> Path:
        """返回 Milvus Lite 本地库路径。

        Returns:
            向量库路径（目录形式）。
        """
        return self.resolve(self.milvus_uri)

    @property
    def bm25_path(self) -> Path:
        """返回 BM25 索引文件路径。

        Returns:
            JSON 索引文件绝对路径。
        """
        return self.resolve(self.bm25_index_path)

    @property
    def llm_configured(self) -> bool:
        """判断是否配置了 LLM 密钥。

        Returns:
            True 表示密钥非空（不保证网络可用）。
        """
        return bool(self.deepseek_api_key.get_secret_value().strip())

    def ensure_runtime_dirs(self) -> None:
        """确保运行期目录存在（向量库父目录、BM25 索引父目录、应用库父目录）。"""
        for parent in (self.milvus_path.parent, self.bm25_path.parent, self.app_db.parent):
            parent.mkdir(parents=True, exist_ok=True)



@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """返回进程内唯一的配置实例。

    Returns:
        已缓存的 Settings。
    """
    return Settings()


def reset_settings_cache() -> None:
    """清空配置缓存并移除强制重载环境变量（测试用）。"""
    get_settings.cache_clear()
    os.environ.pop("_SETTINGS_FORCE_RELOAD", None)
