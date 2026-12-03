"""基础设施层包。

职责：
- 实现领域层端口：配置、健康检查、Neo4j、Milvus、BM25、BGE-M3、LLM、缓存。
- 承担 SDK 调用、连接管理与错误转换，不包含业务规则。

主要模块：
- config / health / logging / aliases：配置与通用能力。
- neo4j_graph / milvus_store / bm25_index / embeddings / llm / cache：外部依赖适配。
- pdf_loader / ingest / producer_import：离线数据处理与运维脚本。
"""
