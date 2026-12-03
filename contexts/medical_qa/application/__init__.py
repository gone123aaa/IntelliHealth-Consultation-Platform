"""应用层包。

职责：
- 编排领域能力完成一次完整用例：问答、检索增强、多跳、缓存与重建。

主要模块：
- qa_service：问答主流程。
- router：路由决策。
- rag_service：开放式问答。
- agent：LangGraph 多跳。
- linker / singleflight / reindex：懒加载、并发去重、向量库重建。
"""
