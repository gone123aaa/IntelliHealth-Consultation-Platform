"""检索子包。

职责：
- 提供文本切分、混合检索（dense + BM25 + RRF）、提示词拼装与引用校验。

主要模块：
- chunker：句子聚合切块。
- retriever：RRF 融合与在线检索器。
- prompt：RAG 提示词与上下文拼装。
- citation：引用标注解析与清洗。
"""
