"""RAG 检索召回率评测框架（独立工程）。

职责：
- 读取带标准 Chunk ID 的黄金测试集。
- 通过可插拔适配器调用任意 RAG 的检索接口。
- 计算 Recall@K / Precision@K / MRR / NDCG@K，输出 Markdown 报告与原始结果。

核心包只依赖 Python 标准库；具体 RAG 的接入放在 `rag_eval.adapters` 里，
外部系统也可以通过 `jsonl:` / `http://` / `python:module:attr` 三种方式接入。
"""

__version__ = "0.1.0"
