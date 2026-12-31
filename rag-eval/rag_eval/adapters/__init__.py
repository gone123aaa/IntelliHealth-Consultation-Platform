"""适配器注册与创建。

`--adapter` 取值：
- `xinglin`                本仓库（大健康项目）文献检索
- `jsonl:<文件路径>`        回放导出的检索结果
- `http://...` / `https://...`  通用 HTTP 检索接口
- `python:模块:函数`        直接调用 Python 可调用对象
"""

from __future__ import annotations

from typing import Any

from rag_eval.adapters.base import AdapterError, RetrieverAdapter
from rag_eval.adapters.callable import CallableAdapter
from rag_eval.adapters.http import HttpAdapter
from rag_eval.adapters.jsonl import JsonlAdapter

__all__ = ["AdapterError", "RetrieverAdapter", "create_adapter"]


def create_adapter(spec: str, *, options: dict[str, Any] | None = None) -> RetrieverAdapter:
    """按 `--adapter` 描述符创建适配器。

    Args:
        spec: 适配器描述符（见模块说明）。
        options: 可选参数（min_score / recall_top_k / final_top_k / timeout / headers）。

    Returns:
        适配器实例。

    Raises:
        AdapterError: 描述符无法识别或创建失败。
    """
    opts = options or {}
    spec = (spec or "").strip()
    if not spec:
        raise AdapterError("--adapter 不能为空")

    if spec == "xinglin":
        from rag_eval.adapters.xinglin import XinglinAdapter

        return XinglinAdapter(
            opts.get("project_root"),
            min_score=opts.get("min_score"),
            recall_top_k=opts.get("recall_top_k"),
            final_top_k=opts.get("final_top_k"),
        )
    if spec.startswith("jsonl:"):
        return JsonlAdapter(spec[len("jsonl:"):])
    if spec.startswith(("http://", "https://")):
        return HttpAdapter(spec, headers=opts.get("headers"), timeout=float(opts.get("timeout") or 60.0))
    if spec.startswith("python:"):
        return CallableAdapter(spec[len("python:"):])
    raise AdapterError(
        f"无法识别的适配器：{spec}；支持 xinglin / jsonl:<路径> / http(s)://... / python:模块:函数"
    )
