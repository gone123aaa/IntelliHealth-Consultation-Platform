"""通用 HTTP 适配器：把任意 RAG 的检索接口接进来。

请求约定（可通过自定义 headers 带鉴权）：
    POST <url>
    Content-Type: application/json
    {"id": "q001", "question": "...", "query": "...", "top_k": 10}

响应约定（任选其一）：
    {"hits": [{"chunk_id": "...", "score": 0.8, "text": "...", "source": "...", "page": 1}]}
    或直接返回数组，或外壳键为 results / chunks / documents / items / data。
字段别名见 `base.py`（例如 id、content、similarity 等也能识别）。
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Mapping

from rag_eval.adapters.base import AdapterError, RetrieverAdapter, coerce_hits
from rag_eval.models import GoldenItem, Hit


class HttpAdapter(RetrieverAdapter):
    """调用 HTTP JSON 接口的适配器。"""

    name = "http"
    variants: tuple[str, ...] = ("default",)

    def __init__(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: float = 60.0,
    ) -> None:
        self._url = url
        self._headers = dict(headers or {})
        self._timeout = timeout

    def retrieve(self, item: GoldenItem, top_k: int, variant: str = "default") -> list[Hit]:
        body = json.dumps(
            {"id": item.id, "question": item.question, "query": item.question, "top_k": top_k},
            ensure_ascii=False,
        ).encode("utf-8")
        headers = {"Content-Type": "application/json; charset=utf-8", **self._headers}
        request = urllib.request.Request(self._url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            raise AdapterError(f"HTTP {exc.code}：{exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise AdapterError(f"请求失败：{exc}") from exc
        try:
            payload: Any = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise AdapterError(f"响应不是合法 JSON：{exc}") from exc
        return coerce_hits(payload, top_k=top_k)

    def describe(self) -> dict[str, Any]:
        return {"adapter": "http", "url": self._url, "timeout_s": self._timeout}
