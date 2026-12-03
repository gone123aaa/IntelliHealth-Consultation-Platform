"""大健康 AI 智能问述平台入口。

职责：
- 加载配置与日志，暴露 ASGI 应用对象 app。
- 支持 `python main.py` 与 `uvicorn main:app` 两种启动方式。

主要定义：
- 模块级 app：ASGI 应用。
- 函数：main（本地启动）。
"""

from __future__ import annotations

import logging

from contexts.medical_qa.infrastructure.config import get_settings
from contexts.medical_qa.infrastructure.logging import configure_logging
from contexts.medical_qa.interfaces.api import create_app

settings = get_settings()
configure_logging(settings.log_level)

app = create_app()


def main() -> None:
    """使用 uvicorn 启动服务（读取配置中的 host/port）。"""
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()
