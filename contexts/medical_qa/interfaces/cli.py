"""命令行入口：ingest / ask / classify / serve / repair-producers。

职责：
- 提供离线摄入、命令行提问、意图排查、服务启动与厂商数据修复子命令。

主要定义：
- 子命令实现：_cmd_ingest / _cmd_ask / _cmd_classify / _cmd_repair_producers / _cmd_serve。
- 入口：build_parser / main。
"""

from __future__ import annotations

import argparse
import json
import sys

from contexts.medical_qa.infrastructure.config import get_settings


def _cmd_ingest(args: argparse.Namespace) -> int:
    """执行向量库摄入。

    Args:
        args: 含 reset / batch 的命名空间。

    Returns:
        进程退出码（0 表示成功）。
    """
    from contexts.medical_qa.infrastructure.ingest import ingest

    settings = get_settings()
    report = ingest(settings, reset=args.reset, batch_size=args.batch)
    print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    """命令行提问并打印回答与证据。

    Args:
        args: 含 question 的命名空间。

    Returns:
        进程退出码。
    """
    from contexts.medical_qa.interfaces.container import build_container

    container = build_container()
    assert container.qa is not None
    answer = container.qa.answer(args.question)
    print(f"[{answer.status.value}] intent={answer.intent} route={answer.route}")
    print(answer.text)
    for item in answer.evidence:
        print(f"- {item.kind.value}: {item.title} {item.detail or ''}")
    print(f"\n{answer.disclaimer}")
    return 0


def _cmd_classify(args: argparse.Namespace) -> int:
    """只做意图识别并打印实体、意图与信号（排查用）。

    Args:
        args: 含 question 的命名空间。

    Returns:
        进程退出码。
    """
    from contexts.medical_qa.interfaces.container import build_container

    container = build_container()
    assert container.qa is not None
    question, classification = container.qa.classify(args.question)
    print(
        json.dumps(
            {
                "question": args.question,
                "entities": [
                    {"name": e.name, "label": e.label.value} for e in question.entities
                ],
                "intent": classification.intent.value,
                "confidence": classification.confidence,
                "signals": dict(classification.signals),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_repair_producers(args: argparse.Namespace) -> int:
    """重建「药品-厂商」数据（支持 dry-run）。

    Args:
        args: 含 medical_json / dry_run / batch / json 的命名空间。

    Returns:
        进程退出码。
    """
    from contexts.medical_qa.infrastructure.producer_import import repair_producers

    settings = get_settings()
    report = repair_producers(
        settings,
        args.medical_json,
        dry_run=args.dry_run,
        batch_size=args.batch,
    )
    if args.json:
        print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
    else:
        print(report.as_text())
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    """启动 FastAPI 服务。

    Args:
        args: 含可选 host / port 的命名空间。

    Returns:
        进程退出码。
    """
    import uvicorn

    settings = get_settings()
    uvicorn.run("main:app", host=args.host or settings.api_host, port=args.port or settings.api_port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """构建命令行解析器。

    Returns:
        已注册全部子命令的 ArgumentParser。
    """
    parser = argparse.ArgumentParser(prog="medical_qa", description="大健康 AI 智能问述平台")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest_parser = sub.add_parser("ingest", help="向量化 data/ 下的 PDF 并写入 Milvus/BMA25")
    ingest_parser.add_argument("--reset", action="store_true", help="先清空向量集合")
    ingest_parser.add_argument("--batch", type=int, default=32, help="向量化批大小")
    ingest_parser.set_defaults(func=_cmd_ingest)

    ask_parser = sub.add_parser("ask", help="命令行提问")
    ask_parser.add_argument("question")
    ask_parser.set_defaults(func=_cmd_ask)

    classify_parser = sub.add_parser("classify", help="只看意图识别结果")
    classify_parser.add_argument("question")
    classify_parser.set_defaults(func=_cmd_classify)

    repair_parser = sub.add_parser(
        "repair-producers", help="用 medical.json 重建「药品-厂商」数据"
    )
    repair_parser.add_argument(
        "--medical-json", required=True, help="原始 medical.json 路径（每行一个 JSON）"
    )
    repair_parser.add_argument(
        "--dry-run", action="store_true", help="只解析并打印统计，不写 Neo4j"
    )
    repair_parser.add_argument("--batch", type=int, default=1000, help="写入批大小")
    repair_parser.add_argument("--json", action="store_true", help="以 JSON 输出报告")
    repair_parser.set_defaults(func=_cmd_repair_producers)

    serve_parser = sub.add_parser("serve", help="启动 FastAPI 服务")
    serve_parser.add_argument("--host", default=None)
    serve_parser.add_argument("--port", type=int, default=None)
    serve_parser.set_defaults(func=_cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    """命令行总入口。

    Args:
        argv: 参数列表；None 表示读取 sys.argv。

    Returns:
        子命令返回的退出码。
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
