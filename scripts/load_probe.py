"""并发探针：在给定并发下重复打 `/v1/chat`，量出 P50/P95 与吞吐。

为什么需要它：答辩要回答「QPS / 文档量级」这一格，光说「没测过」不行；
但单句问答（rag 一次要两次模型调用）不是网页，压测口径得自己定死，
所以把口径写进脚本，换个人跑出来的数才对得上：

- 固定一句话集合，每个并发档各自跑 `--rounds` 次；
- **每次请求给题面加带时间戳的后缀**（如 `（203012-4x2）`）：缓存键含原句，
  不加后缀第二次起直接命中缓存（`meta.cached=true`），量到的是缓存不是问答。只加
  序号也不行——第二档的序号和第一档撞车，实测 4 次全命中、量出 141 ms；
- 输出每档的 min / P50 / P95 / max 与吞吐（请求数 ÷ 墙钟秒），并统计状态分布；
- 断言 `cached=false`，一旦有缓存命中就报警——否则这组数不能用。

用法：
    python scripts/load_probe.py --levels 1,4 --rounds 4 --mode rag
    python scripts/load_probe.py --levels 1,4,8 --rounds 3 --mode hybrid --out var/load_probe.json

注意：会真调模型，一轮 4 次 ≈ 30 秒、约 8 次模型调用。测之前别停服务，
但同一时间不要跑评测（Milvus Lite 单进程锁）。
"""

from __future__ import annotations

import argparse
import http.cookiejar
import json
import math
import pathlib
import statistics
import sys
import threading
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ask import _credentials, login  # noqa: E402

QUESTIONS = (
    "高血压患者为什么要限盐",
    "2 型糖尿病的诊断标准是什么",
    "他汀类药物降低血脂的机制是什么",
    "慢性阻塞性肺疾病稳定期怎么管理",
)


def _cookie_header(opener: urllib.request.OpenerDirector) -> str:
    """从已登录的 opener 里取 cookie 串。

    Args:
        opener: `scripts.ask.login` 返回的带 CookieJar 的 opener。

    Returns:
        `name=value; name=value` 形式的 cookie 头；取不到时返回空串。
    """
    for handler in opener.handlers:
        jar = getattr(handler, "cookiejar", None)
        if jar is not None:
            return "; ".join(f"{item.name}={item.value}" for item in jar)
    return ""


def _request(
    base: str,
    cookie: str,
    question: str,
    mode: str,
    timeout: float,
) -> dict:
    """打一次问答，返回耗时与关键状态。

    Args:
        base: 服务地址。
        cookie: 登录后拿到的 cookie 头。
        question: 问句（已带去重后缀）。
        mode: 执行模式。
        timeout: 单次超时秒数。

    Returns:
        含 `wall_ms`、`status`、`cached`、`degraded`、`timings` 的字典；
        失败时含 `error`。
    """
    body = json.dumps({"question": question, "mode": mode}, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        f"{base.rstrip('/')}/v1/chat",
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8", "Cookie": cookie},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as exc:  # 压测里任何异常都算一次失败样本
        return {"wall_ms": int((time.perf_counter() - started) * 1000), "error": f"{type(exc).__name__}: {exc}"}
    meta = payload.get("meta") or {}
    return {
        "wall_ms": int((time.perf_counter() - started) * 1000),
        "status": payload.get("status"),
        "cached": bool(meta.get("cached")),
        "degraded": bool(meta.get("degraded")),
        "blocked": bool(meta.get("blocked")),
        "timings": meta.get("timings") or {},
    }


def _percentile(values: list[int], ratio: float) -> int:
    """取分位数（最近秩法，样本少时 P95 即最大值）。

    Args:
        values: 毫秒样本。
        ratio: 0~1 之间的分位比例。

    Returns:
        对应分位的整数毫秒。
    """
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(ratio * len(ordered)) - 1))
    return ordered[index]


def _run_level(
    base: str,
    cookie: str,
    mode: str,
    concurrency: int,
    rounds: int,
    timeout: float,
) -> dict:
    """跑一个并发档。

    Args:
        base: 服务地址。
        cookie: cookie 头。
        mode: 执行模式。
        concurrency: 并发数。
        rounds: 请求数（同时是线程数上限）。
        timeout: 单次超时秒数。

    Returns:
        该档的汇总字典：`concurrency`、`samples`、`wall_s`、`throughput`、`p50_ms` 等。
    """
    results: list[dict] = []
    lock = threading.Lock()
    batch_started = time.perf_counter()
    # 后缀必须带时间戳和并发档：只带序号的话，第二档会撞上第一档一模一样的题面，
    # 全部命中缓存（实测 4 次全 cached，量出来 141ms，完全不能用）。
    tag = time.strftime("%H%M%S")

    def worker(index: int) -> None:
        """跑第 index 次请求并收集结果。"""
        question = f"{QUESTIONS[index % len(QUESTIONS)]}（{tag}-{concurrency}x{index + 1}）"
        sample = _request(base, cookie, question, mode, timeout)
        with lock:
            results.append(sample)

    pending = list(range(rounds))
    while pending:
        chunk, pending = pending[:concurrency], pending[concurrency:]
        workers = [threading.Thread(target=worker, args=(index,)) for index in chunk]
        for thread in workers:
            thread.start()
        for thread in workers:
            thread.join()

    wall_s = round(time.perf_counter() - batch_started, 2)
    ok = [item for item in results if not item.get("error")]
    walls = [item["wall_ms"] for item in ok]
    return {
        "concurrency": concurrency,
        "samples": len(results),
        "failed": len(results) - len(ok),
        "cached": sum(1 for item in ok if item["cached"]),
        "degraded": sum(1 for item in ok if item["degraded"]),
        "blocked": sum(1 for item in ok if item["blocked"]),
        "status": {value: sum(1 for item in ok if item["status"] == value) for value in {item["status"] for item in ok}},
        "wall_s": wall_s,
        "throughput": round(len(results) / wall_s, 2) if wall_s else 0.0,
        "min_ms": min(walls) if walls else None,
        "p50_ms": int(statistics.median(walls)) if walls else None,
        "p95_ms": _percentile(walls, 0.95) if walls else None,
        "max_ms": max(walls) if walls else None,
        "errors": [item["error"] for item in results if item.get("error")],
    }


def main(argv: list[str] | None = None) -> int:
    """命令行入口。

    Args:
        argv: 参数列表；None 时取 sys.argv。

    Returns:
        进程退出码：0 全部成功；1 有失败或缓存命中；2 登录失败。
    """
    parser = argparse.ArgumentParser(description="并发探针")
    parser.add_argument("--base", default="http://127.0.0.1:8000", help="服务地址")
    parser.add_argument("--mode", default="rag", help="auto / rag / graph / hybrid / agent")
    parser.add_argument("--levels", default="1,4", help="并发档，逗号分隔，如 1,4,8")
    parser.add_argument("--rounds", type=int, default=4, help="每档请求数")
    parser.add_argument("--timeout", type=float, default=180.0, help="单次超时秒数")
    parser.add_argument("--user", default=None, help="登录名；缺省从环境变量或 .env 取")
    parser.add_argument("--password", default=None, help="口令；缺省从环境变量或 .env 取")
    parser.add_argument("--out", default=None, help="把结果写成 JSON 的路径")
    args = parser.parse_args(argv)

    credentials = _credentials(args.user, args.password)
    if credentials is None:
        print("没有可用账号：请用 --user/--password，或设置 ASK_USER/ASK_PASSWORD。", file=sys.stderr)
        return 2
    opener = login(args.base, credentials, min(args.timeout, 30.0))
    if opener is None:
        return 2
    cookie = _cookie_header(opener)

    # 预热一次再计时：BGE-M3 首次加载要几十秒，算进任何一档都会让 P95 失去意义。
    # 预热题也要带时间戳，否则第二次跑会命中已缓存的「预热」答案，模型根本没被叫醒。
    print("预热一次（不计入统计）……", flush=True)
    warm = _request(args.base, cookie, f"{QUESTIONS[0]}（预热{time.strftime('%H%M%S')}）", args.mode, args.timeout)
    if warm.get("error"):
        print(f"预热失败：{warm['error']}", file=sys.stderr)
        return 1
    print(f"预热完成：{warm['wall_ms']}ms status={warm.get('status')}\n", flush=True)

    levels = [int(part) for part in args.levels.split(",") if part.strip()]
    report: list[dict] = []
    for concurrency in levels:
        summary = _run_level(args.base, cookie, args.mode, concurrency, args.rounds, args.timeout)
        report.append(summary)
        print(
            f"并发 {concurrency}：{summary['samples']} 次，墙钟 {summary['wall_s']}s，"
            f"吞吐 {summary['throughput']} req/s，失败 {summary['failed']}，缓存命中 {summary['cached']}"
        )
        print(
            f"  墙钟 min {summary['min_ms']} / P50 {summary['p50_ms']} / "
            f"P95 {summary['p95_ms']} / max {summary['max_ms']} ms"
        )
        print(f"  status {summary['status']}；degraded {summary['degraded']}；blocked {summary['blocked']}")
        for error in summary["errors"]:
            print(f"  失败样本：{error}")
        print(flush=True)

    if args.out:
        out_path = ROOT / args.out if not pathlib.Path(args.out).is_absolute() else pathlib.Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"mode": args.mode, "levels": report}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"结果已写入 {out_path}")

    bad = any(item["failed"] or item["cached"] for item in report)
    if bad:
        print("注意：有失败样本或缓存命中，这组数不能直接当 QPS 口径。", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
