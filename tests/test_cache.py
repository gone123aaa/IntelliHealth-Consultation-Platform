from __future__ import annotations

import threading
import time

from contexts.medical_qa.application.singleflight import SingleFlight
from contexts.medical_qa.domain.model import Answer
from contexts.medical_qa.infrastructure.cache import TtlCache


def test_cache_set_get():
    cache = TtlCache(ttl_s=60, maxsize=4)
    assert cache.get("a") is None
    cache.set("a", Answer(text="x"))
    assert cache.get("a").text == "x"
    assert cache.hits == 1


def test_cache_expiry():
    cache = TtlCache(ttl_s=1, maxsize=4)
    cache.set("a", Answer(text="x"), ttl_s=1)
    time.sleep(1.1)
    assert cache.get("a") is None


def test_cache_lru_eviction():
    cache = TtlCache(ttl_s=60, maxsize=2)
    cache.set("a", Answer(text="a"))
    cache.set("b", Answer(text="b"))
    cache.get("a")
    cache.set("c", Answer(text="c"))
    assert cache.get("a") is not None
    assert cache.get("b") is None
    assert len(cache) == 2


def test_singleflight_runs_once():
    flight = SingleFlight()
    calls = {"n": 0}

    def work():
        calls["n"] += 1
        time.sleep(0.2)
        return "value"

    results: list[str] = []
    threads = [threading.Thread(target=lambda: results.append(flight.do("k", work))) for _ in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert calls["n"] == 1
    assert results == ["value"] * 5


def test_singleflight_propagates_error():
    flight = SingleFlight()

    def boom():
        raise RuntimeError("fail")

    try:
        flight.do("k", boom)
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected error")
    # 失败后可以重试
    assert flight.do("k", lambda: 42) == 42


def test_singleflight_different_keys():
    flight = SingleFlight()
    assert flight.do("a", lambda: 1) == 1
    assert flight.do("b", lambda: 2) == 2
