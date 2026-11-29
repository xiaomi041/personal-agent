# -*- coding: utf-8 -*-
"""接口压测：并发打 /remind 与 /alerts，看延迟分位与错误率。

为什么不用 JMeter：这台机器没装，而"能跑的脚本 + 能量化的数"比"一个打不开的
.jmx 文件"有用。指标口径与 JMeter 一致（P50/P95/P99、错误率、吞吐），
想搬到 JMeter 时，把 `_hit()` 里的两个请求照抄成 HTTP Request 即可。

    python load_test.py --n 300 --conc 8 --host http://127.0.0.1:8600
    python load_test.py --n 300 --conc 8 --spawn      # 自己起一个独立实例

安全提醒：只压自己的服务。这个接口是单进程 ThreadingHTTPServer，
压到 50 并发时瓶颈会先出现在 accept 队列，不代表线上能力。
"""
from __future__ import annotations

import argparse
import random
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

DEFAULT_AT = "2026-12-01 09:00"


def _hit(base: str, token: str, i: int) -> tuple[float, int]:
    t0 = time.perf_counter()
    kind = i % 2
    if kind == 0:
        body = {"content": f"压测消息 {i}", "at": DEFAULT_AT, "repeat": "once"}
        if token:
            body["token"] = token
        r = requests.post(f"{base}/remind", json=body, timeout=10)
    else:
        r = requests.get(f"{base}/alerts", timeout=10)
    return time.perf_counter() - t0, r.status_code


def run(base: str, token: str, n: int, conc: int) -> dict:
    lat: list[float] = []
    codes: dict[int, int] = {}
    lock = threading.Lock()

    def worker(i: int):
        try:
            dt, code = _hit(base, token, i)
        except Exception:
            dt, code = 10.0, 0
        with lock:
            lat.append(dt)
            codes[code] = codes.get(code, 0) + 1

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=conc) as pool:
        list(pool.map(worker, range(n)))
    wall = time.perf_counter() - t0

    lat.sort()
    def pct(p: float) -> float:
        if not lat:
            return 0.0
        k = min(len(lat) - 1, int(round(p * (len(lat) - 1))))
        return lat[k] * 1000

    errs = sum(v for k, v in codes.items() if k == 0 or k >= 400)
    return {
        "n": n, "conc": conc, "wall_s": round(wall, 3),
        "rps": round(n / wall, 1) if wall else 0,
        "p50_ms": round(pct(0.50), 1), "p95_ms": round(pct(0.95), 1),
        "p99_ms": round(pct(0.99), 1),
        "mean_ms": round(statistics.fmean(lat) * 1000, 1) if lat else 0,
        "err_rate": round(errs / n * 100, 2) if n else 0,
        "codes": codes,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="http://127.0.0.1:8600")
    ap.add_argument("--token", default="")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--conc", type=int, default=8)
    ap.add_argument("--spawn", action="store_true", help="自己起一个临时实例来压")
    args = ap.parse_args()

    srv = None
    base = args.host
    if args.spawn:
        import os
        import tempfile

        # 脚本在 tests/api/ 下，项目根目录在上两层
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        sys.path.insert(0, root)
        os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="load-")
        # 置空而不是 del：settings.load_dotenv() 会把 .env 里的 APP_PASSWORD 读回来，
        # 那样一半请求会 401，压出来的数就没意义了。
        os.environ["APP_PASSWORD"] = ""
        from http.server import ThreadingHTTPServer

        import scheduler

        srv = ThreadingHTTPServer(("127.0.0.1", 0), scheduler._AlertHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        time.sleep(0.2)

    print(f"目标 {base}  请求 {args.n}  并发 {args.conc}")
    res = run(base, args.token, args.n, args.conc)
    for k in ("n", "conc", "wall_s", "rps", "p50_ms", "p95_ms", "p99_ms", "mean_ms", "err_rate"):
        print(f"  {k:>9}: {res[k]}")
    print(f"  status  : {res['codes']}")
    if srv:
        srv.shutdown()
    return 0 if res["err_rate"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
