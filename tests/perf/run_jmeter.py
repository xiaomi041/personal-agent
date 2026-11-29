"""用 JMeter 压同一个提醒接口，并按与 load_test.py 相同的口径统计。

用法：
    python run_jmeter.py                       # 默认 32 线程 × 25 轮
    python run_jmeter.py --threads 8 --loops 50
    python run_jmeter.py --jmeter "D:\\apache-jmeter-5.6.3\\bin\\jmeter.bat"

它会：
1. 用 `ALERT_HTTP_PORT` 拉一个独立提醒服务（临时数据目录、无口令），跑完杀掉；
2. 以非 GUI 模式跑 `plan.jmx`，产出 `results.jtl`；
3. 自己解析 jtl（而不是依赖 JMeter 的图形报告），算出 P50/P95/P99、吞吐、错误率。

为什么自己解析：这样两个压测工具（自研 load_test.py 与 JMeter）用**同一套公式**，
数字才可比；也便于把结果写进文档。
"""
from __future__ import annotations

import argparse
import csv
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def find_jmeter(explicit: str | None) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("JMETER_HOME"):
        candidates.append(Path(os.environ["JMETER_HOME"]) / "bin" / "jmeter.bat")
    candidates.append(Path(r"C:\Users\32341\Tools\apache-jmeter-5.6.3\bin\jmeter.bat"))
    for c in candidates:
        if c.exists():
            return c
    raise SystemExit("找不到 jmeter.bat，请用 --jmeter 指定")


def pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[idx]


def summarize(jtl: Path) -> dict[str, dict]:
    rows: dict[str, list[dict]] = {}
    with jtl.open(encoding="utf-8", errors="replace") as f:
        for rec in csv.DictReader(f):
            rows.setdefault(rec["label"], []).append(rec)

    out: dict[str, dict] = {}
    for label, recs in rows.items():
        elapsed = [float(r["elapsed"]) for r in recs]
        stamps = sorted(float(r["timeStamp"]) for r in recs)
        span = (stamps[-1] - stamps[0]) / 1000.0 if len(stamps) > 1 else 0.0
        # 用 JMeter 自己的 success 字段：它已经把断言结果算进去了，
        # 所以"缺字段应 400"这类用例不会被误判成失败。
        errors = sum(1 for r in recs if str(r.get("success", "true")).lower() == "false")
        out[label] = {
            "n": len(recs),
            "avg": statistics.fmean(elapsed),
            "p50": pct(elapsed, 0.50),
            "p95": pct(elapsed, 0.95),
            "p99": pct(elapsed, 0.99),
            "max": max(elapsed),
            "errors": errors,
            "error_rate": errors / len(recs),
            "throughput": (len(recs) / span) if span > 0 else float("nan"),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--loops", type=int, default=25)
    ap.add_argument("--jmeter", default=None)
    ap.add_argument("--keep", action="store_true", help="保留 jtl 与 jmeter.log")
    args = ap.parse_args()

    jmeter = find_jmeter(args.jmeter)
    port = free_port()
    data_dir = tempfile.mkdtemp(prefix="jmeter-perf-")
    env = dict(os.environ)
    env.update(
        {
            "ALERT_HTTP_PORT": str(port),
            "ALERT_BIND": "127.0.0.1",
            "APP_PASSWORD": "",
            "DATA_DIR": data_dir,
            "PYTHONIOENCODING": "utf-8",
        }
    )
    # 注意：start_alert_http_server() 只起线程不阻塞，脚本必须自己挂住，
    # 否则子进程启动即退出（第一次跑就踩了这个：探活一直 ConnectionReset）。
    server = subprocess.Popen(
        [
            sys.executable,
            "-u",
            "-c",
            "import scheduler, time\n"
            "scheduler.start_alert_http_server()\n"
            "time.sleep(3600)\n",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 30
    ready = False
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{base}/alerts", timeout=2) as r:
                if r.status == 200:
                    ready = True
                    break
        except (urllib.error.URLError, OSError):
            time.sleep(0.5)
    if not ready:
        server.terminate()
        raise SystemExit("提醒服务没起来，压测中止")

    jtl = HERE / "results.jtl"
    log = HERE / "jmeter.log"
    if jtl.exists():
        jtl.unlink()

    cmd = [
        str(jmeter), "-n", "-t", str(HERE / "plan.jmx"),
        f"-Jport={port}", f"-Jthreads={args.threads}", f"-Jloops={args.loops}",
        "-l", str(jtl), "-j", str(log),
        "-Jjmeter.save.saveservice.output_format=csv",
        "-Jjmeter.save.saveservice.print_field_names=true",
    ]
    print(f"[jmeter] {args.threads} 线程 × {args.loops} 轮 → {base}")
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    server.terminate()
    try:
        server.wait(timeout=10)
    except subprocess.TimeoutExpired:
        server.kill()

    if not jtl.exists():
        print(proc.stdout[-3000:])
        print(proc.stderr[-3000:])
        raise SystemExit("JMeter 没产出 jtl，压测失败")

    stats = summarize(jtl)
    total_n = sum(s["n"] for s in stats.values())
    total_err = sum(s["errors"] for s in stats.values())
    print()
    print(f"{'业务':<26}{'请求':>6}{'错误':>6}{'均值ms':>9}{'P50':>8}{'P95':>8}{'P99':>8}{'吞吐/s':>9}")
    print("-" * 80)
    for label, s in sorted(stats.items()):
        print(
            f"{label:<26}{s['n']:>6}{s['errors']:>6}{s['avg']:>9.1f}"
            f"{s['p50']:>8.1f}{s['p95']:>8.1f}{s['p99']:>8.1f}{s['throughput']:>9.1f}"
        )
    print("-" * 80)
    print(f"合计 {total_n} 请求，错误 {total_err}，错误率 {total_err / total_n:.2%}")
    print(f"结果文件：{jtl}")

    if not args.keep:
        import shutil

        shutil.rmtree(data_dir, ignore_errors=True)
    return 0 if total_err == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
