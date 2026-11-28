"""缺陷注入基准：故意把系统改坏，看测试套件能不能发现。

    python bench_inject.py            # 全量（12 个注入 × 6 个测试文件，约 3 分钟）
    python bench_inject.py --faults F01,F05
    python bench_inject.py --json out.json

判定口径只有一条：**这个故障有没有让至少一个测试文件变红**。
抓到 ≠ 抓得准——所以另外记录"第一条失败断言"，方便人工判断是真检测还是
顺带崩了别的用例。

为什么需要它：自己写 agent、自己写测试，"测得好不好"本身没有证据。
只有"我埋了 N 个典型缺陷，测试抓到了 M 个，漏了 K 个"是可被外部核对的。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
PY = sys.executable

# 只跑离线文件：需要真模型/联网的 bench_*/eval_* 不计入（不可复现、费钱）
SUITE = [
    "test_goal.py",
    "test_react.py",
    "test_resume.py",
    "test_recovery.py",
    "selftest_gate.py",
    "selftest_cite.py",
]

FAULT_IDS = []  # 启动时从 inject.FAULTS 取，避免两边名单不同步


def _all_faults() -> list[str]:
    sys.path.insert(0, str(BASE))
    import inject  # noqa: WPS433
    return sorted(inject.FAULTS)


ALL_FAULTS: list[str] = []


def run_one(fault: str, test_file: str, timeout: int = 180) -> dict:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    t0 = time.perf_counter()
    try:
        p = subprocess.run(
            [PY, str(BASE / "inject.py"), "run", fault, test_file],
            cwd=str(BASE), env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
        )
        out = (p.stdout or "") + (p.stderr or "")
        code = p.returncode
    except subprocess.TimeoutExpired:
        return {"fault": fault, "test": test_file, "ok": False,
                "seconds": timeout, "first_fail": "超时（可能死循环）"}
    secs = round(time.perf_counter() - t0, 2)
    first = ""
    for line in out.splitlines():
        if "❌" in line or " FAIL" in line or "Traceback" in line:
            first = line.strip()[:160]
            break
    tail = [l.strip() for l in out.splitlines() if "结果" in l or "通过" in l and "失败" in l]
    return {
        "fault": fault,
        "test": test_file,
        "ok": code == 0,
        "seconds": secs,
        "first_fail": first,
        "summary": (tail[-1][:80] if tail else ""),
    }


def main() -> int:
    global ALL_FAULTS
    ALL_FAULTS = _all_faults()
    ap = argparse.ArgumentParser()
    ap.add_argument("--faults", default="", help="逗号分隔，如 F01,F05；空=全部")
    ap.add_argument("--tests", default="", help="逗号分隔的测试文件名")
    ap.add_argument("--json", default="", help="把明细写进这个文件")
    args = ap.parse_args()

    faults = [f.strip().upper() for f in args.faults.split(",") if f.strip()] or list(ALL_FAULTS)
    suite = [t.strip() for t in args.tests.split(",") if t.strip()] or SUITE

    print(f"注入 {len(faults)} 个 × 测试 {len(suite)} 个文件\n")
    rows = []
    baseline = {}
    t_all = time.perf_counter()

    print("[基线] 不注入故障，先确认全套是绿的")
    for tf in suite:
        r = run_one("none", tf)
        baseline[tf] = r
        flag = "OK " if r["ok"] else "RED"
        print(f"  {flag} {tf:<20} {r['seconds']:>6}s  {r['summary']}")
    red_base = [tf for tf, r in baseline.items() if not r["ok"]]
    if red_base:
        print(f"\n⚠ 基线本身就红：{red_base}（下面的结论不可信，先修基线）")

    print()
    for fid in faults:
        caught_by, firsts, secs = [], [], 0.0
        for tf in suite:
            r = run_one(fid, tf)
            secs += r["seconds"]
            rows.append(r)
            if not r["ok"] and r["ok"] != baseline[tf]["ok"]:
                caught_by.append(tf)
                if r["first_fail"]:
                    firsts.append(r["first_fail"])
        mark = "抓到" if caught_by else "漏掉 ⚠"
        which = f" ← {','.join(caught_by)}" if caught_by else ""
        print(f"{fid} {mark:<6} {secs:>6.1f}s{which}")
        if firsts and not caught_by:
            print(f"     （无失败断言）")
        rows.append({"fault": fid, "caught_by": caught_by,
                     "sample_fail": firsts[0] if firsts else "", "seconds": round(secs, 1)})

    det = [r for r in rows if isinstance(r, dict) and "caught_by" in r]
    caught = [r for r in det if r["caught_by"]]
    missed = [r for r in det if not r["caught_by"]]
    total_s = round(time.perf_counter() - t_all, 1)

    print(f"\n===== 汇总 =====")
    print(f"注入 {len(det)} 类，抓到 {len(caught)} 类，漏掉 {len(missed)} 类"
          f"（抓取率 {len(caught) / max(1, len(det)) * 100:.0f}%），总耗时 {total_s}s")
    if missed:
        print("盲区：" + "、".join(r["fault"] for r in missed))
        print("说明：盲区不是'测试写错了'，而是这类错误目前**没有任何断言能观测**，"
              "应当补用例而不是调低标准。")

    if args.json:
        Path(args.json).write_text(json.dumps(
            {"baseline": baseline, "rows": rows, "caught": len(caught),
             "missed": [r["fault"] for r in missed], "seconds": total_s},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"明细已写入 {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
