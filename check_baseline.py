"""回归基线检查：改动之后，断言数只能涨不能跌，失败数必须是 0。

    python check_baseline.py              # 跑全部离线套件，与 baseline.json 比对
    python check_baseline.py --update     # 重写基线（只在"确实变多了"时用）
    python check_baseline.py --verbose    # 打印每个文件的结果

退出码：0 通过；1 回归（有用例失败或断言数下降）。

为什么要它：测试脚本通过与否只是第一层，"是不是悄悄少跑了几条"没人看得见——
删掉一条断言、把一个文件从套件里摘掉，都可能让套件"依然是绿的"。
基线把每个文件的断言数钉死，掉一条就红。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
BASELINE = BASE / "baseline.json"
PY = sys.executable

# 离线可复现的套件（真模型评测不在 CI 里跑：不可复现、费钱）
SUITE = [
    "test_goal.py",
    "test_react.py",
    "test_resume.py",
    "test_recovery.py",
    "selftest_gate.py",
    "selftest_cite.py",
]

# 两种输出格式：`结果：57 通过，0 失败` / `通过 11 / 失败 0`
RE_A = re.compile(r"结果：\s*(\d+)\s*通过[，,]\s*(\d+)\s*失败")
RE_B = re.compile(r"通过\s*(\d+)\s*/\s*失败\s*(\d+)")


def run_file(name: str, timeout: int = 300) -> dict:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    t0 = time.perf_counter()
    try:
        p = subprocess.run([PY, str(BASE / name)], cwd=str(BASE), env=env,
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"file": name, "passed": -1, "failed": -1, "seconds": timeout,
                "ok": False, "note": "超时"}

    out = (p.stdout or "") + (p.stderr or "")
    m = RE_A.search(out) or RE_B.search(out)
    passed, failed = (int(m.group(1)), int(m.group(2))) if m else (-1, -1)
    return {
        "file": name,
        "passed": passed,
        "failed": failed,
        "seconds": round(time.perf_counter() - t0, 2),
        "ok": p.returncode == 0 and failed == 0,
        "note": "" if m else "没解析到结果行（输出格式变了？）",
        # 解析失败时最需要看到的是"到底报了什么错"：保留最后几行原始输出，
        # 否则 CI 里只剩 `-1 / -1 / 失败`，猜不到是 import 失败还是断言失败。
        "tail": "" if m and p.returncode == 0 else _tail(out),
        # 断言失败时末尾 12 行往往是收尾日志，看不到 `FAIL xxx`；单独捞出来，
        # 否则 CI 上只知道"挂了一条"，不知道挂的是哪条。
        "fails": _fails(out),
        "code": p.returncode,
    }


def _tail(text: str, lines: int = 12, width: int = 200) -> str:
    rows = [r for r in text.splitlines() if r.strip()]
    return "\n".join(r[:width] for r in rows[-lines:])


def _fails(text: str, limit: int = 8, width: int = 200) -> list[str]:
    """挑出断言失败行（各套件统一用 `  FAIL  <名字>  <补充>`）。"""
    out = []
    for row in text.splitlines():
        s = row.strip()
        if s.startswith("FAIL ") or s.startswith("FAIL\t"):
            out.append(s[:width])
            if len(out) >= limit:
                break
    return out


def load_baseline() -> dict:
    if not BASELINE.exists():
        return {}
    return json.loads(BASELINE.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true", help="重写基线文件")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    old = load_baseline().get("files", {})
    results = [run_file(f) for f in SUITE]

    print(f"{'文件':<22}{'断言':>6}{'失败':>6}{'基线':>6}   判定")
    bad = []
    for r in results:
        base = old.get(r["file"])
        verdict = "OK"
        if not r["ok"]:
            verdict = "失败"
            bad.append(f"{r['file']}: 有用例失败")
        elif base is not None and r["passed"] < base:
            verdict = f"回归（{base} → {r['passed']}）"
            bad.append(f"{r['file']}: 断言数从 {base} 掉到 {r['passed']}")
        elif base is None:
            verdict = "无基线（--update 可写入）"
        print(f"{r['file']:<22}{r['passed']:>6}{r['failed']:>6}"
              f"{(base if base is not None else '-'):>6}   {verdict}")
        if args.verbose and r["note"]:
            print(f"    ⚠ {r['note']}")
        if (not r["ok"]) and r.get("fails"):
            print(f"    失败的断言（{r['failed']} 条中前 {len(r['fails'])} 条）：")
            for line in r["fails"]:
                print(f"      {line}")
        if (not r["ok"]) and r.get("tail"):
            print(f"    退出码 {r.get('code')}，输出末尾：")
            for line in r["tail"].splitlines():
                print(f"      | {line}")

    total = sum(r["passed"] for r in results if r["passed"] > 0)
    total_base = sum(old.get(r["file"], 0) for r in results) if old else 0
    print(f"\n合计 {total} 条断言" + (f"（基线 {total_base}）" if old else ""))

    if args.update:
        payload = {
            "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "files": {r["file"]: r["passed"] for r in results},
            "total": total,
        }
        BASELINE.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        print(f"基线已写入 {BASELINE.name}")
        return 0

    if bad:
        print("\n❌ 回归：")
        for b in bad:
            print(f"  - {b}")
        return 1
    print("✅ 无回归")
    return 0


if __name__ == "__main__":
    sys.exit(main())
