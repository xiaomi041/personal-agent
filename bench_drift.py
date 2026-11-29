"""漂移率试点：同一道题问 N 次，看答案稳不稳。

为什么单独做一个脚本而不是改 bench_tasks：
- bench_tasks 回答"这道题能不能做对"，一次一题，共用一条会话；
- 这里回答"同一道题连问 10 次，有几次不一样"，**每次都要全新会话**，
  否则第二次开始就带着上一次的历史，测出来的不是漂移而是记忆力。

产出：每题的一致率、漂移样本（哪几次失败、错在哪），以及"40/40 到底有多真"的判断。
"""
from __future__ import annotations

import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

# 必须在 import 被测模块之前把数据目录指到临时位置，避免污染真实数据
_TMP = Path(tempfile.mkdtemp(prefix="drift-"))
os.environ.setdefault("DATA_DIR", str(_TMP))
os.environ.setdefault("GOALS_DB", str(_TMP / "goals.db"))
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import bench_tasks as bt  # noqa: E402
import main  # noqa: E402

# 故意挑"最可能不稳"的题：长文档定位、全文摘要、双文档对比、字段抽取、
# 计算、多轮指代、OCR、以及一条拒答边界。随机抽题只会得到"很稳"。
TARGETS = [
    "长文档上线时间",
    "长文档项目代号",
    "摘要全部",
    "双文档对比",
    "字段抽取",
    "总额×比例",
    "指代追问",
    "概要后追问",
    "OCR 合同编号",
    "无关事实2",
]

REPS = int(os.getenv("DRIFT_REPS", "10"))
SLEEP = float(os.getenv("DRIFT_SLEEP", "1.0"))
# 支持只跑子集做冒烟：DRIFT_TARGETS="长文档上线时间,摘要全部"
_env_targets = os.getenv("DRIFT_TARGETS", "").strip()
if _env_targets:
    TARGETS = [t.strip() for t in _env_targets.split(",") if t.strip()]
PRICE_IN, PRICE_OUT = 2.0, 8.0  # 元 / 百万 token


def _find(name: str):
    for cat, title, turns, checker in bt.TASKS:
        if title == name:
            return cat, title, turns, checker
    raise KeyError(f"bench_tasks 里没有任务：{name}")


def main_() -> int:
    print("=" * 78)
    print(f"漂移率试点：{len(TARGETS)} 题 × 每題 {REPS} 次（每次全新会话）")
    print(f"临时数据目录：{_TMP}")
    print("=" * 78)

    rows = []
    tin_all = tout_all = 0
    t_start = time.perf_counter()

    for idx, name in enumerate(TARGETS, 1):
        cat, title, turns, checker = _find(name)
        passes = 0
        fails: list[str] = []
        for rep in range(1, REPS + 1):
            tid = f"drift-{idx}-{rep}"
            bt.THREAD = tid  # run_task 用模块级 THREAD
            main.bind_thread(tid)
            bt.prep()
            try:
                res = bt.run_task(turns)
            except Exception as e:  # noqa: BLE001
                fails.append(f"#{rep} 异常 {type(e).__name__}: {e}")
                tin_all += 0
                continue
            tin_all += res["tin"]
            tout_all += res["tout"]
            content_ok = bool(checker(res["ans"], res["trace"]))
            clean = bt.ended_clean(res)
            ok = content_ok and clean
            passes += 1 if ok else 0
            if not ok:
                snippet = (res["ans"] or "").replace("\n", " ")[:120]
                tag = (f"[内容{'对' if content_ok else '错'} / "
                       f"收尾{'正常' if clean else '异常'}({res.get('status') or '-'}/{res.get('next') or '-'})]")
                fails.append(f"#{rep} ✗ {tag} {snippet}")
            time.sleep(SLEEP)
        rows.append({"name": title, "cat": cat, "pass": passes, "fails": fails})
        print(f"[{idx}/{len(TARGETS)}] {title:<14} {passes}/{REPS}"
              + ("" if passes == REPS else f"  ← 漂移 {REPS - passes} 次"))

    dt = time.perf_counter() - t_start
    print()
    print("=" * 78)
    print(f"{'题目':<16}{'一致':>8}{'一致率':>10}")
    print("-" * 78)
    for r in rows:
        rate = r["pass"] / REPS
        flag = "" if r["pass"] == REPS else "  ⚠"
        print(f"{r['name']:<16}{r['pass']:>4}/{REPS:<4}{rate:>9.1%}{flag}")
    print("-" * 78)

    total = len(rows) * REPS
    ok_total = sum(r["pass"] for r in rows)
    unstable = [r for r in rows if r["pass"] < REPS]
    print(f"总体一致率：{ok_total}/{total} = {ok_total / total:.1%}")
    print(f"不稳定题目：{len(unstable)}/{len(rows)}")
    print(f"耗时 {dt / 60:.1f} 分钟；输入 {tin_all:,} token / 输出 {tout_all:,} token；"
          f"成本约 ¥{(tin_all * PRICE_IN + tout_all * PRICE_OUT) / 1e6:.2f}")

    if unstable:
        print()
        print("漂移样本（前 2 条/题）：")
        for r in unstable:
            print(f"\n• {r['name']}（{r['pass']}/{REPS}）")
            for line in r["fails"][:2]:
                print(f"    {line}")

    print()
    if ok_total / total >= 0.95:
        print("结论：一致率 ≥95%，说明现有 40/40 是可信的；这件事没有额外信息量，不必写进简历。")
    else:
        print("结论：一致率 <95%，说明单次通过掩盖了不稳定；应据此调整判分或标记 flaky。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main_())
