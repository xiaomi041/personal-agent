"""故障注入器：故意把系统改坏，用来检验测试套件能否发现。

用法：
    python inject.py list                 # 列出全部注入项
    python inject.py run <fault_id> <test_file.py>   # 注入后运行某个测试文件

设计原则：
1. **不改生产代码**。所有故障在运行时用 monkeypatch 安装，仓库里没有任何
   "if FAULT" 分支——那种分支本身就会成为新的缺陷来源。
2. 每个故障都是**真实可能发生的实现错误**，不是"随便返回个 None"。
   依据是本人项目里已经踩过的坑（见 DEPLOY.md 与各 README 的 bug 记录）。
3. 判定标准只有一个：测试套件是否**变红**。谁抓到的、抓了几条，由
   bench_inject.py 汇总。
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))


# ---------------------------------------------------------------- 故障实现
# 每个函数在导入被测模块后修改其属性，返回一句"人话"说明改了什么。

def _mods():
    import goals
    import knowledge
    import main
    import recovery
    return main, goals, knowledge, recovery


def f01_critic_always_pass():
    """评审节点永远说"通过"：最有代表性的一类缺陷——判定器自身失效。"""
    main, _, _, _ = _mods()
    main._parse_review = lambda text: ("pass", [], "")
    return "评审永远通过"


def f02_critic_always_fix():
    """评审永远判"需修正"：与上一条相反，会导致无限返工或误判失败。"""
    main, _, _, _ = _mods()
    main._parse_review = lambda text: ("fix", ["未完成"], "总是要求修正")
    return "评审永远要求修正"


def f03_planner_no_checks():
    """规划不给验收判据：critic 无从逐条核对，等于取消验收标准。"""
    main, _, _, _ = _mods()
    orig = main._parse_plan
    main._parse_plan = lambda text: (orig(text)[0], [], orig(text)[2], orig(text)[3])
    return "规划丢失 checks"


def f04_planner_no_steps():
    """规划不给步骤表：回到"散文计划"，进度无法勾选。"""
    main, _, _, _ = _mods()
    orig = main._parse_plan
    main._parse_plan = lambda text: (orig(text)[0], orig(text)[1], orig(text)[2], [])
    return "规划丢失 steps"


def f05_signal_ignored():
    """执行模型的 ASK/ABORT 信号被吞掉：模型说"做不到"，系统当成做完了。"""
    main, _, _, _ = _mods()
    main._signal = lambda text: ("", "")
    return "信号解析失效（ASK/ABORT 被吞）"


def f06_next_hint_ignored():
    """模型给的"下一步走向"没人听：NEXT: replan 被当成正常完成。"""
    main, _, _, _ = _mods()
    main._next_hint = lambda text: ""
    main._after_executor = lambda state: "end" if state.get("plan_status") in ("ask", "abort") else "critic"
    return "NEXT 走向被忽略"


def f07_status_not_saved():
    """目标状态写不进库：跑完了库里还是 active，worker 会一遍遍重跑。"""
    _, goals, _, _ = _mods()
    goals.set_status = lambda goal_id, status, result=None: None
    return "目标状态不落库"


def f08_steps_not_saved():
    """步骤勾选结果不落库：进度永远停在初始态。"""
    _, goals, _, _ = _mods()
    goals.set_steps = lambda goal_id, steps, plan_text=None: None
    return "步骤勾选不落库"


def f09_claim_always_true():
    """认领永远成功（等于没有互斥）：两个 worker 会同时跑同一条目标。"""
    _, goals, _, _ = _mods()
    goals.claim = lambda goal_id, lease=180.0: True
    return "认领失去互斥"


def f10_recovery_giveup():
    """失败后直接放弃，不再换策略：恢复能力退化回"一次定生死"。"""
    _, _, _, recovery = _mods()
    recovery.pick = lambda reason, tried=None, max_recoveries=None: recovery.Recovery(
        "giveup", "", reason or "放弃")
    return "恢复策略永远放弃"


def f11_loop_status_ok():
    """工具循环"轮次耗尽"不再报 blocked：卡住也被当成跑完了。"""
    main, _, _, _ = _mods()
    orig = main._run_tool_loop

    def patched(*a, **k):
        last, messages, trace, status = orig(*a, **k)
        return last, messages, trace, "ok"

    main._run_tool_loop = patched
    return "轮次耗尽不报 blocked"


def f12_citation_off():
    """回答层引用校验被关掉：不标出处也算答案，幻觉无从发现。"""
    _, _, knowledge, _ = _mods()
    knowledge._citation_note = lambda answer, hits: ""
    return "引用校验关闭"


# ------------------------------------------------------- 第二批：隐蔽故障
# 第一批（F01–F12）是"把核心函数整体换掉"的结构性破坏，任何碰到的用例都会红。
# 真实的线上缺陷通常不是这样：它们更像下面这些——差一位、少一条、先放行后检查、
# 只处理第一个。这批才是真正检验断言质量的地方。

def f13_steps_cap_6():
    """步骤上限从 8 降到 6：边界只差 2，只有专门测上限的断言能发现。"""
    main, _, _, _ = _mods()
    orig = main._norm_steps
    main._norm_steps = lambda raw: orig(raw)[:6]
    return "步骤上限 8 → 6"


def f14_marks_off_by_one():
    """STEP 编号差一位（n-1 当成 n 用）：勾错行，但整体仍"看起来在推进"。"""
    main, _, _, _ = _mods()

    def patched(steps, marks):
        shifted = [{"n": (m.get("n") or 0) + 1, "status": m.get("status"),
                    "note": m.get("note", "")} for m in marks]
        return orig_apply(steps, shifted)

    orig_apply = main._apply_marks
    main._apply_marks = patched
    return "STEP 编号 +1 错位"


def f15_failed_steps_ignored():
    """有失败步骤也不判 blocked：失败被静默吞掉，任务报"完成"。"""
    main, _, _, _ = _mods()
    orig = main._apply_marks
    main._apply_marks = lambda steps, marks: (orig(steps, marks)[0], False)
    return "失败步骤不触发 blocked"


def f16_signal_first_two_lines():
    """信号只在前两行里找：模型习惯"先解释、最后一行给 ASK"，就被漏掉。"""
    main, _, _, _ = _mods()
    orig = main._signal
    main._signal = lambda text: orig("\n".join((text or "").splitlines()[:2]))
    return "信号只在头两行查找"


def f17_recovery_repeat():
    """恢复策略不避重：同一条策略被反复使用，等于没换。"""
    _, _, _, recovery = _mods()
    orig = recovery.pick

    def patched(reason, tried=None, max_recoveries=None):
        return orig(reason, tried=[], max_recoveries=max_recoveries)

    recovery.pick = patched
    return "恢复策略不避重"


def f18_done_without_result():
    """完成时把结果清空：状态对、内容丢，只有断言"存了结果"的用例能发现。"""
    _, goals, _, _ = _mods()
    orig = goals.set_status

    def patched(goal_id, status, result=None):
        return orig(goal_id, status, None)

    goals.set_status = patched
    return "完成时不保存结果"


def f19_release_forgets():
    """release 不清租约：目标跑完后仍被"占着"，租约到期前谁都抢不到。

    第一版这里注入的是"lease=0"，结果被生产代码里的 `max(5.0, lease)` 钳制挡住，
    测试没红——那不是盲区，是代码自带防线（见 test_resume 的租约下限断言）。
    """
    _, goals, _, _ = _mods()
    goals.release = lambda goal_id: None
    return "release 不清租约"


def f20_checks_only_first():
    """验收判据只留第一条：其余判据形同虚设，"通过"变得廉价。"""
    main, _, _, _ = _mods()
    orig = main._parse_plan

    def patched(text):
        plan, checks, need, steps = orig(text)
        return plan, (checks or [])[:1], need, steps

    main._parse_plan = patched
    return "只保留第一条 checks"


def f21_citation_count_one():
    """引用只记第一个：多段引用被压缩成"1 处可追溯"，可信度虚高。"""
    _, _, knowledge, _ = _mods()
    orig = knowledge._cited_ids
    knowledge._cited_ids = lambda text, upper: (orig(text, upper) or [])[:1]
    return "引用只记第一个"


def f22_gate_boundary():
    """门控阈值抬高一丝（0.42 → 0.4200001）：边界上的片段被悄悄丢掉。

    注意两个坑：`_gate_scores` 每次从环境变量读阈值，而测试开头会 `pop` 掉该变量，
    所以改环境是无效注入；只能在外层包一层、把 min_score 顶高一丁点。
    """
    _, _, knowledge, _ = _mods()
    orig = knowledge._gate_scores

    def patched(scores, min_score=None):
        base = 0.42 if min_score is None else float(min_score)
        return orig(scores, base + 1e-7)

    knowledge._gate_scores = patched
    return "阈值 0.42 → 0.4200001（边界）"


def f23_norm_steps_dedup():
    """步骤去重过度：两条内容相似的步骤被合并成一条，少做一步。"""
    main, _, _, _ = _mods()
    orig = main._norm_steps

    def patched(raw):
        out, seen = [], set()
        for s in orig(raw):
            key = str(s.get("text", ""))[:4]
            if key in seen:
                continue
            seen.add(key)
            out.append(s)
        return out

    main._norm_steps = patched
    return "步骤按前 4 字去重"


def f24_next_default_critic():
    """NEXT 缺省时一律交给评审：模型没表态时应当重规划，现在直接放行。"""
    main, _, _, _ = _mods()
    orig = main._next_hint
    main._next_hint = lambda text: "critic" if not orig(text) else orig(text)
    return "NEXT 缺省改为 critic"


FAULTS = {
    "F01": ("评审永远通过", f01_critic_always_pass),
    "F02": ("评审永远要求修正", f02_critic_always_fix),
    "F03": ("规划丢失 checks", f03_planner_no_checks),
    "F04": ("规划丢失 steps", f04_planner_no_steps),
    "F05": ("ASK/ABORT 信号被吞", f05_signal_ignored),
    "F06": ("NEXT 走向被忽略", f06_next_hint_ignored),
    "F07": ("目标状态不落库", f07_status_not_saved),
    "F08": ("步骤勾选不落库", f08_steps_not_saved),
    "F09": ("认领失去互斥", f09_claim_always_true),
    "F10": ("恢复策略永远放弃", f10_recovery_giveup),
    "F11": ("轮次耗尽不报 blocked", f11_loop_status_ok),
    "F12": ("引用校验关闭", f12_citation_off),
    # 第二批：隐蔽故障（差一位、少一条、先放行后检查）
    "F13": ("步骤上限 8 → 6", f13_steps_cap_6),
    "F14": ("STEP 编号错位", f14_marks_off_by_one),
    "F15": ("失败步骤不判 blocked", f15_failed_steps_ignored),
    "F16": ("信号只在头两行找", f16_signal_first_two_lines),
    "F17": ("恢复策略不避重", f17_recovery_repeat),
    "F18": ("完成时不保存结果", f18_done_without_result),
    "F19": ("release 不清租约", f19_release_forgets),
    "F20": ("只保留第一条 checks", f20_checks_only_first),
    "F21": ("引用只记第一个", f21_citation_count_one),
    "F22": ("门控阈值抬 1e-9", f22_gate_boundary),
    "F23": ("步骤按前 4 字去重", f23_norm_steps_dedup),
    "F24": ("NEXT 缺省改为 critic", f24_next_default_critic),
}


def main_cli(argv: list[str]) -> int:
    if not argv or argv[0] == "list":
        print(f"{'ID':<5} 说明")
        for fid, (desc, _) in FAULTS.items():
            print(f"{fid:<5} {desc}")
        return 0

    if argv[0] == "run" and len(argv) >= 3:
        fid, target = argv[1], argv[2]
        if fid != "none":
            desc, fn = FAULTS[fid]
            note = fn()
            print(f"[inject] {fid} 已安装：{note}", flush=True)
        sys.argv = [target]
        try:
            runpy.run_path(str(BASE / target), run_name="__main__")
        except SystemExit as e:
            return int(e.code or 0)
        return 0

    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main_cli(sys.argv[1:]))
