# 测试用例表（TC）

> 用例编号规则：`TC-<层>-<序号>`。接口层 25 条已全部自动化（`tests/api`，pytest），
> "实际结果"一列填的是**最近一次执行**的真实输出，不是"预期写两遍"。

## 一、接口层（25 条，`tests/api/test_alert_api.py`）

被测对象：提醒 HTTP 服务（`scheduler.start_alert_http_server`，默认 8600）。

| 编号 | 模块 | 用例 | 优先级 | 前置条件 | 操作步骤 | 预期结果 | 实际结果 | 结果 |
|---|---|---|---|---|---|---|---|---|
| TC-API-001 | 冒烟 | 服务存活 | P0 | 服务已启动 | `GET /alerts` | 200，响应体为数组 | 200，`[]` | 通过 |
| TC-API-002 | 契约 | 提醒项结构 | P0 | 库中有 1 条未确认提醒 | `GET /alerts` | 每项含 `id(int)/content(str)/at(str)/repeat(str)` | 与 jsonschema 完全一致 | 通过 |
| TC-API-003 | 契约 | 投递响应结构 | P0 | 无 | `POST /remind {content,at}` | 200，含 `ok(bool)/id(int)/at(str)` | 一致，`at` 已规范化 | 通过 |
| TC-API-004 | 契约 | 响应头 | P1 | 服务已启动 | `GET /alerts` | `Content-Type: application/json` | 一致 | 通过 |
| TC-API-005 | 业务 | 投递→可见 | P0 | 无 | `POST /remind` → `GET /alerts` | 新记录出现在列表，内容回显一致 | 一致 | 通过 |
| TC-API-006 | 业务 | 确认幂等 | P1 | 已投递 1 条 | 连续两次 `GET /ack?id=N` | 两次均 200，第二次不报错 | 均 200 | 通过 |
| TC-API-007 | 异常 | 确认缺参数 | P1 | 无 | `GET /ack` | 400 | 400，`error` 说明缺 id | 通过 |
| TC-API-008 | 异常 | 缺 content | P0 | 无 | `POST /remind {at}` | 400 | 400，`缺少 content` | 通过 |
| TC-API-009 | 异常 | 缺 at | P0 | 无 | `POST /remind {content}` | 400 | 400，`缺少 at` | 通过 |
| TC-API-010 | 异常 | 非法 JSON | P1 | 无 | `POST /remind` body=`{` | 400 且服务不崩 | 400，后续请求正常 | 通过 |
| TC-API-011 | 异常 | 未知路径 | P2 | 无 | `GET /nope` | 404 | 404 | 通过 |
| TC-API-012 | 异常 | 方法不匹配 | P2 | 无 | `POST /alerts` | 405 Method Not Allowed | **404** | 已知缺陷（xfail） |
| TC-API-013 | 鉴权 | 未带 token | P0 | `APP_PASSWORD` 已配置 | `POST /remind` 无 token | 401 | 401 | 通过 |
| TC-API-014 | 鉴权 | 错误 token | P0 | 同上 | `POST /remind` token=`wrong` | 401 | 401 | 通过 |
| TC-API-015 | 鉴权 | 正确 token | P0 | 同上 | `POST /remind` token=`pw-for-test` | 200 | 200，`ok=true` | 通过 |
| TC-API-016 | 鉴权 | 未配口令时开放 | P1 | `APP_PASSWORD` 为空 | `POST /remind` 无 token | 200 | 200 | 通过 |
| TC-API-017 | 时间 | once 标准 | P0 | 无 | `at="2026-12-01 09:30"` | 入库原样 | `2026-12-01 09:30` | 通过 |
| TC-API-018 | 时间 | once 单位数小时 | P0 | 无 | `at="2026-12-01 9:30"` | 规范化两位 | `2026-12-01 09:30` | 通过（BUG-005 回归） |
| TC-API-019 | 时间 | once 斜杠日期 | P1 | 无 | `at="2026/12/01 09:30"` | 规范化为短横线 | `2026-12-01 09:30` | 通过 |
| TC-API-020 | 时间 | daily 标准 | P0 | 无 | `at="09:00",repeat=daily` | 入库 `09:00` | `09:00` | 通过 |
| TC-API-021 | 时间 | daily 单位数 | P0 | 无 | `at="9:00",repeat=daily` | 入库 `09:00` | `09:00` | 通过（BUG-005 回归） |
| TC-API-022 | 时间 | weekly 周一 | P1 | 无 | `at="周一 09:00"` | 入库 `一 09:00` | `一 09:00` | 通过 |
| TC-API-023 | 时间 | weekly 星期天 | P1 | 无 | `at="星期天 08:30"` | 入库 `日 08:30` | `日 08:30` | 通过 |
| TC-API-024 | 时间 | weekly 非法星期 | P2 | 无 | `at="周八 09:00"` | 400 | 400 | 通过 |
| TC-API-025 | 时间 | 空 at | P1 | 无 | `at=""` | 400 | 400 | 通过 |

执行方式：

```bash
cd PersonalAI/tests/api && python -m pytest -q
# 24 passed, 1 xfailed
```

## 二、离线断言层（226 条，6 个套件）

单元/集成级别的断言，不依赖网络与模型。

| 编号 | 套件 | 断言数 | 覆盖内容 | 优先级 |
|---|---|---:|---|---|
| TC-OFF-001 | `test_goal.py` | 58 | 计划/评审解析、目标表读写、路由判定、步骤去重 | P0 |
| TC-OFF-002 | `test_react.py` | 56 | 三种信号（ASK/ABORT/CONTINUE）、步骤勾选、NEXT 走向、重规划回边 | P0 |
| TC-OFF-003 | `test_resume.py` | 47 | 续跑、并发分组、原子认领、完成通知 | P0 |
| TC-OFF-004 | `test_recovery.py` | 35 | 换策略选择、次数用尽降级、提示文案 | P1 |
| TC-OFF-005 | `selftest_gate.py` | 11 | 检索门控 strict/relaxed/reject 与阈值边界 | P0 |
| TC-OFF-006 | `selftest_cite.py` | 19 | 引用校验三分支（pass/repaired/rejected） | P0 |
| | **合计** | **226** | `check_baseline.py` 守门，掉一条即红 | |

## 三、端到端与评测层（8 组）

| 编号 | 用例集 | 断言/样本 | 结果 | 优先级 |
|---|---|---|---|---|
| TC-E2E-001 | `eval_docs.py` A 段：检索 | 13 题 | top-1 13/13、top-3 13/13 | P0 |
| TC-E2E-002 | `eval_docs.py` B 段：答案 | 13 题 | 答案正确 13/13 | P0 |
| TC-E2E-003 | `eval_docs.py` 拒答 | 4 题 | 拒答 4/4 | P0 |
| TC-E2E-004 | `eval_docs.py` 引用 | 13 题 | 引用可追溯 13/13 | P0 |
| TC-E2E-005 | `eval_docs.py` C 段：澄清 | 8 题 | 该问的问了 8/8 | P1 |
| TC-E2E-006 | `eval_docs.py` D 段：端到端 | 3 题 | 3/3（走完整图） | P0 |
| TC-E2E-007 | `bench_tasks.py` 任务级 | 40 题 | 40/40，均值 19230 token / 6.7 s | P1 |
| TC-E2E-008 | `bench_inject.py` 缺陷注入 | 24 类故障 | 24/24 被抓 | P0 |

## 四、用例设计说明（面试常问）

1. **为什么接口层只有 25 条**：被测对象只有 3 个接口，用例按"每个接口 × 五类关注点"展开
   （正常/契约/业务链/异常/数据驱动），而不是堆数量。宁可 25 条每条都能说清为什么存在。
2. **优先级怎么定**：P0 = 挂了等于功能不可用（冒烟、投递、鉴权、每天提醒）；
   P1 = 错了会静默出错或数据不对；P2 = 体验/规范性。
3. **自动化覆盖率的口径**：接口层 100% 自动化；离线层 226 条 100% 自动化；
   端到端层自动化但依赖真实模型（每次跑约 1 元，故不进 CI，用离线层守门）。
4. **TC-API-012 为什么留成 xfail 而不是删掉**：它记录的是一个真实的行为偏差
   （方法用错返回 404 而非 405）。留着它，修复后 `strict=True` 一改就能自动变绿；
   删掉就等于把问题藏起来。

## 五、UI 层（5 条，	ests/ui/test_login_smoke.py，Playwright + Chromium）

| 编号 | 用例 | 优先级 | 前置 | 步骤 | 预期 | 实际 | 结果 |
|---|---|---|---|---|---|---|---|
| TC-UI-001 | 未登录只问口令 | P0 | 服务已起、已配口令 | 打开首页 | 只有口令框，无聊天输入框 | 一致 | 通过 |
| TC-UI-002 | 错误口令 | P0 | 同上 | 输错口令 → 点「进入」 | 提示「口令不正确」，仍停登录页 | 一致 | 通过 |
| TC-UI-003 | 正确口令进入 | P0 | 同上 | 输对口令 → 点「进入」 | 出现标题与聊天输入框 | 一致 | 通过 |
| TC-UI-004 | 侧边栏统计 | P1 | 已登录 | 展开「📊 运行统计」 | 模型调用/输入 tokens/输出 tokens/工具调用 四项可见 | 一致 | 通过 |
| TC-UI-005 | 退出登录 | P0 | 已登录 | 点「🔓 退出登录」 | 回登录页，聊天输入框消失 | 一致 | 通过 |

执行：cd tests/ui && python -m pytest -q（5 passed，约 16 秒；需先 python -m playwright install chromium）。

## 六、性能层（JMeter，	ests/perf/）

不属于"用例"而是"场景"：32 并发 × 25 轮 + 8 并发 × 50 轮，共 2400 次请求，0 错误。
P50/P95/P99、吞吐与错误率见 README「⚡ JMeter 压测」表。