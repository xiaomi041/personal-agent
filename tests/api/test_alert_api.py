# -*- coding: utf-8 -*-
"""提醒 HTTP 服务的接口测试。

分层：
- 冒烟    ：服务活着、三个接口可达
- 契约    ：响应结构（字段名、类型）不许漂移
- 业务    ：投递→入库→确认 的完整链路
- 异常    ：缺字段、格式错、坏 JSON、未知路径、错口令
- 数据驱动：时间格式与重复规则的正反例

这样切分的理由：HTTP 层的 bug 基本都落在这五类里，而"响应结构漂移"
是前后端联调最常见的翻车点，用 jsonschema 钉死比人工比对可靠。
"""
from __future__ import annotations

import json
import time

import allure
import pytest
from jsonschema import validate

from conftest import AlertServer

pytestmark = allure.feature("提醒服务 API")

ALERT_ITEM_SCHEMA = {
    "type": "object",
    "required": ["id", "content", "fired_at"],
    "properties": {
        "id": {"type": "integer"},
        "content": {"type": "string"},
        "fired_at": {"type": "string"},
        "shown": {"type": ["integer", "boolean", "null"]},
    },
}

REMIND_OK_SCHEMA = {
    "type": "object",
    "required": ["ok", "id", "at"],
    "properties": {
        "ok": {"const": True},
        "id": {"type": "integer"},
        "at": {"type": "string"},
    },
}


@allure.story("冒烟")
class TestSmoke:
    @allure.title("服务存活：GET /alerts 返回 200 且是数组")
    def test_alive(self, alert_app: AlertServer):
        with allure.step("请求 /alerts"):
            r = alert_app.alerts()
        assert isinstance(r, list), f"期望数组，实际 {type(r)}"


@allure.story("契约")
class TestContract:
    @allure.title("GET /alerts 的元素结构符合约定")
    def test_alert_item_schema(self, seeded_alert: dict):
        validate(instance=seeded_alert, schema=ALERT_ITEM_SCHEMA)

    @allure.title("POST /remind 成功响应结构符合约定")
    def test_remind_schema(self, alert_app: AlertServer):
        r = alert_app.remind("契约测试", time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() + 3600)))
        assert r.status_code == 200, r.text
        validate(instance=r.json(), schema=REMIND_OK_SCHEMA)

    @allure.title("响应头必须是 JSON + 允许跨域（前端轮询依赖这两点）")
    def test_headers(self, alert_app: AlertServer):
        r = alert_app.ack(1)
        assert r.headers["Content-Type"].startswith("application/json")
        assert r.headers.get("Access-Control-Allow-Origin") == "*"


@allure.story("业务链路")
class TestFlow:
    @allure.title("投递 → 入库 → 到点后出现在未确认列表 → 确认后消失")
    def test_remind_then_ack(self, alert_app: AlertServer, seeded_alert: dict):
        alert_id = seeded_alert["id"]
        with allure.step("确认这条提醒"):
            r = alert_app.ack(alert_id)
        assert r.status_code == 200 and r.json() == {"ok": True}

        with allure.step("再查未确认列表，应该看不到它"):
            ids = [a["id"] for a in alert_app.alerts()]
        assert alert_id not in ids, f"确认后仍出现在列表里：{ids}"

    @allure.title("确认同一 id 两次不报错（幂等）")
    def test_ack_idempotent(self, alert_app: AlertServer, seeded_alert: dict):
        first = alert_app.ack(seeded_alert["id"])
        second = alert_app.ack(seeded_alert["id"])
        assert first.status_code == 200 and second.status_code == 200
        assert second.json() == {"ok": True}

    @allure.title("不带 id 确认不会 500（前端兜底逻辑依赖它）")
    def test_ack_without_id(self, alert_app: AlertServer):
        r = alert_app.ack("")
        assert r.status_code == 200 and r.json() == {"ok": True}


@allure.story("异常处理")
class TestNegative:
    @allure.title("缺 content → 400")
    def test_missing_content(self, alert_app: AlertServer):
        r = alert_app.remind("", "2026-12-01 09:00")
        assert r.status_code == 400
        assert "content" in r.json()["error"]

    @allure.title("缺 at → 400")
    def test_missing_at(self, alert_app: AlertServer):
        r = alert_app.remind("有内容", "")
        assert r.status_code == 400
        assert "at" in r.json()["error"]

    @allure.title("坏 JSON → 400（不是 500）")
    def test_bad_json(self, alert_app: AlertServer):
        import requests

        r = requests.post(f"{alert_app.base}/remind", data="{not json", timeout=3)
        assert r.status_code == 400
        assert r.json()["error"] == "bad json"

    @allure.title("未知路径 → 404")
    def test_unknown_path(self, alert_app: AlertServer):
        import requests

        assert requests.get(f"{alert_app.base}/nope", timeout=3).status_code == 404
        assert requests.post(f"{alert_app.base}/nope", json={}, timeout=3).status_code == 404

    @allure.title("POST /alerts（方法用错）→ 404 而不是 405")
    @pytest.mark.xfail(reason="当前实现只按路径判定，先记录现状；严格 REST 应回 405", strict=False)
    def test_method_mismatch(self, alert_app: AlertServer):
        import requests

        r = requests.post(f"{alert_app.base}/alerts", json={}, timeout=3)
        assert r.status_code == 405


@allure.story("鉴权")
class TestAuth:
    @allure.title("配了口令：不带 token → 401")
    def test_no_token(self, alert_app_auth: AlertServer):
        r = alert_app_auth.remind("越权投递", "2026-12-01 09:00")
        assert r.status_code == 401

    @allure.title("配了口令：错 token → 401")
    def test_wrong_token(self, alert_app_auth: AlertServer):
        r = alert_app_auth.remind("越权投递", "2026-12-01 09:00", token="guess")
        assert r.status_code == 401

    @allure.title("配了口令：对 token → 200")
    def test_good_token(self, alert_app_auth: AlertServer):
        r = alert_app_auth.remind("正常投递", "2026-12-01 09:00", token="pw-for-test")
        assert r.status_code == 200 and r.json()["ok"] is True

    @allure.title("没配口令：不校验 token（内网直通）")
    def test_open_when_no_password(self, alert_app: AlertServer):
        r = alert_app.remind("内网投递", "2026-12-01 09:00")
        assert r.status_code == 200


@allure.story("数据驱动：时间与重复规则")
@pytest.mark.parametrize(
    "at,repeat,expect,canonical",
    [
        ("2026-12-01 09:00", "once", 200, "2026-12-01 09:00"),
        # 一位小时能被 strptime 接受，但库里必须写成 09:00，否则 _is_due 永远比不上
        ("2026-12-01 9:00", "once", 200, "2026-12-01 09:00"),
        ("2026/12/01 09:00", "once", 400, None),
        ("09:00", "daily", 200, "09:00"),
        ("9:00", "daily", 200, "09:00"),
        ("周一 09:00", "weekly", 200, "一 09:00"),
        ("星期天 08:30", "weekly", 200, "日 08:30"),
        ("周八 09:00", "weekly", 400, None),
        ("", "once", 400, None),
    ],
    ids=["once-ok", "once-1digit", "slash", "daily-ok", "daily-1digit",
         "weekly-周一", "weekly-星期天", "weekly-非法星期", "empty"],
)
def test_time_formats(alert_app: AlertServer, at, repeat, expect, canonical):
    r = alert_app.remind("格式用例", at, repeat=repeat)
    assert r.status_code == expect, f"{at}/{repeat} 期望 {expect}，实际 {r.status_code} {r.text}"
    if expect == 200:
        body = json.loads(r.text)
        assert body["ok"] is True
        assert body["at"] == canonical, f"入库时间没规范化：{body['at']!r} != {canonical!r}"
