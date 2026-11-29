# -*- coding: utf-8 -*-
"""接口自动化骨架的公共装置。

被测对象：项目自带的提醒 HTTP 服务（`scheduler.start_alert_http_server`），
它对外提供 3 个真实接口，是这套服务里唯一"能被别人调用"的部分：

    GET  /alerts            未确认提醒列表
    GET  /ack?id=N          确认某条提醒
    POST /remind            外部投递提醒（带 token 鉴权）

每个测试用例都起一个**独立进程内服务** + 独立临时库，互不污染：
- 端口用 0 让系统分配，避免和本机 8600 打架；
- `DATA_DIR` 指到 tmp_path，用例之间不共享数据；
- 服务在 fixture 结束时 shutdown，不留线程。
"""
from __future__ import annotations

import json
import os
import socket
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Iterator

import pytest
import requests


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class AlertServer:
    def __init__(self, base: str, token: str = "") -> None:
        self.base = base
        self.token = token
        self._server = None
        self._thread = None

    def start(self) -> "AlertServer":
        import scheduler

        self._server = ThreadingHTTPServer(("127.0.0.1", _free_port()), scheduler._AlertHandler)
        self.base = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self._wait_ready()
        return self

    def _wait_ready(self, timeout: float = 5.0) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                requests.get(f"{self.base}/alerts", timeout=0.5)
                return
            except requests.RequestException:
                time.sleep(0.05)
        raise RuntimeError("提醒服务没起来")

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    # ---- 便捷封装：用例里只写业务语义，不写 requests 细节 ----
    def alerts(self) -> list:
        return requests.get(f"{self.base}/alerts", timeout=3).json()

    def ack(self, alert_id: int):
        return requests.get(f"{self.base}/ack", params={"id": alert_id}, timeout=3)

    def remind(self, content: str, at: str, repeat: str = "once", token: str | None = None):
        body = {"content": content, "at": at, "repeat": repeat}
        if token is not None:
            body["token"] = token
        return requests.post(f"{self.base}/remind", json=body, timeout=3)


@pytest.fixture()
def alert_app(tmp_path: Path, monkeypatch) -> Iterator[AlertServer]:
    """没配口令的服务：/remind 内网直通。

    注意 `settings.load_dotenv()` 会把项目里的 .env 读进来（里面通常有 APP_PASSWORD），
    所以这里必须显式把 APP_PASSWORD 设为空串 —— dotenv 不会覆盖已存在的键。
    """
    _reset_modules()
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("APP_PASSWORD", "")
    srv = AlertServer(base="").start()
    yield srv
    srv.stop()


@pytest.fixture()
def alert_app_auth(tmp_path: Path, monkeypatch) -> Iterator[AlertServer]:
    """配了口令的服务：/remind 必须带 token。"""
    _reset_modules()
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("APP_PASSWORD", "pw-for-test")
    srv = AlertServer(base="", token="pw-for-test").start()
    yield srv
    srv.stop()


def _reset_modules() -> None:
    """让 settings 重新读一次环境变量（DATA_DIR 决定库路径，必须每个用例独立）。"""
    import sys

    for mod in ("settings", "scheduler", "store", "runtime", "goals"):
        sys.modules.pop(mod, None)


@pytest.fixture()
def seeded_alert(alert_app: AlertServer) -> dict:
    """造一条已到点的提醒，并等它变成"未确认"。"""
    at = time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() - 60))
    r = alert_app.remind("接口测试：喝水", at)
    assert r.status_code == 200, r.text
    rid = r.json()["id"]
    # 调度线程每 30 秒扫一次，直接写库比等 30 秒稳（被测的是 HTTP 层，不是调度）
    import sqlite3

    from settings import DB_FILE

    for _ in range(50):
        conn = sqlite3.connect(DB_FILE)
        try:
            conn.execute(
                "INSERT INTO alerts (content, fired_at, shown) VALUES (?,?,0)",
                (f"接口测试：喝水 #{rid}", time.strftime("%Y-%m-%d %H:%M:%S")),
            )
            conn.commit()
        finally:
            conn.close()
        if alert_app.alerts():
            break
        time.sleep(0.05)
    rows = alert_app.alerts()
    assert rows, "没造出未确认提醒"
    return rows[0]


def payload_of(resp) -> dict:
    return json.loads(resp.text)
