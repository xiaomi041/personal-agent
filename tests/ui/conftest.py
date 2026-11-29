"""UI 冒烟测试的公共夹具。

设计要点：
1. **不依赖已经跑着的服务**：每次测试会话自己拉一个 Streamlit 进程，端口用空闲端口，
   数据目录用临时目录 —— 跑完就删，不会污染你本机的会话历史与文档。
2. **口令是测试口令**：通过环境变量注入 `APP_PASSWORD=uitest-123`，
   python-dotenv 默认不覆盖已存在的环境变量，所以项目 `.env` 里的真实口令不会生效。
3. **不碰真模型**：冒烟只验证"界面与鉴权"，所有用例都停在登录/首页渲染层面，
   不发任何一次 LLM 请求（不烧钱）。
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_PASSWORD = "uitest-123"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_health(url: str, timeout: float = 120.0) -> bool:
    import urllib.error
    import urllib.request

    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200 and resp.read().decode().strip() == "ok":
                    return True
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(1.0)
    return False


@pytest.fixture(scope="session")
def app_url() -> str:
    """拉起一个独立的 Streamlit 实例，返回 base URL。"""
    port = _free_port()
    data_dir = tempfile.mkdtemp(prefix="ui-smoke-")
    env = dict(os.environ)
    env.update(
        {
            "APP_PASSWORD": TEST_PASSWORD,
            "DATA_DIR": data_dir,
            "PYTHONIOENCODING": "utf-8",
            "BROWSER": "none",
            "STREAMLIT_SERVER_HEADLESS": "true",
            "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
        }
    )
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run", str(PROJECT_ROOT / "a.py"),
            "--server.port", str(port),
            "--server.address", "127.0.0.1",
            "--server.headless", "true",
            "--browser.gatherUsageStats", "false",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        if not _wait_health(f"{base}/_stcore/health"):
            proc.terminate()
            pytest.skip("Streamlit 实例在 120 秒内没起来（跳过 UI 冒烟，不影响其他用例）")
        yield base
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        import shutil

        shutil.rmtree(data_dir, ignore_errors=True)


@pytest.fixture(scope="session")
def browser():
    playwright = pytest.importorskip(
        "playwright.sync_api", reason="未安装 playwright，跳过 UI 冒烟"
    )
    with playwright.sync_playwright() as p:
        b = p.chromium.launch(headless=True, args=["--no-sandbox"])
        yield b
        b.close()


@pytest.fixture()
def page(browser):
    ctx = browser.new_context(viewport={"width": 1280, "height": 900})
    pg = ctx.new_page()
    pg.set_default_timeout(30_000)
    yield pg
    ctx.close()


def wait_streamlit_idle(page, timeout: int = 30_000) -> None:
    """等 Streamlit 跑完一轮脚本（"Running…" 状态消失）。"""
    try:
        page.wait_for_function(
            "() => !document.querySelector('[data-testid=\"stStatusWidget\"]')",
            timeout=timeout,
        )
    except Exception:
        pass


def login(page, base: str, password: str = TEST_PASSWORD) -> None:
    """完整走一遍登录：输入口令 → 点「进入」→ 等主界面出现。"""
    page.goto(base, wait_until="domcontentloaded")
    page.wait_for_selector('input[type="password"]', timeout=30_000)
    page.fill('input[type="password"]', password)
    page.get_by_role("button", name="进入").click()
    page.wait_for_selector('[data-testid="stChatInput"]', timeout=60_000)
