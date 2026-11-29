"""UI 冒烟：5 条关键链路（Playwright + Chromium headless）。

为什么只做 5 条：Streamlit 的 DOM 由框架生成，选择器靠 `data-testid` 与文本，
一旦换版本就可能飘。冒烟的价值是"最关键的路通不通"，不是替单元测试覆盖细节。
这 5 条对应的是**用户第一次接触产品**时最不能出错的五步。
"""
from __future__ import annotations

import pytest

from conftest import TEST_PASSWORD, login

pytestmark = pytest.mark.ui


# TC-UI-001
def test_login_page_only_asks_for_password(page, app_url):
    """未登录时只能看到口令框，看不到任何私人内容。"""
    page.goto(app_url, wait_until="domcontentloaded")
    page.wait_for_selector('input[type="password"]', timeout=30_000)

    assert page.get_by_text("需要访问口令").first.is_visible()
    assert page.locator('[data-testid="stChatInput"]').count() == 0, "未登录就出现了聊天输入框"
    assert page.get_by_role("button", name="进入").is_visible()


# TC-UI-002
def test_wrong_password_shows_error_and_stays(page, app_url):
    """口令错误要给明确提示，且不能放进去。"""
    page.goto(app_url, wait_until="domcontentloaded")
    page.wait_for_selector('input[type="password"]', timeout=30_000)
    page.fill('input[type="password"]', "wrong-password")
    page.get_by_role("button", name="进入").click()

    page.wait_for_selector('[data-testid="stAlert"]', timeout=30_000)
    alert_text = page.locator('[data-testid="stAlert"]').first.inner_text()
    assert "口令不正确" in alert_text, f"错误提示文案不符：{alert_text!r}"
    assert page.locator('[data-testid="stChatInput"]').count() == 0


# TC-UI-003
def test_correct_password_enters_main_page(page, app_url):
    """正确口令能进入主界面，且标题与聊天输入框都在。"""
    login(page, app_url)

    assert page.get_by_text("眯哥委托智能体").first.is_visible()
    assert page.locator('[data-testid="stChatInput"]').count() >= 1


# TC-UI-004
def test_sidebar_stats_expander_works(page, app_url):
    """侧边栏的「运行统计」能展开并且有指标（可观测性对用户可见）。"""
    login(page, app_url)

    expander = page.get_by_text("📊 运行统计（本进程）").first
    expander.scroll_into_view_if_needed()
    expander.click()

    page.wait_for_selector("text=输入 tokens", timeout=30_000)
    body = page.locator('[data-testid="stSidebar"]').inner_text()
    for label in ("模型调用", "输入 tokens", "输出 tokens", "工具调用"):
        assert label in body, f"统计面板缺少指标：{label}"


# TC-UI-005
def test_logout_returns_to_login_page(page, app_url):
    """退出登录后必须回到口令页，且聊天输入框消失。"""
    login(page, app_url)

    page.get_by_role("button", name="🔓 退出登录").click()
    page.wait_for_selector('input[type="password"]', timeout=30_000)
    page.wait_for_function(
        "() => document.querySelectorAll('[data-testid=\"stChatInput\"]').length === 0",
        timeout=30_000,
    )
    assert page.get_by_role("button", name="进入").is_visible()
