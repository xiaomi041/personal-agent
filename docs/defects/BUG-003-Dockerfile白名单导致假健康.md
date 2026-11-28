# BUG-003 Dockerfile 写死 COPY 文件名，新模块不进镜像而健康检查依然 200

| 项 | 内容 |
|---|---|
| 编号 | BUG-003 |
| 严重级别 | **P1（假健康 + 线上功能缺失）** |
| 类型 | 构建 / 部署 |
| 发现阶段 | 新增模块后做容器重建验证时 |
| 状态 | 已修复，已回归 |

## 环境

- 镜像：`personal-ai`（python:3.12-slim 基础镜像）
- 编排：`docker compose up -d`
- 端口：8501

## 前置条件

本地新增了代码文件（`goals.py`、`worker.py`、`recovery.py` 等）。

## 复现步骤

1. 本地 `python -m streamlit run a.py` 一切正常；
2. `docker compose up -d --build personal-ai`；
3. 容器状态显示 `Up (healthy)`，`curl http://127.0.0.1:8501/_stcore/health` 返回 `ok`；
4. 打开页面执行任意委托，或 `docker compose exec personal-ai python -c "import main"`。

## 期望

新代码随镜像一起发布，容器内行为与本地一致。

## 实际

- 容器 `Up (healthy)`、健康检查 200；
- 容器内 `import main` 抛 `ModuleNotFoundError: No module named 'goals'`；
- 页面白屏/报错。

## 影响面

| 维度 | 说明 |
|---|---|
| 假健康 | 健康检查只看 Streamlit 进程在不在（TCP 端口通），不看业务代码能否 import |
| 发布阻断 | 新功能整体不可用，但监控全绿，属于"最危险的一类故障" |
| 排查成本 | 第一反应会怀疑"代码逻辑"，实际是构建层 |

## 根因

```dockerfile
COPY main.py a.py documents.py ./
```

**白名单式复制**：新增文件必须手动加进来，忘了就静默缺失。
而 `HEALTHCHECK` 探的是 `/_stcore/health`，Streamlit 进程起来就返回 200，
与业务代码是否完整无关 —— 两者组合出"健康但不可用"。

## 修复

```dockerfile
# 复制源码：整体拷入而不是写死文件名。写死列表的话，新增模块忘改这里，
# 就会出现"本地能跑、镜像里 ModuleNotFoundError"的事故（密钥/数据/虚拟环境已由 .dockerignore 排除）。
COPY . .
```

`.dockerignore` 排除 `.env`、`kb/`、`*.db`、`.venv`、`_tmp`、`*.md`。

## 验证

| 用例 | 结果 |
|---|---|
| 重建后 `docker compose exec personal-ai ls` 能看到 `goals.py`/`worker.py` | 通过 |
| `python -c "import main"` 无异常 | 通过 |
| 首页 200、`/_stcore/health` ok、真实委托可跑 | 通过 |

## 教训

**健康检查必须探业务，不能只探端口。** 现在的兜底做法是在部署清单里加一条
`python -c "import main"`，比 HTTP 200 更接近"能不能用"。
同样的坑在另一个项目（trainAI）又踩了一次——同一个模式在多个仓库里重复出现，
说明它是**流程问题**，不是某一次疏忽。
