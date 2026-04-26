# Requirements

本文档根据当前 uv 环境、`pyproject.toml`、`uv.lock` 和源码 import 情况整理，用于本项目的本地开发、运行和部署。

## 运行环境

- Python: 当前本地 `.python-version` 为 `3.12`；项目声明支持 `>=3.10`
- 包管理器: `uv 0.7.20`
- 虚拟环境: 使用 uv 管理 `.venv`
- 操作系统: 当前环境为 macOS，Linux 服务器部署时同样建议使用 uv 创建隔离环境

## 安装方式

```bash
uv sync
```

安装当前项目到 uv 环境，便于使用 `python -m mcp_bo_tool.mcp_server` 启动：

```bash
uv pip install -e .
```

## 当前锁定依赖

`pyproject.toml` 和 `uv.lock` 当前锁定的直接依赖如下：

| 包 | 当前版本 | 用途 |
| --- | --- | --- |
| aiohttp | 3.12.15 | 异步 HTTP 请求 |
| fastapi | 0.116.1 | Web/API 基础能力 |
| httpx | 0.28.1 | HTTP 客户端 |
| numpy | 2.3.1 | 数值计算 |
| pandas | 2.3.1 | CSV 和表格数据处理 |
| uvicorn | 0.35.0 | ASGI 服务运行器 |

## 源码实际使用的关键依赖

当前 `.venv` 中还安装了以下核心包，源码中的训练、预测、主动学习、报告生成和 MCP 服务会用到这些依赖。部署新环境时应确保它们也被安装并锁定。

| 包 | 当前版本 | 用途 |
| --- | --- | --- |
| fastmcp | 2.12.0 | MCP server 框架 |
| torch | 2.8.0 | Gaussian Process 与 BoTorch 后端 |
| botorch | 0.15.1 | 贝叶斯优化与 acquisition functions |
| gpytorch | 1.14 | Gaussian Process 模型 |
| scikit-learn | 1.7.1 | 预处理、交叉验证、随机森林、聚类 |
| scipy | 1.16.1 | 统计检验和科学计算 |
| joblib | 1.5.2 | 模型与预处理器持久化 |
| matplotlib | 3.10.6 | 训练曲线和报告图表 |
| seaborn | 0.13.2 | 统计可视化 |
| openai | 1.104.0 | 知识增强推理模块 |
| python-dotenv | 1.1.1 | `.env` 环境变量加载 |
| chardet | 5.2.0 | CSV 编码检测 |
| openpyxl | 3.1.5 | Excel 文件读取支持 |
| xlrd | 2.0.2 | 旧版 Excel 文件读取支持 |

## 启动方式

默认使用 stdio transport 启动 MCP server：

```bash
uv run python -m mcp_bo_tool.mcp_server
```

也可以显式指定 transport：

```bash
uv run python -m mcp_bo_tool.mcp_server stdio
uv run python -m mcp_bo_tool.mcp_server sse
uv run python -m mcp_bo_tool.mcp_server streamable-http
```

如果未执行可编辑安装，也可以临时使用 `PYTHONPATH=src` 启动。

仓库根目录的 `main.py` 目前只是占位入口：

```bash
uv run python main.py
```

生产或 MCP 客户端集成时，应优先使用 `python -m mcp_bo_tool.mcp_server`。

## 当前需要补齐的依赖

源码中的 `src/mcp_bo_tool/hyperparameter_optimizer.py` 引用了 `optuna`，但当前 uv 环境未安装该包，`pyproject.toml` 和 `uv.lock` 也没有锁定它。如果需要使用超参数优化模块，应先补充依赖：

```bash
uv add optuna
```

## 数据和文件目录

- 训练数据: CSV 格式，包含特征列和目标列
- 候选空间: CSV 或二维数组，特征列需与训练数据一致
- 模型目录: `trained_models/`
- 报告目录: `reports/`
- 静态/下载资源: 由 `src/mcp_bo_tool/config.py` 中的 URL 和目录配置决定

## 环境变量

知识增强推理模块会读取 `.env`，并使用 OpenAI SDK。若启用相关能力，需要配置对应 API key，例如：

```bash
OPENAI_API_KEY=your_api_key_here
```

## 维护建议

当前 uv 环境中的实际运行依赖多于 `pyproject.toml` 中声明的直接依赖。为了让新机器可以通过 `uv sync` 完整复现运行环境，建议后续将源码实际使用的关键依赖补充进 `pyproject.toml`，再重新生成 `uv.lock`。
