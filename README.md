# LLM 应用开发本地 Demo

这是一个学习型 demo 仓库，按技能点拆分大语言模型应用开发的常见模块。默认 `DEMO_MODE=mock`，没有任何 API key 也可以本地跑通。

## 一键启动

先确认你已有的 Milvus 容器在运行，并且 Docker 网络名为 `milvus`：

```powershell
docker ps -a
docker network ls
```

启动应用和 PostgreSQL：

```powershell
copy .env.example .env
docker compose up --build
```

如果拉取 `python:3.12-slim` 时出现 Docker Hub token 超时，本项目默认已经使用镜像源。也可以在 `.env` 中显式指定：

```env
PYTHON_IMAGE=docker.m.daocloud.io/library/python:3.12-slim
PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
```

然后重新构建：

```powershell
docker compose build --no-cache app
docker compose up
```

访问：

- Gradio 门户：http://localhost:8000
- FastAPI 文档：http://localhost:8000/docs
- 健康检查：http://localhost:8000/health

本项目不会创建、停止或删除 Milvus，只连接当前已有的 `milvus-standalone:19530`。

## 本地开发

容器内默认使用 Python 3.12；本机开发支持 Python 3.12 或 3.13。若你想在本机开发，建议单独创建虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
uvicorn llm_demos.main:app --reload
```

## API Key 配置

默认 mock：

```env
DEMO_MODE=mock
```

切换真实模型：

```env
DEMO_MODE=real
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
GEMINI_API_KEY=...
DASHSCOPE_API_KEY=...
ZAI_API_KEY=...
MINIMAX_API_KEY=...
```

支持的 provider 名称：

- `openai`
- `claude`
- `gemini`
- `tongyi`
- `zhipu`
- `minimax`
- `mock`

## Demo 覆盖

- Python 编程基础：文本分析、类型标注、JSON 处理。
- FastAPI：Todo REST API 和 OpenAPI 文档。
- PostgreSQL：笔记 CRUD。
- LLM API：统一 provider 接口和 mock fallback。
- Prompt Engineering：direct、role、few-shot、JSON 输出。
- RAG + Milvus + LangChain：文档切分、本地 hash embedding、Milvus 检索。
- LangChain：prompt、chain、output parser。
- LangGraph + MCP：状态图 agent 调用 MCP 风格工具。
- Gradio：按技能分类的本地交互门户。
- Docker：App + PostgreSQL，外接已有 Milvus。
- 评估优化：小型 eval 数据集和关键词命中评分。
- 安全合规：prompt injection 和密钥脱敏示例。

## 学习资料

- [两天学习计划](docs/2-day-learning-plan.md)
- [学习文档](docs/learning-guide.md)
- [学习笔记](docs/learning-notes.md)

## 常用接口

```text
GET  /health
POST /api/python/analyze
GET  /api/todos
POST /api/todos
GET  /api/notes
POST /api/notes
POST /api/llm/chat
POST /api/prompts/run
POST /api/rag/index
POST /api/rag/query
POST /api/langchain/run
POST /api/langgraph/run
GET  /api/mcp/tools
POST /api/mcp/call
POST /api/evals/run
POST /api/security/check
```

## MCP Server

本仓库也提供一个独立 MCP server 入口：

```powershell
python -m llm_demos.mcp_server
```

工具包括：

- `calculator_tool`
- `now_tool`
- `search_notes_tool`

## 测试

```powershell
pytest
```

测试覆盖 mock provider、prompt JSON fallback、脱敏规则、MCP 工具、embedding 稳定性和核心 API。
