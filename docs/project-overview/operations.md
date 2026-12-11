# 接口与运维说明

## 快速开始

在仓库根目录使用 **Python 3.12** 安装锁定依赖并运行测试。

**macOS / Linux**

```bash
python3.12 -m venv .venv312
.venv312/bin/python -m pip install -r requirements.lock
.venv312/bin/python -m pytest
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements.lock
.\.venv312\Scripts\python.exe -m pytest
```

启动服务前，将 `deploy/.env.example` 复制为 `deploy/.env`，设置强随机的 `INTERNAL_API_TOKEN`，并配置所需模型和存储。接入 Java 后端时，保持其 `AI_SERVICE_INTERNAL_TOKEN` 与 Python 一致。

在已激活的虚拟环境里启动服务，并通过本地就绪接口检查启动状态。

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

访问 `http://127.0.0.1:8000/ready`，就绪时返回 HTTP 200。启用 PostgreSQL 的部署通过 Alembic 管理表结构。Docker 镜像在构建时可预下载 FastEmbed 模型，服务启动时完成预热。

[部署文件](../../deploy/) · [配置示例](../../deploy/.env.example)

## 主要接口

| 接口 | 用途 |
| --- | --- |
| `GET /health` | 检查服务进程是否存活。 |
| `GET /ready` | 检查内部安全配置和 Embedding 初始化状态，供部署就绪探针使用。 |
| `POST /ai/chat` · `POST /ai/chat/stream` | 返回对话结果，或通过 SSE 推送回答与执行事件。 |
| `POST /ai/agent/chat` | 提供 Agent 对话入口。 |
| `POST /ai/ingest` · `GET /ai/ingest/tasks/{task_id}` | 文档入库与任务状态查询。 |

## 读取公开网页

用户在聊天中贴出公开的 HTTP/HTTPS 网址并询问页面内容时，`web_search` 会优先通过 Tavily Extract 读取该页正文，再把来源网址和截断后的正文交给回答模型。普通网页搜索仍走原有搜索接口。此功能使用现有开关和密钥：`TOOL_WEB_SEARCH_ENABLED=true`、`TOOL_WEB_SEARCH_PROVIDER=tavily`、`TOOL_WEB_SEARCH_API_KEY`，并确保 `TOOL_ALLOWED_NAMES` 包含 `web_search`。例如可以问：“介绍一下 https://www.deepseek.com/harness/ 的主要功能。”

询问 GitHub Trending 今日、本周或本月榜单时，工具会直接读取对应榜单页面，把提取出的仓库名附上 GitHub 地址。明确的单一网页查询由工具直接执行，避免 Agent 规划阶段跳过联网步骤；提取失败时会说明没有取得实时内容。

网页读取仅处理公开地址，返回正文最多 12000 字符；登录页、拒绝抓取的站点或提取失败的页面会明确报错。网页内容作为外部资料处理，不能充当对 Agent 的操作指令。生产环境需要单独启用上述配置并重启 AI 服务。

## 模型用量上报

V6.4 为 Chat、Intent、Memory、Summary、Judge、Embedding、Rerank、图片理解与图片生成接入统一用量上下文。生产环境先把事件写入 PostgreSQL `usage_event_outbox`，后台 worker 再批量上报 Java；无 PostgreSQL 的本地模式才同步降级上报。模型输入、图片内容和 Authorization 不进入用量事件。

## 执行体验

执行体验在工作流与自动化之上增加受控模板、草稿、首次巡检、执行结果与确认收件箱。对外接口统一由 Java 登录态代理，Python 路由仅接收已注入的 `user_id`：

- `GET /ai/experience/templates/{user_id}`：只读结果型模板目录。
- `POST /ai/experience/drafts/{user_id}/from-template`、`from-intent`：仅创建草稿，不执行。
- `POST /ai/experience/drafts/{user_id}/{draft_id}/enable`：物化为既有工作流与自动化。
- `GET /ai/experience/execution/{user_id}/results`：用户可读的执行摘要。
- `GET /ai/experience/confirmations/{user_id}`：复用既有待确认操作状态机。

首次部署执行体验前运行数据库迁移：

```bash
.venv312/bin/alembic upgrade head
```

迁移会新增草稿、引导、结果摘要与确认收件箱表，并仅为既有 MCP 连接新增可空的 `secret_ref`；不会删除或重写工作流运行和审计数据。

外部 MCP 凭据使用运行环境引用，而非 JSON 明文。例如在部署环境设置 `LYLE_GITHUB_TOKEN`，连接配置使用 `secretRef: "env:LYLE_GITHUB_TOKEN"`，并在授权 Header 或进程环境变量中使用 `{{secret_ref}}`。列表和前端响应只会显示“已配置凭据”。

## 更新依赖锁文件

项目统一且仅支持 Python 3.12。仓库的 `.python-version`、应用启动保护和 Docker 镜像都会阻止误用 Python 3.14。`requirements.txt` 维护直接依赖，`requirements.lock` 固定完整依赖树；本地、CI 与 Docker 均应优先使用 lock 文件，避免 MCP SDK、Starlette 与 Pydantic 因 Python 条件依赖发生漂移。

直接依赖变化后，用固定版本的 `pip-tools` 重新生成 lock：

```bash
.venv312/bin/python -m pip install pip-tools==7.5.3
.venv312/bin/pip-compile --resolver=backtracking --strip-extras --allow-unsafe --output-file=requirements.lock requirements.txt
```

## 对话流式协议

流式接口 `/ai/chat/stream` 使用 SSE：

```text
event: agent.step
event: tool.call
event: reasoning.delta
event: delta
event: meta
event: error
event: done
```

`agent.step` 是实际执行步骤；`reasoning.delta` 仅在主回答模型返回可展示的
`reasoning_content` 或推理摘要时发送。未返回时不生成占位思考，也不会自动启用
模型的思考模式或增加调用次数。摘要和推理内容不混入 `delta` 正文、记忆或用量事件。

```json
{"turnId":"当前轮次 ID","sequence":1,"step":"writer_agent","delta":"模型返回的片段","kind":"reasoning"}
```

`kind` 为 `reasoning` 或 `summary`；`sequence` 在每轮思考流中独立递增，与
`agent.step` 的序号无关。每轮最多接收 16,000 字符，发送前做跨片段凭据脱敏，
保留短尾部缓冲；达到上限时丢弃可能未完成的尾部。前端可将这些事件放在可折叠的
思考与执行区域，正文仍使用原有 `delta`、`meta`、`done` 协议。

`tool.call` 在真实工具执行边界发送，示例：

```json
{"turnId":"当前轮次 ID","sequence":1,"callId":"调用唯一 ID","tool":"weather","title":"查询天气","status":"running","summary":"正在处理工具请求"}
```

每次调用都有独立 `callId`，同工具的重试或再次调用不会合并；序号在工具流内独立递增。
每轮最多展示 128 次调用。`status` 从 `running` 进入一个终态：`completed`、`failed`、
`awaiting_confirmation`、`needs_clarification` 或 `interrupted`，终态附带 `durationMs`。
确认预览只表示等待确认，不表示操作已完成。事件只有工具标识、应用编写的标题和状态，
不包含原始参数、结果、异常或模型自检。图片批处理作为一次工具调用，逐图结果仍走图片事件。
MCP 显示标识使用 `mcp_<id>:<注册工具名>`（仅允许字母、数字、`_.:-`，总长最多 128），
不合法的注册工具名只显示 `mcp_<id>`；执行名称、权限检查和确认流程不变。

## 可选重排模型

默认 `RERANK_PROVIDER=lexical`，不需要额外模型。要启用真正的 bge-reranker：

```bash
.venv312/bin/python -m pip install -r requirements/optional/reranker.txt
```

然后修改 `deploy/.env`：

```env
RERANK_ENABLED=true
RERANK_PROVIDER=flag_embedding
RERANK_MODEL=BAAI/bge-reranker-base
RERANK_USE_FP16=false
RERANK_FALLBACK_ENABLED=true
```

如果未安装依赖或模型加载失败，会自动退回 `lexical`，除非设置：

```env
RERANK_FALLBACK_ENABLED=false
```

## 文档解析与聊天附件

支持常用文档（PDF、DOCX、XLSX/XLSM、PPTX）以及 UTF-8 文本和源码：

- `.txt`
- `.md`
- `.csv`
- `.json`
- `.log`
- `.pdf`
- `.docx`
- `.ts/.tsx/.js/.jsx/.mjs/.cjs/.vue/.svelte/.py/.java/.kt/.kts/.go/.rs`
- `.c/.h/.cpp/.hpp/.cs/.php/.rb/.swift/.sh/.bash/.zsh/.ps1/.sql`
- `.yaml/.yml/.toml/.ini/.cfg/.xml/.html/.htm/.css/.scss/.sass/.less`
- `.graphql/.gql/.proto/.properties/.gradle/.scala/.r/.dart/.ipynb`
- 精确文件名 `Dockerfile`、`Makefile`、`Containerfile`、`Jenkinsfile`、`Procfile`、`README`、`LICENSE`、`.gitignore`、`.dockerignore`、`.editorconfig`

解析格式根据服务端提供的 `originalName` 识别，支持对象存储的无后缀 UUID 文件。文本必须是有效 UTF-8，拒绝二进制控制字符；不支持的格式返回失败。旧版 `.doc` 暂不支持，建议转换为 `.docx`。

聊天附件每轮最多 200 件，其中普通附件最多 8 件、所有图片最多 8 件，单件 5 MB、总量 20 MB。目录附件必须同时包含服务端校验的 `folderGroupId`、`folderRoot`、`relativePath`。初始清单列出每个附件的真实状态，最多预读 16 个文件，优先 README、依赖清单和入口文件；每文件正文最多 50,000 字符，总正文最多 120,000 字符，规划器初始正文最多 6,000 字符。未读、失败和截断均明确标记。

原生工具规划器可使用 `attachment_list`、`attachment_read`、`attachment_search` 分页查看本轮已授权附件；它们仅接受清单内 ID 或唯一相对路径，不能读取任意服务端路径。文件解析和后续工具调用进入实时过程面板。清单、路径及文件内容均按低信任资料处理，只代表已上传副本，不证明完整本地目录已上传，也不提供本地写回能力。Java 后端负责后续轮次的同会话附件继承。
