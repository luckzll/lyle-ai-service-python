# Lyle AI Service 技术架构

Lyle 的 Java 后端提供面向客户端的业务入口。Python 服务处理 AI 推理与执行，包括组织对话上下文、检索知识库、选择模型和工具，以及运行已配置的自动化。本文描述仓库代码支持的架构，外部模型、工具与存储由部署配置启用。

![Java 后端调用 FastAPI。Python 服务处理对话与检索、文档入库、定时自动化，并通过相应接口交付结果。](assets/architecture.png)

## 对话与检索

对话支持一次性响应和 SSE 流式响应。LangGraph 的 Supervisor 根据请求选择记忆、RAG 和工具分支，收集结果后供回答生成使用。完整对话图包含 Writer 与 Reviewer 节点，SSE 路径使用上下文子图，并在路由中消费模型输出、处理流式审查与事件发送。

```mermaid
flowchart TD
    Request["Java 后端发起对话"] --> Supervisor["Supervisor 路由"]
    Supervisor -->|按需| Memory["召回用户记忆"]
    Supervisor -->|按需| RAG["检索获授权的知识库"]
    Supervisor -->|按需| Tools["选择并执行授权工具"]
    Supervisor -->|可直接汇总| Gather["汇总上下文"]
    Memory --> Gather
    RAG --> Gather
    Tools --> Gather
    Gather --> Writer["生成与审查回答"]
    Writer --> Output["JSON 或 SSE"]
```

- **知识检索**。按请求和配置进行查询改写与多查询召回。Qdrant 向量结果与关键词结果融合后，可继续重排并检查证据是否足够。
- **用户记忆**。从会话上下文及用户记忆中召回相关内容。PostgreSQL 用于持久化，Redis 可提供部分会话记忆的短期缓存，Qdrant 与可选 Milvus 用于对应的向量召回路径。
- **流式事件**。正文增量和工具执行状态分别发送，主回答模型提供可展示推理内容时可单独发送对应事件。[流式协议](operations.md#对话流式协议)

[对话路由](../../app/api/chat.py) · [LangGraph 节点与路由](../../app/agents/multi_agent_graph.py) · [检索实现](../../app/rag/retriever.py) · [记忆模块](../../app/memory/)

## 文档入库

Java 后端传入文件标识、知识库标识和存储引用。Python 从配置允许的来源读取文件，按格式解析正文并切分，再更新关键词索引和已启用的 Qdrant 向量索引。配置的 Embedding 提供商负责生成向量，默认配置使用 FastEmbed。当前入库接口在请求内完成处理并返回任务 ID，可用状态接口查询结果。

[入库路由](../../app/api/ingest.py) · [文档解析](../../app/rag/document_loader.py) · [知识库索引](../../app/rag/store.py)

## 工作流、自动化与模型用量

- **自动化**。启用调度 worker 后，到期任务交给工作流执行器，执行结果写入运行记录。执行体验提供模板、草稿、执行摘要和确认入口。
- **模型接入**。模型调用集中在服务侧，按任务配置模型。内置工具和 MCP 工具按配置及权限接入，要求确认的操作进入确认状态。
- **用量上报**。启用 PostgreSQL 时，用量事件进入 `usage_event_outbox`，由 worker 向 Java 后端上报。服务启动时执行 Embedding 预热，`/ready` 检查向量初始化和内部安全配置。

[调度 worker](../../app/workers/automation_scheduler_worker.py) · [工作流执行器](../../app/workflows/workflow_runner.py) · [用量上报](../../app/usage/reporter.py) · [环境变量示例](../../deploy/.env.example)
