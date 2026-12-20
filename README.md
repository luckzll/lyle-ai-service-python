<h1 align="center">
  <img src="docs/project-overview/assets/lyle-fiber.webp" width="100%" alt="Lyle AI Service">
</h1>

<p align="center">
  <strong>Lyle 个人助理的 Python 后端</strong><br>
  FastAPI 提供对话接口，LangGraph 按需调用记忆、知识库和工具。
</p>

<p align="center">
  <a href="#快速开始">快速开始</a> ·
  <a href="docs/project-overview/architecture.md">系统架构</a> ·
  <a href="docs/project-overview/operations.md#主要接口">API 文档</a> ·
  <a href="docs/releases/">版本记录</a>
</p>

## 从周会纪要到待办清单

在这个示例里，Lyle 同时查找周会纪要和你确认过的格式偏好，把上线前的待办按负责人分组。

<p>
  <img src="docs/project-overview/assets/chat-flow.gif" width="100%" alt="流程示意。Lyle 并行查找格式偏好和周会纪要，汇总后逐段返回待办。林夏周三前完成回归测试，陈远周四前更新发布说明。">
</p>

[Supervisor](app/agents/multi_agent_graph.py) 选择要执行的分支，Gather 汇总结果，Writer 生成回答。客户端通过 [`POST /ai/chat/stream`](app/api/chat.py) 接收 [SSE 事件](docs/project-overview/operations.md#对话流式协议)。`agent.step` 报告执行进度，`delta` 逐段返回正文，`done` 标记结束。

## 核心能力

<table>
  <thead>
    <tr><th width="112">源码入口</th><th>实现方式</th></tr>
  </thead>
  <tbody>
    <tr>
      <td><a href="app/rag/retriever.py">文档问答</a></td>
      <td>临时文件可随对话上传。常用资料<a href="app/api/ingest.py">入库</a>后，在授权范围内合并关键词和 Qdrant 向量检索结果，可按配置重排。</td>
    </tr>
    <tr>
      <td><a href="app/memory/fact_retrieval.py">长期记忆</a></td>
      <td>从对话中提取候选记忆。召回已确认的偏好时，核对用户和记录版本，避免沿用过期内容。</td>
    </tr>
    <tr>
      <td><a href="app/agents/tool_agent.py">工具调用</a></td>
      <td>读取<a href="docs/project-overview/operations.md#读取公开网页">公开网页</a>、搜索资料，或按权限调用已接入的 MCP 工具。</td>
    </tr>
    <tr>
      <td><a href="app/chat/image_stream.py">图像处理</a></td>
      <td>配置对应模型后，可围绕上传的图片提问，也可根据文字描述生成图片。</td>
    </tr>
    <tr>
      <td><a href="app/workflows/workflow_runner.py">定时任务</a></td>
      <td>把「每周五 17:00 做项目复盘」保存为<a href="app/experience/draft_service.py">草稿</a>，启用后按计划执行。可查看运行记录，处理待确认操作。</td>
    </tr>
  </tbody>
</table>

<details>
<summary><strong>查看系统架构图</strong></summary>

Lyle 的 Java 后端接收客户端请求，Python 服务负责对话与检索、文档入库和定时任务。

![系统架构图，展示 Java 后端、FastAPI、LangGraph、文档索引和调度进程之间的关系](docs/project-overview/assets/architecture.png)

[阅读架构说明](docs/project-overview/architecture.md) · [查看调度实现](app/automation/automation_runner.py)

</details>

## 快速开始

在仓库根目录[创建虚拟环境](docs/project-overview/operations.md#快速开始)，选择 **Python 3.12**。激活环境后安装依赖。

```bash
python -m pip install -r requirements.lock
```

将 [`deploy/.env.example`](deploy/.env.example) 复制为 `deploy/.env`，为 `INTERNAL_API_TOKEN` 设置强随机值，并配置所需模型和存储。使用 PostgreSQL 时，先运行 `python -m alembic upgrade head`，再启动服务。

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

访问 `http://127.0.0.1:8000/ready`。返回 HTTP 200 表示内部安全配置和 Embedding 初始化已通过检查。接入 Java 后端时，确保其 `AI_SERVICE_INTERNAL_TOKEN` 与 Python 服务的令牌一致。
