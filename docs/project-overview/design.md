# GitHub README 展示设计

[仓库首页](../../README.md) 用一个周会示例串起用户记忆、知识检索与流式回答。能力表链接到实现，架构图默认折叠，环境配置与接口细节由[运维文档](operations.md)维护。

## 视觉素材

- [封面](assets/lyle-fiber.webp)由内置 imagegen 生成，转为 WebP。黑色背景上，白色项目名与蓝紫色光纤环左右排列。
- [对话流程动画](assets/chat-flow.gif)用 Canvas 绘制，以 1200 × 508、12 帧/秒导出。首帧展示完整回答。人名、文件和任务均为示例数据，界面为流程示意。
- 动画选取了[对话图](../../app/agents/multi_agent_graph.py)中的两条分支，省略未调用的工具和审查细节。节点和事件变更时，对照[流式协议](operations.md#对话流式协议)同步更新动画与替代文本。

<details>
<summary>封面生成提示词</summary>

> Use case: logo-brand. A finished full-bleed ultra-wide 3:1 horizontal masthead for a high-end developer project on GitHub. Set the exact title "Lyle AI Service" on a single line in the left half with 6% left margin, centered vertically, occupying about 45% total width. Perfect kerning and legibility at small scale. That is the ONLY text. No subtitle, badges, additional words, code, watermark, logo on the left, borders, mockup, interface, robots, paper planes, scenery or mountains. Graphic direction: minimalist cinematic generative art in near black. White, medium-weight Swiss grotesk title. The right half features a striking single folded, twisting, toroidal wave sculpted entirely out of thousands of hairline luminous cyan, icy blue and soft lilac parallel threads. Create an elegant loop with real depth, layered moiré, precise strand pattern, deep blue shadows and a few ultra bright cool white edges. Beautifully resolved, very fluid, like long exposure light sculpture by a computational artist on a pitch-black stage. Asymmetrical, sweeping off the right edge but retains a clearly visible hollow loop. Background is velvety ink black with beautifully quiet negative space, no sparks, star fields, tech clutter or gradients behind text.

</details>
