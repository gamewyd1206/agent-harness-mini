# agent-harness-mini

> 小而好用的 Python Agent Harness：零强制第三方依赖、多模型统一接入、多场景分支、内置轨迹回放与评测。

## 为什么做这个项目？

很多 Agent 框架抽象层级太深、依赖太重，出问题时很难看清每一步到底发了什么给模型。`agent-harness-mini` 坚持三个原则：

- **小（Mini）**：核心运行时仅使用 Python 3.10+ 标准库，代码清晰可读，半小时就能通读并魔改。
- **多模型兼容（Multi-Provider）**：一行字符串切换 OpenAI、DeepSeek、Qwen（通义千问）、OpenRouter、Ollama/vLLM、Anthropic Claude、Google Gemini 以及离线 `mock`。
- **多场景分支（Multi-Branch）**：内置 5 个即插即用的场景分支（`general` / `coding` / `design` / `creative` / `research`），各自配备专属 System Prompt、工具集与安全钩子。

## 架构一览

```text
agent_harness/
├── core/               # 极简内核：Runner 循环、@tool 装饰器、上下文裁剪、HITL 钩子、JSONL Trace & Eval
├── providers/          # 多模型适配：OpenAI 兼容层、Anthropic 原生、Gemini 原生、Mock
├── branches/           # 5 大场景分支：general / coding / design / creative / research
└── cli.py              # 命令行入口（支持切换分支、切换模型、回放 Trace）
```

## 内置 5 大场景分支

| 分支名 | 适用场景 | 内置核心能力 |
| :--- | :--- | :--- |
| `general` | 通用任务 | 任务清单拆解、安全数学计算、时间查询、临时便签 |
| `coding` | 编码开发 | 工作区按行号读取、精准局部编辑（`edit_file`）、代码检索、带人工确认（HITL）的命令执行 |
| `design` | 设计与 UX | WCAG 2.1 色彩对比度计算、Design Token 管理、线框结构导出 |
| `creative` | 创意与写作 | 设定集/世界观管理、剧情节拍大纲、禁用词与篇幅校验 |
| `research` | 调研与研究 | 来源卡片记录、证据归集、带引用列表的 Markdown 简报导出 |

## 快速开始

确保已安装 Python 3.10+（推荐从 python.org 安装到全局环境，无需额外配置虚拟环境）。

### 1. 一键运行离线 Demo 与测试（无需 API Key）

Windows 用户直接双击：
- `run_tests.bat`（运行全部单元测试与 5 分支集成评测）
- `run_demo.bat`（运行 5 分支离线演示并生成 JSONL 轨迹）

或在终端运行：

```bash
python -m unittest discover -s tests -v
python examples/quickstart.py
```

### 2. 命令行调用真实模型

在项目根目录创建 `.env`（参考 `.env.example`，CLI 会自动加载），然后一行命令切换模型、分支与多轮会话：

```bash
# 查看全部场景分支
python -m agent_harness --list-branches

# 使用 DeepSeek 运行编码分支
python -m agent_harness --branch coding --provider deepseek:deepseek-chat "检查当前目录结构并总结"

# 启动多轮交互式对话并持久化会话（Ctrl+C 或输入 exit 退出）
python -m agent_harness --branch coding --provider deepseek:deepseek-chat --session traces/dev.session.jsonl --interactive

# 限制单次运行的 Token 预算并启用事件回调（Python API）
python -m agent_harness --branch research --provider gemini:gemini-2.5-flash --max-tokens 16000 "整理轻量 Agent Harness 的核心设计要点"

# 使用 Claude 运行设计分支
python -m agent_harness --branch design --provider anthropic:claude-sonnet-4-20250514 "校验 #1E293B 与 #F8FAFC 的对比度"

# 回放某次运行的 JSONL 轨迹
python -m agent_harness --replay traces/<run_id>.jsonl
```

### 3. 核心工程保障（v0.2）

- **多模型协议严谨兼容**：自动合并 Anthropic 连续 `tool_result` 与 Gemini 连续 `functionResponse`，透传 Gemini `thoughtSignature`，可选开启 Anthropic `enable_prompt_caching`。
- **上下文保护与输出截断**：裁剪历史时始终保留 System Prompt 与首条用户任务，原子级丢弃整组 `tool_calls/tool_result`；超长工具输出自动头尾截断防撑爆窗口。
- **非阻塞超时与智能重试**：工具超时立即返回不阻塞主线程；仅对 `408/429/5xx` 与瞬断网络错误做退避重试并尊重 `Retry-After`，`400/401/403` 立即报错。
- **只读工具并发 + 会话持久化**：同一轮多个只读工具自动并发执行并保序返回；支持 `Session` JSONL 多轮续跑与 `on_event` 实时事件流回调。

### 4. Python 代码集成

```python
from agent_harness import Session, create_provider, get_branch

provider = create_provider("deepseek:deepseek-chat")
runner = get_branch("design").create_runner(provider=provider, workspace="./work", max_total_tokens=20000)
session = Session(branch="design")
result = runner.run("帮我校验主色 #0F172A 与背景 #FFFFFF 的可读性并记录为 token", session=session, on_event=print)
print(result.final_output)
```

## 开源协作与多分支维护

详见 [`docs/BRANCHING_STRATEGY.md`](docs/BRANCHING_STRATEGY.md)。

## License

MIT
