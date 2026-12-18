"""Quickstart demo running all 5 scenario branches with the offline MockProvider."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_harness import (
    ConsoleLoggerHook,
    create_provider,
    format_trace_summary,
    get_branch,
    list_branches,
)


def main() -> None:
    print("=== agent-harness-mini: 5-Branch Quickstart Demo ===\n")
    workspace = Path("demo_workspace")
    workspace.mkdir(exist_ok=True)
    trace_dir = Path("traces")

    sample_prompts = {
        "general": "计算一周总共有多少小时并给出结论",
        "coding": "列出当前工作目录的文件",
        "design": "检查深灰文字 #1E293B 在浅灰背景 #F8FAFC 上的 WCAG 对比度",
        "creative": "为赛博修仙题材添加一个开篇剧情节拍",
        "research": "记录一条关于轻量级 Agent Harness 架构的基准笔记",
    }

    for preset in list_branches():
        print(f"--- Branch: {preset.name} ({preset.title}) ---")
        provider = create_provider("mock")
        runner = get_branch(preset.name).create_runner(
            provider=provider,
            workspace=workspace,
            auto_approve=True,
            extra_hooks=[ConsoleLoggerHook()],
            trace_dir=trace_dir,
        )
        res = runner.run(sample_prompts[preset.name])
        print(f"Result: {res.final_output}")
        if res.trace_path:
            print(format_trace_summary(res.trace_path))
        print()


if __name__ == "__main__":
    main()
