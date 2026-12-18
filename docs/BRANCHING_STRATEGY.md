# Multi-Branch Maintenance Guide (多分支维护指南)

`agent-harness-mini` 采用 **“统一极简内核 + 插件化场景分支（BranchPreset）”** 的架构设计，同时兼容 GitHub 多分支协作：

## 为什么不直接维护 5 个长期分叉的 Git 分支？

如果把 `general`、`coding`、`design`、`creative`、`research` 做成 5 个长期独立的 Git 分支，每次修复 `core/runner.py` 或新增模型适配器，都要 cherry-pick 5 次，维护成本极高。

因此推荐：
1. **`main` 分支**：保持共享内核（`agent_harness/core` + `agent_harness/providers`）和全部 5 个内置场景分支（`agent_harness/branches/`）始终可运行、CI 全绿。
2. **功能开发分支（Git Branch）**：按场景拆分短生命周期开发分支，例如：
   - `branch/coding`：迭代编码工具（如 diff patch、AST 分析）
   - `branch/design`：迭代设计工具（如 SVG 预览、栅格规范）
   - `branch/creative`：迭代创意工具（如角色关系图、章节一致性检查）
   - `branch/research`：迭代研究工具（如网页抓取、引用去重）
3. **版本发布与独立使用**：用户安装同一个包即可通过 `--branch coding` / `--branch research` 随时切换场景，也可以直接复制任意单个分支文件做二次定制。
