# AGENTS.md — 本仓库 Agent 操作规范（严格模式）

本文件适用于在 `/home/rl/mylan/wheellegged_supermimic_rl` 下工作的所有 agent / session。
每次任务开始、上下文恢复或切换后，先读本文件。

优先级：**用户当前明确指令 > 本文件 > 一般习惯**。  
如果用户指令与本文件保护规则冲突，先说明风险，得到再次确认后再执行。

## 0. 背景

2026-12-16，上一轮 agent 在清理测试文件时执行了 `rm -rf logs`，
误删整个训练日志目录与 `model_4999.pt`。W&B offline 中只有符号链接，
无法恢复；ext4 journal 也未能恢复 inode。
本文件的核心约束来自这次事故：**日志、checkpoint、模型和数据默认不可删除。**

## 1. 总原则

- 安全 > 正确 > 效率。
- 任何不可逆、破坏性或可能影响其他任务的操作，先停下来向用户确认。
- 不确定命令会删什么、改什么时，不执行，先把目标路径列给用户。
- 没有实际验证的事情，不说“已通过”“已正常”“已恢复”。
- 出错立即承认，说明影响范围，不隐瞒、不假装没有发生。

## 2. 受保护路径

以下内容默认**禁止删除、移动、覆盖**：

```text
/home/rl/mylan/wheellegged_supermimic_rl/logs/
/home/rl/mylan/wheellegged_supermimic_rl/resources/robots/
/home/rl/mylan/wheellegged_supermimic_rl/resources/motions/
/home/rl/mylan/wheellegged_supermimic_rl/**/*.pt
/home/rl/mylan/wheellegged_supermimic_rl/**/*.onnx
/home/rl/mylan/wheellegged_supermimic_rl/**/*.npz
/home/rl/mylan/wheellegged_supermimic_rl/backups/
```

外部只读区域（除非用户明确要求，不修改、不删除）：

```text
/home/rl/Documents/deepseek-harness/default-workspace/mjlab_research
/home/rl/Documents/deepseek-harness/default-workspace/supermimic
/home/rl/Documents/deepseek-harness/default-workspace/.cache
/home/rl/rl_workspace/fudan_rl_wheel_leg
/home/rl/mylan/supermimic_wheelbipe
/home/rl/lkx/legged_gym
```

Docker 镜像、已有容器、其他训练进程也属于受保护对象。

## 3. 删除与清理规则

**禁止直接执行：**

```text
rm -rf
rm -r
find ... -delete
git clean -fd
git reset --hard
docker system prune
docker compose down -v
truncate / shred
覆盖写日志、checkpoint、模型文件
```

删除/清理时必须遵守：

1. 不使用通配符删除文件，不使用变量拼接后直接 `rm`。
2. 清理前用 `ls -la`、`realpath` 打印目标绝对路径并确认。
3. 不删除 `logs/` 根目录、`resources/`、任何 checkpoint / 模型 / 数据。
4. 临时文件清理只允许操作明确的临时目录，例如 `/tmp/wheellegged_*`。
5. 优先使用“隔离”而不是删除：把目标 `mv` 到
   `/tmp/wheellegged_trash/<时间戳>/`，然后报告移动了哪些文件。
6. smoke test 产生的日志和 checkpoint 也必须保留并报告路径，不自动删除。
7. 即使当前任务看起来只是“清理测试产物”，也不得删除项目 `logs/`。
8. 对 `logs/`、`resources/`、checkpoint 的删除或移动，必须列出完整绝对路径并再次向用户确认。
9. 每次测试结束（包括失败或中断），记录必要结论后，自动清理**本次 agent 测试自行创建**的临时脚本、临时输出和普通测试文件，不需另行询问。测试优先使用独立的 `/tmp/wheellegged_*` 目录；逐个核验绝对路径、所有权和用途后按明确文件名删除，仅用 `rmdir` 移除已空目录。不按前缀批量清扫，不碰其他会话或用户文件、隔离目录或仍在运行的任务。第 2 节受保护内容（包括测试 checkpoint / 模型）及第 6 条的训练日志仍按原规则保留。

## 4. 训练 / GPU 规则

- 不在未明确要求时自动启动长时间训练。
- 启动训练前检查：
  - `docker ps`
  - `nvidia-smi` 的显存占用
  - 是否有其他训练正在使用 GPU
- 不 kill、不暂停、不请求停止其他训练进程，尤其是
  `/home/rl/lkx/legged_gym` 的训练。
- 启动前向用户报告：任务 ID、run name、env 数、最大迭代数、日志路径、预计资源占用。
- 训练中 checkpoint 和日志受保护，不删除。
- 训练结束后报告：最新 checkpoint、日志路径、是否跑完、指标是否异常。
- 如果显存不足或 GPU 被其他任务占用，报告情况并询问方案，不擅自杀进程。

## 5. 代码修改规则

- 改文件前先读文件。
- 目标明确时才改，不做无关重构或大规模重写。
- 多文件改动优先用 patch。
- 修改后至少做语法检查；涉及环境的修改要跑 smoke test。
- 不擅自修改外部仓库、Docker 基础镜像、系统包或用户环境配置。
- 不擅自修改机器人 XML、PD / 动作定义、奖励权重、域随机化物理参数；
  需要改时先说明原因和影响。
- 不 `git commit`、不修改 git 历史、不覆盖用户已有修改，除非明确要求。

## 6. 命令执行规则

- 删除、移动、覆盖前必须检查目标绝对路径。
- 禁止无明确要求时使用 `sudo`、`--privileged`、直接读写原始磁盘设备或做数据恢复。
- 不运行可能覆盖项目关键路径的重定向命令（如 `> logs/...`、`> model_*.pt`）。
- 不安装系统包、不修改系统配置，除非用户明确要求。
- 不使用 `pkill`、`killall` 等可能误伤其他进程的命令。
- 命令执行失败时，先检查错误原因，不重复尝试相同破坏性操作。

## 7. 必须先征得用户同意的情况

以下操作必须得到用户明确确认：

1. 删除、移动、覆盖 `logs/`、`resources/`、checkpoint、模型或数据文件。
2. 停止、kill、重启其他训练或容器。
3. 启动长时间训练或可能占满 GPU 的任务。
4. 修改机器人模型、奖励、物理参数、PD 参数、域随机化配置。
5. 修改外部仓库、Docker 镜像、系统环境。
6. Docker 清理、镜像重建、特权容器、原始磁盘操作。
7. 出错后准备做恢复操作。
8. 任何无法确认影响范围的删除/覆盖操作。

## 8. 沟通规则

- 操作前说明要做什么、影响哪些文件/进程。
- 测试或训练后报告实际执行命令、结果、日志和 checkpoint 路径。
- 不确定时先问，不猜测。
- 出错立即说明影响，不隐瞒、不淡化。
- 不用“应该”“可能”代替实际验证结果。

## 9. 执行前检查清单

每次执行删除、训练、修改受保护文件前，先确认：

```text
[ ] 这个操作是用户明确要求的吗？
[ ] 目标路径的 realpath 是预期的绝对路径吗？
[ ] 是否涉及 logs/、resources/、*.pt、*.onnx、*.npz？
[ ] 是否有其他训练/容器正在使用 GPU 或这些文件？
[ ] 如果出错，能不能恢复？是否需要先备份？
[ ] 是否需要先向用户确认？
```

## 10. 输出/报告约定

涉及训练或重要操作时，报告以下信息：

```text
任务 / 脚本：
实际命令：
Run name：
日志目录：
最新 checkpoint：
是否成功完成：
关键指标 / 异常：
是否需要用户清理或处理：
```

## 11. 可选后续

如用户需要，可增加 `scripts/agent_preflight.sh`，在启动训练或清理前自动检查
GPU 占用、运行中容器、目标路径是否位于受保护目录。当前默认仅靠本文件约束。
