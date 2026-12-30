# Motion Generator

离线生成经过物理仿真验证的轮腿运动轨迹。当前支持 CPU MuJoCo 平地变腿和双轮跳跃。直接使用仓库内 `resources/robots/infantry_V2/infantry_V2.xml` 及网格，无需 LQR、固件仓库或已训练策略。不包含训练环境的 PD 延迟模型、GPU 搜索、地形或实机验证。

## 运行

推荐从仓库根目录使用已有 Docker 镜像 `wheellegged-supermimic-rl:latest`，无需 Conda、宿主机 Python 或 GPU：

```bash
./scripts/docker_generate_motion.sh jump --target 0.05 --population 8 --iterations 4 --refine 8
./scripts/docker_generate_motion.sh height --start 0.18 --target 0.13 --duration 2 --out squat_13
./scripts/docker_generate_motion.sh --help
```

脚本的 `--out` 是 `motion_generator/outputs/` 下的新目录名，省略则自动命名。成功后将末行 `[play_lqr]` 后面的项目相对路径粘贴到播放器的回放框。容器只写入输出目录，不重启播放器。

### 已有 Python 环境时的底层入口

在仓库根目录执行，需要 NumPy、SciPy、MuJoCo（Docker 实测 4.0.1）。绘图另需 Matplotlib。

```bash
python -B -m motion_generator height --target .13 --population 6 --iterations 3 --out motion_generator/outputs/squat
python -B -m motion_generator jump --target .05 --population 8 --iterations 4 --out motion_generator/outputs/hop
python -B -m motion_generator.plot motion_generator/outputs/{squat,hop}/motion.npz --out motion_generator/outputs/example.png
python -B -m unittest -v motion_generator.test_motion
```

`--start` 为初始机身高度（默认 0.18 m）；`--duration` 为整段时长（默认 2 s，取整到 10 ms）。`height` 的目标是中间平台机身高度，随后回到初始高度；`jump` 的目标是左右轮网格最低点净空较小值的峰值。参数范围不保证可达。固定 `--seed`（默认 42）可在同环境复现实验。每次必须使用新的输出目录。

输出 `quality.json` 含最优参数、每代代价、验收结果；通过才写 `motion.npz`，未通过返回 2。求解器无法得到任何完整候选时会抛出异常。跳跃的 `command` 仅表示站立基准，不编码跳跃时序；用 `skill`、`target_m` 区分任务。不能仅依赖三维速度/高度命令区分跳跃和静止。

## 边界

- 生成器可读取完整仿真状态、接触和地形信息。候选运动必须通过执行器驱动物理仿真产生，不逐帧写入目标姿态。
- 对外输出状态轨迹，不要求专家动作标签。控制序列、初始快照、反馈参数和质量报告仅用于内部重放、精修和验证。
- 复用仓库中的机器人模型和运动学；生成结果写入独立、唯一的运行目录，不覆盖既有数据。训练侧不依赖生成器运行时。

## 求解与验收

1. 从 XML 默认位形连续求解闭链与轮心位置，400 Hz 站立 1 s 后复制 MuJoCo 状态。反馈不含历史状态：根据质心与轮轴偏差、机身姿态和虚拟腿阻抗生成基准力。利用闭链约束雅可比消去被动关节，再以虚功映射到电机。质量、重力、几何和力矩边界来自 MuJoCo 模型，反馈增益是控制器参数，不是 XML 物理参数。
   - 第一阶段 `--iterations`：变腿优化三次样条高度补偿；跳跃优化 PCHIP 阶段时间、高度和轴向力脉冲。
   - 第二阶段 `--refine`（默认 4，0 关闭）：对称双腿共用 6 个三通道控制点，三次 B 样条直接调整轴向力 N、髋力矩 Nm 和轮端力矩 Nm。腾空时轮端力矩置零。CEM 逐通道与联合搜索，保留较优解；若精修解扰动验收失败，回退验证历史最佳候选。报告 `history` 可对比两个阶段。旧版参数不应混用。
2. `search.evaluate` 先按未通过的检查项数量排序，再评价精度、姿态、水平漂移、末端速度、力矩变化、饱和、机械功和下落速度。闭链误差 <1 mm，轮胎穿透 <10 mm，跳跃水平漂移 ≤6 cm；末段 100 个物理样点检查恢复。阈值是初版工程筛选，不等于硬件安全保证。
3. 最佳解从快照重新执行，再用记录的电机指令开环物理重放；另对初始前向速度 ±0.02 m/s 做两次闭环验证。快照和电机指令只驻留内存，不输出到参考文件。轨迹为 100 Hz，报告按 400 Hz 统计，峰值可能略有差别。

## 参考轨迹约定

记录 `fps`、`time`、`joint_names`、`root_pos_w`、`root_quat_w`（wxyz）、`root_lin_vel_w`、`root_ang_vel_w`、`joint_pos`、`joint_vel`。所有逐帧状态使用同一时间轴，单位为 SI。可附加轮心、接触事件和任务参数。

若需适配现有 `MotionReference`，另提供 `command`、`command_names` 和 `action_joint_names`。最后一项是主动关节顺序，不是专家动作。
