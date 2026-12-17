# wheellegged_supermimic_rl

轮腿机器人（复旦 `fudan_rl_wheel_leg` 的 **plane** 任务）/ 闭链 `infantry_V2` 的
**mjlab + rsl_rl PPO + SuperMimic (GenCoord)** 训练环境。

- 机器人/动作/奖励/任务设在 `envs/`、`tasks/`、`resources/`
- 复用旧镜像 `supermimic:latest` 的 Python 环境（torch / mjlab / mujoco-warp / supermimic）
- **镜像里不放本项目代码**：代码通过 bind mount 挂到 `/workspace/wheellegged_supermimic_rl`
- 已包装出 environment-only 派生镜像 `wheellegged-supermimic-rl:latest`
  （`FROM supermimic:latest` + 环境变量，无 COPY 代码）

---

## 1. 目录结构

```
wheellegged_supermimic_rl/
├── docker/
│   └── Dockerfile              # FROM supermimic:latest，仅环境变量，无代码拷贝
├── docker-compose.yml          # 仅挂载本项目 + 项目内相对 .cache（可移植）
├── .gitignore                  # 排除 logs、checkpoint、wandb、缓存等运行产物
├── AGENTS.md                   # 本仓库 agent 操作规范（严格模式）
├── envs/                       # 环境组件（底层）
│   ├── __init__.py
│   ├── robot_cfg.py            # EntityCfg / 执行器 / 默认姿态 / 默认站高 / 关节顺序
│   ├── pd_action.py            # 6 维 PD action term
│   └── mdp/
│       ├── commands.py         # [vx, wz, height] 指令
│       ├── observations.py     # critic 额外观测项
│       ├── rewards.py          # 复旦 plane 奖励
│       └── terminations.py     # 持续倾倒 1 s 终止
├── tasks/                      # 任务配置与注册（上层）
│   ├── __init__.py             # import 时自动 register_tasks()
│   ├── register.py             # 注册两个 task_id
│   ├── ppo/
│   │   ├── env_cfg.py          # Mjlab-Velocity-Flat-WheelLeg 环境配置
│   │   ├── rl_cfg.py           # PPO runner 配置（Sequence 模型）
│   │   ├── sequence_model.py   # 复旦 latent encoder / actor / critic
│   │   ├── sequence_ppo.py     # PPO + encoder 辅助损失
│   │   └── runner.py           # 自定义 ONNX metadata 导出
│   └── supermimic/
│       └── env_cfg.py          # Supermimic-GenCoord-WheelLeg 环境配置
├── resources/
│   ├── robots/infantry_V2/
│   │   ├── infantry_V2.xml     # 机器人 MJCF（6 个 motor，保留 4 个闭链 equality）
│   │   └── meshes/*.STL        # 机器人/碰撞网格（含来自 infantry_V4 的 4 个网格）
│   └── motions/
│       └── wheelleg_standing_100fps.npz   # 站立占位参考动作（100 Hz）
├── scripts/
│   ├── train_ppo.py            # 注册任务后调用 mjlab.scripts.train
│   ├── train_supermimic.py     # 注册任务后调用 supermimic.scripts.train
│   ├── make_standing_motion.py # 重新生成站立 npz
│   ├── smoke_test.py           # 构建两个环境并 step 若干次
│   ├── docker_smoke.sh         # 用旧镜像环境跑 smoke
│   ├── docker_ppo.sh           # 用旧镜像环境起 PPO 训练
│   ├── docker_supermimic.sh    # 用旧镜像环境起 SuperMimic 训练
│   └── _docker.sh              # 共用：docker 组切换 + 自动构建 wrapper 镜像
└── README.md
```

任务 ID：

- **`Mjlab-Velocity-Flat-WheelLeg`** —— mjlab + rsl_rl PPO（复旦 plane 任务移植）
- **`Supermimic-GenCoord-WheelLeg`** —— SuperMimic GenCoord（同一机器人/动作/PD）

---

## 2. Docker 包装（旧镜像里包装好）

旧镜像 `supermimic:latest`（17.5 GB）**不改、不重建**。新增：

- `docker/Dockerfile`：`FROM supermimic:latest`，只设置 `PYTHONPATH`、
  `SUPERMIMIC_BANNER=0`、`MUJOCO_GL=egl`、WORKDIR；**不 COPY 任何代码**，
  构建出 `wheellegged-supermimic-rl:latest`（同样 17.5 GB，只多一层元数据）。
- `docker-compose.yml`：挂载
  - `./` → `/workspace/wheellegged_supermimic_rl`（本项目代码+资源）
  - `./.cache`、`./.cache/warp`（离线 wandb / torch / HF / Warp JIT，相对路径）
  - 不再挂载 `mjlab_research` / `supermimic`：基础镜像内已有
    `/workspace/mjlab_research`、`/workspace/supermimic`，且与旧工作区源码除
    `.github` 外一致
  - GPU all、`shm_size: 16gb`、`ipc: host`、memlock/stack ulimits
- 服务：`shell`、`smoke`、`ppo`、`play`、`supermimic`。

### 一键命令

```bash
cd /home/rl/mylan/wheellegged_supermimic_rl

# 冒烟（构建 wrapper 镜像 + 两个环境 reset/step）
./scripts/docker_smoke.sh

# PPO 训练（实例：1024 envs，5000 iter，每 100 轮保存）
NUM_ENVS=1024 MAX_ITERS=5000 SAVE_INTERVAL=100 RUN_NAME=wheelleg-v1 \
  ./scripts/docker_ppo.sh

# SuperMimic 训练
SM_NUM_ENVS=64 SM_MAX_ITERS=2000 SM_SAVE_INTERVAL=1000 SM_RUN_NAME=wheelleg-sm \
  ./scripts/docker_supermimic.sh

# 交互式进容器
sg docker -c "docker compose -f docker-compose.yml run --rm shell"
```

说明：

- 脚本会自动处理当前 shell 没有 docker 组的情况（`sg docker`），首次运行会自动
  `docker build` wrapper 镜像。
- 训练日志/checkpoint 写在项目目录内：PPO 在
  `logs/rsl_rl/wheelleg_plane/<timestamp>/`，SuperMimic 在
  `logs/Supermimic-GenCoord-WheelLeg/<timestamp>/`。
- `WANDB_MODE=offline` 默认离线；离线数据在项目内 `.cache/wandb/`。
- 如果只想直接跑 `docker run`（不经过 compose），挂载点见 `docker-compose.yml`。

已验证（wrapper 镜像 + compose）：
- PPO：8 envs × 1 iter exit 0（0.43 s/iter）
- SuperMimic：4 envs × 1 iter exit 0（~3.0 s 首轮）
- smoke：两个环境均构建成功并 step
  - PPO actor `(N,5,25)` / critic `(N,41)`，动作 6 维
  - SuperMimic actor `(N,40)` / full_state `(N,41)` / goal `(N,370)`，动作 6 维

---

## 3. 机器人模型（`resources/robots/infantry_V2`）

源：`~/rl_workspace/fudan_rl_wheel_leg/mujoco/assert_now/infantry_binglian_yuntai/infantry_V2/meshes/mjmodel.xml`
及 `plane/resources/robots/infantry_V4/meshes/` 里被引用的 4 个 STL。

转换要点：

1. 去掉世界地面/台阶/斜坡/landing box，平面地形由 mjlab
   `TerrainEntityCfg(terrain_type="plane")` 提供。
2. `base_Link_del` 根 body 移到 `0 0 0`，mesh 路径改为本地 `meshes/`。
3. **原 XML 10 个 `<motor>` 只保留前 6 个**：
   `act_lf0, act_lf1, act_lw, act_rf0, act_rf1, act_rw`
   对应 `lf0_Joint, lf1_Joint, l_wheel_Joint, rf0_Joint, rf1_Joint, r_wheel_Joint`。
   删除后 4 个（`act_lf20, act_rf20, Left_loop1_motor, Right_loop1_motor`）
   及未使用的 loop tendon。
4. 保留 4 个闭链 equality `<connect>`：Left_loop1/2、Right_loop1/2。
   8 个被动铰 `l20..l23, r20..r23` 不驱动。
5. 在 `imu_site` 上加 mjlab 兼容传感器：
   `gyro imu_ang_vel`、`velocimeter imu_lin_vel`、`accelerometer imu_lin_acc`
   （场景中名字为 `robot/imu_*`）。
6. 所有 geom 命名（`*_geom`），用于摩擦域随机化。
7. 主动关节加入初始 armature 占位值：腿 `0.01` kg·m²、轮 `0.002` kg·m²；
   关节 `actuatorfrcrange` 与 `motor` 的 `forcerange`/`ctrlrange` 同步为腿 ±50 Nm、
   轮 ±5 Nm（与 URDF effort 一致）；被动闭链关节保持原值。

结果：14 个 hinge（6 主动 + 8 被动）、15 个 body、6 个 actuator、4 个 equality。
`Entity(get_robot_cfg())` 在旧镜像中构建通过。

---

## 4. PD 控制（`envs/pd_action.py`）

动作 6 维，顺序同复旦 `DOF_NAMES`：

```
[0] lf0_Joint   [1] lf1_Joint   [2] l_wheel_Joint
[3] rf0_Joint   [4] rf1_Joint   [5] r_wheel_Joint
```

每个 physics substep 用当前关节状态算 PD，写入 6 个 motor 的 effort target：

- 腿（0,1,3,4）**位置 PD**：`q_target = q_default + 0.5*a`，
  `tau = 20*(q_target - q) - 1.0*qd`，限幅 ±50 Nm
- 轮（2,5）**速度 PD**：`v_target = 10.0*a`，
  `tau = 0.2*(v_target - qd)`（kp=0），限幅 ±5 Nm

默认姿态（复旦 `WheelLeggedCfg`）：
`lf0=0.2, lf1=0.4, l_wheel=0, rf0=-0.2, rf1=-0.4, r_wheel=0`，被动关节 0。
默认姿态触地高度约为 `0.17913 m`（轮心 offset 0.11913 + 轮半径 0.06）。
**初始 reset 高度已略抬高到 `0.20 m`**（比触地高约 2.1 cm，轮子初始离地，避免穿地/初始接触冲击），
env 运行后会自然落到轮子接触地面。
PD 限幅来自 `infantry_V4_increase.urdf` 的 effort 限制（腿 50、轮 5 Nm）。

### 电机一阶模型与延迟（初始占位参数）

`WheelLegPDActionCfg` 默认开启：

| 参数 | 初始值 | 含义 |
|---|---|---|
| `motor_tau` | `0.01 s` | 一阶力矩响应时间常数，`alpha = 1 - exp(-dt/tau)`（dt=0.005 时约 0.393/物理步） |
| `motor_delay_ms` | `5.0 ms` | 力矩指令纯延迟，按物理步长取整为 1 个物理步（5 ms） |
| `armature` | 腿 0.01，轮 0.002 kg·m²（XML） | 关节反射转子惯量 |

每条物理子步：PD → `torque_scale` → 力矩限幅 → 纯延迟 FIFO → 一阶低通 → 力矩再限幅 → 写入 motor。
设 `motor_tau <= 0` 或 `motor_delay_ms <= 0` 可关闭对应项。这些值是**占位初始值**，
需要用 `scripts/sysid.py`/真机阶跃响应标定。

### 力矩/电流限制在 XML 里怎么改

- 关节总执行器力矩上限：`<joint ... actuatorfrcrange="-50 50"/>`
- motor 输出/指令上限：`<motor ... forcelimited="true" forcerange="-50 50" ctrllimited="true" ctrlrange="-50 50"/>`
- MuJoCo 的力/力矩是 Nm；电流限制不是 XML 原生字段，需要换算
  `tau_max = Kt * I_max * gear` 后写进上述力矩范围；若要电压/电流/反电动势/
  力矩-转速曲线，用 mjlab 的 `BuiltinDcMotorActuatorCfg`/`DcMotorActuatorCfg`。

---

## 5. Plane 任务与奖励

### 任务
`[vx, wz, height]` 指令，每 5 s 重采样：

| 指令 | 范围 | 观测缩放 |
| --- | --- | --- |
| lin_vel_x（机体系） | -2.0 .. 2.0 m/s | 2.0 |
| ang_vel_z（yaw） | -2.0 .. 2.0 rad/s | 0.25 |
| base height | 0.10 .. 0.20 m | 5.0 |

### 观测
PPO 任务下 Actor 观测组形状为 **`(N, 5, 25)`**（chronological，oldest→newest，
frame-major，和复旦 `obs_history` 顺序一致）。每帧 25 维：
`base_ang_vel(3)*0.25, projected_gravity(3), command(3)*[2,0.25,5],
leg_joint_pos_rel(4), joint_vel(6)*0.05, actions(6)`。
最新一帧 `actor[:, -1]` 作为当前观测，`actor.reshape(N,125)` 作为历史输入 encoder。

Critic 为单帧 privileged 观测 41 维（无 history），第一项是 `base_lin_vel*2`（3 维），
后面依次是 actor 25 维、joint_acc*0.0025(6)、PD torques*0.05(6)、root height(1)。
SuperMimic 任务的观测组不受影响（仍是 actor 40 / full_state 41 / goal 370）。

### 奖励（`envs/mdp/rewards.py`）
权重与复旦 plane `LeggedRobotCfg.rewards.scales` 一致，并复现其逐项 clip
`clip(raw*weight*dt, ±dt)`：

| term | weight | 公式（legacy 语义） |
| --- | --- | --- |
| tracking_lin_vel | 1.0 | exp(-(vx_cmd-vx)^2/0.25) |
| tracking_lin_vel_enhance | 1.0 | exp(-e^2/2.5)-1 |
| tracking_ang_vel | 1.0 | exp(-(wz_cmd-wz)^2/0.25) |
| tracking_ang_vel_enhance | 1.0 | exp(-e^2/2.5)-1 |
| base_height | 1.0 | exp(-(z-z_cmd)^2/0.001) |
| nominal_state | -1.0 | (theta0_L - theta0_R)^2, L1=0.175, L2=0.208 |
| lin_vel_z | -1.0 | vz_b^2 |
| ang_vel_xy | -0.20 | wx_b^2 + wy_b^2 |
| orientation | -100.0 | projected_gravity_x^2 + y^2 |
| dof_vel | -5e-5 | 4 条腿关节 qdot^2 之和 |
| dof_acc | -2.5e-7 | 6 主动关节 qdd^2 之和 |
| torques | -1e-4 | PD 力矩平方和 |
| action_rate | -0.01 | (a - a_prev)^2 |
| action_smooth | -0.01 | 腿动作[0,1,3,4]二阶差分平方 |
| collision | -1.0 | 恒为 0（复旦 `penalize_contacts_on=[]`） |
| dof_pos_limits | -1.0 | 腿关节软限位 0.97 |

终止：20 s timeout、持续倾倒 1 s
（`projected_gravity_b[2] > -0.1`）、NaN。

仿真：dt=0.005、decimation=2（100 Hz 策略）、Newton 100 iter、tol 1e-8、
plane terrain，env 间距 2 m。

### 域随机化（已按复旦 plane `LeggedRobotCfg.domain_rand` 移植）

PPO 任务在 env 初始化时对每个 env 随机化：

| 项目 | 范围 | 实现 |
| --- | --- | --- |
| robot geom 摩擦 | 0.6–1.4（同一 env 共享） | `mdp.dr.geom_friction`，事件 `wheel_friction` |
| 接触恢复系数 | 0.6–1.0 | `envs/mdp/dr.geom_restitution`：MuJoCo 无 restitution 字段，用 `geom_solref` 阻尼比 `zeta=-ln(e)/sqrt(pi^2+ln(e)^2)` 近似映射（下限 0.02） |
| base 质量 | `16.88 + U(-1, 2)` kg | `envs/mdp/dr.body_mass_inertia`：给 `base_Link_del` 加质量 |
| 各刚体质量/惯量 | 0.9–1.1 缩放 | 同上：所有 robot body 的 mass 和 principal inertia 乘同一个 per-body/环境 scale |
| base COM | x/y/z 各 ±0.02 m | `mdp.dr.body_com_offset`，事件 `base_com` |
| 腿部/轮子 Kp | 0.95–1.05 × 名义值 | `WheelLegPDActionCfg`：per-env/per-joint Kp scale |
| 腿部/轮子 Kd | 0.95–1.05 × 名义值 | 同上 |
| 电机力矩 scale | 0.95–1.05 × PD 输出 | 同上（在 clamp 前乘） |
| 默认关节姿态 | ±0.03 rad | 同上：写入 `entity.data.default_joint_pos`，reset 和 `joint_pos_rel` 都使用随机化后的默认位姿 |
| action delay | 0–10 ms（按物理步长取整） | 已实现 FIFO 延迟；默认关闭（与复旦 `randomize_action_delay=False` 相同） |
| push_robots | 复旦配置 `push_robots=False` | 未启用 |

SuperMimic 任务保持自己的 3 个 DR 事件（foot_friction / base_com / encoder_bias），
没有开启上面这些 PPO 专用随机化。

### 系统辨识（real2sim，`scripts/sysid.py`）

按复旦/华南虎的 real2sim 思路，新增了参数辨识工具：用真机架起后录的关节点轨迹 + 给定
motor torque，在 MuJoCo 里回放并拟合 `damping / frictionloss / armature / torque_scale`。

数据 npz（6 个主动关节顺序 `lf0, lf1, l_wheel, rf0, rf1, r_wheel`）：

- `torque` (T,6)：实际施加的电机力矩（Nm）
- `joint_pos` (T,6)、`joint_vel` (T,6)：主动关节角/角速度
- 可选 `time` (T,)（否则用 `--control-dt` 或 `dt*decimation`）
- 可选 `root_pos_w/root_quat_w/root_lin_vel_w/root_ang_vel_w`：给定时按真机 base 轨迹回放；
  不给时把 base 固定在初始姿态做关节台架辨识
- 可选 `--delay-steps`（按控制步延迟）、`--params`（要辨识的参数子集）

```bash
python scripts/sysid.py --synthetic --max-nfev 20        # 合成数据自检（已跑通）
python scripts/sysid.py --data real.npz --out resources/sysid/identified.json
```

自检结果（合成真值见脚本）：`damping` 和 `armature` 基本能估回，`frictionloss`
在光滑正弦激励下可辨识性偏弱（需要更丰富/含换向的轨迹）。没有真实数据前，
辨识输出只用于工具链和流程验证。

注意：MuJoCo 的 `geom_solref` 是接触柔顺参数而非 PhysX restitution 系数；
恢复系数映射是物理近似，不是逐位等价。

---

## 6. PPO 任务（含复旦 latent encoder）

`tasks/ppo/sequence_model.py` + `tasks/ppo/sequence_ppo.py` 移植了复旦
`ActorCriticSequence`：

| 部分 | 结构 / 行为 |
| --- | --- |
| encoder | 125-D history → Linear 128 → ELU → Linear 64 → ELU → latent 3 |
| actor | `[current obs 25, latent.detach() 3]` → 128-64-32 → 6 actions，ELU，std 0.5 |
| critic | `[privileged obs 41, latent.detach() 3]` → 256-128-64 → 1，ELU（encoder 与 actor 共享） |
| encoder loss | 单独 Adam（lr=1e-3），`MSE(latent[:, :3], critic_obs[:, :3])`；每 epoch 4 minibatches，梯度 clip 0.1；`critic_obs[:, :3]` 是 `base_lin_vel*2` |
| PPO | lr 1e-3 adaptive，KL 0.005，γ 0.99，λ 0.95，clip 0.2，epochs 5，minibatches 4，entropy 0.01 |
| runner | 48 steps/env/iter，max 5000 iter，save every 100，logger wandb |

实现说明：

- `SequencePPO` 在普通 PPO update 之后，用本次 rollout 的 observation buffer
  （`storage.observations`）再跑一遍 encoder 的监督更新；encoder 与 critic 共享同一份
  参数（在 `SequencePPO.__init__` 中绑定）。
- actor/critic 使用 `latent.detach()`，encoder 只由辅助 loss 训练，和复旦的
  `update_distribution` 里 `self.latent.detach()` + `extra_optimizer` 一致。
- ONNX 导出通过 `WheelLegOnPolicyRunner` 自定义 metadata（stock metadata 假定 action
  term 名为 `joint_pos`）；ONNX 输入为 `obs`(25) 和 `history`(5×25) 两个张量。
- 已验证 PPO 1 iter：actor 0/1 Linear in_features=125→128→64→3，actor 28→128→64→32→6，
  critic 44→256→128→64→1；日志 `Mean encoder loss: 0.1017`，exit 0，ONNX 正常导出。

---

### 当前 Actor 输入 / 输出 / 规模

- **输入（原始观测）**：history 组形状 `(Batch, 5, 25)`，按时间从旧到新、frame-major；
  展平后 125 维进入 encoder。当前帧是 `history[:, -1]`（25 维），也单独送给 actor。
  25 维组成：`base_ang_vel*0.25(3) + projected_gravity(3) + command(3)*[2,0.25,5] +
  4 条腿 joint_pos_rel(4) + 6 个主动关节 joint_vel*0.05(6) + 上一帧 action(6)`。
- **输出**：6 维原始动作（Gaussian 分布均值输出；训练时加可学习 std，初始 0.5），
  顺序 `[lf0_Joint, lf1_Joint, l_wheel_Joint, rf0_Joint, rf1_Joint, r_wheel_Joint]`。
  动作经 `WheelLegPDAction` 变成 6 个 motor 力矩：4 条腿位置 PD、2 个轮子速度 PD。
- **网络规模**：
  - encoder：`Linear(125,128) → ELU → Linear(128,64) → ELU → Linear(64,3)`（约 24.6k 参数）
  - actor MLP：输入 `28 = 25 当前帧 + 3 latent（detach）` → `Linear(28,128) → ELU →
    Linear(128,64) → ELU → Linear(64,32) → ELU → Linear(32,6)`（约 14.2k 参数）
  - 可学习动作 std：6 个参数
  - **Actor 总参数 ≈ 38.8k**（encoder 24,579 + actor 14,246 + std 6）
  - critic 单独 MLP：`44 = 41 privileged + 3 latent` → `256 → 128 → 64 → 1`（约 52.7k），
    encoder 与 actor 共享；actor+critic 唯一参数约 91.6k。
- **每步 infer 流程**：history(5×25) → encoder → latent(3)；`[current 25, latent.detach() 3]`
  → actor MLP → 6 个 action 均值（训练时采样，输出 6 维）。

## 7. SuperMimic 任务（`Supermimic-GenCoord-WheelLeg`）

`tasks/supermimic/env_cfg.py` 仿照 `supermimic/tasks/env_cfgs.py::gencoord_env_cfg`：

- 观测组：`actor`（sensor proprio，40 维）、`full_state`（41 维：root pos 3 +
  quat 4 + 14 joint pos + root lin vel 3 + root ang vel 3 + 14 joint vel）、
  `goal`（motion window + anchor rel pos/ori，370 维）
- 动作：同一 `WheelLegPDAction`（6 维）；action term 暴露 `scale` / `_offset`
  供 SuperMimic `extract_action_scale_offset` 使用
- `motion` 命令：`anchor_body_name=base_Link_del`，跟踪 bodies：
  `base_Link_del, lf0_Link, lf1_Link, l_wheel_Link, rf0_Link, rf1_Link, r_wheel_Link`
- 参考动作：`resources/motions/wheelleg_standing_100fps.npz`（14 个关节、
  100 Hz、恒定站立）——**占位**，用于跑通训练循环；正式训练需替换为 100 Hz
  的真实轮腿参考动作
- 保留 `foot_friction` / `base_com` / `encoder_bias` 三个 DR 事件
  → SimContext 18 维；去掉 self-collision reward 与 `ee_body_pos` 终止；
  joint_limit 权重 -2
- 环境步频 100 Hz（dt 0.005 × decimation 2），参考动作须同频率

冒烟实测：`State Dim: 41, Goal Dim: 370, Sim Context: 18,
Representation: gencoord (full=41, rep=38, pred=20)`。

---

## 7.1 connect 时间常数确认（MuJoCo 4.0.1）

源码 XML 的 `connect` 约束是 `solref="0.00005 1.0"`、`solimp="0.99995 0.9999 1e-5 0.5 2"`。
实测结论：**正时间常数的 `solref` 在 MuJoCo 里会被自动钳制到至少 `2 * timestep`**，
当前 `5e-5` 已经饱和，继续改小（1e-5、1e-6）对一步 qacc 完全无影响：

| timestep | 1e-5 与 0.5dt、dt、2dt | 首次出现差异的 solref |
| --- | --- | --- |
| 0.005 s | 全部相同 | 0.015 s |
| 0.002 s | 全部相同 | 0.006 s |
| 0.001 s | 全部相同 | 0.003 s |

所以在 dt=0.005 下有效的约束时间常数就是 0.01 s，**无法靠把 5e-5 写得更小来更硬**。
要让它真正更硬，需要：

1. 降低物理步长 dt（例如 dt=0.002、decimation=5 仍保持 100 Hz 策略），有效最小时间常数
   从 0.01 s 降到 0.004 s；或
2. 用负 `solref`（直接给 stiffness/damping，如 `-K -D`）并做稳定性验证；测试
   `-1e4/-1e3`、`-1e5/-1e3`、`-1e6/-1e3` 均未产生 NaN，但数值刚度大时仍有风险；
3. `solimp` 已经是 0.99995/0.9999，可调空间很小。

另外注意：原 XML 的前/后环 site 在默认姿态下有约 `0.01 m`（横向）几何偏移，connect
约束只能靠软约束拉扯（一步后约 0.01/0.0102 m），这与时间常数是否更硬是不同的问题；
高动态下建议优先降低 dt 并检查是否出现闭链换解。

## 8. 加载 checkpoint 手动控制（WSAD/JK）

新增：

- `scripts/play_ppo.py`：加载 checkpoint，提供手动 teleop 控制
- `scripts/docker_play_ppo.sh`：启动 Viser viewer 并映射 8080
- `docker-compose.yml` 新增 `play` service
- `WheelLegCommand` 新增 `manual_control`：手动模式下命令不会被 5 s 随机重采样

### 启动

```bash
cd /home/rl/mylan/wheellegged_supermimic_rl

# 默认自动选最新 run 的 model_*.pt
./scripts/docker_play_ppo.sh

# 明确指定 checkpoint
CHECKPOINT_FILE=logs/rsl_rl/wheelleg_plane/2026-12-16_04-58-08_wheelleg-ppo/model_4999.pt \
  ./scripts/docker_play_ppo.sh
```

浏览器打开：

```
http://127.0.0.1:8080
```

在页面左侧 **Keyboard Teleop** 面板里：

1. **先点击面板内区域让 iframe 获得键盘焦点**
2. 按住按键：

| 按键 | 命令 |
|---|---|
| `W` / `S` | 前进 / 后退：`vx = +0.5 / -0.5 m/s` |
| `A` / `D` | 左转 / 右转：`wz = +0.5 / -0.5 rad/s` |
| `J` / `K` | 降低 / 升高：`height -= / += 0.1 m/s`，范围 0.10–0.20 m |

松开按键后 `vx/wz` 回零；高度保留当前值。速度/高度变化率可在
`scripts/play_ppo.py --lin-vel --yaw-vel --height-rate` 调整。

实现方式：Viser 客户端没有原始键盘事件 API，`play_ppo.py` 通过 patch
websockets 的 HTTP handler，在同一 8080 端口增加 `/teleop`（键盘监听页面）
和 `/key`（按键状态上报）路由；Viser GUI 内嵌 iframe 加载它们。按键在 iframe
内，不会触发 Viser 相机自己的 WASD 移动。

其他选项：

- `PLAY_NUM_ENVS=1`：环境数
- `--no-terminations`：关闭终止条件（当前 compose 默认不传；可手动执行）
- `--viewer native`：需要本机有显示和 `pynput`，使用 MuJoCo 原生 viewer
- 手动控制时命令保持，reset 后不会重新随机采样

> 注意：根据训练日志，`model_4999.pt` 能站稳但速度/转向跟踪误差很大；
> 手动按 WASD 可能看到机器人响应不明显，这是策略质量问题，不是控制面板问题。
> `logs/` 里是全部训练 checkpoint，清理测试文件时不要整目录删除；重要模型建议另存备份。

## 9. 已知限制 / 后续

- 原闭链 XML 前后环接点有约 1 cm 横向偏移，`connect` 软约束吸收；高动态动作
  注意闭链稳定性/换解。
- 默认姿态 kp=20 空置会下沉/趴下（复旦也是从非稳态起训）；正式训练前建议标定
  稳定站姿/高度。
- SuperMimic 参考动作是恒定站立占位；真实运动跟踪需录 100 Hz 动作（含 8 个被动
  关节）。SuperMimic 的 world-model reward 是 motion-tracking reward；复旦的
  `[vx,wz,height]` 速度任务目前只在 PPO 任务里。
- 域随机化已按复旦 plane 配置移植（摩擦、恢复系数近似、base mass/inertia、COM、
  Kp/Kd、torque scale、default pose、action delay 可选；默认 action delay 关闭与复旦一致）。
  MuJoCo restitution 用 `geom_solref` 阻尼比近似，不等价于 PhysX restitution；还需
  real robot 数据做最终校准。
- 电机模型当前仅为一阶 lag（`tau=0.01s`）+ 5ms 纯延迟 + XML 力矩限幅；
  armature/tau/延迟是占位值，尚未用真机数据标定；电流/电压/反电动势/力矩-转速曲线尚未建模。
- latent-3 encoder、latent 共享 critic、encoder 辅助速度估计 loss 已移植（见第 6 节）；
  本仓库的 SuperMimic 任务仍使用自己的 proprio 观测，不经过该 encoder。
- 4 个额外执行器（loop1 张力气弹簧、l20/r20 虚拟关节）按要求删除，只保留前 6
  个 motor 作为真实执行器。
