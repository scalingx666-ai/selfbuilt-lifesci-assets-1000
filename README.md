# 自建生命科学实验室仿真数据集 v2（多仪器 × 多机器人 × 多场景）

这是完全自建的生命科学实验室机器人仿真数据集，场景、机器人、轨迹、视频全部由本地代码生成。

本数据集的核心特点是**真实多样性**：

- **727 个不同的程序化仪器资产**：来自 `lab_instruments_dataset`，覆盖 40 种 archetype（离心机、PCR 仪、显微镜、质谱、通风柜、analyzer、console、handheld 等），每条 episode 用不同的主仪器。
- **5 种不同机器人形态**：6-DOF、5-DOF、7-DOF 关节臂、SCARA（4-DOF）、龙门 XY（gantry），具有不同运动学、颜色、基座位置。
- **每条 episode 独立随机组合**：主仪器 + 2 个背景仪器 + 机器人形态 + 配色 + 摆放位姿 + 随机外部相机 + 固定近景相机。

仓库含两套轨迹：**`data/`（IK 参考轨迹，v2）** 与 **`data_hybrid/`（物理 rollout，hybrid）**，二者共享同一套场景生成与资产库。

## 数据规模

| 项目 | 数值 |
|---|---|
| Episodes | 1000（每套各 1000） |
| 唯一仪器资产 | 725（本次实际覆盖，资产库共 727） |
| 唯一 archetype | 40 |
| 机器人形态 | 5（arm_6dof / gantry_xy / arm_5dof / arm_7dof / arm_scara） |
| 每 episode 帧数 | v2: 116；hybrid: 65（物理步 200Hz，记录 20Hz） |
| 分辨率 | 224×224 |
| 相机 | 双目（world_cam + wrist_cam） |
| FPS | 20 |
| Action 维度 | 9（最多 7 关节 + 2 夹爪，不足补零） |

说明：资产库只有 727 个资产，本次实际覆盖 725 个唯一主仪器（前 725 条各不相同），后 275 条复用部分资产，但机器人形态、背景仪器、场景布局、相机、动作轨迹均不同，1000 条轨迹哈希全部唯一，零重复。

## 轨迹生成方法

### v2：IK 参考轨迹（`data/`）

轨迹来自**运动规划**，不是物理 rollout：

1. 对每条 episode 的随机场景，用阻尼最小二乘逆运动学（damped-LS IK + 多起点随机重启）求解末端执行器到达操作点的关节角。
2. 生成 6 个关键帧：接近源点 → 抓取 → 抬起 → 接近目标点 → 放置 → 退避。
3. 用 5 阶 smoothstep 在关节空间平滑插值，得到 116 帧关节轨迹，末端速度和加速度在关键点为零。
4. 夹爪用两个 slide 关节控制开合。

数值 IK 支持 hinge 和 slide 关节，适配 4～7 自由度的不同机器人。

### hybrid：物理 rollout（`data_hybrid/`）

`data_hybrid/` 是在同一套随机场景上做的**真实物理仿真**版本，因果链完整：

- `action` = 发送给位置伺服控制器的指令（策略的输出）。
- `state` = 物理积分之后的关节构型（受重力、接触、摩擦影响）。
- 试管是**自由刚体**，从不被瞬移，只有被夹爪真正夹住时才会移动；因此**打滑与抓取失败是真实存在且可见的**。
- 每条 episode 记录 `obj_travel`（试管位移）、`obj_lift`（抬起高度）、`grasp_success`（lift>6mm 且 travel>4cm）。1000 条中 162 条满足该严格判据，51% 的 episode 试管位移超过 4cm——这是真实物理的分布，不是脚本轨迹。
- 物理步长 2ms，伺服 200Hz，记录帧 20Hz；视频由记录到的物理状态渲染（world.mp4 / wrist.mp4）。

## 数据结构

```
data/                      # v2：IK 参考轨迹
  episodes.jsonl           # 每条 episode 的元数据
  ep_000001/
    meta.json              # 资产、机器人、场景、相机、IK 误差等
    traj.npy               # (116, 9) float32 关节轨迹
    world.mp4              # 外部相机视频
    wrist.mp4              # 近景相机视频
  ...
lerobot_v2_1000/           # LeRobot v3 格式（可直接训练）

data_hybrid/               # hybrid：物理 rollout
  episodes.jsonl
  hy_000001/
    meta.json              # 资产/机器人/场景/相机/物理诊断/grasp_success
    action.npy             # (T, 9) 伺服指令
    state.npy              # (T, 9) 物理积分后的关节状态
    obj_qpos.npy           # (T, 7) 试管自由刚体位姿
    world.mp4
    wrist.mp4
  ...
lerobot_hybrid_1000/       # LeRobot v3 格式（action=指令, state=物理状态）
```

## 复现

```bash
PY=/Users/max/codebase/rsi/_mujoco_lab/bin/python
# hybrid：物理 rollout（当前 generate.py / export_lerobot.py 默认路径）
$PY generate.py --num 1000 --output data_hybrid
$PY export_lerobot.py --raw-dir data_hybrid --output-dir lerobot_hybrid_1000
$PY verify_dataset.py data_hybrid
# v2：IK 参考轨迹（用 git 历史中的早期版本生成器）
git show dd6246c:generate.py > generate_v2.py
git show dd6246c:export_lerobot.py > export_lerobot_v2.py
$PY generate_v2.py --num 1000 --output data
$PY export_lerobot_v2.py --raw-dir data --output-dir lerobot_v2_1000
```

依赖：mujoco、numpy、imageio、av、lerobot、scipy。

## 来源与许可

仪器资产来自用户提供的 `lab_instruments_dataset`（727 个程序化生成的 MuJoCo 资产）。机器人、场景组装、运动规划、物理仿真、导出代码均为自建。

合成刚体仿真数据：不建模湿实验化学、液体、污染或检测读数。
