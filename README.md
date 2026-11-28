# 自建生命科学实验室仿真数据集 v2（多仪器 × 多机器人 × 多场景）

这是完全自建的生命科学实验室机器人仿真数据集。**不使用 AutoBio / mjlab / meshplane 插件**，场景、机器人、轨迹、视频全部由本地代码生成。

相比 v1（单一 6-DOF 机器人 + 9 种手写器材），v2 的核心改进是**真实多样性**：

- **727 个不同的程序化仪器资产**：来自 `lab_instruments_dataset`，覆盖 40 种 archetype（离心机、PCR 仪、显微镜、质谱、通风柜、analyzer、console、handheld 等），每条 episode 用不同的主仪器。
- **5 种不同机器人形态**：6-DOF、5-DOF、7-DOF 关节臂、SCARA（4-DOF）、龙门 XY（gantry），具有不同运动学、颜色、基座位置。
- **每条 episode 独立随机组合**：主仪器 + 2 个背景仪器 + 机器人形态 + 配色 + 摆放位姿 + 随机外部相机 + 固定近景相机。

## 数据规模

| 项目 | 数值 |
|---|---|
| Episodes | 1000 |
| 唯一仪器资产 | 725（本次实际覆盖，资产库共 727） |
| 唯一 archetype | 40 |
| 机器人形态 | 5（arm_6dof 306 / gantry_xy 200 / arm_5dof 200 / arm_7dof 200 / arm_scara 94） |
| 每 episode 帧数 | 116 |
| 分辨率 | 224×224 |
| 相机 | 双目（world_cam + wrist_cam） |
| FPS | 20 |
| Action 维度 | 9（最多 7 关节 + 2 夹爪，不足补零） |

说明：资产库只有 727 个资产，本次实际覆盖 725 个唯一主仪器（前 725 条各不相同），后 275 条复用部分资产，但机器人形态、背景仪器、场景布局、相机、动作轨迹均不同，1000 条轨迹哈希全部唯一，零重复。

## 轨迹生成方法

轨迹来自**运动规划**，不是物理 rollout：

1. 对每条 episode 的随机场景，用阻尼最小二乘逆运动学（damped-LS IK + 多起点随机重启）求解末端执行器到达操作点的关节角。
2. 生成 6 个关键帧：接近源点 → 抓取 → 抬起 → 接近目标点 → 放置 → 退避。
3. 用 5 阶 smoothstep 在关节空间平滑插值，得到 116 帧关节轨迹，末端速度和加速度在关键点为零。
4. 夹爪用两个 slide 关节控制开合。

数值 IK 支持 hinge 和 slide 关节，适配 4～7 自由度的不同机器人。

## 数据结构

```
data/
  episodes.jsonl          # 每条 episode 的元数据
  ep_000001/
    meta.json             # 资产、机器人、场景、相机、IK 误差等
    traj.npy              # (116, 9) float32 关节轨迹
    world.mp4             # 外部相机视频
    wrist.mp4             # 近景相机视频
  ...
lerobot_v2_1000/          # LeRobot v3 格式（可直接训练）
```

## 复现

```bash
PY=/Users/max/codebase/rsi/_mujoco_lab/bin/python
$PY generate.py --num 1000 --output data
$PY verify_dataset.py data
$PY export_lerobot.py --raw-dir data --output-dir lerobot_v2_1000
```

依赖：mujoco、numpy、imageio、av、lerobot、scipy。

## 来源与许可

仪器资产来自用户提供的 `lab_instruments_dataset`（727 个程序化生成的 MuJoCo 资产）。机器人、场景组装、运动规划、导出代码均为自建。
