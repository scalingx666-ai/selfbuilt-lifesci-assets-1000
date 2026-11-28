# 自建生命科学实验室仿真数据集 v3（物理可信的抓放操作）

这是完全自建的生命科学实验室机器人仿真数据集。场景、机器人、轨迹、视频全部由本地代码生成，
并且 **v3 全部经过物理仿真与逐帧视觉抽检**：机器人不会穿过仪器，夹爪是真实接触夹持，
每个动作都对应真实的物理积分。

> v2 / v2-hybrid 的轨迹是"运动学拼接"（IK 参考轨迹）或早期物理版本，存在机械臂穿过仪器、
> 夹爪穿过试管等问题，**已弃用**，仅作为历史版本保留在仓库中。请使用 v3。

## v3 解决了什么

| 问题 | v3 的做法 |
|---|---|
| 机械臂穿过仪器 | 腕部加真实横向偏置；IK 姿态打分偏好"前臂抬起"；规划路径对每个仪器做真实距离校验，并加解析式 AABB 相交门禁 |
| 夹爪穿过试管 | 手指几何留 26mm 张口（管径 36mm），靠接触求解器产生夹持力；接触深度 ≤0.5mm |
| 试管被撞飞 | 张爪状态下手指必须与试管保持 12mm 距离；下降路径不允许任何连杆进入试管邻域 |
| 仪器互相穿插 / 下沉 / 悬空 | 布局用圆打包求解器保证互不重叠；资产真实包围盒缓存保证精确落地 |
| 仪器悬空或沉入台面 | 用 725 个资产的真实几何缓存（`geom_cache.json`）计算最低点，精确坐在台面上 |
| 画面里动作像"假动画" | 目标物放大到可辨识（36mm 直径）、相机构图收紧到作业区、开启阴影 |
| 抓取"假成功" | 成功判据 = 手指真实接触 + 抬起 >6mm + 位移 >4cm；未成功的 episode 直接拒收 |

## 数据规模

| 项目 | 数值 |
|---|---|
| Episodes | 1000（全部为成功抓放） |
| 唯一仪器资产 | 725（40 种 archetype） |
| 机器人形态 | 5（arm_6dof / arm_5dof / arm_7dof / arm_scara / gantry_xy） |
| 每 episode 帧数 | 65（物理 200Hz，记录 20Hz） |
| 分辨率 | 224×224 |
| 相机 | 双目（world_cam 全景 + wrist_cam 近景） |
| Action 维度 | 9（最多 7 关节 + 2 夹爪，不足补零） |
| 目标物 | 36mm 直径 × 70mm 高的样品管（自由刚体） |

## 数据语义

- `action` = 发送给位置伺服控制器的指令（策略输出）。
- `state` = 物理积分之后的关节构型（受重力、接触、摩擦影响）。
- `obj_qpos` = 试管自由刚体的 7 维位姿（位置 + 四元数）。
- 试管**从不被瞬移**：只有被夹爪真正夹住才会移动，打滑与失败是真实可见的（失败样本已被质检拒收）。

## 数据结构

```
data_v3/
  episodes.jsonl            # 每条 episode 的元数据
  v3_000001/
    meta.json               # 资产/机器人/场景/相机/物理诊断/净空
    action.npy              # (65, 9) float32 伺服指令
    state.npy               # (65, 9) float32 物理状态
    obj_qpos.npy            # (65, 7) float32 试管位姿
    world.mp4               # 全景相机
    wrist.mp4               # 近景相机
  ...
lerobot_v3_1000/            # LeRobot v3 格式（可直接训练）
```

## 复现

```bash
PY=/Users/max/codebase/rsi/_mujoco_lab/bin/python
$PY build_geom_cache.py                 # 资产几何缓存（已内置于 lab_instruments_dataset）
$PY generate.py --num 1000 --output data_v3
$PY verify_dataset.py data_v3
$PY export_lerobot.py --raw-dir data_v3 --output-dir lerobot_v3_1000
# 视觉抽检拼图
$PY qa_montage.py data_v3 qa_world.png --n 12 --cols 4
```

依赖：mujoco、numpy、imageio、av、lerobot、scipy、Pillow。

## 来源与许可

仪器资产来自用户提供的 `lab_instruments_dataset`（725 个程序化生成的 MuJoCo 资产）。
机器人、场景组装、运动规划、物理仿真、质检与导出代码均为自建。

合成刚体仿真数据：不建模湿实验化学、液体、污染或检测读数。
