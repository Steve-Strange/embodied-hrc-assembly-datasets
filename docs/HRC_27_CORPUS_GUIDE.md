# 开源人机与多人协作数据集精选语料库 (`hrc_collaboration_datasets`)

**构建时间**：2026-12-26（Phase IV · `p4-hrc-dataset-curator`）  
**本地根目录**：`<DATA_ROOT>/hrc_collaboration_datasets/`  
**磁盘占用（inode 去重实测）**：**`8.72 GB`（`8.12 GiB`）**，共 **`8,324`** 个文件（严格低于 `15 GB` 预算上限；零残留临时文件；严格遵守公开合规边界，零门禁绕过，零触碰私有公司目录）  
**统一探索性统计脚本与结构化清单**：
- 统一检查加载器：[`inspect_hrc_corpus.py`](hrc_collaboration_datasets/inspect_hrc_corpus.py)
- 100% 实测机器可读清单：[`manifest.json`](hrc_collaboration_datasets/manifest.json)

---

## 一、目录结构与已落盘数据全景（按四大类）

### A 类 · 多人协作与双人共操纵 (`A_multi_human_collaboration/`)

| 目录 | 来源与链接 | 实测占用 | 已落盘实测内容 | 完整包说明 / 合规门禁 |
|---|---|---:|---|---|
| `core4d/` | [HF `leolyliu/CORE4D`](https://huggingface.co/datasets/leolyliu/CORE4D) · [GitHub](https://github.com/leolyliu/CORE4D-Instructions) | 106.5 MB | **1,041** 段真实双人协同移物动作标签（`move1/2_obs*`, `pass1/2_obs3`, `join/leave`, `rot`, `raise`）、**57** 个 `.obj` 家具三维网格、内外参标定与官方代码库 | 完整版含 4D RGB-D 约 1.18 TB，单动作分片 8.0–34.2 GB，按预算仅落盘全量标注、网格与工具链 |
| `chi3d_tools/` | [IMAR CHI3D](https://ci3d.imar.ro/download) · [GitHub](https://github.com/sminchisescu-research/imar_vision_datasets_tools) | 42.6 MB | 官方可视化与解析工具链（53 文件） | **完整数据需官网注册登录（严格尊重门禁，未绕过）** |
| `hoi_m3/` | [HF `JuzeZhang/HOI-M3`](https://huggingface.co/datasets/JuzeZhang/HOI-M3) · [GitHub](https://github.com/Juzezhang/HOIM3_Toolbox) | 30.5 MB | 官方 `HOIM3_Toolbox`（100 个 Python 脚本）与仓库元数据 | 完整多视角视频约 5.85 TB（8,570 文件） |
| `harmony4d/` | [HF `Voxel51/Harmony4D`](https://huggingface.co/datasets/Voxel51/Harmony4D) · [GitHub](https://github.com/jyuntins/harmony4d) | 23.2 MB | **887** 条多视角样本索引（39 段近距多人序列：`grappling`/`mma`/`sword`/`ballroom`/`hugging`）与官方代码 | 完整视频分片 1.7–16.3 GB/段 |
| `mh2ho_sequential_handovers/` | [Zenodo `7895500`](https://zenodo.org/records/7895500) (Cornell IEEE Data Desc. 2025) | 7 KB | `ReadMe.txt` 与 **24 名受试者（12 对）** 完整人体测量表（身高 1.68±0.08 m、臂展 1.64±0.11 m、体重 67.33±18.70 kg、腰高 1.03±0.08 m） | 完整 1,440 次连续交接 RGB-D+120Hz MoCap 共 58.7 GB（单对 3.1–6.1 GB） |

### B 类 · 人机交接与物理共同搬运 (`B_hri_handover_comanipulation/`)

| 目录 | 来源与链接 | 实测占用 | 已落盘实测内容与核心物理指标 |
|---|---|---:|---|
| `kth_rpl_handovers/` | [GitHub `KTH-RPL/handovers_dataset`](https://github.com/KTH-RPL/handovers_dataset) (IEEE RO-MAN) | 2.66 GB（工作树 1.34 GB） | 稀疏检出 `Pair1`+`Pair2` 共 **24 个压缩集 / 1,349 次真实 120 Hz 交接** + 1 次展开样本，含 **3 套同步 6-DoF 力/力矩传感器（递方、接方、交互力旋量）+ 22 节上肢与指挥棒 MoCap**。实测三工况峰值交互力：正常 0.8 kg `5.57 N`（P95 `6.46 N`）、重物 1.8 kg `10.91 N`（P95 `12.26 N`）、**递方视觉受限 0.8 kg** P95 升至 `6.85 N`、交互力矩升至 `0.248 Nm` 且双方峰值握力同步下降 7.4%–12.3% |
| `comfi_industrial_hrc/` | [Zenodo `18163808`](https://zenodo.org/records/18163808) (COMFI) | 1.31 GB | `metadata.zip`（**18 个按人体比例缩放的 URDF**）+ `forces.zip`（**720 个 Sensix 3×6-DoF 力/力矩 CSV**，未压缩 2.71 GB，覆盖 `RobotWelding`/`RobotPolishing`/`Screwing`/`Lifting` 等 20 项工业任务；工作台 Sensix_1 均力 `50.93 N`/P95 `87.91 N`，测力台 `|Fz|` P95 `725.64 N`）+ `robot.zip`（**54 个 Franka Panda 7-DoF 关节位置/速度/力矩 CSV**，其中 36 个时间对齐，关节力矩 L2 均值 `37.48 Nm`/P95 `50.75 Nm`） |
| `kuka_lwr_collision_vs_contact/` | [Zenodo `6461868`](https://zenodo.org/records/6461868) (KUKA LWR4+) | 792.5 MB | 1 kHz 外部关节力矩传感器（每窗 1,024 采样 = 1.024 s），配对下载 **6,960 段意外碰撞 (`cls`)** 与 **7,583 段人手主动接触 (`ctc`)**（关节 1/2/4）。实测关键物理规律：**主动接触峰值力矩反而高于意外碰撞**（如 J2：`6.82` vs `3.90 Nm`），但**意外碰撞的力矩变化率 `max|dτ/dt|` 是主动接触的 2.1–2.5 倍**（J2：`1,242.6` vs `492.1 Nm/s`，P95 `2,547.4` vs `1,131.6 Nm/s`） |
| `dynamic_handover_dataset/` | [GitHub `hyeonseong-kim98/dynamic_handover_dataset`](https://github.com/hyeonseong-kim98/dynamic_handover_dataset) (ICRA) | 642.6 MB | **1,000 个 `.pkl` 动态交接序列**（900 常规 + 100 变体，共 **129,926 帧**，双方各 34 关节 3D 骨架 + 物体 6D 位姿 + MuJoCo XML）。实测双人最小质心距均值 `0.889 m`（P05 `0.710 m`），最小关节间净距均值 `0.065 m`（P05 `0.017 m`） |
| `force_dataset_3dv/` | [GitHub `xz6014/FORCE_dataset`](https://github.com/xz6014/FORCE_dataset) (3DV) | 583.7 MB | **398 个 `.npz` 序列**（共 **467,378 帧** 156 维 SMPL-H 全身+手部姿态与物体 6D 轨迹），覆盖 7 档阻力负载（0–30 kg）、双手(`B`=360)/左手(`L`=107)/右手(`R`=72)与成败标注，平均物体移动路径长 `4.879 m` |
| `cini_scirobotics2021_signal_timing/` | [Zenodo `5235712`](https://zenodo.org/records/5235712) (*Science Robotics* 2021, DOI: `10.1126/scirobotics.abg1308`) | 386.9 MB | 人机协同操作信号时序实验数据：`FB_timing_result.mat`（11×204 汇总矩阵）、`WS_vars.mat`（17 名受试者实验索引）、`hr_feedback_code_v1.0.0.zip` 与受试者完整 HDF5 `.mat` 原始记录 `Sbj_4.mat`（385.8 MB） |
| `birl_ipromp_handover/` | [GitHub `birlrobotics/birl_ipromp_data`](https://github.com/birlrobotics/birl_ipromp_data) | 325.6 MB | **322 次 Baxter 人机交接试验**（322 CSV + 322 ROS bag，共 **41,983 行 × 335 列**），包含 **8 通道人体表面肌电（EMG）**、IMU 与机械臂状态 |
| `handover_sim/` | [GitHub `NVlabs/handover-sim`](https://github.com/NVlabs/handover-sim) (NVIDIA RA-L) | 56.5 MB | 官方人到机（H2R）仿真交接基准框架（MANO + PyBullet） |
| `phri_force_myography/` | [Zenodo `6632020`](https://zenodo.org/records/6632020) | 47.9 MB | 完整 **346 个 CSV 试验（184,333 行）**：双轴滑台（306 次）与 KUKA 机械臂（40 次）下的 1D/2D/3D 人机交互力肌描记（FMG）与交互力数据 |
| `hrc_robot_errors_hrv/` | [Zenodo `24245472`](https://zenodo.org/records/24245472) | 377 KB | 完整机器人在人机协作中犯错对人类心率变异性（HRV）与主观问卷影响数据与统计脚本 |
| `mobile_comanipulation/` | [Zenodo `5163197`](https://zenodo.org/records/5163197) | 166 KB | 完整 20 组移动共搬运 CSV（7,503 行，注意原始 CSV 用分号分隔、欧式逗号小数；轨迹偏离均值 `0.1391`、P95 `0.3258`） |
| `soft_material_comanipulation/` | [Zenodo `6380409`](https://zenodo.org/records/6380409) | 87 KB | 柔性物体人机共搬运 3 组 CSV 控制与位姿误差轨迹（1,344 行） |

### C 类 · 多人多机共享空间与社会导航 (`C_shared_space_social_proxemics/`)

| 目录 | 来源与链接 | 实测占用 | 已落盘实测内容与核心社会物理指标 |
|---|---|---:|---|
| `thor_magni_v1_1/` | [Zenodo `10554472`](https://zenodo.org/records/10554472) (THÖR-MAGNI v1.1) | 1.11 GB（未压缩 4.77 GB） | **全部 52 场室内多场景 100 Hz Qualisys MoCap CSV**（`Scenario 1–5` 共 **1,266,060 帧 = 3.52 小时**）+ **104 个原始 Tobii/Pupil 眼动 TSV**（共 **5,061,439 眼动帧**）+ 语义地图与目标点表。**52/52 场均有 `DARKO_Robot` 共在**。实测分角色步速：单人搬箱/桶 `1.224–1.239 m/s`、独行者 `0.927 m/s`、**双人抬大件 Leader/Follower 降至 `0.758 / 0.760 m/s`**、人机直接交互者降至 `0.653 m/s`；实测 **人–机最小净距均值 `0.970 m`（P05 `0.504 m`，全局最近 `0.203 m`）**，比人–人最小净距（`0.678 m`，P05 `0.323 m`）多出 **+29.2 cm** |
| `thor_eyetracking/` | [Zenodo `3460326`](https://zenodo.org/records/3460326) (原版 THÖR) | 135.2 MB | 4 组同步 Qualisys + Tobii 眼动与多人轨迹 `.mat` 文件 |
| `thor_magni_tools/` | [GitHub `tmralmeida/thor-magni-tools`](https://github.com/tmralmeida/thor-magni-tools) | 124.9 MB | 官方 THÖR-MAGNI 解析、过滤与可视化 Python 工具链 |
| `musohu_toolkit/` | [GitHub `RobotiXX/MuSoHu-data-collection`](https://github.com/RobotiXX/MuSoHu-data-collection) | 81.1 MB | 多模态社会导航数据采集与 ROS 解析工具 |
| `scand_subset/` | [HF `franciszzj/SCAND`](https://huggingface.co/datasets/franciszzj/SCAND) · DOI `10.18738/T8/0PRYRH` | 33.8 MB | 官方下载脚本、SCAND v2 文档、传感器图示与 2 段 Jackal 校园社会导航实拍视频 |

### D 类 · 人类手持力-触觉示教与多模态操作 (`D_force_tactile_h2r_demos/`)

| 目录 | 来源与链接 | 实测占用 | 已落盘实测内容与上游数据质量发现 |
|---|---|---:|---|
| `freetacman/` | [HF `OpenDriveLab/FreeTacMan`](https://huggingface.co/datasets/OpenDriveLab/FreeTacMan) · [GitHub](https://github.com/OpenDriveLab/FreeTacMan) (ICRA 2026) | 94.2 MB | 官方代码库 + **10 项核心精细/脆件/装配任务 × 40 条 = 400 条人类手持视触觉示教 CSV（共 123,600 帧）** + 18 段多视角/触觉 MP4 视频。**实测捕获关键上游陷阱**：`FragileCup` 的位置与夹爪开度单位为**米 (`m`)**，其余 9 项任务为**毫米 (`mm`)**，直接混合会产生 1,000× 尺度爆炸；归一化后人类脆件速度（`UnscrewLightBulb` `0.037 m/s`、`TransferEgg` `0.052 m/s`、`FragileCup` `0.062 m/s`）显著慢于刚性装配（`0.086–0.107 m/s`） |
| `agibot_world_code/` | [GitHub `OpenDriveLab/AgiBot-World`](https://github.com/OpenDriveLab/AgiBot-World) | 69.5 MB | 官方 LeRobot 转换工具与数据规范（HF `agibot-world/AgiBotWorld-Alpha/Beta` 为 `gated=auto`，严格遵守门禁未绕过） |
| `rh20t_api/` | [GitHub `rh20t/rh20t_api`](https://github.com/rh20t/rh20t_api) | 45.9 MB | 官方 147 任务 RGB-D + F/T + 触觉 + 音频数据 API 与物体三维模型 |
| `foar_code/` | [GitHub `Alan-Heoooh/FoAR`](https://github.com/Alan-Heoooh/FoAR) | 10.1 MB | 力感知反应策略（FoAR）官方代码与数据读取规范 |
| `manipforce/` | [HF `real-stanford/manipforce`](https://huggingface.co/datasets/real-stanford/manipforce) · [GitHub](https://github.com/gist-ailab/ManipForce) (ICRA 2026) | 1.6 MB | 官方代码与 HF Zarr 结构说明（远端 6 个单任务压缩包各 21.6–46.9 GB，超出本轮 15 GB 总控上限，故未整包拉取） |

---

## 二、快速复现统计与数据读取

重新运行全量实测 EDA（纯 CPU，约 52 秒，同时盘点 `<DATA_ROOT>/cad_datasets/assembly_benchmarks/` 96 个本地集 + `SMPLX` + 本目录全部 27 项新语料）：

```bash
CUDA_VISIBLE_DEVICES="" python3 \
  <DATA_ROOT>/hrc_collaboration_datasets/inspect_hrc_corpus.py
```

### 典型 Python 直接读取示例（免二次解压占用磁盘）

```python
import io, zipfile, pandas as pd

# 1. 直接流式读取 THÖR-MAGNI 100 Hz 多人 + 移动机器人 + 眼动 CSV
with zipfile.ZipFile("<DATA_ROOT>/hrc_collaboration_datasets/C_shared_space_social_proxemics/thor_magni_v1_1/THOR_MAGNI.zip") as zf:
    raw = zf.read("THOR_MAGNI/CSVs_Scenarios/Scenario_2/THOR-Magni_130522_SC2_R2.csv")
    df_thor = pd.read_csv(io.BytesIO(raw), skiprows=16, low_memory=False)

# 2. 直接读取 KUKA LWR4+ 1 kHz 意外碰撞 vs 人手主动接触关节力矩矩阵 (N x 1024)
cls_j2 = pd.read_csv("<DATA_ROOT>/hrc_collaboration_datasets/B_hri_handover_comanipulation/kuka_lwr_collision_vs_contact/cls-joint-2.csv", header=None).values
ctc_j2 = pd.read_csv("<DATA_ROOT>/hrc_collaboration_datasets/B_hri_handover_comanipulation/kuka_lwr_collision_vs_contact/ctc-joint-2.csv", header=None).values

# 3. 读取 FreeTacMan 轨迹并自动归一化米/毫米单位
df_ft = pd.read_csv("<DATA_ROOT>/hrc_collaboration_datasets/D_force_tactile_h2r_demos/freetacman/hf_subset/TransferEgg/TransferEgg_100_traj.csv")
scale_to_m = 0.001 if df_ft["gripper_distance"].median() > 1.0 else 1.0
tcp_xyz_m = df_ft[["TCP_pos_x", "TCP_pos_y", "TCP_pos_z"]].values * scale_to_m
```

---

## 三、受限门禁与超大远端数据源登记表（严格合规）

以下公开科研项目因需要官网注册登录、HuggingFace 协议授权（`gated=auto/manual`）或单包体积远超 `15 GB` 预算，本轮严格遵守访问边界，**未绕过任何门禁**，仅登记官方入口供后续人工按需申请：

1. **CHI3D（完整 MoCap/RGB）**：<https://ci3d.imar.ro/download>（需注册登录；工具链已落盘 `A_multi_human_collaboration/chi3d_tools/`）
2. **EgoHumans（约 550 GB）**：<https://github.com/rawalkhirodkar/egohumans>（Google Drive 超大体积）
3. **Travor278/whoego-realdata**：<https://huggingface.co/datasets/Travor278/whoego-realdata>（HF `gated=manual`）
4. **Hoi!（ETHZ, arXiv:2512.04884，381 铰接物体 × 4 形态含 DIGIT 触觉+力夹爪）**：<https://hoi-dataset.ethz.ch/>
5. **RoboMIND（100k+ 轨迹）**：<https://huggingface.co/datasets/x-humanoid-robomind/RoboMIND>（HF `gated=auto`）
6. **AgiBot-World Alpha/Beta**：<https://huggingface.co/agibot-world>（HF `gated=auto`；官方代码已落盘 `D_force_tactile_h2r_demos/agibot_world_code/`）
7. **ManipForce（6 项 Zarr 压缩包共 226 GB）**：<https://huggingface.co/datasets/real-stanford/manipforce>（单包 21.6–46.9 GB；代码与格式说明已落盘 `D_force_tactile_h2r_demos/manipforce/`）
8. **CORE4D-Real 完整 4D 视频与动作（1.18 TB）**：<https://huggingface.co/datasets/leolyliu/CORE4D>（已落盘全量 1,041 动作标签、57 个 `.obj` 网格与工具链）
9. **MH2HO 完整 12 对 RGB-D+MoCap（58.7 GB）**：<https://zenodo.org/records/7895500>（已落盘 `ReadMe.txt` 与 24 人人体测量表）
