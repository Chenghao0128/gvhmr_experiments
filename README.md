# GVHMR Experiments for Two-Person HHI Reconstruction

面向 Human-Human Interaction（HHI）的双人视频动作重建实验仓库。项目以 [GVHMR](https://github.com/zju3dv/GVHMR) 为第一阶段基线，研究真实双人交互视频中的身份稳定、遮挡恢复、共享空间、共同地面、接触关系与可审计交付。

> 本仓库不是 GVHMR 官方实现，也不包含原视频、人体模型、预训练权重或大体积重建结果。它保存我们从部署、批处理、失败诊断到 Girlhug V08 交付所形成的实验代码和方法记录。

![Girlhug V08 metrics](assets/figures/girlhug_v08_metrics.svg)

## 2026-12-16 · GEM-X 双人重建与 GVHMR 对照

[阶段报告与匿名汇总](experiments/gem_x/20261216/README.md) 记录单人部署、五组双人回放，以及新队列首两条的运行验证。完整批次结论待复核。

## 2026-12-13 · P01 / AT007 最新交接

**AT007 跟踪层限定范围收尾；P01 人工核验承接已有局部修复及新样本迁移证据，自动承接仍未通过开发集，未冻结。** [本轮交接](docs/history/phase2_p01/experiments/at007_closeout_20261213/HANDOFF.md) · [结论与周报](docs/history/phase2_p01/experiments/at007_closeout_20261213/RESULTS_AND_WEEKLY_REPORT.md) · [019/024/039真实重建核验](docs/history/phase2_p01/experiments/at007_closeout_20261213/transfer/review/P01_transfer_visual_review.md)。

同输入实验后沿用 T2_conf01 ByteTrack 缓存；buffer60 与本轮 Deep OC-SORT 未达采纳门槛。人工承接改善 girlwalkchat、008 部分后段；新 019 抽查纠正男女身份，024 三维收益有限，039 输入/预测不变。新迁移111项交付哈希通过、18视频各600帧，视觉仅35个INCAM时间点抽查；019/039 static为SimpleVO失败回退，不评价真实相机运动或GLOBAL正确性。视频、权重、PT及完整检测缓存不入库，参见交接的外部证据位置。

以下日期更早的接续描述为历史记录，当前P01状态以上述入口为准；其他问题与部署状态不由本轮擅自更新。

## 2026-12-09 · 第二阶段 P01 当前接续点

**最新验收：AT004-S02已通过限定范围验收，AT004视觉证据阶段收尾；002接受为P01相对稳定对照，尚未确认真实Track ID真人间错误关联，根因待查；AT005未启动。** [S02结果与验收](docs/history/phase2_p01/tasks/AT004-S02/REVIEW.md) · [最新接续节点003](docs/history/phase2_p01/HHI-Phase2-Handoff-003.md)。

以下保留此前节点002的历史归档说明，具体研究状态以上述最新验收及任务总表为准：

[HHI-Phase2-Handoff-002 节点交接](docs/history/phase2_p01/README.md)记录问题驱动研究、AT001–AT004-S01 历史及证据边界。AT001–AT003 已验收，AT004 已完成，AT004-S01 有条件通过；[AT004-S02 完整七段任务卡](docs/history/phase2_p01/AT004-S02-TASK-CARD.md)已设计、尚未验收。下一项为 S02；AT005–AT009 未启动，依次为机制溯源、原因验证、论文与模块调研、最小替换和多样本验证。

当前已确认轨迹碎片化、固定 A/B 绑定的观测覆盖缺陷等现象，尚无已确认的真实身份错误关联／交换案例；002 仍是局部核验的正常对照候选。详见[证据路径与矩阵](docs/history/phase2_p01/EVIDENCE_INDEX.md)、[原子任务卡规范](docs/history/phase2_p01/TASK_CARD_STANDARD.md)和[去重记录](docs/history/phase2_p01/DEDUPLICATION.json)。本次仅归档研究文档，不修改代码、不上传视频或权重、不执行 S02。

[逐项实验任务卡／结果总表](docs/history/phase2_p01/TASK_INDEX.md)：已补存 AT001、AT002 原卡和回传结果；后续用户提供的任务卡、结果及明确验收意见按[归档约定](docs/history/phase2_p01/ARCHIVING_POLICY.md)保存本地 Markdown 并提交推送。

## 前阶段结论

- 已在 RTX 3090 上跑通 GVHMR 官方示例、自有视频和双人批处理。
- 首批 13 条视频中，7 条移动相机流程完成；6 条在 SimpleVO 两视图求解处失败，静态相机重试均完成。
- 已确认两条独立 `smpl_params_global` 不能直接代表可靠的双人共同世界坐标。
- 已建立四类逐帧质量通道：跟踪来源、ViTPose 逐关节置信度、双人框 IoU、逐关节重投影误差。
- Girlhug V08 已形成可交给下游 Kimodo 的候选交付：朝向跳变显著降低，共享候选地面建立，质量 Mask 可由下游按人物、关节和时间筛选。
- 当前结果仍不是外部标定的绝对世界坐标，也没有完全解决遮挡真实性、身体接触和所有支撑面问题。

## 总体 Pipeline

```mermaid
flowchart TD
    A[互联网双人视频] --> B[帧率/尺寸标准化与切镜]
    B --> C[双人检测、跟踪与身份轨迹]
    C --> D[分别运行 GVHMR]
    D --> E[四类质量通道]
    E --> F{异常分类}
    F -->|跟踪/身份| G[修复轨迹或坏观测重推理]
    F -->|Root 跳变| H[局部时序候选]
    F -->|共享空间| I[同步 incam + 同一地面变换]
    F -->|局部接触| J[受限姿态候选]
    G --> K[数值门槛、视觉复核与回退]
    H --> K
    I --> K
    J --> K
    K --> L[标准化 Part B 交付]
```

## 为什么不能直接合并两条 global

最初实现将 A/B 两次独立 GVHMR 推理的 global 结果分别按首帧 incam 对齐后放入同一场景。这只能用于初步显示，不能证明两个人共享相机、地面、深度或接触关系。

当前采用的约定是：

```text
同步 A/B incam 预测
→ 对两人应用完全相同的 camera-to-ground 刚体变换
→ shared candidate-ground frame（Y-up，地面 Y=0）
```

```math
p_{world}=p_{camera}R_{row}-offset
```

该变换保持 incam 中已有的双人相对位置，但候选地面来自重建脚部拟合，不等同于外部标定的真实世界。

## 典型失败案例

| 案例 | 现象 | 主要经验 |
|---|---|---|
| BB7067 | 长遮挡后轨迹覆盖不足，人物穿模和身份跳转 | 不能把所有问题归因于检测器；需要轨迹来源、缺口和身份审计 |
| Wedding Embrace | 约 10.5 秒出现局部网格和手臂异常 | 按 bbox → 2D keypoints → 3D motion 逐层定位首个错误 |
| HandholdWalk | incam 尚可，但独立 global 中牵手关系逐渐分离 | 展示取景与三维相对关系必须分开评估 |
| Girlhug | 遮挡后米色裙人物朝向跳转、地面悬空、接触错位 | 坏观测屏蔽、受限局部优化、共享候选地面和逐帧质量接口可以组合使用 |

<p align="center">
  <img src="assets/figures/bb7067_identity_switch.jpg" width="48%" alt="BB7067 identity switch">
  <img src="assets/figures/embrace_layer_diagnosis.jpg" width="48%" alt="Embrace layered diagnosis">
</p>
<p align="center">
  <img src="assets/figures/handholdwalk_global_drift.jpg" width="48%" alt="HandholdWalk global drift">
  <img src="assets/figures/girlhug_baseline_contact_sheet.jpg" width="48%" alt="Girlhug baseline contact sheet">
</p>

## Girlhug V08：已验证到什么程度

| 指标 | 优化前 | V08 | 结果 |
|---|---:|---:|---|
| B 最大逐帧朝向跳变 | 43.44° | 2.50° | 下降约 94.2% |
| 支撑脚穿地中位数 | 5.1 cm | 1.8 cm | 下降约 64.7% |
| 支撑脚穿地 P95 | 15.0 cm | 6.4 cm | 下降约 57.3% |
| 脚踝重投影中位数 | 5.31 px | 1.91 px | 下降约 64.1% |
| f84–96 手臂接触距离 | 10.9 cm | 9.0 cm | 仍需下游接触修复 |

V08 采用：

1. 从原视频重新运行静态相机 GVHMR；
2. 将 B 的已确认坏二维观测区间 f115–145 置为无效并重推理；
3. 对 A 的右臂接触窗口做最大轴角分量 0.6 rad 的受限候选；
4. 从可靠脚部候选拟合共同地面；
5. 对 B 的 f25–110 Root 进行系数搜索，选择通过数值门槛的 `alpha=0.8`；
6. 对两人应用完全相同的共享坐标变换；
7. 输出独立质量通道、审计数据、预览和 Manifest。

已知低质量区间：A 的 f0–19 尚未直接检测；f25–49 接地和身体投影较弱；f84–96 仍有约 9 cm 接触残差；B 的 f115–145 应交由下游动作补全。

完整案例见 [Girlhug V08 Case Study](docs/GIRLHUG_V08_CASE_STUDY.md)。

## 四类质量通道

标准交付将质量信息拆成四个独立文件：

| 文件 | 核心字段 | 形状 |
|---|---|---|
| `tracking_source.npz` | `A/B_box_source` | `[T]` |
| `vitpose_confidence.npz` | `A/B_score` | `[T,17]` |
| `box_iou.npz` | `box_iou` | `[T]` |
| `reprojection_error.npz` | `A/B_error_px`, `A/B_valid` | `[T,17]` |

这些值是诊断通道，不是校准概率。错误人物的二维姿态仍可能具有高置信度或低重投影误差，因此下游必须结合人物、关节和时间上下文。

详见 [Part B Data Contract](docs/DATA_CONTRACT.md)。

## 首批 13 条结果概览

- 较好 incam 基准：HandholdWalk、OldmanHandshake。
- 半身/分辨率对照：办公室握手 1920 与 426 版本。
- 起始人物未完整入画：转镜握手 640 版本。
- 接触遮挡难例：CoupleHug、GirlHug。
- 局部姿态异常：Wedding Embrace。
- 严重身份问题：BB7067、GirlWalkChat。
- 体形差异：成人儿童 Handhold。
- 特殊视角：OverlookHandshake。
- 复杂支撑面：ShakingHands 台阶场景。

完整分类见 [13-video Baseline Review](docs/BASELINE_13_REVIEW.md)。

## 第二批视频准备

在首批问题分类之后，又整理了 55 条双人交互候选视频，并采用预览图先筛查人物数量、可见范围、镜头类型和动作内容。为控制存储与推理成本，Pilot 使用统一时长裁剪；正式批处理仍需保留源视频时间映射和切镜信息。

![Batch video source review](assets/figures/batch55_source_review.jpg)

## 仓库结构

```text
gvhmr_experiments/
├── README.md
├── assets/figures/                 # 轻量诊断图与指标图
├── configs/                        # 示例配置，不含权重
├── docs/
│   ├── BASELINE_13_REVIEW.md
│   ├── BATCH_OPTIMIZATION_PLAN.md
│   ├── DATA_CONTRACT.md
│   ├── EXPERIMENT_LOG.md
│   ├── GIRLHUG_V08_CASE_STUDY.md
│   ├── LESSONS_LEARNED.md
│   └── REPRODUCIBILITY.md
└── scripts/
    ├── batch_two_person.py
    ├── export_hhi_quality.py
    ├── rebuild_girlhug_v08.py
    └── ...
```

## 运行环境

已验证环境：

```text
Ubuntu 22.04
RTX 3090 24 GB
Python 3.10
PyTorch 2.3.0 + CUDA 12.1
NumPy 1.23.5
PyTorch3D 0.7.6
```

本仓库脚本假设已经按照上游 GVHMR 安装说明准备好依赖、预训练权重和 SMPL/SMPL-X 模型。仓库不会自动下载或重新部署这些资产。

## 快速开始

将本仓库的脚本放在 GVHMR 根目录下可访问的位置，然后先做环境检查：

```bash
conda activate gvhmr
python scripts/check_environment.py
python scripts/batch_two_person.py --check
```

双人批处理示例：

```bash
python scripts/batch_two_person.py \
  --input-dir /path/to/videos \
  --output-root /path/to/outputs \
  --camera static \
  --max-side 1280
```

注意：`static` 只适用于真实固定机位。SimpleVO 失败后使用静态模式完成推理，不代表恢复了正确的移动相机世界运动。

导出逐帧质量：

```bash
python scripts/export_hhi_quality.py \
  --job /path/to/completed_job \
  --output-dir /path/to/quality \
  --identity-A "person A" \
  --identity-B "person B"
```

## 实验原则

1. 每次只修改一类因素，新输出不覆盖 baseline。
2. 先诊断 bbox、二维关键点、相机和三维动作分别在哪一层出错。
3. 不用强平滑掩盖身份交换、错误朝向或错误人物关键点。
4. 展示相机错误不能当作三维几何错误，反之亦然。
5. 所有候选修复必须通过数值门槛、接缝检查和视觉复核；失败时自动回退。
6. 不凭单目视频声称获得真实三维真值；共同地面和世界坐标必须标明来源与限制。

## 前阶段下一步设想（历史保留）

- 将 Girlhug 中的固定帧窗口改造成指标驱动的异常窗口发现。
- 在 Embrace、BB7067、HandholdWalk、OldmanHandshake 上进行 5 条 Pilot 批优化。
- 为身份切换、Root 跳变、接触距离、网格穿模和切镜建立统一审计接口。
- 对比 WHAM、TRAM、SAM 3D Body 等替代基线。
- 将 Part A 的质量通道与 Part B 的 Kimodo 动作补全和接触约束稳定衔接。

## 文档导航

- [单人渲染→13条双人基线：完整历史、逐条数据与缺陷（2026-11-28补档）](docs/history/single_to_baseline13/README.md)


- [实验时间线](docs/EXPERIMENT_LOG.md)
- [经验与失败教训](docs/LESSONS_LEARNED.md)
- [13 条基线复盘](docs/BASELINE_13_REVIEW.md)
- [Girlhug V08 案例](docs/GIRLHUG_V08_CASE_STUDY.md)
- [Girlhug V08 Part B 使用说明（Markdown）](docs/GIRLHUG_V08_PARTB_使用说明.md)
- [Girlhug V08 Part B 使用说明（PDF）](docs/GIRLHUG_V08_PARTB_使用说明.pdf)
- [Part B 数据接口](docs/DATA_CONTRACT.md)
- [批优化计划](docs/BATCH_OPTIMIZATION_PLAN.md)
- [复现说明](docs/REPRODUCIBILITY.md)
- [脚本索引与成熟度](docs/SCRIPT_INDEX.md)

## 说明

本仓库仅保存实验层代码和文档。使用 GVHMR、SMPL、SMPL-X、ViTPose、YOLO 及其他第三方模型时，请分别遵守其原始许可证和模型资产条款。原视频和人物图像仅用于研究诊断，不作为本仓库数据集发布。



## 2026-11-28 · 55条对照、013优化与批量推广

[本阶段详细记录](docs/history/batch55_and_013/README.md)包含55条20／40秒配对实验、013 v1—v05迭代、Part B试交付与13条Root候选审计。该阶段已形成分镜、地面、接地与稳定化模块经验，自动多问题修复仍待完成。girlhug的本轮批候选未超过已有v08，作为负结果记录。

![013 contact and root stability](docs/history/batch55_and_013/figures/03_contact_and_stability.png)

## 云电脑多模型部署准备

[WHAM／TRAM／SAM 3D Body 部署记录](research/model_deployment/README.md)：2026-12-09已取得用户回传的48GB显存云电脑资源检查，官方要求已核对；独立环境安装与模型示例尚未执行，部署方案待确认。
