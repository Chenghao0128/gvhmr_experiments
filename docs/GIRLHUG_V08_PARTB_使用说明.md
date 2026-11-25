# Girlhug V08 Part B 使用说明

## 1. 样本信息

- 帧数：397
- 帧率：30 FPS
- 时长：13.233 秒
- 坐标：共享候选地面坐标，Y 轴向上，单位为米

人物映射：

| 文件人物 | 视频人物 | 预览颜色 | Part B 对应人物 |
|---|---|---|---|
| A | 黑裙 | 橙色 | B / generated |
| B | 米色裙 | 蓝色 | A / fixed reference |

上下游的 A/B 命名相反，使用前必须按上表映射。

## 2. 核心文件

| 文件 | 用途 |
|---|---|
| `motion.npz` | 双人 SMPL 动作、Root、相机坐标和共享地面坐标 |
| `tracking_source.npz` | A/B 逐帧跟踪框来源 |
| `vitpose_confidence.npz` | A/B 的 COCO17 逐关节 ViTPose 分数 |
| `box_iou.npz` | 双人检测框逐帧 IoU |
| `reprojection_error.npz` | A/B 的 COCO17 逐关节重投影误差和有效性 |
| `quality_files.json` | 质量文件字段、关节顺序和无效值规则 |
| `shared_ground_transform.json` | 共享坐标和共同地面变换约定 |
| `metadata.json` | 身份、版本、处理方法和已知限制 |
| `quality.npz` | 四类质量数据的兼容总表 |
| `preview_side_by_side.mp4` | 原图叠加与共享地面结果对比 |

## 3. 动作读取

```python
import numpy as np

root = "girlhug_v08_partb_delivery_v01"
motion = np.load(f"{root}/motion.npz", allow_pickle=False)

# Part B 中的 generated：黑裙，对应文件 A
generated_pose = np.concatenate([
    motion["A_global_orient_world"],
    motion["A_body_pose"],
], axis=1)                              # [397, 66]
generated_transl = motion["A_transl_world"]  # [397, 3]
generated_betas = motion["A_betas"]          # [397, 10]

# Part B 中的 fixed reference：米色裙，对应文件 B
fixed_pose = np.concatenate([
    motion["B_global_orient_world"],
    motion["B_body_pose"],
], axis=1)                              # [397, 66]
fixed_transl = motion["B_transl_world"]      # [397, 3]
fixed_betas = motion["B_betas"]              # [397, 10]
```

`motion.npz` 的主要字段：

```text
A/B_body_pose                  [397,63]
A/B_betas                      [397,10]
A/B_global_orient_camera       [397,3]
A/B_transl_camera              [397,3]
A/B_global_orient_world        [397,3]
A/B_transl_world               [397,3]
relative_root_B_minus_A_world  [397,3]
K_fullimg                      [397,3,3]
T_world_from_camera            [4,4]
frame                          [397]
time_seconds                   [397]
fps
coordinate_frame
```

## 4. 四项质量通道

### 4.1 跟踪来源

```python
track = np.load(f"{root}/tracking_source.npz", allow_pickle=False)
A_source = track["A_box_source"]  # [397]
B_source = track["B_box_source"]  # [397]
```

可能的标签包括：

```text
detected / interpolated / held / pre-split /
pre_detection / post_detection / gap_unknown
```

建议将 `held`、`pre_detection`、`post_detection` 和 `gap_unknown` 作为重点检查或 Mask 候选。本样本 A 的 f0–19 为 `pre_detection`，B 有 1 帧 `gap_unknown`。

### 4.2 ViTPose 逐关节分数

```python
pose_quality = np.load(f"{root}/vitpose_confidence.npz", allow_pickle=False)
joint_names = pose_quality["joint_names"]
A_score = pose_quality["A_score"]  # [397,17]
B_score = pose_quality["B_score"]  # [397,17]
```

数组维度为 `[帧, COCO17关节]`。B 的 f115–145 是已确认的不可靠二维观测区间，分数已置零，建议交给生成模型结合前后帧补全。

### 4.3 双人框 IoU

```python
overlap = np.load(f"{root}/box_iou.npz", allow_pickle=False)
box_iou = overlap["box_iou"]  # [397]
```

IoU 只用于提示双人交叠、遮挡或跟踪风险，不等价于身体接触或身份正确。

### 4.4 逐关节重投影误差

```python
reproj = np.load(f"{root}/reprojection_error.npz", allow_pickle=False)
A_error = reproj["A_error_px"]  # [397,17]
B_error = reproj["B_error_px"]  # [397,17]
A_valid = reproj["A_valid"]     # [397,17]
B_valid = reproj["B_valid"]     # [397,17]
```

`error_px=NaN` 且 `valid=False` 表示该关节不可用，不代表误差为零。COCO 面部关节 0–4 没有 body-only SMPL-X 对应关节，通常无有效重投影值。

## 5. 下游筛选示例

以下阈值仅为示例，建议结合人物、关节和连续时间窗口决定：

```python
A_track_ok = np.isin(A_source, ["detected", "interpolated"])
B_track_ok = np.isin(B_source, ["detected", "interpolated"])

A_joint_ok = (A_score >= 0.5) & A_valid & (A_error <= 20.0)
B_joint_ok = (B_score >= 0.5) & B_valid & (B_error <= 20.0)
```

不建议只根据单帧阈值删除整帧动作。框 IoU 应只作为交叠提示，重投影误差应结合前后帧变化使用。

## 6. 共享坐标约定

GVHMR 相机坐标为：

```text
x 向右，y 向下，z 向前，单位为米
```

交付坐标为：

```text
y 向上，候选共同地面 Y=0，单位为米
```

两个人使用完全相同的刚体变换：

```text
p_world = p_camera @ R_row - offset
```

参数保存在 `shared_ground_transform.json` 和 `motion.npz/T_world_from_camera`。该变换保持同步 incam 中已有的双人相对位置，不使用两套独立的首帧 global 对齐。

共同地面由重建脚部拟合得到，不是外部相机标定的绝对真实世界地面。如果下游采用 Z-up，需要显式执行 Y-up 到 Z-up 的坐标变换。

## 7. 已知低质量区间

| 区间 | 状态 | 建议 |
|---|---|---|
| f0–19 | A 尚未直接检测 | Mask 或不作为训练帧 |
| f25–49 | 接地和局部身体投影较弱 | 降权或 Mask |
| f84–96 | 手臂主要接触窗口，当前约 9 cm 残差 | 使用 Kimodo 接触约束继续修复 |
| f115–145 | B 的二维观测不可靠，分数已置零 | 根据前后有效帧做动作补全 |

## 8. 当前质量结果

```text
B 最大逐帧朝向跳变：43.44° → 2.50°
支撑脚穿地中位数：5.1 cm → 1.8 cm
支撑脚穿地 P95：15.0 cm → 6.4 cm
脚踝重投影中位数：5.31 px → 1.91 px
f84–96 手臂接触距离：10.9 cm → 9.0 cm
```

当前结果适合作为“带逐帧质量证据、可继续生成式修复”的 Part B 输入候选。它不是外部标定的绝对世界重建，也没有完全解决身体接触、早期接地和遮挡区间的真实姿态恢复。

