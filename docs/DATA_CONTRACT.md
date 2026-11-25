# Part A → Part B 数据接口

## 交付目录

```text
sample_id/version/
├── motion.npz
├── tracking_source.npz
├── vitpose_confidence.npz
├── box_iou.npz
├── reprojection_error.npz
├── quality.npz
├── quality_files.json
├── quality_meta.json
├── metadata.json
├── shared_ground_transform.json
├── preview_original_overlay.mp4
├── preview_shared_ground.mp4
├── preview_side_by_side.mp4
├── diagnostics/
└── manifest.json
```

## Motion

`motion.npz`：

| 字段 | 形状 | 含义 |
|---|---|---|
| `A/B_body_pose` | `[T,63]` | 21 个 body joints 的 axis-angle |
| `A/B_betas` | `[T,10]` | SMPL shape |
| `A/B_global_orient_camera` | `[T,3]` | 相机坐标 Root 方向 |
| `A/B_transl_camera` | `[T,3]` | 相机坐标 Root 平移 |
| `A/B_global_orient_world` | `[T,3]` | 共享候选地面坐标 Root 方向 |
| `A/B_transl_world` | `[T,3]` | 共享候选地面坐标 Root 平移 |
| `relative_root_B_minus_A_world` | `[T,3]` | B 相对 A Root 向量 |
| `K_fullimg` | `[T,3,3]` | 相机内参 |
| `T_world_from_camera` | `[4,4]` | 相机到共享候选地面变换 |

## Tracking source

`tracking_source.npz`：

```text
frame, time_seconds
A_box_source, B_box_source
A_box_detected, B_box_detected
A_pre_split, B_pre_split
```

允许标签：`detected`、`interpolated`、`held`、`pre-split`、`pre_detection`、`post_detection`、`gap_unknown`。

只有值能够证明填充方式时才标为 `interpolated/held`，不能证明的缺口保留为 `gap_unknown`。

## ViTPose confidence

`vitpose_confidence.npz`：

```text
joint_names [17]
A_score     [T,17]
B_score     [T,17]
```

使用 COCO17 顺序，保留逐关节原始分数。下游自行按人物、关节和时间窗口计算均值或 Mask。

## Box IoU

`box_iou.npz`：

```text
box_iou [T]
```

IoU 仅提示双人框交叠，不是身份、遮挡或接触的充分条件。

## Reprojection error

`reprojection_error.npz`：

```text
joint_names [17]
A_error_px  [T,17]
B_error_px  [T,17]
A_valid     [T,17]
B_valid     [T,17]
```

COCO 面部关节 0–4 没有 body-only SMPL-X 对应关节。无效误差保存为 `NaN` 且 `valid=False`，不能解释为零误差。

## 坐标约定

GVHMR incam：x 向右、y 向下、z 向前。交付共享候选地面：Y 向上、地面 Y=0。两个人应用同一刚体变换：

```text
p_world = p_camera @ R_row - offset
```

如果下游使用 Z-up，必须显式转换坐标和 Root 方向，不能只修改字段名。

## 质量语义

- 质量值是诊断证据，不是校准概率；
- 高 ViTPose 分数可能属于错误人物；
- 低重投影误差可能来自错误人物关键点与错误三维姿态的一致匹配；
- IoU 高可能表示正常拥抱，也可能表示严重遮挡；
- 不提供固定自动坏帧 Mask，下游应结合时序和任务约束。

