# 脚本索引与成熟度

本目录保存研究过程中的可复现脚本和样本级实验快照。除基础批处理与质量导出外，不应默认所有脚本都能直接泛化到新视频。

## 基础流程

| 脚本 | 用途 | 状态 |
|---|---|---|
| `batch_two_person.py` | 双人跟踪、分别运行 GVHMR、合并预览 | 已用于首批 13 条和后续 Pilot |
| `batch_two_person_shared.py` | 共享 incam/候选地面渲染 | Girlhug 已验证 |
| `check_environment.py` | 环境检查 | 可用 |
| `test_batch_two_person.py` | 轻量批处理测试 | 实验测试 |

## 质量与交付

| 脚本 | 用途 | 状态 |
|---|---|---|
| `export_hhi_quality.py` | 四类逐帧质量通道 | Girlhug V08 已验证 |
| `split_delivery_quality.py` | 将兼容总表拆成四个独立文件 | Girlhug V08 已验证 |
| `export_girlhug_delivery.py` | Girlhug 正式交付打包 | 样本专用 |
| `package_girlhug_partb_delivery.py` | 早期 Girlhug 打包路径 | 历史快照 |

## Girlhug 实验

| 脚本 | 作用 |
|---|---|
| `diagnose_girlhug_contact.py` | 二维/三维接触差异与整人平移反事实诊断 |
| `diagnose_girlhug_ground_plane.py` | 候选地面拟合和脚部审计 |
| `evaluate_girlhug_geometry.py` | 旧 global 对齐与共享 incam 对比 |
| `optimize_girlhug_arm.py` | 右臂受限局部姿态候选 |
| `optimize_girlhug_root_v06.py` | B Root 地面修正可行性候选 |
| `select_girlhug_root_v07.py` | Root 系数搜索和数值门槛选择 |
| `audit_girlhug_v07.py` | 独立整体审计 |
| `summarize_girlhug_v07_segments.py` | 分段审计 |
| `rebuild_girlhug_v08.py` | 从原视频复现 V08 实验链 |

## Embrace/CVAT

`diagnose_embrace_window.py` 和 `prepare_embrace_cvat.py` 已移除本机绝对路径，使用 `--job`、`--output-dir`、`--start-frame` 和 `--stop-frame` 参数。

## 编号 013 实验

`optimize_013_*`、`export_013_*` 和 `audit_013_interaction_v01.py` 是切镜、分段共享地面、脚底接触与交互指标的进行中实验。它们尚未形成通用接口，使用前需要阅读源代码中的输入结构和数值门槛，并独立验证输出。

