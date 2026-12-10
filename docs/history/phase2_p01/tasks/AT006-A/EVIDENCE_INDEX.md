# AT006-A 证据索引

| 材料 | 路径 | 用途 |
| --- | --- | --- |
| 正式报告 | [HHI-P01-AT006-A-NMS-Candidate-Validation.md](HHI-P01-AT006-A-NMS-Candidate-Validation.md) | 结论、边界及处理建议 |
| 实际运行参数 | [run_config.json](run_config.json) | 环境、权重 SHA、基线和离线阈值 |
| 同帧复核 | [frame_checks.csv](frame_checks.csv) | f45–75 与 AT005 像素、NMS 后框核对 |
| 模型候选 | [candidate_boxes.csv](candidate_boxes.csv) | 原候选、分数、坐标、0.5 阈值和 NMS 去留 |
| NMS 关系 | [nms_suppression_matrix.csv](nms_suppression_matrix.csv) | 被抑制候选、对应保留候选及 IoU |
| 关键候选人工判读 | [candidate_visual_labels.csv](candidate_visual_labels.csv) | f55–61 红/蓝倾向判读，显式标明混合覆盖 |
| 独立诊断脚本 | [trace_candidates.py](trace_candidates.py) | 可复核运行方法，未修改正式 Pipeline |

## 五阶段逐帧图

[f55](f055_five_stages.jpg) · [f56](f056_five_stages.jpg) · [f57](f057_five_stages.jpg) · [f58](f058_five_stages.jpg) · [f59](f059_five_stages.jpg) · [f60](f060_five_stages.jpg) · [f61](f061_five_stages.jpg)

每张图依次是处理视频输入、模型候选预览、通过 0.5 后的 NMS 输入、原 NMS 0.7 输出、离线 NMS 0.95 输出。离线输出**不是优化后跟踪或重建视频**。前一阶段可播放的输入、历史 ID 框、INCAM/GLOBAL demo 仍在 AT004-S01/S02 证据目录；本次只提供检测层对照。

