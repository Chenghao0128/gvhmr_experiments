# HHI-P01-AT005 证据索引

所有帧号为处理后 30 FPS 视频的零起始帧号。每张 `three_layers.jpg` 从左到右依次是输入、独立 `conf=0.1` 的 NMS 后候选框、原配置 `conf=0.5` 的跟踪输出框。左、中、右为同一解码帧；低阈值结果没有输入原配置跟踪器。图中的框均为模型结果，不是人工真值框。

| 样本 | 优先看 | 重放日志 | 配置 | 诊断脚本 |
| --- | --- | --- | --- | --- |
| bb7067 | [f052](bb7067/f052_three_layers.jpg)、[f059](bb7067/f059_three_layers.jpg)、[f060](bb7067/f060_three_layers.jpg)、[f090](bb7067/f090_three_layers.jpg) | [基线](bb7067/baseline_frames.jsonl)、[低阈值](bb7067/low_conf_frames.jsonl) | [run_config](bb7067/run_config.json) | [trace](diagnostics/trace_bb7067.py) |
| girlwalkchat | [f132](girlwalkchat/f132_three_layers.jpg)、[f133](girlwalkchat/f133_three_layers.jpg)、[f166](girlwalkchat/f166_three_layers.jpg)、[f167](girlwalkchat/f167_three_layers.jpg) | [基线](girlwalkchat/baseline_frames.jsonl)、[低阈值](girlwalkchat/low_conf_frames.jsonl) | [run_config](girlwalkchat/run_config.json) | [trace](diagnostics/trace_girlwalkchat.py) |
| 008 | [f260](008/f260_three_layers.jpg)、[f264](008/f264_three_layers.jpg)、[f265](008/f265_three_layers.jpg)、[f478](008/f478_three_layers.jpg)、[f479](008/f479_three_layers.jpg) | [基线](008/baseline_frames.jsonl)、[低阈值](008/low_conf_frames.jsonl) | [run_config](008/run_config.json) | [trace](diagnostics/trace_008.py) |
| 002 对照 | [f520](002/f520_three_layers.jpg)、[f540](002/f540_three_layers.jpg)、[f550](002/f550_three_layers.jpg) | [基线](002/baseline_frames.jsonl)、[低阈值](002/low_conf_frames.jsonl) | [run_config](002/run_config.json) | [trace](diagnostics/trace_002.py) |

汇总：[主报告](HHI-P01-AT005-Detection-Tracking-Mechanism-Trace.md)、[机制矩阵](mechanism_matrix.csv)、[日志摘要脚本](diagnostics/summarize_replay.py)。诊断脚本为服务端执行时的独立副本；原始视频、历史缓存及重建结果仍在服务器各自的原实验目录。

历史可播放的输入、基线 INCAM/GLOBAL 和 ID 框 demo 仍参考 AT004-S01/S02 证据目录；本轮未生成修改后重建视频，也未覆盖此前 demo。后续 AT008 若做修改，应把同一时间段的“原输入—本轮基线—修改后渲染”加入本索引。

