# 历史 Track ID 带框视频索引

这些框和 ID 来自已有 `tracking_history.pt`，并与 `tracking_summary.json` 的逐帧清单核对。
只画历史跟踪输出；无插值框、无检测置信度。
画面顶部的 MISSING 表示绑定的 A/B 当帧无历史观测。

| 案例 | 帧段 | 带 ID 视频 |
| --- | --- | --- |
| girlwalkchat | 105–195 | `girlwalkchat/evidence/girlwalkchat_observed_IDs_f105-195.mp4` |
| 008 | 245–280 | `008/black_person_ID2_to_ID4_f245-280/observed_IDs.mp4` |
| 008 | 465–505 | `008/blue_person_ID1_to_ID5_f465-505/observed_IDs.mp4` |
| embrace | 285–340 | `embrace/incam_jump_f285-340/observed_IDs.mp4` |
| handshake5595 | 0–90 | `handshake5595/late_entry_f000-090/observed_IDs.mp4` |
| 002_control_candidate | 520–550 | `002_control_candidate/control_f520-550/observed_IDs.mp4` |

## 文件用途

- `observed_IDs.mp4`：历史跟踪器实际输出的 Track ID 和框。
- `baseline_compare.mp4`：处理输入与基线 INCAM 的演示对照。
- `baseline_global.mp4`：基线 GLOBAL 重建演示。

重建视频不能替代 Track ID 证据；历史 PT 也没有保存关联前的原始检测候选框或置信度。

## 002 的额外 ID

第 522、530、544 帧的 ID 3 框位于左侧墙上的人物小图；场上目标仍为 A=ID 1、B=ID 2 两人。Track ID 数量不等于现场人物数量。
