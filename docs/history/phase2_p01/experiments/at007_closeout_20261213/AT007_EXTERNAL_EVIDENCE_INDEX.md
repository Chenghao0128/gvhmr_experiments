# HHI-P01-AT007 最终证据索引

2026-12-11完成本地复核，AT007限定范围结案。P01后续自动承接与泛化尚未验收。

| 证据 | 状态 | 相对路径 |
| --- | --- | --- |
| 历史D1/T1/T2、正式T2_conf01 | 保留，T2 conf0.5与T2_conf01 conf0.1分别记录 | 各方案目录 |
| D2精简配置 | 已齐 | D2/bb7067_compare_25yjhckh/run_config.json |
| T2b三样本 | 已齐，逐帧同输入复核；ID覆盖无改善 | T2b/ |
| T3默认与age60三样本 | 已齐，1499帧输出完全一致；age60配置max_obs65 | T3_default/、T3_age60/ |
| 002四方案 | 全片日志、六帧图、分段统计齐 | {T2_conf01,T2b,T3_default,T3_age60}/002/id_segments.json |
| 最终机器复核 | 缓存一致性、ID比较、复用SHA、过滤预检及独立指标重算 | local_final_audit.json |
| girlwalkchat人工承接 | 后段身份承接局部收益 | ../AB_link_girlwalkchat_v01/review/AB_link_review.md |
| 008人工承接v01 | 后段局部收益，小框姿态异常仍存 | ../AB_link_008_v01/review/AB_link_008_review.md |
| 008过滤v02 | 实验完成；未通过异常消除视觉门槛 | ../AB_link_008_v02/review/AB_link_008_v02_review.md |
| 常见情况候选 | 019、024身份变化；039恢复回归；007排除 | ../P01_candidate_cases.md、../P01_candidate_review/ |

最新结论以HHI-P01-AT007-stage-review.md为准。下列历史记录保留溯源，部分“待同步”“仅2D”描述仅适用于当时范围。

---

## 历史证据索引


# HHI-P01-AT007 证据索引

所有视频均为处理后 30 FPS 的检测与跟踪可视化，**不是**重新渲染的 GVHMR 结果。帧号零起始。服务器对应目录：`/home/dexcel/chenhao_hhi/diagnostics/HHI-P01-AT007/`。先运行的 T2 使用 `conf=0.5`，作为额外对照；`T2_conf01` 与 T1 的逐帧检测输入相同，是正式跟踪器对照。

| 方案 | 样本 | 视频 | 关注帧 | 结果与限制 |
| --- | --- | --- | --- | --- |
| D1，NMS 0.95 | bb7067 | `D1/bb7067/tracked_f045-105.mp4` | 56–75、90–100 | 双框增加，但多为混合重叠框及短 ID；不可视为修复。 |
| D1，NMS 0.95 | 002 对照 | `D1/002/tracked_f520-550.mp4` | 520–550 | 两个目标身份在抽查窗稳定。 |
| T1，conf 0.1 | girlwalkchat | `T1/girlwalkchat/tracked_f105-195.mp4` | 132–137、167 | 白外套旧 ID2 多持续四帧，仍以新 ID4 承接。 |
| T1，conf 0.1 | 008 | `T1/008/tracked_f245-280.mp4`、`tracked_f465-505.mp4` | 261、265、478–479 | 黑衣、蓝衣均仍断轨。 |
| T2，ByteTrack | girlwalkchat | `T2/girlwalkchat/tracked_f105-195.mp4` | 132、167 | 与历史断轨边界一致。 |
| T2，ByteTrack | 008 | `T2/008/tracked_f245-280.mp4`、`tracked_f465-505.mp4` | 261–267、478–479 | 黑衣 ID2 接回；蓝衣 ID1→ID5。 |
| T2，ByteTrack | 008 全片 | `T2/008/tracked_full_601frames.mp4` | 0–600 | 可播放核对后段及其他区间；关键帧已抽查，尚无全片逐帧真人标注。 |
| T2_conf01，ByteTrack | girlwalkchat | `T2_conf01/girlwalkchat/tracked_f105-195.mp4` | 105–195 | 与 T1 同检测输入；旧 ID2 仍止于 f136，新 ID4 于 f167 出现。 |
| T2_conf01，ByteTrack | 008 | `T2_conf01/008/tracked_f245-280.mp4`、`tracked_f465-505.mp4` | 245–280、465–505 | ID2 在抽查帧始终跟随黑衣真人，601 帧中仅 f263 缺失；蓝衣 ID3 f478 缩至头部，f479 新 ID4 覆盖身体。 |

每个样本目录内的 `run_config.json`、`tracking_summary.json`、`frame_comparison.csv` 记录参数与数量对比。T1/T2 目录另有 `tracking_frames.jsonl`，记录逐帧输出。T2/008 中有前后段关键帧图集，可快速核对真人与 ID 的对应。

阶段结果见 `HHI-P01-AT007-stage-review.md`。后续若进行三维重建，应在相同源输入与 A/B 身份规则下保留原始基线、修改版渲染、完整运行配置和逐帧对比，避免只比较 ID 数量。

## D2 RT-DETR-L 检测对照

- 样本 bb7067 共 182 帧。f45–75 中，基线有 11/31 帧输出两框，D2 有 25/31 帧输出两框。f56–60 基线每帧一框，D2 每帧两框，D2 两框 IoU 为 0.740–0.792。
- 抽查 f55、56、58、60、65、68。f56、58、60 的两个 D2 框均混合覆盖双人，f65 仍只有一个框。当前证据支持两框输出增加，双人独立定位仍未得到验证。
- `D2/bb7067_compare_25yjhckh/bb7067_f045-075_B0_vs_D2.mp4` 保存并排画面，`D2/bb7067_compare_25yjhckh/detections_B0_D2.jsonl` 保存逐帧检测结果。本轮证据限于检测，跟踪与重建效果仍待验证。
- `D2/bb7067_compare_25yjhckh/bb7067_B0_vs_D2_f055_056_058_060_065_068.jpg` 为同步视频解码所得的六帧拼图。左列对照为 B0，右侧为 D2，每个小面板顶部保留源帧号。

- `D2/bb7067_compare_25yjhckh/run_config.json` 依据云端 smoke 记录及全片执行命令补档，包含权重哈希、Ultralytics 8.2.42、conf 0.5、imgsz 640、人员类过滤及后处理设置。

## 002 正常对照与 T3 状态

- `T2/002/detection_input_check.json` 记录与 B0 的检测输入核验。T2 使用 conf 0.5、IoU 0.7。600 帧中，检测框数量、坐标及置信度的差异帧均为 0。
- `T2/002/tracked_f520-550.mp4` 和 `T2/002/tracked_f520-550_review_f520_522_527_533_539_544_545_550.jpg` 支持视觉复核。ID1 与 ID2 均输出 600/600 帧，八帧抽查维持两位主角的身份。ID3 在 f522–544 之间出现 14 帧，抽查中对应左侧墙上的图片，未见与主角误关联。其他区间尚未逐帧视觉核验。
- T3 环境检查发现 GVHMR Python 缺少 BoxMOT、Deep OC-SORT 候选模块及 trackers，已扫描路径内无实现文件或匹配的 ReID 权重。NVIDIA 缓存子目录无读取权限。三个样本的 T3 结果待独立环境及权重就绪。


## 2026-12-12 新样本迁移验收

../P01_transfer_v01_static_retry/delivery/：111项交付；三样本六组完整重建视频。../P01_transfer_v01_static_retry/review/P01_transfer_visual_review.md：35个INCAM时间点抽查、输入/掩码/预测复用核验与局限。019身份重绑定抽查有改善，024收益有限，039不变回归；人工映射，不代表自动泛化通过。
