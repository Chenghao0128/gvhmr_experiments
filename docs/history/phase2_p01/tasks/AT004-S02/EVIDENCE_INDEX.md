# P01 视觉证据索引（AT004–AT004-S02）

帧号均是处理后 30 FPS 视频的零起始帧号，除非明确标注“原视频”。本目录新增文件不覆盖历史实验输出。`observed_IDs` 是历史跟踪**输出观测框**，没有插值框或检测置信度。`preprocessing overlay` 是下游预处理框，不能替代历史观测。

## 本次新增

| 样本和帧 | 输入及历史证据 | 重建展示 | 用途 |
| --- | --- | --- | --- |
| 红蓝衣 bb7067，0–181 | `evidence_inputs/bb7067_source.mp4`；`evidence_inputs/bb7067_static_retry/input_30fps.mp4`；`review_bb7067/bb7067_observed_IDs_full.mp4`；`review_bb7067/observed_frame_status.csv` | `evidence_inputs/bb7067_static_retry/dual_incam.mp4`、`dual_global.mp4` | 画面匹配、部分遮挡及身份标签错位 |
| 红蓝衣，第 28、52、59、60、75、90、91、95、120、179 帧 | `review_bb7067/bb7067_atlas_01.jpg`、`bb7067_atlas_02.jpg`；`bb7067_ID_INCAM_GLOBAL_01.jpg`、`bb7067_ID_INCAM_GLOBAL_02.jpg` | 同左图集 | 逐帧核验历史框和 INCAM |
| 002，0–599 | `002_full_input_A_B_incam.mp4`；`review_002/002_observed_IDs_full.mp4`；`evidence_inputs/002/tracking_summary.json`、`tracking_history.pt` | 四画面右下为 INCAM | P01 正常对照全片材料 |
| 002，每 6 帧一张、共 100 张 | `review_002/002_page_01.jpg` 至 `002_page_04.jpg` | 图集包含输入、A/B 预处理框 | 覆盖全片的视觉抽查 |
| embrace，第 285、300、309、310、313、320、322、330、340 帧 | `review_embrace/embrace_atlas_01.jpg`、`embrace_atlas_02.jpg` | 图集右列为 INCAM | 核验历史框交替缺失和重建跳变 |

## 既有 AT004-S01 证据（不重复复制）

原目录：`E:\SAI_work\HHI-P01-AT004-S01-demo-0oj_6_8t`。以该目录的 `INDEX.md`、`ID_INDEX.md` 为完整清单。

| 样本 | 核心材料 | 已核验现象 |
| --- | --- | --- |
| girlwalkchat，第 105–195 帧 | `girlwalkchat/evidence/girlwalkchat_observed_IDs_f105-195.mp4` | 白外套真人 ID 2→4；ID 3 为背景人物 |
| 008，第 245–280、465–505 帧 | 两个区间各自的 `observed_IDs.mp4`、`input_processed.mp4`、`baseline_incam.mp4` | 黑衣 ID 2→4；蓝衣 ID 1→5；第 478 帧框缩至头部 |
| embrace，第 285–340 帧 | `embrace/incam_jump_f285-340/observed_IDs.mp4`、`baseline_incam.mp4` | 第 310–322 帧轨迹交替缺失，与渲染跳变同期 |
| handshake-5595，第 0–90 帧 | `handshake5595/late_entry_f000-090/observed_IDs.mp4`、`baseline_incam.mp4` | B=ID 4 第 69 帧才有观测，入镜前已有渲染人体 |
| 002，第 520–550 帧 | `002_control_candidate/control_f520-550/observed_IDs.mp4` | ID 3 框住墙上人物小图 |

## 输入视频初筛

`source_atlas_01.jpg` 至 `source_atlas_03.jpg` 与 `source_atlas_AV1_fallback.jpg` 仅用于按画面定位历史原视频；映射见 `source_atlas_index.md` 和 `source_atlas_AV1_fallback_index.md`。第 #001 条是红蓝衣源视频。11 条 OpenCV 无法解码的 AV1 视频已用 FFmpeg 提取第 28 帧；传输时为空的索引已按原索引中的失败路径和 FFmpeg 成功记录恢复。

正式结论和证据限制见 `HHI-P01-AT004-S02-Final-Visual-Evidence-Validation.md`。

## 源文件核验

- 红蓝衣：`inputs/batch_hhi/videos/pexels/bb7067c8d2b02c588b096a9adcb6ac22.mp4`，SHA256 与 baseline、static_retry manifest 均一致；两次历史跟踪文件哈希相同。
- 002：`inputs/batch_hhi/clips20-40/002.mp4`，与 manifest SHA256 一致；`clips20_60/002.mp4` 为不同内容。
- 008：`inputs/batch_hhi/clips20-40/008.mp4`，与 manifest SHA256 一致；`clips20_60/008.mp4` 为不同内容。
- embrace：`inputs/batch_hhi/videos/pexels/hug/nodlg-embrace-1280x720-23.976fps.mp4`，与 manifest SHA256 一致。

002 和 008 的“源文件”指该实验接收的片段，不代表更早的未裁剪上游视频。
