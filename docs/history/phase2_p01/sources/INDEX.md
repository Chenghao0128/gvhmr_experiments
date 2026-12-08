# HHI P01 AT004-S01 Demo 索引

所有帧号均为处理后 30 FPS 视频的零起始帧号。
本目录中的 `input_processed.mp4` 是 Pipeline 使用的处理视频片段，**不是原始源视频文件**。原始源视频路径记录在各案例的 `case.json`。
本目录的 `baseline_*` 来自已有重建结果；没有重新运行模型。

## 播放顺序

各片段先播放 `baseline_compare.mp4`，再根据需要播放独立的 `input_processed.mp4`、`baseline_incam.mp4`、`baseline_global.mp4`。
以后修改版使用相同处理输入、相同帧号范围，放入 `variants/版本名/`。

| 案例 | 帧段 | 状态 |
| --- | --- | --- |
| girlwalkchat | 105–195 (3.500–6.500s) | 轨迹断裂与新 ID 承接已确认；检测或关联根因待查 |

### girlwalkchat

- 实验：`outputs/batch_video_static_retry/jobs/nodlg-girlwalkchat-540x960-30fps_6084badf`
- 源视频记录：`pexels/handhold/nodlg-girlwalkchat-540x960-30fps.mp4`；原始源文件未复制进 Demo 目录。
- 观察：ID 2 对应白外套人物；第 133 帧已无观测；第 167 帧 ID 4 对应重新显露的白外套人物；ID 3 是背景第三人。
- 判断：轨迹断裂与新 ID 承接已确认；检测或关联根因待查

| 008 | 245–280 (8.167–9.333s) | 两位目标人物各自轨迹断裂已由历史框与图集交叉核验 |
| 008 | 465–505 (15.500–16.833s) | 两位目标人物各自轨迹断裂已由历史框与图集交叉核验 |

### 008

- 实验：`outputs/batch_hhi_new55_pilot/clips20-40/jobs/008_e7882c87`
- 源视频记录：`008.mp4`；原始源文件未复制进 Demo 目录。
- 观察：黑衣人物 ID 2→4；蓝衣人物 ID 1→5；第 478 帧 ID 1 历史框明显缩小。
- 判断：两位目标人物各自轨迹断裂已由历史框与图集交叉核验

| embrace | 285–340 (9.500–11.333s) | 渲染异常已确认；跟踪与重建之间的因果关系待查 |

### embrace

- 实验：`outputs/batch_video_baseline/jobs/nodlg-embrace-1280x720-23.976fps_3ff03cae`
- 源视频记录：`pexels/hug/nodlg-embrace-1280x720-23.976fps.mp4`；原始源文件未复制进 Demo 目录。
- 观察：第 310–312 帧仅 ID 1 有观测；第 313–320 帧仅 ID 2 有观测；同期 INCAM 橙色人体明显异常。
- 判断：渲染异常已确认；跟踪与重建之间的因果关系待查

| handshake5595 | 0–90 (0.000–3.000s) | 入镜前生成 B 重建已确认；尚未发现选错目标人物 |

### handshake5595

- 实验：`outputs/batch_video_baseline/jobs/nodlg-handshake-640x360-29.97fps_5595df70`
- 源视频记录：`pexels/handshake/nodlg-handshake-640x360-29.97fps.mp4`；原始源文件未复制进 Demo 目录。
- 观察：第二人后入镜，选中的 B=ID 4 从第 69 帧才有观测；第 0 帧已有蓝色 B 重建人体。
- 判断：入镜前生成 B 重建已确认；尚未发现选错目标人物

| 002_control_candidate | 520–550 (17.333–18.333s) | 正常对照候选；未对全片作 PASS 判定 |

### 002_control_candidate

- 实验：`outputs/batch_hhi_new55_pilot/clips20-40/jobs/002_27588992`
- 源视频记录：`002.mp4`；原始源文件未复制进 Demo 目录。
- 观察：A=ID 1、B=ID 2 均覆盖 600 帧；已抽查片段中两位真人与重建对应稳定。
- 判断：正常对照候选；未对全片作 PASS 判定

## 已归档的历史观测框证据

- `girlwalkchat/evidence/girlwalkchat_observed_IDs_f105-195.mp4`：历史跟踪器实际输出的 ID 与框，不含插值框。

## 后续版本登记规则

在 `variants/版本名/` 中保存修改版 INCAM、GLOBAL 和同帧段对照视频；另写 `version.md` 记录代码提交、模块改动、参数、生成时间及相对基线的具体改善与退化。不得用修改版覆盖基线。

当前未归档其他案例的原始 Track ID 带框视频；A/B 预处理框可能包含插值与平滑，不能冒充历史观测。

## 带历史 Track ID 的视觉证据

先打开同目录的 `ID_INDEX.md`，选择对应的 `observed_IDs.mp4` 核验框和 ID；再播放各片段的 `baseline_compare.mp4` 对照重建现象。前者是历史跟踪证据，后者是基线渲染展示。
