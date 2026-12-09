# P01 节点证据路径与状态索引

> 2026-12-09更新：下文保留S02执行前历史快照；最新证据见[S02统一索引](tasks/AT004-S02/EVIDENCE_INDEX.md)，最新验收见[S02 REVIEW](tasks/AT004-S02/REVIEW.md)。红蓝衣已定位，002现为限定协议下的P01相对稳定对照。

这是 AT004-S02 执行前的归档索引，**不是 S02 验收结果**。当前结论以[节点交接](README.md)为入口。帧号均为处理后30 FPS、零起始，两端包含；短片内帧号 `k` 对应全片 `start+k`，不能当作源帧号。

## 根路径与来源

| 用途 | 路径／入口 | 本次核对边界 |
|---|---|---|
| Phase2 服务器项目 | `/home/dexcel/chenhao_hhi/projects/GVHMR` | 历史记录；本次未连接服务器 |
| 服务器 Demo | `/home/dexcel/chenhao_hhi/diagnostics/HHI-P01-AT004-S01-demo-0oj_6_8t` | 历史报告记载 |
| 本地 Demo | `E:\SAI_work\HHI-P01-AT004-S01-demo-0oj_6_8t` | 本次读取文本、case.json，并检查30个视频存在及大小 |
| 原 AT004 诊断 | `/home/dexcel/chenhao_hhi/diagnostics/HHI-P01-AT004-girlwalkchat-x202xvsr/` | 来源为用户回传报告；本次未核查服务器文件 |
| 原 AT004 报告 | [消息回传正文快照](sources/AT004-Girlwalkchat-Visual-Evidence-Verification.md) | 当时无带 ID 框；该限制随后由 S01 补充 |
| S01 报告 | [本地原文快照](sources/HHI-P01-AT004-S01-Multi-Case-Visual-Evidence.md) | 以追加的第9、10节为最新短片状态 |
| 六段 ID 索引 | [ID_INDEX 原文快照](sources/ID_INDEX.md) | 历史跟踪输出框，不含关联前候选或置信度 |
| 演示索引 | [INDEX 原文快照](sources/INDEX.md) | 保留早期未制作文字；补片状态以 ID_INDEX 为准 |
| 五样本元数据 | [case.json 汇集](sources/case_metadata.json) | 原 source_sha256 是历史 manifest 值，非本次对源视频计算 |

## 历史任务目录与源路径

以下 job 相对服务器项目根；源相对路径仅是历史 manifest 记录，不能自行拼成已确认的绝对路径。

| 样本 | job | 源相对路径 | 源→处理帧率／帧数 |
|---|---|---|---|
| girlwalkchat | `outputs/batch_video_static_retry/jobs/nodlg-girlwalkchat-540x960-30fps_6084badf` | `pexels/handhold/nodlg-girlwalkchat-540x960-30fps.mp4` | 30/298 → 30/298 |
| 008 | `outputs/batch_hhi_new55_pilot/clips20-40/jobs/008_e7882c87` | `008.mp4` | 约29.97/600 → 30/601 |
| embrace | `outputs/batch_video_baseline/jobs/nodlg-embrace-1280x720-23.976fps_3ff03cae` | `pexels/hug/nodlg-embrace-1280x720-23.976fps.mp4` | 约23.976/382 → 30/478 |
| handshake-5595 | `outputs/batch_video_baseline/jobs/nodlg-handshake-640x360-29.97fps_5595df70` | `pexels/handshake/nodlg-handshake-640x360-29.97fps.mp4` | 约29.97/235 → 30/235 |
| 002 | `outputs/batch_hhi_new55_pilot/clips20-40/jobs/002_27588992` | `002.mp4` | 24/480 → 30/600 |

通常从 job 的 `manifest.json`、`tracking_summary.json`、`tracking_history.pt` 和 `input_30fps.mp4` 入手。girlwalkchat 源在 `inputs/batch_hhi/videos/pexels/handhold/` 与 `inputs/batch_hhi/retry_failed/pexels/handhold/` 曾各核对一份，哈希与 manifest 一致；这是历史已核验记录，不保证今日仍存在。原 AT004 `result.json` 的旧 `/root/projects/GVHMR/...` 合成路径与当前任务内视频应分开核对。

## 六段历史 ID 与重建对照

以下路径均相对 Demo 根，视频不随 Git 上传。每个片段另有 `input_processed.mp4`、`baseline_incam.mp4`、`baseline_global.mp4`、`baseline_compare.mp4`；处理短片不是原始源视频。

| 案例 | 帧段／历史验收帧数 | 历史 ID 短片 | 对照片段目录 |
|---|---|---|---|
| girlwalkchat | 105–195 / 91 | `girlwalkchat/evidence/girlwalkchat_observed_IDs_f105-195.mp4` | `girlwalkchat/identity_break_f105-195/` |
| 008 黑衣 | 245–280 / 36 | `008/black_person_ID2_to_ID4_f245-280/observed_IDs.mp4` | `008/black_person_ID2_to_ID4_f245-280/` |
| 008 蓝衣 | 465–505 / 41 | `008/blue_person_ID1_to_ID5_f465-505/observed_IDs.mp4` | `008/blue_person_ID1_to_ID5_f465-505/` |
| embrace | 285–340 / 56 | `embrace/incam_jump_f285-340/observed_IDs.mp4` | `embrace/incam_jump_f285-340/` |
| handshake-5595 | 0–90 / 91 | `handshake5595/late_entry_f000-090/observed_IDs.mp4` | `handshake5595/late_entry_f000-090/` |
| 002 | 520–550 / 31 | `002_control_candidate/control_f520-550/observed_IDs.mp4` | `002_control_candidate/control_f520-550/` |

S01 报告记载24个输入／重建对照和六段 ID 短片经 ffprobe 检查帧数、30 FPS；本次仅确认这30个文件在本地存在且非空，未重做媒体解码或视觉复核。

## 子问题 × 样本证据矩阵

状态按“已确认现象／候选现象／尚未确认／数据不足／本次未发现”记录，不把根因推断混入状态。

| 编号 | 样本与帧号 | 真人及实际现象 | 状态／缺口 | 后续机制溯源建议 |
|---|---|---|---|---|
| P01.1 框定位 | 008 f478–479 | 蓝衣 ID1 框缩至头部，下一帧 ID5 覆盖身体 | 已确认历史输出框异常；检测器输入缺失 | S02验收后可列 AT005 |
| P01.2 部分遮挡 | girlwalkchat f133；embrace f310–322 | 白外套仍部分可见却无 ID2；embrace 交替缺观测 | 候选现象；检测／关联原因数据不足 | 需真人可见性与历史框逐帧对应 |
| P01.3 遮挡后断轨 | girlwalkchat f132–167 | 白外套 ID2→4；ID3 为背景人 | 已确认轨迹断裂；无关联前框与分数 | 优先窗口125–175，但不在本次启动 |
| P01.4 身份错误关联／交换 | embrace、008 候选 | 尚无同一 ID 转移至另一真人或双向互换的直接确认 | 尚未确认；不能用新 ID 数量代替 | S02 有限检索，可报告未找到 |
| P01.5a 初始选错人 | handshake 等 | 未见足以证明 A/B 选错真人的证据 | 尚未确认 | 面积排序只列机制风险 |
| P01.5b 固定绑定 | girlwalkchat；008 f0–264、479–600 | B=2 不继承白外套 ID4；008 B=4 及 A=1 有未观测时段 | 已确认时段覆盖缺陷 | 查 selection、轨迹传递，不预设下游因果 |
| P01.5c 有效观测 | handshake f0–68 | B=4 还无观测，但 f0 已渲染蓝色 B | 已确认观测／输出不一致；补框机制待查 | 查有效帧、插值、重建和渲染 |
| P01.6 连续性 | 008 f478–479；embrace f313–320 | 历史框突缩及后继 ID；同期橙色人体异常 | 框变化已确认；抖动程度与原因待核验 | 分开历史框、预处理框和3D输出 |
| 正常对照 | 002 抽查0、300、522、530、544、550 | A=1/B=2 对应稳定，ID3 为墙上小图 | 局部候选；无全片视觉 PASS | S02 全片核验，必要时备用005 |

## 尚缺与停止边界

红衣男性（红上衣黑裤）与蓝衣女性（蓝上衣灰裤）、浅灰／白背景、frame 28、黄 ID1／蓝 ID2、播放器约6秒的截图尚无可靠源对应。需画面匹配，不能猜文件名。002 全片、备用005、最终入选源视频与时间映射仍待 S02；不重做全量132份资产摸排。

原历史文件不含跟踪器输入前候选框或置信度，不能用 PT 静态解析恢复不存在的数据。预处理 `bbx_xyxy_video_overlay.mp4` 可能含插值和平滑；历史 ID 短片中的 MISSING 指绑定 A/B 当帧无历史观测，不等于真人一定不在画面。
