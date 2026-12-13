# P01 任务卡、结果与验收总表

## 2026-12-13 本轮补充交接

[主交接入口](experiments/at007_closeout_20261213/HANDOFF.md)及[周报结论](experiments/at007_closeout_20261213/RESULTS_AND_WEEKLY_REPORT.md)补充下列最新状态；下方原任务表保留历史日期与来源，不覆盖此前验收原文。

| 事项 | 最新记录 | 状态与边界 |
|---|---|---|
| AT007后续收尾 | [完整阶段历史](experiments/at007_closeout_20261213/AT007_STAGE_HISTORY.md) | 跟踪层限定收尾，T2_conf01作为后续输入；buffer60/T3不采纳；不是P01整体结案 |
| 人工承接迁移 | [实际重建与本地抽查](experiments/at007_closeout_20261213/transfer/review/P01_transfer_visual_review.md) | 三新样本已完成；019抽查有身份纠正收益，024收益有限，039不变回归；人工映射非自动盲测 |
| AB_auto开发 | [开发历史与r02最新日志补记](experiments/at007_closeout_20261213/auto/DEVELOPMENT_HISTORY.md) | girlwalkchat仍未接回，未冻结，不能称自动泛化通过 |
| WHAM联动复核 | [时间轴与身份复核](experiments/at007_closeout_20261213/wham/WHAM_P01_RECHECK.md) | 发现同ID换人及局部重复观察；不是前端替换成功或身份真值 |

本轮归档代码、配置及轻量核验元数据，26项无模型测试通过。原始任务卡在本任务对话上下文可见，本次未将整理报告反标为任务卡原件。旧REVIEW保留原核查范围，新补记不冒充另一次上游科研验收。

---


更新日期：2026-12-09。按用户补充的原始存档和已读取聊天记录登记；归档不重跑实验，不自动推进研究状态。

| 任务 | 任务卡 | 结果 | 验收记录与材料状态 |
|---|---|---|---|
| AT001 | [原卡提取](tasks/AT001/TASK.md) | [回传结果提取](tasks/AT001/RESULT.md) | 本次用户提供的[完整存档](sources/AT001-002-Archive.md)记载已完成、已验收；无独立验收意见原文 |
| AT002 | [原卡提取](tasks/AT002/TASK.md) | [回传结果提取](tasks/AT002/RESULT.md) | 同上；BoT-SORT 仍为配置高可信判断，非逐次历史日志确认 |
| AT003 | 前聊天已取回七段完整卡，尚未单独入库 | [节点交接中的结果摘要](README.md)，独立原报告尚未取得 | 历史交接记载已验收；不以摘要冒充原报告 |
| AT004 | 前聊天已取回七段完整卡，尚未单独入库 | [用户回传报告正文](sources/AT004-Girlwalkchat-Visual-Evidence-Verification.md) | 已完成；原卡与结果独立整理待补 |
| AT004-S01 | 前聊天存在，尚未单独整理入库 | [结果报告](sources/HHI-P01-AT004-S01-Multi-Case-Visual-Evidence.md) | [节点交接](README.md)记录有条件通过；完整独立验收原文尚未单独入库 |
| AT004-S02 | [完整七段任务卡](AT004-S02-TASK-CARD.md) | [完整回传报告](tasks/AT004-S02/RESULT.md)、[证据索引](tasks/AT004-S02/EVIDENCE_INDEX.md) | [最终验收通过（限定范围）](tasks/AT004-S02/REVIEW.md)：AT004视觉证据阶段收尾，002为P01相对稳定对照；该验收时AT005尚未启动 |
| AT005 | [上游正式卡整理稿，非逐字原文](tasks/AT005/TASK.md) | [下游回传报告](tasks/AT005/RESULT.md)、[证据索引](tasks/AT005/EVIDENCE_INDEX.md)、[机制矩阵](tasks/AT005/mechanism_matrix.csv) | 上游聊天中枢已于2026-12-10明确限定范围通过；[次级中枢抽查记录](tasks/AT005/REVIEW.md)仍保留核查边界，最终根因及优化未验证 |
| AT006-A | 本 Work 聊天收到上游正式七段原卡；原文文件待存 | [下游结论报告](tasks/AT006-A/RESULT.md)、[证据索引](tasks/AT006-A/EVIDENCE_INDEX.md)、[工程方案](tasks/AT006-A/ENGINEERING_PLAN.md) | [限定范围验收](tasks/AT006-A/REVIEW.md)：确认NMS为f56–60候选数量减少的直接环节，跟踪及重建效果未验证 |
| AT007 | 上游正式任务卡原文文件待提供，不以结果反推任务卡 | [阶段报告](tasks/AT007/RESULT.md)、[证据索引](tasks/AT007/EVIDENCE_INDEX.md)、[对照指标](tasks/AT007/comparison_metrics.csv) | [周报阶段结论与有限核查](tasks/AT007/REVIEW.md)：跟踪器对照限定范围收尾，人工承接见局部收益；自动化及新样本泛化未验收 |

AT001／AT002 的任务卡、结果均从用户此次提供的合并存档提取；其“原始／回传”身份依据用户存档说明，不代表本次取得了另一份服务器原文件。完整来源及 SHA256 见 [来源记录](sources/AT001-002-PROVENANCE.json)。

下一次接收任务卡和结果时，按[归档约定](ARCHIVING_POLICY.md)在本地保存 Markdown，并提交推送。既有 S01、S02 等文件复用当前路径，不为统一目录重复复制。

## 补充预处理探索（独立于 AT004-S02）

| 实验标识 | 任务卡 | 回传结果 | 核查与验收状态 |
|---|---|---|---|
| handshake5595_crop80_20261209 | 未随结果提供，不事后编造 | [裁去单人片头后重建](experiments/handshake5595_crop80_20261209/RESULT.md) | [阶段性受理](experiments/handshake5595_crop80_20261209/REVIEW.md)：原版处理帧80–234的A/B也均155/155观测；新运行数据来自用户回传，真人对应与incam/global同区间对照待完成 |

该实验不占用 AT005 编号，不替代 S02 的典型异常补充与正常对照全片验收。结果归档、覆盖率核查与完整科研验收分别记录。

