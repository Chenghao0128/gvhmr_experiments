# AT007 收尾与 P01 接续归档（2026-12-13）

入口：[HANDOFF.md](HANDOFF.md)；汇报稿：[RESULTS_AND_WEEKLY_REPORT.md](RESULTS_AND_WEEKLY_REPORT.md)；新增迁移的详细验收：[transfer/review/P01_transfer_visual_review.md](transfer/review/P01_transfer_visual_review.md)。

本目录是从用户本地项目挑选的文本/代码归档，非可独立运行的GVHMR工程，不含第三方依赖、权重、视频、PT、完整跟踪JSONL或运行日志。原件路径、字节SHA-256见 [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json)，原始大体积证据仍在交接列出的本地/云端目录。

## 状态

- AT007跟踪层限定范围收尾；后续输入沿用T2_conf01。旧AT007 RESULT/REVIEW保持原样，本目录补充后续自动化、WHAM及新迁移结果。
- 人工核验承接在girlwalkchat、008有局部收益；019新样本抽查纠正男女身份，024收益有限；039输入与预测不变。
- 自动承接r02未解决girlwalkchat，不冻结，不宣称自动泛化；r03脚本在库不代表其实际云端开发运行已完成。
- 新迁移交付111项哈希通过，18视频各600帧；35个INCAM时间点抽查，不是全片真值。019/039 static是SimpleVO失败后的回退，不评价真实相机运动。

## 目录与版本

`AT007_STAGE_HISTORY.md` 与 `auto/DEVELOPMENT_HISTORY.md` 保留历史正文，顶部最新补记优先。`AT007_EXTERNAL_EVIDENCE_INDEX.md`、实验方案和WHAM报告中的旧相对路径以其原件目录解释，不保证在Git中直接可点击；不要把这些外部引用误认成文件丢失。

`transfer/delivery_metadata/TRANSFER_RESULTS_PENDING_VISUAL_REVIEW.md` 是云端汇集时的原件，当时待视觉复核；最新复核以 `transfer/review/P01_transfer_visual_review.md` 为准。`transfer/original_moving_identity_plans/` 保留原计划，`retry_identity_plans/` 记载019/039的static变更。024 JSON重新排版导致字节哈希不同，原执行字节已单独保存，详见审阅记录。

## 代码部署与回退说明

代码按来源分组保存，而不是擅自修改运行逻辑：

- `code/auto/`：首版、r02、r03、开发诊断、WHAM比较和输入准备。
- `code/at007/`：检测跟踪对照、人工AB承接及008过滤封装。
- `code/transfer/`：准备、人工计划校验、原生worker推理/渲染、static回退与汇集。
- `code/review_delivery.py`：本地读取既有视频的解码/抽帧核验，无模型推理。

原云端实际运行位置为 `/home/dexcel/chenhao_hhi/diagnostics/HHI-P01-AT007/`，transfer云端运行包位于其中 `P01_transfer_cloud_run/cloud_run/`。准备脚本按原约定需要同目录的phase2a r02/r03 helper；复现前应按交接恢复这些实际相对关系并核验版本，不直接将归档子目录当作GVHMR根目录运行。

模型运行已完成，不因本次Git归档重新执行prepare/run_all/retry。任何复现实验必须用新输出目录或确认其输入与现有阶段完全一致，遵守禁止覆盖历史的保护。回退只需不使用这些独立封装，继续原batch入口；未修改GVHMR核心/权重，没有环境安装/卸载或删除操作。

## 本次归档验证

2026-12-13在本地仅运行无模型检查：所有归档Python语法、JSON解析通过；r03合成/约束测试13项、准备计划校验测试8项、渲染输入约束测试5项，共26项通过。没有重跑模型、重建或新泛化测试。静态回退及汇集脚本本次通过语法检查，真实云端执行结果来自已同步交付。

历史正式任务卡原文在本任务对话中可见；本目录交接与汇报是整理稿，未将反推或重写稿标为原始任务卡。后续如需逐字任务卡归档，应从该原文提取并保留后续“允许补环境/前置代码改造”的授权变化。
