# WHAM已有结果与AB_auto时间轴复核

本轮仅读取已有结果并生成可视化，没有重跑WHAM或任何3D模型。正式比较目录：wham_compare/run_20261211T155845_503180Z/，包含comparison_manifest.json及两样本timestamp_alignment.csv/json、WHAM分段统计、逐帧四宫格和5fps慢放视频。慢放播放速度不是原始时间，原时间写在画面和CSV中。

## 时间轴与证据限制

| 样本 | AB处理片 | WHAM已有输出 | 本次映射 |
| --- | --- | --- | --- |
| girlwalkchat | 298帧，30fps | 298帧，30fps | 两视频解码POS_MSEC一致，目标f132–172最近邻均同号，时间误差0ms。已核查本次窗口中有缓存哈希的f0/132/133/166/167源像素一致。 |
| 008 | 601帧，30fps | 600帧，29.97fps | 按解码POS_MSEC最近邻；f476–479映射WHAM f476–479，分别相差+15.88/+15.92/+15.95/+15.98ms。相同编号是映射计算的结果，不能当作通用规则。 |

WHAM原始输入008.mp4的容器元数据/PTS尚未从云端导出，目前使用已有output.mp4的时间轴作为代理。首帧和关键动作目视可对应，但不宣称已完成源输入的严格逐帧认证。本地008源图在所查f0/478/479的BGR哈希与云端缓存不符；这不改变已生成的云端自动计划，本次只作参考图叠加，不在这些本地图上重新提特征或改自动关联结论。云端首次开发已通过17个记录哈希。文件版本或解码差异待cloud_metadata核实。

## girlwalkchat：同ID换人确实存在

f0中，WHAM ID0位于白外套人物、ID1位于棕色风衣人物。f132仍可核查这两条轨迹。f168的ID1框中心约(346.1,574.7)，位于前景棕色风衣一侧；f169的同一ID1中心突然变为(183.4,558.7)，关键点及已有mesh对应后景白外套，而ID6在前景棕色风衣处新起。f170仍保持该状态，f171只剩ID6，f172白外套出现新ID7。

因此，至少这些已核验帧的真人路径应写为：棕色风衣由早期ID1到f169后的ID6；白外套早期ID0，恢复时短暂被旧ID1接管，随后为ID7。不能照旧报告把0→6当作同一人，也不能声称“WHAM无跨人换身份”。已出图：girlwalkchat/comparison_f000.jpg、comparison_f168.jpg、comparison_f169.jpg、comparison_f170.jpg、comparison_f172.jpg。

当前AB_auto首版在f169保留A=棕色风衣，白外套ID4未决，没有强行接给A；但B前后自动承接未完成。视觉上都能显示两个人，与是否维护同一真人ID是两项不同指标。WHAM全灰渲染也会掩盖ID互换，必须加ID和真人对应核验。

## 008：局部小框和重复轨迹仍存在

| AB对应帧 / WHAM帧 | WHAM活动ID | 旧蓝衣ID3裁剪边长（像素） | ID3置信度>0.3的关节/下半身关节 |
| --- | --- | --- | --- |
| 476 / 476 | 3、4 | 161.70 | 13 / 2 |
| 477 / 477 | 3、4、5 | 115.36 | 8 / 0 |
| 478 / 478 | 3、4、5 | 112.53 | 8 / 0 |
| 479 / 479 | 4、5 | ID3已结束 | — |

ID4跟随黑衣；f477起ID5对应蓝衣完整人物，但ID3的蓝衣局部轨迹仍保留到f478。故这两帧是蓝衣旧局部观察与新完整观察重叠，不能把3→5直接拼成无冲突单轨。新ID5的裁剪边长在f477/478约381.99/385.85像素，与旧小框形成明显对照。这里的200×scale是WHAM平滑后的正方形裁剪边长，不是YOLO原始框高；不能与ByteTrack框高数值等同。

WHAM原ID1黑衣止f260，ID4从f263起，亦有原生帧261/262空窗；原ID0蓝衣止f54，ID3从f61起，亦有55–60空窗。身份链与有效观测率仍须分别统计，不能以每个保留ID内部无空洞代替真人连续性。已有图见008/comparison_f477.jpg、comparison_f478.jpg。

这些结果不否认WHAM新起完整轨迹后的局部姿态可能更好，但不能推出旧小框消失、身份已经自动接对或问题仅来自GVHMR强制绑定。检测、裁剪、关键点、重建器和渲染同时改变，需做消融才能归因。

## ViTPose与接口可行性

本地GVHMR checkpoints/vitpose/vitpose-h-multi-coco.pth的SHA-256实际计算为50e33f4077ef2a6bcfd7110c58742b24c5859b7798fb0eedd6d2215e0a8980bc，与WHAM报告所列完全相同。上游GVHMR配置也使用同名ViTPose-H；因此“换成WHAM的ViTPose-H”不是已证实的骨干/权重升级。云端两个实际文件的哈希与已部署源码仍需只读导出复核。

从已读取数据看，WHAM keypoints为N×17×3，像素坐标+置信度；bbox为中心x/y及除200的scale，frame_id是原视频索引，另有1024维features。上游GVHMR前处理输入为逐处理帧框、17关节kp2d及图像特征；不能把WHAM features直接当GVHMR图像特征替换，也不能直接复制bbox的归一化scale。

推荐最小改造是独立适配器：按时间映射、同一真人子段选择和重复观察消解，导出GVHMR所需kp2d/像素裁剪尺寸，同时保留native_observed、resampled、interpolated、renderable等区分。ROI的长宽比、额外扩框、置信度语义、坐标回投、左右关节/翻转顺序都要检查。WHAM框已由关键点范围扩大后平滑，若再套GVHMR默认扩框会叠加放大；必须明确统一ROI约定。

## Phase2B建议（仅设计，未执行）

1. 先解决2D身份或安全拒绝审核，不能将当前WHAM整条ID作为身份真值。当前自动开发未通过，暂无新泛化样本可宣布进入3D。
2. 优先验证前置断段封装：固定有效框/关键点，长缺失和高冲突不跨段强插值，分段调用原GVHMR核心，保留片段时间索引和显示掩码。短片段、上下文不足、形状不一致与全局坐标重新对齐都是需验收的新风险。
3. 区分“遮挡期间停止绘制”与“修正了隐藏3D姿态”。只改renderer可减少画面误导，但不是重建质量修复；保存observation_masks.json本身也不会让现有GVHMR网络自动消费掩码。
4. 关键点对照先固定同一批ByteTrack框和相机，比较原生与WHAM实现的裁剪/关键点后处理。若直接导入现成WHAM缓存，应称组合前端对照，不能归因为ViTPose权重更强。A结果、B相机与相同的下游图像特征策略需明确锁定。
5. 008蹲姿是否根治仍未知。旧小框即使在WHAM仍存在；此前GVHMR删除3帧再线性插值未解决，不能把“换前端”或“换断段”写成确定有效。

上游参考实现文件只用于定位接口，云端实际版本待manifest校验。参考：https://github.com/yohanshin/WHAM/blob/main/lib/models/preproc/detector.py ，https://github.com/zju3dv/GVHMR/blob/main/hmr4d/utils/preproc/tracker.py ，https://github.com/zju3dv/GVHMR/blob/main/hmr4d/utils/preproc/vitpose.py ，https://github.com/zju3dv/GVHMR/blob/main/tools/demo/demo.py 。所有原报告、权重、预测产物保持不变。
