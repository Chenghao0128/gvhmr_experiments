# 首批 13 条 GVHMR 双人基线复盘

## 总体状态

- 首轮移动相机设置：7 条程序完成，6 条 SimpleVO 失败。
- 6 条失败视频以静态相机重试后均完成。
- 静态重试仅说明流程可运行，不代表移动相机世界运动正确。

## 视频分类

| 类别 | 视频 | 主要问题 | 当前处置 |
|---|---|---|---|
| 较好 incam 基准 | HandholdWalk、OldmanHandshake | global 关系或局部姿态仍有问题 | 用作方法对照 |
| 半身/分辨率对照 | Handshake 1920、426 | 同内容降采样处理，腿部观测不足 | 限定用途 |
| 起始人物缺失 | Handshake 640 | 第二人未完整入画时已生成网格 | 裁剪有效起点 |
| 接触遮挡难例 | CoupleHug、GirlHug | 手臂、身份、深度和接触歧义 | 局部诊断与下游补全 |
| 局部姿态异常 | Wedding Embrace | 约 10.5 秒网格和手臂跳变 | 分层诊断 |
| 严重身份问题 | BB7067、GirlWalkChat | 长缺口后跟错人或两模型挤向同一人 | 先修轨迹，不做强平滑 |
| 体形差异 | Adult-child Handhold | 尺度、形体和接触关系困难 | 单独评估 |
| 特殊视角 | OverlookHandshake | 俯拍下 global 失败 | 相机与地面专项 |
| 复杂支撑面 | ShakingHands | 台阶场景不满足单平面 | 禁止盲目压平 |

## 用户视觉复核补充

- CoupleHug：incam 尚可，global 中橙色手未搭到蓝色人物。
- Wedding Embrace：约第 10 秒橙色人物发生识别/姿态跳转。
- HandholdWalk：两人应持续牵手，但 global 前段重叠、后段分离。
- Handshake：global 未能将两人对到握手位置。
- Handshake 5595df70：起始第二人未入镜，global 完全错误。
- OldmanHandshake：蓝色老人错误抬起左手，视角与整体 incam 尚可。
- BB7067：约第 2 秒穿模、身份跳转且 global 未对齐。
- GirlHug：蓝色模型错误转身，global 抱合错位。
- GirlWalkChat：后段两模型重叠到同一人物附近。
- Handhold、OverlookHandshake：global 完全错误。
- ShakingHands：incam 可用，global 握手错位。

## 关键限制

- 1920 握手和 4K 俯拍实际都降至 1280×720 处理。
- 轨迹覆盖率不能替代身份准确率。
- 关键点置信度不能替代关键点正确性。
- 半身、低清和长遮挡缺失的观测不能仅靠调参恢复真实姿态。


## 2026-11-28：补充早期原始记录与逐条诊断

[完整阶段档案](history/single_to_baseline13/README.md)补充单人起点、真实重采样时长、13条数值诊断、原始VO堆栈和材料路径。它是早期阶段记录，不替代本页的后续用户复核，也不表示已完成可靠双人共同世界。
