# P01 云端重建与 AT007 收尾交接

2026-12-12。本地已收到三样本 600 帧统一 ByteTrack 缓存、原始 ID 可视化与实际 pipeline 源码快照；尚未收到本轮 3D 渲染。

## 现在执行

把本地 `E:\SAI_work\云电脑文件\P01_transfer_v01\cloud_run\` 内全部文件上传至云端新建目录 `/home/dexcel/chenhao_hhi/diagnostics/HHI-P01-AT007/P01_transfer_cloud_run/`。

在云端 Bash 终端执行：

```bash
bash "$HOME/chenhao_hhi/diagnostics/HHI-P01-AT007/P01_transfer_cloud_run/run_all.sh"
```

依次完成三样本 control 和 verified_link 双人 GVHMR 推理、INCAM/GLOBAL/合屏渲染、完整性校验及交付目录汇集。全部推理与渲染在云端完成。无需重新生成检测，无需安装依赖。

出现 `TRANSFER_DELIVERY_READY` 后，云端 `/home/dexcel/chenhao_hhi/work/P01_transfer_v01/delivery/` 整目录同步至本地 `E:\SAI_work\云电脑文件\P01_transfer_v01\delivery\`。无需 ZIP。原始完整预测留在云端 `reconstruction/`。

## 本次映射与预期观测数量

| 样本 | control A/B | 核验承接 A/B | 干预 |
|---|---:|---:|---|
| 024 | 589 / 287 | 564 / 566 | 裙装 A=ID1；裤装 B=ID2→ID5；开头 f0–24 混合/不确定框拒绝 |
| 019 | 578 / 409 | 516 / 513 | A 固定女性、B 固定男性，纠正 ID1/ID2 后段互换，女性接 ID3、男性末尾接 ID4；f234–299 双方拒绝 |
| 039 | 600 / 563 | 600 / 563 | A=ID1、B=ID8，输入完全不变，作为不误拼观众的回归组 |

数量减少不等于退化或改进，必须按真人身份与最终渲染评估。拒绝帧仍由原生 GVHMR 插值补齐；本次没有实现掩码感知重建。

这些是依据新 ByteTrack 缓存抽帧核验的人工外部映射；不是自动承接器冻结盲测。抽查之间可能有短时错误或混合裁剪。024 在 f425 后的 ID1 仍是裙装，不沿用旧 BoT-SORT 的身份结论。

## 代码与回退

- `p01_transfer_render.py`：独立 worker 包装；调用源码 SHA-256 固定的既有 `batch_two_person.py`。保存输入、映射、相机、预测与视频哈希；支持已完成阶段恢复。
- `cloud_run/run_all.sh`：核验并安装外部计划，顺序运行对照及处理组，最后汇集结果。
- `cloud_run/collect_delivery.py`：仅收集完成的视频、配置、掩码、日志和复现代码；逐文件 SHA-256。
- `identity_plans/*.json`：人工核验范围、真人描述、拒绝区间、局限及分配记录。
- 未修改 GVHMR/WHAM 主干、模型权重或环境。回退只需停止使用本独立包装，继续原 batch 入口；历史产物不覆盖。

## 上报口径

AT007 跟踪器选型已有结论：延长 ByteTrack buffer 无改善；在线 Deep OC-SORT 未满足采纳门槛；后续沿用 T2_conf01 缓存。人工 A/B 承接在 girlwalkchat、008 上已完成重建；简单框高过滤未根治 008 蹲姿。自动承接器仍未通过 girlwalkchat，不能冻结或宣称已解决自动泛化。

本轮新增三样本渲染用于补充人工核验承接的跨样本迁移证据。待实际视频返回后核验身份连续性、错拼、插值区间和动作质量，再提交最终 AT007 汇报。WHAM 对照不能替代本轮实证，也没有在这里执行 WHAM 前端替换。
