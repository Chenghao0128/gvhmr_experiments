# 云电脑人体重建模型部署

归档日期：2026-12-09（Asia/Shanghai）。目标：WHAM、TRAM、SAM 3D Body。用户转交终端指令并回传输出；本聊天无直接服务器连接。

| 项目 | 状态 |
|---|---|
| 只读资源检查 | 用户已执行并回传，尚非模型兼容性验收 |
| 官方部署要求核对 | 已阅读官方文档；具体代码版本在克隆时锁定 |
| 环境管理工具／独立环境 | 未安装，方案待用户确认 |
| 三个模型及其示例 | 未部署，未实测，不宣称模型复现成功 |
| 现有 GVHMR | 目录存在；本轮未检查其解释器和包，不修改 |

- [ENV001 只读检查任务记录](task_cards/ENV001.md)
- [ENV001 用户回传结果与核查限制](results/ENV001.md)
- [部署方案草案及官方依据](DEPLOYMENT_PLAN.md)

本地文档根为 `E:\SAI_work\HHI-model-deployment`，远端为已确认的 `Chenghao0128/gvhmr_experiments`，分支 `main`。仅归档轻量任务和结果；模型仓库、环境、权重及视频保存在云电脑，不复制到实验文档仓库。

这里新增独立模型部署档案，不迁移已有 P01 文档，不改变 S02 验收状态。后续每轮保存任务、执行结果和明确验收状态，提交并核实远端。

## 简化目录与 ENV002

用户已确认简化布局：projects/{GVHMR,WHAM,TRAM,sam-3d-body}、envs/{gvhmr,wham,tram,sam3d_body}、共用cache，以及diagnostics/model_comparison/{inputs,wham,tram,sam3d_body}。现有目录不迁移，新目录尚未创建；环境管理工具位置在实际安装方案中固定。

[ENV002 现有GVHMR环境复用检查](task_cards/ENV002.md)已制定，等待用户执行并回传；不安装依赖或运行模型。此前 DEPLOYMENT_PLAN 是待确认草案，其中管理工具位置不代表已安装。后续方案以本次用户确认的简化结构为基准。
