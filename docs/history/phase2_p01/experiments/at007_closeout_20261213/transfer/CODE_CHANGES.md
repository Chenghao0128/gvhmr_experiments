# 代码变更与回退

2026-12-12；本轮新增独立p01_transfer_prepare.py，SHA-256：7cc3f477e80e3167761a2f06634bc86f847c8e0c721530b2c39d061f5f669080。

实际功能：复用/生成三样本统一检测缓存；验证版本、输入视频和YOLO权重及逐帧BGR哈希；输出原始ID可视化、分段统计和待审核方案；复制已有云端重建脚本作为只读接口快照；校验外部人工身份区间。无ReID推理、自动调参、WHAM或GVHMR三维推理。8项身份区间约束测试通过，云端准备尚未运行。

依赖现有phase2a_v01_r02.py或r03.py，仅使用track_one/config_check；不修改这些文件。新跟踪缓存首次生成在work/AB_auto_v01/tracks，复制完整轻量缓存到本实验tracks目录，避免重跑检测。仅本实验新目录写入。

未修改GVHMR/WHAM生产入口、核心源码、模型权重和环境包。尚未安装任何前置钩子，无需执行环境回滚或git reset。回退就是停止调用该独立脚本，继续使用原batch_two_person.py及原结果；保留本实验目录供追溯，不自动删除缓存。若准备已完成，重复调用会停止以保护产物。

后续重建封装必须根据reference_code真实源码定稿，并追加文件/差异/开关/回退记录。本文件不把尚未写出的3D封装声称为已实现。


## 2026-12-12 云端重建封装与人工核验映射

新增独立 p01_transfer_render.py、cloud_run/run_all.sh、cloud_run/collect_delivery.py、identity_plans/*.json、make_identity_review.py 与 CLOUD_RENDER_HANDOFF.md。渲染封装已按同步回来的 batch_two_person.py 实际 worker 接口核对；主干及权重未改动。推理只在云端原 gvhmr 环境执行；固定输入/代码哈希、种子与同样本相机，039 同输入角色复用预测。计划为抽帧人工核验迁移，保留未核验区间风险，并非自动承接器成功。回退：停用独立包装，恢复原入口，无 git reset/包卸载/删除历史操作。已通过 5 项输入约束测试及三样本实际缓存映射校验；尚未在本机运行模型，云端渲染结果待执行回传。


## SimpleVO 失败后的独立相机回退

新增 cloud_run/resume_transfer_static_retry.py 与 collect_transfer_retry.py。云端日志确认 024 moving control 成功，019/039 在 SimpleVO 的 None 相对位姿调用 matrix() 处失败。独立封装在 P01_transfer_v01_static_retry 新目录中对 019/039 的 control 和 verified_link 同时使用 static；保留原失败输出、输入视频与检测缓存、人工身份映射、核心代码、权重和环境。024 保留 moving，复用已成功 control，仅继续 verified_link。元数据记录原相机与新假设，交付表逐样本列出相机。回退为停用新增脚本继续原输出；无删除或覆盖历史操作。新增脚本通过语法校验；本地不运行任何模型，实际质量待云端执行及视频复核。
