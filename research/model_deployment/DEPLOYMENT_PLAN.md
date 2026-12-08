# 多模型部署方案草案

状态：**待用户确认，未执行安装**。依据2026-12-09用户回传资源和当日读取的官方仓库文档。用户采用转交指令、回传输出方式，不提供远程直连。

## 目标与范围

只准备官方推理及少量示例，不训练模型、不下载训练数据集、不替换 GVHMR 模块、不修改驱动或现有基线。依次记录源码版本、环境、资产来源、导入检查、GPU实际计算、示例输入输出和阻塞原因。

## 官方依据与区别

| 模型 | 官方要求摘要 | 部署判断 |
|---|---|---|
| WHAM | INSTALL 使用 Python3.9、PyTorch1.11、CUDA11.3，涉及 ViTPose、DPVO 编译；README 允许 estimate_local_only 跳过 SLAM | 旧依赖在 Ada 上需实测，不能单凭驱动新就认定全部兼容。可先验证局部人体重建，再单独验收世界轨迹 |
| TRAM | Python3.10；install.sh 写 torch2.4.0、cu118，并需编译其修改的 DROID-SLAM | 优先部署候选；关联依赖须锁定匹配版本，不能无审阅直接一键执行整个脚本 |
| SAM 3D Body | Python3.11，Detectron2 指定提交，PyTorch版本由用户按官方说明选择；HF checkpoint需申请权限 | 权限申请可与环境准备同期进行；先基础推理，MoGe／SAM3按实际路径需要另记 |

WHAM 和 TRAM 均涉及需注册获取的 SMPL／SMPLify 资产；已有 GVHMR 资产未证明满足版本、文件与许可条件，复用前逐项核对。SAM 3D Body 使用 MHR，属于单图人体网格恢复，不能直接按完整视频跟踪或世界轨迹系统验收。推理输出与人体表示的对齐属于后续对照任务，本轮不实施转换。

官方链接：
- [WHAM 安装](https://github.com/yohanshin/WHAM/blob/main/docs/INSTALL.md)
- [WHAM 示例与数据获取](https://github.com/yohanshin/WHAM)
- [TRAM README](https://github.com/yufu-wang/tram)
- [TRAM install.sh](https://github.com/yufu-wang/tram/blob/main/install.sh)
- [SAM 3D Body 安装与权限](https://github.com/facebookresearch/sam-3d-body/blob/main/INSTALL.md)
- [SAM 3D Body 模型与 MHR](https://github.com/facebookresearch/sam-3d-body)
- [NVIDIA Ada 兼容性](https://docs.nvidia.com/cuda/ada-compatibility-guide/)
- [NVIDIA CUDA兼容性](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)

读取的GitHub文件 blob：
- WHAM INSTALL：d885100e3c61167767ca12fbfe32d0d504a341af
- WHAM README：4c5b46b401c3deb797c5cfb3777be333c53eba18
- TRAM README：69295311601cd9c4e3d737c91f6eba65c77ed08f
- TRAM install.sh：d28134ca8815b9f9484b0f7c803a864f555e305e
- SAM 3D Body INSTALL：02ca7236b0407c3667d80c00910c6a4c54aa371e

这些是读取文件的blob，尚不是云电脑锁定的仓库提交。

## 拟建目录与安装方式

沿用用户已有根路径，各模型隔离：
- 源码：`/home/dexcel/chenhao_hhi/projects/WHAM`、`TRAM`、`sam-3d-body`。
- 环境：`/home/dexcel/chenhao_hhi/envs/wham`、`tram`、`sam3d_body`。
- 用户级环境工具建议放 `/home/dexcel/chenhao_hhi/tools/miniforge3`。
- 日志及小型自测输出分别放已有 logs、diagnostics 根下的模型子目录。
- 依赖／模型下载缓存集中放已有 cache，避免重复副本。

Miniforge 为拟议工具，尚未安装。首阶段补查架构、编译工具、现有解释器和网络，审核安装器来源后安装用户级管理工具；不修改系统 Python、不改 .bashrc、不用 sudo，不自动同意需用户账户接受的条款。

## 拟议顺序

1. 用户确认目录、管理工具及下载范围；形成正式基础环境任务卡。
2. 准备工具和 TRAM 独立环境，分步验证 PyTorch GPU计算及扩展编译。
3. 同期由用户申请 SAM 3D Body HF访问，准备独立Python3.11环境。
4. WHAM 先明确旧依赖与Ada扩展兼容策略，若改变官方栈需说明差异，不悄悄升级包。
5. 分别取得依赖可导入、示例推理完成、输出可查看三个层级的结果，不以 pip 成功作为全部通过。
6. 后续同输入、多问题实测另立任务，不在本轮承诺哪个模型效果更优。

安装和大文件下载均未获本阶段执行授权，本文件不构成已执行或验收记录。优先级只是当前建议；若某模型受权限阻塞，应记录阻塞并在获批范围内继续其他准备。

## 交付与验收

每轮保存任务卡、实际命令和日志路径、环境锁定信息、结果及明确限制，本地 Markdown 与已确认 Git 远端同步。账号密码和HF token由用户在云电脑本地处理，不回传或入库；权重和大视频只记路径。部署完成还需以实际模型示例验收。
