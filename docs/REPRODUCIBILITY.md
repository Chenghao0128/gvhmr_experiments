# 复现说明

## 前置条件

本仓库依赖已部署的 GVHMR 环境，不负责分发或安装上游权重与人体模型。

已验证：

```text
GPU: RTX 3090 24 GB
OS: Ubuntu 22.04
Python: 3.10
PyTorch: 2.3.0+cu121
Torchvision: 0.18.0+cu121
NumPy: 1.23.5
PyTorch3D: 0.7.6
```

## 安装位置

建议将本仓库作为 GVHMR 的旁路实验仓库，或将 `scripts/` 复制/软链接到 GVHMR 根目录下。脚本会导入 `hmr4d` 和上游 demo 模块，因此运行目录必须能够访问完整 GVHMR 源码。

## 环境检查

```bash
conda activate gvhmr
python scripts/check_environment.py
python scripts/batch_two_person.py --check
```

## 双人基线

```bash
python scripts/batch_two_person.py \
  --input-dir /path/to/input_videos \
  --output-root /path/to/baseline_outputs \
  --camera moving \
  --max-side 1280
```

真实固定机位可使用：

```bash
python scripts/batch_two_person.py \
  --input-dir /path/to/input_videos \
  --output-root /path/to/static_outputs \
  --camera static \
  --max-side 1280
```

不要把移动相机的静态重试解释为真实世界恢复。

## 质量导出

```bash
python scripts/export_hhi_quality.py \
  --job /path/to/job \
  --output-dir /path/to/quality \
  --identity-A "person A" \
  --identity-B "person B"
```

## Girlhug V08

`rebuild_girlhug_v08.py` 是样本级可复现实验链，包含固定帧窗口和样本专用门槛。它用于复现实验结论，不应直接作为通用批处理器。

## 不进入 Git 的内容

- 原始/处理视频；
- SMPL、SMPL-X 模型；
- GVHMR、HMR2、ViTPose、YOLO 等权重；
- `.pt/.pth/.ckpt/.npz` 实验输出；
- 大体积渲染、缓存和 conda 环境；
- 任何不具备再分发许可的第三方资产。

## 版本与追溯

正式交付应记录源视频 SHA256、脚本版本、参数、相机假设、模型版本、人物映射、低质量窗口和全部文件 SHA256。Manifest 成功只证明文件未被修改，不证明动作几何正确。

