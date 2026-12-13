# P01跨样本受控重建实验 v01

用户于2026-12-12批准：把已有身份切分/承接成果迁移到024、019、039，先人工核验2D身份，再做同输入GVHMR control / verified_link对照。本实验与AB_auto全自动冻结/泛化评估分开；人工判断不作为自动泛化成绩。

## 样本与固定条件

| 样本 | 类型 | 重点帧 |
| --- | --- | --- |
| 024_7f49118a | 第三人遮挡、轨内换人 | f400–440 |
| 019_fcc23570 | 双人交叉、同ID互换、多碎片 | f220–310、385–520 |
| 039_1f791160 | 同ID恢复及背景观众拒绝回归 | 全片，重点f60–85、145–170、540–555 |

本地既有manifest显示三条都是600帧、1280×720、30fps、moving相机。云端仍以实际manifest校验，不能静默改相机模式。统一YOLOv8x conf0.1、IoU0.7、imgsz640、classes0、max_det300、agnostic_nms=false，ByteTrack buffer30、high0.5、low0.1、new0.6、match0.8。先复用AB_auto_v01/tracks中的完整匹配缓存，仅在不存在时生成。模型、视频、逐帧检测缓存必须相同。

## 两组对照（尚未执行3D）

- control：基于这次新缓存，按累计归一化框面积选择固定A/B原ID，保留既有GVHMR缺失处理。
- verified_link：只改变身份轨迹绑定：允许同一原ID按不同时段归给不同真人，允许同人多ID承接。外部identity_plan.json逐段记录证据；未确定的段不强拼。保持原缺失处理，以隔离身份绑定这一因素。
- A输入完全不变时复用A预测；有变化则重算。移动相机缓存须锁定并在两组复用、核对SHA；不把不同相机输出混作身份修复收益。
- 首轮不同时引入异常框过滤、新关键点实现或新断段推理。先验证已有承接是否迁移，再单独在典型样本增加断段消融。
- 不删除原视频帧、不压缩时间轴；观察缺失由mask记录，后端插值不能计为真实观测。
- GVHMR核心/权重不改，原输出不覆盖。重建调用封装将在实际云端pipeline源码核实、2D方案校验后定稿，当前脚本不含3D入口。

## 立即执行：准备三条新缓存与原始ID复核证据

本地文件：E:\SAI_work\云电脑文件\P01_transfer_v01\p01_transfer_prepare.py

上传到云端：/home/dexcel/chenhao_hhi/diagnostics/HHI-P01-AT007/p01_transfer_prepare.py

已有phase2a_v01_r02.py须保留在同目录；脚本也兼容已存在的r03，仅复用统一检测跟踪函数，不运行自动承接。

```bash
"$HOME/chenhao_hhi/envs/gvhmr/bin/python" "$HOME/chenhao_hhi/diagnostics/HHI-P01-AT007/p01_transfer_prepare.py" prepare
```

云端输出：/home/dexcel/chenhao_hhi/work/P01_transfer_v01/

完成标志：TRANSFER_PREPARE_COMPLETE。输出包含tracks/<case>/全片及窗口带原始ID视频、图集、完整缓存、每ID分段统计、未通过审核的identity_plan.template.json；reference_code/包含原有batch_two_person.py及可找到的已有AB_link脚本源码副本，供下一步按真实接口生成重建封装。原项目代码不变。

同步：将云端/home/dexcel/chenhao_hhi/work/P01_transfer_v01/整个目录的内容复制到本地E:\SAI_work\云电脑文件\P01_transfer_v01\内，保留本地脚本、实验方案等文件，不打包，不混入旧跟踪ID。

下一步读取新ByteTrack的实际真人对应，填写独立identity_plan.json，校验同人同帧唯一与同一观察不可重复分配，然后按样本依次执行受控重建。人工映射是显式实验输入，不写进通用算法逻辑。若新跟踪本来稳定，保留“无需承接”结果，不人为制造改进。

## 验收

1. 2D：同一真人前后对应、轨内换人切分、观众/第三人拒绝、缺失观察区间。
2. 3D：同时间轴INCAM前后对照，身份是否跳转、遮挡后是否恢复正确真人、正常区间是否新增退化。
3. 指标：真实观测覆盖率，已核验窗口误关联/漏接位置，身体关节旋转步长P95/最大值，并区分全片与相邻帧均有真实观察的统计。指标改善不能代替真人对应。
4. 全局位置、接触和隐藏姿态正确性单独说明，本轮不能据此宣布P03/P04已解决。停止绘制不等于修复了隐藏3D动作。

## WHAM联动边界

现有WHAM作为独立对照和接口参考，不作为身份真值。已核查girlwalkchat WHAM ID1轨内换人、008 f477–478三个活动ID及局部小框；GVHMR本地ViTPose-H权重哈希与WHAM报告一致。因此本轮迁移重点为身份绑定和后续断段，不把同权重当骨干升级。详见../AB_auto_v01/wham_compare/WHAM_P01_RECHECK.md。
