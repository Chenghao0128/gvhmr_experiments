# AT002 回传研究结果存档

> 来源：用户于2026-12-09补充的《AT001 / AT002 原始任务卡及研究结果存档》。按用户提供的存档原文提取；未取得另一份独立服务器报告附件，未重新运行或验收实验。完整原文见 [来源存档](../../sources/AT001-002-Archive.md)。

> 历史状态：用户提供的存档记载“已完成、已验收”。配置判断与历史运行日志确认的限制继续保留。

## 二、AT002 Work 回传结果

**报告名称：** HHI-P01-AT002 实际跟踪器配置与轨迹关联机制摸排报告

**检查范围：**

- 服务器：`qibhdw0uqcikkdp`
- 项目代码：`ee960bb`
- Python 环境：`/home/dexcel/chenhao_hhi/envs/gvhmr`
- Ultralytics：`8.2.42`
- 检查方式：只读代码与配置检查。
- 未运行模型或视频。

### 2.1 实际使用的跟踪器

项目调用：

`self.yolo.track()`

没有显式传入 `tracker=`。

根据已检查的 Ultralytics 8.2.42 默认配置：

`ultralytics/cfg/default.yaml:126`

默认跟踪配置指向：

`botsort.yaml`

配置文件存在：

`ultralytics/cfg/trackers/botsort.yaml`

因此，按照已检查的代码和配置，当前使用的是：

**BoT-SORT。**

配置加载证据链：

1. `hmr4d/utils/preproc/tracker.py:24–33`
2. `ultralytics/engine/model.py:475–482`
3. `ultralytics/engine/model.py:429–437`
4. `ultralytics/cfg/default.yaml:126`
5. `ultralytics/trackers/track.py:29–45`
6. `ultralytics/cfg/trackers/botsort.yaml:4–18`

重要限制：

`model.predict()` 还会合并模型自身的 `self.overrides`。

本次没有取得权重的覆盖参数或历史运行记录。

因此：

- BoT-SORT 是根据当前代码和配置得到的高可信判断。
- 不能声称每一次历史运行均已通过运行时日志确认加载该 YAML。

### 2.2 实际读取到的跟踪参数

| 参数 | 数值 | 作用 |
|---|---:|---|
| conf | 0.5 | YOLO 检测过滤阈值 |
| classes | 0 | 仅检测人物 |
| tracker_type | botsort | 跟踪器类型 |
| track_high_thresh | 0.5 | 第一轮高分检测关联阈值 |
| track_low_thresh | 0.1 | 第二轮低分检测关联下界 |
| new_track_thresh | 0.6 | 创建新轨迹的最低检测分数 |
| track_buffer | 30 | 失踪轨迹保留窗口 |
| match_thresh | 0.8 | 第一轮轨迹匹配阈值 |
| gmc_method | sparseOptFlow | 稀疏光流相机运动补偿 |
| with_reid | False | 不启用外观特征匹配 |

配置依据：

`botsort.yaml:4–18`

其中 `track_buffer=30`，根据当前源码按30 FPS初始化，约为1秒的失踪保留窗口。

具体计算依据：

`ultralytics/trackers/byte_tracker.py:241–250`

### 2.3 重要发现一：没有启用 ReID

配置：

`with_reid: False`

当前流程没有利用人物服装、外观特征进行身份匹配。

关联主要依赖：

- 检测框重叠程度。
- 卡尔曼运动预测。
- 检测置信度融合。
- 相机运动补偿。

另外，当前安装版本的初始化源码注明 ReID 尚未支持，并没有实际建立编码器。

相关代码：

`ultralytics/trackers/bot_sort.py:151–161`

`ultralytics/trackers/bot_sort.py:167–190`

因此不能将当前跟踪器描述成正在使用衣着外观维持身份。

对 HHI 的潜在影响：

- 两人拥抱时，人体框高度重叠。
- 两人交叉时，运动轨迹接近。
- 遮挡后重新出现时，运动预测可能不准确。
- 服装外观信息没有参与身份关联。

这些属于机制局限和研究假设，不是已经验证的故障原因。

### 2.4 重要发现二：检测 conf 与第二轮关联存在交互

当前项目调用 YOLO 时：

`conf=0.5`

BoT-SORT 配置：

- `track_low_thresh=0.1`
- `track_high_thresh=0.5`

按照检查到的调用链，检测阶段先过滤低于0.5的检测框。

这意味着：

原本希望通过第二轮关联利用0.1至0.5之间低分检测框恢复轨迹，但这些检测框已经在进入跟踪器之前被过滤。

因此，第二轮关联逻辑虽然存在，但通常没有这一分数区间的检测框作为输入。

证据依据：

- `hmr4d/utils/preproc/tracker.py:28`
- `ultralytics/engine/model.py:479–482`
- `ultralytics/trackers/byte_tracker.py:261–279`
- `ultralytics/trackers/byte_tracker.py:309–314`

可能影响：

1. 人物被短暂遮挡。
2. 检测置信度下降。
3. 低分检测框被提前过滤。
4. 第一轮关联失败。
5. 轨迹进入 Lost。
6. 后续人物重新出现时，可能建立新的 Track ID。

这是 AT002 最值得进一步验证的机制风险。

但本次没有运行视频，不能证明历史身份切换就是由该机制造成的。

### 2.5 重要发现三：Track ID 如何维持

根据实际安装版本源码，BoT-SORT 的轨迹关联过程如下。

**第一步：预测位置**

每帧对已有和暂时丢失的轨迹进行卡尔曼预测。

相关代码：

`byte_tracker.py:288–295`

`bot_sort.py:163–165`

**第二步：相机运动补偿**

根据 Sparse Optical Flow 估计相机运动，辅助轨迹预测。

相关代码：

`bot_sort.py:193–195`

**第三步：第一轮关联**

将高分检测框与已有轨迹进行匹配。

关联距离主要依据检测框 IoU，并融合检测置信度。

通过线性分配完成匹配。

成功匹配时更新原轨迹。

如果失踪轨迹重新匹配成功，可以沿用原来的 ID，即 `new_id=False`。

相关代码：

`bot_sort.py:177–191`

`byte_tracker.py:297–308`

**第四步：第二轮关联**

使用低分检测框与第一轮未匹配的活跃轨迹再进行 IoU 匹配。

配置匹配阈值为0.5。

但当前项目的检测 `conf=0.5`，使低于0.5的检测框无法进入该阶段。

相关代码：

`byte_tracker.py:267–275`

`byte_tracker.py:309–323`

**第五步：轨迹丢失**

未匹配的活跃轨迹标记为 Lost。

超过 `max_time_lost` 后移除。

相关代码：

`byte_tracker.py:325–329`

`byte_tracker.py:348–360`

**第六步：新轨迹创建**

未匹配检测框达到：

`new_track_thresh=0.6`

就可以调用 `activate()` 创建新的 Track ID。

相关代码：

`byte_tracker.py:341–347`

`byte_tracker.py:103–114`

### 2.6 重要发现四：相机运动补偿

配置：

`gmc_method=sparseOptFlow`

当前 BOTSORT 会创建 GMC 模块，并在关联前调用 `gmc.apply()`。

相关代码：

- `bot_sort.py:161`
- `byte_tracker.py:291–295`
- `gmc.py:65–68`
- `gmc.py:97–104`
- `gmc.py:294–329`

具体采用：

稀疏光流估计帧间相机运动。

它用于辅助目标位置预测，并不负责判断人物身份。

因此，虽然代码路径已经启用 GMC，但不代表每一段视频的运动估计都准确。

---

## 三、AT002 尚未确认的问题

1. YOLO 权重携带的 `self.overrides` 是否覆盖默认 tracker。
2. 历史运行是否全部使用本次检查到的配置。
3. 某次具体身份切换究竟由检测漏失、IoU 错配、运动补偿误差还是新 ID 创建引起。

本次任务没有核验具体视频，也没有开展因果实验。
