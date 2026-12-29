# 实验导航

[项目首页](../README.md) · [E1 / E2](E1_E2/) · [M01](M01/) · [M02](M02/) · [M03](M03/) · [M04](M04/)

| 文件 | 统计方法 |
| --- | --- |
| [runs.csv](runs.csv) | 每次训练的全局划分、帧数、验证最低值与末值、总耗时、分配器显存峰值。公开编号留空代表未提供该版推理包 |
| 各版 loss.csv | `end_step` 为窗口末步，`mean_loss_100_updates` 为连续 100 个训练损失的算术平均，共 200 行。不同窗口没有重叠 |
| 各版 sampling.csv | `episodes_total` 包括全部划分，`updates` 只统计训练日志中实际抽到该来源的更新次数 |
| 验证 CSV | 每版 80 行，每 250 步一次。[M01](../evaluation/model_1_validation.csv) 和 [M03](../evaluation/model_2_validation.csv) 沿用原有记录，另列 [M02](M02/validation.csv) 与 [M04](M04/validation.csv) |
| [timing.csv](timing.csv) | 每个所选会话一行，控制周期由相邻周期起点计算。主机推理时间含调用开销。周期数不代表独立试次 |
| [M02 夹爪诊断](M02/gripper.csv) | 单次历史运行的目标下限、触发次数和位置统计。没有力或负载测量 |

[公开两版运行参数](index.json)与[完整录像清单](media_manifest.json)保留原始定义。后者的文件状态描述完整顶视和腕视录制，公开的剪辑片段另见[案例说明](../docs/failure_analysis.md)。四版训练损失采用历史日志汇总，未重新训练。未包含设备标定、逐帧动作日志或主机路径。
