# 从选色、抓取到放置

[项目首页](../README.md) · [评测协议](../evaluation/README.md) · [模型对照](experiments.md)

## M04 的两次选色

指令为 “Pick up the green cube and put it inside the pink cup.” 两段视频来自同一次 M04 20k 运行。画面左侧为顶视，右侧为腕视。

| [▶ 正确选绿](https://zhantaicigu.github.io/2691e38816708a9e9b/preview/green.mp4) | [▶ 误选蓝块](https://zhantaicigu.github.io/2691e38816708a9e9b/preview/blue.mp4) |
| :---: | :---: |
| [![夹爪持有绿色方块](../assets/previews/green.jpg)](https://zhantaicigu.github.io/2691e38816708a9e9b/preview/green.mp4) | [![夹爪持有蓝色方块](../assets/previews/blue.jpg)](https://zhantaicigu.github.io/2691e38816708a9e9b/preview/blue.mp4) |

![两段录像都将方块放入粉杯，仅第一段选中指令指定的绿色方块](../assets/diagrams/selection.png)

第二段中，腕视能看到夹爪内是蓝块。即使夹取与入杯均完成，选色仍有误。录像可以定位任务在哪一步出错，无法单独确定根因是视觉、语言理解还是控制过程。

## M04 的对齐尝试

[![10k 检查点的对齐片段，点击播放](../assets/previews/retry.jpg)](https://zhantaicigu.github.io/2691e38816708a9e9b/preview/retry.mp4)

[▶ 查看 10k 片段](https://zhantaicigu.github.io/2691e38816708a9e9b/preview/retry.mp4)中夹爪反复调整，没有夹起目标。10k 和 20k 场景布局不同。10k 仅有剪辑与运行记录可供本次核对，未获得对应的整段录像。

## M02 的夹爪下限

一次运行的 2,320 个控制周期中有 375 个周期触发下限。控制器把目标限制到 1,858 ticks 附近，编码器记录也到达该值。请求的百分比调整量折算后只相差 1 tick。部分采样画面中方块位于指尖前方或侧面，闭合时没有进入两指之间。仅凭位置记录无法推算接触力。

这个案例提示复查时可以按接近目标、下发闭合指令和首次提起这三个时刻对齐记录。分别查看方块相对指尖的位置、限幅前后的目标以及位置反馈。该配置只描述 M02 的历史运行。[诊断数据](../experiments/M02/gripper.csv)

## 片段来源与使用范围

| 模型 | 片段 | 原片时间（秒） | 本次可复核的材料 |
| --- | --- | --- | --- |
| M01 20k | [蓝块入白杯](https://zhantaicigu.github.io/2691e38816708a9e9b/preview/square.mp4) | 14–44.5 | 顶视与腕视，单次确认案例 |
| M03 20k | [选绿入粉杯](https://zhantaicigu.github.io/2691e38816708a9e9b/preview/pink.mp4) | 149–168 | 顶视与腕视 |
| M04 20k | 正确选绿 / 误选蓝块 | 179–194 / 257–273 | 同一运行，另有完整顶视可作抽样对照 |
| M04 10k | 对齐尝试 | 252–266 | 剪辑时间及运行参数 |

原片时间使用秒数，网页播放器打开的是变速片段。链接指向已公开的 MP4。完整会话视频未纳入 Git。片段经过挑选，不能作为独立试次的分母。
