# π0.5 Post-Training and Real-World Manipulation on SO-101

**SO-101 机械臂上的视觉语言动作模型后训练与真机抓放**

[实机录像](#实机录像) · [公开数据与权重](#公开数据与权重) · [快速开始](#快速开始) · [系统架构](#系统架构) · [实验结果](#实验结果) · [部署指南](docs/deployment.md)

我用主从机械臂采集顶视、腕视图像和六轴动作，从官方 `pi05_base` 出发完成四版全参数后训练。这里记录了机械臂如何根据指令选取方块、放入指定容器，以及它在哪些步骤会出错。

*Four π0.5 fine-tuning runs on SO-101. Start with **M03 (public Model 2)** for the [89 demonstrations](https://huggingface.co/datasets/zhuantai/so101-pi05-latest-ab), [training code](training/model_2/train.py) and [20k inference weights](https://huggingface.co/zhuantai/so101-pi05-model-2-20k).*

## 实机录像

| M01 · 蓝块放入白色方杯 | M03 · 从多色方块中选绿，放入粉杯 |
| :---: | :---: |
| [![M01 抓起蓝块，左侧为顶视，右侧为腕视](assets/previews/square.jpg)](https://zhantaicigu.github.io/2691e38816708a9e9b/preview/square.mp4) | [![M03 在干扰色块中夹起绿块，左侧为顶视，右侧为腕视](assets/previews/pink.jpg)](https://zhantaicigu.github.io/2691e38816708a9e9b/preview/pink.mp4) |
| [▶ 播放双视角录像 · 10 秒 · 3×](https://zhantaicigu.github.io/2691e38816708a9e9b/preview/square.mp4) | [▶ 播放双视角录像 · 11 秒 · 1.75×](https://zhantaicigu.github.io/2691e38816708a9e9b/preview/pink.mp4) |

两段录像均使用 20,000 步检查点。左侧顶视画面显示目标和容器，右侧腕视画面显示夹爪对齐、夹取和释放。录像来自连续运行中的选段，暂未按统一协议统计真机成功率。

## 公开数据与权重

| 版本 | 下载与训练入口 | 示范组成 | 训练 / 验证 / 测试 |
| --- | --- | --- | --- |
| M01 · `--model 1` | [推理权重](https://huggingface.co/zhuantai/so101-pi05-model-1-20k) · [训练代码](training/model_1/train.py) | 初次采集 100 条，原录制目录已失效 | 80 / 10 / 10 |
| M03 · `--model 2` | [推理权重](https://huggingface.co/zhuantai/so101-pi05-model-2-20k) · [训练代码](training/model_2/train.py) | [重新采集后入选的 89 条](https://huggingface.co/datasets/zhuantai/so101-pi05-latest-ab)，共 42,286 帧 | 79 / 5 / 5 |

**复现公开数据实验请选择 M03。** 命令行按发布顺序编号，`--model 2` 对应 M03。历史 M02 属于另一组实验。两份推理包各约 12.49 GiB，使用各自的归一化参数。[固定版本与下载命令](docs/模型数据关联.md)

### 四版实验如何衔接

| 实验 | 示范组成 | 研究问题 | 资料 |
| --- | --- | --- | --- |
| [M01](experiments/M01/) | 放杯 50 + 堆叠 50 | 后训练如何改变动作预测误差？ | [离线评测](evaluation/model_1_historical_offline_results.json) |
| [M02](experiments/M02/) | 原堆叠 50 + 新 B 28 + 新 C 29 | 夹爪到达闭合下限，为什么仍可能抓空？ | [夹爪诊断](docs/failure_analysis.md) |
| [M03](experiments/M03/) | 重采放杯 50 + 堆叠 39 | 如何从公开示范重建训练过程？ | [数据卡](data/README.md) |
| [M04](experiments/M04/) | 复用 M03 的 50 条放杯示范 | 单独训练放杯后，选色与放置会怎样出错？ | [案例对照](#选色与放置) |

四版清单合计 346 行，按轨迹数据摘要去重后有 **246 份不同的轨迹数据**。M01 和 M02 共用 50 条，M03 和 M04 也共用 50 条。目前 M02 和 M04 只提供实验记录。

[早期 E1 / E2 动作专家实验](experiments/E1_E2/) · [研究历程](docs/research_history.md) · [数据划分与复用](docs/dataset.md)

## 系统架构

![训练与部署两条流程，分别从采集到导出、从观测到机械臂执行](assets/diagrams/system.png)

- **训练**　模型根据双视角图像、语言指令和状态预测 50 步动作。四版各训练 20,000 步，合计 80,000 次更新。单卡 RTX PRO 5000 上记录的 FP32 训练显存峰值约为 53.67 GiB。[训练方法与成本](docs/training.md)
- **部署**　推理进程生成动作块，控制进程提前请求下一块并平滑衔接相邻指令。[动作预取与控制时延](docs/deployment.md)

## 实验结果

**M01 的五关节动作预测平均绝对误差从 30.93° 降至 4.87°。** 这是同一组 10 条留出轨迹的离线结果。在另一组 MuJoCo 代理仿真里，20k 检查点抓起 6/6 次，完成放置 0/6 次。完整任务还要检查目标选择、释放位置和稳定性。

![M01 离线动作预测误差，五关节以度为单位，夹爪以开度百分点为单位](assets/figures/offline.png)

[四版实验结果](docs/experiments.md) · [训练与验证曲线](docs/training.md#训练与验证曲线) · [真机评测协议](evaluation/README.md) · [全部图表及源数据](assets/README.md)

## 选色与放置

同一条指令要求将绿色方块放入粉杯。下面两个片段来自同一次 M04 20k 运行。右侧的蓝块也落入了粉杯，仅检查杯中是否有方块会漏掉这次选色错误。

| 选对目标 | 选错目标 |
| :---: | :---: |
| [![夹爪持有绿块](assets/previews/green.jpg)](https://zhantaicigu.github.io/2691e38816708a9e9b/preview/green.mp4) | [![夹爪持有蓝块](assets/previews/blue.jpg)](https://zhantaicigu.github.io/2691e38816708a9e9b/preview/blue.mp4) |
| [▶ 绿块入粉杯 · 10 秒](https://zhantaicigu.github.io/2691e38816708a9e9b/preview/green.mp4) | [▶ 蓝块入粉杯 · 11 秒](https://zhantaicigu.github.io/2691e38816708a9e9b/preview/blue.mp4) |

[查看 10k 抓空案例与故障分析](docs/failure_analysis.md) · [查看 M03 与 M04 的对照条件](docs/experiments.md#相同的放杯轨迹)

## 快速开始

在 Python 3.12 环境下运行以下命令即可检查版本映射、数据划分和控制时序。此步骤无需 GPU、权重或机械臂。

```bash
git clone https://github.com/zhantaicigu/so101-pi05-posttraining.git
cd so101-pi05-posttraining
python3.12 -m venv .local/check
.local/check/bin/python -m pip install numpy==2.2.6
.local/check/bin/python -m unittest discover -s tests -v
.local/check/bin/python tools/check_release.py
```

| 接下来想做什么 | 操作入口 |
| --- | --- |
| 读取一条示范 | 按[安装说明](docs/INSTALL.md)准备控制环境，再[下载数据并读取验证集](docs/USAGE.md#数据下载与验证) |
| 复现 M03 后训练 | 准备 OpenPI、JAX 和官方初始化资产，按[训练指南](docs/USAGE.md#下载数据后重建训练清单)重建清单并执行 `--check-only` |
| 使用已有权重 | [下载一个推理包](docs/模型数据关联.md#固定版本下载)，用对应模型编号和本机标定[检查部署配置](docs/USAGE.md#只检查部署配置) |
| 采集自己的数据 | 查看[双相机与主从臂配置](config/collection.example.json)和[采集流程](docs/USAGE.md#采集) |

## 代码与复现资料

- [采集](capture/) · [训练清单生成](scripts/prepare_training.py) · [后训练](training/) · [推理包导出](scripts/export_inference.py)
- [模型配置](config/) · [控制模块](control/) · [部署入口](scripts/run_policy.py) · [离线测试](tests/)
- [数据发布记录](data/release.json) · [模型发布记录](models/releases.json) · [实验索引](experiments/README.md) · [验证范围与待办](docs/待补材料.md)

## 引用与许可

引用本项目时请注明 [zhantaicigu / so101-pi05-posttraining](https://github.com/zhantaicigu/so101-pi05-posttraining)、使用的模型编号和提交版本。使用示范数据时请同时注明 [zhantaicigu — SO101 π0.5 Latest A+B Demonstrations](https://huggingface.co/datasets/zhuantai/so101-pi05-latest-ab)。

89 条示范采用 CC BY 4.0。两份权重保留各自的 Gemma 相关条款。自写代码和独立演示录像的许可待定。详见[许可状态](LICENSE)、[第三方来源](THIRD_PARTY_NOTICES.md)及[分项说明](licenses/README.md)。
