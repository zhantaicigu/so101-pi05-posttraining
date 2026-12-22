# SO101 · π0.5 Self-collected Data and Post-training

SO101自建数据集、π0.5后训练与实机部署实践。由 [zhantaicigu](https://github.com/zhantaicigu) 维护。

This project documents two π0.5 post-training runs on self-collected SO101 demonstrations, with recording adapters, training code, guarded deployment, experiment configurations and evidence. The 89-episode dataset is published on Hugging Face; both 20k inference model bundles are published separately on Hugging Face. Results are case studies, not a controlled success-rate benchmark.

## 模型与版本

| 对外名称 | 数据与来源 | 本地实验标识 | 状态 |
|---|---|---|---|
| 原始基座 | π0.5；两版后训练配置均从官方pi05_base初始化 | official pi05_base | 上游依赖，不附权重 |
| 1号20k | 最初A50+B50，80/10/10划分 | ab_fp32_20k_save5k10k15k20k | 权重和日志保留；100条原数据路径失效 |
| 2号20k | 最新A50+B39，79/5/5划分 | model_03_recollect_ab_fp32_20k | 固定数据与检查点本地完整保留 |

本地另一个model_02是历史B+B+C实验，不是本次对外2号。原始实机入口曾使用JINNYMO的SO101领域适配检查点；它与上述官方π0.5初始化资产是不同文件，不能合并描述为同一个模型。

## 运行画面

以下是选定连续运行的稀疏顶部采样，包含场景变化，不能据此统计独立任务成功率。完整双路录像未附本仓库，尚待逐任务分段。

| 1号：蓝块→白色方杯 | 2号：绿块→粉杯 |
|---|---|
| ![Model 1 sampled run](assets/model_1_run_samples.jpg) | ![Model 2 sampled run](assets/model_2_run_samples.jpg) |

## 已核验实验参数

| 项目 | 1号选定运行 | 2号指定运行 |
|---|---|---|
| 实验ID | 20261220_173916_10ae24 | 20261222_140952_fcd4fb |
| 执行步数 / 提前重叠 | 20 / 8 | 10 / 5 |
| 目标控制频率 | 20Hz | 20Hz |
| 整轮实测平均频率 | 17.91Hz | 13.77Hz |
| FM步数 | 15 | 15 |
| 关节 / 夹爪每指令限幅 | 5° / 8个百分点 | 5° / 8个百分点 |
| 夹爪目标下限 | 1859 ticks | 1840 ticks |
| 结束状态 | 人工中止，无错误记录 | 人工中止，无错误记录 |

运行参数不同，不构成两模型优劣对照。原始字段见[实验参数说明](docs/实验参数.md)和[结构化记录](experiments/index.json)。完整运行周期数不等于成功任务数。

## 数据与训练

当前实际正式录制共150条，分属最新A+B重采90条和另一套颜色选块选杯60条。2号使用前者中入选的89条；完整89条数据已发布到 [zhuantai/so101-pi05-latest-ab](https://huggingface.co/datasets/zhuantai/so101-pi05-latest-ab)，采用CC-BY-4.0；本Git仓库不存储录制文件。

- [数据卡](data/README.md)：六轴绝对动作、30fps、双路640×480；训练79、验证5、测试5。B没有独立留出验证/测试。
- 训练均为FP32、batch1、梯度累积1、20000优化器步，学习率1e-5到1e-6、预热500步、动作窗口50。
- 训练集q01/q99归一化；六个有效维度补齐至32维，填充维及episode尾部无效步屏蔽。
- 两版验证集不同，下面的曲线不能作为跨版本性能排名。

![Separate validation curves](assets/validation_curves.png)

## 代码入口

| 工作 | 入口 | 依赖 |
|---|---|---|
| 采集 | scripts/collect.py | LeRobot 0.4.4控制环境；默认仅检查 |
| 整理训练清单 | scripts/prepare_training.py | 下载后的独立episode数据 |
| 后训练 | training/model_1/train.py、training/model_2/train.py | OpenPI/JAX环境、官方初始化资产 |
| 推理资产导出 | scripts/export_inference.py | 经过核验的原始20k检查点 |
| 实机接口 | scripts/run_policy.py | 控制环境＋JAX子进程，默认preflight |

详细命令：[环境安装](docs/INSTALL.md)、[采集/训练/部署](docs/USAGE.md)。数据与权重未公开下载，当前不能仅克隆仓库即完整复现实机。跨机器端到端安装和硬件运行尚未验收。

## 已完成验证与边界

- 发布副本Python语法检查、模型版本对应、划分隔离、休眠边界和过期动作拒绝检查。
- 本地89条快照重建79/5/5清单，发布版训练入口check-only通过，未开始训练。
- 发布版推理入口配置解析通过，未打开硬件；这不等于移植版GPU推理或实机闭环验收。
- 1号历史离线/代理仿真结果单独归档；没有把仿真抓起率写成实机任务成功率。

## 发布状态

| 内容 | 当前状态 |
|---|---|
| GitHub代码、说明与参数 | 本仓库 |
| 完整89条数据与加载示例 | 已发布：[Hugging Face](https://huggingface.co/datasets/zhuantai/so101-pi05-latest-ab)；下载、校验及加载脚本已附 |
| 1号、2号推理权重 | 已发布：[1号](https://huggingface.co/zhuantai/so101-pi05-model-1-20k) · [2号](https://huggingface.co/zhuantai/so101-pi05-model-2-20k)；约12.49GiB/模型 |
| 展示网站 | 第四阶段制作，当前index.html为材料索引 |
| 统一实机成功率 | 尚无符合统一协议的统计；[记录模板](evaluation/trials.csv) |

## 来源与许可

参考OpenPI、LeRobot、JINNYMO SO101 base及VLASH。见[第三方声明](THIRD_PARTY_NOTICES.md)。自写内容的许可待定；本项目自采89条数据采用CC-BY-4.0；代码、实验录像和权重的许可范围分别说明。

## 下载89条数据

```bash
.venv-control/bin/python scripts/download_dataset.py --repo-id zhuantai/so101-pi05-latest-ab --revision 3d899d3c4904d81938ae70d21d015658a1f5bf6d --output datasets/latest-ab
.venv-control/bin/python scripts/inspect_dataset.py --dataset-root datasets/latest-ab --split validation
```

固定提交下载并验证全文件SHA256。Hub网页展示的是89行episode索引，训练输入需通过单episode加载器或准备脚本读取；不要把索引表直接当作frame级训练数据。

## 模型下载与对应关系

- [1号20k权重](https://huggingface.co/zhuantai/so101-pi05-model-1-20k)：最初A+B训练结果；新公开89条不是其训练集。
- [2号20k权重](https://huggingface.co/zhuantai/so101-pi05-model-2-20k)：最新89条A+B训练结果，本地model_03。
- [完整模型—数据—代码关系及固定版本下载](docs/模型数据关联.md)。

权重许可与数据许可分别标明。两份导出均通过参数一致性和固定输入离线推理验证，未执行新实机实验。
