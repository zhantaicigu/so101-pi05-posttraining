# 实验图表

[项目首页](../README.md) · [实验数据](../experiments/README.md)

| 图 | 主题 | 文件 | 数据或说明 |
| --- | --- | --- | --- |
| 01 | 系统流程 | [PNG](diagrams/system.png) · [SVG](diagrams/system.svg) | [来源](../docs/deployment.md) |
| 02 | 数据组成和复用 | [PNG](figures/dataset.png) · [SVG](figures/dataset.svg) | [来源](../docs/dataset.md) |
| 03 | 训练损失 | [PNG](figures/training.png) · [SVG](figures/training.svg) | [来源](../experiments/README.md) |
| 04 | 验证损失 | [PNG](figures/validation.png) · [SVG](figures/validation.svg) | [来源](../docs/experiments.md) |
| 05 | M01 离线误差 | [PNG](figures/offline.png) · [SVG](figures/offline.svg) | [来源](../evaluation/model_1_historical_offline_results.json) |
| 06 | 训练耗时与显存 | [PNG](figures/cost.png) · [SVG](figures/cost.svg) | [来源](../experiments/runs.csv) |
| 07 | 动作预取与融合 | [PNG](diagrams/chunks.png) · [SVG](diagrams/chunks.svg) | [来源](../control/author_chunk_manager.py) |
| 08 | 控制周期与推理时延 | [PNG](figures/timing.png) · [SVG](figures/timing.svg) | [来源](../experiments/timing.csv) |
| 09 | 同一指令的两种结果 | [PNG](diagrams/selection.png) · [SVG](diagrams/selection.svg) | [来源](../docs/failure_analysis.md) |

在仓库根目录新建独立绘图环境后运行下列命令。脚本读取仓库内的统计文件，重新写入上述九组图片。视频封面与旧版图片不会改动。

```bash
python3 -m venv .local/plots
.local/plots/bin/python -m pip install matplotlib==3.10.6
.local/plots/bin/python tools/plot_experiments.py
```

[绘图脚本](../tools/plot_experiments.py) · [训练数据格式](../experiments/README.md)

旧版采样图保留供查阅，包括 [M01](model_1_run_samples.jpg)、[M03](model_2_run_samples.jpg) 和 [两版验证曲线](validation_curves.png)。顶视采样取自连续运行，不用来统计回合数。
