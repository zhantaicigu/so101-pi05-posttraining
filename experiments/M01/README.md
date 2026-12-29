# M01 · 初次放杯与堆叠

[实验索引](../README.md) · [训练方法](../../docs/training.md)

训练时使用 50 条放杯和 50 条堆叠示范。两类任务各自按 40 / 5 / 5 划分。原始录制未随项目发布，公开的 89 条数据对应另一版模型。

| 示范划分 | 帧数 | 更新步数 | 验证点 | 最低验证损失 | 20k 验证损失 |
| --- | ---: | ---: | ---: | --- | ---: |
| 80 / 10 / 10 | 47,805 | 20,000 | 80 | 0.032593 @ 7,000 | 0.040435 |

[每 100 步的平均训练损失](loss.csv) · [逐点验证损失](../../evaluation/model_1_validation.csv) · [各来源采样更新次数](sampling.csv)

[公开 1 号权重](https://huggingface.co/zhuantai/so101-pi05-model-1-20k) · [训练代码](../../training/model_1/) · [蓝块入白杯](https://zhantaicigu.github.io/2691e38816708a9e9b/preview/square.mp4) · [历史离线评测](../../evaluation/model_1_historical_offline_results.json)
