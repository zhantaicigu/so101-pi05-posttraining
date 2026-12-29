# M03 · 重采数据与公开复现

[实验索引](../README.md) · [训练方法](../../docs/training.md)

使用 50 条放杯和 39 条堆叠示范。训练、验证、测试分别为 79、5、5 条。全局清单与每条示范的局部序号各自独立。选择 `--model 2` 下载和校验推理包。

| 示范划分 | 帧数 | 更新步数 | 验证点 | 最低验证损失 | 20k 验证损失 |
| --- | ---: | ---: | ---: | --- | ---: |
| 79 / 5 / 5 | 42,286 | 20,000 | 80 | 0.031934 @ 14,000 | 0.037870 |

[每 100 步的平均训练损失](loss.csv) · [逐点验证损失](../../evaluation/model_2_validation.csv) · [各来源采样更新次数](sampling.csv)

[公开 2 号权重](https://huggingface.co/zhuantai/so101-pi05-model-2-20k) · [89 条示范](https://huggingface.co/datasets/zhuantai/so101-pi05-latest-ab) · [训练代码](../../training/model_2/) · [选绿入粉杯](https://zhantaicigu.github.io/2691e38816708a9e9b/preview/pink.mp4)
