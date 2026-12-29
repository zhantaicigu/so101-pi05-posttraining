# 采集、训练与推理使用说明

[安装环境](INSTALL.md) · [下载数据](#数据下载与验证) · [下载权重](模型数据关联.md#固定版本下载) · [训练检查](#训练) · [配置检查](#只检查部署配置)

请在仓库根目录执行命令，替换示例路径。M03 使用公开编号 2。若只检查代码和统计文件，先按[快速开始](../README.md#快速开始)操作，无需设备。

## 采集

`config/collection.example.json`引用环境变量：FOLLOWER_PORT、LEADER_PORT、FOLLOWER_CALIBRATION_DIR、LEADER_CALIBRATION_DIR、TOP_CAMERA、WRIST_CAMERA、EPISODE_OUTPUT。标定目录须分别有follower.json和leader.json，使用自己的标定与设备路径，勿复制其他机械臂的零点。

```bash
.venv-control/bin/python scripts/collect.py --config config/collection.example.json
# 检查配置后，在现场操作的交互终端明确开始：
.venv-control/bin/python scripts/collect.py --config config/collection.example.json --run
```

默认检查不打开硬件。--run先读取两臂标定寄存器，匹配后再现场确认，随后官方Recorder将配置电机并开始主从采集。7.5度/12个百分点限幅在动作存储前生效，驱动第二次限幅关闭。当前包装器不自动调整相机焦点；历史腕部OV5640采集使用手动焦点160，该数值是设备相关单位。

## 下载数据后重建训练清单

预期目录：DATASET_ROOT/episodes/RAB_A_001/meta/...，以及其他单episode实例。保持原有验证/测试划分。

```bash
.venv-jax/bin/python scripts/prepare_training.py --model 2   --dataset-root datasets/latest-ab   --output .local/training/model_2
```

1号可用--model 1，但原始100条数据当前未提供，缺少文件将明确退出。

## 训练

```bash
export OPENPI_ROOT="$PWD/external/openpi"
export PI05_BASE_PARAMS="/path/to/pi05_base/params"
export PALIGEMMA_TOKENIZER="/path/to/paligemma_tokenizer.model"
export SO101_TRAINING_DATA="$PWD/.local/training/model_2"

.venv-jax/bin/python training/model_2/train.py   --profile fp32-train --run-dir .local/train_check   --stop-after 20000 --checkpoint-steps 10000 20000 --no-best-save --check-only
```

check-only校验数据/配置，不训练模型。正式训练需自行选取新run-dir并去掉--check-only；该操作会使用GPU并写入大体积检查点。源码保留内部实验标识，不改变历史检查点身份。

## 导出推理包

```bash
.venv-jax/bin/python scripts/export_inference.py --model 2   --checkpoint /path/to/original-run/checkpoints/step_000020000   --output /path/to/model_2_bundle
```

只导出51个FP32参数数组、manifest和对应归一化，不复制优化器。导出检查点数据指纹及数组有限性/哈希；自行导出的副本仍需独立核验。已发布推理包的固定输入检查见[导出核验范围](环境与复现.md)。

## 只检查部署配置

```bash
.venv-control/bin/python scripts/run_policy.py --model 2   --bundle .local/model_2_20k   --calibration /path/to/your/follower.json   --port /dev/your_follower --top-camera /dev/your_top --wrist-camera /dev/your_wrist   --jax-python "$PWD/.venv-jax/bin/python"   --openpi-source "$PWD/external/openpi"   --tokenizer /path/to/paligemma_tokenizer.model   --task-instruction "Pick up the green cube and put it inside the pink cup."   --steps 10 --overlap 5 --hz 20 --gripper-min-position-ticks 1840   --check-config
```

--check-config仅解析和检查，不打开硬件；去掉它后默认preflight会读取相机/反馈并预测，不发送运动目标。只有明确添加--mode live才进入监督控制，仍保留现场确认。

若使用1号，切换--model 1和匹配的bundle、任务与标定，并验证其坐标兼容性。--model 2是对外命名，不是本地历史model_02。当前异步接口保留未来状态条件机制；误差、延迟与夹爪下限的诊断见实验记录，不能承诺换机械臂即可复现精度。

关节限幅仍按原接口接受5度/夹爪8个百分点。示例中的1840 ticks来自记录设备，其他夹爪需要实测合适下限。

## 数据下载与验证

```bash
.venv-control/bin/python scripts/download_dataset.py --repo-id zhuantai/so101-pi05-latest-ab --revision 3d899d3c4904d81938ae70d21d015658a1f5bf6d --output datasets/latest-ab
.venv-control/bin/python scripts/inspect_dataset.py --dataset-root datasets/latest-ab --split validation
```

下载器会验证全部638个有效载荷文件。也可对现有目录使用--verify-only。LeRobot读取显式选择全局split，避免把每个实例本地的train=0:1误当全局训练划分。

## 公开权重下载

两份已发布推理包、固定提交和对应数据关系见[模型数据关联](模型数据关联.md)。使用scripts/download_model.py下载并校验，随后以实际本地bundle路径运行。
