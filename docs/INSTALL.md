# 环境安装与依赖

发布使用两套环境：Python3.12的LeRobot采集/控制主进程，以及Python3.11的OpenPI/JAX训练与推理进程。原始领域适配基座另有Python3.10/VLASH环境，仅作为历史参考。

## 采集与控制

```bash
python3.12 -m venv .venv-control
.venv-control/bin/python -m pip install -r environments/requirements-control.txt
```

本机版本清单见capture_control.json。ffmpeg、V4L2工具、视频编码器、串口权限需要按系统配置。此安装配方未在一台全新机器完整执行；包清单是已运行环境的证据，不是跨平台锁文件。

## OpenPI/JAX

```bash
git clone https://github.com/Physical-Intelligence/openpi external/openpi
python3.11 -m venv .venv-jax
.venv-jax/bin/python -m pip install -e external/openpi
```

应参考environments/upstream_commits.json切换到本机记录的OpenPI提交，再依据其安装说明配置JAX/CUDA。安装依赖可能解析不同版本；将jax_training.json中的实际版本作为核对依据。已使用版本：JAX/JAXLIB 0.5.3、Flax0.10.2、Optax0.2.4、NumPy1.26.4、augmax0.4.1。GPU驱动及硬件见hardware.txt。不要把三个环境的全部包混装。

下载官方π0.5初始化资产与PaliGemma tokenizer，按各自上游条款使用。本仓库不代发这些文件。

## 纯离线代码检查

```bash
.venv-control/bin/python -m unittest discover -s tests -v
```

该测试不连接串口/相机，不启用电机，不证明GPU推理、驱动兼容或实机精度。
