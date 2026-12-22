---
pretty_name: SO101 pi0.5 Latest A+B Demonstrations
license: cc-by-4.0
language:
- en
- zh
tags:
- robotics
- so101
- lerobot
- vision-language-action
- imitation-learning
- pi05
size_categories:
- n<1K
configs:
- config_name: episodes
  data_files:
  - split: train
    path: manifests/train.parquet
  - split: validation
    path: manifests/validation.parquet
  - split: test
    path: manifests/test.parquet
---

# SO101 π0.5 Latest A+B Demonstrations · v1.0

本文件是独立数据仓库的数据卡镜像。完整数据下载：https://huggingface.co/datasets/zhuantai/so101-pi05-latest-ab 。本Git仓库不存储录制文件。

89 self-collected SO101 teleoperation demonstrations with two RGB cameras, six-dimensional state and absolute target actions. This is the exact selected snapshot used for the project's public **Model 2** (internal run identifier `model_03`). Project code and experiment evidence: https://github.com/zhantaicigu/so101-pi05-posttraining .

## Release and counts

| Item | Value |
|---|---:|
| Selected episodes | 89 |
| Group A: color-based cube placement in cup | 50 |
| Group B: color-directed single-layer stacking | 39 |
| Training episodes | 79 (A40+B39) |
| Validation episodes | 5 (A only) |
| Test episodes | 5 (A only) |
| Frames | 42286 |
| Total duration | 1409.53 seconds |
| Video streams | 178 |

90 episodes were recorded (A50+B40). RAB_B_028 is excluded: its yellow-on-blue instruction does not match the observed yellow-on-red support. Excluded recordings and historical retry archives are not included.

## Tasks

A: Select the requested cube color from a mixed scene and place it into the pink cup or white paper cup. The final language instruction specifies color and cup, without an object-count requirement; demonstrations can move more than one matching cube.

B: Stack the requested color on the specified support color, with one cube of each of five colors in the scene. Cube colors: red, orange, yellow, green and blue; target cubes are primarily 2cm.

## Storage: collection of independent LeRobot v3 episodes

This repository is **not one merged LeRobot dataset instance**. Each `episodes/RAB_...` directory is a complete, independent, one-episode LeRobot v3 dataset. Its local episode_index is 0.

```text
episodes/RAB_A_001/
  data/chunk-000/file-000.parquet
  meta/info.json
  meta/tasks.parquet
  meta/stats.json
  meta/episodes/chunk-000/file-000.parquet
  videos/observation.images.top/chunk-000/file-000.mp4
  videos/observation.images.wrist/chunk-000/file-000.mp4
manifests/train.parquet
manifests/validation.parquet
manifests/test.parquet
manifests/episodes.jsonl
metadata/dataset.json
metadata/validation_report.json
metadata/train_only_norm_stats.json
CHECKSUMS.sha256
```

Use the **global manifests** to select train/validation/test. The `train: 0:1` field in each local meta/info.json is only local indexing, including for globally held-out episodes; loading every directory as training would leak held-out data. No B holdout set exists, so this release does not support independent B generalization claims.

The Hub dataset viewer is configured to show the 89-row **episode index**, not all frame-level tables or a merged robot dataset. Each index row references its videos and local dataset directory.

## Features and action contract

- Capture: 30fps; top and wrist RGB videos, 640×480, H.264. No audio tracks.
- `observation.state`: float32[6], actual follower positions.
- `action`: float32[6], absolute high-level follower target, bounded before storage.
- Order: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper.
- First five axes: calibrated degrees; gripper: calibrated 0–100 position percentage. These are not deltas or measured grasp forces.
- Collection displacement bounds relative to feedback: 7.5 degrees for arm axes, 12 percentage points for gripper. Driver second clipping disabled.
- Saved high-level actions may differ from encoder quantization or actual servo positions.

## Training usage

Public Model 2 was initialized from official pi05_base and trained for 20,000 optimizer updates. Its input adapter uses 224-pixel letterboxed images, 50-step action windows and six active dimensions padded to 32. Padded dimensions and episode-tail invalid labels are masked. q01/q99 in metadata/train_only_norm_stats.json are computed only from the 79 training episodes.

This description does not imply weights are included or released under this dataset license.

## Download and load

The GitHub project provides `scripts/download_dataset.py`, `scripts/inspect_dataset.py` and `scripts/prepare_training.py`. The dataset repository ID is `zhuantai/so101-pi05-latest-ab`. Pin an immutable revision/commit when downloading for reproducibility.

After download, inspect the global split before opening an individual episode with LeRobot 0.4.4:

```python
import csv
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset

root = Path('/path/to/downloaded-dataset')
with (root / 'manifests/train.csv').open() as stream:
    episode = next(csv.DictReader(stream))
ds = LeRobotDataset(
    repo_id='local/' + episode['episode_id'].lower(),
    root=root / episode['dataset_relative_path'],
    download_videos=False,
    video_backend='pyav',
)
item = ds[0]
print(item['task'], item['action'].shape)
```

Prepare training manifests through the published script; do not treat the episode-index Parquet as frame-level policy training input. The collection is distributed as independent episodes to preserve the exact bytes used by the audited training run.

## Provenance, review and limitations

Every selected source file was copied byte-for-byte from the fixed training snapshot. The release validation checked file hashes, table lengths, frame indices, timestamps, finite six-dimensional state/action arrays, displacement bounds, task labels and full decoding of all 178 videos. `metadata/validation_report.json` records per-episode results; CHECKSUMS.sha256 covers release files.

A language labels were amended before training to remove previously imposed quantity wording. The release contains the corrected training snapshot. Historical wrist/motor-5 zero-point conversion was **not** applied to these recaptured A/B recordings.

Calibration files in metadata describe the recorded robot and are provenance, not a recommendation to copy homing offsets onto another arm. Follower calibration SHA256: 001835b8131312eba5af681c0e0619f5887839c1afeb1b0c9dfda68778bd9456.

This is a small dataset from one robot/workspace. Demonstration acceptance was based on prior sampled visual review and later technical validation, not continuous independent human review of every frame. Scene-group IDs do not establish visual deduplication of physical layouts. Validation and test each contain only five A episodes; no B holdout. Operator hands, background objects and computer/workspace edges may be visible. No audio is included.

Historical Model 1's 100 original recording paths are currently unavailable and are not part of this release. The separate 60-episode color/cup collection is also excluded. No model task success rate can be inferred from these demonstrations alone.

## License and attribution

CC BY 4.0, selected by the dataset owner. Attribution: **zhantaicigu — SO101 π0.5 Latest A+B Demonstrations**, with a link to the dataset and https://github.com/zhantaicigu/so101-pi05-posttraining . See LICENSE and ATTRIBUTION.md. Separate source code, third-party libraries and weights retain their own license status.

## Repository

https://huggingface.co/datasets/zhuantai/so101-pi05-latest-ab
