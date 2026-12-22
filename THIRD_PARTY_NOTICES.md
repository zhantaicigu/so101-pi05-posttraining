# Third-party sources and publication scope

This repository contains project integration code, modified deployment modules, training adapters, and references to external implementations.

| Source | Use | Local license material |
|---|---|---|
| [Physical Intelligence OpenPI](https://github.com/Physical-Intelligence/openpi) | π0.5 model API and training dependencies | licenses/upstream/openpi_LICENSE; openpi_LICENSE_GEMMA.txt |
| [JINNYMO SO101 base](https://github.com/jinnymo/so101-pi05-base) | Deployment interface lineage and original adapted-base reference | licenses/upstream/so101_base_code_LICENSE |
| [VLASH](https://github.com/mit-han-lab/vlash) | Original adapted-base inference backend reference | licenses/upstream/vlash_LICENSE |
| [LeRobot](https://github.com/huggingface/lerobot) | Recording, processor and motor conversion APIs | licenses/upstream/lerobot_LICENSE |
| SO101 adapted-base checkpoint | Referenced original deployment checkpoint, not redistributed | licenses/upstream/adapted_base_weights_LICENSE; adapted_base_weights_NOTICE |

Upstream license texts are preserved without modification and apply to their corresponding components. Apache license texts for source code do not assign the same license to weights, videos or datasets. PaliGemma/Gemma terms must be considered independently; see https://ai.google.dev/gemma/terms .

Installed upstream revisions and per-module source hashes are recorded in environments/upstream_commits.json and docs/source_provenance.json. Published adaptations replace workstation paths with explicit arguments/environment variables and make deployment provenance independent of private worktrees. The numerical training loss, action normalization and guarded writer logic are retained. The sleep-boundary fix is included.

No model parameters, tokenizer, dataset recordings, private credentials or virtual environment directories are included in this Git repository. The separate 89-episode self-collected dataset is released under CC BY 4.0: https://huggingface.co/datasets/zhuantai/so101-pi05-latest-ab. Project-authored content has license status pending; public source availability is not an unrestricted reuse grant.

Both published 20k weight bundles are available as separate Hugging Face model repositories and retain Gemma-related license/notice texts. The model files are not included in this Git repository. See docs/模型数据关联.md and models/releases.json for exact code, model and dataset relationships.
