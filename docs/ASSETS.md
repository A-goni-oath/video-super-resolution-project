# Assets, provenance and weights

Original pretrained weights are downloaded by `python scripts/download_assets.py`. EDSR/EDVR use publisher Google Drive IDs from BasicSR's official pretrained-model downloader; BasicVSR++ uses OpenMMLab; TecoGAN uses its original TUM archive. SHA256 expectations are retained in `published_results/hpc_baselines/experiment_registry.json`. No Hugging Face conversions or architecture approximations are substituted.

Included project-trained files:

- Ten final small fusion `best.pth` checkpoints under `learned_fusion_20261204/calibrated_v1/checkpoints/`; the reconstruction/perceptual/temporal selection is recorded in `models_frozen.json`. `Rec_Best` aliases `Rec_OracleWarm32`, not an additional training run.
- `third_party/BasicSR/experiments/course_EDSR_Mx4_REDS_finetune_30k/models/net_g_10000.pth`: validation-selected10k EMA EDSR-M checkpoint from the30k run.

Original binary files retain their recorded hashes. Serialized training metadata may contain historical workstation paths; model loading uses relative registry paths and only tensors/architecture/preprocessing fields, not those historical paths. Weights are for the documented research experiments; original-model conditions still apply.

Detectors: YuNet and PP-OCRv3 are separately downloaded from OpenCV's official model repositories; their license texts are retained beside the expected paths. Historical region routing used these detectors; the final learned gate does not perform explicit semantic detection.

Nighttime source: [Street Footage Of People Walking At Night](https://www.pexels.com/video/street-footage-of-people-walking-at-night-3405791/), George Morina / Pexels. Source download recorded2026-11-21. Native experiment source SHA256 `24e6e8fa291166cef22d52baf8fd9e33eaf020dee98186479b82c132ab97a4be`,2560×1440,30000/1001fps,222 frames. If the platform serves a different rendition, do not silently claim exact reproduction; record its size/hash and update a separate experiment protocol. Example outputs are attributed and retain source-media rights; consult the platform license before other reuse.

No complete training/test set or original stock-video download is redistributed. Representative comparison images include benchmark references solely as research illustrations. The self-recorded example is separate from downloaded material.
