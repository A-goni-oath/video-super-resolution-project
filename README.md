# Video Super-Resolution: Baselines, Pretrained Models and Learned Fusion

AIAA 3201 course project: 4× video super-resolution with classical interpolation, EDSR, EDVR, TecoGAN, BasicVSR++, and a learned pixelwise fusion gate. This repository contains source code, evaluation configurations, **actual measured results**, representative figures, trained small models and demonstration videos. Full datasets, environments and intermediate feature caches are excluded.

## Main results

The final learned pipeline uses frozen BasicVSR++ and TecoGAN experts. A validation-fitted fixed grid registration is applied to TecoGAN before mixing. A small U-Net predicts one RGB-shared coefficient: `H = B + alpha * (G - B)`, with `alpha` in `[0,1]` and exact zero fallback.

| Dataset / method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ |
|---|---:|---:|---:|---:|
| REDS / BasicVSR++ | 31.8159 | 0.89139 | 0.155473 | 4.4057 |
| REDS / reconstruction fusion | 31.8180 | 0.89132 | 0.155594 | 4.4279 |
| REDS / perceptual fusion | 31.5393 | 0.88117 | 0.134850 | 4.8241 |
| REDS / temporal fusion | 31.6840 | 0.88657 | 0.141585 | 4.6055 |
| Vimeo / BasicVSR++ | 34.5388 | 0.92640 | 0.096792 | 10.0760 |
| Vimeo / reconstruction fusion | 34.5422 | 0.92641 | 0.096852 | 10.0771 |
| Vimeo / perceptual fusion | 34.2339 | 0.92137 | 0.087057 | 7.6648 |
| Vimeo / temporal fusion | 34.3811 | 0.92430 | 0.090773 | 8.6523 |

Perceptual fusion reduces LPIPS by **13.26% on REDS** and **10.06% on Vimeo**, with a **23.93% Vimeo FID reduction**, at approximately 0.28/0.30 dB PSNR cost. REDS FID worsens. Reconstruction gains of 0.0022/0.0034 dB are very small. Temporal training reduces some motion residuals relative to perceptual fusion but does not improve test tLPIPS. These are measured trade-offs, not universal improvements.

![Architecture](assets/figures/architecture.png)

## Contents

| Location | Contents |
|---|---|
| `src/` | Part1 baselines, pretrained inference, historical Direction-C variants and full-sample workers |
| `metrics/` | PSNR/SSIM, LPIPS, FID, tLPIPS and auxiliary temporal evaluation code |
| `third_party/` | Required BasicSR/TecoGAN source snapshots with upstream licenses |
| `learned_fusion_20261204/` | Frozen branch preparation and final registered learned-fusion training/evaluation |
| `native_wild_manual/` | Reproducible native-pixel stock-video crop experiment and memory-bounded inference |
| `published_results/hpc_baselines/` | Dataset-separated complete 19-method course-sample results |
| `published_results/learned_fusion/` | Final learned-fusion tables, raw per-frame records, ablations and uncertainty intervals |
| `published_results/native_wild/` | New native-crop protocol and completion records |
| `assets/figures/`, `assets/videos/` | Representative REDS, Vimeo, self-recorded and stock-video material |
| `configs/` | Example EDSR fine-tuning configuration |
| `scripts/` | Environment/asset setup and release checks |

## Installation (Windows / PowerShell)

The tested GPU is an RTX 5070 Ti 16 GB. Keep PyTorch and legacy TensorFlow in **separate** Conda environments. Activate the selected environment before invoking its Python so Windows can locate its SSL/runtime DLLs.

```powershell
git clone https://github.com/A-goni-oath/video-super-resolution-project.git
cd video-super-resolution-project
$repo = (Get-Location).Path
conda create --prefix "$repo/.envs/torch310" python=3.10 pip -y
conda activate "$repo/.envs/torch310"
python -m pip install "setuptools==69.5.1" wheel
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-torch.txt
```

`scripts/run.py` configures repository paths and the vendored BasicSR import path without requiring a separate BasicSR package install:

```powershell
python scripts/run.py -- src/part1_baselines.py --help
```

For TecoGAN:

```powershell
conda create --prefix "$repo/.envs/tecogan37" python=3.7 pip -y
conda activate "$repo/.envs/tecogan37"
python -m pip install "pip==23.3.2" "setuptools==59.8.0" "wheel==0.38.4"
python -m pip install -r requirements-tecogan.txt
python -c "import tensorflow as tf; print(tf.__version__)"
```

TecoGAN runs the original TF1 graph on CPU. FFmpeg and FFprobe must be installed for video preparation/export. Set `VSR_FFMPEG` to an executable path if `ffmpeg` is not on PATH.

## Data and frozen assets

Obtain the course REDS-sample/Vimeo-LR data separately. Place it beside the clone, or set `VSR_DATA_ROOT` to the supplied data directory. No full data is redistributed here.

```text
workspace/
  video-super-resolution-project/       # this repository
  project1_video_sr/
    train_sample_sharp/000..019/*.png
    train_sample_bicubic/000..019/*.png
    val_sharp/000..029/*.png
    val_sharp_bicubic/000..029/*.png
    vimeo90k_test/
      sep_testlist.txt
      low_resolution/<video>/<clip>/im1.png..im7.png
      target/<video>/<clip>/im4.png
```

Training uses 1,900 frames from training clips000–018; validation uses training clip019. Test scopes are **30 REDS clips / 3,000 GT frames** and **7,824 Vimeo clips / center GT frames**. Vimeo's supplied `input` directory is already upsampled; use `low_resolution` as the 4× model input. Byte-identical GT overlap checks do not rule out near-duplicates or pretrained-model overlap. These course samples were examined earlier in the project; they are not claimed to be an untouched blind benchmark.

Download original model/detector assets and verify recorded SHA256 values:

```powershell
python scripts/download_assets.py
```

Download locations and notices are listed in `docs/ASSETS.md`. The ten small fusion checkpoints and selected EDSR fine-tune checkpoint are included; third-party pretrained weights are downloaded from their original publishers. Models retain their publisher terms. Do not load arbitrary untrusted `.pth` files.

## Run Part1

```powershell
conda activate "$repo/.envs/torch310"
python scripts/run.py -- src/part1_baselines.py --input ../project1_video_sr/val_sharp_bicubic/000 --output-root results/part1 --sequence-name REDS_000 --method all
```

Temporal averaging uses five frames, weights `(0.1,0.2,0.4,0.2,0.1)` and reflection padding. Unsharp uses sigma1.0/amount0.5. EDSR-M has64 features/16 blocks, EDSR-L256 features/32 blocks. The fine-tuned EDSR-M checkpoint is the validation-selected **10k EMA** checkpoint from a completed30k-update run, not the final30k checkpoint.

BasicSR YAML paths may use `${VSR_PROJECT_ROOT}` and `${VSR_DATA_ROOT}`. Resolve them with `scripts/run_basicsr.py`:

```powershell
python scripts/run_basicsr.py test third_party/BasicSR/options/test/EDSR/test_EDSR_Mx4_course_REDS000.yml
```

Other checked-in configurations are listed under `options/test/EDSR`. See `docs/REPRODUCIBILITY.md` for direct full-sample commands.

## Complete sample inference/evaluation

```powershell
python scripts/run.py -- metrics/hpc_sample_manifest.py
python scripts/run.py -- src/hpc_sample_inference.py --datasets REDS-sample Vimeo-LR
```

In a separate activated TecoGAN environment, populate its frozen branch cache:

```powershell
python scripts/run.py -- src/hpc_tecogan_worker.py --no-reuse
```

After all branch caches are present, activate PyTorch and evaluate the main19 configurations:

```powershell
python scripts/run.py -- metrics/evaluate_hpc_samples.py --datasets REDS-sample Vimeo-LR --all-experiments --phase main
```

The 30 additional historical ablation configurations were **deferred on the full sample scope**. Registry membership is not evidence those experiments completed. Historical REDS4/400-frame results must not be labeled full3,000-frame results.

## Final learned fusion

`learned_fusion_20261204/calibrated_v1/scripts/` contains the final registered feature builder, training, checkpoint selection and frozen evaluation. Do not use unregistered pilot checkpoints as the final models.

```powershell
python scripts/run.py -- learned_fusion_20261204/scripts/manifest.py
python scripts/run.py -- learned_fusion_20261204/scripts/bpp_cache.py --groups validation train REDS Vimeo
```

Run the equivalent `teco_cache.py --groups validation train REDS Vimeo` under the TecoGAN environment. Then use `docs/REPRODUCIBILITY.md` for patch generation, training and evaluation. The final models are already supplied and do not require training to evaluate. Frozen BasicVSR++ uses100-frame REDS/seven-frame Vimeo context; the gate uses aligned three-frame context. LR SPyNet flow is resized with displacement multiplied by four. No GT enters inference features. The GT-dependent oracle is a training/validation diagnostic, not a deployable inference method.

## Native-pixel Wild demonstration

The included footage-derived results use a fixed480×272 crop, source frames30–89, from George Morina's Pexels nighttime pedestrian video. The source is2560×1440 at30000/1001 fps. Inputs are **not spatially downsampled**; all60 crops are checked pixel-for-pixel against decoded source frames. Outputs are1920×1088. This is a two-second compressed stock-video crop, not self-filmed, full-frame or sensor-raw evaluation.

Obtain the original stock video from the attributed source and put it at `downloads/wild_replacement/pexels_3405791_source.mp4`. Then run:

```powershell
python scripts/prepare_native_input.py
python scripts/run.py -- native_wild_manual/run_native.py prepare
python scripts/run.py -- native_wild_manual/run_native.py check
python scripts/run.py -- native_wild_manual/run_native.py bpp-smoke
python scripts/run.py -- native_wild_manual/run_native.py bpp
```

Activate TecoGAN for `... run_native.py teco`; return to PyTorch for `... run_native.py fusion` and `... run_native.py videos`. Execute stages sequentially. The6-frame smoke test compares CPU and disk-backed FP32 propagation, requiring maximum difference≤1e-6; the recorded run achieved0.0. Full60-frame inference retains temporal context and uses approximately9GB disk cache to reduce host-memory pressure.

![Native nighttime comparison](assets/figures/native_wild/native_comparison_frame30.png)

Watch [synchronized comparison](assets/videos/native_wild/comparison_native.mp4) and [native input](assets/videos/native_wild/native_input.mp4). Frame plots cannot by themselves establish reduced flicker. Native-input GT quality/tLPIPS and new Warp MAE were not computed; earlier synthetic-downsampling Wild scores must not be assigned to this new experiment. Self-recorded and online footage remain separate; stock footage does not satisfy self-filming by itself.

## Metrics and interpretation

- Final image metrics: RGB uint8, crop0, float64 PSNR/SSIM, LPIPS AlexNetv0.1; FID uses Inception-v3-compat2048 features on the complete stated dataset.
- tLPIPS: `abs(LPIPS(GT[t-1],GT[t]) - LPIPS(SR[t-1],SR[t]))`, within clips, raw scale. Published implementations may multiply by100 or use other crops/boundary exclusions.
- Vimeo has only center-frame GT; GT-reference temporal metrics are **N/A**, not zero.
- Final learned-fusion flow metrics use LR-derived SPyNet validity masks and RGB `[0,1]`; historical DIS/byte-scale auxiliary metrics are not directly comparable.
- A learned alpha map is an expert mixing coefficient, **not** calibrated uncertainty, semantic detection or proof of face/text protection.
- Only one training seed is available. Bootstrap intervals describe sampling variability, not independent-training variability.
- Gate-only latency excludes the two experts, flow, features and I/O. It is not end-to-end pipeline FPS. The native-input demonstration uses a different resolution.

## Credits and licensing

BasicSR and TecoGAN licenses are retained under `third_party/`. Source snapshots include project compatibility changes, including torchvision deformable convolution and image metric imports. Read [third-party notices](THIRD_PARTY_NOTICES.md) and [asset provenance](docs/ASSETS.md). Original project contributions are provided for course review without an additional blanket license grant. Dataset/example imagery and pretrained weights retain their respective owners' rights.

The PDF report is maintained separately by the team; a draft with unfinished author details is intentionally not published here. This public repository can be linked from the report abstract.
