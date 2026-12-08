# Reproduction details and boundaries

Use `python scripts/run.py -- <script> <arguments>` from the repository root, with the correct activated environment. `VSR_PROJECT_ROOT` is automatically set to this clone, `VSR_DATA_ROOT` defaults to a sibling `project1_video_sr`. Optional interpreter variables `VSR_TORCH_PYTHON` and `VSR_TECOGAN_PYTHON` configure Windows coordinators; direct stage commands are easier to inspect.

## Full sample suite

1. Obtain course data and run `metrics/hpc_sample_manifest.py`. The data is user-confirmed course HPC content, not a claim that supplied clips form an untouched canonical benchmark split.
2. Download original assets. Install isolated OpenCV for historical region/flow code if needed: `python -m pip install --no-deps --target downloads/opencv_region_runtime opencv-python-headless==4.12.0.88`.
3. Under PyTorch, run `src/hpc_sample_inference.py --datasets REDS-sample Vimeo-LR`.
4. Under TecoGAN, run `src/hpc_tecogan_worker.py --no-reuse`; do not execute with the PyTorch Python.
5. Under PyTorch, run `metrics/evaluate_hpc_samples.py --datasets REDS-sample Vimeo-LR --all-experiments --phase main`.

Full-scope evaluator hashes its inputs/checkpoints/settings; do not mix new code signatures with an old SQLite cache. Published CSVs are immutable historical evidence; regenerate into local evaluation folders rather than editing those scores.

## Final registered gate

Prepare base manifest and branch caches using scripts under `learned_fusion_20261204/scripts/`:

```powershell
python scripts/run.py -- learned_fusion_20261204/scripts/manifest.py
python scripts/run.py -- learned_fusion_20261204/scripts/bpp_cache.py --groups validation train REDS Vimeo
```

Run `learned_fusion_20261204/scripts/teco_cache.py --groups validation train REDS Vimeo` with TensorFlow Python. The unregistered raw branches are cached once; final `fusion_core.py` applies the fixed registration before feature construction/blending.

Evaluate supplied final checkpoints without retraining:

```powershell
python scripts/run.py -- learned_fusion_20261204/calibrated_v1/scripts/evaluate.py --groups REDS Vimeo --models learned_fusion_20261204/calibrated_v1/models_frozen.json --output reproduced_full_samples
```

Optional training:

```powershell
python scripts/run.py -- learned_fusion_20261204/calibrated_v1/scripts/make_patches.py
python scripts/run.py -- learned_fusion_20261204/calibrated_v1/scripts/train_fusion.py --name MyRecSingle --mode single --width 24 --steps 8000
```

See `published_results/learned_fusion/all_training_runs.csv` for every actual configuration and `training_settings.csv` for selected checkpoints/initializations. Perceptual runs initialize from selected reconstruction; temporal runs initialize from selected perceptual. A full causal temporal-loss ablation would also need a matched additional-training control. Only one seed was run.

Training patches128×128; reconstruction loss excludes16px borders; test image metrics crop0. FP16 cached feature tensors becomeFP32; raw reconstruction targets remain original uint8/255. Batch8, initial LR0.0003, cosine schedule to10% initial LR, Adam epsilon1e-10, EMA0.995, gradient clipping1.0. Shared loss scale1000 retains relative objective weights, but is not a claim of optimizer invariance under clipping/epsilon. The wider selected reconstruction uses train-GT oracle-alpha auxiliary supervision0.01 for the first1000 updates; GT never enters inference inputs.

Input ablations are width24/8000 updates; selected checkpoint steps differ. Selected width32 refinement changes width and auxiliary initialization, and is not part of the same-budget input ablation. Same width does not imply exactly equal parameter counts because input channel counts differ.

Validation offset calibration uses only five train_sample019 frames, offsets[-2,2] by0.5 and diagnostic crop16. Test input registration is fixed at source sampling(-1.5,-1.5)HR pixels. Calibration improvements are not learned-network improvements.

## Native Wild

Follow README commands and `native_wild_manual/README_运行说明.md`; portable commands in root README supersede historical drive/environment examples inside archived notes. Downloaded source is required, and `prepare` verifies exact native crop pixels before inference. No full dataset/stock source is included. The new native experiment uses60 frames, no GT and no new Warp MAE score. Previous synthetic185/210-frame Wild scores are separate.

## Release validation

The publication changes adapt paths and packaging, not model formulas. A small set of syntax/import/shape checks is recorded in `RELEASE_VALIDATION.json`; publishing does not rerun all10,824 scored frames. Original experiment verification evidence remains under `published_results`. Upstream source snapshots may contain original examples that require other assets; they are not all claimed to be project-tested commands.
