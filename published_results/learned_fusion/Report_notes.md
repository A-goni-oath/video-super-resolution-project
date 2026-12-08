# Learned temporal fusion: report material

Status: complete frozen-model evaluation on the two course HPC datasets.

## Method
A lightweight U-Net predicts one shared RGB mixture ratio per pixel: H = B + alpha (G - B). BasicVSR++, TecoGAN and the BasicVSR++ SPyNet are frozen. Alpha lies in [0,1], can equal zero exactly, and is not capped at 0.35. It is a learned blending coefficient, not a calibrated uncertainty map.

Inputs retain current RGB, signed model differences, aligned neighboring RGB, forward/backward and photometric validity masks, and optional RGB DoG features (sigma1 minus sigma2). LR SPyNet flow is resized to HR and its displacement is multiplied by four. RGB channels are centered, signed differences scaled by four, DoG by eight. No GT enters inference inputs.

A temporal training sample evaluates H_t and H_(t-1), each with its complete three-frame context; this requires four raw time indices. The temporal loss matches motion-compensated residuals to GT under an input-video flow validity mask, rather than simply encouraging similar consecutive output images. LPIPS weights are frozen while gradients to the fusion output are retained.

## Data and selection
Training uses 1900 frames from train_sample000-018, with 3686 fixed paired-context patches (128x128) and horizontal flip augmentation. Validation019 provides 100 frames and 194 fixed patches for optimization and checkpoint selection. Input features are cached in FP16 and converted to FP32; reconstruction RGB is original uint8/255 and flow is FP32. Final image metrics use RGB uint8, crop0, LPIPS AlexNet v0.1 and torch-fidelity Inception-v3-compat, 2048 features.

All checkpoint and loss-weight selection uses validation019 only. The test scenes were explored in earlier project stages; this is not claimed to be a pristine blind benchmark. Official frozen-model pretraining overlap has not been fully audited.

## Oracle upper bound
On validation019, BasicVSR++ mean PSNR is 32.1728 dB and the continuous GT-dependent oracle is 34.0304 dB, a headroom of 1.8577 dB. This is an analytic continuous-MSE bound, not a deployable result and not directly an 8-bit competing method.

## Ablations and selected models
Selected reconstruction: Rec_OracleWarm32; perceptual: Per_0p008; temporal: Temporal_0p08. The three input ablations share width 24, training data, optimizer and 8000-step budget. If the separately labeled width 32 oracle-warmup refinement was selected, it uses train-GT auxiliary supervision for 1000 steps and then pure reconstruction; it must not be presented as a same-budget input ablation.

Loss weights, parameter counts and training steps are in training_settings.csv. Multiplying all losses by a common 1000 conditions gradients without changing their relative weights. Adam epsilon is 1e-10; EMA decay is 0.995. Perceptual validation selection permits up to 0.5 dB reconstruction loss; temporal selection permits up to 0.3 dB loss and 5% LPIPS increase against the perceptual initialization.

Selection feasibility: perceptual constraints met = True; temporal constraints met = True. If false, the candidate was retained as an exploratory trade-off, not a successful constrained improvement.

Temporal loss weights are selected by full-frame validation tLPIPS under the PSNR and LPIPS guardrails. During an individual temporal training run, its checkpoint is selected by validation-patch motion residual. These are different stages and objectives.

## Oracle versus learned fusion
The selected reconstruction network changes full-frame validation PSNR by +0.0025 dB. The oracle headroom does not guarantee that a predictor can recover the GT-dependent ratio from its inputs. If the learned gain is small, possible explanations include unpredictable local error directions, limited training coverage or model capacity. These possibilities are not independently established by the current experiments.

## REDS complete results
| method | psnr | ssim | lpips | fid | tlpips |
| --- | --- | --- | --- | --- | --- |
| BasicVSR++ | 31.8159 | 0.891391 | 0.155473 | 4.4057 | 0.012002 |
| TecoGAN (native grid) | 22.2858 | 0.612856 | 0.202504 | 15.4189 | 0.014055 |
| TecoGAN (registered) | 27.3870 | 0.779181 | 0.187788 | 14.9774 | 0.008421 |
| Fixed alpha 0.35 | 30.9834 | 0.874655 | 0.163947 | 8.7765 | 0.011559 |
| Heuristic risk blend | 31.4908 | 0.880554 | 0.159503 | 7.4887 | 0.011571 |
| Validation-fit constant | 31.8168 | 0.891370 | 0.155575 | 4.4196 | 0.012057 |
| Selected reconstruction | 31.8180 | 0.891321 | 0.155594 | 4.4279 | 0.012126 |
| Selected perceptual | 31.5393 | 0.881165 | 0.134850 | 4.8241 | 0.009498 |
| Selected temporal | 31.6840 | 0.886567 | 0.141585 | 4.6055 | 0.010356 |

The selected reconstruction gate changes PSNR by +0.0022 dB versus BasicVSR++; the perceptual gate changes LPIPS by -0.020623 (lower is better). PSNR is numerically higher. Inspect the effect size and paired interval before claiming a meaningful improvement.

Temporal training changes tLPIPS by +0.000859 versus perceptual training. It did not improve this tLPIPS definition; the masked residual loss and feature-variation metric assess different aspects.

## Vimeo complete results
| method | psnr | ssim | lpips | fid | tlpips |
| --- | --- | --- | --- | --- | --- |
| BasicVSR++ | 34.5388 | 0.926401 | 0.096792 | 10.0760 | N/A |
| TecoGAN (native grid) | 24.5127 | 0.757318 | 0.113582 | 9.1221 | N/A |
| TecoGAN (registered) | 31.7051 | 0.894038 | 0.093817 | 8.6369 | N/A |
| Fixed alpha 0.35 | 34.2124 | 0.923925 | 0.096680 | 9.7877 | N/A |
| Heuristic risk blend | 34.4456 | 0.925114 | 0.095764 | 9.7252 | N/A |
| Validation-fit constant | 34.5405 | 0.926407 | 0.096823 | 10.0787 | N/A |
| Selected reconstruction | 34.5422 | 0.926411 | 0.096852 | 10.0771 | N/A |
| Selected perceptual | 34.2339 | 0.921373 | 0.087057 | 7.6648 | N/A |
| Selected temporal | 34.3811 | 0.924299 | 0.090773 | 8.6523 | N/A |

The selected reconstruction gate changes PSNR by +0.0034 dB versus BasicVSR++; the perceptual gate changes LPIPS by -0.009735 (lower is better). PSNR is numerically higher. Inspect the effect size and paired interval before claiming a meaningful improvement.

## Wild GT-free evaluation
Wild_GT_free_summary.csv reports input-flow-masked Warp MAE on all archived 185 self-filmed frames and 210 stock frames, separately. All GT-reference quality metrics remain N/A. This residual reflects output change after motion compensation; lower values can also result from blur or reduced detail, so use it together with the paired crops, not as a standalone quality ranking.

## Uncertainty of metric differences
Paired bootstrap intervals are in paired_bootstrap95.csv: 2000 resamples, REDS at clip level and Vimeo at source-video-ID level. These intervals describe the supplied test sample, not multiple independent training seeds. Do not claim significance when an interval includes zero.

## Metric and evidence limits
Vimeo contains only center-frame GT, so PSNR/SSIM/LPIPS/FID use all 7824 center frames; GT-referenced temporal scores are N/A. REDS uses 3000 frames and 2970 within-clip pairs. tLPIPS here is abs(LPIPS(GTprev,GTcurrent)-LPIPS(SRprev,SRcurrent)). The additional temporal residual L1 uses input-derived SPyNet flow and is normalized to [0,1]; it is not interchangeable with the older DIS-flow auxiliary table.

FID is a dataset-level statistic and is not used to construct pixelwise labels. Video frame correlation, one validation scene, GPU resampling numerics, and frozen-branch domain mismatch limit interpretation. Wild-self and online stock are qualitative supplements with synthetic downsampling of reference footage; online stock does not satisfy the self-filming requirement, and neither experiment establishes all native real-world degradation behavior.

Qualitative cases and crop coordinates are fixed in figures/selection_manifest.json. They are representative scenes, not images selected by new test scores. Read the raw values alongside the crops; sharper output is not proof of higher reconstruction fidelity.

## Reproduction
All new files are confined to learned_fusion_20261204. Run Start-Autonomous.ps1 to resume the bounded pipeline. Training and test caches are separate from the unchanged original data and previous results. The official BasicVSR++ checkpoint SHA-256 is db622b2fd4caae0a4c63ab5e54f1cfef7a62a0f3b8ad101aba2eae068d928549.

## Sources
- BasicVSR++: https://openaccess.thecvf.com/content/CVPR2022/html/Chan_BasicVSR_Improving_Video_Super-Resolution_With_Enhanced_Propagation_and_Alignment_CVPR_2022_paper.html
- Official BasicVSR++ code: https://github.com/ckkelvinchan/BasicVSR_PlusPlus
- TecoGAN official code and paper: https://github.com/thunil/TecoGAN
- LPIPS official project: https://richzhang.github.io/PerceptualSimilarity/
- User-provided design: source_plan.txt.

## Auxiliary refinement
If used, OracleWarm32 minimizes 0.01 times MSE between predicted alpha and the train-GT oracle during its first 1000 steps, then removes this auxiliary term. Squared error avoids the zero-median behavior of an L1 alpha target. It does not use validation or test GT as inference inputs.

## tLPIPS scale
The temporal feature-variation difference follows the form used by the official TecoGAN metrics script: https://github.com/thunil/TecoGAN/blob/master/metrics.py . That script displays tLP multiplied by 100 and uses its own crop and boundary exclusions. Our tables report the raw difference, without the 100 multiplier, under the stated shared crop0 and all-pair protocol. Our numerical values must not be compared directly with published tLPx100 tables.

Flow-based temporal averages exclude pairs with no valid flow pixels, rather than treating them as zero error. The flow_valid_pairs column documents the effective number of pairs.

## Fixed registration before learning
The unregistered pilot produced only about 0.002–0.003 dB reconstruction gain on validation019. A validation-only offset diagnostic then found a native-grid mismatch: BasicVSR++ was optimal at zero displacement; TecoGAN was optimal at source sampling offset (-1.5, -1.5) HR pixels. On the five diagnostic frames, full-image RGB crop0 TecoGAN PSNR changed from 21.1097 to 26.4840 dB and LPIPS from 0.171882 to 0.152369. These are validation diagnostic numbers, not test results and not learned-gate gains.

The fixed setting is recorded in registration.json, applies before all G features and blending, and is unchanged on test data. Bicubic interpolation uses border replication, clamping and uint8 rounding. Native and registered TecoGAN are both included in the final test table; every fixed blend and learned gate uses the registered branch. Input ablations are retrained under this same registration. Do not attribute the registration effect to the neural gate. A single validation scene and an empirically calibrated global shift limit generalization claims.

## Frozen-branch sequence context
The learned gate uses three frames. The frozen BasicVSR++ branch still uses its recurrent bidirectional sequence context: 100-frame REDS clips and seven-frame Vimeo clips. Long Wild clips are processed in blocks of at most 100 frames for memory bounds, so block boundaries can affect the frozen branch. TecoGAN retains its recurrent state within each clip and resets between clips.

## Latency scope
Gate-only CUDA timings use prebuilt input tensors. Feature-plus-gate timings access file-backed branch caches and may include cache IO/page faults. Their cache state and order differ, so they cannot rank the variants by pipeline speed. Neither column is full-pipeline FPS.
