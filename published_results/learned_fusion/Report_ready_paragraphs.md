# Report-ready findings

All values below come from the frozen final evaluations. Calibration and model choices used validation019 only.

## REDS

On REDS (3,000 evaluated GT frames), BasicVSR++ achieved 31.8159 dB PSNR, 0.891391 SSIM, 0.155473 LPIPS and 4.4057 FID. The reconstruction gate changed PSNR by +0.0022 dB. This small numerical gain should not be described as a substantial reconstruction improvement.

The perceptual gate achieved 31.5393 dB PSNR, 0.881165 SSIM, 0.134850 LPIPS and 4.8241 FID. Relative to BasicVSR++, LPIPS was 13.26% lower, FID was 9.50% higher, and PSNR changed by -0.2766 dB. These results describe a reconstruction-perception trade-off rather than improvement in every metric.

Fixed registration changed native TecoGAN PSNR by +5.1012 dB and LPIPS by -0.014716. The native and registered baselines are both reported. This preprocessing gain must not be attributed to the learned gate.

The single-frame, aligned three-frame and aligned three-frame-plus-DoG reconstruction gates achieved 31.8169, 31.8179 and 31.8176 dB, respectively. These experiments do not establish a large reconstruction benefit from the added input features.

## Temporal loss on REDS

Compared with the perceptual-only gate, temporal training changed PSNR by +0.1448 dB, LPIPS by +0.006735, tLPIPS by +0.000859, masked GT-reference motion residual by -0.000445, and Warp MAE by -0.000447. It did not improve test tLPIPS relative to the perceptual gate, despite being selected by validation tLPIPS. Do not claim universal temporal superiority. The motion-residual objective and feature-variation metric assess different aspects.

## Vimeo

On Vimeo (7,824 evaluated GT frames), BasicVSR++ achieved 34.5388 dB PSNR, 0.926401 SSIM, 0.096792 LPIPS and 10.0760 FID. The reconstruction gate changed PSNR by +0.0034 dB. This small numerical gain should not be described as a substantial reconstruction improvement.

The perceptual gate achieved 34.2339 dB PSNR, 0.921373 SSIM, 0.087057 LPIPS and 7.6648 FID. Relative to BasicVSR++, LPIPS was 10.06% lower, FID was 23.93% lower, and PSNR changed by -0.3049 dB. These results describe a reconstruction-perception trade-off rather than improvement in every metric.

Fixed registration changed native TecoGAN PSNR by +7.1925 dB and LPIPS by -0.019765. The native and registered baselines are both reported. This preprocessing gain must not be attributed to the learned gate.

The single-frame, aligned three-frame and aligned three-frame-plus-DoG reconstruction gates achieved 34.5404, 34.5422 and 34.5424 dB, respectively. These experiments do not establish a large reconstruction benefit from the added input features.

Vimeo provides center-frame GT only. GT-referenced temporal measures are unavailable and remain N/A.

## Training effort

The experiment completed 10 unique training runs and 50,000 optimizer updates. The selected gate contains 377,601 trainable parameters. BasicVSR++, TecoGAN, SPyNet and LPIPS weights remain frozen. Full settings are in all_training_runs.csv. The same-budget input ablation must be distinguished from the wider oracle-warmup refinement.

## Evidence limits

Paired bootstrap intervals describe test sampling at clip/source-video level, not uncertainty across independent training seeds. Ratios are blending coefficients, not calibrated uncertainty probabilities. The network does not explicitly recognize faces or text. Wild results use the archived self-filmed clip and separately labeled stock footage, with synthetic downsampling and no native GT quality scores.
