import os as _release_os
from pathlib import Path
import csv
import json

import lpips
import numpy as np
import torch
from PIL import Image
from basicsr.metrics import calculate_psnr, calculate_ssim


GT_DIR = Path(
    (Path(_release_os.environ["VSR_DATA_ROOT"]) / 'val_sharp/000')
)

METHOD_DIRS = {
    "Bicubic": Path(
        (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'results/part1/bicubic/REDS_000')
    ),
    "Lanczos": Path(
        (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'results/part1/lanczos/REDS_000')
    ),
    "TemporalAverage": Path(
        (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'results/part1/temporal_average/REDS_000')
    ),
    "TemporalAverage_Unsharp": Path(
        (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'results/part1/temporal_average_unsharp/REDS_000')
    ),
    "EDSR": Path(
        (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'third_party/BasicSR/results/course_EDSR_Mx4_REDS000/visualization/REDS000')
    ),
    "EDVR": Path(
        (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'third_party/BasicSR/results/course_EDVR_REDS1_x4/visualization/REDS4/000')
    ),
    "TecoGAN": Path(
        (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'results/tecogan/REDS_000')
    ),
}

OUTPUT_DIR = Path(
    (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'metrics/results_REDS000')
)


def list_pngs(folder: Path):
    files = sorted(folder.glob("*.png"))
    if not files:
        raise FileNotFoundError(f"No PNG files found in: {folder}")
    return files


def load_rgb(path: Path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def to_lpips_tensor(image: np.ndarray, device):
    tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).float()
    tensor = tensor.unsqueeze(0) / 127.5 - 1.0
    return tensor.to(device)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    gt_files = list_pngs(GT_DIR)
    if len(gt_files) != 100:
        raise ValueError(f"Expected 100 GT frames, found {len(gt_files)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluation device: {device}")

    lpips_model = lpips.LPIPS(net="alex").to(device)
    lpips_model.eval()

    per_frame_rows = []
    summary = {}

    for method_name, method_dir in METHOD_DIRS.items():
        sr_files = list_pngs(method_dir)

        if len(sr_files) != len(gt_files):
            raise ValueError(
                f"{method_name}: SR count {len(sr_files)} "
                f"does not match GT count {len(gt_files)}"
            )

        psnr_values = []
        ssim_values = []
        lpips_values = []

        print(f"\nEvaluating {method_name}: {len(sr_files)} frames")

        for index, (gt_path, sr_path) in enumerate(zip(gt_files, sr_files)):
            gt = load_rgb(gt_path)
            sr = load_rgb(sr_path)

            if gt.shape != sr.shape:
                raise ValueError(
                    f"Frame {index}: shape mismatch: "
                    f"GT={gt.shape}, {method_name}={sr.shape}"
                )

            psnr_value = calculate_psnr(
                sr,
                gt,
                crop_border=0,
                input_order="HWC",
                test_y_channel=False,
            )

            ssim_value = calculate_ssim(
                sr,
                gt,
                crop_border=0,
                input_order="HWC",
                test_y_channel=False,
            )

            with torch.no_grad():
                gt_tensor = to_lpips_tensor(gt, device)
                sr_tensor = to_lpips_tensor(sr, device)
                lpips_value = float(
                    lpips_model(sr_tensor, gt_tensor).item()
                )

            psnr_values.append(float(psnr_value))
            ssim_values.append(float(ssim_value))
            lpips_values.append(lpips_value)

            per_frame_rows.append(
                {
                    "method": method_name,
                    "frame_index": index,
                    "gt_file": gt_path.name,
                    "sr_file": sr_path.name,
                    "psnr": float(psnr_value),
                    "ssim": float(ssim_value),
                    "lpips": lpips_value,
                }
            )

            if (index + 1) % 10 == 0:
                print(f"  {index + 1}/{len(gt_files)} frames")

        summary[method_name] = {
            "frame_count": len(sr_files),
            "psnr_mean": float(np.mean(psnr_values)),
            "psnr_std": float(np.std(psnr_values)),
            "ssim_mean": float(np.mean(ssim_values)),
            "ssim_std": float(np.std(ssim_values)),
            "lpips_mean": float(np.mean(lpips_values)),
            "lpips_std": float(np.std(lpips_values)),
        }

    per_frame_path = OUTPUT_DIR / "per_frame_metrics.csv"
    with per_frame_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "method",
                "frame_index",
                "gt_file",
                "sr_file",
                "psnr",
                "ssim",
                "lpips",
            ],
        )
        writer.writeheader()
        writer.writerows(per_frame_rows)

    summary_path = OUTPUT_DIR / "summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    summary_csv_path = OUTPUT_DIR / "summary.csv"
    with summary_csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "method",
                "frame_count",
                "psnr_mean",
                "psnr_std",
                "ssim_mean",
                "ssim_std",
                "lpips_mean",
                "lpips_std",
            ]
        )

        for method_name, values in summary.items():
            writer.writerow(
                [
                    method_name,
                    values["frame_count"],
                    values["psnr_mean"],
                    values["psnr_std"],
                    values["ssim_mean"],
                    values["ssim_std"],
                    values["lpips_mean"],
                    values["lpips_std"],
                ]
            )

    print("\nFinal results")
    print("=" * 75)

    for method_name, values in summary.items():
        print(
            f"{method_name:10s} | "
            f"PSNR {values['psnr_mean']:.4f} | "
            f"SSIM {values['ssim_mean']:.6f} | "
            f"LPIPS {values['lpips_mean']:.6f}"
        )

    print(f"\nPer-frame CSV: {per_frame_path}")
    print(f"Summary CSV:   {summary_csv_path}")
    print(f"Summary JSON:  {summary_path}")


if __name__ == "__main__":
    main()