"""Evaluate all project methods on the four REDS4 sequences.

Protocol: 400 RGB frames, crop_border=0, full 1280x720 resolution,
PSNR/SSIM from BasicSR, and LPIPS-AlexNet v0.1 on [-1, 1] RGB tensors.
"""
import os as _release_os

from pathlib import Path
import argparse
import csv
import json
import re

import lpips
import numpy as np
import torch
from PIL import Image
from basicsr.metrics import calculate_psnr, calculate_ssim


PROJECT = Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])))
DATA_ROOT = Path((Path(_release_os.environ["VSR_DATA_ROOT"])))
SEQUENCES = ("000", "011", "015", "020")
EXPECTED_FRAMES = 100
EXPECTED_SIZE = (1280, 720)
OUTPUT_DIR = PROJECT / "metrics" / "results_REDS4"


def method_dir(method: str, sequence: str) -> Path:
    paths = {
        "LRConsistencyV5": PROJECT / "results" / "lr_consistency_v5" / f"REDS_{sequence}" / "BP_050",
        "DetailHybridV2": PROJECT / "results" / "adaptive_hybrid_detail_v2" / f"REDS_{sequence}",
        "Bicubic": PROJECT / "results" / "part1" / "bicubic" / f"REDS_{sequence}",
        "Lanczos": PROJECT / "results" / "part1" / "lanczos" / f"REDS_{sequence}",
        "TemporalAverage": (
            PROJECT / "results" / "part1" / "temporal_average" / f"REDS_{sequence}"
        ),
        "TemporalAverage_Unsharp": (
            PROJECT
            / "results"
            / "part1"
            / "temporal_average_unsharp"
            / f"REDS_{sequence}"
        ),
        "EDSR": (
            PROJECT
            / "third_party"
            / "BasicSR"
            / "results"
            / f"course_EDSR_Mx4_REDS{sequence}"
            / "visualization"
            / f"REDS{sequence}"
        ),
        "EDSR-Finetuned-10k": (
            PROJECT
            / "third_party"
            / "BasicSR"
            / "results"
            / f"course_EDSR_Mx4_FT10k_REDS{sequence}"
            / "visualization"
            / f"REDS{sequence}"
        ),
        "TecoGAN": PROJECT / "results" / "tecogan" / f"REDS_{sequence}",
        "AdaptiveHybrid": (
            PROJECT
            / "results"
            / "adaptive_hybrid"
            / f"REDS_{sequence}"
            / "AdaptiveHybrid"
        ),
    }

    if method == "EDVR":
        run_name = "course_EDVR_REDS1_x4" if sequence == "000" else "course_EDVR_REDS3_x4"
        return (
            PROJECT
            / "third_party"
            / "BasicSR"
            / "results"
            / run_name
            / "visualization"
            / "REDS4"
            / sequence
        )

    return paths[method]


METHODS = (
    "Bicubic",
    "Lanczos",
    "TemporalAverage",
    "TemporalAverage_Unsharp",
    "EDSR",
    "EDSR-Finetuned-10k",
    "EDVR",
    "TecoGAN",
    "AdaptiveHybrid",
    "DetailHybridV2",
    "LRConsistencyV5",
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


def list_pngs(folder: Path):
    indexed = {}
    for path in folder.glob("*.png"):
        match = re.search(r"(?<!\d)(\d{8})(?!\d)", path.stem)
        if match is None:
            raise ValueError(f"Missing eight-digit frame ID: {path}")
        key = int(match.group(1))
        if key in indexed:
            raise ValueError(f"Duplicate frame ID {key} in {folder}")
        indexed[key] = path
    if set(indexed) != set(range(EXPECTED_FRAMES)):
        raise ValueError(f"Expected exact frame IDs 0..99 in {folder}; found {sorted(indexed)}")
    files = [indexed[key] for key in range(EXPECTED_FRAMES)]
    if len(files) != EXPECTED_FRAMES:
        raise ValueError(
            f"Expected {EXPECTED_FRAMES} PNG files in {folder}, found {len(files)}"
        )
    return files


def load_rgb(path: Path):
    with Image.open(path) as image:
        if image.mode != "RGB":
            raise ValueError(f"Expected RGB image, got {image.mode}: {path}")
        if image.size != EXPECTED_SIZE:
            raise ValueError(
                f"Expected {EXPECTED_SIZE[0]}x{EXPECTED_SIZE[1]}, got "
                f"{image.size[0]}x{image.size[1]}: {path}"
            )
        return np.asarray(image, dtype=np.uint8)


def to_lpips_tensor(image: np.ndarray, device):
    tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).float()
    return (tensor.unsqueeze(0) / 127.5 - 1.0).to(device)


def stats(values):
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
    }


def main():
    args = parse_args()
    output_dir = args.output_dir
    methods = tuple(args.methods) if args.methods else METHODS
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluation device: {device}")
    print("Protocol: RGB, crop_border=0, LPIPS AlexNet v0.1")

    lpips_model = lpips.LPIPS(net="alex", version="0.1").to(device)
    lpips_model.eval()

    per_frame_rows = []
    per_sequence_rows = []
    overall_rows = []

    for method in methods:
        all_psnr = []
        all_ssim = []
        all_lpips = []

        for sequence in SEQUENCES:
            gt_files = list_pngs(DATA_ROOT / "val_sharp" / sequence)
            sr_folder = method_dir(method, sequence)
            sr_files = list_pngs(sr_folder)

            sequence_psnr = []
            sequence_ssim = []
            sequence_lpips = []
            print(f"\nEvaluating {method} / REDS {sequence}: {len(sr_files)} frames")

            for frame_index, (gt_path, sr_path) in enumerate(zip(gt_files, sr_files)):
                gt = load_rgb(gt_path)
                sr = load_rgb(sr_path)

                psnr_value = float(
                    calculate_psnr(
                        sr,
                        gt,
                        crop_border=0,
                        input_order="HWC",
                        test_y_channel=False,
                    )
                )
                ssim_value = float(
                    calculate_ssim(
                        sr,
                        gt,
                        crop_border=0,
                        input_order="HWC",
                        test_y_channel=False,
                    )
                )

                with torch.inference_mode():
                    lpips_value = float(
                        lpips_model(
                            to_lpips_tensor(sr, device),
                            to_lpips_tensor(gt, device),
                        ).item()
                    )

                sequence_psnr.append(psnr_value)
                sequence_ssim.append(ssim_value)
                sequence_lpips.append(lpips_value)
                per_frame_rows.append(
                    {
                        "method": method,
                        "sequence": sequence,
                        "frame_index": frame_index,
                        "gt_file": gt_path.name,
                        "sr_file": sr_path.name,
                        "psnr": psnr_value,
                        "ssim": ssim_value,
                        "lpips": lpips_value,
                    }
                )

                if (frame_index + 1) % 20 == 0:
                    print(f"  {frame_index + 1}/{EXPECTED_FRAMES} frames")

            all_psnr.extend(sequence_psnr)
            all_ssim.extend(sequence_ssim)
            all_lpips.extend(sequence_lpips)

            psnr_stats = stats(sequence_psnr)
            ssim_stats = stats(sequence_ssim)
            lpips_stats = stats(sequence_lpips)
            per_sequence_rows.append(
                {
                    "method": method,
                    "sequence": sequence,
                    "frame_count": len(sequence_psnr),
                    "psnr_mean": psnr_stats["mean"],
                    "psnr_std": psnr_stats["std"],
                    "ssim_mean": ssim_stats["mean"],
                    "ssim_std": ssim_stats["std"],
                    "lpips_mean": lpips_stats["mean"],
                    "lpips_std": lpips_stats["std"],
                }
            )

        psnr_stats = stats(all_psnr)
        ssim_stats = stats(all_ssim)
        lpips_stats = stats(all_lpips)
        overall_rows.append(
            {
                "method": method,
                "frame_count": len(all_psnr),
                "psnr_mean": psnr_stats["mean"],
                "psnr_std": psnr_stats["std"],
                "ssim_mean": ssim_stats["mean"],
                "ssim_std": ssim_stats["std"],
                "lpips_mean": lpips_stats["mean"],
                "lpips_std": lpips_stats["std"],
            }
        )

    per_frame_fields = [
        "method",
        "sequence",
        "frame_index",
        "gt_file",
        "sr_file",
        "psnr",
        "ssim",
        "lpips",
    ]
    summary_fields = [
        "method",
        "sequence",
        "frame_count",
        "psnr_mean",
        "psnr_std",
        "ssim_mean",
        "ssim_std",
        "lpips_mean",
        "lpips_std",
    ]
    overall_fields = [field for field in summary_fields if field != "sequence"]

    with (output_dir / "per_frame_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=per_frame_fields)
        writer.writeheader()
        writer.writerows(per_frame_rows)

    with (output_dir / "per_sequence_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(per_sequence_rows)

    with (output_dir / "overall_400frames_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=overall_fields)
        writer.writeheader()
        writer.writerows(overall_rows)

    result = {
        "protocol": {
            "sequences": list(SEQUENCES),
            "frames_per_sequence": EXPECTED_FRAMES,
            "total_frames_per_method": EXPECTED_FRAMES * len(SEQUENCES),
            "color_space": "RGB",
            "resolution": "1280x720",
            "crop_border": 0,
            "lpips_network": "AlexNet",
            "lpips_version": "0.1",
        },
        "per_sequence": per_sequence_rows,
        "overall_400frames": overall_rows,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)

    print("\nOverall REDS4 results (400 frames per method)")
    print("=" * 78)
    for row in overall_rows:
        print(
            f"{row['method']:25s} | PSNR {row['psnr_mean']:.4f} | "
            f"SSIM {row['ssim_mean']:.6f} | LPIPS {row['lpips_mean']:.6f}"
        )
    print(f"\nResults directory: {output_dir}")


if __name__ == "__main__":
    main()
