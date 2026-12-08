"""Evaluate Part 1 temporal-weight and unsharp ablations on REDS4.

Protocol: four 100-frame REDS4 sequences, RGB 1280x720, crop_border=0,
LPIPS-AlexNet v0.1, and TecoGAN-style temporal LPIPS (396 pairs/method).
"""

from __future__ import annotations
import os as _release_os

from pathlib import Path
import argparse
import csv
import json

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
BATCH_SIZE = 2

EXPERIMENTS = {
    "temporal_weights": (
        "center_only",
        "uniform_3",
        "triangular_3",
        "current_5",
        "center_heavy_5",
    ),
    "unsharp": (
        "sigma_0.5_amount_0.25",
        "sigma_0.5_amount_0.5",
        "sigma_0.5_amount_1",
        "sigma_1_amount_0.25",
        "sigma_1_amount_0.5",
        "sigma_1_amount_1",
        "sigma_1.5_amount_0.25",
        "sigma_1.5_amount_0.5",
        "sigma_1.5_amount_1",
    ),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--kind", choices=("temporal_weights", "unsharp", "all"), default="all"
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    return parser.parse_args()


def result_dir(kind: str, experiment: str, sequence: str) -> Path:
    method_folder = "temporal_average" if kind == "temporal_weights" else "temporal_average_unsharp"
    return (
        PROJECT
        / "results"
        / "ablations"
        / kind
        / experiment
        / method_folder
        / f"REDS_{sequence}"
    )


def list_pngs(folder: Path):
    files = sorted(folder.glob("*.png"))
    if len(files) != EXPECTED_FRAMES:
        raise ValueError(f"Expected {EXPECTED_FRAMES} PNGs in {folder}, found {len(files)}")
    return files


def load_rgb(path: Path):
    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != EXPECTED_SIZE:
            raise ValueError(f"Expected RGB 1280x720 image: {path}")
        return np.asarray(image, dtype=np.uint8).copy()


def tensor_from_arrays(arrays, device):
    batch = np.stack(arrays)
    tensor = torch.from_numpy(batch).permute(0, 3, 1, 2).float()
    return (tensor / 127.5 - 1.0).to(device)


def stats(values):
    array = np.asarray(values, dtype=np.float64)
    return float(array.mean()), float(array.std())


def consecutive_lpips(model, files, device, batch_size):
    values = []
    for start in range(1, len(files), batch_size):
        indices = range(start, min(start + batch_size, len(files)))
        previous = tensor_from_arrays([load_rgb(files[i - 1]) for i in indices], device)
        indices = range(start, min(start + batch_size, len(files)))
        current = tensor_from_arrays([load_rgb(files[i]) for i in indices], device)
        with torch.inference_mode():
            distances = model(previous, current).reshape(-1).detach().cpu().numpy()
        values.extend(float(value) for value in distances)
    if len(values) != 99:
        raise RuntimeError(f"Expected 99 consecutive-frame distances, got {len(values)}")
    return np.asarray(values, dtype=np.float64)


def generation_speed(kind, experiment):
    elapsed = 0.0
    frames = 0
    root = PROJECT / "results" / "ablations" / kind / experiment
    for log_path in sorted(root.glob("*.json")):
        payload = json.loads(log_path.read_text(encoding="utf-8"))
        for row in payload.get("results", []):
            elapsed += float(row["elapsed_seconds"])
            frames += int(row["frame_count"])
    return elapsed, (frames / elapsed if elapsed else None)


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_kind(kind, model, device, gt_temporal, batch_size):
    output_dir = PROJECT / "metrics" / "ablation_results" / kind
    output_dir.mkdir(parents=True, exist_ok=True)
    per_frame = []
    per_sequence = []
    spatial_overall = []
    per_pair = []
    temporal_per_sequence = []
    temporal_overall = []
    combined = []

    for experiment in EXPERIMENTS[kind]:
        all_psnr, all_ssim, all_lpips, all_tlpips = [], [], [], []
        for sequence in SEQUENCES:
            gt_files = list_pngs(DATA_ROOT / "val_sharp" / sequence)
            sr_files = list_pngs(result_dir(kind, experiment, sequence))
            if [p.name for p in gt_files] != [p.name for p in sr_files]:
                raise ValueError(f"Filename mismatch: {kind}/{experiment}/REDS_{sequence}")
            sequence_psnr, sequence_ssim, sequence_lpips = [], [], []
            print(f"Spatial: {kind} / {experiment} / REDS {sequence}", flush=True)
            for start in range(0, EXPECTED_FRAMES, batch_size):
                gt_arrays = [load_rgb(p) for p in gt_files[start : start + batch_size]]
                sr_arrays = [load_rgb(p) for p in sr_files[start : start + batch_size]]
                for offset, (gt, sr) in enumerate(zip(gt_arrays, sr_arrays)):
                    frame_index = start + offset
                    psnr_value = float(calculate_psnr(sr, gt, 0, "HWC", False))
                    ssim_value = float(calculate_ssim(sr, gt, 0, "HWC", False))
                    sequence_psnr.append(psnr_value)
                    sequence_ssim.append(ssim_value)
                    per_frame.append({
                        "experiment": experiment,
                        "sequence": sequence,
                        "frame_index": frame_index,
                        "filename": gt_files[frame_index].name,
                        "psnr": psnr_value,
                        "ssim": ssim_value,
                        "lpips": None,
                    })
                with torch.inference_mode():
                    distances = model(
                        tensor_from_arrays(sr_arrays, device),
                        tensor_from_arrays(gt_arrays, device),
                    ).reshape(-1).detach().cpu().numpy()
                for offset, value in enumerate(distances):
                    lpips_value = float(value)
                    sequence_lpips.append(lpips_value)
                    per_frame[-len(distances) + offset]["lpips"] = lpips_value

            all_psnr.extend(sequence_psnr)
            all_ssim.extend(sequence_ssim)
            all_lpips.extend(sequence_lpips)
            psnr_mean, psnr_std = stats(sequence_psnr)
            ssim_mean, ssim_std = stats(sequence_ssim)
            lpips_mean, lpips_std = stats(sequence_lpips)
            per_sequence.append({
                "experiment": experiment, "sequence": sequence, "frame_count": 100,
                "psnr_mean": psnr_mean, "psnr_std": psnr_std,
                "ssim_mean": ssim_mean, "ssim_std": ssim_std,
                "lpips_mean": lpips_mean, "lpips_std": lpips_std,
            })

            print(f"tLPIPS: {kind} / {experiment} / REDS {sequence}", flush=True)
            sr_temporal = consecutive_lpips(model, sr_files, device, batch_size)
            values = np.abs(gt_temporal[sequence] - sr_temporal)
            all_tlpips.extend(values.tolist())
            for pair_index, (gt_value, sr_value, value) in enumerate(
                zip(gt_temporal[sequence], sr_temporal, values), start=1
            ):
                per_pair.append({
                    "experiment": experiment, "sequence": sequence,
                    "previous_frame": pair_index - 1, "current_frame": pair_index,
                    "gt_consecutive_lpips": float(gt_value),
                    "sr_consecutive_lpips": float(sr_value),
                    "tlpips": float(value), "tlpips_x100": float(value * 100.0),
                })
            mean, std = stats(values)
            temporal_per_sequence.append({
                "experiment": experiment, "sequence": sequence, "pair_count": 99,
                "tlpips_mean": mean, "tlpips_std": std,
                "tlpips_x100_mean": mean * 100.0, "tlpips_x100_std": std * 100.0,
            })

        psnr_mean, psnr_std = stats(all_psnr)
        ssim_mean, ssim_std = stats(all_ssim)
        lpips_mean, lpips_std = stats(all_lpips)
        tlpips_mean, tlpips_std = stats(all_tlpips)
        elapsed, fps = generation_speed(kind, experiment)
        spatial_row = {
            "experiment": experiment, "frame_count": 400,
            "psnr_mean": psnr_mean, "psnr_std": psnr_std,
            "ssim_mean": ssim_mean, "ssim_std": ssim_std,
            "lpips_mean": lpips_mean, "lpips_std": lpips_std,
        }
        temporal_row = {
            "experiment": experiment, "pair_count": 396,
            "tlpips_mean": tlpips_mean, "tlpips_std": tlpips_std,
            "tlpips_x100_mean": tlpips_mean * 100.0,
            "tlpips_x100_std": tlpips_std * 100.0,
        }
        spatial_overall.append(spatial_row)
        temporal_overall.append(temporal_row)
        combined.append({
            **spatial_row,
            "tlpips_mean": tlpips_mean,
            "tlpips_x100_mean": tlpips_mean * 100.0,
            "generation_seconds_400frames": elapsed,
            "generation_fps": fps,
        })

    write_csv(output_dir / "per_frame_metrics.csv", per_frame, list(per_frame[0]))
    write_csv(output_dir / "per_sequence_summary.csv", per_sequence, list(per_sequence[0]))
    write_csv(output_dir / "overall_400frames_summary.csv", spatial_overall, list(spatial_overall[0]))
    write_csv(output_dir / "per_pair_tlpips.csv", per_pair, list(per_pair[0]))
    write_csv(output_dir / "per_sequence_tlpips_summary.csv", temporal_per_sequence, list(temporal_per_sequence[0]))
    write_csv(output_dir / "overall_396pairs_tlpips_summary.csv", temporal_overall, list(temporal_overall[0]))
    write_csv(output_dir / "combined_summary.csv", combined, list(combined[0]))
    payload = {
        "protocol": {
            "sequences": list(SEQUENCES), "frames_per_experiment": 400,
            "pairs_per_experiment": 396, "color_space": "RGB",
            "resolution": "1280x720", "crop_border": 0,
            "lpips_network": "AlexNet", "lpips_version": "0.1",
            "tlpips_formula": "abs(LPIPS(GT[t-1],GT[t])-LPIPS(SR[t-1],SR[t]))",
        },
        "kind": kind, "results": combined,
    }
    (output_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n{kind} overall results", flush=True)
    for row in combined:
        print(
            f"{row['experiment']:26s} PSNR {row['psnr_mean']:.4f} "
            f"SSIM {row['ssim_mean']:.6f} LPIPS {row['lpips_mean']:.6f} "
            f"tLPIPS {row['tlpips_mean']:.6f}", flush=True
        )


def main():
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; protocol: RGB, crop_border=0, LPIPS AlexNet v0.1", flush=True)
    model = lpips.LPIPS(net="alex", version="0.1").to(device).eval()
    gt_temporal = {}
    for sequence in SEQUENCES:
        print(f"Reference temporal LPIPS / REDS {sequence}", flush=True)
        gt_files = list_pngs(DATA_ROOT / "val_sharp" / sequence)
        gt_temporal[sequence] = consecutive_lpips(model, gt_files, device, args.batch_size)
    kinds = EXPERIMENTS if args.kind == "all" else (args.kind,)
    for kind in kinds:
        evaluate_kind(kind, model, device, gt_temporal, args.batch_size)


if __name__ == "__main__":
    main()
