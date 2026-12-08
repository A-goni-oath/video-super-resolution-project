"""Evaluate REDS 000 adaptive-fusion ablations with the project protocol."""

from __future__ import annotations
import os as _release_os

import csv
import json
import re
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch
from basicsr.metrics import calculate_psnr, calculate_ssim
from PIL import Image

from evaluate_temporal_consistency import (
    create_valid_mask,
    estimate_flow,
    masked_mean,
    warp_to_current,
)


PROJECT = Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])))
GT_DIR = Path((Path(_release_os.environ["VSR_DATA_ROOT"]) / 'val_sharp/000'))
HYBRID_ROOT = PROJECT / "results" / "adaptive_hybrid" / "REDS_000"
OUTPUT_DIR = PROJECT / "metrics" / "adaptive_hybrid_REDS000"
FRAME_ID_PATTERN = re.compile(r"(\d{8})")
BATCH_SIZE = 4

METHOD_DIRS = {
    "EDVR": (
        PROJECT
        / "third_party"
        / "BasicSR"
        / "results"
        / "course_EDVR_REDS1_x4"
        / "visualization"
        / "REDS4"
        / "000"
    ),
    "TecoGAN": PROJECT / "results" / "tecogan" / "REDS_000",
    "FixedBlend_020": HYBRID_ROOT / "FixedBlend_020",
    "FixedBlend_035": HYBRID_ROOT / "FixedBlend_035",
    "AdaptiveHybrid": HYBRID_ROOT / "AdaptiveHybrid",
    "AdaptiveHybrid_Temporal": HYBRID_ROOT / "AdaptiveHybrid_Temporal",
}
NEW_METHODS = (
    "FixedBlend_020",
    "FixedBlend_035",
    "AdaptiveHybrid",
    "AdaptiveHybrid_Temporal",
)


def indexed_frames(folder: Path) -> dict[str, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Directory not found: {folder}")
    frames: dict[str, Path] = {}
    for path in sorted(folder.glob("*.png")):
        match = FRAME_ID_PATTERN.search(path.name)
        if match is None:
            continue
        frame_id = match.group(1)
        if frame_id in frames:
            raise ValueError(f"Duplicate frame ID {frame_id} in {folder}")
        frames[frame_id] = path
    expected = {f"{index:08d}" for index in range(100)}
    if set(frames) != expected:
        missing = sorted(expected - set(frames))
        extra = sorted(set(frames) - expected)
        raise ValueError(
            f"Invalid frame IDs in {folder}: count={len(frames)}, "
            f"missing={missing[:5]}, extra={extra[:5]}"
        )
    return frames


def load_rgb_uint8(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if array.shape != (720, 1280, 3):
        raise ValueError(f"Expected RGB 1280x720 image, got {array.shape}: {path}")
    return array


def load_rgb_float(path: Path) -> np.ndarray:
    return load_rgb_uint8(path).astype(np.float32)


def lpips_tensor_batch(paths: list[Path], device: torch.device) -> torch.Tensor:
    arrays = [load_rgb_uint8(path).copy() for path in paths]
    tensor = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).float()
    return (tensor / 127.5 - 1.0).to(device)


def paired_lpips(
    model: torch.nn.Module,
    first_paths: list[Path],
    second_paths: list[Path],
    device: torch.device,
) -> np.ndarray:
    if len(first_paths) != len(second_paths):
        raise ValueError("LPIPS input list lengths do not match")
    values: list[float] = []
    for start in range(0, len(first_paths), BATCH_SIZE):
        stop = min(start + BATCH_SIZE, len(first_paths))
        first = lpips_tensor_batch(first_paths[start:stop], device)
        second = lpips_tensor_batch(second_paths[start:stop], device)
        with torch.inference_mode():
            distances = model(first, second).reshape(-1).detach().cpu().numpy()
        values.extend(float(value) for value in distances)
    return np.asarray(values, dtype=np.float64)


def consecutive_lpips(
    model: torch.nn.Module,
    paths: list[Path],
    device: torch.device,
) -> np.ndarray:
    return paired_lpips(model, paths[:-1], paths[1:], device)


def summarize(values: list[float] | np.ndarray, prefix: str) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        f"{prefix}_mean": float(np.mean(array)),
        f"{prefix}_std": float(np.std(array)),
    }


def evaluate_quality(
    frame_ids: list[str],
    gt_frames: dict[str, Path],
    method_frames: dict[str, dict[str, Path]],
    lpips_model: torch.nn.Module,
    device: torch.device,
) -> tuple[dict[str, dict[str, float]], list[dict[str, object]]]:
    gt_paths = [gt_frames[frame_id] for frame_id in frame_ids]
    summary: dict[str, dict[str, float]] = {}
    rows: list[dict[str, object]] = []

    for method, frames in method_frames.items():
        print(f"Quality: {method}", flush=True)
        method_paths = [frames[frame_id] for frame_id in frame_ids]
        lpips_values = paired_lpips(lpips_model, method_paths, gt_paths, device)
        psnr_values: list[float] = []
        ssim_values: list[float] = []

        for index, frame_id in enumerate(frame_ids):
            gt = load_rgb_uint8(gt_paths[index])
            sr = load_rgb_uint8(method_paths[index])
            psnr = float(
                calculate_psnr(
                    sr, gt, crop_border=0, input_order="HWC", test_y_channel=False
                )
            )
            ssim = float(
                calculate_ssim(
                    sr, gt, crop_border=0, input_order="HWC", test_y_channel=False
                )
            )
            psnr_values.append(psnr)
            ssim_values.append(ssim)
            rows.append(
                {
                    "method": method,
                    "frame_id": frame_id,
                    "psnr": psnr,
                    "ssim": ssim,
                    "lpips": float(lpips_values[index]),
                }
            )

        summary[method] = {
            "frame_count": len(frame_ids),
            **summarize(psnr_values, "psnr"),
            **summarize(ssim_values, "ssim"),
            **summarize(lpips_values, "lpips"),
        }
    return summary, rows


def evaluate_tlpips(
    frame_ids: list[str],
    gt_frames: dict[str, Path],
    method_frames: dict[str, dict[str, Path]],
    lpips_model: torch.nn.Module,
    device: torch.device,
) -> tuple[dict[str, dict[str, float]], list[dict[str, object]]]:
    gt_paths = [gt_frames[frame_id] for frame_id in frame_ids]
    print("tLPIPS: reference GT", flush=True)
    gt_distances = consecutive_lpips(lpips_model, gt_paths, device)
    summary: dict[str, dict[str, float]] = {}
    rows: list[dict[str, object]] = []

    for method, frames in method_frames.items():
        print(f"tLPIPS: {method}", flush=True)
        paths = [frames[frame_id] for frame_id in frame_ids]
        sr_distances = consecutive_lpips(lpips_model, paths, device)
        values = np.abs(gt_distances - sr_distances)
        summary[method] = {
            "temporal_pair_count": len(values),
            **summarize(values, "tlpips"),
            "tlpips_x100_mean": float(np.mean(values) * 100.0),
            "tlpips_x100_std": float(np.std(values) * 100.0),
        }
        for pair_index, value in enumerate(values, start=1):
            rows.append(
                {
                    "method": method,
                    "previous_frame": frame_ids[pair_index - 1],
                    "current_frame": frame_ids[pair_index],
                    "gt_consecutive_lpips": float(gt_distances[pair_index - 1]),
                    "sr_consecutive_lpips": float(sr_distances[pair_index - 1]),
                    "tlpips": float(value),
                }
            )
    return summary, rows


def evaluate_flow_metrics(
    frame_ids: list[str],
    gt_frames: dict[str, Path],
    method_frames: dict[str, dict[str, Path]],
) -> tuple[dict[str, dict[str, float]], list[dict[str, object]]]:
    previous_gt = load_rgb_float(gt_frames[frame_ids[0]])
    previous_sr = {
        method: load_rgb_float(frames[frame_ids[0]])
        for method, frames in method_frames.items()
    }
    values = {
        method: {"warp_mae": [], "gt_twe": [], "valid_fraction": []}
        for method in method_frames
    }
    rows: list[dict[str, object]] = []

    for index in range(1, len(frame_ids)):
        frame_id = frame_ids[index]
        current_gt = load_rgb_float(gt_frames[frame_id])
        forward_flow, backward_flow = estimate_flow(previous_gt, current_gt)
        valid_mask = create_valid_mask(forward_flow, backward_flow)
        warped_previous_gt = warp_to_current(previous_gt, backward_flow)
        gt_temporal_change = current_gt - warped_previous_gt
        valid_fraction = float(np.mean(valid_mask))

        for method, frames in method_frames.items():
            current_sr = load_rgb_float(frames[frame_id])
            warped_previous_sr = warp_to_current(
                previous_sr[method], backward_flow
            )
            sr_temporal_change = current_sr - warped_previous_sr
            warp_error = np.mean(
                np.abs(current_sr - warped_previous_sr), axis=2
            )
            gt_twe_error = np.mean(
                np.abs(sr_temporal_change - gt_temporal_change), axis=2
            )
            warp_mae = masked_mean(warp_error, valid_mask)
            gt_twe = masked_mean(gt_twe_error, valid_mask)
            values[method]["warp_mae"].append(warp_mae)
            values[method]["gt_twe"].append(gt_twe)
            values[method]["valid_fraction"].append(valid_fraction)
            rows.append(
                {
                    "method": method,
                    "previous_frame": frame_ids[index - 1],
                    "current_frame": frame_id,
                    "warp_mae": warp_mae,
                    "gt_twe": gt_twe,
                    "valid_fraction": valid_fraction,
                }
            )
            previous_sr[method] = current_sr

        previous_gt = current_gt
        if index % 10 == 0 or index == len(frame_ids) - 1:
            print(f"Flow metrics: {index}/99 pairs", flush=True)

    summary = {
        method: {
            **summarize(method_values["warp_mae"], "warp_mae"),
            **summarize(method_values["gt_twe"], "gt_twe"),
            "valid_fraction_mean": float(
                np.mean(method_values["valid_fraction"])
            ),
        }
        for method, method_values in values.items()
    }
    return summary, rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    gt_frames = indexed_frames(GT_DIR)
    method_frames = {
        method: indexed_frames(folder) for method, folder in METHOD_DIRS.items()
    }
    frame_ids = sorted(gt_frames)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Evaluation device: {device}", flush=True)
    lpips_model = lpips.LPIPS(net="alex", version="0.1").to(device).eval()

    quality, quality_rows = evaluate_quality(
        frame_ids, gt_frames, method_frames, lpips_model, device
    )
    tlpips, tlpips_rows = evaluate_tlpips(
        frame_ids, gt_frames, method_frames, lpips_model, device
    )
    flow, flow_rows = evaluate_flow_metrics(
        frame_ids, gt_frames, method_frames
    )

    combined: list[dict[str, object]] = []
    for method in METHOD_DIRS:
        combined.append(
            {
                "method": method,
                **quality[method],
                **tlpips[method],
                **flow[method],
            }
        )

    edvr = next(row for row in combined if row["method"] == "EDVR")
    tecogan = next(row for row in combined if row["method"] == "TecoGAN")
    adaptive = next(row for row in combined if row["method"] == "AdaptiveHybrid")
    temporal = next(
        row for row in combined if row["method"] == "AdaptiveHybrid_Temporal"
    )
    criteria: list[dict[str, object]] = []
    for method in NEW_METHODS:
        row = next(item for item in combined if item["method"] == method)
        criteria.append(
            {
                "method": method,
                "psnr_above_tecogan": row["psnr_mean"] > tecogan["psnr_mean"],
                "ssim_above_tecogan": row["ssim_mean"] > tecogan["ssim_mean"],
                "lpips_not_over_5pct_worse_than_edvr": (
                    row["lpips_mean"] <= edvr["lpips_mean"] * 1.05
                ),
                "gt_twe_below_tecogan": row["gt_twe_mean"] < tecogan["gt_twe_mean"],
                "warp_mae_below_tecogan": (
                    row["warp_mae_mean"] < tecogan["warp_mae_mean"]
                ),
            }
        )
    temporal_criterion = {
        "criterion": "AdaptiveHybrid_Temporal tLPIPS below AdaptiveHybrid",
        "passed": temporal["tlpips_mean"] < adaptive["tlpips_mean"],
        "adaptive_tlpips": adaptive["tlpips_mean"],
        "temporal_tlpips": temporal["tlpips_mean"],
    }

    write_csv(OUTPUT_DIR / "per_frame_quality.csv", quality_rows)
    write_csv(OUTPUT_DIR / "per_pair_tlpips.csv", tlpips_rows)
    write_csv(OUTPUT_DIR / "per_pair_flow_metrics.csv", flow_rows)
    write_csv(OUTPUT_DIR / "summary.csv", combined)
    write_csv(OUTPUT_DIR / "success_criteria.csv", criteria)

    payload = {
        "protocol": {
            "sequence": "REDS 000",
            "frames": 100,
            "temporal_pairs": 99,
            "image_metrics": "RGB, crop_border=0",
            "lpips_network": "AlexNet v0.1",
            "tlpips_formula": "abs(LPIPS(GT[t-1], GT[t]) - LPIPS(SR[t-1], SR[t]))",
            "flow": "GT-derived bidirectional DIS flow with forward-backward valid mask",
        },
        "summary": combined,
        "success_criteria": criteria,
        "temporal_success_criterion": temporal_criterion,
    }
    with (OUTPUT_DIR / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)

    print("\nREDS 000 adaptive-hybrid evaluation", flush=True)
    print("=" * 120, flush=True)
    for row in combined:
        print(
            f"{row['method']:27s} | PSNR {row['psnr_mean']:.4f} | "
            f"SSIM {row['ssim_mean']:.6f} | LPIPS {row['lpips_mean']:.6f} | "
            f"tLPIPS {row['tlpips_mean']:.6f} | GT-TWE {row['gt_twe_mean']:.4f} | "
            f"Warp MAE {row['warp_mae_mean']:.4f}",
            flush=True,
        )
    print(f"\nTemporal criterion passed: {temporal_criterion['passed']}", flush=True)
    print(f"Results: {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
