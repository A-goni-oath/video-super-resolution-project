"""Evaluate flow-based temporal consistency on all four REDS4 sequences."""
import os as _release_os

from pathlib import Path
import csv
import json

import numpy as np

from evaluate_temporal_consistency import (
    create_valid_mask,
    estimate_flow,
    list_pngs,
    load_rgb,
    masked_mean,
    warp_to_current,
)


PROJECT = Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])))
DATA_ROOT = Path((Path(_release_os.environ["VSR_DATA_ROOT"])))
SEQUENCES = ("000", "011", "015", "020")
OUTPUT_DIR = PROJECT / "metrics" / "temporal_results_REDS4"
METHODS = (
    "Bicubic",
    "Lanczos",
    "TemporalAverage",
    "TemporalAverage_Unsharp",
    "EDSR",
    "EDVR",
    "TecoGAN",
)


def method_dir(method: str, sequence: str) -> Path:
    if method == "Bicubic":
        return PROJECT / "results" / "part1" / "bicubic" / f"REDS_{sequence}"
    if method == "Lanczos":
        return PROJECT / "results" / "part1" / "lanczos" / f"REDS_{sequence}"
    if method == "TemporalAverage":
        return PROJECT / "results" / "part1" / "temporal_average" / f"REDS_{sequence}"
    if method == "TemporalAverage_Unsharp":
        return (
            PROJECT
            / "results"
            / "part1"
            / "temporal_average_unsharp"
            / f"REDS_{sequence}"
        )
    if method == "EDSR":
        return (
            PROJECT
            / "third_party"
            / "BasicSR"
            / "results"
            / f"course_EDSR_Mx4_REDS{sequence}"
            / "visualization"
            / f"REDS{sequence}"
        )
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
    if method == "TecoGAN":
        return PROJECT / "results" / "tecogan" / f"REDS_{sequence}"
    raise KeyError(method)


def aggregate(rows):
    result = []
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method]
        result.append(
            {
                "method": method,
                "pair_count": len(selected),
                "warp_mae_mean": float(np.mean([row["warp_mae"] for row in selected])),
                "warp_mae_std": float(np.std([row["warp_mae"] for row in selected])),
                "gt_twe_mean": float(np.mean([row["gt_twe"] for row in selected])),
                "gt_twe_std": float(np.std([row["gt_twe"] for row in selected])),
                "valid_fraction_mean": float(
                    np.mean([row["valid_fraction"] for row in selected])
                ),
            }
        )
    return result


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    per_pair_rows = []
    per_sequence_rows = []

    for sequence in SEQUENCES:
        gt_files = list_pngs(DATA_ROOT / "val_sharp" / sequence)
        method_files = {
            method: list_pngs(method_dir(method, sequence)) for method in METHODS
        }
        previous_gt = load_rgb(gt_files[0])
        previous_sr = {method: load_rgb(files[0]) for method, files in method_files.items()}
        sequence_rows = []

        print(f"\nEvaluating temporal consistency / REDS {sequence}")
        for frame_index in range(1, len(gt_files)):
            current_gt = load_rgb(gt_files[frame_index])
            forward_flow, backward_flow = estimate_flow(previous_gt, current_gt)
            valid_mask = create_valid_mask(forward_flow, backward_flow)
            warped_previous_gt = warp_to_current(previous_gt, backward_flow)
            gt_temporal_change = current_gt - warped_previous_gt
            valid_fraction = float(np.mean(valid_mask))

            for method, files in method_files.items():
                current_sr = load_rgb(files[frame_index])
                if current_sr.shape != current_gt.shape:
                    raise ValueError(
                        f"{method}, REDS {sequence}, frame {frame_index}: "
                        f"SR {current_sr.shape} != GT {current_gt.shape}"
                    )
                warped_previous_sr = warp_to_current(previous_sr[method], backward_flow)
                sr_temporal_change = current_sr - warped_previous_sr
                warp_error_map = np.mean(
                    np.abs(current_sr - warped_previous_sr), axis=2
                )
                gt_twe_map = np.mean(
                    np.abs(sr_temporal_change - gt_temporal_change), axis=2
                )
                row = {
                    "method": method,
                    "sequence": sequence,
                    "previous_frame": frame_index - 1,
                    "current_frame": frame_index,
                    "warp_mae": masked_mean(warp_error_map, valid_mask),
                    "gt_twe": masked_mean(gt_twe_map, valid_mask),
                    "valid_fraction": valid_fraction,
                }
                sequence_rows.append(row)
                per_pair_rows.append(row)
                previous_sr[method] = current_sr

            previous_gt = current_gt
            if frame_index % 20 == 0:
                print(f"  {frame_index}/99 frame pairs")

        for row in aggregate(sequence_rows):
            per_sequence_rows.append({"sequence": sequence, **row})

    overall_rows = aggregate(per_pair_rows)
    per_pair_fields = [
        "method",
        "sequence",
        "previous_frame",
        "current_frame",
        "warp_mae",
        "gt_twe",
        "valid_fraction",
    ]
    summary_fields = [
        "sequence",
        "method",
        "pair_count",
        "warp_mae_mean",
        "warp_mae_std",
        "gt_twe_mean",
        "gt_twe_std",
        "valid_fraction_mean",
    ]
    overall_fields = [field for field in summary_fields if field != "sequence"]

    with (OUTPUT_DIR / "per_pair_temporal.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=per_pair_fields)
        writer.writeheader()
        writer.writerows(per_pair_rows)
    with (OUTPUT_DIR / "per_sequence_temporal_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(per_sequence_rows)
    with (OUTPUT_DIR / "overall_396pairs_temporal_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=overall_fields)
        writer.writeheader()
        writer.writerows(overall_rows)

    payload = {
        "protocol": {
            "sequences": list(SEQUENCES),
            "pairs_per_sequence": 99,
            "total_pairs_per_method": 396,
            "flow": "OpenCV DIS medium, estimated on GT",
            "occlusion_mask": "forward-backward consistency < 1.5 pixels",
        },
        "per_sequence": per_sequence_rows,
        "overall_396pairs": overall_rows,
    }
    with (OUTPUT_DIR / "temporal_summary.json").open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)

    print("\nOverall temporal results (396 adjacent-frame pairs per method)")
    print("=" * 78)
    for row in overall_rows:
        print(
            f"{row['method']:25s} | GT-TWE {row['gt_twe_mean']:.4f} | "
            f"Warp MAE {row['warp_mae_mean']:.4f}"
        )
    print(f"\nResults directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
