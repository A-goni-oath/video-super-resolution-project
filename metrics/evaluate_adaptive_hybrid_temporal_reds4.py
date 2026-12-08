"""Flow-based temporal metrics for AdaptiveHybrid on REDS4."""

from __future__ import annotations
import os as _release_os

import csv
import json
from pathlib import Path

import numpy as np

from evaluate_temporal_consistency import (
    create_valid_mask,
    estimate_flow,
    load_rgb,
    masked_mean,
    warp_to_current,
)


PROJECT = Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])))
DATA_ROOT = Path((Path(_release_os.environ["VSR_DATA_ROOT"])))
OUTPUT_DIR = PROJECT / "metrics" / "adaptive_hybrid_REDS4" / "flow_temporal"
SEQUENCES = ("000", "011", "015", "020")


def list_100(folder: Path) -> list[Path]:
    files = sorted(folder.glob("*.png"))
    if len(files) != 100:
        raise ValueError(f"Expected 100 PNG files in {folder}, found {len(files)}")
    return files


def summarize(values: list[float], prefix: str) -> dict[str, float]:
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_std": float(np.std(values)),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, object]] = []
    sequence_rows: list[dict[str, object]] = []
    overall_warp: list[float] = []
    overall_twe: list[float] = []
    overall_valid: list[float] = []

    for sequence in SEQUENCES:
        gt_files = list_100(DATA_ROOT / "val_sharp" / sequence)
        sr_files = list_100(
            PROJECT
            / "results"
            / "adaptive_hybrid"
            / f"REDS_{sequence}"
            / "AdaptiveHybrid"
        )
        previous_gt = load_rgb(gt_files[0])
        previous_sr = load_rgb(sr_files[0])
        warp_values: list[float] = []
        twe_values: list[float] = []
        valid_values: list[float] = []

        for index in range(1, 100):
            current_gt = load_rgb(gt_files[index])
            current_sr = load_rgb(sr_files[index])
            forward_flow, backward_flow = estimate_flow(previous_gt, current_gt)
            valid_mask = create_valid_mask(forward_flow, backward_flow)
            warped_gt = warp_to_current(previous_gt, backward_flow)
            warped_sr = warp_to_current(previous_sr, backward_flow)
            gt_change = current_gt - warped_gt
            sr_change = current_sr - warped_sr
            warp_map = np.mean(np.abs(current_sr - warped_sr), axis=2)
            twe_map = np.mean(np.abs(sr_change - gt_change), axis=2)
            warp_mae = masked_mean(warp_map, valid_mask)
            gt_twe = masked_mean(twe_map, valid_mask)
            valid_fraction = float(np.mean(valid_mask))
            warp_values.append(warp_mae)
            twe_values.append(gt_twe)
            valid_values.append(valid_fraction)
            all_rows.append(
                {
                    "method": "AdaptiveHybrid",
                    "sequence": sequence,
                    "previous_frame": index - 1,
                    "current_frame": index,
                    "warp_mae": warp_mae,
                    "gt_twe": gt_twe,
                    "valid_fraction": valid_fraction,
                }
            )
            previous_gt = current_gt
            previous_sr = current_sr
            if index % 20 == 0 or index == 99:
                print(f"REDS {sequence}: {index}/99 pairs", flush=True)

        sequence_rows.append(
            {
                "method": "AdaptiveHybrid",
                "sequence": sequence,
                "pair_count": 99,
                **summarize(warp_values, "warp_mae"),
                **summarize(twe_values, "gt_twe"),
                "valid_fraction_mean": float(np.mean(valid_values)),
            }
        )
        overall_warp.extend(warp_values)
        overall_twe.extend(twe_values)
        overall_valid.extend(valid_values)

    overall = {
        "method": "AdaptiveHybrid",
        "pair_count": len(overall_warp),
        **summarize(overall_warp, "warp_mae"),
        **summarize(overall_twe, "gt_twe"),
        "valid_fraction_mean": float(np.mean(overall_valid)),
    }

    def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
        with path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(OUTPUT_DIR / "per_pair_temporal.csv", all_rows)
    write_csv(OUTPUT_DIR / "per_sequence_temporal_summary.csv", sequence_rows)
    write_csv(OUTPUT_DIR / "overall_396pairs_temporal_summary.csv", [overall])
    with (OUTPUT_DIR / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "protocol": {
                    "sequences": list(SEQUENCES),
                    "pairs": 396,
                    "flow": "GT-derived bidirectional DIS flow",
                    "valid_mask": "image bounds and forward-backward consistency < 1.5 px",
                },
                "per_sequence": sequence_rows,
                "overall": overall,
            },
            file,
            indent=2,
            ensure_ascii=False,
        )
    print(
        f"\nAdaptiveHybrid | GT-TWE {overall['gt_twe_mean']:.4f} | "
        f"Warp MAE {overall['warp_mae_mean']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
