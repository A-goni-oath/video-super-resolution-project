"""Evaluate tLPIPS for REDS 000 temporal smoothing weight ablations."""

from __future__ import annotations
import os as _release_os

import csv
import json
from pathlib import Path

import lpips
import numpy as np
import torch

from evaluate_adaptive_hybrid_reds000 import consecutive_lpips, indexed_frames


PROJECT = Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])))
GT_DIR = Path((Path(_release_os.environ["VSR_DATA_ROOT"]) / 'val_sharp/000'))
ABLATION_ROOT = (
    PROJECT
    / "results"
    / "adaptive_hybrid"
    / "temporal_weight_ablation"
    / "REDS_000"
)
OUTPUT_DIR = PROJECT / "metrics" / "temporal_weight_ablation_REDS000"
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
    "AdaptiveHybrid": (
        PROJECT / "results" / "adaptive_hybrid" / "REDS_000" / "AdaptiveHybrid"
    ),
    "Simple_h030": ABLATION_ROOT / "Simple_h030",
    "Simple_h050": ABLATION_ROOT / "Simple_h050",
    "Simple_h070": ABLATION_ROOT / "Simple_h070",
    "Flow_h030": ABLATION_ROOT / "Flow_h030",
    "Flow_h050": ABLATION_ROOT / "Flow_h050",
    "Flow_h070": ABLATION_ROOT / "Flow_h070",
}


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    gt_frames = indexed_frames(GT_DIR)
    frame_ids = sorted(gt_frames)
    gt_paths = [gt_frames[frame_id] for frame_id in frame_ids]
    method_frames = {
        method: indexed_frames(folder) for method, folder in METHOD_DIRS.items()
    }

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Evaluation device: {device}", flush=True)
    model = lpips.LPIPS(net="alex", version="0.1").to(device).eval()
    print("Reference temporal LPIPS: GT", flush=True)
    gt_distances = consecutive_lpips(model, gt_paths, device)

    summary_rows: list[dict[str, object]] = []
    per_pair_rows: list[dict[str, object]] = []
    baseline_value = None
    cached_values: dict[str, np.ndarray] = {}
    for method, frames in method_frames.items():
        print(f"tLPIPS: {method}", flush=True)
        paths = [frames[frame_id] for frame_id in frame_ids]
        sr_distances = consecutive_lpips(model, paths, device)
        values = np.abs(gt_distances - sr_distances)
        cached_values[method] = values
        if method == "AdaptiveHybrid":
            baseline_value = float(np.mean(values))
        for pair_index, value in enumerate(values, start=1):
            per_pair_rows.append(
                {
                    "method": method,
                    "previous_frame": frame_ids[pair_index - 1],
                    "current_frame": frame_ids[pair_index],
                    "gt_consecutive_lpips": float(gt_distances[pair_index - 1]),
                    "sr_consecutive_lpips": float(sr_distances[pair_index - 1]),
                    "tlpips": float(value),
                }
            )

    if baseline_value is None:
        raise RuntimeError("AdaptiveHybrid baseline was not evaluated")

    for method, values in cached_values.items():
        mean_value = float(np.mean(values))
        delta = mean_value - baseline_value
        summary_rows.append(
            {
                "method": method,
                "pair_count": len(values),
                "tlpips_mean": mean_value,
                "tlpips_std": float(np.std(values)),
                "tlpips_x100_mean": mean_value * 100.0,
                "delta_vs_adaptive": delta,
                "relative_change_vs_adaptive_percent": (
                    delta / baseline_value * 100.0
                ),
                "improves_over_adaptive": mean_value < baseline_value,
            }
        )

    candidate_rows = [
        row for row in summary_rows if row["method"].startswith(("Simple_", "Flow_"))
    ]
    winner = min(candidate_rows, key=lambda row: row["tlpips_mean"])

    with (OUTPUT_DIR / "per_pair_tlpips.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(per_pair_rows[0]))
        writer.writeheader()
        writer.writerows(per_pair_rows)
    with (OUTPUT_DIR / "tlpips_summary.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    payload = {
        "protocol": {
            "sequence": "REDS 000",
            "pair_count": 99,
            "network": "AlexNet v0.1",
            "formula": "abs(LPIPS(GT[t-1],GT[t]) - LPIPS(SR[t-1],SR[t]))",
            "history_weights": [0.3, 0.5, 0.7],
        },
        "summary": summary_rows,
        "winner": winner,
    }
    with (OUTPUT_DIR / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)

    print("\nTemporal-weight tLPIPS ablation", flush=True)
    print("=" * 90, flush=True)
    for row in summary_rows:
        print(
            f"{row['method']:20s} | tLPIPS {row['tlpips_mean']:.6f} | "
            f"delta {row['delta_vs_adaptive']:+.6f} | "
            f"improves={row['improves_over_adaptive']}",
            flush=True,
        )
    print(
        f"\nBest temporal setting: {winner['method']} "
        f"(tLPIPS={winner['tlpips_mean']:.6f})",
        flush=True,
    )
    print(f"Results: {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
