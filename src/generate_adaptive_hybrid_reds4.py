"""Generate the final spatial AdaptiveHybrid method on all REDS4 sequences."""

from __future__ import annotations
import os as _release_os

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from adaptive_hybrid import (
    calculate_maps,
    collect_frames,
    read_float_bgr,
    save_png,
)


PROJECT = Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])))
DATA_ROOT = Path((Path(_release_os.environ["VSR_DATA_ROOT"])))
SEQUENCES = ("000", "011", "015", "020")
OUTPUT_ROOT = PROJECT / "results" / "adaptive_hybrid"


def edvr_dir(sequence: str) -> Path:
    run = "course_EDVR_REDS1_x4" if sequence == "000" else "course_EDVR_REDS3_x4"
    return (
        PROJECT
        / "third_party"
        / "BasicSR"
        / "results"
        / run
        / "visualization"
        / "REDS4"
        / sequence
    )


def main() -> None:
    all_rows: list[dict[str, object]] = []
    sequence_summaries: list[dict[str, object]] = []

    for sequence in SEQUENCES:
        edvr_frames = collect_frames(edvr_dir(sequence))
        tecogan_frames = collect_frames(
            PROJECT / "results" / "tecogan" / f"REDS_{sequence}"
        )
        gt_frames = collect_frames(DATA_ROOT / "val_sharp" / sequence)
        frame_ids = sorted(edvr_frames)
        if set(frame_ids) != set(tecogan_frames) or set(frame_ids) != set(gt_frames):
            raise ValueError(f"Frame IDs do not match for REDS {sequence}")
        if len(frame_ids) != 100:
            raise ValueError(f"REDS {sequence}: expected 100 frames")

        sequence_root = OUTPUT_ROOT / f"REDS_{sequence}"
        hybrid_dir = sequence_root / "AdaptiveHybrid"
        risk_dir = sequence_root / "RiskMap"
        alpha_dir = sequence_root / "AlphaMap"
        for folder in (hybrid_dir, risk_dir, alpha_dir):
            folder.mkdir(parents=True, exist_ok=True)

        sequence_rows: list[dict[str, object]] = []
        for index, frame_id in enumerate(frame_ids, start=1):
            edvr = read_float_bgr(edvr_frames[frame_id])
            tecogan = read_float_bgr(tecogan_frames[frame_id])
            gt = read_float_bgr(gt_frames[frame_id])
            if edvr.shape != tecogan.shape or edvr.shape != gt.shape:
                raise ValueError(f"Shape mismatch: REDS {sequence}, {frame_id}")

            hybrid, risk, alpha, stats = calculate_maps(
                edvr,
                tecogan,
                difference_weight=0.7,
                edge_weight=0.3,
                alpha_max=0.35,
                percentile=99.0,
            )
            save_png(hybrid_dir / f"{frame_id}.png", hybrid)
            save_png(alpha_dir / f"{frame_id}.png", alpha)
            risk_uint8 = np.clip(np.rint(risk * 255.0), 0, 255).astype(np.uint8)
            risk_colour = cv2.applyColorMap(risk_uint8, cv2.COLORMAP_TURBO)
            if not cv2.imwrite(str(risk_dir / f"{frame_id}.png"), risk_colour):
                raise RuntimeError(f"Could not save risk map {sequence}/{frame_id}")

            row = {"sequence": sequence, "frame_id": frame_id, **stats}
            sequence_rows.append(row)
            all_rows.append(row)
            if index == 1 or index % 20 == 0 or index == len(frame_ids):
                print(f"REDS {sequence}: {index:3d}/{len(frame_ids)}", flush=True)

        summary = {
            "sequence": sequence,
            "frame_count": len(frame_ids),
            "mean_risk": float(np.mean([row["risk_mean"] for row in sequence_rows])),
            "mean_alpha": float(np.mean([row["alpha_mean"] for row in sequence_rows])),
            "output": str(hybrid_dir),
        }
        sequence_summaries.append(summary)
        with (sequence_root / "fusion_summary.json").open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(summary, file, indent=2, ensure_ascii=False)

    with (OUTPUT_ROOT / "REDS4_per_frame_fusion_stats.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)

    payload = {
        "method": "AdaptiveHybrid",
        "sequences": list(SEQUENCES),
        "total_frames": len(all_rows),
        "formula": {
            "risk": "R = 0.7 * D + 0.3 * E",
            "alpha": "alpha = 0.35 * (1 - R)",
            "hybrid": "(1 - alpha) * EDVR + alpha * TecoGAN",
            "temporal_smoothing": False,
        },
        "per_sequence": sequence_summaries,
    }
    with (OUTPUT_ROOT / "REDS4_fusion_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
    print(f"\nGenerated {len(all_rows)} AdaptiveHybrid frames", flush=True)


if __name__ == "__main__":
    main()
