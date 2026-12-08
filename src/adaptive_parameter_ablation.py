"""Generate REDS 000 alpha-max and risk-weight ablation variants."""

from __future__ import annotations
import os as _release_os

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from adaptive_hybrid import (
    DEFAULT_EDVR,
    DEFAULT_TECOGAN,
    collect_frames,
    read_float_bgr,
    robust_normalize,
    save_png,
)


OUTPUT_ROOT = Path(
    (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'results/adaptive_hybrid/parameter_ablation/REDS_000')
)
ALPHA_MAX_VALUES = (0.20, 0.35, 0.50)
DIFFERENCE_WEIGHTS = (0.50, 0.70, 0.90)


def config_name(alpha_max: float, difference_weight: float) -> str:
    return (
        f"A{int(round(alpha_max * 100)):03d}_"
        f"D{int(round(difference_weight * 100)):03d}_"
        f"E{int(round((1.0 - difference_weight) * 100)):03d}"
    )


def main() -> None:
    edvr_frames = collect_frames(DEFAULT_EDVR)
    tecogan_frames = collect_frames(DEFAULT_TECOGAN)
    frame_ids = sorted(edvr_frames)
    if set(frame_ids) != set(tecogan_frames) or len(frame_ids) != 100:
        raise ValueError("Expected aligned 100-frame EDVR/TecoGAN REDS 000 inputs")

    configs = [
        (alpha_max, difference_weight)
        for alpha_max in ALPHA_MAX_VALUES
        for difference_weight in DIFFERENCE_WEIGHTS
    ]
    for alpha_max, difference_weight in configs:
        (OUTPUT_ROOT / config_name(alpha_max, difference_weight)).mkdir(
            parents=True, exist_ok=True
        )

    rows: list[dict[str, object]] = []
    for index, frame_id in enumerate(frame_ids, start=1):
        edvr = read_float_bgr(edvr_frames[frame_id])
        tecogan = read_float_bgr(tecogan_frames[frame_id])
        difference_raw = np.mean(np.abs(edvr - tecogan), axis=2)
        difference, _ = robust_normalize(difference_raw, 99.0)
        gray = cv2.cvtColor(edvr, cv2.COLOR_BGR2GRAY)
        sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edge, _ = robust_normalize(cv2.magnitude(sobel_x, sobel_y), 99.0)

        for alpha_max, difference_weight in configs:
            edge_weight = 1.0 - difference_weight
            risk = np.clip(
                difference_weight * difference + edge_weight * edge, 0.0, 1.0
            )
            alpha = np.clip(alpha_max * (1.0 - risk), 0.0, alpha_max)
            hybrid = (1.0 - alpha[..., None]) * edvr + alpha[..., None] * tecogan
            name = config_name(alpha_max, difference_weight)
            save_png(OUTPUT_ROOT / name / f"{frame_id}.png", hybrid)
            rows.append(
                {
                    "method": name,
                    "frame_id": frame_id,
                    "alpha_max": alpha_max,
                    "difference_weight": difference_weight,
                    "edge_weight": edge_weight,
                    "risk_mean": float(risk.mean()),
                    "alpha_mean": float(alpha.mean()),
                }
            )
        if index == 1 or index % 10 == 0 or index == len(frame_ids):
            print(f"Processed {index:3d}/{len(frame_ids)} frames", flush=True)

    with (OUTPUT_ROOT / "per_frame_parameter_stats.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "sequence": "REDS 000",
        "frame_count_per_variant": 100,
        "alpha_max_values": list(ALPHA_MAX_VALUES),
        "difference_weights": list(DIFFERENCE_WEIGHTS),
        "edge_weight": "1 - difference_weight",
        "variants": [config_name(*config) for config in configs],
    }
    with (OUTPUT_ROOT / "manifest.json").open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)
    print(f"Generated {len(configs)} variants in {OUTPUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
