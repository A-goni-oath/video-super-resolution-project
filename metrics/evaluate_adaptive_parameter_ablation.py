"""Evaluate the nine REDS 000 AdaptiveHybrid parameter variants."""

from __future__ import annotations
import os as _release_os

import csv
import json
from pathlib import Path

from evaluate_adaptive_hybrid_reds000 import (
    GT_DIR,
    evaluate_flow_metrics,
    evaluate_quality,
    evaluate_tlpips,
    indexed_frames,
)

import lpips
import torch


PROJECT = Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])))
ROOT = PROJECT / "results" / "adaptive_hybrid" / "parameter_ablation" / "REDS_000"
OUTPUT_DIR = PROJECT / "metrics" / "adaptive_parameter_ablation_REDS000"
VARIANTS = tuple(
    f"A{alpha:03d}_D{difference:03d}_E{100 - difference:03d}"
    for alpha in (20, 35, 50)
    for difference in (50, 70, 90)
)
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
    **{variant: ROOT / variant for variant in VARIANTS},
}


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
    model = lpips.LPIPS(net="alex", version="0.1").to(device).eval()

    quality, quality_rows = evaluate_quality(
        frame_ids, gt_frames, method_frames, model, device
    )
    tlpips, tlpips_rows = evaluate_tlpips(
        frame_ids, gt_frames, method_frames, model, device
    )
    flow, flow_rows = evaluate_flow_metrics(frame_ids, gt_frames, method_frames)

    rows: list[dict[str, object]] = []
    for method in METHOD_DIRS:
        rows.append({"method": method, **quality[method], **tlpips[method], **flow[method]})

    edvr = next(row for row in rows if row["method"] == "EDVR")
    variant_rows = [row for row in rows if row["method"] in VARIANTS]
    feasible = [
        row
        for row in variant_rows
        if row["psnr_mean"] >= edvr["psnr_mean"] - 1.0
        and row["tlpips_mean"] <= 0.016
    ]
    recommended = min(feasible, key=lambda row: row["lpips_mean"]) if feasible else min(
        variant_rows, key=lambda row: row["lpips_mean"]
    )

    write_csv(OUTPUT_DIR / "summary.csv", rows)
    write_csv(OUTPUT_DIR / "per_frame_quality.csv", quality_rows)
    write_csv(OUTPUT_DIR / "per_pair_tlpips.csv", tlpips_rows)
    write_csv(OUTPUT_DIR / "per_pair_flow_metrics.csv", flow_rows)
    payload = {
        "protocol": {
            "sequence": "REDS 000",
            "frames": 100,
            "pairs": 99,
            "alpha_max_values": [0.2, 0.35, 0.5],
            "difference_weights": [0.5, 0.7, 0.9],
            "recommendation_rule": "minimum LPIPS subject to PSNR within 1 dB of EDVR and tLPIPS <= 0.016",
        },
        "summary": rows,
        "recommended": recommended,
    }
    with (OUTPUT_DIR / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)

    print("\nParameter ablation", flush=True)
    print("=" * 116, flush=True)
    for row in rows:
        print(
            f"{row['method']:19s} | PSNR {row['psnr_mean']:.4f} | "
            f"SSIM {row['ssim_mean']:.6f} | LPIPS {row['lpips_mean']:.6f} | "
            f"tLPIPS {row['tlpips_mean']:.6f} | GT-TWE {row['gt_twe_mean']:.4f} | "
            f"Warp {row['warp_mae_mean']:.4f}",
            flush=True,
        )
    print(f"\nRecommended: {recommended['method']}", flush=True)
    print(f"Results: {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
