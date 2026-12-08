"""Merge AdaptiveHybrid REDS4 metrics and append them to the project table."""

from __future__ import annotations
import os as _release_os

import csv
import json
from pathlib import Path


PROJECT = Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])))
ROOT = PROJECT / "metrics" / "adaptive_hybrid_REDS4"
MASTER = (
    PROJECT
    / "metrics"
    / "results_REDS4"
    / "REDS4_complete_mandatory_metrics.csv"
)


def first_row(path: Path) -> dict[str, str]:
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        return next(csv.DictReader(file))


def main() -> None:
    quality = first_row(ROOT / "quality" / "overall_400frames_summary.csv")
    tlpips = first_row(ROOT / "tlpips" / "overall_396pairs_tlpips_summary.csv")
    temporal = first_row(
        ROOT / "flow_temporal" / "overall_396pairs_temporal_summary.csv"
    )
    fid = first_row(ROOT / "fid" / "fid_summary.csv")

    row = {
        "method": "AdaptiveHybrid",
        "frame_count": int(quality["frame_count"]),
        "temporal_pair_count": int(tlpips["pair_count"]),
        "psnr": float(quality["psnr_mean"]),
        "ssim": float(quality["ssim_mean"]),
        "lpips": float(quality["lpips_mean"]),
        "fid": float(fid["fid"]),
        "tlpips": float(tlpips["tlpips_mean"]),
        "tlpips_x100": float(tlpips["tlpips_x100_mean"]),
        "gt_twe_supplementary": float(temporal["gt_twe_mean"]),
        "warp_mae_supplementary": float(temporal["warp_mae_mean"]),
    }
    fields = list(row)

    own_csv = ROOT / "AdaptiveHybrid_REDS4_complete_metrics.csv"
    with own_csv.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)
    with (ROOT / "AdaptiveHybrid_REDS4_complete_metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(row, file, indent=2, ensure_ascii=False)

    with MASTER.open("r", newline="", encoding="utf-8-sig") as file:
        existing = list(csv.DictReader(file))
    existing = [item for item in existing if item["method"] != "AdaptiveHybrid"]
    combined = existing + [{key: str(value) for key, value in row.items()}]
    combined_csv = MASTER.with_name(
        "REDS4_complete_mandatory_metrics_with_adaptive.csv"
    )
    with combined_csv.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(combined)
    with combined_csv.with_suffix(".json").open("w", encoding="utf-8") as file:
        json.dump(combined, file, indent=2, ensure_ascii=False)

    print(json.dumps(row, indent=2, ensure_ascii=False))
    print(f"Adaptive summary: {own_csv}")
    print(f"Updated comparison: {combined_csv}")


if __name__ == "__main__":
    main()
