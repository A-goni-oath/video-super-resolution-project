"""Merge REDS4 spatial/perceptual and temporal summaries into final tables."""
import os as _release_os

from pathlib import Path
import csv


ROOT = Path((Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'metrics'))
SPATIAL_DIR = ROOT / "results_REDS4"
TEMPORAL_DIR = ROOT / "temporal_results_REDS4"


def read_by_method(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return {row["method"]: row for row in csv.DictReader(file)}


def main():
    spatial = read_by_method(SPATIAL_DIR / "overall_400frames_summary.csv")
    temporal = read_by_method(
        TEMPORAL_DIR / "overall_396pairs_temporal_summary.csv"
    )
    if spatial.keys() != temporal.keys():
        raise ValueError("Spatial and temporal summaries contain different methods")

    fields = [
        "method",
        "sequences",
        "frame_count",
        "pair_count",
        "psnr_mean",
        "psnr_std",
        "ssim_mean",
        "ssim_std",
        "lpips_mean",
        "lpips_std",
        "gt_twe_mean",
        "gt_twe_std",
        "warp_mae_mean",
        "warp_mae_std",
        "valid_fraction_mean",
    ]
    rows = []
    for method, spatial_row in spatial.items():
        temporal_row = temporal[method]
        rows.append(
            {
                "method": method,
                "sequences": "000;011;015;020",
                "frame_count": spatial_row["frame_count"],
                "pair_count": temporal_row["pair_count"],
                "psnr_mean": spatial_row["psnr_mean"],
                "psnr_std": spatial_row["psnr_std"],
                "ssim_mean": spatial_row["ssim_mean"],
                "ssim_std": spatial_row["ssim_std"],
                "lpips_mean": spatial_row["lpips_mean"],
                "lpips_std": spatial_row["lpips_std"],
                "gt_twe_mean": temporal_row["gt_twe_mean"],
                "gt_twe_std": temporal_row["gt_twe_std"],
                "warp_mae_mean": temporal_row["warp_mae_mean"],
                "warp_mae_std": temporal_row["warp_mae_std"],
                "valid_fraction_mean": temporal_row["valid_fraction_mean"],
            }
        )

    output = SPATIAL_DIR / "REDS4_all_metrics_summary.csv"
    with output.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Merged summary: {output}")


if __name__ == "__main__":
    main()
