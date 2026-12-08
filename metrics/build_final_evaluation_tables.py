"""Create report-ready Part 1 and complete mandatory evaluation tables."""
import os as _release_os

from pathlib import Path
import csv
import json


PROJECT = Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])))
METRICS = PROJECT / "metrics"
REPORT_DIR = METRICS / "reports"

PART1_ORDER = [
    "Bicubic",
    "Lanczos",
    "EDSR",
    "TemporalAverage",
    "TemporalAverage_Unsharp",
]
ALL_ORDER = [
    "Bicubic",
    "Lanczos",
    "TemporalAverage",
    "TemporalAverage_Unsharp",
    "EDSR",
    "EDVR",
    "TecoGAN",
]
DISPLAY_NAMES = {
    "TemporalAverage": "Temporal Average",
    "TemporalAverage_Unsharp": "Temporal Average + Unsharp",
}


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def by_method(path):
    return {row["method"]: row for row in read_rows(path)}


def display(method):
    return DISPLAY_NAMES.get(method, method)


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    speed = by_method(
        METRICS / "speed_results" / "Part1_REDS000_standardized_speed_quality.csv"
    )
    part1_rows = []
    for method in PART1_ORDER:
        row = speed[method]
        part1_rows.append(
            {
                "method": display(method),
                "psnr": float(row["psnr"]),
                "ssim": float(row["ssim"]),
                "lpips": float(row["lpips"]),
                "fps": float(row["fps"]),
                "total_seconds_100_frames": float(row["total_seconds"]),
                "milliseconds_per_frame": float(row["average_milliseconds_per_frame"]),
                "device": row["processing_device"],
                "hardware": row["hardware"],
            }
        )

    part1_csv = REPORT_DIR / "Part1_REDS000_speed_quality_tradeoff.csv"
    with part1_csv.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(part1_rows[0].keys()))
        writer.writeheader()
        writer.writerows(part1_rows)

    part1_md = REPORT_DIR / "Part1_REDS000_speed_quality_tradeoff.md"
    lines = [
        "# Part 1: Speed-Quality Trade-off",
        "",
        "Evaluation protocol: REDS 000, 100 RGB frames, input 320x180, output 1280x720, "
        "crop_border=0, LPIPS-AlexNet v0.1. FPS uses the same end-to-end definition for "
        "every method: read frames + process/inference + save PNG.",
        "",
        "| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FPS ↑ |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in part1_rows:
        lines.append(
            f"| {row['method']} | {row['psnr']:.4f} | {row['ssim']:.6f} | "
            f"{row['lpips']:.6f} | {row['fps']:.4f} |"
        )
    lines.extend(
        [
            "",
            "EDSR achieved the highest reconstruction accuracy among the Part 1 baselines, "
            "but required substantially more computation than interpolation. Naive temporal "
            "averaging was slower than spatial interpolation and degraded reconstruction "
            "accuracy because it fused neighboring frames without motion alignment.",
            "",
            "EDSR improved PSNR by 1.9118 dB over Bicubic and by 1.7722 dB over Lanczos, "
            "while running at 7.1470 FPS versus 12.4747 and 12.6122 FPS, respectively. "
            "Temporal averaging produced lower PSNR, SSIM, and worse LPIPS despite requiring "
            "more time than interpolation, showing that unaligned temporal fusion is not an "
            "effective video super-resolution strategy for moving scenes.",
        ]
    )
    part1_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    spatial = by_method(METRICS / "results_REDS4" / "overall_400frames_summary.csv")
    fid = by_method(METRICS / "fid_results_REDS4" / "fid_summary.csv")
    tlpips = by_method(
        METRICS / "tlpips_results_REDS4" / "overall_396pairs_tlpips_summary.csv"
    )
    supplementary = by_method(
        METRICS / "temporal_results_REDS4" / "overall_396pairs_temporal_summary.csv"
    )

    complete_rows = []
    for method in ALL_ORDER:
        s = spatial[method]
        f = fid[method]
        t = tlpips[method]
        extra = supplementary[method]
        complete_rows.append(
            {
                "method": display(method),
                "frame_count": int(s["frame_count"]),
                "temporal_pair_count": int(t["pair_count"]),
                "psnr": float(s["psnr_mean"]),
                "ssim": float(s["ssim_mean"]),
                "lpips": float(s["lpips_mean"]),
                "fid": float(f["fid"]),
                "tlpips": float(t["tlpips_mean"]),
                "tlpips_x100": float(t["tlpips_x100_mean"]),
                "gt_twe_supplementary": float(extra["gt_twe_mean"]),
                "warp_mae_supplementary": float(extra["warp_mae_mean"]),
            }
        )

    complete_csv = METRICS / "results_REDS4" / "REDS4_complete_mandatory_metrics.csv"
    with complete_csv.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(complete_rows[0].keys()))
        writer.writeheader()
        writer.writerows(complete_rows)

    complete_json = METRICS / "results_REDS4" / "REDS4_complete_mandatory_metrics.json"
    with complete_json.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "protocol": {
                    "sequences": ["000", "011", "015", "020"],
                    "frames_per_method": 400,
                    "temporal_pairs_per_method": 396,
                    "psnr_ssim": "RGB, crop_border=0",
                    "lpips": "AlexNet v0.1",
                    "fid": "torch-fidelity 0.3.0, inception-v3-compat, 2048 features",
                    "tlpips_formula": "abs(LPIPS(GT[t-1],GT[t]) - LPIPS(SR[t-1],SR[t]))",
                    "tlpips_display_scale": "raw and x100 (official TecoGAN tLP100)",
                },
                "results": complete_rows,
            },
            file,
            indent=2,
            ensure_ascii=False,
        )

    mandatory_md = REPORT_DIR / "REDS4_mandatory_metrics.md"
    lines = [
        "# REDS4 Mandatory Metrics",
        "",
        "Protocol: REDS4 sequences 000, 011, 015, and 020; 400 RGB frames per method "
        "and 396 within-sequence adjacent-frame pairs.",
        "",
        "| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ | tLPIPS ↓ | tLPIPS x100 ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in complete_rows:
        lines.append(
            f"| {row['method']} | {row['psnr']:.4f} | {row['ssim']:.6f} | "
            f"{row['lpips']:.6f} | {row['fid']:.4f} | {row['tlpips']:.6f} | "
            f"{row['tlpips_x100']:.4f} |"
        )
    lines.extend(
        [
            "",
            "tLPIPS follows the TecoGAN definition: the absolute difference between "
            "consecutive-frame LPIPS in the GT sequence and consecutive-frame LPIPS in "
            "the restored sequence. The x100 column matches the official TecoGAN tLP100 "
            "display scale. Lower is better.",
            "",
            "FID was computed from 400 restored frames and the corresponding 400 GT frames "
            "with torch-fidelity's inception-v3-compat 2048-dimensional features. Because "
            "400 temporally correlated frames are a relatively small sample for FID, the "
            "values should be interpreted comparatively within this experiment rather than "
            "as directly comparable to large-dataset leaderboard FID scores.",
            "",
            "GT-TWE and Warp MAE remain supplementary diagnostic metrics and do not replace "
            "the mandatory FID or tLPIPS results.",
        ]
    )
    mandatory_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Part 1 CSV:       {part1_csv}")
    print(f"Part 1 Markdown:  {part1_md}")
    print(f"Complete CSV:     {complete_csv}")
    print(f"Complete JSON:    {complete_json}")
    print(f"Mandatory report: {mandatory_md}")


if __name__ == "__main__":
    main()
